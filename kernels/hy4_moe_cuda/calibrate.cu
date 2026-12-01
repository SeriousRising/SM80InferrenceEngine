// SPDX-License-Identifier: Apache-2.0
#include "hy4.cuh"
#include "reference.hpp"
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace hy4;

namespace {
void check(cudaError_t s, const char* where) {
  if (s != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(s));
}
#define CUDA(expr) check((expr), #expr)
int div_up(int n, int d) { return (n + d - 1) / d; }
int parse_int(const char* arg) {
  int value;
  const char* end = arg + std::strlen(arg);
  auto result = std::from_chars(arg, end, value);
  if (result.ec != std::errc{} || result.ptr != end) throw std::runtime_error("invalid integer argument");
  return value;
}
cudaStream_t stream;

template<typename T> struct Device {
  T* p = nullptr;
  size_t n;
  explicit Device(size_t count) : n(count) { CUDA(cudaMalloc(&p, n * sizeof(T))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void set(const std::vector<T>& host) {
    if (n != host.size()) throw std::runtime_error("upload size mismatch");
    CUDA(cudaMemcpyAsync(p, host.data(), sizeof(T) * n, cudaMemcpyHostToDevice, stream));
    CUDA(cudaStreamSynchronize(stream));
  }
  std::vector<T> get() const {
    std::vector<T> host(n);
    CUDA(cudaMemcpyAsync(host.data(), p, sizeof(T) * n, cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    return host;
  }
  void fill(int byte) { CUDA(cudaMemsetAsync(p, byte, n * sizeof(T), stream)); }
};

struct Packed {
  int e, n, k;
  Device<uint8_t> w, s;
  Device<float2> g;
  Packed(int e, int n, int k) : e(e), n(n), k(k),
    w(size_t(e) * n * k / 2), s(size_t(e) * n * k / 16), g(e) {}
  void pack(const Device<uint8_t>& codes, const Device<uint8_t>& scales, int sms) {
    const int words = n * k / 8, groups = k / 16;
    marlin_repack_nvfp4<<<dim3(sms, e), 256, 4096, stream>>>(
        reinterpret_cast<const uint32_t*>(codes.p), reinterpret_cast<uint32_t*>(w.p), k, n, words, words);
    hy4_repack_scales<<<dim3(div_up(n * groups, 256), e), 256, 0, stream>>>(scales.p, s.p, n, groups);
    CUDA(cudaGetLastError());
  }
};

__global__ void make_expert_fixture(uint32_t* words, uint8_t* scales, int projection) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int e = blockIdx.y;
  if (idx >= latent * latent / 8) return;
  const int n = idx / (latent / 8), k = idx % (latent / 8) * 8;
  const unsigned sig = fixture::signature(projection, e, fixture::row_class(n));
  uint32_t pack = 0;
  for (int j = 0; j < 8; ++j) pack |= unsigned(fixture::code(sig, k + j)) << (4 * j);
  words[size_t(e) * latent * latent / 8 + idx] = pack;
  if (k % 16 == 0) scales[(size_t(e) * latent + n) * (latent / 16) + k / 16] = fixture::scale(sig, k / 16);
}

struct Model {
  std::array<std::unique_ptr<Packed>, 3> w;
  std::array<std::unique_ptr<Device<bf>>, 4> in;
  std::array<std::unique_ptr<Device<bf>>, 2> out;
  Device<float> bias{experts};
  Device<bf> gain{hidden};

  explicit Model(int sms) {
    Device<uint8_t> codes(size_t(experts) * latent * latent / 2), scales(codes.n / 8);
    for (int p = 0; p < 3; ++p) {
      w[p] = std::make_unique<Packed>(experts, latent, latent);
      make_expert_fixture<<<dim3(div_up(latent * latent / 8, 256), experts), 256, 0, stream>>>(
          reinterpret_cast<uint32_t*>(codes.p), scales.p, p);
      w[p]->pack(codes, scales, sms);
      std::vector<float2> globals;
      for (int e = 0; e < experts; ++e) {
        float g = fixture::global(p, e);
        globals.push_back(make_float2(g, g));
      }
      w[p]->g.set(globals);
    }
    for (int p = 0; p < 4; ++p) {
      int n = p == 3 ? experts : latent;
      std::vector<bf> matrix(n * hidden, bf(0.f));
      for (int i = 0; i < n; ++i) matrix[i * hidden + fixture::input_col(p, i)] = bf(fixture::input_coeff(p, i));
      in[p] = std::make_unique<Device<bf>>(matrix.size());
      in[p]->set(matrix);
    }
    for (int p = 0; p < 2; ++p) {
      std::vector<bf> matrix(hidden * latent, bf(0.f));
      for (int i = 0; i < hidden; ++i) matrix[i * latent + fixture::output_col(p, i)] = bf(fixture::output_coeff(p, i));
      out[p] = std::make_unique<Device<bf>>(matrix.size());
      out[p]->set(matrix);
    }
    std::vector<float> biases(experts);
    std::vector<bf> gains(hidden);
    for (int i = 0; i < experts; ++i) biases[i] = fixture::bias(i);
    for (int i = 0; i < hidden; ++i) gains[i] = bf(fixture::norm_gain(i));
    bias.set(biases);
    gain.set(gains);
  }
};

struct Schedule {
  Device<int> sorted, blocks, total{1};
  explicit Schedule(int pairs) : sorted(pairs + 7 * std::min(pairs, experts)), blocks(div_up(sorted.n, 8)) {}
};

struct Marlin {
  static constexpr int shared = 48 * 1024;
  int grid;
  Device<int> locks;
  Device<float> tmp;
  explicit Marlin(int grid) : grid(grid), locks(grid), tmp(grid * 16 * 128) { locks.fill(0); }

  void run(const Packed& w, const bf* a, bf* c, const Schedule& sched, int rows, int top) {
    hy4_marlin<<<grid, 128, shared, stream>>>(reinterpret_cast<const int4*>(a),
        reinterpret_cast<const int4*>(w.w.p), reinterpret_cast<int4*>(c), reinterpret_cast<int4*>(tmp.p),
        nullptr, nullptr, reinterpret_cast<const int4*>(w.s.p), reinterpret_cast<const float*>(w.g.p),
        nullptr, sched.sorted.p, sched.blocks.p, sched.total.p, nullptr, top, 0, rows, w.n, w.k, locks.p, 0, 0, 1);
  }
};

void codebook(Marlin& gemm, int sms) {
  constexpr int k = 128, n = 128, m = 16;
  Packed pack(1, n, k);
  Device<uint8_t> raw(n * k / 2), scale(n * k / 16);
  Device<bf> a(m * k), out(m * n);
  std::vector<uint8_t> codes(raw.n), scales(scale.n);
  std::vector<bf> onehot(a.n, bf(0.f));
  for (int r = 0; r < n; ++r) {
    for (int j = 0; j < k; j += 2) codes[(r * k + j) / 2] = (j % 16) | ((j % 16 + 1) << 4);
    for (int g = 0; g < k / 16; ++g) scales[r * (k / 16) + g] = (r + 13 * g) % 127;
  }
  for (int i = 0; i < m; ++i) onehot[i * k + 16 * (i % 8) + i] = bf(1.f);
  raw.set(codes); scale.set(scales); a.set(onehot); pack.g.set({make_float2(.25f, .25f)});
  pack.pack(raw, scale, sms);
  Schedule sched(m);
  sched.sorted.fill(0);
  std::vector<int> order(sched.sorted.n, m);
  std::iota(order.begin(), order.begin() + m, 0);
  sched.sorted.set(order); sched.blocks.fill(0); sched.total.set({m}); out.fill(0xff);
  gemm.run(pack, a.p, out.p, sched, m, 1);
  const auto values = out.get();
  for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {
    int s = scales[j * (k / 16) + i % 8];
    float expect = oracle::e2m1(i) * oracle::e4m3(s) * .25f;
    if (float(values[i * n + j]) != expect)
      throw std::runtime_error("Marlin codebook mismatch, nibble " + std::to_string(i) +
          " scale " + std::to_string(s) + " expected " + std::to_string(expect) +
          " actual " + std::to_string(float(values[i * n + j])));
  }
  std::puts("{\"gate\":\"marlin_codebook\",\"e2m1_codes\":16,\"e4m3_scale_codes\":127,\"max_abs\":0}");
}

void edge_cases() {
  Device<float> logits(experts), bias(experts), weights(top_k);
  Device<int> ids(top_k);
  logits.fill(0); bias.fill(0);
  hy4_router_top16<<<1, 128, 0, stream>>>(logits.p, bias.p, ids.p, weights.p);
  auto exact = ids.get();
  for (int j = 0; j < top_k; ++j)
    if (exact[j] != j) throw std::runtime_error("top-16 exact tie order differs");
  std::vector<float> l(experts, -1000.f), b(experts, 0.f);
  for (int e = 0; e < top_k - 1; ++e) l[e] = 3.f;
  l[15] = 2.f; l[511] = -2.f; b[511] = 2.f;
  logits.set(l); bias.set(b);
  hy4_router_top16<<<1, 128, 0, stream>>>(logits.p, bias.p, ids.p, weights.p);
  auto chosen = ids.get(); auto score = weights.get();
  auto expected = oracle::route(l.data(), b.data());
  for (int j = 0; j < top_k; ++j)
    if (chosen[j] != expected.ids[j] || !(std::abs(score[j] - expected.weights[j]) < 5.e-7f))
      throw std::runtime_error("bias selection or unbiased weight differs");
  std::fill(l.begin(), l.end(), -1000.f); logits.set(l);
  hy4_router_top16<<<1, 128, 0, stream>>>(logits.p, bias.p, ids.p, weights.p);
  for (auto w : weights.get()) if (w != 0.f) throw std::runtime_error("all-zero sigmoid denominator");
  std::vector<bf> g, u;
  for (float gate : {-20.f, -11.f, -10.f, -.5f, 0.f, .5f, 10.f, 11.f, 20.f})
    for (float up : {-20.f, -10.f, -.5f, 0.f, .5f, 10.f, 20.f}) { g.emplace_back(gate); u.emplace_back(up); }
  Device<bf> dg(g.size()), du(u.size()), out(u.size());
  dg.set(g); du.set(u);
  for (int cap : {0, 1}) {
    hy4_swiglu<<<1, 128, 0, stream>>>(dg.p, du.p, out.p, out.n, cap);
    auto got = out.get();
    for (size_t i = 0; i < got.size(); ++i)
      if (float(got[i]) != oracle::swiglu(float(g[i]), float(u[i]), cap)) throw std::runtime_error("SwiGLU edge mismatch");
  }
  std::puts("{\"gate\":\"routing_and_swiglu_edges\",\"passed\":true}");
}

struct Layer {
  int m, pairs;
  Model& model;
  Marlin& gemm;
  Schedule sched;
  Device<bf> x, pre, sh_gate, sh_up, sh_act;
  Device<float> logits, weights;
  Device<int> ids;
  Device<bf> gate, up, act, down, reduced, joined, out;

  Layer(int rows, Model& model, Marlin& gemm) : m(rows), pairs(rows * top_k), model(model), gemm(gemm),
      sched(pairs), x(m * hidden), pre(m * latent), sh_gate(pre.n), sh_up(pre.n), sh_act(pre.n),
      logits(m * experts), weights(pairs), ids(pairs), gate(pairs * latent), up(gate.n), act(gate.n), down(gate.n),
      reduced(pre.n), joined(x.n), out(x.n) {
    std::vector<bf> input(x.n);
    for (int r = 0; r < m; ++r)
      for (int i = 0; i < hidden; ++i) input[r * hidden + i] = bf(fixture::hidden_value(r, i));
    x.set(input);
    for (auto buf : {&pre, &sh_gate, &sh_up, &sh_act, &gate, &up, &act, &down, &reduced, &joined, &out}) buf->fill(0xff);
    ids.fill(0xff); logits.fill(0xff); weights.fill(0xff);
    sched.sorted.fill(0xff); sched.blocks.fill(0xff); sched.total.fill(0xff);
  }
  void projection(int p) {
    gemm.run(*model.w[p], p == 2 ? act.p : pre.p, p == 0 ? gate.p : p == 1 ? up.p : down.p,
             sched, p == 2 ? pairs : m, p == 2 ? 1 : top_k);
  }
  void run() {
    hy4_input_projections<<<dim3((3 * latent + experts) / 16, div_up(m, 16)), 32, 0, stream>>>(
        x.p, model.in[0]->p, model.in[1]->p, model.in[2]->p, model.in[3]->p, pre.p, sh_gate.p, sh_up.p, logits.p, m);
    hy4_router_top16<<<m, 128, 0, stream>>>(logits.p, model.bias.p, ids.p, weights.p);
    hy4_align8<<<1, 256, div_up(pairs, 32) * experts, stream>>>(ids.p, sched.sorted.p, sched.blocks.p, sched.total.p, m);
    projection(0); projection(1);
    hy4_swiglu<<<div_up(gate.n, 256), 256, 0, stream>>>(gate.p, up.p, act.p, gate.n, 1);
    projection(2);
    hy4_reduce<<<div_up(pre.n, 256), 256, 0, stream>>>(down.p, weights.p, reduced.p, m);
    hy4_swiglu<<<div_up(pre.n, 256), 256, 0, stream>>>(sh_gate.p, sh_up.p, sh_act.p, pre.n, 0);
    hy4_output_projections<<<dim3(hidden / 16, div_up(m, 16)), 32, 0, stream>>>(
        reduced.p, sh_act.p, model.out[0]->p, model.out[1]->p, joined.p, m);
    hy4_output_norm<<<m, 256, 0, stream>>>(joined.p, model.gain.p, out.p);
    CUDA(cudaGetLastError());
  }
};

template<typename T, typename Expected>
void compare(const char* stage, int m, const Device<T>& d, Expected expected, float atol, float rtol) {
  auto actual = d.get();
  double sum_sq = 0.;
  float max_abs = 0.f;
  size_t different = 0, outside = 0, over_one_ulp = 0, first_bad = 0, first_different = 0;
  int max_ulp = 0;
  for (size_t i = 0; i < d.n; ++i) {
    float x = float(actual[i]), y = expected(i), err = std::abs(x - y);
    if (!(std::isfinite(x) && std::isfinite(y))) throw std::runtime_error(std::string(stage) + ": non-finite");
    int ulp = std::abs(oracle::ordered_bf16(x) - oracle::ordered_bf16(y));
    max_ulp = std::max(max_ulp, ulp);
    if (err > atol + rtol * std::abs(y) || ulp > 1) {
      if (!outside) first_bad = i;
      ++outside;
    }
    over_one_ulp += ulp > 1;
    max_abs = std::max(max_abs, err);
    sum_sq += double(err) * err;
    if (x != y) { if (!different) first_different = i; ++different; }
  }
  std::printf("{\"stage\":\"%s\",\"M\":%d,\"elements\":%zu,\"different\":%zu,\"max_abs\":%.9g,"
              "\"rmse\":%.9g,\"atol\":%.9g,\"rtol\":%.9g,\"max_bf16_ulp\":%d,\"over_one_bf16_ulp\":%zu,"
              "\"out_of_tolerance\":%zu",
              stage, m, d.n, different, max_abs, std::sqrt(sum_sq / d.n), atol, rtol, max_ulp, over_one_ulp, outside);
  if (different)
    std::printf(",\"first_difference\":{\"index\":%zu,\"actual\":%.9g,\"expected\":%.9g}",
                first_different, float(actual[first_different]), expected(first_different));
  std::puts("}");
  if (outside) throw std::runtime_error(std::string(stage) + " mismatch at " + std::to_string(first_bad) +
      ": got " + std::to_string(float(actual[first_bad])) + ", expected " + std::to_string(expected(first_bad)));
}

int verify(Layer& l, const std::vector<oracle::Row>& refs) {
  int m = l.m;
  auto ids = l.ids.get();
  std::set<int> used(ids.begin(), ids.end());
  std::array<std::vector<int>, experts> by_expert;
  for (int i = 0; i < l.pairs; ++i) {
    if (ids[i] != refs[i / top_k].routes.ids[i % top_k]) throw std::runtime_error("top16 expert id mismatch");
    by_expert[ids[i]].push_back(i);
  }
  auto sorted = l.sched.sorted.get(), blocks = l.sched.blocks.get();
  int pos = 0;
  for (int e = 0; e < experts; ++e) {
    auto& hits = by_expert[e];
    int padded = div_up(hits.size(), 8) * 8;
    for (int i = 0; i < padded; ++i, ++pos)
      if (sorted[pos] != (i < int(hits.size()) ? hits[i] : l.pairs) || blocks[pos / 8] != e)
        throw std::runtime_error("warp alignment mismatch");
  }
  if (pos != l.sched.total.get()[0]) throw std::runtime_error("total padded mismatch");
  compare("router_logits", m, l.logits, [&](size_t i){ return refs[i / experts].logits[i % experts]; }, 0, 0);
  compare("route_weights", m, l.weights, [&](size_t i){ return refs[i / top_k].routes.weights[i % top_k]; }, 5.e-7f, 0);
  auto dense = [&](const char* name, const auto& buf, auto field, int width, float atol, float rtol) {
    compare(name, m, buf, [&](size_t i){ return (refs[i / width].*field)[i % width]; }, atol, rtol);
  };
  dense("pre_expert", l.pre, &oracle::Row::pre, latent, 0, 0);
  dense("shared_gate", l.sh_gate, &oracle::Row::shared_gate, latent, 0, 0);
  dense("shared_up", l.sh_up, &oracle::Row::shared_up, latent, 0, 0);
  auto expert = [&](const char* name, const auto& buf, auto field, float atol, float rtol) {
    compare(name, m, buf, [&](size_t i){
      return (refs[i / latent / top_k].*field)[i / latent % top_k][fixture::row_class(i % latent)];
    }, atol, rtol);
  };
  expert("routed_gate", l.gate, &oracle::Row::gate, .0001f, .008f);
  expert("routed_up", l.up, &oracle::Row::up, .0001f, .008f);
  expert("routed_act", l.act, &oracle::Row::act, .001f, .012f);
  expert("routed_down", l.down, &oracle::Row::down, .001f, .008f);
  compare("weighted_reduce", m, l.reduced, [&](size_t i){
    return refs[i / latent].reduced[fixture::row_class(i % latent)];
  }, .005f, .016f);
  dense("joined", l.joined, &oracle::Row::joined, hidden, .005f, .016f);
  dense("combine_output_norm", l.out, &oracle::Row::output, hidden, .002f, .02f);
  return used.size();
}

template<typename Launch>
void time_graph(const char* scope, int m, int eff, int reps, size_t payload, Launch launch) {
  cudaGraph_t graph; cudaGraphExec_t exec;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch();
  CUDA(cudaStreamEndCapture(stream, &graph));
  CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int i = 0; i < 3; ++i) CUDA(cudaGraphLaunch(exec, stream));
  CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
  std::vector<float> ms;
  for (int i = 0; i < reps; ++i) {
    CUDA(cudaEventRecord(begin, stream)); CUDA(cudaGraphLaunch(exec, stream)); CUDA(cudaEventRecord(end, stream));
    CUDA(cudaEventSynchronize(end));
    float t;
    CUDA(cudaEventElapsedTime(&t, begin, end));
    if (!(std::isfinite(t) && t > 0)) throw std::runtime_error("invalid event interval");
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  float median = (ms[(reps - 1) / 2] + ms[reps / 2]) / 2.f;
  std::printf("{\"timing\":\"%s\",\"M\":%d,\"K\":%d,\"N\":%d,\"E_eff\":%d,\"routing\":\"synthetic\","
              "\"samples\":%d,\"warmups\":3,\"min_ms\":%.6f,\"median_ms\":%.6f,\"max_ms\":%.6f",
              scope, m, latent, latent, eff, reps, ms.front(), median, ms.back());
  if (payload) std::printf(",\"distinct_checkpoint_bytes\":%zu,\"effective_GB_s\":%.4f", payload, payload / (median * 1.e6));
  std::puts("}");
  CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
  CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(graph));
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || std::string(argv[1]) != "--gpu" || argc > 4) {
      std::puts("Dry run. Use --gpu [device ordinal [repetitions]] for SM80 calibration at M=1,6,48,96.");
      return argc == 1 ? 0 : 2;
    }
    int device = argc > 2 ? parse_int(argv[2]) : 0, reps = argc > 3 ? parse_int(argv[3]) : 7;
    if (reps <= 0 || reps > 1000) throw std::runtime_error("repetitions must be 1..1000");
    CUDA(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 8 || prop.minor != 0) throw std::runtime_error("SM80 is required");
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int occ;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hy4_marlin, 128, Marlin::shared));
    if (occ <= 0) throw std::runtime_error("Marlin has no resident CTAs");
    Marlin gemm(prop.multiProcessorCount * std::min(2, occ));
    std::printf("{\"device\":\"%s\",\"ordinal\":%d,\"sm\":80,\"sms\":%d,\"marlin_grid\":%d,\"seed\":%u}\n",
                prop.name, device, prop.multiProcessorCount, gemm.grid, 0x79a011U);
    edge_cases(); codebook(gemm, prop.multiProcessorCount);
    Model model(prop.multiProcessorCount);
    std::vector<oracle::Row> refs;
    for (int m : {1, 6, 48, 96}) {
      Layer layer(m, model, gemm);
      layer.run();
      CUDA(cudaStreamSynchronize(stream));
      while (int(refs.size()) < m) refs.push_back(oracle::row(refs.size()));
      int eff = verify(layer, refs);
      size_t payload = size_t(eff) * (latent * latent / 2 + latent * latent / 16 + sizeof(float));
      for (int p = 0; p < 3; ++p) {
        const char* scope[] = {"gate_1536", "up_1536", "down_1536"};
        time_graph(scope[p], m, eff, reps, payload, [&]{ layer.projection(p); });
      }
      time_graph("latent_moe_with_norm", m, eff, reps, 0, [&]{ layer.run(); });
      std::fflush(stdout);
    }
    CUDA(cudaStreamDestroy(stream));
    std::puts("{\"passed\":true}");
    return 0;
  } catch (const std::exception& err) {
    std::fprintf(stderr, "FAIL: %s\n", err.what()); return 1;
  }
}
