// Independent CPU arithmetic on Avifenesh's source-order bytes.
#pragma once
#include "fixture.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace oracle {
using namespace hy4;
inline float bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof bits);
  bits += 0x7fff + ((bits >> 16) & 1);
  bits &= 0xffff0000;
  std::memcpy(&f, &bits, sizeof bits);
  return f;
}
inline int ordered_bf16(float f) {
  f = bf16(f);
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  int magnitude = int((u >> 16) & 0x7fff);
  return (u >> 31) ? 0x8000 - magnitude : 0x8000 + magnitude;
}
inline float e2m1(int byte) {
  const float mag[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (byte & 8) ? -mag[byte & 7] : mag[byte & 7];
}
inline float e4m3(int byte) {
  const int exponent = byte >> 3, m = byte & 7;
  if (byte < 0 || byte >= 127) throw std::runtime_error("invalid checkpoint scale");
  return exponent ? std::ldexp(float(8 + m), exponent - 10) : m / 512.f;
}
inline float swiglu(float g, float u, bool capped) {
  if (capped) {
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
  }
  return bf16(bf16(g / (1.f + std::exp(-g))) * u);
}

struct Route {
  std::array<int, top_k> ids{};
  std::array<float, top_k> weights{};
};
inline Route route(const float* logits, const float* bias) {
  std::array<float, experts> scores{}, choice{};
  std::array<int, experts> idx{};
  for (int e = 0; e < experts; ++e) {
    scores[e] = 1.f / (1.f + std::exp(-logits[e]));
    choice[e] = scores[e] + bias[e];
    idx[e] = e;
  }
  std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
    if (choice[a] == choice[b]) return a < b;
    return choice[a] > choice[b];
  });
  Route r;
  std::copy_n(idx.begin(), top_k, r.ids.begin());
  std::sort(r.ids.begin(), r.ids.end());
  double sum = 1.e-20;
  for (int e : r.ids) sum += scores[e];
  for (int j = 0; j < top_k; ++j) r.weights[j] = float(scores[r.ids[j]] / sum) * route_scale;
  return r;
}

using Pattern = std::array<float, fixture::classes>;
inline Pattern expert(int p, int e, const std::vector<float>& x) {
  Pattern y;
  static const auto scales = [] {
    std::array<float, 127> lut{};
    for (int i = 0; i < 127; ++i) lut[i] = e4m3(i);
    return lut;
  }();
  for (int c = 0; c < fixture::classes; ++c) {
    unsigned sig = fixture::signature(p, e, c);
    double sum = 0.;
    for (int k = 0; k < latent; k += 16) {
      double group = 0.;
      for (int j = 0; j < 16; ++j)
        group += double(x[k + j]) * e2m1(fixture::code(sig, k + j));
      sum += group * scales[fixture::scale(sig, k / 16)];
    }
    y[c] = bf16(float(sum * fixture::global(p, e)));
  }
  return y;
}

struct Row {
  Route routes;
  std::vector<float> pre, shared_gate, shared_up, logits, joined, output;
  std::array<Pattern, top_k> gate, up, act, down;
  Pattern reduced{};
};

inline Row row(int m) {
  Row ref;
  auto input = [&](int p, int n) {
    return fixture::hidden_value(m, fixture::input_col(p, n)) * fixture::input_coeff(p, n);
  };
  std::array<float, experts> bias{};
  for (int e = 0; e < experts; ++e) {
    ref.logits.push_back(input(3, e));
    bias[e] = fixture::bias(e);
  }
  ref.routes = route(ref.logits.data(), bias.data());
  std::vector<float> shared(latent), expanded(latent);
  for (int n = 0; n < latent; ++n) {
    ref.pre.push_back(input(0, n));
    ref.shared_gate.push_back(input(1, n));
    ref.shared_up.push_back(input(2, n));
    shared[n] = swiglu(ref.shared_gate[n], ref.shared_up[n], false);
  }
  for (int j = 0; j < top_k; ++j) {
    const int e = ref.routes.ids[j];
    ref.gate[j] = expert(0, e, ref.pre);
    ref.up[j] = expert(1, e, ref.pre);
    for (int c = 0; c < fixture::classes; ++c)
      ref.act[j][c] = swiglu(ref.gate[j][c], ref.up[j][c], true);
    for (int k = 0; k < latent; ++k) expanded[k] = ref.act[j][fixture::row_class(k)];
    ref.down[j] = expert(2, e, expanded);
    for (int c = 0; c < fixture::classes; ++c)
      ref.reduced[c] = bf16(ref.reduced[c] + bf16(ref.down[j][c] * ref.routes.weights[j]));
  }
  double ss = 0.;
  for (int n = 0; n < hidden; ++n) {
    float post = ref.reduced[fixture::row_class(fixture::output_col(0, n))] * fixture::output_coeff(0, n);
    float sh = shared[fixture::output_col(1, n)] * fixture::output_coeff(1, n);
    float joined = bf16(bf16(post) + bf16(sh));
    ref.joined.push_back(joined);
    ss += double(joined) * joined;
  }
  float inv = 1.f / std::sqrt(float(ss / hidden) + rms_eps);
  for (int n = 0; n < hidden; ++n)
    ref.output.push_back(bf16(bf16(ref.joined[n] * inv) * fixture::norm_gain(n)));
  return ref;
}
}
