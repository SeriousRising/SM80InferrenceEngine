// Standalone SM80 calibration. Compile with nvcc -O3 -arch=sm_80 hardware.cu -lcublasLt -o hardware.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + " " + cudaGetErrorString(status));
}
static void check(cublasStatus_t status, const char *what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + " cuBLASLt " + std::to_string(status));
}
#define CHECK(call) check((call), #call)

template<class T> struct Buffer {
    T *ptr;
    explicit Buffer(size_t elements) { CHECK(cudaMalloc(&ptr, elements * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

__host__ __device__ static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

__global__ void fill_words(uint32_t *dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = mix(i);
}

__global__ void copy_vectors(const uint4 *src, uint4 *dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void read_vectors(const uint4 *src, uint32_t *out, int n) {
    uint32_t sum = 0;
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = lane; i < n; i += gridDim.x * blockDim.x) {
        const uint4 v = src[i];
        sum += v.x + v.y + v.z + v.w;
    }
    out[lane] = sum;
}

__host__ __device__ static int int_weight(int index, int seed) {
    return static_cast<int>(mix(static_cast<uint32_t>(index) + seed) % 7) - 3;
}

__global__ void fill_bf16(__nv_bfloat16 *out, int count, int seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        out[i] = __float2bfloat16_rn(int_weight(i, seed));
}

using Clock = std::chrono::steady_clock;
template<class F> float elapsed_ms(F run, int repetitions) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < repetitions; i++) run();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float elapsed;
    CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return elapsed / repetitions;
}

template<class F> void measure(int gpu, const std::string &kind, uint64_t work, int m, int n, int k,
                                double warm_seconds, F run) {
    float first = elapsed_ms(run, 1);
    int batch = std::min(128, std::max(1, static_cast<int>(20.0 / std::max(first, 0.001f))));
    const auto start = Clock::now();
    do {
        for (int i = 0; i < batch; i++) run();
        CHECK(cudaDeviceSynchronize());
    } while (std::chrono::duration<double>(Clock::now() - start).count() < warm_seconds);
    std::array<float, 9> samples;
    for (auto &sample : samples) sample = elapsed_ms(run, batch);
    std::printf("{\"gpu\":%d,\"kind\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,"
                "\"work_per_op\":%llu,\"batch\":%d,\"warm_seconds\":%.2f,\"first_ms\":%.6f,\"samples_ms\":[",
                gpu, kind.c_str(), m, n, k, static_cast<unsigned long long>(work), batch, warm_seconds, first);
    for (size_t i = 0; i < samples.size(); i++) std::printf("%s%.6f", i ? "," : "", samples[i]);
    std::puts("]}");
    std::fflush(stdout);
}

static void verify_word(const uint32_t *device, int index) {
    uint32_t result;
    CHECK(cudaMemcpy(&result, device + index, sizeof(result), cudaMemcpyDeviceToHost));
    if (result != mix(index)) throw std::runtime_error("copy failed data check");
}

static void memory(int gpu, int sm) {
    constexpr int bytes = 512 << 20;
    constexpr int words = bytes / 4;
    Buffer<uint32_t> a(words), b(words);
    const int blocks = sm * 8;
    fill_words<<<blocks,256>>>(a.ptr, words);
    CHECK(cudaDeviceSynchronize());
    measure(gpu, "d2d_read_plus_write_bytes", 2ull * bytes, 0, 0, 0, 2., [&] {
        CHECK(cudaMemcpyAsync(b.ptr, a.ptr, bytes, cudaMemcpyDeviceToDevice));
    });
    verify_word(b.ptr, words - 873);
    CHECK(cudaMemset(b.ptr, 0, bytes));
    measure(gpu, "sm_copy_read_plus_write_bytes", 2ull * bytes, 0, 0, 0, 3., [&] {
        copy_vectors<<<blocks,256>>>((const uint4 *)a.ptr, (uint4 *)b.ptr, words / 4);
        CHECK(cudaPeekAtLastError());
    });
    verify_word(b.ptr, words - 243);
    measure(gpu, "sm_stream_read_bytes", bytes, 0, 0, 0, 3., [&] {
        read_vectors<<<blocks,256>>>((const uint4 *)a.ptr, b.ptr, words / 4);
        CHECK(cudaPeekAtLastError());
    });
    constexpr int lane = 37;
    uint32_t expected = 0, actual;
    for (int i = lane; i < words / 4; i += blocks * 256)
        for (int j = 0; j < 4; j++) expected += mix(i * 4 + j);
    CHECK(cudaMemcpy(&actual, b.ptr + lane, sizeof(actual), cudaMemcpyDeviceToHost));
    if (actual != expected) throw std::runtime_error("stream read failed checksum");
    constexpr int host_bytes = 64 << 20;
    uint32_t *host;
    CHECK(cudaMallocHost(&host, host_bytes));
    for (int i = 0; i < host_bytes / 4; i++) host[i] = mix(i);
    for (int size : {20480, host_bytes}) {
        CHECK(cudaMemset(b.ptr, 0, size));
        measure(gpu, "pinned_h2d_bytes", size, 0, 0, 0, .25, [&] {
            CHECK(cudaMemcpyAsync(b.ptr, host, size, cudaMemcpyHostToDevice));
        });
        verify_word(b.ptr, size / 4 - 1);
    }
    CHECK(cudaFreeHost(host));
}

static void gemm(int gpu, cublasLtHandle_t lt, int m, int n, int k, double warm) {
    Buffer<__nv_bfloat16> w(n * k), x(m * k), y(m * n);
    constexpr size_t ws = 32 << 20;
    Buffer<char> scratch(ws);
    fill_bf16<<<512,256>>>(w.ptr, n * k, 17);
    fill_bf16<<<512,256>>>(x.ptr, m * k, 3);
    CHECK(cudaDeviceSynchronize());
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t weight, input, output;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatrixLayoutCreate(&weight, CUDA_R_16BF, k, n, k));
    CHECK(cublasLtMatrixLayoutCreate(&input, CUDA_R_16BF, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&output, CUDA_R_16BF, n, m, n));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    // Reducing split-K partial sums in BF16 can change even an integer dot product.
    const uint32_t fp32_reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                              &fp32_reduction, sizeof(fp32_reduction)));
    std::array<cublasLtMatmulHeuristicResult_t, 16> candidates;
    int returned = 0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(lt, desc, weight, input, output, output, pref,
                                         candidates.size(), candidates.data(), &returned));
    const float alpha = 1.f, beta = 0.f;
    auto run = [&](const cublasLtMatmulAlgo_t &algo) {
        CHECK(cublasLtMatmul(lt, desc, &alpha, w.ptr, weight, x.ptr, input, &beta, y.ptr, output,
                             y.ptr, output, &algo, scratch.ptr, ws, nullptr));
    };
    auto correct = [&] {
        for (int sample = 0; sample < 17; sample++) {
            int row = mix(sample + 5) % m, col = mix(sample + 2) % n;
            float sum = 0;
            for (int i = 0; i < k; i++) sum += int_weight(row * k + i, 3) * int_weight(col * k + i, 17);
            __nv_bfloat16 actual;
            CHECK(cudaMemcpy(&actual, y.ptr + row * n + col, sizeof(actual), cudaMemcpyDeviceToHost));
            auto value = __bfloat162float(actual), expected = __bfloat162float(__float2bfloat16_rn(sum));
            if (value != expected) {
                std::fprintf(stderr, "GEMM %d %d %d sample %d %d returned %g expected %g\n",
                             m, n, k, row, col, value, expected);
                return false;
            }
        }
        return true;
    };
    const cublasLtMatmulAlgo_t *best = nullptr;
    float fastest = 1e30f;
    for (int i = 0; i < returned; i++) {
        if (candidates[i].state != CUBLAS_STATUS_SUCCESS) continue;
        auto &algo = candidates[i].algo;
        run(algo);
        if (!correct()) continue;
        const float ms = elapsed_ms([&]{ run(algo); }, 5);
        if (ms < fastest) { fastest = ms; best = &algo; }
    }
    if (!best) throw std::runtime_error("no verified cuBLASLt algorithm for this shape");
    measure(gpu, "bf16_lt_flops", 2ull * m * n * k, m, n, k, warm, [&]{ run(*best); });
    if (!correct()) throw std::runtime_error("post-timing GEMM check failed");
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatmulDescDestroy(desc));
    CHECK(cublasLtMatrixLayoutDestroy(weight));
    CHECK(cublasLtMatrixLayoutDestroy(input));
    CHECK(cublasLtMatrixLayoutDestroy(output));
}

static void card(int gpu) {
    CHECK(cudaSetDevice(gpu));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, gpu));
    if (prop.major != 8 || prop.minor != 0 || prop.multiProcessorCount != 74)
        throw std::runtime_error("unexpected SM configuration for VM131");
    memory(gpu, prop.multiProcessorCount);
    cublasLtHandle_t lt;
    CHECK(cublasLtCreate(&lt));
    gemm(gpu, lt, 8192, 8192, 8192, 15.);
    for (int m : {1, 6, 64, 512, 1536, 3072}) {
        for (const auto &nk : std::vector<std::array<int, 2>>{
                {8192,1024}, {16384,1024}, {8192,3072}, {16384,3072}, {3072,8192}, {3072,16384},
                {14336,512}, {28672,512}, {1536,3072}, {3072,1536}, {1536,1536}}) {
            gemm(gpu, lt, m, nk[0], nk[1], .12);
        }
    }
    CHECK(cublasLtDestroy(lt));
    std::printf("{\"gpu\":%d,\"validated\":true}\n", gpu);
}

static void peer_copy(int src, int dst) {
    int can = 0;
    CHECK(cudaDeviceCanAccessPeer(&can, src, dst));
    if (!can) {
        std::printf("{\"gpu\":%d,\"peer\":%d,\"accessible\":false}\n", src, dst);
        return;
    }
    constexpr int bytes = 64 << 20;
    CHECK(cudaSetDevice(dst));
    Buffer<uint32_t> b(bytes / 4);
    CHECK(cudaSetDevice(src));
    CHECK(cudaDeviceEnablePeerAccess(dst, 0));
    Buffer<uint32_t> a(bytes / 4);
    fill_words<<<512,256>>>(a.ptr, bytes / 4);
    CHECK(cudaDeviceSynchronize());
    for (int size : {20480, bytes}) {
        measure(src, "peer_to_" + std::to_string(dst) + "_bytes", size, 0, 0, 0, .25, [&] {
            CHECK(cudaMemcpyPeerAsync(b.ptr, dst, a.ptr, src, size));
        });
        CHECK(cudaSetDevice(dst));
        verify_word(b.ptr, size / 4 - 1);
        CHECK(cudaSetDevice(src));
    }
    CHECK(cudaDeviceDisablePeerAccess(dst));
}

int main(int argc, char **argv) {
    if (argc != 2 || std::strcmp(argv[1], "--execute")) {
        std::puts("Dry run. Pass --execute inside the exclusive VM131 window.");
        return argc == 1 ? 0 : 2;
    }
    try {
        card(0);
        card(1);
        peer_copy(0, 1);
        peer_copy(1, 0);
        std::puts("{\"calibration_complete\":true}");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
