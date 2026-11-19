// CUDA-event measurements for the two GPU pipeline ranks. Build with
// nvcc -O3 -arch=sm_80 tools/bench_cmp170.cu -lcublas -o bench-cmp170
// Run ./bench-cmp170 --execute on the two idle cards to collect samples.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t result, const char* expression) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expression, cudaGetErrorString(result));
        std::exit(1);
    }
}
static void check(cublasStatus_t result, const char* expression) {
    if (result != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: cuBLAS error %d\n", expression, int(result));
        std::exit(1);
    }
}
#define CHECK(op) check((op), #op)

template<typename Operation>
static void measure(const char* name, int source, int dest, size_t bytes, int m, int n, int k,
                    int repetitions, cudaStream_t stream, Operation operation) {
    for (int i = 0; i < 4; ++i) operation();
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int sample = 0; sample < 7; ++sample) {
        CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < repetitions; ++i) operation();
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float elapsed;
        CHECK(cudaEventElapsedTime(&elapsed, start, end));
        std::printf("{\"op\":\"%s\",\"src\":%d,\"dst\":%d,\"bytes\":%zu,"
                    "\"m\":%d,\"n\":%d,\"k\":%d,\"sample\":%d,\"repetitions\":%d,\"ms\":%.8g}\n",
                    name, source, dest, bytes, m, n, k, sample, repetitions, elapsed / repetitions);
        std::fflush(stdout);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

static constexpr size_t capacity = 256ull << 20;
struct Buffers {
    unsigned char *input, *output;
    cudaStream_t stream;
};
static void same_byte(unsigned char* buffer, size_t size, unsigned char expected) {
    unsigned char first = 0, last = 0;
    CHECK(cudaMemcpy(&first, buffer, 1, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&last, buffer + size - 1, 1, cudaMemcpyDeviceToHost));
    if (first != expected || last != expected) {
        std::fprintf(stderr, "copy verification failed at size %zu\n", size);
        std::exit(1);
    }
}
__global__ void fill_one(uint16_t* buffer, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += size_t(blockDim.x) * gridDim.x) buffer[i] = 0x3f80;
}
static void gemm(int gpu, int m, int n, int k, cudaStream_t stream, cublasHandle_t handle) {
    uint16_t *a, *b, *c;
    CHECK(cudaMalloc(&a, size_t(m) * k * 2));
    CHECK(cudaMalloc(&b, size_t(k) * n * 2));
    CHECK(cudaMalloc(&c, size_t(m) * n * 2));
    fill_one<<<2048, 256, 0, stream>>>(a, size_t(m) * k);
    fill_one<<<2048, 256, 0, stream>>>(b, size_t(n) * k);
    CHECK(cudaGetLastError());
    const float alpha = 1, beta = 0;
    // Column-major [N,K] x [K,M] is the row-major serving projection [M,K] x [N,K]^T.
    auto multiply = [&] {
        CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                           &alpha, b, CUDA_R_16BF, k, a, CUDA_R_16BF, k,
                           &beta, c, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    measure("bf16_gemm", gpu, gpu, 0, m, n, k, 8, stream, multiply);
    for (size_t index : {size_t(0), size_t(m) * n - 1}) {
        uint16_t bits;
        CHECK(cudaMemcpy(&bits, c + index, 2, cudaMemcpyDeviceToHost));
        uint32_t fpbits = uint32_t(bits) << 16;
        float output;
        std::memcpy(&output, &fpbits, 4);
        if (output != float(k)) {
            std::fprintf(stderr, "GEMM result %.6g, expected %d\n", output, k);
            std::exit(1);
        }
    }
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
}
int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::strcmp(argv[1], "--help") == 0)) {
        std::puts("Dry run. Use --execute to measure pinned host transfers, local and peer copies, "
                  "and BF16 GEMMs on two GPUs.");
        return 0;
    }
    if (argc != 2 || std::strcmp(argv[1], "--execute") != 0) {
        std::fprintf(stderr, "Usage: %s [--execute]\n", argv[0]);
        return 2;
    }
    int devices;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 2) {
        std::fprintf(stderr, "expected the two pipeline devices, found %d\n", devices);
        return 1;
    }
    unsigned char* host;
    CHECK(cudaMallocHost(&host, capacity));
    std::memset(host, 0x4d, capacity);
    Buffers data[2];
    for (int gpu = 0; gpu < devices; ++gpu) {
        CHECK(cudaSetDevice(gpu));
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, gpu));
        std::printf("{\"op\":\"properties\",\"gpu\":%d,\"sm\":%d,\"cc\":%d,"
                    "\"bus_bits\":%d,\"l2_bytes\":%d,\"vram_bytes\":%zu,"
                    "\"async_engines\":%d,\"memory_clock_khz\":%d}\n",
                    gpu, prop.multiProcessorCount, prop.major * 10 + prop.minor, prop.memoryBusWidth,
                    prop.l2CacheSize, prop.totalGlobalMem, prop.asyncEngineCount, prop.memoryClockRate);
        auto& d = data[gpu];
        CHECK(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
        CHECK(cudaMalloc(&d.input, capacity));
        CHECK(cudaMalloc(&d.output, capacity));
        CHECK(cudaMemset(d.input, 0xa0 + gpu, capacity));
        CHECK(cudaMemset(d.output, 0, capacity));
        CHECK(cudaDeviceSynchronize());
        int peer;
        CHECK(cudaDeviceCanAccessPeer(&peer, gpu, 1 - gpu));
        std::printf("{\"op\":\"peer_access\",\"src\":%d,\"dst\":%d,\"supported\":%d}\n",
                    gpu, 1 - gpu, peer);
        if (!peer) return 1;
        CHECK(cudaDeviceEnablePeerAccess(1 - gpu, 0));
    }
    for (int gpu = 0; gpu < devices; ++gpu) {
        CHECK(cudaSetDevice(gpu));
        auto& d = data[gpu];
        for (size_t size : {size_t(20480), size_t(1638400), capacity}) {
            const int reps = size == capacity ? 4 : 48;
            std::memset(host, 0x4d, size);
            measure("pinned_h2d", -1, gpu, size, 0, 0, 0, reps, d.stream, [&] {
                CHECK(cudaMemcpyAsync(d.output, host, size, cudaMemcpyHostToDevice, d.stream));
            });
            same_byte(d.output, size, 0x4d);
            measure("pinned_d2h", gpu, -1, size, 0, 0, 0, reps, d.stream, [&] {
                CHECK(cudaMemcpyAsync(host, d.input, size, cudaMemcpyDeviceToHost, d.stream));
            });
            if (host[0] != 0xa0 + gpu || host[size - 1] != 0xa0 + gpu) return 1;
            measure("d2d_copy", gpu, gpu, size, 0, 0, 0, reps, d.stream, [&] {
                CHECK(cudaMemcpyAsync(d.output, d.input, size, cudaMemcpyDeviceToDevice, d.stream));
            });
            same_byte(d.output, size, 0xa0 + gpu);
            measure("peer_copy", gpu, 1 - gpu, size, 0, 0, 0, reps, d.stream, [&] {
                CHECK(cudaMemcpyPeerAsync(data[1-gpu].output, 1-gpu, d.input, gpu, size, d.stream));
            });
            CHECK(cudaSetDevice(1-gpu));
            auto& receiver = data[1-gpu];
            same_byte(receiver.output, size, 0xa0 + gpu);
            CHECK(cudaMemsetAsync(receiver.output, 0, size, receiver.stream));
            // The native PP path submits the peer copy on the receiving rank's stream.
            measure("peer_copy_on_receiver", gpu, 1-gpu, size, 0, 0, 0, reps, receiver.stream, [&] {
                CHECK(cudaMemcpyPeerAsync(receiver.output, 1-gpu, d.input, gpu, size, receiver.stream));
            });
            same_byte(receiver.output, size, 0xa0 + gpu);
            CHECK(cudaSetDevice(gpu));
        }
        cublasHandle_t handle;
        CHECK(cublasCreate(&handle));
        CHECK(cublasSetStream(handle, d.stream));
        gemm(gpu, 4096, 4096, 4096, d.stream, handle);
        for (int m : {1, 5, 80}) gemm(gpu, m, 248320, 2560, d.stream, handle);
        CHECK(cublasDestroy(handle));
    }
    for (int gpu = 0; gpu < devices; ++gpu) {
        CHECK(cudaSetDevice(gpu));
        CHECK(cudaFree(data[gpu].input));
        CHECK(cudaFree(data[gpu].output));
        CHECK(cudaStreamDestroy(data[gpu].stream));
    }
    CHECK(cudaFreeHost(host));
    std::puts("{\"op\":\"complete\",\"errors\":0}");
}
