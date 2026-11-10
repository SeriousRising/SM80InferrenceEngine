// CPU stand-ins for the CUDA intrinsics an align kernel may use. One std::thread plays one GPU
// thread of a single 256-thread block; `threadIdx.x` is thread-local. Include this, then include
// the kernel text, then start 256 threads that each set threadIdx.x and call the kernel.
//
// Contract of the stand-ins (the hidden check uses this same file):
// - Every thread must reach every __syncthreads() and every *_sync warp call, in the same order.
//   A thread that returns early deadlocks the rest. Warp calls must use mask 0xffffffff.
// - It checks integer layout and synchronization structure. It says nothing about CUDA code
//   generation, memory ordering on the device, occupancy or time.
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
#define __global__
#define __shared__ static
#define __device__
#define __forceinline__ inline
struct Index { int x; };
thread_local Index threadIdx;
Index blockDim{256};
void __trap() { std::abort(); }
std::barrier block_barrier(256);
std::barrier<> warp_barriers[] = {
    std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
    std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
std::array<int, 256> exchange;
void __syncthreads() { block_barrier.arrive_and_wait(); }
void __syncwarp(unsigned mask = 0xffffffff) {
    assert(mask == 0xffffffff);
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
}
unsigned atomicAdd(uint32_t* p, unsigned x) { return std::atomic_ref<uint32_t>(*p).fetch_add(x); }
int atomicAdd(int* p, int x) { return std::atomic_ref<int>(*p).fetch_add(x); }
int atomicMax(int* p, int x) {
    std::atomic_ref<int> a(*p);
    int old = a.load();
    while (old < x && !a.compare_exchange_weak(old, x)) {}
    return old;
}
int atomicMin(int* p, int x) {
    std::atomic_ref<int> a(*p);
    int old = a.load();
    while (old > x && !a.compare_exchange_weak(old, x)) {}
    return old;
}
int __popc(unsigned x) { return std::popcount(x); }
int __ffs(unsigned x) { return x ? std::countr_zero(x) + 1 : 0; }
int __clz(int x) { return std::countl_zero(static_cast<unsigned>(x)); }
// Every lane publishes its value, the warp meets, every lane reads, the warp meets again.
template <typename Read>
auto warp_exchange(unsigned mask, int value, Read read) {
    assert(mask == 0xffffffff);
    exchange[threadIdx.x] = value;
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    auto result = read(threadIdx.x / 32 * 32, threadIdx.x % 32);
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    return result;
}
unsigned __match_any_sync(unsigned mask, int value) {
    return warp_exchange(mask, value, [&](int first, int) {
        unsigned peers = 0;
        for (int lane = 0; lane < 32; ++lane)
            if (exchange[first + lane] == value) peers |= 1u << lane;
        return peers;
    });
}
unsigned __ballot_sync(unsigned mask, int predicate) {
    return warp_exchange(mask, predicate, [&](int first, int) {
        unsigned bits = 0;
        for (int lane = 0; lane < 32; ++lane)
            if (exchange[first + lane]) bits |= 1u << lane;
        return bits;
    });
}
int __shfl_sync(unsigned mask, int value, int source_lane) {
    return warp_exchange(mask, value, [&](int first, int) { return exchange[first + (source_lane & 31)]; });
}
int __shfl_up_sync(unsigned mask, int value, int delta) {
    return warp_exchange(mask, value, [&](int first, int lane) {
        return lane >= delta ? exchange[first + lane - delta] : value;
    });
}
int __shfl_down_sync(unsigned mask, int value, int delta) {
    return warp_exchange(mask, value, [&](int first, int lane) {
        return lane + delta < 32 ? exchange[first + lane + delta] : value;
    });
}
int __shfl_xor_sync(unsigned mask, int value, int lane_mask) {
    return warp_exchange(mask, value, [&](int first, int lane) { return exchange[first + ((lane ^ lane_mask) & 31)]; });
}
