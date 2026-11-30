"""Execute the CUDA align body on CPU with cooperative-block intrinsic shims.

This checks integer layout and synchronization structure, not CUDA code generation,
GPU memory ordering, occupancy, or timing. The native device hook remains required.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

HOST = r'''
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
unsigned atomicAdd(uint32_t* p, unsigned x) {
    return std::atomic_ref<uint32_t>(*p).fetch_add(x);
}
int __popc(unsigned x) { return std::popcount(x); }
int __ffs(unsigned x) { return std::countr_zero(x) + 1; }
unsigned __match_any_sync(unsigned mask, int value) {
    assert(mask == 0xffffffff);
    exchange[threadIdx.x] = value;
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    unsigned peers = 0;
    for (int lane = 0; lane < 32; ++lane)
        if (exchange[threadIdx.x / 32 * 32 + lane] == value) peers |= 1u << lane;
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    return peers;
}
int __shfl_up_sync(unsigned mask, int value, int delta) {
    assert(mask == 0xffffffff);
    exchange[threadIdx.x] = value;
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    int result = threadIdx.x % 32 >= delta ? exchange[threadIdx.x - delta] : value;
    warp_barriers[threadIdx.x / 32].arrive_and_wait();
    return result;
}
#include "align_kernel.inc"
int main() {
    constexpr int capacity = 800 + 512 * 7, poison = -777;
    std::mt19937 rng(20261105);
    int cases = 0;
    for (int tokens : {1, 3, 5, 25, 26, 40, 51, 52, 79, 80}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            const int pairs = tokens * 10;
            std::vector<int> ids(pairs), sorted(capacity, poison), experts(capacity / 8, poison);
            for (int p = 0; p < pairs; ++p) {
                ids[p] = pattern == 0 ? rng() % 512 : pattern == 1 ? 511 :
                         pattern == 2 ? p % 2 : pattern == 3 ? p / 32 :
                         pattern == 4 ? (p % 7 < 4 ? std::array{-1, 512, 70000, -5}[p % 7] : (p * 37) % 512) : -1;
            }
            std::array<std::vector<int>, 512> by_expert;
            for (int p = 0; p < pairs; ++p)
                if (ids[p] >= 0 && ids[p] < 512) by_expert[ids[p]].push_back(p);
            std::vector<int> expected_sorted, expected_experts;
            for (int e = 0; e < 512; ++e) {
                for (int p : by_expert[e]) expected_sorted.push_back(p);
                const int blocks = (by_expert[e].size() + 7) / 8;
                expected_sorted.resize(expected_sorted.size() + blocks * 8 - by_expert[e].size(), pairs);
                for (int b = 0; b < blocks; ++b) expected_experts.push_back(e);
            }
            int total = poison;
            std::vector<std::thread> threads;
            for (int t = 0; t < 256; ++t) threads.emplace_back([&, t] {
                threadIdx.x = t;
                marlin_moe_align8_warp(ids.data(), sorted.data(), experts.data(), &total,
                                      tokens, capacity, capacity / 8);
            });
            for (auto& thread : threads) thread.join();
            assert(total == static_cast<int>(expected_sorted.size()));
            assert(std::equal(expected_sorted.begin(), expected_sorted.end(), sorted.begin()));
            assert(std::equal(expected_experts.begin(), expected_experts.end(), experts.begin()));
            assert(std::all_of(sorted.begin() + total, sorted.end(), [](int x) { return x == poison; }));
            assert(std::all_of(experts.begin() + total / 8, experts.end(), [](int x) { return x == poison; }));
            ++cases;
        }
    }
    constexpr int capacity256 = 2560 + 512 * 7;
    for (int tokens : {1, 5, 80, 81, 128, 160, 255, 256}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            const int pairs = tokens * 10;
            std::vector<int> ids(pairs), sorted(capacity256, poison), experts(capacity256 / 8, poison);
            for (int p = 0; p < pairs; ++p) {
                ids[p] = pattern == 0 ? rng() % 512 : pattern == 1 ? 511 :
                         pattern == 2 ? p % 4 : pattern == 3 ? (p / 32) % 512 :
                         pattern == 4 ? (p % 7 < 4 ? std::array{-1, 512, 70000, -5}[p % 7] : (p * 37) % 512) : -1;
            }
            std::array<std::vector<int>, 512> by_expert;
            for (int p = 0; p < pairs; ++p)
                if (ids[p] >= 0 && ids[p] < 512) by_expert[ids[p]].push_back(p);
            std::vector<int> expected_sorted, expected_experts;
            for (int e = 0; e < 512; ++e) {
                for (int p : by_expert[e]) expected_sorted.push_back(p);
                const int blocks = (by_expert[e].size() + 7) / 8;
                expected_sorted.resize(expected_sorted.size() + blocks * 8 - by_expert[e].size(), pairs);
                for (int b = 0; b < blocks; ++b) expected_experts.push_back(e);
            }
            int total = poison;
            std::vector<std::thread> threads;
            for (int t = 0; t < 256; ++t) threads.emplace_back([&, t] {
                threadIdx.x = t;
                marlin_moe_align8_chunk256(ids.data(), sorted.data(), experts.data(), &total,
                                           tokens, capacity256, capacity256 / 8);
            });
            for (auto& thread : threads) thread.join();
            assert(total == static_cast<int>(expected_sorted.size()));
            assert(std::equal(expected_sorted.begin(), expected_sorted.end(), sorted.begin()));
            assert(std::equal(expected_experts.begin(), expected_experts.end(), experts.begin()));
            assert(std::all_of(sorted.begin() + total, sorted.end(), [](int x) { return x == poison; }));
            assert(std::all_of(experts.begin() + total / 8, experts.end(), [](int x) { return x == poison; }));
            ++cases;
        }
    }
    std::cout << "PASS " << cases << " stable align layouts\n";
}
'''


@unittest.skipUnless(shutil.which("g++"), "g++ is needed for the CPU CUDA-body check")
class MarlinAlignmentTest(unittest.TestCase):
    def test_warp_kernel_body_preserves_every_read_element(self):
        source = (ROOT / "kernels/marlin_moe/repack.cu").read_text()
        start = source.index('extern "C" __global__ void marlin_moe_align8_warp(')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "align_kernel.inc").write_text(source[start:])
            (root / "check.cpp").write_text(HOST)
            compiled = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-pthread", str(root / "check.cpp"), "-o", str(root / "check")],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run([str(root / "check")], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.strip(), "PASS 108 stable align layouts")

    def test_router_cuda_align_chunk256_matches_repack_source(self):
        repack = (ROOT / "kernels/marlin_moe/repack.cu").read_text()
        router = (ROOT / "kernels/router_cuda/router_top10.cu").read_text()
        marker = 'extern "C" __global__ void marlin_moe_align8_chunk256('
        repack_fn = repack[repack.index(marker):]
        start = router.index(marker)
        self.assertEqual(repack_fn, router[start : start + len(repack_fn)])
