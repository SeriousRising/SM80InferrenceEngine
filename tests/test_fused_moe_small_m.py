"""CPU execution of the CUDA schedule with simulated MMA and synchronous copies.

The arithmetic and index code is the shipped CUDA body. Intrinsic shims do
not certify native MMA layout, cp.async ordering, occupancy, or device speed.
"""
from pathlib import Path
from contextlib import redirect_stdout
import io
import shutil
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class DeviceReportingTest(unittest.TestCase):
    def test_comparisons_keep_tolerance_and_reject_nonfinite_or_trivial_values(self):
        from tools import test_marlin_moe as device

        class Tensor(np.ndarray):
            def float(self):
                return self.astype(np.float32)

            def abs(self):
                return np.abs(self)

            def numel(self):
                return self.size

        checks = device.DeviceChecks()
        reference = np.array([1.0], dtype=np.float32).view(Tensor)
        torch = SimpleNamespace(isfinite=np.isfinite, count_nonzero=np.count_nonzero)
        with patch.object(device, "torch", torch, create=True), redirect_stdout(io.StringIO()):
            device.check_close(checks, "within tolerance", reference + 0.039, reference)
            for label, actual in (("outside tolerance", reference + 0.041),
                                  ("NaN", reference * np.nan), ("zero", reference * 0)):
                device.check_close(checks, label, actual, reference)
            device.check_close(checks, "different contract", reference + 1, reference, required=False)
        self.assertEqual(len(checks.failures), 3)
        self.assertIn("failing=1/1", checks.failures[0])
        self.assertIn("non-finite", checks.failures[1])
        self.assertIn("trivial", checks.failures[2])
        with self.assertRaisesRegex(AssertionError, "3 device checks failed"):
            checks.finish()

    def test_failures_preserve_all_shapes_and_a_nonzero_verdict(self):
        from tools.test_marlin_moe import DeviceChecks

        checks = DeviceChecks()
        visited = []
        output = io.StringIO()
        with redirect_stdout(output):
            for m in range(1, 6):
                with checks.case(f"M={m}"):
                    with checks.case(f"M={m} projection"):
                        if m in (1, 3):
                            raise AssertionError("wrong projection")
                    visited.append(m)
                    if m == 2:
                        raise AssertionError("repeat bits differ")
        self.assertEqual(visited, [1, 2, 3, 4, 5])
        self.assertEqual(len(checks.failures), 3)
        self.assertIn("FAIL M=3 projection", output.getvalue())
        with self.assertRaisesRegex(AssertionError, "3 device checks failed"):
            checks.finish()

    def test_different_contract_is_reported_without_weakening_required_checks(self):
        from tools.test_marlin_moe import DeviceChecks

        checks = DeviceChecks()
        output = io.StringIO()
        with redirect_stdout(output):
            with checks.case("Marlin chain/Triton", required=False):
                raise AssertionError("2038/25600")
        self.assertIn("DIAGNOSTIC FAIL Marlin chain/Triton", output.getvalue())
        checks.finish()
        with redirect_stdout(output):
            with checks.case("same-input W2/Triton"):
                raise AssertionError("bad W2")
        with self.assertRaisesRegex(AssertionError, "same-input W2/Triton"):
            checks.finish()


HEADER = r'''
#pragma once
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#define __align__(x) __attribute__((aligned(x)))
#define __host__
#define __device__
#define __global__
#define __shared__ static
#define __launch_bounds__(...)
struct Index { int x, y; };
thread_local Index threadIdx;
Index blockIdx{0, 0}, blockDim{128, 1};
struct __nv_bfloat16 { uint16_t bits; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
using __half = _Float16;
struct __half2 { __half x, y; };
struct float2 { float x, y; };
__half __ushort_as_half(uint16_t x) { return std::bit_cast<__half>(x); }
__half2 __halves2half2(__half x, __half y) { return {x, y}; }
__half2 __hmul2(__half2 a, __half2 b) { return {__half(a.x*b.x), __half(a.y*b.y)}; }
float2 __half22float2(__half2 x) { return {float(x.x), float(x.y)}; }
__nv_bfloat16 __float2bfloat16_rn(float x) {
    uint32_t b = std::bit_cast<uint32_t>(x);
    b += 0x7fff + ((b >> 16) & 1);
    return {uint16_t(b >> 16)};
}
__nv_bfloat16 __float2bfloat16(float x) { return __float2bfloat16_rn(x); }
float __bfloat162float(__nv_bfloat16 x) { return std::bit_cast<float>(uint32_t(x.bits) << 16); }
__nv_bfloat162 __floats2bfloat162_rn(float x, float y) {
    return {__float2bfloat16_rn(x), __float2bfloat16_rn(y)};
}
__nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return __floats2bfloat162_rn(__bfloat162float(a.x)*__bfloat162float(b.x),
                               __bfloat162float(a.y)*__bfloat162float(b.y));
}
std::barrier block_barrier(128);
void __syncthreads() { block_barrier.arrive_and_wait(); }
void __trap() { std::abort(); }
std::barrier<> warp_barriers[] = {std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
uint32_t av[128][4], bv[128][2];
float bf(uint32_t pair, int half) {
    return std::bit_cast<float>(uint32_t(uint16_t(pair >> (half * 16))) << 16);
}
void simulate_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int tid = threadIdx.x, lane = tid % 32, base = tid / 32 * 32;
    std::copy(a, a+4, av[tid]); bv[tid][0] = b0; bv[tid][1] = b1;
    warp_barriers[tid / 32].arrive_and_wait();
    for (int i = 0; i < 4; ++i) {
        const int row = lane / 4 + i / 2 * 8, col = lane % 4 * 2 + i % 2;
        for (int k = 0; k < 16; ++k) {
            const float x = bf(av[base + row % 8 * 4 + k % 8 / 2][row / 8 + k / 8 * 2], k % 2);
            const float w = bf(bv[base + col * 4 + k % 8 / 2][k / 8], k % 2);
            c[i] = std::fma(x, w, c[i]);
        }
    }
    warp_barriers[tid / 32].arrive_and_wait();
}
'''

MAIN = r'''
float fp4(int x) {
    constexpr float values[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return x & 8 ? -values[x & 7] : values[x];
}
int main(int argc, char**) {
    if (argc > 1) {
        std::array<int,8> sorted{0,1,2,3,4,5,10,10};
        int expert=0, padded=8;
        std::vector<__nv_bfloat16> input(2560), output(10*640);
        std::vector<uint32_t> weight(1280*2560/8);
        std::vector<uint8_t> scales(1280*2560/16);
        float global=0;
        std::array<float,10> routing{};
        std::vector<std::thread> workers;
        for (int tid=0; tid<128; ++tid) workers.emplace_back([&,tid] {
            threadIdx={tid,0};
            marlin_decode_w13(input.data(),weight.data(),scales.data(),&global,
                sorted.data(),&expert,&padded,routing.data(),output.data(),1);
        });
        for (auto& worker:workers) worker.join();
        return 0;
    }
    std::mt19937 rng(20261105);
    // Check the production inverse permutation against the independent repack mapping.
    for (int k = 0; k < 2560; ++k) for (int n = 0; n < 1280; ++n) {
        int tile = sm80_decode::word_index(k/16, n/64, (n%8)*4+(k%8)/2, n%64/16, 1280);
        int nib = sm80_decode::nibble_index(k, n);
        int l = tile % 128 / 4, w = tile % 4;
        int decoded_n = n/64*64 + w*16 + l/4 + (nib%4/2)*8;
        int decoded_k = k/16*16 + l%4*2 + (nib/4) + (nib%2)*8;
        assert(decoded_n == n && decoded_k == k);
    }
    for (int n=0; n<64; ++n) {
        int i = sm80_decode::scale_index(0, n, 64);
        int p = (i&~3) + std::array{0,2,1,3}[i%4];
        assert(p/8 + 8*(p%8) == n);
    }
    for (int s=0; s<=246; ++s) {
        if (s != 0 && s < 128) continue; // Preprocessing clamps encoded half scales below 2 to zero.
        const float scale=float(__ushort_as_half(uint16_t(s)<<7))/128.f;
        for (int x=0; x<16; ++x) for (int y=0; y<16; ++y) {
            const uint32_t actual=sm80_decode::scaled_pair((uint32_t(x)<<12)|(uint32_t(y)<<28), s<<7);
            assert(bf(actual,0)==fp4(x)*scale && bf(actual,1)==fp4(y)*scale);
            assert(actual==sm80_decode::legacy_scaled_pair((uint32_t(x)<<12)|(uint32_t(y)<<28), s<<7));
        }
    }
    for (int warp=0; warp<4; ++warp) {
        std::array<bool,32> banks{};
        for (int lane=0; lane<32; ++lane) {
            const int wi=warp*32+lane/16*16+lane%4*4+lane/4%4;
            assert(!banks[wi%32]); banks[wi%32]=true;
            for (int half=0; half<2; ++half) {
                const int n=lane/4%4*16+warp*2+lane/16+half*8;
                assert(wi==sm80_decode::word_index(0,0,(n%8)*4+lane%4,n/16,64));
            }
        }
    }
    for (bool gate : {true, false}) for (int m=1; m<=5; ++m) {
        const int K = gate ? 2560 : 640, N = gate ? 1280 : 2560;
        std::vector<uint32_t> weight(N*K/8);
        std::vector<uint8_t> scales(N*K/16);
        std::vector<float> dense(N*K);
        std::vector<__nv_bfloat16> input((gate ? m : m*10)*K), output(m*10*(gate ? 640 : 2560));
        for (auto& x: input) x=__float2bfloat16_rn(float(int(rng()%33)-16)/32);
        for (int n=0; n<N; ++n) for (int k16=0; k16<K/16; ++k16) {
            uint8_t s=0x90+rng()%8;
            scales[sm80_decode::scale_index(k16,n,N)] = s;
            float scale = float(__ushort_as_half(uint16_t(s)<<7))/128.f;
            for (int t=0; t<16; ++t) {
                int k=k16*16+t, q=rng()%16;
                dense[n*K+k]=fp4(q)*scale;
                int index=sm80_decode::word_index(k16,n/64,(n%8)*4+(k%8)/2,n%64/16,N);
                weight[index] |= uint32_t(q) << (4*sm80_decode::nibble_index(k,n));
            }
        }
        std::array<int,8> sorted; sorted.fill(m*10);
        // Five shared rows in non-consecutive pair slots, including the last token/rank.
        for (int row=0; row<m; ++row) sorted[row]=row*10+9;
        int expert=0, padded=8;
        float global=0.25f*0x1p119f;
        std::vector<float> routing(m*10);
        for (int i=0; i<m*10; ++i) routing[i]=.05f + .001f*i;
        for (int tile: gate ? std::vector{0,9} : std::vector{0,39}) {
            blockIdx.x=tile;
            for (auto& v: output) v=__float2bfloat16_rn(NAN);
            std::vector<std::thread> workers;
            for (int tid=0; tid<128; ++tid) workers.emplace_back([&,tid] {
                threadIdx={tid,0};
                if (gate) marlin_decode_w13(input.data(),weight.data(),scales.data(),&global,
                    sorted.data(),&expert,&padded,routing.data(),output.data(),m);
                else marlin_decode_w2(input.data(),weight.data(),scales.data(),&global,
                    sorted.data(),&expert,&padded,routing.data(),output.data(),m);
            });
            for (auto& worker:workers) worker.join();
            float maximum=0;
            for (int row=0; row<m; ++row) for (int n=tile*64; n<(tile+1)*64; ++n) {
                const int pair=sorted[row], src=gate ? pair/10 : pair;
                float sums[2]={};
                for (int p=0;p<(gate?2:1);++p) for (int k=0;k<K;++k)
                    sums[p]=std::fma(__bfloat162float(input[src*K+k]),dense[(n+p*640)*K+k],sums[p]);
                float expected;
                if (gate) {
                    const float g=__bfloat162float(__float2bfloat16_rn(sums[0]*.25f));
                    const float u=__bfloat162float(__float2bfloat16_rn(sums[1]*.25f));
                    expected=(g/(1.f+std::exp(-g)))*u;
                } else expected=sums[0]*__bfloat162float(__float2bfloat16_rn(routing[pair]*.25f));
                expected=__bfloat162float(__float2bfloat16_rn(expected));
                const float actual=__bfloat162float(output[pair*(gate?640:2560)+n]);
                assert(std::isfinite(actual) && actual==expected);
                maximum=std::max(maximum,std::abs(actual));
            }
            assert(maximum>0);
        }
        std::cout << "PASS M=" << m << " gate=" << gate << std::endl;
    }
}
'''


class FusedMoeCpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("g++"):
            raise unittest.SkipTest("requires g++ for CUDA body simulation")
        source = (ROOT / "kernels/marlin_moe/decode.cu").read_text()
        start = source.index("__device__ inline void copy16")
        end = source.index("__device__ inline uint32_t scaled_pair")
        source = source[:start] + "void copy16(void* t, const void* s, bool valid = true, bool = true) { if (valid) std::memcpy(t,s,16); else std::memset(t,0,16); }\n" + source[end:]
        start = source.index("__device__ inline void mma")
        end = source.index("template <bool gate_up>")
        source = source[:start] + "void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) { simulate_mma(c,a,b0,b1); }\n" + source[end:]
        for instruction in ("cp.async.commit_group;", "cp.async.wait_group 1;", "cp.async.wait_group 0;"):
            source = source.replace(f'asm volatile("{instruction}");', "")
        reference = (ROOT / "kernels/marlin_moe/decode_dequant_test.cu").read_text()
        reference = reference[reference.index("namespace sm80_decode {"):reference.index('extern "C"')]
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        (root / "cuda_bf16.h").write_text(HEADER)
        (root / "cuda_fp16.h").write_text('#include "cuda_bf16.h"\n')
        (root / "test.cpp").write_text(source + reference + MAIN)
        cls.exe = root / "check"
        compiled = subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-pthread",
                        f"-I{root}", f"-I{ROOT / 'kernels/marlin_moe'}", str(root / "test.cpp"),
                        "-o", str(cls.exe)], capture_output=True, text=True)
        if compiled.returncode:
            raise AssertionError(compiled.stderr)

    def test_native_schedule_against_modelopt(self):
        result = subprocess.run([str(self.exe)], capture_output=True, text=True, timeout=240)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count("PASS M="), 10)

    def test_sixth_expert_pair_aborts(self):
        result = subprocess.run([str(self.exe), "sixth-pair"], capture_output=True, text=True, timeout=240)
        self.assertEqual(result.returncode, -signal.SIGABRT, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
