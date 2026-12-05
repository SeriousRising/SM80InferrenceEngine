"""Verification, C++20 CPU parity, pack-builder, and exporter tests for Qwen4 DFlash2."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from _cuda_pack_fixtures import assert_build_dispatch, write_fake_nvcc
from tools import build_kernels, export_qwen4_dflash2, qwen4_dflash2_cuda
from tools._cuda_test_common import bf16_bits_to_f32_np, f32_to_bf16_bits_np

ROOT = Path(__file__).resolve().parents[1]
KERNEL_SOURCE = ROOT / "kernels" / "qwen4_dflash2_cuda" / "dflash2_kernels.cu"


def _bf16_ulp_distance_bits(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    def ordered(bits: np.ndarray) -> np.ndarray:
        u = np.asarray(bits, dtype=np.uint16).astype(np.int32) & 0xFFFF
        return np.where((u & 0x8000) != 0, 0x8000 - (u & 0x7FFF), 0x8000 + u)

    return np.abs(ordered(a_bits) - ordered(b_bits))


def _max_bf16_ulp(a_bits: np.ndarray, b_bits: np.ndarray) -> int:
    assert a_bits.shape == b_bits.shape
    a_f = bf16_bits_to_f32_np(a_bits)
    b_f = bf16_bits_to_f32_np(b_bits)
    assert not np.isnan(a_f).any() and not np.isnan(b_f).any(), "NaN in BF16 comparison"
    if a_bits.size == 0:
        return 0
    return int(_bf16_ulp_distance_bits(a_bits, b_bits).max())


def _sample_ptxas_clean() -> str:
    lines = ["ptxas info    : 0 bytes gmem"]
    for name, _, _, _, _, _ in qwen4_dflash2_cuda.KERNEL_CONFIGS:
        lines.append(f"ptxas info    : Compiling entry function '{name}' for 'sm_80'")
        lines.append(f"ptxas info    : Function properties for {name}")
        lines.append("    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        lines.append("ptxas info    : Used 32 registers, 128 bytes smem, 384 bytes cmem[0]")
    return "\n".join(lines) + "\n"


def _write_synthetic_checkpoint(
    model_dir: Path,
    *,
    prefix: str = "",
    nested_dflash_config: bool = True,
    include_qsa_sidecar: bool = False,
    weights_filename: str = "model.safetensors",
    config_overrides: dict | None = None,
    drop_tensor: str | None = None,
    extra_tensor: str | None = None,
    wrong_dtype_tensor: str | None = None,
    wrong_shape_tensor: str | None = None,
) -> tuple[Path, dict[str, bytes]]:
    """Write a full-shape sparse synthetic 81- or 105-tensor DFlash2 checkpoint."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if nested_dflash_config:
        cfg: dict = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen4_dflash2",
            "num_hidden_layers": 5,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 248320,
            "sliding_window": 2048,
            "is_causal": True,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "layer_types": ["sliding_attention"] * 5,
            "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
            },
        }
    else:
        cfg = {
            "num_hidden_layers": 5,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 248320,
            "sliding_window": 2048,
            "is_causal": True,
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
        }
    if config_overrides:
        for k, v in config_overrides.items():
            if nested_dflash_config and k in cfg["dflash_config"]:
                cfg["dflash_config"][k] = v
            else:
                cfg[k] = v
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    specs = export_qwen4_dflash2.expected_tensor_specs()
    if include_qsa_sidecar:
        specs.update(export_qwen4_dflash2.expected_qsa_sidecar_tensor_specs())
    header: dict[str, dict] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    markers: dict[str, tuple[int, int, bytes]] = {}
    for idx, (name, shape) in enumerate(sorted(specs.items())):
        if name == drop_tensor:
            continue
        raw_name = f"{prefix}{name}"
        t_shape = list(shape)
        dtype = "BF16"
        elem_bytes = 2
        if name == wrong_dtype_tensor:
            dtype = "F32"
            elem_bytes = 4
        if name == wrong_shape_tensor:
            t_shape = [t_shape[0] + 1, *t_shape[1:]]
        nbytes = math.prod(t_shape) * elem_bytes
        header[raw_name] = {
            "dtype": dtype,
            "shape": t_shape,
            "data_offsets": [cursor, cursor + nbytes],
        }
        stamp = struct.pack("<II", idx + 1, nbytes & 0xFFFFFFFF)
        markers[name] = (cursor, nbytes, stamp)
        cursor += nbytes

    if extra_tensor is not None:
        header[extra_tensor] = {
            "dtype": "BF16",
            "shape": [16],
            "data_offsets": [cursor, cursor + 32],
        }
        cursor += 32

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_start = 8 + len(header_bytes)
    weights_path = model_dir / weights_filename
    with weights_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.truncate(data_start + cursor)
        for _name, (rel_off, nbytes, stamp) in markers.items():
            fh.seek(data_start + rel_off)
            fh.write(stamp[: min(len(stamp), nbytes)])
            if nbytes >= 16:
                fh.seek(data_start + rel_off + nbytes - len(stamp))
                fh.write(stamp)

    return weights_path, {k: v[2] for k, v in markers.items()}


# ---------------------------------------------------------------------------
# Independent NumPy / Python reference implementations matching sglang_dflash.py
# ---------------------------------------------------------------------------

def _ref_sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def _ref_hc_combine_mean(
    streams_b_bits: np.ndarray,
    pending_block_bits: np.ndarray | None,
    pending_inj_bits: np.ndarray | None,
) -> np.ndarray:
    s = bf16_bits_to_f32_np(streams_b_bits)  # [rows, 4, 2048]
    if pending_block_bits is not None and pending_inj_bits is not None:
        b = bf16_bits_to_f32_np(pending_block_bits)[:, None, :]  # [rows, 1, 2048]
        inj = bf16_bits_to_f32_np(pending_inj_bits)  # [rows, 4]
        inj_w = np.float32(2.0) * _ref_sigmoid(inj * np.float32(0.25))
        s = bf16_bits_to_f32_np(f32_to_bf16_bits_np(s + inj_w[:, :, None] * b))
    mean = np.mean(s, axis=1, dtype=np.float32)
    return f32_to_bf16_bits_np(mean)


def _ref_rmsnorm(x_bits: np.ndarray, w_bits: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = bf16_bits_to_f32_np(x_bits).astype(np.float64)
    w = bf16_bits_to_f32_np(w_bits).astype(np.float64)
    var = np.mean(x * x, axis=-1, keepdims=True)
    y = (x / np.sqrt(var + eps)) * w
    return f32_to_bf16_bits_np(y.astype(np.float32))


def _ref_gconv(
    x_bits: np.ndarray,
    coef_bits: np.ndarray,
    base_side_bits: np.ndarray,
    side: int,
) -> np.ndarray:
    # x_bits: [B, 8, 2048], coef_bits: [B, 8, 2, 2, 128], base_side_bits: [2, 2048]
    B, S, H = x_bits.shape
    x = bf16_bits_to_f32_np(x_bits).reshape(B, S, 128, 16)
    delta = bf16_bits_to_f32_np(coef_bits)[:, :, side, :, :]  # [B, 8, 2, 128]
    base = bf16_bits_to_f32_np(base_side_bits).reshape(2, 128, 16)
    c0 = base[0][None, None, :, :] + delta[:, :, 0, :, None]
    out = c0 * x
    c1 = base[1][None, None, :, :] + delta[:, :, 1, :, None]
    shifted = np.zeros_like(x)
    shifted[:, 1:, :, :] = x[:, :-1, :, :]
    out = out + c1 * shifted
    return f32_to_bf16_bits_np(out.reshape(B, S, H))


def _ref_neox_rope_f64(x: np.ndarray, positions: np.ndarray, theta: float = 10000000.0) -> np.ndarray:
    # x: [..., 128] float64, positions: [...] int64
    D = x.shape[-1]
    half = D // 2
    inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / D)
    angles = positions[..., None].astype(np.float64) * inv_freq
    c = np.cos(angles)
    s = np.sin(angles)
    lo = x[..., :half]
    hi = x[..., half:]
    out_lo = lo * c - hi * s
    out_hi = hi * c + lo * s
    return np.concatenate([out_lo, out_hi], axis=-1)


def _ref_causal_swa_attention(
    qkv_block_bits: np.ndarray,  # [B, 8, 20, 128]
    k_ring_bits: np.ndarray,     # [num_slots, num_layers, 2048, 2, 128]
    v_ring_bits: np.ndarray,
    slots: np.ndarray,
    anchor_positions: np.ndarray,
    ctx_lens: np.ndarray,
    layer_idx: int,
) -> np.ndarray:
    B = qkv_block_bits.shape[0]
    out = np.zeros((B, 8, 16, 128), dtype=np.uint16)
    scale = 1.0 / math.sqrt(128.0)
    for b in range(B):
        slot = int(slots[b])
        anchor = int(anchor_positions[b])
        ctx_len = max(0, int(ctx_lens[b]))
        for s in range(8):
            q_pos = anchor + s
            min_ctx = max(0, max(anchor - ctx_len, q_pos - 2047))
            vis_ctx = max(0, anchor - min_ctx)
            for kv_h in range(2):
                ks = []
                vs = []
                for k_pos in range(min_ctx, anchor):
                    rp = k_pos % 2048
                    ks.append(bf16_bits_to_f32_np(k_ring_bits[slot, layer_idx, rp, kv_h]).astype(np.float64))
                    vs.append(bf16_bits_to_f32_np(v_ring_bits[slot, layer_idx, rp, kv_h]).astype(np.float64))
                for j in range(s + 1):
                    ks.append(bf16_bits_to_f32_np(qkv_block_bits[b, j, 16 + kv_h]).astype(np.float64))
                    vs.append(bf16_bits_to_f32_np(qkv_block_bits[b, j, 18 + kv_h]).astype(np.float64))
                K = np.stack(ks, axis=0)  # [T, 128]
                V = np.stack(vs, axis=0)  # [T, 128]
                for g in range(8):
                    qh = kv_h * 8 + g
                    q = bf16_bits_to_f32_np(qkv_block_bits[b, s, qh]).astype(np.float64)
                    scores = (K @ q) * scale
                    scores -= np.max(scores)
                    probs = np.exp(scores)
                    probs /= np.sum(probs)
                    vec = probs @ V
                    out[b, s, qh] = f32_to_bf16_bits_np(vec.astype(np.float32))
    return out


def _ref_selector_walk_full_lattice(
    pred_cb_bits: np.ndarray,   # [V, 256]
    succ_cb_bits: np.ndarray,   # [V, 256]
    hp_bits: np.ndarray,        # [B, 7, 256]
    anchors: np.ndarray,        # [B]
    cand_ids: np.ndarray,       # [B, 7, 16]
    unary_vals: np.ndarray,     # [B, 7, 16]
    uniforms: np.ndarray,       # [B, 7]
    temperatures: np.ndarray,   # [B]
    greedy_mask: np.ndarray,    # [B]
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of sglang_dflash.py CandidateSelector.build_lattice + sample_path."""
    B, STEPS, TOPK = cand_ids.shape
    pred_cb = bf16_bits_to_f32_np(pred_cb_bits).astype(np.float64)
    succ_cb = bf16_bits_to_f32_np(succ_cb_bits).astype(np.float64)
    hp = bf16_bits_to_f32_np(hp_bits).astype(np.float64)

    # Full lattice [B, 7, 16, 16] matching _score_edges
    pred_ids = np.concatenate(
        [np.broadcast_to(anchors[:, None, None], (B, 1, TOPK)), cand_ids[:, :-1, :]],
        axis=1,
    )
    preds = pred_cb[pred_ids]         # [B, 7, 16, 256]
    keys = succ_cb[cand_ids]          # [B, 7, 16, 256]
    scores = unary_vals[:, :, None, :].astype(np.float64) + np.einsum(
        "blpr,blcr->blpc", preds * hp[:, :, None, :], keys
    )

    tokens = np.zeros((B, STEPS), dtype=np.int32)
    q_rows = np.zeros((B, STEPS, TOPK), dtype=np.float32)

    for b in range(B):
        is_greedy = bool(greedy_mask[b] != 0) or float(temperatures[b]) <= 0.0
        temp = float(temperatures[b]) if not is_greedy else 1.0

        def _step_select(row_scores: np.ndarray, u: float) -> tuple[int, np.ndarray]:
            if is_greedy:
                idx = int(np.argmax(row_scores))
                q = np.zeros(TOPK, dtype=np.float32)
                q[idx] = 1.0
                return idx, q
            scaled = row_scores / temp
            scaled = scaled - np.max(scaled)
            probs = np.exp(scaled)
            probs = (probs / np.sum(probs)).astype(np.float32)
            cdf = np.cumsum(probs, dtype=np.float64)
            idx = min(int(np.sum(u >= cdf)), TOPK - 1)
            return idx, probs

        idx, q0 = _step_select(scores[b, 0, 0], float(uniforms[b, 0]))
        tokens[b, 0] = cand_ids[b, 0, idx]
        q_rows[b, 0] = q0
        for s in range(1, STEPS):
            idx, qs = _step_select(scores[b, s, idx], float(uniforms[b, s]))
            tokens[b, s] = cand_ids[b, s, idx]
            q_rows[b, s] = qs

    return tokens, q_rows


# ---------------------------------------------------------------------------
# C++20 Multi-threaded CUDA Block/Warp Simulator wrapping unmodified .cu source
# ---------------------------------------------------------------------------

_CPP20_CUDA_SHIM = r"""
#pragma once
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __constant__ static const

struct dim3 {
  uint32_t x, y, z;
};

struct uint2 {
  uint32_t x, y;
};

struct uint4 {
  uint32_t x, y, z, w;
};

inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  return uint4{x, y, z, w};
}

struct __nv_bfloat16 {
  uint16_t raw;
};

struct __nv_bfloat162 {
  uint16_t x;
  uint16_t y;
};

inline float __uint_as_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t __float_as_uint(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return __nv_bfloat16{static_cast<uint16_t>((bits >> 16) | 0x0040u)};
  }
  uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
  return __nv_bfloat16{static_cast<uint16_t>((bits + rounding_bias) >> 16)};
}

inline float __bfloat162float(__nv_bfloat16 h) {
  return __uint_as_float(static_cast<uint32_t>(h.raw) << 16);
}

inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __nv_bfloat162{__float2bfloat16_rn(a).raw, __float2bfloat16_rn(b).raw};
}

inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void __sincosf(float x, float* s, float* c) {
  *s = std::sin(x);
  *c = std::cos(x);
}

template <typename T>
inline T __ldg(const T* ptr) {
  return *ptr;
}

namespace cuda_sim {

constexpr int kMaxThreads = 256;
constexpr int kMaxWarps = 8;

inline thread_local dim3 tls_blockIdx{0, 0, 0};
inline thread_local dim3 tls_threadIdx{0, 0, 0};
inline dim3 g_blockDim{1, 1, 1};

inline std::unique_ptr<std::barrier<>> g_cta_barrier;
inline std::unique_ptr<std::barrier<>> g_warp_barriers[kMaxWarps];
inline float g_shfl_buf[kMaxWarps][32];

inline void syncthreads() {
  g_cta_barrier->arrive_and_wait();
}

inline float shfl_xor(uint32_t /*mask*/, float val, int lane_mask) {
  const int tid = static_cast<int>(tls_threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  g_shfl_buf[warp][lane] = val;
  g_warp_barriers[warp]->arrive_and_wait();
  const float out = g_shfl_buf[warp][lane ^ lane_mask];
  g_warp_barriers[warp]->arrive_and_wait();
  return out;
}

inline void launch(dim3 grid, dim3 block, const std::function<void()>& fn) {
  const int nt = static_cast<int>(block.x);
  g_blockDim = block;
  g_cta_barrier = std::make_unique<std::barrier<>>(nt);
  const int nwarps = (nt + 31) / 32;
  for (int w = 0; w < nwarps; ++w) {
    g_warp_barriers[w] = std::make_unique<std::barrier<>>(32);
  }
  std::barrier<> grid_sync(nt);
  std::vector<std::thread> threads;
  threads.reserve(nt);
  for (int t = 0; t < nt; ++t) {
    threads.emplace_back([&, t]() {
      tls_threadIdx = dim3{static_cast<uint32_t>(t), 0, 0};
      for (uint32_t by = 0; by < grid.y; ++by) {
        for (uint32_t bx = 0; bx < grid.x; ++bx) {
          tls_blockIdx = dim3{bx, by, 0};
          fn();
          grid_sync.arrive_and_wait();
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
}

}  // namespace cuda_sim

#define blockIdx (cuda_sim::tls_blockIdx)
#define threadIdx (cuda_sim::tls_threadIdx)
#define blockDim (cuda_sim::g_blockDim)
#define __syncthreads() cuda_sim::syncthreads()
#define __shfl_xor_sync(mask, val, lane_mask) cuda_sim::shfl_xor(mask, val, lane_mask)
"""

_CPP20_PARITY_DRIVER = r"""
#include "cuda_sim_shim.hpp"
#include "dflash2_kernels.cu"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "failed to open %s\n", path.c_str());
    std::exit(2);
  }
  std::streamsize sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> buf(static_cast<size_t>(sz) / sizeof(T));
  if (sz > 0) {
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
  }
  return buf;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    std::fprintf(stderr, "failed to write %s\n", path.c_str());
    std::exit(3);
  }
  if (!data.empty()) {
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: parity_runner <op> <dir>\n");
    return 1;
  }
  const std::string op = argv[1];
  const std::string dir = argv[2];

  if (op == "hc_combine_mean") {
    auto streams = read_bin<uint16_t>(dir + "/streams.bin");
    auto pblock = read_bin<uint16_t>(dir + "/pblock.bin");
    auto pinj = read_bin<uint16_t>(dir + "/pinj.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    const uint32_t tap_idx = params[0], num_taps = params[1], rows = params[2], use_pending = params[3];
    std::vector<uint16_t> out(static_cast<size_t>(rows) * num_taps * 2048, 0);
    cuda_sim::launch(dim3{rows, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_hc_combine_mean_2048_cuda(
          streams.data(),
          use_pending ? pblock.data() : nullptr,
          use_pending ? pinj.data() : nullptr,
          out.data(), tap_idx, num_taps, rows);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "rmsnorm") {
    auto x = read_bin<uint16_t>(dir + "/x.bin");
    auto w = read_bin<uint16_t>(dir + "/w.bin");
    uint32_t rows = static_cast<uint32_t>(x.size() / 2048);
    std::vector<uint16_t> out(x.size(), 0);
    cuda_sim::launch(dim3{rows, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_rmsnorm_2048_cuda(x.data(), w.data(), out.data(), rows);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "add_rmsnorm") {
    auto h = read_bin<uint16_t>(dir + "/h.bin");
    auto res = read_bin<uint16_t>(dir + "/res.bin");
    auto w = read_bin<uint16_t>(dir + "/w.bin");
    uint32_t rows = static_cast<uint32_t>(h.size() / 2048);
    std::vector<uint16_t> out(h.size(), 0);
    cuda_sim::launch(dim3{rows, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_add_rmsnorm_2048_cuda(h.data(), res.data(), w.data(), out.data(), rows);
    });
    write_bin(dir + "/res_out.bin", res);
    write_bin(dir + "/out.bin", out);
  } else if (op == "gconv_prepare") {
    auto x = read_bin<uint16_t>(dir + "/x.bin");
    auto coef = read_bin<uint16_t>(dir + "/coef.bin");
    auto base0 = read_bin<uint16_t>(dir + "/base0.bin");
    uint32_t batch = static_cast<uint32_t>(x.size() / (8 * 2048));
    std::vector<uint16_t> out(x.size(), 0);
    cuda_sim::launch(dim3{batch, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_gconv_prepare_2048_cuda(x.data(), coef.data(), base0.data(), out.data(), batch);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "gconv_finish") {
    auto x = read_bin<uint16_t>(dir + "/x.bin");
    auto coef = read_bin<uint16_t>(dir + "/coef.bin");
    auto base1 = read_bin<uint16_t>(dir + "/base1.bin");
    uint32_t batch = static_cast<uint32_t>(x.size() / (8 * 2048));
    std::vector<uint16_t> out(x.size(), 0);
    cuda_sim::launch(dim3{batch, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_gconv_finish_2048_cuda(x.data(), coef.data(), base1.data(), out.data(), batch);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "gconv_finish_add_rmsnorm") {
    auto x = read_bin<uint16_t>(dir + "/x.bin");
    auto coef = read_bin<uint16_t>(dir + "/coef.bin");
    auto base1 = read_bin<uint16_t>(dir + "/base1.bin");
    auto res = read_bin<uint16_t>(dir + "/res.bin");
    auto w = read_bin<uint16_t>(dir + "/w.bin");
    uint32_t batch = static_cast<uint32_t>(x.size() / (8 * 2048));
    std::vector<uint16_t> out(x.size(), 0);
    cuda_sim::launch(dim3{batch, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_gconv_finish_add_rmsnorm_2048_cuda(
          x.data(), coef.data(), base1.data(), res.data(), w.data(), out.data(), batch);
    });
    write_bin(dir + "/res_out.bin", res);
    write_bin(dir + "/out.bin", out);
  } else if (op == "k_norm_rope_ring_write") {
    auto kv_in = read_bin<uint16_t>(dir + "/kv_in.bin");
    auto k_norm_w = read_bin<uint16_t>(dir + "/k_norm_w.bin");
    auto slots = read_bin<int32_t>(dir + "/slots.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");
    auto k_ring = read_bin<uint16_t>(dir + "/k_ring.bin");
    auto v_ring = read_bin<uint16_t>(dir + "/v_ring.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    const uint32_t layer_idx = params[0], num_layers = params[1], rows = params[2];
    cuda_sim::launch(dim3{rows, 1, 1}, dim3{64, 1, 1}, [&]() {
      dflash2_k_norm_rope_ring_write_cuda(
          kv_in.data(), k_norm_w.data(), slots.data(), positions.data(),
          k_ring.data(), v_ring.data(), layer_idx, num_layers, rows);
    });
    write_bin(dir + "/k_ring_out.bin", k_ring);
    write_bin(dir + "/v_ring_out.bin", v_ring);
  } else if (op == "qk_norm_rope_block") {
    auto qkv = read_bin<uint16_t>(dir + "/qkv.bin");
    auto q_norm_w = read_bin<uint16_t>(dir + "/q_norm_w.bin");
    auto k_norm_w = read_bin<uint16_t>(dir + "/k_norm_w.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");
    uint32_t rows = static_cast<uint32_t>(positions.size());
    cuda_sim::launch(dim3{rows, 18, 1}, dim3{128, 1, 1}, [&]() {
      dflash2_qk_norm_rope_block_cuda(
          qkv.data(), q_norm_w.data(), k_norm_w.data(), positions.data(), rows);
    });
    write_bin(dir + "/qkv_out.bin", qkv);
  } else if (op == "attn_causal_swa") {
    auto qkv_block = read_bin<uint16_t>(dir + "/qkv_block.bin");
    auto k_ring = read_bin<uint16_t>(dir + "/k_ring.bin");
    auto v_ring = read_bin<uint16_t>(dir + "/v_ring.bin");
    auto slots = read_bin<int32_t>(dir + "/slots.bin");
    auto anchors = read_bin<int32_t>(dir + "/anchors.bin");
    auto ctx_lens = read_bin<int32_t>(dir + "/ctx_lens.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    const uint32_t layer_idx = params[0], num_layers = params[1], splits = params[2], batch = params[3];
    std::vector<float> partial_out(static_cast<size_t>(batch) * 8 * 16 * splits * 128, 0.0f);
    std::vector<float> partial_lse(static_cast<size_t>(batch) * 8 * 16 * splits, 0.0f);
    std::vector<uint16_t> out(static_cast<size_t>(batch) * 8 * 16 * 128, 0);
    cuda_sim::launch(dim3{batch * 2 * splits, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_attn_causal_swa_split_cuda(
          qkv_block.data(), k_ring.data(), v_ring.data(),
          slots.data(), anchors.data(), ctx_lens.data(),
          layer_idx, num_layers, splits,
          partial_out.data(), partial_lse.data(), batch);
    });
    cuda_sim::launch(dim3{batch * 8, 16, 1}, dim3{128, 1, 1}, [&]() {
      dflash2_attn_causal_swa_merge_cuda(
          partial_out.data(), partial_lse.data(), out.data(), splits, batch);
    });
    write_bin(dir + "/out.bin", out);
    write_bin(dir + "/partial_lse.bin", partial_lse);
  } else if (op == "silu_mul") {
    auto gate_up = read_bin<uint16_t>(dir + "/gate_up.bin");
    uint32_t rows = static_cast<uint32_t>(gate_up.size() / 12288);
    std::vector<uint16_t> out(static_cast<size_t>(rows) * 6144, 0);
    cuda_sim::launch(dim3{rows, 3, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_silu_mul_6144_cuda(gate_up.data(), out.data(), rows);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "embed_block") {
    auto table = read_bin<uint16_t>(dir + "/table.bin");
    auto anchors = read_bin<int32_t>(dir + "/anchors.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    const uint32_t mask_id = params[0], batch = params[1];
    std::vector<uint16_t> out(static_cast<size_t>(batch) * 8 * 2048, 0);
    cuda_sim::launch(dim3{batch, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_embed_block_2048_cuda(table.data(), anchors.data(), out.data(), mask_id, batch);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "selector_walk") {
    auto pred_cb = read_bin<uint16_t>(dir + "/pred_cb.bin");
    auto succ_cb = read_bin<uint16_t>(dir + "/succ_cb.bin");
    auto hp = read_bin<uint16_t>(dir + "/hp.bin");
    auto anchors = read_bin<int32_t>(dir + "/anchors.bin");
    auto cand_ids = read_bin<int32_t>(dir + "/cand_ids.bin");
    auto unary = read_bin<float>(dir + "/unary.bin");
    auto uniforms = read_bin<float>(dir + "/uniforms.bin");
    auto temps = read_bin<float>(dir + "/temps.bin");
    auto greedy = read_bin<uint8_t>(dir + "/greedy.bin");
    uint32_t batch = static_cast<uint32_t>(anchors.size());
    std::vector<int32_t> tokens(static_cast<size_t>(batch) * 7, -1);
    std::vector<float> q_rows(static_cast<size_t>(batch) * 7 * 16, 0.0f);
    cuda_sim::launch(dim3{batch, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_selector_walk_cuda(
          pred_cb.data(), succ_cb.data(), hp.data(),
          anchors.data(), cand_ids.data(), unary.data(),
          uniforms.data(), temps.data(), greedy.data(),
          tokens.data(), q_rows.data(), batch);
    });
    write_bin(dir + "/tokens.bin", tokens);
    write_bin(dir + "/q_rows.bin", q_rows);
  } else if (op == "mtp_fusion_prep") {
    auto res_buf = read_bin<uint16_t>(dir + "/res_buf.bin");
    auto prev_hid = read_bin<uint16_t>(dir + "/prev_hid.bin");
    auto slots = read_bin<int32_t>(dir + "/slots.bin");
    auto enorm_w = read_bin<uint16_t>(dir + "/enorm_w.bin");
    auto hnorm_w = read_bin<uint16_t>(dir + "/hnorm_w.bin");
    uint32_t batch = static_cast<uint32_t>(slots.size());
    std::vector<uint16_t> out(static_cast<size_t>(batch) * 4096, 0);
    cuda_sim::launch(dim3{batch, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_mtp_fusion_prep_2048_cuda(
          res_buf.data(), prev_hid.data(), slots.data(),
          enorm_w.data(), hnorm_w.data(), out.data(), batch);
    });
    write_bin(dir + "/out.bin", out);
  } else if (op == "mtp_fusion_apply") {
    auto fused = read_bin<uint16_t>(dir + "/fused.bin");
    auto gate = read_bin<uint16_t>(dir + "/gate.bin");
    auto ctx_lens = read_bin<int32_t>(dir + "/ctx_lens.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    auto res_buf = read_bin<uint16_t>(dir + "/res_buf.bin");
    const uint32_t min_ctx = params[0], batch = params[1];
    cuda_sim::launch(dim3{batch, 1, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_mtp_fusion_apply_2048_cuda(
          fused.data(), gate.data(), ctx_lens.data(), min_ctx, res_buf.data(), batch);
    });
    write_bin(dir + "/res_out.bin", res_buf);
  } else if (op == "gconv_finish_add_gemma_rmsnorm") {
    auto x = read_bin<uint16_t>(dir + "/x.bin");
    auto coef = read_bin<uint16_t>(dir + "/coef.bin");
    auto base = read_bin<uint16_t>(dir + "/base.bin");
    auto res = read_bin<uint16_t>(dir + "/res.bin");
    auto w = read_bin<uint16_t>(dir + "/w.bin");
    uint32_t batch = static_cast<uint32_t>(x.size() / (8 * 2048));
    std::vector<uint16_t> out(x.size(), 0);
    cuda_sim::launch(dim3{batch, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda(
          x.data(), coef.data(), base.data(), res.data(), w.data(), out.data(), batch);
    });
    write_bin(dir + "/res_out.bin", res);
    write_bin(dir + "/out.bin", out);
  } else if (op == "qsa_q_norm_rope") {
    auto qg = read_bin<uint16_t>(dir + "/qg.bin");
    auto q_norm_w = read_bin<uint16_t>(dir + "/q_norm_w.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");
    uint32_t rows = static_cast<uint32_t>(positions.size());
    cuda_sim::launch(dim3{rows, 16, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_qsa_q_norm_rope_block_cuda(qg.data(), q_norm_w.data(), positions.data(), rows);
    });
    write_bin(dir + "/qg_out.bin", qg);
  } else if (op == "qsa_sparse_attn") {
    auto qg = read_bin<uint16_t>(dir + "/qg.bin");
    auto k_cache = read_bin<uint16_t>(dir + "/k_cache.bin");
    auto v_cache = read_bin<uint16_t>(dir + "/v_cache.bin");
    auto slot_sel = read_bin<int32_t>(dir + "/slot_sel.bin");
    auto slots = read_bin<int32_t>(dir + "/slots.bin");
    auto anchors = read_bin<int32_t>(dir + "/anchors.bin");
    auto ctx_lens = read_bin<int32_t>(dir + "/ctx_lens.bin");
    auto params = read_bin<uint32_t>(dir + "/params.bin");
    const uint32_t layer_idx = params[0], num_layers = params[1], max_ctx = params[2];
    const uint32_t min_ctx = params[3], splits = params[4], batch = params[5];
    std::vector<float> p_out(static_cast<size_t>(batch) * 8 * 16 * splits * 256, 0.0f);
    std::vector<float> p_lse(static_cast<size_t>(batch) * 8 * 16 * splits, -INFINITY);
    std::vector<uint16_t> out(static_cast<size_t>(batch) * 8 * 16 * 256, 0);
    cuda_sim::launch(dim3{batch * 2 * splits, 8, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_qsa_sparse_attn_split_cuda(
          qg.data(), k_cache.data(), v_cache.data(), slot_sel.data(),
          slots.data(), anchors.data(), ctx_lens.data(),
          layer_idx, num_layers, max_ctx, min_ctx, splits,
          p_out.data(), p_lse.data(), batch);
    });
    cuda_sim::launch(dim3{batch * 8, 16, 1}, dim3{256, 1, 1}, [&]() {
      dflash2_qsa_sparse_attn_merge_gate_cuda(
          p_out.data(), p_lse.data(), qg.data(), out.data(), splits, batch);
    });
    write_bin(dir + "/out.bin", out);
  } else {
    std::fprintf(stderr, "unknown op %s\n", op.c_str());
    return 4;
  }
  return 0;
}
"""


class Qwen4DFlash2PackAndBuildTest(unittest.TestCase):
    def test_dry_run_default_prints_all_13_kernels_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = qwen4_dflash2_cuda.main(["--out", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(payload["cubin"], "qwen4_dflash2.cubin")
            self.assertEqual(len(payload["kernels"]), 19)

    def test_execute_builds_manifest_verifies_abi_and_ptxas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            write_fake_nvcc(fake_nvcc, "FAKE_SM80_CUBIN_DFLASH2", _sample_ptxas_clean())
            out_dir = tmp_path / "qwen4_dflash2"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = qwen4_dflash2_cuda.main(
                    ["--out", str(out_dir), "--nvcc", str(fake_nvcc), "--execute"]
                )
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_sha = hashlib.sha256((out_dir / "qwen4_dflash2.cubin").read_bytes()).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 19)
            self.assertEqual(len(manifest["ptxas"]), 19)

            expected_names = [
                "dflash2_hc_combine_mean_2048_cuda",
                "dflash2_rmsnorm_2048_cuda",
                "dflash2_add_rmsnorm_2048_cuda",
                "dflash2_gconv_prepare_2048_cuda",
                "dflash2_gconv_finish_2048_cuda",
                "dflash2_gconv_finish_add_rmsnorm_2048_cuda",
                "dflash2_k_norm_rope_ring_write_cuda",
                "dflash2_qk_norm_rope_block_cuda",
                "dflash2_attn_causal_swa_split_cuda",
                "dflash2_attn_causal_swa_merge_cuda",
                "dflash2_silu_mul_6144_cuda",
                "dflash2_embed_block_2048_cuda",
                "dflash2_selector_walk_cuda",
                "dflash2_mtp_fusion_prep_2048_cuda",
                "dflash2_mtp_fusion_apply_2048_cuda",
                "dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda",
                "dflash2_qsa_q_norm_rope_block_cuda",
                "dflash2_qsa_sparse_attn_split_cuda",
                "dflash2_qsa_sparse_attn_merge_gate_cuda",
            ]
            self.assertEqual([k["name"] for k in manifest["kernels"]], expected_names)
            for k in manifest["kernels"]:
                self.assertEqual(k["cubin"], "qwen4_dflash2.cubin")
                self.assertEqual(k["sha256"], cubin_sha)
                self.assertEqual(k["hidden_arguments"], [])

    def test_rejects_spills_in_ptxas(self) -> None:
        dirty = _sample_ptxas_clean().replace(
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            "16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            write_fake_nvcc(fake_nvcc, "FAKE_SPILL", dirty)
            with self.assertRaisesRegex(RuntimeError, "register spills"):
                qwen4_dflash2_cuda.build_qwen4_dflash2_cuda(tmp_path / "out", nvcc=str(fake_nvcc))

    def test_build_kernels_dispatches_qwen4_dflash2(self) -> None:
        self.assertIn("qwen4_dflash2", build_kernels.KERNEL_SETS)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            write_fake_nvcc(fake_nvcc, "FAKE_SM80_CUBIN_DFLASH2_DISPATCH", _sample_ptxas_clean())
            expected = qwen4_dflash2_cuda.build_qwen4_dflash2_cuda(
                tmp_path / "ref", nvcc=str(fake_nvcc)
            )
            assert_build_dispatch(
                self,
                "qwen4_dflash2",
                tmp_path / "dispatched",
                fake_nvcc,
                expected,
                19,
            )


class Qwen4DFlash2ExporterTest(unittest.TestCase):
    def test_dry_run_and_execute_full_81_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "RadixArk-Dflash2"
            weights_path, markers = _write_synthetic_checkpoint(model_dir, nested_dflash_config=True)
            out_manifest = tmp_path / "out" / "dflash2.json"

            # Default dry run validates without writing output.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = export_qwen4_dflash2.main(
                    ["--model", str(model_dir), "--output", str(out_manifest)]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(out_manifest.exists())
            dry = json.loads(buf.getvalue())
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["format"], "sm80-dflash2/v1")
            self.assertEqual(dry["tensor_count"], 81)
            self.assertEqual(dry["total_tensor_bytes"], 790_317_568)

            # Execute writes full SHA-256 verified manifest.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = export_qwen4_dflash2.main(
                    ["--model", str(model_dir), "--output", str(out_manifest), "--execute"]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_manifest.is_file())
            manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "sm80-dflash2/v1")
            self.assertEqual(manifest["model_type"], "qwen4_dflash2")
            self.assertEqual(manifest["weights_file"], "model.safetensors")
            self.assertEqual(manifest["weights_bytes"], weights_path.stat().st_size)
            self.assertEqual(
                manifest["config_sha256"],
                hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest(),
            )
            self.assertEqual(manifest["config"], export_qwen4_dflash2.EXPECTED_CONFIG)
            self.assertEqual(len(manifest["tensors"]), 81)

            # Spot-check offsets, bytes, and per-tensor SHA-256 directly from disk.
            with weights_path.open("rb") as fh:
                for check_name in (
                    "fc.weight",
                    "hidden_norm.weight",
                    "norm.weight",
                    "layers.0.self_attn.q_proj.weight",
                    "layers.4.mlp_conv.base_kernel",
                    "candidate_selector.hidden_projection.weight",
                ):
                    meta = manifest["tensors"][check_name]
                    fh.seek(meta["offset"])
                    raw = fh.read(meta["nbytes"])
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])
                    self.assertTrue(raw.startswith(markers[check_name]))

    def test_accepts_model_prefixed_names_and_flat_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "prefixed"
            _write_synthetic_checkpoint(model_dir, prefix="model.", nested_dflash_config=False)
            plan = export_qwen4_dflash2.build_manifest(model_dir, compute_hashes=False)
            self.assertEqual(len(plan["tensors"]), 81)
            self.assertIn("fc.weight", plan["tensors"])
            self.assertIn("layers.0.self_attn.q_proj.weight", plan["tensors"])

    def test_dry_run_and_execute_full_105_qsa_sidecar_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "Dflash2-QSA-Frozen"
            _write_synthetic_checkpoint(
                model_dir,
                include_qsa_sidecar=True,
                weights_filename="qwen4_dflash2_qsa_frozen.safetensors",
            )
            out_manifest = tmp_path / "out" / "dflash2_qsa.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = export_qwen4_dflash2.main(
                    [
                        "--model",
                        str(model_dir),
                        "--weights-file",
                        "qwen4_dflash2_qsa_frozen.safetensors",
                        "--output",
                        str(out_manifest),
                    ]
                )
            self.assertEqual(rc, 0)
            dry = json.loads(buf.getvalue())
            self.assertEqual(dry["tensor_count"], 105)
            self.assertTrue(dry["has_qsa_sidecar"])
            self.assertEqual(dry["weights_file"], "qwen4_dflash2_qsa_frozen.safetensors")

            # Flat train_v2.py self-attn naming (layers.{l}.{q,k,v,o}_proj.weight, {q,k}_norm.weight)
            # must canonicalize cleanly to layers.{l}.self_attn.* on 105-tensor QSA checkpoints.
            flat_dir = tmp_path / "Dflash2-QSA-FlatAttn"
            flat_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(model_dir / "config.json", flat_dir / "config.json")
            src_weights = model_dir / "qwen4_dflash2_qsa_frozen.safetensors"
            with src_weights.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                payload_size = src_weights.stat().st_size - (8 + hdr_len)
            flat_hdr = {
                (k.replace(".self_attn.", ".") if ".self_attn." in k else k): v
                for k, v in hdr.items()
            }
            flat_hdr_bytes = json.dumps(flat_hdr, separators=(",", ":")).encode("utf-8")
            flat_weights = flat_dir / "model.safetensors"
            with flat_weights.open("wb") as fh:
                fh.write(struct.pack("<Q", len(flat_hdr_bytes)))
                fh.write(flat_hdr_bytes)
                fh.truncate(8 + len(flat_hdr_bytes) + payload_size)
            flat_manifest = export_qwen4_dflash2.build_manifest(flat_dir, compute_hashes=False)
            self.assertEqual(len(flat_manifest["tensors"]), 105)
            self.assertTrue(flat_manifest["has_qsa_sidecar"])
            self.assertIn("layers.0.self_attn.q_proj.weight", flat_manifest["tensors"])
            self.assertIn("layers.4.self_attn.k_norm.weight", flat_manifest["tensors"])

            # Partial QSA sidecar (missing one sidecar tensor) must be rejected.
            bad_dir = tmp_path / "Dflash2-QSA-Partial"
            _write_synthetic_checkpoint(
                bad_dir,
                include_qsa_sidecar=True,
                drop_tensor="qsa_sidecars.3.o_proj.weight",
            )
            with self.assertRaisesRegex(export_qwen4_dflash2.ExportError, "missing 1"):
                export_qwen4_dflash2.build_manifest(bad_dir, compute_hashes=False)

    def test_rejects_invalid_config_and_weights(self) -> None:
        cases = [
            ({"config_overrides": {"is_causal": False}}, "is_causal"),
            ({"config_overrides": {"use_gemma_norm": True}}, "use_gemma_norm"),
            ({"config_overrides": {"target_layer_ids": [1, 2, 3, 4, 5]}}, "target_layer_ids"),
            ({"drop_tensor": "layers.3.mlp.down_proj.weight"}, "missing 1"),
            ({"extra_tensor": "unexpected.weight"}, "unexpected tensor"),
            ({"wrong_dtype_tensor": "norm.weight"}, "expected dtype 'BF16'"),
            ({"wrong_shape_tensor": "layers.0.self_attn.k_proj.weight"}, "expected shape"),
        ]
        for kwargs, pattern in cases:
            with self.subTest(pattern=pattern):
                with tempfile.TemporaryDirectory() as tmp:
                    model_dir = Path(tmp) / "bad"
                    _write_synthetic_checkpoint(model_dir, **kwargs)
                    with self.assertRaisesRegex(export_qwen4_dflash2.ExportError, pattern):
                        export_qwen4_dflash2.build_manifest(model_dir, compute_hashes=False)


@unittest.skipUnless(shutil.which("g++"), "g++ is required for CUDA preprocess and C++20 CPU parity")
class Qwen4DFlash2CudaParityTest(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _runner: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)
        inc_dir = root / "inc"
        inc_dir.mkdir()
        (inc_dir / "cuda_bf16.h").write_text("// shim provided by cuda_sim_shim.hpp\n", encoding="utf-8")
        (inc_dir / "cuda_sim_shim.hpp").write_text(_CPP20_CUDA_SHIM, encoding="utf-8")
        driver_cpp = root / "parity_runner.cpp"
        driver_cpp.write_text(_CPP20_PARITY_DRIVER, encoding="utf-8")
        cls._runner = root / "parity_runner"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-pthread",
                f"-I{inc_dir}",
                f"-I{KERNEL_SOURCE.parent}",
                str(driver_cpp),
                "-o",
                str(cls._runner),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _run_op(self, op: str, work: Path) -> None:
        subprocess.run([str(self._runner), op, str(work)], check=True, capture_output=True, text=True)

    def test_gpp_preprocess_and_all_13_entry_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda_bf16.h").write_text("// stub\n", encoding="utf-8")
            proc = subprocess.run(
                ["g++", "-std=c++17", "-E", "-x", "c++", f"-I{tmp}", str(KERNEL_SOURCE)],
                check=True,
                capture_output=True,
                text=True,
            )
            found = re.findall(
                r'extern\s+"C"\s+__global__[\s\S]{0,120}?\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
                proc.stdout,
            )
            expected = [entry[0] for entry in qwen4_dflash2_cuda.KERNEL_CONFIGS]
            self.assertEqual(found, expected)

    def test_kernel_01_hc_combine_mean_2048_parity(self) -> None:
        rng = np.random.default_rng(101)
        rows, num_taps, tap_idx = 3, 5, 2
        streams = f32_to_bf16_bits_np(rng.normal(0.0, 1.5, size=(rows, 4, 2048)).astype(np.float32))
        pblock = f32_to_bf16_bits_np(rng.normal(0.0, 1.2, size=(rows, 2048)).astype(np.float32))
        pinj = f32_to_bf16_bits_np(rng.normal(0.0, 2.0, size=(rows, 4)).astype(np.float32))

        for use_pending in (1, 0):
            with self.subTest(use_pending=use_pending), tempfile.TemporaryDirectory() as d:
                work = Path(d)
                streams.tofile(work / "streams.bin")
                pblock.tofile(work / "pblock.bin")
                pinj.tofile(work / "pinj.bin")
                np.array([tap_idx, num_taps, rows, use_pending], dtype=np.uint32).tofile(work / "params.bin")
                self._run_op("hc_combine_mean", work)
                got = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(rows, num_taps, 2048)
                ref = _ref_hc_combine_mean(
                    streams,
                    pblock if use_pending else None,
                    pinj if use_pending else None,
                )
                self.assertEqual(_max_bf16_ulp(got[:, tap_idx, :], ref), 0)
                for t in range(num_taps):
                    if t != tap_idx:
                        self.assertTrue(np.all(got[:, t, :] == 0))

    def test_kernels_02_03_rmsnorm_and_add_rmsnorm_parity(self) -> None:
        rng = np.random.default_rng(102)
        rows = 4
        x = f32_to_bf16_bits_np(rng.normal(0.0, 2.0, size=(rows, 2048)).astype(np.float32))
        h = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(rows, 2048)).astype(np.float32))
        w = f32_to_bf16_bits_np(rng.uniform(0.5, 1.5, size=(2048,)).astype(np.float32))

        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            x.tofile(work / "x.bin")
            w.tofile(work / "w.bin")
            self._run_op("rmsnorm", work)
            got = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(rows, 2048)
            self.assertLessEqual(_max_bf16_ulp(got, _ref_rmsnorm(x, w)), 1)

            h.tofile(work / "h.bin")
            x.tofile(work / "res.bin")
            self._run_op("add_rmsnorm", work)
            res_out = np.fromfile(work / "res_out.bin", dtype=np.uint16).reshape(rows, 2048)
            out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(rows, 2048)
            ref_res = f32_to_bf16_bits_np(bf16_bits_to_f32_np(x) + bf16_bits_to_f32_np(h))
            self.assertEqual(_max_bf16_ulp(res_out, ref_res), 0)
            self.assertLessEqual(_max_bf16_ulp(out, _ref_rmsnorm(ref_res, w)), 1)

    def test_kernels_04_05_06_gconv_prepare_finish_and_fused_parity(self) -> None:
        rng = np.random.default_rng(103)
        batch = 2
        x = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(batch, 8, 2048)).astype(np.float32))
        coef = f32_to_bf16_bits_np(rng.normal(0.0, 0.3, size=(batch, 8, 2, 2, 128)).astype(np.float32))
        base0 = f32_to_bf16_bits_np(rng.normal(0.5, 0.2, size=(2, 2048)).astype(np.float32))
        base1 = f32_to_bf16_bits_np(rng.normal(0.5, 0.2, size=(2, 2048)).astype(np.float32))
        res = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(batch, 8, 2048)).astype(np.float32))
        w = f32_to_bf16_bits_np(rng.uniform(0.5, 1.5, size=(2048,)).astype(np.float32))

        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            x.tofile(work / "x.bin")
            coef.tofile(work / "coef.bin")
            base0.tofile(work / "base0.bin")
            base1.tofile(work / "base1.bin")
            res.tofile(work / "res.bin")
            w.tofile(work / "w.bin")

            self._run_op("gconv_prepare", work)
            prep_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            self.assertLessEqual(_max_bf16_ulp(prep_out, _ref_gconv(x, coef, base0, side=0)), 1)

            self._run_op("gconv_finish", work)
            fin_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            self.assertLessEqual(_max_bf16_ulp(fin_out, _ref_gconv(x, coef, base1, side=1)), 1)

            self._run_op("gconv_finish_add_rmsnorm", work)
            fused_res = np.fromfile(work / "res_out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            fused_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 2048)

            # Verify 0-ULP equivalence against unfused gconv_finish + add_rmsnorm!
            fin_out.tofile(work / "h.bin")
            res.tofile(work / "res.bin")
            self._run_op("add_rmsnorm", work)
            unfused_res = np.fromfile(work / "res_out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            unfused_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            self.assertEqual(_max_bf16_ulp(fused_res, unfused_res), 0)
            self.assertEqual(_max_bf16_ulp(fused_out, unfused_out), 0)
            self.assertLessEqual(_max_bf16_ulp(fused_out, _ref_rmsnorm(unfused_res, w)), 1)

    def test_kernels_07_08_rope_norm_ring_and_block_parity(self) -> None:
        rng = np.random.default_rng(104)
        num_slots, num_layers, layer_idx = 2, 5, 3
        positions = np.array([0, 17, 2047, 2048, 4099, 100000], dtype=np.int32)
        slots = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
        rows = len(positions)

        kv_in = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(rows, 4, 128)).astype(np.float32))
        k_norm_w = f32_to_bf16_bits_np(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))
        q_norm_w = f32_to_bf16_bits_np(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))
        k_ring = np.zeros((num_slots, num_layers, 2048, 2, 128), dtype=np.uint16)
        v_ring = np.zeros((num_slots, num_layers, 2048, 2, 128), dtype=np.uint16)

        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            kv_in.tofile(work / "kv_in.bin")
            k_norm_w.tofile(work / "k_norm_w.bin")
            slots.tofile(work / "slots.bin")
            positions.tofile(work / "positions.bin")
            k_ring.tofile(work / "k_ring.bin")
            v_ring.tofile(work / "v_ring.bin")
            np.array([layer_idx, num_layers, rows], dtype=np.uint32).tofile(work / "params.bin")

            self._run_op("k_norm_rope_ring_write", work)
            k_ring_out = np.fromfile(work / "k_ring_out.bin", dtype=np.uint16).reshape(k_ring.shape)
            v_ring_out = np.fromfile(work / "v_ring_out.bin", dtype=np.uint16).reshape(v_ring.shape)

            kw = bf16_bits_to_f32_np(k_norm_w).astype(np.float64)
            for r in range(rows):
                sl, pos = int(slots[r]), int(positions[r])
                rp = pos % 2048
                for kh in range(2):
                    # V must be copied bit-exact
                    self.assertTrue(np.array_equal(v_ring_out[sl, layer_idx, rp, kh], kv_in[r, 2 + kh]))
                    kx = bf16_bits_to_f32_np(kv_in[r, kh]).astype(np.float64)
                    kn = (kx / math.sqrt(float(np.mean(kx * kx)) + 1e-6)) * kw
                    kr = _ref_neox_rope_f64(kn, np.array(pos, dtype=np.int64))
                    ref_k = f32_to_bf16_bits_np(kr.astype(np.float32))
                    self.assertLessEqual(_max_bf16_ulp(k_ring_out[sl, layer_idx, rp, kh], ref_k), 1)

            # Kernel 8: in-place QK norm + RoPE on block QKV [rows, 20, 128]
            qkv = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(rows, 20, 128)).astype(np.float32))
            qkv.tofile(work / "qkv.bin")
            q_norm_w.tofile(work / "q_norm_w.bin")
            self._run_op("qk_norm_rope_block", work)
            qkv_out = np.fromfile(work / "qkv_out.bin", dtype=np.uint16).reshape(qkv.shape)

            # V heads (18..19) untouched bit-exact
            self.assertTrue(np.array_equal(qkv_out[:, 18:, :], qkv[:, 18:, :]))
            qw = bf16_bits_to_f32_np(q_norm_w).astype(np.float64)
            for r in range(rows):
                pos = int(positions[r])
                for h in range(18):
                    hx = bf16_bits_to_f32_np(qkv[r, h]).astype(np.float64)
                    hw = qw if h < 16 else kw
                    hn = (hx / math.sqrt(float(np.mean(hx * hx)) + 1e-6)) * hw
                    hr = _ref_neox_rope_f64(hn, np.array(pos, dtype=np.int64))
                    ref_h = f32_to_bf16_bits_np(hr.astype(np.float32))
                    self.assertLessEqual(_max_bf16_ulp(qkv_out[r, h], ref_h), 1)

    def test_kernels_09_10_attn_causal_swa_split_merge_parity(self) -> None:
        rng = np.random.default_rng(105)
        num_slots, num_layers, layer_idx = 2, 5, 2
        k_ring = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(num_slots, num_layers, 2048, 2, 128)).astype(np.float32))
        v_ring = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(num_slots, num_layers, 2048, 2, 128)).astype(np.float32))

        # Poison ring slot 52 (= 2100 - 2048): must be strictly excluded for ALL s in 0..7
        # when anchor_pos = 2100 (window is 2048, so earliest visible key for s=0 is 53).
        k_ring[1, layer_idx, 52, :, :] = f32_to_bf16_bits_np(np.full((2, 128), 64.0, dtype=np.float32))
        v_ring[1, layer_idx, 52, :, :] = f32_to_bf16_bits_np(np.full((2, 128), 1000.0, dtype=np.float32))

        scenarios = [
            ("empty_ctx_splits4", np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), 4),
            ("short_ctx_splits1", np.array([0, 1], dtype=np.int32), np.array([15, 3], dtype=np.int32), np.array([15, 3], dtype=np.int32), 1),
            ("short_ctx_splits8", np.array([0, 1], dtype=np.int32), np.array([15, 3], dtype=np.int32), np.array([15, 3], dtype=np.int32), 8),
            ("swa_wrap_splits8", np.array([1], dtype=np.int32), np.array([2100], dtype=np.int32), np.array([2100], dtype=np.int32), 8),
        ]

        for label, slots, anchors, ctx_lens, splits in scenarios:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as d:
                batch = len(slots)
                qkv_block = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(batch, 8, 20, 128)).astype(np.float32))
                work = Path(d)
                qkv_block.tofile(work / "qkv_block.bin")
                k_ring.tofile(work / "k_ring.bin")
                v_ring.tofile(work / "v_ring.bin")
                slots.tofile(work / "slots.bin")
                anchors.tofile(work / "anchors.bin")
                ctx_lens.tofile(work / "ctx_lens.bin")
                np.array([layer_idx, num_layers, splits, batch], dtype=np.uint32).tofile(work / "params.bin")

                self._run_op("attn_causal_swa", work)
                got = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 16, 128)
                lse = np.fromfile(work / "partial_lse.bin", dtype=np.float32).reshape(batch, 8, 16, splits)

                if label == "empty_ctx_splits4":
                    # Slot s=0 has only 1 key (j=0), so splits 1..3 must report -inf LSE!
                    self.assertTrue(np.all(np.isneginf(lse[0, 0, :, 1:])))
                    self.assertTrue(np.all(np.isfinite(lse[0, 0, :, 0])))

                ref = _ref_causal_swa_attention(qkv_block, k_ring, v_ring, slots, anchors, ctx_lens, layer_idx)
                self.assertLessEqual(_max_bf16_ulp(got, ref), 1)

    def test_kernels_11_12_silu_mul_and_embed_block_parity(self) -> None:
        rng = np.random.default_rng(106)
        rows = 3
        gate_up = f32_to_bf16_bits_np(rng.normal(0.0, 1.5, size=(rows, 12288)).astype(np.float32))
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            gate_up.tofile(work / "gate_up.bin")
            self._run_op("silu_mul", work)
            got = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(rows, 6144)
            g = bf16_bits_to_f32_np(gate_up[:, :6144]).astype(np.float64)
            u = bf16_bits_to_f32_np(gate_up[:, 6144:]).astype(np.float64)
            ref = f32_to_bf16_bits_np(((g / (1.0 + np.exp(-g))) * u).astype(np.float32))
            self.assertLessEqual(_max_bf16_ulp(got, ref), 1)

            # Kernel 12: embed_block_2048
            vocab = 64
            mask_id = 42
            table = f32_to_bf16_bits_np(rng.normal(0.0, 1.0, size=(vocab, 2048)).astype(np.float32))
            anchors = np.array([3, 19, 63], dtype=np.int32)
            table.tofile(work / "table.bin")
            anchors.tofile(work / "anchors.bin")
            np.array([mask_id, len(anchors)], dtype=np.uint32).tofile(work / "params.bin")
            self._run_op("embed_block", work)
            emb_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(len(anchors), 8, 2048)
            for b, tok in enumerate(anchors):
                self.assertTrue(np.array_equal(emb_out[b, 0], table[tok]))
                for s in range(1, 8):
                    self.assertTrue(np.array_equal(emb_out[b, s], table[mask_id]))

    def test_kernel_13_selector_walk_greedy_tie_and_sampled_parity(self) -> None:
        rng = np.random.default_rng(107)
        vocab = 128
        batch = 4
        pred_cb = f32_to_bf16_bits_np(rng.normal(0.0, 0.3, size=(vocab, 256)).astype(np.float32))
        succ_cb = f32_to_bf16_bits_np(rng.normal(0.0, 0.3, size=(vocab, 256)).astype(np.float32))
        hp = f32_to_bf16_bits_np(rng.normal(0.0, 0.3, size=(batch, 7, 256)).astype(np.float32))
        anchors = rng.integers(0, vocab, size=(batch,), dtype=np.int32)
        cand_ids = rng.integers(0, vocab, size=(batch, 7, 16), dtype=np.int32)
        unary = rng.normal(0.0, 2.0, size=(batch, 7, 16)).astype(np.float32)
        uniforms = rng.uniform(0.0, 1.0, size=(batch, 7)).astype(np.float32)
        # Edge uniforms for sampled rows
        uniforms[2, 0] = 0.0
        uniforms[2, 6] = 0.999999
        temps = np.array([1.0, 0.0, 0.7, 1.3], dtype=np.float32)
        greedy = np.array([1, 1, 0, 0], dtype=np.uint8)

        # Force an exact tie on batch 1, step 0 between candidates 3 and 7 (lowest index 3 must win).
        cand_ids[1, 0, 7] = cand_ids[1, 0, 3]
        unary[1, 0, :] = -10.0
        unary[1, 0, 3] = 5.0
        unary[1, 0, 7] = 5.0

        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            pred_cb.tofile(work / "pred_cb.bin")
            succ_cb.tofile(work / "succ_cb.bin")
            hp.tofile(work / "hp.bin")
            anchors.tofile(work / "anchors.bin")
            cand_ids.tofile(work / "cand_ids.bin")
            unary.tofile(work / "unary.bin")
            uniforms.tofile(work / "uniforms.bin")
            temps.tofile(work / "temps.bin")
            greedy.tofile(work / "greedy.bin")

            self._run_op("selector_walk", work)
            got_tokens = np.fromfile(work / "tokens.bin", dtype=np.int32).reshape(batch, 7)
            got_q = np.fromfile(work / "q_rows.bin", dtype=np.float32).reshape(batch, 7, 16)

            ref_tokens, ref_q = _ref_selector_walk_full_lattice(
                pred_cb, succ_cb, hp, anchors, cand_ids, unary, uniforms, temps, greedy
            )
            self.assertTrue(np.array_equal(got_tokens, ref_tokens))
            # Check exact tie-break picked index 3 -> q_rows[1, 0, 3] == 1.0 and q_rows[1, 0, 7] == 0.0
            self.assertEqual(float(got_q[1, 0, 3]), 1.0)
            self.assertEqual(float(got_q[1, 0, 7]), 0.0)
            np.testing.assert_allclose(got_q, ref_q, rtol=1e-5, atol=1e-5)

    def test_kernels_14_to_19_qsa_sidecar_and_mtp_fusion_parity(self) -> None:
        rng = np.random.default_rng(208)
        batch = 2
        slots = np.array([1, 0], dtype=np.int32)
        res_buf = f32_to_bf16_bits_np(rng.normal(0.0, 0.7, size=(batch, 8, 2048)).astype(np.float32))
        prev_hid = f32_to_bf16_bits_np(rng.normal(0.0, 0.7, size=(2, 2048)).astype(np.float32))
        enorm_w = f32_to_bf16_bits_np(rng.normal(1.0, 0.2, size=(2048,)).astype(np.float32))
        hnorm_w = f32_to_bf16_bits_np(rng.normal(1.0, 0.2, size=(2048,)).astype(np.float32))
        fused = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(batch, 2048)).astype(np.float32))
        gate = f32_to_bf16_bits_np(rng.normal(0.0, 0.2, size=(2048,)).astype(np.float32))
        ctx_lens = np.array([100, 10], dtype=np.int32)  # b=0 >= 50 (active), b=1 < 50 (gated off)

        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            # 14. mtp_fusion_prep
            res_buf.tofile(work / "res_buf.bin")
            prev_hid.tofile(work / "prev_hid.bin")
            slots.tofile(work / "slots.bin")
            enorm_w.tofile(work / "enorm_w.bin")
            hnorm_w.tofile(work / "hnorm_w.bin")
            self._run_op("mtp_fusion_prep", work)
            got_prep = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 4096)
            for b in range(batch):
                e = bf16_bits_to_f32_np(res_buf[b, 0]).astype(np.float64)
                h = bf16_bits_to_f32_np(prev_hid[slots[b]]).astype(np.float64)
                ew = bf16_bits_to_f32_np(enorm_w).astype(np.float64)
                hw = bf16_bits_to_f32_np(hnorm_w).astype(np.float64)
                re = f32_to_bf16_bits_np((e / np.sqrt(np.mean(e * e) + 1e-6) * ew).astype(np.float32))
                rh = f32_to_bf16_bits_np((h / np.sqrt(np.mean(h * h) + 1e-6) * hw).astype(np.float32))
                self.assertLessEqual(_max_bf16_ulp(got_prep[b, :2048], re), 1)
                self.assertLessEqual(_max_bf16_ulp(got_prep[b, 2048:], rh), 1)

            # 15. mtp_fusion_apply (context gating: b=0 active, b=1 untouched)
            fused.tofile(work / "fused.bin")
            gate.tofile(work / "gate.bin")
            ctx_lens.tofile(work / "ctx_lens.bin")
            np.array([50, batch], dtype=np.uint32).tofile(work / "params.bin")
            self._run_op("mtp_fusion_apply", work)
            got_res = np.fromfile(work / "res_out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            self.assertTrue(np.array_equal(got_res[1], res_buf[1]))  # ctx_len=10 < 50 -> exact no-op
            self.assertTrue(np.array_equal(got_res[0, 1:], res_buf[0, 1:]))  # slots 1..7 untouched
            ref_b0 = f32_to_bf16_bits_np(
                (
                    bf16_bits_to_f32_np(res_buf[0, 0]).astype(np.float64)
                    + bf16_bits_to_f32_np(gate).astype(np.float64)
                    * bf16_bits_to_f32_np(fused[0]).astype(np.float64)
                ).astype(np.float32)
            )
            self.assertLessEqual(_max_bf16_ulp(got_res[0, 0], ref_b0), 1)

            # 16. gconv_finish_add_gemma_rmsnorm (verifies 1 + w Gemma unit offset)
            x = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(batch, 8, 2048)).astype(np.float32))
            coef = f32_to_bf16_bits_np(rng.normal(0.0, 0.1, size=(batch, 8, 512)).astype(np.float32))
            base = f32_to_bf16_bits_np(rng.normal(0.0, 0.3, size=(2, 2048)).astype(np.float32))
            res_in = f32_to_bf16_bits_np(rng.normal(0.0, 0.5, size=(batch, 8, 2048)).astype(np.float32))
            w_gemma = f32_to_bf16_bits_np(rng.normal(0.0, 0.2, size=(2048,)).astype(np.float32))
            x.tofile(work / "x.bin")
            coef.tofile(work / "coef.bin")
            base.tofile(work / "base.bin")
            res_in.tofile(work / "res.bin")
            w_gemma.tofile(work / "w.bin")
            self._run_op("gconv_finish_add_gemma_rmsnorm", work)
            got_res_out = np.fromfile(work / "res_out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            got_norm = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 2048)
            wf = 1.0 + bf16_bits_to_f32_np(w_gemma).astype(np.float64)
            rf = bf16_bits_to_f32_np(got_res_out).astype(np.float64)
            ref_norm = f32_to_bf16_bits_np(
                (rf / np.sqrt(np.mean(rf * rf, axis=-1, keepdims=True) + 1e-6) * wf).astype(np.float32)
            )
            self.assertLessEqual(_max_bf16_ulp(got_norm, ref_norm), 1)

            # 17. qsa_q_norm_rope_block (Gemma Q-norm D=256 + partial NeoX RoPE rotary_dim=64, gate untouched)
            rows = 4
            qg = f32_to_bf16_bits_np(rng.normal(0.0, 0.6, size=(rows, 16, 2, 256)).astype(np.float32))
            q_norm_w = f32_to_bf16_bits_np(rng.normal(0.0, 0.2, size=(256,)).astype(np.float32))
            positions = np.array([0, 17, 4095, 64128], dtype=np.int32)
            qg.tofile(work / "qg.bin")
            q_norm_w.tofile(work / "q_norm_w.bin")
            positions.tofile(work / "positions.bin")
            self._run_op("qsa_q_norm_rope", work)
            got_qg = np.fromfile(work / "qg_out.bin", dtype=np.uint16).reshape(rows, 16, 2, 256)
            self.assertTrue(np.array_equal(got_qg[:, :, 1, :], qg[:, :, 1, :]))  # gate untouched
            inv_freq = 1.0 / (10_000_000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0))
            qw = 1.0 + bf16_bits_to_f32_np(q_norm_w).astype(np.float64)
            qf = bf16_bits_to_f32_np(qg[:, :, 0, :]).astype(np.float64)
            qy = qf / np.sqrt(np.mean(qf * qf, axis=-1, keepdims=True) + 1e-6) * qw
            ang = positions[:, None].astype(np.float64) * inv_freq[None, :]
            cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
            lo, hi = qy[:, :, :32], qy[:, :, 32:64]
            ref_q = np.concatenate([lo * cos - hi * sin, hi * cos + lo * sin, qy[:, :, 64:]], axis=-1)
            self.assertLessEqual(_max_bf16_ulp(got_qg[:, :, 0, :], f32_to_bf16_bits_np(ref_q.astype(np.float32))), 1)

            # 18+19. qsa_sparse_attn_split + merge_gate (splits=4, context gating b=0 active / b=1 gated off)
            max_ctx = 48
            num_layers = 5
            layer_idx = 2
            splits = 4
            qg_a = f32_to_bf16_bits_np(rng.normal(0.0, 0.4, size=(batch, 8, 16, 2, 256)).astype(np.float32))
            k_cache = f32_to_bf16_bits_np(rng.normal(0.0, 0.4, size=(2, max_ctx, 2, 256)).astype(np.float32))
            v_cache = f32_to_bf16_bits_np(rng.normal(0.0, 0.4, size=(2, max_ctx, 2, 256)).astype(np.float32))
            slot_sel = np.full((2, num_layers, 2052), -1, dtype=np.int32)
            # Populate sparse picks (including out-of-range >= anchor and -1 padding) for slot 1 (b=0).
            # Target QSA selector stores valid entry count in sel_row[2051] (index 2051).
            picks = np.array([0, 3, 7, 15, 22, 31, 40, 45], dtype=np.int32)
            slot_sel[1, layer_idx, : len(picks)] = picks
            slot_sel[1, layer_idx, 12] = 5  # exercise split 3 when sel_count=16, splits=4
            slot_sel[1, layer_idx, 16] = 2  # index >= sel_count -> MUST be ignored!
            slot_sel[1, layer_idx, 2051] = 16  # valid count = 16 (NEVER a key position!)
            # Poison positions 2 (>= sel_count) and 16 (== sel_row[2051] count scalar) so any bug explodes!
            v_cache[1, 2, :, :] = f32_to_bf16_bits_np(np.full((2, 256), 1000.0, dtype=np.float32))
            v_cache[1, 16, :, :] = f32_to_bf16_bits_np(np.full((2, 256), 1000.0, dtype=np.float32))
            anchors = np.array([35, 10], dtype=np.int32)  # picks 40 & 45 must be masked (>= 35)
            qg_a.tofile(work / "qg.bin")
            k_cache.tofile(work / "k_cache.bin")
            v_cache.tofile(work / "v_cache.bin")
            slot_sel.tofile(work / "slot_sel.bin")
            slots.tofile(work / "slots.bin")
            anchors.tofile(work / "anchors.bin")
            ctx_lens.tofile(work / "ctx_lens.bin")
            np.array([layer_idx, num_layers, max_ctx, 50, splits, batch], dtype=np.uint32).tofile(
                work / "params.bin"
            )
            self._run_op("qsa_sparse_attn", work)
            got_out = np.fromfile(work / "out.bin", dtype=np.uint16).reshape(batch, 8, 16, 256)
            # b=1 has ctx_len=10 < min_ctx=50 -> must be exact 0.0!
            self.assertTrue(np.all(got_out[1] == 0))
            # b=0 exact reference over valid picks [0, 3, 7, 15, 22, 31, 5]
            valid_picks = [0, 3, 7, 15, 22, 31, 5]
            for s in range(8):
                for h in range(16):
                    kvh = h // 8
                    qv = bf16_bits_to_f32_np(qg_a[0, s, h, 0]).astype(np.float64)
                    gv = bf16_bits_to_f32_np(qg_a[0, s, h, 1]).astype(np.float64)
                    ks = bf16_bits_to_f32_np(k_cache[1, valid_picks, kvh]).astype(np.float64)
                    vs = bf16_bits_to_f32_np(v_cache[1, valid_picks, kvh]).astype(np.float64)
                    sc = (ks @ qv) / np.sqrt(256.0)
                    sc = sc - np.max(sc)
                    w_att = np.exp(sc)
                    w_att = w_att / np.sum(w_att)
                    o = (w_att @ vs) * (1.0 / (1.0 + np.exp(-gv)))
                    ref_o = f32_to_bf16_bits_np(o.astype(np.float32))
                    got_f = bf16_bits_to_f32_np(got_out[0, s, h])
                    self.assertTrue(np.allclose(got_f, o, rtol=1e-2, atol=1e-5))
                    non_tiny = np.abs(o) >= 1e-4
                    if np.any(non_tiny):
                        self.assertLessEqual(
                            _max_bf16_ulp(got_out[0, s, h][non_tiny], ref_o[non_tiny]), 1
                        )


if __name__ == "__main__":
    unittest.main()
