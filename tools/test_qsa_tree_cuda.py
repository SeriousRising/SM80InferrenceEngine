#!/usr/bin/env python3
"""Isolated SM80 parity harness for MTP Tree Speculation CUDA kernels.

Default behavior is a dry run that prints the test matrix without touching GPUs.
Pass --execute in an approved SM80 GPU window to compile or load `gdn_cuda`,
`qsa_cuda`, and `topk_cuda`, assert 0 B local memory on every tree entry, and
verify exact branch-vs-autoregressive parity across all 9 tree kernels:
  - gdn_recurrent_warp_tree_k8
  - gdn_conv_prepare_ba_tree_k8_cuda
  - ple_short_conv_tree_k8_cuda (including in-place out == outer_residual alias)
  - qsa_qk_norm_rope_cache_tree_cuda
  - qsa_index_prep_tree_cuda
  - qsa_tree_block_scores_cuda (including Layer-48 frontier sentinel -2)
  - qsa_tree_remap_selection_cuda
  - qsa_tree_commit_compact_cuda (KV + compressed + ring + optional streams_a)
  - lm_topk20_penalized_tree_split_cuda (+ lm_topk20_penalized_merge_cuda)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TREE_TOPOLOGIES = {
    "deep-asym": [-1, 0, 1, 2, 3, 4, 0, 6],
    "fork2": [-1, 0, 1, 2, 3, 1, 0, 6],
    "fork5": [-1, 0, 1, 2, 0],
    "bal2": [-1, 0, 1, 2, 3, 0, 5, 6],
    "wide3": [-1, 0, 1, 2, 3, 0, 5, 0],
    "bush": [-1, 0, 1, 2, 1, 0, 5, 0],
}

TREE_CASES = [
    {"pack": "gdn_cuda", "kernel": "gdn_recurrent_warp_tree_k8", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "gdn_cuda", "kernel": "gdn_conv_prepare_ba_tree_k8_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "gdn_cuda", "kernel": "ple_short_conv_tree_k8_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_qk_norm_rope_cache_tree_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_index_prep_tree_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_block_scores_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_remap_selection_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_commit_compact_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "topk_cuda", "kernel": "lm_topk20_penalized_tree_split_cuda", "topologies": list(TREE_TOPOLOGIES)},
]

CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
RMS_EPS = 1e-6


def tree_path(parents: list[int], node: int) -> list[int]:
    path: list[int] = []
    cur = node
    while cur >= 0:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path


def tree_depths(parents: list[int]) -> list[int]:
    return [len(tree_path(parents, i)) - 1 for i in range(len(parents))]


def tree_conv_ancestors(parents: list[int]) -> list[list[int]]:
    """Return [M, 3] ancestor indices at distances (3, 2, 1); negative encodes committed history."""
    out: list[list[int]] = []
    for node in range(len(parents)):
        p = tree_path(parents, node)
        # p[-1] is self; preceding ancestors are p[:-1].
        anc = []
        for dist in (3, 2, 1):
            idx = len(p) - 1 - dist
            anc.append(p[idx] if idx >= 0 else idx)
        out.append(anc)
    return out


def tree_ple_ancestors(parents: list[int]) -> list[list[int]]:
    """Return [M, 10] ancestor indices at distances d = 0..9; negative encodes committed state."""
    out: list[list[int]] = []
    for node in range(len(parents)):
        p = tree_path(parents, node)
        row = []
        for dist in range(10):
            idx = len(p) - 1 - dist
            row.append(p[idx] if idx >= 0 else idx)
        out.append(row)
    return out


def tree_presence_anc_masks(parents: list[int]) -> list[int]:
    """Bitmask of inclusive ancestors (self + strict ancestors) in the current step for each node."""
    masks: list[int] = []
    for node in range(len(parents)):
        mask = 0
        cur = node
        while cur >= 0:
            mask |= 1 << cur
            cur = parents[cur]
        masks.append(mask)
    return masks


class CudaDriver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result: int) -> None:
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load_pack(
        self, directory: Path
    ) -> tuple[list[ctypes.c_void_p], dict[str, tuple[dict[str, Any], ctypes.c_void_p]]]:
        modules: dict[str, ctypes.c_void_p] = {}
        digests: dict[str, str] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in modules:
                image = (directory / cubin_name).read_bytes()
                digests[cubin_name] = hashlib.sha256(image).hexdigest()
                module = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), image))
                modules[cubin_name] = module
            if digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"hash mismatch for {spec['name']} in {directory}")
            fn = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn),
                    modules[cubin_name],
                    spec["entry_symbol"].encode(),
                )
            )
            functions[spec["name"]] = (spec, fn)
        return list(modules.values()), functions

    def unload(self, modules: list[ctypes.c_void_p]) -> None:
        for mod in modules:
            self.check(self.lib.cuModuleUnload(mod))

    def local_size_bytes(self, fn: ctypes.c_void_p) -> int:
        val = ctypes.c_int(-1)
        self.check(
            self.lib.cuFuncGetAttribute(ctypes.byref(val), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)
        )
        return int(val.value)

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        arguments: list[Any],
        stream_ptr: int,
    ) -> None:
        import torch

        spec, fn = entry
        if len(arguments) != len(spec["arguments"]):
            raise AssertionError(
                f"{spec['name']}: expected {len(spec['arguments'])} args, got {len(arguments)}"
            )
        values = []
        for value, arg_spec in zip(arguments, spec["arguments"], strict=True):
            kind = arg_spec["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind == "fp32":
                values.append(ctypes.c_float(float(value)))
            elif kind == "fp64":
                values.append(ctypes.c_double(float(value)))
            elif kind == "i64":
                values.append(ctypes.c_int64(int(value)))
            elif kind == "u64":
                values.append(ctypes.c_uint64(int(value)))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise ValueError(f"unsupported arg type {kind}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        block_x = int(spec["num_warps"]) * 32
        shared = int(spec["shared_memory_bytes"])
        self.check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block_x,
                1,
                1,
                shared,
                ctypes.c_void_p(stream_ptr),
                pointers,
                None,
            )
        )


def _bf16_max_ulp_diff(got, ref) -> int:
    """Exact BF16 ULP distance (treating -0.0 and +0.0 as equal, 0 ULP)."""
    import torch

    if torch.isnan(got).any() or torch.isnan(ref).any():
        raise AssertionError("NaN detected in BF16 parity comparison")

    def to_ordered(t):
        bits = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        bits = torch.where(bits == 0x8000, torch.zeros_like(bits), bits)
        neg = (bits & 0x8000) != 0
        return torch.where(neg, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)

    return int((to_ordered(got) - to_ordered(ref)).abs().max().item())


def _norm_rope_bf16_128_ref(x, weight, cos_sin, pos: int, eps: float = RMS_EPS):
    import torch

    xf = x.float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    w = weight.float() + 1.0
    y = (xf * inv_rms * w).to(torch.bfloat16).float()
    y_rot = y.clone()
    cos_v = cos_sin[pos, :32].float()
    sin_v = cos_sin[pos, 32:64].float()
    y0 = y[..., :32]
    y1 = y[..., 32:64]
    d0 = (y0 * cos_v).to(torch.bfloat16).float()
    c0 = (y1 * sin_v).to(torch.bfloat16).float()
    d1 = (y1 * cos_v).to(torch.bfloat16).float()
    c1 = (y0 * sin_v).to(torch.bfloat16).float()
    y_rot[..., :32] = (d0 - c0).to(torch.bfloat16).float()
    y_rot[..., 32:64] = (d1 + c1).to(torch.bfloat16).float()
    return y_rot.to(torch.bfloat16)


def verify_gdn_tree_kernels(
    drv: CudaDriver,
    fns: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    stream_ptr: int,
) -> dict[str, Any]:
    import torch

    device = "cuda"
    H, HV, K, V = 16, 48, 128, 128
    CONV_DIM = 10240
    QKVZ_STRIDE = 16384
    STATE_LEN = 7
    PLE_CHANNELS = 10240
    PLE_STATE_LEN = 9
    Q_SCALE = 1.0 / math.sqrt(K)
    gen = torch.Generator(device=device).manual_seed(20261128)

    results: dict[str, Any] = {}

    # 1. gdn_conv_prepare_ba_tree_k8_cuda vs branch-by-branch linear gdn_conv_prepare_ba_k8_cuda
    conv_tree_fn = fns["gdn_conv_prepare_ba_tree_k8_cuda"]
    conv_lin_fn = fns["gdn_conv_prepare_ba_k8_cuda"]
    max_conv_q_diff = 0.0
    max_conv_k_diff = 0.0
    max_conv_v_diff = 0.0
    max_conv_snap_diff = 0.0
    for topo_name, parents in TREE_TOPOLOGIES.items():
        M = len(parents)
        x = torch.randn((M, QKVZ_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        w = torch.randn((CONV_DIM, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        conv_state_init = torch.randn(
            (2, CONV_DIM, STATE_LEN), dtype=torch.bfloat16, device=device, generator=gen
        ) * 0.5
        conv_state_tree = conv_state_init.clone()
        conv_indices = torch.full((1, 8), 1, dtype=torch.int32, device=device)
        num_acc = torch.tensor([1], dtype=torch.int32, device=device)
        cu = torch.tensor([0, M], dtype=torch.int32, device=device)
        snap_tree = torch.zeros((1, 8, CONV_DIM, 3), dtype=torch.bfloat16, device=device)
        o_tree = torch.zeros((M, CONV_DIM), dtype=torch.bfloat16, device=device)
        q_tree = torch.zeros((M, H * K), dtype=torch.float32, device=device)
        k_tree = torch.zeros((M, H * K), dtype=torch.float32, device=device)
        v_tree = torch.zeros((M, HV * V), dtype=torch.bfloat16, device=device)
        a_log = torch.randn((HV,), dtype=torch.float32, device=device, generator=gen) * 0.5
        ba = torch.randn((M, 2 * HV), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        dt_bias = torch.randn((HV,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        decay_tree = torch.zeros((M, HV), dtype=torch.float32, device=device)
        beta_tree = torch.zeros((M, HV), dtype=torch.float32, device=device)
        anc_t = torch.tensor(tree_conv_ancestors(parents), dtype=torch.int32, device=device)

        drv.launch(
            conv_tree_fn,
            (1, 80, 1),
            [
                x, w, conv_state_tree, conv_indices, num_acc, cu, snap_tree, o_tree,
                q_tree, k_tree, v_tree, a_log, ba, dt_bias, decay_tree, beta_tree,
                Q_SCALE, 1.0, 20.0, 1, 2, QKVZ_STRIDE, CONV_DIM, anc_t,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()
        # Tree conv must leave conv_state read-only!
        if not torch.equal(conv_state_tree, conv_state_init):
            raise AssertionError(f"gdn_conv_prepare_ba_tree_k8_cuda mutated conv_state on {topo_name}")

        # Verify each node against running linear gdn_conv_prepare_ba_k8_cuda along its branch path.
        for node in range(M):
            path = tree_path(parents, node)
            L = len(path)
            path_t = torch.tensor(path, dtype=torch.long, device=device)
            x_b = x.index_select(0, path_t).contiguous()
            ba_b = ba.index_select(0, path_t).contiguous()
            cs_b = conv_state_init.clone()
            cu_b = torch.tensor([0, L], dtype=torch.int32, device=device)
            snap_b = torch.zeros((1, 8, CONV_DIM, 3), dtype=torch.bfloat16, device=device)
            o_b = torch.zeros((L, CONV_DIM), dtype=torch.bfloat16, device=device)
            q_b = torch.zeros((L, H * K), dtype=torch.float32, device=device)
            k_b = torch.zeros((L, H * K), dtype=torch.float32, device=device)
            v_b = torch.zeros((L, HV * V), dtype=torch.bfloat16, device=device)
            dec_b = torch.zeros((L, HV), dtype=torch.float32, device=device)
            bet_b = torch.zeros((L, HV), dtype=torch.float32, device=device)

            drv.launch(
                conv_lin_fn,
                (1, 80, 1),
                [
                    x_b, w, cs_b, conv_indices, num_acc, cu_b, snap_b, o_b,
                    q_b, k_b, v_b, a_log, ba_b, dt_bias, dec_b, bet_b,
                    Q_SCALE, 1.0, 20.0, 1, 2, QKVZ_STRIDE, CONV_DIM,
                ],
                stream_ptr,
            )
            torch.cuda.synchronize()
            qd = (q_tree[node] - q_b[L - 1]).abs().max().item()
            kd = (k_tree[node] - k_b[L - 1]).abs().max().item()
            vd = (v_tree[node].float() - v_b[L - 1].float()).abs().max().item()
            sd = (snap_tree[0, node].float() - snap_b[0, L - 1].float()).abs().max().item()
            max_conv_q_diff = max(max_conv_q_diff, qd)
            max_conv_k_diff = max(max_conv_k_diff, kd)
            max_conv_v_diff = max(max_conv_v_diff, vd)
            max_conv_snap_diff = max(max_conv_snap_diff, sd)
            if not (
                torch.equal(o_tree[node], o_b[L - 1])
                and torch.equal(v_tree[node], v_b[L - 1])
                and torch.equal(snap_tree[0, node], snap_b[0, L - 1])
                and torch.equal(decay_tree[node], dec_b[L - 1])
                and torch.equal(beta_tree[node], bet_b[L - 1])
                and math.isfinite(qd)
                and math.isfinite(kd)
                and math.isfinite(vd)
                and math.isfinite(sd)
                and qd == 0.0
                and kd == 0.0
            ):
                raise AssertionError(
                    f"gdn_conv_prepare_ba_tree_k8_cuda mismatch on {topo_name} node={node}: "
                    f"qd={qd} kd={kd} vd={vd} sd={sd}"
                )
    results["gdn_conv_prepare_ba_tree_k8_cuda"] = {
        "bit_exact": True,
        "max_q_diff": max_conv_q_diff,
        "max_k_diff": max_conv_k_diff,
        "max_v_diff": max_conv_v_diff,
        "max_snap_diff": max_conv_snap_diff,
    }

    # 2. gdn_recurrent_warp_tree_k8 vs branch-by-branch linear gdn_recurrent_warp_k8
    rec_tree_fn = fns["gdn_recurrent_warp_tree_k8"]
    rec_lin_fn = fns["gdn_recurrent_warp_k8"]
    v_tiles = int(rec_tree_fn[0]["constexprs"]["V_TILES"])
    max_rec_o_diff = 0.0
    max_rec_h_diff = 0.0
    for topo_name, parents in TREE_TOPOLOGIES.items():
        M = len(parents)
        decay = torch.rand((M, HV), dtype=torch.float32, device=device, generator=gen) * 0.5 + 0.4
        beta = torch.rand((M, HV), dtype=torch.float32, device=device, generator=gen) * 0.5 + 0.1
        q = torch.randn((M, H, K), dtype=torch.float32, device=device, generator=gen) * 0.1
        k = torch.randn((M, H, K), dtype=torch.float32, device=device, generator=gen) * 0.1
        v = torch.randn((M, HV, V), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        # 10 state rows: 0=null, 1=init, 2..9=nodes 0..7 (mirrors c1_shared_recurrent_k8!)
        h_init = torch.randn((10, HV, V, K), dtype=torch.float32, device=device, generator=gen) * 0.2
        h_tree = h_init.clone()
        o_tree = torch.zeros((M, HV, V), dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, M], dtype=torch.int32, device=device)
        # Test BOTH num_accepted_tokens=1 (init_slot == ssm_idx[0]) AND num_accepted_tokens=3
        # (init_slot == ssm_idx[2], matching post-accept multi-token MTP rounds).
        for init_accepted in (1, 3):
            h_tree = h_init.clone()
            o_tree = torch.zeros((M, HV, V), dtype=torch.bfloat16, device=device)
            ssm_idx = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32, device=device)
            num_acc = torch.tensor([init_accepted], dtype=torch.int32, device=device)
            parents_t = torch.tensor(parents, dtype=torch.int32, device=device)
            drv.launch(
                rec_tree_fn,
                (v_tiles, HV, 1),
                [decay, beta, q, k, v, o_tree, h_tree, h_tree, cu, ssm_idx, num_acc, 1, M, parents_t],
                stream_ptr,
            )
            torch.cuda.synchronize()

            for node in range(M):
                path = tree_path(parents, node)
                L = len(path)
                path_t = torch.tensor(path, dtype=torch.long, device=device)
                h_lin = h_init.clone()
                o_lin = torch.zeros((L, HV, V), dtype=torch.bfloat16, device=device)
                cu_b = torch.tensor([0, L], dtype=torch.int32, device=device)
                ssm_b = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32, device=device)
                drv.launch(
                    rec_lin_fn,
                    (v_tiles, HV, 1),
                    [
                        decay.index_select(0, path_t).contiguous(),
                        beta.index_select(0, path_t).contiguous(),
                        q.index_select(0, path_t).contiguous(),
                        k.index_select(0, path_t).contiguous(),
                        v.index_select(0, path_t).contiguous(),
                        o_lin,
                        h_lin,
                        h_lin,
                        cu_b,
                        ssm_b,
                        num_acc,
                        1,
                        L,
                    ],
                    stream_ptr,
                )
                torch.cuda.synchronize()
                od = (o_tree[node].float() - o_lin[L - 1].float()).abs().max().item()
                hd = (h_tree[ssm_idx[0, node].item()] - h_lin[ssm_b[0, L - 1].item()]).abs().max().item()
                max_rec_o_diff = max(max_rec_o_diff, od)
                max_rec_h_diff = max(max_rec_h_diff, hd)
                if not math.isfinite(od) or not math.isfinite(hd) or od != 0.0 or hd != 0.0:
                    raise AssertionError(
                        f"gdn_recurrent_warp_tree_k8 mismatch on {topo_name} init_acc={init_accepted} "
                        f"node={node}: od={od} hd={hd}"
                    )
    results["gdn_recurrent_warp_tree_k8"] = {
        "bit_exact": True,
        "max_o_diff": max_rec_o_diff,
        "max_h_diff": max_rec_h_diff,
    }

    # 3. ple_short_conv_tree_k8_cuda (both out-of-place AND in-place out == outer_residual)
    ple_fn = fns["ple_short_conv_tree_k8_cuda"]
    for topo_name, parents in TREE_TOPOLOGIES.items():
        M = len(parents)
        x = torch.randn((M, PLE_CHANNELS), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        state = torch.randn((2, PLE_CHANNELS, PLE_STATE_LEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        w = torch.randn((PLE_CHANNELS, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        res = torch.randn((M, PLE_CHANNELS), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        outer_init = torch.randn((M, PLE_CHANNELS), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        state_idx = torch.tensor([1], dtype=torch.int32, device=device)
        tok_req = torch.zeros((M,), dtype=torch.int32, device=device)
        q_start = torch.tensor([0, M], dtype=torch.int32, device=device)
        ple_anc = tree_ple_ancestors(parents)
        ple_anc_t = torch.tensor(ple_anc, dtype=torch.int32, device=device)

        # Reference oracle matching ple_short_conv_tree_k8_cuda BF16 rounding order.
        ref_out = torch.empty_like(outer_init)
        ref_hist = torch.empty((1, 8, PLE_CHANNELS, PLE_STATE_LEN), dtype=torch.bfloat16, device=device)
        wf = w.float()
        for t in range(M):
            def tap(d: int):
                a = ple_anc[t][d]
                return x[a] if a >= 0 else state[1, :, PLE_STATE_LEN + a]

            acc = (
                wf[:, 0] * tap(9).float()
                + wf[:, 1] * tap(6).float()
                + wf[:, 2] * tap(3).float()
                + wf[:, 3] * tap(0).float()
            )
            conv = acc.to(torch.bfloat16).float()
            silu = (conv / (1.0 + torch.exp(-conv))).to(torch.bfloat16)
            ple_out = (res[t].float() + silu.float()).to(torch.bfloat16)
            ref_out[t] = (outer_init[t].float() + ple_out.float()).to(torch.bfloat16)
            for i in range(PLE_STATE_LEN):
                ref_hist[0, t, :, i] = tap(PLE_STATE_LEN - 1 - i)

        for in_place in (False, True):
            outer = outer_init.clone()
            out = outer if in_place else torch.empty_like(outer_init)
            hist = torch.zeros((1, 8, PLE_CHANNELS, PLE_STATE_LEN), dtype=torch.bfloat16, device=device)
            drv.launch(
                ple_fn,
                (M, 80, 1),
                [x, state, w, res, outer, out, hist, state_idx, tok_req, q_start, ple_anc_t, M],
                stream_ptr,
            )
            torch.cuda.synchronize()
            if not torch.equal(hist[0, :M].view(torch.int16), ref_hist[0, :M].view(torch.int16)):
                raise AssertionError(f"ple_short_conv_tree_k8_cuda history mismatch on {topo_name}")
            ulp = _bf16_max_ulp_diff(out, ref_out)
            if ulp > 1:
                raise AssertionError(
                    f"ple_short_conv_tree_k8_cuda out mismatch on {topo_name} in_place={in_place}: max_ulp={ulp}"
                )
    results["ple_short_conv_tree_k8_cuda"] = {"passed": True, "max_ulp_bound": 1, "tested_in_place_alias": True}
    return results


def verify_qsa_tree_kernels(
    drv: CudaDriver,
    fns: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    stream_ptr: int,
) -> dict[str, Any]:
    import torch

    device = "cuda"
    HEADS, KV_HEADS, D, ROT = 24, 2, 256, 64
    INDEX_HEADS, INDEX_DIM, RATIO, RING, PAGE = 4, 128, 4, 8, 64
    QKV_STRIDE = 13952
    INDEX_Q_OFFSET = 2 * HEADS * D + 2 * KV_HEADS * D
    INDEX_K_OFFSET = INDEX_Q_OFFSET + INDEX_HEADS * INDEX_DIM
    SEL_STRIDE = 2052
    HC_WIDTH = 10240
    gen = torch.Generator(device=device).manual_seed(20261129)

    angles = torch.rand((4096, ROT // 2), dtype=torch.float32, device=device, generator=gen) * (2.0 * math.pi)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16).contiguous()
    q_norm = torch.randn((D,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    k_norm = torch.randn((D,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    iq_norm = torch.randn((INDEX_DIM,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    ik_norm = torch.randn((INDEX_DIM,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2

    results: dict[str, Any] = {}

    # 4. qsa_qk_norm_rope_cache_tree_cuda (with non-identity permuted page table)
    qk_fn = fns["qsa_qk_norm_rope_cache_tree_cuda"]
    max_q_ulp = 0
    max_k_ulp = 0
    perm_pages = [2, 0, 3, 1]
    for topo_name, parents in TREE_TOPOLOGIES.items():
        M = len(parents)
        depths = tree_depths(parents)
        base_len = 126
        rope_pos = torch.tensor([base_len + d for d in depths], dtype=torch.int32, device=device)
        cache_pos = torch.tensor([base_len + i for i in range(M)], dtype=torch.int32, device=device)
        tok_req = torch.zeros((M,), dtype=torch.int32, device=device)
        page_stride = len(perm_pages)
        page_table = torch.tensor([perm_pages], dtype=torch.int32, device=device)
        qkv = torch.randn((M, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        q_out = torch.zeros((M, HEADS, D), dtype=torch.bfloat16, device=device)
        k_cache = torch.zeros((page_stride * PAGE, KV_HEADS, D), dtype=torch.bfloat16, device=device)
        v_cache = torch.zeros((page_stride * PAGE, KV_HEADS, D), dtype=torch.bfloat16, device=device)

        drv.launch(
            qk_fn,
            (M, 28, 1),
            [
                qkv, q_norm, k_norm, cos_sin, rope_pos, cache_pos, tok_req, page_table,
                page_stride, q_out, k_cache, v_cache, RMS_EPS,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()

        for t in range(M):
            rp = int(rope_pos[t].item())
            cp = int(cache_pos[t].item())
            phys_row = perm_pages[cp // PAGE] * PAGE + (cp % PAGE)
            cos_v = cos_sin[rp, :32].float()
            sin_v = cos_sin[rp, 32:64].float()
            # V must be bit-exact copy at physical page-mapped cache_pos = base_len + t.
            for kh in range(KV_HEADS):
                v_off = 2 * HEADS * D + (KV_HEADS + kh) * D
                if not torch.equal(
                    v_cache[phys_row, kh].view(torch.int16),
                    qkv[t, v_off : v_off + D].view(torch.int16),
                ):
                    raise AssertionError(f"v_cache mismatch on {topo_name} node={t}")
            # Q and K norm+RoPE at rope_pos = base_len + depth[t].
            for h in range(HEADS):
                xf = qkv[t, h * 2 * D : h * 2 * D + D].float()
                inv = torch.rsqrt((xf * xf).mean() + RMS_EPS)
                y = (xf * inv * (q_norm.float() + 1.0)).to(torch.bfloat16).float()
                ref = y.clone()
                ref[:32] = y[:32] * cos_v - y[32:64] * sin_v
                ref[32:64] = y[32:64] * cos_v + y[:32] * sin_v
                ulp = _bf16_max_ulp_diff(q_out[t, h], ref.to(torch.bfloat16))
                max_q_ulp = max(max_q_ulp, ulp)
                if ulp > 1:
                    raise AssertionError(f"q_out mismatch on {topo_name} node={t} h={h}: ulp={ulp}")
            for kh in range(KV_HEADS):
                k_off = 2 * HEADS * D + kh * D
                xf = qkv[t, k_off : k_off + D].float()
                inv = torch.rsqrt((xf * xf).mean() + RMS_EPS)
                y = (xf * inv * (k_norm.float() + 1.0)).to(torch.bfloat16).float()
                ref = y.clone()
                ref[:32] = y[:32] * cos_v - y[32:64] * sin_v
                ref[32:64] = y[32:64] * cos_v + y[:32] * sin_v
                ulp = _bf16_max_ulp_diff(k_cache[phys_row, kh], ref.to(torch.bfloat16))
                max_k_ulp = max(max_k_ulp, ulp)
                if ulp > 1:
                    raise AssertionError(f"k_cache mismatch on {topo_name} node={t} kh={kh}: ulp={ulp}")
    results["qsa_qk_norm_rope_cache_tree_cuda"] = {
        "max_q_ulp": max_q_ulp,
        "max_k_ulp": max_k_ulp,
        "permuted_page_table": perm_pages,
    }

    # 5. qsa_index_prep_tree_cuda + 6. qsa_tree_block_scores_cuda
    prep_fn = fns["qsa_index_prep_tree_cuda"]
    score_fn = fns["qsa_tree_block_scores_cuda"]
    max_iq_ulp = 0
    max_comp_ulp = 0
    max_score_err = 0.0
    for base_len in (126, 127, 128, 129, 2047):
        for topo_name, parents in TREE_TOPOLOGIES.items():
            M = len(parents)
            depths = tree_depths(parents)
            rope_pos = torch.tensor([base_len + d for d in depths], dtype=torch.int32, device=device)
            tok_req = torch.zeros((M,), dtype=torch.int32, device=device)
            q_start = torch.tensor([0, M], dtype=torch.int32, device=device)
            req_slot = torch.tensor([0], dtype=torch.int32, device=device)
            conv_anc = tree_conv_ancestors(parents)
            conv_anc_t = torch.tensor(conv_anc, dtype=torch.int32, device=device)
            qkv = torch.randn((M, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            ring_init = torch.randn((1, RING, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            ring = ring_init.clone()
            ring_snap = torch.zeros((1, 8, INDEX_DIM), dtype=torch.bfloat16, device=device)
            tree_comp = torch.zeros((1, 8, INDEX_DIM), dtype=torch.bfloat16, device=device)
            index_q = torch.zeros((M, INDEX_HEADS, INDEX_DIM), dtype=torch.bfloat16, device=device)

            drv.launch(
                prep_fn,
                (M, 5, 1),
                [
                    qkv, iq_norm, ik_norm, cos_sin, rope_pos, tok_req, q_start, req_slot,
                    conv_anc_t, index_q, ring, ring_snap, tree_comp, RMS_EPS, 8,
                ],
                stream_ptr,
            )
            torch.cuda.synchronize()

            if not torch.equal(ring.view(torch.int16), ring_init.view(torch.int16)):
                raise AssertionError(f"qsa_index_prep_tree_cuda mutated ring on {topo_name}")
            for t in range(M):
                rp = int(rope_pos[t].item())
                raw_k = qkv[t, INDEX_K_OFFSET : INDEX_K_OFFSET + INDEX_DIM]
                if not torch.equal(ring_snap[0, t].view(torch.int16), raw_k.view(torch.int16)):
                    raise AssertionError(f"ring_snap mismatch on {topo_name} node={t}")
                for h in range(INDEX_HEADS):
                    xq = qkv[t, INDEX_Q_OFFSET + h * INDEX_DIM : INDEX_Q_OFFSET + (h + 1) * INDEX_DIM]
                    ref_q = _norm_rope_bf16_128_ref(xq, iq_norm, cos_sin, rp)
                    ulp = _bf16_max_ulp_diff(index_q[t, h], ref_q)
                    max_iq_ulp = max(max_iq_ulp, ulp)
                    if ulp > 1:
                        raise AssertionError(f"index_q mismatch on {topo_name} node={t}: ulp={ulp}")
                if ((rp + 1) & 3) == 0:
                    total = raw_k.float().clone()
                    for m in range(3):
                        anc = conv_anc[t][m]
                        if anc >= 0:
                            mk = qkv[anc, INDEX_K_OFFSET : INDEX_K_OFFSET + INDEX_DIM]
                        else:
                            p = rp - (3 - m)
                            mk = ring_init[0, p & 7]
                        total += mk.float()
                    pooled = (total * 0.25).to(torch.bfloat16)
                    ref_c = _norm_rope_bf16_128_ref(pooled, ik_norm, cos_sin, rp - 3)
                    ulp = _bf16_max_ulp_diff(tree_comp[0, t], ref_c)
                    max_comp_ulp = max(max_comp_ulp, ulp)
                    if ulp > 1:
                        raise AssertionError(
                            f"tree_compressed mismatch on {topo_name} base={base_len} node={t}: ulp={ulp}"
                        )

            # Now test qsa_tree_block_scores_cuda (including closed blocks AND sentinel -2).
            scores_stride = (base_len + 16) // RATIO + 4
            scores = torch.full((M, scores_stride), -99.0, dtype=torch.float32, device=device)
            closed_nodes = [[-1, -1] for _ in range(M)]
            closed_blocks = [[-1, -1] for _ in range(M)]
            for t in range(M):
                slot_idx = 0
                for anc in tree_path(parents, t):
                    rp = base_len + depths[anc]
                    if ((rp + 1) & 3) == 0 and slot_idx < 2:
                        closed_nodes[t][slot_idx] = anc
                        closed_blocks[t][slot_idx] = rp // RATIO
                        slot_idx += 1
            # Test sentinel -2 on node 0 slot 1 at an unused logical block.
            sentinel_blk = scores_stride - 1
            closed_nodes[0][1] = -2
            closed_blocks[0][1] = sentinel_blk
            cn_t = torch.tensor(closed_nodes, dtype=torch.int32, device=device)
            cb_t = torch.tensor(closed_blocks, dtype=torch.int32, device=device)
            drv.launch(
                score_fn,
                (M, 2, 1),
                [index_q, tree_comp, tok_req, req_slot, cn_t, cb_t, scores, scores_stride, 8],
                stream_ptr,
            )
            torch.cuda.synchronize()
            expected_sentinel = torch.tensor(1.0e30, dtype=torch.float32).item()
            if scores[0, sentinel_blk].item() != expected_sentinel:
                raise AssertionError(
                    f"sentinel -2 failed: got {scores[0, sentinel_blk].item()}, expected {expected_sentinel}"
                )
            for t in range(M):
                for s_i in range(2):
                    cn = closed_nodes[t][s_i]
                    cb = closed_blocks[t][s_i]
                    if cn >= 0 and cb >= 0:
                        dots = (index_q[t].float() * tree_comp[0, cn].float().unsqueeze(0)).sum(dim=-1)
                        ref_s = torch.clamp(dots, min=0.0).sum().item()
                        err = abs(scores[t, cb].item() - ref_s)
                        max_score_err = max(max_score_err, err)
                        if not math.isfinite(err) or err > 1e-3:
                            raise AssertionError(
                                f"qsa_tree_block_scores mismatch on {topo_name} t={t} cb={cb}: {err}"
                            )
    results["qsa_index_prep_tree_cuda"] = {"max_iq_ulp": max_iq_ulp, "max_comp_ulp": max_comp_ulp}
    results["qsa_tree_block_scores_cuda"] = {
        "max_score_err": max_score_err,
        "sentinel_minus_2_exact": True,
    }

    # 7. qsa_tree_remap_selection_cuda (with count > 256 to exercise the stride-256 loop!)
    remap_fn = fns["qsa_tree_remap_selection_cuda"]
    for topo_name, parents in TREE_TOPOLOGIES.items():
        M = len(parents)
        base_len = 400
        sel = torch.full((M, SEL_STRIDE), -1, dtype=torch.int32, device=device)
        path_slots = torch.full((M, 8), -1, dtype=torch.int32, device=device)
        ref_sel = sel.clone()
        for t in range(M):
            p = tree_path(parents, t)
            for d, anc in enumerate(p):
                path_slots[t, d] = base_len + anc
            # Populate 290 prefix positions + logical tree positions at indices 290.. (> 256!)
            prefix_entries = list(range(0, 290))
            entries = prefix_entries + [base_len + d for d in range(len(p))]
            sel[t, : len(entries)] = torch.tensor(entries, dtype=torch.int32, device=device)
            sel[t, SEL_STRIDE - 1] = len(entries)
            ref_entries = prefix_entries + [base_len + anc for anc in p]
            ref_sel[t, : len(ref_entries)] = torch.tensor(ref_entries, dtype=torch.int32, device=device)
            ref_sel[t, SEL_STRIDE - 1] = len(ref_entries)
        base_t = torch.tensor([base_len], dtype=torch.int32, device=device)
        drv.launch(remap_fn, (M, 1, 1), [sel, path_slots, base_t], stream_ptr)
        torch.cuda.synchronize()
        if not torch.equal(sel, ref_sel):
            raise AssertionError(f"qsa_tree_remap_selection_cuda mismatch on {topo_name}")
    results["qsa_tree_remap_selection_cuda"] = {"bit_exact": True, "exercised_stride_256": True}

    # 8. qsa_tree_commit_compact_cuda (non-trivial accepted branches + optional streams_a)
    # Use torch.int16 for 16-bit bit-exact buffers and torch.int64 for *u64 pointer arrays (PyTorch CUDA safe).
    commit_fn = fns["qsa_tree_commit_compact_cuda"]
    num_layers = 3
    page_stride = 4  # 256 tokens/slot, 64 cblocks/slot
    for compact_streams in (0, 1):
        for base_len in (126, 127, 128, 129):
            for path in ([0], [0, 6, 7], [0, 1, 5], [0, 5, 6, 7], [0, 1, 2, 3, 4, 5]):
                slot = 1
                k_caches = [
                    torch.randint(-32768, 32767, (2 * page_stride * PAGE, KV_HEADS, D), dtype=torch.int16, device=device, generator=gen)
                    for _ in range(num_layers)
                ]
                v_caches = [
                    torch.randint(-32768, 32767, (2 * page_stride * PAGE, KV_HEADS, D), dtype=torch.int16, device=device, generator=gen)
                    for _ in range(num_layers)
                ]
                comp_caches = [
                    torch.zeros((2 * page_stride * (PAGE // RATIO), INDEX_DIM), dtype=torch.int16, device=device)
                    for _ in range(num_layers)
                ]
                tree_comps = [
                    torch.randint(-32768, 32767, (2, 8, INDEX_DIM), dtype=torch.int16, device=device, generator=gen)
                    for _ in range(num_layers)
                ]
                ring_snaps = [
                    torch.randint(-32768, 32767, (2, 8, INDEX_DIM), dtype=torch.int16, device=device, generator=gen)
                    for _ in range(num_layers)
                ]
                ring_caches = [
                    torch.zeros((2, RING, INDEX_DIM), dtype=torch.int16, device=device)
                    for _ in range(num_layers)
                ]
                k_orig = [t.clone() for t in k_caches]
                v_orig = [t.clone() for t in v_caches]
                streams_a = (
                    torch.randint(-32768, 32767, (8, HC_WIDTH), dtype=torch.int16, device=device, generator=gen)
                    if compact_streams
                    else None
                )
                streams_orig = streams_a.clone() if streams_a is not None else None

                k_ptrs = torch.tensor([t.data_ptr() for t in k_caches], dtype=torch.int64, device=device)
                v_ptrs = torch.tensor([t.data_ptr() for t in v_caches], dtype=torch.int64, device=device)
                c_ptrs = torch.tensor([t.data_ptr() for t in comp_caches], dtype=torch.int64, device=device)
                tc_ptrs = torch.tensor([t.data_ptr() for t in tree_comps], dtype=torch.int64, device=device)
                rs_ptrs = torch.tensor([t.data_ptr() for t in ring_snaps], dtype=torch.int64, device=device)
                rc_ptrs = torch.tensor([t.data_ptr() for t in ring_caches], dtype=torch.int64, device=device)

                path_packed = 0
                for k_i, node in enumerate(path):
                    path_packed |= (node & 0xF) << (4 * k_i)
                grid_y = num_layers + (1 if compact_streams else 0)
                drv.launch(
                    commit_fn,
                    (1, grid_y, 1),
                    [
                        k_ptrs, v_ptrs, c_ptrs, tc_ptrs, rs_ptrs, rc_ptrs,
                        streams_a if streams_a is not None else 0,
                        path_packed, slot, base_len, len(path), 8, page_stride, num_layers, compact_streams,
                    ],
                    stream_ptr,
                )
                torch.cuda.synchronize()

                slot_pos_base = slot * page_stride * PAGE
                slot_blk_base = slot * page_stride * (PAGE // RATIO)
                for lyr in range(num_layers):
                    for k_i, node in enumerate(path):
                        if not torch.equal(
                            k_caches[lyr][slot_pos_base + base_len + k_i],
                            k_orig[lyr][slot_pos_base + base_len + node],
                        ):
                            raise AssertionError(f"commit k_cache mismatch path={path} lyr={lyr} k={k_i}")
                        if not torch.equal(
                            v_caches[lyr][slot_pos_base + base_len + k_i],
                            v_orig[lyr][slot_pos_base + base_len + node],
                        ):
                            raise AssertionError(f"commit v_cache mismatch path={path} lyr={lyr} k={k_i}")
                        pos = base_len + k_i
                        if ((pos + 1) & 3) == 0:
                            if not torch.equal(
                                comp_caches[lyr][slot_blk_base + pos // RATIO],
                                tree_comps[lyr][slot, node],
                            ):
                                raise AssertionError(f"commit comp_cache mismatch path={path} pos={pos}")
                    last_pos = base_len + len(path) - 1
                    rem = (last_pos + 1) & 3
                    if rem > 0:
                        cnt = min(len(path), rem)
                        for k_i in range(len(path) - cnt, len(path)):
                            node = path[k_i]
                            if not torch.equal(
                                ring_caches[lyr][slot, (base_len + k_i) & 7],
                                ring_snaps[lyr][slot, node],
                            ):
                                raise AssertionError(f"commit ring mismatch path={path} k={k_i}")
                if streams_a is not None and streams_orig is not None:
                    for k_i, node in enumerate(path):
                        if not torch.equal(streams_a[k_i], streams_orig[node]):
                            raise AssertionError(f"commit streams_a mismatch path={path} k={k_i}")
    results["qsa_tree_commit_compact_cuda"] = {"bit_exact": True, "tested_streams_a": True}
    return results


def verify_topk_tree_kernel(
    drv: CudaDriver,
    fns: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    stream_ptr: int,
) -> dict[str, Any]:
    import torch

    device = "cuda"
    V = 248320
    SPLITS = 64
    TOPK = 20
    TOPK_STRIDE = 64
    split_fn = fns["lm_topk20_penalized_tree_split_cuda"]
    merge_fn = fns["lm_topk20_penalized_merge_cuda"]
    gen = torch.Generator(device=device).manual_seed(20261130)

    checked = 0
    for penalty in (1.5, 0.7):
        for topo_name, parents in TREE_TOPOLOGIES.items():
            M = len(parents)
            anc_masks = tree_presence_anc_masks(parents)
            logits = torch.randn((M, V), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
            # Inject ties, -0.0/+0.0 in top-20, and high-score sibling/ancestor collision tokens.
            step_tokens = [100 + i * 7 for i in range(M)]
            for r in range(M):
                for tok in step_tokens:
                    logits[r, tok] = torch.tensor(12.5, dtype=torch.bfloat16)
            # Row 1: negative background so -0.0 and +0.0 enter top-20 and exercise tie-breaking.
            logits[1].fill_(-5.0)
            logits[1, 41] = torch.tensor(-0.0, dtype=torch.bfloat16)
            logits[1, 43] = torch.tensor(0.0, dtype=torch.bfloat16)
            logits[1, 44] = torch.tensor(-0.0, dtype=torch.bfloat16)
            # Also test NaN handling on node 7 for bush topology.
            has_nan_row = topo_name == "bush"
            nan_idx = 12345
            if has_nan_row:
                logits[7, nan_idx] = float("nan")

            # Committed presence mask: build in int64, convert bit-exact to signed int32 words
            # (PyTorch CUDA/CPU avoids unsupported UInt32 bitwise ops).
            vocab_words = (V + 31) // 32
            mask_u32 = [0] * vocab_words
            seen_ids = [42, 500, 1000, 50000, 248319]
            for tid in seen_ids:
                mask_u32[tid >> 5] |= 1 << (tid & 31)
            mask_i32 = [w - 0x100000000 if w >= 0x80000000 else w for w in mask_u32]
            mask_dev = torch.tensor(mask_i32, dtype=torch.int32, device=device)
            step_tok_dev = torch.tensor(step_tokens, dtype=torch.int32, device=device)
            pen_dev = torch.tensor([penalty], dtype=torch.float32, device=device)
            anc_dev = torch.tensor(anc_masks, dtype=torch.int32, device=device)

            part_keys = torch.empty((M, SPLITS, TOPK), dtype=torch.int64, device=device)
            part_nan = torch.zeros((M, SPLITS), dtype=torch.int32, device=device)
            out_logits = torch.empty((M, TOPK_STRIDE), dtype=torch.float32, device=device)
            out_ids = torch.empty((M, TOPK_STRIDE), dtype=torch.int32, device=device)
            out_argmax = torch.empty((M,), dtype=torch.int32, device=device)
            dummy_map = torch.zeros((1,), dtype=torch.int32, device=device)

            drv.launch(
                split_fn,
                (SPLITS, M, 1),
                [logits, part_keys, part_nan, mask_dev, step_tok_dev, pen_dev, 1, V, anc_dev],
                stream_ptr,
            )
            drv.launch(
                merge_fn,
                (M, 1, 1),
                [part_keys, part_nan, out_logits, out_ids, out_argmax, dummy_map, SPLITS, V, 0],
                stream_ptr,
            )
            torch.cuda.synchronize()

            # Exact FP32 oracle with ancestor-only presence penalty (sibling isolation!).
            pen_t = torch.tensor(penalty, dtype=torch.float32)
            logits_cpu = logits.float().cpu()
            out_l_cpu = out_logits.cpu()
            out_i_cpu = out_ids.cpu()
            out_a_cpu = out_argmax.cpu()
            for r in range(M):
                # Slots 20..64 must be (-inf, 0).
                tail_l = out_l_cpu[r, TOPK:]
                tail_i = out_i_cpu[r, TOPK:]
                if not (torch.isneginf(tail_l).all() and (tail_i == 0).all()):
                    raise AssertionError(f"merge tail 20..64 invalid on {topo_name} r={r}")
                row = logits_cpu[r].clone()
                if torch.isnan(row).any():
                    if (
                        out_a_cpu[r].item() != nan_idx
                        or out_i_cpu[r, 0].item() != nan_idx
                        or not torch.isnan(out_l_cpu[r, 0])
                    ):
                        raise AssertionError(
                            f"NaN fallback mismatch on {topo_name} r={r}: "
                            f"argmax={out_a_cpu[r].item()} id0={out_i_cpu[r, 0].item()} val0={out_l_cpu[r, 0].item()}"
                        )
                    checked += 1
                    continue
                penalized_set = set(seen_ids)
                for p_idx in range(M):
                    if (anc_masks[r] >> p_idx) & 1:
                        penalized_set.add(step_tokens[p_idx])
                for tid in penalized_set:
                    row[tid] = (row[tid] - pen_t).item()
                # Normalize -0.0 to +0.0 matching f32_to_order_key.
                row = torch.where(row == 0.0, torch.zeros_like(row), row)
                vals, _ = torch.topk(row, k=TOPK, largest=True, sorted=True)
                cand_idxs = torch.nonzero(row >= vals[-1], as_tuple=False).squeeze(-1).tolist()
                pairs = sorted([(float(row[i].item()), -int(i)) for i in cand_idxs], reverse=True)[:TOPK]
                ref_vals = [p[0] for p in pairs]
                ref_ids = [-p[1] for p in pairs]
                got_vals = out_l_cpu[r, :TOPK].tolist()
                got_ids = out_i_cpu[r, :TOPK].tolist()
                if got_ids != ref_ids or got_vals != ref_vals or out_a_cpu[r].item() != ref_ids[0]:
                    raise AssertionError(
                        f"lm_topk20_penalized_tree_split_cuda mismatch on {topo_name} pen={penalty} r={r}:\n"
                        f"  got_ids={got_ids[:6]} ref_ids={ref_ids[:6]}\n"
                        f"  got_vals={got_vals[:6]} ref_vals={ref_vals[:6]}"
                    )
                checked += 1
    return {"bit_exact": True, "checked_rows": checked}


def execute_parity(
    gdn_pack: Path | None,
    qsa_pack: Path | None,
    topk_pack: Path | None,
) -> dict[str, Any]:
    import torch
    from tools.gdn_cuda import build_gdn_cuda
    from tools.qsa_cuda import build_qsa_cuda
    from tools.topk_cuda import build_topk_cuda

    torch.cuda.init()
    drv = CudaDriver()
    stream_ptr = int(torch.cuda.current_stream().cuda_stream)

    with tempfile.TemporaryDirectory(prefix="sm80_tree_parity_") as tmp:
        tmp_path = Path(tmp)
        gdn_dir = gdn_pack or (tmp_path / "gdn_cuda")
        qsa_dir = qsa_pack or (tmp_path / "qsa_cuda")
        topk_dir = topk_pack or (tmp_path / "topk_cuda")
        if gdn_pack is None:
            build_gdn_cuda(gdn_dir)
        if qsa_pack is None:
            build_qsa_cuda(qsa_dir)
        if topk_pack is None:
            build_topk_cuda(topk_dir)

        gdn_mods, gdn_fns = drv.load_pack(gdn_dir)
        qsa_mods, qsa_fns = drv.load_pack(qsa_dir)
        topk_mods, topk_fns = drv.load_pack(topk_dir)
        try:
            # Verify 0 B local memory on ALL 9 tree kernels.
            local_mem: dict[str, int] = {}
            for case in TREE_CASES:
                kname = case["kernel"]
                pool = {"gdn_cuda": gdn_fns, "qsa_cuda": qsa_fns, "topk_cuda": topk_fns}[case["pack"]]
                if kname not in pool:
                    raise RuntimeError(f"missing kernel {kname} in {case['pack']}")
                lbytes = drv.local_size_bytes(pool[kname][1])
                local_mem[kname] = lbytes
                if lbytes != 0:
                    raise AssertionError(f"{kname} uses {lbytes} B local memory (must be 0 B)")

            report = {
                "mode": "execute",
                "device": torch.cuda.get_device_name(0),
                "local_size_bytes": local_mem,
                "gdn_tree": verify_gdn_tree_kernels(drv, gdn_fns, stream_ptr),
                "qsa_tree": verify_qsa_tree_kernels(drv, qsa_fns, stream_ptr),
                "topk_tree": verify_topk_tree_kernel(drv, topk_fns, stream_ptr),
                "status": "PASS",
            }
            return report
        finally:
            drv.unload(gdn_mods)
            drv.unload(qsa_mods)
            drv.unload(topk_mods)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Compile/load and run SM80 GPU parity checks (requires approved GPU window).",
    )
    parser.add_argument("--gdn-pack", type=Path, default=None, help="Pre-built gdn_cuda pack dir.")
    parser.add_argument("--qsa-pack", type=Path, default=None, help="Pre-built qsa_cuda pack dir.")
    parser.add_argument("--topk-pack", type=Path, default=None, help="Pre-built topk_cuda pack dir.")
    args = parser.parse_args(argv)
    if not args.execute:
        plan = {
            "mode": "dry-run",
            "topologies": TREE_TOPOLOGIES,
            "cases": TREE_CASES,
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    report = execute_parity(args.gdn_pack, args.qsa_pack, args.topk_pack)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
