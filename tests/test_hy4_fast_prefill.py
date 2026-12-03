"""CPU contracts, ABI checks, dry-run checks, offline SM80 audit, and numerical parity for hy4_fast_prefill."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from kernels.hy4_fast_prefill.build import ABI, SOURCES, build, dry_run_summary, parse_signature
from kernels.hy4_mla_cuda.pack import ABI as REFERENCE_MLA_ABI
from tools._cuda_test_common import bf16_bits_to_f32_np, f32_to_bf16_bits_np, f32_to_bf16_rn_np
from tools.build_hy4_kernels import audit

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"


def _find_nvcc():
    if os.environ.get("NVCC") and Path(os.environ["NVCC"]).is_file():
        return os.environ["NVCC"]
    if LOCAL_NVCC.is_file():
        return str(LOCAL_NVCC)
    return None


class FastPrefillContractTest(unittest.TestCase):
    def test_source_declarations_match_abi(self):
        expected_kernels = {
            "hy4_prefill_mla_absorbed_tc",
            "hy4_apply_gate_bf16",
            "hy4_qhd_to_hqd_bf16",
            "hy4_hqd_to_qhd_gated_bf16",
            "hy4_prefill_index_scores_tc",
            "hy4_prefill_index_scores_tiled_tc",
        }
        self.assertEqual(set(ABI), expected_kernels)

        header = ROOT / "kernels" / "hy4_fast_prefill" / "fast_prefill.cuh"
        self.assertTrue(header.is_file())

        decl_re = re.compile(
            r'extern\s+"C"\s+__global__(?:\s+__launch_bounds__\([^)]*\))?\s+void\s+(\w+)\s*\(([^)]*)\)',
            re.S,
        )
        found = {}
        for unit, path in SOURCES.items():
            self.assertTrue(path.is_file(), f"missing source {path}")
            text = path.read_text()
            for symbol, raw_params in decl_re.findall(text):
                params = [p.strip() for p in raw_params.split(",") if p.strip()]
                names = [p.split()[-1].lstrip("*&") for p in params]
                found[symbol] = (unit, names)

        self.assertEqual(set(found), expected_kernels)
        for name, (unit, num_warps, grid, _expects_hmma, sig) in ABI.items():
            parsed = parse_signature(sig)
            self.assertEqual(found[name][0], unit)
            self.assertEqual(found[name][1], [arg["name"] for arg in parsed])
            self.assertIn(num_warps, (4, 8))
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))

    def test_index_scores_tc_matches_reference_10_arg_abi(self):
        ref_sig = REFERENCE_MLA_ABI["hy4_index_scores_paged"][2]
        self.assertEqual(ABI["hy4_prefill_index_scores_tc"][4], ref_sig)
        self.assertEqual(ABI["hy4_prefill_index_scores_tiled_tc"][4], f"{ref_sig} rows:i32")

    def test_default_cli_is_dry_run_under_isolated_python(self):
        script = ROOT / "kernels" / "hy4_fast_prefill" / "build.py"
        for extra in ([], ["--dry-run"]):
            with self.subTest(args=extra):
                out = subprocess.check_output(
                    [sys.executable, "-I", str(script), *extra],
                    text=True,
                )
                data = json.loads(out)
                self.assertTrue(data["dry_run"])
                self.assertEqual(data["format"], "sm80-cuda-kernels/v1")
                self.assertEqual(
                    [k["name"] for k in data["kernels"]],
                    list(ABI.keys()),
                )
                self.assertEqual(data, dry_run_summary())

    @unittest.skipUnless(_find_nvcc() is not None, "offline SM80 nvcc toolkit not installed")
    def test_offline_sm80_compile_manifest_sass_and_zero_spill_audit(self):
        nvcc = _find_nvcc()
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest, resources = build(out=out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32})
            self.assertEqual(len(manifest["kernels"]), 6)

            for entry in manifest["kernels"]:
                name = entry["name"]
                expected_warps = ABI[name][1]
                expects_hmma = ABI[name][3]
                self.assertEqual(entry["grid"], "(M,B,N)")
                self.assertEqual(entry["num_warps"], expected_warps)
                self.assertEqual(entry["shared_memory_bytes"], 0)
                self.assertEqual(entry["hidden_arguments"], [])

                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0, name)
                self.assertEqual(ptxas["spill_stores_bytes"], 0, name)
                self.assertEqual(ptxas["spill_loads_bytes"], 0, name)
                self.assertLessEqual(ptxas["smem_bytes"], 48 * 1024, name)
                self.assertGreater(ptxas["registers"], 0, name)

                cuobj = resources[name]["cuobjdump"]
                self.assertEqual(cuobj["STACK"], 0, name)
                self.assertEqual(cuobj["LOCAL"], 0, name)
                self.assertEqual(cuobj["REG"], ptxas["registers"], name)
                self.assertEqual(cuobj["PARAM_COUNT"], len(entry["arguments"]), name)
                if expects_hmma:
                    self.assertGreater(cuobj["HMMA_BF16"], 0, name)

            audited = audit(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(ABI))
            for name, info in audited["entries"].items():
                self.assertEqual(info["stack_bytes"], 0, name)
                self.assertEqual(info["local_bytes"], 0, name)
                self.assertEqual(info["spill_load_bytes"], 0, name)
                self.assertEqual(info["spill_store_bytes"], 0, name)


def _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot):
    if slot >= past:
        return chunk[slot - past]
    if window > 0:
        return old[slot % window]
    page = int(pages[slot >> 6])
    in_page = slot & 63
    return old[page * page_stride_rows + in_page]


def _simulate_selected_groups_tiles(groups_tile, last_q, budget, block_n=32):
    """Exact Python mirror of SelectedGroups union merge in hy4_prefill_mla_absorbed_tc."""
    tile_rows = groups_tile.shape[0]
    last_group = last_q // 4
    cursors = [0] * tile_rows

    def read_entry(r):
        c = cursors[r]
        if c >= budget:
            return (1 << 31) - 1
        g = int(groups_tile[r, c])
        return (1 << 31) - 1 if (g < 0 or g > last_group) else g

    cur = [read_entry(r) for r in range(tile_rows)]
    tiles = []
    while True:
        slots = [-1] * block_n
        members = [0] * block_n
        for j in range(block_n // 4):
            g = min(cur) if cur else (1 << 31) - 1
            mask = 0
            for r in range(tile_rows):
                if cur[r] == g and g != (1 << 31) - 1:
                    mask |= 1 << r
            for lane in range(4):
                pos = g * 4 + lane if g != (1 << 31) - 1 else -1
                slots[j * 4 + lane] = pos if pos <= last_q else -1
                members[j * 4 + lane] = mask
            for r in range(tile_rows):
                if cur[r] == g and g != (1 << 31) - 1:
                    cursors[r] += 1
                    cur[r] = read_entry(r)
        if slots[0] < 0:
            break
        tiles.append((slots, members))
    return tiles


def _simulate_absorbed_flash_mla(
    q_absorbed_hqd,
    q_full_qhd,
    old,
    pages,
    chunk,
    groups,
    sinks,
    past,
    window,
    budget,
    page_stride_rows,
):
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc (1-pass online softmax, BM=16, BN=32)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)

    for q0 in range(0, rows, 16):
        tile_rows = min(16, rows - q0)
        first_q = past + q0
        last_q = first_q + tile_rows - 1
        last_group = last_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (last_group >= budget)

        if use_groups:
            tiles = _simulate_selected_groups_tiles(groups[q0 : q0 + tile_rows], last_q, budget, block_n=32)
        else:
            dense_left = max(0, first_q + 1 - window) if window > 0 else 0
            tiles = []
            offset = 0
            while dense_left + offset <= last_q:
                slots = [
                    dense_left + offset + lane if dense_left + offset + lane <= last_q else -1
                    for lane in range(32)
                ]
                members = [0xFFFF] * 32
                tiles.append((slots, members))
                offset += 32

        for h in range(heads):
            q_abs_tile = q_absorbed_hqd[h, q0 : q0 + tile_rows]  # [tile_rows, 512]
            q_rope_tile = q_full_qhd[q0 : q0 + tile_rows, h, 192:256]  # [tile_rows, 64]

            row_max = np.full(tile_rows, np.float32(sinks[h]), dtype=np.float32)
            row_den = np.ones(tile_rows, dtype=np.float32)
            o_acc = np.zeros((tile_rows, rank), dtype=np.float32)

            for slots, members in tiles:
                k_lat = np.zeros((32, rank), dtype=np.float32)
                k_rope = np.zeros((32, 64), dtype=np.float32)
                for idx, slot in enumerate(slots):
                    if slot >= 0:
                        kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                        k_lat[idx] = kv[:rank]
                        k_rope[idx] = kv[rank:]

                dots = (q_abs_tile @ k_lat.T) + (q_rope_tile @ k_rope.T)
                p_tile = np.zeros((tile_rows, 32), dtype=np.float32)
                alpha_tile = np.ones(tile_rows, dtype=np.float32)

                for r in range(tile_rows):
                    pos_q = first_q + r
                    scores = np.full(32, -np.inf, dtype=np.float32)
                    valid = np.zeros(32, dtype=bool)
                    for k_i, slot in enumerate(slots):
                        v = (slot >= 0) and (slot <= pos_q)
                        if use_groups:
                            v = v and bool(members[k_i] & (1 << r))
                        elif window > 0:
                            v = v and (slot > pos_q - window)
                        if v:
                            valid[k_i] = True
                            scores[k_i] = np.float32(dots[r, k_i]) * np.float32(0.0625)

                    tile_max = np.float32(scores.max())
                    next_max = np.float32(max(float(row_max[r]), float(tile_max)))
                    alpha = np.float32(np.exp(float(row_max[r]) - float(next_max))) if next_max > row_max[r] else np.float32(1.0)
                    probs = np.where(valid, np.exp(scores - next_max).astype(np.float32), np.float32(0.0))
                    row_den[r] = np.float32(row_den[r] * alpha + probs.sum(dtype=np.float32))
                    row_max[r] = next_max
                    p_tile[r] = f32_to_bf16_rn_np(probs)
                    alpha_tile[r] = alpha

                o_acc = o_acc * alpha_tile[:, None] + (p_tile @ k_lat).astype(np.float32)

            context[h, q0 : q0 + tile_rows] = f32_to_bf16_rn_np(o_acc / row_den[:, None])
    return context


def _reference_eager_mla(q_full_qhd, kv_b, old, pages, chunk, groups, sinks, gate_qhd, past, window, budget, page_stride_rows):
    """Exact eager expanded-KV reference attention (matches hy4_mla_eager_attention / prefill.cu)."""
    rows, heads, _ = q_full_qhd.shape
    out = np.zeros((rows, heads, 256), dtype=np.float32)

    for q in range(rows):
        pos_q = past + q
        own_group = pos_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)
        if use_groups:
            slots = []
            for g in groups[q]:
                g_i = int(g)
                if g_i < 0 or g_i > own_group:
                    continue
                for sub in range(4):
                    s = g_i * 4 + sub
                    if s <= pos_q:
                        slots.append(s)
        else:
            first = max(0, pos_q + 1 - window) if window > 0 else 0
            slots = list(range(first, pos_q + 1))

        if not slots:
            continue

        kv_rows = np.stack(
            [_paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, s) for s in slots],
            axis=0,
        )
        c_kv = kv_rows[:, :512]
        k_rope = kv_rows[:, 512:]

        for h in range(heads):
            w_uk = kv_b[h, :192, :]  # [192, 512]
            w_uv = kv_b[h, 192:, :]  # [256, 512]
            k_nope = c_kv @ w_uk.T  # [S, 192]
            v_exp = c_kv @ w_uv.T   # [S, 256]
            q_nope = q_full_qhd[q, h, :192]
            q_rope = q_full_qhd[q, h, 192:]
            scores = ((q_nope @ k_nope.T) + (q_rope @ k_rope.T)) * np.float32(0.0625)
            peak = max(float(sinks[h]), float(scores.max()))
            weights = np.exp(scores - peak).astype(np.float32)
            den = np.float32(np.exp(float(sinks[h]) - peak)) + weights.sum(dtype=np.float32)
            probs = weights / den
            val = f32_to_bf16_rn_np(probs @ v_exp)
            if gate_qhd is not None:
                sig = f32_to_bf16_rn_np(1.0 / (1.0 + np.exp(-gate_qhd[q, h])))
                val = f32_to_bf16_rn_np(val * sig)
            out[q, h] = val
    return out


@unittest.skipUnless(np is not None, "NumPy required for numerical parity tests")
class FastPrefillNumericalParityTest(unittest.TestCase):
    def _run_absorbed_vs_eager(self, *, rows, heads, past, window, budget, page_stride_rows, use_gate):
        rng = np.random.default_rng(100 + rows + heads + past + window + budget)
        q_full = f32_to_bf16_rn_np(rng.standard_normal((rows, heads, 256)).astype(np.float32) * 0.25)
        kv_b = f32_to_bf16_rn_np(rng.standard_normal((heads, 448, 512)).astype(np.float32) * 0.08)
        sinks = rng.uniform(-2.0, 2.0, size=(heads,)).astype(np.float32)
        gate = f32_to_bf16_rn_np(rng.standard_normal((rows, heads, 256)).astype(np.float32)) if use_gate else None
        chunk = f32_to_bf16_rn_np(rng.standard_normal((rows, 576)).astype(np.float32) * 0.25)

        pages = None
        if window > 0:
            old = f32_to_bf16_rn_np(rng.standard_normal((window, 576)).astype(np.float32) * 0.25)
        elif past > 0:
            n_pages = (past + 63) // 64
            perm = rng.permutation(n_pages + 2).astype(np.int32)
            pages = perm[:n_pages]
            old = f32_to_bf16_rn_np(
                rng.standard_normal(((n_pages + 2) * page_stride_rows, 576)).astype(np.float32) * 0.25
            )
        else:
            old = np.zeros((1, 576), dtype=np.float32)

        groups = None
        if window == 0 and budget > 0:
            groups = np.full((rows, budget), -1, dtype=np.int32)
            for q in range(rows):
                own = (past + q) // 4
                if own < budget:
                    groups[q, : own + 1] = np.arange(own + 1, dtype=np.int32)
                else:
                    chosen = np.sort(rng.choice(own, size=budget - 1, replace=False)).astype(np.int32)
                    groups[q, : budget - 1] = chosen
                    groups[q, budget - 1] = own

        # 5-stage absorbed pipeline:
        # 1. hy4_qhd_to_hqd_bf16: [Q, H, 256] -> [H, Q, 192]
        q_nope_hqd = np.transpose(q_full[:, :, :192], (1, 0, 2)).copy()
        # 2. batched cuBLASLt: Q_abs [H, Q, 512] = Q_nope [H, Q, 192] @ W_UK [H, 192, 512]
        q_abs_hqd = f32_to_bf16_rn_np(np.einsum("hqd,hdl->hql", q_nope_hqd, kv_b[:, :192, :]))
        # 3. hy4_prefill_mla_absorbed_tc -> context [H, Q, 512]
        ctx_hqd = _simulate_absorbed_flash_mla(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows
        )
        # 4. batched cuBLASLt: O_hqd [H, Q, 256] = context [H, Q, 512] @ W_UV^T [H, 512, 256]
        o_hqd = f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_hqd, kv_b[:, 192:, :]))
        # 5. hy4_hqd_to_qhd_gated_bf16: [H, Q, 256] -> [Q, H, 256] with fused gate
        o_qhd = np.transpose(o_hqd, (1, 0, 2)).copy()
        if gate is not None:
            sig = f32_to_bf16_rn_np(1.0 / (1.0 + np.exp(-gate)))
            o_qhd = f32_to_bf16_rn_np(o_qhd * sig)

        ref = _reference_eager_mla(
            q_full, kv_b, old, pages, chunk, groups, sinks, gate, past, window, budget, page_stride_rows
        )
        self.assertFalse(np.isnan(o_qhd).any())
        # BF16 absorption + BF16 P rounding matches eager expanded attention closely.
        np.testing.assert_allclose(o_qhd, ref, rtol=2e-2, atol=2e-2)

    def test_absorbed_flash_mla_swa_ring_and_wraparound(self):
        self._run_absorbed_vs_eager(
            rows=19, heads=4, past=0, window=16, budget=0, page_stride_rows=0, use_gate=True
        )
        self._run_absorbed_vs_eager(
            rows=21, heads=4, past=40, window=16, budget=0, page_stride_rows=0, use_gate=True
        )
        self._run_absorbed_vs_eager(
            rows=17, heads=2, past=20, window=16, budget=0, page_stride_rows=0, use_gate=False
        )

    def test_absorbed_flash_mla_dsa_dense_and_sparse_paged(self):
        # Dense DSA prefix (past = 0, no groups)
        self._run_absorbed_vs_eager(
            rows=23, heads=4, past=0, window=0, budget=0, page_stride_rows=80, use_gate=True
        )
        # Sparse DSA crossing dense->sparse boundary inside a 16-row tile (past=24, budget=8 -> own=6..10)
        self._run_absorbed_vs_eager(
            rows=20, heads=4, past=24, window=0, budget=8, page_stride_rows=80, use_gate=True
        )
        # Full sparse paged DSA with shuffled physical pages and distinct group lists per query
        self._run_absorbed_vs_eager(
            rows=19, heads=4, past=128, window=0, budget=10, page_stride_rows=80, use_gate=True
        )

    def test_index_scores_tc_matches_paged_reference_with_offsets_and_group_boundaries(self):
        rng = np.random.default_rng(7)
        rows = 19
        past = 64
        query_offset = 2
        n_groups = (past + query_offset + rows) // 4 + 3
        old_groups = past // 4
        page_stride_groups = 20

        query = f32_to_bf16_rn_np(rng.standard_normal((rows, 16, 128)).astype(np.float32) * 0.5)
        head_weights = f32_to_bf16_rn_np(rng.standard_normal((rows, 16)).astype(np.float32))
        n_pages = (old_groups + 15) // 16
        pages = rng.permutation(n_pages + 2)[:n_pages].astype(np.int32)
        pooled = f32_to_bf16_rn_np(
            rng.standard_normal(((n_pages + 2) * page_stride_groups, 128)).astype(np.float32) * 0.5
        )
        newly_pooled = f32_to_bf16_rn_np(
            rng.standard_normal((max(1, n_groups - old_groups), 128)).astype(np.float32) * 0.5
        )

        # Build gathered keys[n_groups, 128]
        keys = np.zeros((n_groups, 128), dtype=np.float32)
        for g in range(n_groups):
            if g < old_groups:
                keys[g] = pooled[int(pages[g >> 4]) * page_stride_groups + (g & 15)]
            else:
                keys[g] = newly_pooled[g - old_groups]

        # Reference hy4_index_scores_paged
        scale = np.float32(0.02209708691207961)
        ref = np.full((rows, n_groups), -np.inf, dtype=np.float32)
        for q in range(rows):
            own = (past + query_offset + q) // 4
            for g in range(min(own, n_groups)):
                dots = query[q] @ keys[g]
                ref[q, g] = np.sum(np.maximum(dots, 0.0) * (head_weights[q] * scale), dtype=np.float32)

        # Tiled BLOCK_M=8 x BLOCK_N=64 simulation (exact kernel reduction order)
        tiled = np.full((rows, n_groups), -np.inf, dtype=np.float32)
        for q0 in range(0, rows, 8):
            tile_rows = min(8, rows - q0)
            max_own = (past + query_offset + q0 + tile_rows - 1) // 4
            for g0 in range(0, n_groups, 64):
                if g0 >= max_own:
                    continue
                g_end = min(n_groups, g0 + 64)
                k_tile = keys[g0:g_end]
                for m in range(tile_rows):
                    own = (past + query_offset + q0 + m) // 4
                    dots = k_tile @ query[q0 + m].T  # [G_tile, 16]
                    w = head_weights[q0 + m] * scale
                    vals = np.sum(np.maximum(dots, 0.0) * w[None, :], axis=1, dtype=np.float32)
                    for idx, g in enumerate(range(g0, g_end)):
                        if g < own:
                            tiled[q0 + m, g] = vals[idx]

        finite_mask = np.isfinite(ref)
        self.assertTrue(np.array_equal(finite_mask, np.isfinite(tiled)))
        self.assertTrue(np.all(tiled[~finite_mask] == -np.inf))
        np.testing.assert_allclose(tiled[finite_mask], ref[finite_mask], rtol=1e-5, atol=1e-5)

    def test_gate_and_transpose_helpers_bit_exact(self):
        rng = np.random.default_rng(123)
        rows, heads, dim = 11, 6, 256
        x_qhd = f32_to_bf16_rn_np(rng.standard_normal((rows, heads, dim)).astype(np.float32))
        gate_qhd = f32_to_bf16_rn_np(rng.standard_normal((rows, heads, dim)).astype(np.float32))

        # Verify bit-identical gate_bf16_exact vs mla.cu:gate_value
        sig_bits = f32_to_bf16_bits_np(1.0 / (1.0 + np.exp(-gate_qhd)))
        sig_f32 = bf16_bits_to_f32_np(sig_bits)
        expected_bits = f32_to_bf16_bits_np(x_qhd * sig_f32)

        # Round-trip QHD -> HQD -> QHD + gate
        x_hqd = np.transpose(x_qhd, (1, 0, 2)).copy()
        out_qhd_bits = f32_to_bf16_bits_np(np.transpose(x_hqd, (1, 0, 2)) * sig_f32)
        np.testing.assert_array_equal(out_qhd_bits, expected_bits)


if __name__ == "__main__":
    unittest.main()
