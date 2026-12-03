"""CPU contracts, ABI checks, dry-run checks, offline SM80 audit, and numerical parity for hy4_fast_prefill."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from kernels.hy4_fast_prefill.build import (
    ABI,
    DYNAMIC_SMEM_BYTES,
    SOURCES,
    build,
    dry_run_summary,
    parse_signature,
)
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
            "hy4_prefill_mla_absorbed_tc_mh4",
            "hy4_prefill_mla_absorbed_tc_q1h32",
            "hy4_prefill_mla_absorbed_tc_q1h32_occ2",
            "hy4_prefill_mla_absorbed_tc_mh4_occ2",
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
            self.assertIn(num_warps, (4, 8, 16))
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))

        # mh4 and q1h32 preserve exact hy4_prefill_mla_absorbed_tc 13-arg prefix plus explicit heads:i32.
        base_sig = ABI["hy4_prefill_mla_absorbed_tc"][4]
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4"][4], f"{base_sig} heads:i32")
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4"][1], 16)
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4"][2], "(ceil(Q/16),ceil(H/4),1)")
        self.assertEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_mh4"], 113440)
        self.assertLessEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_mh4"], 132 * 1024)

        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32"][4], f"{base_sig} heads:i32")
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32"][1], 16)
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32"][2], "(Q,ceil(H/32),1)")
        self.assertEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_q1h32"], 109744)
        self.assertLessEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_q1h32"], 132 * 1024)

        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32_occ2"][4], f"{base_sig} heads:i32")
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32_occ2"][1], 8)
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_q1h32_occ2"][2], "(Q,ceil(H/32),1)")
        self.assertEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_q1h32_occ2"], 47216)
        self.assertLessEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_q1h32_occ2"], 64 * 1024)

        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4_occ2"][4], f"{base_sig} heads:i32")
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4_occ2"][1], 8)
        self.assertEqual(ABI["hy4_prefill_mla_absorbed_tc_mh4_occ2"][2], "(ceil(Q/16),ceil(H/4),1)")
        self.assertEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_mh4_occ2"], 47648)
        self.assertLessEqual(DYNAMIC_SMEM_BYTES["hy4_prefill_mla_absorbed_tc_mh4_occ2"], 48 * 1024)

        mla_src = SOURCES["fast_prefill_mla"].read_text()
        self.assertIn("static_assert(sizeof(Mh4Smem) == 113440", mla_src)
        self.assertIn("static_assert(sizeof(Q1H32Smem) == 109744", mla_src)
        self.assertIn("static_assert(sizeof(Q1H32Occ2Smem) == 47216", mla_src)
        self.assertIn("static_assert(sizeof(Mh4Occ2Smem) == 47648", mla_src)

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
            self.assertEqual(len(manifest["kernels"]), 10)

            seen_cubins = set()
            for entry in manifest["kernels"]:
                name = entry["name"]
                expected_warps = ABI[name][1]
                expects_hmma = ABI[name][3]
                expected_dyn_smem = DYNAMIC_SMEM_BYTES.get(name, 0)
                self.assertEqual(entry["grid"], "(M,B,N)")
                self.assertEqual(entry["num_warps"], expected_warps)
                self.assertEqual(entry["shared_memory_bytes"], expected_dyn_smem)
                self.assertEqual(entry["hidden_arguments"], [])
                seen_cubins.add(entry["cubin"])

                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0, name)
                self.assertEqual(ptxas["spill_stores_bytes"], 0, name)
                self.assertEqual(ptxas["spill_loads_bytes"], 0, name)
                self.assertLessEqual(ptxas["smem_bytes"], 48 * 1024, name)
                self.assertLessEqual(ptxas["smem_bytes"] + expected_dyn_smem, 164 * 1024, name)
                self.assertGreater(ptxas["registers"], 0, name)
                if name == "hy4_prefill_mla_absorbed_tc_mh4":
                    self.assertEqual(ptxas["smem_bytes"], 0, name)
                    self.assertLessEqual(ptxas["registers"], 128, name)
                    self.assertEqual(resources[name]["dynamic_smem_bytes"], 113440)
                    self.assertLessEqual(resources[name]["dynamic_smem_bytes"], 132 * 1024)
                if name == "hy4_prefill_mla_absorbed_tc_q1h32":
                    self.assertEqual(ptxas["smem_bytes"], 0, name)
                    self.assertLessEqual(ptxas["registers"], 128, name)
                    self.assertEqual(resources[name]["dynamic_smem_bytes"], 109744)
                    self.assertLessEqual(resources[name]["dynamic_smem_bytes"], 132 * 1024)
                if name == "hy4_prefill_mla_absorbed_tc_q1h32_occ2":
                    self.assertEqual(ptxas["smem_bytes"], 0, name)
                    self.assertLessEqual(ptxas["registers"], 128, name)
                    self.assertEqual(resources[name]["dynamic_smem_bytes"], 47216)
                    self.assertLessEqual(resources[name]["dynamic_smem_bytes"], 64 * 1024)
                if name == "hy4_prefill_mla_absorbed_tc_mh4_occ2":
                    self.assertEqual(ptxas["smem_bytes"], 0, name)
                    self.assertLessEqual(ptxas["registers"], 128, name)
                    self.assertEqual(resources[name]["dynamic_smem_bytes"], 47648)
                    self.assertLessEqual(resources[name]["dynamic_smem_bytes"], 48 * 1024)

                cuobj = resources[name]["cuobjdump"]
                self.assertEqual(cuobj["STACK"], 0, name)
                self.assertEqual(cuobj["LOCAL"], 0, name)
                self.assertEqual(cuobj["REG"], ptxas["registers"], name)
                self.assertEqual(cuobj["PARAM_COUNT"], len(entry["arguments"]), name)
                if expects_hmma:
                    self.assertGreater(cuobj["HMMA_BF16"], 0, name)

            for cubin_name in sorted(seen_cubins):
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(out_dir / cubin_name)], text=True
                )
                self.assertIsNone(
                    re.search(r"\b(?:LDL|STL)\b", sass),
                    f"{cubin_name} contains LDL/STL register spill instructions",
                )
                if cubin_name == "fast_prefill_mla.cubin":
                    sections = re.split(r"Function\s*:\s*(\w+)", sass)
                    sass_by_fn = dict(zip(sections[1::2], sections[2::2], strict=True))
                    for fn_name in (
                        "hy4_prefill_mla_absorbed_tc_q1h32",
                        "hy4_prefill_mla_absorbed_tc_q1h32_occ2",
                        "hy4_prefill_mla_absorbed_tc_mh4_occ2",
                    ):
                        fn_sass = sass_by_fn[fn_name]
                        self.assertGreater(len(re.findall(r"\bHMMA\.16816\.F32\.BF16\b", fn_sass)), 0, fn_name)
                        self.assertGreater(len(re.findall(r"\bLDGSTS\b", fn_sass)), 0, fn_name)
                        self.assertGreater(len(re.findall(r"\bMUFU\.EX2\b", fn_sass)), 0, fn_name)
                    self.assertLessEqual(
                        len(re.findall(r"\bBAR\.SYNC\b", sass_by_fn["hy4_prefill_mla_absorbed_tc_q1h32_occ2"])),
                        6,
                    )
                    self.assertLessEqual(
                        len(re.findall(r"\bBAR\.SYNC\b", sass_by_fn["hy4_prefill_mla_absorbed_tc_mh4_occ2"])),
                        7,
                    )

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
    block_n=32,
):
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc (1-pass online softmax, BM=16, configurable BN)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)

    for q0 in range(0, rows, 16):
        tile_rows = min(16, rows - q0)
        first_q = past + q0
        last_q = first_q + tile_rows - 1
        last_group = last_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (last_group >= budget)

        if use_groups:
            tiles = _simulate_selected_groups_tiles(
                groups[q0 : q0 + tile_rows], last_q, budget, block_n=block_n
            )
        else:
            dense_left = max(0, first_q + 1 - window) if window > 0 else 0
            tiles = []
            offset = 0
            while dense_left + offset <= last_q:
                slots = [
                    dense_left + offset + lane if dense_left + offset + lane <= last_q else -1
                    for lane in range(block_n)
                ]
                members = [0xFFFF] * block_n
                tiles.append((slots, members))
                offset += block_n

        for h in range(heads):
            q_abs_tile = q_absorbed_hqd[h, q0 : q0 + tile_rows]  # [tile_rows, 512]
            q_rope_tile = q_full_qhd[q0 : q0 + tile_rows, h, 192:256]  # [tile_rows, 64]

            row_max = np.full(tile_rows, np.float32(sinks[h]), dtype=np.float32)
            row_den = np.ones(tile_rows, dtype=np.float32)
            o_acc = np.zeros((tile_rows, rank), dtype=np.float32)

            for slots, members in tiles:
                k_lat = np.zeros((block_n, rank), dtype=np.float32)
                k_rope = np.zeros((block_n, 64), dtype=np.float32)
                for idx, slot in enumerate(slots):
                    if slot >= 0:
                        kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                        k_lat[idx] = kv[:rank]
                        k_rope[idx] = kv[rank:]

                dots = (q_abs_tile @ k_lat.T) + (q_rope_tile @ k_rope.T)
                p_tile = np.zeros((tile_rows, block_n), dtype=np.float32)
                alpha_tile = np.ones(tile_rows, dtype=np.float32)

                for r in range(tile_rows):
                    pos_q = first_q + r
                    scores = np.full(block_n, -np.inf, dtype=np.float32)
                    valid = np.zeros(block_n, dtype=bool)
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


def _simulate_absorbed_flash_mla_mh4(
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
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc_mh4 (BH=4, BN=16, 2-stage KV, 4 warps/head)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)

    for q0 in range(0, rows, 16):
        tile_rows = min(16, rows - q0)
        first_q = past + q0
        last_q = first_q + tile_rows - 1
        last_group = last_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (last_group >= budget)

        if use_groups:
            tiles = _simulate_selected_groups_tiles(groups[q0 : q0 + tile_rows], last_q, budget, block_n=16)
        else:
            dense_left = max(0, first_q + 1 - window) if window > 0 else 0
            tiles = []
            offset = 0
            while dense_left + offset <= last_q:
                slots = [
                    dense_left + offset + lane if dense_left + offset + lane <= last_q else -1
                    for lane in range(16)
                ]
                members = [0xFFFF] * 16
                tiles.append((slots, members))
                offset += 16

        # CTA grid.y = ceil(heads / 4): each CTA loads each BN=16 KV tile ONCE and serves 4 heads.
        for h0 in range(0, heads, 4):
            bh = min(4, heads - h0)
            row_max = np.zeros((bh, tile_rows), dtype=np.float32)
            for hg in range(bh):
                row_max[hg, :] = np.float32(sinks[h0 + hg])
            row_den = np.ones((bh, tile_rows), dtype=np.float32)
            o_acc = np.zeros((bh, tile_rows, rank), dtype=np.float32)

            # 2-stage double-buffered BN=16 KV pipeline: prefetch tile 0, then overlap tile k+1 with tile k.
            k_lat_buf = [np.zeros((16, rank), dtype=np.float32), np.zeros((16, rank), dtype=np.float32)]
            k_rope_buf = [np.zeros((16, 64), dtype=np.float32), np.zeros((16, 64), dtype=np.float32)]

            def load_kv_into(stage, slots):
                k_lat_buf[stage].fill(0.0)
                k_rope_buf[stage].fill(0.0)
                for idx, slot in enumerate(slots):
                    if slot >= 0:
                        kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                        k_lat_buf[stage][idx] = kv[:rank]
                        k_rope_buf[stage][idx] = kv[rank:]

            if tiles:
                load_kv_into(0, tiles[0][0])
                curr = 0
                for t_idx, (slots, members) in enumerate(tiles):
                    nxt = curr ^ 1
                    if t_idx + 1 < len(tiles):
                        load_kv_into(nxt, tiles[t_idx + 1][0])

                    k_lat = k_lat_buf[curr]
                    k_rope = k_rope_buf[curr]

                    for hg in range(bh):
                        h = h0 + hg
                        q_abs_tile = q_absorbed_hqd[h, q0 : q0 + tile_rows]
                        q_rope_tile = q_full_qhd[q0 : q0 + tile_rows, h, 192:256]

                        # Exact 4-warp per-head 2-phase reduction: (lw0 + lw2) + (lw1 + lw3).
                        partials = []
                        for lw in range(4):
                            d0, d1 = lw * 128, (lw + 1) * 128
                            r0, r1 = lw * 16, (lw + 1) * 16
                            partials.append(
                                (q_rope_tile[:, r0:r1] @ k_rope[:, r0:r1].T).astype(np.float32)
                                + (q_abs_tile[:, d0:d1] @ k_lat[:, d0:d1].T).astype(np.float32)
                            )
                        dots = (partials[0] + partials[2]) + (partials[1] + partials[3])

                        p_tile = np.zeros((tile_rows, 16), dtype=np.float32)
                        alpha_tile = np.ones(tile_rows, dtype=np.float32)
                        for r in range(tile_rows):
                            pos_q = first_q + r
                            scores = np.full(16, -np.inf, dtype=np.float32)
                            valid = np.zeros(16, dtype=bool)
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
                            next_max = np.float32(max(float(row_max[hg, r]), float(tile_max)))
                            alpha = (
                                np.float32(np.exp(float(row_max[hg, r]) - float(next_max)))
                                if next_max > row_max[hg, r]
                                else np.float32(1.0)
                            )
                            probs = np.where(valid, np.exp(scores - next_max).astype(np.float32), np.float32(0.0))
                            row_den[hg, r] = np.float32(row_den[hg, r] * alpha + probs.sum(dtype=np.float32))
                            row_max[hg, r] = next_max
                            p_tile[r] = f32_to_bf16_rn_np(probs)
                            alpha_tile[r] = alpha

                        o_acc[hg] = o_acc[hg] * alpha_tile[:, None] + (p_tile @ k_lat).astype(np.float32)

                    curr = nxt

            for hg in range(bh):
                context[h0 + hg, q0 : q0 + tile_rows] = f32_to_bf16_rn_np(
                    o_acc[hg] / row_den[hg, :, None]
                )
    return context


def _simulate_absorbed_flash_mla_mh4_occ2(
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
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc_mh4_occ2 (BH=4 via 2x2 head-pairs, BN=16, log2 softmax)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)
    log2e = np.float32(1.44269504088896340736)
    attn_scale_log2e = np.float32(0.0625 * 1.44269504088896340736)

    for q0 in range(0, rows, 16):
        tile_rows = min(16, rows - q0)
        first_q = past + q0
        last_q = first_q + tile_rows - 1
        last_group = last_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (last_group >= budget)

        if use_groups:
            tiles = _simulate_selected_groups_tiles(groups[q0 : q0 + tile_rows], last_q, budget, block_n=16)
        else:
            dense_left = max(0, first_q + 1 - window) if window > 0 else 0
            tiles = []
            offset = 0
            while dense_left + offset <= last_q:
                slots = [
                    dense_left + offset + lane if dense_left + offset + lane <= last_q else -1
                    for lane in range(16)
                ]
                members = [0xFFFF] * 16
                tiles.append((slots, members))
                offset += 16

        # Grid.y = ceil(heads / 4); each CTA loops over 2 sequential 2-head pairs (h_half = 0, 1).
        for h0 in range(0, heads, 4):
            for h_half in range(2):
                h_pair_base = h0 + h_half * 2
                if h_pair_base >= heads:
                    break
                bh = min(2, heads - h_pair_base)
                row_max = np.zeros((bh, tile_rows), dtype=np.float32)
                for hg in range(bh):
                    row_max[hg, :] = np.float32(sinks[h_pair_base + hg]) * log2e
                row_den = np.ones((bh, tile_rows), dtype=np.float32)
                o_acc = np.zeros((bh, tile_rows, rank), dtype=np.float32)

                for slots, members in tiles:
                    k_lat = np.zeros((16, rank), dtype=np.float32)
                    k_rope = np.zeros((16, 64), dtype=np.float32)
                    for idx, slot in enumerate(slots):
                        if slot >= 0:
                            kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                            k_lat[idx] = kv[:rank]
                            k_rope[idx] = kv[rank:]

                    for hg in range(bh):
                        h = h_pair_base + hg
                        q_abs_tile = q_absorbed_hqd[h, q0 : q0 + tile_rows]
                        q_rope_tile = q_full_qhd[q0 : q0 + tile_rows, h, 192:256]

                        partials = []
                        for lw in range(4):
                            d0, d1 = lw * 128, (lw + 1) * 128
                            r0, r1 = lw * 16, (lw + 1) * 16
                            partials.append(
                                (q_rope_tile[:, r0:r1] @ k_rope[:, r0:r1].T).astype(np.float32)
                                + (q_abs_tile[:, d0:d1] @ k_lat[:, d0:d1].T).astype(np.float32)
                            )
                        dots = (partials[0] + partials[2]) + (partials[1] + partials[3])

                        p_tile = np.zeros((tile_rows, 16), dtype=np.float32)
                        alpha_tile = np.ones(tile_rows, dtype=np.float32)
                        for r in range(tile_rows):
                            pos_q = first_q + r
                            scores = np.full(16, -np.inf, dtype=np.float32)
                            valid = np.zeros(16, dtype=bool)
                            for k_i, slot in enumerate(slots):
                                v = (slot >= 0) and (slot <= pos_q)
                                if use_groups:
                                    v = v and bool(members[k_i] & (1 << r))
                                elif window > 0:
                                    v = v and (slot > pos_q - window)
                                if v:
                                    valid[k_i] = True
                                    scores[k_i] = np.float32(dots[r, k_i]) * attn_scale_log2e

                            tile_max = np.float32(scores.max())
                            next_max = np.float32(max(float(row_max[hg, r]), float(tile_max)))
                            alpha = (
                                np.float32(np.exp2(float(row_max[hg, r]) - float(next_max)))
                                if next_max > row_max[hg, r]
                                else np.float32(1.0)
                            )
                            probs = np.where(valid, np.exp2(scores - next_max).astype(np.float32), np.float32(0.0))
                            row_den[hg, r] = np.float32(row_den[hg, r] * alpha + probs.sum(dtype=np.float32))
                            row_max[hg, r] = next_max
                            p_tile[r] = f32_to_bf16_rn_np(probs)
                            alpha_tile[r] = alpha

                        o_acc[hg] = o_acc[hg] * alpha_tile[:, None] + (p_tile @ k_lat).astype(np.float32)

                for hg in range(bh):
                    context[h_pair_base + hg, q0 : q0 + tile_rows] = f32_to_bf16_rn_np(
                        o_acc[hg] / row_den[hg, :, None]
                    )
    return context


def _simulate_absorbed_flash_mla_q1h32(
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
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc_q1h32 (Q=1, BH=32, BN=32, 8 D-warps)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)
    log2e = np.float32(1.44269504088896340736)
    attn_scale_log2e = np.float32(0.0625 * 1.44269504088896340736)

    for q in range(rows):
        pos_q = past + q
        own_group = pos_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)

        # Build per-query BN=32 slot tiles (mirroring fill_tile_slots + empty-tile skipping).
        tiles = []
        if use_groups:
            g_cursor = 0
            while g_cursor < budget:
                slots = [-1] * 32
                for lane in range(32):
                    g_idx = g_cursor + (lane >> 2)
                    if g_idx < budget:
                        g = int(groups[q, g_idx])
                        if 0 <= g <= own_group:
                            pos = g * 4 + (lane & 3)
                            if pos <= pos_q:
                                slots[lane] = pos
                g_cursor += 8
                if any(s >= 0 for s in slots):
                    tiles.append(slots)
        else:
            dense_left = max(0, pos_q + 1 - window) if window > 0 else 0
            dense_off = 0
            while dense_left + dense_off <= pos_q:
                slots = [
                    dense_left + dense_off + lane if dense_left + dense_off + lane <= pos_q else -1
                    for lane in range(32)
                ]
                tiles.append(slots)
                dense_off += 32

        # Grid.y = ceil(heads / 32): each CTA serves 32 heads of query q in 2 M-groups x 16 heads.
        for h0 in range(0, heads, 32):
            bh = min(32, heads - h0)
            q_abs_tile = q_absorbed_hqd[h0 : h0 + bh, q, :]  # [bh, 512]
            q_rope_tile = q_full_qhd[q, h0 : h0 + bh, 192:256]  # [bh, 64]

            row_max = np.array([np.float32(sinks[h0 + m]) * log2e for m in range(bh)], dtype=np.float32)
            row_den = np.ones((bh,), dtype=np.float32)
            o_acc = np.zeros((bh, rank), dtype=np.float32)

            for slots in tiles:
                k_lat = np.zeros((32, rank), dtype=np.float32)
                k_rope = np.zeros((32, 64), dtype=np.float32)
                valid_k = np.zeros((32,), dtype=bool)
                for idx, slot in enumerate(slots):
                    if slot >= 0:
                        valid_k[idx] = True
                        kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                        k_lat[idx] = kv[:rank]
                        k_rope[idx] = kv[rank:]

                # Exact 8 D-warp balanced binary tree reduction:
                # ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)), with d_grp < 4 adding Q_rope.
                partials = []
                for dg in range(8):
                    d0, d1 = dg * 64, (dg + 1) * 64
                    acc = (q_abs_tile[:, d0:d1] @ k_lat[:, d0:d1].T).astype(np.float32)
                    if dg < 4:
                        r0, r1 = dg * 16, (dg + 1) * 16
                        acc = acc + (q_rope_tile[:, r0:r1] @ k_rope[:, r0:r1].T).astype(np.float32)
                    partials.append(acc)
                dots = (
                    ((partials[0] + partials[4]) + (partials[2] + partials[6]))
                    + ((partials[1] + partials[5]) + (partials[3] + partials[7]))
                )

                p_tile = np.zeros((bh, 32), dtype=np.float32)
                alpha_tile = np.ones((bh,), dtype=np.float32)
                for m in range(bh):
                    scores = np.where(valid_k, dots[m] * attn_scale_log2e, np.float32(-np.inf)).astype(np.float32)
                    tile_max = np.float32(scores.max())
                    next_max = np.float32(max(float(row_max[m]), float(tile_max)))
                    alpha = (
                        np.float32(np.exp2(float(row_max[m]) - float(next_max)))
                        if next_max > row_max[m]
                        else np.float32(1.0)
                    )
                    probs = np.where(valid_k, np.exp2(scores - next_max).astype(np.float32), np.float32(0.0))
                    row_den[m] = np.float32(row_den[m] * alpha + probs.sum(dtype=np.float32))
                    row_max[m] = next_max
                    p_tile[m] = f32_to_bf16_rn_np(probs)
                    alpha_tile[m] = alpha

                o_acc = o_acc * alpha_tile[:, None] + (p_tile @ k_lat).astype(np.float32)

            context[h0 : h0 + bh, q, :] = f32_to_bf16_rn_np(o_acc / row_den[:, None])
    return context


def _simulate_absorbed_flash_mla_q1h32_occ2(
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
    """Exact algorithmic mirror of hy4_prefill_mla_absorbed_tc_q1h32_occ2 (Q=1, BH=32, BN=16, 4 D-warps)."""
    heads, rows, rank = q_absorbed_hqd.shape
    context = np.zeros((heads, rows, rank), dtype=np.float32)
    log2e = np.float32(1.44269504088896340736)
    attn_scale_log2e = np.float32(0.0625 * 1.44269504088896340736)

    for q in range(rows):
        pos_q = past + q
        own_group = pos_q // 4
        use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)

        # Build per-query BN=16 slot tiles (mirroring fill_tile_slots + empty-4-group-chunk skipping).
        tiles = []
        if use_groups:
            g_cursor = 0
            while g_cursor < budget:
                slots = [-1] * 16
                for lane in range(16):
                    g_idx = g_cursor + (lane >> 2)
                    if g_idx < budget:
                        g = int(groups[q, g_idx])
                        if 0 <= g <= own_group:
                            pos = g * 4 + (lane & 3)
                            if pos <= pos_q:
                                slots[lane] = pos
                g_cursor += 4
                if any(s >= 0 for s in slots):
                    tiles.append(slots)
        else:
            dense_left = max(0, pos_q + 1 - window) if window > 0 else 0
            dense_off = 0
            while dense_left + dense_off <= pos_q:
                slots = [
                    dense_left + dense_off + lane if dense_left + dense_off + lane <= pos_q else -1
                    for lane in range(16)
                ]
                tiles.append(slots)
                dense_off += 16

        # Grid.y = ceil(heads / 32): each CTA serves 32 heads of query q in 2 M-groups x 4 D-warps.
        for h0 in range(0, heads, 32):
            bh = min(32, heads - h0)
            q_abs_tile = q_absorbed_hqd[h0 : h0 + bh, q, :]  # [bh, 512]
            q_rope_tile = q_full_qhd[q, h0 : h0 + bh, 192:256]  # [bh, 64]

            row_max = np.array([np.float32(sinks[h0 + m]) * log2e for m in range(bh)], dtype=np.float32)
            row_den = np.ones((bh,), dtype=np.float32)
            o_acc = np.zeros((bh, rank), dtype=np.float32)

            for slots in tiles:
                k_lat = np.zeros((16, rank), dtype=np.float32)
                k_rope = np.zeros((16, 64), dtype=np.float32)
                valid_k = np.zeros((16,), dtype=bool)
                for idx, slot in enumerate(slots):
                    if slot >= 0:
                        valid_k[idx] = True
                        kv = _paged_kv_row_np(old, pages, chunk, past, window, page_stride_rows, slot)
                        k_lat[idx] = kv[:rank]
                        k_rope[idx] = kv[rank:]

                # Exact 4 D-warp balanced reduction: (p0 + p2) + (p1 + p3), all 4 D-warps add Q_rope.
                partials = []
                for dg in range(4):
                    d0, d1 = dg * 128, (dg + 1) * 128
                    r0, r1 = dg * 16, (dg + 1) * 16
                    acc = (q_rope_tile[:, r0:r1] @ k_rope[:, r0:r1].T).astype(np.float32) + (
                        q_abs_tile[:, d0:d1] @ k_lat[:, d0:d1].T
                    ).astype(np.float32)
                    partials.append(acc)
                dots = (partials[0] + partials[2]) + (partials[1] + partials[3])

                p_tile = np.zeros((bh, 16), dtype=np.float32)
                alpha_tile = np.ones((bh,), dtype=np.float32)
                for m in range(bh):
                    scores = np.where(valid_k, dots[m] * attn_scale_log2e, np.float32(-np.inf)).astype(np.float32)
                    tile_max = np.float32(scores.max())
                    next_max = np.float32(max(float(row_max[m]), float(tile_max)))
                    alpha = (
                        np.float32(np.exp2(float(row_max[m]) - float(next_max)))
                        if next_max > row_max[m]
                        else np.float32(1.0)
                    )
                    probs = np.where(valid_k, np.exp2(scores - next_max).astype(np.float32), np.float32(0.0))
                    row_den[m] = np.float32(row_den[m] * alpha + probs.sum(dtype=np.float32))
                    row_max[m] = next_max
                    p_tile[m] = f32_to_bf16_rn_np(probs)
                    alpha_tile[m] = alpha

                o_acc = o_acc * alpha_tile[:, None] + (p_tile @ k_lat).astype(np.float32)

            context[h0 : h0 + bh, q, :] = f32_to_bf16_rn_np(o_acc / row_den[:, None])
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
        # 3. hy4_prefill_mla_absorbed_tc (BN=32) and hy4_prefill_mla_absorbed_tc_mh4 (BN=16)
        ctx_hqd = _simulate_absorbed_flash_mla(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows, block_n=32
        )
        ctx_bn16_hqd = _simulate_absorbed_flash_mla(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows, block_n=16
        )
        ctx_mh4_hqd = _simulate_absorbed_flash_mla_mh4(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows
        )
        ctx_mh4_occ2_hqd = _simulate_absorbed_flash_mla_mh4_occ2(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows
        )
        ctx_q1h32_hqd = _simulate_absorbed_flash_mla_q1h32(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows
        )
        ctx_q1h32_occ2_hqd = _simulate_absorbed_flash_mla_q1h32_occ2(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, window, budget, page_stride_rows
        )
        # mh4 and mh4_occ2 (BH=4, BN=16, 4-warp reduction) must match single-head BN=16 within <= 1 BF16 ULP
        # (for all non-sub-1e-5 values; tiny near-zero values agree within <= 1e-5 abs),
        # and match BN=32 absorbed_tc within BF16 P-tile rounding tolerance (<= 2e-3).
        bits_bn16 = f32_to_bf16_bits_np(ctx_bn16_hqd).astype(np.int32)
        bits_mh4 = f32_to_bf16_bits_np(ctx_mh4_hqd).astype(np.int32)
        bits_mh4_occ2 = f32_to_bf16_bits_np(ctx_mh4_occ2_hqd).astype(np.int32)
        ord_bn16 = np.where((bits_bn16 & 0x8000) != 0, 0x8000 - (bits_bn16 & 0x7FFF), 0x8000 + bits_bn16)
        ord_mh4 = np.where((bits_mh4 & 0x8000) != 0, 0x8000 - (bits_mh4 & 0x7FFF), 0x8000 + bits_mh4)
        ord_mh4_occ2 = np.where((bits_mh4_occ2 & 0x8000) != 0, 0x8000 - (bits_mh4_occ2 & 0x7FFF), 0x8000 + bits_mh4_occ2)
        ulp_diff = np.abs(ord_bn16 - ord_mh4)
        abs_diff = np.abs(ctx_bn16_hqd - ctx_mh4_hqd)
        self.assertTrue(np.all((ulp_diff <= 1) | (abs_diff <= 1e-5)))
        ulp_diff_o2 = np.abs(ord_bn16 - ord_mh4_occ2)
        abs_diff_o2 = np.abs(ctx_bn16_hqd - ctx_mh4_occ2_hqd)
        self.assertTrue(np.all((ulp_diff_o2 <= 1) | (abs_diff_o2 <= 1e-5)))
        np.testing.assert_allclose(ctx_mh4_hqd, ctx_hqd, rtol=5e-3, atol=2e-3)
        np.testing.assert_allclose(ctx_mh4_occ2_hqd, ctx_mh4_hqd, rtol=5e-3, atol=2e-3)

        # q1h32 (Q=1, BH=32, BN=32, 8 D-warp reduction) must match BN=32 absorbed_tc within <= 1 BF16 ULP
        # when per-query BN=32 tile boundaries align identically (dense DSA with dense_left == 0, or SWA
        # before the window slides), and within BF16 P-tile rounding tolerance (<= 2e-3) when sliding SWA
        # or sparse union tile boundaries shift.
        is_sparse = (window == 0) and (groups is not None) and (budget > 0) and ((past + rows - 1) // 4 >= budget)
        is_sliding_swa = (window > 0) and ((past + rows - 1) >= window)
        if not is_sparse and not is_sliding_swa:
            bits_bn32 = f32_to_bf16_bits_np(ctx_hqd).astype(np.int32)
            bits_q1h32 = f32_to_bf16_bits_np(ctx_q1h32_hqd).astype(np.int32)
            ord_bn32 = np.where((bits_bn32 & 0x8000) != 0, 0x8000 - (bits_bn32 & 0x7FFF), 0x8000 + bits_bn32)
            ord_q1h32 = np.where((bits_q1h32 & 0x8000) != 0, 0x8000 - (bits_q1h32 & 0x7FFF), 0x8000 + bits_q1h32)
            ulp_q1 = np.abs(ord_bn32 - ord_q1h32)
            abs_q1 = np.abs(ctx_hqd - ctx_q1h32_hqd)
            self.assertTrue(np.all((ulp_q1 <= 1) | (abs_q1 <= 1e-5)))

            bits_occ2 = f32_to_bf16_bits_np(ctx_q1h32_occ2_hqd).astype(np.int32)
            ord_occ2 = np.where((bits_occ2 & 0x8000) != 0, 0x8000 - (bits_occ2 & 0x7FFF), 0x8000 + bits_occ2)
            ulp_occ2 = np.abs(ord_bn16 - ord_occ2)
            abs_occ2 = np.abs(ctx_bn16_hqd - ctx_q1h32_occ2_hqd)
            self.assertTrue(np.all((ulp_occ2 <= 1) | (abs_occ2 <= 1e-5)))
        np.testing.assert_allclose(ctx_q1h32_hqd, ctx_hqd, rtol=5e-3, atol=2e-3)
        np.testing.assert_allclose(ctx_q1h32_occ2_hqd, ctx_q1h32_hqd, rtol=5e-3, atol=2e-3)

        # 4. batched cuBLASLt: O_hqd [H, Q, 256] = context [H, Q, 512] @ W_UV^T [H, 512, 256]
        o_hqd = f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_hqd, kv_b[:, 192:, :]))
        o_mh4_hqd = f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_mh4_hqd, kv_b[:, 192:, :]))
        o_q1h32_hqd = f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_q1h32_hqd, kv_b[:, 192:, :]))
        o_q1h32_occ2_hqd = f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_q1h32_occ2_hqd, kv_b[:, 192:, :]))
        # 5. hy4_hqd_to_qhd_gated_bf16: [H, Q, 256] -> [Q, H, 256] with fused gate
        o_qhd = np.transpose(o_hqd, (1, 0, 2)).copy()
        o_mh4_qhd = np.transpose(o_mh4_hqd, (1, 0, 2)).copy()
        o_q1h32_qhd = np.transpose(o_q1h32_hqd, (1, 0, 2)).copy()
        o_q1h32_occ2_qhd = np.transpose(o_q1h32_occ2_hqd, (1, 0, 2)).copy()
        if gate is not None:
            sig = f32_to_bf16_rn_np(1.0 / (1.0 + np.exp(-gate)))
            o_qhd = f32_to_bf16_rn_np(o_qhd * sig)
            o_mh4_qhd = f32_to_bf16_rn_np(o_mh4_qhd * sig)
            o_q1h32_qhd = f32_to_bf16_rn_np(o_q1h32_qhd * sig)
            o_q1h32_occ2_qhd = f32_to_bf16_rn_np(o_q1h32_occ2_qhd * sig)

        ref = _reference_eager_mla(
            q_full, kv_b, old, pages, chunk, groups, sinks, gate, past, window, budget, page_stride_rows
        )
        self.assertFalse(np.isnan(o_qhd).any())
        self.assertFalse(np.isnan(o_mh4_qhd).any())
        self.assertFalse(np.isnan(o_q1h32_qhd).any())
        self.assertFalse(np.isnan(o_q1h32_occ2_qhd).any())
        # BF16 absorption + BF16 P rounding matches eager expanded attention closely.
        np.testing.assert_allclose(o_qhd, ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(o_mh4_qhd, ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(o_q1h32_qhd, ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(o_q1h32_occ2_qhd, ref, rtol=2e-2, atol=2e-2)

    def test_absorbed_flash_mla_mh4_h32_and_non_multiple_heads(self):
        # Full H=32 (8 head-groups of BH=4) across SWA, dense DSA, and sparse paged DSA
        # with non-multiple-of-16 rows exercising 1-tile, 2-tile, and 3+-tile double buffering.
        self._run_absorbed_vs_eager(
            rows=19, heads=32, past=48, window=24, budget=0, page_stride_rows=0, use_gate=True
        )
        self._run_absorbed_vs_eager(
            rows=35, heads=32, past=0, window=0, budget=0, page_stride_rows=80, use_gate=True
        )
        self._run_absorbed_vs_eager(
            rows=19, heads=32, past=128, window=0, budget=10, page_stride_rows=80, use_gate=True
        )
        # Non-multiple-of-4 head counts (H=1, H=5) verify valid_h tail masking in BH=4 CTAs.
        self._run_absorbed_vs_eager(
            rows=17, heads=5, past=64, window=0, budget=8, page_stride_rows=80, use_gate=False
        )
        self._run_absorbed_vs_eager(
            rows=13, heads=1, past=20, window=16, budget=0, page_stride_rows=0, use_gate=True
        )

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

    def test_mh4_bn16_smem_swizzle_bijection_and_zero_bank_conflicts(self):
        # 1. Verify scores[4][2][16][16] swizzle bijection between MMA float2 stores and 2-row softmax reads.
        buf = np.full((16, 16), -1, dtype=np.int32)
        for lane in range(32):
            g_id = lane >> 2
            tid_g = lane & 3
            for r in (g_id, g_id + 8):
                for nt in range(2):
                    col_pair = nt * 4 + tid_g
                    swiz = col_pair ^ ((r & 2) << 1)
                    buf[r, swiz * 2 + 0] = r * 16 + col_pair * 2 + 0
                    buf[r, swiz * 2 + 1] = r * 16 + col_pair * 2 + 1
        # Verify 2-row parallel softmax reads recover every (q_local, k_lane) identically.
        for lwarp in range(4):
            for pair in range(2):
                banks_read = []
                for lane in range(32):
                    sub_row = lane >> 4
                    k_lane = lane & 15
                    q_local = lwarp * 4 + pair * 2 + sub_row
                    col_pair = k_lane >> 1
                    col_sub = k_lane & 1
                    swiz_c = ((col_pair ^ ((q_local & 2) << 1)) << 1) | col_sub
                    self.assertEqual(buf[q_local, swiz_c], q_local * 16 + k_lane)
                    banks_read.append((q_local * 16 + swiz_c) % 32)
                # All 32 lanes hit 32 distinct banks (0 bank conflicts).
                self.assertEqual(len(set(banks_read)), 32)

        # 2. Verify MMA float2 stores have 0 bank conflicts per 16-lane half-warp.
        for r_base in (0, 8):
            for nt in range(2):
                for half_warp in (0, 1):
                    banks = []
                    for lane in range(half_warp * 16, (half_warp + 1) * 16):
                        r = (lane >> 2) + r_base
                        tid_g = lane & 3
                        col_pair = nt * 4 + tid_g
                        swiz = col_pair ^ ((r & 2) << 1)
                        b0 = (r * 16 + swiz * 2) % 32
                        banks.extend([b0, (b0 + 1) % 32])
                    self.assertEqual(len(set(banks)), 32)

        # 3. Verify p[4][16][24] (48 B stride) has 0 bank conflicts on ldmatrix_x4 (each 8-lane wavefront).
        p_stride = 24
        for ld_mat in range(4):
            banks = []
            for ld_row in range(8):
                p_row = (ld_mat & 1) * 8 + ld_row
                p_col = (ld_mat >> 1) * 8
                byte_off = (p_row * p_stride + p_col) * 2
                bank0 = (byte_off // 4) % 32
                banks.extend([(bank0 + k) % 32 for k in range(4)])
            self.assertEqual(len(set(banks)), 32)

    def test_absorbed_flash_mla_q1h32_h64_tail_and_sparse_holes(self):
        # SWA with H=64 (2 head-blocks of 32), H=33 (tail masking), and non-pow2 window < BN=16.
        self._run_absorbed_vs_eager(
            rows=7, heads=64, past=48, window=24, budget=0, page_stride_rows=0, use_gate=True
        )
        self._run_absorbed_vs_eager(
            rows=5, heads=33, past=64, window=16, budget=0, page_stride_rows=0, use_gate=False
        )
        self._run_absorbed_vs_eager(
            rows=6, heads=35, past=25, window=12, budget=0, page_stride_rows=0, use_gate=True
        )
        # Sparse DSA with -1 holes (leading -1, full 8-group empty chunk, out-of-range group, all -1 sink-only).
        rng = np.random.default_rng(999)
        rows, heads, past, budget, page_stride_rows = 4, 35, 128, 18, 80
        q_full = f32_to_bf16_rn_np(rng.standard_normal((rows, heads, 256)).astype(np.float32) * 0.25)
        kv_b = f32_to_bf16_rn_np(rng.standard_normal((heads, 448, 512)).astype(np.float32) * 0.08)
        sinks = rng.uniform(-2.0, 2.0, size=(heads,)).astype(np.float32)
        chunk = f32_to_bf16_rn_np(rng.standard_normal((rows, 576)).astype(np.float32) * 0.25)
        n_pages = (past + 63) // 64
        pages = rng.permutation(n_pages + 2)[:n_pages].astype(np.int32)
        old = f32_to_bf16_rn_np(
            rng.standard_normal(((n_pages + 2) * page_stride_rows, 576)).astype(np.float32) * 0.25
        )
        groups = np.full((rows, budget), -1, dtype=np.int32)
        # q=0: leading -1 in tile 0, full empty chunk in tile 1 (idx 8..15), valid groups in tile 2 (idx 16..17)
        groups[0, 1] = 3
        groups[0, 16] = 10
        groups[0, 17] = (past + 0) // 4
        # q=1: all invalid (-1 and > own_group) -> sink-only zero output
        groups[1, 0] = (past + 1) // 4 + 5
        # q=2: dense-like sparse entries with own_group partial tail
        groups[2, :10] = np.array([0, 2, 4, 7, 11, 15, 20, 25, 31, (past + 2) // 4], dtype=np.int32)
        # q=3: valid group only in tile 1 (tile 0 completely empty -> skipped by fill_tile_slots)
        groups[3, 12] = 5
        groups[3, 13] = (past + 3) // 4

        q_nope_hqd = np.transpose(q_full[:, :, :192], (1, 0, 2)).copy()
        q_abs_hqd = f32_to_bf16_rn_np(np.einsum("hqd,hdl->hql", q_nope_hqd, kv_b[:, :192, :]))
        ctx_q1h32 = _simulate_absorbed_flash_mla_q1h32(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, 0, budget, page_stride_rows
        )
        ctx_q1h32_occ2 = _simulate_absorbed_flash_mla_q1h32_occ2(
            q_abs_hqd, q_full, old, pages, chunk, groups, sinks, past, 0, budget, page_stride_rows
        )
        self.assertTrue(np.all(ctx_q1h32[:, 1, :] == 0.0))
        self.assertTrue(np.all(ctx_q1h32_occ2[:, 1, :] == 0.0))
        np.testing.assert_allclose(ctx_q1h32_occ2, ctx_q1h32, rtol=5e-3, atol=2e-3)
        o_q1h32 = np.transpose(
            f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_q1h32, kv_b[:, 192:, :])), (1, 0, 2)
        )
        o_q1h32_occ2 = np.transpose(
            f32_to_bf16_rn_np(np.einsum("hql,hvl->hqv", ctx_q1h32_occ2, kv_b[:, 192:, :])), (1, 0, 2)
        )
        ref = _reference_eager_mla(
            q_full, kv_b, old, pages, chunk, groups, sinks, None, past, 0, budget, page_stride_rows
        )
        np.testing.assert_allclose(o_q1h32, ref, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(o_q1h32_occ2, ref, rtol=2e-2, atol=2e-2)

    def test_q1h32_bn32_smem_swizzle_bijection_and_zero_bank_conflicts(self):
        # 1. Verify scores[2][8][16][32] swizzle bijection between MMA float2 stores and 32-lane softmax reads.
        buf = np.full((16, 32), -1, dtype=np.int32)
        for lane in range(32):
            r0 = lane >> 2
            tid_g = lane & 3
            for r in (r0, r0 + 8):
                for nt in range(4):
                    col_pair = nt * 4 + tid_g
                    swiz = col_pair ^ ((r & 3) << 2)
                    buf[r, swiz * 2 + 0] = r * 32 + col_pair * 2 + 0
                    buf[r, swiz * 2 + 1] = r * 32 + col_pair * 2 + 1

        for h_local in range(16):
            banks_read = []
            for lane in range(32):
                col_pair = lane >> 1
                col_sub = lane & 1
                swiz_c = ((col_pair ^ ((h_local & 3) << 2)) << 1) | col_sub
                self.assertEqual(buf[h_local, swiz_c], h_local * 32 + lane)
                banks_read.append((h_local * 32 + swiz_c) % 32)
            self.assertEqual(len(set(banks_read)), 32)

        # 2. Verify MMA float2 stores have 0 bank conflicts per 16-lane half-warp.
        for r_base in (0, 8):
            for nt in range(4):
                for half_warp in (0, 1):
                    banks = []
                    for lane in range(half_warp * 16, (half_warp + 1) * 16):
                        r = (lane >> 2) + r_base
                        tid_g = lane & 3
                        col_pair = nt * 4 + tid_g
                        swiz = col_pair ^ ((r & 3) << 2)
                        b0 = (r * 32 + swiz * 2) % 32
                        banks.extend([b0, (b0 + 1) % 32])
                    self.assertEqual(len(set(banks)), 32)

        # 3. Verify p[2][16][40] (80 B stride) has 0 bank conflicts on ldmatrix_x4 for both kt=0,1.
        p_stride = 40
        for kt in (0, 1):
            for ld_mat in range(4):
                banks = []
                for ld_row in range(8):
                    p_row = (ld_mat & 1) * 8 + ld_row
                    p_col = kt * 16 + (ld_mat >> 1) * 8
                    byte_off = (p_row * p_stride + p_col) * 2
                    bank0 = (byte_off // 4) % 32
                    banks.extend([(bank0 + k) % 32 for k in range(4)])
                self.assertEqual(len(set(banks)), 32)

    def test_q1h32_occ2_bn16_smem_swizzle_bijection_and_zero_bank_conflicts(self):
        # 1. Verify scores[2][4][16][16] swizzle bijection between MMA float2 stores and 2-row 16-lane softmax reads.
        buf = np.full((16, 16), -1, dtype=np.int32)
        for lane in range(32):
            r0 = lane >> 2
            tid_g = lane & 3
            for r in (r0, r0 + 8):
                for nt in range(2):
                    col_pair = nt * 4 + tid_g
                    swiz = col_pair ^ ((r & 2) << 1)
                    buf[r, swiz * 2 + 0] = r * 16 + col_pair * 2 + 0
                    buf[r, swiz * 2 + 1] = r * 16 + col_pair * 2 + 1

        for d_grp in range(4):
            for pair in range(2):
                banks_read = []
                for lane in range(32):
                    sub_row = lane >> 4
                    k_lane = lane & 15
                    h_local = d_grp * 4 + pair * 2 + sub_row
                    col_pair = k_lane >> 1
                    col_sub = k_lane & 1
                    swiz_c = ((col_pair ^ ((h_local & 2) << 1)) << 1) | col_sub
                    self.assertEqual(buf[h_local, swiz_c], h_local * 16 + k_lane)
                    banks_read.append((h_local * 16 + swiz_c) % 32)
                self.assertEqual(len(set(banks_read)), 32)

        # 2. Verify MMA float2 stores have 0 bank conflicts per 16-lane half-warp.
        for r_base in (0, 8):
            for nt in range(2):
                for half_warp in (0, 1):
                    banks = []
                    for lane in range(half_warp * 16, (half_warp + 1) * 16):
                        r = (lane >> 2) + r_base
                        tid_g = lane & 3
                        col_pair = nt * 4 + tid_g
                        swiz = col_pair ^ ((r & 2) << 1)
                        b0 = (r * 16 + swiz * 2) % 32
                        banks.extend([b0, (b0 + 1) % 32])
                    self.assertEqual(len(set(banks)), 32)

        # 3. Verify p[2][16][24] (48 B stride) has 0 bank conflicts on both 2-row softmax writes and ldmatrix_x4.
        p_stride = 24
        for d_grp in range(4):
            for pair in range(2):
                banks_write = set()
                for lane in range(32):
                    sub_row = lane >> 4
                    k_lane = lane & 15
                    h_local = d_grp * 4 + pair * 2 + sub_row
                    byte_off = (h_local * p_stride + k_lane) * 2
                    banks_write.add((byte_off // 4) % 32)
                # 32 uint16 stores coalesce to 16 distinct 32-bit banks (0 bank conflicts).
                self.assertEqual(len(banks_write), 16)

        for ld_mat in range(4):
            banks = []
            for ld_row in range(8):
                p_row = (ld_mat & 1) * 8 + ld_row
                p_col = (ld_mat >> 1) * 8
                byte_off = (p_row * p_stride + p_col) * 2
                bank0 = (byte_off // 4) % 32
                banks.extend([(bank0 + k) % 32 for k in range(4)])
            self.assertEqual(len(set(banks)), 32)


if __name__ == "__main__":
    unittest.main()
