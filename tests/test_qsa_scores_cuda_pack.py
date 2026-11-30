import hashlib
import json
import os
import random
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, qsa_scores_cuda, test_qsa_scores_cuda

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTXAS_CLEAN = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'qsa_index_scores_m1_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_index_scores_m1_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 52 registers, 256 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_index_scores_m8_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_index_scores_m8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, 12880 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_index_scores_m16_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_index_scores_m16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 17040 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_index_scores_m32_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_index_scores_m32_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 104 registers, used 1 barriers, 25360 bytes smem, 392 bytes cmem[0]
"""


VARIANTS = [
    f"qsa_index_scores_m{rows}_{kind}_cuda"
    for rows in (1, 8, 16) for kind in ("hist", "persist", "persist_hist")
]
SAMPLE_PTXAS_CLEAN += "".join(
    f"ptxas info : Compiling entry function '{name}' for 'sm_80'\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info : Used 64 registers, 256 bytes smem\n"
    for name in VARIANTS
)


def _simulate_tiled_cuda_kernel(
    index_q,
    compressed_k,
    page_table,
    positions,
    token_request,
    scores_stride: int,
    *,
    block_m: int,
    direct_pages: bool,
    sentinel: float = test_qsa_scores_cuda.SENTINEL,
) -> list[list[float]]:
    """Exact CPU simulation of `qsa_index_scores_tiled_impl<BLOCK_M>` including
    CTA tiling, request-boundary sub-ranges, m16n8k16 lane/shuffle reduction,
    and coalesced transpose stores."""
    num_tokens = len(positions)
    out = [[sentinel] * scores_stride for _ in range(num_tokens)]
    if num_tokens == 0:
        return out

    max_vis_global = max(
        ((p + 1) // qsa_scores_cuda.COMPRESS_RATIO) if p >= 0 else 0 for p in positions
    )
    # Include an extra tile beyond max_vis_global to exercise CTA early-exit.
    num_n_tiles = max(1, (max_vis_global + qsa_scores_cuda.BLOCK_N - 1) // qsa_scores_cuda.BLOCK_N + 1)
    num_m_tiles = (num_tokens + block_m - 1) // block_m
    n_tiles = (block_m * qsa_scores_cuda.INDEX_HEADS) // 8
    f32 = test_qsa_scores_cuda._f32

    for m_tile in range(num_m_tiles):
        first_row = m_tile * block_m
        tile_rows = min(block_m, num_tokens - first_row)
        s_vis = [
            ((positions[first_row + r] + 1) // qsa_scores_cuda.COMPRESS_RATIO)
            if positions[first_row + r] >= 0
            else 0
            for r in range(tile_rows)
        ]
        s_req = [token_request[first_row + r] for r in range(tile_rows)]
        tile_max_vis = max(s_vis)
        uniform_req = all(r == s_req[0] for r in s_req)

        for n_tile in range(num_n_tiles):
            block_base = n_tile * qsa_scores_cuda.BLOCK_N
            if block_base >= tile_max_vis:
                continue

            sub_start = 0
            while sub_start < tile_rows:
                req = s_req[sub_start]
                if uniform_req:
                    sub_end = tile_rows
                    sub_max_vis = tile_max_vis
                else:
                    sub_end = sub_start + 1
                    sub_max_vis = s_vis[sub_start]
                    while sub_end < tile_rows and s_req[sub_end] == req:
                        sub_max_vis = max(sub_max_vis, s_vis[sub_end])
                        sub_end += 1
                    if block_base >= sub_max_vis:
                        sub_start = sub_end
                        continue

                first_cblock = page_table[req][0] * qsa_scores_cuda.CPAGE if direct_pages else 0
                phys_cblock = []
                for k_row in range(qsa_scores_cuda.BLOCK_N):
                    blk = block_base + k_row
                    if blk < sub_max_vis:
                        if direct_pages:
                            phys_cblock.append(first_cblock + blk)
                        else:
                            pg = page_table[req][blk // qsa_scores_cuda.CPAGE]
                            phys_cblock.append(pg * qsa_scores_cuda.CPAGE + (blk % qsa_scores_cuda.CPAGE))
                    else:
                        phys_cblock.append(-1)

                # Simulate 4 warps x 32 lanes executing m16n8k16 + shfl_xor(..., 1) + smem.out.
                smem_out = [[0.0] * qsa_scores_cuda.BLOCK_N for _ in range(block_m)]
                for warp in range(4):
                    for nt in range(n_tiles):
                        lane_p0 = [0.0] * 32
                        lane_p1 = [0.0] * 32
                        for lane in range(32):
                            g_id = lane >> 2
                            tid_g = lane & 3
                            key_r0 = warp * 16 + g_id
                            key_r1 = key_r0 + 8
                            q_col0 = nt * 8 + 2 * tid_g
                            q_col1 = q_col0 + 1
                            m_local = q_col0 >> 2
                            h0 = q_col0 & 3
                            h1 = q_col1 & 3

                            def _dot(k_r: int, h_idx: int) -> float:
                                phys = phys_cblock[k_r]
                                if phys < 0 or not (sub_start <= m_local < sub_end):
                                    return 0.0
                                kv = compressed_k[phys]
                                qv = index_q[first_row + m_local][h_idx]
                                acc = 0.0
                                for d in range(len(kv)):
                                    acc = f32(acc + f32(f32(kv[d]) * f32(qv[d])))
                                return acc

                            d0, d1 = _dot(key_r0, h0), _dot(key_r0, h1)
                            d2, d3 = _dot(key_r1, h0), _dot(key_r1, h1)
                            lane_p0[lane] = f32((d0 if d0 > 0.0 else 0.0) + (d1 if d1 > 0.0 else 0.0))
                            lane_p1[lane] = f32((d2 if d2 > 0.0 else 0.0) + (d3 if d3 > 0.0 else 0.0))

                        for lane in range(32):
                            g_id = lane >> 2
                            tid_g = lane & 3
                            if (tid_g & 1) == 0:
                                m_local = nt * 2 + (tid_g >> 1)
                                key_r0 = warp * 16 + g_id
                                key_r1 = key_r0 + 8
                                smem_out[m_local][key_r0] = f32(lane_p0[lane] + lane_p0[lane ^ 1])
                                smem_out[m_local][key_r1] = f32(lane_p1[lane] + lane_p1[lane ^ 1])

                for m_local in range(sub_start, sub_end):
                    vis = s_vis[m_local]
                    for col in range(qsa_scores_cuda.BLOCK_N):
                        blk = block_base + col
                        if blk < vis and blk < scores_stride:
                            out[first_row + m_local][blk] = smem_out[m_local][col]

                sub_start = sub_end

    return out


class QsaScoresCudaPackTest(unittest.TestCase):
    def test_build_qsa_scores_cuda_manifest_schema_and_ptxas_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "printf 'FAKE_SM80_CUBIN_QSA_SCORES_CUDA' > \"$out\"\n"
                "cat >&2 <<'EOF'\n"
                + SAMPLE_PTXAS_CLEAN
                + "EOF\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "qsa_scores_cuda"
            manifest = qsa_scores_cuda.build_qsa_scores_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / qsa_scores_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 13)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    "qsa_index_scores_m1_cuda",
                    "qsa_index_scores_m8_cuda",
                    "qsa_index_scores_m16_cuda",
                    "qsa_index_scores_m32_cuda",
                    *VARIANTS,
                ],
            )
            for kernel, expected_bm, expected_regs, expected_smem in zip(
                manifest["kernels"][:4],
                (1, 8, 16, 32),
                (52, 48, 64, 104),
                (256, 12880, 17040, 25360),
                strict=True,
            ):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], 4)
                self.assertEqual(kernel["num_stages"], 2)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], qsa_scores_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["constexprs"]["BLOCK_M"], expected_bm)
                self.assertEqual(kernel["constexprs"]["BLOCK_N"], 64)
                self.assertEqual(kernel["constexprs"]["PAGE"], 64)
                self.assertEqual(kernel["constexprs"]["CPAGE"], 16)
                self.assertEqual(kernel["constexprs"]["INDEX_HEADS"], 4)
                self.assertEqual(kernel["constexprs"]["D"], 128)
                self.assertEqual(kernel["ptxas"]["registers"], expected_regs)
                self.assertEqual(kernel["ptxas"]["smem_bytes"], expected_smem)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)

            for entry in manifest["kernels"][4:]:
                hist = entry["name"].endswith("_hist_cuda")
                args = [(a["name"], a["type"]) for a in entry["arguments"]]
                self.assertEqual(args, qsa_scores_cuda.SCORES_ARGUMENTS + ([("global_hist_ptr", "*u32")] if hist else []))
                self.assertEqual(entry["cubin"], qsa_scores_cuda.VARIANT_CUBIN)
                self.assertEqual(entry["grid"].endswith(", N, 1)"), "_persist" in entry["name"])

            # Verify tools/build_kernels.py --set qsa_scores_cuda dispatches cleanly.
            self.assertIn("qsa_scores_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "qsa_scores_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 13 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_ptxas_verifier_rejects_spills_and_oversized_smem(self):
        parsed = qsa_scores_cuda.parse_ptxas_v(SAMPLE_PTXAS_CLEAN)
        qsa_scores_cuda.verify_ptxas_stats(parsed, require_all_kernels=True)

        spilled = SAMPLE_PTXAS_CLEAN.replace(
            "0 bytes spill stores, 0 bytes spill loads",
            "16 bytes spill stores, 16 bytes spill loads",
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            qsa_scores_cuda.verify_ptxas_stats(qsa_scores_cuda.parse_ptxas_v(spilled))

        huge_smem = SAMPLE_PTXAS_CLEAN.replace("25360 bytes smem", "65536 bytes smem")
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            qsa_scores_cuda.verify_ptxas_stats(qsa_scores_cuda.parse_ptxas_v(huge_smem))

        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            qsa_scores_cuda.verify_ptxas_stats({}, require_all_kernels=True)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_QSA_SCORES_CUDA"
            (pack_dir / qsa_scores_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = qsa_scores_cuda.manifest_for_digest(digest)
            # Tamper only the second entry sharing the same cubin.
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_qsa_scores_cuda.Driver.__new__(test_qsa_scores_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_default_dry_run_writes_no_files_and_covers_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_qsa_scores_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(
                payload["kernels"],
                [
                    "qsa_index_scores_m1_cuda",
                    "qsa_index_scores_m8_cuda",
                    "qsa_index_scores_m16_cuda",
                    "qsa_index_scores_m32_cuda",
                    *VARIANTS,
                ],
            )
            self.assertEqual(payload["parity_m_values"], [1, 2, 5, 6, 7, 8, 16, 17, 80, 160, 256])
            self.assertEqual(payload["bench_m_values"], [1, 5, 7, 80, 160, 256])
            self.assertEqual([d["name"] for d in payload["depths"]], ["8k", "96k", "185k"])
            self.assertEqual(len(payload["benchmark_matrix"]), 18)
            self.assertEqual({(v["m"], v["context"]) for v in payload["v2b_matrix"]},
                             {(m, c) for m in (1, 5, 8, 40, 3072) for c in (120000, 170000, 262144)})
            self.assertEqual(payload["geometry"]["PAGE"], 64)
            self.assertEqual(payload["geometry"]["CPAGE"], 16)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_sm80_cuda_source_safety_invariants(self):
        src = qsa_scores_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        # All four entry points present with C linkage and launch bounds.
        self.assertIn("qsa_index_scores_m1_cuda", src)
        self.assertIn("qsa_index_scores_m8_cuda", src)
        self.assertIn("qsa_index_scores_m16_cuda", src)
        self.assertIn("qsa_index_scores_m32_cuda", src)
        self.assertTrue(all(name in src for name in VARIANTS))
        # All __shared__ declarations carry alignas(16).
        shared_lines = [line.strip() for line in src.splitlines() if "__shared__" in line]
        self.assertGreaterEqual(len(shared_lines), 5)
        for line in shared_lines:
            if line.startswith("//"):
                continue
            self.assertIn("alignas(16)", line, msg=f"missing alignas(16): {line}")
        # Required SM80 PTX primitives and memory clobbers.
        self.assertIn("cp.async.cg.shared.global [%0], [%1], 16, %2;", src)
        self.assertIn("const int src_size = valid ? 16 : 0;", src)
        self.assertIn("cp.async.commit_group;", src)
        self.assertIn("cp.async.wait_group %0;", src)
        self.assertIn(': "memory"', src)
        self.assertIn("ldmatrix.sync.aligned.m8n8.x4.shared.b16", src)
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", src)
        self.assertIn("__shfl_xor_sync(0xffffffffu,", src)
        self.assertIn("__shfl_xor_sync(hw_mask,", src)
        # Exact codebase QSA page geometry (PAGE = 64, CPAGE = PAGE / RATIO = 16).
        self.assertRegex(src, r"constexpr int PAGE = 64;")
        self.assertRegex(src, r"constexpr int CPAGE = PAGE / RATIO;")
        # No non-POD __nv_bfloat16 inside union (uses uint16_t).
        self.assertIn("uint16_t k[2][BLOCK_N][BK];", src)
        self.assertIn("uint16_t saved_q[K_SLICES][Q_ROWS][BK];", src)
        # No warp-divergent __syncthreads inside `if (warp == 0)` or `if (tid < ...)` blocks.
        self.assertNotIn("if (warp == 0) {\n        __syncthreads", src)
        self.assertIn("__match_any_sync", src)

    def test_xor_swizzle_and_transpose_zero_bank_conflicts(self):
        # 1. Verify cp.async.cg 8-lane groups (4 chunks/row x 2 rows = 32 banks) have 0 conflicts.
        for row_pair in range(0, 128, 2):
            banks = []
            for r in (row_pair, row_pair + 1):
                row_bank_base = (r * 16) % 32  # BK=32 BF16 = 64 B = 16 banks
                for c in range(4):
                    swiz_c = c ^ ((r >> 1) & 3)
                    start_bank = (row_bank_base + swiz_c * 4) % 32
                    banks.extend((start_bank + b) % 32 for b in range(4))
            self.assertEqual(len(set(banks)), 32, msg=f"cp.async bank conflict at row_pair={row_pair}")

        # 2. Verify ldmatrix.x4 8-lane sub-matrix groups (8 consecutive rows, fixed chunk c)
        #    access 32 distinct banks (0 conflicts) for every base row multiple of 8 and chunk c.
        for base_row in range(0, 128, 8):
            for c in range(4):
                banks = []
                for ld_row in range(8):
                    r = base_row + ld_row
                    row_bank_base = (r * 16) % 32
                    swiz_c = c ^ ((r >> 1) & 3)
                    start_bank = (row_bank_base + swiz_c * 4) % 32
                    banks.extend((start_bank + b) % 32 for b in range(4))
                self.assertEqual(
                    len(set(banks)), 32, msg=f"ldmatrix bank conflict at base={base_row}, c={c}"
                )

        # 3. Verify smem.out[BLOCK_M][72] scatter writes (tid_g in {0, 2}) and coalesced reads
        #    have 0 bank conflicts.
        out_stride = 72
        for warp in range(4):
            for nt in range(16):
                write_banks_r0 = []
                write_banks_r1 = []
                for g_id in range(8):
                    for tid_g in (0, 2):
                        m_local = nt * 2 + (tid_g >> 1)
                        key_r0 = warp * 16 + g_id
                        key_r1 = key_r0 + 8
                        write_banks_r0.append((m_local * out_stride + key_r0) % 32)
                        write_banks_r1.append((m_local * out_stride + key_r1) % 32)
                self.assertEqual(len(set(write_banks_r0)), 16)
                self.assertEqual(len(set(write_banks_r1)), 16)
        for m_local in range(32):
            read_banks_0 = [(m_local * out_stride + lane) % 32 for lane in range(32)]
            read_banks_1 = [(m_local * out_stride + lane + 32) % 32 for lane in range(32)]
            self.assertEqual(len(set(read_banks_0)), 32)
            self.assertEqual(len(set(read_banks_1)), 32)

    def test_pure_python_reference_and_tiled_cuda_simulation_parity(self):
        rng = random.Random(20261120)
        d_small = 16  # Representative D (exact same dot/relu/pairwise/tiling logic)
        pages_per_slot = 12
        cblocks_per_slot = pages_per_slot * qsa_scores_cuda.CPAGE  # 192 blocks
        slots = 4
        compressed_k = [
            [test_qsa_scores_cuda.bf16_round(rng.uniform(-0.8, 0.8)) for _ in range(d_small)]
            for _ in range(slots * cblocks_per_slot)
        ]

        scenarios = [
            # Singleton partial tail (visible % 64 != 0) across M = 1, 2, 5, 6, 7, 8, 17
            ("singleton_m1_vis0_dp1", [0], [0], True),
            ("singleton_m1_vis1_dp1", [3], [0], True),
            ("singleton_m2_vis63_dp0", [250, 251], [0, 0], False),
            ("singleton_m5_vis64_dp0", [251, 252, 253, 254, 255], [0, 0, 0, 0, 0], False),
            ("singleton_m6_dp1", [255, 256, 257, 258, 259, 260], [0] * 6, True),
            ("singleton_m7_dp1", [300 + i for i in range(7)], [0] * 7, True),
            ("singleton_m7_dp0", [300 + i for i in range(7)], [0] * 7, False),
            ("singleton_m8_dp1", [400 + i for i in range(8)], [0] * 8, True),
            ("singleton_m17_dp1", [240 + i for i in range(17)], [0] * 17, True),
            # Mixed requests inside one BLOCK_M=8 decode tile
            ("varlen_m7_dp1", [0, 3, 255, 259, 511, 515, 700], [0, 0, 1, 1, 2, 2, 0], True),
            ("varlen_m7_dp0", [0, 3, 255, 259, 511, 515, 700], [0, 0, 1, 1, 2, 2, 0], False),
            # Varlen multi-request straddling BLOCK_M=8, 16, and 32 boundaries + zero visible
            (
                "varlen_mixed_m35_dp1",
                [0, 2, 3, 255, 259, 511, 515, 700, 704] + [120 + 4 * i for i in range(26)],
                [0, 0, 0, 1, 1, 2, 2, 0, 0] + [1] * 10 + [2] * 9 + [0] * 7,
                True,
            ),
            (
                "varlen_mixed_m35_dp0",
                [0, 2, 3, 255, 259, 511, 515, 700, 704] + [120 + 4 * i for i in range(26)],
                [0, 0, 0, 1, 1, 2, 2, 0, 0] + [1] * 10 + [2] * 9 + [0] * 7,
                False,
            ),
        ]

        for label, positions, token_request, direct_pages in scenarios:
            m = len(positions)
            num_reqs = max(token_request) + 1
            page_table = []
            for r in range(num_reqs):
                slot = (r + 1) % slots
                pages = list(range(slot * pages_per_slot, (slot + 1) * pages_per_slot))
                if not direct_pages:
                    rng.shuffle(pages)
                page_table.append(pages)
            index_q = [
                [
                    [test_qsa_scores_cuda.bf16_round(rng.uniform(-0.8, 0.8)) for _ in range(d_small)]
                    for _ in range(qsa_scores_cuda.INDEX_HEADS)
                ]
                for _ in range(m)
            ]

            ref = test_qsa_scores_cuda.reference_qsa_index_scores_python(
                index_q,
                compressed_k,
                page_table,
                positions,
                token_request,
                cblocks_per_slot,
                direct_pages=direct_pages,
            )
            sim_m8 = _simulate_tiled_cuda_kernel(
                index_q,
                compressed_k,
                page_table,
                positions,
                token_request,
                cblocks_per_slot,
                block_m=8,
                direct_pages=direct_pages,
            )
            sim_m16 = _simulate_tiled_cuda_kernel(
                index_q,
                compressed_k,
                page_table,
                positions,
                token_request,
                cblocks_per_slot,
                block_m=16,
                direct_pages=direct_pages,
            )
            sim_m32 = _simulate_tiled_cuda_kernel(
                index_q,
                compressed_k,
                page_table,
                positions,
                token_request,
                cblocks_per_slot,
                block_m=32,
                direct_pages=direct_pages,
            )
            # Also verify Wave D3 m1 half-warp butterfly reduction parity (<= 1e-5 vs ref & m8).
            sim_m1 = [[test_qsa_scores_cuda.SENTINEL] * cblocks_per_slot for _ in range(m)]
            f32 = test_qsa_scores_cuda._f32
            for row, pos in enumerate(positions):
                vis = ((pos + 1) // qsa_scores_cuda.COMPRESS_RATIO) if pos >= 0 else 0
                if vis == 0:
                    continue
                req = token_request[row]
                first_cblock = page_table[req][0] * qsa_scores_cuda.CPAGE if direct_pages else 0
                for blk in range(min(vis, cblocks_per_slot)):
                    phys = (
                        (first_cblock + blk)
                        if direct_pages
                        else (
                            page_table[req][blk // qsa_scores_cuda.CPAGE] * qsa_scores_cuda.CPAGE
                            + (blk % qsa_scores_cuda.CPAGE)
                        )
                    )
                    kv = compressed_k[phys]
                    h_dots = []
                    for h in range(qsa_scores_cuda.INDEX_HEADS):
                        qv = index_q[row][h]
                        # 16 sub-lanes (each owns 1 dim in d_small=16) + 4-step xor butterfly reduction.
                        lanes = [f32(f32(kv[sl]) * f32(qv[sl])) for sl in range(d_small)]
                        for off in (8, 4, 2, 1):
                            lanes = [f32(lanes[i] + lanes[i ^ off]) for i in range(d_small)]
                        h_dots.append(lanes[0])
                    p01 = f32((h_dots[0] if h_dots[0] > 0.0 else 0.0) + (h_dots[1] if h_dots[1] > 0.0 else 0.0))
                    p23 = f32((h_dots[2] if h_dots[2] > 0.0 else 0.0) + (h_dots[3] if h_dots[3] > 0.0 else 0.0))
                    sim_m1[row][blk] = f32(p01 + p23)
            self.assertEqual(sim_m8, ref, msg=f"{label}: m8 simulation != reference")
            self.assertEqual(sim_m16, ref, msg=f"{label}: m16 simulation != reference")
            self.assertEqual(sim_m32, ref, msg=f"{label}: m32 simulation != reference")
            for row in range(m):
                for blk in range(cblocks_per_slot):
                    self.assertLessEqual(
                        abs(sim_m1[row][blk] - sim_m8[row][blk]),
                        1e-5,
                        msg=f"{label}: m1 simulation != m8 at ({row}, {blk})",
                    )
            # Confirm sentinel preserved beyond visible(row) for every row.
            for row, pos in enumerate(positions):
                vis = (pos + 1) // qsa_scores_cuda.COMPRESS_RATIO
                for blk in range(vis, cblocks_per_slot):
                    self.assertEqual(ref[row][blk], test_qsa_scores_cuda.SENTINEL)


if __name__ == "__main__":
    unittest.main()
