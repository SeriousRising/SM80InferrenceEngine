import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, marlin_moe_fast, test_marlin_moe_fast

ROOT = Path(__file__).resolve().parents[1]


def simulate_part1_part2_coverage(
    parallel: int,
    n_tiles: int,
    k_tiles: int,
    grid_dim: int,
) -> tuple[list[tuple[int, int, int, int]], int, int]:
    """Exact Python model of the contiguous part1 + two-tile SK part2 partition
    in kernels/marlin_moe_fast/marlin_template.h.

    Returns (segments, fast_block_reads, stock_block_reads) where each segment
    is (par_id, slice_col, k_start, k_end).
    """
    global_mn_tiles = parallel * n_tiles
    part2_mn_tiles = global_mn_tiles
    part1_mn_iters_init = 0
    if global_mn_tiles > grid_dim:
        part2_mn_tiles = global_mn_tiles % grid_dim
        if part2_mn_tiles * 3 <= grid_dim:
            part2_mn_tiles += grid_dim
        part1_mn_iters_init = (global_mn_tiles - part2_mn_tiles) // grid_dim

    iters = (k_tiles * part2_mn_tiles + grid_dim - 1) // grid_dim if part2_mn_tiles > 0 else 0

    segments: list[tuple[int, int, int, int]] = []
    fast_reads = 0
    stock_reads = 0

    for cta in range(grid_dim):
        # Fast contiguous part1 + par_id != block_id guard.
        block_id = -1
        stock_block_id = -1
        for step in range(part1_mn_iters_init):
            tile_fast = cta * part1_mn_iters_init + step
            par_id = tile_fast // n_tiles
            slice_col = tile_fast % n_tiles
            if par_id != block_id:
                fast_reads += 1
                block_id = par_id
            segments.append((par_id, slice_col, 0, k_tiles))

            # Count what stock strided part1 without guard would have done.
            tile_stock = cta + step * grid_dim
            stock_reads += 1
            stock_block_id = tile_stock // n_tiles
        _ = stock_block_id

        # Part2 (two-tile split-K), identical tile indices to stock.
        if part2_mn_tiles == 0:
            continue
        slice_col_par = (iters * cta) // k_tiles
        slice_row = (iters * cta) % k_tiles
        base = global_mn_tiles - part2_mn_tiles
        slice_col = (slice_col_par + base) % n_tiles
        par_id = (slice_col_par + base) // n_tiles
        if par_id < parallel and par_id != block_id:
            fast_reads += 1
            block_id = par_id
        if par_id < parallel:
            stock_reads += 1

        while True:
            slice_iters = iters * (cta + 1) - (k_tiles * slice_col_par + slice_row)
            if slice_iters < 0 or slice_col_par >= part2_mn_tiles:
                break
            if slice_row + slice_iters > k_tiles:
                slice_iters = k_tiles - slice_row
            if slice_iters == 0:
                break
            if slice_col == n_tiles:
                slice_col = 0
                par_id += 1
                if par_id < parallel and par_id != block_id:
                    fast_reads += 1
                    block_id = par_id
                if par_id < parallel:
                    stock_reads += 1
            segments.append((par_id, slice_col, slice_row, slice_row + slice_iters))
            slice_row = 0
            slice_col_par += 1
            slice_col += 1

    return segments, fast_reads, stock_reads


class MarlinMoeFastPackTest(unittest.TestCase):
    def test_kernel_cache_size_matches_vllm_formula_for_s3_and_s4(self):
        # s4 must match stock marlin_moe byte-for-byte.
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 128, 4), 57_600)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 4), 28_928)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 64, 4), 37_120)
        # s3 drops smem by 25% of staged buffers (~43.2 KB for k128_n128_t256_s3).
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 128, 3), 43_264)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3), 21_760)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 64, 3), 27_904)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3), 37_120)

        # m16 reserves 256 bytes of metadata, 16 BF16 rows per stage and one byte per scale.
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3, 16), 34_048)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3, 16), 20_224)

    def test_build_marlin_moe_fast_and_build_kernels_dispatch(self):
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
                "printf 'FAKE_SM80_CUBIN_MARLIN_MOE_FAST' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "marlin_moe_fast"
            manifest = marlin_moe_fast.build_marlin_fast(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / marlin_moe_fast.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 9)
            expected_names = [
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "marlin_nvfp4_fast_m8_k128_n128_t256_s3",
                "marlin_nvfp4_fast_m8_k128_n64_t128_s3",
                "marlin_nvfp4_fast_m8_k64_n256_t256_s3",
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s4",
                "marlin_nvfp4_fast_m8_k128_n128_t256_s4",
                "marlin_nvfp4_fast_m16_k64_n256_t128_s3",
                "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
            ]
            self.assertEqual([k["name"] for k in manifest["kernels"]], expected_names)
            for kernel, (_, tk, tn, threads, stages, shared) in zip(
                manifest["kernels"], marlin_moe_fast.GEMM_CONFIGS + marlin_moe_fast.M16_GEMM_CONFIGS, strict=True
            ):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(len(kernel["arguments"]), 22)
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], threads // 32)
                self.assertEqual(kernel["num_stages"], stages)
                self.assertEqual(kernel["shared_memory_bytes"], shared)
                self.assertEqual(
                    kernel["constexprs"],
                    {
                        "MOE_BLOCK_SIZE": 16 if "_m16_" in kernel["name"] else 8,
                        "THREAD_K": tk,
                        "THREAD_N": tn,
                        "THREADS": threads,
                        "STAGES": stages,
                        "GROUP_BLOCKS": 1,
                    },
                )
                self.assertEqual(kernel["cubin"], marlin_moe_fast.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)

            # Verify tools/build_kernels.py --set marlin_moe_fast dispatches properly.
            self.assertIn("marlin_moe_fast", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "marlin_moe_fast",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 9 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_test_marlin_moe_fast_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_marlin_moe_fast.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["stock_baseline"], "marlin_nvfp4_m8_k64_n128_t128")
            self.assertEqual(len(payload["variants"]), 7)
            self.assertEqual([s["m"] for s in payload["bench_shapes"]], [5, 20, 40, 80])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_skewed_routing_hits_target_active_expert_counts(self):
        for m_val, target in test_marlin_moe_fast.BENCH_SHAPES:
            ids = test_marlin_moe_fast.skewed_topk_ids(m_val, target)
            self.assertEqual(len(ids), m_val * 10)
            self.assertEqual(len(set(ids)), target)
            # Every token's top-10 IDs are distinct and in-range.
            for row in range(m_val):
                token_ids = ids[row * 10 : (row + 1) * 10]
                self.assertEqual(len(set(token_ids)), 10)
                self.assertTrue(all(0 <= idx < 512 for idx in token_ids))

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_MARLIN_MOE_FAST"
            (pack_dir / marlin_moe_fast.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = marlin_moe_fast.manifest_for_digest(digest)
            manifest["kernels"][3]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_marlin_moe_fast.Driver.__new__(test_marlin_moe_fast.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_contiguous_part1_and_part2_cover_every_tile_exactly_once(self):
        cases = [
            # (parallel, n_tiles, k_tiles, grid_dim)
            (0, 10, 40, 296),       # empty
            (1, 5, 40, 296),        # global_mn_tiles << gridDim.x (part1 == 0)
            (10, 10, 40, 296),      # global_mn_tiles < gridDim.x (part1 == 0)
            (29, 10, 40, 296),      # 290 < 296 (part1 == 0)
            (30, 10, 40, 296),      # 300 > 296, rem=4, 4*3<=296 -> part1 == 0
            (40, 10, 40, 296),      # 400 > 296, rem=104, 104*3>296 -> part1 == 1
            (59, 10, 40, 296),      # 590 == 2*296 - 2
            (60, 10, 40, 296),      # 600 > 2*296 -> part1 == 1
            (46, 10, 40, 296),      # c1 w13 n128
            (46, 20, 10, 296),      # c1 w2 n128
            (46, 10, 10, 296),      # c1 w2 n256
            (215, 10, 40, 296),     # c16 w13 n128
            (215, 20, 10, 296),     # c16 w2 n128
            (215, 10, 10, 222),     # c16 w2 n256 (3 CTAs/SM)
            (390, 10, 40, 296),     # prefill M=80 w13 n128
            (390, 20, 10, 296),     # prefill M=80 w2 n128
            (390, 5, 40, 222),      # prefill M=80 w13 n256
            (390, 20, 5, 222),      # prefill M=80 w2 k128
        ]
        for parallel, n_tiles, k_tiles, grid_dim in cases:
            segments, fast_reads, stock_reads = simulate_part1_part2_coverage(
                parallel, n_tiles, k_tiles, grid_dim
            )
            covered: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for par_id, slice_col, ks, ke in segments:
                self.assertTrue(0 <= par_id < parallel)
                self.assertTrue(0 <= slice_col < n_tiles)
                self.assertTrue(0 <= ks < ke <= k_tiles)
                covered.setdefault((par_id, slice_col), []).append((ks, ke))

            self.assertEqual(
                len(covered),
                parallel * n_tiles,
                msg=f"tile count mismatch for {(parallel, n_tiles, k_tiles, grid_dim)}",
            )
            for key, ranges in covered.items():
                ranges.sort()
                cursor = 0
                for ks, ke in ranges:
                    self.assertEqual(
                        ks,
                        cursor,
                        msg=f"gap or overlap on tile {key} for {(parallel, n_tiles, k_tiles, grid_dim)}: {ranges}",
                    )
                    cursor = ke
                self.assertEqual(cursor, k_tiles)
            self.assertLessEqual(fast_reads, stock_reads)

        # Quantify the read_moe_block_data reduction on c16 w2 (215 experts, n_tiles=20, grid=296).
        _, fast_reads, stock_reads = simulate_part1_part2_coverage(215, 20, 10, 296)
        self.assertLess(fast_reads, stock_reads // 4)


if __name__ == "__main__":
    unittest.main()
