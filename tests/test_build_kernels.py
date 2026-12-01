import hashlib
import json
import re
import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_TRITON = importlib.util.find_spec("triton") is not None

REFERENCE_STEPS = {
    "hc_combine": "hc_combine",
    "hc_norm": "hc_gemma_rms_norm",
    "dense_projections": "bf16_gemm",
    "gdn_qkvz_projection": "w8a16_gemm",
    "hc_lowrank_activation": "hc_lowrank_silu",
    "hc_gated_mix": "hc_gated_mix",
    "gdn_convolution": "causal_conv1d_update",
    "gdn_conv_snapshots": "gdn_conv_history",
    "gdn_unpack_qkv": "gdn_unpack_qkv",
    "gdn_recurrence": "fused_sigmoid_gating_delta_rule_update",
    "gdn_output_norm": "gdn_gated_rms_norm",
    "router_softmax_top10": "router_top10",
    "shared_silu_and_mul": "silu_and_mul",
    "moe_grouped_alignment": "moe_align_block_size",
    "nvfp4_gate_up": "nvfp4_gate_up",
    "nvfp4_down": "nvfp4_down",
    "moe_reduce_shared_gate": "moe_reduce_shared_gate",
    "ple_gate": "ple_gate",
    "ple_short_conv": "ple_short_conv",
}


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class KernelManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.build_kernels import build

        cls.tempdir = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tempdir.name)
        cls.manifest = build(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_schema_and_artifacts(self):
        self.assertEqual(self.manifest["format"], "sm80-triton-kernels/v1")
        self.assertEqual(
            self.manifest["target"],
            {"backend": "cuda", "architecture": 80, "warp_size": 32},
        )
        self.assertEqual(len(self.manifest["kernels"]), 42)
        names = set()
        build = {
            "name", "entry_symbol", "hidden_arguments", "constexprs", "num_warps",
            "num_stages", "shared_memory_bytes", "grid", "cubin", "ptx", "sha256",
        }
        for kernel in self.manifest["kernels"]:
            extra = {"variants"} if kernel["name"] in {
                "bf16_gemm", "bf16_gemv_splitk", "bf16_gemv_reduce",
                "w8a16_gemm", "nvfp4_gate_up", "nvfp4_down",
                "causal_conv1d_update", "fused_sigmoid_gating_delta_rule_update", "ple_short_conv",
                "gdn_recurrent_prepared",
            } else set()
            self.assertEqual(set(kernel), build | {"arguments"} | extra)
            for argument in kernel["arguments"]:
                self.assertEqual(set(argument), {"name", "type"})
                self.assertIsInstance(argument["type"], str)
            for compiled in [kernel, *kernel.get("variants", [])]:
                self.assert_build(compiled)
            names.add(kernel["name"])
        self.assertEqual(len(names), len(self.manifest["kernels"]))

    def assert_build(self, kernel):
        self.assertIsInstance(kernel["entry_symbol"], str)
        self.assertTrue(kernel["entry_symbol"])
        self.assertEqual(
            [hidden["name"] for hidden in kernel["hidden_arguments"]],
            ["global_scratch", "profile_scratch"],
        )
        self.assertIsInstance(kernel["constexprs"], dict)
        self.assertIsInstance(kernel["num_warps"], int)
        self.assertIsInstance(kernel["num_stages"], int)
        self.assertLessEqual(kernel["shared_memory_bytes"], 48 * 1024)
        self.assertIsInstance(kernel["grid"], str)
        cubin = (self.out / kernel["cubin"]).read_bytes()
        self.assertTrue(cubin)
        self.assertTrue((self.out / kernel["ptx"]).read_text().strip())
        self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])

    def test_mtp_hidden_norm_has_only_ieee_single_operations(self):
        # The kernel must match the host norm bit for bit (docs/mtp.md): no fused multiply-add, no
        # approximate divide, reciprocal or square root, and explicit rounding so ptxas contracts nothing.
        kernel = next(k for k in self.manifest["kernels"] if k["name"] == "mtp_hidden_norm")
        self.assertEqual(kernel["grid"], "(M, 1, 1)")
        self.assertEqual(kernel["constexprs"], {"W": 10240, "LANES": 1024})
        ptx = (self.out / kernel["ptx"]).read_text()
        float_ops = set(re.findall(r"^\s*((?:fma|div|rcp|sqrt|rsqrt|mul|add|sub)(?:\.\w+)*\.f32)", ptx, re.M))
        self.assertEqual(float_ops, {"mul.rn.f32", "add.rn.f32", "sub.rn.f32"})
        self.assertEqual(set(re.findall(r"^\s*(cvt\.\S*f32\S*|cvt\.\S+\.f32)", ptx, re.M)), {"cvt.f32.bf16"})

    def test_w8a16_variants_cover_the_tile_space_once(self):
        kernel = next(k for k in self.manifest["kernels"] if k["name"] == "w8a16_gemm")
        builds = [kernel, *kernel["variants"]]
        tile_builds = [build for build in builds if not build["name"].startswith("gemv_")]
        tiles = {
            (build["constexprs"]["BLOCK_N"], build["constexprs"]["BLOCK_K"], build["num_warps"])
            for build in tile_builds
        }
        self.assertEqual(len(tiles), len(tile_builds))
        self.assertEqual(len(tiles), 18)
        for variant in tile_builds[1:]:
            block_n = variant["constexprs"]["BLOCK_N"]
            self.assertEqual(
                variant["name"],
                f"n{block_n}_k{variant['constexprs']['BLOCK_K']}_w{variant['num_warps']}",
            )
            self.assertEqual(variant["grid"], f"(cdiv(M, 16), cdiv(N, {block_n}), 1)")
            self.assertEqual(variant["cubin"], f"w8a16_gemm.{variant['name']}.cubin")

    def test_dense_gemv_builds_have_wide_grids_and_vector_loads(self):
        kernels = {kernel["name"]: kernel for kernel in self.manifest["kernels"]}
        w8 = next(v for v in kernels["w8a16_gemm"]["variants"] if v["name"] == "gemv_n32_k128_w4")
        w8_silu = next(
            v for v in kernels["w8a16_gemm"]["variants"] if v["name"] == "gemv_silu_n32_k128_w4"
        )
        self.assertEqual(w8_silu["entry_symbol"], "w8a16_gemv_silu_kernel")
        self.assertEqual(w8_silu["grid"], "(cdiv(N, 32), 1, 1)")
        bf16 = kernels["bf16_gemm"]["variants"][0]
        for kernel, build, symbol in (
            (kernels["w8a16_gemm"], w8, "w8a16_gemv_kernel"),
            (kernels["bf16_gemm"], bf16, "bf16_gemv_kernel"),
        ):
            self.assertEqual(build["name"], "gemv_n32_k128_w4")
            self.assertEqual(build["entry_symbol"], symbol)
            self.assertEqual(build["grid"], "(cdiv(N, 32), 1, 1)")
            self.assertEqual(build["cubin"], f"{kernel['name']}.gemv_n32_k128_w4.cubin")
        split = kernels["bf16_gemv_splitk"]
        self.assertEqual(split["grid"], "(cdiv(N, 32), 5, 1)")
        self.assertEqual(split["constexprs"]["SPLIT_K"], 5)
        narrow = split["variants"][0]
        self.assertEqual(narrow["name"], "splitk8_n16_k128_w4")
        self.assertEqual(narrow["grid"], "(cdiv(N, 16), 8, 1)")
        self.assertEqual(narrow["constexprs"]["SPLIT_K"], 8)
        reduce = kernels["bf16_gemv_reduce"]
        self.assertEqual(reduce["grid"], "(cdiv(M * N, 256), 1, 1)")
        self.assertEqual(reduce["constexprs"]["SPLIT_K"], 5)
        self.assertEqual(reduce["variants"][0]["constexprs"]["SPLIT_K"], 8)
        for build in (w8, w8_silu, bf16, split, narrow):
            with self.subTest(build=build["cubin"]):
                ptx = (self.out / build["ptx"]).read_text()
                self.assertIn("ld.global.nc.v4.u32", ptx)
                self.assertNotIn("mma.sync", ptx)

    def test_moe_variants_have_pair_and_grouped_builds(self):
        gate_labels = [
            "n16_k128_w4", "n64_k256_w4", "grouped_m16_n32_k128_w4",
            "gemv_n32_k256_w4", "gemv_n16_k128_w2",
            "lut16_n32_k256_w4", "lut16_n16_k128_w2",
            "splitk5_n32_k128_w4", "splitk5_lut16_n32_k128_w4",
            "splitk5_n32_k128_w4_fin", "splitk5_lut16_n32_k128_w4_fin",
        ]
        down_labels = [
            "n16_k128_w4", "n64_k128_w4", "grouped_m16_n32_k128_w4",
            "gemv_n32_k128_w4", "gemv_n16_k128_w2",
            "lut16_n32_k128_w4", "lut16_n16_k128_w2",
            "splitk5_n32_k128_w4", "splitk5_lut16_n32_k128_w4",
            "splitk5_n32_k128_w4_fin", "splitk5_lut16_n32_k128_w4_fin",
        ]
        for name, width, labels in (
            ("nvfp4_gate_up", 640, gate_labels), ("nvfp4_down", 2560, down_labels),
        ):
            kernel = next(k for k in self.manifest["kernels"] if k["name"] == name)
            self.assertEqual(kernel["arguments"][-1], {"name": "M", "type": "i32"})
            if name == "nvfp4_gate_up":
                self.assertEqual(kernel["constexprs"].get("dual_w13_global_scale"), 1)
            else:
                self.assertNotIn("dual_w13_global_scale", kernel["constexprs"])
            self.assertEqual([variant["name"] for variant in kernel["variants"]], labels)
            for variant in kernel["variants"]:
                label = variant["name"]
                if name == "nvfp4_gate_up":
                    self.assertEqual(
                        variant["constexprs"].get("dual_w13_global_scale"),
                        1,
                        f"{name}/{label} must declare dual_w13_global_scale=1",
                    )
                else:
                    self.assertNotIn("dual_w13_global_scale", variant["constexprs"])
                block_n = variant["constexprs"]["BLOCK_N"]
                if label.endswith("_fin"):
                    self.assertEqual(variant["entry_symbol"], f"{name}_splitk_finalize_kernel")
                    self.assertEqual(variant["constexprs"]["MOE_SPLITS"], 5)
                    self.assertEqual(variant["grid"], "(M * 10, 1, 1)")
                elif label.startswith("splitk"):
                    symbol = "lut16_splitk" if "lut16" in label else "splitk"
                    self.assertEqual(variant["entry_symbol"], f"{name}_{symbol}_kernel")
                    self.assertEqual(variant["constexprs"]["MOE_SPLITS"], 5)
                    self.assertEqual(
                        variant["grid"], f"(M * 10 * {width // block_n * 5}, 1, 1)"
                    )
                elif label.startswith("grouped_"):
                    self.assertEqual(variant["constexprs"]["E"], 512)
                    self.assertEqual(variant["constexprs"]["BLOCK_M"], 16)
                    self.assertEqual(variant["entry_symbol"], f"{name}_grouped_kernel")
                    self.assertEqual(variant["grid"], f"(M * 10 * {width // block_n}, 1, 1)")
                elif label.startswith(("gemv_", "lut16_")):
                    symbol = "lut16" if label.startswith("lut16_") else "gemv"
                    self.assertEqual(variant["entry_symbol"], f"{name}_{symbol}_kernel")
                    self.assertEqual(variant["grid"], f"(M * 10 * {width // block_n}, 1, 1)")
                else:
                    self.assertEqual(variant["entry_symbol"], f"{name}_kernel")
                    self.assertEqual(variant["grid"], f"(M * 10 * {width // block_n}, 1, 1)")
                if "lut16" in label and not label.endswith("_fin"):
                    ptx = (self.out / variant["ptx"]).read_text()
                    self.assertIn("prmt.b32", ptx)
                    self.assertNotIn("mma.sync", ptx)
                self.assertEqual(variant["cubin"], f"{name}.{label}.cubin")

    def test_fused_hc_builds_are_elementwise_and_wide(self):
        kernels = {kernel["name"]: kernel for kernel in self.manifest["kernels"]}
        for name, grid in (
            ("hc_combine_norm", "(M, 4, 1)"),
            ("hc_combine_norm_partial", "(M, 64, 1)"),
            ("hc_combine_norm_finish", "(M, 64, 1)"),
            ("hc_down_epilogue", "(M, 1, 1)"),
            ("hc_gated_mix_chunks", "(M, 16, 1)"),
        ):
            kernel = kernels[name]
            self.assertEqual(kernel["grid"], grid)
            self.assertEqual(kernel["entry_symbol"], f"{name}_kernel")
            self.assertNotIn("mma.sync", (self.out / kernel["ptx"]).read_text())
        for name in ("hc_combine_norm_partial", "hc_combine_norm_finish", "hc_gated_mix_chunks"):
            self.assertEqual(kernels[name]["constexprs"]["NSPLIT_H"], 16)
            self.assertEqual(kernels[name]["constexprs"]["BLOCK_H"], 256)

    def test_fused_gdn_builds_preserve_the_state_grid_and_snapshot_depth(self):
        kernels = {kernel["name"]: kernel for kernel in self.manifest["kernels"]}
        conv = kernels["gdn_conv_prepare"]
        recurrent = kernels["gdn_recurrent_prepared"]
        self.assertEqual(conv["grid"], "(B, cdiv(10240, 128), 1)")
        self.assertEqual(conv["constexprs"]["SNAPSHOT_TOKENS"], 5)
        self.assertEqual(recurrent["grid"], "(1, 4, B * 48)")
        self.assertEqual(recurrent["constexprs"]["stride_final_state_token"], 786432)
        self.assertEqual(
            [(arg["name"], arg["type"]) for arg in recurrent["arguments"][:4]],
            [("decay", "*fp32"), ("beta", "*fp32"), ("q", "*fp32"), ("k", "*fp32")],
        )
        for kernel in (conv, recurrent):
            self.assertNotIn("mma.sync", (self.out / kernel["ptx"]).read_text())

    def test_batch_gdn_preserves_key_reduction_and_halves_value_tile(self):
        recurrent = next(k for k in self.manifest["kernels"] if k["name"] == "gdn_recurrent_prepared")
        batch = recurrent["variants"][0]
        self.assertEqual(batch["name"], "batch")
        self.assertEqual(batch["grid"], "(1, 8, B * 48)")
        self.assertEqual(batch["constexprs"], {**recurrent["constexprs"], "BV": 16})
        self.assertEqual(batch["num_warps"], recurrent["num_warps"])
        self.assertEqual(batch["entry_symbol"], recurrent["entry_symbol"])
        self.assertNotIn("mma.sync", (self.out / batch["ptx"]).read_text())

    def test_stateful_prefill_variants_keep_decode_builds_unchanged(self):
        kernels = {kernel["name"]: kernel for kernel in self.manifest["kernels"]}
        for name in (
            "causal_conv1d_update",
            "fused_sigmoid_gating_delta_rule_update",
            "ple_short_conv",
        ):
            kernel = kernels[name]
            self.assertEqual([variant["name"] for variant in kernel["variants"]], ["prefill"])
            variant = kernel["variants"][0]
            if name == "ple_short_conv":
                self.assertEqual(variant["entry_symbol"], "ple_short_conv_prefill_kernel")
            else:
                self.assertFalse(kernel["constexprs"]["FINAL_STATE_ONLY"])
                self.assertTrue(variant["constexprs"]["FINAL_STATE_ONLY"])
            self.assertEqual(variant["grid"], kernel["grid"])
            self.assertEqual(variant["cubin"], f"{name}.prefill.cubin")

    def test_reference_steps_have_kernels(self):
        names = {kernel["name"] for kernel in self.manifest["kernels"]}
        for step, kernel in REFERENCE_STEPS.items():
            self.assertIn(kernel, names, step)


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class QsaKernelManifestTest(unittest.TestCase):
    def test_parallel_qsa_set_preserves_stock_and_builds_all_three_stages(self):
        from tools.build_kernels import build

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stock = build(root / "stock", "qsa")["kernels"]
            opt_in = build(root / "parallel", "qsa-parallel")["kernels"]
            self.assertEqual(opt_in[:len(stock)], stock)
            self.assertEqual(
                [(kernel["name"], kernel["grid"]) for kernel in opt_in[len(stock):]],
                [("qsa_select_tiles", "(M, N, 1)"), ("qsa_select_join", "(M, N, 1)"),
                 ("qsa_select_pack", "(M, 1, 1)")],
            )
            for kernel in opt_in[len(stock):]:
                with self.subTest(kernel=kernel["name"]):
                    self.assertEqual([arg["bytes"] for arg in kernel["hidden_arguments"]], [0, 0])
                    cubin = (root / "parallel" / kernel["cubin"]).read_bytes()
                    self.assertTrue(cubin.startswith(b"\x7fELF"))
                    self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
                    ptx = (root / "parallel" / kernel["ptx"]).read_text()
                    self.assertIn(".target sm_80", ptx)
                    self.assertIn(f".entry {kernel['entry_symbol']}(", ptx)

    def test_qsa_set_builds_the_executor_abi(self):
        from tools.build_kernels import build

        with tempfile.TemporaryDirectory() as directory:
            manifest = build(Path(directory), "qsa")
            self.assertEqual(
                [kernel["name"] for kernel in manifest["kernels"]],
                [
                    "qsa_qk_norm_rope_cache", "qsa_index_prep", "qsa_index_ring_write", "qsa_index_scores", "qsa_select",
                    "qsa_attention", "qsa_attention_split", "qsa_attention_merge",
                ],
            )
            for kernel in manifest["kernels"]:
                for image in (kernel, *kernel.get("variants", [])):
                    self.assertEqual([hidden["bytes"] for hidden in image["hidden_arguments"]], [0, 0])
                    self.assertLessEqual(image["shared_memory_bytes"], 48 * 1024)
                    cubin = (Path(directory) / image["cubin"]).read_bytes()
                    self.assertEqual(hashlib.sha256(cubin).hexdigest(), image["sha256"])
            committed = json.loads((Path(__file__).resolve().parents[1] / "docs/kernels-qsa.manifest.json").read_text())
            # Cubin bytes vary with the build environment. Every image must
            # still match its own manifest, and every ABI field must agree.
            for schema in (committed, manifest):
                for kernel in schema["kernels"]:
                    for image in (kernel, *kernel.get("variants", [])):
                        del image["sha256"]
            self.assertEqual(committed, manifest)


class MarlinKernelBuildTest(unittest.TestCase):
    def test_marlin_set_has_raw_cuda_abi_and_hashed_cubins(self):
        from tools.marlin_moe import GEMM_CONFIGS, PREPROCESS_CONFIGS, build_marlin

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "source = pathlib.Path(sys.argv[-1])\n"
                "out.write_bytes(b'mock cubin: ' + source.name.encode())\n"
            )
            compiler.chmod(0o755)
            manifest = build_marlin(root / "out", str(compiler))
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(len(manifest["kernels"]), 11)
            align = {k["name"]: k for k in manifest["kernels"] if k["name"].startswith("marlin_moe_align8")}
            self.assertEqual(
                set(align),
                {"marlin_moe_align8", "marlin_moe_align8_warp", "marlin_moe_align8_chunk256"},
            )
            self.assertEqual(align["marlin_moe_align8"]["arguments"], align["marlin_moe_align8_warp"]["arguments"])
            self.assertEqual(align["marlin_moe_align8"]["arguments"], align["marlin_moe_align8_chunk256"]["arguments"])
            self.assertEqual(align["marlin_moe_align8_warp"]["num_warps"], 8)
            self.assertEqual(align["marlin_moe_align8_chunk256"]["num_warps"], 8)
            self.assertEqual(
                len(manifest["kernels"]), len(GEMM_CONFIGS) + len(PREPROCESS_CONFIGS)
            )
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                cubin = (root / "out" / kernel["cubin"]).read_bytes()
                self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
                self.assertTrue(all("torch" not in argument["type"] for argument in kernel["arguments"]))
            marlin = next(kernel for kernel in manifest["kernels"] if kernel["name"].startswith("marlin_nvfp4_m8"))
            self.assertEqual(len(marlin["arguments"]), 22)
            self.assertEqual(
                [argument["type"] for argument in marlin["arguments"][-3:]],
                ["i32", "i32", "i32"],
            )
            self.assertEqual(marlin["constexprs"]["MOE_BLOCK_SIZE"], 8)
            for source in (Path(__file__).resolve().parents[1] / "kernels" / "marlin_moe").glob("*"):
                if source.suffix in {".cu", ".h", ".cuh", ".hpp"}:
                    self.assertNotIn("#include <torch", source.read_text())

    def test_marlin_dense_set_has_raw_cuda_abi_and_hashed_cubins(self):
        from tools.marlin_dense import (
            BATCH_DECODE_GEMM_CONFIGS,
            FAST_DECODE_GEMM_CONFIGS,
            GEMM_CONFIGS,
            N32_DECODE_GEMM_CONFIGS,
            PREPROCESS_CONFIGS,
            SK4_DECODE_GEMM_CONFIGS,
            U4_GEMM_CONFIGS,
            build_marlin_dense,
            kernel_cache_size,
        )

        self.assertEqual(kernel_cache_size(128, 128), 82_944)
        self.assertEqual(kernel_cache_size(64, 128), 41_984)
        self.assertEqual(kernel_cache_size(128, 64), 49_664)
        # Upstream's formula at thread_m_blocks 4 (sh_a and sh_red scale with tb_m).
        self.assertEqual(kernel_cache_size(64, 256, 4), 100_352)
        self.assertEqual(kernel_cache_size(64, 128, 2), 50_176)
        # Wave Q18 3-stage m8 high-occupancy decode tiles.
        self.assertEqual(kernel_cache_size(64, 128, 1, 3), 31_488)
        self.assertEqual(kernel_cache_size(64, 64, 1, 3), 18_816)
        self.assertEqual(kernel_cache_size(64, 256, 1, 3), 56_832)
        self.assertEqual(kernel_cache_size(128, 64, 1, 3), 37_248)
        # Wave D5 3-stage zero-lock N=32 narrow-N decode/absorb tiles.
        self.assertEqual(kernel_cache_size(128, 32, 1, 3), 24_768)
        self.assertEqual(kernel_cache_size(128, 32, 2, 3), 37_056)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "source = pathlib.Path(sys.argv[-1])\n"
                "out.write_bytes(b'mock cubin: ' + source.name.encode())\n"
            )
            compiler.chmod(0o755)
            manifest = build_marlin_dense(root / "out", str(compiler))
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                len(manifest["kernels"]),
                len(GEMM_CONFIGS)
                + len(FAST_DECODE_GEMM_CONFIGS)
                + len(N32_DECODE_GEMM_CONFIGS)
                + len(SK4_DECODE_GEMM_CONFIGS)
                + len(BATCH_DECODE_GEMM_CONFIGS)
                + len(U4_GEMM_CONFIGS)
                + len(PREPROCESS_CONFIGS),
            )
            self.assertEqual(len(GEMM_CONFIGS), 15)
            self.assertEqual(len(FAST_DECODE_GEMM_CONFIGS), 4)
            self.assertEqual(len(N32_DECODE_GEMM_CONFIGS), 3)
            self.assertEqual(len(SK4_DECODE_GEMM_CONFIGS), 1)
            self.assertEqual(len(BATCH_DECODE_GEMM_CONFIGS), 8)
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                cubin = (root / "out" / kernel["cubin"]).read_bytes()
                self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
                self.assertTrue(all("torch" not in argument["type"] for argument in kernel["arguments"]))
            gemms = [k for k in manifest["kernels"] if k["name"].startswith("marlin_dense_u8_")]
            self.assertEqual(len(gemms), 31)
            for gemm in gemms:
                constexprs = gemm["constexprs"]
                self.assertEqual(len(gemm["arguments"]), 18)
                self.assertEqual(constexprs["PER_CHANNEL"], 1)
                self.assertEqual(gemm["num_stages"], constexprs["STAGES"])
                self.assertEqual(
                    gemm["shared_memory_bytes"],
                    kernel_cache_size(
                        constexprs["THREAD_K"],
                        constexprs["THREAD_N"],
                        constexprs["M_BLOCKS"],
                        constexprs["STAGES"],
                    ),
                )
                self.assertEqual(gemm["num_warps"] * 32, constexprs["THREADS"])
                # m_block_size_8 only exists at thread_m_blocks 1 (upstream static_assert).
                self.assertTrue(constexprs["M_BLOCKS"] == 1 or constexprs["M_BLOCK_8"] == 0)
            self.assertEqual({g["constexprs"]["M_BLOCK_8"] for g in gemms}, {0, 1})
            self.assertEqual({g["constexprs"]["M_BLOCKS"] for g in gemms}, {1, 2, 3, 4})
            self.assertEqual({g["constexprs"]["STAGES"] for g in gemms}, {3, 4})
            # Every .cu entry is in the manifest and vice versa.
            source = (Path(__file__).resolve().parents[1] / "kernels/marlin_dense/marlin_dense.cu").read_text()
            entries = set(re.findall(r"MARLIN_DENSE_U8(?:(?:_N32|_N64_SK4)?_S3)?_ENTRY\((\w+),", source))
            entries.update(re.findall(r'void (marlin_dense_u8_\w+)\(', source))
            self.assertEqual(entries, {g["name"] for g in gemms})
            grouped = [k for k in manifest["kernels"] if k["name"].startswith("marlin_dense_u4_g128_")]
            self.assertEqual({g["name"] for g in grouped}, {cfg[0] for cfg in U4_GEMM_CONFIGS})
            for entry in grouped:
                self.assertEqual(entry["constexprs"]["GROUP_BLOCKS"], 8)
                self.assertEqual(entry["constexprs"]["PER_CHANNEL"], 0)
                self.assertEqual(entry["arguments"], gemms[0]["arguments"])
            for source in (Path(__file__).resolve().parents[1] / "kernels" / "marlin_dense").glob("*"):
                if source.suffix in {".cu", ".h", ".cuh", ".hpp"}:
                    self.assertNotIn("#include <torch", source.read_text())

    def test_topk_cuda_set_has_raw_cuda_abi_and_hashed_cubin(self):
        from tools.topk_cuda import build_topk_cuda

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "source = pathlib.Path(sys.argv[-1])\n"
                "out.write_bytes(b'mock cubin: ' + source.name.encode())\n"
            )
            compiler.chmod(0o755)
            manifest = build_topk_cuda(root / "out", str(compiler))
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(len(manifest["kernels"]), 16)
            by_name = {kernel["name"]: kernel for kernel in manifest["kernels"]}
            self.assertEqual(
                set(by_name),
                {
                    "lm_topk_split_cuda",
                    "lm_topk_merge_cuda",
                    "lm_topk20_split_cuda",
                    "lm_topk20_merge_cuda",
                    "lm_topk20_penalized_split_cuda",
                    "lm_topk20_penalized_tree_split_cuda",
                    "lm_topk20_penalized_merge_cuda",
                    "lm_topk20_penalized_batch_split_cuda",
                    "lm_argmax_split_cuda",
                    "lm_argmax_merge_cuda",
                    "mtp_chain_step_link_cuda",
                    "mtp_chain_step_link_v2_cuda",
                    "mtp_chain_step_link_v3_cuda",
                    "mtp_chain_step_link_v4_cuda",
                    "mtp_gather_last_rows_cuda",
                    "mtp_chain_step_link_batch_cuda",
                },
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_tree_split_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(len(by_name["lm_topk20_penalized_tree_split_cuda"]["arguments"]), 9)
            self.assertEqual(
                by_name["lm_topk20_penalized_batch_split_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(len(by_name["lm_topk20_penalized_batch_split_cuda"]["arguments"]), 11)
            self.assertEqual(len(by_name["mtp_gather_last_rows_cuda"]["arguments"]), 7)
            self.assertEqual(len(by_name["mtp_chain_step_link_batch_cuda"]["arguments"]), 29)
            self.assertEqual(
                by_name["lm_topk20_penalized_split_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_merge_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(len(by_name["lm_topk20_penalized_split_cuda"]["arguments"]), 8)
            self.assertEqual(len(by_name["lm_topk20_penalized_merge_cuda"]["arguments"]), 9)
            self.assertEqual(
                by_name["lm_argmax_split_cuda"]["constexprs"],
                {"MAX_SPLITS": 64},
            )
            self.assertEqual(
                by_name["lm_argmax_merge_cuda"]["constexprs"],
                {"MAX_SPLITS": 64},
            )
            self.assertEqual(len(by_name["lm_argmax_split_cuda"]["arguments"]), 4)
            self.assertEqual(len(by_name["lm_argmax_merge_cuda"]["arguments"]), 7)
            self.assertEqual(by_name["mtp_chain_step_link_v4_cuda"]["num_warps"], 4)
            self.assertEqual(by_name["mtp_chain_step_link_v4_cuda"]["shared_memory_bytes"], 0)
            self.assertEqual(
                by_name["mtp_chain_step_link_v4_cuda"]["constexprs"],
                {"TOPK": 64, "HIDDEN_SIZE": 2560, "HC_STREAMS": 4},
            )
            self.assertEqual(len(by_name["mtp_chain_step_link_v4_cuda"]["arguments"]), 27)
            self.assertEqual(
                by_name["lm_topk20_split_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(
                by_name["lm_topk20_merge_cuda"]["constexprs"],
                {"TOPK": 20, "MAX_SPLITS": 64},
            )
            self.assertEqual(by_name["mtp_chain_step_link_cuda"]["num_warps"], 4)
            self.assertEqual(
                by_name["mtp_chain_step_link_cuda"]["constexprs"],
                {"TOPK": 64, "HIDDEN_SIZE": 2560, "HC_STREAMS": 4},
            )
            self.assertEqual(len(by_name["mtp_chain_step_link_cuda"]["arguments"]), 22)
            for v_name in ("mtp_chain_step_link_v2_cuda", "mtp_chain_step_link_v3_cuda"):
                self.assertEqual(by_name[v_name]["num_warps"], 4)
                self.assertEqual(by_name[v_name]["shared_memory_bytes"], 0)
                self.assertEqual(
                    by_name[v_name]["constexprs"],
                    {"TOPK": 64, "HIDDEN_SIZE": 2560, "HC_STREAMS": 4},
                )
                self.assertEqual(len(by_name[v_name]["arguments"]), 24)
                self.assertEqual(
                    by_name[v_name]["arguments"][-2:],
                    [
                        {"name": "absorb_last_row_ptr", "type": "*i32"},
                        {"name": "streams_a_ptr", "type": "*bf16"},
                    ],
                )
            from tools.test_topk_cuda import CHAIN_LINK_V2_CASES

            greedy_rows = {
                c["absorb_last_row"]
                for c in CHAIN_LINK_V2_CASES
                if c["step_idx"] == 0 and c["src_row"] == -1 and c["is_greedy"] == 1 and c["advance"] == 1
            }
            sampled_rows = {
                c["absorb_last_row"]
                for c in CHAIN_LINK_V2_CASES
                if c["step_idx"] == 0 and c["src_row"] == -1 and c["is_greedy"] == 0 and c["advance"] == 1
            }
            self.assertEqual(greedy_rows, set(range(7)))
            self.assertEqual(sampled_rows, set(range(7)))
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                cubin = (root / "out" / kernel["cubin"]).read_bytes()
                self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
            source = (Path(__file__).resolve().parents[1] / "kernels/topk_cuda/lm_topk_splitv.cu").read_text()
            self.assertNotIn("#include <torch", source)
            for kernel in manifest["kernels"]:
                self.assertIn(kernel["name"], source)

            # Verify Python reference_draft_pick matches sample::draft tie/top-k/top-p/NaN rules.
            from tools.test_topk_cuda import reference_draft_pick

            tok, _, _ = reference_draft_pick([2.0, 1.0], [10, 20], 99, 0.0, 64, 1.0, 0.5)
            self.assertEqual(tok, 99)
            tok_nan, _, _ = reference_draft_pick([float("nan"), 1.0], [10, 20], 77, 1.0, 64, 1.0, 0.5)
            self.assertEqual(tok_nan, 77)
            # Equal logits sort by ascending global ID: id 5 precedes id 42.
            tok_tie, vals_tie, ids_tie = reference_draft_pick(
                [3.0, 3.0, 1.0], [42, 5, 9], 42, 1.0, 1, 1.0, 0.0
            )
            self.assertEqual(tok_tie, 5)
            self.assertEqual(ids_tie, [5, 42, 9])
            self.assertEqual(vals_tie, [3.0, 3.0, 1.0])

    def test_gdn_cuda_set_has_raw_cuda_abi_and_hashed_cubin(self):
        from tools.gdn_cuda import (
            BATCH_COMMIT_RESTORE_ARGUMENTS,
            CONV_PREPARE_BA_ARGUMENTS,
            GATED_RMS_NORM_ARGUMENTS,
            GDN_BATCH_COMMIT_WARPS,
            GDN_CONV_PREPARE_WARPS,
            GDN_DECODE_LANES_PER_ROW,
            GDN_DECODE_R_V,
            GDN_DECODE_WARPS_PER_BLOCK,
            GDN_GATED_NORM_WARPS,
            GDN_PREFILL_LANES_PER_ROW,
            GDN_PREFILL_R_V,
            GDN_PREFILL_WARPS_PER_BLOCK,
            PREFILL_PREPARE_ARGUMENTS,
            RECURRENT_ARGUMENTS,
            RECURRENT_FUSED_NORM_ARGUMENTS,
            build_gdn_cuda,
            v_tiles_for,
        )
        from tools.test_gdn_cuda import check_manifest_abi

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "source = pathlib.Path(sys.argv[-1])\n"
                "out.write_bytes(b'mock cubin: ' + source.name.encode())\n"
            )
            compiler.chmod(0o755)
            manifest = build_gdn_cuda(root / "out", str(compiler))
            check_manifest_abi(manifest)
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            by_name = {kernel["name"]: kernel for kernel in manifest["kernels"]}
            self.assertEqual(
                set(by_name),
                {
                    "gdn_prefill_prepare",
                    "gdn_prefill_warp",
                    "gdn_recurrent_warp",
                    "gdn_recurrent_warp_k8",
                    "gdn_conv_prepare_ba_cuda",
                    "gdn_conv_prepare_ba_k8_cuda",
                    "gdn_conv_prepare_ba_window_cuda",
                    "gdn_conv_prepare_ba_k8_window_cuda",
                    "gdn_gated_rms_norm_cuda",
                    "gdn_gated_rms_norm_v2_cuda",
                    "gdn_batch_commit_restore_cuda",
                    "gdn_recurrent_warp_k8_fused_norm",
                    "gdn_recurrent_warp_tree_k8",
                    "gdn_conv_prepare_ba_tree_k8_cuda",
                    "ple_short_conv_tree_k8_cuda",
                    "gdn_recurrent_delta_replay_k8",
                    "gdn_recurrent_delta_replay_k8_v2",
                    "gdn_recurrent_delta_replay_k8_fused_norm",
                    "gdn_recurrent_delta_replay_k8_batch_fused_norm",
                    "gdn_recurrent_delta_replay_tree_k8",
                    "gdn_flush_delta_replay_cuda",
                },
            )
            for kernel in by_name.values():
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                cubin = (root / "out" / kernel["cubin"]).read_bytes()
                self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
                self.assertTrue(all("torch" not in arg["type"] for arg in kernel["arguments"]))
            self.assertEqual(
                len(by_name["gdn_prefill_prepare"]["arguments"]),
                len(PREFILL_PREPARE_ARGUMENTS),
            )
            self.assertEqual(by_name["gdn_prefill_prepare"]["num_warps"], 1)
            self.assertEqual(
                len(by_name["gdn_conv_prepare_ba_cuda"]["arguments"]),
                len(CONV_PREPARE_BA_ARGUMENTS),
            )
            self.assertEqual(by_name["gdn_conv_prepare_ba_cuda"]["num_warps"], GDN_CONV_PREPARE_WARPS)
            self.assertEqual(GDN_CONV_PREPARE_WARPS, 4)
            self.assertEqual(GDN_GATED_NORM_WARPS, 1)
            self.assertEqual(
                by_name["gdn_conv_prepare_ba_cuda"]["constexprs"],
                {
                    "H": 16,
                    "HV": 48,
                    "K": 128,
                    "V": 128,
                    "CONV_DIM": 10240,
                    "SEQLEN": 5,
                    "STATE_LEN": 7,
                    "SNAPSHOT_TOKENS": 5,
                    "STRIDE_CONV_STATE_SEQ": 71680,
                    "STRIDE_STATE_INDICES": 5,
                    "BA_STRIDE": 96,
                },
            )
            self.assertEqual(
                len(by_name["gdn_conv_prepare_ba_k8_cuda"]["arguments"]),
                len(CONV_PREPARE_BA_ARGUMENTS),
            )
            self.assertEqual(
                by_name["gdn_conv_prepare_ba_k8_cuda"]["num_warps"], GDN_CONV_PREPARE_WARPS
            )
            self.assertEqual(
                by_name["gdn_conv_prepare_ba_k8_cuda"]["constexprs"],
                {
                    "H": 16,
                    "HV": 48,
                    "K": 128,
                    "V": 128,
                    "CONV_DIM": 10240,
                    "SEQLEN": 8,
                    "STATE_LEN": 7,
                    "SNAPSHOT_TOKENS": 8,
                    "STRIDE_CONV_STATE_SEQ": 71680,
                    "STRIDE_STATE_INDICES": 8,
                    "BA_STRIDE": 96,
                },
            )
            self.assertEqual(
                len(by_name["gdn_gated_rms_norm_cuda"]["arguments"]),
                len(GATED_RMS_NORM_ARGUMENTS),
            )
            self.assertEqual(
                by_name["gdn_gated_rms_norm_cuda"]["num_warps"], GDN_GATED_NORM_WARPS
            )
            self.assertEqual(
                by_name["gdn_gated_rms_norm_cuda"]["constexprs"],
                {"HV": 48, "V": 128, "VALUE_DIM": 6144},
            )
            self.assertEqual(
                len(by_name["gdn_batch_commit_restore_cuda"]["arguments"]),
                len(BATCH_COMMIT_RESTORE_ARGUMENTS),
            )
            self.assertEqual(
                by_name["gdn_batch_commit_restore_cuda"]["num_warps"],
                GDN_BATCH_COMMIT_WARPS,
            )
            self.assertEqual(
                by_name["gdn_batch_commit_restore_cuda"]["constexprs"],
                {"CONV_DIM": 10240, "STATE_LEN": 7, "INDEX_DIM": 128, "RING": 8},
            )
            fused_norm = by_name["gdn_recurrent_warp_k8_fused_norm"]
            self.assertEqual(len(fused_norm["arguments"]), len(RECURRENT_FUSED_NORM_ARGUMENTS))
            self.assertEqual(fused_norm["num_warps"], GDN_DECODE_WARPS_PER_BLOCK)
            self.assertEqual(fused_norm["constexprs"]["VALUE_DIM"], 6144)
            self.assertEqual(
                fused_norm["constexprs"]["V_TILES"],
                v_tiles_for(
                    GDN_DECODE_LANES_PER_ROW,
                    GDN_DECODE_R_V,
                    GDN_DECODE_WARPS_PER_BLOCK,
                ),
            )
            for name, lanes, r_v, warps, stride_indices in (
                (
                    "gdn_prefill_warp",
                    GDN_PREFILL_LANES_PER_ROW,
                    GDN_PREFILL_R_V,
                    GDN_PREFILL_WARPS_PER_BLOCK,
                    None,
                ),
                (
                    "gdn_recurrent_warp",
                    GDN_DECODE_LANES_PER_ROW,
                    GDN_DECODE_R_V,
                    GDN_DECODE_WARPS_PER_BLOCK,
                    None,
                ),
                (
                    "gdn_recurrent_warp_k8",
                    GDN_DECODE_LANES_PER_ROW,
                    GDN_DECODE_R_V,
                    GDN_DECODE_WARPS_PER_BLOCK,
                    8,
                ),
            ):
                entry = by_name[name]
                self.assertEqual(len(entry["arguments"]), len(RECURRENT_ARGUMENTS))
                self.assertEqual(entry["num_warps"], warps)
                self.assertEqual(entry["constexprs"]["LANES_PER_ROW"], lanes)
                self.assertEqual(entry["constexprs"]["R_V"], r_v)
                self.assertEqual(entry["constexprs"]["WARPS_PER_BLOCK"], warps)
                self.assertEqual(
                    entry["constexprs"]["V_TILES"],
                    v_tiles_for(lanes, r_v, warps),
                )
                if stride_indices is not None:
                    self.assertEqual(entry["constexprs"]["STRIDE_STATE_INDICES"], stride_indices)
                    self.assertEqual(entry["constexprs"]["SEQLEN"], stride_indices)
                    self.assertEqual(entry["constexprs"]["SNAPSHOT_TOKENS"], stride_indices)
            for source in (Path(__file__).resolve().parents[1] / "kernels" / "gdn_cuda").glob("*"):
                if source.suffix in {".cu", ".h", ".cuh", ".hpp"}:
                    text = source.read_text()
                    self.assertNotIn("#include <torch", text)
                    if source.name == "gdn_warp.cu":
                        for name in by_name:
                            self.assertIn(name, text)

    def test_layer0_k8_specs_preserve_legacy_k5_and_define_k8_constexprs(self):
        # Verify the Wave Q27 k8 kernel specs in build_kernels.py and kernels/layer0/gdn.py
        # even on hosts without Triton installed.
        root = Path(__file__).resolve().parents[1]
        build_src = (root / "tools" / "build_kernels.py").read_text(encoding="utf-8")
        gdn_src = (root / "kernels" / "layer0" / "gdn.py").read_text(encoding="utf-8")
        self.assertIn("def qsa_ring_snapshot_kernel(", gdn_src)
        for name in (
            "gdn_conv_history_k8",
            "gdn_restore_conv_k8",
            "ple_short_conv_k8",
            "ple_final_history_k8",
            "qsa_ring_snapshot_k8",
        ):
            self.assertIn(f'"{name}"', build_src)
        # Legacy k5 entries stay untouched.
        for name in (
            "gdn_conv_history",
            "gdn_restore_conv",
            "ple_short_conv",
            "ple_final_history",
        ):
            self.assertIn(f'"{name}"', build_src)

    def test_nvfp4_gate_up_and_variants_emit_dual_w13_global_scale_marker(self):
        # Exercises kernel_specs(), moe_variants(), and kernel_abi() directly even on hosts
        # without Triton installed.
        import sys
        import types
        from contextlib import ExitStack
        from unittest import mock
        from tools import build_kernels as bk

        with ExitStack() as stack:
            if not HAS_TRITON:
                fake_tl = types.ModuleType("triton.language")
                fake_tl.__getattr__ = lambda _name: object
                fake_triton = types.ModuleType("triton")
                fake_triton.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
                fake_triton.cdiv = lambda a, b: (a + b - 1) // b
                fake_triton.language = fake_tl
                prior_layer0 = {
                    k: v for k, v in sys.modules.items() if k == "kernels.layer0" or k.startswith("kernels.layer0.")
                }
                stack.enter_context(mock.patch.dict(sys.modules, {"triton": fake_triton, "triton.language": fake_tl}))

                def restore_layer0():
                    for key in [
                        k for k in sys.modules if k == "kernels.layer0" or k.startswith("kernels.layer0.")
                    ]:
                        if key not in prior_layer0:
                            sys.modules.pop(key, None)

                stack.callback(restore_layer0)

            from kernels.layer0 import moe

            specs = {spec.name: spec for spec in bk.kernel_specs()}
            gate_up = specs["nvfp4_gate_up"]
            down = specs["nvfp4_down"]
            hidden = [
                {"name": "global_scratch", "type": "*i8", "bytes": 0},
                {"name": "profile_scratch", "type": "*i8", "bytes": 0},
            ]

            # Must be manifest-only so Triton ASTSource compilation does not see an undeclared param.
            self.assertNotIn("dual_w13_global_scale", gate_up.constants)
            self.assertEqual(gate_up.manifest_constexprs, {"dual_w13_global_scale": 1})
            gate_up_abi = bk.kernel_abi(gate_up, gate_up.name, "nvfp4_gate_up_kernel", 0, hidden)
            self.assertEqual(gate_up_abi["constexprs"]["dual_w13_global_scale"], 1)
            self.assertEqual(gate_up_abi["constexprs"]["GSTRIDE"], 2)

            gate_variants = bk.moe_variants(gate_up, moe.nvfp4_gate_up_grouped_kernel, 640)
            self.assertEqual(len(gate_variants), 11)
            for label, variant in gate_variants:
                self.assertNotIn("dual_w13_global_scale", variant.constants, label)
                variant_abi = bk.kernel_abi(variant, f"nvfp4_gate_up.{label}", variant.function.__name__, 0, hidden)
                self.assertEqual(
                    variant_abi["constexprs"].get("dual_w13_global_scale"),
                    1,
                    f"nvfp4_gate_up variant {label} missing dual_w13_global_scale=1",
                )

            # nvfp4_down and its variants must NOT carry dual_w13_global_scale.
            down_abi = bk.kernel_abi(down, down.name, "nvfp4_down_kernel", 0, hidden)
            self.assertNotIn("dual_w13_global_scale", down_abi["constexprs"])
            for label, variant in bk.moe_variants(down, moe.nvfp4_down_grouped_kernel, 2560):
                variant_abi = bk.kernel_abi(variant, f"nvfp4_down.{label}", variant.function.__name__, 0, hidden)
                self.assertNotIn("dual_w13_global_scale", variant_abi["constexprs"], label)


class QsaDecodeFastPackValidationTest(unittest.TestCase):
    def _write_fake_base(self, base: Path, *, fmt="sm80-triton-kernels/v1", target=None, names=None, cubin_override=None):
        base.mkdir(parents=True, exist_ok=True)
        if target is None:
            target = {"backend": "cuda", "architecture": 80, "warp_size": 32}
        if names is None:
            names = [
                "qsa_qk_norm_rope_cache",
                "qsa_index_prep",
                "qsa_index_scores",
                "qsa_select",
                "qsa_attention",
                "qsa_attention_split",
                "qsa_attention_merge",
            ]
        kernels = []
        for name in names:
            cubin_name = cubin_override if cubin_override is not None else f"{name}.cubin"
            data = b"\x7fELF" + name.encode()
            if "/" not in cubin_name and ".." not in cubin_name:
                (base / cubin_name).write_bytes(data)
            kernels.append({
                "name": name,
                "entry_symbol": f"{name}_kernel",
                "cubin": cubin_name,
                "sha256": hashlib.sha256(data).hexdigest(),
            })
        manifest = {"format": fmt, "target": target, "kernels": kernels}
        (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_extend_qsa_decode_fast_validates_schema_stock_paths_and_collisions(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest import mock
        from tools import build_kernels as bk

        fake_triton = SimpleNamespace(
            knobs=SimpleNamespace(
                cache=SimpleNamespace(scope=nullcontext, dir="", manager_class=None),
                compilation=SimpleNamespace(scope=nullcontext, override=False),
                language=SimpleNamespace(scope=nullcontext, default_fp_fusion=True),
            )
        )
        fake_spec = lambda name: SimpleNamespace(name=name)

        def fake_compile(spec, stage, name):
            data = b"\x7fELF" + name.encode()
            (stage / f"{name}.cubin").write_bytes(data)
            return {
                "name": name,
                "entry_symbol": f"{name}_kernel",
                "cubin": f"{name}.cubin",
                "sha256": hashlib.sha256(data).hexdigest(),
            }

        with (
            mock.patch.object(bk, "triton_compiler", return_value=(fake_triton, None, None)),
            mock.patch.object(bk, "qsa_kernel_specs", return_value=[fake_spec(n) for n in [
                "qsa_qk_norm_rope_cache", "qsa_index_prep", "qsa_index_scores",
                "qsa_select", "qsa_attention", "qsa_attention_split", "qsa_attention_merge",
            ]]),
            mock.patch.object(bk, "qsa_decode_fast_kernel_specs", return_value=[
                fake_spec("qsa_decode_scores5_direct"),
                fake_spec("qsa_index_scores_direct"),
                fake_spec("qsa_attention_split_direct"),
            ]),
            mock.patch.object(bk, "qsa_full80_kernel_specs", return_value=[
                fake_spec("qsa_index_scores_full80"),
                fake_spec("qsa_attention_direct_pages"),
            ]),
            mock.patch.object(bk, "compile_kernel", side_effect=fake_compile),
            mock.patch.object(bk, "check_qsa_cubin", return_value=None),
            tempfile.TemporaryDirectory() as tmp,
        ):
            root = Path(tmp)
            # Valid stock QSA pack auto-compiles qsa_attention_direct_pages + 3 decode-fast kernels.
            base = root / "base"
            self._write_fake_base(base)
            out = root / "out_ok"
            manifest = bk.extend_qsa_decode_fast(out, base)
            names = {k["name"] for k in manifest["kernels"]}
            self.assertIn("qsa_attention_direct_pages", names)
            self.assertIn("qsa_decode_scores5_direct", names)

            # Wrong format rejected.
            bad_fmt = root / "bad_fmt"
            self._write_fake_base(bad_fmt, fmt="sm80-kernels/v1")
            with self.assertRaises(ValueError):
                bk.extend_qsa_decode_fast(root / "out_fmt", bad_fmt)

            # Wrong target schema rejected.
            bad_tgt = root / "bad_tgt"
            self._write_fake_base(bad_tgt, target={"backend": "cuda", "arch": 80})
            with self.assertRaises(ValueError):
                bk.extend_qsa_decode_fast(root / "out_tgt", bad_tgt)

            # Non-QSA (e.g. layer0) pack rejected.
            not_qsa = root / "not_qsa"
            self._write_fake_base(not_qsa, names=["hc_combine"])
            with self.assertRaises(ValueError):
                bk.extend_qsa_decode_fast(root / "out_not_qsa", not_qsa)

            # Path traversal rejected.
            bad_path = root / "bad_path"
            self._write_fake_base(bad_path, cubin_override="../evil.cubin")
            with self.assertRaises(ValueError):
                bk.extend_qsa_decode_fast(root / "out_path", bad_path)

            # Filename collision with reserved output rejected.
            bad_col = root / "bad_col"
            self._write_fake_base(bad_col, cubin_override="qsa_decode_scores5_direct.cubin")
            with self.assertRaises(ValueError):
                bk.extend_qsa_decode_fast(root / "out_col", bad_col)

    def test_inkling2_cuda_sets_registered_and_dispatched(self) -> None:
        from unittest import mock
        from tools import build_kernels as bk

        for set_name, mod_name, fn_name in (
            ("small_gemm_cuda", "tools.small_gemm_cuda", "build_small_gemm_cuda"),
            ("inkling_moe_cuda", "tools.inkling_moe_cuda", "build_inkling_moe_cuda"),
            ("inkling_attn_cuda", "tools.inkling_attn_cuda", "build_inkling_attn_cuda"),
            ("inkling_ops_cuda", "tools.inkling_ops_cuda", "build_inkling_ops_cuda"),
        ):
            self.assertIn(set_name, bk.KERNEL_SETS)
            sentinel = {"kernels": [set_name]}
            with mock.patch(f"{mod_name}.{fn_name}", return_value=sentinel) as mocked:
                out = Path("/tmp/dummy-inkling-out")
                res = bk.build(out, set_name)
                self.assertEqual(res, sentinel)
                mocked.assert_called_once_with(out)


if __name__ == "__main__":
    unittest.main()
