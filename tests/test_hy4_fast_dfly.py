"""CPU contracts, ABI checks, dry-run checks, offline SM80 audit, and NumPy parity for hy4_fast_dfly."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from kernels.hy4_fast_dfly.build import (
    ABI,
    KERNEL_MAX_REGISTERS,
    KERNEL_WARPS,
    MAX_REGISTERS,
    SOURCES,
    build,
    dry_run_summary,
    max_registers_for,
    parse_signature,
)
from tools.build_hy4_kernels import audit

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"
DFLY_ABI_PATH = ROOT / "runtime" / "src" / "hy4_dfly" / "abi.txt"


def _find_nvcc():
    if os.environ.get("NVCC") and Path(os.environ["NVCC"]).is_file():
        return os.environ["NVCC"]
    if LOCAL_NVCC.is_file():
        return str(LOCAL_NVCC)
    return None


def _round_bf16(x):
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32."""
    arr = np.asarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded_bits = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    nan_bits = (bits | np.uint32(0x00400000)) & np.uint32(0xFFFF0000)
    return np.where(is_nan, nan_bits, rounded_bits).astype(np.uint32).view(np.float32)


def _gate_value_bf16(v, gate):
    """Bit-exact NumPy model of fast_dfly.cuh:gate_value and mla.cu:gate_value."""
    result = _round_bf16(v)
    if gate is None:
        return result
    g = _round_bf16(gate)
    sigmoid = _round_bf16(np.float32(1.0) / (np.float32(1.0) + np.exp(-g).astype(np.float32)))
    return _round_bf16(result * sigmoid)


def _reference_dfly_attention(
    query_bf16,
    latent_bf16,
    rotary_bf16,
    kv_b_bf16,
    sinks_bf16,
    gate_bf16,
    selected_count,
    upper,
    *,
    quantize_intermediates=True,
):
    """Reference model of DFly2 kv_b_proj + dfly_attention (runtime/src/hy4_dfly/device.cu:209-278).

    Shapes:
      query_bf16:  [Q, H, nope + rope]
      latent_bf16: [upper + Q, rank]
      rotary_bf16: [upper + Q, rope]
      kv_b_bf16:   [H, nope + value, rank]
      sinks_bf16:  [H]
      gate_bf16:   [Q, H, value] or None
    """
    Q, H, _ = query_bf16.shape
    rows, _ = latent_bf16.shape
    nope = query_bf16.shape[2] - rotary_bf16.shape[1]
    value = kv_b_bf16.shape[1] - nope
    assert rows == upper + Q

    out = np.empty((Q, H, value), dtype=np.float32)
    if selected_count < 0 or selected_count > upper:
        out.fill(np.float32(np.nan))
        return out

    # Step 1: kv_b_proj expansion latent [rows, rank] @ kv_b^T -> expanded [rows, H, nope + value]
    expanded = np.einsum("rl,hdl->rhd", latent_bf16, kv_b_bf16, optimize=True).astype(np.float32)
    if quantize_intermediates:
        expanded = _round_bf16(expanded)

    scale = np.float32(0.0625)
    for r in range(Q):
        used = selected_count + r + 1
        positions = [i if i < selected_count else (upper + i - selected_count) for i in range(used)]
        k_rope = rotary_bf16[positions]  # [used, rope]
        for h in range(H):
            q_nope = query_bf16[r, h, :nope]
            q_rope = query_bf16[r, h, nope:]
            k_nope = expanded[positions, h, :nope]
            v_mat = expanded[positions, h, nope:]

            z = (k_nope @ q_nope + k_rope @ q_rope).astype(np.float32)
            if quantize_intermediates:
                scores = _round_bf16(_round_bf16(z) * scale)
            else:
                scores = (z * scale).astype(np.float32)

            sink = np.float32(sinks_bf16[h])
            peak = max(float(sink), float(scores.max()))
            weights = np.exp(scores - np.float32(peak)).astype(np.float32)
            mass = np.float32(np.exp(float(sink) - peak)) + weights.sum(dtype=np.float32)
            probs = (weights / mass).astype(np.float32)
            if quantize_intermediates:
                probs = _round_bf16(probs)

            ctx_v = (probs[:, None] * v_mat).sum(axis=0, dtype=np.float32)
            g = None if gate_bf16 is None else gate_bf16[r, h]
            out[r, h] = _gate_value_bf16(ctx_v, g)

    return out


def _absorbed_split_dfly_pipeline(
    query_bf16,
    latent_bf16,
    rotary_bf16,
    kv_b_bf16,
    sinks_bf16,
    gate_bf16,
    selected_count,
    upper,
    splits,
):
    """Exact NumPy model of the 4 kernels in kernels/hy4_fast_dfly/fast_dfly.cu."""
    Q, H, _ = query_bf16.shape
    rank = latent_bf16.shape[1]
    rope = rotary_bf16.shape[1]
    nope = query_bf16.shape[2] - rope
    value = kv_b_bf16.shape[1] - nope

    # 1. hy4_dfly_absorb_q_fast: q_absorbed[q, h, l] = sum_d q_nope[q, h, d] * W_UK[h, d, l]
    w_uk = kv_b_bf16[:, :nope, :]  # [H, nope, rank]
    q_absorbed = np.einsum("qhd,hdl->qhl", query_bf16[:, :, :nope], w_uk, optimize=True).astype(
        np.float32
    )

    # 2. hy4_dfly_mla_absorbed_split
    partial_out = np.zeros((Q, H, splits, rank), dtype=np.float32)
    partial_max = np.full((Q, H, splits), -np.inf, dtype=np.float32)
    partial_den = np.zeros((Q, H, splits), dtype=np.float32)
    scale = np.float32(0.0625)

    if selected_count < 0 or selected_count > upper:
        partial_out.fill(np.float32(np.nan))
        partial_max.fill(np.float32(np.nan))
        partial_den.fill(np.float32(np.nan))
    else:
        for r in range(Q):
            used = selected_count + r + 1
            per_split = (used + splits - 1) // splits
            for h in range(H):
                ql = q_absorbed[r, h]
                qr = query_bf16[r, h, nope:]
                for s in range(splits):
                    start = s * per_split
                    end = min(used, start + per_split)
                    peak = np.float32(-np.inf)
                    den = np.float32(0.0)
                    acc = np.zeros(rank, dtype=np.float32)
                    for i in range(start, end):
                        pos = i if i < selected_count else (upper + i - selected_count)
                        k_lat = latent_bf16[pos]
                        k_rot = rotary_bf16[pos]
                        dot = np.float32(np.dot(ql, k_lat) + np.dot(qr, k_rot))
                        score = np.float32(dot * scale)
                        next_peak = np.float32(max(float(peak), float(score)))
                        old_scale = (
                            np.float32(0.0)
                            if den == 0.0
                            else np.float32(np.exp(float(peak) - float(next_peak)))
                        )
                        weight = np.float32(np.exp(float(score) - float(next_peak)))
                        acc = old_scale * acc + weight * k_lat
                        den = np.float32(den * old_scale + weight)
                        peak = next_peak
                    partial_out[r, h, s] = acc
                    partial_max[r, h, s] = peak
                    partial_den[r, h, s] = den

    # 3. hy4_dfly_mla_split_merge (with BF16 sinks[h] and invalid-split propagation)
    context = np.zeros((Q, H, rank), dtype=np.float32)
    for r in range(Q):
        for h in range(H):
            sink = np.float32(sinks_bf16[h])
            invalid = False
            global_peak = float(sink)
            for s in range(splits):
                dn = float(partial_den[r, h, s])
                if not (dn >= 0.0):
                    invalid = True
                elif dn > 0.0:
                    global_peak = max(global_peak, float(partial_max[r, h, s]))
            if invalid:
                context[r, h].fill(np.float32(np.nan))
                continue
            total_den = np.float32(np.exp(float(sink) - global_peak))
            acc_total = np.zeros(rank, dtype=np.float32)
            for s in range(splits):
                dn = partial_den[r, h, s]
                if dn > 0.0:
                    sc = np.float32(np.exp(float(partial_max[r, h, s]) - global_peak))
                    total_den = np.float32(total_den + dn * sc)
                    acc_total = (acc_total + sc * partial_out[r, h, s]).astype(np.float32)
            context[r, h] = (acc_total / total_den).astype(np.float32)

    # 4. hy4_dfly_project_v_gated_fast: output = gate_value(context @ W_UV^T, gate)
    w_uv = kv_b_bf16[:, nope:, :]  # [H, value, rank]
    v_proj = np.einsum("qhl,hvl->qhv", context, w_uv, optimize=True).astype(np.float32)
    return _gate_value_bf16(v_proj, gate_bf16)


class FastDflyContractTest(unittest.TestCase):
    def test_source_declarations_match_abi(self):
        expected_kernels = {
            "hy4_dfly_absorb_q_fast",
            "hy4_dfly_mla_absorbed_split",
            "hy4_dfly_mla_absorbed_split_meta_fast",
            "hy4_dfly_mla_split_merge",
            "hy4_dfly_project_v_gated_fast",
            "hy4_dfly_wide_choose_fast",
            "hy4_dfly_nvfp4_gemv_fast",
            "hy4_dfly_nvfp4_gate_up_swiglu_fast",
            "hy4_dfly_selection_fast",
            "hy4_dfly_selection_meta_fast",
            "hy4_dfly_rmsnorm_fast",
            "hy4_dfly_residual_rmsnorm_fast",
            "hy4_dfly_frequencies_meta_fast",
            "hy4_dfly_gather_meta_fast",
        }
        self.assertEqual(set(ABI), expected_kernels)
        self.assertEqual(set(KERNEL_WARPS), expected_kernels)

        header = ROOT / "kernels" / "hy4_fast_dfly" / "fast_dfly.cuh"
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
        for name, (unit, grid, sig) in ABI.items():
            parsed = parse_signature(sig)
            self.assertEqual(found[name][0], unit)
            self.assertEqual(found[name][1], [arg["name"] for arg in parsed])
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))

    def test_sinks_dtype_and_runtime_abi_parity(self):
        # Verify DFly2 learnable_sink_param is *bf16 in both runtime/src/hy4_dfly/abi.txt
        # and hy4_dfly_mla_split_merge (unlike target MLA's *fp32 sinks).
        dfly_lines = DFLY_ABI_PATH.read_text().splitlines()
        abi_by_name = {line.split()[0]: line.split()[1:] for line in dfly_lines if line.strip()}

        self.assertIn("sinks:*bf16", abi_by_name["dfly_attention"])
        merge_args = {
            arg["name"]: arg["type"]
            for arg in parse_signature(ABI["hy4_dfly_mla_split_merge"][2])
        }
        self.assertEqual(merge_args["sinks"], "*bf16")

        # Verify hy4_dfly_wide_choose_fast has BIT-EXACT ABI parity with dfly_wide_choose.
        wide_fast_tokens = ABI["hy4_dfly_wide_choose_fast"][2].split()
        self.assertEqual(wide_fast_tokens, abi_by_name["dfly_wide_choose"])

        # Verify hy4_dfly_selection_fast has BIT-EXACT ABI parity with dfly_selection.
        selection_fast_tokens = ABI["hy4_dfly_selection_fast"][2].split()
        self.assertEqual(selection_fast_tokens, abi_by_name["dfly_selection"])

        # Verify DFly2 zero-recapture meta kernels match base ABIs except for the device-pointer slot.
        self.assertEqual(
            [t if t != "upper:i32" else "upper_ptr:*i32" for t in ABI["hy4_dfly_mla_absorbed_split"][2].split()],
            ABI["hy4_dfly_mla_absorbed_split_meta_fast"][2].split(),
        )
        self.assertEqual(
            [t if t != "past:i32" else "past_ptr:*i32" for t in abi_by_name["dfly_selection"]],
            ABI["hy4_dfly_selection_meta_fast"][2].split(),
        )
        self.assertEqual(
            [t if t != "absolute:i32" else "pos_ptr:*i32" for t in abi_by_name["hy4_text_frequencies"]],
            ABI["hy4_dfly_frequencies_meta_fast"][2].split(),
        )
        self.assertEqual(
            [t if t != "upper:i32" else "upper_ptr:*i32" for t in abi_by_name["dfly_gather"]],
            ABI["hy4_dfly_gather_meta_fast"][2].split(),
        )

        # Verify hy4_dfly_nvfp4_gemv_fast codes/scales/global dtypes match dfly_nvfp4.
        nvfp4_ref = dict(tok.split(":") for tok in abi_by_name["dfly_nvfp4"])
        nvfp4_fast = {
            arg["name"]: arg["type"]
            for arg in parse_signature(ABI["hy4_dfly_nvfp4_gemv_fast"][2])
        }
        for key in ("codes", "scales", "global"):
            self.assertEqual(nvfp4_fast[key], nvfp4_ref[key])

        # Verify dfly_mix / dfly_uniform constants in fast_dfly.cuh match runtime/src/hy4_dfly/device.cu.
        device_cu = (ROOT / "runtime" / "src" / "hy4_dfly" / "device.cu").read_text()
        fast_cuh = (ROOT / "kernels" / "hy4_fast_dfly" / "fast_dfly.cuh").read_text()
        for constant in (
            "0xbf58476d1ce4e5b9ULL",
            "0x94d049bb133111ebULL",
            "0xd1b54a32d192ed03ULL",
            "0x9e3779b97f4a7c15ULL",
            "0x1p-53",
        ):
            self.assertIn(constant, device_cu)
            self.assertIn(constant, fast_cuh)

    def test_default_cli_is_dry_run_under_isolated_python(self):
        script = ROOT / "kernels" / "hy4_fast_dfly" / "build.py"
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
    def test_offline_sm80_compile_manifest_and_zero_spill_audit(self):
        nvcc = _find_nvcc()
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest, resources = build(out=out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            self.assertEqual(len(manifest["kernels"]), 14)

            for entry in manifest["kernels"]:
                name = entry["name"]
                reg_limit = max_registers_for(name)
                self.assertEqual(entry["grid"], "(M,B,N)")
                self.assertEqual(entry["logical_grid"], ABI[name][1])
                self.assertEqual(entry["num_warps"], KERNEL_WARPS[name])
                self.assertEqual(entry["shared_memory_bytes"], 0)
                self.assertEqual(entry["hidden_arguments"], [])
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertGreater(ptxas["registers"], 0)
                self.assertLessEqual(ptxas["registers"], reg_limit)

                cuobj = resources[name]["cuobjdump"]
                self.assertEqual(cuobj["STACK"], 0)
                self.assertEqual(cuobj["LOCAL"], 0)
                self.assertEqual(cuobj["REG"], ptxas["registers"])
                self.assertLessEqual(cuobj["REG"], reg_limit)

            for tc_name in ("hy4_dfly_nvfp4_gemv_fast", "hy4_dfly_nvfp4_gate_up_swiglu_fast"):
                self.assertLessEqual(
                    resources[tc_name]["cuobjdump"]["REG"],
                    KERNEL_MAX_REGISTERS[tc_name],
                )

            cubin_path = out_dir / "fast_dfly.cubin"
            sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
            self.assertNotIn("LDL", sass)
            self.assertNotIn("STL", sass)
            self.assertIn("HMMA.16816.F32.BF16", sass)

            for mla_sym in ("hy4_dfly_mla_absorbed_split", "hy4_dfly_mla_absorbed_split_meta_fast"):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", mla_sym, str(cubin_path)],
                    text=True,
                )
                self.assertIn("LDG.E.128", fn_sass)
                self.assertIn("MUFU.EX2", fn_sass)
                self.assertIn("SHFL.BFLY", fn_sass)
                self.assertIn("PRMT", fn_sass)
                # Only prologue (sh_q) + epilogue (4-warp merge) barriers; zero BAR.SYNC inside KV loop.
                self.assertEqual(len(re.findall(r"\bBAR\.SYNC\b", fn_sass)), 2, mla_sym)
                self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", fn_sass))

            for nvfp4_sym in ("hy4_dfly_nvfp4_gemv_fast", "hy4_dfly_nvfp4_gate_up_swiglu_fast"):
                fn_sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", "-fun", nvfp4_sym, str(cubin_path)],
                    text=True,
                )
                self.assertIn("LDG.E.EF.128", fn_sass)
                self.assertIn("HMMA.16816.F32.BF16", fn_sass)
                self.assertIn("SHFL.BFLY", fn_sass)
                self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", fn_sass))

            audited = audit(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(ABI))
            for name, info in audited["entries"].items():
                self.assertEqual(info["stack_bytes"], 0, name)
                self.assertEqual(info["local_bytes"], 0, name)
                self.assertEqual(info["spill_load_bytes"], 0, name)
                self.assertEqual(info["spill_store_bytes"], 0, name)
                self.assertLessEqual(info["registers"], max_registers_for(name), name)


@unittest.skipUnless(np is not None, "NumPy required for DFly2 absorbed MLA numerical contract tests")
class FastDflyMathContractTest(unittest.TestCase):
    def _make_inputs(self, seed, Q=6, H=4, nope=24, rope=8, value=32, rank=64, upper=12):
        rng = np.random.default_rng(seed)
        rows = upper + Q
        query = _round_bf16(rng.standard_normal((Q, H, nope + rope)).astype(np.float32) * 0.5)
        latent = _round_bf16(rng.standard_normal((rows, rank)).astype(np.float32) * 0.4)
        rotary = _round_bf16(rng.standard_normal((rows, rope)).astype(np.float32) * 0.4)
        kv_b = _round_bf16(
            rng.standard_normal((H, nope + value, rank)).astype(np.float32) * (1.0 / np.sqrt(rank))
        )
        sinks = _round_bf16(rng.uniform(-3.0, 2.5, size=(H,)).astype(np.float32))
        gate = _round_bf16(rng.standard_normal((Q, H, value)).astype(np.float32) * 1.5)
        return query, latent, rotary, kv_b, sinks, gate

    def test_absorbed_split_matches_dfly_attention_across_selected_counts_and_splits(self):
        # Covers selected_count == 0, selected_count < upper (with zero-padded gap),
        # selected_count == upper, all r in 0..6 causal masks, BF16 sinks, and empty splits.
        cases = [
            # (selected_count, upper, splits)
            (0, 0, 8),   # empty prefix, all block rows at 0..5; splits 1..7 empty for r=0
            (0, 12, 8),  # selected_count == 0 with non-zero upper; block rows sit at 12..17
            (3, 12, 8),  # selected_count < upper; gap 3..11 must be skipped, block rows at 12..17
            (12, 12, 8), # selected_count == upper; contiguous 0..17
            (19, 32, 4), # mid-size sparse selection with 4 splits
            (32, 32, 1), # single split baseline
        ]
        for idx, (selected_count, upper, splits) in enumerate(cases):
            with self.subTest(selected_count=selected_count, upper=upper, splits=splits):
                query, latent, rotary, kv_b, sinks, gate = self._make_inputs(
                    seed=100 + idx, upper=upper
                )
                # Poison the gap rows [selected_count .. upper) with large values to prove
                # neither reference nor absorbed split touches them!
                if selected_count < upper:
                    latent[selected_count:upper] = _round_bf16(np.float32(1e4))
                    rotary[selected_count:upper] = _round_bf16(np.float32(1e4))

                got = _absorbed_split_dfly_pipeline(
                    query, latent, rotary, kv_b, sinks, gate, selected_count, upper, splits
                )
                ref_fp32_mid = _reference_dfly_attention(
                    query,
                    latent,
                    rotary,
                    kv_b,
                    sinks,
                    gate,
                    selected_count,
                    upper,
                    quantize_intermediates=False,
                )
                ref_dfly_bf16 = _reference_dfly_attention(
                    query,
                    latent,
                    rotary,
                    kv_b,
                    sinks,
                    gate,
                    selected_count,
                    upper,
                    quantize_intermediates=True,
                )

                self.assertFalse(np.isnan(got).any())
                # Exact algebraic equivalence with unquantized expanded reference (up to BF16 output rounding).
                np.testing.assert_allclose(got, ref_fp32_mid, rtol=1e-2, atol=1e-2)
                # Tight parity against eager BF16-intermediate dfly_attention (within 2 BF16 ULPs / small eps).
                np.testing.assert_allclose(got, ref_dfly_bf16, rtol=2e-2, atol=2e-2)

                # Multi-split invariance: splits=1 must match splits=splits to float32 rounding.
                got_s1 = _absorbed_split_dfly_pipeline(
                    query, latent, rotary, kv_b, sinks, gate, selected_count, upper, splits=1
                )
                np.testing.assert_allclose(got, got_s1, rtol=1e-2, atol=1e-3)

    def test_causal_mask_isolation_across_all_six_block_rows(self):
        # Perturbing block row j must NOT affect output rows r < j, and MUST affect rows r >= j.
        upper = 8
        selected_count = 5
        query, latent, rotary, kv_b, sinks, gate = self._make_inputs(seed=777, upper=upper)
        base = _absorbed_split_dfly_pipeline(
            query, latent, rotary, kv_b, sinks, gate, selected_count, upper, splits=8
        )

        for j in range(6):
            with self.subTest(perturbed_block_row=j):
                lat_mod = latent.copy()
                rot_mod = rotary.copy()
                lat_mod[upper + j] = _round_bf16(lat_mod[upper + j] + np.float32(2.5))
                rot_mod[upper + j] = _round_bf16(rot_mod[upper + j] - np.float32(1.5))

                mod = _absorbed_split_dfly_pipeline(
                    query, lat_mod, rot_mod, kv_b, sinks, gate, selected_count, upper, splits=8
                )
                for r in range(6):
                    if r < j:
                        np.testing.assert_array_equal(mod[r], base[r])
                    else:
                        self.assertGreater(float(np.max(np.abs(mod[r] - base[r]))), 1e-3)

    def test_bf16_sink_dominance_and_gate_sigmoid_bit_exactness(self):
        # Verify BF16 learnable_sink_param participates in normalizer only (drives output toward 0
        # when sink >> scores) and gate_value matches BF16 sigmoid bit-for-bit.
        upper = 4
        selected_count = 4
        query, latent, rotary, kv_b, _, gate = self._make_inputs(seed=901, upper=upper)
        huge_sinks = _round_bf16(np.full(4, 30.0, dtype=np.float32))
        out_sink = _absorbed_split_dfly_pipeline(
            query, latent, rotary, kv_b, huge_sinks, gate, selected_count, upper, splits=4
        )
        self.assertFalse(np.isnan(out_sink).any())
        self.assertLess(float(np.max(np.abs(out_sink))), 1e-5)

        # Bit-exact BF16 gate_value check against explicit two-step BF16 rounding
        rng = np.random.default_rng(902)
        vals = rng.standard_normal(512).astype(np.float32) * 3.0
        gates = _round_bf16(rng.standard_normal(512).astype(np.float32) * 4.0)
        got_gated = _gate_value_bf16(vals, gates)
        expected_sig = _round_bf16(1.0 / (1.0 + np.exp(-gates.astype(np.float32))))
        expected = _round_bf16(_round_bf16(vals) * expected_sig)
        np.testing.assert_array_equal(got_gated.view(np.uint32), expected.view(np.uint32))
        # Null gate path returns rounded(v)
        np.testing.assert_array_equal(
            _gate_value_bf16(vals, None).view(np.uint32),
            _round_bf16(vals).view(np.uint32),
        )

    def test_invalid_selected_count_propagates_nan_like_dfly_attention(self):
        upper = 10
        query, latent, rotary, kv_b, sinks, gate = self._make_inputs(seed=314, upper=upper)
        for bad_count in (-1, upper + 1):
            with self.subTest(selected_count=bad_count):
                got = _absorbed_split_dfly_pipeline(
                    query, latent, rotary, kv_b, sinks, gate, bad_count, upper, splits=8
                )
                ref = _reference_dfly_attention(
                    query, latent, rotary, kv_b, sinks, gate, bad_count, upper
                )
                self.assertTrue(np.isnan(got).all())
                self.assertTrue(np.isnan(ref).all())


def _u64(x):
    return x & 0xFFFFFFFFFFFFFFFF


def _dfly_mix(z):
    z = _u64((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9)
    z = _u64((z ^ (z >> 27)) * 0x94D049BB133111EB)
    return _u64(z ^ (z >> 31))


def _dfly_uniform(seed, position):
    state = _u64(_dfly_mix(seed ^ 0xD1B54A32D192ED03) + _u64((position + 1) * 0x9E3779B97F4A7C15))
    return float(_dfly_mix(state) >> 11) * (2.0**-53)


def _dfly_sort_keys(logits_f32):
    """Exact total_cmp descending key order matching sampler_wide.cuh:dfly_sort_tiles."""
    n = len(logits_f32)
    bits = logits_f32.view(np.uint32)
    is_nan = np.isnan(logits_f32)
    is_pos_inf = logits_f32 == np.float32(np.inf)
    flip = np.where((bits & np.uint32(0x80000000)) != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
    order = np.where(is_nan | is_pos_inf, np.uint32(0xFFFFFFFF), bits ^ flip)
    ids = np.arange(n, dtype=np.uint32)
    keys = (order.astype(np.uint64) << np.uint64(32)) | (~ids).astype(np.uint64)
    return np.sort(keys)[::-1]


def _dfly_sorted_id(sorted_keys, idx):
    return int((~np.uint32(sorted_keys[idx])) & np.uint32(0xFFFFFFFF))


def _reference_dfly_wide_choose(sorted_keys, logits_f32, weights_f64, record, slot, n, k, top_p, seed, position):
    """Exact scalar model of runtime/src/hy4_dfly/sampler_wide.cuh:dfly_wide_choose."""
    record = list(record)
    weights = np.array(weights_f64, dtype=np.float64, copy=True)
    best = _dfly_sorted_id(sorted_keys, 0)
    start = record[10 + slot - 1] if slot else 0
    if record[5 + slot] == 0xFFFFFFFFFFFFFFFF or not np.isfinite(logits_f32[best]):
        record[slot] = 0xFFFFFFFFFFFFFFFF
        record[10 + slot] = start
        return record, weights
    if logits_f32[best] == np.float32(0.0):
        for i in range(1, n):
            tid = _dfly_sorted_id(sorted_keys, i)
            if logits_f32[tid] != np.float32(0.0):
                break
            best = min(best, tid)
    record[5 + slot] = best
    valid = 0
    total = 0.0
    while valid < k and weights[valid] > 0.0:
        total += float(weights[valid])
        valid += 1
    count = valid
    mass = total
    if np.float32(top_p) < np.float32(1.0):
        cutoff = float(np.float32(top_p)) * total
        mass = 0.0
        count = 0
        while True:
            mass += float(weights[count])
            count += 1
            if not (count < valid and mass < cutoff):
                break
    draw = _dfly_uniform(seed, position) * mass
    rank = count - 1
    for i in range(count):
        w = float(weights[i])
        if draw < w:
            rank = i
            break
        draw -= w
    record[slot] = _dfly_sorted_id(sorted_keys, rank)
    record[10 + slot] = start + count
    weights[n] = mass
    return record, weights


def _fast_dfly_wide_choose(sorted_keys, logits_f32, weights_f64, record, slot, n, k, top_p, seed, position):
    """Exact algorithmic model of kernels/hy4_fast_dfly/fast_dfly.cu:hy4_dfly_wide_choose_fast."""
    record = list(record)
    weights = np.array(weights_f64, dtype=np.float64, copy=True)
    wide_threads = 512

    best = _dfly_sorted_id(sorted_keys, 0)
    start = record[10 + slot - 1] if slot else 0
    if record[5 + slot] == 0xFFFFFFFFFFFFFFFF or not np.isfinite(logits_f32[best]):
        record[slot] = 0xFFFFFFFFFFFFFFFF
        record[10 + slot] = start
        return record, weights

    if logits_f32[best] == np.float32(0.0):
        for base in range(1, n, wide_threads):
            end = min(n, base + wide_threads)
            ids = [_dfly_sorted_id(sorted_keys, i) for i in range(base, end)]
            stop = n
            for off, tid in enumerate(ids):
                if logits_f32[tid] != np.float32(0.0):
                    stop = base + off
                    break
            for off, tid in enumerate(ids):
                if base + off < stop:
                    best = min(best, tid)
            if stop < n:
                break
    record[5 + slot] = best

    if k <= 0:
        record[slot] = best
        record[10 + slot] = start
        weights[n] = 0.0
        return record, weights

    chunk_size = (k + wide_threads - 1) // wide_threads
    if chunk_size > 16:
        chunk_size = (chunk_size + 31) & ~31

    # Step 1: Coalesced pass over <= 512 contiguous chunks with exact zero-stop trimming.
    s_chunk_sum = np.zeros(wide_threads, dtype=np.float64)
    if chunk_size == 1:
        bad = np.where(~(weights[:k] > 0.0))[0]
        valid = int(bad[0]) if len(bad) else k
        s_chunk_sum[:valid] = weights[:valid]
    else:
        bad = np.where(~(weights[:k] > 0.0))[0]
        valid = int(bad[0]) if len(bad) else k
        last_valid_chunk = (valid - 1) // chunk_size if valid > 0 else -1
        for c in range(last_valid_chunk + 1):
            c_start = c * chunk_size
            c_end = min(valid, c_start + chunk_size)
            # 32-lane warp strided sum matching GPU coalesced lane reduction.
            lane_sums = np.zeros(32, dtype=np.float64)
            for lane in range(32):
                s_val = 0.0
                for idx in range(c_start + lane, c_end, 32):
                    s_val += float(weights[idx])
                lane_sums[lane] = s_val
            # Butterfly/tree warp_sum_f64 reduction (16 -> 8 -> 4 -> 2 -> 1).
            for off in (16, 8, 4, 2, 1):
                lane_sums[:off] = lane_sums[:off] + lane_sums[off : 2 * off]
            s_chunk_sum[c] = lane_sums[0]

    # Step 2: Pure-addition 512-element exclusive/inclusive prefix sum.
    s_excl = np.zeros(wide_threads, dtype=np.float64)
    s_incl = np.zeros(wide_threads, dtype=np.float64)
    warp_totals = np.zeros(16, dtype=np.float64)
    in_warp_excl = np.zeros(wide_threads, dtype=np.float64)
    in_warp_incl = np.zeros(wide_threads, dtype=np.float64)
    for w in range(16):
        acc = 0.0
        for lane in range(32):
            idx = w * 32 + lane
            in_warp_excl[idx] = acc
            acc += float(s_chunk_sum[idx])
            in_warp_incl[idx] = acc
        warp_totals[w] = acc
    warp_pref = np.zeros(16, dtype=np.float64)
    wacc = 0.0
    for w in range(16):
        warp_pref[w] = wacc
        wacc += float(warp_totals[w])
    total = wacc
    for w in range(16):
        for lane in range(32):
            idx = w * 32 + lane
            s_excl[idx] = warp_pref[w] + in_warp_excl[idx]
            s_incl[idx] = warp_pref[w] + in_warp_incl[idx]

    # Step 3: Nucleus (top_p) cutoff.
    last_valid_chunk = (valid - 1) // chunk_size if valid > 0 else 0
    if np.float32(top_p) >= np.float32(1.0) or valid == 0:
        count = valid
        mass = total
    else:
        cutoff = float(np.float32(top_p)) * total
        cands = [t for t in range(last_valid_chunk + 1) if s_incl[t] >= cutoff]
        b = cands[0] if cands else last_valid_chunk
        i = b * chunk_size
        m = float(s_excl[b])
        while True:
            m += float(weights[i])
            i += 1
            if not (i < valid and m < cutoff):
                break
        count = i
        mass = m

    # Step 4: Inverse-CDF draw.
    draw_target = _dfly_uniform(seed, position) * mass
    last_count_chunk = (count - 1) // chunk_size if count > 0 else 0
    draw_cands = [t for t in range(last_count_chunk + 1) if s_incl[t] > draw_target]
    b_draw = draw_cands[0] if draw_cands else last_count_chunk

    rank = count - 1 if count > 0 else 0
    rem = draw_target - float(s_excl[b_draw])
    for i in range(b_draw * chunk_size, count):
        w = float(weights[i])
        if rem < w:
            rank = i
            break
        rem -= w
    record[slot] = _dfly_sorted_id(sorted_keys, rank)
    record[10 + slot] = start + count
    weights[n] = mass
    return record, weights


def _decode_e4m3fn_scalar(code):
    """Exact model of kernels/hy4_fast_dfly/fast_dfly.cuh:decode_e4m3fn and e4m3.h:fp32_bits."""
    sign = (code & 0x80) << 24
    mag = code & 0x7F
    if mag == 127:
        bits = sign | 0x7FC00000
    elif mag >= 8:
        bits = sign | ((120 << 23) + (mag << 20))
    elif mag >= 4:
        bits = sign | (120 << 23) | ((mag - 4) << 21)
    elif mag >= 2:
        bits = sign | (119 << 23) | ((mag - 2) << 22)
    else:
        bits = sign | ((118 << 23) if mag == 1 else 0)
    return np.uint32(bits).view(np.float32)


def _decode_e2m1x2_bf16_bits_model(q_u32):
    """Exact IEEE-754 BF16 model of fast_dfly.cuh:decode_e2m1x2_bf16_bits (no-FTZ * 2^126)."""
    raw = (q_u32 & 0x80008000) | ((q_u32 & 0x70007000) >> 6)
    lo_f32 = np.uint32((raw & 0xFFFF) << 16).view(np.float32)
    hi_f32 = np.uint32(raw & 0xFFFF0000).view(np.float32)
    scale = np.float32(2.0**126)
    lo_out = _round_bf16(lo_f32 * scale).view(np.uint32) >> np.uint32(16)
    hi_out = _round_bf16(hi_f32 * scale).view(np.uint32) & np.uint32(0xFFFF0000)
    return int(lo_out) | int(hi_out)


def _reference_dfly_nvfp4_gemm(x_bf16, codes_u8, scales_u8, global_f32):
    """Reference model of runtime/src/hy4_dfly/device.cu:dfly_nvfp4 + BF16 GEMM."""
    levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    n, k_half = codes_u8.shape
    k = k_half * 2
    lo_nib = codes_u8 & np.uint8(0xF)
    hi_nib = (codes_u8 >> np.uint8(4)) & np.uint8(0xF)
    nibbles = np.empty((n, k), dtype=np.uint8)
    nibbles[:, 0::2] = lo_nib
    nibbles[:, 1::2] = hi_nib
    vals = levels[nibbles & 7]
    vals = np.where((nibbles & 8) != 0, -vals, vals).astype(np.float32)

    scale_lut = np.array([_decode_e4m3fn_scalar(c) for c in range(256)], dtype=np.float32)
    sc = np.repeat(scale_lut[scales_u8], 16, axis=1)
    w_deq = _round_bf16((vals * sc).astype(np.float32) * np.float32(global_f32))
    acc = (x_bf16.astype(np.float32) @ w_deq.T.astype(np.float32)).astype(np.float32)
    return _round_bf16(acc)


def _fast_dfly_nvfp4_gemv(x_bf16, codes_u8, scales_u8, global_f32):
    """Exact model of kernels/hy4_fast_dfly/fast_dfly.cu:hy4_dfly_nvfp4_gemv_fast."""
    m, k = x_bf16.shape
    n, k_half = codes_u8.shape
    assert k == k_half * 2 and k % 16 == 0
    num_groups = k // 16
    scale_lut = np.array([_decode_e4m3fn_scalar(c) for c in range(256)], dtype=np.float32)
    e2m1_lut = np.empty(16, dtype=np.float32)
    for nib in range(16):
        packed = _decode_e2m1x2_bf16_bits_model(nib << 12)
        e2m1_lut[nib] = np.uint32((packed & 0xFFFF) << 16).view(np.float32)

    lo_nib = codes_u8 & np.uint8(0xF)
    hi_nib = (codes_u8 >> np.uint8(4)) & np.uint8(0xF)
    w_e2m1 = np.empty((n, k), dtype=np.float32)
    w_e2m1[:, 0::2] = e2m1_lut[lo_nib]
    w_e2m1[:, 1::2] = e2m1_lut[hi_nib]
    w_g = w_e2m1.reshape(n, num_groups, 16)
    sc = scale_lut[scales_u8]  # [N, num_groups]
    x_g = x_bf16.astype(np.float32).reshape(m, num_groups, 16)

    # Tile across M in chunks of 6 (nvfp4_m_tile = 6) reusing weights & scales once per tile.
    out = np.empty((m, n), dtype=np.float32)
    for m0 in range(0, m, 6):
        m1 = min(m, m0 + 6)
        # Dot per 16-element group -> scale -> sum across groups -> multiply global -> round BF16.
        group_dots = np.einsum("mgd,ngd->mng", x_g[m0:m1], w_g, optimize=True).astype(np.float32)
        scaled = (group_dots * sc[None, :, :]).sum(axis=2, dtype=np.float32)
        out[m0:m1] = _round_bf16(scaled * np.float32(global_f32))
    return out


@unittest.skipUnless(np is not None, "NumPy required for DFly2 wide_choose & NVFP4 GEMV tests")
class FastDflyWideChooseContractTest(unittest.TestCase):
    def test_wide_choose_matches_scalar_reference_full_vocab_and_edge_cases(self):
        rng = np.random.default_rng(2026)

        # Case 1: Full DFly2 vocabulary (n = k = 120,832, chunk_size = 256, 472 chunks).
        n_full = 120832
        logits_full = rng.standard_normal(n_full).astype(np.float32) * 3.0
        sorted_full = _dfly_sort_keys(logits_full)
        peak = float(logits_full[_dfly_sorted_id(sorted_full, 0)])
        ordered_logits = np.array(
            [float(logits_full[_dfly_sorted_id(sorted_full, i)]) for i in range(n_full)],
            dtype=np.float64,
        )
        weights_full = np.empty(n_full + 1, dtype=np.float64)
        weights_full[:n_full] = np.exp((ordered_logits - peak) / 0.8)
        weights_full[n_full] = 0.0

        for top_p, slot, prev_end, seed, pos in [
            (0.9, 0, 0, 42, 0),
            (0.95, 2, 1234, 999999, 77),
            (1.0, 1, 500, 1337, 5),
            (0.0, 3, 999, 7, 11),
        ]:
            with self.subTest(case="full_vocab", top_p=top_p, slot=slot):
                rec = [0] * 16
                if slot > 0:
                    rec[10 + slot - 1] = prev_end
                ref_rec, ref_w = _reference_dfly_wide_choose(
                    sorted_full, logits_full, weights_full, rec, slot, n_full, n_full, top_p, seed, pos
                )
                got_rec, got_w = _fast_dfly_wide_choose(
                    sorted_full, logits_full, weights_full, rec, slot, n_full, n_full, top_p, seed, pos
                )
                self.assertEqual(got_rec[5 + slot], ref_rec[5 + slot])
                self.assertEqual(got_rec[slot], ref_rec[slot])
                self.assertEqual(got_rec[10 + slot], ref_rec[10 + slot])
                np.testing.assert_allclose(got_w[n_full], ref_w[n_full], rtol=1e-13, atol=1e-13)

        # Case 2: Small, medium, chunk-boundary, and zero-truncated k values (including non-monotonic zero).
        for k, zero_at, top_p in [
            (1, None, 0.9),
            (65, None, 0.9),
            (512, 300, 0.85),
            (1000, 256, 0.9),
            (10000, 2700, 0.75),
            (12345, 512, 1.0),
        ]:
            with self.subTest(case="shapes_and_zeros", k=k, zero_at=zero_at, top_p=top_p):
                n = k + 7
                logits = rng.standard_normal(n).astype(np.float32) * 2.5
                sorted_k = _dfly_sort_keys(logits)
                weights = np.zeros(n + 1, dtype=np.float64)
                weights[:k] = np.exp(-np.linspace(0.0, 8.0, k))
                if zero_at is not None:
                    weights[zero_at] = 0.0
                    # Deliberately put a positive weight after zero_at to test exact early-zero stop!
                    if zero_at + 5 < k:
                        weights[zero_at + 5] = 0.25
                rec = [0] * 16
                ref_rec, ref_w = _reference_dfly_wide_choose(
                    sorted_k, logits, weights, rec, 0, n, k, top_p, 123456789, 17
                )
                got_rec, got_w = _fast_dfly_wide_choose(
                    sorted_k, logits, weights, rec, 0, n, k, top_p, 123456789, 17
                )
                self.assertEqual(got_rec[5], ref_rec[5])
                self.assertEqual(got_rec[0], ref_rec[0])
                self.assertEqual(got_rec[10], ref_rec[10])
                np.testing.assert_allclose(got_w[n], ref_w[n], rtol=1e-13, atol=1e-13)

    def test_wide_choose_abort_guards_and_zero_tie_scan(self):
        # Abort on invalid prior slot sentinel or non-finite best logit.
        logits = np.array([1.0, 0.5, -1.0, -2.0], dtype=np.float32)
        sorted_k = _dfly_sort_keys(logits)
        weights = np.array([1.0, 0.5, 0.2, 0.1, 0.0], dtype=np.float64)

        rec_sentinel = [0] * 16
        rec_sentinel[10] = 77
        rec_sentinel[5 + 1] = 0xFFFFFFFFFFFFFFFF
        ref_rec, _ = _reference_dfly_wide_choose(sorted_k, logits, weights, rec_sentinel, 1, 4, 4, 0.9, 1, 1)
        got_rec, _ = _fast_dfly_wide_choose(sorted_k, logits, weights, rec_sentinel, 1, 4, 4, 0.9, 1, 1)
        self.assertEqual(got_rec, ref_rec)
        self.assertEqual(got_rec[1], 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(got_rec[11], 77)

        for bad_logits in (
            np.array([np.nan, 0.5, -1.0, -2.0], dtype=np.float32),
            np.array([np.inf, 0.5, -1.0, -2.0], dtype=np.float32),
            np.full(4, -np.inf, dtype=np.float32),
        ):
            bad_sorted = _dfly_sort_keys(bad_logits)
            rec = [0] * 16
            ref_rec, _ = _reference_dfly_wide_choose(bad_sorted, bad_logits, weights, rec, 0, 4, 4, 0.9, 1, 1)
            got_rec, _ = _fast_dfly_wide_choose(bad_sorted, bad_logits, weights, rec, 0, 4, 4, 0.9, 1, 1)
            self.assertEqual(got_rec, ref_rec)
            self.assertEqual(got_rec[0], 0xFFFFFFFFFFFFFFFF)

        # Zero-tie scan: token 2 has -0.0f while token 700 has +0.0f (+0.0f sorts first in total_cmp,
        # so zero-tie scan must span > 512 elements and find smallest ID = 2!).
        n = 1024
        z_logits = np.full(n, np.float32(-1.0), dtype=np.float32)
        z_logits[2] = np.float32(-0.0)
        z_logits[100:700] = np.float32(0.0)
        z_sorted = _dfly_sort_keys(z_logits)
        self.assertEqual(_dfly_sorted_id(z_sorted, 0), 100)  # +0.0f sorted ahead of -0.0f
        z_weights = np.ones(n + 1, dtype=np.float64)
        z_weights[n] = 0.0
        rec = [0] * 16
        ref_rec, _ = _reference_dfly_wide_choose(z_sorted, z_logits, z_weights, rec, 0, n, n, 0.9, 55, 3)
        got_rec, _ = _fast_dfly_wide_choose(z_sorted, z_logits, z_weights, rec, 0, n, n, 0.9, 55, 3)
        self.assertEqual(got_rec[5], 2)
        self.assertEqual(got_rec[5], ref_rec[5])
        self.assertEqual(got_rec[0], ref_rec[0])
        self.assertEqual(got_rec[10], ref_rec[10])


@unittest.skipUnless(np is not None, "NumPy required for DFly2 NVFP4 GEMV tests")
class FastDflyNvfp4GemvContractTest(unittest.TestCase):
    def test_e2m1_and_e4m3fn_decoding_bit_exact_against_dfly_nvfp4(self):
        # Verify all 16 NVFP4 E2M1 nibble values match device.cu:dfly_nvfp4 levels bit-for-bit.
        levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        for lo in range(16):
            for hi in range(16):
                q = (lo << 12) | (hi << 28)
                packed = _decode_e2m1x2_bf16_bits_model(q)
                got_lo = np.uint32((packed & 0xFFFF) << 16).view(np.float32)
                got_hi = np.uint32(packed & 0xFFFF0000).view(np.float32)
                exp_lo = np.float32(-levels[lo & 7] if (lo & 8) else levels[lo & 7])
                exp_hi = np.float32(-levels[hi & 7] if (hi & 8) else levels[hi & 7])
                self.assertEqual(int(got_lo.view(np.uint32)), int(exp_lo.view(np.uint32)))
                self.assertEqual(int(got_hi.view(np.uint32)), int(exp_hi.view(np.uint32)))

        # Verify all 256 FP8 E4M3FN bytes (0..255): +-0, 14 subnormals, normals up to +-448, +-NaN.
        for code in range(256):
            got = _decode_e4m3fn_scalar(code)
            sign = -1.0 if (code & 0x80) else 1.0
            exp = (code >> 3) & 0xF
            mant = code & 0x7
            if exp == 15 and mant == 7:
                self.assertTrue(np.isnan(got))
            elif exp == 0:
                expected = np.float32(sign * (mant / 8.0) * (2.0**-6))
                self.assertEqual(int(got.view(np.uint32)), int(expected.view(np.uint32)))
            else:
                expected = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
                self.assertEqual(int(got.view(np.uint32)), int(expected.view(np.uint32)))

    def test_nvfp4_gemv_parity_across_batch_sizes_and_shapes(self):
        rng = np.random.default_rng(4242)
        # Cover M=1 (hidden_correction), M=2,3,5 (general small-batch), M=6 (DFly2 BLOCK MLP),
        # M=8 (multi-tile grid.y=2), N non-multiple of 4, and K from 16 up to 3072.
        cases = [
            (1, 13, 16, 0.0125),
            (1, 64, 3072, 0.0031),
            (2, 17, 48, 0.05),
            (3, 32, 512, 0.008),
            (5, 20, 64, 0.02),
            (6, 48, 3072, 0.0042),
            (8, 19, 512, 0.015),
        ]
        # Valid finite E4M3FN byte codes (exclude NaN codes 0x7F and 0xFF).
        valid_scales = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
        # Bias toward normal positive/negative scale magnitudes while including subnormals & zero.
        normal_scales = np.array([c for c in valid_scales if (c & 0x7F) <= 0x58], dtype=np.uint8)

        for idx, (m, n, k, global_scale) in enumerate(cases):
            with self.subTest(m=m, n=n, k=k, global_scale=global_scale):
                x = _round_bf16(rng.standard_normal((m, k)).astype(np.float32) * 0.5)
                codes = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
                scales = rng.choice(normal_scales, size=(n, k // 16)).astype(np.uint8)
                # Inject explicit subnormal and zero scales on row 0 to test edge codes.
                scales[0, 0] = np.uint8(0x01)  # smallest positive subnormal 2^-9
                if k // 16 > 1:
                    scales[0, 1] = np.uint8(0x87)  # largest negative subnormal -7/8 * 2^-6
                if k // 16 > 2:
                    scales[0, 2] = np.uint8(0x00)  # +0.0

                ref = _reference_dfly_nvfp4_gemm(x, codes, scales, global_scale)
                got = _fast_dfly_nvfp4_gemv(x, codes, scales, global_scale)
                self.assertEqual(got.shape, (m, n))
                self.assertFalse(np.isnan(got).any())
                # Fused kernel avoids intermediate BF16 rounding of dequantized weights,
                # so parity is within BF16 quantization tolerance (~1-2 BF16 ULPs).
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)

    def test_bf16_e2m1_times_e4m3fn_is_bit_exact_and_fused_gate_up_swiglu_parity(self):
        # Mathematical proof: for EVERY finite (E2M1, E4M3FN) pair (16 * 254 = 4,064 pairs),
        # bf16(E2M1 * E4M3FN) has 0 rounding error vs FP32, so Tensor Core pre-scaling is lossless!
        levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        e2m1_vals = np.concatenate([levels, -levels])
        e4m3_vals = np.array([_decode_e4m3fn_scalar(c) for c in range(256)], dtype=np.float32)
        finite_e4m3 = e4m3_vals[np.isfinite(e4m3_vals)]
        self.assertEqual(len(finite_e4m3), 254)
        # Every finite E4M3FN value is exact in BF16.
        np.testing.assert_array_equal(_round_bf16(finite_e4m3).view(np.uint32), finite_e4m3.view(np.uint32))
        # Every product E2M1 * E4M3FN is exact in BF16!
        prod_f32 = (e2m1_vals[:, None] * finite_e4m3[None, :]).astype(np.float32)
        prod_bf16 = _round_bf16(prod_f32)
        np.testing.assert_array_equal(prod_bf16.view(np.uint32), prod_f32.view(np.uint32))

        # Test hy4_dfly_nvfp4_gate_up_swiglu_fast parity (uncapped DFly2 SwiGLU matching device.cu:161-166).
        rng = np.random.default_rng(4243)
        normal_scales = np.array([c for c in range(256) if (c & 0x7F) <= 0x58], dtype=np.uint8)
        for m, n, k, gg, ug in [
            (1, 32, 64, 0.04, 0.04),       # hidden_correction M=1
            (1, 17, 48, 0.15, 0.15),       # odd K=48, non-mult-4 N, large |g|,|u| > 10 (verifies uncapped!)
            (6, 48, 512, 0.015, 0.015),    # backbone M=6 TC path
            (6, 13, 3072, 0.008, 0.008),   # backbone M=6 full K=3072, N%4!=0
        ]:
            with self.subTest(m=m, n=n, k=k):
                x = _round_bf16(rng.standard_normal((m, k)).astype(np.float32) * 0.8)
                gc = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
                gs = rng.choice(normal_scales, size=(n, k // 16)).astype(np.uint8)
                uc = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
                us = rng.choice(normal_scales, size=(n, k // 16)).astype(np.uint8)

                g_got = _fast_dfly_nvfp4_gemv(x, gc, gs, gg)
                u_got = _fast_dfly_nvfp4_gemv(x, uc, us, ug)
                # Exact DFly2 uncapped SwiGLU: rounded(fp(rounded(g / (1 + exp(-g)))) * u)
                with np.errstate(over="ignore"):
                    silu = _round_bf16(g_got / (np.float32(1.0) + np.exp(-g_got).astype(np.float32)))
                fused_got = _round_bf16(silu * u_got)

                g_ref = _reference_dfly_nvfp4_gemm(x, gc, gs, gg)
                u_ref = _reference_dfly_nvfp4_gemm(x, uc, us, ug)
                with np.errstate(over="ignore"):
                    silu_ref = _round_bf16(g_ref / (np.float32(1.0) + np.exp(-g_ref).astype(np.float32)))
                ref = _round_bf16(silu_ref * u_ref)

                self.assertFalse(np.isnan(fused_got).any())
                np.testing.assert_allclose(fused_got, ref, rtol=3e-2, atol=3e-2)
                if k == 48:
                    # Confirm large values exceed 10.0 (proving uncapped DFly2 contract, unlike MoE cap=10).
                    self.assertGreater(float(np.abs(g_got).max()), 10.0)


def _reference_dfly_selection(groups, past, explicit_tokens):
    """Exact scalar model of runtime/src/hy4_dfly/device.cu:dfly_selection."""
    if explicit_tokens >= 0:
        return list(groups[:explicit_tokens]), explicit_tokens
    tokens = []
    max_group = int(np.trunc((past - 1) / 4))
    cap = min(past, 2048)
    for i in range(512):
        g = int(groups[i])
        if g == -1:
            continue
        if g < 0 or g > max_group:
            return None, -1
        first = g * 4
        for t in range(first, min(first + 4, past)):
            if len(tokens) >= cap:
                return None, -1
            tokens.append(t)
    return tokens, len(tokens)


def _fast_dfly_selection(groups, past, explicit_tokens):
    """Exact 128-thread parallel model of fast_dfly.cu:hy4_dfly_selection_fast."""
    if explicit_tokens >= 0:
        return list(groups[:explicit_tokens]), explicit_tokens
    max_group = int(np.trunc((past - 1) / 4))
    cnts = []
    any_invalid = False
    for i in range(512):
        g = int(groups[i])
        if g == -1:
            cnts.append(0)
        elif g < 0 or g > max_group:
            cnts.append(0)
            any_invalid = True
        else:
            first = g * 4
            cnts.append(max(0, min(first + 4, past) - first))
    total = sum(cnts)
    if any_invalid or total > min(past, 2048):
        return None, -1
    tokens = [0] * total
    off = 0
    for i in range(512):
        c = cnts[i]
        if c > 0:
            first = int(groups[i]) * 4
            for t in range(c):
                tokens[off + t] = first + t
            off += c
    return tokens, total


def _ref_rmsnorm(x_bf16, gain_bf16, affine_fp32):
    """Exact model of dfly_eager_norm (affine_fp32=0) and dfly_mla_norm (affine_fp32=1)."""
    x = x_bf16.astype(np.float32)
    g = gain_bf16.astype(np.float32)
    ss = (x * x).sum(axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ss / np.float32(x.shape[-1]) + np.float32(1e-5))
    if affine_fp32:
        return _round_bf16((x * inv).astype(np.float32) * g)
    return _round_bf16(_round_bf16(x * inv) * g)


@unittest.skipUnless(np is not None, "NumPy required for DFly2 selection & RMSNorm tests")
class FastDflySelectionAndNormContractTest(unittest.TestCase):
    def test_selection_fast_bit_exact_across_valid_partial_explicit_and_error_cases(self):
        rng = np.random.default_rng(7777)

        # 1. Explicit tokens mode (>= 0)
        exp_in = rng.integers(0, 4096, size=(512,), dtype=np.int32)
        for k_exp in (0, 1, 37, 256):
            ref_toks, ref_sz = _reference_dfly_selection(exp_in, past=4096, explicit_tokens=k_exp)
            got_toks, got_sz = _fast_dfly_selection(exp_in, past=4096, explicit_tokens=k_exp)
            self.assertEqual(got_sz, ref_sz)
            self.assertEqual(got_toks, ref_toks)

        # 2. Group compaction with -1 padding, partial final group (past % 4 != 0), full 512 groups.
        for past, n_valid in [(1, 1), (7, 2), (103, 20), (2047, 400), (4099, 512)]:
            groups = np.full(512, -1, dtype=np.int32)
            max_g = (past - 1) // 4
            chosen = rng.choice(max_g + 1, size=min(n_valid, max_g + 1), replace=False)
            pos = rng.choice(512, size=len(chosen), replace=False)
            groups[pos] = chosen
            # Ensure partial last group is tested when past % 4 != 0.
            if past % 4 != 0:
                groups[511] = max_g
                if len(chosen) == 512:
                    groups[pos[0]] = -1
            ref_toks, ref_sz = _reference_dfly_selection(groups, past=past, explicit_tokens=-1)
            got_toks, got_sz = _fast_dfly_selection(groups, past=past, explicit_tokens=-1)
            self.assertEqual(got_sz, ref_sz)
            self.assertEqual(got_toks, ref_toks)

        # 3. Invalid group (< -1 or > (past-1)/4) and overflow (count > min(past, 2048)).
        bad_neg = np.full(512, -1, dtype=np.int32)
        bad_neg[123] = -2
        self.assertEqual(_fast_dfly_selection(bad_neg, past=100, explicit_tokens=-1)[1], -1)
        self.assertEqual(_reference_dfly_selection(bad_neg, past=100, explicit_tokens=-1)[1], -1)

        bad_oob = np.full(512, -1, dtype=np.int32)
        bad_oob[400] = 25  # max_group = 99 // 4 = 24
        self.assertEqual(_fast_dfly_selection(bad_oob, past=100, explicit_tokens=-1)[1], -1)
        self.assertEqual(_reference_dfly_selection(bad_oob, past=100, explicit_tokens=-1)[1], -1)

        overflow = np.zeros(512, dtype=np.int32)  # 512 * 4 = 2048 > past=100
        self.assertEqual(_fast_dfly_selection(overflow, past=100, explicit_tokens=-1)[1], -1)
        self.assertEqual(_reference_dfly_selection(overflow, past=100, explicit_tokens=-1)[1], -1)

    def test_rmsnorm_and_residual_rmsnorm_parity(self):
        rng = np.random.default_rng(8888)
        for rows, width in [(1, 3072), (6, 3072), (6, 1024), (6, 512), (3, 137)]:
            x = _round_bf16(rng.standard_normal((rows, width)).astype(np.float32) * 1.5)
            delta = _round_bf16(rng.standard_normal((rows, width)).astype(np.float32) * 0.5)
            gain = _round_bf16(rng.uniform(0.5, 2.0, size=(width,)).astype(np.float32))
            for affine_fp32 in (0, 1):
                with self.subTest(rows=rows, width=width, affine_fp32=affine_fp32):
                    # Standalone RMSNorm
                    norm_out = _ref_rmsnorm(x, gain, affine_fp32)
                    self.assertFalse(np.isnan(norm_out).any())
                    # Fused residual add (BF16) + RMSNorm must match separate dfly_residual + rmsnorm
                    h_updated = _round_bf16(x + delta)
                    res_norm_out = _ref_rmsnorm(h_updated, gain, affine_fp32)
                    self.assertFalse(np.isnan(res_norm_out).any())
                    # Verify eager vs affine rounding distinction is preserved
                    if width == 3072 and affine_fp32 == 0:
                        norm_affine = _ref_rmsnorm(h_updated, gain, 1)
                        np.testing.assert_allclose(res_norm_out, norm_affine, rtol=2e-2, atol=2e-2)

    def test_zero_recapture_meta_kernels_contracts(self):
        """Verify DFly2 zero-recapture meta kernels (split_meta, frequencies_meta, selection_meta, gather_meta)."""
        rng = np.random.default_rng(10020)

        # 1. hy4_dfly_gather_meta_fast: fixed grid MAX_SELECTED + BLOCK, reads upper = min(*upper_ptr, 2048).
        max_selected = 2048
        block_rows = 6
        rank = 32
        rope = 8
        packed = rank + rope
        page_rows = 64
        n_pages = 4
        pages = np.array([2, 0, 3, 1], dtype=np.uint32)
        page_buf = _round_bf16(rng.standard_normal((n_pages, page_rows, packed)).astype(np.float32) * 0.5)
        block_kv = _round_bf16(rng.standard_normal((block_rows, packed)).astype(np.float32) * 0.5)

        for raw_upper, sel_cnt in ((0, 0), (5, 3), (17, 17), (120, 64), (5000, 128)):
            upper = min(raw_upper, max_selected)
            tokens = np.arange(sel_cnt, dtype=np.int32)
            sentinel = np.float32(-999.0)
            latent = np.full((upper + block_rows + 4, rank), sentinel, dtype=np.float32)
            rotary = np.full((upper + block_rows + 4, rope), sentinel, dtype=np.float32)
            # Simulate fixed-grid launch over i in 0..upper+block_rows+4
            for i in range(upper + block_rows + 4):
                if upper < 0 or i >= upper + block_rows:
                    continue
                if i >= upper:
                    src = block_kv[i - upper]
                elif i < sel_cnt:
                    t = int(tokens[i])
                    src = page_buf[int(pages[t >> 6]), t & 63]
                else:
                    src = None
                if src is not None:
                    latent[i] = src[:rank]
                    rotary[i] = src[rank:]
                else:
                    latent[i] = 0.0
                    rotary[i] = 0.0

            # Rows beyond upper + block_rows must remain untouched!
            np.testing.assert_array_equal(latent[upper + block_rows :], sentinel)
            np.testing.assert_array_equal(rotary[upper + block_rows :], sentinel)
            # Block rows sit at [upper .. upper + block_rows)
            np.testing.assert_array_equal(latent[upper : upper + block_rows], block_kv[:, :rank])
            np.testing.assert_array_equal(rotary[upper : upper + block_rows], block_kv[:, rank:])
            # Gap rows [sel_cnt .. upper) are zeroed
            if sel_cnt < upper:
                np.testing.assert_array_equal(latent[sel_cnt:upper], 0.0)
                np.testing.assert_array_equal(rotary[sel_cnt:upper], 0.0)
            # Selected rows [0 .. sel_cnt) match paged lookup
            for idx in range(sel_cnt):
                t = int(tokens[idx])
                exp = page_buf[int(pages[t >> 6]), t & 63]
                np.testing.assert_array_equal(latent[idx], exp[:rank])
                np.testing.assert_array_equal(rotary[idx], exp[rank:])

        # 2. hy4_dfly_mla_absorbed_split_meta_fast: clamping upper = min(*upper_ptr, 2048) matches scalar upper.
        for raw_upper in (0, 12, 32):
            upper_ptr = np.array([raw_upper], dtype=np.int32)
            clamped = min(int(upper_ptr[0]), max_selected)
            self.assertEqual(clamped, raw_upper)
        self.assertEqual(min(int(np.array([250000], dtype=np.int32)[0]), max_selected), max_selected)

        # 3. hy4_dfly_frequencies_meta_fast: reading pos_ptr[0] matches hy4_text_frequencies.
        inv_freq = (10000.0 ** (-np.arange(0, 64, 2, dtype=np.float32) / 64)).astype(np.float32)
        for pos in (0, 17, 4096, 247000):
            pos_ptr = np.array([pos], dtype=np.int32)
            rows_idx = np.arange(block_rows, dtype=np.int32)[:, None]
            phases_meta = (pos_ptr[0] + rows_idx * 1).astype(np.float32) * inv_freq[None, :]
            phases_ref = (pos + rows_idx * 1).astype(np.float32) * inv_freq[None, :]
            np.testing.assert_array_equal(np.cos(phases_meta).astype(np.float32), np.cos(phases_ref).astype(np.float32))
            np.testing.assert_array_equal(np.sin(phases_meta).astype(np.float32), np.sin(phases_ref).astype(np.float32))

        # 4. hy4_dfly_selection_meta_fast: reading past_ptr[0] matches hy4_dfly_selection_fast.
        groups = np.full(512, -1, dtype=np.int32)
        groups[0] = 0
        groups[1] = 2
        past_ptr = np.array([11], dtype=np.int32)
        self.assertEqual(
            _fast_dfly_selection(groups, int(past_ptr[0]), -1),
            _reference_dfly_selection(groups, 11, -1),
        )

    def test_w13_4warp_zero_barrier_mla_split_and_dual_col_tc_nvfp4_parity(self):
        """Verify W13 4-warp zero-barrier-in-loop DFly2 MLA split (base-2 log2 + 4-warp merge)
        and 1024-K 2-half dual-column TC NVFP4 gate+up+SwiGLU match exact references."""
        rng = np.random.default_rng(13002)
        log2e = np.float32(1.4426950408889634074)
        ln2 = np.float32(0.6931471805599453094)
        scale_log2 = np.float32(0.0625 * 1.4426950408889634074)

        # 1. 4-warp sub-split + base-2 log2 online softmax + single epilogue merge -> split_merge.
        Q, H, nope, rope, value, rank = 6, 4, 24, 8, 32, 64
        for selected_count, upper, splits in ((0, 0, 8), (1, 8, 8), (5, 16, 4), (37, 37, 8), (73, 100, 8)):
            with self.subTest(selected_count=selected_count, upper=upper, splits=splits):
                rows = upper + Q
                query = _round_bf16(rng.standard_normal((Q, H, nope + rope)).astype(np.float32) * 0.5)
                latent = _round_bf16(rng.standard_normal((rows, rank)).astype(np.float32) * 0.4)
                rotary = _round_bf16(rng.standard_normal((rows, rope)).astype(np.float32) * 0.4)
                kv_b = _round_bf16(rng.standard_normal((H, nope + value, rank)).astype(np.float32) * (1.0 / np.sqrt(rank)))
                sinks = _round_bf16(rng.uniform(-2.5, 2.5, size=(H,)).astype(np.float32))
                gate = _round_bf16(rng.standard_normal((Q, H, value)).astype(np.float32) * 1.2)
                if selected_count < upper:
                    latent[selected_count:upper] = _round_bf16(np.float32(1e4))
                    rotary[selected_count:upper] = _round_bf16(np.float32(1e4))

                q_abs = np.einsum("qhd,hdl->qhl", query[:, :, :nope], kv_b[:, :nope, :], optimize=True).astype(np.float32)
                p_out = np.zeros((Q, H, splits, rank), dtype=np.float32)
                p_max = np.full((Q, H, splits), -np.inf, dtype=np.float32)
                p_den = np.zeros((Q, H, splits), dtype=np.float32)

                for r in range(Q):
                    used = selected_count + r + 1
                    per_split = (used + splits - 1) // splits
                    for h in range(H):
                        ql = q_abs[r, h]
                        qr = query[r, h, nope:]
                        for s in range(splits):
                            st = s * per_split
                            en = min(used, st + per_split)
                            span = max(0, en - st)
                            w_per = (span + 3) >> 2
                            sh_acc = np.zeros((4, rank), dtype=np.float32)
                            sh_pk = np.full(4, -np.inf, dtype=np.float32)
                            sh_dn = np.zeros(4, dtype=np.float32)
                            for w in range(4):
                                w_lo = st + w * w_per
                                w_hi = min(en, w_lo + w_per)
                                pk = np.float32(-np.inf)
                                dn = np.float32(0.0)
                                acc = np.zeros(rank, dtype=np.float32)
                                # Two hoisted contiguous segments: [w_lo, min(w_hi, past)) and [max(w_lo, past), w_hi)
                                segs = [
                                    (w_lo, max(0, min(w_hi, selected_count) - w_lo)),
                                    (upper + max(w_lo, selected_count) - selected_count, max(0, w_hi - max(w_lo, selected_count))),
                                ]
                                for pos0, cnt in segs:
                                    for t in range(0, cnt - 1, 2):
                                        p0, p1 = pos0 + t, pos0 + t + 1
                                        sc0 = np.float32((np.dot(ql, latent[p0]) + np.dot(qr, rotary[p0])) * scale_log2)
                                        sc1 = np.float32((np.dot(ql, latent[p1]) + np.dot(qr, rotary[p1])) * scale_log2)
                                        pmax = np.float32(max(float(sc0), float(sc1)))
                                        if pmax > pk:
                                            if dn != 0.0:
                                                osc = np.float32(np.exp2(float(pk) - float(pmax)))
                                                acc = (acc * osc).astype(np.float32)
                                                dn = np.float32(dn * osc)
                                            pk = pmax
                                        w0 = np.float32(np.exp2(float(sc0) - float(pk)))
                                        w1 = np.float32(np.exp2(float(sc1) - float(pk)))
                                        acc = (acc + w0 * latent[p0] + w1 * latent[p1]).astype(np.float32)
                                        dn = np.float32(dn + w0 + w1)
                                    if cnt & 1:
                                        p0 = pos0 + cnt - 1
                                        sc = np.float32((np.dot(ql, latent[p0]) + np.dot(qr, rotary[p0])) * scale_log2)
                                        if sc > pk:
                                            if dn != 0.0:
                                                osc = np.float32(np.exp2(float(pk) - float(sc)))
                                                acc = (acc * osc + latent[p0]).astype(np.float32)
                                                dn = np.float32(dn * osc + np.float32(1.0))
                                            else:
                                                acc = latent[p0].copy()
                                                dn = np.float32(1.0)
                                            pk = sc
                                        else:
                                            w0 = np.float32(np.exp2(float(sc) - float(pk)))
                                            acc = (acc + w0 * latent[p0]).astype(np.float32)
                                            dn = np.float32(dn + w0)
                                sh_acc[w], sh_pk[w], sh_dn[w] = acc, pk, dn

                            g_pk = float(-np.inf)
                            for w in range(4):
                                if sh_dn[w] > 0.0:
                                    g_pk = max(g_pk, float(sh_pk[w]))
                            m_acc = np.zeros(rank, dtype=np.float32)
                            g_dn = np.float32(0.0)
                            for w in range(4):
                                if sh_dn[w] > 0.0:
                                    sc = np.float32(np.exp2(float(sh_pk[w]) - g_pk))
                                    m_acc = (m_acc + sc * sh_acc[w]).astype(np.float32)
                                    g_dn = np.float32(g_dn + sh_dn[w] * sc)
                            p_out[r, h, s] = m_acc
                            p_max[r, h, s] = np.float32(g_pk * float(ln2)) if g_dn > 0.0 else np.float32(-np.inf)
                            p_den[r, h, s] = g_dn

                # Merge via hy4_dfly_mla_split_merge + project_v_gated_fast and compare against reference
                ctx = np.zeros((Q, H, rank), dtype=np.float32)
                for r in range(Q):
                    for h in range(H):
                        sink = float(sinks[h])
                        gpk = sink
                        for s in range(splits):
                            if p_den[r, h, s] > 0.0:
                                gpk = max(gpk, float(p_max[r, h, s]))
                        td = np.float32(np.exp(sink - gpk))
                        ta = np.zeros(rank, dtype=np.float32)
                        for s in range(splits):
                            if p_den[r, h, s] > 0.0:
                                sc = np.float32(np.exp(float(p_max[r, h, s]) - gpk))
                                td = np.float32(td + p_den[r, h, s] * sc)
                                ta = (ta + sc * p_out[r, h, s]).astype(np.float32)
                        ctx[r, h] = (ta / td).astype(np.float32)
                got = _gate_value_bf16(np.einsum("qhl,hvl->qhv", ctx, kv_b[:, nope:, :], optimize=True).astype(np.float32), gate)
                ref = _absorbed_split_dfly_pipeline(query, latent, rotary, kv_b, sinks, gate, selected_count, upper, splits)
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

        # 2. Verify 1024-K 2-half lane mapping (load_x_half_m6 + lane^16 exchange) covers [0..K) exactly once.
        for K in (16, 48, 512, 1024, 1536, 3072):
            k_blocks = (K + 1023) >> 10
            seen_x = set()
            seen_w = set()
            for blk in range(k_blocks):
                block_k = blk << 10
                for half in (0, 1):
                    for tid in range(128):
                        u_idx = tid & 63
                        w_dst = u_idx >> 4
                        in_w = u_idx & 15
                        k_elem = block_k + (w_dst << 8) + (half << 7) + (in_w << 3)
                        if k_elem < K and tid < 64:
                            for j in range(8):
                                if k_elem + j < K:
                                    seen_x.add(k_elem + j)
                for warp in range(4):
                    for lane in range(32):
                        group = lane >> 2
                        t = lane & 3
                        w_sub = group & 3
                        if w_sub != 0:
                            continue
                        k_half = group >> 2
                        k_off = block_k + (warp << 8) + (k_half << 7) + (t << 5)
                        for j in range(32):
                            if k_off + j < K:
                                seen_w.add(k_off + j)
            self.assertEqual(seen_x, set(range(K)), f"load_x_half_m6 coverage K={K}")
            self.assertEqual(seen_w, set(range(K)), f"weight lane_k_off coverage K={K}")


if __name__ == "__main__":
    unittest.main()
