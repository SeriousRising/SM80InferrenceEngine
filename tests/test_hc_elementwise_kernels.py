"""Elementwise-only HC fusion against the legacy kernel sequence, on CPU or GPU."""

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


# SHA-256 of the golden rows' normed BF16 bytes. runtime/src/executor/mtp.rs asserts the same
# digest for the host norm, which ties the kernel, this NumPy model and the Rust code together.
MTP_NORM_GOLDEN_SHA256 = "07e77015091f3eb013b88c7d6b79738c9ba90cc59d011b86ba329753f8d32e83"
MTP_NORM_WIDTH = 10240
MTP_NORM_LANES = 1024
MTP_NORM_GOLDEN_ROWS = 32


def mtp_norm_golden_inputs():
    """32 rows of ordinary magnitudes (2^-9 to 2^6) and a weight, from integer arithmetic only."""
    index = np.arange(MTP_NORM_WIDTH, dtype=np.uint32)

    def bits(seed, exponent, spread):
        mixed = (index * np.uint32(40503) + np.uint32(seed)) ^ (index >> 3)
        return (
            (mixed & 0x8000) | ((exponent + (mixed >> 7) % spread) << 7) | (mixed & 0x7F)
        ).astype(np.uint16)

    rows = np.stack([bits(2971 * row, 0x76 + row % 8, 8) for row in range(MTP_NORM_GOLDEN_ROWS)])
    return rows, bits(977, 0x78, 4)


def mtp_hidden_norm_model(x_bits, weight_bits, eps=1e-6):
    """The host hidden norm (mtp.rs hidden_norm_scale + f32_to_bf16) for one row, in float32."""
    from test_head_kernels import bf16_bits, from_bf16

    f32 = np.float32
    x, weight = from_bf16(x_bits), from_bf16(weight_bits)
    lanes = np.zeros(MTP_NORM_LANES, f32)
    for chunk in (x * x).reshape(-1, MTP_NORM_LANES):
        lanes = lanes + chunk
    while lanes.size > 1:
        lanes = lanes[0::2] + lanes[1::2]
    mean = f32(f32(lanes[0] * f32(1.0 / MTP_NORM_WIDTH)) + f32(eps))
    scale = (np.int32(0x5F3759DF) - (mean.view(np.int32) >> 1)).view(f32)
    for _ in range(3):
        scale = f32(scale * f32(f32(1.5) - f32(f32(f32(f32(0.5) * mean) * scale) * scale)))
    return bf16_bits(f32(x * scale) * (f32(1.0) + weight))


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class HcElementwiseInterpreterTest(unittest.TestCase):
    def run_interpreter(self, *arguments):
        result = subprocess.run(
            [sys.executable, __file__, *arguments],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_fused_elementwise_matches_legacy_sequence(self):
        self.run_interpreter()

    def test_mtp_hidden_norm_matches_the_host_norm(self):
        output = self.run_interpreter("--mtp-norm")
        self.assertIn("PASS mtp_hidden_norm/golden ", output)
        for m in range(1, 81):
            self.assertIn(f"PASS mtp_hidden_norm/m{m} ", output)


def run_checks(gpu=False, mtp_norm=False):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs
    from test_head_kernels import Buffer, bf16_bits, from_bf16
    from test_qsa_kernels import grid, patch_interpreter_bf16_dot

    if not gpu:
        patch_interpreter_bf16_dot()

    specs = {spec.name: spec for spec in kernel_specs()}

    def launch(name, m, b, n, **arguments):
        spec = specs[name]
        if list(arguments) != list(spec.types):
            raise AssertionError(f"{name}: arguments {list(arguments)} != {list(spec.types)}")
        if not gpu:
            wrapped = [Buffer(value) if isinstance(value, np.ndarray) else value for value in arguments.values()]
            spec.function[grid(spec.grid, m, b, n)](*wrapped, **spec.constants)
            return
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        tensors = {key: device(value) if isinstance(value, np.ndarray) else value for key, value in arguments.items()}
        spec.function[grid(spec.grid, m, b, n)](
            *tensors.values(), **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages,
            **({} if spec.fp_fusion else {"enable_fp_fusion": False}),
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy()

    def check_close(label, actual, expected):
        np.testing.assert_allclose(from_bf16(actual), from_bf16(expected), rtol=3e-2, atol=3e-2, err_msg=label)

    def check_norm_steps(label, actual, expected):
        def ordered(bits):
            value = bits.astype(np.uint16).astype(np.int32)
            value = np.where(value & 0x7FFF == 0, 0, value)
            return np.where(value & 0x8000 != 0, 0x8000 - (value & 0x7FFF), 0x8000 + value)

        distance = np.abs(ordered(actual) - ordered(expected))
        assert np.max(distance) <= 2, f"{label}: {np.max(distance)} BF16 steps"

    def check_case(m, combine, down_n, seed):
        h, hc, r, splits = 2560, 4, 320, 16
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        streams = bits((m, hc, h), 0.1)
        block = bits((m, h), 0.1)
        injection = bits((m, hc), 0.2)
        has_pending = (np.arange(m, dtype=np.int32) % 2 == 0).astype(np.int32)
        norm = bits((hc, h), 0.1)
        down = bits((down_n, hc * h), 0.02)
        up = bits((hc * h, r), 0.02)

        combined = np.zeros_like(streams)
        if combine:
            launch(
                "hc_combine", m, m, 1, streams_ptr=streams, block_ptr=block,
                injection_ptr=injection, has_pending_ptr=has_pending, out_ptr=combined,
            )
        else:
            combined[...] = streams
        normed = np.zeros_like(streams)
        launch(
            "hc_gemma_rms_norm", m, m, 1, x_ptr=combined, weight_ptr=norm,
            out_ptr=normed, eps=1e-6,
        )
        projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=normed, w_ptr=down,
            out_ptr=projected, M=m, N=down_n, K=hc * h,
        )
        lowrank = projected[:, :r].copy()
        pending = projected[:, r:r + hc].copy() if down_n == 336 else np.zeros((m, hc), np.uint16)
        launch("hc_lowrank_silu", m, m, 1, x_ptr=lowrank, out_ptr=lowrank)
        gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=lowrank, w_ptr=up,
            out_ptr=gates, M=m, N=hc * h, K=r,
        )
        expected = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix", m, m, 1, normed_ptr=normed, gates_ptr=gates, out_ptr=expected)

        fused_combined = np.zeros_like(streams)
        stats = np.full((m, hc, splits), np.nan, dtype=np.float32)
        launch(
            "hc_combine_norm_partial", m, m, 1, streams_ptr=streams,
            block_ptr=block, injection_ptr=injection, has_pending_ptr=has_pending,
            combined_out_ptr=fused_combined, stats_out_ptr=stats, combine=int(combine),
        )
        assert np.isfinite(stats).all(), "unwritten RMS partial"
        if combine:
            np.testing.assert_array_equal(fused_combined, combined, "combined streams")
        fused_normed = np.zeros_like(streams)
        launch(
            "hc_combine_norm_finish", m, m, 1, x_ptr=combined, weight_ptr=norm,
            stats_ptr=stats, out_ptr=fused_normed, eps=1e-6,
        )
        fused_projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=fused_normed, w_ptr=down,
            out_ptr=fused_projected, M=m, N=down_n, K=hc * h,
        )
        fused_lowrank = np.full((m, r), 0x7E7E, dtype=np.uint16)
        fused_pending = np.full((m, hc), 0x7E7E, dtype=np.uint16)
        launch(
            "hc_down_epilogue", m, m, 1, x_ptr=fused_projected,
            lowrank_out_ptr=fused_lowrank, injection_out_ptr=fused_pending, down_n=down_n,
        )
        direct_lowrank = fused_projected[:, :r].copy()
        launch("hc_lowrank_silu", m, m, 1, x_ptr=direct_lowrank, out_ptr=direct_lowrank)
        np.testing.assert_array_equal(fused_lowrank, direct_lowrank, "down SiLU on identical input")
        if down_n == 336:
            np.testing.assert_array_equal(fused_pending, fused_projected[:, r:r + hc], "injection split")
        else:
            np.testing.assert_array_equal(fused_pending, np.full((m, hc), 0x7E7E, dtype=np.uint16))

        fused_gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=fused_lowrank, w_ptr=up,
            out_ptr=fused_gates, M=m, N=hc * h, K=r,
        )
        actual = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix_chunks", m, m, 1, normed_ptr=fused_normed, gates_ptr=fused_gates, out_ptr=actual)
        direct_output = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix", m, m, 1, normed_ptr=fused_normed, gates_ptr=fused_gates, out_ptr=direct_output)
        np.testing.assert_array_equal(actual, direct_output, "chunked gated mix on identical input")

        exact_combined = np.zeros_like(streams)
        if not combine:
            exact_combined[...] = combined
        exact_normed = np.zeros_like(streams)
        launch(
            "hc_combine_norm", m, m, 1,
            streams_ptr=streams if combine else combined, block_ptr=block,
            injection_ptr=injection, has_pending_ptr=has_pending, weight_ptr=norm,
            combined_out_ptr=exact_combined, normed_out_ptr=exact_normed,
            combine=int(combine), eps=1e-6,
        )
        exact_projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=exact_normed, w_ptr=down,
            out_ptr=exact_projected, M=m, N=down_n, K=hc * h,
        )
        exact_lowrank = np.full((m, r), 0x7E7E, dtype=np.uint16)
        exact_pending = np.full((m, hc), 0x7E7E, dtype=np.uint16)
        launch(
            "hc_down_epilogue", m, m, 1, x_ptr=exact_projected,
            lowrank_out_ptr=exact_lowrank, injection_out_ptr=exact_pending, down_n=down_n,
        )
        exact_gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=exact_lowrank, w_ptr=up,
            out_ptr=exact_gates, M=m, N=hc * h, K=r,
        )
        exact_output = np.zeros((m, h), np.uint16)
        launch(
            "hc_gated_mix_chunks", m, m, 1, normed_ptr=exact_normed,
            gates_ptr=exact_gates, out_ptr=exact_output,
        )
        for stage, exact, legacy in [
            ("combined", exact_combined, combined),
            ("normed", exact_normed, normed),
            ("projection", exact_projected, projected),
            ("lowrank", exact_lowrank, lowrank),
            ("gates", exact_gates, gates),
            ("output", exact_output, expected),
        ]:
            np.testing.assert_array_equal(exact, legacy, f"fused-exact {stage}")
        if down_n == 336:
            np.testing.assert_array_equal(exact_pending, pending, "fused-exact injection")

        label = f"hc_elementwise/m{m}/combine{int(combine)}/down{down_n}"
        check_norm_steps(label + " norm", fused_normed, normed)
        check_close(label + " projection", fused_projected, projected)
        check_close(label + " output", actual, expected)
        norm_error = np.max(np.abs(from_bf16(fused_normed) - from_bf16(normed)))
        projection_error = np.max(np.abs(from_bf16(fused_projected) - from_bf16(projected)))
        output_error = np.max(np.abs(from_bf16(actual) - from_bf16(expected)))
        print(
            f"PASS {label} max_norm={norm_error:.7g} "
            f"max_projection={projection_error:.7g} max_output={output_error:.7g} "
            "fused_exact=bit-identical",
            flush=True,
        )

    def check_mtp_hidden_norm():
        width = MTP_NORM_WIDTH
        assert specs["mtp_hidden_norm"].constants == {"W": width, "LANES": MTP_NORM_LANES}

        def run(x, weight, counts, firsts):
            """One launch for requests with `counts` rows whose source rows start at `firsts`."""
            m = sum(counts)
            token_request = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
            query_starts = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
            # Bytes past the request count are never read; 0xFF there would name source row 255.
            packed = sum(int(first) << (8 * index) for index, first in enumerate(firsts))
            packed |= (1 << 128) - (1 << (8 * len(counts)))
            before = x.copy()
            # One row more than the launch writes, to show it stays inside its rows.
            out = np.full((m + 1, width), 0x7E7E, dtype=np.uint16)
            launch(
                "mtp_hidden_norm", m, len(counts), 1, x_ptr=x, token_request_ptr=token_request,
                query_starts_ptr=query_starts, weight_ptr=weight, out_ptr=out,
                first_rows_lo=packed & (2**64 - 1), first_rows_hi=packed >> 64, eps=1e-6,
            )
            assert np.array_equal(x, before), "the norm wrote its source rows"
            assert np.all(out[m] == 0x7E7E), "the norm wrote past its rows"
            sources = np.concatenate([first + np.arange(count) for first, count in zip(firsts, counts)])
            return out[:m], sources

        def expect(label, out, x, weight, sources):
            with np.errstate(all="ignore"):
                expected = np.stack([mtp_hidden_norm_model(x[row], weight) for row in sources])
            # Integer comparison: equal floats with different bits, or NaN, would not pass.
            differing = int(np.count_nonzero(out.astype(np.int64) - expected.astype(np.int64)))
            assert differing == 0, f"{label}: {differing} BF16 values differ from the host norm"
            return expected

        golden, golden_weight = mtp_norm_golden_inputs()
        # Three requests whose source rows cover all 32 golden rows out of order.
        out, sources = run(golden, golden_weight, [5, 11, 16], [27, 16, 0])
        expect("golden", out, golden, golden_weight, sources)
        digest = hashlib.sha256(out[np.argsort(sources)].astype("<u2").tobytes()).hexdigest()
        assert digest == MTP_NORM_GOLDEN_SHA256, f"golden digest {digest}"
        print(f"PASS mtp_hidden_norm/golden sha256={digest}", flush=True)

        rng = np.random.default_rng(20261109)
        rows = 80
        # Row magnitudes from 1e-30 to 1e17 (squares stay finite), rows that mix magnitudes
        # within the row, and an all-zero row.
        magnitudes = np.float32(10.0) ** rng.uniform(-30, 17, size=(rows, 1)).astype(np.float32)
        values = rng.standard_normal((rows, width), dtype=np.float32) * magnitudes
        mixed = np.float32(10.0) ** rng.uniform(-30, 17, size=(8, width)).astype(np.float32)
        values[:8] = rng.standard_normal((8, width), dtype=np.float32) * mixed
        values[8] = 0
        x = bf16_bits(values)
        weight = bf16_bits(rng.standard_normal(width, dtype=np.float32) * 0.2)
        other_weight = bf16_bits(rng.standard_normal(width, dtype=np.float32) * 0.2)
        seen_requests = set()
        for m in range(1, rows + 1):
            # Split m rows over at most 16 requests: 1..5 rows each, and the sixteenth takes the rest.
            counts = []
            while sum(counts) < m:
                counts.append(min(int(rng.integers(1, 6)), m - sum(counts)))
                if len(counts) == 16:
                    counts[-1] = m - sum(counts[:-1])
            seen_requests.add(len(counts))
            firsts = [int(rng.integers(0, rows - count + 1)) for count in counts]
            out, sources = run(x, weight, counts, firsts)
            expected = expect(f"m{m}", out, x, weight, sources)
            assert np.count_nonzero(out != x[sources]) > 0.9 * np.count_nonzero(x[sources]), (
                f"m{m}: the output is the input"
            )
            with np.errstate(all="ignore"):
                wrong_weight = np.stack([mtp_hidden_norm_model(x[row], other_weight) for row in sources])
                shifted = np.stack([mtp_hidden_norm_model(x[(row + 1) % rows], weight) for row in sources])
            assert not np.array_equal(expected, wrong_weight), "the comparison cannot tell weights apart"
            assert not np.array_equal(expected, shifted), "the comparison cannot tell source rows apart"
            print(
                f"PASS mtp_hidden_norm/m{m} exact vs host norm requests={len(counts)} "
                f"sources={sorted(set(sources.tolist()))[:4]}...",
                flush=True,
            )
        assert max(seen_requests) > 8, "no launch read the high first-row scalar"

    if mtp_norm:
        check_mtp_hidden_norm()
        return

    for m in range(1, 6):
        check_case(m, True, 336, 20261102 + m)
    check_case(5, False, 336, 20261112)
    check_case(1, True, 320, 20261113)
    check_case(5, True, 320, 20261114)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
        run_checks(gpu=True, mtp_norm=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks(mtp_norm="--mtp-norm" in sys.argv)
    else:
        unittest.main()
