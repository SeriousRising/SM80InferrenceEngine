"""CPU comparison of the scalar, W8, reusable-KV and direct-Q1 attention releases."""
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from kernels.hy4_mla_cuda.dense_fixture import CASES, FIXTURE_SHA256, FORMAT
from kernels.hy4_mla_cuda.dense_observe import compile_trace
from kernels.hy4_prefill_cuda.direct_fixture import Host as DirectHost
from kernels.hy4_prefill_cuda.faithful_suite import read_group, sha
from kernels.hy4_prefill_cuda.fixture import digest, metrics
from kernels.hy4_prefill_cuda.reuse_cpu import Cpu as ReuseHost, run_case as reuse_case
from tools._cuda_test_common import f32_to_bf16_bits_np
from tools.test_hy4_mla_fidelity import Host as OrderedHost


SOURCE = Path(__file__).parent
PREFILL = SOURCE.parent / "hy4_prefill_cuda"
STAGES = ("scaled", "probability", "ungated", "sigmoid", "gated")
CONTROL_SOURCES = {
    SOURCE/"fidelity.cuh": "02e639a7fa7caf61dd358e3e0368013fafc6792e7451dd732666f95b88666fe0",
    SOURCE/"fidelity_host.cpp": "650d67d3f53e87c6e8a2641dfde3739f453de785da131f33e773133a4caa76d0",
    PREFILL/"faithful_math.cuh": "12289d30a0bd7d8108a9e248a8a68d48ccb4526a06a88b6c7dc4a57dac4b1159",
    PREFILL/"faithful_host.cpp": "2c84f76f49c9bd0bd257e0215c07da0926f70e57cf8b0c66e20a82121e65cffe",
    PREFILL/"chat_scalar_trace.cpp": "077c11bc7b23af5476f15a305ec2d8ac1260c05642f749c396424501c7b07b72",
    PREFILL/"direct_host.cpp": "2a9534c7a2ac68cd796d3e7db904dd9215a6b28153ba3c727c042e1726973bde",
    PREFILL/"reuse_math.cuh": "3048790fa600ec190970f2d5188b6b848d9a7f77979445670b2bf0145a5bc6ed",
    PREFILL/"reuse_host.cpp": "dcf74f8dd8b2f30e694f340b6f39116c2df7c1e8ffd2917ef7d156d19a43ff4f",
}
REFERENCE_CUBINS = {
    "scalar": "ece36336ef8e9aa64d251ac3408a02bf6a1665f917b2f47c2cfec36cdd4dc03f",
    "w8": "d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f",
    "reuse": "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d",
    "strict_q1": "11fe50d2e78b7f6762870d4d35c6319cd473141010eea92c57b668d04e6e6301",
}


def compact(m):
    keys = ("elements", "dtype", "bit_mismatches", "max_ordered_ulp", "over_1ulp",
            "unexpected_nonfinite_or_mask", "first_bit_mismatch", "worst_index",
            "worst_actual_bits", "worst_expected_bits")
    return dict(bit_exact=m["bit_mismatches"] == m["unexpected_nonfinite_or_mask"] == 0,
                **{k: m[k] for k in keys})


def check(got, expected):
    return compact(metrics(got, expected))


def call(fn, dims, *arrays):
    if any(a is not None and not a.flags.c_contiguous for a in arrays):
        raise ValueError("expected contiguous operator inputs")
    fn(*dims, *(0 if a is None else a.ctypes.data for a in arrays))


def buffers(rows, heads, context):
    scores = np.zeros((rows, heads, context), "u2")
    shape = (rows, heads, 256)
    return dict(scaled=scores, probability=np.zeros_like(scores),
                **{k: np.empty(shape, "u2") for k in ("ungated", "sigmoid", "gated")})


def observe(fn, dims, inputs, outputs, mass):
    shadow = [np.zeros_like(value) for value in outputs]
    call(fn, dims, *inputs, *shadow, mass)
    if any(not np.array_equal(value, traced) for value, traced in zip(outputs, shadow, strict=True)):
        raise ValueError("observing FP32 mass changed a BF16 host output")


class ReuseObservation:
    """Run the original compact projector/consumer and observe the same physical tile arguments."""
    def __init__(self, host, shape):
        self.host = host
        self.mass = np.zeros(shape, "f4")

    def call(self, symbol, dims, *arrays):
        self.host.tiled.call(symbol, dims, *arrays)
        if symbol == "consume_compact":
            observe(self.host.watched.watch_reuse, dims, arrays[:-5], arrays[-5:], self.mass)


class Replay:
    def __init__(self, tmp):
        self.ordered = OrderedHost(tmp)
        self.tiled = ReuseHost(tmp)
        self.direct = DirectHost(tmp)
        self.watched = compile_trace(tmp)
        lib = Path(tmp) / "diagnostics.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
                        "-fPIC", "-shared", str(PREFILL/"chat_scalar_trace.cpp"), "-o", str(lib)], check=True)
        self.trace = C.CDLL(str(lib))
        for fn, dims, pointers in ((self.trace.trace_ordered, 2, 12), (self.tiled.lib.expansion, 2, 4),
                                   (self.tiled.lib.attention, 3, 11)):
            fn.argtypes = [C.c_int] * dims + [C.c_void_p] * pointers
            fn.restype = None

    def expansion(self, kv, weight):
        n, heads = len(kv), len(weight)
        e = np.empty((n, heads, 448), "u2")
        self.ordered.lib.hy4_fidelity_expand_kv(n, heads, kv.ctypes.data, weight.ctypes.data, e.ctypes.data, n)
        return e

    def scalar(self, a, expanded, scores=None, probabilities=None):
        rows, heads, _ = a["q"].shape
        out = buffers(rows, heads, rows)
        inputs = (a["q"], a["kv"], expanded, a["sinks"], a["gate"], scores, probabilities)
        call(self.trace.trace_ordered, (rows, heads), *inputs, *out.values())
        mass = np.zeros((rows, heads, rows+1), "f4")
        if probabilities is None:
            release = np.empty_like(a["q"])
            for i in range(rows):
                self.ordered.lib.hy4_fidelity_eager(1, heads, a["q"][i].ctypes.data, a["kv"].ctypes.data,
                    expanded.ctypes.data, a["sinks"].ctypes.data, a["gate"][i].ctypes.data,
                    release[i].ctypes.data, i+1, rows, rows)
            if not np.array_equal(release, out["gated"]):
                raise ValueError("instrumented scalar output differs from the original host entry")
            observe(self.watched.trace_ordered, (rows, heads), inputs, list(out.values()), mass)
        return out, mass

    def w8(self, a, mask):
        rows, heads, _ = a["q"].shape
        e = np.empty((rows, heads, 448), "u2")
        transpose = np.ascontiguousarray(a["w"].reshape(-1, 512).T)
        self.tiled.call("expansion", (rows, heads), a["kv"], a["w"], transpose, e)
        out = buffers(rows, heads, rows)
        inputs = (a["q"], a["kv"], e, mask, a["sinks"], a["gate"])
        self.tiled.call("attention", (rows, rows, heads), *inputs, *out.values())
        mass = np.zeros((rows, heads, rows+1), "f4")
        observe(self.watched.watch_w8, (rows, rows, heads), inputs, list(out.values()), mass)
        return out, e, mass

    def raw_qk(self, a, e):
        # Causal launches skip inaccessible keys. Evaluate the shared ordered logit
        # on all key columns separately using the original W8 host entry.
        rows, heads, _ = a["q"].shape
        out = buffers(rows, heads, rows)
        all_keys = np.ones((rows, rows), "u1")
        self.tiled.call("attention", (rows, rows, heads), a["q"], a["kv"], e, all_keys, a["sinks"], a["gate"], *out.values())
        return out["scaled"]

    def direct_queries(self, a, scalar_e, full_e, ref):
        rows, heads, _ = a["q"].shape
        got = buffers(rows, heads, rows)
        mass = np.zeros((rows, heads, rows+1), "f4")
        expansion_checks = []
        slots = np.arange(rows, dtype="i4")
        for r in range(rows):
            n = r + 1
            # The ordered release selects its GEMV reduction only at context 1.
            e = self.expansion(a["kv"][:1], a["w"]) if n == 1 else scalar_e[:n]
            lo, hi = ref["expansion_offsets"][r:r+2]
            reference_e = full_e[:n].copy()
            reference_e.flat[ref["expansion_indices"][lo:hi]] = ref["expansion_words"][lo:hi]
            expansion_checks.append(check(e, reference_e))
            out = buffers(1, heads, n)
            inputs = (slots[:n], a["q"][r], a["kv"][:n], e, a["sinks"], a["gate"][r])
            call(self.direct.dll.attention, (n, heads, n), *inputs, *out.values())
            fp32 = np.empty((1, heads, n+1), "f4")
            observe(self.watched.watch_direct, (n, heads, n), inputs, list(out.values()), fp32)
            if not np.array_equal(f32_to_bf16_bits_np(fp32[..., :-1]), out["probability"]):
                raise ValueError(f"direct Q1 FP32 diagnostic differs from the original BF16 stages at row {r}")
            mass[r, :, :n], mass[r, :, -1] = fp32[0, :, :-1], fp32[0, :, -1]
            for k in ("scaled", "probability"):
                got[k][r, :, :n] = out[k][0]
            for k in ("ungated", "sigmoid", "gated"):
                got[k][r] = out[k][0]
        checks = {k: check(v, ref[k]) for k, v in got.items()}
        checks["fp32_probability_with_sink"] = check(mass, ref["softmax_with_sink"])
        return dict(bit_exact=all(c["bit_exact"] for c in [*checks.values(), *expansion_checks]),
                    stages=checks, expansion_by_context=expansion_checks)


def full_checks(host, a, out, e, mass, mask, truth, diagnostics):
    raw = host.raw_qk(a, e)
    visible_scores = np.where(mask[:, None, :].astype(bool), raw, np.uint16(0))
    if not np.array_equal(visible_scores, out["scaled"]) or not np.array_equal(f32_to_bf16_bits_np(mass[..., :-1]), out["probability"]):
        raise ValueError("replayed FP32 diagnostic does not reproduce the original BF16 stages")
    checks = {k: check(v, truth[k]) for k, v in out.items()}
    checks["expansion"] = check(e, truth["expansion"])
    checks["all_qk_before_mask"] = check(raw, diagnostics["scaled"])
    checks["fp32_probability_with_sink"] = check(mass, diagnostics["softmax_with_sink"])
    return dict(bit_exact=all(c["bit_exact"] for c in checks.values()), stages=checks)


def compare(host, a, truth, diag, direct):
    n = len(a["q"])
    mask = np.unpackbits(a["pinned_mask"], axis=1, count=n, bitorder="little")
    if not np.array_equal(mask, np.tri(n, dtype="u1")):
        raise ValueError("expected the causal mask from the complete prefill")
    expected_masked = np.where(mask[:, None, :].astype(bool), diag["scaled"], np.uint16(0xff80))
    if not np.array_equal(expected_masked, diag["masked"]):
        raise ValueError("the full pre-mask and masked observations do not agree")
    truth["gated"] = a["expected"]
    scalar_e = host.expansion(a["kv"], a["w"])
    scalar_out, scalar_mass = host.scalar(a, scalar_e)
    scalar = full_checks(host, a, scalar_out, scalar_e, scalar_mass, mask, truth, diag)
    given_p, _ = host.scalar(a, truth["expansion"], truth["scaled"], truth["probability"])
    scalar["given_pinned_probabilities"] = {k: check(given_p[k], truth[k]) for k in ("ungated", "gated")}
    tiled, tiled_e, tiled_mass = host.w8(a, mask)
    w8 = full_checks(host, a, tiled, tiled_e, tiled_mass, mask, truth, diag)
    observed_reuse = ReuseObservation(host, tiled_mass.shape)
    reuse = reuse_case(observed_reuse, a, truth)
    reuse_checks = {k: compact(reuse["checks"][k]) for k in STAGES}
    reuse_checks["fp32_probability_with_sink"] = check(observed_reuse.mass, diag["softmax_with_sink"])
    reuse_report = dict(bit_exact=bool(reuse["passed"] and all(c["bit_exact"] for c in reuse_checks.values())),
                        stages=reuse_checks, batches=reuse["batches"],
                        expansion_stripes=[compact(c) for c in reuse["expansion_stripes"]])
    return dict(scalar=scalar, w8=w8, reuse=reuse_report, strict_q1=host.direct_queries(a, scalar_e, truth["expansion"], direct),
                direct_reference_vs_full_prefill={k: check(direct[k], truth[k]) for k in STAGES})


def replay(fixture, expected_sha):
    if expected_sha != FIXTURE_SHA256 or sha(fixture) != expected_sha:
        raise ValueError("fixture digest differs from the detached SHA-256")
    for source, pin in CONTROL_SOURCES.items():
        if sha(source) != pin:
            raise ValueError(f"control source changed: {source}")
    report = dict(device_executed=False, fixture_sha256=expected_sha, cases={}, reference_cubins_sha256=REFERENCE_CUBINS,
                  host_sources_sha256={p.name: pin for p, pin in CONTROL_SOURCES.items()},
                  instrumentation_sha256=sha(SOURCE/"dense_observe.py"))
    with np.load(fixture, allow_pickle=False) as archive, tempfile.TemporaryDirectory() as tmp:
        meta = json.loads(archive["metadata"].item())
        if meta["format"] != FORMAT or set(meta["source"]) != set(CASES):
            raise ValueError("expected all three authenticated prefill inputs")
        host = Replay(tmp)
        for name, (_, _, _, source_pin) in CASES.items():
            if meta["source"][name]["file_sha256"] != source_pin:
                raise ValueError(f"source pin differs for {name}")
            inputs = []
            for key, prefix in (("payload", "operands"), ("stage", "stages"), ("diagnostics", "diagnostics"), ("direct", "direct")):
                data = read_group(archive, f"{name}/{prefix}/")
                if digest(data) != meta[key + "_sha256"][name]:
                    raise ValueError(f"incomplete or changed {prefix} for {name}")
                inputs.append(data)
            c = compare(host, *inputs)
            report["cases"][name] = c
            print(name, {k: c[k]["bit_exact"] for k in ("scalar", "w8", "reuse", "strict_q1")},
                  file=sys.stderr, flush=True)
    for mode in ("scalar", "w8", "reuse", "strict_q1"):
        report[mode + "_bit_exact"] = all(c[mode]["bit_exact"] for c in report["cases"].values())
    report["passed"] = all(report[k+"_bit_exact"] for k in ("w8", "reuse", "strict_q1"))
    return report
