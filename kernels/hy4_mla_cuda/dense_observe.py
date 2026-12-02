"""Capture the FP32 operand of the actual BF16 probability cast in each CPU control."""
import ctypes as C
from pathlib import Path
import subprocess

SOURCE = Path(__file__).parent
PREFILL = SOURCE.parent / "hy4_prefill_cuda"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected a unique host instrumentation site: {old}")
    return source.replace(old, new)


def compile_trace(directory):
    """Keep release sources intact. Each watched entry has one extra FP32 output pointer."""
    tmp = Path(directory)
    header = (SOURCE / "fidelity.cuh").read_text()
    header = replace_once(header, "void probabilities(float* s, int n, float sink)",
                          "void probabilities(float* s, int n, float sink, float* mass, int context)")
    inv = "float inv = 1.f / add(den,expf(sink-peak));"
    header = replace_once(header, inv, inv + "\n    mass[context] = mul(expf(sink-peak),inv);")
    header = replace_once(header, "fp(bf(mul(s[i],inv)))", "fp(bf(mass[i] = mul(s[i],inv)))")
    (tmp / "watched_fidelity.cuh").write_text(header)
    scalar = (PREFILL / "chat_scalar_trace.cpp").read_text()
    scalar = replace_once(scalar, "../hy4_mla_cuda/fidelity.cuh", "watched_fidelity.cuh")
    scalar = replace_once(scalar, "bits* gated) {", "bits* gated, float* mass) {")
    scalar = replace_once(scalar, "probabilities(s.data(), row + 1, sinks[head]);",
                          "probabilities(s.data(), row + 1, sinks[head], mass + index*(rows+1), rows);")
    (tmp / "watched_scalar.cpp").write_text(scalar)

    # Absolute coordinates preserve masked zeros and the true sink column, including
    # when the reusable consumer processes the 36-row ticket as two query tiles.
    sources = {"w8": ("faithful_host.cpp", "attention", "row*(n+1)", "n", "t",
                      "float inv = inverse(lanes[0]);", "mul(shifted_exp(fp(s[t]),peak),inv)"),
               "reuse": ("reuse_host.cpp", "consume_compact", "(size_t(row)*heads+h)*(context+1)",
                         "context", "abs[t]", "float inv = probability_inverse(lanes,context);", "mul(s[t],inv)"),
               "direct": ("direct_host.cpp", "attention", "size_t(h)*(n+1)", "n", "t",
                          "float inv=inverse(lanes[0]);", "mul(shifted_exp(fp(s[t]),peak),inv)")}
    for mode, (file, entry, offset, context, key, inverse, expression) in sources.items():
        source = (PREFILL / file).read_text()
        source = replace_once(source, 'extern "C" void ' + entry + '(', 'extern "C" void watch_' + mode + '(')
        source = replace_once(source, "bits* gated) {", "bits* gated, float* mass) {")
        source = replace_once(source, inverse, inverse +
                              f"\n        float* observed = mass + {offset};\n" +
                              f"        observed[{context}] = mul(shifted_exp(sinks[h],peak),inv);")
        source = replace_once(source, "bf(" + expression + ")", f"bf(observed[{key}] = {expression})")
        (tmp / f"watched_{mode}.cpp").write_text(source)
    lib = tmp / "watched.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off",
                    "-fopenmp", "-fPIC", "-shared", "-I", str(PREFILL),
                    *map(str, sorted(tmp.glob("watched_*.cpp"))), "-o", str(lib)], check=True)
    dll = C.CDLL(str(lib))
    for name, dims, ptrs in (("trace_ordered", 2, 13), ("watch_w8", 3, 12),
                             ("watch_reuse", 9, 13), ("watch_direct", 3, 12)):
        fn = getattr(dll, name)
        fn.argtypes = [C.c_int] * dims + [C.c_void_p] * ptrs
        fn.restype = None
    return dll
