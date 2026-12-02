"""Desktop replay of the W12 and packed FP32/BF16 recurrences over sealed inputs."""
from argparse import ArgumentParser
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.hy4_prefill_cuda.reuse_consume_packed_gate import (Case, edge_cases, exact, signed_bytes)
from kernels.hy4_prefill_cuda.reuse_project_cyclic32 import short_cases


def built(tmp):
    path = Path(tmp) / "oracle.so"
    source = ROOT / "kernels/hy4_prefill_cuda"
    subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-fPIC",
                    "-shared", str(source/"reuse_host.cpp"), str(source/"reuse_consume_packed_host.cpp"),
                    "-o", str(path)], check=True)
    lib = C.CDLL(str(path))
    lib.packed_row.argtypes = [C.c_int]*3 + [C.c_void_p]*4 + [C.c_float] + [C.c_void_p]*6
    lib.consume_compact.argtypes = [C.c_int]*9 + [C.c_void_p]*12
    lib.packed_logit_probe.argtypes = [C.c_void_p]*4
    for fn in (lib.packed_row, lib.consume_compact, lib.packed_logit_probe):
        fn.restype = None
    return lib


def ptr(*arrays):
    if not all(a.flags.c_contiguous for a in arrays):
        raise ValueError("oracle requires contiguous arrays")
    return tuple(C.c_void_p(a.ctypes.data) for a in arrays)


def host_case(lib, case, frozen):
    rows, heads, _ = case.q.shape
    keys = ("scaled", "probability", "ungated", "sigmoid", "gated")
    out = {key: np.zeros((rows, heads, case.context) if i < 2 else case.q.shape, "u2")
           for i, key in enumerate(keys)}
    checked = dict.fromkeys(keys, 0)
    checked_fp32 = 0
    probe = np.empty(4, "f4")
    for slab in case.slabs():
        for h0 in range(0, heads, slab.stripe):
            h1 = min(heads, h0+slab.stripe)
            stripe = h1-h0
            e = np.ascontiguousarray(case.expansion(slab.slots, slice(h0, h1)))
            oracle = [np.zeros((slab.count, stripe, size), "u2")
                      for size in (slab.stride, slab.stride, 256, 256, 256)]
            lib.consume_compact(slab.first, slab.count, case.past, case.context, heads, h0, stripe,
                                slab.stride, len(slab.slots),
                                *ptr(slab.slots, slab.compact, case.q, case.kv, e, case.sinks, case.gate,
                                     *oracle))
            for i, indices in enumerate(slab.compact):
                live = indices[indices >= 0]
                pos = slab.slots[live]
                rotary = case.kv[pos]
                row = slab.first+i
                for h in range(h0, h1):
                    projected = e[h-h0, live]
                    k = (row+h) % len(pos)
                    lib.packed_logit_probe(*ptr(case.q[row, h], rotary[k], projected[k], probe))
                    exact(probe[::2].view("u4"), probe[1::2].view("u4"), f"{case.label}/{row}/{h}/FP32 QK")
                    checked_fp32 += 2
                    result = [np.empty(size, "u2") for size in (len(pos), len(pos), 256, 256, 256)]
                    lib.packed_row(case.selected is not None, len(pos), case.context,
                                   *ptr(pos, case.q[row, h], rotary, projected), case.sinks[h],
                                   *ptr(case.gate[row, h], *result))
                    for j, (key, data) in enumerate(zip(keys, result, strict=True)):
                        where = pos if j < 2 else slice(None)
                        exact(data, oracle[j][i, h-h0, :len(data)], f"{case.label}/{row}/{h}/{key}")
                        out[key][row, h, where] = data
                        checked[key] += len(data)
    if frozen is not None:
        for key in keys:
            exact(out[key], case.expected if key == "gated" else frozen[key], f"{case.label}/frozen/{key}")
    return dict(case=case.label, checked_live_words=checked, checked_fp32_qk_words=checked_fp32,
                output_sha256={key: signed_bytes(out[key]) for key in keys}, frozen=frozen is not None)


def exceptional(lib, case):
    samples = []
    for row, head, key in ((len(case.q)-1, 0, case.context-1), (0, 1, case.past)):
        got = np.empty(4, "f4")
        e = np.ascontiguousarray(case.expansion(np.array([key]), slice(head, head+1)))[0, 0]
        lib.packed_logit_probe(*ptr(case.q[row, head], case.kv[key], e, got))
        expected = np.isposinf if head == 0 else np.isnan
        if not expected(got).all():
            raise ValueError(f"exceptional QK classification mismatch: {got}")
        samples.append(got.view("u4").tolist())
    return dict(case=case.label, exceptional_qk_raw_words=samples,
                scope="Raw and BF16-rounded FP32 QK overflow/NaN. CUDA traces cover normalization and PV.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = built(tmp)
        for label, a, frozen, past, selected, _ in short_cases(args.bundle):
            def expansion(slots, heads):
                return frozen["expansion"][slots, heads].transpose(1, 0, 2)

            case = Case(label, past, a["q"], a["gate"], a["sinks"], a["kv"], selected,
                        a["expected"], expansion=expansion)
            results.append(host_case(lib, case, frozen))
        for case in edge_cases():
            results.append(exceptional(lib, case) if case.label.endswith("overflow") else host_case(lib, case, None))
    print(json.dumps(dict(passed=True, device_executed=False, cases=results), indent=2))


if __name__ == "__main__":
    main()
