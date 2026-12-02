"""Offline exact replay of the pinned scalar and candidate projection."""

import ctypes as C
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from kernels.hy4_prefill_cuda.fixture import digest
from tools.test_hy4_mla_fidelity import Host as ScalarHost
from tools.test_hy4_mla_reference import select_groups
from .cases import (CANARY, CONTROL_SOURCES, GUARD_WORDS, POISON, SCALAR, adversarial,
                    adversarial_checks, padded, pin, word_check)


def canaries(raw):
    boundaries = np.concatenate((raw[:GUARD_WORDS], raw[-GUARD_WORDS:]))
    return word_check(boundaries, np.full_like(boundaries, CANARY))


def compile_host(root, directory, source, symbol, args):
    so = Path(directory)/(symbol+".so")
    subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp",
                    "-shared", "-fPIC", str(root/source), "-o", str(so)], check=True)
    fn = getattr(C.CDLL(str(so)), symbol)
    fn.argtypes = args
    fn.restype = None
    return fn


def host_report(root, work, cases):
    for src, expected in CONTROL_SOURCES.items():
        pin(root/src, expected)
    pin(root/"kernels/hy4_prefill_cuda/faithful_math.cuh",
        "12289d30a0bd7d8108a9e248a8a68d48ccb4526a06a88b6c7dc4a57dac4b1159")
    with TemporaryDirectory(prefix="host-", dir=work) as tmp:
        scalar = getattr(ScalarHost(tmp).lib, SCALAR)
        candidate = compile_host(root, tmp, "kernels/hy4_q1_expand_cuda/project_host.cpp",
                                 "hy4_q1_expand_kv_v1_host", scalar.argtypes)
        consume = compile_host(root, tmp, "kernels/hy4_prefill_cuda/direct_host.cpp", "attention",
                               [C.c_int]*3 + [C.c_void_p]*11)
        score = getattr(C.CDLL(str(Path(tmp)/"attention.so")), "scores")
        score.argtypes = [C.c_int]*2 + [C.c_void_p]*5
        score.restype = None
        report = {"cases": {}, "adversarial": {}}
        for case in cases:
            a, n, h, v = case.data, case.context, case.heads, case.visible
            x = a["kv"][case.slots]
            old, stride, pages, staged = case.physical()
            slots = case.slots
            physical_ids = (slots % 512 if pages is None else
                            pages[np.minimum(slots//64, len(pages)-1)]*stride+slots%64
                            if len(pages) else np.zeros_like(slots))
            actual_gather = staged[np.maximum(0, slots-case.past)].copy()
            previous = slots < case.past
            actual_gather[previous] = old[physical_ids[previous]]
            checks = {"physical_gather": word_check(actual_gather, x)}
            if pages is not None:
                scores = np.zeros((1, n//4), "f4")
                if case.past + len(staged) > 2048:
                    dots = np.zeros((1, 16, n//4), "f4")
                    inputs = a["iq"], a["head"], a["pooled"], dots, scores
                    score(n, n//4, *[word.ctypes.data for word in inputs])
                    checks["signed_index_scores"] = word_check(scores, a["scores"])
                selected = select_groups(scores, np.array([n-1]), 512)
                checks["selected_group_ids"] = word_check(selected, a["selected"])
            pair = {}
            for kind, fn in (("scalar", scalar), ("candidate", candidate)):
                out, check = project(fn, actual_gather, case.weights, n)
                pair[kind] = out
                full = np.zeros((n, h, 448), "u2")
                full[slots] = out
                qk, prob = (np.zeros((1, h, n), "u2") for _ in range(2))
                ungated, sigmoid, y = (np.empty_like(a["q"]) for _ in range(3))
                inputs = (slots, a["q"], a["kv"], full, a["sinks"], a["gate"], qk, prob, ungated, sigmoid, y)
                consume(n, h, v, *[word.ctypes.data for word in inputs])
                checks[kind] = dict(check, expansion=word_check(out, a["expansion"]),
                                    strict_q1=word_check(y, a["expected"]))
            checks["scalar_vs_candidate"] = word_check(pair["candidate"], pair["scalar"])
            report["cases"][case.name] = {"context": n, "heads": h, "visible": v,
                                          "inputs_sha256": digest(inputs_for_digest(case)), "checks": checks}
            print(case.name, all_passed(checks), flush=True)
        for n, h in ((1, 32), (17, 64), (33, 32)):
            x, w, probes = adversarial(n, h)
            want, scalar_checks = project(scalar, x, w, n)
            got, candidate_checks = project(candidate, x, w, n)
            report["adversarial"][f"{n}x{h}"] = dict(
                scalar=scalar_checks, candidate=candidate_checks, raw=word_check(got, want),
                scalar_probes=adversarial_checks(want, probes), candidate_probes=adversarial_checks(got, probes))
    report["passed"] = all_passed(report["cases"]) and all_passed(report["adversarial"])
    return report


def project(fn, x, w, context):
    n, h = len(x), len(w)
    tail = (16-n % 16) % 16 + 16
    output = padded((n+tail, h, 448))
    raw_x = padded(np.concatenate((x, np.full((tail, 576), POISON, "u2"))))
    raw_w = padded(w)
    fn(n, h, raw_x.ctypes.data+2*GUARD_WORDS, raw_w.ctypes.data+2*GUARD_WORDS,
       output.ctypes.data+2*GUARD_WORDS, context)
    live = output[GUARD_WORDS:GUARD_WORDS+n*h*448].reshape(n, h, 448)
    checks = {"guards": canaries(output),
              "tail": word_check(output[GUARD_WORDS+n*h*448:], np.full(tail*h*448+GUARD_WORDS, CANARY, "u2")),
              "gathered_input": word_check(raw_x, padded(np.concatenate((x, np.full((tail, 576), POISON, "u2"))))),
              "weight_input": word_check(raw_w, padded(w))}
    return live, checks


def inputs_for_digest(case):
    return {"w": case.weights, **{k: v for k, v in case.data.items() if k not in ("expected", "expansion")}}


def all_passed(checks):
    if "passed" in checks:
        return checks["passed"]
    return all(all_passed(v) for v in checks.values() if isinstance(v, dict))
