"""Compare the frozen W8 scorer and selector with the isolated SM80 candidate."""

from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as C
from dataclasses import dataclass
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
DEPTHS = (14000, 244000, 1048540)
GPU_UUIDS = ("a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8")
SCALE = np.float32(0.02209708691207961)
HEADS, WIDTH, PAGE, BUDGET = 16, 128, 16, 512


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def verify(root):
    pins = json.loads((root / "manifest.json").read_text())
    for name, digest in pins["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"frozen file failed SHA-256: {name}")
    return pins["provenance"]


def bf16(values):
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((words + 0x7fff + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


@dataclass
class Case:
    name: str
    past: int
    query: np.ndarray
    weights: np.ndarray
    pooled: np.ndarray
    scores: np.ndarray | None = None
    dots: np.ndarray | None = None
    ids: np.ndarray | None = None

    @property
    def rows(self):
        return len(self.query)

    @property
    def groups(self):
        return len(self.pooled)

    @property
    def own(self):
        return (self.past + np.arange(self.rows)) // 4

    @property
    def live(self):
        return np.arange(self.groups) < self.own[:, None]


def selected_ids(scores, own):
    out = np.full((len(own), BUDGET), -1, dtype=np.int32)
    for row, stop in enumerate(own):
        if stop < BUDGET:
            top = np.arange(stop)
        else:
            top = np.sort(np.argsort(-scores[row, :stop], kind="stable")[:BUDGET - 1])
        out[row, :len(top)] = top
        out[row, len(top)] = stop
    return out


def ordered_cpu(case):
    """Replay separate FP32 multiply/add steps and the pinned SGEMV peel."""
    query, pooled, weights = map(fp32, (case.query, case.pooled, case.weights))
    dots = np.zeros((case.rows, HEADS, case.groups), dtype=np.float32)
    for k in range(WIDTH):
        product = query[:, :, k, None] * pooled[None, :, k]
        np.add(dots, product, out=dots)
    products = np.fmax(dots, np.float32(0)) * (weights * SCALE)[:, :, None]
    scores = np.zeros((case.rows, case.groups), dtype=np.float32)
    for row in range(case.rows):
        peel = (-row * case.groups) % 4
        for h in range(HEADS):
            if h % 8 < 4:
                scores[row] += products[row, h]
            else:
                scores[row, peel:] += products[row, h, peel:]
                if h % 4 == 0:
                    four = products[row, h, :peel].copy()
                else:
                    four += products[row, h, :peel]
                if h % 4 == 3:
                    scores[row, :peel] += four
    scores[~case.live] = -np.inf
    dots = np.where(case.live[:, None], dots, np.float32(0))
    return scores, dots


def frozen_cases(root):
    with np.load(root / "fixture.npz", allow_pickle=False) as fixture:
        for name, past in (("dsa_threshold", 2045), ("dsa_paged", 4093),
                           ("dsa_trained_index", 2111), ("trained_l0_sparse", 2111)):
            prefix = name + "/operands/"
            query, weights, pooled, scores, ids = (
                fixture[prefix + key] for key in ("iq", "head", "pooled", "scores", "selected"))
            yield Case(name, past, query, weights, pooled, scores,
                       fixture[name + "/stages/raw_dots"], ids)


def plain_case(name, past, rows):
    groups = (past + rows) // 4
    return Case(name, past, np.zeros((rows, HEADS, WIDTH), np.uint16),
                np.zeros((rows, HEADS), np.uint16), np.zeros((groups, WIDTH), np.uint16))


def edges():
    case = plain_case("masked_and_empty_history", 1, 3)
    case.query.fill(0x7fc1)
    case.pooled.fill(0x7f80)
    yield case, 0
    case = plain_case("ordered_cancel_ties_exponent_limits", 2043, 11)
    case.query[:, :, :3] = bf16([1, 1, 1])
    case.pooled[:, :3] = bf16([1, 2**-24, -1])
    case.pooled[::3, 2] = bf16(np.float32(-1) + np.float32(2**-8))
    case.query[:, :, 3:6] = bf16([2**-55, 2**55, -0.0])
    case.pooled[:, 3:6] = bf16([2**-55, 2**-55, -0.0])
    case.weights[:] = bf16([1, -1, 2**-20, -0.0] * 4)
    yield case, 1
    case = plain_case("exceptional_bf16_words", 2043, 11)
    exceptional = np.array([0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x3f80, 0x7f7f,
                            0xff7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 0x8000, 0, 0x3f00], np.uint16)
    # Separate heads keep NaN and overflow from hiding finite subnormal inputs.
    case.query[:, :, 0] = exceptional
    case.pooled[:, 0] = bf16(2.0**64)
    case.pooled[::17, 0] = 0
    case.weights.fill(bf16(1))
    yield case, 2
    case = plain_case("exceptional_pooled_keys", 2043, 11)
    case.query[:, :, 0] = bf16(2.0**64)
    case.pooled[:, 0] = np.resize(exceptional, case.groups)
    case.weights.fill(bf16(1))
    case.weights[-1, :3] = [0x7fc1, 0x7f80, 0xff80]
    yield case, 2
    case = plain_case("finite_fallback_subnormal_product", 124, 9)
    case.query[:, 0, :2] = bf16([2**-74, 2**-74])
    case.query[:, 1, 2] = bf16(1)
    case.pooled[:, :3] = bf16([2**-75, 2**-76, 2**-100])
    case.weights[:, :2] = bf16([1, 1])
    yield case, 2
    # Only the pooled key is exceptional. The adjacent tile can take the FMA path.
    case = plain_case("pooled_key_only_underflow", 252, 4)
    case.query[:, 0, :2] = bf16([2**-55, 2**-55])
    case.pooled[31, :2] = bf16([2**-94, 2**-95])
    case.weights[:, 0] = bf16(1)
    yield case, 2
    case = plain_case("single_row_no_staged_keys", 4096, 1)
    case.query[:, :, 0] = bf16(1)
    case.pooled[:, 0] = bf16(-2)
    case.weights[:, 0] = bf16(-1)
    yield case, 1


def long_case(depth, shape, pattern):
    rows = (depth % 64 or 64) if shape == "tail" else 64
    past = depth - rows if shape == "tail" else min(depth // 64 * 64, 1048576 - 64)
    case = plain_case(f"{depth}_{shape}_{pattern}", past, rows)
    group = np.arange(case.groups, dtype=np.int32)
    values = ((group * 19 + group // 32) % 63 + 1).astype(np.float32)
    bucket = group % 32 if pattern == "spread" else np.zeros_like(group)
    dims = np.arange(rows) % 32 if pattern == "spread" else np.zeros(rows, dtype=int)
    case.query[np.arange(rows), 0, dims] = bf16(1)
    case.weights[:, 0] = bf16(1)
    case.pooled[group, bucket] = bf16(values)
    case.scores = np.where(bucket[None, :] == dims[:, None], values, np.float32(0)) * SCALE
    case.scores[~case.live] = -np.inf
    case.ids = selected_ids(case.scores, case.own)
    return case


def report_words(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("incompatible comparison buffers")
    if actual.dtype != np.float32:
        different = actual.ravel() != expected.ravel()
        mismatch = None
        if different.any():
            i = int(np.argmax(different))
            mismatch = dict(flat_index=i, actual=int(actual.flat[i]), expected=int(expected.flat[i]))
        return dict(elements=actual.size, bit_mismatches=int(different.sum()), first_mismatch=mismatch)
    metrics = dict(elements=actual.size, bit_mismatches=0, finite=0, finite_bit_mismatches=0,
                   max_abs_finite=0., max_finite_ulp=0, near_zero_finite=0,
                   near_zero_bit_mismatches=0, nonfinite_class_mismatches=0, first_mismatch=None)
    for start in range(0, actual.size, 1 << 18):
        a = actual.ravel()[start:start + (1 << 18)]
        b = expected.ravel()[start:start + (1 << 18)]
        av, bv = a.view(np.uint32), b.view(np.uint32)
        different = av != bv
        metrics["bit_mismatches"] += int(different.sum())
        if different.any() and metrics["first_mismatch"] is None:
            i = int(np.argmax(different))
            metrics["first_mismatch"] = dict(flat_index=start + i, actual=f"{av[i]:08x}",
                                             expected=f"{bv[i]:08x}")
        finite = np.isfinite(a) & np.isfinite(b)
        metrics["finite"] += int(finite.sum())
        metrics["finite_bit_mismatches"] += int((different & finite).sum())
        near_zero = finite & (np.abs(b) <= 2**-10)
        metrics["near_zero_finite"] += int(near_zero.sum())
        metrics["near_zero_bit_mismatches"] += int((different & near_zero).sum())
        metrics["nonfinite_class_mismatches"] += int(np.count_nonzero(
            (np.isnan(a) != np.isnan(b)) | (np.isposinf(a) != np.isposinf(b))
            | (np.isneginf(a) != np.isneginf(b))))
        if (finite & different).any():
            x, y = a[finite & different], b[finite & different]
            metrics["max_abs_finite"] = max(metrics["max_abs_finite"],
                                            float(np.abs(x.astype(np.float64) - y).max()))
            def ordinals(v):
                bits = v.view(np.uint32).astype(np.int64)
                return np.where(bits & (1 << 31), (1 << 31) - (bits & 0x7fffffff), (1 << 31) + bits)
            metrics["max_finite_ulp"] = max(metrics["max_finite_ulp"],
                                            int(np.abs(ordinals(x) - ordinals(y)).max()))
    return metrics


def physical_pages(case, ordinal, *, rotate=True):
    """Use a rotated history for parity and W21's reversed arena for timings."""
    old = case.past // 4
    count = (old + PAGE - 1) // PAGE
    logical = np.full((count, PAGE, WIDTH), 0x7fc1, dtype=np.uint16)
    logical.reshape(-1, WIDTH)[:old] = case.pooled[:old]
    origin = count // 3 if rotate else count - 1
    pages = (origin - np.arange(count, dtype=np.int32)) % max(count, 1)
    physical = np.empty_like(logical)
    physical[pages] = logical
    # Rank 0 owns seven indexed layers and rank 1 owns five in W21.
    return pages, physical, PAGE * (7, 5)[ordinal]


def check_geometry(case, ordinal):
    if case.groups != (case.past + case.rows) // 4:
        raise ValueError("case group count differs from the scorer ABI")
    pages, physical, stride = physical_pages(case, ordinal)
    old = case.past // 4
    for group in {0, old - 1, old // 2, PAGE - 1, PAGE}:
        if 0 <= group < old:
            np.testing.assert_array_equal(physical[pages[group // PAGE], group % PAGE], case.pooled[group])
    if len(pages) and stride < PAGE:
        raise ValueError("physical pages overlap")
    return stride


def fma_eligible(words):
    positive = words & 0x7fff
    exponent = positive >> 7
    return bool(np.all((positive == 0) | ((exponent >= 72) & (exponent <= 182))))


def expected_paths(case):
    out = np.zeros(((case.rows + 3) // 4, (case.groups + 31) // 32), dtype=np.uint32)
    for row in range(len(out)):
        last = case.own[min(row * 4 + 3, case.rows - 1)]
        query_safe = fma_eligible(case.query[row * 4:row * 4 + 4])
        for tile, first in enumerate(range(0, last, 32)):
            out[row, tile] = 1 if query_safe and fma_eligible(case.pooled[first:min(first + 32, last)]) else 2
    return out


def arithmetic_witness():
    # Fusing or grouping across K changes the pinned per-term rounding.
    terms = np.array([1, 2**-24, -1], dtype=np.float32)
    ascending = (terms[0] + terms[1]) + terms[2]
    grouped = (terms[0] + terms[2]) + terms[1]
    # Outside the guard, 2^-150 rounds to zero before a separate addition.
    # Fusing it with 2^-149 rounds the half-way result to 2^-148.
    with np.errstate(under="ignore"):
        left, right, seed = map(np.float32, (2**-74, 2**-76, 2**-149))
        separate = np.float32(left * right) + seed
        fused = np.float32(float(left) * float(right) + float(seed))
    assert ascending == 0 and grouped == 2**-24
    assert separate.view(np.uint32) == 1 and fused.view(np.uint32) == 2
    return dict(k_ascending_word=int(ascending.view(np.uint32)), k_grouped_word=int(grouped.view(np.uint32)),
                underflow_separate_word=int(separate.view(np.uint32)), underflow_fused_word=int(fused.view(np.uint32)))


def ensure(case, checks):
    failed = [name for name, metrics in checks.items() if metrics["bit_mismatches"]]
    if failed:
        raise RuntimeError(f"{case.name} failed exact parity in {', '.join(failed)}")


def cpu(root, ordinal):
    emit(mode="cpu", arithmetic_witness=arithmetic_witness())
    for case in frozen_cases(root):
        stride = check_geometry(case, ordinal)
        scores, dots = ordered_cpu(case)
        checks = {"hf_scores": report_words(scores, case.scores), "hf_dots": report_words(dots, case.dots)}
        np.testing.assert_array_equal(selected_ids(scores, case.own), case.ids)
        emit(mode="cpu", case=case.name, stride_groups=stride, checks=checks,
             tile_paths=np.bincount(expected_paths(case).ravel(), minlength=3).tolist())
        ensure(case, checks)
    for case, expected_path in edges():
        check_geometry(case, ordinal)
        paths = expected_paths(case)
        assert np.any(paths == expected_path)
        emit(mode="cpu", case=case.name, tile_paths=np.bincount(paths.ravel(), minlength=3).tolist())
    for depth in DEPTHS:
        for shape in ("p64", "tail"):
            rows = (depth % 64 or 64) if shape == "tail" else 64
            past = depth - rows if shape == "tail" else depth // 64 * 64
            groups = (past + rows) // 4
            assert (groups + 15) // 16 <= 65535
            emit(mode="dry-run", depth=depth, shape=shape, past=past, rows=rows, groups=groups)


class Copy2D(C.Structure):
    _fields_ = [(end + field, typ) for end in ("src", "dst") for field, typ in (
        ("X", C.c_size_t), ("Y", C.c_size_t), ("Type", C.c_int),
        ("Host", C.c_void_p), ("Device", C.c_uint64), ("Array", C.c_void_p),
        ("Pitch", C.c_size_t))] + [("width", C.c_size_t), ("height", C.c_size_t)]


def paged_upload(dev, scope, physical, stride):
    if not len(physical):
        return 0
    width = physical[0].nbytes
    pitch = stride * WIDTH * physical.itemsize
    ptr = dev.allocate(scope, (len(physical) - 1) * pitch + width)
    copy = Copy2D(srcType=1, srcHost=physical.ctypes.data, srcPitch=width,
                  dstType=2, dstDevice=ptr, dstPitch=pitch, width=width, height=len(physical))
    dev.call("cuMemcpy2DUnaligned_v2", [C.POINTER(Copy2D)], C.byref(copy))
    return ptr


def paired_events(dev, baseline, candidate, repeats, baseline_first, *, stage, case_fields,
                  prepare, verify_output):
    with ExitStack() as scope:
        work = {"w8": dev.timed_graph(scope, baseline),
                "candidate": dev.timed_graph(scope, candidate)}
        order = ("w8", "candidate") if baseline_first else ("candidate", "w8")
        samples = {name: [] for name in order}
        for iteration in range(2 + repeats):
            warmup = iteration < 2
            pair = iteration + 1 if warmup else iteration - 1
            for name in order:
                elapsed = None
                fields = dict(**case_fields, scope=stage, warmup=warmup, pair=pair, arm=name)
                try:
                    prepare()
                    duration = work[name]()
                    if not np.isfinite(duration) or duration <= 0:
                        raise RuntimeError(f"invalid CUDA event duration {duration}")
                    elapsed = float(duration)
                    verify_output()
                except (Exception, KeyboardInterrupt) as exc:
                    emit(mode="timing_partial", **fields, milliseconds=elapsed, verified=False,
                         complete_pairs=min(map(len, samples.values())), error=str(exc))
                    raise
                emit(mode="scope_sample", **fields, milliseconds=elapsed, verified=True)
                if not warmup:
                    samples[name].append(elapsed)
    return dict(sample_order=list(order) * repeats,
                **{name: dict(samples_ms=values, median_ms=median(values),
                              min_ms=min(values), max_ms=max(values))
                   for name, values in samples.items()})


def device_case(dev, funcs, case, ordinal, *, trace, repeats=0, baseline_first=True):
    p, i = C.c_uint64, C.c_int
    pages, physical, stride = physical_pages(case, ordinal, rotate=not repeats)
    rows, groups = case.rows, case.groups
    score_bytes, ids_bytes = rows * groups * 4, rows * BUDGET * 4
    test_paths = expected_paths(case) if trace else None
    with ExitStack() as scope:
        def alloc(size):
            return dev.allocate(scope, size)

        def upload(value):
            return dev.allocate(scope, value.nbytes, np.ascontiguousarray(value)) if value.size else 0

        old = paged_upload(dev, scope, physical, stride)
        args = (p(upload(case.query)), p(upload(case.weights)), p(old), p(upload(pages)),
                p(upload(case.pooled[case.past // 4:])), p(alloc(score_bytes)),
                i(case.past), i(rows), i(groups), i(stride))
        score_ptr, ids_ptr = args[5].value, alloc(ids_bytes)
        # Pageable HtoD can return after staging while DMA is still pending.
        # The nonblocking scorer stream does not wait for the default stream.
        dev.call("cuCtxSynchronize", [])

        def score(name, width, *extra):
            dev.launch(funcs[name], ((rows + 3) // 4, (groups + width - 1) // width, 1),
                       128, (*args, *extra))

        def select():
            dev.launch(funcs["selector"], (rows, 1, 1), 128,
                       (p(score_ptr), p(ids_ptr), i(case.past), i(groups), i(BUDGET)))

        def run(name, width):
            dev.fill(score_ptr, score_bytes, 0xa5)
            score(name, width)
            dev.sync()
            return dev.read(score_ptr, rows * groups, np.float32).reshape(rows, groups)

        w8 = run("w8", 16)
        live = case.live
        masked = w8[~live]
        checks = {"w8_causal_mask": report_words(masked, np.full_like(masked, -np.inf))}
        if checks["w8_causal_mask"]["bit_mismatches"]:
            emit(mode="parity", ordinal=ordinal, case=case.name, past=case.past, rows=rows,
                 groups=groups, stride_groups=stride, checks=checks, selected_id_gate=False)
            ensure(case, checks)
        finite = bool(np.isfinite(w8[live]).all())
        if finite:
            dev.fill(ids_ptr, ids_bytes, 0xa5)
            select()
            dev.sync()
            w8_ids = dev.read(ids_ptr, rows * BUDGET, np.int32).reshape(rows, BUDGET)
        candidate = run("candidate", 32)
        checks["scores_vs_w8"] = report_words(candidate, w8)
        if trace:
            checks["candidate_causal_mask"] = report_words(candidate[~live], np.full_like(masked, -np.inf))
        if case.scores is not None:
            checks["w8_scores_vs_oracle"] = report_words(w8, case.scores)
            if trace:
                checks["candidate_scores_vs_oracle"] = report_words(candidate, case.scores)
        selected = finite and bool(np.isfinite(candidate[live]).all())
        if selected:
            dev.fill(ids_ptr, ids_bytes, 0xa5)
            select()
            dev.sync()
            candidate_ids = dev.read(ids_ptr, rows * BUDGET, np.int32).reshape(rows, BUDGET)
            wanted_ids = case.ids if case.ids is not None else selected_ids(w8, case.own)
            checks["selected_vs_w8"] = report_words(candidate_ids, w8_ids)
            checks["w8_selected_vs_oracle"] = report_words(w8_ids, wanted_ids)
            if trace and case.ids is not None:
                checks["candidate_selected_vs_oracle"] = report_words(candidate_ids, case.ids)

        if trace:
            paths_ptr = alloc(test_paths.nbytes)
            dot_shape = (rows, HEADS, groups)
            dot_live = np.broadcast_to(live[:, None, :], dot_shape)
            dot_count = rows * HEADS * groups
            dot_views = {}
            for arm, width, released, poison in (("w8", 16, w8, 0x7f800001),
                                                ("candidate", 32, candidate, 0xff800001)):
                name = arm + "_trace"
                dots_ptr = alloc(dot_count * 4)
                # Distinct signaling NaNs cannot be produced by the dot arithmetic.
                # Seed on the scorer stream so a late copy cannot clobber a store.
                dev.call("cuMemsetD32Async", [p, C.c_uint, C.c_size_t, C.c_void_p],
                         dots_ptr, poison, dot_count, dev.stream)
                dev.fill(score_ptr, score_bytes, 0xa5)
                extras = (p(dots_ptr),)
                if arm == "candidate":
                    dev.fill(paths_ptr, test_paths.nbytes, 0xa5)
                    extras += (p(paths_ptr),)
                score(name, width, *extras)
                dev.sync()
                scored = dev.read(score_ptr, rows * groups, np.float32).reshape(rows, groups)
                checks[name + "_vs_release"] = report_words(scored, released)
                dots = dev.read(dots_ptr, dot_count, np.float32).reshape(dot_shape)
                dot_views[arm] = dots[dot_live]
                missed = dot_views[arm].view(np.uint32) == poison
                checks[arm + "_live_dot_writes"] = report_words(missed, np.zeros_like(missed))
                untouched = dots.view(np.uint32)[~dot_live]
                checks[arm + "_masked_dots"] = report_words(untouched, np.full_like(untouched, poison))
            paths = dev.read(paths_ptr, test_paths.size, np.uint32).reshape(test_paths.shape)
            checks["tile_paths"] = report_words(paths, test_paths)
            checks["dots_vs_w8"] = report_words(dot_views["candidate"], dot_views["w8"])
            if case.dots is not None:
                checks["w8_dots_vs_hf"] = report_words(dot_views["w8"], case.dots[dot_live])
                checks["candidate_dots_vs_hf"] = report_words(dot_views["candidate"], case.dots[dot_live])

        emit(mode="parity", ordinal=ordinal, case=case.name, past=case.past, rows=rows,
             groups=groups, stride_groups=stride, checks=checks, live_nonfinite=int((~np.isfinite(w8[live])).sum()),
             selected_id_gate=selected, tile_paths=None if not trace else np.bincount(paths.ravel(), minlength=3).tolist())
        ensure(case, checks)
        if repeats:
            baseline = lambda: score("w8", 16)
            trial = lambda: score("candidate", 32)

            def pipeline(run):
                run()
                select()

            def prepare_outputs():
                dev.fill(score_ptr, score_bytes, 0xa5)
                dev.fill(ids_ptr, ids_bytes, 0xa5)

            def check_graph_buffer(ptr, expected):
                actual = dev.read(ptr, expected.size, expected.dtype).reshape(expected.shape)
                if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
                    raise RuntimeError(f"captured graph readback differs: {report_words(actual, expected)}")

            def check_score():
                check_graph_buffer(score_ptr, w8)

            def check_score_and_ids():
                check_score()
                check_graph_buffer(ids_ptr, w8_ids)

            fields = dict(ordinal=ordinal, case=case.name)
            alone = paired_events(dev, baseline, trial, repeats, baseline_first, stage="score",
                                  case_fields=fields, prepare=prepare_outputs, verify_output=check_score)
            combined = paired_events(dev, lambda: pipeline(baseline), lambda: pipeline(trial),
                                     repeats, not baseline_first, stage="score_select", case_fields=fields,
                                     prepare=prepare_outputs, verify_output=check_score_and_ids)
            emit(mode="timing", ordinal=ordinal, case=case.name, past=case.past, rows=rows, groups=groups,
                 work=dict(score_outputs=rows * groups, selected_outputs=rows * BUDGET,
                           live_scores=int(case.own.sum()), useful_fp32_flop=int(case.own.sum()) * HEADS * WIDTH * 2),
                 score=alone, score_select=combined)


def gpu(root, options):
    spec = spec_from_file_location("frozen_cuda_driver", root / "driver.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    entries = {"w8": ("w8.cubin", "hy4_prefill_index_scores"),
               "w8_trace": ("w8-trace.cubin", "hy4_prefill_index_scores"),
               "selector": ("indexpool.cubin", "hy4_index_select"),
               "candidate": ("candidate.cubin", "hy4_index_scores_v1"),
               "candidate_trace": ("candidate-trace.cubin", "hy4_index_scores_v1")}
    with module.Driver(options.ordinal) as dev:
        info = dev.identity()
        if info["uuid"] != GPU_UUIDS[options.ordinal] or info["sms"] != 74:
            raise RuntimeError(f"unexpected physical CMP ordinal {options.ordinal}: {info}")
        funcs = {name: dev.function(dev.module(root / file), symbol)
                 for name, (file, symbol) in entries.items()}
        emit(mode="cuda", ordinal=options.ordinal, device=info,
             resources={name: dev.resources(fn, 128) for name, fn in funcs.items()})
        for case in frozen_cases(root):
            device_case(dev, funcs, case, options.ordinal, trace=True)
        for case, which in edges():
            if which != 2:
                case.scores, case.dots = ordered_cpu(case)
                case.ids = selected_ids(case.scores, case.own)
            device_case(dev, funcs, case, options.ordinal, trace=True)
        if not options.parity_only:
            for n, depth in enumerate(options.depth or DEPTHS):
                for m, shape in enumerate(options.shape or ("p64", "tail")):
                    for k, pattern in enumerate(options.pattern or ("common", "spread")):
                        case = long_case(depth, shape, pattern)
                        device_case(dev, funcs, case, options.ordinal, trace=False, repeats=options.repeats,
                                    baseline_first=(n + m + k + options.ordinal) % 2 == 0)
    emit(mode="complete", ordinal=options.ordinal)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ordinal", type=int, choices=(0, 1), required=True)
    parser.add_argument("--execute", action="store_true", help="open a context on the pinned physical CMP")
    parser.add_argument("--parity-only", action="store_true", help="run only the traced short device gates")
    parser.add_argument("--depth", action="append", type=int, choices=DEPTHS, help="timed context label")
    parser.add_argument("--shape", action="append", choices=("p64", "tail"))
    parser.add_argument("--pattern", action="append", choices=("common", "spread"))
    parser.add_argument("--repeats", type=int, default=7, help="alternating CUDA event samples per arm")
    options = parser.parse_args()
    if options.repeats < 5:
        parser.error("at least five event samples per arm are required")
    emit(mode="sealed", ordinal=options.ordinal, provenance=verify(ROOT))
    if options.execute:
        gpu(ROOT, options)
    else:
        cpu(ROOT, options.ordinal)


if __name__ == "__main__":
    main()
