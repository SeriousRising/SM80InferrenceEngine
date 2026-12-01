#!/usr/bin/env python3
"""Time the sealed W8 release with CUDA events and check the original pinned outputs."""

import argparse
import ctypes as C
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np

FIXTURE = "2c43ac11673522a2c3567d4c8932b4c479a45c91bee69fd672eb065bdd1ad935"
MANIFEST = "47afb7a6eaf8cb9b4c72a85e3042271fc1056ba32374b11860109ed5e2161771"
IMAGE = "d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f"
MLA = "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648"
LONG = ("dsa_threshold", "dsa_paged", "swa_wrap", "trained_l0_sparse")
DEFAULT = ("real_l25_bos", "real_l2_bos", "trained_l0_m3", "trained_l2_m3", *LONG)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, report):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)
    else:
        print(text, end="")


def exact(check):
    return check["passed"] and not any(check.get(k, 0) for k in
        ("bit_mismatches", "mismatches", "unexpected_nonfinite_or_mask", "near_zero_over_1ulp"))


def last_operands(data):
    per_query = {"q", "gate", "expected", "iq", "head", "scores", "selected", "pinned_mask"}
    return {key: a[-1:] if key in per_query else a for key, a in data.items() if key != "archived"}


def freeze_last(archive, args):
    import torch
    from hy4_prefill_cuda.cpu_reference import hf
    from hy4_prefill_cuda.faithful_reference import Host, pinned
    from hy4_prefill_cuda.faithful_suite import read_group
    from hy4_prefill_cuda.fixture import logical_mask, metrics
    from tools.test_hy4_mla_reference import select_groups

    torch.set_num_threads(3)
    cfg = hf.HYV4FlashTextConfig.from_dict(json.loads((args.checkpoint / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    arrays, reports = {}, {}
    with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
        host = Host(tmp)
        for name in LONG:
            source = read_group(archive, name + "/operands/")
            data = last_operands(source)
            upstream, mask = pinned(data, cfg)
            if "iq" in data:
                data["scores"] = upstream["scores"]
                data["selected"] = select_groups(data["scores"], np.array([len(data["kv"]) - 1]), 512)
                data["pinned_mask"] = np.packbits(mask, axis=1, bitorder="little")
            else:
                data.pop("pinned_mask", None)
            data["expected"] = upstream["gated"]
            for key in ("expected", "scores", "selected", "pinned_mask"):
                if key in data:
                    arrays[f"{name}/{key}"] = data[key]
            replay = host.run(data)
            stages = {key: metrics(replay[key], reference) for key, reference in upstream.items()}
            report = {"cpu_stage_checks": stages, "mask_mismatches": int((logical_mask(data) != mask).sum()),
                      "direct_q1_vs_last_gated": metrics(data["expected"], source["expected"][-1:])}
            if "scores" in data:
                report["direct_q1_vs_last_scores"] = metrics(data["scores"], source["scores"][-1:])
                report["direct_q1_vs_last_ids_different"] = int((data["selected"] != source["selected"][-1:]).sum())
            report["cpu_bit_exact_to_direct_upstream"] = all(map(exact, stages.values())) and report["mask_mismatches"] == 0
            reports[name] = report
    np.savez_compressed(args.q1_fixture, **arrays)
    return dict(mode="CPU direct Q1 with the same full history and last projected query", device_executed=False,
                fixture_sha256=FIXTURE, q1_sha256=sha(args.q1_fixture), cases=reports)


@contextmanager
def event_pair(dev):
    ptr = C.c_void_p
    for name, argtypes in {"cuEventCreate": [C.POINTER(ptr), C.c_uint], "cuEventRecord": [ptr, ptr],
                           "cuEventSynchronize": [ptr], "cuEventElapsedTime": [C.POINTER(C.c_float), ptr, ptr],
                           "cuEventDestroy_v2": [ptr]}.items():
        getattr(dev.lib, name).argtypes = argtypes
    events = []
    try:
        for _ in range(2):
            event = ptr()
            dev.driver.check(dev.lib.cuEventCreate(C.byref(event), 0))
            events.append(event)
        yield events
    finally:
        for event in reversed(events):
            dev.driver.check(dev.lib.cuEventDestroy_v2(event))


class TimedDevice:
    """Intercept only the candidate scorer, its selector and the candidate attention launch."""
    def __init__(self, dev, events, query, warmup, repeat):
        self.dev, self.events, self.query = dev, events, query
        self.warmup, self.repeat, self.times = warmup, repeat, {}

    def __getattr__(self, key):
        return getattr(self.dev, key)

    def run(self, name, grid, *args):
        if name in self.times or not (name.startswith("hy4_prefill_") or name == "hy4_index_select"):
            return self.dev.run(name, grid, *args)
        launch = self.driver.prepare_launch(self.functions[name], (*grid, 1), (128, 1, 1), 0, args, None)
        alias = name in ("hy4_prefill_swa", "hy4_prefill_dsa")
        saved = self.dev.write(self.query, "u2") if alias else None
        begin, end = self.events
        times = []
        for i in range(self.warmup + self.repeat):
            if alias:
                self.dev.copy(args[0], saved, self.query.nbytes)
            self.driver.check(self.lib.cuEventRecord(begin, None))
            launch()
            self.driver.check(self.lib.cuEventRecord(end, None))
            self.driver.check(self.lib.cuEventSynchronize(end))
            elapsed = C.c_float()
            self.driver.check(self.lib.cuEventElapsedTime(C.byref(elapsed), begin, end))
            if i >= self.warmup:
                if not math.isfinite(elapsed.value) or elapsed.value <= 0:
                    raise ValueError("invalid CUDA event duration")
                times.append(elapsed.value)
        self.times[name] = {"samples_ms": times, "median_ms": statistics.median(times), "grid": [*grid, 1]}


def execute(archive, args, names):
    from hy4_prefill_cuda.device_gate import check, device
    from hy4_prefill_cuda.faithful_suite import read_group
    from hy4_prefill_cuda.fixture import faithful_work, metrics
    from contextlib import ExitStack

    pack = args.bundle / "packs/candidate"
    mla = args.bundle / "packs/mla"
    for path, expected in ((pack / "manifest.json", MANIFEST), (pack / f"prefill-{IMAGE[:16]}.cubin", IMAGE),
                           (mla / "manifest.json", MLA)):
        if sha(path) != expected:
            raise ValueError(f"unexpected pack digest for {path}")
    report = dict(format="hy4-prefill-device-events/v1", device_executed=True, complete=False,
                  numerical_criterion="bit equality with pinned upstream for the requested query shape",
                  scope="single release kernel on the default stream, independent per-stage samples; Q restored before start",
                  device=args.device, required_sm=80, warmup=args.warmup, repeat=args.repeat,
                  fixture_sha256=FIXTURE, pack_manifest_sha256=MANIFEST, cubin_sha256=IMAGE,
                  mla_manifest_sha256=MLA, q1_fixture_sha256=args.q1_sha256, cases={})
    with ExitStack() as stack:
        q1 = None
        if any(n.endswith("/q1") for n in names):
            if not args.q1_fixture or not args.q1_sha256 or sha(args.q1_fixture) != args.q1_sha256:
                raise ValueError("direct long Q1 requires its separately pinned upstream fixture")
            q1 = stack.enter_context(np.load(args.q1_fixture, allow_pickle=False))
        dev = stack.enter_context(device(args.device, pack, mla))
        events = stack.enter_context(event_pair(dev))
        for name in names:
            base = name.removesuffix("/q1")
            data = read_group(archive, base + "/operands/")
            if base != name:
                data = last_operands(data)
                data.update(read_group(q1, base + "/"))
            with dev.scope():
                timed = TimedDevice(dev, events, data["q"], args.warmup, args.repeat)
                observed = {}
                checks = check(timed, data, observed=observed, scalar=False)
                checks["last_row_vs_pinned"] = metrics(observed["gated"][-1:], data["expected"][-1:])
            selected = {k: v for k, v in checks.items() if k in ("index_vs_frozen", "selected_vs_frozen",
                        "device_selection_vs_pinned_token_mask", "prefill_vs_pinned_eager", "prefill_vs_archived_o_proj_input",
                        "last_row_vs_pinned")}
            report["cases"][name] = dict(work=faithful_work(data), kernel_events=timed.times,
                                          passed=all(map(exact, selected.values())), checks=checks)
            if args.json:
                write(args.json.with_suffix(".partial.json"), report)
            print(name, {k: v["median_ms"] for k, v in timed.times.items()}, file=sys.stderr, flush=True)
    report.update(complete=True, passed=all(case["passed"] for case in report["cases"].values()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="extracted hy4-prefill-w8 directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-q1", action="store_true", help="freeze direct final-query upstream references")
    mode.add_argument("--execute", action="store_true", help="record events on the explicitly reserved SM80")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--q1-fixture", type=Path)
    parser.add_argument("--q1-sha256")
    parser.add_argument("--case", action="append")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    names = args.case or DEFAULT
    if len(set(names)) != len(names) or any(n not in {*DEFAULT, "dsa_dense", "dsa_trained_index", *(s+"/q1" for s in LONG)} for n in names):
        parser.error("unknown or duplicate case")
    if args.device < 0 or not (0 <= args.warmup <= 3 and 1 <= args.repeat <= 9):
        parser.error("choose a nonnegative device ordinal, 0..3 warmups and 1..9 repeats")
    if args.cpu_q1 and not (args.checkpoint and args.q1_fixture and args.q1_fixture.suffix == ".npz"):
        parser.error("--cpu-q1 needs --checkpoint and --q1-fixture FILE.npz")
    if not (args.cpu_q1 or args.execute):
        print(json.dumps(dict(mode="dry_run", device_executed=False, cases=names, warmup=args.warmup, repeat=args.repeat)))
        return 0
    args.bundle = args.bundle.resolve()
    if args.cpu_q1:
        # Resolve the installed Hugging Face kernels dependency before the local kernels package.
        import os
        os.environ["USE_HUB_KERNELS"] = "NO"
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash
    sys.path[:0] = [str(args.bundle), str(args.bundle / "kernels")]
    if sha(args.bundle / "fixture.npz") != FIXTURE:
        raise ValueError("expected the frozen W8 operands and stage references")
    with np.load(args.bundle / "fixture.npz", allow_pickle=False) as archive:
        report = freeze_last(archive, args) if args.cpu_q1 else execute(archive, args, names)
    write(args.json, report)
    return int(args.execute and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
