#!/usr/bin/env python3
"""Build or check the raw SM80 HY4 MLA and IndexPool primitives offline."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

class Report:
    def __init__(self, exact=False):
        self.prefix = ""
        self.rows = {}
        self.exact = exact

    def check(self, name, actual, expected, atol, rtol, *, bf16=False):
        self._record(name, actual, expected, atol, rtol, "matched_bf16" if bf16 else "functional")

    def drift(self, name, actual, expected):
        self._record(name, actual, expected, 0, 0, "eager_absorbed_bf16")

    def hf_cast(self, name, actual, expected):
        self._record(name, actual, expected, .0001, .01, "hf_cast_matched_bf16")

    def gain_difference(self, name, native, cast):
        self._record(name, native, cast, 0, 0, "fp32_gain_vs_hf_cast_diagnostic")

    def _record(self, name, actual, expected, atol, rtol, kind):
        import numpy as np

        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            raise AssertionError(f"{name} shape {a.shape} != {b.shape}")
        record = self.rows.setdefault(self.prefix + "/" + name, dict(
            elements=0, mismatches=0, outside_tolerance=0, nonfinite=0, max_abs=0., abs_sum=0.,
            atol=atol, rtol=rtol, comparison=kind))
        af, bf = a.astype("f8"), b.astype("f8")
        finite = np.isfinite(af) & np.isfinite(bf)
        diff = np.abs(af[finite] - bf[finite])
        record["nonfinite"] += int((~finite).sum())
        record["elements"] += int(a.size)
        record["mismatches"] += int(np.count_nonzero(a != b))
        record["outside_tolerance"] += int((diff > atol + rtol * np.abs(bf[finite])).sum())
        record["max_abs"] = max(record["max_abs"], float(diff.max(initial=0)))
        record["abs_sum"] += float(diff.sum())
        if kind != "functional":
            from tools._cuda_test_common import f32_to_bf16_bits_np
            def ordered(x):
                bits = f32_to_bf16_bits_np(x).astype("i4")
                return np.where(bits & 0x8000, 0x8000 - (bits & 0x7fff), 0x8000 + bits)
            for array in (a, b):
                if np.any(array.astype("f4").view("u4")[finite] & 0xffff):
                    raise ValueError(f"{name} contains a non-BF16 value")
            ulps = np.abs(ordered(a[finite]) - ordered(b[finite]))
            worst = int(ulps.max(initial=0))
            if ulps.size and ("max_bf16_ulp" not in record or worst > record["max_bf16_ulp"]):
                i = int(ulps.argmax())
                record["worst_bf16_pair"] = {"actual": float(af[finite][i]), "expected": float(bf[finite][i])}
            record["max_bf16_ulp"] = max(record.get("max_bf16_ulp", 0), worst)
            record["exceeding_1ulp"] = record.get("exceeding_1ulp", 0) + int((ulps > 1).sum())
            bits_differ = f32_to_bf16_bits_np(a) != f32_to_bf16_bits_np(b)
            record["bit_mismatches"] = record.get("bit_mismatches", 0) + int(bits_differ.sum())

    def finish(self):
        for r in self.rows.values():
            r["mean_abs"] = r.pop("abs_sum") / max(1, r["elements"])
            if "exceeding_1ulp" in r:
                r["bf16_1ulp_passed"] = not (r["nonfinite"] or r["exceeding_1ulp"])
            if r["comparison"] in ("functional", "matched_bf16", "hf_cast_matched_bf16"):
                r["functional_passed"] = not (r["nonfinite"] or r["outside_tolerance"])
        def passed(field, rows):
            values = [r[field] for r in rows if field in r]
            return all(values) if values else None
        checks = list(self.rows.values())
        paired = [r for r in checks if r["comparison"] == "eager_absorbed_bf16"]
        native = [r for r in checks if r["comparison"] in ("functional", "matched_bf16")]
        verdict = dict(functional_passed=passed("functional_passed", native),
                       matched_path_1ulp_passed=passed("bf16_1ulp_passed",
                           [r for r in checks if r["comparison"] == "matched_bf16"]),
                       absorbed_vs_eager_1ulp_passed=passed("bf16_1ulp_passed", paired))
        hf_cast = [r for r in checks if r["comparison"] == "hf_cast_matched_bf16"]
        if hf_cast:
            verdict["hf_cast_functional_passed"] = passed("functional_passed", hf_cast)
            verdict["hf_cast_matched_1ulp_passed"] = passed("bf16_1ulp_passed", hf_cast)
        if self.exact:
            verdict["absorbed_vs_eager_bit_exact"] = all(not r["bit_mismatches"] for r in paired)
        verdict["passed"] = False not in verdict.values()
        return verdict


def main(argv=None):
    from kernels.hy4_mla_cuda.pack import ABI, DEFAULT_PACK, build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--nvcc", help="offline compiler path (or set NVCC)")
    parser.add_argument("--build", action="store_true", help="build sm_80 cubins and hashed driver manifest")
    parser.add_argument("--cpu", action="store_true", help="measure CPU eager vs absorbed and check fixtures")
    parser.add_argument("--execute", action="store_true", help="also compare each native path on an SM80 device")
    parser.add_argument("--device", type=int, default=0, help="logical CUDA device ordinal for --execute")
    parser.add_argument("--checkpoint", type=Path, help="use local layers 0 and 2 weights with seeded activations")
    parser.add_argument("--pinned-capture", type=Path, help="also check against portable pinned PyTorch eager outputs")
    parser.add_argument("--require-absorbed-eager-exact", action="store_true",
                        help="turn any eager/absorbed difference into a failing exit status")
    parser.add_argument("--json", type=Path, help="write all stage-wise numerical differences to this path")
    args = parser.parse_args(argv)
    if not (args.build or args.cpu or args.execute):
        print(json.dumps({"dry_run": True, "target": "sm_80", "entries": sorted(ABI),
                          "modes": ["--build", "--cpu", "--execute"]}, indent=2))
        return 0
    if args.build:
        manifest = build(args.pack, args.nvcc)
        print(f"Built {len(manifest['kernels'])} SM80 entries in {args.pack}", flush=True)
    if not args.cpu and not args.execute:
        return 0

    import numpy as np
    from tools.test_hy4_mla_reference import (
        CHUNKS, MODEL_SHA256, fixture, fixture_sha256, restore_fixture, restore_references, oracle, visibility,
    )
    report = Report(args.require_absorbed_eager_exact)
    with ExitStack() as scope:
        pinned = None
        archive_digest = None
        input_digests = {}
        frozen_stages = False
        if args.pinned_capture:
            pinned = scope.enter_context(np.load(args.pinned_capture, allow_pickle=False))
            if "format" not in pinned or str(pinned["format"]) not in ("hy4-pinned-mla-v2", "hy4-pinned-mla-v3"):
                raise ValueError("portable fixture requires exact inputs; regenerate with --capture")
            frozen_stages = str(pinned["format"]) == "hy4-pinned-mla-v3"
            if frozen_stages and str(pinned["index_key_norm_gain"]) != "checkpoint_fp32":
                raise ValueError("capture uses a different IndexPool gain contract")
            if str(pinned["model_sha256"]) != MODEL_SHA256:
                raise ValueError("pinned eager capture has the wrong model source digest")
            with args.pinned_capture.open("rb") as stream:
                digest = hashlib.sha256()
                for part in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(part)
                archive_digest = digest.hexdigest()
        device = None
        if args.execute:
            from tools.test_hy4_mla_device import Device, boundary, device_chunks, paged
            device = scope.enter_context(Device(args.device, args.pack))
        weights = None
        if args.checkpoint:
            from tools.export_package import Checkpoint
            weights = Checkpoint(args.checkpoint)
            scope.callback(weights.close)
        for heads in (32,64):
            report.prefix = "dsa32" if heads == 32 else "swa64"
            if pinned is not None:
                x, pinned_eager = restore_fixture(pinned, heads, report.prefix, weights)
            else:
                x = fixture(heads, weights)
            ref = restore_references(pinned, x, report.prefix) if frozen_stages else oracle(x)
            input_digests[report.prefix] = fixture_sha256(x)
            if frozen_stages:
                ref["pinned_stages"] = restore_references(pinned, x, report.prefix, "pinned")
                for stage, target in ref["pinned_stages"].items():
                    if stage in ("cos", "sin"):
                        report.check("numpy_" + stage + "_vs_pinned", ref[stage], target, 2e-7, 0)
                    else:
                        report.check("numpy_" + stage + "_vs_pinned", ref[stage], target, .0001, .01, bf16=True)
            if pinned is not None:
                ref["pinned_eager"] = pinned_eager
                report.check("numpy_eager_vs_pinned_eager", ref["eager"], ref["pinned_eager"], .0001, .01, bf16=True)
                report.drift("numpy_absorbed_vs_pinned_eager", ref["absorbed"], ref["pinned_eager"])
            report.drift("numpy_eager_vs_numpy_absorbed", ref["eager"], ref["absorbed"])
            if x.index:
                mask = visibility(np.arange(sum(CHUNKS)), sum(CHUNKS), groups=ref["groups"])
                report.check("own_token", mask.diagonal(), np.ones(len(mask), dtype=bool), 0, 0)
                report.check("future_tokens", np.triu(mask, 1).any(), False, 0, 0)
                report.check("sparse_rows_exercised", mask[-1].sum() < len(mask), True, 0, 0)
            if device:
                with device.scope():
                    device_chunks(device, x, ref, report)
                with device.scope():
                    boundary(device, report, heads == 64)
                with device.scope():
                    paged(device, report, x)

        weight_source = str(pinned["weights"]) if pinned is not None else "seeded synthetic"
    verdict = report.finish()
    result = dict(**verdict, device_executed=args.execute, device_ordinal=args.device if args.execute else None,
                  pinned_eager_checked=args.pinned_capture is not None, index_key_norm_gain="checkpoint_fp32",
                  reference_stages="frozen_capture" if frozen_stages else "local_numpy",
                  input_sha256=input_digests, pinned_capture_sha256=archive_digest,
                  numpy_version=np.__version__, model_sha256=MODEL_SHA256 if archive_digest else None,
                  weights=str(args.checkpoint) if args.checkpoint else weight_source,
                  fa2_qualified=False, chunks=CHUNKS, checks=report.rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, row in report.rows.items():
        if "max_bf16_ulp" in row or row["nonfinite"] or row["outside_tolerance"]:
            ulp = (f"  max_bf16_ulp={row['max_bf16_ulp']}  exceeding_1ulp={row['exceeding_1ulp']}"
                   if "max_bf16_ulp" in row else "")
            print(f"{name}  max_abs={row['max_abs']:.8g}  mean_abs={row['mean_abs']:.8g}  "
                  f"different={row['mismatches']}/{row['elements']}  outside={row['outside_tolerance']}  "
                  f"nonfinite={row['nonfinite']}{ulp}")
    print(json.dumps(dict(**verdict, device_executed=args.execute, fa2_qualified=False)))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
