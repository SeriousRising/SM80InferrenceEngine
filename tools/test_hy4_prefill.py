#!/usr/bin/env python3
"""Build the optional Hy4 SM80 pack, freeze CPU references or run strict device parity."""

import argparse
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".local/hillclimb-hy4"
REF = ROOT / ".local/hy4-reference"
SYNTHETIC = {
    "dsa_dense": (3, 17, 32, 42),
    "dsa_threshold": (2045, 9, 32, 43),
    "dsa_paged": (4093, 19, 32, 44),
    "swa_wrap": (574, 19, 64, 45),
    "dsa_trained_index": (2111, 7, 32, 46),
}
NAMES = ("real_l25_bos", "real_l2_bos", *SYNTHETIC)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(data, name):
    import numpy as np

    from hy4_prefill_cuda.fixture import TRAINED
    if name in TRAINED:
        past, rows, h = TRAINED[name]
    elif name in SYNTHETIC:
        past, rows, h = SYNTHETIC[name][:3]
    else:
        past, rows, h = 0, 1, 32 if name == "real_l25_bos" else 64
    end = past + rows
    shapes = dict(q=(rows, h, 256), gate=(rows, h, 256), kv=(end, 576), w=(h, 448, 512),
                  sinks=(h,), expected=(rows, h, 256))
    if h == 32:
        shapes["selected"] = (rows, 512)
        shapes["pinned_mask"] = (rows, (end + 7) // 8)
    if h == 32 and end > 2048:
        shapes.update(iq=(rows, 16, 128), pooled=(end // 4, 128), head=(rows, 16), scores=(rows, end // 4))
    if name.startswith("real_") or name in TRAINED:
        shapes["archived"] = shapes["expected"]
    if set(data) != set(shapes):
        raise ValueError(f"{name} fixture fields differ: {set(data) ^ set(shapes)}")
    for key, shape in shapes.items():
        dtype = {"sinks": "f4", "scores": "f4", "selected": "i4", "pinned_mask": "u1"}.get(key, "u2")
        if data[key].shape != shape or data[key].dtype != np.dtype(dtype):
            raise ValueError(f"{name}/{key}: expected {shape} {dtype}")
    if h == 32:
        for q, selection in enumerate(data["selected"]):
            valid = min((past + q) // 4 + 1, 512)
            ids = selection[:valid]
            if (np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]) or ids[-1] != (past + q) // 4
                or np.any(selection[valid:] != -1)):
                raise ValueError(f"{name} query {q} has an invalid group table")


def freeze(args):
    import numpy as np
    import torch
    from hy4_prefill_cuda import cpu_reference
    from hy4_prefill_cuda.fixture import FORMAT, digest, synthetic, work

    torch.set_num_threads(3)
    archive = {}
    report = {}
    hashes = {}
    config = cpu_reference.hf.HYV4FlashTextConfig.from_dict(
        json.loads((args.checkpoint / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    with torch.inference_mode():
        real = cpu_reference.real_cases(args.checkpoint, args.reference)
        cases = chain(real, ((k, synthetic(*dims)) for k, dims in SYNTHETIC.items()))
        for name, data in cases:
            if name == "dsa_trained_index":
                cpu_reference.trained_index(data, config, args.checkpoint, args.reference)
            checks = cpu_reference.check(data, config)
            validate(data, name)
            hashes[name] = digest(data)
            archive.update({name + "/" + k: v for k, v in data.items()})
            report[name] = dict(work=work(data), checks=checks)
            print(f"{name} CPU checks {all(v['passed'] for v in checks.values())}", flush=True)
    meta = dict(format=FORMAT, source_sha256=sha(args.reference), payload_sha256=hashes)
    args.fixture.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.fixture.parent) as temp:
        path = Path(temp) / "fixture.npz"
        np.savez_compressed(path, metadata=json.dumps(meta), **archive)
        path.replace(args.fixture)
    return dict(mode="cpu", device_executed=False, cases=report, **meta)


def execute(args):
    import numpy as np
    from hy4_prefill_cuda import device_gate
    from hy4_prefill_cuda.fixture import FORMAT, digest, work

    archive_sha = sha(args.fixture)
    if args.fixture_sha256 and archive_sha != args.fixture_sha256:
        raise ValueError("frozen fixture SHA-256 differs")
    report = {}
    with np.load(args.fixture, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        if meta["format"] != FORMAT or set(meta["payload_sha256"]) != set(NAMES):
            raise ValueError("expected complete pinned Hy4 prefill fixture")
        with device_gate.device(args.device, args.pack, args.mla_pack) as dev:
            for name in NAMES:
                data = {k.split("/", 1)[1]: archive[k] for k in archive.files if k.startswith(name + "/")}
                validate(data, name)
                if digest(data) != meta["payload_sha256"][name]:
                    raise ValueError(f"{name} device operands or expected outputs differ from the frozen fixture")
                with dev.scope():
                    checks = device_gate.check(dev, data)
                report[name] = dict(work=work(data), checks=checks)
                print(f"{name} device checks {all(v['passed'] for v in checks.values())}", flush=True)
    return dict(mode="device", device_executed=True, sm=80, ordinal=args.device, cases=report,
                manifest_sha256=sha(args.pack / "manifest.json"),
                scalar_manifest_sha256=sha(args.mla_pack / "manifest.json"), **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="compile and inspect native SM80 code offline")
    mode.add_argument("--cpu", action="store_true", help="freeze the reference cases with the pinned CPU environment")
    mode.add_argument("--execute", action="store_true", help="compare the frozen cases and scalar kernels on SM80")
    parser.add_argument("--faithful", action="store_true", help="select the separate v2 candidate and stage traces")
    parser.add_argument("--original-pack", type=Path, default=PRIVATE/"native-packs-12.9/prefill")
    parser.add_argument("--baseline-fixture", type=Path, default=PRIVATE/"prefill/fixture.npz")
    parser.add_argument("--baseline-receipt", type=Path, default=PRIVATE/"parity-20261201T224043Z/tiled-prefill.json")
    parser.add_argument("--short-reference", type=Path, default=REF/"production-bf16-repeated.safetensors")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--mla-pack", type=Path, default=PRIVATE / "mla")
    parser.add_argument("--checkpoint", type=Path, default=REF / "checkpoint")
    parser.add_argument("--reference", type=Path, default=REF / "production-bf16.safetensors")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--fixture-sha256", help="verify the complete portable fixture before device execution")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--json", type=Path, help="write the complete resource or numerical receipt")
    args = parser.parse_args()
    if not (args.build or args.cpu or args.execute):
        print("Dry run. Choose --build, --cpu or --execute.")
        return 0
    if args.pack is None:
        args.pack = PRIVATE / ("prefill-faithful/pack" if args.faithful else "prefill")
    if args.fixture is None:
        args.fixture = PRIVATE / ("prefill-faithful/fixture.npz" if args.faithful else "prefill/fixture.npz")
    if args.cpu:
        # Load HF with normal site-packages resolution before exposing the repo's kernels package.
        os.environ["USE_HUB_KERNELS"] = "NO"
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash
    sys.path[:0] = [str(ROOT), str(ROOT / "kernels")]
    if args.build:
        from hy4_prefill_cuda.pack import audit, build
        import subprocess
        if args.faithful and args.pack.resolve() == args.original_pack.resolve():
            parser.error("the faithful candidate requires its own pack directory")
        build(args.pack, args.nvcc, faithful=args.faithful)
        result = dict(mode="build", passed=True, device_executed=False,
                      compiler=subprocess.check_output([args.nvcc, "--version"], text=True).strip(),
                      **audit(args.pack, args.nvcc))
        if args.faithful:
            result["traces"] = {}
            for variant in ("original","faithful"):
                output = args.pack / ("trace-" + variant)
                build(output, args.nvcc, faithful=variant=="faithful", trace=True)
                result["traces"][variant] = audit(output, args.nvcc, trace=True)
    else:
        if args.faithful:
            from hy4_prefill_cuda import faithful_suite as suite
            result = (suite.freeze if args.cpu else suite.execute)(args, NAMES, validate)
        else:
            result = freeze(args) if args.cpu else execute(args)
        result["fixture_sha256"] = sha(args.fixture)
        result["passed"] = all(c["passed"] for v in result["cases"].values() for c in v["checks"].values())
    receipt = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(receipt)
        print(f"{args.json} passed={result['passed']}")
    else:
        print(receipt, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
