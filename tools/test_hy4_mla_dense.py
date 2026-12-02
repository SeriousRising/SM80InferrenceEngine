#!/usr/bin/env python3
"""Compare ordered attention on the frozen chat and cold-prefill operator inputs."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="requires the pinned local torch/Transformers environment")
    mode.add_argument("--cpu", action="store_true", help="replay the source arithmetic against the portable fixture")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--fixture-sha256")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not (args.freeze or args.cpu):
        print(json.dumps(dict(dry_run=True, cases=["chat_l0_m36", "chat_l1_m36", "cold_l0_m32"])))
        return 0
    if not args.fixture:
        parser.error("provide --fixture")
    if args.freeze:
        if not args.captures or not args.checkpoint:
            parser.error("freezing requires --captures and --checkpoint")
        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["HF_HUB_OFFLINE"] = "1"
        # Import the installed Hugging Face kernels package before adding the
        # checkout with its identically named native-kernel source directory.
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # noqa: F401
        import kernels
        kernels.__path__.append(str(ROOT / "kernels"))
    sys.path.insert(0, str(ROOT))
    if args.freeze:
        from kernels.hy4_mla_cuda.dense_fixture import freeze
        print(freeze(args.captures, args.checkpoint, args.fixture))
        return 0
    if not args.fixture_sha256:
        parser.error("CPU replay requires the detached --fixture-sha256")
    from kernels.hy4_mla_cuda.dense_replay import replay
    result = replay(args.fixture, args.fixture_sha256)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    sys.exit(main())
