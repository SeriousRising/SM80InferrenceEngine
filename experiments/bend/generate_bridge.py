#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runtime/bend/policy_bridge.c"
TAIL_CALL = "__attribute__((musttail))"


def normalized(raw):
    if raw.count(TAIL_CALL) != 2:
        raise SystemExit("unexpected Bend C output: expected two musttail attributes")
    return raw.replace(TAIL_CALL, "BEND_MUSTTAIL")


def main():
    check = sys.argv[1:] and sys.argv[1] == "--check"
    raw_index = 2 if check else 1
    if len(sys.argv) != raw_index + 1:
        raise SystemExit(f"usage: {Path(__file__).name} [--check] RAW_C")
    content = normalized(Path(sys.argv[raw_index]).read_text())
    if check:
        if not OUTPUT.exists() or OUTPUT.read_text() != content:
            raise SystemExit(f"{OUTPUT} is stale; regenerate it with {Path(__file__).name}")
    else:
        OUTPUT.write_text(content)


if __name__ == "__main__":
    main()
