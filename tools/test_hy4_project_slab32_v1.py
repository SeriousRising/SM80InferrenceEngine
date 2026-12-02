#!/usr/bin/env python3
"""Build and qualify the isolated W12 16-position K-slab candidate."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.test_hy4_project32_v1 import main

if __name__ == "__main__":
    raise SystemExit(main(candidate="slab32"))
