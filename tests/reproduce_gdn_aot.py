"""Run unittest with the source locations used to build the shipped GDN fixture."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = Path("/home/charrison/.t3/worktrees/SM80InferrenceEngine")
FIXTURE_LOCATIONS = {
    "gdn_conv_prepare": ("t3-f55f4bfc", 1793718491),
    "gdn_recurrent_prepared": ("t3-f55f4bfc", 1793718491),
    "gdn_recurrent_prepared.batch": ("t3-3b50cfa2", 1793819427),
    "gdn_restore_conv": ("t3-57f4bf56-52afc01b0c4a6d1f", 1794256775),
    "fused_sigmoid_gating_delta_rule_update": ("t3-90796570", 1793730471),
}


def main():
    sys.path.insert(0, str(ROOT))
    from tools import build_kernels

    compile_kernel = build_kernels.compile_kernel

    def compile_fixture(spec, out, stem=None):
        if stem not in FIXTURE_LOCATIONS:
            return compile_kernel(spec, out, stem)

        worktree, mtime = FIXTURE_LOCATIONS[stem]
        fn = spec.function.fn
        code = fn.__code__
        source = Path(code.co_filename)
        fixture = FIXTURE_ROOT / worktree / "kernels/layer0" / source.name
        if (fixture.stat().st_mtime_ns // 10**9 != mtime
                or fixture.read_bytes() != source.read_bytes()):
            raise AssertionError(f"Expected a copy of {source} at {fixture} with mtime {mtime}")

        # Triton 3.7.1 reads co_filename for line info. Compile the current function body.
        fn.__code__ = code.replace(co_filename=str(fixture))
        try:
            return compile_kernel(spec, out, stem)
        finally:
            fn.__code__ = code

    with patch.object(build_kernels, "compile_kernel", compile_fixture):
        unittest.main(module=None)


if __name__ == "__main__":
    main()
