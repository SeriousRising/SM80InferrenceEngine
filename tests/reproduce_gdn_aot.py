"""Run unittest with the source locations used to build the shipped GDN fixture."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = Path("/home/charrison/.t3/worktrees/SM80InferrenceEngine")
FIXTURE_LOCATIONS = {
    "gdn_conv_prepare": ("t3-f55f4bfc/kernels/layer0/gdn_fast.py", 1793718491),
    "gdn_recurrent_prepared": ("t3-f55f4bfc/kernels/layer0/gdn_fast.py", 1793718491),
    "gdn_recurrent_prepared.batch": ("t3-3b50cfa2/kernels/layer0/gdn_fast.py", 1793819427),
    "gdn_restore_conv": ("t3-57f4bf56-52afc01b0c4a6d1f/kernels/layer0/gdn.py", 1794256775),
    "fused_sigmoid_gating_delta_rule_update": ("t3-90796570/kernels/layer0/vllm_fused_sigmoid_gating.py", 1793730471),
}


def run_with_source_copies(args):
    """Expose source copies at the paths recorded by ptxas, just in this subprocess."""
    with TemporaryDirectory(prefix="gdn-lineinfo-") as temp:
        for relative, mtime in sorted(set(FIXTURE_LOCATIONS.values())):
            copy = Path(temp) / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((ROOT / "kernels/layer0" / copy.name).read_bytes())
            os.utime(copy, (mtime, mtime))
        command = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
                   "--proc", "/proc", "--tmpfs", "/tmp", "--ro-bind", temp, str(FIXTURE_ROOT),
                   "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
        if cache_dir := os.environ.get("TRITON_CACHE_DIR"):
            cache = Path(cache_dir).resolve()
            cache.mkdir(parents=True, exist_ok=True)
            command += ["--bind", str(cache), str(cache), "--setenv", "TRITON_CACHE_DIR", str(cache)]
        else:
            command += ["--setenv", "TRITON_CACHE_DIR", "/tmp/triton-cache"]
        command += ["--", sys.executable, str(Path(__file__).resolve()), *args]
        return subprocess.run(command).returncode


def main():
    sys.path.insert(0, str(ROOT))
    from tools import build_kernels

    compile_kernel = build_kernels.compile_kernel

    def compile_fixture(spec, out, stem=None):
        if stem not in FIXTURE_LOCATIONS:
            return compile_kernel(spec, out, stem)

        relative, mtime = FIXTURE_LOCATIONS[stem]
        fn = spec.function.fn
        code = fn.__code__
        source = Path(code.co_filename)
        fixture = FIXTURE_ROOT / relative
        if (fixture.stat().st_mtime_ns // 10**9 != mtime
                or fixture.read_bytes() != source.read_bytes()):
            raise AssertionError(f"Expected a copy of {source} at {fixture} with mtime {mtime}")

        # Triton 3.7.1 reads co_filename for line info. Compile the current function body.
        fn.__code__ = code.replace(co_filename=str(fixture))
        try:
            # The Triton cache key omits the source location recorded in the cubin.
            with patch.dict(os.environ, TRITON_CACHE_DIR=fixture_cache):
                return compile_kernel(spec, out, stem)
        finally:
            fn.__code__ = code

    with TemporaryDirectory(prefix="gdn-fixture-cache-") as fixture_cache, \
            patch.object(build_kernels, "compile_kernel", compile_fixture):
        unittest.main(module=None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stage-sources"]:
        sys.exit(run_with_source_copies(sys.argv[2:]))
    main()
