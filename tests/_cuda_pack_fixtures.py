"""CPU fixtures for raw CUDA pack builders and parity harnesses."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from tools._cuda_test_common import Driver


def write_fake_nvcc(path, image, ptxas=""):
    path.write_text(
        "#!/bin/sh\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        f"printf '%s' {shlex.quote(image)} > \"$out\"\n"
        f"printf '%s' {shlex.quote(ptxas)} >&2\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def assert_rejects_tampered_entry(case, builder, index):
    """The second digest for a shared cubin needs independent validation."""
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp)
        image = b"mock CUDA cubin"
        (pack / builder.CUBIN_NAME).write_bytes(image)
        manifest = builder.manifest_for_digest(hashlib.sha256(image).hexdigest())
        spec = manifest["kernels"][index]
        case.assertEqual(spec["cubin"], manifest["kernels"][0]["cubin"])
        spec["sha256"] = "0" * 64
        (pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        driver = Driver.__new__(Driver)
        # Hash verification must finish before the driver receives any cubins.
        with case.assertRaisesRegex(RuntimeError, f"SHA-256 mismatch for {spec['name']}"):
            driver.load_pack(pack)


def ptxas_output(rows):
    return "ptxas info    : 0 bytes gmem\n" + "".join(
        f"ptxas info    : Compiling entry function '{name}' for 'sm_80'\n"
        f"ptxas info    : Function properties for {name}\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        f"ptxas info    : Used {regs} registers{barriers}, {smem} bytes smem, {cmem} bytes cmem[0]\n"
        for name, regs, smem, cmem, *extra in rows
        for barriers in (extra[0] if extra else "",)
    )


def dry_run(case, script, *arguments):
    tool = Path(__file__).resolve().parents[1] / "tools" / script
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, str(tool), *arguments],
            cwd=tmp, capture_output=True, text=True, check=True,
        )
        case.assertEqual(list(Path(tmp).iterdir()), [])
    payload = json.loads(proc.stdout)
    case.assertEqual(payload["mode"], "dry-run")
    return payload


def assert_build_dispatch(case, pack, directory, nvcc, manifest, kernel_count):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "tools/build_kernels.py"), "--set", pack, "--out", str(directory)],
        cwd=root, env={**os.environ, "NVCC": str(nvcc)}, capture_output=True, text=True, check=True,
    )
    case.assertIn(f"wrote {kernel_count} kernels", proc.stdout)
    saved = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    case.assertEqual(saved, manifest)
