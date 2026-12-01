"""CPU fixtures for raw CUDA pack builders and parity harnesses."""

import hashlib
import json
from pathlib import Path
import shlex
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
