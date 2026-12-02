import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from tools._cuda_test_common import Driver


class PinnedPackTest(unittest.TestCase):
    def test_module_loader_uses_the_selected_manifest_and_image(self):
        def write_pack(directory, image):
            (directory / "kernel.cubin").write_bytes(image)
            manifest = json.dumps({
                "format": "sm80-cuda-kernels/v1",
                "kernels": [{"name": "k", "entry_symbol": "k", "cubin": "kernel.cubin",
                             "sha256": hashlib.sha256(image).hexdigest()}],
            }).encode()
            (directory / "manifest.json").write_bytes(manifest)
            return hashlib.sha256(manifest).hexdigest()

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected = write_pack(directory, b"first fixture")
            driver = Mock(spec=Driver)
            Driver.load_modules(driver, directory, manifest_sha256=expected)
            driver.load_cubin.assert_called_once_with(b"first fixture")
            driver.reset_mock()
            (directory / "kernel.cubin").write_bytes(b"second fixture")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                Driver.load_modules(driver, directory, manifest_sha256=expected)
            write_pack(directory, b"second fixture")
            with self.assertRaisesRegex(RuntimeError, "manifest SHA-256 mismatch"):
                Driver.load_modules(driver, directory, manifest_sha256=expected)
            driver.load_cubin.assert_not_called()
