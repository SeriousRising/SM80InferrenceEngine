import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import stage_hy4


class StagingTest(unittest.TestCase):
    def test_rate_limit_delay_comes_from_the_final_response(self):
        redirect = "HTTP/2 302\r\nRateLimit: resolvers;r=31;t=19\r\n\r\n"
        self.assertEqual(stage_hy4.cooldown(redirect + "HTTP/2 429\r\nRetry-After: 61\r\n\r\n", 0), 62)
        self.assertEqual(stage_hy4.cooldown("HTTP/2 429\nRatelimit: resolvers;r=0;t=152\n", 0), 153)
        self.assertIsNone(stage_hy4.cooldown(redirect + "HTTP/2 503\r\n\r\n", 0))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.payload = bytes(range(256)) * 2
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.file = dict(repo="pinned/repo", rev="0" * 40, name="a.safetensors", directory="weights",
                         size=len(self.payload), blob="", lfs_sha256=self.digest)
        self.target = self.root / "models" / "weights" / self.file["name"]
        self.target.parent.mkdir(parents=True)

    def test_complete_partial_is_verified_before_rename(self):
        partial = self.target.with_suffix(".safetensors.partial")
        partial.write_bytes(self.payload)
        with patch.object(stage_hy4.subprocess, "run", side_effect=AssertionError("unexpected download")):
            receipt = stage_hy4.stage(self.root, self.file)
        self.assertEqual(self.digest, receipt["sha256"])
        self.assertEqual(self.payload, self.target.read_bytes())
        self.assertFalse(partial.exists())

    def test_corruption_in_published_shard_fails_closed(self):
        self.target.write_bytes(self.payload[::-1])
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            stage_hy4.stage(self.root, self.file)
        self.assertEqual(self.target.read_bytes(), self.payload[::-1])

    def test_git_asset_verifies_repository_object_and_records_sha256(self):
        self.target.write_bytes(self.payload)
        blob = hashlib.sha1(f"blob {len(self.payload)}\0".encode() + self.payload).hexdigest()
        self.file.update(lfs_sha256=None, blob=blob)
        self.assertEqual(stage_hy4.validate(self.target, self.file), self.digest)
        self.file["blob"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            stage_hy4.validate(self.target, self.file)
