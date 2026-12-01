import importlib.util
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.response import addinfourl

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools"), *sys.path]):
    from hy4_reference_identity import BLOCK, FULL, OBSERVED, RELEASE_SHARDS_SHA256, canonical, release_shards
    from hy4_reference_weights import Checkpoint, REVISION


def write_shard(root, entries):
    payload = bytearray()
    header = {}
    for name, (dtype, array) in entries.items():
        begin = len(payload)
        payload.extend(array.tobytes())
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [begin, len(payload)]}
    meta = json.dumps(header).encode()
    shard = "weights.safetensors"
    (root / shard).write_bytes(struct.pack("<Q", len(meta)) + meta + payload)
    (root / "config.json").write_text("{}")
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(entries, shard)}))
    return Checkpoint(root)


class CheckpointFormats(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_all_e2m1_codes_low_then_high_and_independent_expert_and_group_scales(self):
        codes = np.arange(0, 16, 2, dtype=np.uint8) | (np.arange(1, 16, 2, dtype=np.uint8) << 4)
        packed = np.tile(codes, (2, 1, 2))
        block = np.array([[[56, 64]], [[1, 126]]], dtype=np.uint8)  # 1, 2, 2^-9, 448
        gains = np.array([0.5, 0.25], dtype="<f4")
        weights = write_shard(self.root, {
            "w.weight": ("U8", packed), "w.weight_scale": ("F8_E4M3", block),
            "w.weight_scale_2": ("F32", gains),
            "d.weight": ("U8", packed[0]), "d.weight_scale": ("F8_E4M3", block[0]),
            "d.weight_scale_2": ("F32", np.array(0.125, dtype="<f4")),
        })
        values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
        for name, expert, a, b in (("w", 0, .5, 1.), ("w", 1, 2**-11, 112.), ("d", None, .125, .25)):
            got = weights.tensor(name + ".weight", expert)[0]
            np.testing.assert_array_equal(got, np.r_[a * values, b * values])
            self.assertTrue(np.signbit(got[8]))
        with self.assertRaises(ValueError):
            weights.tensor("w.weight")

    def test_complete_release_and_verified_random_reads_after_tampering(self):
        pins = release_shards()
        self.assertEqual(len(pins), 50)
        self.assertEqual(sum(p["bytes"] for p in pins.values()), 161078497990)
        self.assertEqual(hashlib.sha256(canonical(pins)).hexdigest(), RELEASE_SHARDS_SHA256)
        values = np.arange(BLOCK, dtype="<i4")
        write_shard(self.root, {"x": ("I32", values)})
        name = "weights.safetensors"
        path = self.root / name
        content = path.read_bytes()
        meta_pins = {n: hashlib.sha256((self.root / n).read_bytes()).hexdigest()
                     for n in ("config.json", "model.safetensors.index.json")}
        shard_pins = {name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}}
        with (patch("hy4_reference_weights.METADATA", meta_pins),
              patch("hy4_reference_weights.release_shards", return_value=shard_pins)):
            w = Checkpoint(self.root, verify=True)
            self.assertEqual((w.provenance, w.revision, w.weight_evidence()), (FULL, REVISION, canonical(shard_pins)))
            # The first row range crosses a digest-block boundary; the final block is short.
            for start, size in ((BLOCK-3, 8), (len(content)-7, 7)):
                self.assertEqual(w._bytes(name, start, size), content[start:start+size])
            np.testing.assert_array_equal(w.tensor("x"), values)
            stamp = path.stat()
            with path.open("r+b") as f:
                f.seek(BLOCK+1)
                f.write(bytes([content[BLOCK+1] ^ 1]))
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "changed at block"):
                w._bytes(name, BLOCK-3, 8)
            with self.assertRaisesRegex(ValueError, "shard SHA-256 mismatch"):
                Checkpoint(self.root, verify=True)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "full checkpoint verification requires"):
                Checkpoint(self.root, verify=True)

    def test_fp8_block_tail_and_scale_direction(self):
        q = np.full((131, 135), 0xb8, np.uint8)  # -1.0 E4M3FN
        q[130, 134] = 1  # smallest positive subnormal
        scales = np.array([[1., 2.], [.25, 4.]], dtype="<f4")
        weights = write_shard(self.root, {"b.weight": ("F8_E4M3", q), "b.weight_scale_inv": ("F32", scales)})
        got = weights.tensor("b.weight")
        expected = -scales[np.arange(131)[:, None] // 128, np.arange(135)[None, :] // 128]
        expected[-1, -1] = 4 * 2**-9
        np.testing.assert_array_equal(got, expected)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch's native FP8 decoder")
    def test_all_finite_fp8_codes_match_native_torch_bits(self):
        import torch
        codes = np.arange(256, dtype=np.uint8).reshape(1, 256)
        weights = write_shard(self.root, {"b.weight": ("F8_E4M3", codes),
                                         "b.weight_scale_inv": ("F32", np.ones((1, 2), dtype="<f4"))})
        expected = torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy()
        got = weights.tensor("b.weight")
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(got[finite].view(np.uint32), expected[finite].view(np.uint32))
        np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))

    def test_engram_reads_only_unique_requested_rows_and_scales(self):
        table = np.full((32, 7), 0x38, np.uint8)
        table[9, -1] = 0xb8
        weights = write_shard(self.root, {
            "m.weight": ("F8_E4M3", table),
            "m.weight_scale": ("F32", np.arange(32, dtype="<f4")),
        })
        data, scales = weights.info("m.weight"), weights.info("m.weight_scale")
        ids = np.array([[9, 0, 9], [22, 0, 9]])
        with patch.object(weights, "_bytes", wraps=weights._bytes) as reads:
            got = weights.rows("m.weight", ids)
            actual = {(c.args[1], c.args[2]) for c in reads.call_args_list}
            self.assertEqual(actual, {(data.offset + i*7, 7) for i in (0, 9, 22)} |
                                     {(scales.offset + i*4, 4) for i in (0, 9, 22)})
            self.assertEqual(reads.call_count, 6)
        expected = np.broadcast_to(ids[..., None], (2, 3, 7)).copy()
        expected[..., -1] = np.where(ids == 9, -9, ids)
        np.testing.assert_array_equal(got, expected)
        with self.assertRaisesRegex(ValueError, "individual Engram"):
            weights.tensor("m.weight")
        with self.assertRaises(ValueError):
            weights.rows("m.weight", np.array([-1]))
        with self.assertRaisesRegex(ValueError, "remote reads require"):
            Checkpoint(self.root, fetch_missing=True)

    def test_range_cache_honors_retry_after_and_replays_offline(self):
        write_shard(self.root, {"x": ("F32", np.array([1., 7.], dtype="<f4"))})
        file = self.root / "weights.safetensors"
        content = file.read_bytes()
        file.unlink()
        pins = {n: hashlib.sha256((self.root / n).read_bytes()).hexdigest()
                for n in ("config.json", "model.safetensors.index.json")}
        calls = []

        def server(request, timeout):
            span = request.get_header("Range").removeprefix("bytes=")
            lo, hi = map(int, span.split("-"))
            calls.append((lo, hi))
            if len(calls) == 1:
                raise HTTPError(request.full_url, 429, "rate limited", {"Retry-After": "20"}, None)
            return addinfourl(io.BytesIO(content[lo:hi + 1]), {"Content-Range": f"bytes {span}/{len(content)}"},
                              request.full_url, 206)

        with (patch("hy4_reference_weights.METADATA", pins),
              patch("hy4_reference_weights.urlopen", side_effect=server),
              patch("hy4_reference_weights.time.sleep") as sleep):
            downloaded = Checkpoint(self.root, fetch_missing=True)
            actual = downloaded.tensor("x")
            sleep.assert_called_once_with(21)
            self.assertEqual(len(calls), 4)
            np.testing.assert_array_equal(actual, [1., 7.])
            np.testing.assert_array_equal(Checkpoint(self.root).tensor("x"), actual)
            self.assertEqual(len(calls), 4)
            evidence = downloaded.weight_evidence()
            offline = Checkpoint(self.root)
            offline.check_weight_evidence(evidence)
            self.assertEqual((offline.provenance, offline.revision, offline.metadata_revision),
                             (OBSERVED, "unverified", REVISION))
            self.assertEqual(offline.weight_evidence(), evidence)
            start, end = calls[-1]
            cached = self.root / ".hy4-ranges" / REVISION / file.name / f"{start}-{end}"
            cache_bytes = bytearray(cached.read_bytes())
            cache_bytes[-1] ^= 1
            cached.write_bytes(cache_bytes)
            fresh = Checkpoint(self.root)
            with self.assertRaisesRegex(ValueError, "range SHA-256 mismatch"):
                fresh.check_weight_evidence(evidence)
            self.assertEqual(fresh.weight_evidence(), b"[]")
            with self.assertRaisesRegex(ValueError, "changed during replay"):
                offline.tensor("x")


if __name__ == "__main__":
    unittest.main()
