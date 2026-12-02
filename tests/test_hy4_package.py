"""Reference tests using the actual index, config and 50 headers from the pinned HF revision.

The compressed fixture contains metadata and the 138 SHA-256s measured from the DFly2
ranges of model-nonexpert-09.safetensors. It contains no checkpoint payloads.
"""

from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_package import Checkpoint, ExportError, Shard, SourceTensor
from hy4_package import (
    EMBED, HEAD, PARTS, PINS_PATH, Reference, collect_references, export_hy4, groups_for,
    hash_shard, w8_head, write_part,
)


FIXTURE = Path(__file__).parent / "fixtures/hy4_pinned_headers.json.gz"
DFLY_MANIFEST_SHA256 = "5fee9a53ddb395a0cf070d6a9c3b6733c42ef0971883c976547653ea29812def"
PINS = json.loads(PINS_PATH.read_bytes())


@contextmanager
def checkpoint_headers(directory):
    metadata = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    for name in ["config.json", "model.safetensors.index.json"]:
        (directory / name).write_bytes(metadata[name].encode())
    for name, header in metadata["headers"].items():
        with (directory / name).open("wb") as file:
            file.write(struct.pack("<Q", len(header)) + header.encode("ascii"))
            file.truncate(PINS["shards"][name]["bytes"])
    cp = Checkpoint(directory, metadata_hashes={
        "config.json": PINS["config_sha256"], "model.safetensors.index.json": PINS["index_sha256"],
    })
    try:
        yield cp, metadata["dfly2_range_hashes"]
    finally:
        cp.close()


def write_header_test_packages(output):
    """Rust metadata roundtrip. Only the DFly2 package has real payload digests."""
    with tempfile.TemporaryDirectory() as directory, checkpoint_headers(Path(directory)) as (cp, hashes):
        grouped = collect_references(cp, set(PINS["groups"]), PINS)
        for part in PARTS:
            refs = [ref for group in groups_for(part, 22) for ref in grouped[group]]
            for ref in refs:
                ref.digest = hashes.get(ref.name, "0" * 64)
            write_part(part, 22, refs, [], PINS, output / f"{part}.ref.qep")


class PinnedHy4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tempdir.cleanup)
        source = checkpoint_headers(Path(cls.tempdir.name))
        cls.cp, cls.dfly_hashes = source.__enter__()
        cls.addClassCleanup(source.__exit__, None, None, None)
        cls.by_group = collect_references(cls.cp, set(PINS["groups"]), PINS)
        cls.refs = {ref.name: ref for refs in cls.by_group.values() for ref in refs}

    def test_every_indexed_key_has_exactly_one_owner(self):
        self.assertEqual(len(self.cp.shards), 50)
        self.assertEqual(len(self.cp.weight_map), 2429)
        self.assertEqual(set(self.cp.weight_map) - set(self.refs),
                         {k for k in self.cp.weight_map if k.startswith("vit.")})
        self.assertEqual(len(self.refs), 1988)
        for split in (1, 21, 22, 23, 41):
            all_groups = [g for part in PARTS for g in groups_for(part, split)]
            self.assertCountEqual(all_groups, PINS["groups"].keys())
        for part, expected in zip(PARTS, [(10, 993), (3, 844), (0, 138)]):
            counts = Counter(r.placement for g in groups_for(part, 22) for r in self.by_group[g])
            self.assertEqual((counts["host"], counts["device"]), expected)

    def test_engram_placement_and_physical_shapes(self):
        self.assertEqual(self.refs[EMBED].placement, "host")
        self.assertEqual(self.refs[HEAD].placement, "device")
        for layer, rows in [(1, 164994380), (11, 164999008), (21, 165004086), (31, 165008942)]:
            prefix = f"model.layers.{layer}.engram_layer."
            for suffix, shape, dtype, placement in [
                ("lookup_table", (120818,), "i32", "host"),
                ("multi_head_embedding.embedding.weight", (rows, 96), "fp8e4m3", "host"),
                ("multi_head_embedding.embedding.weight_scale", (rows,), "f32", "host"),
                ("key_projs.3.weight", (3072, 1536), "bf16", "device"),
                ("lookup_per_head_norms.15.weight", (96,), "bf16", "device"),
            ]:
                ref = self.refs[prefix + suffix]
                self.assertEqual((ref.shape, ref.dtype, ref.placement), (shape, dtype, placement))

    def test_native_attention_scales_and_nvfp4_hierarchy(self):
        refs = self.refs
        for proj in ("q_b_proj", "o_proj", "linear_gate"):
            p = "model.layers.0.self_attn." + proj
            self.assertEqual((refs[p + ".weight"].dtype, refs[p + ".weight"].storage), ("bf16", "native"))
            self.assertNotIn(p + ".weight_scale_inv", refs)
        for r in refs.values():
            if r.storage == "fp8-block128":
                scale = refs[r.name + "_scale_inv"]
                self.assertEqual((scale.shape, scale.dtype), (tuple((d + 127) // 128 for d in r.shape), "f32"))
            elif r.storage == "nvfp4-e2m1":
                block, glob = refs[r.name + "_scale"], refs[r.name + "_scale_2"]
                self.assertEqual((block.shape, block.dtype), ((*r.shape[:-1], r.shape[-1] // 8), "fp8e4m3"))
                self.assertEqual((glob.shape, glob.dtype), (r.shape[:-2], "f32"))
        classes = Counter(r.storage for r in refs.values())
        self.assertEqual((classes["fp8-block128"], classes["nvfp4-e2m1"]), (138, 141))
        self.assertEqual(sum(not r.shape for r in refs.values()), 18)

    def test_transposed_header_with_unchanged_byte_count_is_rejected(self):
        # Exercise the normal Shard/Checkpoint path against a modified real header.
        with tempfile.TemporaryDirectory() as d, checkpoint_headers(Path(d)) as (cp, _):
            name = "model.dfly_layers.0.self_attn.q_a_proj.weight"
            file = Path(d) / cp.weight_map[name]
            with file.open("r+b") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(header_len))
                h[name]["shape"].reverse()
                data = json.dumps(h, separators=(",", ":")).encode()
                self.assertLessEqual(len(data), header_len)
                f.seek(8)
                f.write(data.ljust(header_len))
            with self.assertRaisesRegex(ExportError, "dfly2"):
                collect_references(cp, {"dfly2"}, PINS)

    def test_detached_digest_matches_real_dfly2_and_all_five_layers(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dfly2.ref.qep"
            refs = self.by_group["dfly2"]
            for r in refs:
                r.digest = self.dfly_hashes[r.name]
            result = write_part("dfly2", 22, refs, [], PINS, path)
            self.assertEqual(result["manifest_sha256"], DFLY_MANIFEST_SHA256)
            self.assertEqual(Path(result["manifest_digest_file"]).read_text(), DFLY_MANIFEST_SHA256 + "\n")
            header = path.read_bytes()
            self.assertEqual(hashlib.sha256(header).hexdigest(), DFLY_MANIFEST_SHA256)
            self.assertTrue(header.endswith(b"end\n"))
            self.assertIn(b"model.dfly_layers.4.mlp.down_proj.weight_scale_2 f32 scalar ", header)
            self.assertIn(b"model.dfly_layers.confidence_head.proj.bias ", header)
            self.assertIn(b"model.dfly_layers.hidden_correction.up_proj.weight_scale_2 ", header)

    def test_metadata_pin_and_cli_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cp = root / "cp"
            cp.mkdir()
            for name in ("config.json", "model.safetensors.index.json"):
                (cp / name).write_bytes((self.cp.root / name).read_bytes())
            with (cp / "config.json").open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ExportError, "config.json"):
                export_hy4(cp, root / "dfly2.ref.qep", "dfly2")
            (cp / "config.json").write_bytes(self.cp.config_bytes)
            with (cp / "model.safetensors.index.json").open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ExportError, "index.json"):
                export_hy4(cp, root / "dfly2.ref.qep", "dfly2")
            with self.assertRaisesRegex(ExportError, "rank1"):
                export_hy4(cp, root / "rank0.ref.qep", "rank0", w8=True)
            cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools/export_package.py"),
                   "--kind", "hy4_flash", "--checkpoint", str(cp), "--output", str(root / "out")]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires --reference-weights", result.stderr)
            result = subprocess.run(cmd + ["--reference-weights"], capture_output=True, text=True)
            self.assertIn("export failed: model.safetensors.index.json", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


class Hy4BytesTest(unittest.TestCase):
    def test_shard_and_disjoint_non_aligned_range_digests_are_independent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source"
            data = bytes(range(127))
            path.write_bytes(data)
            pin = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            refs = [Reference("a", "host", "i32", (2,), "native", path.name, 11, 8),
                    Reference("b", "device", "bf16", (3,), "native", path.name, 104, 6)]
            hash_shard(path, refs[::-1], pin)
            self.assertEqual([r.digest for r in refs],
                             [hashlib.sha256(data[11:19]).hexdigest(), hashlib.sha256(data[104:110]).hexdigest()])
            path.write_bytes(data[:-1] + b"!")  # Outside both tensor ranges.
            with self.assertRaisesRegex(ExportError, "pinned checkpoint SHA-256"):
                hash_shard(path, refs, pin)
            path.write_bytes(data[:20])
            with self.assertRaisesRegex(ExportError, "truncated"):
                hash_shard(path, refs, pin)
            refs[1].offset = 12
            with self.assertRaisesRegex(ExportError, "overlapping"):
                hash_shard(path, refs, pin)

    def test_derived_w8_head_keeps_bf16_source_and_rounds_ties_to_even(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "head.safetensors"
            rows = np.array([[127, -127, 0.5, 1.5, -2.5, 3.5], [0] * 6] * 257, dtype="<f4")
            bf16 = (rows.view("<u4") >> 16).astype("<u2").tobytes()
            header = json.dumps({HEAD: {"dtype": "BF16", "shape": list(rows.shape),
                                        "data_offsets": [0, len(bf16)]}}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + bf16)
            shard = Shard(path)
            self.addCleanup(shard.close)
            source = SourceTensor(shard, HEAD, shard.entries[HEAD])
            dst = io.BytesIO()
            quantized, scale = w8_head(source, hashlib.sha256(bf16).hexdigest(), dst)
            self.assertEqual(quantized.dtype, "i8")
            self.assertEqual(quantized.shape, rows.shape)
            q = np.frombuffer(b"".join(quantized.chunker()), dtype=np.int8).reshape(rows.shape)
            np.testing.assert_equal(q[0], [127, -127, 0, 2, -2, 4])
            np.testing.assert_equal(q[-1], [0] * 6)
            s = np.frombuffer(b"".join(scale.chunker()), dtype="<f4")
            self.assertEqual((s[0], s[-1]), (1.0, np.float32(1e-8) / np.float32(127)))
            self.assertEqual(source.read(), bf16)
            native = Reference.from_source(source)
            native.digest = hashlib.sha256(bf16).hexdigest()
            pins = {**PINS, "shards": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}
            qep = Path(d) / "w8.qep"
            receipt = write_part("rank1", 22, [native], [quantized, scale], pins, qep)
            data = qep.read_bytes()
            header = data[:data.index(b"\nend\n") + 5]
            self.assertEqual(receipt["manifest_sha256"], hashlib.sha256(header).hexdigest())
            self.assertEqual(receipt["sha256"], hashlib.sha256(data).hexdigest())
            self.assertNotEqual(receipt["manifest_sha256"], receipt["sha256"])
            self.assertIn(b"shape hy4_flash rank1 22-41 native+w8-head", header)
            self.assertIn(b"device_tensor lm_head.weight bf16", header)
            self.assertIn(b"tensor lm_head.sm80_w8a16_q i8", header)
            with self.assertRaisesRegex(ExportError, "changed"):
                w8_head(source, "0" * 64, io.BytesIO())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-header-test-packages":
        write_header_test_packages(Path(sys.argv[2]))
    else:
        unittest.main()
