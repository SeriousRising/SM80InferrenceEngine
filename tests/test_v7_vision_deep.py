import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7.data import digest
from tools.v7.vision_deep import CLOUD, EXCLUDED_CLOUD, LOCAL, run_folders, summarize, validate_pack_shape


class VisionDeepTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.rows = [
            {
                "id": "doc-case-01",
                "prompt": "extract total",
                "kind": "document",
                "source_group": "bills",
                "expected": {"secret_field": 42},
                "images": ["p1.png", "p2.png", "p3.png"],
                "hashes": {"p1.png": "a", "p2.png": "b", "p3.png": "c"},
            },
            {
                "id": "vid-case-01",
                "prompt": "count passes",
                "kind": "video",
                "source_group": "immich-weather",
                "expected": {"direction": "left"},
                "images": [f"f{i}.jpg" for i in range(8)],
                "hashes": {f"f{i}.jpg": str(i) for i in range(8)},
            },
        ]
        for row, status in zip(self.rows, ("pass", "fenced")):
            key = digest(row["id"])
            self.save(
                key,
                {
                    "case": key,
                    "model": "ink",
                    "pack": "frozen",
                    "status": status,
                    "fields": {k: "correct" for k in row["expected"]},
                    "attempts": 1,
                    "seconds": 2.5,
                },
            )

    def save(self, key, row):
        (self.folder / (key + ".json")).write_text(json.dumps(row))

    def test_roster_excludes_astra_and_protects_private_scope(self):
        self.assertEqual(len(LOCAL), 6)
        self.assertIn("glimmer15", LOCAL)
        self.assertEqual(len(CLOUD), 13)
        self.assertTrue(CLOUD.isdisjoint(EXCLUDED_CLOUD))
        for model in LOCAL | CLOUD:
            (self.folder / model / "public").mkdir(parents=True)
            if model in LOCAL:
                (self.folder / model / "private").mkdir()
        self.assertEqual(len(run_folders(self.folder)), 19)

        # Private split under cloud model must fail
        cloud_model = sorted(CLOUD)[0]
        (self.folder / cloud_model / "private").mkdir()
        with self.assertRaises(ValueError):
            run_folders(self.folder)
        (self.folder / cloud_model / "private").rmdir()

        # Excluded Astra model must fail
        (self.folder / "v7-gpt-6-3-astra-high" / "public").mkdir(parents=True)
        with self.assertRaises(ValueError):
            run_folders(self.folder)
        (self.folder / "v7-gpt-6-3-astra-high" / "public").rmdir()
        (self.folder / "v7-gpt-6-3-astra-high").rmdir()

        # Missing model must fail
        (self.folder / cloud_model / "public").rmdir()
        (self.folder / cloud_model).rmdir()
        with self.assertRaises(ValueError):
            run_folders(self.folder)

    def test_summarize_strips_identifiers_and_separates_fenced_json(self):
        result = summarize("private", "ink", self.rows, "frozen", self.folder)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["graded"], 2)
        self.assertEqual(result["unresolved_errors"], 0)
        self.assertEqual(result["strict_pass"], 1)
        self.assertEqual(result["allow_fences"], 2)
        self.assertEqual(result["kinds"]["document"], {"pass": 1})
        self.assertEqual(result["kinds"]["video"], {"fenced": 1})
        self.assertEqual(result["fields"], {"correct": 2})
        text = json.dumps(result)
        self.assertNotIn("secret_field", text)
        self.assertNotIn("doc-case-01", text)

    def test_cloud_provider_error_requires_explicit_opt_in_and_never_allowed_locally(self):
        cloud_model = "v7-haiku-5-5-high"
        for row, status in zip(self.rows, ("pass", "error")):
            key = digest(row["id"])
            self.save(
                key,
                {
                    "case": key,
                    "model": cloud_model,
                    "pack": "frozen",
                    "status": status,
                    "fields": {} if status == "error" else {k: "correct" for k in row["expected"]},
                    "attempts": 2 if status == "error" else 1,
                    "seconds": 3.0,
                },
            )
        with self.assertRaises(ValueError):
            summarize("public", cloud_model, self.rows, "frozen", self.folder)
        res = summarize("public", cloud_model, self.rows, "frozen", self.folder, allow_errors=True)
        self.assertEqual(res["graded"], 1)
        self.assertEqual(res["unresolved_errors"], 1)
        self.assertEqual(res["strict_pass"], 1)
        with self.assertRaises(ValueError):
            summarize("private", "ink", self.rows, "frozen", self.folder, allow_errors=True)

    def test_private_cloud_rejection_and_receipt_integrity(self):
        with self.assertRaises(ValueError):
            summarize("private", sorted(CLOUD)[0], self.rows, "frozen", self.folder)
        with self.assertRaises(ValueError):
            summarize("public", "v7-gpt-6-3-astra-high", self.rows, "frozen", self.folder)

        key = digest(self.rows[0]["id"])
        path = self.folder / (key + ".json")
        row = json.loads(path.read_bytes())
        for patch in (
            {"text": "raw reply not allowed"},
            {"pack": "wrong"},
            {"status": "error", "fields": {}},
            {"fields": {"secret_field": "missing"}},
            {"model": "nemo"},
        ):
            self.save(key, {**row, **patch})
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize("private", "ink", self.rows, "frozen", self.folder)
        path.unlink()
        with self.assertRaises(ValueError):
            summarize("private", "ink", self.rows, "frozen", self.folder)

    def test_validate_pack_shape_checks_counts_and_multipage_bounds(self):
        docs = [dict(self.rows[0], id=f"d-{i}") for i in range(45)]
        vids = [dict(self.rows[1], id=f"v-{i}") for i in range(15)]
        validate_pack_shape("private", docs + vids)
        bad_doc = dict(self.rows[0], id="d-0", images=[f"p{i}.png" for i in range(9)])
        with self.assertRaises(ValueError):
            validate_pack_shape("private", [bad_doc] + docs[1:] + vids)
        with self.assertRaises(ValueError):
            validate_pack_shape("private", docs + vids[:-1])
