import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7.data import digest
from tools.v7.vision_challenge import CLOUD, LOCAL, paired_cases, run_folders, summarize


class ChallengeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.rows = []
        for n, grade in enumerate(("pass", "fenced")):
            case = dict(id=f"matched-{n}", prompt="locate", kind="photo", source_group="collection",
                        expected={"secret": n}, images=["x"], hashes={"x": str(n)})
            self.rows.append(case)
            key = digest(case["id"])
            self.save(key, dict(case=key, model="ink", pack="frozen", status=grade,
                                fields={"secret": "correct"}, attempts=1, seconds=1))

    def save(self, key, row):
        (self.folder / (key + ".json")).write_text(json.dumps(row))

    def test_full_roster_and_private_scope(self):
        for model in LOCAL | CLOUD:
            (self.folder / model / "hard").mkdir(parents=True)
            if model in LOCAL:
                for label in ("pilot", "files"):
                    (self.folder / model / label).mkdir()
        self.assertEqual(len(run_folders(self.folder)), 17)
        cloud = self.folder / sorted(CLOUD)[0]
        (cloud / "files").mkdir()
        with self.assertRaises(ValueError):
            run_folders(self.folder)
        (cloud / "files").rmdir()
        (cloud / "hard").rmdir()
        cloud.rmdir()
        with self.assertRaises(ValueError):
            run_folders(self.folder)

    def test_strict_pair_and_recovery(self):
        result = summarize("hard", "ink", self.rows, "frozen", self.folder)
        self.assertEqual(result["pairs"], dict(total=1, both=0, one=1, neither=0, both_allow_fences=1))
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("matched-", json.dumps(result))

    def test_changed_pair(self):
        for patch in (dict(prompt="other"), dict(expected={"secret": 0}), dict(hashes={"x": "0"})):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                paired_cases([self.rows[0], dict(self.rows[1], **patch)])
        with self.assertRaises(ValueError):
            paired_cases(self.rows[:1])

    def test_sensitivity_removes_both_members_without_changing_original_grade(self):
        rows = [dict(row, prompt="find tabletop") for row in self.rows]
        result = summarize("hard", "ink", rows, "frozen", self.folder)
        self.assertEqual(result["without_tabletop"]["cases"], 0)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["status"]["pass"], 1)
        rows = [dict(row, kind="document") for row in rows]
        result = summarize("hard", "ink", rows, "frozen", self.folder)
        self.assertEqual(result["without_tabletop"]["cases"], 2)

    def test_temporal_change_must_be_interior(self):
        fs = list("abcdefgh")
        a, b = (dict(r, kind="video", images=fs, hashes={k: k for k in fs}) for r in self.rows)
        for i in (0, 7):
            with self.assertRaises(ValueError):
                paired_cases([a, dict(b, hashes={**b["hashes"], fs[i]: "new"})])
        b["hashes"]["e"] = "new"
        self.assertEqual(len(paired_cases([a, b])), 1)

    def test_private_receipt_validation(self):
        with self.assertRaises(ValueError):
            summarize("pilot", "external", self.rows, "frozen", self.folder)
        key = digest(self.rows[0]["id"])
        path = self.folder / (key + ".json")
        row = json.loads(path.read_bytes())
        for patch in (dict(text="not retained"), dict(pack="changed"), dict(status="error"),
                      dict(fields={"secret": "missing"}), dict(model="other")):
            self.save(key, dict(row, **patch))
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize("pilot", "ink", self.rows, "frozen", self.folder)
        path.unlink()
        with self.assertRaises(ValueError):
            summarize("pilot", "ink", self.rows, "frozen", self.folder)
