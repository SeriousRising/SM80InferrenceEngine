from importlib.util import find_spec
import unittest

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7.vision200 import audit


class VisionAuditTests(unittest.TestCase):
    def setUp(self):
        case = dict(kind="document", source_group="leave", expected={"earned": None})
        self.index = {"q": (case, "pack")}
        self.row = dict(id="q", model="m", pack="pack", kind="document", group="leave",
                        status="pass", text='{"earned":null}', fields={"earned": "correct"},
                        seconds=1.5)

    def test_recovers_fields_and_separates_formatting(self):
        fenced = dict(self.row, text='\x60\x60\x60json\n{"earned":null}\n\x60\x60\x60', status="fenced")
        result = audit("m", [fenced], self.index)
        self.assertEqual(result["kinds"]["document"], {"fenced": 1})
        self.assertEqual(result["document_fields"], {"correct": 1})
        self.assertEqual(result["status"]["pass"], 0)
        invented = dict(self.row, status="wrong", text='{"earned":0}', fields={"earned": "invented"})
        self.assertEqual(audit("m", [invented], self.index)["fields"], {"invented": 1})

    def test_integrity_and_coverage(self):
        for patch in (dict(id="r"), dict(model="other"), dict(pack="other"),
                      dict(kind="video"), dict(group="other"), dict(text="{}"),
                      dict(status="error"), dict(status="truncated"), dict(fields={})):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit("m", [dict(self.row, **patch)], self.index)
        for rows in ([], [self.row, self.row]):
            with self.assertRaises(ValueError):
                audit("m", rows, self.index)

    def test_truncated_stays_in_denominator(self):
        row = dict(self.row, status="truncated")
        del row["text"], row["fields"]
        result = audit("m", [row], self.index)
        self.assertEqual(result["cases"], 1)
        self.assertEqual(result["status"], {"truncated": 1})
        self.assertFalse(result["fields"])
