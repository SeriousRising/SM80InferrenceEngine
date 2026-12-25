import base64
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7.media.pack import freeze, load_pack, messages, score


class MediaPackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = self.root / "cases.json"
        self.pack = self.root / "pilot.json"
        self.video = dict(id="hidden", kind="video", source_group="secret",
                          prompt="Which order?", images=[f"{i}.jpg" for i in range(8)],
                          clip="raw.mp4", expected={"order":["earlier","later"]},
                          reverse_expected={"order":["later","earlier"]})
        self.still = dict(id="other", kind="photo", source_group="private",
                          prompt="Is it open?", images=["0.jpg"], expected={"open":False})
        for i, name in enumerate(self.video["images"]):
            (self.root / name).write_bytes(b"\xff\xd8\xff" + bytes([i]))
        (self.root / "raw.mp4").write_bytes(b"\0\0\0\x10ftypisom")
        self.manifest.write_text(json.dumps([self.still,self.video]))

    def test_wire_format_and_controls(self):
        freeze(self.manifest, self.pack)
        (photo, video), _ = load_pack(self.pack)
        for control, indices in (("full", range(8)), ("reverse", reversed(range(8))),
                                 ("first", [0]), ("blind", [])):
            payload = messages(video, control)
            body = json.dumps(payload)
            for hidden in ("secret", "earlier", "raw.mp4", "hidden", "jpg"):
                self.assertNotIn(hidden, body)
            content = payload[1]["content"]
            self.assertEqual(content[0], {"type":"text", "text":"Which order?"})
            self.assertEqual([base64.b64decode(x["image_url"]["url"].split(",")[1])[-1]
                              for x in content[1:]], list(indices))
        native = messages(video, "native")[1]["content"]
        self.assertEqual(len(native), 2)
        self.assertTrue(native[1]["video_url"]["url"].startswith("data:video/mp4;base64,"))
        self.assertEqual(len(messages(photo, "full")[1]["content"]), 2)
        with self.assertRaises(ValueError):
            messages(photo, "native")

    def test_mutation_rejected_before_sending(self):
        freeze(self.manifest, self.pack)
        cases,_ = load_pack(self.pack)
        (self.root / "0.jpg").write_bytes(b"\xff\xd8\xffchanged")
        with self.assertRaises(ValueError):
            messages(cases[0], "full")
        with self.assertRaises(ValueError):
            load_pack(self.pack)
        with self.assertRaises(FileExistsError):
            freeze(self.manifest, self.pack)

    def test_path_escape_static_sequence_and_duplicate_ids(self):
        for rows in ([dict(self.still, images=["../other.jpg"])],
                     [dict(self.video, images=["0.jpg"]*8)], [self.still,self.still]):
            self.manifest.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                freeze(self.manifest, self.pack)

    def test_order_types_and_missing_evidence(self):
        self.assertEqual(score(self.still,'{"open":0}'),"wrong")
        self.assertEqual(score(self.still,'{"open":false}'),"pass")
        self.assertEqual(score(self.still,'{"open":true,"open":false}'),"invalid")
        self.assertEqual(score(self.video,json.dumps(self.video["reverse_expected"])),"wrong")
        self.assertEqual(score(dict(expected={"x":None}),'{"x":null}'),"pass")

    def test_multipage_document(self):
        doc = dict(id="doc4", kind="document", source_group="public-pdf",
                   prompt="Read all pages.", images=[f"{i}.jpg" for i in range(4)],
                   expected={"total": 42})
        self.manifest.write_text(json.dumps([doc]))
        freeze(self.manifest, self.pack)
        (loaded,), _ = load_pack(self.pack)
        content = messages(loaded, "full")[1]["content"]
        self.assertEqual(len(content), 5)
        self.assertEqual([base64.b64decode(x["image_url"]["url"].split(",")[1])[-1]
                          for x in content[1:]], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            messages(loaded, "native")
        self.manifest.write_text(json.dumps([dict(doc, images=[f"{i}.jpg" for i in range(8)] + ["0.jpg"])]))
        with self.assertRaises(ValueError):
            freeze(self.manifest, self.root / "bad.json")
