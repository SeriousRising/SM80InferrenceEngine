import json
from pathlib import Path
import tempfile
import unittest

from tools import bench_hy4_domains as domains


bench = domains.bench
TOKENIZER = Path(__file__).resolve().parents[1] / ".local/hy4-serve-language"
INSTANCE = "desktop-fixture"
PROSE = ("At first light the harbor smelled of rain. Mara found a gull asleep on buoy 6 and waited "
         "for it to stir. When the tide tugged the old chain, the bird rose silently into the thick morning fog, "
         "and behind her the lamp went out.")
ANSWERS = {
    "json": '[{"id":3,"active":true},{"id":4,"active":true},{"id":5,"active":true}]',
    "code": "def lookup():\n    return {4: 5, 5: 6, 6: 7}",
    "math": "15, 21, 28, 36, 45, 55",
    "prose": PROSE,
}


def sse(content, token_ids, prompt_count, cached=0, finish="stop", instance=INSTANCE):
    rid = f"chatcmpl-{bench.sha(instance.encode())[:24]}-1"
    base = {"id": rid, "model": bench.SERVED_ID}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"content": content}, "token_ids": token_ids,
                              "finish_reason": finish}]},
        {**base, "choices": [], "usage": {"prompt_tokens": prompt_count, "completion_tokens": len(token_ids),
                                         "total_tokens": prompt_count + len(token_ids),
                                         "prompt_tokens_details": {"cached_tokens": cached}}},
    ]
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode() + b"data: [DONE]\n\n"


class DomainAnswers(unittest.TestCase):
    def test_answers_reject_format_and_value_substitutions(self):
        expectations = {"json": [{"id": i, "active": True} for i in (3, 4, 5)],
                        "code": {"4": 5, "5": 6, "6": 7}, "math": [15, 21, 28, 36, 45, 55],
                        "prose": ["At first light", "the lamp went out.", "6", "gull"]}
        wrong = {
            "json": [ANSWERS["json"].replace('"id":3', '"id":2,"id":3'), ANSWERS["json"].replace("true", "1")],
            "code": [ANSWERS["code"].replace("4: 5", "4: 1, 4: 5"), ANSWERS["code"].replace("5: 6", "5: 3+3"),
                     ANSWERS["code"].replace("():", "() -> unknown:")],
            "math": ["{\"numbers\":[15, 21, 28, 36, 45, 55]}", "15, 21, 28, 36, 45, 56"],
            "prose": [PROSE.replace("buoy 6", "buoy 60"), PROSE.replace("gull", "tern"), PROSE + " Then it rained."],
        }
        for kind, expected in expectations.items():
            call = {"answer_kind": kind, "expected_answer": expected}
            with self.subTest(kind=kind):
                self.assertTrue(domains.answer_ok(call, ANSWERS[kind], compact=True))
                for text in wrong[kind] + ['[{"id":24,"square":576}]', ""]:
                    self.assertFalse(domains.answer_ok(call, text, compact=True), text)


@unittest.skipUnless(TOKENIZER.is_dir(), "local pinned Hy4 tokenizer unavailable")
class RealDomainRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.codec = bench.Codec(TOKENIZER)
        except ModuleNotFoundError as error:
            raise unittest.SkipTest(str(error))
        cls.workloads = domains.frozen_workloads(cls.codec)

    def test_phase3_grid_and_compact_concurrent_waves(self):
        short = self.workloads["real-output-short-c4"]
        self.assertEqual(len(short["waves"]), 6)
        seen = set()
        for rep, (calls,) in enumerate(short["waves"]):
            self.assertEqual([c["answer_kind"] for c in calls], ["json", "code", "math", "prose"])
            for lane, call in enumerate(calls):
                body = call["body"]
                rendered = self.codec.render(body["messages"][0]["content"])
                ids = self.codec.encode(rendered)
                self.assertEqual(call["input_tokens"], len(ids))
                self.assertEqual(call["prompt_ids_sha256"], bench.ids_digest(ids))
                self.assertEqual(call["request_sha256"], bench.sha(bench.wire_bytes(body)))
                self.assertEqual((call["cached_tokens"], body["temperature"], body["top_k"]), (0, 0, -1))
                self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "no_think"})
                self.assertEqual(body["seed"], 17 + rep * 16 + lane)
                self.assertEqual(body["max_tokens"], domains.SHORT_CAP[call["answer_kind"]])
                self.assertLess(len(ids) + body["max_tokens"] + call["reserve_tokens"]["5"], 16_384)
                seen.add(call["prompt_ids_sha256"])
                c1 = self.workloads[f"real-output-short-c1-{call['answer_kind']}"]["waves"][rep][0][0]
                self.assertEqual(c1, {**call, "lane": 0})
        self.assertEqual(len(seen), 24)
        for domain in bench.DOMAINS:
            for mode, temp in bench.TEMPS.items():
                name = f"decode-{domain}-{mode}"
                work = self.workloads[name]
                self.assertEqual(work["profiles"], ["A", "B"])
                self.assertEqual(len(work["waves"]), 6)
                for ((call,),) in work["waves"]:
                    self.assertEqual((call["answer_kind"], call["max_tokens"], call["body"]["temperature"]),
                                     (domain, 192, temp))

    def test_saved_wire_and_sse_for_every_domain(self):
        calls = self.workloads["real-output-short-c4"]["waves"][0][0]
        with tempfile.TemporaryDirectory() as path:
            lane = Path(path)
            for call in calls:
                kind = call["answer_kind"]
                with self.subTest(kind=kind):
                    request = lane / "request.json"
                    response = lane / "response.sse"
                    request.write_bytes(bench.wire_bytes(call["body"]))
                    answer = ANSWERS[kind]
                    ids = self.codec.encode(answer) + [domains.route_matrix.EOS]
                    n = call["input_tokens"]
                    response.write_bytes(sse(answer, ids, n))
                    parsed, good = domains.check_lane(call, lane, INSTANCE)
                    self.assertTrue(good)
                    self.assertEqual(parsed["output_ids"], ids)
                    wrong = '[{"id":24,"square":576}]'
                    response.write_bytes(sse(wrong, self.codec.encode(wrong) + [domains.route_matrix.EOS], n))
                    self.assertFalse(domains.check_lane(call, lane, INSTANCE)[1])
                    response.write_bytes(sse(answer, [1] * call["max_tokens"], n, finish="length"))
                    self.assertFalse(domains.check_lane(call, lane, INSTANCE)[1])
                    response.write_bytes(sse(answer, ids, n, cached=1))
                    with self.assertRaises(ValueError):
                        domains.check_lane(call, lane, INSTANCE)
                    response.write_bytes(sse(answer, ids, n, instance="different"))
                    with self.assertRaises(ValueError):
                        domains.check_lane(call, lane, INSTANCE)
                    request.write_bytes(request.read_bytes() + b" ")
                    with self.assertRaises(ValueError):
                        domains.check_lane(call, lane, INSTANCE)


if __name__ == "__main__":
    unittest.main()
