"""Route-matrix witnesses for exact HTTP joins and per-forward logical accounting."""

import copy
import hashlib
import unittest

from experiments.hy4 import route_matrix as m
from experiments.hy4.traffic import inventory, target_cache


def fixture(policy="serial-q1", observed=True):
    k = 0 if policy == "plain-q1" else 5
    cap = 3
    instance_id = "test-hy4"
    rid = f"chatcmpl-{hashlib.sha256(instance_id.encode()).hexdigest()[:24]}-1"
    call = {"body": {"max_tokens": cap, "seed": 17, "temperature": 0.0, "top_p": 1.0},
            "input_tokens": 2047, "cached_tokens": 1984, "prompt_ids_sha256": "a" * 64,
            "answer_kind": "exact", "expected_answer": "OAK"}
    sample = {"response_id": rid, "prompt_tokens": 2047, "cached_tokens": 1984, "completion_tokens": cap,
              "finish_reason": "stop", "output_ids": [12, 13, m.EOS], "content": "OAK"}
    proc = {"frozen": {"round_trace": True, "trace_experts": observed, "k": k,
                       "verification_policy": policy, "nvtx": False, "slots": 5},
            "instance": {"instance_id": instance_id, "process_epoch": "abcdef/1/25"}}
    row = {"schema": "hy4-rounds-v1", "instance_id": instance_id, "response_id": rid, "k": k,
           "prompt_ids_sha256": call["prompt_ids_sha256"], "checkpoint_revision": m.bench.REVISION,
           "routing_capture_in_timing": observed, "nvtx_enabled": False, "seed": 17,
           "verification_policy": policy, "prefill_proposal_count": k,
           "prefill_output_ids": [12], "output_ids": sample["output_ids"],
           "expert_scope": "request", "residency": {"clock": "monotonic_ns_since_trace_open", "slot": 0,
                                                      "prompt_tokens": 2047, "start_ns": 10, "end_ns": 20},
           "sampling": {"seed": 17, "temperature": 0.0, "top_p": 1.0, "top_k_resolved": 120832,
                        "target_top_k_effective": 1, "draft_top_k_effective": 1 if k else None,
                        "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
                        "target_penalty_order": "before_top_k", "draft_uses_reply_penalties": False if k else None}}
    first = [list(range(16)) for _ in range(41)]
    second = [list(range(8, 24)) for _ in range(41)]

    def rnd(index, emitted, proposed, widths, sets, next_count=0):
        combined = [sorted(set.union(*(set(ids) for ids in layer))) for layer in zip(*sets)]
        data = {"index": index, "round_id": f"{rid}/{index}", "verify_rows": sum(widths),
                "target_forward_rows": widths, "target_forward_count": len(widths), "verification_policy": policy,
                "proposed_ids": proposed, "accepted": len(emitted)-1, "emitted_ids": emitted,
                "next_proposal_count": next_count, "elapsed_ms": 4.0, "group_timing": None}
        if observed:
            data.update(target_forward_expert_ids_by_layer=sets, expert_ids_by_layer=combined)
        return data

    if not k:
        row["rounds"] = [rnd(0, [13], [], [1], [first]), rnd(1, [m.EOS], [], [1], [second])]
    elif policy == "independent-q1":
        row["rounds"] = [rnd(0, [13, m.EOS], [13, 14, 15, 16, 17], [2],
                             [[list(range(24)) for _ in range(41)]])]
    else:
        row["rounds"] = [rnd(0, [13, m.EOS], [13, 14, 15, 16, 17], [1, 1], [first, second])]
    if policy == "independent-q1":
        proc["frozen"].update(fidelity=True, tiled_prefill=False, strict_q1=False)
        row.update(m.bench.target_trace_contract(proc["frozen"]))
    return call, sample, row, proc


class RouteMatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = inventory()

    def check(self, call, sample, rows, process):
        receipts, _ = m.join_wave(self.inv, [call], [sample], rows, process)
        return receipts[0]["trace"]

    def test_serial_uses_each_forward_at_its_cache_position(self):
        call, sample, row, process = fixture()
        receipt = self.check(call, sample, [row], process)
        r, = receipt["rounds"]
        self.assertEqual(r["E_eff"], 24)
        self.assertEqual(receipt["forward_E_eff"], {"mean": 16, "max": 16})
        self.assertEqual(receipt["round_union_E_eff"], {"mean": 24, "max": 24})
        self.assertEqual(list(receipt["request_expert_union_by_rank"][1]), list(range(22, 42)))
        for f, past, token in zip(r["target_forwards"], (2047, 2048), (12, 13), strict=True):
            self.assertEqual((f["past"], f["input_ids"]), (past, [token]))
            self.assertEqual(f["logical_cache_bytes_and_flops_by_rank"], target_cache(past, 1))
        self.assertTrue(all(receipt["modeled_decode_source_and_logical_bytes_by_rank"]))
        self.assertIsNone(receipt["physical_dram_bytes"])
        self.assertIsNone(receipt["physical_l2_bytes"])
        plain = fixture("plain-q1")
        plain_receipt = self.check(plain[0], plain[1], [plain[2]], plain[3])
        self.assertEqual(m.expert_comparisons(receipt, plain_receipt),
                         {"comparable_positions": [2047, 2048], "differing_positions": []})

    def test_independent_ticket_has_footprint_and_cache_operands_without_pass_counts(self):
        call, sample, row, process = fixture("independent-q1")
        receipt = self.check(call, sample, [row], process)
        f, = receipt["rounds"][0]["target_forwards"]
        self.assertEqual((f["rows"], f["past"], f["input_ids"]), (2, 2047, [12, 13]))
        self.assertTrue(all(f["distinct_expert_inventory_bytes_by_rank"]))
        self.assertIsNone(f["operator_weight_pass_counts"])
        self.assertIsNone(receipt["modeled_decode_source_and_logical_bytes_by_rank"])

    def test_rounds_only_and_route_off_preserve_missing_evidence(self):
        call, sample, row, process = fixture(observed=False)
        receipt = self.check(call, sample, [row], process)
        self.assertIsNone(receipt["request_expert_union_by_rank"])
        self.assertIsNone(receipt["modeled_decode_source_and_logical_bytes_by_rank"])
        process["frozen"]["round_trace"] = False
        self.assertIsNone(self.check(call, sample, [], process))
        with self.assertRaisesRegex(ValueError, "response IDs do not match"):
            self.check(call, sample, [row], process)

    def test_split21_moves_layer21_source_and_demands_the_matching_trace(self):
        call, sample, row, process = fixture()
        baseline = self.check(call, sample, [row], process)
        process["frozen"]["pp_split"] = 21
        with self.assertRaisesRegex(ValueError, "split"):
            self.check(call, sample, [row], process)
        row["pp_split"] = 21
        moved = self.check(call, sample, [row], process)
        self.assertIn(21, baseline["request_expert_union_by_rank"][0])
        self.assertIn(21, moved["request_expert_union_by_rank"][1])
        self.assertNotIn(21, moved["request_expert_union_by_rank"][0])
        self.assertEqual(sum(baseline["modeled_decode_source_and_logical_bytes_by_rank"]),
                         sum(moved["modeled_decode_source_and_logical_bytes_by_rank"]))

    def test_rejects_wrong_request_foreign_trace_and_missing_route_data(self):
        call, sample, row, process = fixture()
        bad = copy.deepcopy(row)
        bad["response_id"] += "0"
        with self.assertRaisesRegex(ValueError, "response IDs do not match"):
            self.check(call, sample, [row, bad], process)
        bad = copy.deepcopy(row)
        bad["rounds"][0]["target_forward_expert_ids_by_layer"][0] = None
        with self.assertRaisesRegex(ValueError, "missing per-forward"):
            self.check(call, sample, [bad], process)
        bad = copy.deepcopy(row)
        bad["rounds"][0]["round_id"] += "0"
        with self.assertRaisesRegex(ValueError, "round/forward/timing identity"):
            self.check(call, sample, [bad], process)
        with self.assertRaisesRegex(ValueError, "generation budget"):
            self.check({**call, "cached_tokens": 0}, sample, [row], process)


if __name__ == "__main__":
    unittest.main()
