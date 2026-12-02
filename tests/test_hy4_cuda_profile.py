import json
from pathlib import Path
import tempfile
import unittest

from experiments.hy4.cuda_profile import SCHEMA, summarize


class NativeCudaProfile(unittest.TestCase):
    def test_byte_windows_keep_rank_scope_and_process_copies(self):
        def line(row):
            return json.dumps(row).encode() + b"\n"

        def fence(rank, dispatch, scope=None, payload=None, error=None):
            return line({
                "record": "fence", "rank": rank, "device": rank ^ 1,
                "boundary_error": error, "dropped_cell_dispatches": 0, "scope_mismatches": 0,
                "batches": [{"observations": [{
                    "dispatch": dispatch, "scope": scope, "submitted_copy_bytes": payload,
                    "eligible": 3, "selected": 1, "timed": int(error is None), "unsupported": 0,
                    "failed_dispatch": 0, "incomplete": int(error is not None),
                    "dropped_samples": 0, "cuda_ms_sum": None if error else 2.25,
                    "event_error": None,
                }]}],
            })

        scope = {"response_id": "C2-A", "phase": "verify", "slot": 0, "round": 1,
                 "group_id": "G", "forward_index": 2, "rows": 1, "prefill_start": None}
        kernel = {"class": "kernel", "name": "actual_kernel", "grid": [1, 2, 3],
                  "block": [32, 1, 1], "shared_memory_bytes": 32}
        peer = {"class": "copy", "name": "p2p"}
        header = line({"record": "header", "schema": SCHEMA, "devices": [1, 0],
                       "instance_id": "test", "pid": 123, "every": 16})
        base = header + line({"record": "ready"})
        c1 = fence(0, kernel, {**scope, "response_id": "C1"})
        c2 = (fence(0, kernel, scope) + fence(1, kernel, {**scope, "response_id": "C2-B", "slot": 1})
              + fence(1, peer, payload=24576) + fence(1, peer, payload=8192, error="sync failed"))
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.jsonl"
            profile.write_bytes(base + c1 + c2 + b'{"record":')
            mark = len(base + c1)
            result = summarize(profile, mark, wave="c2")
            self.assertEqual(result["coverage"]["observed_request_ids"], ["C2-A", "C2-B"])
            self.assertTrue(result["coverage"]["expected_request_count_seen"])
            self.assertEqual(result["through_byte"], len(base + c1 + c2))
            self.assertEqual(result["coverage"]["trailing_partial_bytes"], len(b'{"record":'))
            self.assertEqual(result["work"][0]["forward_index"], 2)
            self.assertEqual(result["ranks"][0]["top"][0]["dispatch"]["grid"], [1, 2, 3])
            process = next(row for row in result["ranks"] if row["scope"] == "process")
            self.assertEqual((process["rank"], process["device"]), (1, 0))
            self.assertEqual(process["copy_payload_bytes"], {"p2p": 24576})
            self.assertEqual(process["unconfirmed_copy_payload_bytes"], {"p2p": 8192})
            self.assertEqual(result["coverage"]["failed_fences"], 1)
            self.assertEqual(summarize(profile, end=mark)["coverage"]["observed_request_ids"], ["C1"])
            filtered = summarize(profile, mark, requests=("C2-B", "other"))
            self.assertEqual(filtered["coverage"]["unseen_filtered_requests"], ["other"])
            self.assertEqual(len(filtered["ranks"]), 2)
            with self.assertRaisesRegex(ValueError, "complete record"):
                summarize(profile, mark - 1)
