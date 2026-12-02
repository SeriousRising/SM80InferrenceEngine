import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools import test_hy4_serial_q1 as probe


def leg(path, mode, ids):
    k = probe.POLICIES[mode]
    instance = {"instance_id": mode, "process_epoch": "boot/100/" + mode}
    f = {"binary_sha256": probe.ELF, "artifacts": {"moe/manifest.json": probe.MOE},
         "manifests": {"rank0": "a", "rank1": "b"}, "name": "sm80-serve hy4", "k": k,
         "verification_policy": mode, "fidelity": True, "tiled_prefill": False, "ordered_prefill": False,
         "max_context": 16384, "slots": 16, "max_batch": 16, "dfly2_arithmetic": "ordered" if k else None,
         "checkpoint": ["model","rev"], "tokenizer": ["tok","rev"], "hardware_id": "rig",
         "device_ordinals": [0,1], "round_trace": True, "trace_experts": False, "startup_trace": False,
         "nvtx": False, "sampling_launch_options": {}}
    if k:
        f["artifacts"]["dfly2_cubin"] = probe.DFLY
    rid = "chatcmpl-" + mode
    uid = {"id": rid, "model": probe.MODEL}
    chunks = [{**uid, "choices": [{"index":0, "delta":{"role":"assistant","content":"text"},
                                   "finish_reason":None}]},
              {**uid, "choices": [{"index":0, "delta":{}, "token_ids": ids, "finish_reason":"stop"}]},
              {**uid, "choices": [], "usage": {"prompt_tokens":32, "completion_tokens":len(ids),
                       "total_tokens":32+len(ids),"prompt_tokens_details":{"cached_tokens":0}}}]
    raw = "".join("data: "+json.dumps(c)+"\n\n" for c in chunks) + "data: [DONE]\n\n"
    result = probe.bench.stream(raw.encode().splitlines(keepends=True), probe.MODEL)
    row = {"schema":"hy4-rounds-v1", "arithmetic":"ordered-fidelity", "target_math":"hy4-serving-v1",
           "verification_policy":mode, "k":k, "dfly2_arithmetic": f["dfly2_arithmetic"],
           "instance_id":mode,"response_id":rid,"prompt_ids_sha256":probe.PROMPT,"output_ids":ids,
           "seed":17,"sampling":{"temperature":0,"target_top_k_effective":1,"draft_top_k_effective":1 if k else None},
           "prefill_proposal_count":k,"prefill_output_ids":ids[:1], "rounds":[]}
    width = k + 1
    groups = [ids[i:i+width] for i in range(1, len(ids), width)]
    for i, emitted in enumerate(groups):
        row["rounds"].append({"round_id":f"{rid}/{i}", "index":i, "verification_policy":mode,
                              "group_timing":None,"emitted_ids":emitted,"proposed_ids":(emitted + [0]*k)[:k],
                              "target_forward_rows":[1]*len(emitted),"target_forward_count":len(emitted),
                              "verify_rows":len(emitted),"accepted":min(k,len(emitted)),
                              "next_proposal_count":k if i + 1 < len(groups) else 0})
    path.mkdir()
    probe.save(path/"process.json", {"frozen":f,"instance":instance})
    probe.save(path/"response.json", result)
    probe.save(path/"rounds.json", row)
    (path/"response.sse").write_text(raw)
    return f, instance, result, row


class PhysicalControlClient(unittest.TestCase):
    def test_separates_full_stream_parity_from_the_hf_witness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in probe.POLICIES:
                leg(root/mode, mode, probe.HF_PREFIX)
            dirs = [root/mode for mode in probe.POLICIES]
            result = probe.compare(dirs)
            self.assertTrue(result["identical_complete_greedy_ids"])
            self.assertEqual(result["matches_hf_prefix"], [True, True])
            divergent = root / "divergent"
            leg(divergent, "serial-q1", [*probe.HF_PREFIX[:6],3969])
            result = probe.compare([dirs[0],divergent])
            self.assertEqual(result["first_control_difference"], 6)
            self.assertEqual(result["matches_hf_prefix"], [True, False])
            serial = probe.read(dirs[1]/"process.json")
            serial["instance"]["process_epoch"] = probe.read(dirs[0]/"process.json")["instance"]["process_epoch"]
            probe.save(dirs[1]/"process.json", serial)
            with self.assertRaisesRegex(ValueError, "distinct process_epoch"):
                probe.compare(dirs)

    def test_rejects_wrong_geometry_missing_proposals_warm_cache_and_wrong_response(self):
        with tempfile.TemporaryDirectory() as directory:
            args = leg(Path(directory)/"case", "serial-q1", probe.HF_PREFIX)
            for edit in (lambda f,i,s,r: r["rounds"][0].update(target_forward_rows=[6]),
                         lambda f,i,s,r: r["rounds"][0].update(proposed_ids=[]),
                         lambda f,i,s,r: r["rounds"][0].update(accepted=1),
                         lambda f,i,s,r: r.update(response_id="another-response"),
                         lambda f,i,s,r: s.update(cached_tokens=18),
                         lambda f,i,s,r: f["artifacts"].update(dfly2_cubin="unverified")):
                edited = copy.deepcopy(args)
                edit(*edited)
                with self.assertRaises(ValueError):
                    probe.validate_leg("serial-q1", *edited)
