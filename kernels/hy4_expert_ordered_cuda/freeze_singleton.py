"""Replay sealed W17 query schedules against the pinned CPU target."""
import argparse
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import ROOT, prepare, sha, verify

W17 = "parity-20261202T065732Z/w17-native"
PINS = {
    f"{W17}/plain-k0/c1/rounds.jsonl": "f20da821babd3129f1444346a3699e926fe46437a1ec280f22c30e60b1ef6882",
    f"{W17}/serial-k5-profile/c1/rounds.jsonl": "0fa63d61ed39e223eb2aa28c63482166730648d8ecf0fb4a4705dd4039d2afb7",
    f"{W17}/serial-k5-profile/c2/rounds.jsonl": "5ca54e6351738202c087371b5d867b3325ff15fd415d2642b7a35590229cf264",
    f"{W17}/independent-k5/c2/rounds.jsonl": "74d0002032e382e56285b08fe1fcfe9b91158426e80f837ea51b3949963af581",
    f"{W17}/serial-k5-profile/c1/lane-0/prompt.json": "bfbcd9f5e7f3ff34e0b6f0587141de353e37fad128d9729cf61f4ba9cf8c25e2",
    f"{W17}/serial-k5-profile/c2/lane-0/prompt.json": "aa477b24f3285eab36b7414e2c7c331391d5237f61fc255a99c49617b7cbb6d9",
    f"{W17}/serial-k5-profile/c2/lane-1/prompt.json": "8775d6312326ad11f7cfdacf3a0467c797e2f73b46141b18e51192d631c52cc3",
    "w20-routes-closed/02-a-plain-q1-routes/rounds.jsonl": "1a6849e75b72d0d29249b4e8f0a00d340cab401011afd70c022aaa999ff30f4a",
    "configs/parity-15.json": "f2858b00f6bfd381f0df8028092e52bc72bd1ce60268dd9ef27575c91ae34776",
}
LAYERS = (1, 22)


def records(archive, name):
    path = archive / name
    verify(path, PINS[name])
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return [json.loads(path.read_bytes())]


def query_ids(trace):
    anchor, = trace["prefill_output_ids"]
    inputs = []
    for step in trace["rounds"]:
        emits = step["emitted_ids"]
        if step["target_forward_rows"] != [1] * len(emits):
            raise ValueError("unexpected W17 singleton schedule")
        inputs.extend([anchor, *emits[:-1]])
        anchor = emits[-1]
    if inputs + [anchor] != trace["output_ids"]:
        raise ValueError("the W17 target inputs do not reconstruct its output sequence")
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--wave", choices=("c1", "c2"), help="reproduce one archived wave")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    import torch
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # noqa: F401

    sys.path.insert(0, str(ROOT))
    from tools.bench_hy4 import ids_digest
    from tools.hy4_reference_identity import VerifiedShards, release_shards
    from tools.hy4_reference_provenance import cpu_provenance
    from tools.hy4_reference_schedule import NormalTarget
    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import Checkpoint, TRANSFORMERS_SHA

    torch.set_num_threads(3)
    torch.set_default_device("cpu")
    observers = runpy.run_path(str(ROOT / "kernels/hy4_moe_cuda/checkpoint_case.py"))
    reads = lambda name: records(args.archive, name)
    plain, = reads(f"{W17}/plain-k0/c1/rounds.jsonl")
    c1, = reads(f"{W17}/serial-k5-profile/c1/rounds.jsonl")
    c2, *_ = reads(f"{W17}/serial-k5-profile/c2/rounds.jsonl")
    independent, = (t for t in reads(f"{W17}/independent-k5/c2/rounds.jsonl")
                    if t["prompt_ids_sha256"] == c2["prompt_ids_sha256"])
    route, *_ = reads("w20-routes-closed/02-a-plain-q1-routes/rounds.jsonl")
    w15_path = args.archive / "configs/parity-15.json"
    verify(w15_path, PINS["configs/parity-15.json"])
    w15 = json.loads(w15_path.read_bytes())
    if w15["suite"]["normal_decode_failed_stages"] != 0 or query_ids(plain) != query_ids(c1):
        raise ValueError("W15 normal-decode qualification or W17 policy witness differs")
    draft, = independent["rounds"]
    if (draft["target_forward_rows"] != [6] or draft["accepted"] != 5 or
            query_ids(c2) != independent["prefill_output_ids"] + draft["proposed_ids"]):
        raise ValueError("the W17 independent Q1 cohort no longer matches the serial prefix")

    schedules = []
    for wave, trace in (("c1", c1), ("c2", c2)):
        if args.wave and args.wave != wave:
            continue
        prompts = [p for lane in range(1 if wave == "c1" else 2)
                   for p in reads(f"{W17}/serial-k5-profile/{wave}/lane-{lane}/prompt.json")]
        prompt, = (p for p in prompts if p["sha256"] == trace["prompt_ids_sha256"])
        if ids_digest(prompt["token_ids"]) != prompt["sha256"]:
            raise ValueError("W17 warm prefix identity differs")
        if wave == "c1" and (route["prompt_ids_sha256"] != prompt["sha256"] or
                             route["output_ids"] != trace["output_ids"]):
            raise ValueError("W20 did not replay the same plain schedule")
        schedules.append((wave, prompt, query_ids(trace)))

    weights = Checkpoint(args.checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("expected pinned checkpoint metadata")
    prefix = tuple(f"model.layers.{i}." for i in range(max(LAYERS) + 1))
    shards = {shard for name, shard in weights.weight_map.items()
              if name in ("model.embed_tokens.weight", "model.norm.weight") or
              name.startswith(prefix + ("model.hc_head.",))}
    pins = release_shards()
    verified = VerifiedShards(weights.root, {s: pins[s] for s in sorted(shards)})
    weights._unverified_bytes = verified.read
    print(json.dumps(dict(verified_shards=len(shards), checkpoint=weights.metadata_revision)), flush=True)
    sealed = []
    for wave, prompt, query in schedules:
        past = prompt["token_ids"]
        target = Target(weights, "bf16")
        target.config.num_hidden_layers = max(LAYERS) + 1
        normal = NormalTarget(target)
        cache, _, _ = normal.advance(None, past, False)
        print(json.dumps(dict(warmed=wave, rows=len(past))), flush=True)
        original_layer = target.layer
        for step, token in enumerate(query):
            cases = {}
            for layer in LAYERS:
                case = dict(layer=layer, tokens=[token], past_rows=len(past) + step,
                            checkpoint=weights.metadata_revision, transformers=TRANSFORMERS_SHA,
                            cpu=cpu_provenance("bf16", target.math_contract),
                            prompt_ids_sha256=prompt["sha256"], source_pins=PINS)
                observers["instrument"](target, layer, case, residual=True)
                cases[layer] = case
            cache, _, _ = normal.advance(cache, [token], False)
            target.layer = original_layer
            for layer, case in cases.items():
                if wave == "c1":
                    observed, = route["rounds"][step]["target_forward_expert_ids_by_layer"]
                    if case["ids"] != observed[layer - 1]:
                        raise ValueError(f"W20 selected IDs differ for L{layer} row {step}")
                observers["verify_dot_order"](case, weights)
                path = args.out / f"L{layer}-{wave}-q1-{step}.json"
                path.write_text(json.dumps(case, allow_nan=False, separators=(",", ":")) + "\n")
                if wave == "c1":
                    sealed.append((str(path.resolve()), sha(path)))
                print(json.dumps(dict(case=path.name, sha256=sha(path), selected_ids=case["ids"])), flush=True)
    if sealed:
        prepare(args.out / "fixtures", args.checkpoint, sealed=sorted(sealed), singleton_residual=True)


if __name__ == "__main__":
    main()
