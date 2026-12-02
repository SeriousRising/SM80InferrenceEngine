"""Recount W17 routed singleton work from sealed scopes and CUDA events."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

W17 = "parity-20261202T065732Z/w17-native"
PROFILE_SHA256 = "b77610f90fa45dd226fc9b092294b392203f990342042295791b3f45e9c1333c"
LAYERS = (21, 20)  # Profile A, dense L0 on rank 0.
W, TOP = 1536, 16
SCOPES = {
    ("hy4_fidelity_counts", (1, 1, 1)): "counts",
    ("hy4_fidelity_expert", (W // 32, TOP, 1)): "gate_up_down",
    ("hy4_swiglu", (TOP * W // 256, 1, 1)): "activation",
    ("hy4_reduce", (W // 256, 1, 1)): "weighted_reduce",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def round_work(run, policy, wave):
    traces = [json.loads(line) for line in (run / policy / wave / "rounds.jsonl").read_text().splitlines()]
    rows = [step["target_forward_rows"] for trace in traces for step in trace["rounds"]]
    expected_policy = {"plain-k0": "plain-q1", "independent-k5": "independent-q1"}.get(policy, "serial-q1")
    if any(t["verification_policy"] != expected_policy for t in traces):
        raise ValueError("unexpected W17 verification policy")
    if expected_policy != "independent-q1" and any(set(r) != {1} for r in rows):
        raise ValueError("non-singleton forward in W17 plain or serial policy")
    count = sum(map(sum, rows))
    leg = run / policy / wave / "run.json"
    http = json.loads(leg.read_bytes())
    if not http["passed"]:
        raise ValueError("W17 wave did not pass")
    return dict(target_ticket_shapes=rows, target_rows=count, routed_layers_by_rank=[count * n for n in LAYERS],
                http_wall_s=http["wall_s"], rounds_sha256=digest(leg.with_name("rounds.jsonl")))


def verify_cells(profile, wave, target_rows):
    summary_path = profile / wave / "cuda-events.json"
    summary = json.loads(summary_path.read_bytes())
    if not summary["coverage"]["attribution_complete"] or summary["every"] != 16:
        raise ValueError("unexpected W17 sampled event coverage")
    ids = set(summary["coverage"]["observed_request_ids"])
    stats = {str(rank): defaultdict(lambda: [0, 0, 0.0]) for rank in range(len(LAYERS))}
    with (profile / "cuda-profile.jsonl").open("rb") as f:
        f.seek(summary["from_byte"])
        while f.tell() < summary["through_byte"]:
            record = json.loads(f.readline())
            if record["record"] != "fence":
                continue
            for batch in record["batches"]:
                for obs in batch["observations"]:
                    scope = obs["scope"]
                    if not scope or scope["phase"] != "verify":
                        continue
                    if scope["response_id"] not in ids or scope["rows"] != 1:
                        raise ValueError("unexpected request or width in W17 serial verify")
                    if any(obs[k] for k in ("failed_dispatch", "dropped_samples", "incomplete")):
                        raise ValueError("incomplete W17 observation")
                    dispatch = obs["dispatch"]
                    stage = SCOPES.get((dispatch["name"], tuple(dispatch.get("grid") or ())))
                    if stage:
                        cell = stats[str(record["rank"])][stage]
                        cell[0] += obs["eligible"]
                        cell[1] += obs["timed"]
                        cell[2] += obs["cuda_ms_sum"] or 0.0
        if f.tell() != summary["through_byte"]:
            raise ValueError("W17 interval ends mid-record")
    report = {}
    for rank, stages in stats.items():
        layers = target_rows * LAYERS[int(rank)]
        if any(stages[name][0] != layers * (3 if name == "gate_up_down" else 1) for name in SCOPES.values()):
            raise ValueError(f"W17 rank {rank} routed dispatch counts differ from the target schedule")
        report[rank] = {name: dict(eligible=eligible, sampled=sampled, sampled_ms=ms,
                                  sample_mean_us=ms * 1000 / sampled if sampled else None)
                        for name, (eligible, sampled, ms) in stages.items()}
    return dict(summary_sha256=digest(summary_path), ranks=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run = args.archive / W17
    profile = run / "serial-k5-profile"
    profile_sha = digest(profile / "cuda-profile.jsonl")
    if profile_sha != PROFILE_SHA256:
        raise ValueError("the W17 profile does not match the archived analysis")
    waves = {}
    for wave in ("c1", "c2"):
        policies = {policy: round_work(run, policy, wave) for policy in
                    ("plain-k0", "serial-k5-control", "serial-k5-profile", "independent-k5")}
        if len({p["target_rows"] for key, p in policies.items() if key != "independent-k5"}) != 1:
            raise ValueError("W17 plain and serial policies did not cover the same target row counts")
        waves[wave] = dict(policies=policies, serial_events=verify_cells(profile, wave, policies["serial-k5-profile"]["target_rows"]))
    print(json.dumps(dict(profile_sha256=profile_sha, event_period=16, waves=waves), indent=2))


if __name__ == "__main__":
    main()
