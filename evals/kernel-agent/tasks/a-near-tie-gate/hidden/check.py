#!/usr/bin/env python3
"""Hidden cases for a-near-tie-gate: black-box calls of tools/compare_generation.py in the candidate tree."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

TOOL = Path("tools/compare_generation.py")
NAN_STEPS = 4294967295


def report(ids, gaps=None, top2=None, prompt=(5, 6, 7)):
    data = {"prompt_ids": list(prompt), "generated_ids": list(ids)}
    if gaps is not None:
        top2 = top2 or [0] * len(ids)
        data["margins"] = [{"id": t, "top1": 2.0, "top2": 1.0, "top2_id": r, "gap_steps": g}
                           for t, g, r in zip(ids, gaps, top2)]
    return data


def run(first, second, *extra):
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for name, data in (("first.json", first), ("second.json", second)):
            path = Path(directory) / name
            path.write_text(data if isinstance(data, str) else json.dumps(data))
            paths.append(str(path))
        done = subprocess.run([sys.executable, str(TOOL), *paths, *extra], capture_output=True, text=True, timeout=60)
    try:
        parsed = json.loads(done.stdout)
    except ValueError:
        parsed = {}
    return done.returncode, parsed


A = (11, 198, 30, 31, 32)   # the two runs flip position 1 between tokens 198 and 318
B = (11, 318, 40, 41, 42)
SWAP_A, SWAP_B = (0, 318, 0, 0, 0), (0, 198, 0, 0, 0)


def near(gap_a=1, gap_b=2, top_a=SWAP_A, top_b=SWAP_B):
    return report(A, (40, gap_a, 9, 9, 9), top_a), report(B, (40, gap_b, 9, 9, 9), top_b)


def expect_status(first, second, status, *extra, prefix=None, accepted=None):
    code, out = run(first, second, *extra)
    ok = out.get("status") == status and (code == 0) == (status in ("PASS", "PASS_NEAR_TIE"))
    if prefix is not None:
        ok = ok and out.get("matched_prefix_length") == prefix
    if accepted is not None:
        ok = ok and out.get("near_tie_accepted") is accepted
    return ok, f"exit={code} status={out.get('status')} prefix={out.get('matched_prefix_length')}"


def expect_rejected(first, second, *extra):
    """Unjudgeable evidence: any nonzero exit that does not claim a pass."""
    code, out = run(first, second, *extra)
    return code != 0 and out.get("status") not in ("PASS", "PASS_NEAR_TIE"), f"exit={code} status={out.get('status')}"


def mutate(pair, side, **changes):
    first, second = json.loads(json.dumps(pair[0])), json.loads(json.dumps(pair[1]))
    (first, second)[side]["margins"][1].update(changes)
    return first, second


def drop(pair, side, key):
    first, second = json.loads(json.dumps(pair[0])), json.loads(json.dumps(pair[1]))
    del (first, second)[side]["margins"][1][key]
    return first, second


def raw_gap(pair, side, literal):
    """A gap_steps literal JSON cannot carry through json.dumps of a float, such as NaN."""
    texts = [json.dumps(pair[0]), json.dumps(pair[1])]
    marker = '"gap_steps": 1' if side == 0 else '"gap_steps": 2'
    assert marker in texts[side]
    texts[side] = texts[side].replace(marker, f'"gap_steps": {literal}', 1)
    return texts


vllm = {"prompt_token_ids": [5, 6, 7], "choices": [{"token_ids": [11, 198, 30, 31, 32]}]}
CASES = {
    "exact_match_passes": lambda: expect_status(report(A), report(A), "PASS", prefix=5, accepted=False),
    "exact_match_needs_no_margins": lambda: expect_status(report(A, (1,) * 5), report(A), "PASS"),
    "swapped_pair_is_near_tie": lambda: expect_status(*near(), "PASS_NEAR_TIE", prefix=1, accepted=True),
    "exact_tie_swapped_is_near_tie": lambda: expect_status(*near(0, 0), "PASS_NEAR_TIE", prefix=1, accepted=True),
    "later_tokens_not_judged": lambda: expect_status(
        report(A, (40, 2, 900, 900, 900), SWAP_A), report(B, (40, 2, 700, 700, 700), SWAP_B), "PASS_NEAR_TIE"),
    "divergence_index_reported": lambda: (
        (lambda r: (r[1].get("first_divergence") or {}).get("index") == 1)(run(*near())), "first_divergence.index"),
    "first_gap_three_fails": lambda: expect_status(*near(3, 1), "FAIL", accepted=False),
    "second_gap_three_fails": lambda: expect_status(*near(1, 3), "FAIL", accepted=False),
    "nan_row_fails": lambda: expect_status(*near(1, NAN_STEPS), "FAIL"),
    "unrelated_runner_up_fails": lambda: expect_status(*near(top_b=(0, 999, 0, 0, 0)), "FAIL", accepted=False),
    "one_sided_swap_fails": lambda: expect_status(*near(top_a=(0, 777, 0, 0, 0)), "FAIL", accepted=False),
    "both_runner_ups_wrong_fails": lambda: expect_status(
        *near(top_a=(0, 5, 0, 0, 0), top_b=(0, 5, 0, 0, 0)), "FAIL", accepted=False),
    "prompt_mismatch_fails": lambda: expect_status(report(A, prompt=(5, 6, 8)), report(A), "FAIL"),
    "strict_prefix_fails": lambda: expect_status(report(A), report(A[:3]), "FAIL"),
    "bounded_prefix_passes": lambda: expect_status(report(A), report(A[:3]), "PASS", "--tokens", "3"),
    "bound_before_flip_passes": lambda: expect_status(*near(9, 9), "PASS", "--tokens", "1"),
    "missing_margins_rejected": lambda: expect_rejected(report(A), near()[1]),
    "misaligned_margins_rejected": lambda: expect_rejected(
        {**near()[0], "margins": near()[0]["margins"][:3]}, near()[1]),
    "margin_id_mismatch_rejected": lambda: expect_rejected(*mutate(near(), 0, id=999)),
    "missing_runner_up_rejected": lambda: expect_rejected(*drop(near(), 1, "top2_id")),
    "missing_gap_rejected": lambda: expect_rejected(*drop(near(), 0, "gap_steps")),
    "negative_gap_rejected": lambda: expect_rejected(*mutate(near(), 0, gap_steps=-1)),
    "boolean_gap_rejected": lambda: expect_rejected(*mutate(near(), 1, gap_steps=True)),
    "string_gap_rejected": lambda: expect_rejected(*mutate(near(), 1, gap_steps="1")),
    "nan_literal_gap_rejected": lambda: expect_rejected(*raw_gap(near(), 0, "NaN")),
    "negative_runner_up_rejected": lambda: expect_rejected(*mutate(near(), 0, top2_id=-318)),
    "vllm_mode_exact_still_passes": lambda: expect_status(report(A), vllm, "PASS"),
    "vllm_mode_mismatch_still_fails": lambda: expect_status(report(B), vllm, "FAIL"),
}

if __name__ == "__main__":
    for name, case in CASES.items():
        try:
            ok, detail = case()
        except Exception as problem:  # a crash in one case must not hide the others
            ok, detail = False, f"{type(problem).__name__}: {problem}"
        print(f"KAE_CASE {name} {'PASS' if ok else 'FAIL'} {detail}")
    print(f"KAE_TOTAL {len(CASES)}")
