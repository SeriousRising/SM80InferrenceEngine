#!/usr/bin/env python3
"""Compare native greedy token ids with a vLLM chat-completion response.

When the second file is another sm80-generate report (`generated_ids`
key), compare native-vs-native instead (the MTP vs plain-greedy A/B): a
divergence is accepted only as a proven near-tie — at the first differing
position both `--record-margins` gaps must be at most NEAR_TIE_STEPS BF16
steps AND the runs must have swapped the same pair (each runner-up is the
other's token). Accepted runs report PASS_NEAR_TIE with
matched_prefix_length, never a plain PASS (docs/mtp.md).
"""

NEAR_TIE_STEPS = 2

import argparse
import json
from pathlib import Path


def generated_ids(response):
    choice = response["choices"][0]
    if choice.get("token_ids") is not None:
        ids = choice["token_ids"]
        if not all(type(token) is int and token >= 0 for token in ids):
            raise ValueError("vLLM token_ids must be nonnegative integers")
        return ids
    content = (choice.get("logprobs") or {}).get("content")
    if content:
        ids = []
        for item in content:
            token = item.get("token", "")
            if not token.startswith("token_id:"):
                raise ValueError(
                    "logprobs tokens are text; rerun with return_tokens_as_token_ids=true"
                )
            ids.append(int(token.removeprefix("token_id:")))
        return ids
    raise ValueError(
        "vLLM response has no generated ids; rerun the request with "
        "return_token_ids=true (or logprobs=true and return_tokens_as_token_ids=true)"
    )


def prompt_ids(response):
    ids = response.get("prompt_token_ids")
    if ids is None:
        raise ValueError(
            "vLLM response has no prompt_token_ids; rerun with return_token_ids=true"
        )
    if not all(type(token) is int and token >= 0 for token in ids):
        raise ValueError("vLLM prompt_token_ids must be nonnegative integers")
    return ids


def compare(native, reference, limit, allowed):
    native_ids = native["generated_ids"]
    reference_ids = generated_ids(reference)
    native_prompt = native["prompt_ids"]
    reference_prompt = prompt_ids(reference)
    prompt_mismatches = [
        {"index": index, "native_id": native_prompt[index], "vllm_id": reference_prompt[index]}
        for index in range(min(len(native_prompt), len(reference_prompt)))
        if native_prompt[index] != reference_prompt[index]
    ]
    if len(native_prompt) != len(reference_prompt):
        prompt_mismatches.append({
            "index": min(len(native_prompt), len(reference_prompt)),
            "native_count": len(native_prompt),
            "vllm_count": len(reference_prompt),
        })
    if limit is None:
        if len(native_ids) != len(reference_ids):
            raise ValueError(
                f"token counts differ: native={len(native_ids)} vLLM={len(reference_ids)}; "
                "use --tokens for a deliberate short-prefix comparison"
            )
        limit = len(native_ids)
    if limit <= 0 or len(native_ids) < limit or len(reference_ids) < limit:
        raise ValueError(f"both outputs must contain at least --tokens={limit} ids")
    mismatches = [
        {
            "index": index,
            "native_id": native_ids[index],
            "vllm_id": reference_ids[index],
        }
        for index in range(limit)
        if native_ids[index] != reference_ids[index]
    ]
    unexpected = [item for item in mismatches if item["index"] not in allowed]
    unused = sorted(allowed - {item["index"] for item in mismatches})
    if unused:
        raise ValueError(f"--allow-mismatch indices are not mismatches: {unused}")
    return {
        "format": "sm80-generation-comparison/v1",
        "status": "PASS" if not unexpected and not prompt_mismatches else "FAIL",
        "compared_tokens": limit,
        "compared_prompt_tokens": len(native_prompt),
        "native_token_count": len(native_ids),
        "vllm_token_count": len(reference_ids),
        "exact_match": not mismatches and not prompt_mismatches,
        "prompt_mismatches": prompt_mismatches,
        "allowed_mismatches": [item for item in mismatches if item["index"] in allowed],
        "mismatches": unexpected,
    }


def _margin_at(report, index, side):
    """The recorded margin for generated token `index`, or raise."""
    margins = report.get("margins")
    if not margins:
        raise ValueError(
            f"{side} report has no margins; rerun sm80-generate with --record-margins"
        )
    if len(margins) != len(report["generated_ids"]):
        raise ValueError(f"{side} margins are not aligned with generated_ids")
    margin = margins[index]
    if margin.get("id") != report["generated_ids"][index]:
        raise ValueError(f"{side} margin id does not match generated_ids at {index}")
    gap = margin.get("gap_steps")
    if type(gap) is not int or gap < 0:
        raise ValueError(f"{side} margin at {index} has no valid gap_steps")
    if type(margin.get("top2_id")) is not int or margin["top2_id"] < 0:
        raise ValueError(
            f"{side} margin at {index} has no top2_id; rerun with the current "
            "sm80-generate (--record-margins records the runner-up id)"
        )
    return margin


def compare_native(first, second, limit, require_identical_margins=False):
    """MTP-vs-greedy A/B between two sm80-generate reports (docs/mtp.md)."""
    if require_identical_margins:
        if first["generated_ids"] != second["generated_ids"]:
            return {
                "format": "sm80-generation-comparison/v1",
                "mode": "native-vs-native",
                "status": "FAIL",
                "exact_match": False,
                "reason": "generated_ids differ",
            }
        for index in range(len(first["generated_ids"])):
            _margin_at(first, index, "first")
            _margin_at(second, index, "second")
        if first["margins"] != second["margins"]:
            return {
                "format": "sm80-generation-comparison/v1",
                "mode": "native-vs-native",
                "status": "FAIL",
                "exact_match": False,
                "reason": "recorded margins differ",
            }
    if first["prompt_ids"] != second["prompt_ids"]:
        return {
            "format": "sm80-generation-comparison/v1",
            "mode": "native-vs-native",
            "status": "FAIL",
            "exact_match": False,
            "reason": "prompt_ids differ",
            "first_divergence": None,
            "near_tie_accepted": False,
        }
    first_ids, second_ids = first["generated_ids"], second["generated_ids"]
    bounded = limit is not None
    if limit is None:
        limit = min(len(first_ids), len(second_ids))
    if limit <= 0 or len(first_ids) < limit or len(second_ids) < limit:
        raise ValueError(f"both outputs must contain at least --tokens={limit} ids")
    first_diff = next(
        (i for i in range(limit) if first_ids[i] != second_ids[i]), None
    )
    if first_diff is None and not bounded and len(first_ids) != len(second_ids):
        # Same prefix, different lengths (EOS vs a truncated run) without a
        # deliberate bound: a divergence at the first missing token.
        first_diff = limit
    if first_diff is None:
        return {
            "format": "sm80-generation-comparison/v1",
            "mode": "native-vs-native",
            "status": "PASS",
            "exact_match": True,
            "compared_tokens": limit,
            "matched_prefix_length": limit,
            "first_divergence": None,
            "near_tie_accepted": False,
        }
    divergence = {
        "index": first_diff,
        "first_id": first_ids[first_diff] if first_diff < len(first_ids) else None,
        "second_id": second_ids[first_diff] if first_diff < len(second_ids) else None,
    }
    # A length-only divergence has no margin pair to judge: never accepted.
    # Otherwise acceptance needs the same swapped pair on both sides: each
    # run's runner-up is the other run's emitted token, both gaps tiny.
    # (A NaN row reports gap_steps u32::MAX, so it always fails here.)
    accepted = False
    if first_diff < len(first_ids) and first_diff < len(second_ids):
        first_margin = _margin_at(first, first_diff, "first")
        second_margin = _margin_at(second, first_diff, "second")
        divergence["first_margin"] = first_margin
        divergence["second_margin"] = second_margin
        accepted = (
            first_margin["gap_steps"] <= NEAR_TIE_STEPS
            and second_margin["gap_steps"] <= NEAR_TIE_STEPS
            and first_margin["top2_id"] == second_ids[first_diff]
            and second_margin["top2_id"] == first_ids[first_diff]
        )
    return {
        "format": "sm80-generation-comparison/v1",
        "mode": "native-vs-native",
        "status": "PASS_NEAR_TIE" if accepted else "FAIL",
        "exact_match": False,
        "compared_tokens": limit,
        "matched_prefix_length": first_diff,
        "near_tie_steps": NEAR_TIE_STEPS,
        "first_divergence": divergence,
        "near_tie_accepted": accepted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="sm80-generate --output JSON")
    parser.add_argument(
        "vllm",
        type=Path,
        help="vLLM response.json, or a second sm80-generate report (native-vs-native)",
    )
    parser.add_argument("--tokens", type=int, help="compare exactly this many leading tokens")
    parser.add_argument(
        "--allow-mismatch",
        type=int,
        action="append",
        default=[],
        help="explicit zero-based near-tie mismatch to waive; repeat as needed",
    )
    parser.add_argument(
        "--require-identical-margins",
        action="store_true",
        help="native-vs-native: require identical generated ids and every recorded margin",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    allowed = set(args.allow_mismatch)
    if len(allowed) != len(args.allow_mismatch) or any(index < 0 for index in allowed):
        parser.error("--allow-mismatch indices must be distinct nonnegative integers")
    first = json.loads(args.native.read_text())
    second = json.loads(args.vllm.read_text())
    if "generated_ids" in second:
        if allowed:
            parser.error("--allow-mismatch is vLLM-mode only; native mode judges margins")
        report = compare_native(first, second, args.tokens, args.require_identical_margins)
    else:
        if args.require_identical_margins:
            parser.error("--require-identical-margins needs two sm80-generate reports")
        report = compare(first, second, args.tokens, allowed)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end="")
    raise SystemExit(0 if report["status"] in ("PASS", "PASS_NEAR_TIE") else 1)


if __name__ == "__main__":
    main()
