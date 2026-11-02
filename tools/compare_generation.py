#!/usr/bin/env python3
"""Compare native greedy token ids with a vLLM chat-completion response."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="sm80-generate --output JSON")
    parser.add_argument("vllm", type=Path, help="vLLM response.json")
    parser.add_argument("--tokens", type=int, help="compare exactly this many leading tokens")
    parser.add_argument(
        "--allow-mismatch",
        type=int,
        action="append",
        default=[],
        help="explicit zero-based near-tie mismatch to waive; repeat as needed",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    allowed = set(args.allow_mismatch)
    if len(allowed) != len(args.allow_mismatch) or any(index < 0 for index in allowed):
        parser.error("--allow-mismatch indices must be distinct nonnegative integers")
    report = compare(
        json.loads(args.native.read_text()),
        json.loads(args.vllm.read_text()),
        args.tokens,
        allowed,
    )
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end="")
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
