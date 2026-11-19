"""Generate archived prompt fixtures offline and compare two native release binaries."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import tempfile
from typing import NamedTuple


HELPER = Path(__file__).resolve()
CORPUS_SHA = "7adeafe169dc4f3c1dadfe25ab1f91474be5920a6e5bc77e8c597e72a5074470"


class Case(NamedTuple):
    width: int
    ids: int
    samples: int
    ids_sha: str
    request_sha: str
    reply_sha: str


CASES = {
    "8k": Case(33_000, 8_381, 61,
               "cbdf0c1d05fb817b1eb9e4bac91dc42e0498e583f824fd6e65dbdcd98019bdc0",
               "2d3186ad615c5254809002d0fb6c21e2f8a1c2e3a5f554d0ab7153cad9df4ea4",
               "6af030644ccee436424a87b65665b8a0131148ea8ae7f2c5a4583b0f0ef5633e"),
    "96k": Case(330_000, 96_137, 41,
                "62ce9f6cdf0c48c5cf506acd2ece9664c8ebfd67b1d1d3304767117d467a11d8",
                "2ded5d66378346083126000c7ba7807abb0c0c47a69b67b6637e3d9d40d08d61",
                "38a6963db7b740a9a16f0d55cdad84cd6380a57af1f817c3f85b54d5f7e08bbb"),
    "185k": Case(625_000, 184_715, 41,
                 "04c854cbabb4f746c3a472bea6eca46ce553efcef2cccc1058ee7fa63a5311cd",
                 "947eb8069c28cce105082cc19a76a12ad68f7ebc7aea4858b69fd5b3aa3198a0",
                 "99d5061a30be266331ac9e223d644d633f65f716365a5c54f5b14786e8a21d7d"),
}


def make_fixtures(directory, corpus, checkpoint):
    raw = corpus.read_bytes()
    if sha256(raw).hexdigest() != CORPUS_SHA:
        raise ValueError("corpus differs from the registered archive")
    doc = raw.decode("utf-8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    from tokenize_prompt import serve_one

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    for depth, case in CASES.items():
        excerpt = doc[:case.width]
        if depth == "185k":
            content = f"Study document {case.width} family 0.\n{excerpt}\n\nSummarize the main finding in your own words."
        else:
            content = (
                f"SM80 study {depth} document 0.\n{excerpt}\n\n"
                "Write a detailed explanation of at least 800 words. "
                "Which work did the architecture assign to Bend, Rust, and CUDA?"
            )
        request = dict(op="encode_chat", messages=[dict(role="user", content=content)],
                       tools=[], chat_template_kwargs={"enable_thinking": False})
        payload = json.dumps(request, ensure_ascii=False).encode()
        response = serve_one(tokenizer, payload)
        if "error" in response:
            raise ValueError(f"{depth} tokenizer error: {response['error']}")
        ids = response["prompt_ids"]
        reply = (json.dumps(response, ensure_ascii=False) + "\n").encode()
        if (len(ids) != case.ids
                or sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest() != case.ids_sha
                or sha256(payload).hexdigest() != case.request_sha
                or sha256(reply).hexdigest() != case.reply_sha):
            raise ValueError(f"{depth} fixture differs from archived request, IDs, or reply")
        fixture = directory / depth
        fixture.mkdir()
        (fixture / "request.json").write_bytes(payload)
        (fixture / "reply.json").write_bytes(reply)


def serve(fixture):
    expected = json.loads((fixture / "request.json").read_bytes())
    reply = (fixture / "reply.json").read_bytes()
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if request == {"op": "decode_marked", "ids": []}:
            sys.stdout.buffer.write(b'{"text": ""}\n')
        else:
            # JSON false and numeric zero compare equal in Python. The chat
            # template distinguishes them. This is the fixture's only flag.
            if request != expected or request["chat_template_kwargs"]["enable_thinking"] is not False:
                raise ValueError("full encode_chat request differs from fixture")
            sys.stdout.buffer.write(reply)
        sys.stdout.buffer.flush()


def run_pairs(args, directory, output):
    os.sched_setaffinity(0, {args.cpu})
    binaries = {"stock": args.stock.resolve(), "candidate": args.candidate.resolve()}
    print(json.dumps(dict(cpu=args.cpu, python=sys.version.split()[0],
                          binary_sha256={arm: sha256(path.read_bytes()).hexdigest()
                                         for arm, path in binaries.items()},
                          fixture_ids={depth: case.ids for depth, case in CASES.items()})), file=output, flush=True)
    depths = list(CASES)
    for pair in range(8):
        order = list(binaries) if pair % 2 == 0 else list(reversed(binaries))
        offset = pair % len(depths)
        for depth in depths[offset:] + depths[:offset]:
            case = CASES[depth]
            timings = {}
            for arm in order:
                response = subprocess.check_output([
                    binaries[arm], sys.executable, HELPER, directory / depth, str(case.samples),
                ])
                result = json.loads(response)
                if result["ids"] != case.ids or len(result["wall_ns"]) != case.samples:
                    raise ValueError(f"{arm} {depth} pair {pair + 1} returned an incomplete replay")
                timings[arm] = result["wall_ns"]
            saving_ms = (median(timings["stock"]) - median(timings["candidate"])) / 1e6
            print(json.dumps(dict(depth=depth, pair=pair + 1, order=order, wall_ns=timings,
                                  saving_ms=saving_ms)), file=output, flush=True)


def publish_pairs(args, directory):
    if args.out is None:
        run_pairs(args, directory, sys.stdout)
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent) as pending:
        run_pairs(args, directory, pending)
        pending.flush()
        os.link(pending.name, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="generate fixtures and run eight pairs")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--out", type=Path, help="publish the complete NDJSON receipt to a new file")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        serve(args.checkpoint_dir)
        return
    if not args.execute:
        print("Dry run. Pass --execute with --corpus, --checkpoint-dir, --stock, --candidate, and --cpu.")
        return
    if None in (args.corpus, args.checkpoint_dir, args.stock, args.candidate, args.cpu):
        parser.error("--execute requires --corpus, --checkpoint-dir, --stock, --candidate, and --cpu")
    if not args.checkpoint_dir.is_dir():
        parser.error("--checkpoint-dir must be a local tokenizer directory")
    if args.out is not None and os.path.lexists(args.out):
        parser.error("--out must be a new file")
    scratch = HELPER.parents[1] / ".local"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prompt-id-fixtures.", dir=scratch) as temp:
        directory = Path(temp)
        make_fixtures(directory, args.corpus, args.checkpoint_dir)
        publish_pairs(args, directory)


if __name__ == "__main__":
    main()
