"""Capture trained L1 MoE operands for the sealed W17 M45 and W16 M64 prompts."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
W17 = ".local/hillclimb-hy4/profiler-physical/short-waves.json"
W16 = ".local/w16-cpu-reference/prepared/A-0.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # noqa: F401

    sys.path.insert(0, str(ROOT))
    instrument = runpy.run_path(str(ROOT / "kernels/hy4_moe_cuda/checkpoint_case.py"))["instrument"]
    from tools.bench_hy4 import Codec, ids_digest
    from tools.hy4_reference_identity import VerifiedShards, release_shards
    from tools.hy4_reference_provenance import cpu_provenance
    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import Checkpoint, TRANSFORMERS_SHA

    torch.set_num_threads(3)
    short = json.loads((ROOT / W17).read_bytes())["waves"]["c2"][0]
    codec = Codec(ROOT / ".local/hy4-serve-language")
    short_ids = codec.encode(codec.render(short["request"]["messages"][0]["content"]))
    math = json.loads((ROOT / W16).read_bytes())
    prompts = [
        (45, short_ids, short["prompt_ids_sha256"], W17),
        (64, math["prompt_ids"], math["prompt_ids_sha256"], W16),
    ]
    weights = Checkpoint(args.checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("checkpoint metadata is not the pinned release")
    shards = {shard for name, shard in weights.weight_map.items()
              if name == "model.embed_tokens.weight" or name.startswith(("model.layers.0.", "model.layers.1."))}
    pins = release_shards()
    verified = VerifiedShards(weights.root, {s: pins[s] for s in sorted(shards)})
    weights._unverified_bytes = verified.read
    args.out.mkdir(parents=True, exist_ok=True)
    for rows, ids, digest, source in prompts:
        if ids_digest(ids) != digest or len(ids) < rows:
            raise ValueError(f"M{rows} prompt identity mismatch")
        tokens = ids[:rows]
        target = Target(weights, "bf16")
        case = dict(layer=1, tokens=tokens, checkpoint=weights.metadata_revision,
                    transformers=TRANSFORMERS_SHA, cpu=cpu_provenance("bf16", target.math_contract),
                    prompt_source=source, prompt_ids_sha256=digest, chunk_ids_sha256=ids_digest(tokens))
        instrument(target, 1, case, residual=True)
        target.run(target.begin(tokens), 2)
        case.update(weight_provenance=weights.provenance,
                    weight_evidence=json.loads(weights.weight_evidence()),
                    used_release_shards=verified.pins)
        path = args.out / f"L1-m{rows}.json"
        data = (json.dumps(case, allow_nan=False, separators=(",", ":")) + "\n").encode()
        with path.open("xb") as f:
            f.write(data)
        print(json.dumps(dict(case=path.name, M=rows, sha256=hashlib.sha256(data).hexdigest())), flush=True)


if __name__ == "__main__":
    main()
