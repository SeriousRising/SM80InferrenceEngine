"""Generate the desktop PyTorch short-prefix RoPE control. Run with PYTHONPATH=.

Input is the released config.json. No weights, tokens or capture are read. The
binary layout is little-endian FP32 [indexed/sliding, position, pair, sin/cos].
The normal engine computes its own frequencies. Only hy4-forward on CPU accepts
this file, with --reference-rope and a pinned content digest.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tools.hy4_reference_provenance import cpu_provenance
from tools.hy4_reference_target import SOURCE_DIGESTS, hf
from tools.hy4_reference_weights import METADATA, REVISION, TRANSFORMERS_SHA


POSITIONS = 128
LAYERS = ("indexed_attention", "sliding_attention")


@torch.inference_mode()
def generate(config_bytes):
    if hashlib.sha256(config_bytes).hexdigest() != METADATA["config.json"]:
        raise ValueError("expected the pinned release config.json")
    for module, expected in SOURCE_DIGESTS.items():
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError(f"expected Transformers revision {TRANSFORMERS_SHA}")
    config = hf.HYV4FlashTextConfig.from_dict(json.loads(config_bytes)["text_config"])
    if set(config.layer_types) != set(LAYERS):
        raise ValueError("unexpected release attention geometry")
    rotary = hf.HYV4FlashRotaryEmbedding(config).eval()
    indices = torch.arange(POSITIONS).reshape(1, 1, -1).expand(3, 1, -1)

    def phases(layer, positions, dtype):
        # The upstream text operator reads x.device and returns FP32 for either dtype.
        cos, sin = rotary(torch.empty(0, dtype=dtype), positions, layer_type=layer)
        for phase in (sin, cos):
            if (phase.shape != (1, positions.shape[-1], 64) or phase.dtype != torch.float32
                    or not torch.equal(phase[..., :32], phase[..., 32:])):
                raise ValueError("unexpected text rotary layout")
        return torch.stack((sin[0, :, :32], cos[0, :, :32]), dim=-1).contiguous()

    planes = []
    for layer in LAYERS:
        full = phases(layer, indices, torch.float32)
        for dtype in (torch.bfloat16, torch.float32):
            for stop in range(1, POSITIONS + 1):
                for window in (slice(0, stop), slice(stop - 1, stop)):
                    actual = phases(layer, indices[..., window], dtype)
                    if not torch.equal(actual.view(torch.int32), full[window].view(torch.int32)):
                        raise ValueError(f"rotary phases depend on the shape at {layer} {window} {dtype}")
        planes.append(full)
    return torch.stack(planes).numpy().astype("<f4", copy=False).tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="create a new raw table (default only computes its digest)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = generate(args.config.read_bytes())
    if args.output:
        with args.output.open("xb") as out:
            out.write(data)
    print(json.dumps({
        "format": "hy4-text-rotary-desktop-v1", "shape": [2, POSITIONS, 32, 2],
        "layer_order": LAYERS, "component_order": ["sin", "cos"], "dtype": "F32-LE",
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "checkpoint_revision": REVISION, "config_sha256": METADATA["config.json"],
        "transformers_revision": TRANSFORMERS_SHA,
        "sources": {m.__name__: h for m, h in SOURCE_DIGESTS.items()},
        "cpu_provenance": cpu_provenance("fp32", "production"),
        "validation": "all text prefixes and absolute singleton positions, for both dtypes and layer types",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
