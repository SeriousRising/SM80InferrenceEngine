#!/usr/bin/env python3
"""Build an NVFP4 checkpoint for a BF16 finetune, using its base model's NVFP4 release as the layout.

The output keeps the template's shard files, tensor names, shapes and offsets, so every loader that
accepts the base release accepts the finetune. Routed experts become NVFP4 with one global scale per
expert and a block scale chosen by squared error. The PLE n-gram table becomes FP8 at the template's
scale. Every other tensor is copied from the finetune. Static activation scales (`input_scale`) come
from the template: they are not recalibrated, and the W4A16 kernels used on SM80 ignore them.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_package import Checkpoint, _E2M1_MAGNITUDES, _e4m3_values

EXPERT = re.compile(r"(.*\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(\w+)$")
NGRAM = re.compile(r".*\.ngram_embedding\.shard_\d+\.weight$")
SCALE_STEPS = 9  # Block scales tried, from the no-clipping value downward.


def quantize(values, group_size=16):
    """[expert, rows, columns] floats -> packed nibbles, E4M3 block scales, global scales, SQNR in dB."""
    experts, rows, columns = values.shape
    values = values.float()
    table = torch.tensor(_e4m3_values(), device=values.device)
    magnitudes = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32, device=values.device)
    midpoints = (magnitudes[:-1] + magnitudes[1:]) / 2
    global_scale = values.abs().amax(dim=(1, 2)) / (6 * 448)
    global_scale = torch.where(global_scale > 0, global_scale, torch.ones_like(global_scale))
    groups = values.reshape(experts, -1, group_size)
    ideal = groups.abs().amax(2) / (6 * global_scale[:, None])
    top = torch.searchsorted(table, ideal.contiguous()).clamp(max=126)
    best = torch.full_like(ideal, torch.inf)
    scales = torch.zeros_like(top)
    codes = torch.zeros(groups.shape, dtype=torch.uint8, device=values.device)
    for step in range(SCALE_STEPS):
        trial = (top - step).clamp(min=1)
        width = (table[trial] * global_scale[:, None])[..., None]
        index = torch.bucketize(groups.abs() / width, midpoints)
        error = (magnitudes[index] * width - groups.abs()).square().sum(2)
        better = error < best
        best = torch.where(better, error, best)
        scales = torch.where(better, trial, scales)
        codes = torch.where(better[..., None], index.to(torch.uint8), codes)
    codes = (codes | (groups < 0).to(torch.uint8) << 3).reshape(experts, rows, columns)
    sqnr = 10 * torch.log10(groups.square().sum((1, 2)) / best.sum(1))
    return (
        codes[..., 0::2] | codes[..., 1::2] << 4,
        scales.to(torch.uint8).reshape(experts, rows, columns // group_size),
        global_scale,
        sqnr,
    )


def floats(tensor, device):
    data = torch.frombuffer(bytearray(tensor.read()), dtype={"bf16": torch.bfloat16, "f32": torch.float32}[tensor.dtype])
    return data.reshape(tensor.shape).to(device)


class Experts:
    """Quantized experts of the most recent layers; a layer can span two template shards."""

    def __init__(self, source, device):
        self.source, self.device, self.layers, self.sqnr = source, device, {}, []

    def layer(self, prefix):
        if prefix not in self.layers:
            while len(self.layers) >= 3:
                self.layers.pop(next(iter(self.layers)))
            result = {}
            for kind in ("gate_up", "down"):
                values = floats(self.source.tensor(f"{prefix}.{kind}_proj"), self.device)
                parts = [quantize(chunk) for chunk in values.split(16)]
                *arrays, sqnr = (torch.cat(column).cpu() for column in zip(*parts))
                self.sqnr.append(sqnr)
                result[kind] = [array.numpy() for array in arrays]
            self.layers[prefix] = result
        return self.layers[prefix]

    def data(self, prefix, expert, projection, suffix):
        arrays = self.layer(prefix)["down" if projection == "down" else "gate_up"]
        array = arrays[("weight", "weight_scale", "weight_scale_2").index(suffix)][expert]
        if projection != "down" and suffix != "weight_scale_2":
            half = array.shape[0] // 2
            array = array[:half] if projection == "gate" else array[half:]
        return np.ascontiguousarray(array).tobytes()


def convert(source_root, template_root, output_root, device):
    source, template, output = Checkpoint(source_root), Checkpoint(template_root), Path(output_root)
    output.mkdir()
    experts = Experts(source, device)
    counts = {"copied": 0, "experts": 0, "input_scale": 0, "ngram": 0, "ngram_bytes_changed": 0}
    used = set()
    for name in sorted(set(template.weight_map.values())):
        entries = [template.tensor(key) for key, shard in template.weight_map.items() if shard == name]
        entries.sort(key=lambda tensor: tensor.start)
        data_start = entries[0].shard.data_start
        with open(Path(template_root) / name, "rb") as original, open(output / name, "wb") as target:
            target.write(original.read(data_start))
            for tensor in entries:
                match = EXPERT.match(tensor.name)
                if match and match[4] == "input_scale":
                    data = tensor.read()
                    counts["input_scale"] += 1
                elif match:
                    data = experts.data(match[1], int(match[2]), match[3], match[4])
                    used.update(f"{match[1]}.{kind}_proj" for kind in ("gate_up", "down"))
                    counts["experts"] += 1
                elif NGRAM.match(tensor.name) and tensor.dtype == "fp8e4m3":
                    scale_name = tensor.name.rsplit(".shard_", 1)[0] + ".weight_scale"
                    scale = floats(template.tensor(scale_name), device).float()
                    encoded = (floats(source.tensor(tensor.name), device).float() / scale).to(torch.float8_e4m3fn)
                    if not torch.isfinite(encoded.float()).all():
                        raise ValueError(f"{tensor.name}: values exceed the template's FP8 scale")
                    encoded = encoded.view(torch.uint8).cpu().numpy()
                    old = np.frombuffer(tensor.read(), np.uint8).reshape(encoded.shape)
                    counts["ngram_bytes_changed"] += int((old != encoded).sum())
                    data = encoded.tobytes()
                    used.add(tensor.name)
                    counts["ngram"] += 1
                elif tensor.name.endswith(".ngram_embedding.weight_scale"):
                    data = tensor.read()
                else:
                    new = source.tensor(tensor.name)
                    if (new.dtype, new.shape) != (tensor.dtype, tensor.shape):
                        raise ValueError(f"{tensor.name}: finetune and template disagree")
                    data = new.read()
                    used.add(tensor.name)
                    counts["copied"] += 1
                if target.tell() != data_start + tensor.start or len(data) != tensor.byte_length:
                    raise ValueError(f"{tensor.name}: template layout mismatch")
                target.write(data)
        print(name, counts, flush=True)
    if missing := source.weight_map.keys() - used:
        raise ValueError(f"finetune tensors not written: {sorted(missing)[:5]}")
    for path in Path(source_root).iterdir():
        if path.is_file() and path.suffix in (".json", ".py", ".model", ".md") and "safetensors" not in path.name:
            shutil.copy2(path, output)
    if (Path(source_root) / "tokenizer-compat").is_dir():
        shutil.copytree(Path(source_root) / "tokenizer-compat", output / "tokenizer-compat")
    old, new = (json.loads((Path(root) / "config.json").read_text()) for root in (template_root, source_root))
    new["quantization_config"] = old["quantization_config"]
    (output / "config.json").write_text(json.dumps(new, indent=2) + "\n")
    for name in ("model.safetensors.index.json", "hf_quant_config.json"):
        shutil.copy2(Path(template_root) / name, output)
    sqnr = torch.cat(experts.sqnr)
    counts.update(sqnr_db_mean=round(sqnr.mean().item(), 3), sqnr_db_min=round(sqnr.min().item(), 3))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="BF16 finetune directory")
    parser.add_argument("--template", required=True, help="NVFP4 release of the base model")
    parser.add_argument("--output", required=True, help="new directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with torch.inference_mode():
        print(json.dumps(convert(args.source, args.template, args.output, args.device)))


if __name__ == "__main__":
    main()
