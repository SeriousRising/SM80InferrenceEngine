import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from export_package import Checkpoint, quantize_nvfp4
    from reference_layer0 import dequantize_nvfp4
    from requantize_finetune import convert, quantize

EXPERTS = "model.language_model.layers.0.mlp.experts"
NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def write_checkpoint(root, tensors, config):
    root.mkdir()
    header, payload = {}, b""
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    encoded = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "hf_quant_config.json").write_text("{}")
    (root / "config.json").write_text(json.dumps(config))


@unittest.skipIf(torch is None, "torch is not installed")
class RequantizeFinetuneTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.gate_up = (rng.standard_normal((2, 64, 64)) * 0.02).astype(np.float32)
        self.down = (rng.standard_normal((2, 64, 32)) * 0.02).astype(np.float32)
        self.ngram = np.array([[0.5, -0.25], [0.125, 1.0]], np.float32)

    def test_scale_search_never_loses_to_no_clipping_scales(self):
        packed, scales, global_scale, sqnr = quantize(torch.from_numpy(self.gate_up))
        for expert in range(2):
            values = self.gate_up[expert]
            ours = dequantize_nvfp4(packed[expert].numpy(), scales[expert].numpy(), global_scale[expert].numpy())
            plain = dequantize_nvfp4(*quantize_nvfp4(values))
            error = ((ours - values) ** 2).reshape(-1, 16).sum(1)
            plain_error = ((plain - values) ** 2).reshape(-1, 16).sum(1)
            self.assertTrue((error <= plain_error * 1.0001 + 1e-12).all())
            measured = 10 * np.log10((values**2).sum() / error.sum())
            self.assertAlmostEqual(measured, sqnr[expert].item(), places=2)

    def test_output_keeps_template_layout_and_finetune_values(self):
        source = {
            f"{EXPERTS}.gate_up_proj": ("BF16", [2, 64, 64], bf16(self.gate_up)),
            f"{EXPERTS}.down_proj": ("BF16", [2, 64, 32], bf16(self.down)),
            f"{NGRAM}.shard_0.weight": ("BF16", [2, 2], bf16(self.ngram)),
            "lm_head.weight": ("BF16", [2], bf16([1.5, -2.0])),
        }
        template = {"lm_head.weight": ("BF16", [2], bytes(4))}
        for expert in range(2):
            for projection, rows, columns in (("down", 64, 32), ("gate", 32, 64), ("up", 32, 64)):
                name = f"{EXPERTS}.{expert}.{projection}_proj"
                template[f"{name}.input_scale"] = ("F32", [], struct.pack("<f", 7.0))
                template[f"{name}.weight"] = ("U8", [rows, columns // 2], bytes(rows * columns // 2))
                template[f"{name}.weight_scale"] = ("F8_E4M3", [rows, columns // 16], bytes(rows * columns // 16))
                template[f"{name}.weight_scale_2"] = ("F32", [], bytes(4))
        template[f"{NGRAM}.shard_0.weight"] = ("F8_E4M3", [2, 2], bytes(4))
        template[f"{NGRAM}.weight_scale"] = ("F32", [1], struct.pack("<f", 0.25))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_checkpoint(root / "source", source, {"text_config": {"a": 1}})
            write_checkpoint(root / "template", template, {"quantization_config": {"q": 1}})
            convert(root / "source", root / "template", root / "out", "cpu")
            self.assertEqual(
                json.loads((root / "out/config.json").read_text()),
                {"text_config": {"a": 1}, "quantization_config": {"q": 1}},
            )
            out, old = Checkpoint(root / "out"), Checkpoint(root / "template")
            self.addCleanup(out.close)
            self.addCleanup(old.close)
            out.tensor("lm_head.weight"), old.tensor("lm_head.weight")
            self.assertEqual(
                out.shards["model.safetensors"].entries, old.shards["model.safetensors"].entries
            )
            self.assertEqual(out.tensor("lm_head.weight").read(), bf16([1.5, -2.0]))
            encoded = np.frombuffer(out.tensor(f"{NGRAM}.shard_0.weight").read(), np.uint8)
            decoded = torch.from_numpy(encoded.copy()).view(torch.float8_e4m3fn).float().numpy() * 0.25
            np.testing.assert_array_equal(decoded.reshape(2, 2), self.ngram)
            for expert in range(2):
                parts = {}
                for projection, rows, columns in (("down", 64, 32), ("gate", 32, 64), ("up", 32, 64)):
                    name = f"{EXPERTS}.{expert}.{projection}_proj"
                    parts[projection] = dequantize_nvfp4(
                        np.frombuffer(out.tensor(f"{name}.weight").read(), np.uint8).reshape(rows, -1),
                        np.frombuffer(out.tensor(f"{name}.weight_scale").read(), np.uint8).reshape(rows, -1),
                        np.frombuffer(out.tensor(f"{name}.weight_scale_2").read(), "<f4")[0],
                    )
                    self.assertEqual(out.tensor(f"{name}.input_scale").read(), struct.pack("<f", 7.0))
                fused = np.concatenate([parts["gate"], parts["up"]])
                self.assertLess(np.abs(fused - self.gate_up[expert]).max(), 0.012)
                self.assertLess(np.abs(parts["down"] - self.down[expert]).max(), 0.012)


if __name__ == "__main__":
    unittest.main()
