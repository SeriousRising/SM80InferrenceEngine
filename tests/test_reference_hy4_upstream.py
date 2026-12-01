"""Run with CPU torch and the Transformers revision documented by tools/reference_hy4.py.

The DFly comparison also uses Tencent/AngelSpec at 9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee
on PYTHONPATH, with its CPU imports (numba, omegaconf, einops). No model downloads.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from functools import cached_property, partial, wraps
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_HF = importlib.util.find_spec("transformers") is not None
HAS_ANGEL = importlib.util.find_spec("angelspec") is not None


def pinned_cpu_imports(test=None, *, compiled=False):
    """Keep HF's optional `kernels` wheel and the engine's `kernels` package independent."""
    if test is None:
        return partial(pinned_cpu_imports, compiled=compiled)

    @wraps(test)
    def run(case):
        kernel = importlib.util.find_spec("kernels")
        shadows_hub = kernel and kernel.origin and Path(kernel.origin).resolve() == ROOT / "kernels/__init__.py"
        enable_compile = compiled() if callable(compiled) else compiled
        eager = {"USE_HUB_KERNELS": "NO", "TORCH_COMPILE_DISABLE": "0" if enable_compile else "1"}
        if shadows_hub or any(os.environ.get(key) != value for key, value in eager.items()):
            # The pinned HF checks the installed distribution version, then imports by name.
            # Discovery from repo root can return a different package for each. Run this one
            # case with normal site-packages resolution, preserving the parent's import state.
            paths = [Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
            search = [ROOT / "tests", *(p for p in paths if p != ROOT)]
            env = dict(os.environ, **eager, PYTHONPATH=os.pathsep.join(map(str, search)))
            module = Path(sys.modules[type(case).__module__].__file__).stem
            name = f"{module}.{type(case).__name__}.{case._testMethodName}"
            proc = subprocess.run([sys.executable, "-P", "-m", "unittest", name], env=env, text=True,
                                  stderr=subprocess.PIPE)
            case.assertEqual(proc.returncode, 0, proc.stderr)
            return
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            return test(case)
    return run


def source_key(key):
    # Spell the released tensor names independently of the loader under test.
    key = key.replace(".self_attn.sinks", ".self_attn.learnable_sink_param")
    key = key.replace(".self_attn.gate_proj.", ".self_attn.linear_gate.")
    key = key.replace(".post_self_attn_layernorm.", ".self_attn.post_proj_norm.")
    key = key.replace(".post_mlp_layernorm.", ".mlp.post_fc2_norm.")
    key = key.replace(".mlp.pre_expert_proj.", ".mlp.routed_expert_down_proj.")
    key = key.replace(".mlp.post_expert_proj.", ".mlp.routed_expert_up_proj.")
    key = key.replace(".attn_hc.", ".hc_attn_layer.hc_pre.hc_")
    key = key.replace(".ffn_hc.", ".hc_mlp_layer.hc_pre.hc_")
    return key.replace("hc_head.hc_", "hc_head.hc_head_")


def tencent_modules():
    from angelspec.models.draft import dflash, hy4_mla, dspark, llama3_eagle, mtp

    upstream = {"hy4_mla.py": "caf427e2c6e1814231e597e40e60c1a98ca526c50dc541711c331014d321bd85", "dflash.py": "82db944db20b1be5427f869ae53acdfb240f14d7008e9606f397dbd6bc044f5b",
                "dspark.py": "e815726dab720e07565e87618ba9ee4cf17fd845b00b6a8fea2a8434d3ced9f0",
                "llama3_eagle.py": "5c5f17ee6e244b7783eab3a9874784a504f7a5c74bcb2906494feb2d88053a63",
                "mtp.py": "2ead737eab2496eec937f1d532c061f0f538c0852c20bf7cdd687b1f916d1da6"}
    for module in (hy4_mla, dflash, dspark, llama3_eagle, mtp):
        source = Path(module.__file__)
        if hashlib.sha256(source.read_bytes()).hexdigest() != upstream[source.name]:
            raise ValueError("DFly fixture requires Tencent/AngelSpec at 9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee")
    return dflash, hy4_mla, dspark


class Fixture:
    def __init__(self, root):
        import torch
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf

        self.root, self.raw = root, {}
        text = dict(vocab_size=48, hidden_size=32, num_hidden_layers=3, intermediate_size=64,
                    num_attention_heads=2, swa_num_attention_heads=3, q_lora_rank=16, kv_lora_rank=8,
                    qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8, index_head_dim=8, index_n_heads=2,
                    index_topk=4, index_kpool=2, sliding_window=3, hidden_act="silu",
                    num_experts_per_tok=2, n_routed_experts=4, moe_intermediate_size=16,
                    routed_expert_hidden_size=16, hc_mult=2, max_position_embeddings=128,
                    mlp_layer_types=["dense", "sparse", "sparse"],
                    layer_types=["deepseek_sparse_attention", "sliding_attention", "deepseek_sparse_attention"],
                    rope_parameters={kind: {"rope_type": "default", "rope_theta": theta, "mrope_section": [1, 1, 0]}
                                     for kind, theta in [("sliding_attention", 10000), ("deepseek_sparse_attention", 1e7)]},
                    engram_layer_ids=[2], engram_lookup_table_size=42, engram_layer_head_vocab_sizes={"2": [[7, 11], [13, 17]]},
                    engram_n_head_per_ngram=2, engram_n_embed_per_ngram=16, engram_pad_id=0,
                    pad_token_id=0, bos_token_id=1, eos_token_id=2, swiglu_limit=0.75)
        self.meta = {"text_config": text, "dfly_mtp_fusion": "slot0", "dfly_target_index_topk": 4,
                     "dfly_context_local_window": None, "dfly_enable_hidden_correction": True,
                     "dfly_num_hidden_layers": 2, "dfly_target_kv_layers": [0, 2], "dfly_target_index_layer": [0, 2],
                     "dfly_mask_token_id": 47, "speculative_config": {"num_speculative_tokens": 3}}
        cfg = hf.HYV4FlashTextConfig.from_dict(text)
        cfg._attn_implementation = cfg._experts_implementation = "eager"
        self.model = hf.HYV4FlashTextModel(cfg).float().eval()
        for layer in self.model.layers:
            layer.self_attn.sinks.data.normal_(0.1, 0.3)
            idx = layer.self_attn.compressed_indexer
            if idx is not None:
                idx.key_norm.weight.data.uniform_(0.45, 1.85)
        self.head = torch.nn.Linear(32, 48, bias=False)
        self.ids = torch.tensor([[4, 10, 10, 46, 0, 12, 17, 31, 7]])
        memory = self.model.layers[1].engram_layer
        memory.lookup_table.copy_(torch.arange(42) % 23)
        memory.hash_multipliers = memory.draw_hash_multipliers(23)
        memory.fp8_embedding = False
        for name, value in self.model.state_dict().items():
            key = source_key("model." + name)
            if name.endswith(".experts.gate_up_proj"):
                halves = [self.encode(key.replace("gate_up_proj", part) + ".weight", mat, "nv")
                          for part, mat in zip(("gate_proj", "up_proj"), value.chunk(2, dim=1))]
                value.copy_(torch.cat(halves, dim=1))
            elif name.endswith(".experts.down_proj"):
                value.copy_(self.encode(key + ".weight", value, "nv"))
            else:
                mode = "bf"
                if "multi_head_embedding.embedding.weight" in name:
                    mode = "row"
                elif name.startswith(("layers.1.", "layers.2.")) and key.endswith(
                    ("q_b_proj.weight", "o_proj.weight", "linear_gate.weight")
                ):
                    mode = "fp8"
                elif name.endswith("lookup_table"):
                    mode = "int"
                elif ".gate." in name or ".hc_" in key or name.endswith((".sinks", "compressed_indexer.key_norm.weight")):
                    mode = "fp32"
                value.copy_(self.encode(key, value, mode))
        self.head.weight.data.copy_(self.encode("lm_head.weight", self.head.weight, "bf"))

    def resident_bf16(self, math_contract):
        """Load the resident fixture through the real from_pretrained dtype plan."""
        import torch
        path = self.root / "resident"
        self.model.save_pretrained(path)
        self.model = type(self.model).from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
        ).eval()
        self.model.layers[1].engram_layer.fp8_embedding = False
        if math_contract == "production":
            for i, layer in enumerate(self.model.layers):
                idx = layer.self_attn.compressed_indexer
                if idx is not None:
                    gain = self.raw[f"model.layers.{i}.self_attn.compressed_indexer.key_norm.weight"]
                    assert gain.dtype == torch.float32 and not torch.equal(gain, gain.bfloat16().float())
                    idx.key_norm.weight = torch.nn.Parameter(gain.clone())

    def encode(self, key, t, mode):
        import torch
        t = t.detach()
        if mode == "nv":
            n = t.shape[-1]
            codes = torch.randint(0, 16, t.shape, dtype=torch.uint8)
            levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
            scale = (torch.rand(*t.shape[:-1], n//16) + .2).to(torch.float8_e4m3fn)
            gains = torch.rand(t.shape[:-2]) * .04 + .025
            self.raw[key] = codes[..., ::2] | (codes[..., 1::2] << 4)
            self.raw[key + "_scale"] = scale
            self.raw[key + "_scale_2"] = gains
            return levels[codes.long()] * scale.float().repeat_interleave(16, -1) * gains[..., None, None]
        if mode in ("fp8", "row"):
            scale = t.abs().amax(-1, keepdim=True) if mode == "row" else t.abs().max().reshape(1, 1)
            scale = scale.clamp_min(1e-12) / 448
            data = (t / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            self.raw[key] = data
            self.raw[key + ("_scale" if mode == "row" else "_scale_inv")] = scale.flatten() if mode == "row" else scale
            return data.float() * scale
        data = t.to({"bf": torch.bfloat16, "int": torch.int32, "fp32": torch.float32}[mode]).clone()
        self.raw[key] = data
        return data

    def write(self):
        from safetensors.torch import save_file
        from hy4_reference_weights import Checkpoint
        save_file(self.raw, self.root / "weights.safetensors")
        (self.root / "config.json").write_text(json.dumps(self.meta))
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(self.raw, "weights.safetensors")}))
        return Checkpoint(self.root)

    def add_angel_draft(self):
        import torch
        dflash, hy4_mla, dspark = tencent_modules()
        c = SimpleNamespace(hidden_size=32, num_attention_heads=2, q_lora_rank=16, kv_lora_rank=8,
                            qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8, rms_norm_eps=1e-5,
                            gated_mla=True, learnable_sink=True, attn_post_proj_norm=True, rope_theta=1e7,
                            rope_parameters={"rope_theta": 1e7, "mrope_section": [1, 1, 0], "mrope_interleaved": True},
                            dsa_backend="torch", intermediate_size=48, index_topk=None, target_index_layer=[0, 2])
        self.blocks = [dflash.DFlashDecoderLayer(c, i, hy4_mla.Hy4DraftMLAAttention(c)).eval() for i in range(2)]
        self.fusion = dflash.MTPFusion(32, "slot0", 1e-5)
        self.correction = dflash.HiddenStatesCorrection(32, 32, 32, 1e-5)
        self.final = dflash.DFlashRMSNorm(32, 1e-5)
        self.confidence = dspark.AcceptRatePredictor(32)
        self.fusion.gate.data.normal_(0.5, 0.12)
        for block in self.blocks:
            block.self_attn.learnable_sink_param.data.normal_(0.15, 0.3)
        for prefix, module in [("0", self.blocks[0]), ("1", self.blocks[1]), ("mtp_fusion", self.fusion),
                               ("hidden_correction", self.correction), ("final_norm", self.final),
                               ("confidence_head", self.confidence)]:
            for k, t in module.state_dict().items():
                if k.endswith("norm.weight"):
                    t.uniform_(0.45, 1.85)  # trained gains exercise BF16 cast-before/after-gamma
                mode = "bf"
                if k.startswith("mlp.") or (prefix == "hidden_correction" and "_proj." in k):
                    mode = "nv"
                elif k.endswith(("q_b_proj.weight", "o_proj.weight", "linear_gate.weight")):
                    mode = "fp8"
                t.copy_(self.encode(f"model.dfly_layers.{prefix}.{k}", t, mode))

    def upstream_target(self):
        import torch
        refs, selected = {}, {}
        handles = []
        for i, layer in enumerate(self.model.layers):
            handles.append(layer.register_forward_hook(lambda mod, args, out, i=i: refs.update({i: out})))
            handles.append(layer.self_attn.q_b_proj.register_forward_hook(
                lambda mod, args, out, i=i: refs.update({(i, "q_b_proj.last_output"): out[:, -1:]})))
            if self.meta["text_config"]["mlp_layer_types"][i] == "sparse":
                def route(mod, args, output, i=i):
                    for key, value in zip(("router_logits", "expert_weights", "expert_ids"), output):
                        refs[i, key] = value
                handles.append(layer.mlp.gate.register_forward_hook(route))
            if i in (0, 2):
                handles.append(layer.self_attn.compressed_indexer.register_forward_hook(
                    lambda mod, args, out, i=i: selected.update({i: torch.where(out[0, 0, -1] == 0)[0]})))
        try:
            ng = self.model.build_ngram_tokens(self.ids, None)
            out = self.model(input_ids=self.ids, ngram_tokens=ng, engram_mask=self.ids != 0, use_cache=True)
            return refs, selected, out
        finally:
            for handle in handles:
                handle.remove()


@unittest.skipUnless(HAS_TORCH and HAS_HF, "requires CPU torch and Transformers PR #50903")
class UpstreamParity(unittest.TestCase):
    @cached_property
    def fixture(self):
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(6142)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Fixture(Path(tmp.name))

    @pinned_cpu_imports
    def test_fp32_target_against_resident_upstream(self):
        self.check_target("fp32", "production")

    @pinned_cpu_imports
    def test_bf16_target_against_resident_upstream(self):
        self.check_target("bf16", "hf-eager")

    @pinned_cpu_imports
    def test_bf16_target_checkpoint_index_norm(self):
        self.check_target("bf16", "production")

    @pinned_cpu_imports
    def test_capture_identity_and_legacy_math(self):
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
        from hy4_reference_provenance import file_sha256
        from hy4_reference_target import Target
        from reference_hy4 import restore, save

        f = self.fixture
        w = f.write()
        target = Target(w, "fp32", "hf-eager")
        first, next_capture = f.root / "first.safetensors", f.root / "next.safetensors"
        state = target.run(target.begin(f.ids[0].tolist()), 1)
        save(first, state, w)
        save(next_capture, state, w, parent=first)
        with safe_open(next_capture, framework="pt") as capture:
            meta = capture.metadata()
        self.assertEqual(meta["parent_capture_sha256"], file_sha256(first))
        data = load_file(next_capture)
        self.assertEqual(restore(next_capture, w, "fp32", "hf-eager").math_contract, "hf-eager")
        with self.assertRaisesRegex(ValueError, "different math contract"):
            restore(next_capture, w, "fp32", "production")
        legacy_math = {k: v for k, v in meta.items() if k not in ("math_version", "math_contract")}
        save_file(data, next_capture, metadata=legacy_math)
        with self.assertRaisesRegex(ValueError, "different math contract"):
            restore(next_capture, w, "fp32", "hf-eager")
        legacy = {k: v for k, v in meta.items() if k not in ("weight_provenance", "weight_evidence_sha256")}
        save_file({k: v for k, v in data.items() if k != "provenance.weight_evidence"}, next_capture, metadata=legacy)
        with self.assertRaisesRegex(ValueError, "historical capture has no weight evidence"):
            restore(next_capture, w, "fp32", "hf-eager")
        save_file(data, next_capture, metadata={**meta, "weight_evidence_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "weight evidence SHA-256 mismatch"):
            restore(next_capture, w, "fp32", "hf-eager")
        data["history.0.latent"] = data["history.0.latent"].bfloat16()
        save_file(data, next_capture, metadata=meta)
        with self.assertRaisesRegex(ValueError, "does not match"):
            restore(next_capture, w, "fp32", "hf-eager")
        save_file(data, next_capture, metadata={**meta, "angelspec_revision": "wrong"})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            restore(next_capture, w, "fp32", "hf-eager")
        del meta["transformers_revision"]
        save_file(data, next_capture, metadata=meta)
        with self.assertRaisesRegex(ValueError, "replay its tokens"):
            restore(next_capture, w, "fp32", "hf-eager")

    @pinned_cpu_imports
    def test_byte_identity_cannot_be_promoted_from_metadata_or_another_reader(self):
        import torch
        import hy4_reference_weights as source
        from safetensors import safe_open
        from hy4_reference_identity import FULL, OBSERVED
        from hy4_reference_target import Target
        from reference_hy4 import save, restore

        f = self.fixture
        f.write()
        changed = f.root / "changed"
        changed.mkdir()
        shard = "weights.safetensors"
        for name in ("config.json", "model.safetensors.index.json", shard):
            shutil.copyfile(f.root / name, changed / name)
        pins = {n: hashlib.sha256((f.root / n).read_bytes()).hexdigest() for n in source.METADATA}
        content = (f.root / shard).read_bytes()
        shard_pins = {shard: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}}
        with patch.object(source, "METADATA", pins), patch.object(source, "release_shards", return_value=shard_pins):
            verified = source.Checkpoint(f.root, verify=True)
            embed = verified.info("model.embed_tokens.weight")
            token = 4
            with (changed / shard).open("r+b") as file:
                file.seek(embed.offset + token * embed.shape[1] * 2)
                file.write(bytes(embed.shape[1] * 2))
            tampered = source.Checkpoint(changed)
            wrong = Target(tampered, "bf16").begin([token])
            right = Target(verified, "bf16").begin([token])
            self.assertFalse(torch.equal(wrong.streams, right.streams))
            path = f.root / "capture.safetensors"
            save(path, wrong, tampered)
            with safe_open(path, framework="pt") as file:
                meta = file.metadata()
                self.assertEqual((meta["weight_provenance"], meta["checkpoint_revision"], meta["checkpoint_metadata_revision"]),
                                 (OBSERVED, "unverified", source.REVISION))
            with self.assertRaisesRegex(ValueError, "range SHA-256 mismatch"):
                restore(path, source.Checkpoint(f.root), "bf16")
            with self.assertRaisesRegex(ValueError, "weight provenance differs"):
                restore(path, verified, "bf16")
            with self.assertRaisesRegex(ValueError, "different checkpoint reader"):
                save(path, wrong, verified)
            with self.assertRaisesRegex(ValueError, "different checkpoint reader"):
                Target(verified, "bf16").run(wrong, 0)
            with self.assertRaisesRegex(ValueError, "shard SHA-256 mismatch"):
                source.Checkpoint(changed, verify=True)
            target = Target(verified, "bf16")
            complete = target.run(target.begin([token, 10, 10]), 3, trace=True)
            save(path, complete, verified)
            with safe_open(path, framework="pt") as file:
                self.assertEqual((file.metadata()["weight_provenance"], file.metadata()["checkpoint_revision"]),
                                 (FULL, source.REVISION))
            reopened = source.Checkpoint(f.root, verify=True)
            restored = Target(reopened, "bf16").run(restore(path, reopened, "bf16"), 3)
            self.assertTrue(torch.equal(restored.streams, complete.streams))
            self.assertTrue(torch.equal(restored.outputs["target.logits"], complete.outputs["target.logits"]))

    @pinned_cpu_imports
    def test_completed_boundary_validates_each_output_before_shortcut(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
        from hy4_reference_target import Target
        from reference_hy4 import save, restore

        f = self.fixture
        weights = f.write()
        target = Target(weights, "bf16")
        state = target.run(target.begin(f.ids[0].tolist()), 3, trace=True)
        path = f.root / "complete.safetensors"
        save(path, state, weights)
        with safe_open(path, framework="pt") as file:
            meta = file.metadata()
        data = load_file(path)
        wrong = {
            "target.hidden": torch.float32, "target.logits": torch.bfloat16,
            "layer.2.streams": torch.float32, "layer.1.q_b_proj.last_input": torch.float32,
            "layer.1.expert_weights": torch.bfloat16, "layer.1.expert_ids": torch.int32,
            "layer.1.engram_rows": torch.int32,
        }
        with patch.object(weights, "check_weight_evidence", side_effect=AssertionError("should fail before reading weights")):
            for name, dtype in wrong.items():
                with self.subTest(name=name):
                    save_file({**data, name: data[name].to(dtype)}, path, metadata=meta)
                    with self.assertRaisesRegex(ValueError, name):
                        restore(path, weights, "bf16")
            save_file({**data, "dfly.greedy_ids": data["tokens"].int()}, path, metadata=meta)
            with self.assertRaisesRegex(ValueError, "dfly.greedy_ids"):
                restore(path, weights, "bf16")
            save_file(data, path, metadata={**meta, "next_layer": "2"})
            with self.assertRaisesRegex(ValueError, "unfinished target"):
                restore(path, weights, "bf16")

    @pinned_cpu_imports
    def test_package_entrypoints_with_engine_kernels_already_imported(self):
        from hy4_reference_target import Target
        from reference_hy4 import save

        f = self.fixture
        weights = f.write()
        path = f.root / "boundary.safetensors"
        save(path, Target(weights).begin([4]), weights)
        code = """
import sys, kernels
from pathlib import Path
from transformers.utils import import_utils
initial_path, initial_check = list(sys.path), import_utils.is_kernels_available
assert Path(kernels.__file__).resolve() == Path('kernels/__init__.py').resolve()
from tools.reference_hy4 import restore
from tools.hy4_reference_weights import Checkpoint
state = restore(sys.argv[2], Checkpoint(Path(sys.argv[1])))
from tools.hy4_reference_target import Target
assert state.next_layer == 0 and state.tokens.tolist() == [[4]]
assert Target(state.checkpoint).run(state, 0) is state
assert sys.modules['kernels'] is kernels and sys.path == initial_path
assert import_utils.is_kernels_available is initial_check
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run([sys.executable, "-c", code, str(f.root), str(path)], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def check_target(self, policy, math_contract):
        import torch
        from safetensors import safe_open
        from hy4_reference_target import Target
        from reference_hy4 import restore, save

        f = self.fixture
        with torch.inference_mode():
            weights = f.write()
            if policy == "bf16":
                f.resident_bf16(math_contract)
            target = Target(weights, policy, math_contract)
            refs, selected, out = f.upstream_target()
            state = target.run(target.begin(f.ids[0].tolist()), 2, trace=True)
            saved = f.root / "boundary.safetensors"
            save(saved, state, weights)
            with safe_open(saved, framework="pt") as capture:
                meta = capture.metadata()
                backend = json.loads(meta["cpu_provenance"])
                self.assertEqual(meta["math_contract"], math_contract)
                self.assertEqual(backend["arithmetic"], policy)
                self.assertEqual(backend["intraop_threads"], 2)
                self.assertTrue(backend["bf16_halfway_cast"]["nearest_ties_even"])
            with self.assertRaisesRegex(ValueError, "different arithmetic"):
                restore(saved, weights, "bf16" if policy == "fp32" else "fp32", math_contract)
            with self.assertRaisesRegex(ValueError, "different math contract"):
                restore(saved, weights, policy, "hf-eager" if math_contract == "production" else "production")
            final = target.run(restore(saved, weights, policy, math_contract), 3, trace=True)
            masked_rows = final.outputs["layer.1.engram_rows"][0, 4]
            self.assertTrue((masked_rows == -1).all() if math_contract == "production" else (masked_rows >= 0).all())
            for i, layer in enumerate(f.model.layers):
                checked = target.layer(i)
                resident = dict(layer.named_parameters())
                for name, param in checked.named_parameters():
                    torch.testing.assert_close(param, resident[name], atol=0, rtol=0)
                torch.testing.assert_close(final.outputs[f"layer.{i}.streams"], refs[i], atol=1e-5, rtol=1e-5)
                for key in ("q_b_proj.last_output", "router_logits", "expert_weights", "expert_ids"):
                    if (i, key) in refs:
                        torch.testing.assert_close(final.outputs[f"layer.{i}.{key}"], refs[i, key], atol=1e-5, rtol=1e-5)
            for i, rows in selected.items():
                self.assertLess(rows.numel(), f.ids.numel())
                torch.testing.assert_close(final.history[i].selected, rows)
                torch.testing.assert_close(final.history[i].latent, out.cache.layers[i].keys, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(final.history[i].rope, out.cache.layers[i].values, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(final.outputs["target.hidden"], out.last_hidden_state, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(final.outputs["target.logits"], f.head(out.last_hidden_state.float()), atol=1e-5, rtol=1e-5)
            with self.assertRaises(ValueError):
                target.run(final, 2)
            # A second target forward changes the normalized-vocabulary history at an Engram layer.
            ids = f.ids.clone()
            ids[0, 3] = 6
            changed = target.run(target.begin(ids[0].tolist()), 3)
            expected = f.model(input_ids=ids, ngram_tokens=f.model.build_ngram_tokens(ids, None),
                               engram_mask=ids != 0, use_cache=False).last_hidden_state
            torch.testing.assert_close(changed.outputs["target.hidden"], expected, atol=1e-5, rtol=1e-5)
            self.assertFalse(torch.equal(changed.streams, final.streams))

    @unittest.skipUnless(HAS_ANGEL, "requires pinned Tencent/AngelSpec on PYTHONPATH")
    @pinned_cpu_imports(compiled=True)
    def test_fp32_dfly_against_tencent_cpu(self):
        self.check_dfly("fp32", "production")

    @unittest.skipUnless(HAS_ANGEL, "requires pinned Tencent/AngelSpec on PYTHONPATH")
    @pinned_cpu_imports(compiled=True)
    def test_bf16_dfly_against_tencent_cpu(self):
        self.check_dfly("bf16", "production")

    @unittest.skipUnless(HAS_ANGEL, "requires pinned Tencent/AngelSpec on PYTHONPATH")
    @pinned_cpu_imports
    def test_bf16_dfly_eager_nonunit_gains(self):
        self.check_dfly("bf16", "hf-eager")

    def check_dfly(self, policy, math_contract):
        import torch
        from angelspec.models.draft.mtp import _interleaved_to_split_rope
        from hy4_reference_target import Target
        from hy4_reference_dfly import propose

        f = self.fixture
        with torch.inference_mode():
            f.add_angel_draft()
            weights = f.write()
            if policy == "bf16":
                f.resident_bf16(math_contract)
                for module in (*f.blocks, f.fusion, f.correction, f.final, f.confidence):
                    module.bfloat16()
            target = Target(weights, policy, math_contract)
            state = target.run(target.begin(f.ids[0].tolist()), 3)
            _, selected, out = f.upstream_target()
            previous = [19, 5, 22]
            ours = propose(target, state, 3, anchor=previous[0], teacher_ids=previous[1:], trace=True)
            ids = torch.tensor([[19, 47, 47, 47]])
            hidden = f.model.embed_tokens(ids)
            hidden = hidden + f.fusion(hidden[:, 0], out.last_hidden_state[:, -1], 4)
            context_len = f.ids.numel()
            for i, block in enumerate(f.blocks):
                layer = (0, 2)[i]
                cache = out.cache.layers[layer]
                full = torch.cat((cache.keys.squeeze(1), _interleaved_to_split_rope(cache.values.squeeze(1))), -1)
                # Tencent's CPU implementation consumes full context plus a mask, independently
                # exercising our compact gather and the offset of each draft query's own KV.
                allowed = torch.zeros(context_len + 4, dtype=torch.bool)
                allowed[selected[layer]] = True
                mask = SimpleNamespace(mask_mod=lambda b, h, q, k: allowed[k] | ((k >= context_len) & (k <= context_len + q)))
                hidden = block(hidden, None, torch.arange(context_len, context_len + 4)[None],
                               torch.arange(context_len)[None], block_mask=mask, context_latent=full)
                torch.testing.assert_close(ours[f"dfly.layer.{i}.hidden"], hidden, atol=2e-5, rtol=2e-5)
            hidden = f.final(hidden)
            prev = f.model.embed_tokens(torch.tensor([previous]))
            corrected = torch.stack([f.correction(h, e) for h, e in zip(hidden[:, 1:].unbind(1), prev.unbind(1))], 1)
            logits = f.head(corrected.float())
            torch.testing.assert_close(ours["dfly.corrected"], corrected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(ours["dfly.logits"], logits, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(ours["dfly.confidence_logits"], f.confidence(corrected).float(), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(ours["dfly.greedy_ids"], logits.argmax(-1))
            greedy = propose(target, state, 3)
            self.assertEqual(greedy["dfly.previous_ids"][0, 0], state.outputs["target.logits"][0, -1].argmax())
            torch.testing.assert_close(greedy["dfly.previous_ids"][:, 1:], greedy["dfly.greedy_ids"][:, :-1])
            with self.assertRaises(ValueError):
                propose(target, state, 3, teacher_ids=[0])


if __name__ == "__main__":
    unittest.main()
