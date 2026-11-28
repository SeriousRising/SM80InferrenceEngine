import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_inkling2 import (  # noqa: E402
    ExportError,
    FORMAT_VERSION,
    Inkling2Checkpoint,
    compute_nvfp4_scale_2,
    export_inkling2,
    header_entries_from_json,
    plan_dspark_manifest,
    plan_target_manifest,
)


def encode_fill(dtype, shape, value):
    count = 1
    for dim in shape:
        count *= dim
    if dtype == "BF16":
        return struct.pack("<H", value) * count
    if dtype == "F32":
        return struct.pack("<f", value) * count
    if dtype in ("U8", "F8_E4M3"):
        return bytes([value]) * count
    raise AssertionError(dtype)


def encode_pattern(dtype, shape, seed):
    count = 1
    for dim in shape:
        count *= dim
    if dtype == "BF16":
        return b"".join(struct.pack("<H", 0x3C00 | ((seed + i) & 0x03FF)) for i in range(count))
    if dtype == "F32":
        return b"".join(struct.pack("<f", float((seed + i) % 17) * 0.125 + 0.25) for i in range(count))
    if dtype in ("U8", "F8_E4M3"):
        return bytes((seed * 13 + i * 7) & 0x7E for i in range(count))
    raise AssertionError(dtype)


def write_safetensors(path, tensors):
    entries = {}
    payload = bytearray()
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        start = len(payload)
        payload.extend(data)
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    entries["__metadata__"] = {"format": "pt"}
    header = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def make_synthetic_inkling2_checkpoint(
    root,
    *,
    with_index=True,
    with_hf_quant=True,
    with_visual=True,
    with_mtp=True,
):
    """Build a compact synthetic Inkling-2-Mini checkpoint exercising every feature:
    - 4 physical layers (0, 2 SWA; 1, 3 Global dynamic sconv)
    - Looped core layers 1..3 x 2 passes => 6 total visits
    - Layers 0..1 NVFP4 (`w13/w2` + `amax` + `outer_scale_denominator`), layers 2..3 MXFP8
    - Optional `model.visual.*` tensors (must be excluded from text export)
    - Optional `mtp.safetensors` DSpark drafter (2 layers: layer 0 SWA, layer 1 global; block=8)
    """
    hidden = 32
    num_layers = 4
    vocab_size = 48
    q_heads = 4
    kv_heads = 2
    head_dim = 8
    d_rel = 4
    rel_extent = 16
    sconv_k = 4
    experts = 4
    inter = 32
    gate_rank = 8
    core_start, core_end, num_passes = 1, 3, 2
    mtp_layers = 2
    mtp_inter = 64
    markov_rank = 16
    block_size = 8

    config = {
        "dtype": "bfloat16",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 47,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 4096,
            "torch_dtype": "bfloat16",
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab_size,
            "unpadded_vocab_size": 45,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "swa_num_attention_heads": q_heads,
            "swa_num_key_value_heads": kv_heads,
            "swa_head_dim": head_dim,
            "sliding_window_size": 64,
            "d_rel": d_rel,
            "rel_extent": rel_extent,
            "sconv_kernel_size": sconv_k,
            "local_layer_ids": [0, 2],
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": True,
            "n_routed_experts": experts,
            "num_experts_per_tok": 2,
            "n_shared_experts": 0,
            "intermediate_size": inter,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": core_start,
                "core_end": core_end,
                "num_passes": num_passes,
                "gate_rank": gate_rank,
                "is_varloop": False,
            },
        },
        "mtp_config": {
            "hidden_size": hidden,
            "num_hidden_layers": mtp_layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": mtp_inter,
            "max_position_embeddings": 4096,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0],
            "sliding_window_size": 64,
            "block_size": block_size,
            "markov_rank": markov_rank,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [1, 3, 6],
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }
    (root / "config.json").write_text(json.dumps(config, sort_keys=True, indent=2))

    tensors = {}
    nvfp4_names = []
    mxfp8_names = []
    f32_names = []
    bf16_names = []

    def add(name, dtype, shape, data=None, seed=1):
        if data is None:
            data = encode_pattern(dtype, shape, seed)
        tensors[name] = (dtype, shape, data)
        if dtype == "F32":
            f32_names.append(name)
        elif dtype == "BF16":
            bf16_names.append(name)

    add("model.llm.embed.weight", "BF16", (vocab_size, hidden), seed=1)
    add("model.llm.embed_norm.weight", "BF16", (hidden,), seed=2)
    add("model.llm.norm.weight", "BF16", (hidden,), seed=3)
    add("model.llm.unembed.weight", "BF16", (vocab_size, hidden), seed=4)
    add("model.llm.attn_res.output_query", "F32", (hidden,), seed=5)
    for i in range(num_layers - 1):
        shape = (hidden,) if (i + 1) in (0, 2) else (3, hidden)
        add(f"model.llm.attn_res.attn_queries.{i}", "F32", shape, seed=10 + i)
    for i in range(num_layers):
        add(f"model.llm.attn_res.mlp_queries.{i}", "F32", (hidden,), seed=20 + i)
    core_len = core_end - core_start
    add("model.llm.middle_cycle_cross_pass_queries", "F32", (2 * core_len, hidden), seed=30)
    add("model.llm.middle_cycle_cross_pass_kv_queries", "F32", (2 * core_len, hidden), seed=31)

    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    for layer in range(num_layers):
        prefix = f"model.llm.layers.{layer}"
        local = layer in (0, 2)
        if local:
            add(f"{prefix}.attn_norm.weight", "BF16", (hidden,), seed=100 + layer)
            add(f"{prefix}.attn.k_sconv.weight", "BF16", (kv_dim, 1, sconv_k), seed=110 + layer)
            add(f"{prefix}.attn.v_sconv.weight", "BF16", (kv_dim, 1, sconv_k), seed=120 + layer)
        else:
            add(f"{prefix}.q_input_norm.weight", "BF16", (hidden,), seed=101 + layer)
            add(f"{prefix}.k_input_norm.weight", "BF16", (hidden,), seed=102 + layer)
            add(f"{prefix}.v_input_norm.weight", "BF16", (hidden,), seed=103 + layer)
            add(f"{prefix}.attn.k_sconv.static_w", "BF16", (sconv_k, kv_dim), seed=111 + layer)
            add(f"{prefix}.attn.k_sconv.weight_proj", "BF16", (kv_heads * sconv_k, hidden), seed=112 + layer)
            add(f"{prefix}.attn.v_sconv.static_w", "BF16", (sconv_k, kv_dim), seed=121 + layer)
            add(f"{prefix}.attn.v_sconv.weight_proj", "BF16", (kv_heads * sconv_k, hidden), seed=122 + layer)

        add(f"{prefix}.attn.wq_du.weight", "BF16", (q_dim, hidden), seed=130 + layer)
        add(f"{prefix}.attn.wk_dv.weight", "BF16", (kv_dim, hidden), seed=131 + layer)
        add(f"{prefix}.attn.wv_dv.weight", "BF16", (kv_dim, hidden), seed=132 + layer)
        add(f"{prefix}.attn.wr_du.weight", "BF16", (q_heads * d_rel, hidden), seed=133 + layer)
        add(f"{prefix}.attn.wo_ud.weight", "BF16", (hidden, q_dim), seed=134 + layer)
        add(f"{prefix}.attn.gate_attn.weight", "BF16", (q_dim, hidden), seed=135 + layer)
        add(f"{prefix}.attn.attn_sink_proj.weight", "BF16", (q_heads, hidden), seed=136 + layer)
        add(f"{prefix}.attn.q_l2_clip.scale", "BF16", (q_heads, head_dim), seed=137 + layer)
        add(f"{prefix}.attn.rel_l2_clip.scale", "BF16", (q_heads, d_rel), seed=138 + layer)
        add(f"{prefix}.attn.rel_logits_proj.proj", "BF16", (d_rel, rel_extent), seed=139 + layer)
        add(f"{prefix}.attn_sconv.weight", "BF16", (hidden, 1, sconv_k), seed=140 + layer)
        add(f"{prefix}.mlp_norm.weight", "BF16", (hidden,), seed=141 + layer)
        add(f"{prefix}.mlp_sconv.weight", "BF16", (hidden, 1, sconv_k), seed=142 + layer)
        add(f"{prefix}.mlp.gate.weight", "BF16", (experts, hidden), seed=143 + layer)
        add(f"{prefix}.mlp.gate.bias", "F32", (experts,), seed=144 + layer)

        if core_start <= layer < core_end:
            for b_idx, branch in enumerate(("attn", "k", "v", "mlp")):
                add(f"{prefix}.controllers.{branch}.down_weight", "BF16", (gate_rank, 2 * hidden), seed=150 + layer * 4 + b_idx)
                add(f"{prefix}.controllers.{branch}.forget_weight", "BF16", (hidden, gate_rank), seed=160 + layer * 4 + b_idx)
                add(f"{prefix}.controllers.{branch}.gain_weight", "BF16", (hidden, gate_rank), seed=170 + layer * 4 + b_idx)

        if layer < 2:
            # NVFP4 layer (interleaved [g0, u0, g1, u1, ...] w13)
            w13 = f"{prefix}.mlp.experts.w13_weight"
            w2 = f"{prefix}.mlp.experts.w2_weight"
            nvfp4_names.extend((w13, w2))
            tensors[w13] = ("U8", (experts, 2 * inter, hidden // 2), encode_pattern("U8", (experts, 2 * inter, hidden // 2), 200 + layer))
            tensors[f"{prefix}.mlp.experts.w13_weight_scale"] = (
                "F8_E4M3",
                (experts, 2 * inter, hidden // 16),
                encode_pattern("F8_E4M3", (experts, 2 * inter, hidden // 16), 210 + layer),
            )
            w13_amaxes = [float(layer + 1) * (e + 1) * 1.5 for e in range(experts)]
            tensors[f"{prefix}.mlp.experts.w13_weight_amax"] = (
                "F32",
                (experts,),
                struct.pack(f"<{experts}f", *w13_amaxes),
            )
            tensors[f"{prefix}.mlp.experts.w13_weight_outer_scale_denominator"] = (
                "F32",
                (1,),
                struct.pack("<f", 2688.0),
            )

            tensors[w2] = ("U8", (experts, hidden, inter // 2), encode_pattern("U8", (experts, hidden, inter // 2), 220 + layer))
            tensors[f"{prefix}.mlp.experts.w2_weight_scale"] = (
                "F8_E4M3",
                (experts, hidden, inter // 16),
                encode_pattern("F8_E4M3", (experts, hidden, inter // 16), 230 + layer),
            )
            w2_amaxes = [float(layer + 1) * (e + 0.5) * 2.0 for e in range(experts)]
            tensors[f"{prefix}.mlp.experts.w2_weight_amax"] = (
                "F32",
                (experts,),
                struct.pack(f"<{experts}f", *w2_amaxes),
            )
            tensors[f"{prefix}.mlp.experts.w2_weight_outer_scale_denominator"] = (
                "F32",
                (1,),
                struct.pack("<f", 2688.0),
            )
        else:
            # MXFP8 layer (interleaved [g0, u0, g1, u1, ...] w13)
            w13 = f"{prefix}.mlp.experts.w13_weight"
            w2 = f"{prefix}.mlp.experts.w2_weight"
            mxfp8_names.extend((w13, w2))
            tensors[w13] = ("F8_E4M3", (experts, 2 * inter, hidden), encode_pattern("F8_E4M3", (experts, 2 * inter, hidden), 240 + layer))
            tensors[f"{prefix}.mlp.experts.w13_weight_scale"] = (
                "U8",
                (experts, 2 * inter, hidden // 32),
                encode_pattern("U8", (experts, 2 * inter, hidden // 32), 250 + layer),
            )
            tensors[w2] = ("F8_E4M3", (experts, hidden, inter), encode_pattern("F8_E4M3", (experts, hidden, inter), 260 + layer))
            tensors[f"{prefix}.mlp.experts.w2_weight_scale"] = (
                "U8",
                (experts, hidden, inter // 32),
                encode_pattern("U8", (experts, hidden, inter // 32), 270 + layer),
            )

    if with_visual:
        add("model.visual.proj_in.weight", "BF16", (16, 16), seed=300)
        add("model.visual.backbone.ln_pre.weight", "BF16", (16,), seed=301)

    shard_name = "model-00001-of-00001.safetensors"
    write_safetensors(root / shard_name, tensors)
    if with_index:
        (root / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 0},
                    "weight_map": {name: shard_name for name in sorted(tensors)},
                },
                sort_keys=True,
            )
        )

    mtp_tensors = {}
    if with_mtp:
        def add_mtp(name, shape, seed):
            mtp_tensors[name] = ("BF16", shape, encode_pattern("BF16", shape, seed))

        add_mtp("fuse_weight", (mtp_layers + 1, 3), 400)
        add_mtp("mask_embed", (hidden,), 401)
        add_mtp("norm.weight", (hidden,), 402)
        for layer in range(mtp_layers):
            prefix = f"layers.{layer}"
            add_mtp(f"{prefix}.dflare_norm.weight", (hidden,), 410 + layer)
            add_mtp(f"{prefix}.input_layernorm.weight", (hidden,), 411 + layer)
            add_mtp(f"{prefix}.post_attention_layernorm.weight", (hidden,), 412 + layer)
            add_mtp(f"{prefix}.self_attn.q_proj.weight", (q_dim, hidden), 413 + layer)
            add_mtp(f"{prefix}.self_attn.k_proj.weight", (kv_dim, hidden), 414 + layer)
            add_mtp(f"{prefix}.self_attn.v_proj.weight", (kv_dim, hidden), 415 + layer)
            add_mtp(f"{prefix}.self_attn.k_proj_ctx.weight", (kv_dim, hidden), 416 + layer)
            add_mtp(f"{prefix}.self_attn.v_proj_ctx.weight", (kv_dim, hidden), 417 + layer)
            add_mtp(f"{prefix}.self_attn.o_proj.weight", (hidden, q_dim), 418 + layer)
            add_mtp(f"{prefix}.self_attn.q_norm.weight", (head_dim,), 419 + layer)
            add_mtp(f"{prefix}.self_attn.k_norm.weight", (head_dim,), 420 + layer)
            add_mtp(f"{prefix}.self_attn.k_norm_ctx.weight", (head_dim,), 421 + layer)
            add_mtp(f"{prefix}.mlp.gate_proj.weight", (mtp_inter, hidden), 422 + layer)
            add_mtp(f"{prefix}.mlp.up_proj.weight", (mtp_inter, hidden), 423 + layer)
            add_mtp(f"{prefix}.mlp.down_proj.weight", (hidden, mtp_inter), 424 + layer)
        add_mtp("markov_head.dflare_norm.weight", (hidden,), 450)
        add_mtp("markov_head.markov_w1.weight", (vocab_size, markov_rank), 451)
        add_mtp("markov_head.rnn_proj.weight", (3 * markov_rank, 2 * markov_rank + 2 * hidden), 452)
        add_mtp("markov_head.rnn_proj.bias", (3 * markov_rank,), 453)
        add_mtp("markov_head.hidden_out.weight", (hidden, markov_rank), 454)
        add_mtp("markov_head.hidden_out.bias", (hidden,), 455)
        write_safetensors(root / "mtp.safetensors", mtp_tensors)

    if with_hf_quant:
        hf_quant = {
            "quant_method": "inkling2",
            "model": {
                "parameter_groups": [
                    {
                        "compute_dtype": "float32",
                        "output_dtype": "float32",
                        "required_activation_quantization": None,
                        "tensors": sorted(f32_names),
                        "weight_block_shape": [],
                        "weight_transform": "cast",
                    },
                    {
                        "compute_dtype": "bfloat16",
                        "output_dtype": "bfloat16",
                        "required_activation_quantization": None,
                        "tensors": sorted(bf16_names),
                        "weight_block_shape": [],
                        "weight_transform": "cast",
                    },
                    {
                        "compute_dtype": "nvfp4",
                        "output_dtype": "uint8",
                        "weight_block_shape": [1, 16],
                        "weight_scale_format": "amax_denominator",
                        "weight_transform": "nvfp4_nearest",
                        "tensors": sorted(nvfp4_names),
                    },
                    {
                        "compute_dtype": "mxfp8",
                        "output_dtype": "float8_e4m3fn",
                        "weight_block_shape": [32, 32],
                        "weight_transform": "mxfp8_nearest",
                        "tensors": sorted(mxfp8_names),
                    },
                ]
            },
            "mtp": {
                "parameter_groups": [
                    {
                        "compute_dtype": "bfloat16",
                        "output_dtype": "bfloat16",
                        "required_activation_quantization": None,
                        "tensors": sorted(mtp_tensors),
                        "weight_block_shape": [],
                        "weight_transform": "cast",
                    }
                ]
            },
        }
        (root / "hf_quant_config.json").write_text(json.dumps(hf_quant, sort_keys=True, indent=2))

    return tensors, mtp_tensors


def parse_qep(data):
    header_end = data.index(b"end\n") + 4
    lines = data[:header_end].decode("ascii").splitlines()
    tensors = {}
    device = {}
    provenance = {}
    for line in lines:
        fields = line.split()
        if fields[0] == "tensor":
            tensors[fields[1]] = {
                "dtype": fields[2],
                "shape": fields[3],
                "layout": fields[4],
                "offset": int(fields[5]),
                "byte_length": int(fields[6]),
                "sha256": fields[7],
            }
        elif fields[0] == "device_tensor":
            device[fields[1]] = {
                "dtype": fields[2],
                "shape": fields[3],
                "layout": fields[4],
                "range_count": int(fields[5]),
                "zero_tail": int(fields[6]),
                "ranges": [],
            }
        elif fields[0] == "device_range":
            device[fields[1]]["ranges"].append(
                {
                    "file": fields[2],
                    "offset": int(fields[3]),
                    "byte_length": int(fields[4]),
                    "sha256": fields[5],
                }
            )
        elif fields[0] == "provenance":
            provenance[fields[1]] = (fields[2], fields[3].split(","))
    return lines, tensors, device, provenance


def payload(data, desc):
    return data[desc["offset"] : desc["offset"] + desc["byte_length"]]


class ExportInkling2Tests(unittest.TestCase):
    def test_target_embedded_and_reference_weights_parity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            sources, _ = make_synthetic_inkling2_checkpoint(ckpt)

            emb_path = root / "target_emb.qep"
            emb_path2 = root / "target_emb_repeat.qep"
            ref_path = root / "target_ref.qep"

            res1 = export_inkling2(ckpt, emb_path, target="target", reference_weights=False)
            res2 = export_inkling2(ckpt, emb_path2, target="target", reference_weights=False)
            ref_res = export_inkling2(ckpt, ref_path, target="target", reference_weights=True)

            emb_data = emb_path.read_bytes()
            ref_data = ref_path.read_bytes()
            self.assertEqual(emb_data, emb_path2.read_bytes())
            self.assertEqual(res1["sha256"], res2["sha256"])
            self.assertEqual(res1["sha256"], hashlib.sha256(emb_data).hexdigest())
            self.assertEqual(res1["format_version"], FORMAT_VERSION)
            self.assertEqual(res1["excluded_visual_count"], 2)
            self.assertEqual(ref_res["excluded_visual_count"], 2)

            lines, emb_tensors, emb_device, emb_prov = parse_qep(emb_data)
            ref_lines, ref_tensors, ref_device, ref_prov = parse_qep(ref_data)

            self.assertEqual(lines[0], "sm80-exec/v3")
            self.assertIn("shape inkling2_loop 0..3 visits 6 batch 1..32 spec 7", lines)
            self.assertEqual(len(emb_device), 0)
            self.assertEqual(len(emb_prov), len(emb_tensors))
            self.assertFalse(any(name.startswith("model.visual.") for name in emb_tensors))

            # Every inline tensor is 256-byte aligned with exact SHA-256.
            for name, desc in emb_tensors.items():
                self.assertEqual(desc["offset"] % 256, 0, name)
                self.assertEqual(
                    desc["sha256"],
                    hashlib.sha256(payload(emb_data, desc)).hexdigest(),
                    name,
                )

            # Verify NVFP4 layers (0, 1) keep exact interleaved bytes and compute f32 scale_2.
            for layer in (0, 1):
                w13_name = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
                w13_s_name = f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale"
                w13_s2_name = f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale_2"
                w2_s2_name = f"model.llm.layers.{layer}.mlp.experts.w2_weight_scale_2"
                self.assertEqual(
                    (emb_tensors[w13_name]["dtype"], emb_tensors[w13_name]["layout"]),
                    ("u8", "modelopt-nvfp4-weight-v1"),
                )
                self.assertEqual(payload(emb_data, emb_tensors[w13_name]), sources[w13_name][2])
                self.assertEqual(
                    (emb_tensors[w13_s_name]["dtype"], emb_tensors[w13_s_name]["layout"]),
                    ("fp8e4m3", "modelopt-nvfp4-block-scale-v1"),
                )
                self.assertEqual(
                    (emb_tensors[w13_s2_name]["dtype"], emb_tensors[w13_s2_name]["shape"], emb_tensors[w13_s2_name]["layout"]),
                    ("f32", "4", "modelopt-nvfp4-global-scale-v1"),
                )
                expected_w13_s2 = compute_nvfp4_scale_2(
                    sources[f"model.llm.layers.{layer}.mlp.experts.w13_weight_amax"][2],
                    sources[f"model.llm.layers.{layer}.mlp.experts.w13_weight_outer_scale_denominator"][2],
                    4,
                    w13_s2_name,
                )
                self.assertEqual(payload(emb_data, emb_tensors[w13_s2_name]), expected_w13_s2)
                self.assertEqual(
                    emb_prov[w13_s2_name],
                    (
                        "amax-div-outer-scale-denom",
                        [
                            f"model.llm.layers.{layer}.mlp.experts.w13_weight_amax",
                            f"model.llm.layers.{layer}.mlp.experts.w13_weight_outer_scale_denominator",
                        ],
                    ),
                )
                expected_w2_s2 = compute_nvfp4_scale_2(
                    sources[f"model.llm.layers.{layer}.mlp.experts.w2_weight_amax"][2],
                    sources[f"model.llm.layers.{layer}.mlp.experts.w2_weight_outer_scale_denominator"][2],
                    4,
                    w2_s2_name,
                )
                self.assertEqual(payload(emb_data, emb_tensors[w2_s2_name]), expected_w2_s2)

            # Verify MXFP8 layers (2, 3) use mxfp8 layouts and exact zero-copy bytes.
            for layer in (2, 3):
                for proj in ("w13", "w2"):
                    w_name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
                    s_name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight_scale"
                    self.assertEqual(
                        (emb_tensors[w_name]["dtype"], emb_tensors[w_name]["layout"]),
                        ("fp8e4m3", "mxfp8-e4m3-weight-v1"),
                    )
                    self.assertEqual(
                        (emb_tensors[s_name]["dtype"], emb_tensors[s_name]["layout"]),
                        ("u8", "mxfp8-ue8m0-scale-v1"),
                    )
                    self.assertEqual(payload(emb_data, emb_tensors[w_name]), sources[w_name][2])
                    self.assertEqual(payload(emb_data, emb_tensors[s_name]), sources[s_name][2])

            # Reference-weights mode embeds ONLY the 4 computed NVFP4 scale_2 tensors.
            self.assertEqual(ref_res["tensor_count"], 4)
            self.assertEqual(
                set(ref_tensors),
                {
                    "model.llm.layers.0.mlp.experts.w13_weight_scale_2",
                    "model.llm.layers.0.mlp.experts.w2_weight_scale_2",
                    "model.llm.layers.1.mlp.experts.w13_weight_scale_2",
                    "model.llm.layers.1.mlp.experts.w2_weight_scale_2",
                },
            )
            self.assertEqual(len(ref_tensors) + len(ref_device), len(emb_tensors))
            self.assertEqual(len(ref_prov), len(emb_tensors))
            self.assertLess(len(ref_data), len(emb_data))
            self.assertIn("shape inkling2_loop 0..3 visits 6 batch 1..32 spec 7", ref_lines)

            # Every referenced device tensor matches embedded bytes bit-for-bit.
            shard_bytes = (ckpt / "model-00001-of-00001.safetensors").read_bytes()
            for name, desc in ref_device.items():
                self.assertEqual(desc["range_count"], 1)
                self.assertEqual(desc["zero_tail"], 0)
                rng = desc["ranges"][0]
                actual = shard_bytes[rng["offset"] : rng["offset"] + rng["byte_length"]]
                self.assertEqual(actual, payload(emb_data, emb_tensors[name]), name)
                self.assertEqual(rng["sha256"], hashlib.sha256(actual).hexdigest(), name)
                self.assertEqual(ref_prov[name][0], "host-copy")

    def test_dspark_embedded_and_reference_weights_parity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            _, mtp_sources = make_synthetic_inkling2_checkpoint(ckpt)

            emb_path = root / "dspark_emb.qep"
            ref_path = root / "dspark_ref.qep"
            emb_res = export_inkling2(ckpt, emb_path, target="dspark", reference_weights=False)
            ref_res = export_inkling2(ckpt, ref_path, target="dspark", reference_weights=True)

            emb_data = emb_path.read_bytes()
            ref_data = ref_path.read_bytes()
            emb_lines, emb_tensors, emb_device, _ = parse_qep(emb_data)
            ref_lines, ref_tensors, ref_device, ref_prov = parse_qep(ref_data)

            self.assertEqual(emb_lines[0], "sm80-exec/v3")
            self.assertIn("shape inkling2_dspark layers 2 block 8 batch 1..32", emb_lines)
            self.assertIn("shape inkling2_dspark layers 2 block 8 batch 1..32", ref_lines)
            self.assertEqual(emb_res["tensor_count"], len(mtp_sources))
            self.assertEqual(len(emb_device), 0)

            # Under --reference-weights, all DSpark tensors are unchanged BF16 references (0 inline).
            self.assertEqual(ref_res["tensor_count"], 0)
            self.assertEqual(len(ref_tensors), 0)
            self.assertEqual(len(ref_device), len(mtp_sources))
            self.assertEqual(ref_res["file_bytes"], len(ref_data))
            self.assertEqual(len(ref_prov), len(mtp_sources))

            mtp_bytes = (ckpt / "mtp.safetensors").read_bytes()
            for name, desc in ref_device.items():
                rng = desc["ranges"][0]
                actual = mtp_bytes[rng["offset"] : rng["offset"] + rng["byte_length"]]
                self.assertEqual(actual, payload(emb_data, emb_tensors[name]), name)
                self.assertEqual(actual, mtp_sources[name][2], name)
                self.assertEqual(rng["sha256"], hashlib.sha256(actual).hexdigest(), name)

    def test_single_shard_without_index_and_without_hf_quant_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            make_synthetic_inkling2_checkpoint(ckpt, with_index=False, with_hf_quant=False)
            out = root / "single.qep"
            res = export_inkling2(ckpt, out, target="target", reference_weights=True)
            self.assertEqual(res["tensor_count"], 4)
            self.assertGreater(res["device_reference_count"], 0)

    def test_cli_invocation_and_safety_checks(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "export_inkling2.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            make_synthetic_inkling2_checkpoint(ckpt)

            out = root / "cli_target.qep"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--target",
                    "target",
                    "--checkpoint",
                    str(ckpt),
                    "--output",
                    str(out),
                    "--reference-weights",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["target"], "target")
            self.assertEqual(summary["tensor_count"], 4)

            # Output inside checkpoint directory must be rejected.
            with self.assertRaisesRegex(ExportError, "outside the read-only checkpoint"):
                export_inkling2(ckpt, ckpt / "bad.qep")

            # Invalid outer scale denominator / amax / f32 overflow / -0.0 normalization.
            for bad_denom in (0.0, -1.0, float("nan"), float("inf")):
                with self.assertRaisesRegex(ExportError, "invalid outer_scale_denominator"):
                    compute_nvfp4_scale_2(
                        struct.pack("<2f", 1.0, 2.0), struct.pack("<f", bad_denom), 2, "t"
                    )
            with self.assertRaisesRegex(ExportError, "expected 4 outer_scale_denominator bytes"):
                compute_nvfp4_scale_2(
                    struct.pack("<2f", 1.0, 2.0), struct.pack("<2f", 1.0, 1.0), 2, "t"
                )
            with self.assertRaisesRegex(ExportError, "invalid amax"):
                compute_nvfp4_scale_2(
                    struct.pack("<2f", -1.0, 2.0), struct.pack("<f", 2688.0), 2, "t"
                )
            with self.assertRaisesRegex(ExportError, "f32 overflow"):
                compute_nvfp4_scale_2(
                    struct.pack("<2f", 1e38, 1.0), struct.pack("<f", 1e-10), 2, "t"
                )
            neg_zero_out = compute_nvfp4_scale_2(
                struct.pack("<2f", -0.0, 0.0), struct.pack("<f", 2688.0), 2, "t"
            )
            self.assertEqual(neg_zero_out, struct.pack("<2f", 0.0, 0.0))

            # Path traversal / non-plain shard names in model.safetensors.index.json must fail.
            for bad_shard in (
                "../escape.safetensors",
                "/abs/path.safetensors",
                "sub/model.safetensors",
                "bad name.safetensors",
                "..",
            ):
                bad_ckpt = root / f"bad_ckpt_{abs(hash(bad_shard))}"
                bad_ckpt.mkdir()
                make_synthetic_inkling2_checkpoint(bad_ckpt)
                index_path = bad_ckpt / "model.safetensors.index.json"
                index = json.loads(index_path.read_text())
                first_key = next(iter(index["weight_map"]))
                index["weight_map"][first_key] = bad_shard
                index_path.write_text(json.dumps(index))
                with self.assertRaisesRegex(ExportError, "plain ASCII filename"):
                    export_inkling2(bad_ckpt, root / f"out_{abs(hash(bad_shard))}.qep")

            # Missing or unexpected tensors in target and DSpark plans must fail.
            cfg = json.loads((ckpt / "config.json").read_text())
            target_ckpt = Inkling2Checkpoint(ckpt, target="target")
            try:
                target_entries = target_ckpt.header_entries()
            finally:
                target_ckpt.close()
            missing_target = dict(target_entries)
            del missing_target["model.llm.norm.weight"]
            with self.assertRaisesRegex(ExportError, "missing checkpoint tensor"):
                plan_target_manifest(cfg, missing_target)
            extra_target = dict(target_entries)
            extra_target["model.llm.stray_tensor"] = ("bf16", (4,))
            with self.assertRaisesRegex(ExportError, "unexpected unconsumed"):
                plan_target_manifest(cfg, extra_target)

            dspark_ckpt = Inkling2Checkpoint(ckpt, target="dspark")
            try:
                dspark_entries = dspark_ckpt.header_entries()
            finally:
                dspark_ckpt.close()
            missing_dspark = dict(dspark_entries)
            del missing_dspark["norm.weight"]
            with self.assertRaisesRegex(ExportError, "missing checkpoint tensor"):
                plan_dspark_manifest(cfg, missing_dspark)
            extra_dspark = dict(dspark_entries)
            extra_dspark["stray_dspark_tensor"] = ("bf16", (4,))
            with self.assertRaisesRegex(ExportError, "unexpected unconsumed"):
                plan_dspark_manifest(cfg, extra_dspark)

    def test_real_inkling2_mini_headers_have_zero_missing_or_unexpected_tensors(self):
        candidates = []
        env_meta = os.environ.get("INKLING2_META_DIR")
        if env_meta:
            candidates.append(Path(env_meta))
        repo_root = Path(__file__).resolve().parents[1]
        candidates.append(repo_root / ".local" / "inkling2-meta")
        try:
            common_dir = subprocess.check_output(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=repo_root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            candidates.append((repo_root / common_dir).resolve().parent / ".local" / "inkling2-meta")
        except Exception:
            pass
        meta_dir = next((p for p in candidates if (p / "model-00001.header.json").is_file()), None)
        if meta_dir is None:
            self.skipTest("real Inkling-2-Mini metadata not present in .local/inkling2-meta")
        model_header_path = meta_dir / "model-00001.header.json"

        config = json.loads((meta_dir / "config.json").read_text())
        hf_quant = json.loads((meta_dir / "hf_quant_config.json").read_text())
        model_header = json.loads(model_header_path.read_text())
        mtp_header = json.loads((meta_dir / "mtp.header.json").read_text())

        model_entries = header_entries_from_json(model_header)
        target_plan = plan_target_manifest(config, model_entries, hf_quant_config=hf_quant)

        all_text_keys = {k for k in model_entries if not k.startswith("model.visual.")}
        all_visual_keys = {k for k in model_entries if k.startswith("model.visual.")}
        self.assertEqual(len(all_text_keys), 822)
        self.assertEqual(len(all_visual_keys), 422)
        self.assertEqual(target_plan.consumed_sources, all_text_keys)
        self.assertEqual(target_plan.excluded_sources, all_visual_keys)
        self.assertEqual(
            target_plan.shape_line,
            "shape inkling2_loop 0..23 visits 48 batch 1..32 spec 7",
        )
        # 822 text tensors -> 782 package tensors (20 NVFP4 layers collapse 4 amax/denom -> 2 scale_2).
        self.assertEqual(len(target_plan.tensors), 782)
        nvfp4_scale2 = [
            t for t in target_plan.tensors if t.transform == "amax-div-outer-scale-denom"
        ]
        mxfp8_weights = [t for t in target_plan.tensors if t.layout == "mxfp8-e4m3-weight-v1"]
        mxfp8_scales = [t for t in target_plan.tensors if t.layout == "mxfp8-ue8m0-scale-v1"]
        self.assertEqual(len(nvfp4_scale2), 40)
        self.assertEqual(len(mxfp8_weights), 8)
        self.assertEqual(len(mxfp8_scales), 8)

        mtp_entries = header_entries_from_json(mtp_header)
        dspark_plan = plan_dspark_manifest(config, mtp_entries, hf_quant_config=hf_quant)
        self.assertEqual(len(mtp_entries), 54)
        self.assertEqual(dspark_plan.consumed_sources, set(mtp_entries))
        self.assertEqual(len(dspark_plan.tensors), 54)
        self.assertEqual(
            dspark_plan.shape_line,
            "shape inkling2_dspark layers 3 block 8 batch 1..32",
        )

    def test_mini_checkpoint_rejects_unsupported_window_and_tap_visits(self):
        # Build minimal header-only Inkling-2-Mini metadata (no weight payloads needed) so this
        # test always runs even when .local/inkling2-meta is absent.
        hidden = 2304
        num_layers = 24
        vocab_size = 201024
        q_heads = 24
        kv_heads = 8
        head_dim = 128
        q_dim = q_heads * head_dim
        kv_dim = kv_heads * head_dim
        d_rel = 16
        rel_extent = 1024
        sconv_k = 4
        experts = 128
        inter = 1152
        gate_rank = 64
        mtp_layers = 3
        mtp_inter = 9216
        markov_rank = 256

        base_config = {
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": hidden,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_size,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "swa_num_attention_heads": q_heads,
                "swa_num_key_value_heads": kv_heads,
                "swa_head_dim": head_dim,
                "sliding_window_size": 1024,
                "d_rel": d_rel,
                "rel_extent": rel_extent,
                "sconv_kernel_size": sconv_k,
                "local_layer_ids": [i for i in range(num_layers) if (i + 1) % 6 != 0],
                "n_layers_per_attn_res_block": 6,
                "n_routed_experts": experts,
                "num_experts_per_tok": 8,
                "n_shared_experts": 0,
                "intermediate_size": inter,
                "use_gate_bias": True,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": gate_rank,
                    "is_varloop": False,
                },
            },
            "mtp_config": {
                "hidden_size": hidden,
                "num_hidden_layers": mtp_layers,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "intermediate_size": mtp_inter,
                "max_position_embeddings": 1048576,
                "q_bias": False,
                "o_bias": False,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 1024,
                "block_size": 8,
                "markov_rank": markov_rank,
                "markov_head_type": "rnn_hidden",
                "target_layer_ids": [5, 23, 41, 48],
            },
        }

        target_entries = {
            "model.llm.embed.weight": ("bf16", (vocab_size, hidden)),
            "model.llm.embed_norm.weight": ("bf16", (hidden,)),
            "model.llm.norm.weight": ("bf16", (hidden,)),
            "model.llm.unembed.weight": ("bf16", (vocab_size, hidden)),
            "model.llm.attn_res.output_query": ("f32", (hidden,)),
            "model.llm.middle_cycle_cross_pass_queries": ("f32", (24, hidden)),
            "model.llm.middle_cycle_cross_pass_kv_queries": ("f32", (24, hidden)),
        }
        for i in range(num_layers - 1):
            shape = (3, hidden) if (i + 2) % 6 == 0 else (hidden,)
            target_entries[f"model.llm.attn_res.attn_queries.{i}"] = ("f32", shape)
        for i in range(num_layers):
            target_entries[f"model.llm.attn_res.mlp_queries.{i}"] = ("f32", (hidden,))
            p = f"model.llm.layers.{i}"
            local = (i + 1) % 6 != 0
            if local:
                target_entries[f"{p}.attn_norm.weight"] = ("bf16", (hidden,))
                target_entries[f"{p}.attn.k_sconv.weight"] = ("bf16", (kv_dim, 1, sconv_k))
                target_entries[f"{p}.attn.v_sconv.weight"] = ("bf16", (kv_dim, 1, sconv_k))
            else:
                target_entries[f"{p}.q_input_norm.weight"] = ("bf16", (hidden,))
                target_entries[f"{p}.k_input_norm.weight"] = ("bf16", (hidden,))
                target_entries[f"{p}.v_input_norm.weight"] = ("bf16", (hidden,))
                target_entries[f"{p}.attn.k_sconv.static_w"] = ("bf16", (sconv_k, kv_dim))
                target_entries[f"{p}.attn.k_sconv.weight_proj"] = ("bf16", (kv_heads * sconv_k, hidden))
                target_entries[f"{p}.attn.v_sconv.static_w"] = ("bf16", (sconv_k, kv_dim))
                target_entries[f"{p}.attn.v_sconv.weight_proj"] = ("bf16", (kv_heads * sconv_k, hidden))
            target_entries[f"{p}.attn.wq_du.weight"] = ("bf16", (q_dim, hidden))
            target_entries[f"{p}.attn.wk_dv.weight"] = ("bf16", (kv_dim, hidden))
            target_entries[f"{p}.attn.wv_dv.weight"] = ("bf16", (kv_dim, hidden))
            target_entries[f"{p}.attn.wr_du.weight"] = ("bf16", (q_heads * d_rel, hidden))
            target_entries[f"{p}.attn.wo_ud.weight"] = ("bf16", (hidden, q_dim))
            target_entries[f"{p}.attn.gate_attn.weight"] = ("bf16", (q_dim, hidden))
            target_entries[f"{p}.attn.attn_sink_proj.weight"] = ("bf16", (q_heads, hidden))
            target_entries[f"{p}.attn.q_l2_clip.scale"] = ("bf16", (q_heads, head_dim))
            target_entries[f"{p}.attn.rel_l2_clip.scale"] = ("bf16", (q_heads, d_rel))
            target_entries[f"{p}.attn.rel_logits_proj.proj"] = ("bf16", (d_rel, rel_extent))
            target_entries[f"{p}.attn_sconv.weight"] = ("bf16", (hidden, 1, sconv_k))
            target_entries[f"{p}.mlp_norm.weight"] = ("bf16", (hidden,))
            target_entries[f"{p}.mlp_sconv.weight"] = ("bf16", (hidden, 1, sconv_k))
            target_entries[f"{p}.mlp.gate.weight"] = ("bf16", (experts, hidden))
            target_entries[f"{p}.mlp.gate.bias"] = ("f32", (experts,))
            if 6 <= i < 18:
                for branch in ("attn", "k", "v", "mlp"):
                    target_entries[f"{p}.controllers.{branch}.down_weight"] = ("bf16", (gate_rank, 2 * hidden))
                    target_entries[f"{p}.controllers.{branch}.forget_weight"] = ("bf16", (hidden, gate_rank))
                    target_entries[f"{p}.controllers.{branch}.gain_weight"] = ("bf16", (hidden, gate_rank))
            if i < 20:
                target_entries[f"{p}.mlp.experts.w13_weight"] = ("u8", (experts, 2 * inter, hidden // 2))
                target_entries[f"{p}.mlp.experts.w13_weight_scale"] = ("fp8e4m3", (experts, 2 * inter, hidden // 16))
                target_entries[f"{p}.mlp.experts.w13_weight_amax"] = ("f32", (experts,))
                target_entries[f"{p}.mlp.experts.w13_weight_outer_scale_denominator"] = ("f32", (1,))
                target_entries[f"{p}.mlp.experts.w2_weight"] = ("u8", (experts, hidden, inter // 2))
                target_entries[f"{p}.mlp.experts.w2_weight_scale"] = ("fp8e4m3", (experts, hidden, inter // 16))
                target_entries[f"{p}.mlp.experts.w2_weight_amax"] = ("f32", (experts,))
                target_entries[f"{p}.mlp.experts.w2_weight_outer_scale_denominator"] = ("f32", (1,))
            else:
                target_entries[f"{p}.mlp.experts.w13_weight"] = ("fp8e4m3", (experts, 2 * inter, hidden))
                target_entries[f"{p}.mlp.experts.w13_weight_scale"] = ("u8", (experts, 2 * inter, hidden // 32))
                target_entries[f"{p}.mlp.experts.w2_weight"] = ("fp8e4m3", (experts, hidden, inter))
                target_entries[f"{p}.mlp.experts.w2_weight_scale"] = ("u8", (experts, hidden, inter // 32))

        mtp_entries = {
            "fuse_weight": ("bf16", (mtp_layers + 1, 4)),
            "mask_embed": ("bf16", (hidden,)),
            "norm.weight": ("bf16", (hidden,)),
            "markov_head.dflare_norm.weight": ("bf16", (hidden,)),
            "markov_head.markov_w1.weight": ("bf16", (vocab_size, markov_rank)),
            "markov_head.rnn_proj.weight": ("bf16", (3 * markov_rank, 2 * markov_rank + 2 * hidden)),
            "markov_head.rnn_proj.bias": ("bf16", (3 * markov_rank,)),
            "markov_head.hidden_out.weight": ("bf16", (hidden, markov_rank)),
            "markov_head.hidden_out.bias": ("bf16", (hidden,)),
        }
        for i in range(mtp_layers):
            p = f"layers.{i}"
            mtp_entries[f"{p}.dflare_norm.weight"] = ("bf16", (hidden,))
            mtp_entries[f"{p}.input_layernorm.weight"] = ("bf16", (hidden,))
            mtp_entries[f"{p}.post_attention_layernorm.weight"] = ("bf16", (hidden,))
            mtp_entries[f"{p}.self_attn.q_proj.weight"] = ("bf16", (q_dim, hidden))
            mtp_entries[f"{p}.self_attn.k_proj.weight"] = ("bf16", (kv_dim, hidden))
            mtp_entries[f"{p}.self_attn.v_proj.weight"] = ("bf16", (kv_dim, hidden))
            mtp_entries[f"{p}.self_attn.k_proj_ctx.weight"] = ("bf16", (kv_dim, hidden))
            mtp_entries[f"{p}.self_attn.v_proj_ctx.weight"] = ("bf16", (kv_dim, hidden))
            mtp_entries[f"{p}.self_attn.o_proj.weight"] = ("bf16", (hidden, q_dim))
            mtp_entries[f"{p}.self_attn.q_norm.weight"] = ("bf16", (head_dim,))
            mtp_entries[f"{p}.self_attn.k_norm.weight"] = ("bf16", (head_dim,))
            mtp_entries[f"{p}.self_attn.k_norm_ctx.weight"] = ("bf16", (head_dim,))
            mtp_entries[f"{p}.mlp.gate_proj.weight"] = ("bf16", (mtp_inter, hidden))
            mtp_entries[f"{p}.mlp.up_proj.weight"] = ("bf16", (mtp_inter, hidden))
            mtp_entries[f"{p}.mlp.down_proj.weight"] = ("bf16", (hidden, mtp_inter))

        # Baseline Mini settings succeed.
        plan_target_manifest(base_config, target_entries)
        plan_dspark_manifest(base_config, mtp_entries)

        # Non-1024 target sliding window must be rejected at export.
        bad_target_window = json.loads(json.dumps(base_config))
        bad_target_window["text_config"]["sliding_window_size"] = 512
        with self.assertRaisesRegex(ExportError, "sliding_window_size 512"):
            plan_target_manifest(bad_target_window, target_entries)

        # Non-default DSpark tap visits [4, 22, 40, 48] must be rejected by both target & DSpark export.
        bad_taps = json.loads(json.dumps(base_config))
        bad_taps["mtp_config"]["target_layer_ids"] = [4, 22, 40, 48]
        with self.assertRaisesRegex(ExportError, "target_layer_ids"):
            plan_dspark_manifest(bad_taps, mtp_entries)
        with self.assertRaisesRegex(ExportError, "target_layer_ids"):
            plan_target_manifest(bad_taps, target_entries)

        # Non-1024 DSpark sliding window must also be rejected at export.
        bad_dspark_window = json.loads(json.dumps(base_config))
        bad_dspark_window["mtp_config"]["sliding_window_size"] = 512
        with self.assertRaisesRegex(ExportError, "sliding_window_size 512"):
            plan_dspark_manifest(bad_dspark_window, mtp_entries)


if __name__ == "__main__":
    unittest.main()
