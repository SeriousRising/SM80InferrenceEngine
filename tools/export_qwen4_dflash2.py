"""Export RadixArk/Qwen4-35B-A3B-Dflash2 as a verified by-reference sm80-dflash2/v1 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
from typing import Any

MANIFEST_FORMAT = "sm80-dflash2/v1"
MODEL_TYPE = "qwen4_dflash2"
WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"

EXPECTED_CONFIG: dict[str, Any] = {
    "layers": 5,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 248320,
    "sliding_window": 2048,
    "is_causal": True,
    "block_size": 8,
    "steps": 7,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "mask_token_id": 248077,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "rope_theta": 10000000.0,
    "rms_norm_eps": 1e-6,
}

_VENDOR_ALIASES: dict[str, str] = {
    "encoder.fc.weight": "fc.weight",
    "encoder.output_norm_enc.weight": "hidden_norm.weight",
}


class ExportError(RuntimeError):
    """Raised when checkpoint config or safetensors weights fail validation."""


def expected_tensor_specs(config: dict[str, Any] | None = None) -> dict[str, list[int]]:
    """Return the exact map of 81 expected BF16 tensor names to their shapes."""
    cfg = config or EXPECTED_CONFIG
    layers = int(cfg["layers"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])
    num_taps = len(cfg["target_layer_ids"])
    conv_taps = int(cfg["conv_kernel_size"])
    conv_groups = hidden // int(cfg["conv_group_size"])
    rank = int(cfg["selector_rank"])

    specs: dict[str, list[int]] = {
        "fc.weight": [hidden, num_taps * hidden],
        "hidden_norm.weight": [hidden],
        "norm.weight": [hidden],
        "candidate_selector.predecessor_codebook": [vocab, rank],
        "candidate_selector.successor_codebook": [vocab, rank],
        "candidate_selector.hidden_projection.weight": [rank, hidden],
    }
    for layer in range(layers):
        prefix = f"layers.{layer}"
        specs[f"{prefix}.input_layernorm.weight"] = [hidden]
        specs[f"{prefix}.post_attention_layernorm.weight"] = [hidden]
        specs[f"{prefix}.self_attn.q_proj.weight"] = [q_heads * head_dim, hidden]
        specs[f"{prefix}.self_attn.k_proj.weight"] = [kv_heads * head_dim, hidden]
        specs[f"{prefix}.self_attn.v_proj.weight"] = [kv_heads * head_dim, hidden]
        specs[f"{prefix}.self_attn.o_proj.weight"] = [hidden, q_heads * head_dim]
        specs[f"{prefix}.self_attn.q_norm.weight"] = [head_dim]
        specs[f"{prefix}.self_attn.k_norm.weight"] = [head_dim]
        specs[f"{prefix}.mlp.gate_proj.weight"] = [inter, hidden]
        specs[f"{prefix}.mlp.up_proj.weight"] = [inter, hidden]
        specs[f"{prefix}.mlp.down_proj.weight"] = [hidden, inter]
        specs[f"{prefix}.attention_conv.base_kernel"] = [2, conv_taps, hidden]
        specs[f"{prefix}.attention_conv.kernel_projection.weight"] = [
            2 * conv_taps * conv_groups,
            hidden,
        ]
        specs[f"{prefix}.mlp_conv.base_kernel"] = [2, conv_taps, hidden]
        specs[f"{prefix}.mlp_conv.kernel_projection.weight"] = [
            2 * conv_taps * conv_groups,
            hidden,
        ]
    return specs


_FLAT_SELF_ATTN_LEAF_NAMES = frozenset(
    {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
        "q_norm.weight",
        "k_norm.weight",
    }
)


def _canonical_tensor_name(raw_name: str) -> str:
    if raw_name in _VENDOR_ALIASES:
        return _VENDOR_ALIASES[raw_name]
    name = raw_name[len("model.") :] if raw_name.startswith("model.") else raw_name
    if name in _VENDOR_ALIASES:
        return _VENDOR_ALIASES[name]
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "layers" and parts[1].isdigit() and parts[2] in _FLAT_SELF_ATTN_LEAF_NAMES:
        return f"layers.{parts[1]}.self_attn.{parts[2]}"
    return name


def _lookup_field(
    text_cfg: dict[str, Any],
    dflash_cfg: dict[str, Any],
    keys: tuple[str, ...],
    *,
    default: Any = None,
    required: bool = True,
) -> Any:
    for container in (dflash_cfg, text_cfg):
        for key in keys:
            if key in container and container[key] is not None:
                return container[key]
    if required:
        raise ExportError(f"missing required config field (checked {keys})")
    return default


def _extract_rope_theta(text_cfg: dict[str, Any], dflash_cfg: dict[str, Any]) -> float:
    for container in (dflash_cfg, text_cfg):
        if container.get("rope_theta") is not None:
            return float(container["rope_theta"])
        for nested_key in ("rope_parameters", "rope_scaling"):
            nested = container.get(nested_key)
            if isinstance(nested, dict) and nested.get("rope_theta") is not None:
                return float(nested["rope_theta"])
    raise ExportError("missing required rope_theta in config.json")


def validate_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Validate HF config.json against the pinned Qwen4-35B-A3B-Dflash2 contract."""
    if not isinstance(raw_config, dict):
        raise ExportError("config.json root must be a JSON object")
    text_cfg = raw_config.get("text_config") if isinstance(raw_config.get("text_config"), dict) else raw_config
    dflash_cfg = text_cfg.get("dflash_config")
    if dflash_cfg is None:
        dflash_cfg = raw_config.get("dflash_config")
    if dflash_cfg is None:
        dflash_cfg = {}
    if not isinstance(dflash_cfg, dict):
        raise ExportError("dflash_config must be a JSON object when present")

    layers = int(_lookup_field(text_cfg, dflash_cfg, ("num_hidden_layers", "layers")))
    hidden_size = int(_lookup_field(text_cfg, dflash_cfg, ("hidden_size",)))
    intermediate_size = int(_lookup_field(text_cfg, dflash_cfg, ("intermediate_size",)))
    num_attention_heads = int(_lookup_field(text_cfg, dflash_cfg, ("num_attention_heads",)))
    num_key_value_heads = int(_lookup_field(text_cfg, dflash_cfg, ("num_key_value_heads",)))
    head_dim = int(
        _lookup_field(
            text_cfg,
            dflash_cfg,
            ("head_dim",),
            default=hidden_size // num_attention_heads,
            required=False,
        )
    )
    vocab_size = int(
        _lookup_field(
            text_cfg,
            dflash_cfg,
            ("vocab_size",),
            default=EXPECTED_CONFIG["vocab_size"],
            required=False,
        )
    )
    sliding_window = int(
        _lookup_field(text_cfg, dflash_cfg, ("sliding_window", "sliding_window_size"))
    )
    is_causal = _lookup_field(text_cfg, dflash_cfg, ("is_causal",))
    if not isinstance(is_causal, bool):
        raise ExportError(f"is_causal must be boolean, got {is_causal!r}")
    block_size = int(_lookup_field(text_cfg, dflash_cfg, ("block_size",)))
    target_layer_ids = _lookup_field(text_cfg, dflash_cfg, ("target_layer_ids",))
    if not isinstance(target_layer_ids, list) or not all(isinstance(v, int) for v in target_layer_ids):
        raise ExportError(f"target_layer_ids must be a list of ints, got {target_layer_ids!r}")
    mask_token_id = int(_lookup_field(text_cfg, dflash_cfg, ("mask_token_id",)))
    conv_kernel_size = int(_lookup_field(text_cfg, dflash_cfg, ("conv_kernel_size",)))
    conv_group_size = int(_lookup_field(text_cfg, dflash_cfg, ("conv_group_size",)))
    selector_rank = int(_lookup_field(text_cfg, dflash_cfg, ("selector_rank",)))
    selector_top_k = int(_lookup_field(text_cfg, dflash_cfg, ("selector_top_k",)))
    rope_theta = _extract_rope_theta(text_cfg, dflash_cfg)
    rms_norm_eps = float(
        _lookup_field(text_cfg, dflash_cfg, ("rms_norm_eps",), default=1e-6, required=False)
    )

    # Reject unsupported architectural variants so silent divergence is impossible.
    if bool(_lookup_field(text_cfg, dflash_cfg, ("use_gemma_norm",), default=False, required=False)):
        raise ExportError("use_gemma_norm=true is unsupported for Qwen4 DFlash2")
    if bool(_lookup_field(text_cfg, dflash_cfg, ("attention_bias",), default=False, required=False)):
        raise ExportError("attention_bias=true is unsupported for Qwen4 DFlash2")
    if bool(_lookup_field(text_cfg, dflash_cfg, ("attention_sink_bias",), default=False, required=False)):
        raise ExportError("attention_sink_bias=true is unsupported for Qwen4 DFlash2")
    if _lookup_field(text_cfg, dflash_cfg, ("attention_value_scale",), default=None, required=False) is not None:
        raise ExportError("attention_value_scale is unsupported for Qwen4 DFlash2")
    hidden_act = _lookup_field(text_cfg, dflash_cfg, ("hidden_act",), default="silu", required=False)
    if hidden_act != "silu":
        raise ExportError(f"unsupported hidden_act={hidden_act!r}; expected 'silu'")
    output_multiplier = float(
        _lookup_field(text_cfg, dflash_cfg, ("output_multiplier",), default=1.0, required=False)
    )
    if not math.isclose(output_multiplier, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ExportError(f"unsupported output_multiplier={output_multiplier!r}; expected 1.0")
    softcap = _lookup_field(
        text_cfg, dflash_cfg, ("final_logit_softcapping",), default=None, required=False
    )
    if softcap is not None:
        raise ExportError(f"unsupported final_logit_softcapping={softcap!r}; expected null")
    layer_types = _lookup_field(text_cfg, dflash_cfg, ("layer_types",), default=None, required=False)
    if layer_types is not None:
        if layer_types != ["sliding_attention"] * layers:
            raise ExportError(
                f"expected all {layers} layers to be 'sliding_attention', got {layer_types!r}"
            )
    partial_rotary = float(
        _lookup_field(text_cfg, dflash_cfg, ("partial_rotary_factor",), default=1.0, required=False)
    )
    if not math.isclose(partial_rotary, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ExportError(f"unsupported partial_rotary_factor={partial_rotary!r}; expected 1.0")

    validated: dict[str, Any] = {
        "layers": layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "sliding_window": sliding_window,
        "is_causal": is_causal,
        "block_size": block_size,
        "steps": block_size - 1,
        "target_layer_ids": list(target_layer_ids),
        "mask_token_id": mask_token_id,
        "conv_kernel_size": conv_kernel_size,
        "conv_group_size": conv_group_size,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
    }

    for key, expected in EXPECTED_CONFIG.items():
        actual = validated[key]
        if isinstance(expected, float):
            if not math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-12):
                raise ExportError(f"config mismatch for {key}: expected {expected!r}, got {actual!r}")
        elif actual != expected:
            raise ExportError(f"config mismatch for {key}: expected {expected!r}, got {actual!r}")

    return validated


def parse_safetensors_header(path: Path) -> tuple[int, int, dict[str, dict[str, Any]]]:
    """Read and validate a safetensors header; return (file_size, data_start, header_dict)."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ExportError(f"truncated safetensors header: {path}")
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        data_start = 8 + header_len
        if header_len == 0 or data_start > file_size:
            raise ExportError(f"invalid safetensors header length {header_len}: {path}")
        raw_header = fh.read(header_len)
    if len(raw_header) != header_len:
        raise ExportError(f"truncated safetensors JSON header: {path}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExportError(f"invalid safetensors JSON header in {path}: {error}") from error
    if not isinstance(header, dict):
        raise ExportError(f"safetensors header must be a JSON object: {path}")
    return file_size, data_start, header


EXPECTED_QSA_SIDECAR_NUM_HEADS = 16
EXPECTED_QSA_SIDECAR_HEAD_DIM = 256


def expected_qsa_sidecar_tensor_specs(config: dict[str, Any] | None = None) -> dict[str, list[int]]:
    """Return the exact map of 24 optional DFly2 QSA-Sparse + MTP-fusion BF16 tensors."""
    cfg = config or EXPECTED_CONFIG
    layers = int(cfg["layers"])
    hidden = int(cfg["hidden_size"])
    q_dim = EXPECTED_QSA_SIDECAR_NUM_HEADS * EXPECTED_QSA_SIDECAR_HEAD_DIM  # 4096
    specs: dict[str, list[int]] = {
        "mtp_fusion.enorm.weight": [hidden],
        "mtp_fusion.hnorm.weight": [hidden],
        "mtp_fusion.eh_proj.weight": [hidden, 2 * hidden],
        "mtp_fusion.gate": [hidden],
    }
    for layer in range(layers):
        prefix = f"qsa_sidecars.{layer}"
        specs[f"{prefix}.input_layernorm.weight"] = [hidden]
        specs[f"{prefix}.q_proj.weight"] = [2 * q_dim, hidden]
        specs[f"{prefix}.q_norm.weight"] = [EXPECTED_QSA_SIDECAR_HEAD_DIM]
        specs[f"{prefix}.o_proj.weight"] = [hidden, q_dim]
    return specs


def inspect_tensors(
    weights_path: Path,
    config: dict[str, Any],
) -> tuple[int, dict[str, dict[str, Any]], bool]:
    """Validate 81 base BF16 tensors (or 105 with DFly2 QSA-Sparse + MTP sidecar)."""
    file_size, data_start, header = parse_safetensors_header(weights_path)
    base_expected = expected_tensor_specs(config)
    sidecar_expected = expected_qsa_sidecar_tensor_specs(config)
    raw_canonicals = {
        _canonical_tensor_name(raw_name)
        for raw_name in header
        if raw_name != "__metadata__"
    }
    has_qsa_sidecar = any(name in sidecar_expected for name in raw_canonicals)
    expected = dict(base_expected)
    if has_qsa_sidecar:
        expected.update(sidecar_expected)
    resolved: dict[str, dict[str, Any]] = {}
    ranges: list[tuple[int, int, str]] = []

    for raw_name, entry in header.items():
        if raw_name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ExportError(f"invalid tensor header entry for {raw_name!r}")
        canonical = _canonical_tensor_name(raw_name)
        if canonical in resolved:
            raise ExportError(f"duplicate canonical tensor {canonical!r} (from {raw_name!r})")
        if canonical not in expected:
            raise ExportError(f"unexpected tensor {raw_name!r} (canonical {canonical!r})")
        dtype = entry.get("dtype")
        if dtype != "BF16":
            raise ExportError(f"tensor {canonical!r}: expected dtype 'BF16', got {dtype!r}")
        shape = entry.get("shape")
        expected_shape = expected[canonical]
        if shape != expected_shape:
            raise ExportError(
                f"tensor {canonical!r}: expected shape {expected_shape}, got {shape!r}"
            )
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
        ):
            raise ExportError(f"tensor {canonical!r}: invalid data_offsets {offsets!r}")
        rel_start, rel_end = offsets
        expected_nbytes = math.prod(expected_shape) * 2
        if rel_start < 0 or rel_end < rel_start or (rel_end - rel_start) != expected_nbytes:
            raise ExportError(
                f"tensor {canonical!r}: byte span [{rel_start}, {rel_end}) != {expected_nbytes} B"
            )
        abs_start = data_start + rel_start
        abs_end = data_start + rel_end
        if abs_end > file_size:
            raise ExportError(
                f"tensor {canonical!r}: range [{abs_start}, {abs_end}) exceeds file size {file_size}"
            )
        ranges.append((abs_start, abs_end, canonical))
        resolved[canonical] = {
            "dtype": "BF16",
            "shape": list(expected_shape),
            "offset": abs_start,
            "nbytes": expected_nbytes,
        }

    missing = sorted(set(expected) - set(resolved))
    if missing:
        raise ExportError(
            f"missing {len(missing)} required DFlash2 tensors (first 5: {missing[:5]})"
        )
    expected_count = 105 if has_qsa_sidecar else 81
    if len(resolved) != expected_count:
        raise ExportError(f"expected exactly {expected_count} DFlash2 tensors, got {len(resolved)}")

    ranges.sort()
    for idx in range(1, len(ranges)):
        prev_start, prev_end, prev_name = ranges[idx - 1]
        cur_start, _cur_end, cur_name = ranges[idx]
        if cur_start < prev_end:
            raise ExportError(
                f"overlapping tensor byte ranges: {prev_name} [{prev_start}, {prev_end}) "
                f"and {cur_name} starting at {cur_start}"
            )

    return file_size, resolved, has_qsa_sidecar


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def build_manifest(
    model_dir: Path,
    *,
    compute_hashes: bool = True,
    weights_file: str = WEIGHTS_FILENAME,
) -> dict[str, Any]:
    """Validate checkpoint directory and build the sm80-dflash2/v1 manifest dict."""
    if not weights_file or Path(weights_file).is_absolute() or ".." in Path(weights_file).parts:
        raise ExportError(f"unsafe relative weights_file: {weights_file!r}")
    config_path = model_dir / CONFIG_FILENAME
    weights_path = model_dir / weights_file
    if not config_path.is_file():
        raise ExportError(f"missing {CONFIG_FILENAME} in {model_dir}")
    if not weights_path.is_file():
        raise ExportError(f"missing {weights_file} in {model_dir}")

    config_bytes = config_path.read_bytes()
    try:
        raw_config = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExportError(f"invalid JSON in {config_path}: {error}") from error

    config = validate_config(raw_config)
    weights_bytes, tensors, has_qsa_sidecar = inspect_tensors(weights_path, config)

    if compute_hashes:
        config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        weights_sha256 = _sha256_file(weights_path)
        with weights_path.open("rb") as fh:
            if weights_bytes > 0:
                with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    for name in sorted(tensors):
                        meta = tensors[name]
                        start = meta["offset"]
                        end = start + meta["nbytes"]
                        meta["sha256"] = hashlib.sha256(memoryview(mm)[start:end]).hexdigest()
    else:
        config_sha256 = None
        weights_sha256 = None

    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "model_type": MODEL_TYPE,
        "config_sha256": config_sha256,
        "weights_file": weights_file,
        "weights_sha256": weights_sha256,
        "weights_bytes": weights_bytes,
        "config": config,
        "tensors": {name: tensors[name] for name in sorted(tensors)},
    }
    if has_qsa_sidecar:
        manifest["has_qsa_sidecar"] = True
    return manifest


def export_dflash2(
    model_dir: Path,
    output_path: Path,
    *,
    weights_file: str = WEIGHTS_FILENAME,
) -> dict[str, Any]:
    """Validate, hash, and atomically write the sm80-dflash2/v1 JSON manifest."""
    manifest = build_manifest(model_dir, compute_hashes=True, weights_file=weights_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    payload = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    try:
        tmp_path.write_text(payload, encoding="utf-8", newline="\n")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        "--input",
        dest="model",
        type=Path,
        required=True,
        help="directory containing RadixArk/Qwen4-35B-A3B-Dflash2 config.json and safetensors",
    )
    parser.add_argument(
        "--weights-file",
        type=str,
        default=WEIGHTS_FILENAME,
        help=f"relative safetensors filename inside --model (default: {WEIGHTS_FILENAME})",
    )
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        required=True,
        help="destination path for the sm80-dflash2/v1 JSON manifest",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="compute SHA-256 digests and write manifest JSON (default: dry-run validation only)",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        plan = build_manifest(args.model, compute_hashes=False, weights_file=args.weights_file)
        total_tensor_bytes = sum(t["nbytes"] for t in plan["tensors"].values())
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "format": plan["format"],
                    "model_type": plan["model_type"],
                    "model_dir": str(args.model),
                    "output": str(args.output),
                    "weights_file": plan["weights_file"],
                    "weights_bytes": plan["weights_bytes"],
                    "tensor_count": len(plan["tensors"]),
                    "has_qsa_sidecar": bool(plan.get("has_qsa_sidecar", False)),
                    "total_tensor_bytes": total_tensor_bytes,
                    "config": plan["config"],
                }
            )
        )
        return 0
    manifest = export_dflash2(args.model, args.output, weights_file=args.weights_file)
    print(
        f"wrote {manifest['format']} manifest ({len(manifest['tensors'])} tensors, "
        f"has_qsa_sidecar={bool(manifest.get('has_qsa_sidecar', False))}, "
        f"{manifest['weights_bytes']} B) to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
