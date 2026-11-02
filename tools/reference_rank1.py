#!/usr/bin/env python3
"""NumPy reference for the rank-1 tail: final HC mixer + lm_head + greedy argmax.

Follows docs/rank1.md: vLLM model.py:611-624 returns the final mixer's
single-stream sample; hyperconnection.py:153-188 (combine_and_mix with
use_combine=False) materializes the pending layer-47 combine, applies the
grouped GemmaRMSNorm, the low-rank gate and the gated stream mean;
model.py:874-875 projects through the untied BF16 lm_head [vocab, hidden].
Layers 24-47 themselves use reference_layer0.run_decode_step_range, which is
already layer-index generic (layer 25 carries no PLE: ple_layer_ids=[2]).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reference_layer0 import (
    CheckpointTensors,
    _linear,
    _rms_norm,
    _sigmoid,
    _silu,
    bf16_round,
    bf16_ulp,
)


@dataclass(frozen=True)
class HeadConfig:
    hidden_size: int = 2560
    hc_count: int = 4
    hc_lowrank: int = 320
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


@dataclass
class HeadOutput:
    multi: np.ndarray  # [T, HC*H] materialized streams (MTP hidden input)
    sample: np.ndarray  # [T, H] final single stream feeding lm_head
    logits: np.ndarray  # [T, V] BF16-rounded, as vLLM's BF16 lm_head emits
    argmax: np.ndarray  # [T] int64 greedy next-token ids (first index on ties)
    near_tie: np.ndarray  # [T] bool: top-1/top-2 gap within 1 BF16 ulp (argmax may legitimately differ)


class FinalHeadReference:
    """Final mixer + lm_head from float32 copies of the BF16 checkpoint weights."""

    def __init__(
        self,
        config: HeadConfig,
        norm: np.ndarray,
        down: np.ndarray,
        up: np.ndarray,
        lm_head: np.ndarray,
    ) -> None:
        c = config
        flat = c.hyper_hidden_size
        expected = {
            "hc_norm.weight": (norm, (flat,)),
            "input_mix_weight_down.weight": (down, (c.hc_lowrank, flat)),
            "input_mix_weight_up.weight": (up, (flat, c.hc_lowrank)),
            "lm_head.weight": (lm_head, (c.vocab_size, c.hidden_size)),
        }
        for name, (tensor, shape) in expected.items():
            if tensor.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {tensor.shape}")
        self.config = c
        self.norm = np.asarray(norm, dtype=np.float32)
        self.down = np.asarray(down, dtype=np.float32)
        self.up = np.asarray(up, dtype=np.float32)
        self.lm_head = np.asarray(lm_head, dtype=np.float32)

    @classmethod
    def from_checkpoint(cls, root: str | Path) -> "FinalHeadReference":
        root = Path(root)
        with (root / "config.json").open() as f:
            text = json.load(f)["text_config"]
        config = HeadConfig(
            hidden_size=text["hidden_size"],
            hc_count=text["hc_count"],
            hc_lowrank=text["hc_lowrank"],
            vocab_size=text["vocab_size"],
            rms_norm_eps=text["rms_norm_eps"],
        )
        source = CheckpointTensors(root)
        prefix = "model.language_model.hyper_connection_mixer."
        return cls(
            config,
            source.float32(prefix + "hc_norm.weight"),
            source.float32(prefix + "input_mix_weight_down.weight"),
            source.float32(prefix + "input_mix_weight_up.weight"),
            source.float32("lm_head.weight"),
        )

    def combine_and_mix(
        self,
        streams: np.ndarray,
        pending_block: np.ndarray | None,
        pending_injection: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One token row set: streams [T, HC*H] -> (multi [T, HC*H], sample [T, H])."""
        c = self.config
        streams = np.asarray(streams, dtype=np.float32)
        if streams.ndim != 2 or streams.shape[1] != c.hyper_hidden_size:
            raise ValueError("streams must have shape [T, HC*H]")
        tokens = streams.shape[0]
        multi = streams.reshape(tokens, c.hc_count, c.hidden_size).copy()
        if (pending_block is None) != (pending_injection is None):
            raise ValueError("pending block and injection must be provided together")
        if pending_block is not None:
            block = np.asarray(pending_block, dtype=np.float32)
            injection = np.asarray(pending_injection, dtype=np.float32)
            if block.shape != (tokens, c.hidden_size) or injection.shape != (tokens, c.hc_count):
                raise ValueError("pending block [T,H] and injection [T,HC] shapes required")
            weights = 2.0 * _sigmoid(injection / c.hc_count)  # [T, HC]
            multi += weights[:, :, None] * block[:, None, :]
        multi = bf16_round(multi)
        # vLLM stores every final-mixer intermediate in BF16 (docs/rank1.md):
        # normed xn, down output, hc_silu output and the up gate are each
        # rounded where the corresponding op writes its BF16 output tensor.
        normed = bf16_round(_rms_norm(
            multi, self.norm.reshape(c.hc_count, c.hidden_size), c.rms_norm_eps, True
        ))
        flat = normed.reshape(tokens, -1)
        lowrank = bf16_round(_linear(flat, self.down))
        lowrank = bf16_round(_silu(lowrank / c.hc_count))
        gate = bf16_round(_linear(lowrank, self.up)).reshape(tokens, c.hc_count, c.hidden_size)
        sample = np.mean(_sigmoid(gate) * normed, axis=1, dtype=np.float32)
        return multi.reshape(tokens, -1), np.asarray(sample, dtype=np.float32)

    def forward(
        self,
        streams: np.ndarray,
        pending_block: np.ndarray | None = None,
        pending_injection: np.ndarray | None = None,
    ) -> HeadOutput:
        multi, sample = self.combine_and_mix(streams, pending_block, pending_injection)
        sample = bf16_round(sample)
        logits = bf16_round(_linear(sample, self.lm_head))
        # np.argmax returns the first maximal index, matching vLLM greedy sampling ties.
        argmax = np.argmax(logits, axis=1).astype(np.int64)
        top2 = np.partition(logits, -2, axis=1)[:, -2:]
        near_tie = (top2[:, 1] - top2[:, 0]) <= bf16_ulp(top2[:, 1])
        return HeadOutput(multi, sample, logits, argmax, near_tie)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="npz with streams[, pending_block, pending_injection]")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    head = FinalHeadReference.from_checkpoint(args.checkpoint)
    with np.load(args.input) as data:
        result = head.forward(
            data["streams"],
            data["pending_block"] if "pending_block" in data else None,
            data["pending_injection"] if "pending_injection" in data else None,
        )
    np.savez_compressed(
        args.output,
        multi=result.multi,
        sample=result.sample,
        logits=result.logits,
        argmax=result.argmax,
        near_tie=result.near_tie,
    )
    print(json.dumps({"argmax": result.argmax.tolist(), "near_tie": result.near_tie.tolist(),
                      "output": args.output}))


if __name__ == "__main__":
    main()
