#!/usr/bin/env python3
"""Replay a vLLM range capture through the NumPy reference, layer by layer, and measure the
per-layer envelopes the native replay gate uses (`layer0-run --capture DIR --replay`).

The capture needs only boundary arrays per layer (light layers, SM80_CAPTURE_FULL_LAYERS), so
no layer state is read from it. Instead the request is replayed from position 0: the prefill's
tokens in chunks of at most 5 (each chunk fully accepted), then every decode step, committing the
accepted count the next step's first position implies. Every layer runs twice:

- isolated: fed vLLM's own captured input streams and pending block/injection for every token,
  with state built from those inputs;
- chained: the first layer fed vLLM's captured input for it (layer 0's embedding, or the
  PP payload at layer 24 for a rank-1 range), later layers the reference's own
  previous-layer outputs, as a native chained run. A range ending at layer 47 also runs
  the final head (reference_rank1) in both modes: final_sample/logits pools on layer 47
  plus a tie-aware argmax check against the captured sampled rows.

Each output is compared with vLLM's captured output (errors pooled across steps): streams,
pending block (router-exception tokens excluded), pending injection, router weights (shared
experts, exception tokens excluded) and router sets (tie/near-tie/rounding-swap rule); QSA layers captured in
full add the gated attention, the K/V rows written and exact selections. PASS requires isolated
router/selection health and finite values at every measured position in either mode. The first
real chained router or QSA-selection mismatch is recorded as (chunk, layer, token); chained
measurements stop above that layer and in every later chunk, although execution continues to
propagate state. The chained last layer's output is combined and compared with vLLM's
`rank_output` only before that cut and when it is also the capture's last layer.
`--envelope-output` writes the pooled p99/max per (layer, mode, output), the chunk count, the
chained cut and the reference's per-position exact QSA cutoff-tie sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from compare_layer0 import _align_router_weights, _text_positions, bf16_ulp, router_set_cutoff
from reference_layer0 import (
    DecoderLayer, RangeRequestState, RequestState, _run_layer, commit_range_state, qsa_tied_blocks,
)

MAX_TOKENS = 5
MAX_SELECTION_TIE_SWAPS = 16
ENVELOPE_FORMAT = "sm80-replay-envelope/v1"
# Outputs vLLM stores in BF16 (one BF16 ulp allowance in the fixed-tolerance report).
BF16_OUTPUTS = {"streams", "pending_block", "pending_injection", "qsa_attention", "kv_key", "kv_value", "rank_output", "final_sample", "logits"}
TOLERANCES = {"router_weights": (0.02, 0.02)}
DEFAULT_TOLERANCE = (0.02, 0.02)


def parse_layers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    layers = list(range(int(first), int(last or first) + 1))
    if not layers:
        raise ValueError("--layers must be a nonempty layer or inclusive range")
    return layers


def step_order(path: Path):
    kind, _, index = path.stem.rpartition("_")
    return ({"prefill": 0, "decode": 1}[kind], int(index))


def text_positions(arrays: dict) -> np.ndarray:
    """`_text_positions` over the first captured layer's positions array."""
    if "input_positions" not in arrays:
        key = next((name for name in arrays if name.endswith("_input_positions")), None)
        if key is not None:
            arrays = {**arrays, "input_positions": arrays[key]}
    return _text_positions(arrays)


def load_steps(directory: Path) -> list[tuple[str, dict]]:
    steps = []
    for path in sorted(directory.glob("*.npz"), key=step_order):
        with np.load(path, allow_pickle=False) as capture:
            steps.append((path.stem, {name: capture[name] for name in capture.files}))
    if not steps or not steps[0][0].startswith("prefill"):
        raise ValueError("the replay needs the request's prefill step first")
    return steps


def layer_array(arrays: dict, layer: int, name: str):
    return arrays.get(f"layer{layer:02d}_{name}" if layer else name)


def capture_last_layer(arrays: dict) -> int:
    layers = [int(name[5:7]) for name in arrays if name.startswith("layer") and name[7:] == "_input_streams"]
    return max([0, *layers])


def token_ids(arrays: dict) -> np.ndarray:
    ids = arrays.get("input_ids")
    if ids is None:
        ids = arrays.get("layer01_ple_input_ids")  # captures from before input_ids (Unit R)
    if ids is None:
        # Only PLE/embedding (rank 0) consume ids; a rank-1 capture may omit them.
        if not any(name.endswith("input_positions") for name in arrays):
            raise ValueError("capture has neither input_ids nor layer01_ple_input_ids")
        return np.zeros(len(text_positions(arrays)), np.int64)
    return ids.astype(np.int64)


def schedule(steps: list[tuple[str, dict]]) -> list[dict]:
    """Chunks `{step, tokens, positions, accepted}` in replay order; checks contiguity."""
    chunks = []
    committed = -1
    for index, (name, arrays) in enumerate(steps):
        # query_start_loc may be padded to the batch size (repeated final offsets).
        if np.count_nonzero(np.diff(arrays["query_start_loc"])) != 1 or arrays["query_start_loc"][0] != 0:
            raise ValueError(f"{name}: the replay supports single-request captures")
        positions = text_positions(arrays).astype(np.int64)
        if np.any(np.diff(positions) != 1):
            raise ValueError(f"{name}: positions are not consecutive")
        if name.startswith("prefill"):
            for start in range(0, len(positions), MAX_TOKENS):
                tokens = np.arange(start, min(start + MAX_TOKENS, len(positions)))
                chunks.append(
                    {"step": index, "tokens": tokens, "positions": positions[tokens], "accepted": len(tokens) - 1}
                )
        else:
            if len(positions) > MAX_TOKENS:
                raise ValueError(f"{name}: a decode step has more than {MAX_TOKENS} tokens")
            accepted = len(positions) - 1
            if index + 1 < len(steps):
                following = int(text_positions(steps[index + 1][1])[0])
                accepted = following - int(positions[0]) - 1
                if not 0 <= accepted < len(positions):
                    raise ValueError(f"{name}: next step starts at {following}, outside this step")
            tokens = np.arange(len(positions))
            chunks.append({"step": index, "tokens": tokens, "positions": positions, "accepted": accepted})
    for chunk in chunks:
        if int(chunk["positions"][0]) != committed + 1:
            raise ValueError(
                f"step {steps[chunk['step']][0]} starts at {int(chunk['positions'][0])}, "
                f"but the replay committed through {committed}"
            )
        committed = int(chunk["positions"][chunk["accepted"]])
    return chunks


def zero_state(decoder: DecoderLayer) -> RequestState:
    if decoder.is_qsa:
        from reference_qsa import QSACache

        return RequestState(None, None, -1, qsa_cache=QSACache(decoder.layer.qsa.config))
    c = decoder.layer.config
    return RequestState(
        conv_history=np.zeros((c.conv_dim, c.conv_kernel_size - 1), np.float32),
        recurrent=np.zeros((c.num_value_heads, c.value_head_dim, c.key_head_dim), np.float32),
        position=-1,
    )


def fresh_state(decoders: list[DecoderLayer], eos: int) -> RangeRequestState:
    ple = next((decoder.ple for decoder in decoders if decoder.ple is not None), None)
    return RangeRequestState(
        [zero_state(decoder) for decoder in decoders],
        np.full(2, eos, np.int64),
        None if ple is None else np.zeros((ple.config.width, ple.config.state_len), np.float32),
    )


class Pool:
    """Pooled absolute errors of one (layer, mode, output) over the whole replay."""

    def __init__(self, name: str):
        self.name = name
        self.errors: list[np.ndarray] = []
        self.nonfinite = 0
        self.excluded_tokens = 0
        self.over_tolerance = 0

    def add(self, actual, expected, select=None, excluded=None):
        actual = np.asarray(actual, np.float64)
        expected = np.asarray(expected, np.float64).reshape(actual.shape)
        keep = np.ones(actual.shape, bool) if select is None else np.asarray(select, bool)
        if excluded is not None:
            excluded = np.asarray(excluded, bool)
            self.excluded_tokens += int(np.count_nonzero(excluded))
            dropped = keep & excluded.reshape((-1,) + (1,) * (actual.ndim - 1))
            self.nonfinite += int(np.count_nonzero(~np.isfinite(actual[dropped])))
            keep = keep & ~dropped
        actual, expected = actual[keep], expected[keep]
        finite = np.isfinite(actual) & np.isfinite(expected)
        self.nonfinite += int(np.count_nonzero(~finite))
        difference = np.abs(actual - expected)[finite]
        atol, rtol = TOLERANCES.get(self.name, DEFAULT_TOLERANCE)
        limit = atol + rtol * np.abs(expected[finite])
        if self.name in BF16_OUTPUTS:
            limit = np.maximum(limit, bf16_ulp(expected[finite]))
        self.over_tolerance += int(np.count_nonzero(difference > limit))
        self.errors.append(difference)

    def summary(self) -> dict:
        values = np.concatenate(self.errors) if self.errors else np.zeros(0)
        p50, p99 = np.percentile(values, [50, 99]) if values.size else (np.nan, np.nan)
        return {
            "n": int(values.size),
            "p50": float(p50),
            "p99": float(p99),
            "max": float(values.max(initial=0.0)),
            "nonfinite": self.nonfinite,
            "excluded_tokens": self.excluded_tokens,
            "fixed_tolerance_failures": self.over_tolerance,
        }


class LayerReport:
    def __init__(self):
        self.pools: dict[str, Pool] = {}
        self.router = {
            "tokens": 0, "matched": 0, "natural_matched": 0, "teacher_forced": 0,
            "tie": 0, "near_tie": 0, "rounding_swap": 0, "mismatched": 0,
        }
        self.selection = {"tokens": 0, "matched": 0, "tie": 0}
        self.head = {"rows": 0, "matched": 0, "tie": 0, "mismatched": 0}
        self.head_mismatch_rows: list[dict] = []
        # Cumulative pool summaries after each chunk (chained prefix envelopes).
        self.prefix_snapshots: list[dict] = []
        self.reference_ties: list[dict] = []
        self.mismatches: list[dict] = []

    def pool(self, name: str) -> Pool:
        return self.pools.setdefault(name, Pool(name))

    def snapshot_prefix(self) -> None:
        self.prefix_snapshots.append(
            {name: pool.summary() for name, pool in self.pools.items() if pool.summary()["n"]}
        )

    def summary(self) -> dict:
        return {
            "outputs": {name: pool.summary() for name, pool in sorted(self.pools.items())},
            "router": self.router,
            "qsa_selection": self.selection,
            "head_argmax": self.head,
            "router_mismatches": self.mismatches[:20],
        }


def selection_tie(
    actual: np.ndarray, expected: np.ndarray, complete_blocks: int, tied_blocks: np.ndarray, ratio: int = 4,
) -> bool:
    """runtime/src/executor/compare.rs `selection_tie`, gated by reference tie evidence."""
    tied_blocks = set(np.asarray(tied_blocks, np.int64).tolist())
    if len(tied_blocks) < 2 or ratio <= 0:
        return False

    def split(row):
        row = np.asarray(row, np.int64)
        if row.ndim != 1 or row.size < 1:
            return None
        count = int(row[-1])
        body = row[:-1]
        if count < 0 or count > body.size:
            return None
        if np.any(body[count:] != -1):
            return None
        tokens = body[:count]
        if np.any(tokens < 0):
            return None
        block_offsets: dict[int, set[int]] = {}
        tail: list[int] = []
        for token in tokens.tolist():
            block = token // ratio
            if block < complete_blocks:
                offsets = block_offsets.setdefault(block, set())
                off = token % ratio
                if off in offsets:
                    return None
                offsets.add(off)
            else:
                tail.append(token)
        if any(len(offsets) != ratio for offsets in block_offsets.values()):
            return None
        return set(block_offsets), sorted(tail), count

    ours_split, theirs_split = split(actual), split(expected)
    if ours_split is None or theirs_split is None:
        return False
    (ours, our_tail, our_count), (theirs, their_tail, their_count) = ours_split, theirs_split
    gained, lost = ours - theirs, theirs - ours
    return (
        our_count == their_count
        and bool(gained)
        and len(gained) == len(lost)
        and len(gained) <= MAX_SELECTION_TIE_SWAPS
        and our_tail == their_tail
        and gained | lost <= tied_blocks
    )


def compare_layer(
    report: LayerReport, output, arrays: dict, layer: int, tokens: np.ndarray, where: str,
) -> tuple[list[int], list[int]]:
    """Return real router and QSA-selection mismatch rows within this chunk."""
    capture = lambda name: layer_array(arrays, layer, name)  # noqa: E731
    reference_ids = output.router_indices
    capture_ids = capture("router_indices")[tokens]
    logits = capture("router_logits")[tokens]
    excluded = np.zeros(len(tokens), bool)
    real_mismatches = []
    natural_ids = np.argsort(-output.router_logits, axis=1, kind="stable")[:, : reference_ids.shape[1]].astype(np.int32)
    for row, (ours, theirs) in enumerate(zip(reference_ids, capture_ids, strict=True)):
        report.router["tokens"] += 1
        natural_match = set(natural_ids[row].tolist()) == set(theirs.tolist())
        report.router["natural_matched"] += int(natural_match)
        if set(ours.tolist()) == set(theirs.tolist()):
            report.router["matched"] += 1
            report.router["teacher_forced"] += int(not natural_match)
            continue
        cutoff = router_set_cutoff(
            natural_ids[row], theirs, logits[row], reference_ids.shape[1], output.router_logits[row]
        )
        if cutoff is None:
            report.router["mismatched"] += 1
            report.mismatches.append({"at": where, "token": int(tokens[row])})
            real_mismatches.append(row)
        else:
            report.router[cutoff] += 1
            excluded[row] = True
    report.pool("streams").add(output.streams, capture("output_streams")[tokens])
    report.pool("pending_block").add(output.pending_block, capture("output_pending_block")[tokens], excluded=excluded)
    report.pool("pending_injection").add(output.pending_injection, capture("output_pending_injection")[tokens])
    aligned = _align_router_weights(reference_ids, capture_ids, capture("router_weights")[tokens])
    shared = np.array([np.isin(ours, theirs) for ours, theirs in zip(reference_ids, capture_ids, strict=True)])
    report.pool("router_weights").add(output.router_weights, aligned, select=shared, excluded=excluded)
    selected = capture("qsa_selected")
    if getattr(output, "selected", None) is None or selected is None:
        return real_mismatches, []
    count = len(tokens)
    selection_mismatches = []
    report.selection["tokens"] += count
    for row, token in enumerate(tokens):
        scores = output.qsa_scores[row]
        tied = qsa_tied_blocks(output.selected[row], scores)
        report.reference_ties.append({"position": int(output.positions[row]), "blocks": tied.tolist()})
        if np.array_equal(output.selected[row], selected[token]):
            report.selection["matched"] += 1
        elif selection_tie(output.selected[row], selected[token], len(scores), tied):
            report.selection["tie"] += 1
        else:
            selection_mismatches.append(row)
    report.pool("qsa_attention").add(output.attn_gated, capture("qsa_attn_output")[tokens].reshape(count, -1))
    mapping = capture("qsa_main_slot_mapping")
    for row, token in enumerate(tokens):
        if mapping[token] < 0:
            continue
        written = int(np.count_nonzero(mapping[:token] >= 0))
        position = int(output.positions[row])
        report.pool("kv_key").add(output.qsa_cache.key[position], capture("qsa_kv_written_key")[written])
        report.pool("kv_value").add(output.qsa_cache.value[position], capture("qsa_kv_written_value")[written])
    return real_mismatches, selection_mismatches



def sampled_rows(arrays: dict, tokens: np.ndarray) -> dict[int, int]:
    """Map step token index -> captured sampled-logits row, where determinable.

    vLLM gathers one sampled row per request plus speculative rows; in a
    single-request capture that is either every step token (decode) or only
    the last one (prefill). Other shapes are not guessed at."""
    topk = arrays.get("logits_topk_ids")
    if topk is None:
        return {}
    step_tokens = len(text_positions(arrays))
    if len(topk) == step_tokens:
        return {int(token): int(token) for token in tokens}
    if len(topk) == 1 and step_tokens - 1 in tokens:
        return {step_tokens - 1: 0}
    return {}



def topk_boundary_exempt(logits: np.ndarray, wanted_ids: np.ndarray, wanted_values: np.ndarray) -> bool:
    """Whether a top-k set difference is only boundary ambiguity at rank k: every id in
    the symmetric difference sits within one BF16 step of its own side's k-th value
    (reference logits for reference-only ids, captured `logits_topk_values` for
    captured-only ids). Mirrors runtime/src/executor/replay.rs `topk_boundary_exempt`."""
    k = len(wanted_ids)
    if k == 0 or len(wanted_values) != k or len(logits) < k:
        return False
    order = np.lexsort((np.arange(len(logits)), -logits))
    ours = set(order[:k].tolist())
    wanted = set(int(i) for i in wanted_ids)
    ours_cutoff = float(np.partition(logits, -k)[-k])
    captured_cutoff = float(wanted_values[k - 1])
    values = {int(i): float(v) for i, v in zip(wanted_ids, wanted_values, strict=True)}

    def at_boundary(value):
        # Anchored on both cutoffs, so a bogus wanted set cannot self-validate.
        return abs(value - ours_cutoff) <= bf16_ulp(ours_cutoff) and abs(
            value - captured_cutoff
        ) <= bf16_ulp(captured_cutoff)

    return all(at_boundary(float(logits[i])) for i in ours - wanted) and all(
        at_boundary(values[i]) for i in wanted - ours
    )



def argmax_tie_excused(native_argmax: int, captured_ids, captured_values) -> bool:
    """An argmax disagreement is a tie only when the native pick is one of the captured
    top-k ids within one BF16 step of the captured top value. Without captured values
    there is no tie evidence (a native-side gap must not excuse itself).
    Mirrors runtime/src/executor/replay.rs."""
    if captured_ids is None or captured_values is None or len(captured_values) == 0:
        return False
    top = float(captured_values[0])
    return any(
        int(i) == int(native_argmax) and abs(float(v) - top) <= bf16_ulp(top)
        for i, v in zip(captured_ids, captured_values, strict=True)
    )


def compare_head(report: LayerReport, head, output, arrays: dict, tokens: np.ndarray, chunk: int | None = None) -> None:
    """Final mixer + lm_head against the capture (docs/rank1.md), tie-aware argmax."""
    result = head.forward(
        output.streams.reshape(len(tokens), -1), output.pending_block, output.pending_injection
    )
    if "final_sample" in arrays:
        report.pool("final_sample").add(result.sample, arrays["final_sample"][tokens])
    rows = sampled_rows(arrays, tokens)
    if "logits_last" in arrays and rows:
        # `result` rows are chunk-local; `rows` keys are step token indices.
        last_local = int(np.flatnonzero(tokens == max(rows))[0])
        report.pool("logits").add(result.logits[last_local], arrays["logits_last"])
    topk_ids = arrays.get("logits_topk_ids")
    topk_values = arrays.get("logits_topk_values")
    captured_argmax = arrays.get("logits_argmax")
    for token, row in rows.items():
        local = int(np.flatnonzero(tokens == token)[0])
        report.head["rows"] += 1
        near_tie = argmax_tie_excused(
            int(result.argmax[local]),
            None if topk_ids is None else topk_ids[row],
            None if topk_values is None else topk_values[row],
        )
        # Top-k set differences at the rank-k BF16 boundary are tie-order noise, not
        # errors; without captured values the set check is not decidable and skipped.
        topk_mismatch = boundary_exempt = False
        if topk_ids is not None and topk_values is not None:
            wanted, values = topk_ids[row], topk_values[row]
            order = np.lexsort((np.arange(len(result.logits[local])), -result.logits[local]))
            differ = set(order[: len(wanted)].tolist()) != set(int(i) for i in wanted)
            boundary_exempt = differ and topk_boundary_exempt(result.logits[local], wanted, values)
            topk_mismatch = differ and not boundary_exempt
        argmax_mismatch = (
            captured_argmax is not None and int(result.argmax[local]) != int(captured_argmax[row])
        )
        if (argmax_mismatch and not near_tie) or topk_mismatch:
            report.head["mismatched"] += 1
            report.head_mismatch_rows.append({
                "chunk": chunk, "row": int(row),
                "kind": "argmax" if argmax_mismatch and not near_tie else "topk",
            })
        elif argmax_mismatch or boundary_exempt:
            report.head["tie"] += 1
        elif captured_argmax is not None:
            report.head["matched"] += 1


def chained_position_measured(cut: dict | None, chunk: int, layer: int) -> bool:
    if cut is None:
        return True
    return chunk < cut["chunk"] or (chunk == cut["chunk"] and layer <= cut["layer"])


def replay(directory: Path, decoders: list[DecoderLayer], eos: int, modes=("chained", "isolated"), log=None, head=None):
    steps = load_steps(directory)
    chunks = schedule(steps)
    reports = {mode: {decoder.index: LayerReport() for decoder in decoders} for mode in modes}
    rank_output = Pool("rank_output")
    rank_output_snapshots: list[dict] = []
    chained_reference_cut = None
    chained = fresh_state(decoders, eos)
    isolated = [fresh_state([decoder], eos) for decoder in decoders]
    for number, chunk in enumerate(chunks):
        name, arrays = steps[chunk["step"]]
        tokens = chunk["tokens"]
        ids = token_ids(arrays)[tokens]
        where = f"{name}[{int(tokens[0])}:{int(tokens[-1]) + 1}]"
        started = time.perf_counter()
        if "chained" in modes:
            streams = layer_array(arrays, decoders[0].index, "input_streams")[tokens]
            pending = None
            outputs = []
            for position, decoder in enumerate(decoders):
                output = _run_layer(
                    decoder, streams, pending, chained.layers[position], ids,
                    chained.ngram_context, chained.ple_history,
                    teacher_force=layer_array(arrays, decoder.index, "router_indices")[tokens],
                    teacher_logits=layer_array(arrays, decoder.index, "router_logits")[tokens],
                )
                if chained_position_measured(chained_reference_cut, number, decoder.index):
                    router_mismatches, selection_mismatches = compare_layer(
                        reports["chained"][decoder.index], output, arrays, decoder.index, tokens, where,
                    )
                    mismatches = router_mismatches + selection_mismatches
                    if chained_reference_cut is None and mismatches:
                        chained_reference_cut = {
                            "chunk": number, "layer": decoder.index, "token": min(mismatches),
                        }
                outputs.append(output)
                streams, pending = output.streams, (output.pending_block, output.pending_injection)
            captured = arrays.get("rank_output")
            if (
                chained_reference_cut is None
                and captured is not None
                and decoders[-1].index == capture_last_layer(arrays)
            ):
                last = decoders[-1].layer
                combined = np.stack([
                    last._combine(token, block, injection)
                    for token, block, injection in zip(streams, *pending, strict=True)
                ])
                rank_output.add(combined, captured[tokens])
            if head is not None and chained_position_measured(chained_reference_cut, number, decoders[-1].index):
                compare_head(reports["chained"][decoders[-1].index], head, outputs[-1], arrays, tokens, chunk=number)
            chained = commit_range_state(decoders, outputs, ids, chained, chunk["accepted"])
        if "isolated" in modes:
            for position, decoder in enumerate(decoders):
                streams = layer_array(arrays, decoder.index, "input_streams")[tokens]
                block = layer_array(arrays, decoder.index, "input_pending_block")
                pending = None
                if block is not None and block.size:
                    pending = (block[tokens], layer_array(arrays, decoder.index, "input_pending_injection")[tokens])
                state = isolated[position]
                output = _run_layer(
                    decoder, streams, pending, state.layers[0], ids, state.ngram_context, state.ple_history,
                    teacher_force=layer_array(arrays, decoder.index, "router_indices")[tokens],
                    teacher_logits=layer_array(arrays, decoder.index, "router_logits")[tokens],
                )
                compare_layer(reports["isolated"][decoder.index], output, arrays, decoder.index, tokens, where)
                if head is not None and decoder.index == decoders[-1].index:
                    compare_head(reports["isolated"][decoder.index], head, output, arrays, tokens, chunk=number)
                isolated[position] = commit_range_state([decoder], [output], ids, state, chunk["accepted"])
        for report in reports.get("chained", {}).values():
            report.snapshot_prefix()
        rank_output_snapshots.append(rank_output.summary())
        if log:
            print(f"chunk {number + 1}/{len(chunks)} {where} {time.perf_counter() - started:.1f}s", file=log, flush=True)
    return chunks, reports, rank_output, chained_reference_cut, rank_output_snapshots


def replay_health(reports: dict, rank_output: Pool) -> bool:
    layers = reports.get("isolated")
    if not layers:
        return False
    # A wrong reference head must not yield a PASS envelope with loose head limits.
    real = sum(
        report.router["mismatched"] + report.head["mismatched"] for report in layers.values()
    )
    nonfinite = rank_output.nonfinite + sum(
        pool.nonfinite
        for mode in reports.values()
        for report in mode.values()
        for pool in report.pools.values()
    )
    selections = [report.selection for report in layers.values()]
    return real == 0 and nonfinite == 0 and all(
        selection["matched"] + selection["tie"] == selection["tokens"] for selection in selections
    )


def envelope_document(
    directory, decoders, reports, rank_output, status="PASS", chained_reference_cut=None,
    chunk_count=None, rank_output_snapshots=(),
) -> dict:
    envelope = {}
    selection_ties = {}
    for mode, layers in reports.items():
        for layer, report in layers.items():
            target = envelope.setdefault(str(layer), {}).setdefault(mode, {})
            for name, pool in report.pools.items():
                summary = pool.summary()
                target[name] = {"p99": summary["p99"], "max": summary["max"], "n": summary["n"]}
            if report.reference_ties:
                selection_ties.setdefault(str(layer), {})[mode] = report.reference_ties
    chained_head_mismatches = [
        row
        for report in reports.get("chained", {}).values()
        for row in report.head_mismatch_rows
        if row["chunk"] is not None
    ]
    # Per-chunk-prefix chained envelopes: the native chained gate is sticky-skipped
    # after its first tie/mismatch, so it must be gated against the reference envelope
    # of the same chunk prefix it was measured on, not the full-run pool.
    chained_prefix: dict[str, dict] = {}
    for layer, report in reports.get("chained", {}).items():
        for chunk, snapshot in enumerate(report.prefix_snapshots):
            if snapshot:
                chained_prefix.setdefault(str(chunk), {})[str(layer)] = {
                    name: {"p99": v["p99"], "max": v["max"], "n": v["n"]}
                    for name, v in snapshot.items()
                }
    document = {
        "chained_prefix": chained_prefix,
        "chained_prefix_rank_output": {
            str(chunk): {"p99": v["p99"], "max": v["max"], "n": v["n"]}
            for chunk, v in enumerate(rank_output_snapshots)
            if v["n"]
        },
        "chained_head_mismatches": chained_head_mismatches,
        "format": ENVELOPE_FORMAT,
        "status": status,
        "capture_dir": str(directory),
        "layers": [decoder.index for decoder in decoders],
        "chunk_count": chunk_count,
        "chained_reference_cut": chained_reference_cut,
        "envelope": envelope,
        "qsa_selection_ties": selection_ties,
    }
    summary = rank_output.summary()
    if summary["n"]:
        document["rank_output"] = {"p99": summary["p99"], "max": summary["max"], "n": summary["n"]}
    return document


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layers", default="0-23", help="layer range, e.g. 0-23 or 24-47")
    parser.add_argument("--modes", default="chained,isolated")
    parser.add_argument("--output", type=Path, help="full JSON report")
    parser.add_argument("--envelope-output", type=Path, help="per-layer envelope JSON for layer0-run --replay")
    args = parser.parse_args(argv)
    try:
        layers = parse_layers(args.layers)
        modes = tuple(mode for mode in args.modes.split(",") if mode)
        if not modes or set(modes) - {"chained", "isolated"}:
            raise ValueError("--modes takes chained and/or isolated")
        with (args.checkpoint / "config.json").open() as f:
            eos = int(json.load(f)["text_config"]["eos_token_id"])
        decoders = [DecoderLayer.from_checkpoint(args.checkpoint, index) for index in layers]
        head = None
        if layers[-1] == 47:
            from reference_rank1 import FinalHeadReference

            head = FinalHeadReference.from_checkpoint(args.checkpoint)
        chunks, reports, rank_output, chained_reference_cut, rank_snapshots = replay(
            args.capture_dir, decoders, eos, modes, log=sys.stderr, head=head,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"replay comparison failed: {error}", file=sys.stderr)
        return 2
    passed = replay_health(reports, rank_output)
    report = {
        "status": "PASS" if passed else "FAIL",
        "capture_dir": str(args.capture_dir),
        "chunks": [
            {"positions": [int(chunk["positions"][0]), int(chunk["positions"][-1])], "accepted": chunk["accepted"]}
            for chunk in chunks
        ],
        "chained_reference_cut": chained_reference_cut,
        "layers": {mode: {str(layer): r.summary() for layer, r in layers_.items()} for mode, layers_ in reports.items()},
        "rank_output": rank_output.summary(),
        "chained_head_mismatches": [
            row for r in reports.get("chained", {}).values() for row in r.head_mismatch_rows
        ],
    }
    for mode, layers_ in reports.items():
        for layer, layer_report in layers_.items():
            outputs = layer_report.summary()["outputs"]
            line = " ".join(f"{name}={values['max']:.3g}" for name, values in outputs.items())
            router = layer_report.router
            print(f"{mode} layer {layer:2d}: max {line} router mismatched={router['mismatched']} "
                  f"tie={router['tie']} near_tie={router['near_tie']} "
                  f"rounding_swap={router['rounding_swap']}", file=sys.stderr)
    teacher_forced = {
        mode: sum(layer_report.router["teacher_forced"] for layer_report in layers_.values())
        for mode, layers_ in reports.items()
    }
    print(
        f"teacher_forced tokens={sum(teacher_forced.values())} "
        f"chained={teacher_forced.get('chained', 0)} isolated={teacher_forced.get('isolated', 0)}",
        file=sys.stderr,
    )
    print(f"chained reference cut={json.dumps(chained_reference_cut, sort_keys=True)}", file=sys.stderr)
    print(json.dumps({
        "status": report["status"],
        "chained_reference_cut": chained_reference_cut,
        "teacher_forced": teacher_forced,
        "rank_output": report["rank_output"],
    }, sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.envelope_output:
        args.envelope_output.parent.mkdir(parents=True, exist_ok=True)
        document = envelope_document(
            args.capture_dir, decoders, reports, rank_output, report["status"], chained_reference_cut,
            chunk_count=len(chunks), rank_output_snapshots=rank_snapshots,
        )
        args.envelope_output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
