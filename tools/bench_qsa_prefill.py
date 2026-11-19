#!/usr/bin/env python3
"""Replay native 80-row prefill captures or a separately labeled decode proxy.

Default: validate sources and write the planned work using only the CPU.
--execute: on an idle SM80, time the stock and parallel selectors on the same rows.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import bench_qsa_parallel as bench
import qsa_replay_inputs as replay


ROWS = 80
REPEATS = 20
TRIALS = 7
SAMPLES = (1, 2, 3)
ACTUAL_DEPTHS = (8192, 96000, 184000)
RANK_NAMES = {0: "target0", 26: "target1", 48: "drafter"}
HISTORY = bench.ROOT / "baselines/2026-11-18-cmp170-parallel-select.json"


def source_name(depth, rank, sample, layer):
    return f"depth-{depth}-rank{rank}-sample{sample}/layer-{layer}"


def source_matrix():
    return [source_name(depth, rank, sample, layer)
            for depth in replay.DEPTHS for rank, layers in replay.RANK_LAYERS.items()
            for sample in SAMPLES for layer in layers]


def replay_matrix(depths):
    return [(depth, rank, layer)
            for depth in depths for rank, layers in replay.RANK_LAYERS.items()
            for layer in dict.fromkeys((layers[0], layers[-1]))]


def historical_positions(history):
    expected = set(source_matrix())
    positions = []
    for device in ("0", "1"):
        records = [entry for entry in history["device"][device]["trials"] if entry["kind"] == "capture"]
        by_name = {entry["case"]: entry["source_positions"] for entry in records}
        if len(records) != 117 or by_name.keys() != expected:
            raise ValueError(f"historical device {device}: expected exactly the 117 capture identities")
        positions.append(by_name)
    if positions[0] != positions[1] or history["error_count"] != 0:
        raise ValueError("historical device receipts disagree or report errors")
    return positions[0]


def verified_captures(root, history):
    positions_by_name = historical_positions(history)
    hashes = history["reference_index_hashes"]
    retained_names = {source_name(depth, rank, sample, layer)
                      for depth, rank, layer in replay_matrix(replay.DEPTHS) for sample in SAMPLES}
    records, retained = [], {}
    for name, positions, scores, native in replay.captured(root):
        if name not in positions_by_name or positions.tolist() != positions_by_name[name]:
            raise ValueError(f"{name}: positions differ from the historical capture")
        position_file = root / name / "positions.i32"
        if position_file.stat().st_size != positions.nbytes:
            raise ValueError(f"{position_file}: unexpected position byte count")
        index_sha = hashlib.sha256(native.astype("<i4", copy=False).tobytes()).hexdigest()
        if index_sha != hashes.get(name):
            raise ValueError(f"{name}: selection hash differs from the historical capture")
        np.testing.assert_array_equal(bench.expected_selection(replay, positions, scores), native,
                                      err_msg=f"{name}: source packed selection vs host oracle")
        with (root / name / "scores.f32").open("rb") as score_file:
            score_sha = hashlib.file_digest(score_file, "sha256").hexdigest()
        records.append({"case": name, "positions": positions.tolist(),
                        "scores_sha256": score_sha, "index_sha256": index_sha})
        if name in retained_names:
            retained[name] = (positions, scores, native)
    if [record["case"] for record in records] != source_matrix() or retained.keys() != retained_names:
        raise ValueError("verified sources differ from the planned capture matrix")
    return records, retained


def proxy_cases(retained):
    for depth, rank, layer in replay_matrix(replay.DEPTHS):
        names = [source_name(depth, rank, sample, layer) for sample in SAMPLES]
        sources = [retained[name] for name in names]
        cycle = [(sample, row) for sample, (positions, _, _) in enumerate(sources)
                 for row in range(len(positions))]
        row_sources = [cycle[i % len(cycle)] for i in range(ROWS)]
        positions = np.empty(ROWS, dtype=np.int32)
        scores = np.zeros((ROWS, max(values.shape[1] for _, values, _ in sources)), dtype=np.float32)
        native = np.empty((ROWS, bench.parallel.PACKED), dtype=np.int32)
        for dest, (sample, row) in enumerate(row_sources):
            source_positions, source_scores, source_native = sources[sample]
            positions[dest] = source_positions[row]
            scores[dest, :source_scores.shape[1]] = source_scores[row]
            native[dest] = source_native[row]
        name = f"decode-proxy-depth-{depth}-{RANK_NAMES[rank]}-layer-{layer}-m{ROWS}"
        yield (name, positions, scores, native), {
            "depth": depth, "rank": RANK_NAMES[rank], "rank_first_layer": rank, "layer": layer,
            "source_cases": names, "source_rows": row_sources,
        }


def actual_cases(root):
    planned = {
        source_name(depth, rank, 1, layer): (depth, rank, layer)
        for depth, rank, layer in replay_matrix(ACTUAL_DEPTHS)
    }
    folders = {str(path.relative_to(root)) for path in root.glob("depth-*")}
    layers = {str(path.relative_to(root)) for path in root.glob("depth-*/layer-*")}
    if folders != {str(Path(name).parent) for name in planned} or layers != planned.keys():
        raise ValueError("native prefill capture identities differ from the 15-cell plan")

    for name, (depth, rank, layer) in planned.items():
        folder = root / name
        metadata = json.loads((folder / "meta.json").read_bytes())
        positions_file = folder / "positions.i32"
        if positions_file.stat().st_size != 4 * ROWS:
            raise ValueError(f"{name}: expected {ROWS} packed i32 positions")
        positions = np.fromfile(positions_file, dtype="<i4")
        first, last = int(positions[0]), int(positions[-1])
        stride = (last + 1) // bench.parallel.RATIO
        fields = {"depth": depth, "rank": rank, "layer": layer, "rows": ROWS, "score_stride": stride,
                  "first_position": first, "last_position": last}
        if any(type(metadata.get(key)) is not int or metadata[key] != value for key, value in fields.items()):
            raise ValueError(f"{name}: incorrect metadata, expected {fields}")
        if (not np.all(np.diff(positions.astype(np.int64)) == 1)
                or abs(first - depth) >= ROWS
                or not 0 <= first <= last < bench.parallel.MAX_SCORES * bench.parallel.RATIO):
            raise ValueError(f"{name}: expected contiguous positions close to depth {depth}")

        scores_file = folder / "scores.f32"
        indices_file = folder / "selection.i32"
        if (scores_file.stat().st_size != 4 * ROWS * stride
                or indices_file.stat().st_size != 4 * ROWS * bench.parallel.PACKED):
            raise ValueError(f"{name}: score or selection byte count differs from metadata")
        scores = np.fromfile(scores_file, dtype="<f4").reshape(ROWS, stride)
        native = np.fromfile(indices_file, dtype="<i4").reshape(ROWS, bench.parallel.PACKED)
        np.testing.assert_array_equal(bench.expected_selection(replay, positions, scores), native,
                                      err_msg=f"{name}: native prefill selection vs host oracle")
        label = f"native-prefill-depth-{depth}-{RANK_NAMES[rank]}-layer-{layer}-m{ROWS}"
        yield (label, positions, scores, native), {
            "depth": depth, "rank": RANK_NAMES[rank], "rank_first_layer": rank, "layer": layer,
            "source_case": name, "source_score_stride": stride,
            "scores_sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSONL file for the plan or timings")
    parser.add_argument("--mode", choices=("proxy", "actual"), required=True)
    parser.add_argument("--execute", action="store_true", help="run the validated plan on SM80")
    parser.add_argument("--device", type=int, help="visible CUDA ordinal, required with --execute")
    args = parser.parse_args()
    if (args.execute and (args.device is None or args.device < 0)
            or not args.execute and args.device is not None):
        parser.error("--execute and a nonnegative --device are required together")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    if args.mode == "proxy":
        history_bytes = HISTORY.read_bytes()
        sources, retained = verified_captures(args.captures, json.loads(history_bytes))
        inputs = proxy_cases(retained)
        input_kind = "decode_proxy_for_prefill"
        validation = {
            "historical_receipt_sha256": hashlib.sha256(history_bytes).hexdigest(),
            "source_cases": len(sources), "source_rows": sum(len(row["positions"]) for row in sources),
            "sources": sources,
        }
    else:
        inputs = list(actual_cases(args.captures))
        input_kind = "native_prefill"
        validation = {"source_cases": len(inputs), "source_rows": len(inputs) * ROWS}
    reference = bench.baseline_spec()
    if args.execute:
        import torch

        torch.cuda.set_device(args.device)
        if torch.cuda.get_device_capability() != (8, 0):
            parser.error("this benchmark requires SM80")
        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for event in events:
            event.record()
        events[-1].synchronize()

    cases = 0
    launches = {"baseline": 0, "parallel": 0}
    with args.out.open("x") as log:
        print(json.dumps(dict(validation, kind="source_validation", input_kind=input_kind)),
              file=log, flush=True)
        for case, provenance in inputs:
            name, positions, scores, native = case
            if args.execute:
                result = bench.check_case(case, reference, replay, torch, events, REPEATS, TRIALS)
            else:
                np.testing.assert_array_equal(bench.expected_selection(replay, positions, scores), native,
                                              err_msg=f"{name}: materialized packed selection vs host oracle")
                _, _, work = bench.selection_work(reference, positions)
                result = {"case": name, "positions": positions.tolist(), "repeats": REPEATS, "trials": TRIALS,
                          "index_sha256": hashlib.sha256(native.astype("<i4", copy=False).tobytes()).hexdigest(),
                          **work}
            for arm in launches:
                launches[arm] += REPEATS * TRIALS * result[f"{arm}_launches"]
            print(json.dumps(dict(result, **provenance, kind=input_kind,
                                  device=args.device)), file=log, flush=True)
            cases += 1
        if cases != 15:
            raise RuntimeError(f"expected 15 timed cases, got {cases}")
        print(json.dumps({"kind": "complete", "executed": args.execute, "cases": cases,
                          "matrix_rows": cases * ROWS, "packed_i32_per_row": bench.parallel.PACKED,
                          "measured_calls_per_arm_if_executed": cases * TRIALS * REPEATS,
                          "measured_launches_if_executed": launches}), file=log)
    print(f"{cases} x {ROWS} {input_kind} rows, 0 packed selection mismatches, "
          f"{'SM80 timings' if args.execute else 'CPU plan'} in {args.out}")


if __name__ == "__main__":
    main()
