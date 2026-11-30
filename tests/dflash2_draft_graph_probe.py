"""Measure the exported B=8 DFlash2 forward on the rows from five_model_parity.py."""

import argparse
import json
import statistics
import time

import torch


PREFIXES = (8, 16, 26, 27, 32, 42, 52, 62)


def report(**fields):
    print(json.dumps(fields), flush=True)


def make_cases(module, capture, width, device):
    features, ids = capture["features"], capture["ids"]
    assert features.ndim == 2 and features.shape[1] == 12800 and features.dtype == torch.bfloat16
    assert ids.ndim == 1 and len(ids) == len(features) and len(ids) > max(PREFIXES)
    steps = torch.arange(8, device=device)
    # Keep one original captured prefix case. Longer inputs cycle the same target
    # rows, but project RoPE at the actual logical position before packing.
    low = {128: 0, 384: 128, 896: 384}.get(width, max(0, width // 2 - 62))
    offsets = (low, (low + width - 62) // 2, width - 62)
    pos = torch.arange(width, device=device)
    keys, values = module.project(features[pos % len(features)], pos)
    cases = []
    for i, offset in enumerate(offsets):
        prefix = PREFIXES[i * 2:] + PREFIXES[:i * 2]
        lengths = [offset + n for n in prefix]
        starts = torch.tensor(lengths, device=device)
        valid = pos.unsqueeze(0) < starts.unsqueeze(1)
        packed = []
        for tensor in (keys, values):
            dest = tensor.new_zeros((5, 8, width, 8, 128))
            for lane, n in enumerate(lengths):
                dest[:, lane, :n].copy_(tensor[:, :n])
            packed.append(dest)
        padded = (ids[starts % len(ids)].long(), starts[:, None] + steps, *packed, valid)
        n = max(lengths)
        exact = (*padded[:2], *(x[:, :, :n].contiguous() for x in packed), valid[:, :n].contiguous())
        cases.append((exact, padded))
    return cases


def refill(dest, source):
    for out, value in zip(dest, source, strict=True):
        out.copy_(value)


def check_result(got, want, label):
    if got.shape != (8, 7) or got.dtype != torch.int64:
        raise RuntimeError(f"{label} returned {got.shape}, {got.dtype}")
    if not torch.equal(got, want):
        bad = (got != want).nonzero()
        p = tuple(bad[0].tolist())
        raise RuntimeError(f"{label}: {len(bad)}/56 differing IDs, first {p}: {got[p]} != {want[p]}")


def summary(times):
    return {"median": statistics.median(times), "min": min(times), "max": max(times)}


def run(module, capture, width, args, dev):
    cases = make_cases(module, capture, width, dev)
    expected = [module(*exact).cpu() for exact, _ in cases]
    for i, (_, padded) in enumerate(cases):
        check_result(module(*padded).cpu(), expected[i], f"padded vs exact case {i}")
    if all(torch.equal(expected[0], ids) for ids in expected[1:]):
        raise RuntimeError("rotating inputs did not change any eager proposal")
    report(stage="eager_parity", bucket=width, mismatches=0, ids=len(cases)*56,
           exact_lengths=[exact[-1].size(1) for exact, _ in cases],
           changed_ids_vs_first=[int((ids != expected[0]).sum()) for ids in expected[1:]])
    if dev.type == "cpu":
        return

    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    times = {name: ([], []) for name in ("exact_eager", "bucket_eager", "graph")}
    with torch.cuda.stream(stream):
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        baseline_reserved = torch.cuda.memory_reserved(dev)
        static = tuple(x.clone() for x in cases[0][1])
        dynamic = [tuple(torch.empty_like(x) for x in exact) for exact, _ in cases]
        for inputs, (exact, _) in zip(dynamic, cases, strict=True):
            refill(inputs, exact)
            module(*inputs)
        for _ in range(5):
            module(*static)
        stream.synchronize()
        before_reserved = torch.cuda.memory_reserved(dev)
        before_allocated = torch.cuda.memory_allocated(dev)

        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        graph.capture_begin(capture_error_mode="thread_local")
        graph_out = module(*static)
        graph.capture_end()
        capture_ms = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        graph.replay()
        first = graph_out.cpu()
        first_replay_ms = 1000 * (time.perf_counter() - start)
        check_result(first, expected[0], "first replay")
        report(stage="capture", bucket=width, capture_ms=capture_ms, first_replay_wall_ms=first_replay_ms,
               input_bytes=sum(t.numel()*t.element_size() for t in static),
               eager_warm_reserved_bytes=before_reserved, graph_reserved_bytes=torch.cuda.memory_reserved(dev),
               reserved_delta_after_warm_bytes=torch.cuda.memory_reserved(dev)-before_reserved,
               allocated_delta_after_warm_bytes=torch.cuda.memory_allocated(dev)-before_allocated,
               reserved_before_staging_and_warm_bytes=baseline_reserved)

        def forward(name, i):
            exact, padded = cases[i]
            inputs, source = (dynamic[i], exact) if name == "exact_eager" else (static, padded)
            refill(inputs, source)
            if name == "graph":
                graph.replay()
                return graph_out
            return module(*inputs)

        # Time in-place D2D staging, all 56 IDs and D2H on the same stream.
        # Record the stop event before the CPU waits for the result.
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        host_ids = torch.empty((8, 7), dtype=torch.long, pin_memory=True)
        start_event.record()
        end_event.record()
        end_event.synchronize()
        names = list(times)
        for rep in range(args.reps):
            i = rep % len(cases)
            for name in names[rep % 3:] + names[:rep % 3]:
                tick = time.perf_counter()
                start_event.record()
                host_ids.copy_(forward(name, i), non_blocking=True)
                end_event.record()
                end_event.synchronize()
                wall_ms = 1000 * (time.perf_counter() - tick)
                times[name][0].append(start_event.elapsed_time(end_event))
                times[name][1].append(wall_ms)
                check_result(host_ids, expected[i], f"{name} rep {rep}")
        for name, (event, wall) in times.items():
            report(stage="warm", path=name, bucket=width, runs=args.reps, checked_ids=args.reps*56,
                   event_ms=summary(event), wall_ms=summary(wall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--ops-library", help="Required for an archive containing the optional fused operator.")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--buckets", type=int, nargs="+", default=[128, 384, 896])
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    if args.reps < 3 or any(width < 64 or width > 2048 for width in args.buckets):
        parser.error("use at least three replicates and widths in [64,2048]")
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    if args.ops_library:
        torch.ops.load_library(args.ops_library)
    with torch.inference_mode():
        module = torch.jit.load(args.model, map_location=dev).eval()
        capture = torch.load(args.rows, map_location=dev, weights_only=True)
        report(stage="inputs", model=args.model, device=str(dev), torch=str(torch.__version__),
               capture_rows=len(capture["ids"]), repeated_beyond_rows=True, batch=8, proposals_per_lane=7)
        for width in args.buckets:
            run(module, capture, width, args, dev)


if __name__ == "__main__":
    main()

