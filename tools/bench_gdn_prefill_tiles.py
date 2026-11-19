#!/usr/bin/env python3
"""Compare the final-state-only GDN recurrence with different numbers of value rows per CTA."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
NAME = "fused_sigmoid_gating_delta_rule_update"
TILES = (32, 16, 8, 64)
SHAPES = ((80,), (64,), (40, 40), (8, 16, 56))
sys.path.insert(0, str(ROOT))


def digest(data):
    return sha256(data).hexdigest()


def specs():
    from tools.build_kernels import kernel_specs

    original = next(item for item in kernel_specs() if item.name == NAME)
    return {value: replace(original, constants={**original.constants, "FINAL_STATE_ONLY": True, "BV": value},
                           grid=f"(1, {128 // value}, B * 48)") for value in TILES}


def build(stock, target):
    from tools.build_kernels import compile_kernel

    source = json.loads((stock / "manifest.json").read_text())
    entry = next(item for item in source["kernels"] if item["name"] == NAME)
    original = next(item for item in entry["variants"] if item["name"] == "prefill")
    full_source = (stock / original["cubin"]).read_bytes()
    assert digest(full_source) == original["sha256"]
    assert source["target"] == {"architecture": 80, "backend": "cuda", "warp_size": 32}
    target.mkdir(parents=True, exist_ok=False)
    expected_args = entry["arguments"]
    variants = []
    for tile, spec in specs().items():
        if tile == 32:
            record = dict(original)
            assert record["constexprs"] == spec.constants and record["grid"] == spec.grid
            shutil.copyfile(stock / original["cubin"], target / record["cubin"])
        else:
            record = compile_kernel(spec, target, f"{NAME}.prefill.bv{tile}")
            assert record.pop("arguments") == expected_args
        assert record["entry_symbol"] == original["entry_symbol"]
        assert record["hidden_arguments"] == original["hidden_arguments"]
        assert all(item["bytes"] == 0 for item in record["hidden_arguments"])
        record["name"] = f"bv{tile}"
        variants.append(record)
    source["kernels"] = [{**entry, "variants": variants}]
    (target / "manifest.json").write_text(json.dumps(source, indent=2, sort_keys=True) + "\n")


def arrays(lengths, seed, *, production=True):
    import numpy as np

    h, hv = (16, 48) if production else (1, 3)
    k = v = 128
    rows = sum(lengths)
    rng = np.random.default_rng(seed)
    def normal(shape, scale):
        return rng.standard_normal(shape, dtype=np.float32) * scale
    def bf16(shape, scale):
        fp32 = normal(shape, scale).view(np.uint32)
        return ((fp32 + np.uint32(0x7fff) + ((fp32 >> 16) & 1)) >> 16).astype(np.uint16)
    # Slot zero and the second half of the physical slots are guards. The live slots
    # are intentionally reordered. With accepted=1, the stock prefill ABI reads
    # and overwrites index zero of each five-index table.
    live_slots = np.arange(len(lengths), 0, -1, dtype=np.int32)
    slots = np.repeat(live_slots, 5)
    state = normal((2 * len(lengths) + 1, hv, v, k), 0.02)
    args = dict(A_log=rng.uniform(0.01, 0.5, size=hv).astype(np.float32),
                a=bf16((rows, hv), 0.2), b=bf16((rows, hv), 0.3), dt_bias=bf16((hv,), 0.1),
                beta=1.0, threshold=20.0, q=bf16((rows, h, k), 0.1), k=bf16((rows, h, k), 0.1),
                v=bf16((rows, hv, v), 0.05), cu_seqlens=np.array([0, *np.cumsum(lengths)], dtype=np.int32),
                ssm_state_indices=slots, num_accepted_tokens=np.ones(len(lengths), dtype=np.int32),
                scale=k ** -0.5, N=len(lengths), T=rows)
    return args, state


def cpu_check():
    import numpy as np

    sys.path.insert(0, str(ROOT / "tests"))
    from test_head_kernels import Buffer

    for lengths in ((6,), (3, 5), (2, 7, 11)):
        args, original = arrays(lengths, 20261119, production=False)
        expect = None
        for tile, spec in specs().items():
            state = original.copy()
            out = np.full((sum(lengths), 3, 128), 0xffff, np.uint16)
            kwargs = dict(args, h0=state, ht=state, o=out)
            wrapped = {k: Buffer(v) if isinstance(v, np.ndarray) else v for k, v in kwargs.items()}
            constants = {**spec.constants, "H": 1, "HV": 3, "stride_init_state_token": 3 * 128 * 128,
                         "stride_final_state_token": 3 * 128 * 128}
            spec.function[(1, 128 // tile, len(lengths) * 3)](**wrapped, **constants)
            assert np.isfinite(state).all() and not np.any(out == 0xffff)
            assert np.array_equal(state[0], original[0]) and np.array_equal(state[len(lengths)+1:], original[len(lengths)+1:])
            if expect is None:
                expect = out.copy(), state.copy()
            assert np.array_equal(out, expect[0]) and np.array_equal(state.view(np.uint32), expect[1].view(np.uint32)), (lengths, tile)
        print("CPU exact", lengths, flush=True)


def gpu_cases(args):
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "tests"))
    from test_gdn_kernels import AotKernelGate

    torch.cuda.set_device(args.device)
    assert torch.cuda.get_device_capability() == (8, 0)
    pack = args.pack.resolve()
    gate = AotKernelGate(pack / "manifest.json", pack)
    entry = gate.manifest["kernels"][0]
    assert entry["name"] == NAME
    source = specs()
    for tile, spec in source.items():
        label = f"bv{tile}"
        record = next(item for item in entry["variants"] if item["name"] == label)
        assert record["constexprs"] == spec.constants and record["grid"] == spec.grid
        assert record["num_warps"] == spec.num_warps and record["num_stages"] == spec.num_stages
        assert record["entry_symbol"] == spec.function.__name__
        assert entry["arguments"] == [{"name": name, "type": t} for name, t in spec.types.items()]
        assert all(item["bytes"] == 0 for item in record["hidden_arguments"])
        cubin = (pack / record["cubin"]).read_bytes()
        assert digest(cubin) == record["sha256"]
        gate.compiled[NAME, label] = record, cubin
    def device(array):
        tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16) if array.dtype == np.uint16 else torch.from_numpy(array)
        return tensor.cuda()
    def raw(tensor):
        return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    for index, lengths in enumerate(SHAPES):
        inputs, host_state = arrays(lengths, 20261119 + index)
        shared = {key: device(value) if isinstance(value, np.ndarray) else value for key, value in inputs.items()}
        initial = device(host_state)
        state = initial.clone()
        output = torch.empty((sum(lengths), 48, 128), dtype=torch.bfloat16, device="cuda")
        arguments = dict(shared, h0=state, ht=state, o=output)
        def reset():
            state.copy_(initial)
            output.fill_(float("nan"))
        def launch(tile):
            gate.launch(source[tile], (1, 128 // tile, len(lengths) * 48), arguments, f"bv{tile}")
        def fingerprints():
            assert torch.isfinite(output).all().item() and torch.isfinite(state).all().item()
            assert torch.equal(state[0], initial[0]) and torch.equal(state[len(lengths)+1:], initial[len(lengths)+1:])
            return digest(raw(output)), digest(raw(state))
        graphs = {}
        # Compare every output bit and every FP32 state bit after the first step
        # and after a full graph of consecutive in-place steps.
        single = None
        expected = None
        for tile in TILES:
            reset()
            launch(tile)
            actual = fingerprints()
            if single is None:
                single = actual
            if actual != single:
                yield dict(shape=lengths, tile=tile, stage="single", exact=False, reference=single, observed=actual)
                continue
            if expected is None:
                reset()
                for _ in range(args.repeat):
                    launch(32)
                expected = fingerprints()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.repeat):
                    launch(tile)
            reset()
            graph.replay()
            actual = fingerprints()
            if actual != expected:
                yield dict(shape=lengths, tile=tile, stage="graph", exact=False, reference=expected, observed=actual)
                continue
            graphs[tile] = graph
        assert 32 in graphs
        for tile in TILES[1:]:
            if tile not in graphs:
                continue
            pairs = []
            for trial in range(args.trials):
                pair = {}
                for value in ((32, tile) if trial % 2 == 0 else (tile, 32)):
                    reset()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    graphs[value].replay()
                    end.record()
                    end.synchronize()
                    pair[str(value)] = 1000 * start.elapsed_time(end) / args.repeat
                    assert fingerprints() == expected, (lengths, value, trial)
                pairs.append(pair)
            reductions = [100 * (1 - pair[str(tile)] / pair["32"]) for pair in pairs]
            yield dict(shape=lengths, tile=tile, exact=True, output_and_state_sha256=single,
                       repeated_output_and_state_sha256=expected, packed_cubin_sha256=gate.compiled[NAME, f"bv{tile}"][0]["sha256"],
                       stock_cubin_sha256=gate.compiled[NAME, "bv32"][0]["sha256"], repeat=args.repeat,
                       pairs_us=pairs, median_reduction_pct=median(reductions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--cpu-check", action="store_true")
    mode.add_argument("--build-from", type=Path, metavar="STOCK_LAYER0_DIR")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    if min(args.repeat, args.trials) <= 0 or args.device < 0:
        parser.error("repeats and trials must be positive and device must be nonnegative")
    if args.build_from:
        if not args.pack:
            parser.error("--build-from requires a new --pack directory")
        build(args.build_from, args.pack)
    elif args.cpu_check:
        import os
        if os.environ.get("TRITON_INTERPRET") != "1":
            parser.error("set TRITON_INTERPRET=1 for the CPU check")
        cpu_check()
    elif args.execute:
        if not args.out or not args.pack:
            parser.error("--execute requires --pack and a new --out file")
        with args.out.open("x") as receipt:
            for row in gpu_cases(args):
                line = json.dumps(row)
                print(line, file=receipt, flush=True)
                print(row["shape"], row["tile"], row["exact"], row.get("median_reduction_pct"), flush=True)
    else:
        print(json.dumps(dict(shapes=SHAPES, value_tiles=TILES, baseline_tile=32, repeat=args.repeat, trials=args.trials)))


if __name__ == "__main__":
    main()
