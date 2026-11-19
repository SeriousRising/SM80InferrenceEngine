#!/usr/bin/env python3
"""Validate and replay the native 80-row QSA prefill captures on one SM80."""

import argparse
import ctypes as cu
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from uuid import UUID

import numpy as np

from check_prefill_score_capture import DEPTHS, PACKED, RATIO, ROWS, TOPK, require, run
from build_kernels import compile_kernel

ROOT = Path(__file__).resolve().parents[1]
PITCH = 65536
PAGE = 64
HEADS = 4
DIM = 128
CONTEXT = PITCH * RATIO
PAGE_PITCH = CONTEXT // PAGE
BLOCKS_PER_PAGE = PAGE // RATIO
TILE = 64
SCRATCH = 8192 + PITCH // 16
ROUNDS = 7
REPEATS = 20
SCORE_POISON = 0x7FC01234
SELECTION_POISON = -1234567
TARGET = {"architecture": 80, "backend": "cuda", "warp_size": 32}
STOCK_MANIFEST = "408de6b5136b7b7abf182c6ebded02260bfec4b4c8699015a75e16e76af51b20"
SPLIT = 26
RANK_LAYERS = {0: (3, 23), SPLIT: (27, 47), 48: (48,)}
INPUT_FILES = {"meta.json", "query.bf16", "keys.bf16"}
IDENTITY = ("rank", "depth", "layer", "slot", "generation", "row_count",
            "first_position", "last_position", "native_score_stride", "score_stride", "max_context")
HIDDEN = [{"name": name, "type": "*i8", "bytes": 0}
          for name in ("global_scratch", "profile_scratch")]
SCORE_ABI = [
    ("index_q_ptr", "*bf16"), ("compressed_ptr", "*bf16"),
    ("page_table_ptr", "*i32"), ("page_table_stride", "i32"),
    ("positions_ptr", "*i32"), ("token_request_ptr", "*i32"),
    ("scores_ptr", "*fp32"), ("scores_stride", "i32"),
]
SELECT_ABI = [
    ("scores_ptr", "*fp32"), ("scores_stride", "i32"), ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"), ("scratch_ptr", "*fp32"), ("scratch_stride", "i32"),
]
SCORE_CONST = dict(INDEX_HEADS=HEADS, HEADS_PAD=16, D=DIM, RATIO=RATIO, PAGE=PAGE, BLOCK_N=TILE)
SELECT_CONST = dict(BLOCK_TOPK=TOPK, RATIO=RATIO, SEL_STRIDE=PACKED, BLOCK=4096,
                    SELECT_GROUP=16, PREFILTER_MIN=16384, SELECT_CANDIDATES=8192)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record_files(folder, names):
    return {name: sha((folder / name).read_bytes()) for name in sorted(names)}


def write_json(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


@dataclass(frozen=True)
class ReplayCell:
    name: str
    positions: np.ndarray
    query: np.ndarray
    keys: np.ndarray
    scores: np.ndarray
    selection: np.ndarray
    pages: np.ndarray

    @property
    def grids(self):
        tiles = (self.scores.shape[1] + TILE - 1) // TILE
        return {"stock": (ROWS, tiles, 1), "packed": (ROWS // 4, tiles, 1),
                "select": (ROWS, 1, 1)}


def input_array(path, shape):
    data = path.read_bytes()
    require(len(data) == math.prod(shape) * 2, f"{path}: incorrect BF16 byte count")
    words = np.frombuffer(data, dtype="<u2").reshape(shape)
    require(np.all((words & 0x7F80) != 0x7F80), f"{path}: non-finite BF16 input")
    return words, sha(data)


def capture_matrix(captures, inputs):
    """Apply the retained native selector oracle to all cells before pairing inputs."""
    run(captures, SPLIT, DEPTHS)
    expected = {f"depth-{depth}-rank{rank}-sample1"
                for depth in DEPTHS for rank in RANK_LAYERS}
    require({path.name for path in inputs.iterdir()} - {".capture-owner"} == expected,
            "incorrect BF16 sidecar depth/rank matrix")
    outputs, replays, cells = [], [], []
    for depth in DEPTHS:
        for rank, layers in RANK_LAYERS.items():
            case = f"depth-{depth}-rank{rank}-sample1"
            name = f"{case}/layer-{layers[-1]}"
            folder = inputs / name
            require(list((inputs / case).iterdir()) == [folder], f"{case}: expected last QSA layer")
            require({path.name for path in folder.iterdir()} == INPUT_FILES,
                    f"{name}: incorrect BF16 sidecar files")
            for layer in layers:
                output_name = f"{case}/layer-{layer}"
                output = captures / output_name
                hashes = record_files(output, ("positions.i32", "scores.f32", "selection.i32", "meta.json"))
                meta = json.loads((output / "meta.json").read_bytes())
                require((meta["max_context"], meta["native_score_stride"]) == (CONTEXT, PITCH),
                        f"{output_name}: expected production score pitch {PITCH}")
                outputs.append({"cell": output_name, "meta": meta, "sha256": hashes})
            metadata = (folder / "meta.json").read_bytes()
            side = json.loads(metadata)
            base = meta["slot"] * PAGE_PITCH
            concordance = {**{key: meta[key] for key in IDENTITY}, "index_heads": HEADS,
                           "index_dim": DIM, "page_size": PAGE, "physical_page_base": base}
            require(all(type(side.get(key)) is int and side[key] == value
                        for key, value in concordance.items()),
                    f"{name}: BF16 sidecar identity or physical page base disagrees with native output")
            width = meta["score_stride"]
            query, q_sha = input_array(folder / "query.bf16", (ROWS, HEADS, DIM))
            keys, k_sha = input_array(folder / "keys.bf16", (width, DIM))
            arrays = []
            for filename, dtype, shape in (
                ("positions.i32", "<i4", (ROWS,)), ("scores.f32", "<f4", (ROWS, width)),
                ("selection.i32", "<i4", (ROWS, PACKED)),
            ):
                data = (output / filename).read_bytes()
                require(sha(data) == hashes[filename], f"{output / filename}: changed during validation")
                arrays.append(np.frombuffer(data, dtype=dtype).reshape(shape))
            page_count = (meta["last_position"] + PAGE) // PAGE
            pages = np.arange(base, base + page_count, dtype=np.int32)
            cell = ReplayCell(name, arrays[0], query, keys, arrays[1], arrays[2], pages)
            cells.append(cell)
            replays.append({"cell": name, "meta": side,
                            "input_sha256": {"meta.json": sha(metadata), "query.bf16": q_sha, "keys.bf16": k_sha},
                            "output_sha256": hashes, "grid": cell.grids})
    require(len(outputs) == 15 and len(cells) == 9, "expected 15 native outputs and 9 last-layer inputs")
    return cells, {"outputs": outputs, "replays": replays}


def validate_entry(entry, *, symbol, grid, abi, constants, warps):
    expected = dict(entry_symbol=symbol, grid=grid, constexprs=constants,
                    arguments=[{"name": name, "type": kind} for name, kind in abi],
                    hidden_arguments=HIDDEN, num_warps=warps, num_stages=2)
    require(all(entry.get(key) == value for key, value in expected.items()),
            f"{symbol}: incorrect cubin ABI, launch geometry, or build constants")
    shared = entry.get("shared_memory_bytes")
    require(type(shared) is int and 0 <= shared <= 49152, f"{symbol}: invalid dynamic shared memory")


def build_candidate(out):
    sys.path.insert(0, str(ROOT))
    from build_kernels import qsa_kernel_specs, triton_compiler
    from kernels.qsa.prefill_scores import qsa_prefill_scores4_kernel

    base = next(spec for spec in qsa_kernel_specs() if spec.name == "qsa_index_scores")
    packed = replace(base, function=qsa_prefill_scores4_kernel, grid="(cdiv(M, 4), cdiv(N, 64), 1)")
    out.mkdir()
    entry = compile_kernel(packed, out, "packed-four")
    entry.update(target=TARGET, triton_version=triton_compiler()[0].__version__,
                 source_sha256=sha((ROOT / "kernels/qsa/prefill_scores.py").read_bytes()))
    write_json(out / "packed-four.json", entry)


def read_pack(stock, candidate):
    stock_bytes = (stock / "manifest.json").read_bytes()
    require(sha(stock_bytes) == STOCK_MANIFEST, "stock manifest differs from the capture service pack")
    manifest = json.loads(stock_bytes)
    require(manifest["target"] == TARGET, "stock pack must target SM80")
    entries = {item["name"]: item for item in manifest["kernels"]}
    candidate_bytes = (candidate / "packed-four.json").read_bytes()
    packed = json.loads(candidate_bytes)
    source_path = ROOT / "kernels/qsa/prefill_scores.py"
    require(packed.get("target") == TARGET and packed.get("triton_version")
            and packed.get("source_sha256") == sha(source_path.read_bytes()),
            "packed cubin metadata must identify the SM80 compiler and frozen kernel source")
    specifications = {
        "stock": (stock, entries["qsa_index_scores"], "qsa_index_scores.cubin",
                  "qsa_index_scores_kernel", "(M, cdiv(N, 64), 1)", SCORE_ABI, SCORE_CONST, 4),
        "packed": (candidate, packed, "packed-four.cubin", "qsa_prefill_scores4_kernel",
                   "(cdiv(M, 4), cdiv(N, 64), 1)", SCORE_ABI, SCORE_CONST, 4),
        "select": (stock, entries["qsa_select"], "qsa_select.cubin", "qsa_select_kernel",
                   "(M, 1, 1)", SELECT_ABI, SELECT_CONST, 32),
    }
    kernels = {}
    for arm, (folder, entry, filename, symbol, grid, abi, constants, warps) in specifications.items():
        validate_entry(entry, symbol=symbol, grid=grid, abi=abi, constants=constants, warps=warps)
        require(entry["cubin"] == filename, f"{arm}: incorrect cubin file identity")
        data = (folder / filename).read_bytes()
        require(data.startswith(b"\x7fELF") and sha(data) == entry["sha256"],
                f"{arm}: invalid cubin or digest")
        kernels[arm] = entry, data
    return kernels, {"stock_manifest_sha256": sha(stock_bytes),
                     "stock_triton_version": manifest["triton_version"],
                     "packed_manifest_sha256": sha(candidate_bytes),
                     "kernels": {arm: entry for arm, (entry, _) in kernels.items()}}


def exact(actual, expected, label):
    if not np.array_equal(actual, expected):
        if actual.shape != expected.shape:
            raise ValueError(f"{label}: {actual.shape} != {expected.shape}")
        mismatch = actual != expected
        first = tuple(int(index[0]) for index in np.nonzero(mismatch))
        raise ValueError(f"{label}: {np.count_nonzero(mismatch)} mismatches, first {first}: "
                         f"{actual[first]} != {expected[first]}")


def expected_scores(cell):
    expected = np.full((ROWS + 1, PITCH), SCORE_POISON, dtype=np.uint32)
    bits = cell.scores.view("<u4")
    for index, position in enumerate(cell.positions):
        visible = (int(position) + 1) // RATIO
        expected[index, :visible] = bits[index, :visible]
    return expected


def fixture():
    """Positive cutoff ties, a shuffled physical table, and per-row causal boundaries."""
    positions = np.arange(2096, 2096 + ROWS, dtype=np.int32)
    width = (int(positions[-1]) + 1) // RATIO
    pages = np.random.default_rng(170).permutation((width + BLOCKS_PER_PAGE - 1) // BLOCKS_PER_PAGE).astype(np.int32) + 3
    query = np.zeros((ROWS, HEADS, DIM), dtype=np.uint16)
    query[:, 0, 0] = np.where(positions % 2, 0x4000, 0x3F80)
    query[:, 1, 1] = np.where(positions % 4 < 2, 0x3F80, 0x4000)
    keys = np.zeros((width, DIM), dtype=np.uint16)
    blocks = np.arange(width)
    keys[:, 0] = np.where(blocks % 5 == 0, 0x4000, 0x3F80)
    keys[:, 1] = np.where(blocks % 7 == 0, 0x4000, 0x3F80)
    scores = np.zeros((ROWS, width), dtype=np.float32)
    selection = np.full((ROWS, PACKED), -1, dtype=np.int32)
    for row, position in enumerate(positions):
        visible, tail = divmod(int(position) + 1, RATIO)
        scores[row, :visible] = (
            (1 + position % 2) * (1 + (blocks[:visible] % 5 == 0))
            + (1 + int(position % 4 >= 2)) * (1 + (blocks[:visible] % 7 == 0))
        )
        chosen = np.argsort(-scores[row, :visible], kind="stable")[:TOPK]
        selection[row, :TOPK * RATIO] = (np.sort(chosen)[:, None] * RATIO + np.arange(RATIO)).ravel()
        selection[row, TOPK * RATIO:TOPK * RATIO + tail] = np.arange(visible * RATIO, int(position) + 1)
        selection[row, -1] = TOPK * RATIO + tail
    return ReplayCell("synthetic-shuffled-finite-ties", positions, query, keys, scores, selection, pages)


def cuda_check(result, action):
    if result:
        raise RuntimeError(f"{action}: CUDA driver error {result}")


class CubinLaunches:
    def __init__(self, kernels, torch, physical_gpu):
        self.torch = torch
        driver = cu.CDLL("libcuda.so.1")
        device = cu.c_int()
        uuid = (cu.c_ubyte * 16)()
        driver.cuDeviceGet.argtypes = [cu.POINTER(cu.c_int), cu.c_int]
        driver.cuDeviceGetUuid.argtypes = [cu.POINTER(cu.c_ubyte), cu.c_int]
        cuda_check(driver.cuDeviceGet(cu.byref(device), 0), "get CUDA ordinal 0")
        cuda_check(driver.cuDeviceGetUuid(uuid, device), "get CUDA device UUID")
        self.uuid = f"GPU-{UUID(bytes=bytes(uuid))}"
        require(self.uuid.lower() == physical_gpu.lower(),
                f"visible GPU UUID {self.uuid} disagrees with physical assignment {physical_gpu}")
        driver.cuModuleLoadData.argtypes = [cu.POINTER(cu.c_void_p), cu.c_void_p]
        driver.cuModuleGetFunction.argtypes = [cu.POINTER(cu.c_void_p), cu.c_void_p, cu.c_char_p]
        driver.cuLaunchKernel.argtypes = [
            cu.c_void_p, *([cu.c_uint] * 7), cu.c_void_p,
            cu.POINTER(cu.c_void_p), cu.POINTER(cu.c_void_p),
        ]
        self.launch = driver.cuLaunchKernel
        self.kernels = {}
        for arm, (entry, cubin) in kernels.items():
            module, fn = cu.c_void_p(), cu.c_void_p()
            cuda_check(driver.cuModuleLoadData(cu.byref(module), cu.create_string_buffer(cubin)),
                       f"load {arm}")
            symbol = entry["entry_symbol"].encode()
            cuda_check(driver.cuModuleGetFunction(cu.byref(fn), module, symbol), f"resolve {arm}")
            self.kernels[arm] = module, fn, entry

    def bind(self, arm, grid, args):
        _, fn, entry = self.kernels[arm]
        values = [cu.c_int32(arg) if isinstance(arg, int) else cu.c_void_p(arg.data_ptr()) for arg in args]
        values.extend(cu.c_void_p() for _ in HIDDEN)
        pointers = (cu.c_void_p * len(values))(*(cu.addressof(value) for value in values))
        block = (entry["num_warps"] * 32, 1, 1)
        shared = entry["shared_memory_bytes"]

        def launch():
            stream = self.torch.cuda.current_stream().cuda_stream
            cuda_check(self.launch(fn, *grid, *block, shared, stream, pointers, None), arm)

        # CUDA parameter addresses and tensors are borrowed by the bound launch.
        launch.keepalive = values, args
        return launch


class DeviceCell:
    def __init__(self, cell, kernels, torch):
        self.torch = torch
        self.cell = cell

        def upload(array):
            return torch.from_numpy(array.copy()).cuda()

        query = upload(cell.query.view(np.int16)).view(torch.bfloat16)
        logical_keys = np.full((len(cell.pages) * BLOCKS_PER_PAGE, DIM), 0x7FC1, dtype=np.uint16)
        logical_keys[:len(cell.keys)] = cell.keys
        page_shape = (BLOCKS_PER_PAGE, DIM)
        keys = torch.full((int(cell.pages.max()) + 1, *page_shape), 0x7FC1,
                          dtype=torch.int16, device="cuda")
        keys.index_copy_(0, upload(cell.pages.astype(np.int64)),
                         upload(logical_keys.view(np.int16)).reshape(-1, *page_shape))
        table = np.full(PAGE_PITCH, -1, dtype=np.int32)
        table[:len(cell.pages)] = cell.pages
        positions = upload(cell.positions)
        token_request = torch.zeros(ROWS, dtype=torch.int32, device="cuda")
        self.score = torch.empty((ROWS + 1, PITCH), dtype=torch.int32, device="cuda")
        self.selection = torch.empty((ROWS + 1, PACKED), dtype=torch.int32, device="cuda")
        scratch = torch.empty((ROWS, SCRATCH), dtype=torch.float32, device="cuda")
        self.expected_score = expected_scores(cell)
        self.expected_selection = np.full((ROWS + 1, PACKED), SELECTION_POISON, dtype=np.int32)
        self.expected_selection[:ROWS] = cell.selection
        args = (query, keys.view(torch.bfloat16), upload(table), PAGE_PITCH, positions,
                token_request, self.score, PITCH)
        self.scores = {arm: kernels.bind(arm, cell.grids[arm], args) for arm in ("stock", "packed")}
        self.select = kernels.bind("select", cell.grids["select"],
                                   (self.score, PITCH, positions, self.selection, scratch, SCRATCH))

    def poison(self):
        self.score.fill_(SCORE_POISON)
        self.selection.fill_(SELECTION_POISON)

    def operation(self, arm, select):
        self.scores[arm]()
        if select:
            self.select()

    def check(self, label, select=True):
        exact(self.score.cpu().numpy().view(np.uint32), self.expected_score, f"{label} score bits/guards")
        expected = self.expected_selection if select else np.full_like(self.expected_selection, SELECTION_POISON)
        exact(self.selection.cpu().numpy(), expected, f"{label} packed slots/guard row")

    def gate(self):
        for arm in self.scores:
            self.poison()
            self.operation(arm, True)
            self.check(f"{self.cell.name} {arm} eager")
            graph = self.torch.cuda.CUDAGraph()
            with self.torch.cuda.graph(graph):
                self.operation(arm, True)
            self.poison()
            graph.replay()
            self.check(f"{self.cell.name} {arm} graph replay")

    def measure(self, alt):
        torch = self.torch
        results = {}
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        for mode, select in (("score", False), ("score_select", True)):
            for arm in self.scores:
                for _ in range(3):
                    self.operation(arm, select)
            torch.cuda.synchronize()
            samples = []
            for index in range(ROUNDS):
                order = ("stock", "packed") if (index + alt) % 2 == 0 else ("packed", "stock")
                pair = {"order": order}
                for arm in order:
                    self.poison()
                    start.record()
                    for _ in range(REPEATS):
                        self.operation(arm, select)
                    stop.record()
                    stop.synchronize()
                    elapsed = start.elapsed_time(stop) / REPEATS
                    require(math.isfinite(elapsed) and elapsed > 0, "expected positive finite CUDA timing")
                    self.check(f"{self.cell.name} {mode} round {index + 1} {arm}", select)
                    pair[arm] = elapsed
                samples.append(pair)
            results[mode] = {"rounds_ms_per_op": samples,
                             "median_ms_per_op": {arm: median(row[arm] for row in samples) for arm in self.scores}}
        return results


def execute(cells, kernels, physical_gpu, log):
    import torch

    require(torch.cuda.device_count() == 1, "expected one CUDA-visible card from the guarded launcher")
    torch.cuda.set_device(0)
    require(torch.cuda.get_device_capability() == (8, 0), "expected an SM80 device")
    torch.empty(1, device="cuda")
    launches = CubinLaunches(kernels, torch, physical_gpu)
    log({"kind": "device", "uuid": launches.uuid, "name": torch.cuda.get_device_name(0),
         "image_id": os.environ.get("QSA_REPLAY_IMAGE_ID"),
         "torch": torch.__version__, "torch_cuda": torch.version.cuda})
    for cell in (fixture(), *cells):
        DeviceCell(cell, launches, torch).gate()
        log({"kind": "exact", "case": cell.name, "eager": True, "graph_replay": True})
    for index, cell in enumerate(cells):
        result = DeviceCell(cell, launches, torch).measure(index)
        log({"kind": "timing", "case": cell.name, "grid": cell.grids, "operations_per_round": REPEATS,
             "pairs": ROUNDS, **result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-candidate", type=Path, help="compile only the packed SM80 cubin, on CPU")
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, help="new plan JSON or timing JSONL")
    parser.add_argument("--plan", type=Path, help="CPU dry-run receipt, required for execution")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--physical-gpu", help="single physical GPU UUID from guarded launcher")
    args = parser.parse_args()
    if args.build_candidate:
        if args.execute or any((args.captures, args.inputs, args.stock, args.candidate,
                                args.out, args.plan, args.physical_gpu)):
            parser.error("--build-candidate is a separate CPU-only command")
        build_candidate(args.build_candidate)
        return
    if not all((args.captures, args.inputs, args.stock, args.candidate, args.out)):
        parser.error("--captures, --inputs, --stock, --candidate and --out are required")
    if args.execute != bool(args.plan) or args.execute != bool(args.physical_gpu):
        parser.error("--execute, --plan, and --physical-gpu are required together")
    kernels, provenance = read_pack(args.stock, args.candidate)
    cells, capture = capture_matrix(args.captures, args.inputs)
    plan = {"kind": "native_score4_cpu_validation", "executed": False, "rows": ROWS,
            "max_native_score_pitch": PITCH, "selection_stride": PACKED, "split": SPLIT,
            "pairs": ROUNDS, "operations_per_round": REPEATS, "pack": provenance,
            "harness_sha256": sha(Path(__file__).read_bytes()),
            "validator_sha256": sha((Path(__file__).parent / "check_prefill_score_capture.py").read_bytes()),
            **capture}
    if not args.execute:
        write_json(args.out, plan)
        print("CPU validation passed: 15 native outputs, 9 last-layer BF16 pairs, zero GPU operations")
        return
    plan_bytes = args.plan.read_bytes()
    require(json.loads(json.dumps(plan)) == json.loads(plan_bytes),
            "current native captures, code or cubins differ from CPU validation receipt")
    with args.out.open("x", buffering=1) as output:
        def log(value):
            print(json.dumps(value, allow_nan=False), file=output)

        log({"kind": "provenance", "plan_sha256": sha(plan_bytes), "plan": plan})
        execute(cells, kernels, args.physical_gpu, log)
        log({"kind": "complete", "executed": True, "cases": len(cells),
             "operations_per_arm_per_cell_per_mode": ROUNDS * REPEATS})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(str(error))
