"""Offline build, frozen production CPU replay, and isolated SM80 Engram fidelity gate.

python tools/test_hy4_engram_fidelity.py --build --nvcc /path/to/nvcc --out packs/engram_fidelity
python tools/test_hy4_engram_fidelity.py --freeze --capture production.safetensors --checkpoint DIR --layer 1 --case case.json
python tools/test_hy4_engram_fidelity.py --cpu --checkpoint DIR --case case.json --case-sha256 HEX
python tools/test_hy4_engram_fidelity.py --run --device 0 --out packs/engram_fidelity --checkpoint DIR --case case.json --case-sha256 HEX
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

if __package__:
    from ._cuda_test_common import Driver, parse_ptxas_v, verify_ptxas
    from .test_hy4_engram_ihc import H, HC, HEADS, HD, WIDTH, PACK, ordered_bf16_report
else:
    from _cuda_test_common import Driver, parse_ptxas_v, verify_ptxas
    from test_hy4_engram_ihc import H, HC, HEADS, HD, WIDTH, PACK, ordered_bf16_report

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/hy4_engram_cuda"
ENTRIES = PACK["engram"]
IMAGE = "hy4_engram_fidelity.cubin"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def build(out, nvcc):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("math_mode") != "fidelity":
        raise ValueError(f"choose a separate Engram fidelity pack directory: {out}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        image = stage / IMAGE
        proc = subprocess.run([nvcc, "-std=c++17", "-arch=sm_80", "--cubin", "-O3", "--fmad=false",
                               "--prec-div=true", "--prec-sqrt=true", "-Xptxas=-v",
                               str(SOURCE / "hy4_engram_fidelity.cu"), "-o", str(image)],
                              capture_output=True, text=True)
        log = proc.stdout + proc.stderr
        if proc.returncode:
            raise RuntimeError(log)
        stats = parse_ptxas_v(log)
        names = {f"hy4_engram_{name}" for name in ENTRIES}
        verify_ptxas(stats, expected_names=names, max_smem_bytes=2*H)
        if set(stats) != names or any(f"Function properties for {name}\n    0 bytes stack frame, "
                                      "0 bytes spill stores, 0 bytes spill loads" not in log for name in names):
            raise ValueError("missing explicit zero-stack/spill records for the four fidelity entries")
        digest = sha256(image.read_bytes())
        kernels = []
        for short, (groups, abi) in ENTRIES.items():
            name = f"hy4_engram_{short}"
            arguments = [dict(zip(("name", "type"), p.split(":"))) for p in abi.split()]
            kernels.append(dict(name=name, entry_symbol=name, cubin=IMAGE, sha256=digest, arguments=arguments,
                                hidden_arguments=[], constexprs={}, num_warps=4, num_stages=1, shared_memory_bytes=0,
                                grid=f"(M, {groups}, 1)", ptxas=stats[name]))
        desc = {"format": "sm80-cuda-kernels/v1", "math_mode": "fidelity", "math_version": "hy4-serving-v1",
                "target": {"backend": "cuda", "architecture": 80, "warp_size": 32}, "kernels": kernels}
        (stage / "manifest.json").write_text(json.dumps(desc, indent=2) + "\n")
        (stage / "hy4_engram_fidelity.ptxas.log").write_text(log)
        for name in (IMAGE, "hy4_engram_fidelity.ptxas.log", "manifest.json"):
            (stage / name).replace(out / name)
    print(json.dumps({"pack": str(out), "manifest_sha256": sha256(manifest.read_bytes()), "cubin_sha256": digest}))


def checkpoint_inputs(path, case):
    import numpy as np
    import torch
    if __package__:
        from .hy4_reference_weights import Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA
    else:
        from hy4_reference_weights import Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA
    source = Checkpoint(path, fetch_missing=False)
    if (not source.pinned_metadata or case["format"] != "hy4-engram-fidelity/v1"
            or case["math_contract"] != "production" or case["arithmetic"] != "bf16"
            or case["math_version"] != MATH_VERSIONS["production"] or case["checkpoint_revision"] != REVISION
            or case["transformers_revision"] != TRANSFORMERS_SHA):
        raise ValueError("Engram case/checkpoint provenance mismatch")
    layer, tokens = case["layer"], case["tokens"]
    cfg = source.config["text_config"]
    prefix = f"model.layers.{layer}.engram_layer."
    sizes = np.array(cfg["engram_layer_head_vocab_sizes"][str(layer + 1)]).reshape(HEADS)
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    physical = np.asarray(case["row_ids"]).reshape(len(tokens), HEADS)
    masked = np.isin(tokens, [cfg["engram_pad_id"], source.config["image_token_id"], source.config["video_token_id"]])
    valid = ~masked
    if (not len(tokens) or np.any(physical[valid] < offsets) or np.any(physical[valid] >= offsets+sizes)
            or np.any(physical[masked] != -1)):
        raise ValueError("invalid physical Engram rows in frozen case")
    table = prefix + "multi_head_embedding.embedding.weight"
    for name, dtype, shape in [(table, "F8_E4M3", (int(sizes.sum()), HD)),
                               (table + "_scale", "F32", (int(sizes.sum()),))]:
        desc = source.info(name)
        if (desc.dtype, desc.shape) != (dtype, shape):
            raise ValueError(f"unexpected Engram layout for {name}")
    codes = np.zeros((len(tokens), HEADS, HD), dtype=np.uint8)
    scales = np.zeros((len(tokens), HEADS), dtype=np.float32)
    for t in np.flatnonzero(valid):
        for h, row in enumerate(physical[t]):
            codes[t, h] = source.raw(table, int(row))
            scales[t, h] = source.raw(table + "_scale", int(row))

    def load(key, shape):
        name = prefix + key
        desc = source.info(name)
        if (desc.dtype, desc.shape) != ("BF16", shape):
            raise ValueError(f"unexpected trained BF16 layout for {name}")
        return torch.from_numpy(source.raw(name).copy()).view(torch.bfloat16)

    def many(keys, shape):
        return torch.stack([load(k, shape) for k in keys])

    def norms(group, count, width):
        return many([f"{group}.{h}.weight" for h in range(count)], (width,))

    projections = [f"key_projs.{h}." for h in range(HC)] + ["value_proj."]
    return SimpleNamespace(codes=torch.from_numpy(codes), scales=torch.from_numpy(scales),
                           mask=torch.from_numpy(valid.astype(np.uint8)), lookup_w=norms("lookup_per_head_norms", HEADS, HD),
                           weights=many([p+"weight" for p in projections], (H, WIDTH)),
                           biases=many([p+"bias" for p in projections], (H,)),
                           key_w=norms("norm_key", HC, H), query_w=norms("norm_query", HC, H),
                           gamma=load("unified_pre_gamma", (H,)),
                           branch=many([f"unified_per_hc_scales.{h}" for h in range(HC)], (H,)))


def input_digest(inputs):
    import torch
    digest = hashlib.sha256()
    for name, tensor in sorted(vars(inputs).items()):
        digest.update(name.encode() + b"\x00")
        digest.update(memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B"))
    return digest.hexdigest()


def run_stages(case, w, device, launch):
    import torch
    rows = len(case["tokens"])
    shapes = dict(input=(rows, HC, H), dequant=(rows, HEADS, HD), lookup=(rows, WIDTH),
                  keys=(rows, HC, H), value=(rows, H), gates=(rows, HC), updated=(rows, HC, H))
    expected = {k: torch.tensor(case[k], dtype=torch.uint16).view(torch.bfloat16).reshape(shape)
                for k, shape in shapes.items()}
    passed = True

    def compare(stage, actual, want, *, exact=False):
        nonlocal passed
        report = ordered_bf16_report(stage, actual, want)
        a, b = actual.detach().cpu(), want.cpu()
        different = a.view(torch.int16) != b.view(torch.int16)
        report["bit_differences"] = int(different.sum())
        if exact:
            report["pass"] &= report["bit_differences"] == 0
        if report["bit_differences"] and report["first_mismatch"] is None:
            # Ordered distance treats the two signed zeros as equal; storage still differs.
            index = tuple(different.nonzero()[0].tolist())
            report["first_mismatch"] = {"index": list(index), "actual": float(a[index]), "expected": float(b[index]),
                                        "actual_bits": f"0x{int(a.view(torch.int16)[index]) & 0xffff:04x}",
                                        "expected_bits": f"0x{int(b.view(torch.int16)[index]) & 0xffff:04x}",
                                        "ulp": 0, "abs": 0.0}
        print(json.dumps({"layer": case["layer"], "tokens": case["tokens"], "device": str(device), **report}), flush=True)
        passed &= report["pass"]

    # Independent verification of the selected on-disk bytes and scales. The
    # native lookup is fused; its externally visible result is the normalized row.
    dequant = (w.codes.view(torch.float8_e4m3fn).float() * w.scales[..., None]).bfloat16()
    compare("checkpoint.dequant_cpu", dequant, expected["dequant"], exact=True)
    w = SimpleNamespace(**{k: v.to(device) for k, v in vars(w).items()})
    streams = expected["input"].to(device).clone()
    outputs = {k: torch.empty(shape, dtype=torch.bfloat16, device=device) for k, shape in shapes.items()
               if k in ("lookup", "keys", "value", "gates")}
    x, keys, value, gates = (outputs[k] for k in ("lookup", "keys", "value", "gates"))
    launch("lookup", w.codes, w.scales, w.lookup_w, x)
    compare("engram.lookup", x, expected["lookup"])
    for h in range(HC):
        launch("project", x, w.weights[h], w.biases[h], keys[:, h], HC*H)
    launch("project", x, w.weights[HC], w.biases[HC], value, H)
    compare("engram.keys", keys, expected["keys"])
    compare("engram.value", value, expected["value"])
    launch("gates", keys, streams, w.key_w, w.query_w, gates)
    compare("engram.gates", gates, expected["gates"])
    launch("apply", value, w.gamma, w.branch, gates, w.mask, streams, streams)
    compare("engram.updated_streams", streams, expected["updated"])
    masked = expected["input"].to(device).clone()
    launch("apply", value, w.gamma, w.branch, gates, torch.zeros_like(w.mask), masked, masked)
    compare("engram.masked_copy", masked, expected["input"], exact=True)
    if not passed:
        raise AssertionError("Engram stage failed its BF16 comparison, see per-stage counts above")


def cpu(case, inputs, cxx):
    import torch
    (ROOT / ".local").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".local") as tmp:
        lib = Path(tmp) / "engram.so"
        subprocess.run([cxx, "-std=c++17", "-O3", "-ffp-contract=off", "-fno-fast-math", "-fPIC", "-shared",
                        str(SOURCE / "fidelity_cpu.cpp"), "-o", str(lib)], check=True)
        module = ctypes.CDLL(str(lib))
        funcs = {}
        for name, (_, abi) in ENTRIES.items():
            fn = getattr(module, "hy4_engram_" + name)
            fn.argtypes = [ctypes.c_int if p.endswith(":i32") else ctypes.c_void_p for p in abi.split()] + [ctypes.c_int]
            fn.restype = None
            funcs[name] = fn

        def launch(name, *args):
            funcs[name](*(a.data_ptr() if torch.is_tensor(a) else a for a in args), len(case["tokens"]))
        run_stages(case, inputs, torch.device("cpu"), launch)


def device_run(case, inputs, out, ordinal):
    import torch
    manifest = json.loads((out / "manifest.json").read_text())
    if (manifest.get("math_mode") != "fidelity" or manifest.get("math_version") != case["math_version"]
            or {k["cubin"] for k in manifest["kernels"]} != {IMAGE}):
        raise ValueError("raw fidelity gate requires the separate ordered Engram pack")
    device = torch.device("cuda", ordinal)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise ValueError("Engram gate requires SM80")
    torch.empty(1, device=device)
    driver = Driver()
    modules, functions = driver.load_modules(out)
    try:
        def launch(name, *args):
            grid = (len(case["tokens"]), ENTRIES[name][0], 1)
            driver.launch_manifest(functions["hy4_engram_" + name], grid, args, torch.cuda.current_stream().cuda_stream)
        run_stages(case, inputs, device, launch)
        torch.cuda.synchronize()
    finally:
        driver.unload(modules)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--capture-sha256", help="detached digest of the original production capture")
    parser.add_argument("--details", action="store_true", help="freeze original Engram arithmetic and following iHC stages")
    parser.add_argument("--layer", type=int, choices=(1, 11, 21, 31), default=1)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--case-sha256")
    parser.add_argument("--out", type=Path, default=ROOT/".local/hy4-engram-fidelity/packs/engram_fidelity")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC") or shutil.which("nvcc"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if not any((args.build, args.freeze, args.cpu, args.run)):
        print("Dry run. Use --build, --freeze, --cpu or --run.")
        return
    if args.freeze and (args.cpu or args.run):
        parser.error("freeze the case first, then replay with its --case-sha256")
    if args.details and not (args.freeze and args.capture_sha256):
        parser.error("--details requires --freeze and --capture-sha256")
    if args.build:
        if not args.nvcc:
            parser.error("--build requires --nvcc, NVCC or nvcc on PATH")
        build(args.out, args.nvcc)
    if args.freeze or args.cpu or args.run:
        if not args.checkpoint or not args.case:
            parser.error("provide --checkpoint and --case for freeze or replay")
    if args.freeze:
        if not args.capture or args.capture.resolve() == args.case.resolve():
            parser.error("--freeze requires a source --capture distinct from the output --case")
        if __package__:
            from .test_hy4_engram_capture import freeze
        else:
            from test_hy4_engram_capture import freeze
        if args.capture_sha256 and sha256(args.capture.read_bytes()) != args.capture_sha256:
            parser.error("source capture SHA-256 mismatch")
        case = freeze(args.checkpoint, args.capture, args.layer, details=args.details)
        inputs = checkpoint_inputs(args.checkpoint, case)
        case["checkpoint_inputs_sha256"] = input_digest(inputs)
        if args.details:
            import torch
            if case["source_capture_sha256"] != args.capture_sha256:
                raise ValueError("source capture changed during replay")
            case["detail"].update(codes=inputs.codes.flatten().tolist(), scale_bits=inputs.scales.view(torch.uint32).flatten().tolist())
        args.case.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n").encode()
        with tempfile.NamedTemporaryFile(dir=args.case.parent, delete=False) as f:
            f.write(data)
        os.replace(f.name, args.case)
        print(json.dumps({"case": str(args.case), "sha256": sha256(data), "source_capture_sha256": case["source_capture_sha256"]}))
    if args.cpu or args.run:
        data = args.case.read_bytes()
        if sha256(data) != args.case_sha256:
            parser.error("supply the expected --case-sha256 from the freeze receipt")
        case = json.loads(data)
        inputs = checkpoint_inputs(args.checkpoint, case)
        if input_digest(inputs) != case["checkpoint_inputs_sha256"]:
            raise ValueError("selected FP8 rows, scales or trained weights differ from the frozen checkpoint inputs")
        import torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        if args.cpu:
            cpu(case, inputs, args.cxx)
        if args.run:
            device_run(case, inputs, args.out, args.device)


if __name__ == "__main__":
    main()
