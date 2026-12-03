#!/usr/bin/env python3
"""Build and audit native Hy4 SM80 target and draft kernels without opening a CUDA device."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernels.hy4_fast_dfly.build import build as build_fast_dfly
from kernels.hy4_fast_fp8_ihc.build import build_hy4_fast_fp8_ihc
from kernels.hy4_fast_gemv.build import build_hy4_fast_gemv
from kernels.hy4_fast_mla.build import build as build_fast_mla
from kernels.hy4_fast_moe.build import build_hy4_fast_moe
from kernels.hy4_fast_nvfp4_gemv.build import build_hy4_fast_nvfp4_gemv as build_fast_nvfp4_gemv
from kernels.hy4_fast_prefill.build import build as build_fast_prefill
from kernels.hy4_fp8_marlin.build import build_hy4_fp8_marlin
from kernels.hy4_mla_cuda.pack import build as build_attention
from kernels.hy4_mla_cuda.pack import build_fidelity as build_ordered_attention
from kernels.hy4_prefill_cuda.pack import build as build_prefill
from kernels.hy4_prefill_cuda.direct_pack import build as build_direct_q1
from kernels.hy4_prefill_cuda.reuse_pack import PACK as REUSE_PACK, RELEASE_MANIFEST, build as build_reuse
from tools._cuda_test_common import parse_ptxas_v
from tools.test_hy4_engram_fidelity import build as build_ordered_engram
from tools.test_hy4_engram_ihc import build as build_engram
from tools.test_hy4_moe import build as build_moe


PACKS = {"engram_ihc": build_engram, "fp8": build_hy4_fp8_marlin,
         "mla": build_attention, "moe": build_moe}


def image_resources(path, cuobjdump):
    image = path.read_bytes()
    # ELF64, little endian, EM_CUDA, and the low eight bits of EF_CUDA_SM.
    if (image[:6] != b"\x7fELF\x02\x01" or len(image) < 64
            or int.from_bytes(image[18:20], "little") != 190 or image[48] != 80):
        raise ValueError(f"expected a native SM80 cubin: {path}")
    dump = subprocess.check_output([cuobjdump, "--dump-resource-usage", path], text=True)
    functions = {}
    for symbol, usage in re.findall(r"(?m)^\s*Function ([^:\n]+):\s*\n\s*([^\n]+)", dump):
        fields = {name: int(value) for name, value in re.findall(r"(\w+):(\d+)", usage)}
        if fields.get("LOCAL") != 0 or fields.get("STACK") != 0 or not fields.get("REG"):
            raise ValueError(f"{path}: unexpected resource usage for {symbol}: {usage}")
        functions[symbol] = fields
    if not functions:
        raise ValueError(f"cuobjdump found no functions in {path}")
    return hashlib.sha256(image).hexdigest(), functions


def audit(directory, cuobjdump):
    directory = directory.resolve()
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get("format") != "sm80-cuda-kernels/v1"
            or manifest.get("target", {}).get("architecture") != 80 or not manifest["kernels"]):
        raise ValueError(f"unsupported or empty kernel manifest in {directory}")
    images = {}
    entries = {}
    for entry in manifest["kernels"]:
        name = entry["name"]
        filename = entry["cubin"]
        if name in entries or Path(filename).name != filename:
            raise ValueError(f"duplicate entry or invalid cubin path in {directory}")
        if filename not in images:
            images[filename] = image_resources(directory / filename, cuobjdump)
        digest, info = images[filename]
        if digest != entry["sha256"]:
            raise ValueError(f"{name}: cubin digest differs from manifest")
        ptxas = entry["ptxas"]
        for field in ("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes"):
            if ptxas.get(field) != 0:
                raise ValueError(f"{name}: missing or nonzero {field}")
        actual = info[entry["entry_symbol"]]
        if ptxas.get("registers") != actual["REG"]:
            raise ValueError(f"{name}: register count differs from assembled image")
        entries[name] = {"symbol": entry["entry_symbol"], "cubin_sha256": digest,
                         "registers": actual["REG"], "stack_bytes": actual["STACK"],
                         "local_bytes": actual["LOCAL"], "spill_load_bytes": 0, "spill_store_bytes": 0}
    return {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "entries": entries}


# Rust loads the draft as a single cubin. The ordered head and projection are
# embedded as PTX, so audit their offline SM80 assembly with the same toolkit.
DRAFT_SOURCES = {
    "dfly-serving-v1": ROOT / "runtime/src/hy4_dfly/device.cu",
    "ordered_bf16": ROOT / "runtime/src/executor/hy4/ordered_bf16.ptx",
    "ordered_hc": ROOT / "runtime/src/executor/hy4/ordered_hc.ptx",
    "ordered_head": ROOT / "runtime/src/executor/hy4/ordered_head.ptx",
}


def draft_manifest(digest, stats):
    kernels = []
    seen = set()
    for line in (ROOT / "runtime/src/hy4_dfly/abi.txt").read_text().splitlines():
        symbol, *parameters = line.split()
        if symbol in seen or symbol not in stats:
            raise ValueError(f"invalid DFly2 entry: {symbol}")
        seen.add(symbol)
        args = [dict(zip(("name", "type"), param.split(":"), strict=True)) for param in parameters]
        kernels.append({"name": symbol, "entry_symbol": symbol, "arguments": args,
                        "sha256": digest, "cubin": "dfly-serving-v1.cubin", "hidden_arguments": [],
                        "constexprs": {}, "num_warps": 4, "num_stages": 1, "grid": "(M, B, 1)",
                        "shared_memory_bytes": 0, "ptxas": stats[symbol]})
    if not kernels:
        raise ValueError("empty DFly2 ABI")
    return {"format": "sm80-cuda-kernels/v1",
            "target": {"backend": "cuda", "architecture": 80, "warp_size": 32}, "kernels": kernels}


def audit_draft(directory, cuobjdump):
    output = {}
    for name, source in DRAFT_SOURCES.items():
        build = json.loads((directory / (name + ".json")).read_bytes())
        log = (directory / (name + ".ptxas.log")).read_bytes()
        digest, functions = image_resources(directory / (name + ".cubin"), cuobjdump)
        if digest != build["cubin_sha256"] or hashlib.sha256(log).hexdigest() != build["log_sha256"]:
            raise ValueError(f"{name}: image or ptxas log differs from build receipt")
        # Require an explicit spill record for every function. Compiler output
        # formats can change and missing records must not default to zero.
        assembly = log.decode()
        zero_spills = set(re.findall(
            r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            assembly,
        ))
        stats = parse_ptxas_v(assembly)
        if set(functions) != zero_spills or set(functions) != set(stats):
            raise ValueError(f"{name}: missing or nonzero stack/spill records in ptxas output")
        if name == "dfly-serving-v1":
            manifest = json.loads((directory / "manifest.json").read_bytes())
            if manifest != draft_manifest(digest, stats):
                raise ValueError("DFly2 manifest differs from the serving ABI or assembled image")
        entries = {}
        for symbol, actual in functions.items():
            if stats[symbol]["registers"] != actual["REG"]:
                raise ValueError(f"{symbol}: register count differs from assembled image")
            entries[symbol] = {"registers": actual["REG"], "local_bytes": actual["LOCAL"],
                               "stack_bytes": actual["STACK"], "spill_store_bytes": 0, "spill_load_bytes": 0}
        output[name] = {**build, "source_kind": source.suffix, "entries": entries}
    return output


def build_draft(directory, nvcc, cuobjdump):
    directory.mkdir(parents=True, exist_ok=True)
    ptxas = Path(nvcc).resolve().with_name("ptxas")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, source in DRAFT_SOURCES.items():
            image = stage / (name + ".cubin")
            dependencies = stage / (name + ".d")
            compiler = ([nvcc, "-O3", "-std=c++17", "-arch=sm_80", "--cubin", "-Xptxas=-v",
                         "-MD", "-MF", str(dependencies)]
                        if source.suffix == ".cu" else [str(ptxas), "-arch=sm_80", "-v"])
            proc = subprocess.run([*compiler, str(source), "-o", str(image)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise ValueError(f"{name}: compiler failed\n{proc.stdout.decode(errors='replace')}")
            (stage / (name + ".ptxas.log")).write_bytes(proc.stdout)
            record = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "cubin_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                      "log_sha256": hashlib.sha256(proc.stdout).hexdigest()}
            if dependencies.is_file():
                # Keep source provenance portable while using the compiler's actual include graph.
                make_rule = dependencies.read_text().replace("\\\n", " ")
                paths = {Path(s).resolve() for s in shlex.split(make_rule.split(":", 1)[1])}
                paths.add(ROOT / "runtime/src/hy4_dfly/abi.txt")
                record["project_inputs_sha256"] = {
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(paths) if path.is_relative_to(ROOT) and ".local" not in path.relative_to(ROOT).parts
                }
                dependencies.unlink()
            (stage / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")
            if name == "dfly-serving-v1":
                manifest = draft_manifest(record["cubin_sha256"], parse_ptxas_v(proc.stdout.decode()))
                (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        result = audit_draft(stage, cuobjdump)
        for file in stage.iterdir():
            file.replace(directory / file.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/kernels/hy4")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--cuobjdump", help="defaults to the compiler's sibling or cuobjdump on PATH")
    parser.add_argument("--build", action="store_true", help="compile offline, then audit")
    parser.add_argument("--audit", action="store_true", help="audit existing manifests and cubins")
    parser.add_argument("--prefill", action="store_true", help="include the optional tiled prefill pack")
    parser.add_argument("--fast", action="store_true", help="include the opt-in fast native decode/MLA packs")
    parser.add_argument("--fidelity", action="store_true", help="include the ordered Engram and attention packs")
    parser.add_argument("--strict-q1", action="store_true", help="include the separately pinned ordered direct-Q1 pack")
    parser.add_argument("--reuse-kv-prefill", action="store_true", help="include bounded multirow KV reuse and its W8 scorer/control")
    parser.add_argument("--ordered-prefill", action="store_true",
                        help="include ordered target packs and the W8-pinned multirow release")
    parser.add_argument("--dfly2", action="store_true", help="include the draft cubin and ordered PTX assembly")
    parser.add_argument("--json", type=Path, help="also save the audit receipt")
    args = parser.parse_args()
    if not (args.build or args.audit):
        print("Dry run. Use --build to compile and audit, or --audit to check an installed pack.")
        return
    nvcc = shutil.which(args.nvcc)
    adjacent = Path(nvcc).resolve().with_name("cuobjdump") if nvcc else None
    cuobjdump = args.cuobjdump or (str(adjacent) if adjacent and adjacent.is_file() else shutil.which("cuobjdump"))
    if not cuobjdump or (args.build and not nvcc):
        parser.error("the audit requires cuobjdump and compilation requires nvcc")
    results = {}
    packs = dict(PACKS)
    if args.fidelity or args.ordered_prefill or args.strict_q1 or args.reuse_kv_prefill:
        packs.update(engram_fidelity=build_ordered_engram, mla_fidelity=build_ordered_attention)
    if args.strict_q1:
        packs["direct_q1"] = build_direct_q1
    if args.ordered_prefill or args.reuse_kv_prefill:
        packs["prefill_faithful"] = partial(build_prefill, faithful=True)
    if args.reuse_kv_prefill:
        packs[REUSE_PACK] = build_reuse
    if args.prefill:
        packs["prefill"] = build_prefill
    if args.fast:
        packs["fast_dfly"] = build_fast_dfly
        packs["fast_fp8_ihc"] = build_hy4_fast_fp8_ihc
        packs["fast_gemv"] = build_hy4_fast_gemv
        packs["fast_mla"] = build_fast_mla
        packs["fast_moe"] = build_hy4_fast_moe
        packs["fast_nvfp4_gemv"] = build_fast_nvfp4_gemv
        packs["fast_prefill"] = build_fast_prefill
    for name, builder in packs.items():
        directory = args.out / name
        if args.build:
            builder(directory, nvcc)
        results[name] = audit(directory, cuobjdump)
        if name == REUSE_PACK and results[name]["manifest_sha256"] != RELEASE_MANIFEST:
            raise ValueError("bounded KV reuse build differs from its pinned SM80 release")
        if name == "direct_q1" and results[name]["manifest_sha256"] != "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3":
            raise ValueError("strict direct-Q1 build differs from the pinned SM80 image")
        if name == "prefill_faithful":
            expected = "47afb7a6eaf8cb9b4c72a85e3042271fc1056ba32374b11860109ed5e2161771"
            if hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest() != expected:
                raise ValueError("ordered prefill build differs from the W8 release; use CUDA 12.9.86")
    receipt = {"format": "hy4-target-kernel-audit/v1", "packs": results}
    if args.dfly2:
        directory = args.out / "dfly2"
        receipt["dfly2"] = (build_draft(directory, nvcc, cuobjdump) if args.build
                            else audit_draft(directory, cuobjdump))
    report = json.dumps(receipt, indent=2) + "\n"
    if args.json:
        args.json.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
