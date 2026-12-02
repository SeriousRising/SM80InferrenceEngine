"""Build SM80 cubins offline and freeze the relocation-safe device gate."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from fixtures import file_digest
from gate import BASE, FP8, HEAD, HEAD_BATCH

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANDIDATE = [BASE + f"_m{i}_v1" for i in (1, 2, 3, 4)] + [BASE + "_small_v1"]


def run(argv, to=None):
    stdout = subprocess.check_output(argv, stderr=subprocess.STDOUT, text=True)
    if to is not None:
        to.write_text(stdout)
    return stdout


def freeze(args):
    out = args.bundle
    w15_manifest = args.w15 / "jobs.json"
    expected = {f["path"]: f["sha256"] for f in json.loads(w15_manifest.read_text())["files"]}
    for p in (HERE / "README.md", out / "cases.json"):
        if not p.exists():
            raise ValueError(f"missing source or prepared fixture index {p}")
    if json.loads((out / "cases.json").read_text())["w15_manifest_sha256"] != file_digest(w15_manifest):
        raise ValueError("fixtures and baseline use different W15 inputs")
    binaries = [p for p in expected if p.endswith(".cubin") and "/fp8/" in p]
    if len(binaries) != 1:
        raise ValueError("W15 must pin exactly one FP8 image")
    fp8 = args.w15 / binaries[0]
    elf = args.w15 / "bin/merged"
    for artifact in (fp8, elf):
        if file_digest(artifact) != expected[str(artifact.relative_to(args.w15))]:
            raise ValueError(f"W15 artifact digest differs: {artifact.name}")
    shutil.copyfile(fp8, out / "w15-fp8.cubin")
    elf_bytes = elf.read_bytes()
    offsets = {}
    for name in ("ordered_bf16", "ordered_head"):
        src = ROOT / "runtime" / "src" / "executor" / "hy4" / (name + ".ptx")
        ptx = src.read_bytes()
        matches = [match.start() for match in re.finditer(re.escape(ptx), elf_bytes)]
        if not matches:
            raise ValueError(f"{name} from source is absent from the W15 ELF")
        offsets[name] = matches
        offset = matches[0]
        (out / (name + ".ptx")).write_bytes(elf_bytes[offset:offset + len(ptx)])
        run([args.cuda_bin / "ptxas", "-arch=sm_80", "-v", out / (name + ".ptx"),
             "-o", out / (name + "-offline.cubin")], out / (name + "-offline.log"))

    nvcc = args.cuda_bin / "nvcc"
    flags = ["-O3", "-arch=sm_80", "--fmad=false", "--ftz=false"]
    ptxas = run([nvcc, *flags, "--cubin", "-Xptxas=-v", HERE / "projection.cu",
                 "-o", out / "projection.cubin"], out / "projection.ptxas.log")
    run([nvcc, *flags, "--ptx", HERE / "projection.cu", "-o", out / "projection.ptx"])
    resources = {}
    for name in CANDIDATE:
        section = ptxas.split(f"Function properties for {name}\n", 1)[1].split("Compiling entry")[0]
        stack = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                          section)
        registers = re.search(r"Used (\d+) registers", section)
        shared = re.search(r"(\d+) bytes smem", section)
        if not stack or not registers or any(map(int, stack.groups())):
            raise ValueError(f"nonzero or missing offline stack/spill information for {name}")
        resources[name] = {"local_bytes_per_thread": 0, "stack_frame_bytes": 0,
                           "spill_store_bytes": 0, "spill_load_bytes": 0,
                           "registers_per_thread": int(registers[1]),
                           "static_shared_bytes": int(shared[1]) if shared else 0}
    sass = run([args.nvdisasm, "--print-code", out / "projection.cubin"], out / "projection.sass")
    resource_dump = run([args.cuda_bin / "cuobjdump", "--dump-resource-usage", out / "projection.cubin"],
                        out / "projection.resources")
    if ("EF_CUDA_SM80" not in sass
            or re.search(r"(?<![\w.])(?:LDL|STL|MMA|HMMA|IMMA|FFMA\.FTZ|FADD\.FTZ)\b", sass)
            or not all(name in resource_dump for name in CANDIDATE)
            or not all(instruction in sass for instruction in ("LDG.E.128", "FFMA", "FADD", "SHFL"))):
        raise ValueError("unexpected candidate SASS")

    for name in ("README.md", "projection.cu", "oracle.cpp", "driver.py", "gate.py",
                 "fixtures.py", "selftest.py", "freeze.py"):
        shutil.copyfile(HERE / name, out / name)
    files = [p for p in sorted(out.rglob("*")) if p.is_file()
             and p.name != "manifest.json" and "__pycache__" not in p.parts]
    revision = run(["git", "-C", ROOT, "rev-parse", "HEAD"]).strip()
    info = {
        "schema": 1, "architecture": "sm_80", "source_git_base": revision,
        "w15_manifest_sha256": file_digest(w15_manifest),
        "w15_release_elf_sha256": file_digest(elf), "w15_ptx_offsets": offsets,
        "nvcc_version": run([nvcc, "--version"]).strip(),
        "nvcc_flags": flags,
        "tool_sha256": {name: file_digest(path) for name, path in {
            **{name: args.cuda_bin / name for name in ("nvcc", "ptxas", "cuobjdump")},
            "nvdisasm": args.nvdisasm,
        }.items()},
        "candidate_resources": resources,
        "modules": {"projection.cubin": CANDIDATE, "ordered_bf16.ptx": [BASE],
                    "ordered_head.ptx": [HEAD, HEAD_BATCH], "w15-fp8.cubin": [FP8]},
        "threads": {**{name: 128 for name in CANDIDATE}, CANDIDATE[-1]: 32,
                    BASE: 16, HEAD: 4, HEAD_BATCH: 1, FP8: 128},
        "files": {str(p.relative_to(out)): file_digest(p) for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    jobs = {
        "schema": "vm131-hy4-parity-jobs/v1",
        "purpose": "Ordered BF16 W15 raw-word parity and isolated alternating CUDA events",
        "files": [{"path": f"{out.name}/{name}", "sha256": file_digest(out / name)}
                  for name in ("manifest.json", "gate.py")],
        "jobs": [],
    }
    for label, extra in [
        ("ordered-bf16-raw-parity", ["--parity-only"]),
        ("ordered-bf16-alternating-events", ["--timed-only", "--warmup", "3", "--repeat", "8"]),
    ]:
        jobs["jobs"].append({
            "label": label, "kind": "python", "binary": f"{out.name}/gate.py",
            "arguments": ["--execute", "--device", "0", "--checkpoint",
                          "@BASE@/../models/Hy4-flash-NVFP4", "--output",
                          f"@RUN@/{label}.json", *extra],
            "environment": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            "timeout_seconds": 1200, "max_mib": 4096,
        })
    (out.parent / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
    print(file_digest(out / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-bin", type=Path, required=True)
    parser.add_argument("--nvdisasm", type=Path, required=True)
    parser.add_argument("--w15", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    freeze(parser.parse_args())
