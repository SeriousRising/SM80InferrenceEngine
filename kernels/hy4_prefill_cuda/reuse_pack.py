"""Build and verify the bounded SM80 KV reuse pack and its distinct stage trace."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

PACK = "prefill_reuse_kv"
RELEASE_MANIFEST = "1ace654eaab63b93b853e44ec9e7e39cb1ac87e709f47fc3958e7b137f530ff6"
RELEASE_IMAGE = "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d"
TRACE_MANIFEST = "6feaeb5e34d49dc06991f43ca0ffe1a98689ee3913f94acdf8ad2e8a8c558c3d"
TRACE_IMAGE = "a13cfbe40de2c759463c1a39d026eefd5e4b6ccfb6daaf2c54ca5f8ad4e751e2"
ABI = {
    "hy4_reuse_positions": "selected:*i32 map:*i32 past:i32 first_query:i32 count:i32 capacity:i32 row_stride:i32",
    "hy4_reuse_project": "old:*bf16 pages:*i32 staged:*bf16 weights:*bf16 map:*i32 expanded:*bf16 past:i32 context:i32 page_stride:i32 capacity:i32 head_start:i32",
    "hy4_reuse_consume": "query:*bf16 old:*bf16 pages:*i32 staged:*bf16 map:*i32 expanded:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 context:i32 page_stride:i32 capacity:i32 row_stride:i32 first_query:i32 head_start:i32 heads:i32",
}


def signatures(trace):
    values = ABI.copy()
    if trace:
        values["hy4_reuse_consume"] += " scaled:*bf16 probability:*bf16 ungated:*bf16 sigmoid:*bf16"
    return values


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(out, nvcc, *, trace=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        image = Path(tmp) / "reuse.cubin"
        command = [nvcc, "-std=c++17", "-O3", "-arch=sm_80", "-Xptxas=-v", "--cubin"]
        if trace:
            command.append("-DHY4_REUSE_TRACE")
        proc = subprocess.run([*command, str(Path(__file__).with_name("reuse_kv.cu")), "-o", str(image)],
                              capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout)
        stats = parse_ptxas_v(proc.stderr)
        verify_ptxas(stats, expected_names=ABI, max_smem_bytes=48*1024)
        explicit = set(re.findall(r"Function properties for (\w+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", proc.stderr))
        if explicit != set(ABI):
            raise ValueError("missing explicit zero-stack/spill record from ptxas")
        digest = sha(image)
        filename = f"reuse-kv-{digest[:16]}.cubin"
        entries = []
        for name, signature in signatures(trace).items():
            args = [dict(zip(("name", "type"), field.split(":"), strict=True)) for field in signature.split()]
            entries.append(dict(name=name, entry_symbol=name, cubin=filename, sha256=digest, num_warps=4,
                                shared_memory_bytes=0, hidden_arguments=[], grid="(M,B,N)", arguments=args, ptxas=stats[name]))
        manifest = dict(format="sm80-cuda-kernels/v1", target=dict(backend="cuda", architecture=80, warp_size=32), kernels=entries)
        path = Path(tmp) / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2)+"\n")
        image.replace(out/filename)
        path.replace(out/"manifest.json")
        (out/"build.ptxas.log").write_text(proc.stderr)
    return manifest


def audit(directory, nvcc, trace):
    from tools.build_hy4_kernels import audit as audit_image
    dump = str(Path(shutil.which(nvcc) or nvcc).resolve().with_name("cuobjdump"))
    report = audit_image(directory, dump)
    entries = json.loads((directory/"manifest.json").read_text())["kernels"]
    sections = re.split(r"(?m)^\.nv\.info\.(\w+)\s*$", subprocess.check_output(
        [dump, "--dump-elf", str(directory/entries[0]["cubin"])], text=True))
    sections = dict(zip(sections[1::2], sections[2::2], strict=True))
    for entry in entries:
        name = entry["name"]
        records = re.findall(r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)", sections[name])
        actual = sorted(tuple(int(i, 16) for i in r) for r in records)
        expected, offset = [], 0
        for idx, arg in enumerate(signatures(trace)[name].split()):
            width = 8 if ":*" in arg else 4
            offset = (offset+width-1)//width*width
            expected.append((idx, offset, width))
            offset += width
        if actual != expected:
            raise ValueError(f"assembled parameter layout differs for {name}")
        report["entries"][name].update(checked_abi_parameters=len(actual), static_shared_bytes=entry["ptxas"]["smem_bytes"])
    return report
