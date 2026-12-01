"""Offline builder and image checks for the optional native Hy4 prefill pack."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

SOURCE = Path(__file__).with_name("prefill.cu")
ABI = {
    "hy4_prefill_index_scores": ("(ceil(Q/4),ceil(G/16),1)",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past:i32 rows:i32 groups:i32 page_stride_groups:i32"),
    "hy4_prefill_swa": ("(ceil(Q/16),64,1)",
        "query:*bf16 old:*bf16 staged:*bf16 kv_b:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 past:i32 rows:i32"),
    "hy4_prefill_dsa": ("(ceil(Q/16),32,1)",
        "query:*bf16 old:*bf16 pages:*i32 staged:*bf16 selected:*i32 kv_b:*bf16 sinks:*fp32 "
        "gate:*bf16 output:*bf16 past:i32 rows:i32 page_stride_rows:i32"),
}


def abi(trace=False):
    if not trace:
        return ABI
    return {name: (grid, signature + (" raw_dots:*fp32" if name.endswith("scores") else
            " expansion:*bf16 scaled:*bf16 probability:*bf16 ungated:*bf16 sigmoid_out:*bf16"))
            for name, (grid, signature) in ABI.items()}


def build(out, nvcc, *, faithful=False, trace=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        image = Path(directory) / "prefill.cubin"
        flags = (["-DHY4_PREFILL_FAITHFUL"] if faithful else []) + (["-DHY4_PREFILL_TRACE"] if trace else [])
        proc = subprocess.run([nvcc, *flags, "-std=c++17", "-O3", "-arch=sm_80", "-Xptxas=-v", "--cubin",
                               str(SOURCE), "-o", str(image)], text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        stats = parse_ptxas_v(proc.stderr)
        if set(stats) != set(ABI):
            raise ValueError(f"unexpected prefill symbols {set(stats) ^ set(ABI)}")
        verify_ptxas(stats, expected_names=ABI, max_smem_bytes=48 * 1024)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        name = f"prefill-{digest[:16]}.cubin"
        entries = []
        for symbol, (grid, signature) in abi(trace).items():
            args = [dict(zip(("name", "type"), arg.split(":"), strict=True)) for arg in signature.split()]
            entries.append(dict(name=symbol, entry_symbol=symbol, cubin=name, sha256=digest,
                                num_warps=4, shared_memory_bytes=0, hidden_arguments=[],
                                grid="(M,B,N)", logical_grid=grid, arguments=args, ptxas=stats[symbol]))
        manifest = dict(format="sm80-cuda-kernels/v1", target=dict(backend="cuda", architecture=80,
                        warp_size=32), kernels=entries)
        receipt = Path(directory) / "manifest.json"
        receipt.write_text(json.dumps(manifest, indent=2) + "\n")
        image.replace(out / name)
        receipt.replace(out / "manifest.json")
    return manifest


def audit(out, nvcc, *, trace=False):
    from tools.build_hy4_kernels import audit as audit_pack

    compiler = Path(shutil.which(nvcc) or nvcc).resolve()
    environment = dict(os.environ, PATH=str(compiler.parent) + os.pathsep + os.environ["PATH"])
    dump = shutil.which("cuobjdump", path=environment["PATH"])
    if not dump:
        raise ValueError("prefill image audit requires cuobjdump")
    result = audit_pack(out, dump)
    manifest = json.loads((out / "manifest.json").read_text())
    image = out / manifest["kernels"][0]["cubin"]
    sass = subprocess.check_output([dump, "--dump-sass", str(image)], env=environment, text=True)
    sections = re.split(r"Function\s*:\s*(\w+)", sass)
    counts = {symbol: len(re.findall(r"\bHMMA\.16816\.F32\.BF16\b", body))
              for symbol, body in zip(sections[1::2], sections[2::2], strict=True)}
    if set(counts) != set(ABI) or not all(counts.values()):
        raise ValueError(f"expected native BF16 Tensor Core instructions in each entry, got {counts}")
    elf = subprocess.check_output([dump, "--dump-elf", str(image)], env=environment, text=True)
    sections = re.split(r"(?m)^\.nv\.info\.(\w+)\s*$", elf)
    parameters = dict(zip(sections[1::2], sections[2::2], strict=True))
    for symbol, count in counts.items():
        fields = re.findall(r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)",
                            parameters[symbol])
        actual = sorted(tuple(int(part, 16) for part in field) for field in fields)
        offset = 0
        widths = []
        for i, field in enumerate(abi(trace)[symbol][1].split()):
            size = 8 if field.split(":")[1].startswith("*") else 4
            offset = (offset + size - 1) // size * size
            widths.append((i, offset, size))
            offset += size
        if actual != widths:
            raise ValueError(f"{symbol} assembled parameter offsets or widths differ from the driver ABI")
        result["entries"][symbol]["checked_parameter_count"] = len(widths)
        result["entries"][symbol]["sass_bf16_hmma_sites"] = count
        result["entries"][symbol]["static_shared_bytes"] = next(
            entry["ptxas"]["smem_bytes"] for entry in manifest["kernels"] if entry["name"] == symbol)
    return result
