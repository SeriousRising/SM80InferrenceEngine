"""Build the independent strict-Q1 release or its stage-trace image, entirely offline."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

ABI = {
    "hy4_direct_q1_scores": "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 absolute_query:i32 output_groups:i32 page_stride_groups:i32",
    "hy4_direct_q1_attention": "query:*bf16 gathered:*bf16 expanded_kv:*bf16 groups:*i32 sinks:*fp32 gate:*bf16 output:*bf16 visible:i32 context_rows:i32",
}


def abi(trace):
    return {name: args + ((" raw_dots:*fp32" if name.endswith("scores") else
          " scaled:*bf16 probability:*bf16 ungated:*bf16 sigmoid:*bf16") if trace else "") for name, args in ABI.items()}


def build(out, nvcc, *, trace=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        image = Path(tmp)/"direct.cubin"
        cmd = [nvcc, *(["-DHY4_DIRECT_TRACE"] if trace else []), "-std=c++17", "-O3", "-arch=sm_80",
               "-Xptxas=-v", "--cubin", str(Path(__file__).with_name("direct_q1.cu")), "-o", str(image)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout+proc.stderr)
        stats = parse_ptxas_v(proc.stderr)
        verify_ptxas(stats, expected_names=ABI, max_smem_bytes=48*1024)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        filename = f"direct-q1-{digest[:16]}.cubin"
        entries = []
        for name, signature in abi(trace).items():
            args = [dict(zip(("name","type"), field.split(":"), strict=True)) for field in signature.split()]
            entries.append(dict(name=name, entry_symbol=name, cubin=filename, sha256=digest, num_warps=4,
                                shared_memory_bytes=0, hidden_arguments=[], grid="(M,B,N)", arguments=args, ptxas=stats[name]))
        m = dict(format="sm80-cuda-kernels/v1",target=dict(backend="cuda",architecture=80,warp_size=32),kernels=entries)
        manifest = Path(tmp)/"manifest.json"
        manifest.write_text(json.dumps(m,indent=2)+"\n")
        image.replace(out/filename)
        manifest.replace(out/"manifest.json")
    return m


def audit(directory, nvcc, trace):
    import re
    import shutil
    from tools.build_hy4_kernels import audit as audit_pack
    cc=Path(shutil.which(nvcc) or nvcc).resolve()
    dump=str(cc.with_name("cuobjdump"))
    result=audit_pack(directory,dump)
    m=json.loads((directory/"manifest.json").read_text())
    image=directory/m["kernels"][0]["cubin"]
    raw=subprocess.check_output([dump,"--dump-elf",str(image)],text=True)
    parts=re.split(r"(?m)^\.nv\.info\.(\w+)\s*$",raw)
    sections=dict(zip(parts[1::2],parts[2::2],strict=True))
    for name,signature in abi(trace).items():
        fields=re.findall(r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)",sections[name])
        actual=sorted(tuple(int(x,16) for x in row) for row in fields)
        expected=[]; offset=0
        for i,arg in enumerate(signature.split()):
            size=8 if ":*" in arg else 4
            offset=(offset+size-1)//size*size
            expected.append((i,offset,size));offset+=size
        if actual!=expected:raise ValueError("assembled argument order differs for "+name)
        result["entries"][name]["checked_abi_parameters"]=len(expected)
    return result
