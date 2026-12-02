"""Build and replay the isolated Hy4 W12 project32 experiment."""
import ctypes as C
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas
from .faithful_suite import read_group
from .fixture import digest
from .reuse_cpu import Cpu, DENSE_FIXTURE, run_case
from .reuse_pack import ABI, sha
from .w9 import FIXTURE

SYMBOL = "hy4_reuse_project32_v1"
PACK = "prefill_reuse_project32_v1"
CONTROL = "hy4_reuse_project"
SIGNATURE = ABI[CONTROL]
MIN_CAPACITY = 64
CASE_COUNT = 13
IMAGE = "4c1868e9cf3b452aeab35747e8a9836566a046553702474e5c566cafe2d47873"
MANIFEST = "fd4e252e9237a829654dffc70def3b8d5cb3539b072c567855120758921faa64"
TARGET = dict(backend="cuda", architecture=80, warp_size=32)
W32, W16 = 32, 16
LATENT, CHANNELS, CHANNEL_TILES = 512, 448, 7


def ceildiv(n, d):
    return (n+d-1)//d


def projection_op(op):
    symbol, (_, heads, channels), args = op
    if symbol == CONTROL and args[-2] >= MIN_CAPACITY:
        return SYMBOL, (ceildiv(args[-2],W32),heads,channels), args
    return op


def work(*, used, capacity, heads, context, candidate):
    if not (0 < used <= capacity and 0 < heads and context >= used):
        raise ValueError("invalid projection work dimensions")
    wide = candidate and capacity >= MIN_CAPACITY
    blocks16, blocks32 = ceildiv(used,W16), 0
    if wide:
        blocks32, tail = divmod(used,W32)
        blocks32 += tail > W16
        blocks16 = int(0 < tail <= W16)
    heads_channels = heads * CHANNELS
    bos = context == 1
    return dict(
        active_ctas=(blocks16+blocks32)*heads*CHANNEL_TILES,
        launched_ctas=ceildiv(capacity,W32 if wide else W16)*heads*CHANNEL_TILES,
        active_ctas_32=blocks32*heads*CHANNEL_TILES,
        active_ctas_16=blocks16*heads*CHANNEL_TILES if not bos else 0,
        bos_ctas=heads*CHANNEL_TILES if bos else 0,
        active_projection_flops=2*used*heads_channels*LATENT,
        issued_projection_flops=2*(1 if bos else blocks16*W16+blocks32*W32)*heads_channels*LATENT,
        bos_reduction_adds=15*heads_channels if bos else 0,
        weight_payload_bytes=2*(blocks16+blocks32)*heads_channels*LATENT,
        latent_payload_bytes=2*used*heads*LATENT*(CHANNELS if bos else CHANNEL_TILES),
        output_payload_bytes=2*used*heads_channels,
    )


def arguments():
    return [dict(zip(("name","type"),field.split(":"),strict=True)) for field in SIGNATURE.split()]


def pack_manifest(digest, stats, *, symbol=SYMBOL, stem="project32-v1", tile=W32):
    entry = dict(name=symbol, entry_symbol=symbol, cubin=f"{stem}-{digest[:16]}.cubin",
                 sha256=digest, num_warps=4, shared_memory_bytes=0, hidden_arguments=[],
                 grid=f"(ceil(capacity/{tile}), stripe_heads, 7)", arguments=arguments(), ptxas=stats)
    return dict(format="sm80-cuda-kernels/v1", target=TARGET, kernels=[entry])


def build(directory, nvcc, *, symbol=SYMBOL, source=None, manifest_for=pack_manifest,
          image_pin=IMAGE, manifest_pin=MANIFEST):
    from tools.build_hy4_kernels import image_resources

    directory.mkdir(parents=True,exist_ok=True)
    nvcc = Path(shutil.which(nvcc) or nvcc).resolve()
    dump = nvcc.with_name("cuobjdump")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        image = Path(tmp)/"project32.cubin"
        src = source or Path(__file__).with_suffix(".cu")
        proc = subprocess.run([nvcc,"-std=c++17","-O3","-arch=sm_80","-Xptxas=-v","--cubin",
                               src,"-o",image],capture_output=True,text=True,check=True)
        stats = parse_ptxas_v(proc.stderr)
        verify_ptxas(stats,expected_names={symbol},max_smem_bytes=48*1024)
        if not re.search(rf"Function properties for {symbol}\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",proc.stderr):
            raise ValueError("missing explicit zero-stack/spill resource record")
        digest, resources = image_resources(image,dump)
        if set(resources) != {symbol} or (resources[symbol]["REG"],resources[symbol]["SHARED"]) != (
                stats[symbol]["registers"],stats[symbol]["smem_bytes"]):
            raise ValueError("assembled and reported projection resources differ")
        elf = subprocess.check_output([dump,"--dump-elf",image],text=True)
        section = re.split(r"(?m)^\.nv\.info\.\w+\s*$",elf.split(f"\n.nv.info.{symbol}\n",1)[1],1)[0]
        parameters = re.findall(r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)",section)
        actual = sorted(tuple(int(field,16) for field in p) for p in parameters)
        widths = [8 if arg["type"].startswith("*") else 4 for arg in arguments()]
        expected = [(i,sum(widths[:i]),width) for i,width in enumerate(widths)]
        if actual != expected:
            raise ValueError("assembled projection parameters differ from W12")
        manifest = manifest_for(digest,stats[symbol])
        staged = Path(tmp)/"manifest.json"
        staged.write_text(json.dumps(manifest,indent=2)+"\n")
        manifest_sha = sha(staged)
        if (digest,manifest_sha) != (image_pin,manifest_pin):
            raise ValueError(f"unexpected projection image/manifest: {digest} {manifest_sha}")
        image.replace(directory/manifest["kernels"][0]["cubin"])
        staged.replace(directory/"manifest.json")
        (directory/"build.ptxas.log").write_text(proc.stderr)
    return dict(passed=True, device_executed=False, image_sha256=digest, manifest_sha256=manifest_sha,
                resource_usage=resources[symbol], abi_parameters=actual)


def authenticate(directory, *, image_pin=IMAGE, manifest_pin=MANIFEST, manifest_for=pack_manifest):
    manifest = directory/"manifest.json"
    if sha(manifest) != manifest_pin:
        raise ValueError("incorrect projection candidate manifest")
    release = json.loads(manifest.read_text())
    entry, = release["kernels"]
    if release != manifest_for(image_pin,entry["ptxas"]) or sha(directory/entry["cubin"]) != image_pin:
        raise ValueError("incorrect projection candidate image or ABI")
    return entry


def fixtures(bundle, dense, selected=()):
    cases = set()
    for path, pin in ((bundle/"fixture.npz",FIXTURE),(dense,DENSE_FIXTURE)):
        if sha(path) != pin:
            raise ValueError(f"incorrect fixture digest: {path}")
        with np.load(path,allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            for name, expected in meta["payload_sha256"].items():
                if selected and name not in selected:
                    continue
                if name in cases:
                    raise ValueError(f"duplicate case: {name}")
                operands = read_group(archive,name+"/operands/")
                stages = read_group(archive,name+"/stages/")
                if (digest(operands),digest(stages)) != (expected,meta["stage_sha256"][name]):
                    raise ValueError(f"incorrect operand/stage digest: {name}")
                cases.add(name)
                yield name, operands, stages
    if (selected and cases != set(selected)) or (not selected and len(cases) != CASE_COUNT):
        raise ValueError(f"unexpected fixture cases: {sorted(cases)}")


class Host(Cpu):
    def __init__(self, tmp, source=None):
        super().__init__(tmp)
        src = source or Path(__file__).with_name("reuse_project32_v1_host.cpp")
        lib = Path(tmp)/"project32.so"
        subprocess.run(["c++","-std=c++17","-O3","-march=native","-fopenmp","-ffp-contract=off",
                        "-fPIC","-shared",src,"-o",lib],check=True)
        self.project_lib = C.CDLL(str(lib))
        self.project_fn = self.project_lib.project32_host
        self.project_fn.argtypes = [C.c_int]*2+[C.c_void_p]*3
        self.project_fn.restype = None
        self.geometries = iter(())

    def project(self, used, heads, gathered, transposed, expanded):
        self.project_fn(used,heads,*(a.ctypes.data for a in (gathered,transposed,expanded)))

    def call(self, symbol, dims, *values):
        if symbol == "project_compact":
            _, used, heads = dims
            cap = next(self.geometries)
            if cap >= MIN_CAPACITY:
                gathered, _, transposed, expanded = values
                self.project(used,heads,gathered,transposed,expanded)
                return
        super().call(symbol,dims,*values)


def cpu(bundle, dense, selected, *, host_for=Host, candidate="project32", candidate_uses_wide_ctas=True):
    from .reuse_geometry import batches, maximum_context

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        host = host_for(tmp)
        for name, a, stages in fixtures(bundle,dense,selected):
            rows, heads, _ = a["q"].shape
            context = len(a["kv"])
            host.geometries = (cap for _,_,cap,_,stripe in batches(context-rows,rows,heads)
                               for _ in range(0,heads,stripe))
            result = run_case(host,a,stages)
            if next(host.geometries,None) is not None:
                raise ValueError(f"host replay skipped a projection stripe: {name}")
            # Replace W8-vs-W12 work emitted by the reused numerical comparator.
            result.pop("work")
            for batch in result["batches"]:
                for label, wide in (("release16",False),(candidate,candidate_uses_wide_ctas)):
                    batch[label] = work(used=batch["union_slots"],capacity=batch["capacity"],
                                        heads=heads,context=context,candidate=wide)
            results[name] = result
            print(name,result["passed"],flush=True)
    return dict(format=f"hy4-reuse-{candidate}-host/v1",device_executed=False,
                fixture_sha256=[FIXTURE,DENSE_FIXTURE],passed=all(v["passed"] for v in results.values()),
                maximum_context_map_only=maximum_context(),cases=results)
