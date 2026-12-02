#!/usr/bin/env python3
"""Seal the independently runnable KV-reuse component gate and its frozen control evidence."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from kernels.hy4_prefill_cuda.direct_bundle import copy_pack
from kernels.hy4_prefill_cuda.reuse_cpu import DENSE_FIXTURE
from kernels.hy4_prefill_cuda.reuse_gate import authenticate
from kernels.hy4_prefill_cuda.reuse_pack import PACK, RELEASE_IMAGE, RELEASE_MANIFEST, TRACE_IMAGE, TRACE_MANIFEST, sha
from kernels.hy4_prefill_cuda.w9 import FIXTURE, IMAGE, MANIFEST, MLA

PRIVATE = ROOT/".local/hillclimb-hy4"
HISTORY = {
    "parity-20261201T224043Z/tiled-prefill.json":"d9b8b616a9b669baf6efcc8b3f6149e1c5cb32959217fd962095235f9b154f3d",
    "parity-20261201T230727Z/prefill-faithful-device.json":"92a78e7a568c92083fd880ebd0feefd23afed2e360299ec8701e2d54c6035b70",
    "parity-20261201T232949Z/tiled-events-multirow.json":"81c21ac33c921a4a52f162ccace20775257572f2eeb8f8c8f59e771fb236a364",
}


def runner(path, device):
    command = '--execute --device "${GPU_ORDINAL:-0}" --warmup 1 --repeat 3' if device else "--cpu"
    preamble = "timeout -k 10s 900s " if device else ""
    path.write_text(f"""#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bundle=$1
out=$2
shift 2
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-4}}"
exec {preamble}"${{PYTHON:-python3}}" -I "$here/tools/test_hy4_reuse_prefill.py" {command} --bundle "$bundle" --dense "$here/dense.npz" --pack-root "$here/packs" --json "$out" "$@"
""")
    path.chmod(0o755)


def make(args):
    work = args.work
    cpu = json.loads((work/"final-cpu.json").read_text())
    audit = json.loads((work/"final-audit.json").read_text())
    if not (cpu["passed"] and audit["passed"] and len(cpu["cases"])==13 and cpu["maximum_context_map_only"]):
        raise ValueError("all 13 cases, million-token geometry and the assembled audit are required")
    if sha(args.w8/"fixture.npz") != FIXTURE or sha(args.dense)!=DENSE_FIXTURE:
        raise ValueError("incorrect frozen numerical inputs")
    if (cpu["fixture_sha256"],cpu["dense_fixture_sha256"])!=(FIXTURE,DENSE_FIXTURE):
        raise ValueError("CPU receipt belongs to different fixtures")
    for name, manifest, image in ((PACK,RELEASE_MANIFEST,RELEASE_IMAGE),("trace",TRACE_MANIFEST,TRACE_IMAGE)):
        authenticate(work/"rebuilt"/name,manifest,image)
        if audit["images"][name]["manifest_sha256"]!=manifest:
            raise ValueError("offline audit belongs to a different pack")
    authenticate(args.w8/"packs/candidate",MANIFEST,IMAGE)
    authenticate(args.w8/"packs/mla",MLA)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        top = Path(temp)/"hy4-reuse-kv"
        top.mkdir()
        for directory in ("tools","kernels"):
            shutil.copytree(args.w8/directory,top/directory,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        src = ROOT/"kernels/hy4_prefill_cuda"
        for path in (*src.glob("reuse*"),src/"w9.py"):
            if path.name != "reuse_bundle.py": shutil.copyfile(path,top/"kernels/hy4_prefill_cuda"/path.name)
        shutil.copyfile(ROOT/"tools/test_hy4_reuse_prefill.py",top/"tools/test_hy4_reuse_prefill.py")
        shutil.copyfile(args.dense,top/"dense.npz")
        for f in ("final-cpu.json","final-audit.json"):
            shutil.copyfile(work/f,top/f)
        for name in (PACK,"trace"):
            source = work/"rebuilt"/name
            copy_pack(source,top/"packs"/name)
            # The raw log stays beside the compiler output. Strip only elapsed build time for portable sums.
            text = re.sub(r"(?m)^ptxas info\s+: Compile time = .*\n","",(source/"build.ptxas.log").read_text())
            (top/"packs"/name/"resources.ptxas.log").write_text(text)
        controls = top/"controls"
        controls.mkdir()
        for file, pin in HISTORY.items():
            original = PRIVATE/file
            if sha(original)!=pin: raise ValueError(f"bad original evidence: {original}")
            shutil.copyfile(original,controls/original.name)
        runner(top/"run-device.sh",True)
        runner(top/"run-cpu.sh",False)
        files = sorted(f for f in top.rglob("*") if f.is_file())
        (top/"SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(top)}\n" for f in files))
        tar = work/"hy4-reuse-kv.tar"
        staged = Path(temp)/tar.name
        subprocess.run(["tar","--sort=name","--mtime=@0","--owner=0","--group=0","--numeric-owner",
                        "-cf",str(staged.resolve()),top.name],cwd=temp,check=True)
        staged.replace(tar)
    return dict(name=tar.name,bytes=tar.stat().st_size,sha256=sha(tar),w8_fixture=FIXTURE,
                dense_fixture=DENSE_FIXTURE,release_manifest=RELEASE_MANIFEST,release_image=RELEASE_IMAGE)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=PRIVATE/"reuse-prefill")
    parser.add_argument("--w8",type=Path,default=PRIVATE/"prefill-faithful/unpacked/hy4-prefill-w8")
    parser.add_argument("--dense",type=Path,default=PRIVATE/"mla-dense/fixture.npz")
    print(json.dumps(make(parser.parse_args()),indent=2))
