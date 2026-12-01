#!/usr/bin/env python3
"""Create the relocatable physical replay from the frozen CPU evidence and compiled cubins."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT/".local/hillclimb-hy4"


def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def make(out):
    sys.path.insert(0,str(ROOT))
    # The generic offline resource auditor imports the project's pack builders.
    # Ship their actual Python import closure so the optional rebuild works too.
    from tools import build_hy4_kernels, test_hy4_mla_device
    deps = {Path(m.__file__).resolve() for m in sys.modules.values()
            if getattr(m,"__file__",None) and str(m.__file__).endswith(".py")}
    deps = {p for p in deps if p.is_relative_to(ROOT/"tools") or p.is_relative_to(ROOT/"kernels")}
    deps.update(ROOT/"tools"/(name+".py") for name in (
        "test_hy4_prefill","test_hy4_mla_reference","hy4_reference_target","hy4_reference_weights",
        "hy4_reference_identity","reference_layer0"))
    src = ROOT/"kernels/hy4_prefill_cuda"
    deps.update(p for p in src.iterdir() if p.is_file())
    deps.update(ROOT/"kernels/hy4_mla_cuda"/n for n in ("fidelity.cuh","hy4.cuh","LICENSE-SLEEF.txt"))
    work = out.parent
    cpu = json.loads((work/"cpu.json").read_text())
    audit = json.loads((work/"audit.json").read_text())
    if not cpu["passed"] or not audit["passed"] or sha(work/"fixture.npz")!=cpu["fixture_sha256"]:
        raise ValueError("complete CPU and cubin audit receipts must match the frozen fixture")
    with tempfile.TemporaryDirectory(dir=work) as temp:
        top = Path(temp)/"hy4-prefill-w8"
        for p in deps:
            copy(p,top/p.relative_to(ROOT))
        for srcdir,dstdir in ((work/"pack","candidate"),(work/"pack/trace-original","candidate/trace-original"),
                (work/"pack/trace-faithful","candidate/trace-faithful"),
                (PRIVATE/"native-packs-12.9/prefill","original"),(PRIVATE/"native-packs-12.9/mla","mla")):
            manifest = srcdir/"manifest.json"
            copy(manifest,top/"packs"/dstdir/"manifest.json")
            for entry in json.loads(manifest.read_text())["kernels"]:
                file = srcdir/entry["cubin"]
                if sha(file)!=entry["sha256"]:
                    raise ValueError("unexpected cubin digest")
                copy(file,top/"packs"/dstdir/file.name)
        for src_path,dest in ((work/"fixture.npz","fixture.npz"),(work/"cpu.json","cpu.json"),
                (work/"audit.json","audit.json"),(PRIVATE/"prefill/fixture.npz","v1/fixture.npz"),
                (PRIVATE/"prefill/audit.json","v1/audit.json"),(PRIVATE/"prefill/cpu.json","v1/cpu.json"),
                (PRIVATE/"parity-20261201T224043Z/tiled-prefill.json","v1/device.json"),
                (ROOT/".local/hy4-reference/production-bf16.safetensors","reference/bos.safetensors"),
                (ROOT/".local/hy4-reference/production-bf16-repeated.safetensors","reference/short.safetensors")):
            copy(src_path,top/dest)
        script = top/"run-device.sh"
        script.write_text(f'''#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${{PYTHON:-python3}}" -I "$here/tools/test_hy4_prefill.py" --faithful --execute \\
  --device "${{1:-0}}" --pack "$here/packs/candidate" --original-pack "$here/packs/original" \\
  --mla-pack "$here/packs/mla" --fixture "$here/fixture.npz" \\
  --fixture-sha256 {cpu['fixture_sha256']} --baseline-receipt "$here/v1/device.json" \\
  --json "${{2:-$here/device.json}}"
''')
        script.chmod(0o755)
        cpu_script = top/"run-cpu.sh"
        cpu_script.write_text('''#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${HY4_CHECKPOINT:?set HY4_CHECKPOINT to the pinned local checkpoint}"
export USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
exec "${PYTHON:-python3}" -I "$here/tools/test_hy4_prefill.py" --faithful --cpu \\
  --checkpoint "$HY4_CHECKPOINT" --reference "$here/reference/bos.safetensors" \\
  --short-reference "$here/reference/short.safetensors" --baseline-fixture "$here/v1/fixture.npz" \\
  --baseline-receipt "$here/v1/device.json" --fixture "$here/rebuilt-fixture.npz" --json "$here/rebuilt-cpu.json"
''')
        cpu_script.chmod(0o755)
        files = sorted(p for p in top.rglob("*") if p.is_file())
        (top/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(top)}\n" for p in files))
        staging = Path(temp)/"bundle.tar"
        subprocess.run(["tar","--sort=name","--mtime=@0","--owner=0","--group=0","--numeric-owner","-cf",
                        str(staging),"-C",str(Path(temp)),top.name],check=True)
        staging.replace(out)
    (out.parent/(out.name+".sha256")).write_text(f"{sha(out)}  {out.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=PRIVATE/"prefill-faithful/hy4-prefill-w8.tar")
    make(parser.parse_args().out.resolve())
