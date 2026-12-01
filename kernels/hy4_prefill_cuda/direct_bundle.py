#!/usr/bin/env python3
"""Package the isolated gate against the existing W8 operand bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/".local/hillclimb-hy4/direct-q1"
W8=ROOT/".local/hillclimb-hy4/prefill-faithful/unpacked/hy4-prefill-w8"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def copy_pack(src,dst):
    m=src/"manifest.json";dst.mkdir(parents=True)
    shutil.copyfile(m,dst/m.name)
    for e in json.loads(m.read_text())["kernels"]:
        p=src/e["cubin"]
        if sha(p)!=e["sha256"]:raise ValueError(p.name+" pack digest")
        shutil.copyfile(p,dst/p.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK);p.add_argument("--w8",type=Path,default=W8)
    p.add_argument("--mla-fidelity",type=Path,default=ROOT/".local/hy4-resident/packs-39b4a91e3dd6d119/mla_fidelity")
    args=p.parse_args()
    work=args.work;cpu=json.loads((work/"cpu.json").read_text())
    if not cpu["passed"] or not json.loads((work/"audit.json").read_text())["passed"] or sha(work/"direct.npz")!=cpu["fixture_sha256"]:
        raise ValueError("verified CPU and offline build receipts required")
    with tempfile.TemporaryDirectory(dir=work) as temp:
        dst=Path(temp)/"hy4-direct-q1";dst.mkdir()
        for d in ("tools","kernels"):
            shutil.copytree(args.w8/d,dst/d,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        src=ROOT/"kernels/hy4_prefill_cuda"
        for file in (*src.glob("direct*"),src/"w9.py",src/"trained.py"):
            shutil.copyfile(file,dst/"kernels/hy4_prefill_cuda"/file.name)
        shutil.copyfile(ROOT/"tools/test_hy4_direct_q1.py",dst/"tools/test_hy4_direct_q1.py")
        for f in ("cpu.json","direct.npz","audit.json"):
            shutil.copyfile(work/f,dst/f)
        for srcdir,name in ((work/"direct_q1","direct_q1"),(work/"trace","trace"),(args.mla_fidelity,"mla_fidelity")):
            copy_pack(srcdir,dst/"packs"/name)
        script=dst/"run-device.sh"
        script.write_text("""#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bundle=$1
out=$2
shift 2
exec timeout -k 10s 300s "${PYTHON:-python3}" -I "$here/tools/test_hy4_direct_q1.py" --execute --bundle "$bundle" --fixture "$here/direct.npz" --fixture-sha256 HASH --pack-root "$here/packs" --mla-fidelity "$here/packs/mla_fidelity" --device "${GPU_ORDINAL:-0}" --warmup 1 --repeat 3 --json "$out" "$@"
""".replace("HASH",cpu["fixture_sha256"]));script.chmod(0o755)
        files=sorted(p for p in dst.rglob("*") if p.is_file())
        (dst/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(dst)}\n" for p in files))
        tar=work/"hy4-direct-q1.tar"
        subprocess.run(["tar","--sort=name","--mtime=@0","--owner=0","--group=0","--numeric-owner","-cf",str(tar.resolve()),dst.name],cwd=temp,check=True)
        print(json.dumps(dict(file=str(tar),bytes=tar.stat().st_size,sha256=sha(tar),fixture_sha256=cpu["fixture_sha256"]),indent=2))

if __name__=="__main__":main()
