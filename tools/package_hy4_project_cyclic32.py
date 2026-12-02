"""Build an offline, relocatable cyclic32 replay from the archived W18/W22 assets."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.hy4_prefill_cuda.reuse_project32_v1 import build, pack_manifest
from kernels.hy4_prefill_cuda.reuse_project_cyclic32 import (
    CUBINS, CYCLIC, W12, W18, W22_PROBE, W22_RECEIPT, digest, require_pin,
)

MANIFEST = "0e46577ff789982a68744eb426671bc99a6158e14b117d5e070f75c42b67f00e"
PACK = partial(pack_manifest, symbol=CYCLIC, stem="cyclic32")
RUNTIME = (
    "kernels/__init__.py",
    "kernels/hy4_mla_cuda/pack.py",
    "kernels/hy4_ordered_bf16_cuda/driver.py",
    "tools/_cuda_test_common.py",
    "tools/test_hy4_mla_device.py",
    "tools/test_hy4_mla_reference.py",
    *("kernels/hy4_prefill_cuda/" + p + ".py" for p in (
        "device_gate", "faithful_suite", "fixture", "pack", "reuse_cpu", "reuse_gate",
        "reuse_geometry", "reuse_pack", "reuse_project32_v1", "reuse_project32_v1_device",
        "reuse_project_cyclic32", "reuse_project_slab32_v1", "w9",
    )),
)


def manifest_for(image, stats):
    manifest = PACK(image, stats)
    manifest["kernels"][0]["grid"] = "(min(192,ceil(capacity/32)), stripe_heads, 7)"
    return manifest


def compiled(out, nvcc):
    source = ROOT / "kernels/hy4_prefill_cuda/reuse_project_cyclic32.cu"
    build_dir = out.parent / (out.name + "-build")
    audit = build(build_dir, nvcc, symbol=CYCLIC, source=source,
                  manifest_for=manifest_for, image_pin=CUBINS[CYCLIC][1], manifest_pin=MANIFEST)
    image = build_dir / f"cyclic32-{audit['image_sha256'][:16]}.cubin"
    dump = nvcc.with_name("cuobjdump")
    sass = subprocess.check_output([dump, "--dump-sass", image], text=True)
    ops = {op: len(re.findall(rf"\b{op}\b", sass))
           for op in ("FMUL", "FADD", "F2FP", "FFMA", "LDL", "STL")}
    if ops != dict(FMUL=64, FADD=64, F2FP=16, FFMA=0, LDL=0, STL=0):
        raise ValueError(f"unexpected compiled arithmetic or local traffic: {ops}")
    version = subprocess.check_output([nvcc, "--version"], text=True).splitlines()[-2:]
    (out / "assembly.json").write_text(json.dumps(dict(**audit, nvcc=version, sass=ops), indent=2)+"\n")
    shutil.copyfile(build_dir / "manifest.json", out / "candidate-manifest.json")
    shutil.copyfile(image, out / CUBINS[CYCLIC][0])


def copy(source, out, name, pin):
    target = out / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(require_pin(source, pin), target)


def stage(controller, out):
    local = controller / ".local"
    hill = local / "hillclimb-hy4"
    w18 = hill / "project-slab32-v1/relocated/hy4-project-slab32-v1"
    long = local / "window/w22-qualification-vm3/payload/long"
    w8 = hill / "prefill-faithful/unpacked/hy4-prefill-w8"
    for arm, source in {
        W12: long / "bundle/packs/prefill_reuse_kv/reuse-kv-ec13198315983a67.cubin",
        W18: w18 / "packs/prefill_reuse_project_slab32_v1/project-slab32-v1-e08cce069daccb4a.cubin",
    }.items():
        copy(source, out, *CUBINS[arm])
    pins = {
        "w22/source/kernels/hy4_ordered_bf16_cuda/driver.py":
            (long / "source/kernels/hy4_ordered_bf16_cuda/driver.py",
             "2e022dcdbbc331ebc0bc7c47ad3ce1f9111b132ac414e01a2f5be493aa455a9f"),
        "w22/source/kernels/hy4_prefill_cuda/reuse_geometry.py":
            (long / "source/kernels/hy4_prefill_cuda/reuse_geometry.py",
             "b2518b26708da99f86c8f6112976323aa9742aec8d6ceb5f31c0fcae6922186a"),
        "w22/component_probe.py": (long / "component_probe.py", W22_PROBE),
        "w22/roster.py": (long.parent / "roster.py",
                          "527db2e830a83f3ceb910e4553a8341019ee7e6cf2faa906469c39596627202c"),
        "w22.json": (hill / "w22-component-evidence/long-components.json", W22_RECEIPT),
        "w8/fixture.npz": (w8 / "fixture.npz", "2c43ac11673522a2c3567d4c8932b4c479a45c91bee69fd672eb065bdd1ad935"),
        "dense.npz": (w18 / "dense.npz", "9d5379ed4824f72abf356ea642744e48e8f6d464ad8b130d6f49b80d7e981a18"),
    }
    prior = {
        "project32-alternating-events": ("060912", "23acf0c0191cb05e2ecb90b8091bf9f801d45de37cf758c035bd7a26aa98c42f"),
        "project32-raw-word-parity": ("060912", "7c6bb4393f237c3c775f58c0efba0dfba1dc05f68ef8f661a47d8fbf86c75e33"),
        "slab32-alternating-events": ("073759", "3919ab4578b2d480acded95aac7ed92d00002fa82acaecf4fa2cb3e9c0b4d5a5"),
        "slab32-raw-word-parity": ("073759", "68674c2e0593ce2c86f6a6018c016d46f159bd99d44d2b1a1f304e6097bef152"),
    }
    for label, (stamp, pin) in prior.items():
        pins[f"prior/{label}.json"] = (hill / f"parity-20261202T{stamp}Z/{label}.json", pin)
    for name, (source, pin) in pins.items():
        copy(source, out, name, pin)


def package(controller, nvcc, out):
    out.mkdir(parents=True)
    stage(controller, out)
    compiled(out, nvcc)
    for name in RUNTIME:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    inventory = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    path = out / "inventory.json"
    path.write_text(json.dumps(inventory, indent=2, sort_keys=True)+"\n")
    pin = digest(path)
    archive = out.with_suffix(".tar")
    with tarfile.open(archive, "x") as tar:
        for name in sorted([*inventory, "inventory.json"]):
            info = tar.gettarinfo(str(out / name), str(Path(out.name) / name))
            info.mtime, info.uid, info.gid, info.mode = 0, 0, 0, 0o644
            info.uname = info.gname = ""
            with (out / name).open("rb") as src:
                tar.addfile(info, src)
    print(json.dumps(dict(bundle=str(out), archive=str(archive), inventory_sha256=pin,
                          archive_sha256=digest(archive)), indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.controller.resolve(), args.nvcc.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
