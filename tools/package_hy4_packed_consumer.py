"""Stage the two-arm packed consumer as an offline, relocatable W22 guard series."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.hy4_prefill_cuda.reuse_consume_packed_gate import PACKED, PINS, digest
from kernels.hy4_prefill_cuda.reuse_pack import signatures
from tools._cuda_test_common import parse_ptxas_v, verify_ptxas
from tools.audit_hy4_consume import NORMAL, SAMPLED, SUMMARY
from tools.build_hy4_kernels import image_resources
from tools.package_hy4_project_cyclic32 import RUNTIME

TEMPLATE = "6be2e403d328037df6b17b4ae870a6f71cc11f8f9813398fcfac39c9325440ae"
PRIOR_REPLAY = "1e330021c2626c5bfc0b4a2057fbb853d661066301a4f8b4a4efae7f71f1c2b7"
LAUNCHER = "b8ee5bc8ccf8c1b16f018ba5b9cc638fe9fab9f9b8480c22684e9041b008e096"
GUARD = ("api_probe.py", "jobs.py", "owner_observation.py", "pp/campaign_window.py", "pp/guard.py",
         "provenance/w20-incumbent.json", "remote.py", "roster.py")
RUN = "packed-consumer"


def copy(source, dest, expected=None):
    if expected is not None and digest(source) != expected:
        raise ValueError(f"unexpected bytes in {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")


def inspect(image, dump, trace, stats):
    pin, resources = image_resources(image, dump)
    resources = resources[PACKED]
    if (resources["REG"], resources["SHARED"]) != (stats["registers"], stats["smem_bytes"]):
        raise ValueError("assembled resources differ from ptxas")
    elf = subprocess.check_output([dump, "--dump-elf", image], text=True)
    section = elf.split(f"\n.nv.info.{PACKED}\n", 1)[1].split("\n.nv.", 1)[0]
    fields = re.findall(r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)", section)
    actual = sorted(tuple(int(i, 16) for i in row) for row in fields)
    expected, offset = [], 0
    for i, arg in enumerate(signatures(trace)["hy4_reuse_consume"].split()):
        width = 8 if ":*" in arg else 4
        offset = (offset+width-1)//width*width
        expected.append((i, offset, width))
        offset += width
    if actual != expected:
        raise ValueError("candidate geometry parameter ABI differs from W12")
    sass = subprocess.check_output([dump, "--dump-sass", image], text=True)
    ops = {op: len(re.findall(pattern, sass)) for op, pattern in {
        "LDL": r"\bLDL\b", "STL": r"\bSTL\b", "LDG128": r"\bLDG\.[^\s]+\.128\b",
        "FFMA": r"\bFFMA\b", "FMUL": r"\bFMUL\b", "FADD": r"\bFADD\b",
    }.items()}
    if ops["LDL"] or ops["STL"] or not all(ops[op] for op in ("LDG128", "FFMA", "FMUL", "FADD")):
        raise ValueError(f"unexpected packed consumer instructions: {ops}")
    return dict(sha256=pin, resources=resources, abi=actual, static_sass_ops=ops), sass


def compile_images(nvcc, replay, receipts):
    source = ROOT / "kernels/hy4_prefill_cuda/reuse_consume_packed.cu"
    version = subprocess.check_output([nvcc, "--version"], text=True)
    if "V12.8.93" not in version:
        raise ValueError("use the retained CUDA 12.8.93 compiler")
    options = ["-std=c++17", "-O3", "-arch=sm_80", "--fmad=false", "--ftz=false",
               "-Xptxas=-v", "--cubin"]
    assembly = {}
    for trace in (False, True):
        suffix = "-trace" if trace else ""
        name = "packed"+suffix
        image = replay / (name+".cubin")
        run = subprocess.run([nvcc, *options, *(["-DHY4_REUSE_TRACE"] if trace else []), source, "-o", image],
                             capture_output=True, text=True)
        (receipts / (name+".ptxas.log")).write_text(run.stderr)
        run.check_returncode()
        stats = parse_ptxas_v(run.stderr)
        verify_ptxas(stats, expected_names={PACKED}, max_smem_bytes=32*1024)
        if not re.search(r"0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", run.stderr):
            raise ValueError("missing explicit zero-spill assembly record")
        assembly[PACKED+suffix], sass = inspect(image, nvcc.with_name("cuobjdump"), trace, stats[PACKED])
        (receipts / (name+".sass")).write_text(sass)
    assembly.update(nvcc=version.splitlines()[-2:], flags=options,
                    source_sha256={p.name: digest(p) for p in (source, source.with_suffix(".cuh"),
                               source.with_name("reuse_math.cuh"), source.with_name("faithful_math.cuh"),
                               source.parent.parent / "hy4_mla_cuda/fidelity.cuh")})
    save(replay / "assembly.json", assembly)
    return assembly


def source_data(local, replay, receipts):
    frozen = local / "window/cyclic32-v4/payload/cyclic32"
    index = frozen / "inventory.json"
    if digest(index) != PRIOR_REPLAY:
        raise ValueError("unexpected frozen fixture inventory")
    manifest = json.loads(index.read_text())
    for name, pin in PINS.items():
        if name == "w12-trace.cubin":
            source = local / "hillclimb-hy4/reuse-prefill/trace/reuse-kv-a13cfbe40de2c759.cubin"
        else:
            source = frozen / name
        copy(source, replay / name, pin)
    for name in ("dense.npz", "w8/fixture.npz", "w22/roster.py",
                 "w22/source/kernels/hy4_ordered_bf16_cuda/driver.py",
                 "w22/source/kernels/hy4_prefill_cuda/reuse_geometry.py"):
        copy(frozen / name, replay / name, manifest[name])
    for name in (*RUNTIME, "kernels/hy4_prefill_cuda/reuse_consume_packed_gate.py"):
        copy(ROOT / name, replay / name)
    original = local / "window/continued-qualification/trained-kv-owned-14K-50/14K-50-7xsvy5l9/run"
    stages = local / "hillclimb-hy4/serving-ceiling-audit/trained-14k-stages.json"
    copy(original / "trained/sampled/14K-50/rounds.jsonl", receipts / "trained-sampled-rounds.json", SAMPLED)
    copy(original / "trained/normal/14K-50/rounds.jsonl", receipts / "trained-normal-rounds.json", NORMAL)
    copy(stages, receipts / "trained-14k-stages.json", SUMMARY)
    with (receipts / "trained-work.json").open("w") as out:
        subprocess.run([sys.executable, "-B", ROOT / "tools/audit_hy4_consume.py", original, stages],
                       check=True, stdout=out)


def pack_guard(template, out, replay, pin):
    known = template / "payload/inventory.json"
    if digest(known) != TEMPLATE:
        raise ValueError("unexpected guard template inventory")
    manifest = json.loads(known.read_text())
    payload = out / "payload"
    for name in GUARD:
        copy(template / "payload" / name, payload / name, manifest[name]["sha256"])
    copy(ROOT / "tools/verify_hy4_packed_consumer.py", payload / "verify_hy4_packed_consumer.py")
    built_launcher = template / "launch.py"
    if digest(built_launcher) != LAUNCHER:
        raise ValueError("unexpected W22 launcher")
    launcher = built_launcher.read_text()
    # Match the controller's system launcher and authenticated handback recipe.
    changes = {
        '"systemd-run", "--user", "--quiet", "--wait"':
            '"sudo", "-n", "systemd-run", "--system", "--uid=charrison", "--gid=charrison", '
            '"--setenv=XDG_RUNTIME_DIR=/run/user/1000", '
            '"--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus", "--quiet", "--wait"',
        'ssh("systemctl", "--user", "is-active", unit':
            'ssh("systemctl", "--system", "is-active", unit',
        '    elif group in ("long", "domains"):':
            '    elif group == "packed-consumer":\n'
            '        command = [PAYLOAD / "verify_hy4_packed_consumer.py", run]\n'
            '    elif group in ("long", "domains"):',
    }
    for old, new in changes.items():
        if launcher.count(old) != 1:
            raise ValueError("unrecognized W22 launcher")
        launcher = launcher.replace(old, new)
    (out / "launch.py").write_text(launcher)
    (payload / "run_packed_consumer.py").write_text(
        'import os\nfrom pathlib import Path\nimport runpy\nimport sys\n'
        f'root = Path(__file__).resolve().parent / "{RUN}"\n'
        'os.chdir(root)\nsys.path.insert(0, str(root))\n'
        'runpy.run_module("kernels.hy4_prefill_cuda.reuse_consume_packed_gate", run_name="__main__")\n')
    save(payload / "jobs.json", dict(schema="hy4-w22-qualification/v1", series={RUN: dict(group=RUN, rows=[
        dict(kind="operator", label=RUN, binary="run_packed_consumer.py",
             arguments=["--bundle", f"@BUNDLE@/{RUN}", "--seal", pin,
                        "--raw", f"@RUN@/{RUN}-raw"], timeout_seconds=600, max_mib=2048)
    ])}))
    inventory = {}
    for path in sorted(payload.rglob("*")):
        if path.is_file():
            name = path.relative_to(payload).as_posix()
            inventory[name] = dict(group=RUN if path.is_relative_to(replay) else "common",
                                   executable=bool(path.stat().st_mode & 0o100), sha256=digest(path))
    save(payload / "inventory.json", inventory)
    guard_pin = digest(payload / "inventory.json")
    (out / "inventory.sha256").write_text(f"{guard_pin}  payload/inventory.json\n")
    return guard_pin


def package(local, nvcc, out):
    receipts = out.parent / (out.name+"-receipts")
    receipts.mkdir(parents=True)
    replay = out / "payload" / RUN
    replay.mkdir(parents=True)
    source_data(local, replay, receipts)
    assembly = compile_images(nvcc, replay, receipts)
    with (receipts / "host-oracle.log").open("w") as err, (replay / "host-oracle.json").open("w") as out_json:
        subprocess.run([sys.executable, "-B", ROOT / "tools/test_hy4_packed_consumer.py", replay],
                       check=True, stdout=out_json, stderr=err)
    index = {p.relative_to(replay).as_posix(): digest(p) for p in sorted(replay.rglob("*")) if p.is_file()}
    save(replay / "inventory.json", index)
    pin = digest(replay / "inventory.json")
    guard_pin = pack_guard(local / "window/cyclic32-v4", out, replay, pin)
    archive = out.with_suffix(".tar")
    with tarfile.open(archive, "x") as tar:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                info = tar.gettarinfo(str(path), str(Path(out.name) / path.relative_to(out)))
                info.mtime, info.uid, info.gid = 0, 0, 0
                info.mode = 0o755 if path.stat().st_mode & 0o100 else 0o644
                info.uname = info.gname = ""
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
    result = dict(bundle=str(out), guard_inventory_sha256=guard_pin, replay_inventory_sha256=pin,
                  archive=str(archive), archive_sha256=digest(archive), launcher_sha256=digest(out/"launch.py"),
                  cubins={arm: assembly[arm]["sha256"] for arm in (PACKED, PACKED+"-trace")},
                  host_oracle_sha256=digest(replay/"host-oracle.json"))
    save(receipts / "package.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.controller.resolve()/".local", args.nvcc.absolute(), args.out.resolve())


if __name__ == "__main__":
    main()
