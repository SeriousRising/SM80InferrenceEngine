"""Build SM80 images and freeze a relocatable, offline W8 comparison bundle."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent
CAMPAIGN = "284bf1e238ed8fa015f6ee4026d585d6f85dcdb055b48e1ad89af064bc07f1a1"
W8_TAR = "38aa41ee34c189a46ef812f9078d77b215a3a4c05e58dc95ddf3c9625450d2a6"
W8_FIXTURE = "2c43ac11673522a2c3567d4c8932b4c479a45c91bee69fd672eb065bdd1ad935"
DRIVER = "2e022dcdbbc331ebc0bc7c47ad3ce1f9111b132ac414e01a2f5be493aa455a9f"
SCORE = "hy4_prefill_index_scores"
SELECT = "hy4_index_select"
SCORE_ABI = ("query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 "
             "scores:*fp32 past:i32 rows:i32 groups:i32 page_stride_groups:i32")
SELECT_ABI = "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32"
W8_FILES = {
    "w8.cubin": ("packs/candidate/prefill-d315dbef2bc46385.cubin",
                 "d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f",
                 SCORE, SCORE_ABI, "(ceil(Q/4),ceil(G/16),1)"),
    "w8-trace.cubin": ("packs/candidate/trace-faithful/prefill-88f111455c9e3596.cubin",
                       "88f111455c9e35968b01103fd59ed8e680bb8e7fdd2899f645bb3b319c069f29",
                       SCORE, SCORE_ABI + " raw_dots:*fp32", "(ceil(Q/4),ceil(G/16),1)"),
    "indexpool.cubin": ("packs/mla/indexpool.cubin",
                        "66f90f9689725af3931b985499072e8d0448124b0328a3243aea15db6992cac3",
                        SELECT, SELECT_ABI, "(Q,1,1)"),
}
CASE_NAMES = ("dsa_threshold", "dsa_paged", "dsa_trained_index", "trained_l0_sparse")
SOURCES = ("hy4_prefill_cuda/prefill.cu", "hy4_prefill_cuda/faithful.cuh",
           "hy4_prefill_cuda/faithful_math.cuh", "hy4_prefill_cuda/trace.cuh",
           "hy4_mla_cuda/fidelity.cuh", "hy4_mla_cuda/hy4.cuh",
           "hy4_indexer_cuda/indexpool.cu")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def pinned(path, wanted):
    if digest(path) != wanted:
        raise ValueError(f"source hash mismatch: {path}")
    return path


def check_abi(path, bin_name, image_hash, symbol, args, grid):
    manifest = json.loads(path.read_text())
    entry, = (entry for entry in manifest["kernels"] if entry["name"] == symbol)
    actual = " ".join(f"{arg['name']}:{arg['type']}" for arg in entry["arguments"])
    if (manifest["target"], entry["entry_symbol"], entry["cubin"], entry["sha256"],
        entry["num_warps"], entry["shared_memory_bytes"], entry["hidden_arguments"],
        actual, entry["logical_grid"]) != (
            {"backend": "cuda", "architecture": 80, "warp_size": 32},
            symbol, bin_name, image_hash, 4, 0, [], args, grid):
        raise ValueError(f"unexpected baseline ABI: {path}")
    return entry.get("ptxas")


def compact_fixture(original, output):
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(output, "w") as dest:
        names = ["metadata.npy"]
        for case in CASE_NAMES:
            names += [f"{case}/operands/{field}.npy" for field in ("iq", "head", "pooled", "scores", "selected")]
            names.append(f"{case}/stages/raw_dots.npy")
        for name in names:
            dest.writestr(zipfile.ZipInfo(name), source.read(name), compress_type=zipfile.ZIP_DEFLATED)


def copy_w8_and_w21(w8, w21, output):
    campaign = json.loads(pinned(w21 / "campaign.json", CAMPAIGN).read_text())["files"]
    w8_sums = dict((name, h) for h, name in (line.split() for line in (w8 / "SHA256SUMS").read_text().splitlines()))
    pinned(w8.parent.parent / "hy4-prefill-w8.tar", W8_TAR)
    provenance = dict(w8_archive_sha256=W8_TAR,
                      w8_fixture_sha256=W8_FIXTURE, w21_campaign_sha256=CAMPAIGN,
                      w21_release_source_sha256=campaign["release-source.tar.gz"])
    resources = {}
    for dest, (path, image_hash, symbol, args, grid) in W8_FILES.items():
        image = pinned(w8 / path, image_hash)
        manifest = image.with_name("manifest.json")
        pinned(manifest, w8_sums[str(manifest.relative_to(w8))])
        resources[dest] = check_abi(manifest, image.name, image_hash, symbol, args, grid)
        shutil.copyfile(image, output / dest)
        shutil.copyfile(manifest, output / dest.replace(".cubin", "-manifest.json"))
        if dest != "w8-trace.cubin":
            source = ("packs/prefill_faithful/" if dest == "w8.cubin" else "packs/mla/") + image.name
            if campaign[source] != image_hash:
                raise ValueError(f"W21 campaign contains a different image: {source}")
            pinned(w21 / source, image_hash)
            manifest_path = Path(source).with_name("manifest.json")
            original = pinned(w21 / manifest_path, campaign[str(manifest_path)])
            check_abi(original, image.name, image_hash, symbol, args, grid)
            shutil.copyfile(original, output / f"w21-{dest.replace('.cubin', '-manifest.json')}")

    compact_fixture(pinned(w8 / "fixture.npz", W8_FIXTURE), output / "fixture.npz")
    with tarfile.open(pinned(w21 / "release-source.tar.gz", campaign["release-source.tar.gz"])) as sealed:
        for name in SOURCES:
            path = f"kernels/{name}"
            content = sealed.extractfile(path).read()
            local = KERNELS / name
            if content != local.read_bytes():
                raise ValueError(f"W21 and working source differ: {path}")
            if path in w8_sums and content != pinned(w8 / path, w8_sums[path]).read_bytes():
                raise ValueError(f"W21 and retained W8 source differ: {path}")
            dest = output / "source" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        driver = sealed.extractfile("kernels/hy4_ordered_bf16_cuda/driver.py").read()
        if sha256(driver).hexdigest() != DRIVER:
            raise ValueError("unexpected standalone CUDA driver shim")
        (output / "driver.py").write_bytes(driver)
    return provenance, resources


def build(toolkit, output, source):
    compiler = toolkit / "bin/nvcc"
    objdump = toolkit / "bin/cuobjdump"
    build_flags = ["-std=c++17", "-arch=sm_80", "--fmad=false", "--ftz=false", "-cubin", "-Xptxas=-v"]
    modes = {"candidate": [], "candidate-trace": ["-DHY4_INDEX_SCORE_TRACE"]}
    resources = {}
    for label, defines in modes.items():
        dest = output / f"{label}.cubin"
        result = subprocess.run([compiler, *build_flags, *defines, source, "-o", dest],
                                check=True, capture_output=True, text=True)
        (output / f"{label}.ptxas.log").write_text(result.stdout + result.stderr)
        sass = subprocess.check_output([objdump, "-res-usage", "-sass", dest], text=True)
        (output / f"{label}.sass").write_text(sass)
        found = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", sass)
        reg, stack, shared, local = map(int, found.groups())
        no_spills = "0 bytes spill stores, 0 bytes spill loads" in result.stderr
        if stack or local or not no_spills or re.search(r"\b(?:LDL|STL)\b", sass):
            raise ValueError(f"candidate uses stack, local memory or spills: {label}")
        instructions = {op: len(re.findall(rf"\b{op}\b", sass)) for op in ("HMMA", "FFMA", "FADD", "FMUL")}
        if not all(instructions.values()) or "code for sm_80" not in sass:
            raise ValueError(f"candidate does not contain the two expected SM80 arithmetic paths: {label}")
        resources[label] = dict(reg=reg, stack=stack, static_shared=shared, local=local,
                                spill_loads=0, spill_stores=0, instructions=instructions)

    for label, symbol in (("w8", SCORE), ("w8-trace", SCORE), ("indexpool", SELECT)):
        dump = subprocess.check_output([objdump, "-res-usage", "-sass", "-fun", symbol,
                                        output / f"{label}.cubin"], text=True)
        if f"Function : {symbol}" not in dump:
            raise ValueError(f"baseline is missing its original symbol: {label}")
        (output / f"{label}.sass").write_text(dump)
    return dict(nvcc=subprocess.check_output([compiler, "--version"], text=True).strip(),
                flags=build_flags, modes=modes, resources=resources)


def freeze(opts, output):
    provenance, baseline = copy_w8_and_w21(opts.w8.resolve(), opts.w21.resolve(), output)
    source_dir = output / "source" / "kernels" / HERE.name
    source_dir.mkdir()
    for filename in ("index_scores.cu", "gate.py", "freeze.py", "test_gate.py", "README.md"):
        shutil.copyfile(HERE / filename, source_dir / filename)
    shutil.copyfile(HERE / "gate.py", output / "gate.py")
    provenance.update(baseline_ptxas=baseline, build=build(opts.toolkit.resolve(), output, source_dir / "index_scores.cu"))
    for ordinal in (0, 1):
        runner = output / f"run-ordinal-{ordinal}.sh"
        runner.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)\n'
            f'exec "${{HY4_PYTHON:-python3}}" -I "$here/gate.py" "$@" --ordinal {ordinal}\n')
        runner.chmod(0o755)
    pins = {"provenance": provenance,
            "files": {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*")) if path.is_file()}}
    (output / "manifest.json").write_text(json.dumps(pins, sort_keys=True, indent=2) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--w8", type=Path, required=True, help="retained unpacked hy4-prefill-w8 directory")
    parser.add_argument("--w21", type=Path, required=True, help="qualified-w19-bundle directory")
    parser.add_argument("--toolkit", type=Path, required=True, help="offline CUDA toolkit root")
    parser.add_argument("--output", type=Path, required=True, help="new frozen directory")
    opts = parser.parse_args()
    output = opts.output.resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=output.parent) as staging:
        staged = Path(staging) / "frozen"
        staged.mkdir()
        freeze(opts, staged)
        staged.rename(output)


if __name__ == "__main__":
    main()
