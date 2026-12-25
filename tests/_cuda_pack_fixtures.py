"""CPU fixtures for raw CUDA pack builders and parity harnesses."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from tools._cuda_test_common import Driver


def kernel_source(path):
    """A kernel source with the shared headers that hold its Tensor-Core and BF16 helpers."""
    common = path.parents[1] / "common_cuda"
    return "".join(
        part.read_text(encoding="utf-8") for part in (path, common / "sm80_primitives.cuh", common / "bf16_math.cuh")
    )


def write_fake_nvcc(path, image, ptxas=""):
    path.write_text(
        "#!/bin/sh\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        f"printf '%s' {shlex.quote(image)} > \"$out\"\n"
        f"printf '%s' {shlex.quote(ptxas)} >&2\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def recording_fake_nvcc(directory: Path) -> tuple[Path, Path]:
    """Fake nvcc recording argv and emitting deterministic cubin + clean ptxas -v stats."""
    from tools import qsa_scores_cuda

    qsa_score_names = [entry[0] for entry in qsa_scores_cuda.KERNEL_CONFIGS + qsa_scores_cuda.VARIANT_CONFIGS]
    log_path = directory / "nvcc_invocations.jsonl"
    nvcc = directory / "fake_nvcc.py"
    nvcc.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, re, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        f"qsa_score_names = {qsa_score_names!r}\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "arch_flags = [a for a in sys.argv[1:] if a.startswith('-arch=')]\n"
        "defines = [a for a in sys.argv[1:] if a.startswith('-D')]\n"
        "src_path = pathlib.Path(sys.argv[-1])\n"
        "sm_str = arch_flags[0].split('=', 1)[1] if arch_flags else 'sm_80'\n"
        "out.write_bytes(f'cubin:{src_path.name}:{sm_str}:'.encode() + ','.join(defines).encode())\n"
        "if any('ptxas' in a and '-v' in a for a in sys.argv[1:]):\n"
        "    if src_path.name == 'qsa_index_scores_cuda.cu':\n"
        "        names = qsa_score_names\n"
        "    else:\n"
        "        text = src_path.read_text(encoding='utf-8')\n"
        "        names = re.findall(r'extern\\s+\"C\"\\s+__global__[\\s\\S]{0,120}?\\bvoid\\s+(?:__launch_bounds__\\([^)]*\\)\\s*)?([A-Za-z_][A-Za-z0-9_]*)\\s*\\(', text)\n"
        "    for name in (names or ['mock']):\n"
        "        sys.stderr.write(f\"ptxas info    : Compiling entry function '{name}' for '{sm_str}'\\n\")\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\\n')\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes smem, 360 bytes cmem[0]\\n')\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)
    return nvcc, log_path


def fake_elf_cubin(sm: int, tag: str) -> bytes:
    header = bytearray(64)
    header[0:6] = b"\x7fELF\x02\x01"
    header[18:20] = b"\xbe\x00"
    header[48] = sm
    return bytes(header) + f":{sm}:{tag}".encode("utf-8")


def write_fake_qsa_base(base: Path, specs, sm: int) -> dict:
    """Write a stock QSA pack of fake cubins for `specs` and return its manifest."""
    base.mkdir()
    entries = []
    for spec in specs:
        cubin = fake_elf_cubin(sm, spec.name)
        (base / f"{spec.name}.cubin").write_bytes(cubin)
        (base / f"{spec.name}.ptx").write_bytes(b"// fake ptx\n")
        entries.append(
            {
                "name": spec.name,
                "entry_symbol": spec.function.__name__,
                "cubin": f"{spec.name}.cubin",
                "ptx": f"{spec.name}.ptx",
                "sha256": hashlib.sha256(cubin).hexdigest(),
                "arguments": [{"name": k, "type": v} for k, v in spec.types.items()],
                "hidden_arguments": [],
                "constexprs": dict(spec.constants),
                "num_warps": spec.num_warps,
                "num_stages": spec.num_stages,
                "shared_memory_bytes": 0,
                "grid": spec.grid,
            }
        )
    manifest = {
        "format": "sm80-triton-kernels/v1",
        "triton_version": "3.7.1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": entries,
    }
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def assert_rejects_tampered_entry(case, builder, index):
    """The second digest for a shared cubin needs independent validation."""
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp)
        image = b"mock CUDA cubin"
        (pack / builder.CUBIN_NAME).write_bytes(image)
        manifest = builder.manifest_for_digest(hashlib.sha256(image).hexdigest())
        spec = manifest["kernels"][index]
        case.assertEqual(spec["cubin"], manifest["kernels"][0]["cubin"])
        spec["sha256"] = "0" * 64
        (pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        driver = Driver.__new__(Driver)
        # Hash verification must finish before the driver receives any cubins.
        with case.assertRaisesRegex(RuntimeError, f"SHA-256 mismatch for {spec['name']}"):
            driver.load_pack(pack)


def ptxas_output(rows):
    return "ptxas info    : 0 bytes gmem\n" + "".join(
        f"ptxas info    : Compiling entry function '{name}' for 'sm_80'\n"
        f"ptxas info    : Function properties for {name}\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        f"ptxas info    : Used {regs} registers{barriers}, {smem} bytes smem, {cmem} bytes cmem[0]\n"
        for name, regs, smem, cmem, *extra in rows
        for barriers in (extra[0] if extra else "",)
    )


def dry_run(case, script, *arguments):
    tool = Path(__file__).resolve().parents[1] / "tools" / script
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, str(tool), *arguments],
            cwd=tmp, capture_output=True, text=True, check=True,
        )
        case.assertEqual(list(Path(tmp).iterdir()), [])
    payload = json.loads(proc.stdout)
    case.assertEqual(payload["mode"], "dry-run")
    return payload


def assert_build_dispatch(case, pack, directory, nvcc, manifest, kernel_count):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "tools/build_kernels.py"), "--set", pack, "--out", str(directory)],
        cwd=root, env={**os.environ, "NVCC": str(nvcc)}, capture_output=True, text=True, check=True,
    )
    case.assertIn(f"wrote {kernel_count} kernels", proc.stdout)
    saved = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    case.assertEqual(saved, manifest)
