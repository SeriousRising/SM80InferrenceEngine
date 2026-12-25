"""Steps shared by the CUDA kernel pack builders: option checks, nvcc, the manifest and the command line."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Iterable

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm


def for_arch(table: dict[str, Any], arch: str) -> Any:
    if arch not in table:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    return table[arch]


def arguments(values: Iterable[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def kernel_entry(
    name: str,
    args: Iterable[tuple[str, str]],
    warps: int,
    shared: int,
    grid: str,
    constexprs: dict[str, int],
    cubin: str,
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    stages: int = 1,
) -> dict[str, Any]:
    """Manifest entry of one kernel. The first six parameters are a row of the builders' kernel tables."""
    entry: dict[str, Any] = {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": dict(constexprs),
        "num_warps": warps,
        "num_stages": stages,
        "shared_memory_bytes": shared,
        "grid": grid,
        "cubin": cubin,
        "sha256": sha256_hex,
    }
    if ptxas_stats and name in ptxas_stats:
        entry["ptxas"] = dict(ptxas_stats[name])
    return entry


def cuda_manifest(
    kernels: list[dict[str, Any]],
    sm: int,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {name: dict(stats) for name, stats in sorted(ptxas_stats.items())}
    return manifest


def write_manifest(out: Path, manifest: dict[str, Any]) -> None:
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_nvcc(nvcc: str | None, kernel_set: str) -> str:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            f"nvcc is required for --set {kernel_set} (serving image: /usr/local/cuda/bin/nvcc)"
        )
    return nvcc


def nvcc_command(nvcc: str, source: Path, output: Path, *options: str, sm: int) -> list[str]:
    validate_sm(sm)
    return [nvcc, "-std=c++17", "-O3", f"-arch=sm_{sm}", *options, "-o", str(output), str(source)]


def run_nvcc(command: list[str]) -> dict[str, dict[str, int]]:
    """Run nvcc and return the resource use of each kernel, which `ptxas -v` in the command prints."""
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    return parse_ptxas_v("\n".join(part for part in (proc.stdout, proc.stderr) if part))


def arch_main(
    argv: list[str] | None,
    description: str | None,
    kernel_set: str,
    build: Callable[..., dict[str, Any]],
    manifest_for_digest: Callable[..., dict[str, Any]],
    arch_defines: Callable[[str], tuple[str, ...]],
) -> int:
    """Command line of a builder whose only options are the model geometry and the SM version."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / kernel_set)
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="qwen38")
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80)
    parser.add_argument("--execute", action="store_true", help="compile cubin and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest("0" * 64, arch=args.arch, sm=args.sm)
        print(json.dumps({
            "dry_run": True,
            "arch": args.arch,
            "sm": args.sm,
            "target": manifest["target"],
            "defines": list(arch_defines(args.arch)),
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


def manifest_main(
    argv: list[str] | None,
    description: str,
    kernel_set: str,
    outputs: str,
    build: Callable[..., dict[str, Any]],
    dry_manifest: Callable[..., dict[str, Any]],
    arch_defines: Callable[[str], tuple[str, ...]],
) -> int:
    """Command line of topk_cuda and marlin_moe, whose dry run prints the whole manifest."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".local" / "kernels" / kernel_set,
        help=f"Output directory for {outputs} and manifest.json.",
    )
    parser.add_argument("--nvcc", default=None, help="Path to nvcc binary.")
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="qwen38",
        help="Target model geometry (default: qwen38).",
    )
    parser.add_argument(
        "--sm",
        type=int,
        choices=SM_CHOICES,
        default=80,
        help="Target CUDA SM architecture (default: 80).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=f"Compile {outputs} and write manifest.json (default is dry-run).",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        plan = {
            "mode": "dry-run",
            "arch": args.arch,
            "sm": args.sm,
            "out": str(args.out),
            "defines": list(arch_defines(args.arch)),
            "manifest": dry_manifest(arch=args.arch, sm=args.sm),
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    manifest = build(args.out, args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


def build_cubin_pack(
    out: Path,
    manifest_format: str,
    specs: Iterable[tuple[Any, ...]],
    compile_cubin: Callable[..., subprocess.CompletedProcess[str]],
    *,
    nvcc: str | None,
    sm: int,
) -> dict[str, Any]:
    """Build a one-model pack, whose manifest lists cubins and the ptxas stats of their kernels.

    A spec is (source, output, kernels), then any further arguments of `compile_cubin`.
    """
    validate_sm(sm)
    nvcc = nvcc or shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not found in PATH; pass --nvcc /path/to/nvcc")
    out.mkdir(parents=True, exist_ok=True)
    cubins: dict[str, Any] = {}
    for source, output, kernels, *flags in specs:
        proc = compile_cubin(nvcc, source, output, *flags, sm=sm)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed ({proc.returncode}) for {source.name}:\n{proc.stderr}\n{proc.stdout}")
        stats = parse_ptxas_v(proc.stderr)
        verify_ptxas(stats, expected_names=kernels, max_smem_bytes=48 * 1024)
        cubins[output.name] = {
            "source": str(source.relative_to(ROOT)),
            "sha256": sha256_file(output),
            "bytes": output.stat().st_size,
            "kernels": {name: stats[name] for name in kernels},
            "ptxas_log": proc.stderr.strip(),
        }
    manifest = {
        "format": manifest_format,
        "arch": f"sm_{sm}",
        "cubins": cubins,
        "total_kernels": sum(len(cubin["kernels"]) for cubin in cubins.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def cubin_pack_main(
    argv: list[str] | None,
    description: str,
    default_out: str,
    plan: dict[str, Any],
    build_pack: Callable[..., dict[str, Any]],
) -> int:
    """Command line of the one-model packs. The dry run prints `plan`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--nvcc", default=None)
    parser.add_argument("--sm", type=int, default=80, choices=SM_CHOICES)
    parser.add_argument("--execute", action="store_true", help="Compile cubins (dry-run by default)")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"dry_run": True, "out": args.out, "sm": args.sm, **plan}, indent=2))
        return 0
    manifest = build_pack(Path(args.out), nvcc=args.nvcc, sm=args.sm)
    summary = {
        "built": True,
        "arch": manifest["arch"],
        "total_kernels": manifest["total_kernels"],
        "cubins": {
            name: {"sha256": cubin["sha256"][:16], "bytes": cubin["bytes"]}
            for name, cubin in manifest["cubins"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0
