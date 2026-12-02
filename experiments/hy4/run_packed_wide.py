"""Replay a bounded selection of exact W12 ticket geometries using synthetic operands."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

from packed_guard import require_guard


def run(root, seal, raw, series, execute):
    sys.path.insert(0, str(root))
    from kernels.hy4_prefill_cuda import reuse_consume_packed_gate as gate

    pin = gate.verify(root, seal)
    assembly = json.loads((root / "assembly.json").read_bytes())
    plan = json.loads((root / "wide-plan.json").read_bytes())
    points = plan["selections"][series]["points"]
    if execute:
        if (not __debug__ or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
                or raw is None or raw.exists() or raw.is_relative_to(root)):
            raise ValueError("execution requires enabled assertions, PCI bus order and a fresh external raw directory")
        require_guard(root.parent, raw.parent, series)
    gate.emit(mode="cuda" if execute else "dry", inventory_sha256=pin, binaries=assembly,
              rounds=6, warmup_pairs=2)
    probe = SimpleNamespace(**runpy.run_path(str(root / "w22/component_probe.py")))

    def cases():
        for point in points:
            past, rows, pattern = (point[k] for k in ("past", "rows", "pattern"))
            selected = None if pattern == "swa" else probe.score_inputs(past, rows, pattern)[-1]
            # The cut prefix selects the witnessed, unequal physical page pitches.
            yield gate.tagged_case(point["case"], past, rows, selected, probe)

    if not execute:
        for case in cases():
            gate.emit(**case.geometry())
        gate.emit(complete=True, device_executed=False, cases=len(points))
        return

    roster = runpy.run_path(str(root / "w22/roster.py"))
    gate.emit(rig=roster["rig"]())
    if roster["owners"]():
        raise ValueError("exclusive execution requires both devices to be idle")
    raw.mkdir(mode=0o700, parents=True)
    for ordinal in (0, 1):
        with gate.Driver(ordinal) as dev:
            identity = gate.verify_device(dev, ordinal)
            w12, packed = [dev.module(root / p) for p in ("w12.cubin", "packed.cubin")]
            funcs = {symbol: dev.function(w12, symbol) for symbol in (gate.POSITIONS, gate.W12, gate.CONSUME)}
            funcs[gate.PACKED] = dev.function(packed, gate.PACKED)
            resources = {symbol: dev.resources(func, 128) for symbol, func in funcs.items()}
            if resources[gate.PACKED] != dict(binary_version=80, local_bytes_per_thread=0,
                                              max_blocks_per_sm=5, registers_per_thread=30,
                                              static_shared_bytes=29784):
                raise ValueError("unexpected packed consumer resources")
            gate.emit(ordinal=ordinal, device=identity, resources=resources)
            for case in cases():
                try:
                    with ExitStack() as scope:
                        gate.Replay(dev, scope, funcs, case, raw, ordinal, None).run()
                except ValueError as exc:
                    source = raw / f"gpu{ordinal}" / case.label
                    rejected = raw.with_name("packed-consumer-rejected") / f"gpu{ordinal}" / case.label
                    if source.is_dir():
                        rejected.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        source.rename(rejected)
                    gate.emit(ordinal=ordinal, **case.geometry(), failure=str(exc))
    gate.emit(complete=True, device_executed=True, cases_per_ordinal=len(points))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--series", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run(args.bundle.resolve(), args.seal, args.raw.resolve() if args.raw else None, args.series, args.execute)
