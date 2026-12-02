"""Run the R2 packed consumer off/on/off trial on one native ELF."""
import csv
from pathlib import Path

from cyclic32_serving import Trial, bench, check, digest, http, main, read, w21
from packed_consumer_evidence import handback

ROOT = Path(__file__).resolve().parent
FLAG = bench.PACKED_CONSUMER_FLAG
FIELD = bench.PACKED_CONSUMER_FIELD
CALLS = bench.PACKED_CONSUMER_CALLS
MAX_GPU_MIB = 61_440


def verify_process(plan, argv, policy, projection, frozen, instance, startup, pid):
    bench.check_target_variant(frozen)
    bench.check_launch_target(bench.serving_launch_options(argv), frozen)
    selected = plan["selection"] if FLAG in argv else None
    check(frozen.get(FIELD) == selected and startup["identity"].get(FIELD) == selected
          and frozen.get(w21.PROJECTION) == projection
          and frozen.get("pp_split", 22) == 22 and "--hy4-reuse-project-cyclic32" not in argv,
          "native trial selection, projection or rank split differs")
    # The inherited W19 verifier accounts for the base pack artifacts.
    artifacts = {k: v for k, v in frozen["artifacts"].items()
                 if k.split("/", 1)[0] not in (FIELD, w21.PROJECTION)}
    w21.verify_process(plan, argv, policy, projection, frozen | {"artifacts": artifacts},
                       instance, startup, pid)


def witness(trace, tokens, identity):
    http.sampled_rows(trace, tokens, False)
    check(trace["pp_split"] == 22 and trace.get("reuse_project_cyclic32") is None,
          "normal packed comparison requires split 22 and the W12 projection")
    counts = bench.checked_packed_consumer_dispatches(
        trace, {FIELD: identity, "pp_split": 22}, {"input_tokens": tokens, "cached_tokens": 0})
    check(all(t.get("cyclic32_launches_by_rank") == [0, 0] for t in trace["prefill_forwards"])
          and counts == ([228, 180] if identity and tokens == 14_000 else [0, 0]),
          "selected packed tickets or W12 projection dispatch differs")
    tail = trace["prefill_forwards"][-1]
    fields = ("past", "rows", "head", "elapsed_ns", CALLS)
    return dict(selected=[{k: t[k] for k in fields} for t in trace["prefill_forwards"] if any(t[CALLS])],
                tail={k: tail[k] for k in fields}, total_launches_by_rank=counts)


def replay_guard(archive):
    run = archive / "run"
    receipt = handback(archive, read(ROOT.parent / "provenance/w20-incumbent.json"), "trained-kv")
    check(read(archive / "locations.json")["manifest_sha256"] == digest(ROOT.parent / "inventory.json"),
          "guarded run belongs to another bundle inventory")
    job = read(run / "selection.json")
    check(job["series"] == "14K-50" and job["remote"] is True and len(job["jobs"]) == 1
          and job["jobs"][0]["max_mib"] == MAX_GPU_MIB, "normal HTTP resource guard differs")
    peaks = [0, 0]
    with (run / "gpu.csv").open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            rank = int(row["index"])
            check(rank in (0, 1) and float(row["power.limit [W]"].split()[0]) == 175,
                  "GPU telemetry roster or power limit differs")
            peaks[rank] = max(peaks[rank], int(row["memory.used [MiB]"].split()[0]))
    check(all(0 < peak <= MAX_GPU_MIB for peak in peaks), "normal HTTP telemetry missed a rank or exceeded cap")
    return dict(handback=receipt, window_peak_gpu_mib=peaks)


if __name__ == "__main__":
    main(Trial("hy4-packed-consumer-http/v1", FLAG, FIELD, "packed_consumer_load",
               witness, replay_guard, verify_process, ("81K-50",)))
