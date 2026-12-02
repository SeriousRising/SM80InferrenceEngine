"""Freeze the original releases, actual head operands and offline SM80 builds."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from gate import BASE, BATCH, CANDIDATE, K, N, exact, host_projection, raw_stats, weight
from fixtures import file_digest, load_oracle, safetensors_header, tensor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = HERE.parent / "hy4_ordered_bf16_cuda"
W15_JOBS = "e03d21705f2c0e26c5728dbadfad446bdcbb8f8eb60e9f1478c704ac2b66b50c"
W17_RECEIPT = "809bb52b638a6a47c86d41095164f53fad12e28ec735a10555b6cb8e10b4d6a9"
W17_EVENTS = "7854df70b0f751c4a1092f094bdf1a92db758edee86be4d7a12e08b7fedcd00d"
W18_PARITY = "4576425e063359bbe0fa26bf07b117e294e6b4f0e19ef1c8c717e93543abac60"
CALIBRATION = "b3765ff069e7121b3fe7b68654f64409e9f0ff49a468594dc306a78cf63a6403"
CAPTURES = (
    ("bos-singleton", "captures/bos.safetensors", 1, "head-q1", True),
    ("cold32-prefill-last", "cold/cold32_prefill.safetensors", 1, None, True),
    ("cold32-decode-1", "cold/cold32_q1_1.safetensors", 1, "head-cached-q1", True),
    ("cold32-decode-2", "cold/cold32_q1_2.safetensors", 1, None, False),
    ("q36-panel-last", "captures/verified-chat-prefill-desktop.safetensors", 36, "head-panel-tail", False),
    ("m3-dot4-last", "captures/full_m3.safetensors", 3, "head-dot4-tail", False),
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def pin(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"external evidence digest mismatch for {path}")


def copy(src, dest, expected=None):
    if expected is not None:
        pin(src, expected)
    shutil.copyfile(src, dest)


def read_json(path):
    return json.loads(path.read_text())


def run(*argv, log=None):
    result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log is not None:
        log.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode}):\n{result.stdout}")
    return result.stdout


def freeze_releases(out, w15, w17, w18, w18_components):
    evidence = out / "evidence"
    evidence.mkdir()
    copy(w15 / "jobs.json", evidence / "w15-jobs.json", W15_JOBS)
    copy(w17 / "provenance/release-receipt.json", evidence / "w17-release.json", W17_RECEIPT)
    copy(w18 / "ordered-bf16-raw-parity.json", evidence / "w18-head-parity.json", W18_PARITY)
    parity = read_json(evidence / "w18-head-parity.json")
    copy(w18 / "ordered-bf16-cases.json", evidence / "w18-cases.json", parity["fixtures_sha256"])
    copy(w18_components / "manifest.json", evidence / "w18-component-manifest.json",
         parity["manifest_sha256"])
    expected = {item["path"]: item["sha256"] for item in read_json(evidence / "w15-jobs.json")["files"]}
    releases = {}
    for name, source, sha in [
        ("w15", w15 / "bin/merged", expected["bin/merged"]),
        ("w17", w17 / "sm80-serve", read_json(evidence / "w17-release.json")["binary_sha256"]),
    ]:
        dest = evidence / (name + ".elf")
        copy(source, dest, sha)
        elf = dest.read_bytes()
        if not elf.startswith(b"\x7fELF"):
            raise ValueError(f"{name} release is not ELF")
        ptx = (ROOT / "runtime/src/executor/hy4/ordered_head.ptx").read_bytes()
        offsets = [match.start() for match in re.finditer(re.escape(ptx), elf)]
        if not offsets:
            raise ValueError(f"current baseline PTX absent from pinned {name} release")
        payload = elf[offsets[0]:offsets[0] + len(ptx)]
        (out / (name + "-head.ptx")).write_bytes(payload)
        releases[name] = {"elf_sha256": sha, "embedded_offsets": offsets,
                          "embedded_bytes": len(payload),
                          "embedded_ptx_sha256": file_digest(out / (name + "-head.ptx"))}
    if (out / "w15-head.ptx").read_bytes() != (out / "w17-head.ptx").read_bytes():
        raise ValueError("W15 and W17 head PTX differs")
    if parity["status"] != "passed" or parity["w15_release_sha256"] != releases["w15"]["elf_sha256"]:
        raise ValueError("W18 head evidence did not use the pinned W15 release")
    component = read_json(evidence / "w18-component-manifest.json")
    if component["files"]["ordered_head.ptx"] != releases["w15"]["embedded_ptx_sha256"]:
        raise ValueError("W18 component did not use the same head PTX")
    return releases, expected


def trace_evidence(out, w17_events, w17_run, calibration, release_sha):
    evidence = out / "evidence"
    copy(w17_events, evidence / "w17-physical-events.json", W17_EVENTS)
    copy(calibration, evidence / "hardware-summary.json", CALIBRATION)
    summary = read_json(w17_events)
    plan = w17_run / "run-plan.json"
    if read_json(plan)["elf_sha256"] != release_sha:
        raise ValueError("W17 trace was not collected from the pinned release")
    copy(plan, evidence / "w17-run-plan.json")
    profile = w17_run / "serial-k5-profile"
    raw = evidence / "w17-cuda-profile.jsonl"
    copy(profile / "cuda-profile.jsonl", raw, summary["profile_sha256"])
    head_rows = {}
    for wave in ("c1", "c2"):
        path = evidence / (wave + "-cuda-events.json")
        copy(profile / wave / "cuda-events.json", path, summary["waves"][wave]["summary_sha256"])
        scope = read_json(path)
        ids = scope["coverage"]["observed_request_ids"]
        rows = []
        with raw.open("rb") as f:
            f.seek(scope["from_byte"])
            while f.tell() < scope["through_byte"]:
                record = json.loads(f.readline())
                if record["record"] != "fence":
                    continue
                for batch in record["batches"]:
                    for obs in batch["observations"]:
                        launch = obs["dispatch"]
                        if launch["name"] not in (BASE, BATCH):
                            continue
                        if record["rank"] != 1 or obs["scope"]["response_id"] not in ids:
                            raise ValueError(f"unexpected {wave} head attribution")
                        if (obs["failed_dispatch"] or obs["dropped_samples"] or obs["incomplete"]
                                or obs["selected"] != obs["timed"]):
                            raise ValueError(f"incomplete {wave} head launch")
                        rows.append(obs)
            if f.tell() != scope["through_byte"]:
                raise ValueError(f"invalid W17 {wave} trace boundary")
        summary_cases = summary["waves"][wave]["wave_scoped_kernels"]
        for phase in ("prefill", "verify", "next_proposal"):
            aggregate = next(r for r in summary_cases["1/" + phase] if r["name"] == BASE)
            matches = [row for row in rows if row["scope"]["phase"] == phase
                       and row["dispatch"]["name"] == BASE]
            if (sum(row["eligible"] for row in matches) != aggregate["eligible"]
                    or sum(row["timed"] for row in matches) != aggregate["timed"]
                    or sum(row["cuda_ms_sum"] or 0.0 for row in matches) != aggregate["sampled_ms"]
                    or any(row["dispatch"]["grid"] != [N, 1, 1]
                           or row["dispatch"]["block"] != [4, 1, 1] for row in matches)):
                raise ValueError(f"W17 {wave}/{phase} head evidence differs")
        head_rows[wave] = rows

    # Draft and target load separate CUfunctions with the same PTX name.
    target = {}
    for wave, rows in head_rows.items():
        target[wave] = [row for row in rows if row["scope"]["phase"] in ("verify", "prefill")
                        and row["dispatch"]["name"] == BASE and row["timed"]]
    if len(target["c1"]) != 1 or len(target["c2"]) != 1:
        raise ValueError("unexpected W17 target sample coverage")
    target_fn = target["c1"][0]["dispatch"]["function_id"]
    proposal = [row for rows in head_rows.values() for row in rows
                if row["scope"]["phase"] == "next_proposal"]
    if (target["c2"][0]["dispatch"]["function_id"] != target_fn
            or any(row["dispatch"]["function_id"] == target_fn for row in proposal)):
        raise ValueError("W17 proposal attribution overlaps the target CUfunction")
    bandwidth = {row["gpu"]: row["median_rate"] for row in read_json(calibration)["rates"]
                 if row["kind"] == "sm_stream_read_bytes" and row["work_per_op"] == 536870912}
    weight_bytes = 2 * N * K
    floor_ms = {gpu: weight_bytes / rate / 1e6 for gpu, rate in bandwidth.items()}
    write_json(evidence / "head-trace.json", {
        "raw_observations": head_rows, "normal_target_samples": target,
        "stream_read_median_gb_s": bandwidth, "modeled_weight_bytes": weight_bytes,
        "streaming_weight_time_ms": floor_ms,
        "effective_weight_gb_s": {wave: weight_bytes / rows[0]["cuda_ms_sum"] / 1e6
                                  for wave, rows in target.items()},
    })


def packet_replay(x, w):
    """Model the four candidate lanes with packed u32 words and sequential FP32 sums."""
    out = np.empty(w.shape[0], dtype="<f4")
    for first in range(0, w.shape[0], 2048):
        # One pair of BF16 weights per little-endian word, then four lanes per packet half.
        pairs = w[first:first + 2048].view("<u4")
        bits = np.empty((pairs.shape[0], K), dtype="<u4")
        bits[:, 0::2] = pairs << np.uint32(16)
        bits[:, 1::2] = pairs & np.uint32(0xffff0000)
        products = bits.view("<f4") * x
        sums = np.zeros((pairs.shape[0], 4), dtype="<f4")
        for column in range(4):
            sums[:, 0] += products[:, column]
        for column in range(4, K, 4):
            sums += products[:, column:column + 4]
        out[first:first + 2048] = (sums[:, 0] + sums[:, 2]) + (sums[:, 1] + sums[:, 3])
    return out.view("<u4")


def arithmetic_probe():
    x = np.ones(K, dtype="<f4")
    w = np.zeros((35, K), dtype="<u2")
    w[0, :4] = [0x4b80, 0x3f80, 0xcb80, 0x4000]
    w[1, [4, 8, 12]] = [0x4b80, 0x3f80, 0xcb80]
    w[2, 4:8] = [0x4b80, 0xcb80, 0x3f80, 0x3f80]
    w[3, :] = 0x8000
    w[4, [16, 20]] = [0xbf81, 0x3f81]
    x[20] = np.nextafter(np.float32(1), np.float32(2))
    w[5, 24] = 0x8001
    x[24] = np.float32(2 ** -10)
    x[25] = np.float32(-(2 ** -10))
    w[6, 25] = 0x0001
    w[7, 26] = 0x3f80
    x[26] = np.float32(-0.0)
    w[-1, -1] = 0x4000
    expected = np.zeros(35, dtype="<u4")
    expected[:8] = [0x40000000, 0, 0x3f800000, 0, 0x34000000, 0x80000040, 0x80000040, 0]
    expected[-1] = 0x40000000
    return x, w, expected


def freeze_cases(out, w15, expected, w18_components, checkpoint_path):
    evidence = out / "evidence"
    copy(SHARED / "oracle.cpp", out / "oracle.cpp")
    run("g++", "-std=c++20", "-O3", "-march=x86-64", "-fno-fast-math", "-ffp-contract=off",
        "-fopenmp", "-fPIC", "-shared", out / "oracle.cpp", "-o", out / "oracle.so")
    host = load_oracle(out / "oracle.so")
    w18_cases = read_json(evidence / "w18-cases.json")
    w18_receipt = read_json(evidence / "w18-head-parity.json")
    w18_parity = {row["label"]: row for row in w18_receipt["results"]}
    w18_hashes = read_json(evidence / "w18-component-manifest.json")["files"]
    w18_index = {row["label"]: row for row in w18_cases["cases"] if row["head"]}
    checkpoint = {"index_sha256": w18_receipt["checkpoint_index_sha256"],
                  "weight_sha256": w18_cases["weights"]["lm_head.weight"]["bf16_sha256"]}
    if checkpoint["index_sha256"] != w18_cases["checkpoint_index_sha256"]:
        raise ValueError("W18 checkpoint index differs from the frozen fixture index")
    w = weight(checkpoint_path, checkpoint)
    data = out / "data"
    data.mkdir()
    cases = []

    def record(label, x, weights, frozen, logical, timed, origin, replay=None):
        projected = host_projection(host, x, weights, logical)
        exact(frozen, projected, label + " host ELF")
        if logical == 1:
            if replay is None:
                replay = packet_replay(x, weights)
            exact(projected, replay, label + " packed CPU replay")
        x_file, y_file = f"data/{label}-x.bin", f"data/{label}-f32.bin"
        x.tofile(out / x_file)
        frozen.tofile(out / y_file)
        cases.append({"label": label, "n": frozen.size, "logical_m": logical, "timed": timed,
                      "x": x_file, "expected": y_file, "origin": origin,
                      "expected_stats": raw_stats(frozen)})
    for label, path, logical, w18_label, timed in CAPTURES:
        source = w15 / path
        pin(source, expected[path])
        metadata = safetensors_header(source)[0]["__metadata__"]
        if path.startswith("cold/") and metadata["schedule_terminal_head"] != "q1-last-row":
            raise ValueError(f"{path} head arithmetic changed")
        hidden = tensor(source, "target.hidden").reshape(-1, K)
        if hidden.dtype != np.dtype("<u2"):
            raise ValueError(f"{path} must have BF16 head input")
        x = (hidden[-1].astype("<u4") << 16).view("<f4")
        logits = tensor(source, "target.logits").reshape(-1, N)[-1]
        if logits.dtype != np.dtype("<f4"):
            raise ValueError(f"{path} must have raw FP32 logits")
        captured = logits.view("<u4")
        origin = {"artifact": path, "sha256": expected[path],
                  "input": "target.hidden[-1]", "logits": "target.logits[-1]",
                  "captured_hidden_rows": len(hidden), "w18_case": w18_label}
        if w18_label:
            earlier = w18_index[w18_label]
            result = w18_parity[w18_label]
            if (earlier["origin"] != [path, origin["input"], origin["logits"]]
                    or earlier["logical_m"] != logical
                    or w18_cases["sources"][path] != expected[path]
                    or result["shape_mnk"] != [1, N, K] or result["logical_m"] != logical
                    or result["parity"]["project/original/f32"] != {"words": N, "different": 0}):
                raise ValueError(f"W18 parity evidence differs for {label}")
            origin["w18_raw_sha256"] = {}
            for key, words in (("x", x), ("canonical", captured), ("f32", captured)):
                raw = w18_components / earlier[key]
                pin(raw, w18_hashes[earlier[key]])
                exact(words.view("<u4"), np.fromfile(raw, dtype="<u4"), f"{label} W18 {key}")
                origin["w18_raw_sha256"][key] = w18_hashes[earlier[key]]
        record(label, x, w, captured, logical, timed, origin)
        if label == "q36-panel-last":
            singleton = packet_replay(x, w)
            different = int(np.count_nonzero(singleton != captured))
            if different == 0:
                raise ValueError("Q36 does not distinguish the production head modes")
            singleton_origin = {key: value for key, value in origin.items()
                                if key not in ("w18_case", "w18_raw_sha256", "logits")}
            record("q36-singleton-last", x, w, singleton, 1, True, {
                **singleton_origin, "logits": "independent singleton replay of captured operand",
                "w18_input_sha256": origin["w18_raw_sha256"]["x"],
                "different_from_captured_panel_words": different,
            }, replay=singleton)

    x, small_w, expected_words = arithmetic_probe()
    small_w.tofile(out / "data/probe-w.bin")
    record("arithmetic-and-tail", x, small_w, expected_words, 1, False, {
        "artifact": "synthetic arithmetic witness",
        "checks": ["seed order", "same-lane order", "butterfly order", "signed zero",
                   "separate multiply and add", "gradual underflow", "partial CTA", "first-id tie"],
    })
    return cases, checkpoint


def build_cuda(out, toolkit):
    nvcc, ptxas, nvdisasm, cuobjdump = (toolkit / n for n in ("nvcc", "ptxas", "nvdisasm", "cuobjdump"))
    flags = ["-O3", "-arch=sm_80", "--fmad=false", "--ftz=false"]
    candidate = out / "head.cubin"
    candidate_log = run(nvcc, *flags, "--cubin", "-Xptxas=-v", HERE / "head.cu",
                        "-o", candidate, log=out / "head.ptxas.log")
    run(nvcc, *flags, "--ptx", HERE / "head.cu", "-o", out / "head.ptx")
    for name in ("w15", "w17"):
        run(ptxas, "-arch=sm_80", "-v", out / (name + "-head.ptx"),
            "-o", out / (name + "-head.cubin"), log=out / (name + "-head.ptxas.log"))
    if (out / "w15-head.cubin").read_bytes() != (out / "w17-head.cubin").read_bytes():
        raise ValueError("offline compilation of identical baseline PTX produced distinct ELFs")

    stats = {}
    for cubin, audit, entries in [
        (candidate, candidate_log, (CANDIDATE,)),
        (out / "w15-head.cubin", (out / "w15-head.ptxas.log").read_text(), (BASE, BATCH)),
    ]:
        sass = run(nvdisasm, "--print-code", cubin, log=out / (cubin.stem + ".sass"))
        run(cuobjdump, "--dump-resource-usage", cubin, log=out / (cubin.stem + ".resources"))
        if "EF_CUDA_SM80" not in sass or re.search(r"\b(?:LDL|STL)\b", sass):
            raise ValueError(f"invalid SM80 image or local memory operations in {cubin}")
        for entry in entries:
            section = audit.split(f"Function properties for {entry}\n", 1)[1].split("Compiling entry")[0]
            stack = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", section)
            registers = re.search(r"Used (\d+) registers", section)
            shared = re.search(r"(\d+) bytes smem", section)
            if not stack or not registers or any(map(int, stack.groups())):
                raise ValueError(f"unexpected stack or spills in {entry}")
            stats[entry] = {"registers": int(registers[1]), "shared_bytes": int(shared[1]) if shared else 0,
                            "stack_bytes": 0, "spill_store_bytes": 0, "spill_load_bytes": 0}
        if cubin == candidate and (not all(op in sass for op in ("LDG.E.128", "FADD", "FMUL", "SHFL.BFLY"))
                                   or re.search(r"\b(?:FFMA|HFMA|HMMA|MMA|IMMA|FADD\.FTZ|FMUL\.FTZ)\b", sass)):
            raise ValueError("candidate instructions differ from ordered separate FP32 operations")
    return stats, {"flags": flags, "nvcc_version": run(nvcc, "--version").strip(),
                   "host_version": run("g++", "--version").splitlines()[0],
                   "tool_sha256": {p.name: file_digest(p) for p in (nvcc, ptxas, nvdisasm, cuobjdump)}}


def write_jobs(out):
    jobs = []
    for device in (0, 1):
        for gate, flags in [("parity", []), ("events", ["--events"])]:
            label = f"fp32-head-{gate}-gpu{device}"
            jobs.append({
                "label": label, "kind": "python", "binary": f"{out.name}/gate.py",
                "arguments": ["--execute", "--device", str(device), *flags, "--checkpoint",
                              "@BASE@/../models/Hy4-flash-NVFP4", "--output", f"@RUN@/{label}.json"],
                "environment": {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"},
                "timeout_seconds": 1200, "max_mib": 2048,
            })
    write_json(out.parent / "jobs.json", {
        "schema": "vm131-hy4-parity-jobs/v1",
        "purpose": "The original W15/W17 head and the versioned singleton candidate",
        "files": [{"path": str(p.relative_to(out.parent)), "sha256": file_digest(p)}
                  for p in sorted(out.rglob("*")) if p.is_file()],
        "jobs": jobs,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "cuda-bin", "w15", "w17-bundle", "w17-events", "w17-run",
                 "w18-provenance", "w18-components", "calibration", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.bundle.resolve()
    out.mkdir()
    releases, pinned = freeze_releases(out, args.w15, args.w17_bundle,
                                       args.w18_provenance, args.w18_components)
    trace_evidence(out, args.w17_events, args.w17_run, args.calibration, releases["w17"]["elf_sha256"])
    resources, toolchain = build_cuda(out, args.cuda_bin.resolve())
    cases, checkpoint = freeze_cases(out, args.w15, pinned, args.w18_components, args.checkpoint)
    for filename in ("gate.py", "head.cu", "README.md"):
        copy(HERE / filename, out / filename)
    for filename in ("driver.py", "fixtures.py"):
        copy(SHARED / filename, out / filename)
    write_json(out / "manifest.json", {
        "schema": "hy4-fp32-head-singleton/v1", "architecture": "sm_80",
        "source_base": run("git", "-C", ROOT, "rev-parse", "HEAD").strip(),
        "releases": releases, "resources": resources, "toolchain": toolchain,
        "checkpoint": checkpoint, "cases": cases,
        "files": {str(p.relative_to(out)): file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    })
    write_jobs(out)
    print(f"froze {len(cases)} cases and four guarded device jobs in {out.parent}")


if __name__ == "__main__":
    main()
