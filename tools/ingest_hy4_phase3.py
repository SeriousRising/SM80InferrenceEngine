"""Replay retained W17 Phase 3 captures and add independently qualified cells."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from uuid import UUID

from experiments.hy4 import startup_trace
from experiments.hy4.greedy_reference import ending
from tools import bench_hy4 as bench, bench_hy4_domains as public
from tools.assemble_hy4_baseline import Archive, distribution, observation, process_record
from tools.hy4_phase3_http import check_native_sampling, client_id, compare_legs, replay_stage, request_metrics, sampling
from tools.hy4_reference_identity import FULL, RELEASE_SHARDS_SHA256
from tools.package_hy4_phase3_b import (
    B_EXTENDED_MATRIX, B_PINS, CLOCK_PINS, ELF, GROUPED, GROUPED_CLOCK, GROUPED_CLOCK_INVENTORY,
    GROUPED_INVENTORY, GROUPED_MATRIX, HISTORICAL_CPU_ATTEMPT,
    HISTORICAL_CPU_PIN, ORIGINAL, ORIGINAL_MATRIX, cpu_prepared, greedy_cases, original_cells,
)


CPU_ROOT = "window/real-domains"
ORACLE_METHOD = "cpu-bf16-production-hf-chunk64-terminal-q1-greedy-v1"
ORACLE_SOURCE = "088bd3ea6906c0ce6d394006ef4fd9d219cb27ab885c751d1eab1fc4d0a31321"
HISTORICAL_ORACLE_SOURCE = "2f9b367af639f557e0984d168ba458961fbc1ff160bdeea824c1203f743529ef"
COMPILED_PROFILE_B_ORACLE_SOURCE = "7542502e565208c1ec690bec338027fb7126949468ab2bbc244558d305b3c456"
EXPECTED_RIG_COLUMNS = ("index,uuid,pci.bus_id,pci.device_id,compute_cap,memory.total,power.limit,"
                        "pcie.link.gen.max,pcie.link.width.max,driver_version")
CARDS = (
    ("0", "GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "00000000:01:00.0"),
    ("1", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8", "00000000:02:00.0"),
)
require = bench.require
PAIR_FIELDS = ("request_sha256", "prompt_ids_sha256", "output_ids_sha256", "reply_utf8_sha256", "finish_reason")
SAMPLE_METRICS = ("first_content_seconds", "http_wall_seconds", "post_first_output_tokens_per_s", "end_to_end_tok_s")
ABSENT_METRICS = ("hardware_dram_bytes", "hardware_l2_bytes", "device_kernel_time_s",
                  "traced_decode_tok_s", "observed_effective_sampling", "full_prompt_slot_overlap")
SERVING_PACKS = {"fp8", "engram_ihc", "mla", "moe", "engram_fidelity", "mla_fidelity",
                 "direct_q1", "prefill_faithful", "prefill_reuse_kv"}


class Evidence:
    """Give the controller archive and a private capture directory stable source names."""

    def __init__(self, archive, root):
        self.archive = archive
        self.extra = Archive(root) if root else None

    def source(self, path):
        path = path.absolute()
        for store, prefix in ((self.archive, ""), (self.extra, "phase3-evidence/")):
            if store and path.is_relative_to(store.root):
                name = path.relative_to(store.root).as_posix()
                return store, name, prefix + name
        raise ValueError(f"input must be under --archive-root or --phase3-evidence-root: {path}")

    def read(self, path, pin=None):
        archive, name, _ = self.source(path)
        return archive.read(name, pin)

    def load(self, path, pin=None):
        return json.loads(self.read(path, pin))

    def name(self, path):
        return self.source(path)[2]

    def merge_sources(self):
        if self.extra:
            self.archive.sources.update({f"phase3-evidence/{name}": pin for name, pin in self.extra.sources.items()})


def plan(evidence, root, inventory_pin, matrix_pin):
    payload = root / "payload"
    members = evidence.load(payload / "inventory.json", inventory_pin)
    for name, entry in members.items():
        if entry["group"] in ("common", "domains"):
            evidence.read(payload / name, entry["sha256"])
    domains = payload / "domains"
    matrix = evidence.load(domains / "matrix.json", matrix_pin)
    require(matrix["elf_sha256"] == ELF == matrix["files"]["sm80-serve"], "launch matrix does not select W17")
    for name, pin in matrix["files"].items():
        require(members[f"domains/{name}"]["sha256"] == pin, "matrix and operator inventory disagree")
    return payload, domains, matrix, evidence.load(payload / "jobs.json")


def original_a_works(evidence, domains, matrix):
    original_root = evidence.archive.root / "window/gates-19/campaign"
    original = evidence.load(original_root / "matrix.json", ORIGINAL_MATRIX)
    require(original["elf_sha256"] == ELF, "wrong original Phase 3 matrix ELF")
    works = {}
    for name, cell in original_cells("A").items():
        if cell.kind != "decode":
            continue
        path = f"bodies/{name}.json"
        expected = evidence.load(original_root / path, original["files"][path])
        observed = evidence.load(domains / path, matrix["files"][path])
        require(expected["spec"] == asdict(cell) and len(expected["waves"]) == bench.MIN_REPS
                and observed["waves"] == expected["waves"]
                and all(bench.sha(bench.wire_bytes(new["body"])) == old["request_sha256"]
                        for ((new,),), ((old,),) in zip(observed["waves"], expected["waves"], strict=True)),
                f"grouped W22 requests differ from the original cell {name}")
        works[name] = observed
    return works


def reference_key(call):
    return bench.reference_key({"prompt_ids_sha256": call["prompt_ids_sha256"], "parameters": call["body"]})


def oracle_identity(raw, expected=ORACLE_SOURCE):
    proof = raw["oracle"]
    identity = bench.digest([ORACLE_METHOD, proof, raw["source_sha256"], raw["transformers_schedule_source_sha256"]])
    require(raw["schema"] == "hy4-greedy-verification-v1" and raw["method"] == ORACLE_METHOD
            and raw["case_oracle_sha256"] == identity == expected and raw["dry_run"] is False
            and raw["prefill_chunk_size"] == 64 and proof["weight_provenance"] == FULL
            and proof["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256
            and proof["checkpoint_revision"] == bench.REVISION and proof["shard_count"] == 50
            and proof["cpu_provenance"]["device"] == "cpu" and proof["target_layers"] == 42
            and proof["draft_layers"] == 0 and proof["lm_head_compute_dtype"] == "float32",
            "CPU continuation is not from the pinned independent generation chain")
    return proof, identity


def independent_replies(evidence, domains, matrix, works, attempt=None, attempt_pin=None):
    snap = evidence.load(domains / "reference.json", matrix["files"]["reference.json"])
    reference = {key: (bench.token_ids(ids), snap["replies"][key], snap["case_receipts"][key])
                 for key, ids in snap["cases"].items()}
    planned = {reference_key(call): (name, call) for name, work in works.items() if name.endswith("-greedy")
               for ((call,),) in work["waves"]}
    require(reference.keys() <= planned.keys(), "the frozen CPU reference contains another workload")
    if attempt is None:
        return reference
    raw = evidence.load(attempt, attempt_pin)
    proof, identity = oracle_identity(raw)
    require(len(raw["cases"]) == len(planned) and {row["reference_key"] for row in raw["cases"]} == planned.keys(),
            "CPU attempt does not enumerate the 24 exact original greedy requests")
    root = evidence.archive.root / CPU_ROOT
    codec = bench.Codec(evidence.archive.root / "hy4-serve-language")
    for row in raw["cases"]:
        if row["status"] != "verified":
            continue
        key = row["reference_key"]
        name, call = planned[key]
        pin = row["case_receipt"]["sha256"]
        seal = evidence.load(root / "full-greedy-reference.cases" / (key + ".json"), pin)
        case = seal["case"]
        prepared = root / f"frozen/prepared/{call['answer_kind']}-{call['repetition']}.json"
        evidence.read(prepared, case["prepared"]["sha256"])
        ids = bench.token_ids(case["generated_ids"])
        finish = case["finish_reason"]
        require(seal["method"] == ORACLE_METHOD and seal["case_oracle_sha256"] == identity
                and seal["oracle"] == proof and all(row[k] == v for k, v in case.items())
                and case["profile"] == "A" and case["cell"] == name and case["lane"] == 0
                and case["rep"] == call["repetition"] and case["input_tokens"] == call["input_tokens"]
                and case["pinned_prompt_reproduced"] is True and case["prompt_ids_sha256"] == call["prompt_ids_sha256"]
                and case["generation_seed"] == call["body"]["seed"] and case["max_tokens"] == call["max_tokens"]
                and len(ids) == case["completion_tokens"] and case["output_ids_sha256"] == bench.ids_digest(ids)
                and bench.completion_length_ok(case, call["max_tokens"])
                and (finish == "stop") == (ids[-1] == public.route_matrix.EOS)
                and public.route_matrix.EOS not in ids[:-1],
                "independent CPU seal differs from the frozen greedy request")
        reply = {"utf8_sha256": bench.sha(codec.bpe.decode(ids, skip_special_tokens=True).encode("utf-8")),
                 "finish_reason": finish}
        require(reference.get(key, (ids, reply, pin)) == (ids, reply, pin), "CPU continuation changed a frozen reply")
        reference[key] = ids, reply, pin
    return reference


def verify_cpu_steps(case, prompt, ids):
    chunks = [prompt[i:i + 64] for i in range(0, len(prompt), 64)]
    queries = chunks + [[token] for token in ids[:-1]]
    names = [f"prefill-{i}" for i in range(len(chunks))] + [f"decode-{i}" for i in range(1, len(ids))]
    emitted = [None] * (len(chunks) - 1) + ids
    past = 0
    for step, name, query, token in zip(case["calls"], names, queries, emitted, strict=True):
        require(step["name"] == name and step["query_ids"] == query
                and step["query_rows"] == len(query) and step["query_ids_sha256"] == bench.ids_digest(query)
                and step["past_tokens"] == past and step["head_rows"] == int(token is not None)
                and step.get("argmax_id") == token
                and step["absolute_logit_row"] == (None if token is None else past + len(query) - 1)
                and step.get("full_logits_shape") == (None if token is None else [1, 1, bench.VOCAB]),
                "CPU prefill or autoregressive Q1 steps differ from the sealed continuation")
        signatures = [step.get("hidden_sha256_le_bf16")]
        if token is not None:
            signatures.append(step.get("last_row_sha256_le_f32"))
        require(all(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin) for pin in signatures),
                "CPU continuation has an invalid per-step signature")
        past += len(query)


def profile_b_replies(evidence, works, codec, attempt, attempt_pin, *, historical=False):
    planned = greedy_cases(works)
    raw = evidence.load(attempt, attempt_pin)
    expected = HISTORICAL_ORACLE_SOURCE if historical else ORACLE_SOURCE
    if not historical and raw["case_oracle_sha256"] == COMPILED_PROFILE_B_ORACLE_SOURCE:
        require(raw.get("compiled_experts") is True, "compiled Profile B CPU receipt must select the compiled oracle")
        expected = COMPILED_PROFILE_B_ORACLE_SOURCE
    proof, identity = oracle_identity(raw, expected)
    rows = [row for row in raw["cases"] if row["profile"] == "B"] if historical else raw["cases"]
    keys = {row["reference_key"] for row in rows}
    require(len(keys) == len(rows) and keys <= planned.keys(), "CPU receipt contains unexpected Profile B requests")
    references = {}
    for row in rows:
        if row["status"] != "verified":
            continue
        key = row["reference_key"]
        name, call = planned[key]
        pin = row["case_receipt"]["sha256"]
        require(isinstance(pin, str), "Profile B CPU seal requires a detached SHA-256")
        seal = evidence.load(attempt.parent / "reference.cases" / f"{key}.json", pin)
        case = seal["case"]
        prepared = cpu_prepared(codec, works[name]["spec"], call, k=5 if historical else 0)
        prepared_file = f"B-{call['repetition']}.json" if historical else f"{key}.json"
        prepared_pin = case["prepared"]["sha256"]
        require(isinstance(prepared_pin, str)
                and evidence.load(attempt.parent / "prepared" / prepared_file, prepared_pin) == prepared,
                "independent CPU prepared request differs from the frozen Profile B body")
        ids = bench.token_ids(case["generated_ids"])
        finish = case["finish_reason"]
        require(seal["method"] == ORACLE_METHOD and seal["case_oracle_sha256"] == identity
                and seal["oracle"] == proof and all(row[k] == v for k, v in case.items())
                and case["reference_key"] == key and case["status"] == "verified"
                and case["profile"] == "B" and case["cell"] == name and case["lane"] == call["lane"]
                and case["rep"] == call["repetition"] and case["input_tokens"] == call["input_tokens"]
                and case["pinned_prompt_reproduced"] is True and case["prompt_ids_sha256"] == call["prompt_ids_sha256"]
                and case["generation_seed"] == call["body"]["seed"] and case["max_tokens"] == call["max_tokens"]
                and len(ids) == case["completion_tokens"] and case["output_ids_sha256"] == bench.ids_digest(ids)
                and finish == ending(ids, call["max_tokens"]), "independent CPU seal differs from the Profile B wire")
        verify_cpu_steps(case, prepared["prompt_ids"], ids)
        reply = {"utf8_sha256": bench.sha(codec.bpe.decode(ids, skip_special_tokens=True).encode("utf-8")),
                 "finish_reason": finish}
        references[key] = ids, reply, pin
    return references


def utc(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.utcoffset() is not None and stamp.utcoffset().total_seconds() == 0, "expected UTC handback clock")
    return stamp


def unix_ns(stamp):
    return (stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1) * 1000


def verify_rig(rows):
    require([tuple(row[:3]) for row in rows] == list(CARDS)
            and all(len(r) == 10 and (r[3].lower(), r[4], int(r[5]), float(r[6])) ==
                    ("0x20c210de", "8.0", 65536, 175) for r in rows), "wrong physical GPU ordinals, SM or power limit")


def handback(evidence, run, payload, inventory_pin, jobs):
    location = evidence.load(run / "locations.json")
    series = location["series"]
    rows = jobs["series"][series]["rows"]
    root = run / "run"
    selected = evidence.load(root / "selection.json")
    status = evidence.load(run / "remote-status.json")
    require(location["manifest_sha256"] == inventory_pin and
            (selected["schema"], selected["series"], selected["remote"], selected["jobs"]) ==
            ("hy4-w22-selection/v1", series, True, rows) and
            all(status[k] is True for k in ("takeover", "run_created", "restored")) and
            status["phase"] == "guarded-window", "capture has no matching physical window")
    remote = Path(location["work"])
    work_id = remote.name.removeprefix("w22-")
    require(remote.is_absolute() and ".." not in remote.parts and remote.name == "w22-" + UUID(work_id).hex,
            "invalid remote window path")
    seal = evidence.load(run / "handoff.json")
    pin = evidence.load(root / "snapshot-pin.json")["sha256"]
    before = evidence.load(root / "predecessor.json", pin)
    takeover = evidence.load(root / "takeover.json")
    after = evidence.load(root / "restored.json", seal["restored_sha256"])
    cleanup = evidence.load(root / "cleanup.json")
    require(takeover["snapshot_sha256"] == pin and not cleanup["errors"]
            and utc(takeover["started_utc"]) <= utc(after["checked_utc"]) <= utc(cleanup["finished_utc"])
            and utc(after["checked_utc"]) <= utc(seal["authenticated_utc"]),
            "window takeover and restoration do not agree")
    original_roster = evidence.load(run / "incumbent-roster.json")
    rig = evidence.load(root / "gpu-before.json")
    verify_rig(rig)
    restored = after["predecessor"]
    incumbent = evidence.load(payload / "provenance/w20-incumbent.json")
    require(bench.count(original_roster["pid"], "incumbent PID") > 1
            and original_roster["pid"] == before["engine"]["pid"]
            and seal["roster"]["pid"] == restored["engine"]["pid"] and restored["engine"]["pid"] > 1
            and original_roster["cards"] == seal["roster"]["cards"] == rig
            and str(UUID(before["boot_id"])) == str(UUID(restored["boot_id"]))
            and all(s[k] == incumbent[k] for s in (before, restored) for k in ("hostname", "launcher", "launcher_sha256"))
            and all(s[group][key] == value for s in (before, restored) for group in ("proxy", "engine")
                    for key, value in incumbent[group].items() if key not in ("pid", "start_ticks")),
            "restored Qwen engine, proxy, boot or rig differs from the captured incumbent")
    for file, digest in (("authenticated-before.txt", None), ("authenticated-restore.txt", seal["probe_sha256"])):
        lines = evidence.read(run / file, digest).decode().splitlines()
        require("authenticated models OK" in lines and "authenticated chat arithmetic OK 4" in lines,
                "authenticated model discovery or chat evidence is missing")
    if status["ok"]:
        require(evidence.load(root / "gpu-after.json") == rig, "rig changed during the campaign")
    return (series, rows, remote, rig, str(UUID(before["boot_id"])), status["ok"],
            (unix_ns(utc(takeover["started_utc"])), unix_ns(utc(after["checked_utc"]))))


def operator_window(evidence, run, remote, job, bounds, complete):
    root = run / "run"
    # Both guarded HTTP campaigns use the same pinned Python and W22 domains driver.
    base = Path("/mnt/cmpmodel/hy4-flash-data")
    bundle = remote / "payload"
    expected = [str(base / ".local/python/venv/bin/python"), "-B", str(bundle / job["binary"])]
    for word in job["arguments"]:
        expected.append(word.replace("@BUNDLE@", str(bundle)).replace("@RUN@", str(remote / "run"))
                        .replace("@BASE@", str(base)))
    expected.append("--execute")
    prefix = job["label"]
    require(evidence.load(root / f"{prefix}-operator-argv.json") == expected,
            "operator command differs from the selected guarded acquisition")
    exit_path = root / f"{prefix}-exit.json"
    if not exit_path.is_file() and not complete:
        return bounds, False
    result = evidence.load(exit_path)
    finished = unix_ns(utc(result["finished_utc"]))
    require(type(result["returncode"]) is int and (not complete or result["returncode"] == 0)
            and bounds[0] <= finished <= bounds[1], "operator exit differs from its guarded window")
    return (bounds[0], finished), True


def guard_clocks(evidence, run, job, boot, observed_exit, *, partial=False):
    records = [("takeover.json", "started_utc")]
    if observed_exit:
        records.append((job["label"] + "-exit.json", "finished_utc"))
    if not partial or (run / "run/cleanup.json").is_file():
        records.append(("cleanup.json", "finished_utc"))
    stamps = []
    for filename, field in records:
        row = evidence.load(run / "run" / filename)
        clock = row["clock"]
        before, after = clock["before_ns"], clock["after_ns"]
        require(clock["name"] == "CLOCK_MONOTONIC" and str(UUID(clock["boot_id"])) == boot
                and type(before) is int and type(after) is int and 0 < before <= after
                and (not stamps or stamps[-1][1] <= before), "invalid same-boot guard timestamps")
        stamps.append((before, after, unix_ns(utc(row[field]))))
    return stamps


@dataclass
class WorkerClock:
    """Constraints on realtime minus monotonic time over one worker's lifetime."""

    minimum: int
    maximum: int
    previous_ns: int

    @classmethod
    def from_worker(cls, record, stamps):
        start, ready, release = (record["launch_monotonic_ns"], record["first_health_monotonic_ns"],
                                 record["owners_released_monotonic_ns"])
        # Process launch precedes native startup. Listener readiness precedes the external health response.
        clock = cls(record["native_listener_ready_unix_ns"] - ready, record["native_start_unix_ns"] - start, ready)
        require(clock.minimum <= clock.maximum, "inconsistent native startup and health clock chronology")
        if stamps:
            end = release if release is not None else record["observed_until_monotonic_ns"]
            require(stamps[0][1] <= start <= ready <= end and (release is None or ready < release)
                    and (len(stamps) == 1 or end <= stamps[1][0]),
                    "worker lifetime falls outside the same-boot guarded operator window")
        for before, after, wall in stamps:
            clock.constrain(before, after, wall)
        return clock

    def constrain(self, before, after, wall):
        # ISO UTC is truncated to microseconds and is read between the two monotonic bounds.
        self.minimum = max(self.minimum, wall - after)
        self.maximum = min(self.maximum, wall + 999 - before)
        require(self.minimum <= self.maximum, "inconsistent native startup, health and guest clock chronology")

    def legacy_guard_coverage(self, record, bounds):
        launch, release = record["launch_monotonic_ns"], record["owners_released_monotonic_ns"]
        end = release if release is not None else record["observed_until_monotonic_ns"]
        possible_min = max(self.minimum, bounds[0] - launch)
        possible_max = self.maximum if bounds[1] is None else min(self.maximum, bounds[1] + 999 - end)
        require(possible_min <= possible_max, "worker lifetime falls outside the guarded operator window")
        return (release is not None and bounds[1] is not None and bounds[0] + 999 <= launch + self.minimum
                and release + self.maximum <= bounds[1])


def exclusive_lifetimes(intervals):
    ordered = sorted(intervals)
    require(all(a_boot != b_boot or a_stop <= b_start
                for (a_boot, _, a_stop), (b_boot, b_start, _) in zip(ordered, ordered[1:])),
            "same-boot exclusive GPU lifetimes overlap")


def ownership_coverage(raw, argv, pid, ticks, cards, launch, ready, release):
    previous = launch
    first_full = last_full = last_seen = None
    expected_cards = {card[1] for card in cards}
    for line in raw.splitlines():
        row = json.loads(line)
        stamp = row["monotonic_ns"]
        owners = row["gpu_owners"]
        assigned = {uuid for uuid, _ in owners}
        require(type(stamp) is int and previous <= stamp and (release is None or stamp < release)
                and row["launcher_pid"] == pid
                and row["listener_pid"] in (None, pid) and len(assigned) == len(owners)
                and assigned <= expected_cards and all(owner == pid for _, owner in owners),
                "foreign owner or clock in the serving ownership journal")
        previous = stamp
        if owners or row["listener_pid"] is not None:
            worker = row["worker"]
            require(worker["pid"] == worker["pgid"] == pid and worker["start_ticks"] == ticks
                    and worker["exe"] == argv[0] and worker["argv"] == argv, "worker epoch or command changed")
            last_seen = stamp
        if assigned == expected_cards and row["listener_pid"] == pid:
            if first_full is None:
                first_full = stamp
            last_full = stamp
        elif first_full is not None:
            raise ValueError("serving process lost a card or its listener during the capture")
    if first_full is None or not first_full <= ready <= last_full:
        require(release is None, "serving ownership journal does not cover both cards at readiness and during requests")
        return last_seen, None
    return last_seen, last_full


def check_owners(raw, argv, pid, ticks, cards, launch, ready, release):
    _, covered = ownership_coverage(raw, argv, pid, ticks, cards, launch, ready, release)
    return covered


def process_window(evidence, leg, stage, matrix, remote_domains, remote_leg, rig, boot, bounds):
    process = evidence.load(leg / "process.json")
    stop = evidence.load(leg / "stop.json")
    frozen, instance = process["frozen"], process["instance"]
    startup = evidence.load(leg / "http/observed-startup.json")
    hardware = evidence.load(leg / "rig.json")
    epoch_boot, epoch_pid, ticks = instance["process_epoch"].split("/")
    launch, ready, release = (startup["launch_monotonic_ns"], startup["first_health_monotonic_ns"],
                              stop["owners_released_monotonic_ns"])
    require(str(UUID(epoch_boot)) == str(UUID(stop["boot_id"])) == str(UUID(hardware["boot_id"])) == boot
            and int(epoch_pid) == stop["pid"] > 1 and ticks.isdecimal() and stop["owners_released"] is True
            and startup["instance"] == instance and startup["frozen"] == frozen
            and all(type(t) is int for t in (launch, ready, release)) and 0 < launch <= ready < release,
            "serving clock, process epoch or release differs")
    env = hardware["environment"]
    require(hardware["columns"] == EXPECTED_RIG_COLUMNS and hardware["devices"] == rig
            and env["LD_PRELOAD"] is None and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
            and env["CUDA_VISIBLE_DEVICES"] in (None, "0,1", ",".join(row[1] for row in rig))
            and frozen["binary_sha256"] == matrix["elf_sha256"] == ELF and frozen["device_ordinals"] == [0, 1]
            and frozen["k"] == stage["k"] and frozen["verification_policy"] == stage["policy"]
            and frozen["round_trace"] is frozen["trace_experts"] is (stage["mode"] == "routes")
            and frozen["nvtx"] is False, "serving rig, ELF, ordinals or observer differs")
    values = {"@PROFILE@": stage["profile"], "@PREFIX@": "0", "@BUNDLE@": str(remote_domains),
              "@LEG@": str(remote_leg), "@INSTANCE@": remote_leg.parent.name + "-" + remote_leg.name}
    template = matrix["argv"]
    args = []
    for word in template:
        for key, value in values.items():
            word = word.replace(key, value)
        args.append(word)
    for flag, value in (("--dfly-k", str(stage["k"])), ("--hy4-verify", stage["policy"])):
        args[args.index(flag) + 1] = value
    remove = []
    if not stage["k"]:
        remove.extend(("--hy4-verify", "--dfly2-package", "--dfly2-manifest-sha256", "--dfly2-cubin",
                       "--dfly2-cubin-sha256", "--dfly2-arithmetic"))
    if stage["mode"] == "off":
        remove.append("--round-trace")
    for flag in remove:
        idx = args.index(flag)
        del args[idx:idx + 2]
    if stage["mode"] == "routes":
        args.append("--trace-experts")
    argv = [str(remote_domains / "sm80-serve"), *args, "--startup-trace",
            str(remote_leg / "startup-trace.jsonl"), "--execute"]
    require(process["argv"] == argv and instance["instance_id"] == argv[argv.index("--instance-id") + 1],
            "frozen W17 argv or acquisition instance differs")
    options = bench.serving_launch_options(argv)
    files = matrix["files"]
    expected_artifacts = {path.removeprefix("packs/"): pin for path, pin in files.items()
                          if path.startswith("packs/") and path.split("/")[1] in SERVING_PACKS
                          and (path.endswith(".cubin") or path.endswith("/manifest.json"))}
    expected_artifacts["rope_phase_cache"] = files["packs/hy4-phases-v1.bin"]
    packages = ["rank0", "rank1"]
    if stage["k"]:
        expected_artifacts.update(dfly2_cubin=files["dfly/dfly-serving-v1.cubin"],
                                  dfly2_kernel_manifest=files["dfly/manifest.json"])
        packages.append("dfly2")
    require(frozen["artifacts"] == expected_artifacts
            and frozen["manifests"] == {p: options[f"--{p}-manifest-sha256"] for p in packages},
            "W17 package or loaded artifact pins differ")
    evidence.read(leg / "startup-trace.jsonl")
    report = startup_trace.read_trace(leg / "startup-trace.jsonl", leg / "http/observed-startup.json")
    public.route_matrix.process_contract(process, report["start"]["identity"])
    start = report["start"]["unix_ns"]
    elapsed = report["finish"]["elapsed_ns"]
    require(0 < elapsed <= ready - launch and bounds[0] <= start
            and start + elapsed + (release - ready) <= bounds[1] + 999,
            "native startup or ownership release falls outside the guarded operator window")
    last_owned = check_owners(evidence.read(leg / "owned-process-samples.jsonl"), argv, int(epoch_pid), ticks,
                              rig, launch, ready, release)
    info = process_record(process)
    return process, {**info, "source": evidence.name(leg / "process.json"), "boot_id": boot,
                     "launch_monotonic_ns": launch, "first_health_monotonic_ns": ready,
                     "owners_released_monotonic_ns": release, "last_owned_sample_monotonic_ns": last_owned,
                     "native_start_unix_ns": start, "native_listener_ready_unix_ns": start + elapsed}


def verify_leg(evidence, leg, stage, required, complete):
    path = leg / "leg.json"
    if not path.is_file():
        require(not complete, f"successful window is missing a sealed leg: {stage['id']}")
        return None
    receipt = evidence.load(path)
    require(receipt["stage"] == stage and required <= receipt["sha256"].keys(), "incomplete or wrong leg seal")
    for name, pin in receipt["sha256"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "leg seal source escapes the leg")
        evidence.read(leg / name, pin)
    return receipt["sha256"]


def wave_boundary(evidence, path, bounds, process, previous_utc, clock):
    row = evidence.load(path)
    health = row["health"]
    cards = row["gpu_rows"]
    wall = unix_ns(utc(row["utc"]))
    mono = row["monotonic_ns"]
    require(health["status"] == "ok" and health["busy"] is False and health["inflight"] == 0
            and [gpu[0] for gpu in cards] == ["0", "1"] and all(float(gpu[4]) == 175 for gpu in cards)
            and type(mono) is int and process["native_listener_ready_unix_ns"] <= wall + 999 and wall <= bounds[1],
            "wave boundary has a busy listener or wrong GPU ordinals or power")
    require(previous_utc <= wall + 999 and clock.previous_ns <= mono, "wave UTC chronology or worker lifetime reversed")
    # The older idle writer reads UTC first. The previous boundary (or health) preceded that read.
    clock.constrain(clock.previous_ns, mono, wall)
    clock.previous_ns = mono
    return mono / 1e9, wall


def replay_wave(evidence, wave, name, calls, work, process, last, released, *, routes, codec=None):
    data = evidence.load(wave / "wave.json")
    packet = evidence.load(wave / "packet.json")
    transition = work.get("transition", False)
    require(packet["calls"] == calls and packet["workload"] == name and packet["process"] == process
            and packet["timeout"] == work["request_timeout"] and packet.get("transition", False) == transition
            and (packet["trace"] is not None) == routes
            and data.get("release_after_leader_content", False) == transition
            and data["observer"] == ("round-and-router" if routes else "off"),
            "wave does not match its frozen calls, process or observer")
    rows = []
    starts, ends = [], []
    for call, sample in zip(calls, data["samples"], strict=True):
        lane = wave / f"lane-{call['lane']:02d}"
        evidence.read(lane / "request.json", call["request_sha256"])
        stream = evidence.read(lane / "response.sse", sample["raw_sse_sha256"])
        evidence.read(lane / "prompt.json")
        require(stream.rstrip().splitlines()[-1:] == [b"data: [DONE]"], "invalid terminal stream event")
        require((sample["trace"] is not None) == routes and
                (sample["workload"], sample["repetition"], sample["phase"], sample["lane"]) ==
                (name, call["repetition"], call["phase"], call["lane"])
                and sample["client_id"] == client_id(name, call), "wrong wave sample scope or order")
        if not routes:
            require(data["trace_segment"] is None and data["fully_prefilled_residency"] is None
                    and not data["decode_groups"], "ordinary wave contains native observer metrics")
        row = request_metrics(call, sample, lane, process, codec)
        starts.append(sample["send_monotonic_s"])
        ends.append(sample["done_monotonic_s"])
        native = None
        if routes:
            trace = sample["trace"]
            rounds = trace["rounds"]
            elapsed = math.fsum(r["elapsed_ms"] for r in rounds) if rounds and all(
                r["elapsed_ms"] is not None for r in rounds) else None
            native = {"observer": "round-and-router", "forward_E_eff": trace["forward_E_eff"],
                      "singleton_lane_round_ms": elapsed, "traced_decode_tok_s": (
                          1000 * sum(r["emitted"] for r in rounds) / elapsed if elapsed else None)}
        rows.append({"request_sha256": row["request_sha256"], "prompt_ids_sha256": row["prompt_ids_sha256"],
                     "output_ids_sha256": row["output_ids_sha256"], "reply_utf8_sha256": bench.sha(sample["content"].encode()),
                     "response_id": row["response_id"], "finish_reason": row["finish_reason"],
                     "prompt_tokens": row["input_tokens"], "cached_tokens": row["cached_tokens"],
                     "completion_tokens_including_eos": row["completion_tokens"], "repetition": row["repetition"],
                     "lane": call["lane"], "temperature": row["temperature"], "seed": call["body"]["seed"],
                     "max_output_tokens": call["max_tokens"], "answer_kind": call["answer_kind"],
                     "semantic_constraints_passed": row["semantic_constraints_passed"], "sse_sha256": row["raw_sse_sha256"],
                     "first_content_seconds": row["ttft_first_content_s"], "http_wall_seconds": row["http_wall_s"],
                     "post_first_content_estimate_tok_s": row["historical_stream_decode_estimate_tok_s"],
                     "post_first_output_tokens_per_s": row["post_first_output_tokens_per_s"],
                     "end_to_end_tok_s": row["completion_tokens"] / row["http_wall_s"],
                     "native_trace": native, "verification": row["verification"]})
    wall = max(ends) - min(starts)
    rate = sum(row["completion_tokens_including_eos"] for row in rows) / wall
    require(last <= min(starts) <= max(starts) < min(ends) <= max(ends) <= released
            and data["wall_s"] == wall and data["aggregate_completion_tok_s"] == rate
            and data["client_start_spread_s"] == max(starts) - min(starts), "wave clock, overlap or aggregate differs")
    if transition:
        leader_first = data["samples"][0]["first_content_at"]
        require(len(starts) == 4 and all(start >= leader_first for start in starts[1:]),
                "transition follower started before leader content")
    return rows, {"http_wall_seconds": wall, "aggregate_end_to_end_tok_s": rate,
                  "client_start_spread_s": max(starts) - min(starts),
                  "common_client_overlap_seconds": min(ends) - max(starts) if len(rows) > 1 else None}


def compare_reply(call, row, references):
    if call["body"]["temperature"] != 0:
        return None
    ref = references.get(reference_key(call))
    if ref is None:
        return {"ids_equal": None, "utf8_equal": None, "finish_equal": None, "case_sha256": None}
    ids, reply, pin = ref
    return {"ids_equal": row["output_ids_sha256"] == bench.ids_digest(ids),
            "utf8_equal": row["reply_utf8_sha256"] == reply["utf8_sha256"],
            "finish_equal": row["finish_reason"] == reply["finish_reason"], "case_sha256": pin}


def cell_metrics(record):
    return {**{key: distribution([row[key] for row in record["samples"] if row[key] is not None])
               for key in SAMPLE_METRICS},
            "aggregate_end_to_end_tok_s": distribution([wave["aggregate_end_to_end_tok_s"] for wave in record["wave_metrics"]]),
            **dict.fromkeys(ABSENT_METRICS)}


def ready_cell(record):
    waves = record["wave_metrics"]
    samples = record["samples"]
    return (
        len(waves) == bench.MIN_REPS and all(wave["idle_boundary_complete"] for wave in waves)
        and bool(samples) and all(
            row["semantic_constraints_passed"] and (row["independent_greedy"] is None or all(
                row["independent_greedy"][key] is True for key in ("ids_equal", "utf8_equal", "finish_equal")))
            for row in samples
        )
    )


def qualify_aba(arms, k):
    policy = bench.launch_verification(k, "serial-q1" if k else None)
    expected = [(f"{i:02d}-{p.lower()}-{policy}-off", p, k, "off") for i, p in enumerate("ABA", 1)]
    require([(arm["stage"]["id"], arm["stage"]["profile"], arm["stage"]["k"], arm["stage"]["mode"])
             for arm in arms] == expected, "expected frozen ordinary A/B/A order")
    require(len({a["record"]["boot_id"] for a in arms}) == 1 and
            len({a["epoch"] for a in arms}) == 3 and len({a["hardware_id"] for a in arms}) == 1
            and all(a["record"]["owners_released_monotonic_ns"] <= b["record"]["launch_monotonic_ns"]
                    for a, b in zip(arms, arms[1:])), "A/B/A launches and releases overlap, reuse a process or cross boots")


def install_metrics(report, profile, name, k, ids, *, aba=False):
    matrix_row = report["original_matrix"][profile][name]
    records = [report["observations"][oid] for oid in ids]
    if not all(ready_cell(record) for record in records):
        return
    parity = None
    if aba:
        matched = list(zip(*(record["samples"] for record in records), strict=True))
        parity = {key: all(len({row[key] for row in rows}) == 1 for rows in matched) for key in PAIR_FIELDS}
        require(all(parity[key] for key in PAIR_FIELDS[:2]), "A/B/A request bytes or prompt IDs differ")
        if name.endswith("-greedy"):
            require(all(parity.values()), "greedy A/B/A replies differ")
    if matrix_row["metrics"] is None:
        matrix_row["metrics"] = {"0": None, "5": None}
    entries = matrix_row["metrics"]
    require(not aba or entries[str(k)] is None, "multiple A/B/A qualifications for one cell and draft policy")
    if entries[str(k)] is None:
        entries[str(k)] = {"qualification": "ordinary_profile_aba" if aba else "ordinary_profile_b_six_waves",
                           "scope": "HTTP measurements with frozen wire and semantic checks",
                           "full_phase3_qualification": None, "aba_equality": parity,
                           "observation_ids": [], "per_observation": {}}
    entry = entries[str(k)]
    entry["observation_ids"].extend(ids)
    entry["per_observation"].update({oid: cell_metrics(record) for oid, record in zip(ids, records, strict=True)})
    matrix_row["missing_reason"] = None


def replay_capture(report, evidence, run, campaign, refs, codec):
    payload, domains, matrix, jobs, inventory_pin, matrix_pin, works = campaign
    series, jobs_rows, remote, rig, boot, complete, bounds = handback(evidence, run, payload, inventory_pin, jobs)
    grouped = matrix_pin == GROUPED_MATRIX
    require(series.startswith("grouped-") if grouped else series in matrix["selections"], "unexpected Phase 3 series")
    job, = jobs_rows
    root = run / "run" / job["label"]
    remote_root = remote / "run" / job["label"]
    capture = {"source": evidence.name(run / "handoff.json"), "series": series, "work_id": remote.name,
               "takeover_unix_ns": bounds[0], "restored_unix_ns": bounds[1],
               "controller_completed": complete, "completed_arms": [], "incomplete_arms": []}
    selection_path = root / "selection.json"
    if not selection_path.is_file():
        require(not complete, "successful capture lacks its HTTP selection")
        return capture, []
    selection = evidence.load(selection_path)
    bounds, observed_exit = operator_window(evidence, run, remote, job, bounds, complete)
    stamps = guard_clocks(evidence, run, job, boot, observed_exit) if inventory_pin in CLOCK_PINS.values() else []
    if stamps:
        capture.update(boot_id=boot, takeover_monotonic_ns=stamps[0][0], cleanup_monotonic_ns=stamps[-1][1])
    stages = matrix["selections"][series]
    names = dict.fromkeys(name for stage in stages for name in stage["workloads"])
    require(selection["select"] == series and selection["plan_sha256"] == matrix_pin
            and selection["stages"] == stages
            and selection["workload_sha256"] == {name: matrix["files"][f"bodies/{name}.json"] for name in names},
            "capture differs from the sealed Phase 3 selection")
    handoff_id = bench.file_digest(run / "handoff.json")[:16]
    arms = []
    for stage in stages:
        stage_id = stage["id"]
        leg = root / stage_id
        routes = stage["mode"] == "routes"
        required = {"process.json", "rig.json", "http/observed-startup.json", "startup-trace.jsonl",
                    "owned-process-samples.jsonl"}
        if grouped:
            required |= {"progress.jsonl", "stop.json"}
        if routes:
            required.add("rounds.jsonl")
        sealed = verify_leg(evidence, leg, stage, required, complete)
        if not (leg / "process.json").is_file() or not (leg / "stop.json").is_file() or (routes and sealed is None):
            require(not complete, "successful stage has no process/release evidence")
            capture["incomplete_arms"].append(stage_id)
            continue

        process, record = process_window(evidence, leg, stage, matrix, remote / "payload/domains",
                                         remote_root / stage_id, rig, boot, bounds)
        clock = WorkerClock.from_worker(record, stamps)
        process_id = f"W17-phase3-{handoff_id}/{stage_id}"
        require(process_id not in report["processes"], "same physical evidence supplied twice")
        report["processes"][process_id] = record
        arm = {"stage": stage, "record": record, "epoch": process["instance"]["process_epoch"],
               "hardware_id": process["frozen"]["hardware_id"], "leg": leg, "observations": {},
               "ready": sealed is not None and observed_exit}
        arms.append(arm)
        capture["completed_arms" if sealed else "incomplete_arms"].append(stage_id)

        grouped_rows = {}
        if grouped and sealed is not None:
            assessed = public.assess(domains / "matrix.json", matrix_pin, root, domains / "reference.json",
                                     stage_ids=[stage_id])
            public_rows = {(r["stage"], r["request_sha256"]): r for r in assessed["samples"]}
            require(len(public_rows) == 72, "grouped public checker returned the wrong coverage")
            replayed = replay_stage(domains / "matrix.json", root, stage, public_rows, codec)
            grouped_rows = {row["request_sha256"]: row for row in replayed}

        observed_waves = set()
        observed_responses = set()
        last = record["first_health_monotonic_ns"] / 1e9
        release = record["owners_released_monotonic_ns"] / 1e9
        last_utc = record["native_listener_ready_unix_ns"]
        missing_wave = False
        for name in stage["workloads"]:
            work = works[name]
            longest = max((call for (calls,) in work["waves"] for call in calls),
                          key=lambda call: call["input_tokens"] + call["max_tokens"])
            admission = evidence.load(leg / f"{name}-dry.json")
            request = admission["request"]
            require(admission["mode"] == "dry_run" and admission["profile"] == stage["profile"]
                    and request["generation_executed"] is False and request["stream"]
                    and request["prompt_tokens"] == longest["input_tokens"]
                    and request["max_tokens"] == longest["max_tokens"],
                    "detached native preflight does not admit the frozen workload")
            check_native_sampling(longest, stage["k"], request)
            samples, waves, sources = [], [], [evidence.name(domains / f"bodies/{name}.json")]
            for (calls,) in work["waves"]:
                rep = calls[0]["repetition"]
                wave = leg / name / f"{rep:02d}-single"
                path = wave / "wave.json"
                if not path.is_file():
                    require(sealed is None, f"sealed leg omitted {name} repetition {rep}")
                    missing_wave = True
                    continue
                require(not missing_wave, "completed wave follows a missing wave")
                relative = path.relative_to(leg).as_posix()
                observed_waves.add(relative)
                require(sealed is None or relative in sealed, "unsealed completed wave")
                before, last_utc = wave_boundary(evidence, wave / "before.json", bounds, record, last_utc, clock)
                after_path = wave / "after.json"
                bounded = after_path.is_file()
                after = release
                if bounded:
                    after, last_utc = wave_boundary(evidence, after_path, bounds, record, last_utc, clock)
                require(last <= before < after <= release and (bounded or sealed is None),
                        "wave idle boundaries overlap, fall outside the process or are incomplete")
                last_owned = record["last_owned_sample_monotonic_ns"] / 1e9
                rows, metrics = replay_wave(evidence, wave, name, calls, work, process, before,
                                            min(after, last_owned) if bounded else after, routes=routes, codec=codec)
                metrics["idle_boundary_complete"] = bounded
                last = after
                sources.append(evidence.name(path))
                for call, row in zip(calls, rows, strict=True):
                    require(row["response_id"] not in observed_responses, "response reused within one process")
                    observed_responses.add(row["response_id"])
                    row["reference_key"] = reference_key(call)
                    row["independent_greedy"] = compare_reply(call, row, refs)
                    if matrix_pin == B_EXTENDED_MATRIX:
                        row["expected_effective_sampling"] = sampling(call, stage["k"])
                    if grouped_rows:
                        original = grouped_rows[row["request_sha256"]]
                        require(row["post_first_output_tokens_per_s"] == original["post_first_output_tokens_per_s"]
                                and row["semantic_constraints_passed"] is original["semantic_constraints_passed"],
                                "grouped progress and raw wave differ")
                samples.extend(rows)
                waves.append(metrics)
            if samples:
                oid = f"{process_id}/{name}"
                observation(report, oid, process_id, name, samples, sources,
                            waves=len(waves), wave_metrics=waves, stage_sealed=sealed is not None,
                            http_performance_scope="expert_routes_enabled" if routes else "trace_disabled")
                arm["observations"][name] = oid
                profile = stage["profile"]
                if name in report["original_matrix"][profile]:
                    cell = report["original_matrix"][profile][name]
                    cell["observation_ids"].append(oid)
                    if cell["metrics"] is None:
                        cell["missing_reason"] = (
                            "The retained ordinary A/B/A or the independent greedy and semantic checks are incomplete."
                            if grouped else "The retained ordinary capture lacks six semantically valid, complete waves.")
                        if not grouped and work.get("spec", {}).get("sampling") == "greedy":
                            cell["missing_reason"] += " Each greedy request also needs a matching independent CPU reply."
        require(observed_waves == {path.relative_to(leg).as_posix() for path in leg.glob("*/*/wave.json")},
                "unknown completed wave in the physical capture")
        covered = bool(stamps) or clock.legacy_guard_coverage(record, bounds)
        record["acquisition_clock"] = {"basis": "same-boot guard" if stamps else "bounded UTC conversion",
                                       "offset_range_ns": [clock.minimum, clock.maximum],
                                       "lifetime_verified": covered}
        arm["ready"] = arm["ready"] and covered
        if not grouped and observed_exit and covered:
            for name, oid in arm["observations"].items():
                install_metrics(report, "B", name, stage["k"], [oid])
        if not covered:
            for name in arm["observations"]:
                cell = report["original_matrix"].get(stage["profile"], {}).get(name)
                if cell is not None and cell["metrics"] is None:
                    cell["missing_reason"] = "The legacy guest clock readings cannot resolve the worker's guard boundary."
    return capture, arms


def install_grouped(report, arms):
    for k in (0, 5):
        ordinary = [arm for arm in arms if arm["stage"]["k"] == k and arm["stage"]["mode"] == "off"]
        if not ordinary:
            continue
        positions = [int(arm["stage"]["id"][:2]) for arm in ordinary]
        require(positions == sorted(set(positions)), "grouped captures were supplied in invalid A/B/A order")
        if len(ordinary) > 1:
            require(len({arm["record"]["boot_id"] for arm in ordinary}) == 1 and all(
                a["record"]["owners_released_monotonic_ns"] <= b["record"]["launch_monotonic_ns"]
                for a, b in zip(ordinary, ordinary[1:])), "grouped captures overlap or cross boots")
        if len(ordinary) < 3 or not all(arm["ready"] for arm in ordinary):
            continue
        qualify_aba(ordinary, k)
        for left, right in ((0, 1), (1, 2), (0, 2)):
            compare_legs(ordinary[left]["leg"], ordinary[right]["leg"])
        for name in ordinary[0]["observations"]:
            install_metrics(report, "A", name, k, [arm["observations"][name] for arm in ordinary], aba=True)


def ingest(report, archive, args):
    evidence = Evidence(archive, args.phase3_evidence_root)
    payload, domains, matrix, jobs = plan(evidence, archive.root / GROUPED, GROUPED_INVENTORY, GROUPED_MATRIX)
    original = evidence.load(payload / ORIGINAL, ORIGINAL_MATRIX)
    require(original["elf_sha256"] == ELF, "original matrix has the wrong ELF")
    works = original_a_works(evidence, domains, matrix)
    references = independent_replies(evidence, domains, matrix, works, args.cpu_attempt, args.cpu_attempt_sha256)
    codec = bench.Codec(archive.root / "hy4-serve-language") if args.grouped_run or args.profile_b_bundle else None
    grouped = {GROUPED_INVENTORY: (payload, domains, matrix, jobs, GROUPED_INVENTORY, GROUPED_MATRIX, works)}
    grouped_captures, grouped_arms = [], []
    for run in args.grouped_run:
        pin = evidence.load(run / "locations.json")["manifest_sha256"]
        if pin == GROUPED_CLOCK_INVENTORY and pin not in grouped:
            clock_plan = plan(evidence, archive.root / GROUPED_CLOCK, pin, GROUPED_MATRIX)
            grouped[pin] = (*clock_plan, pin, GROUPED_MATRIX, works)
        require(pin in grouped, "unknown grouped Phase 3 inventory")
        capture, arms = replay_capture(report, evidence, run, grouped[pin], references, codec)
        grouped_captures.append(capture)
        grouped_arms.extend(arms)
    if grouped_arms:
        install_grouped(report, grouped_arms)
    grouped_report = report["grouped_four_domain_campaign"]
    grouped_report["independent_cpu_greedy_cases_checked"] = len(references)
    grouped_report["independent_cpu_case_seals"] = {key: refs[2] for key, refs in sorted(references.items())}
    if args.cpu_attempt:
        grouped_report["independent_cpu_continuation"] = evidence.name(args.cpu_attempt)
    if grouped_arms:
        grouped_report["physical_observations"] = [oid for arm in grouped_arms for oid in arm["observations"].values()]
        grouped_report["timing_missing_reason"] = None
    if grouped_captures:
        grouped_report["physical_captures"] = grouped_captures

    profile_b_captures, b_arms = [], []
    b_campaigns = {}
    b_refs = {}
    for bundle in args.profile_b_bundle:
        inventory_pin = bench.sha(evidence.read(bundle / "payload/inventory.json"))
        require(inventory_pin in B_PINS and inventory_pin not in b_campaigns,
                "unknown or duplicate Profile B inventory")
        matrix_pin = B_PINS[inventory_pin]
        payload, b_domains, b_matrix, jobs = plan(evidence, bundle, inventory_pin, matrix_pin)
        b_works = {name: evidence.load(b_domains / f"bodies/{name}.json", b_matrix["files"][f"bodies/{name}.json"])
                   for name in b_matrix["workloads"]}
        b_campaigns[inventory_pin] = (payload, b_domains, b_matrix, jobs, inventory_pin, matrix_pin, b_works)
    extended = next((c for c in b_campaigns.values() if c[5] == B_EXTENDED_MATRIX), None)
    if extended:
        b_refs = profile_b_replies(evidence, extended[-1], codec, archive.root / HISTORICAL_CPU_ATTEMPT,
                                   HISTORICAL_CPU_PIN, historical=True)
        snapshot = evidence.load(extended[1] / "reference.json", extended[2]["files"]["reference.json"])
        require(snapshot["cases"].keys() == b_refs.keys()
                and all(ref == (snapshot["cases"][key], snapshot["replies"][key], snapshot["case_receipts"][key])
                        for key, ref in b_refs.items()), "Profile B snapshot differs from authenticated CPU replies")
    for attempt, pin in zip(args.profile_b_cpu_attempt, args.profile_b_cpu_attempt_sha256, strict=True):
        require(extended is not None, "Profile B CPU replies require the pinned extended matrix")
        more = profile_b_replies(evidence, extended[-1], codec, attempt, pin)
        for key, ref in more.items():
            require(b_refs.get(key, ref)[:2] == ref[:2],
                    f"independent CPU continuation changed a frozen reply: {key}")
            b_refs.setdefault(key, ref)
    for run in args.profile_b_run:
        pin = evidence.load(run / "locations.json")["manifest_sha256"]
        require(pin in b_campaigns, "Profile B acquisition has no matching pinned bundle")
        campaign = b_campaigns[pin]
        capture, arms = replay_capture(report, evidence, run, campaign,
                                       b_refs if campaign[5] == B_EXTENDED_MATRIX else {}, codec)
        profile_b_captures.append(capture)
        b_arms.extend(arms)
    if b_campaigns:
        matrices = [evidence.name(c[1] / "matrix.json") for c in b_campaigns.values()]
        campaign_report = {"matrix": matrices[0]} if len(matrices) == 1 else {"matrices": matrices}
        campaign_report.update(original_matrix_sha256=ORIGINAL_MATRIX, physical_captures=profile_b_captures)
        if extended:
            planned = greedy_cases(extended[-1])
            campaign_report.update(independent_cpu_greedy_cases_planned=len(planned),
                                   independent_cpu_greedy_cases_checked=len(b_refs),
                                   independent_cpu_greedy_cases_missing=len(planned) - len(b_refs),
                                   independent_cpu_case_seals={key: ref[2] for key, ref in sorted(b_refs.items())})
            continuations = list(dict.fromkeys(evidence.name(attempt) for attempt in args.profile_b_cpu_attempt))
            if len(continuations) == 1:
                campaign_report["independent_cpu_continuation"] = continuations[0]
            elif continuations:
                campaign_report["independent_cpu_continuations"] = continuations
        report["profile_b_concurrency_campaign"] = campaign_report
    epochs = [arm["epoch"] for arm in grouped_arms + b_arms]
    require(len(epochs) == len(set(epochs)), "same process epoch appears in multiple physical captures")
    exclusive_lifetimes((r["boot_id"], r["launch_monotonic_ns"], r["owners_released_monotonic_ns"])
                        for r in (arm["record"] for arm in grouped_arms + b_arms))
    windows = sorted(grouped_captures + profile_b_captures, key=lambda capture: capture["takeover_unix_ns"])
    exclusive_lifetimes((c["boot_id"], c["takeover_monotonic_ns"], c["cleanup_monotonic_ns"])
                        for c in windows if "takeover_monotonic_ns" in c)
    require(len({c["work_id"] for c in windows}) == len(windows)
            and all(a["restored_unix_ns"] <= b["takeover_unix_ns"] for a, b in zip(windows, windows[1:])),
            "duplicate or overlapping exclusive GPU acquisitions")
    samples = [sample for arm in grouped_arms + b_arms for oid in arm["observations"].values()
               for sample in report["observations"][oid]["samples"]]
    for key in ("response_id", "sse_sha256"):
        require(len({row[key] for row in samples}) == len(samples),
                f"one physical response appears in multiple acquisitions ({key})")
    evidence.merge_sources()
    counts = report["counts"]
    counts["processes"] = len(report["processes"])
    counts["observations"] = len(report["observations"])
    for arm in grouped_arms + b_arms:
        for oid in arm["observations"].values():
            n = report["observations"][oid]["requests"]
            counts["http_requests"] += n
            counts["http_requests_on_frozen_elf"] += n
            counts["benchmark_requests_with_raw_sse"] += n
    counts["original_matrix_cells_with_frozen_metrics"] = sum(
        cell["metrics"] is not None for rows in report["original_matrix"].values() for cell in rows.values())
    counts["source_files"] = len(archive.sources)
    report["source_sha256"] = dict(sorted(archive.sources.items()))
