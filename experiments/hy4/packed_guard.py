"""Read the W22 acquisition envelope used by the packed attention jobs."""
import csv
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from uuid import UUID

BASE = Path("/mnt/cmpmodel/hy4-flash-data")
PYTHON = BASE / ".local/python/venv/bin/python"
CARDS = (
    ("0", "GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "00000000:01:00.0"),
    ("1", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8", "00000000:02:00.0"),
)
RESTORE = 765
GUARD_RESTORE_AND_DRAIN = 645
HTTP_CAP = 19_350
MAX_GPU_MIB = 61_440
CUT_CAP = 600
CUT_MIB = 2048
CUT_SEAL = "15973170c3648fceb344700a3fdcf54bf47a0d0b05322ac1bd777c18a4adb193"
CUT_PREFLIGHT = "3847de21aa1f414a87b9e8908e54f063f123e4d73462c06db601e642002c81ff"
WIDE_CAP = 600
WIDE_SERIES = re.compile(r"packed-wide-[0-9]{2}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_prefill_time(trace, first_content_seconds):
    """Every committed ticket of this cold serial request precedes its first streamed token."""
    clock = "monotonic_ns_since_trace_open"
    require(trace["prefill_clock"] == trace["residency"]["clock"] == clock,
            "native prefill and residency use different clocks")
    tickets = trace["prefill_forwards"]
    require(tickets, "missing committed prefill tickets")
    first_start = tickets[0]["start_ns"]
    end = 0
    for ticket in tickets:
        start, elapsed = ticket["start_ns"], ticket["elapsed_ns"]
        require(type(start) is int and type(elapsed) is int and end <= start and elapsed > 0
                and ticket.get("pair") is None, "invalid serial prefill interval")
        end = start + elapsed
    committed = trace["residency"]["start_ns"]
    require(type(committed) is int and end <= committed
            and (committed - first_start) / 1e9 <= first_content_seconds,
            "time to first content is shorter than the joined native prefill")


def check_worker_order(workers):
    previous_release = 0
    minimum_boot_offset = 0
    for start, release, boot_before, boot_after, spawned in workers:
        require(previous_release <= start, "owned arm lifetimes overlap or are reordered")
        # The BOOTTIME reads are inside the MONOTONIC bracket for Popen. Suspend
        # can increase the difference between these clocks on a boot.
        require(minimum_boot_offset <= boot_before - start, "same-boot clock offset regressed between workers")
        minimum_boot_offset = max(minimum_boot_offset, boot_after - spawned)
        previous_release = release


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def job_for(series, campaign_pin=None, *, wide_seal=None):
    if WIDE_SERIES.fullmatch(series):
        require(wide_seal is not None, "wide component job requires a sealed replay")
        return dict(kind="operator", label="packed-consumer", binary="run_packed_wide.py",
                    arguments=["--bundle", "@BUNDLE@/packed-consumer", "--seal", wide_seal,
                               "--raw", "@RUN@/packed-consumer-raw", "--series", series],
                    timeout_seconds=WIDE_CAP, max_mib=CUT_MIB)
    if series == "packed-cuts":
        return dict(kind="operator", label="packed-consumer", binary="run_packed_consumer.py",
                    arguments=["--bundle", "@BUNDLE@/packed-consumer", "--seal", CUT_SEAL,
                               "--raw", "@RUN@/packed-consumer-raw", "--cut-extension"],
                    timeout_seconds=CUT_CAP, max_mib=CUT_MIB)
    return dict(kind="operator", label="trained-kv", binary="trained/measure.py",
                arguments=["--case", "14K-50", "--plan-sha256", campaign_pin, "--run", "@RUN@/trained"],
                preflight_args=["--preflight"], timeout_seconds=HTTP_CAP, max_mib=MAX_GPU_MIB)


def operator_argv(work, job):
    bundle, run = work / "payload", work / "run"
    args = [word.replace("@BUNDLE@", str(bundle)).replace("@RUN@", str(run)) for word in job["arguments"]]
    return [str(PYTHON), "-B", str(bundle / job["binary"]), *args, "--execute"]


def selected_job(run, payload, series):
    pin = digest(payload / "trained/campaign.json") if series == "14K-50" else None
    wide_seal = digest(payload / "packed-consumer/inventory.json") if WIDE_SERIES.fullmatch(series) else None
    job = job_for(series, pin, wide_seal=wide_seal)
    inventory = read(payload / "inventory.json")
    require(digest(payload / "jobs.json") == inventory["jobs.json"]["sha256"], "sealed job table differs")
    table = read(payload / "jobs.json")["series"][series]
    selection = read(run / "selection.json")
    pause = selection["pause_seconds"]
    minimum = job["timeout_seconds"] + RESTORE
    require(table["rows"] == [job] and table["min_pause"] == minimum
            and selection == dict(schema="hy4-w22-selection/v1", series=series,
                                  remote=True, pause_seconds=pause, jobs=[job])
            and type(pause) is int and pause >= minimum, "guarded job or approved resource bounds differ")
    return job, pause


def utc_ns(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.utcoffset() == timedelta(0), "expected UTC acquisition time")
    return (stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1) * 1000


def clock_stamp(row, field, boot):
    clock = row["clock"]
    before, after = clock["before_ns"], clock["after_ns"]
    require(clock["name"] == "CLOCK_MONOTONIC" and clock["boot_id"] == boot
            and type(before) is int and type(after) is int and 0 < before <= after,
            "invalid same-boot guard timestamps")
    return before, after, utc_ns(row[field])


def guard_window(archive, payload, series):
    run = archive / "run"
    job, pause = selected_job(run, payload, series)
    location = read(archive / "locations.json")
    work = Path(location["work"])
    require(location["series"] == series and location["manifest_sha256"] == digest(payload / "inventory.json")
            and work.is_absolute() and ".." not in work.parts
            and work.name == "w22-" + UUID(work.name.removeprefix("w22-")).hex,
            "guarded acquisition belongs to another series, inventory or window")
    boot = read(run / "predecessor.json")["boot_id"]
    require(str(UUID(boot)) == boot, "invalid guard boot")
    label = job["label"]
    require(read(run / f"{label}-operator-argv.json") == operator_argv(work, job),
            "operator command differs from the sealed guarded job")
    acquired = clock_stamp(read(run / "snapshot-pin.json"), "captured_utc", boot)
    takeover = clock_stamp(read(run / "takeover.json"), "started_utc", boot)
    operator = read(run / f"{label}-operator-start.json")
    require(type(operator["pid"]) is int and operator["pid"] > 1, "invalid guarded operator PID")
    start = clock_stamp(operator, "started_utc", boot)
    end = clock_stamp(read(run / f"{label}-exit.json"), "finished_utc", boot)
    cleanup = clock_stamp(read(run / "cleanup.json"), "finished_utc", boot)
    stamps = (acquired, takeover, start, end, cleanup)
    restored = utc_ns(read(run / "restored.json")["checked_utc"])
    authenticated = utc_ns(read(archive / "handoff.json")["authenticated_utc"])
    require(all(a[1] <= b[0] and a[2] <= b[2] for a, b in zip(stamps, stamps[1:]))
            and end[2] <= restored <= cleanup[2] and restored <= authenticated
            and end[1] - start[0] <= job["timeout_seconds"] * 10**9
            and end[1] - takeover[0] <= (pause - GUARD_RESTORE_AND_DRAIN) * 10**9
            and cleanup[1] - takeover[0] <= pause * 10**9,
            "guarded acquisition, operator exit or cleanup chronology differs")
    lower = max(wall - after for before, after, wall in stamps)
    upper = min(wall + 999 - before for before, after, wall in stamps)
    require(lower <= upper, "guard wall and monotonic clocks disagree")
    rig = read(run / "gpu-before.json")
    require([tuple(row[:3]) for row in rig] == list(CARDS)
            and all(len(r) == 10 and (r[3].lower(), r[4], int(r[5]), float(r[6])) ==
                    ("0x20c210de", "8.0", 65536, 175) for r in rig), "wrong physical GPU ordinals, SM or power limit")
    return work, boot, rig, (start[1], end[0]), (lower, upper), operator["pid"]


def telemetry_peaks(run, cap):
    peaks = [0, 0]
    with (run / "gpu.csv").open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            ordinal = int(row["index"])
            used = int(row["memory.used [MiB]"].split()[0])
            require(ordinal in (0, 1) and 0 <= used <= cap and float(row["power.limit [W]"].split()[0]) == 175,
                    "GPU telemetry roster, memory cap or power limit differs")
            peaks[ordinal] = max(peaks[ordinal], used)
    require(all(peaks), "GPU telemetry missed a rank")
    return peaks


def require_guard(payload, run, series):
    """Require the active W22 operator, not only a takeover file copied to disk."""
    work = payload.parent
    parent = Path("/proc") / str(os.getppid())
    job, pause = selected_job(run, payload, series)
    launcher = read(run / "predecessor.json")["launcher"]
    expected = ["/usr/bin/python3", "-B", str(payload / "remote.py"), "--base", str(BASE),
                "--work", str(work), "--series", series, "--manifest-sha", digest(payload / "inventory.json"),
                "--launcher", launcher, "--pause-seconds", str(pause)]
    argv = (parent / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    actual = Path("/proc/self/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    operator = operator_argv(work, job)
    lock = Path(f"/run/user/{os.getuid()}/hy4-vm131-qualified-followups.lock")
    require(run == work / "run" and argv == list(map(os.fsencode, expected))
            and actual == list(map(os.fsencode, operator))
            and any(fd.resolve() == lock and "FLOCK  ADVISORY  WRITE" in
                    (parent / "fdinfo" / fd.name).read_text() for fd in (parent / "fd").iterdir())
            and read(run / "takeover.json")["snapshot_sha256"] == digest(run / "predecessor.json")
            and read(run / f"{job['label']}-operator-argv.json") == operator,
            "execution requires the active W22 window guard")
