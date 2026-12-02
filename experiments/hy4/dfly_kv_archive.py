"""Recompute the archived DFly2 component verdict and verify W22 handback."""
import hashlib
import json
import re

VERDICT = "952cadd9e23aea012a3dcaac3dafdfefb93d415583313e34eadfd4a1f75e9b5f"
HANDOFF = "f618babd47af01afab060b55432171f93be4cba897522e571756ed0ccd196606"
COMPONENT_INVENTORY = "261e4a0d0a85ed2a5654da9e835cb96801964d4008445351e3a08700911e9db8"
CARDS = ("GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8")
AUTH = b"authenticated models OK\nauthenticated chat arithmetic OK 4\n"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def handback(archive, incumbent, label):
    run = archive / "run"
    before, after = read(run / "predecessor.json"), read(run / "restored.json")["predecessor"]
    receipt = read(archive / "handoff.json")
    rig = read(run / "gpu-before.json")
    pin = digest(run / "predecessor.json")
    check(read(archive / "remote-status.json") ==
          dict(phase="guarded-window", ok=True, run_created=True, takeover=True, restored=True)
          and all(read(run / f"{name}.json")[field] == pin
                  for name, field in (("snapshot-pin", "sha256"), ("takeover", "snapshot_sha256")))
          and read(run / f"{label}-exit.json")["returncode"] == 0 and read(run / "cleanup.json")["errors"] == {}
          and rig == read(run / "gpu-after.json") and len(rig) == 2
          and all(len(r) == 10 and r[:3] == [str(i), CARDS[i], f"00000000:0{i + 1}:00.0"]
                  and (r[3].lower(), r[4], int(r[5]), float(r[6])) == ("0x20c210de", "8.0", 65536, 175)
                  for i, r in enumerate(rig))
          and read(archive / "incumbent-roster.json") == {"cards": rig, "pid": before["engine"]["pid"]}
          and receipt["roster"] == {"cards": rig, "pid": after["engine"]["pid"]}
          and receipt["restored_sha256"] == digest(run / "restored.json")
          and receipt["probe_sha256"] == digest(archive / "authenticated-restore.txt")
          and all((archive / f"authenticated-{phase}.txt").read_bytes() == AUTH for phase in ("before", "restore"))
          and (run / "gpu.csv").stat().st_size > 0, "W22 handback, rig or authenticated probe differs")
    for key in ("hostname", "launcher", "launcher_sha256", "boot_id"):
        check(before[key] == after[key] == incumbent.get(key, before[key]), f"incumbent {key} changed")
    for name in ("engine", "proxy"):
        epochs = {"pid", "start_ticks"}
        pinned = {k: v for k, v in incumbent[name].items() if k not in epochs}
        check(all(before[name].get(k) == v for k, v in pinned.items())
              and {k: v for k, v in before[name].items() if k not in epochs}
              == {k: v for k, v in after[name].items() if k not in epochs}
              and before[name]["start_ticks"] != after[name]["start_ticks"],
              f"incumbent {name} did not return in a fresh epoch")
    return receipt


def component(archive, gate, incumbent, cases):
    run = archive / "run"
    check(digest(run / "component-verdict.json") == VERDICT and digest(archive / "handoff.json") == HANDOFF
          and read(archive / "locations.json")["manifest_sha256"] == COMPONENT_INVENTORY,
          "DFly2 component archive differs from its qualification pins")
    handback(archive, incumbent, "dfly-kv")
    verdict = gate.verify_guard(run)
    check(verdict == read(run / "component-verdict.json") and verdict["timing_passed"] is True,
          "per-card timings did not reproduce the component verdict")
    raw = read(run / "component.json")["devices"]
    exclude = {"ordinal", "uuid"}
    proposals = [[{k: v for k, v in row.items() if k not in exclude} for row in raw[device]["DFLY_KV_PROPOSAL"]]
                 for device in ("0", "1")]
    check(proposals[0] == proposals[1] and len(proposals[0]) == 12, "cross-device proposal records differ")
    for row in proposals[0]:
        check(re.fullmatch(r"[0-9a-f]{64}", row["q_sha256"])
              and all(type(token) is int and 0 <= token < 120832 for token in row["ids"])
              and all(type(size) is int and 0 < size <= row["top_k"] for size in row["support"]),
              "invalid DFly2 proposal IDs, support or distribution digest")
    for row, expected in zip(proposals[0][:3], cases, strict=True):
        check(row["mode"] == expected["mode"] and row["ids"] == expected["draws"]
              and row["q_sha256"] == expected["q_sha256"], "BOS proposal goldens differ")
    return {"verdict": verdict, "handoff_sha256": HANDOFF,
            "proposal_records_per_device": len(proposals[0]), "proposals": proposals[0]}
