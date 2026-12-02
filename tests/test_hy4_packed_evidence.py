"""CPU checks for the packed attention acquisition and extension boundaries."""
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

from experiments.hy4 import packed_guard as guard

BOOT = "cb3f4535-3c6c-4f3c-a6fb-dc6daea48f24"
UTC = datetime(2026, 12, 2, tzinfo=timezone.utc)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PackedTimingTests(unittest.TestCase):
    def test_first_content_encloses_every_serial_prefill_ticket_and_the_intervening_gaps(self):
        clock = "monotonic_ns_since_trace_open"
        trace = {"prefill_clock": clock, "residency": {"clock": clock, "start_ns": 120},
                 "prefill_forwards": [{"start_ns": 20, "elapsed_ns": 30}, {"start_ns": 90, "elapsed_ns": 29}]}
        guard.check_prefill_time(trace, 100 / 1e9)
        with self.assertRaisesRegex(ValueError, "shorter"):
            guard.check_prefill_time(trace, 99 / 1e9)
        trace["prefill_forwards"][1]["start_ns"] = 49
        with self.assertRaisesRegex(ValueError, "serial prefill interval"):
            guard.check_prefill_time(trace, 100 / 1e9)

    def test_suspend_can_increase_the_boot_offset_but_cannot_undo_it_on_the_same_boot(self):
        first = (100, 200, 111, 114, 105)
        second = (210, 255, 271, 274, 215)
        guard.check_worker_order([first, second, (260, 310, 321, 324, 265)])
        with self.assertRaisesRegex(ValueError, "offset regressed"):
            guard.check_worker_order([first, second, (260, 310, 271, 274, 265)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            guard.check_worker_order([first, (199, 255, 210, 213, 204)])


class GuardedAcquisitionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.archive = Path(temp.name) / "archive"
        self.run = self.archive / "run"
        self.payload = Path(temp.name) / "payload"
        self.work = guard.BASE / ".local/w22-qualification-runs/w22-0123456789abcdef0123456789abcdef"
        save(self.payload / "trained/campaign.json", {"argv": []})
        pin = guard.digest(self.payload / "trained/campaign.json")
        job = guard.job_for("14K-50", pin)
        save(self.payload / "jobs.json", {"series": {
            "14K-50": {"rows": [job], "min_pause": guard.HTTP_CAP + guard.RESTORE}}})
        save(self.payload / "inventory.json", {"jobs.json": {"sha256": guard.digest(self.payload / "jobs.json")}})
        save(self.archive / "locations.json", {"series": "14K-50", "work": str(self.work),
             "manifest_sha256": guard.digest(self.payload / "inventory.json")})
        save(self.run / "selection.json", {"schema": "hy4-w22-selection/v1", "series": "14K-50", "remote": True,
             "jobs": [job], "pause_seconds": guard.HTTP_CAP + guard.RESTORE})
        save(self.run / "predecessor.json", {"boot_id": BOOT})
        save(self.run / "gpu-before.json",
             [[*card, "0x20C210DE", "8.0", "65536", "175.00", "2", "16", "610.43.02"] for card in guard.CARDS])
        save(self.run / "trained-kv-operator-argv.json", guard.operator_argv(self.work, job))
        save(self.run / "snapshot-pin.json", self.stamp("captured_utc", 4))
        save(self.run / "takeover.json", self.stamp("started_utc", 5))
        save(self.run / "trained-kv-operator-start.json", self.stamp("started_utc", 8) | {"pid": 42})
        save(self.run / "trained-kv-exit.json", self.stamp("finished_utc", 200))
        save(self.run / "restored.json", {"checked_utc": self.utc(250)})
        save(self.run / "cleanup.json", self.stamp("finished_utc", 260))
        save(self.archive / "handoff.json", {"authenticated_utc": self.utc(270)})

    @staticmethod
    def utc(seconds):
        return (UTC + timedelta(seconds=seconds)).isoformat()

    def stamp(self, field, seconds):
        mono = seconds * 10**9
        return {field: self.utc(seconds), "clock": {
            "name": "CLOCK_MONOTONIC", "boot_id": BOOT, "before_ns": mono - 10, "after_ns": mono + 10}}

    def replay(self):
        return guard.guard_window(self.archive, self.payload, "14K-50")

    def test_checks_prescribed_operator_and_resource_bounds(self):
        self.assertEqual(self.replay()[-1], 42)
        path = self.run / "trained-kv-operator-argv.json"
        argv = guard.read(path)
        save(path, argv[:-1])
        with self.assertRaisesRegex(ValueError, "operator command"):
            self.replay()
        save(path, argv)
        path = self.run / "selection.json"
        selection = guard.read(path)
        selection["jobs"][0]["timeout_seconds"] = 1
        selection["pause_seconds"] = 1
        save(path, selection)
        with self.assertRaisesRegex(ValueError, "resource bounds"):
            self.replay()

    def test_checks_boot_clock_and_guarded_exit(self):
        self.replay()
        path = self.run / "trained-kv-operator-start.json"
        record = guard.read(path)
        save(path, record | {"clock": record["clock"] | {"boot_id": "other"}})
        with self.assertRaisesRegex(ValueError, "same-boot"):
            self.replay()
        save(path, record)
        save(self.run / "trained-kv-exit.json", self.stamp("finished_utc", 7))
        with self.assertRaisesRegex(ValueError, "chronology"):
            self.replay()


class CutExtensionTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "NumPy required by the physical component reader")
    def test_requires_the_authorized_timed_cases_on_each_card(self):
        from experiments.hy4 import packed_consumer_evidence as evidence

        header = {"mode": "dry", "inventory_sha256": guard.CUT_SEAL}
        dry = [header, *({"case": case} for case in sorted(evidence.CUTS)), {"complete": True}]
        device = header | {"mode": "cuda"}
        rows = [{"ordinal": i, "case": case, "checked": True, "map_through_consume_events": {}}
                for i in (0, 1) for case in sorted(evidence.CUTS)]
        evidence.extension_cases(dry, [device, *rows], guard.CUT_PREFLIGHT)
        with self.assertRaisesRegex(ValueError, "extension inventory"):
            evidence.extension_cases(dry, [device | {"inventory_sha256": evidence.HISTORICAL_SEAL}, *rows],
                                     guard.CUT_PREFLIGHT)
        with self.assertRaisesRegex(ValueError, "dry geometry"):
            evidence.extension_cases(dry, [device, *rows], "0" * 64)
        with self.assertRaisesRegex(ValueError, "both ordinals"):
            evidence.extension_cases(dry, [device, *rows[:-1], rows[0]], guard.CUT_PREFLIGHT)
        rows[-1]["map_through_consume_events"] = None
        with self.assertRaisesRegex(ValueError, "timed extension case"):
            evidence.extension_cases(dry, [device, *rows], guard.CUT_PREFLIGHT)
