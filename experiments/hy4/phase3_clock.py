"""Same-boot timestamps for the VM131 acquisition and restoration records."""

from datetime import datetime, timezone
from pathlib import Path
import time


def timestamp(field):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    before = time.monotonic_ns()
    utc = datetime.now(timezone.utc).isoformat()
    after = time.monotonic_ns()
    return {field: utc, "clock": {"name": "CLOCK_MONOTONIC", "boot_id": boot,
                                  "before_ns": before, "after_ns": after}}
