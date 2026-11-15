import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location("lookup_shadow_report", Path(__file__).resolve().parents[1] / "tools/lookup_shadow_report.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


class LookupShadowReportTest(unittest.TestCase):
    def test_self_check(self):
        report.self_check()


if __name__ == "__main__":
    unittest.main()
