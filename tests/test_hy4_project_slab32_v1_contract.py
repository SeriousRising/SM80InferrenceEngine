"""Focused tests for the W12 K-slab experiment."""
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kernels.hy4_prefill_cuda.reuse_project32_v1 import CONTROL, work
from kernels.hy4_prefill_cuda import reuse_project32_v1_device as gate
from kernels.hy4_prefill_cuda.reuse_project_slab32_v1 import (
    CAPACITY, CLASSES, SLAB32, SLOTS, SYMBOL, host_probe, probe_inputs, projection_op,
)


class ProjectSlab32V1(unittest.TestCase):
    def test_device_entry_passes_the_selected_projection_to_each_case(self):
        args = SimpleNamespace(bundle=Path("."), w12_packs=Path("."), dense=Path("dense.npz"),
                               candidate=Path("candidate"), device=0, json=None, case=["trained"],
                               parity_only=True, warmup=2, repeat=6)
        dev = Mock()
        dev.scope.side_effect = nullcontext
        for selected in (gate.PROJECT32, SLAB32):
            variant = selected._replace(authenticate=lambda _: "entry")
            dev.driver.load_modules.return_value = ([], {variant.symbol: ("entry", 1)})
            with (self.subTest(variant=variant.label), patch.object(gate, "authenticate_w12"),
                  patch.object(gate, "device", return_value=nullcontext(dev)),
                  patch.object(gate, "load_functions", side_effect=lambda *_: nullcontext({"hy4_reuse_consume": 1})),
                  patch.object(gate, "occupancy"), patch.object(gate, "fixtures", return_value=[("trained", {}, {})]),
                  patch.object(gate, "run_case", autospec=True, return_value={"passed": True}) as case):
                result = gate.execute(args, variant)
                self.assertTrue(result["complete"] and result["passed"])
                self.assertEqual(case.call_args.args[-3:], (2, 6, variant))

    def test_dispatch_preserves_w12_grid_and_all_but_the_long_symbol(self):
        for cap in (1, 36, 63, 64, 65, 4112, 65536):
            args = (1, 2, 3, 4, 5, 6, 12, 4112, 64, cap, 30)
            control = (CONTROL,((cap+15)//16,2,7),args)
            self.assertEqual(projection_op(control),(SYMBOL if cap >= 64 else CONTROL,*control[1:]))
            consume = ("hy4_reuse_consume",(1,2,1),args)
            self.assertIs(projection_op(consume),consume)

    def test_fixed_raw_words_and_fma_counterexamples(self):
        probe = host_probe()
        self.assertTrue(probe["passed"],probe)
        json.dumps(probe,allow_nan=False)
        self.assertEqual(probe["checks"]["candidate"]["elements"],len(SLOTS)*448)
        self.assertEqual(probe["checks"]["tail"]["elements"],(CAPACITY-len(SLOTS))*448)
        for k, words in (("product_underflow",(1,0)),("product_overflow",(0x7f80,0x7f7f))):
            self.assertEqual(tuple(probe["fma_counterexamples"][k][x] for x in ("separate_bf16","fused_bf16")),words)

    def test_probe_crosses_committed_page_and_staged_kv(self):
        kv, weights, expected = probe_inputs()
        self.assertTrue(np.any(SLOTS < 64) and np.any(SLOTS >= 64))
        self.assertTrue(np.all(weights[0] == 0))
        self.assertFalse(np.array_equal(kv[SLOTS[0]],kv[SLOTS[1]]))
        self.assertTrue(np.all(expected[:,CLASSES.index("signed_zero")::len(CLASSES)] == 0))

    def test_work_model_retains_w12_launched_active_and_issued_work(self):
        for used, cap in ((4112,4112),(2106,2118)):
            args = dict(used=used,capacity=cap,heads=32,context=cap)
            base = work(**args,candidate=False)
            wide = work(**args,candidate=True)
            self.assertEqual(base["active_projection_flops"],wide["active_projection_flops"])
            self.assertEqual(base["issued_projection_flops"],wide["issued_projection_flops"])
            self.assertGreater(base["weight_payload_bytes"],wide["weight_payload_bytes"])
            self.assertEqual(base["active_ctas_16"],base["active_ctas"])
            self.assertEqual(base["active_ctas_32"],0)


if __name__ == "__main__":
    unittest.main()
