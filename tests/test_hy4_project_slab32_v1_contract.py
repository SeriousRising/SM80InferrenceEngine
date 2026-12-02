"""Focused tests for the W12 K-slab experiment."""
import json
import unittest

import numpy as np

from kernels.hy4_prefill_cuda.reuse_project32_v1 import CONTROL, work
from kernels.hy4_prefill_cuda.reuse_project_slab32_v1 import (
    CAPACITY, CLASSES, SLOTS, SYMBOL, host_probe, probe_inputs, projection_op,
)


class ProjectSlab32V1(unittest.TestCase):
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
