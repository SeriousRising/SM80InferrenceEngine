import os
import shutil
import tempfile
import unittest

import numpy as np

from kernels.hy4_moe_cuda.router_parity import HostRouter
from tools._cuda_test_common import f32_to_bf16_bits_np


@unittest.skipUnless(shutil.which("c++"), "requires a host C++17 compiler")
class FidelityRouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.router = HostRouter(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_logical_shape_selects_the_exact_fp32_reduction(self):
        rng = np.random.default_rng(734)
        xbits = f32_to_bf16_bits_np(rng.normal(size=(5, 3072)).astype(np.float32))
        x = (xbits.astype(np.uint32) << 16).view(np.float32)
        wbits = f32_to_bf16_bits_np(rng.normal(size=(512, 3072)).astype(np.float32))
        w = (wbits.astype(np.uint32) << 16).view(np.float32)
        bias = np.zeros(512, dtype=np.float32)
        for rows in (1, 2, 3, 4, 5):
            actual, ids, _ = self.router.project(xbits[:rows], w, bias)
            for i in range(rows):
                product = x[i] * w
                if rows >= 4:
                    parts = np.add.accumulate(product.reshape(512, 16, 192), axis=2)[:, :, -1]
                    expected = np.add.accumulate(parts, axis=1)[:, -1]
                else:
                    terms = product.reshape(512, -1, 4).copy()
                    if rows == 1:
                        head = np.add.accumulate(terms[:, 0], axis=1)[:, -1]
                        terms = terms[:, 1:]
                        terms[:, 0, 0] += head
                    lanes = np.add.accumulate(terms, axis=1)[:, -1]
                    expected = (lanes[:, 0] + lanes[:, 2]) + (lanes[:, 1] + lanes[:, 3])
                np.testing.assert_array_equal(actual[i].view(np.uint32), expected.view(np.uint32))
                self.assertTrue(np.all(np.diff(ids[i]) > 0))

    @unittest.skipUnless(os.environ.get("HY4_UPSTREAM_TEST") == "1", "requires the pinned CPU PyTorch")
    def test_pinned_unsorted_topk_ties_and_original_score_normalization(self):
        import torch
        rng = np.random.default_rng(209)
        n = np.arange(512, dtype=np.float32)
        pairs = [(np.zeros_like(n), np.zeros_like(n)), (n % 5, n % 13), (np.sin(n), np.zeros_like(n)),
                 (np.zeros_like(n), np.arange(511, -1, -1, dtype=np.float32)),
                 (np.full_like(n, -110.), np.zeros_like(n))]
        for _ in range(100):
            pairs.append((rng.normal(0, 4, 512).astype(np.float32), rng.normal(0, 0.1, 512).astype(np.float32)))
        for logits, bias in pairs:
            probs = torch.from_numpy(logits).sigmoid()
            order = torch.topk(probs + torch.from_numpy(bias), 16, sorted=False).indices
            original = probs[order]
            weights = original / (original.sum() + 1e-20) * 3.998
            actual_order, actual_ids, actual_weights = self.router.select(logits, bias)
            np.testing.assert_array_equal(actual_order, order.numpy())
            index = order.argsort()
            np.testing.assert_array_equal(actual_ids, order[index].numpy())
            np.testing.assert_array_equal(actual_weights.view(np.uint32), weights[index].numpy().view(np.uint32))


if __name__ == "__main__":
    unittest.main()
