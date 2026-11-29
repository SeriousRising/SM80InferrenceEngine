"""CPU reference oracle, manifest ABI, and lossless statistical tests for MTP Tree Speculation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tools import gdn_cuda, qsa_cuda, topk_cuda

ROOT = Path(__file__).resolve().parents[1]

TREE_PRESETS: dict[str, list[int]] = {
    "chain7": [-1, 0, 1, 2, 3, 4, 5, 6],
    "deep-asym": [-1, 0, 1, 2, 3, 4, 0, 6],
    "fork2": [-1, 0, 1, 2, 3, 1, 0, 6],
    "bal2": [-1, 0, 1, 2, 3, 0, 5, 6],
    "wide3": [-1, 0, 1, 2, 3, 0, 5, 0],
    "bush": [-1, 0, 1, 2, 1, 0, 5, 0],
}


def tree_depths(parents: list[int]) -> list[int]:
    depths: list[int] = []
    for i, p in enumerate(parents):
        if i == 0:
            assert p == -1
            depths.append(0)
        else:
            assert 0 <= p < i
            depths.append(depths[p] + 1)
    return depths


def tree_path(parents: list[int], node: int) -> list[int]:
    path = []
    cur = node
    while cur >= 0:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path


def gdn_conv_ancestors(parents: list[int]) -> list[list[int]]:
    """Return [M, 3] ancestor indices at distances (3, 2, 1); -3..-1 map to prior[0..2]."""
    out = []
    for i in range(len(parents)):
        anc = []
        cur = parents[i]
        past = 0
        for _ in range(3):
            if cur >= 0:
                anc.append(cur)
                cur = parents[cur]
            else:
                past -= 1
                anc.append(past)
        # anc is [dist1, dist2, dist3]; kernel expects [dist3, dist2, dist1]
        out.append([anc[2], anc[1], anc[0]])
    return out


def ple_ancestors(parents: list[int]) -> list[list[int]]:
    """Return [M, 10] ancestor indices at distances 0..=9; -1..-9 map to state[8..0]."""
    out = []
    for i in range(len(parents)):
        row = []
        cur = i
        past = 0
        for _ in range(10):
            if cur >= 0:
                row.append(cur)
                cur = parents[cur]
            else:
                past -= 1
                row.append(past)
        out.append(row)
    return out


def presence_anc_masks(parents: list[int]) -> list[int]:
    masks = []
    for i in range(len(parents)):
        m = 0
        for n in tree_path(parents, i):
            m |= 1 << n
        masks.append(m)
    return masks


class MtpTreeKernelPackTests(unittest.TestCase):
    def test_gdn_cuda_pack_exports_tree_entries_and_source_guards(self) -> None:
        source = (ROOT / "kernels" / "gdn_cuda" / "gdn_warp.cu").read_text(encoding="utf-8")
        for sym in (
            "gdn_recurrent_warp_tree_k8",
            "gdn_conv_prepare_ba_tree_k8_cuda",
            "ple_short_conv_tree_k8_cuda",
        ):
            self.assertIn(sym, source)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nvcc = root / "nvcc"
            nvcc.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "out.write_bytes(b'mock gdn tree cubin')\n",
                encoding="utf-8",
            )
            nvcc.chmod(0o755)
            manifest = gdn_cuda.build_gdn_cuda(root / "out", str(nvcc))
            by_name = {k["name"]: k for k in manifest["kernels"]}
            self.assertIn("gdn_recurrent_warp_tree_k8", by_name)
            self.assertIn("gdn_conv_prepare_ba_tree_k8_cuda", by_name)
            self.assertIn("ple_short_conv_tree_k8_cuda", by_name)
            self.assertEqual(
                len(by_name["gdn_recurrent_warp_tree_k8"]["arguments"]),
                len(gdn_cuda.RECURRENT_TREE_ARGUMENTS),
            )
            self.assertEqual(
                len(by_name["gdn_conv_prepare_ba_tree_k8_cuda"]["arguments"]),
                len(gdn_cuda.CONV_PREPARE_BA_TREE_ARGUMENTS),
            )
            self.assertEqual(
                len(by_name["ple_short_conv_tree_k8_cuda"]["arguments"]),
                len(gdn_cuda.PLE_SHORT_CONV_TREE_ARGUMENTS),
            )

    def test_qsa_tree_cuda_source_and_dry_run_harness(self) -> None:
        source = (ROOT / "kernels" / "qsa_cuda" / "qsa_tree.cu").read_text(encoding="utf-8")
        self.assertNotIn("#include <torch", source)
        for name, _, _, _, _ in qsa_cuda.TREE_KERNEL_CONFIGS:
            self.assertIn(name, source)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "test_qsa_tree_cuda.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["mode"], "dry-run")
        self.assertEqual(len(plan["cases"]), 9)

    def test_topk_cuda_penalized_tree_source_and_manifest(self) -> None:
        source = (ROOT / "kernels" / "topk_cuda" / "lm_topk_splitv.cu").read_text(encoding="utf-8")
        self.assertEqual(source.count("lm_topk20_penalized_tree_split_cuda"), 1)
        self.assertIn("step_anc_mask_ptr", source)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nvcc = root / "nvcc"
            nvcc.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "out.write_bytes(b'mock topk tree cubin')\n",
                encoding="utf-8",
            )
            nvcc.chmod(0o755)
            manifest = topk_cuda.build_topk_cuda(root / "out", str(nvcc))
            by_name = {k["name"]: k for k in manifest["kernels"]}
            self.assertIn("lm_topk20_penalized_tree_split_cuda", by_name)
            self.assertEqual(
                len(by_name["lm_topk20_penalized_tree_split_cuda"]["arguments"]),
                len(topk_cuda.SPLIT20_PENALIZED_TREE_ARGUMENTS),
            )


class MtpTreeReferenceOracleTests(unittest.TestCase):
    def test_gdn_conv_and_recurrent_tree_matches_branch_by_branch_autoregressive(self) -> None:
        rng = np.random.default_rng(1234)
        C = 16
        K = 8
        V = 8
        prior = rng.normal(size=(C, 3)).astype(np.float32)
        w = rng.normal(size=(C, 4)).astype(np.float32)
        h0 = rng.normal(size=(V, K)).astype(np.float32)

        for name, parents in TREE_PRESETS.items():
            M = len(parents)
            x = rng.normal(size=(M, C)).astype(np.float32)
            q = rng.normal(size=(M, K)).astype(np.float32)
            k = rng.normal(size=(M, K)).astype(np.float32) * 0.2
            v = rng.normal(size=(M, V)).astype(np.float32)
            decay = rng.uniform(0.6, 0.99, size=(M,)).astype(np.float32)
            beta = rng.uniform(0.05, 0.5, size=(M,)).astype(np.float32)

            # Tree-mode GDN conv (read-only prior) + DFS-preorder recurrence
            ancs = gdn_conv_ancestors(parents)
            conv_tree = np.zeros((M, C), dtype=np.float32)
            snap_tree = np.zeros((M, C, 3), dtype=np.float32)
            for i in range(M):
                taps = []
                for a in ancs[i]:
                    taps.append(x[a] if a >= 0 else prior[:, 3 + a])
                taps.append(x[i])
                snap_tree[i] = np.stack([taps[1], taps[2], taps[3]], axis=-1)
                conv_tree[i] = sum(taps[j] * w[:, j] for j in range(4))

            ht_tree = np.zeros((M, V, K), dtype=np.float32)
            o_tree = np.zeros((M, V), dtype=np.float32)
            h_reg = h0.copy()
            for i in range(M):
                if i > 0 and parents[i] != i - 1:
                    h_reg = ht_tree[parents[i]].copy()
                h_reg = h_reg * decay[i]
                kv = h_reg @ k[i]
                dv = (v[i] - kv) * beta[i]
                h_reg = h_reg + np.outer(dv, k[i])
                o_tree[i] = h_reg @ q[i]
                ht_tree[i] = h_reg

            # Compare EVERY node against independent sequential execution along its branch
            for leaf in range(M):
                path = tree_path(parents, leaf)
                c_state = prior.copy()
                h_seq = h0.copy()
                for node in path:
                    taps = [c_state[:, 0], c_state[:, 1], c_state[:, 2], x[node]]
                    conv_seq = sum(taps[j] * w[:, j] for j in range(4))
                    c_state = np.stack([taps[1], taps[2], taps[3]], axis=-1)
                    h_seq = h_seq * decay[node]
                    kv = h_seq @ k[node]
                    dv = (v[node] - kv) * beta[node]
                    h_seq = h_seq + np.outer(dv, k[node])
                    o_seq = h_seq @ q[node]
                    np.testing.assert_allclose(conv_tree[node], conv_seq, atol=1e-6, err_msg=name)
                    np.testing.assert_allclose(snap_tree[node], c_state, atol=0.0, err_msg=name)
                    np.testing.assert_allclose(o_tree[node], o_seq, atol=1e-6, err_msg=name)
                    np.testing.assert_allclose(ht_tree[node], h_seq, atol=1e-6, err_msg=name)

    def test_ple_short_conv_tree_matches_branch_by_branch_autoregressive(self) -> None:
        rng = np.random.default_rng(5678)
        C = 16
        state = rng.normal(size=(C, 9)).astype(np.float32)
        w = rng.normal(size=(C, 4)).astype(np.float32)

        for name, parents in TREE_PRESETS.items():
            M = len(parents)
            x = rng.normal(size=(M, C)).astype(np.float32)
            ancs = ple_ancestors(parents)
            out_tree = np.zeros((M, C), dtype=np.float32)
            hist_tree = np.zeros((M, C, 9), dtype=np.float32)
            for i in range(M):
                def load(d: int) -> np.ndarray:
                    a = ancs[i][d]
                    return x[a] if a >= 0 else state[:, 9 + a]

                out_tree[i] = (
                    w[:, 0] * load(9) + w[:, 1] * load(6) + w[:, 2] * load(3) + w[:, 3] * load(0)
                )
                for s in range(9):
                    hist_tree[i, :, s] = load(8 - s)

            for leaf in range(M):
                path = tree_path(parents, leaf)
                seq_x = np.concatenate([state, x[path].T], axis=1)  # [C, 9 + L]
                for idx, node in enumerate(path):
                    conv_seq = (
                        w[:, 0] * seq_x[:, idx]
                        + w[:, 1] * seq_x[:, idx + 3]
                        + w[:, 2] * seq_x[:, idx + 6]
                        + w[:, 3] * seq_x[:, idx + 9]
                    )
                    hist_seq = seq_x[:, idx + 1 : idx + 10]
                    np.testing.assert_allclose(out_tree[node], conv_seq, atol=1e-6, err_msg=name)
                    np.testing.assert_allclose(hist_tree[node], hist_seq, atol=0.0, err_msg=name)

    def test_qsa_tree_straddling_blocks_remap_and_commit_compaction(self) -> None:
        rng = np.random.default_rng(9012)
        for base_len in (10, 2046, 2048, 2050):
            committed_blocks = base_len // 4
            for name, parents in TREE_PRESETS.items():
                M = len(parents)
                depths = tree_depths(parents)
                rope_pos = [base_len + d for d in depths]
                # Simulate KV cache [base_len + M], ring [8], compressed [committed_blocks + 4]
                kv = np.zeros((base_len + M, 4), dtype=np.float32)
                kv[:base_len] = rng.normal(size=(base_len, 4))
                raw_k_prefix = rng.normal(size=(base_len, 4)).astype(np.float32)
                ring = np.zeros((8, 4), dtype=np.float32)
                for p in range(max(0, base_len - 8), base_len):
                    ring[p % 8] = raw_k_prefix[p]
                compressed = np.zeros((committed_blocks + 4, 4), dtype=np.float32)
                for b in range(committed_blocks):
                    compressed[b] = raw_k_prefix[4 * b : 4 * b + 4].mean(axis=0)

                node_kv = rng.normal(size=(M, 4)).astype(np.float32)
                node_raw_k = rng.normal(size=(M, 4)).astype(np.float32)

                # Tree write: place node i into base_len + i, never touch ring/compressed
                for i in range(M):
                    kv[base_len + i] = node_kv[i]
                ring_snap = node_raw_k.copy()
                tree_comp = np.zeros((M, 4), dtype=np.float32)
                ancs = gdn_conv_ancestors(parents)
                for i in range(M):
                    if (rope_pos[i] + 1) % 4 == 0:
                        vals = []
                        for m, a in enumerate(ancs[i]):
                            if a >= 0:
                                vals.append(node_raw_k[a])
                            else:
                                vals.append(ring[(rope_pos[i] - (3 - m)) % 8])
                        vals.append(node_raw_k[i])
                        tree_comp[i] = np.mean(vals, axis=0)

                # Check every node's remapped visible tokens + closed blocks match branch-only seq
                for i in range(M):
                    path = tree_path(parents, i)
                    path_slots = [base_len + n for n in path]
                    # Dense or tail remap check: every logical pos p in 0..=rope_pos[i]
                    for p in range(base_len, rope_pos[i] + 1):
                        phys = path_slots[p - base_len]
                        expected_vec = node_kv[path[p - base_len]]
                        np.testing.assert_allclose(kv[phys], expected_vec, atol=0.0, err_msg=name)
                    # Closed block check along branch
                    if (rope_pos[i] + 1) % 4 == 0:
                        full_raw = np.vstack([raw_k_prefix, node_raw_k[path]])
                        expected_comp = full_raw[rope_pos[i] - 3 : rope_pos[i] + 1].mean(axis=0)
                        np.testing.assert_allclose(
                            tree_comp[i], expected_comp, atol=1e-6, err_msg=f"{name}@{base_len}"
                        )

                # Simulate commit compaction for an off-primary branch leaf
                chosen = M - 1
                path = tree_path(parents, chosen)
                kv_c = kv.copy()
                comp_c = compressed.copy()
                ring_c = ring.copy()
                for k, node in enumerate(path):
                    if node != k:
                        kv_c[base_len + k] = kv_c[base_len + node]
                for k, node in enumerate(path):
                    pos = base_len + k
                    if (pos + 1) % 4 == 0:
                        comp_c[pos // 4] = tree_comp[node]
                last_pos = base_len + len(path) - 1
                rem = (last_pos + 1) % 4
                if rem > 0:
                    cnt = min(len(path), rem)
                    for k in range(len(path) - cnt, len(path)):
                        ring_c[(base_len + k) % 8] = ring_snap[path[k]]

                # Verify compacted KV, compressed, and open-group ring match pure sequential commit
                for k, node in enumerate(path):
                    np.testing.assert_allclose(kv_c[base_len + k], node_kv[node], atol=0.0)
                full_raw = np.vstack([raw_k_prefix, node_raw_k[path]])
                new_len = base_len + len(path)
                for b in range(new_len // 4):
                    np.testing.assert_allclose(
                        comp_c[b], full_raw[4 * b : 4 * b + 4].mean(axis=0), atol=1e-6
                    )
                for p in range((new_len // 4) * 4, new_len):
                    np.testing.assert_allclose(ring_c[p % 8], full_raw[p], atol=0.0)

    def test_presence_penalty_tree_mask_isolates_siblings(self) -> None:
        parents = TREE_PRESETS["fork2"]
        masks = presence_anc_masks(parents)
        tokens = [100, 101, 102, 103, 104, 105, 106, 107]
        # Node 6 is sibling of node 1 (parent 0); must see {0, 6} ONLY, never {1..5}
        penalized_6 = {tokens[k] for k in range(len(parents)) if (masks[6] >> k) & 1}
        self.assertEqual(penalized_6, {100, 106})
        # Node 5 is sibling of node 2 (parent 1); must see {0, 1, 5}, never {2, 3, 4, 6, 7}
        penalized_5 = {tokens[k] for k in range(len(parents)) if (masks[5] >> k) & 1}
        self.assertEqual(penalized_5, {100, 101, 105})

    def test_without_replacement_tree_rejection_exact_analytical_and_monte_carlo(self) -> None:
        rng = np.random.default_rng(2026)

        def exact_marginal_wr(p: np.ndarray, q: np.ndarray, fanout: int) -> np.ndarray:
            out = np.zeros_like(p)

            def rec(step: int, reach: float, r: np.ndarray, q_rem: np.ndarray) -> None:
                if step == fanout or q_rem.sum() <= 1e-15:
                    out[:] += reach * r
                    return
                q_j = q_rem / q_rem.sum()
                out[:] += reach * np.minimum(r, q_j)
                rem_r = np.maximum(r - q_j, 0.0)
                z = rem_r.sum()
                if z <= 1e-15:
                    return
                r_next = rem_r / z
                rej = np.maximum(q_j - r, 0.0)
                for a in range(len(p)):
                    if rej[a] > 1e-15:
                        q_next = q_rem.copy()
                        q_next[a] = 0.0
                        rec(step + 1, reach * rej[a], r_next, q_next)

            rec(0, 1.0, p.copy(), q.copy())
            return out

        # 1. Exact analytical TV distance == 0 across 40 random (p, q) pairs x B=1..4
        for _ in range(40):
            p = rng.dirichlet(np.ones(6) * 0.6)
            q = rng.dirichlet(np.ones(6) * 0.6)
            for B in (1, 2, 3, 4):
                marg = exact_marginal_wr(p, q, B)
                tv = 0.5 * float(np.abs(marg - p).sum())
                self.assertLess(tv, 1e-12)

        # 2. Monte Carlo 200k-sample empirical verification with mismatched p vs q (presence shift)
        p = np.array([0.22, 0.38, 0.18, 0.12, 0.07, 0.03], dtype=np.float64)
        q = np.array([0.48, 0.18, 0.16, 0.10, 0.05, 0.03], dtype=np.float64)
        counts = np.zeros(len(p), dtype=np.int64)
        n_trials = 200_000
        py_rng = random.Random(777)

        def draw(probs: np.ndarray) -> int:
            u = py_rng.random()
            acc = 0.0
            for idx, w in enumerate(probs):
                acc += w
                if u < acc:
                    return idx
            return len(probs) - 1

        for _ in range(n_trials):
            q_rem = q.copy()
            r = p.copy()
            chosen = -1
            for _j in range(3):
                if q_rem.sum() <= 1e-15:
                    break
                q_j = q_rem / q_rem.sum()
                x_j = draw(q_j)
                if py_rng.random() * q_j[x_j] < r[x_j]:
                    chosen = x_j
                    break
                rem_r = np.maximum(r - q_j, 0.0)
                z = rem_r.sum()
                if z <= 1e-15:
                    break
                r = rem_r / z
                q_rem[x_j] = 0.0
            if chosen < 0:
                chosen = draw(r)
            counts[chosen] += 1

        emp = counts / n_trials
        tv_mc = 0.5 * float(np.abs(emp - p).sum())
        self.assertLess(tv_mc, 0.005, f"Monte Carlo TV too large: {tv_mc} (emp={emp}, p={p})")


if __name__ == "__main__":
    unittest.main()
