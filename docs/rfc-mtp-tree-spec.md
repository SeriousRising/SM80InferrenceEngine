# RFC: 100% Lossless MTP Tree Speculation for Qwen 3.8 Flash Next NVFP4 (`v13` / `sm80-serve` PP=2)

- **Branch:** `t3/qwen38-tree-spec` (based on `main` `a55a14f` / `v13` `ce524a5`)
- **Hardware Target:** `2× NVIDIA CMP 170HX` (`65,536 MiB` HBM2e/card, `175 W` power cap, `40 MiB` L2/card, `~1,200 GB/s` sustained practical HBM2e bandwidth, `--pp-split 26`)
- **Live `v13` VRAM Baseline (`262k × 5` Config A):** `61,790 / 61,424 MiB` idle, `61,844 / 61,670 MiB` post-262k (`~3.7–3.9 GiB` free/card; `~2.7 GiB` usable above `GRAPH_CAPTURE_FREE_FLOOR = 1 GiB`). Target overhead budget: **`< 150 MiB` / card**.
- **Design Constraints:** Zero weight/quantization/KV precision changes; 100% mathematically lossless (bit-exact under Greedy, exact target distribution under Sampled with `presence_penalty` / `top_k` / `top_p`); strictly opt-in (`default = false`, `0 B` VRAM delta and `0` fast-path changes when OFF).

---

## 1. Executive Summary & Physics Verdict

1. **`M = 8` (`1` root + `7` speculative tree nodes) is the strict Pareto optimum on CMP 170HX — `M = 12` and `M = 16` are net regressions.**
   - **`0 B` extra GDN recurrent / conv / PLE VRAM at `M = 8`:** `v13`'s `c1_shared_recurrent_k8` already allocates `5` private + `3` shared FP32 recurrent rows per GDN layer (`8` rows/layer across all `36` GDN layers), `8` GDN conv snapshots/slot, and `8` PLE conv snapshots/slot. Total tree-mode VRAM overhead at `M = 8` is **`< 1 MiB` per GPU** (`~64 KiB` QSA `tree_compressed` + metadata), **>150× under** the `150 MiB` cap. By contrast, `M = 12` adds `+240 / +192 MiB` and `M = 16` adds `+480 / +384 MiB` in GDN recurrent rows alone.
   - **`100%` inside `v13`'s `m8` kernel suite:** Every tuned `v13` decode kernel (`marlin_dense_q48`, `marlin_moe_fast_v8`, `hc_cuda_v5`, `router_cuda_v7`, `small_gemm_cuda N8`, `topk_cuda_v7`) is specialized for `M <= 8`. Crossing `M = 8 -> 12..16` triggers `m16` tiles, loses `hc_cuda_v5` / `router_v7` / `small_gemm` fast paths, and fetches `+30..55` extra NVFP4 MoE experts/layer (`+2.2..4.2 ms/round` verify penalty).
   - **GDN DFS-preorder branching costs only `0.036–0.090 ms` per revisit:** With DFS preorder inside each `(v_tile, head)` CTA, first-child transitions stay in registers (`0 B`), and each branch revisit reloads `3.0 MiB/layer` (`60 MiB` Rank 0 / `48 MiB` Rank 1) that the same CTA wrote earlier with `GDN_STREAMING_STORE=0` (fitting inside CMP 170HX's `40 MiB` L2 cache, with zero cross-CTA sync).
   - **Parallel-frontier Layer 48 drafting cuts draft latency by `-1.1..1.9 ms/round`:** Layer 48 (1 QSA layer, 0 GDN, 0 PLE) is weight-bandwidth bound for `M <= 8`. Evaluating `2–3` sibling frontier nodes in a single Layer-48 forward pass cuts a 7-node draft from `7` steps (`~2.78 ms`) down to **`2–4` steps (`~0.88–1.64 ms`)**.
2. **Without-Replacement Sequential Residual Rejection Sampling (WR) is 100% mathematically lossless and strictly dominates both `v13` chain and deterministic top-`B` on Sampled decoding:**
   - Exact analytical TV distance is `0.0` (`<= 2.78e-16` in `f64`).
   - On `B = 1`, WR reduces identically to `v13` `sample::verify`. On `B >= 2`, every rejected child gets additional exact residual chances along sibling branches, strictly increasing acceptance for every `(p, q)` pair.
3. **Confidence-Adaptive `M = 8` Tree Selection prevents Short-Greedy regression while unlocking `+8–17%` on Sampled and Deep `170k` `c1` decode:**
   - Because all `M = 8` tree metadata lives in fixed-address device buffers, **one single `M = 8` Target Verify CUDA graph** handles any `M = 8` topology (including linear `k = 7` chain!).
   - When the root draft from `absorb` is confident (`q_top1 >= threshold`), we run `v13`'s linear `k = 7` chain (`0%` regression on high-acceptance Short Greedy). When root entropy is high (Sampled / `170k` deep context), we expand an `M = 8` tree (`fork2`, `deep-asym`, `bal2`, `wide3`, or `bush`), yielding modeled gains of **`+8.2%..+8.4%`** on Short Sampled mixtures and **`+10.6%..+17.3%`** on Deep `170k` (`188.2 -> ~208–220 tok/s`).

---

## 2. Calibrated `v13` Baseline Telemetry (`qual_v13_final.json`)

Measured on `2× CMP 170HX` (`Config A: 262k × 5`, `--pp-split 26`, `61,790 / 61,424 MiB` idle):

| Regime (`v13` live) | Draft mode | Verify `M` | Mean Accepted / Emitted | Verify ms | Draft ms | Total Round ms | Measured tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Short Greedy (`32–52`t, 512 comp) | chain `k=7` | `8` | `4.20–4.56 / 5.20–5.56` | `13.46–13.58` | `2.63–2.71` | `16.09–16.29` | **`335.47`** (Code `320.8`, Math `294.9`, JSON `390.7`) |
| Short Sampled (`--model-card-sampling`) | chain `k=7` | `8` | `3.51–3.74 / 4.51–4.74` | `13.54–13.75` | `2.78–2.89` | `16.32–16.64` | **`308.49`** (Code `257.8`, Math `274.7`, JSON `393.0`) |
| Deep `170k` warm 512t (`D185K_steady512`) | chain `k=4` | `5` | **`1.633 / 2.633`** | `12.64` | `1.53` | `14.17` | **`188.20`** (`120k`: `198.84`) |

Key empirical slopes from `v13`:
- Verify cost `M=5 -> M=8`: `12.64 -> 13.46 ms` (`+0.82 ms` total = `+0.27 ms/node` inside `m8`).
- Layer-48 draft cost: `k=4` takes `1.53 ms` (`wait 1.45 ms`), `k=7` takes `2.63–2.78 ms` (`wait 2.42–2.59 ms`) → **`~0.37 ms` per Layer-48 forward step** + `~0.10 ms` fixed absorb/enqueue.

---

## 3. Physics Quantification: GDN State Branching Cost (`B = 2..4`, `M = 8..16`)

### 3.1 Exact State Sizes (`--pp-split 26`: 20 GDN R0, 16 GDN R1, 1 PLE R0, 6+7 QSA)

- **GDN recurrent matrix `S`:** `[48, 128, 128]` FP32 = **`3,145,728 B` (`3.00 MiB`) per `(layer, node)`**.
- **GDN conv1d snapshot:** `[10,240, 3]` BF16 = **`61,440 B` (`60.0 KiB`) per `(layer, node)`**.
- **PLE short-conv snapshot (Layer 1 only):** `[10,240, 9]` BF16 = **`184,320 B` (`180.0 KiB`) per node**.
- **QSA `tree_compressed` + `ring_snapshots`:** `2 × [128]` BF16 = **`512 B` per `(QSA layer, slot, node)`**.

### 3.2 VRAM Cost vs. `M` (`c1_shared_recurrent` generalized beyond `k8`)

| Tree Nodes `M` | Shared Extra GDN Rows/Layer | Extra GDN Recurrent VRAM (R0 / R1) | Extra GDN Conv + PLE VRAM (5 slots, R0 / R1) | Extra QSA Tree Scratch (R0 / R1) | Total Extra VRAM (R0 / R1) | Fits `< 150 MiB` Cap? |
|---:|---:|---:|---:|---:|---:|---|
| **`M = 8`** | **`0` (reuses `k8` 3 shared)** | **`0 MiB / 0 MiB`** | **`0 MiB / 0 MiB`** | **`< 0.1 MiB / < 0.1 MiB`** | **`< 0.1 MiB / < 0.1 MiB`** | **YES (>1500× under)** |
| `M = 10` | `+2` (`5` shared) | `+120 / +96 MiB` | `+13.5 / +9.4 MiB` | `< 0.1 / < 0.1 MiB` | `+133.6 / +105.5 MiB` | Borderline (crosses `m8`) |
| `M = 12` | `+4` (`7` shared) | `+240 / +192 MiB` | `+27.0 / +18.8 MiB` | `< 0.1 / < 0.1 MiB` | `+267.1 / +210.9 MiB` | **NO** |
| `M = 16` | `+8` (`11` shared) | `+480 / +384 MiB` | `+54.0 / +37.5 MiB` | `< 0.2 / < 0.2 MiB` | `+534.2 / +421.7 MiB` | **NO** |

### 3.3 GDN Bandwidth & Latency Cost vs. `M` and Branching Factor `B` (`L` Leaves, `R = L - 1` Revisits)

In DFS preorder (`parent[i] < i`, first child directly follows parent):
- **Linear chain base traffic (`R = 0`):** `(1 + M) × 3.0 MiB / layer` (`1` load of `h0` + `M` snapshot stores).
- **Branch revisit traffic (`R = L - 1`):** Each non-first child reloads `S[parent[i]]` (`3.0 MiB / layer`), written earlier by the **same CTA `(v_tile, head)`** with `GDN_STREAMING_STORE = 0`. Active ancestor depth `<= 4` uses `<= 12 MiB/layer`, fitting inside CMP 170HX's **`40 MiB` L2 cache** (`~3.0 TB/s`), with worst-case cold HBM bound at `1.2 TB/s`:

| Config | Total GDN Rec Bytes (R0 20L / R1 16L) | Revisit Delta Bytes (R0 / R1) | Revisit Time (L2 `3.0 TB/s`) | Revisit Time (HBM `1.2 TB/s`) | Total GDN Rec Time (HBM Floor) |
|---|---:|---:|---:|---:|---:|
| `M=5, B=1` (`v13` deep) | `360 / 288 MiB` | `0 / 0 MiB` | `0.000 ms` | `0.000 ms` | `0.540 ms` |
| `M=8, B=1` (`v13` short) | `540 / 432 MiB` | `0 / 0 MiB` | `0.000 ms` | `0.000 ms` | `0.810 ms` |
| **`M=8, B=2 (R=1)`** | **`600 / 480 MiB`** | **`+60 / +48 MiB`** | **`+0.036 ms`** | **`+0.090 ms`** | **`0.900 ms`** |
| **`M=8, B=3 (R=2)`** | **`660 / 528 MiB`** | **`+120 / +96 MiB`** | **`+0.072 ms`** | **`+0.180 ms`** | **`0.990 ms`** |
| **`M=8, B=4 (R=3)`** | **`720 / 576 MiB`** | **`+180 / +144 MiB`** | **`+0.108 ms`** | **`+0.270 ms`** | **`1.080 ms`** |
| `M=12, B=3 (R=2)` | `900 / 720 MiB` | `+120 / +96 MiB` | `+0.072 ms` | `+0.180 ms` | `1.350 ms` (+`m16` MoE penalty) |
| `M=16, B=4 (R=3)` | `1,200 / 960 MiB` | `+180 / +144 MiB` | `+0.108 ms` | `+0.270 ms` | `1.800 ms` (+`m16` MoE penalty) |

### 3.4 Modeled End-to-End Acceptance & Throughput (`tok/s`)

Using calibrated CMP 170HX round latency (`M=5` `12.64 ms`, `M=8` `13.45–13.52 ms`, `M=12` `15.7 ms`, `M=16` `17.8 ms`, `+0.07 ms/revisit`, Layer-48 draft `0.12 + 0.38 × steps ms`):

| Topology | `M` | Draft Steps | Revisits | Deep `170k` (`p=[0.62,0.16,0.06]`) | Hard `170k` Sampled (`p=[0.50,0.18,0.08]`) | Short Sampled Mix (50% easy / 50% hard) | Short Greedy (`p1=0.87`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Chain k=4` (`v13` deep) | `5` | `4` | `0` | `2.382 / 14.28 ms` (base) | `1.938 / 14.28 ms` (base) | `-7.6%` | `-15.4%` |
| `Chain k=7` (`v13` short) | `8` | `7` | `0` | `-5.4%` | `-9.5%` | `3.313 / 16.30 ms` (base) | `5.168 / 16.30 ms` (base) |
| **`T8-DeepAsym` (`5+2`)** | **`8`** | **`4`** | **`1`** | **`+8.0%`** (`2.731` emit) | **`+8.8%`** (`2.239` emit) | **`+1.2%` static** | `-7.1%` static |
| **`T8-Bal2` (`4+3`)** | **`8`** | **`3`** | **`1`** | **`+9.6%`** (`2.702` emit) | **`+12.3%`** (`2.252` emit) | `-2.5%` static | `-14.1%` static |
| **`T8-Fork2` (`4+1+2`)** | **`8`** | **`3`** | **`2`** | **`+10.6%`** (`2.740` emit) | **`+14.0%`** (`2.297` emit) | `-2.5%` static | `-14.4%` static |
| **`T8-Bush` (`3+2+2`)** | **`8`** | **`2`** | **`3`** | **`+9.4%`** (`2.654` emit) | **`+17.3%`** (`2.315` emit) | `-10.1%` static | `-24.5%` static |
| **`Adaptive M=8` (`k=7` / `Fork2` or `5+2` / `Bush`)** | **`8`** | **`2–7`** | **`0–3`** | **`+11.6%`** (`2.738` emit) | **`+14–17%`** | **`+8.4%`** (`3.439 / 15.61 ms`) | **`0.0%` (chain on high-conf)** |
| `T12-Asym` (`6+3+2`) | `12` | `5` | `2` | `-1.7%` | `-0.7%` | `-4.6%` | `-11.2%` |
| `T16-Full` (`5+3+2+...`) | `16` | `4` | `6` | `-7.4%` | `-3.2%` | `-19.1%` | `-31.7%` |

**Decision:** Standardize on **`M <= 8`** (`MAX_TREE_NODES = 8`, `MAX_TREE_DEPTH = 8`) with **DFS-preorder named topologies + Confidence-Adaptive selection**.

---

## 4. Mathematical Proof of 100% Lossless Tree Verification

### 4.1 Greedy Tree Verification (`temperature == 0.0`)
Starting at `u = 0` (the previous round's emitted token):
1. Target evaluates exact logits `z_u` conditioned strictly on committed prefix + ancestor path `0 -> ... -> u` (zero sibling leakage in GDN, PLE, QSA, or presence mask).
2. Compute `t* = argmax(z_u)` (exact lowest-ID tie-break).
3. If any child `c` of `u` satisfies `token(c) == t*`, accept `c`, append `t*`, set `u = c`, and repeat.
4. Otherwise emit `t*` as the bonus token and stop. Committed path is `0 -> ... -> u`, accepted node is `u`.

### 4.2 Sampled Tree Verification (`temperature > 0.0`, `top_k`, `top_p`, `presence_penalty`)
**Algorithm (Without-Replacement Sequential Residual Rejection Sampling):**
- **Drafting at node `u` with fan-out `B`:** Given draft probability distribution `q` (computed over `lm_topk20` with the request's `temperature`, `top_k`, `top_p`, and zero penalties, falling back to remaining un-truncated top-20 softmax if the nucleus empties so all `B` children remain distinct and valid):
  - For `j = 0 .. B - 1`: form conditional distribution `q^{(j)}` by zeroing previously drafted sibling tokens `{x_0, ..., x_{j-1}}` and renormalizing; sample `x_j ~ q^{(j)}` using stateless `uniform(seed, pos, Stream::TreeDraft(j))` (`j = 0` matches `Stream::Draft`). Store `(x_j, q^{(j)})`.
- **Target verification at node `u`:** Compute exact target distribution `p` (with exact `presence_penalty` counted over committed reply tokens + ancestor reply path `0 -> ... -> u`, never siblings). Set `r^{(0)} = p`:
  - For `j = 0 .. B - 1`:
    - Draw `u_j = uniform(seed, pos, Stream::TreeAccept(j))`.
    - Accept child `c_j` (token `x_j`) if `q^{(j)}(x_j) > 0` and (`r^{(j)} == q^{(j)}` or `u_j * q^{(j)}(x_j) < r^{(j)}(x_j)`). If accepted, append `x_j`, set `u = c_j`, and proceed to `u`'s children.
    - On reject, update `r^{(j+1)}(v) = norm(max(r^{(j)}(v) - q^{(j)}(v), 0))`.
  - If all `B` children reject, draw bonus token `y ~ r^{(B)}` via `uniform(seed, pos, Stream::Residual)` (or `Stream::Plain` if `u` is a leaf with `B = 0`), append `y`, and stop.
- **Exactness Proof:** Conditioned on `(x_0 = a, Reject 0)` (which has positive probability only when `q^{(0)}(a) > p(a)`, implying `r^{(1)}(a) = 0`), the recursive stages `1..B-1` output exact marginal `r^{(1)}(v)` independent of `a` for any conditional `q^{(1)}(\cdot \mid a)` (including without-replacement `q^{(1)}(a \mid a) = 0`). Summing over `a` yields `P(out = v) = min(p(v), q^{(0)}(v)) + Z_1 * (max(p(v) - q^{(0)}(v), 0) / Z_1) = p(v)`. By induction on `B`, the emitted token distribution equals `p` identically. Verified analytically across 50 random `(p, q)` pairs × `B = 1..4` with max TV distance `2.78e-16`.

---

## 5. End-to-End Architecture & Kernel Design

### 5.1 Canonical `TreeSpec` Representation (`runtime/src/executor/tree_spec.rs`)
Fixed-size, stack-allocated (`Copy`) descriptor for `1 <= len <= 8` nodes in DFS preorder (`parent[0] = -1`, `0 <= parent[i] < i`, `depth[0] = 0`, `depth[i] = depth[parent[i]] + 1`):
- Presets (`--mtp-tree-topology`): `deep-asym` (`5+2`), `fork2` (`4+1+2`), `bal2` (`4+3`), `wide3` (`4+2+1`), `bush` (`3+2+2`), `chain` (compatibility/testing), and `adaptive` (default when `--mtp-tree` is ON, switching via `--mtp-tree-branch-threshold`, default `0.80`).
- Pure deterministic helpers (unit-tested): `gdn_conv_ancestors()`, `ple_ancestors()`, `qsa_path_slots(base_len)`, `qsa_closed_blocks(base_len)`, `presence_anc_mask()`, `path_to(node)`, `frontier_levels()`, `validate()`.

### 5.2 Kernel Additions (All Opt-In, Additive, `0 B` Spills, Legacy `.text` Untouched)

1. **`kernels/gdn_cuda/gdn_warp.cu` (additive entries in `gdn_cuda`):**
   - `gdn_conv_prepare_ba_tree_k8_cuda`: reads committed `conv[slot + 1, :, 0..3]` **read-only**; uses precomputed `tree_conv_anc[M * 3]` for each node's 3 predecessor taps (`-3..-1 -> prior[0..2]`, `a >= 0 -> x[bos + a]`); writes post-token 3-tap snapshot to `conv_snapshots[slot, node, :, 0..3]`; computes identical SiLU + L2-norm `q`/`k` + `v` + `decay`/`beta`.
   - `gdn_recurrent_warp_tree_k8`: DFS-preorder recurrence taking `const int32_t* tree_parent`. For `i_t == 0`, loads `h0` from `ssm_state_indices[num_accepted - 1]`. For `i_t > 0`, if `parent[i_t] == i_t - 1` keeps `h` in registers (`0 B`); else reloads `h` from `ht[ssm_state_indices[parent[i_t]]]` (intra-CTA coherent, `0` barriers). Writes `ht[ssm_state_indices[i_t]]` for all `i_t`.
   - `ple_short_conv_tree_k8_cuda`: raw SM80 CUDA kernel for Layer 1 PLE short-conv (`C = 10,240`, `K = 4`, `D = 3`, `STATE_LEN = 9`) reading `ple_state` read-only + `tree_ple_anc[M * 10]` (taps `d = 9, 6, 3, 0`), writing `out` + `ple_snapshots[slot, node, c, 0..9]` (`d = 8..0`). Avoids touching the `layer0` Triton pack!
2. **`kernels/qsa_cuda/qsa_tree.cu` (new compact standalone SM80 CUDA pack `qsa_tree_cuda` — zero edits to `qsa_select_hist.cu`, `qsa_index_scores_cuda.cu`, or `qsa_prefill_attn.cu`!):**
   - `qsa_qk_norm_rope_cache_tree_cuda`: splits `rope_positions[i] = base_len + depth[i]` (RoPE) from `cache_positions[i] = base_len + i` (KV write). Preserves `--qsa-prep-overlap`.
   - `qsa_index_prep_tree_cuda`: norms/RoPEs `index_q[i]` at `rope_pos[i]`, writes raw indexer-K to `ring_snapshots[slot, i, 128]`, and whenever `(rope_pos[i] + 1) % 4 == 0` pools 4 ancestor raw keys (`tree_conv_anc[i]` + self) into `tree_compressed[slot, i, 128]`. Leaves `caches.ring` and `caches.compressed` **read-only**.
   - `qsa_tree_block_scores_cuda`: 1-CTA epilogue scoring the `0..2` tree-closed blocks along each node's ancestor path into `scores[i, committed_blocks + c]` after unchanged `qsa_index_scores_m8_cuda` scores `0..committed_blocks - 1`.
   - `qsa_tree_remap_selection_cuda`: 1-CTA/row post-pass after unchanged `qsa_select*`, remapping any logical token `p >= base_len` in `selection[row, 0..count]` to `tree_path_slots[row * 8 + (p - base_len)]`. Every existing QSA attention kernel runs **100% unchanged**!
   - `qsa_tree_commit_compact_cuda`: single-launch commit compaction across all QSA layers on a rank (`k = 0..=a` ascending in-place KV compact when `path[k] != k`, compressed-key copy on closed blocks, ring copy for open-group tail) plus optional Rank-1 `streams_a` row compaction for contiguous `DeviceMultiRows`!
3. **`kernels/topk_cuda/lm_topk_splitv.cu` (additive entries in `topk_cuda`):**
   - `lm_topk20_penalized_tree_split_cuda`: identical to `lm_topk20_penalized_split_cuda` except checking `(step_anc_mask[row] >> k) & 1` so node `row` only penalizes its own ancestors (never siblings). Shares existing `lm_topk20_penalized_merge_cuda`!

### 5.3 MTP Layer 48 Parallel-Frontier Tree Drafting & PP=2 Integration
- **MTP Layer 48 (`runtime/src/executor/mtp.rs`):**
  1. Absorb accepted path (`1..=8` contiguous compacted `DeviceMultiRows`) via existing `absorb` path → gives root `lm_topk20` logits/IDs.
  2. Decide active `TreeSpec` (fixed preset, or `adaptive` root top-1 confidence check falling back to `v13` `--mtp-single-graph` chain when confident).
  3. Expand root's `B_0` children (greedy top-`B_0` or sampled without-replacement with exact conditional `q^{(j)}` distributions).
  4. For each remaining frontier level `d = 1..max_depth - 1` with `F_d` internal nodes (`1 <= F_d <= 4`): run one Layer-48 `step_mtp_tree_frontier` (reusing `qsa_tree` kernels with Layer 48's `base_len = new_base_pos + 1`, `caches.ring` and `caches.compressed` untouched, `--mtp-reuse-qsa-selection` honored at `visible > 512`), expand children for each frontier node.
  5. Rewind Layer 48 `slot.position = new_base_pos` (`0` ring writes occurred during tree drafting!).
- **PP=2 (`--pp-split 26`, `--pp-pipeline-mtp`, `--fast-commit`):**
  - Solo (`batch == 1`) tree round carries `TreeSpec` (`<= 192 B`) alongside `token_ids[0..M]` through `PendingVerify` / `MtpRank1Job` (`Rank 0 -> Rank 1`).
  - Rank 1 runs exact tree verification (`verify_tree_greedy` / `verify_tree_sampled`), compacts `streams_a` along `accepted_path`, commits Rank 1 via `commit_tree`, and returns `TreeCommit { request, accepted_path, tree }` to Rank 0 via the existing `--fast-commit` deferred commit hook (`pending_rank0_commits` / `commits0_tx`), overlapping GPU 0's `gdn_batch_commit_restore_cuda` + `qsa_tree_commit_compact_cuda` + PLE copy behind GPU 1's Layer 48 tree drafting!
  - `batch >= 2` (`c2..c16`) and `base_len + M > max_context` automatically fall back to `v13` linear chain (`0%` regression on Config B).

---

## 6. Opt-In CLI & Rollout Gates

- `--mtp-tree` (`default = false`): master switch (`0 B` VRAM delta when OFF).
- `--mtp-tree-topology <adaptive|deep-asym|fork2|bal2|wide3|bush>` (`default = adaptive`).
- `--mtp-tree-branch-threshold <f32>` (`default = 0.80`): root top-1 probability threshold below which `adaptive` switches from linear chain to branching tree.
- **Local Verification Gates (this worktree, no VM131 GPU access):**
  1. Exact Rust + Python CPU reference oracles for GDN conv/recurrent tree, PLE n-gram + short-conv tree, QSA tree KV/indexer/selection/compact, presence-penalty ancestor mask, and Without-Replacement tree rejection sampling (analytical TV distance `< 1e-12` + 200k-sample chi-square/TV test).
  2. Mock CUDA driver end-to-end tests: Rank 0 + Rank 1 + Layer 48 tree draft -> verify -> commit -> rewind + PP=2 deferred `--fast-commit` + `--pp-pipeline-mtp` + `c1 <-> c8` transitions + `0 B` VRAM delta when OFF.
  3. `cargo fmt --check`, `cargo check --all-targets --offline`, `cargo test --offline`, `python3 -m unittest discover -s tests -v`.
  4. Independent branch review (`gemini-4-neon (high)`), followed by owner-coordinated VM131 SM80 kernel compilation (`0 B` spills) and alternating qualification (`v13` vs `v13 + --mtp-tree`).
