# Unlocked Native A100 80GB PCIe (122 / 126 SMs) Dynamic Scaling & Live Qualification Plan

## Hardware Target (`vm131`)

Both CMP 170HX cards are permanently hardware-unlocked to native **NVIDIA A100 80GB PCIe** (`10de:20b5:10de:1533`, SM80 GA100, signed HPE VBIOS `92.00.A0.00.03`, HW HBM2e ECC + Row Remapper patched, stock `nvidia-open` ready):

| Card | SMs (vs CMP 170HX) | HBM2e | PCIe | Power Headroom |
|---|---:|---:|---|---|
| **`card0`** | **`122 SMs`** (was `70`, **+74%**) | `80 GiB` | Gen3/Gen4 x16 | `250–300 W` native A100 |
| **`card1`** | **`126 SMs`** (was `74`, **+70%**) | `80 GiB` | Gen3/Gen4 x4 | `250–300 W` native A100 |
| **Dual Pool** | **`248 SMs`** | **`160 GiB`** | — | `500–600 W` combined |

> Note on offline verification (`2026-12-19`): `vm131` and `250d` were powered off and `nvcc` is not installed on `pop-os`. All Phase 1 fixes below operate purely on Rust host launchers, dynamic scratch sizing, cuBLASLt cache validation, and Python verifiers — requiring **zero unverified `.cu` edits** and preserving all existing zero-spill verified SM80 cubins (`0 B` stack / `0 B` spills). Every change was verified across **351 Rust tests (`0` warnings under `RUSTFLAGS="-D warnings"`)** and **334 Python tests**.

---

## Phase 1: Landed Dynamic SM-Count & 80 GiB Fixes (Ready on First Boot)

| Component | File(s) | Previous 70/74-SM / 64 GiB Assumption | Dynamic Fix (`70`/`74`/`80`/`108`/`122`/`126` SMs) | Expected Impact on `122 / 126 SMs` |
|---|---|---|---|---|
| **CUDA Context** | `runtime/src/cuda/mod.rs`, `ffi.rs` | Repeated `multi_processor_count()` calls; engines ignored live SM count | Cached `ctx.sm_count()` queried once at context init via `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` | Single zero-overhead source of truth across all engines |
| **cuBLASLt Autotune Cache** | `runtime/src/cuda/blas.rs` | Validated only `(sm_major, sm_minor) == (8, 0)` (would silently reuse 74-SM GEMM algos on 122/126 SMs!) | Added `sm_count: Option<u32>` to `CublasLtAlgoEntry`; rejects mismatched `sm_count` and rejects legacy `None` tables when `live_sm_count != 74` | Prevents silent prefill regression from stale 74-SM tiles; forces clean 122/126-SM re-tuning |
| **Muse Glimmer 1.5 30B** | `runtime/src/muse_glimmer/engine.rs`, `vision.rs` | `NUM_ARGMAX_PARTS = 592` (`74*8`), `.min(1184)` (`74*16`) across dequant/SwiGLU/50L ViT, `NUM_GQA_SPLITS = 16` (`16`/`64` CTAs), `n64_sk1` underfilling `o_proj`/`qkv` (`96`/`104` CTAs) & tail-stalling `qkvg` (`136` CTAs), `32 MiB` BLAS ws | Dynamic `sm_count * 8` (`976`/`1008`) & `sm_count * 16` (`1952`/`2016`), `MAX_GQA_SPLITS = 64` with full-wave `61`/`63` (`M=1`) & `15` (`M=16`) full-attn splits, wave-gated `n64_sk1` falling back to `marlin_moe_fast` on `122/126` SMs, `64 MiB` BLAS ws on `>= 72 GiB` | **Decode/Verify:** eliminates 18–30 idle SMs on `o_proj`/`qkv`, 2x tail on `qkvg`, and 51–87% idle SMs on full-attn GQA. **Prefill/ViT:** full 2-wave saturation + `+60–80%` compute headroom at `250–300 W` |
| **Qwen 3.8 27B** | `runtime/src/qwen38_27b/engine.rs`, `config.rs`, `sm80-qwen38-27b-serve.rs` | `NUM_ARGMAX_SPLITS = 592`, `.min(1184)` dequant, `NUM_GQA_SPLITS = 32` (`128` CTAs -> **2x tail wave on 122/126 SMs!**), `conv` `block=256` (`40` CTAs -> 82–86 idle SMs), `restore` `sub_tiles=8`, `32 MiB` BLAS ws, `fits_64gib_cmp170hx` only | Dynamic `sm_count * 8`/`16`, `q38_gqa_decode_splits` = `61`/`63` (`244`/`252` CTAs = exact `2.0` CTAs/SM), `conv` `block=64` (`160` CTAs on `>= 100` SMs), `restore` `sub_tiles=16` (`768` CTAs), `64 MiB` BLAS ws on `>= 72 GiB`, `fits_80gib_a100` | **Decode/Verify:** kills 2x GQA wave-2 tail, 4x more conv CTAs across 48 GDN layers, full HBM2e `lm_head` saturation. **VRAM:** unlocks full native `262,144` ctx (~57.3 GiB) |
| **NemoChonk Nano 95B-A7B** | `runtime/src/nemochonk/engine.rs`, `config.rs`, `sm80-nemochonk-serve.rs` | `grid = 592` + coupled `argmax` scratch cap, `num_kv_splits_decode = 64` (51% SMs at `M=1`, **2-CTA wave tail at `M=2`**), `dsa_indexer_score = 512` (8–24 CTA tail), `num_argmax_splits = 128` (2–6 CTA tail), `restore` `sub_tiles = 16`, fixed `max_chunk = 3072` & `256 MiB` `dsa_scores` | Dynamic `lm_head_grid = sm_count * 8` (`976`/`1008`) with coupled scratch allocation, `dsa_decode_splits` (`m=1 -> 122/126`, `m=2 -> 61/63`, `m=3 -> 40/42`, `m=4 -> 30/31`), `dsa_indexer_grid` (`488`/`504` exact 4 CTAs/SM), `num_argmax_splits = sm_count * 2`, `restore` `sub_tiles = 15`, auto `512 MiB` `dsa_scores` + `64 MiB` BLAS ws on `>= 72 GiB`, CLI `--max-chunk` (`6144` opt-in), `fits_80gib_a100` | **Decode/MTP Verify:** eliminates `M=2/3/4` DSA wave-2 tail, ~1.8x less KV/CTA at `M=1`, full-wave `lm_head`. **Prefill:** `+60–75%` compute scaling (225 W TDP wall removed) + `--max-chunk 6144` option |
| **Shared Marlin Fast & Dense** | `runtime/src/executor/marlin_fast.rs`, `marlin_dense.rs` | `prefer_n256` forced `n256_t128` (`64`/`100` CTAs) on `M=1` `w2` leaving 22–62 SMs idle; hardcoded `AUX_C_TMP_ELEMENTS = 96 Ki`; `select_batch_decode` ran Stream-K locks on `N=13952` (`109 < 122`) | Gate `prefer_n256` on `est_mn_tiles >= sms` when `sms > 80`; scale `aux_c_tmp_elements(sms)` dynamically; prefer zero-lock `k128_n64_t128` (`218` tiles) when `N/128 < sms <= N/64` | **Decode/Batched Decode:** eliminates 22–62 idle SMs on `M=1` MoE `w2` and spin-lock contention on `qsa_qkv_idx` |
| **QSA / TopK / Small-GEMM / DFlash2** | `qsa_prefill_cuda.rs`, `qsa_cuda.rs`, `qsa.rs`, `qsa_scores_cuda.rs`, `topk_cuda.rs`, `small_gemm_cuda.rs`, `executor/mod.rs`, `qwen_dflash2/drafter.rs` | Static 74-SM split-K/split-V buckets (`decode_splits_v2`, `split_count=64/M`, `default_splits=128`, `wave_ctas=3*sms`, `topk` `<=16` cutoff, `small_n` `8/4/2`, `dflash2` `select_attn_splits`) | All plumbed with live `ctx.sm_count()` targeting `2×sm_count` CTAs (`4×sm_count` persistent QSA scores, `64` max QSA split-hist, `128`->`256` DFlash2 attn CTAs) while preserving exact `<= 80`-SM behavior | **Qwen4-35B / Flash-Next:** eliminates 50% GPU underfill at `M=1..4` QSA, `c16` TopK/QSA, and short/mid-ctx DFlash2 draft |
| **GPU Verifiers & Roofline Tools** | `tools/verify_nemochonk_gpu.py`, `tools/verify_qwen38_27b_gpu.py`, `tools/nvfp4_moe_triton.py` | Hardcoded `592`/`1184` grids and `1588.2 GB/s` / `166 TF` CMP 170HX ceilings | Live `cuDeviceGetAttribute(..., 16)` SM query + auto `1935 GB/s / 312 TF` A100 ceiling (`--peak-hbm-gbps` / `--peak-bf16-tflops` / `SM80_PEAK_GBPS`) | Honest `% of ceiling` reporting and full-wave parity verification on `card0`/`card1` |

---

## Phase 2: Staged CUDA Kernel (`.cu`) Wave (NemoChonk Qualified 2026-12-21; Others Pending)

1. **NemoChonk `tok_embeddings` GPU Placement (`--embeddings auto|gpu|host`) — LANDED & KEPT:** Added `nemochonk_embed_lookup_bf16` (`0 B` spills, `37/37` GPU parity PASS on both `126` & `122` SMs). Auto-places the `1.50 GiB` table in VRAM when `>= 3.50 GiB` free (`65.43 / 80.00 GiB` VRAM, `14.57 GiB` headroom on A100 80GB; stays host on 64 GiB). Lifted `300 W c6144` cold prefill `+1.5%..+4.0%` up to **`11,098.0 tok/s`**.
2. **NemoChonk `gdp_wy_scan` 96-CTA 1-Wave Variant — BUILT, PARITY-VERIFIED, DISPATCH PRUNED:** Compiled `nemochonk_gdp_wy_scan_96` (`0 B` spills, bit-exact vs 48-CTA), but live GPU 0 (`126 SMs`) microbenchmarks showed `-4.7%..-4.9%` regression (`860.2 → 902.1 µs` at `T=3072`, `1,706.0 → 1,794.1 µs` at `T=6144`) because splitting half-CTAs halves L1 reuse of `W/Kdec_T/Qdec/Mq`. Kept 48-CTA `gdp_wy_scan`; the 96-CTA kernel was removed on 2026-12-24.
3. **NemoChonk `w8a16_gemv_bf16_m1_2row` — LANDED & GATED (`N >= 8192`):** Compiled `0 B` spills, `0.0` max_abs vs `m1_4row`. Microbenchmarked on `126 SMs`: tied `m1_4row` on `N <= 6144` (`11.26–14.34 µs`), won `+4.5%` on `10752x3072` (`23.55 → 22.53 µs`). Gated dispatch to `sm_count > 80 && n >= 8192`.
   - **Bonus Bit-Exact Parity Fix:** Fixed `nemochonk_dsa_decode_splits` from `sm_count / m` (which broke `k=0 == k=1 == k=2` greedy parity due to split-KV FP32 reduction order drift) to constant `120` on `>= 120` SMs (`120/240/360/480` CTAs = zero wave tails at `M=1..4` on both `122` and `126` SMs, restoring 100% bit-exact `k=0 == k=1 == k=2` parity across both cards).
4. **Qwen 3.8 27B Overlapped Double-Buffered Prefill Dequant + Multi-CTA GDN Recurrence** *(pending)*: Add `fp8_deq_b` (`204 MiB`) + `deq_stream` + `ev_deq_done`/`ev_gemm_done` (matching Muse Glimmer), split 48-head GDN recurrence across 2–4 CTAs/head (`96–192` CTAs instead of `48`), and add Split-KV to `q38_dflash2_swa_attn` (`64` CTAs).
5. **Muse Glimmer `n64_sk2`/`sk4` & DFlash2 Split-KV** *(pending)*: Add Split-K to `MarlinDenseNvfp4N64ZeroLock` in `muse_marlin_nvfp4.cu` and Split-KV to `mg_dflash_bidir_attn_tc` (`16` CTAs). Since 2026-12-24 the first is part of `MarlinDenseNvfp4N64K128`, and only the split version of the second, `mg_dflash_bidir_attn_tc_split`, is left.
6. **Marlin Dense `SK8` & `select_u4` Split-K** *(pending)*: Add `split_k = 8` for `N=1024/2048/2560` W8A16 and Split-K for W4G128 DFlash2 5L projections (`16–80` CTAs).
7. **If re-qualifying `t3/hy4-flash-sm80`** *(pending)*: Remove/parameterize the 10 CMP 170HX rig guards (`0x20c210de`, `sms == 74`, `175 W`, hardcoded UUIDs) in `hy4_resident/pp_prefill.rs`, `hy4_resident/reuse_prefill.rs`, `tools/ingest_hy4_phase3.py`, `tools/bench_hy4.py`, and the 4 `kernels/hy4_*` gate scripts.

---

## Live Qualification & A/B Benchmark Runbook (Run When `vm131` Boots)

### Step 0: Hardware Inventory, Power Caps & Clean Build on `vm131`
```bash
# 1. Confirm unlocked A100 80GB PCIe state (10de:20b5, 81920 MiB, 122 & 126 SMs, stock nvidia-open)
ssh vm131 'nvidia-smi --query-gpu=index,name,pci.device_id,pci.bus_id,memory.total,power.limit,power.max_limit,driver_version --format=csv'

# 2. Refresh profiles/vm131-observed.json (after approving window)
python3 tools/inspect_host.py --ssh vm131 --output profiles/vm131-observed.json

# 3. Sync repo to vm131 and build release binaries (0 warnings)
ssh vm131 'cd ~/SM80InferrenceEngine && cargo build --release --manifest-path runtime/Cargo.toml --bins'

# 4. Invalidate stale 74-SM cuBLASLt tuning caches (also auto-rejected by new sm_count check)
ssh vm131 'mkdir -p ~/SM80InferrenceEngine/.local/cublaslt-cmp170hx-archive && mv ~/SM80InferrenceEngine/.local/*cublaslt*.json ~/SM80InferrenceEngine/.local/cublaslt-cmp170hx-archive/ 2>/dev/null || true'
```

### Step 1: Live SM80 Kernel Parity & Roofline Sweeps on Both `card0` (122 SMs) and `card1` (126 SMs)
```bash
# Qwen 3.8 27B parity + roofline (auto-detects 122 / 126 SMs and 1935 GB/s / 312 TF ceiling)
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/verify_qwen38_27b_gpu.py --device 0 --execute | tee .local/a100_qwen38_card0_122sm.json'
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/verify_qwen38_27b_gpu.py --device 1 --execute | tee .local/a100_qwen38_card1_126sm.json'

# NemoChonk Nano parity (auto-detects 122*8=976 and 126*8=1008 lm_head grids)
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/verify_nemochonk_gpu.py --device 0 --execute | tee .local/a100_nemochonk_card0_122sm.json'
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/verify_nemochonk_gpu.py --device 1 --execute | tee .local/a100_nemochonk_card1_126sm.json'

# Muse Glimmer 1.5 30B parity
ssh vm131 'cd ~/SM80InferrenceEngine && python3 tools/verify_muse_glimmer_gpu.py --device 0 --execute | tee .local/a100_muse_card0_122sm.json'
```

### Step 2: Live A/B Serving Qualification (Old 74-SM Baselines vs Unlocked `122 / 126` SMs + 80 GiB)
1. **Muse Glimmer 1.5 30B (`card0` 122 SMs & `card1` 126 SMs, test `250–300 W`):**
   - Dry-run check first: `./runtime/target/release/sm80-muse-glimmer-serve --max-context 262144`
   - Live serve (`--execute --device 0 --max-context 262144`): measure 6-rep median cold 2K/16K prefill (expected `~4,000–4,600 tok/s` vs `2,394` @ 175 W 74 SMs), DFlash-2 decode (`math`/`code`/`json`/`ctx2k`), `MUSE_BENCH_OPS=1` per-op profile, and 16K dual-needle bit-exact parity.
2. **Mistral 5 NemoChonk Nano 95B-A7B (`card0` 122 SMs, `--precision w8a16 --lm-head-precision w8a16`):**
   - A/B compare `--max-chunk 3072` vs `--max-chunk 6144` on 80 GiB (`63.5 GiB` VRAM, ~16.5 GiB free!).
   - Measure cold prefill `5.8K`/`14.8K`/`29.1K` (expected `~11,500–13,500 tok/s` vs `7,600` @ 225 W 74 SMs once the 225 W TDP wall lifts to 300 W), greedy `k=0` / `k=1` / `k=2` decode, Pixtral ViT prefill, and 100% lossless bit-exact `k=0 == k=1 == k=2` needle parity.
3. **Qwen 3.8 27B NVFP4 + DFlash2 (`card0` 122 SMs, `--max-context 262144`):**
   - Dry-run verify `fits_80gib_a100: true` (~57.3 GiB VRAM at full native 262K ctx!).
   - Live serve (`--execute`): measure cold 2K/16K prefill (expected `~3,800–4,400 tok/s` vs `2,358` @ 175 W 74 SMs) and DFlash-2 `k=7` decode + bit-exact `k=0 == k=7` parity.
4. **Qwen4-35B-A3B NVFP4 + DFlash2 (`sm80-serve`, single card `122/126` SMs + `--dp 2` across `248 SMs / 160 GiB`):**
   - Re-tune cuBLASLt cache per card (`sm_count: 122` and `sm_count: 126`).
   - Measure `c1` greedy/sampled, `c4`/`c8`/`c16` batched decode, `24.9K`/`88.9K` cold prefill, and `--dp 2` aggregate throughput.
   - Archive verified results as `baselines/*-a100-80gb.json` without overwriting existing `*-cmp170hx.json` provenance.
