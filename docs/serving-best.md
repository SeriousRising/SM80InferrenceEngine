# Running the best native serving stack

This is the stack measured at the end of the November 2026 program (main `a81c176`). Every flag below is opt-in. The engine defaults are the conservative, earlier behaviour, so a bare `sm80-serve` is slower. See `STATUS.md`, "Current best serving stack", for the measured numbers.

GPU work on VM131 needs an approved window; read [execution.md](execution.md) first.

## Artifacts

Build and export these once from a main checkout on VM131. Paths are relative to `runtime/`, as in the scripts under `.local/run-*.sh`.

| Artifact | How | Notes |
| --- | --- | --- |
| `../build/kernels/layer0` | `tools/build_kernels.py --set layer0` in the `qwen38-pp2:rebuilt` image (mount the real `.local` as `/repo/.local` and set `TRITON_CACHE_DIR` there) | 35 kernels on main |
| `../build/kernels/qsa` | `tools/build_kernels.py --set qsa` | |
| `../build/kernels/marlin_moe` | `tools/build_kernels.py --set marlin_moe` with `--env NVCC=/usr/local/cuda/bin/nvcc` | includes the warp align kernel |
| `../build/kernels/marlin_dense` | `tools/build_kernels.py --set marlin_dense` with nvcc | wide tiles need this set |
| `../.local/packages/layers0-27.ref.qep` | `tools/export_package.py --layers 0-27 --embedding --reference-weights` in the image (host Python lacks numpy) | rank 0 for `--pp-split 28` ([pp-split.md](pp-split.md)) |
| `../.local/packages/layers24-47.ref.qep` | rank-1 package; the split loads its 28-47 subrange | |
| `../.local/packages/mtp.ref.qep` | MTP drafter package ([mtp.md](mtp.md)) | |
| `../.local/draft-ids-65536.json` | `tools/draft_vocab.py` (pruned 64k draft vocabulary) | |
| `../.local/timing/w8a16-tuning-uu.json` | `layer0-run --tune` ([execution.md](execution.md)) | |
| `../.local/cublas/libcublasLt.so.13` | the cuBLASLt library the engine loads | |

## Command

Multi-user (continuous batching with pipelined batched MTP); set `N` to the concurrency, e.g. 8 or 16:

```sh
sm80-serve --listen 127.0.0.1:18431 --pp-peer on \
  --pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --moe-align warp \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide \
  --small-gemm fused --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels fused-batch --prefill-chunk 80 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh \
  --max-batch N --batched-prefill --pp-pipeline-mtp
```

For a dedicated single-user server, replace the last line with `--max-batch 1 --pp-overlap-prefill`; this is the serial path.

`sm80-serve` exits on SIGTERM with status 143. A script running under `set -e` must tolerate that (`wait "$pid" || [ $? -eq 143 ]`).

## What each flag buys (measured, greedy-nothink)

| Flag | Unit | Effect |
| --- | --- | --- |
| `--pp-split 28` | VVV | balances the two devices; c8 453.5 -> 495.0, c16 583.5 -> 625.2 |
| `--moe-align warp` | YYY | align kernel 1.01 -> 0.38 ms per rank-0 step at 16 requests; c16 +1.8% |
| `--gdn-kernels fused-batch` | UUU | exact; c8/c16 about +1% |
| `--hc-kernels fused-exact` (with `hc_combine_norm`) | VV2/TTT | exact; fewer launches per layer |
| `--small-gemm fused` | RRR | router + shared expert in one GEMM; c1 155.6 -> 159.3 |
| `--marlin-dense-tiles wide` | SSS | qkvz above 16 rows without weight re-reads; c8 +2% |
| `--pp-pipeline-mtp` | OOO | two request groups overlap the devices; c8 +15%, c16 +21% (one 80-row batch measured -21%) |
| `--draft-vocab` + `--draft-head w8a16` | XX/SS | faster drafter; full-vocab heads measured slower at c16 with no acceptance gain |

Options on main that are **not** recommended:
- `--moe-backend triton` (LUT16): MoE is 2-3x slower under realistic routing.
- MTP depths other than 4: no gain, and they change near-tie ids.

These parked experiments exist only on their branches, not on main. All were measured exact but slower:
- `--gdn-snapshots final|final-deferred`: `t3/gdn-snapshots`, `t3/gdn-replay-fold`.
- `--small-gemm fused-large`: `t3/large-m`.
- `--moe-decode fused`: `t3/fused-moe-small-m`.
- `--marlin-moe-sched large-m`: `t3/moe-large-m-sched`.
- Per-projection Marlin tile tables: `t3/moe-small-m`. Calibration picked the default tile everywhere.
