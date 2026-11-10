# Unit: restore the committed conv history with one kernel launch per GDN pool

## Context

Read `docs/perf-audit-2026-11-09.md`, finding 1. After every batched MTP verify step,
`commit_many` restores each committing request's GDN convolution history from the snapshot row of
its last accepted token. Today that is one strided 2D device copy per request and per GDN pool
(10,240 rows of 3 BF16 elements, source pitch 3, destination pitch 7), then a position upload and
a blocking stream sync. At 16 requests the serving logs put this at about 3.8 ms of a 31.2 ms
pipelined step.

This unit is the kernel that replaces the copies. The Rust commit path changes in a later unit.

## What to build

A Triton kernel `gdn_restore_conv_kernel` in `kernels/layer0/gdn.py`, registered in
`tools/build_kernels.py` as the layer-0 kernel `gdn_restore_conv` with exactly this ABI:

| argument | type | meaning |
| --- | --- | --- |
| `snapshot_ptr` | `*bf16` | per-token conv snapshots, `[slot][SNAPSHOT_TOKENS][CONV_DIM][3]`, 16 slots |
| `conv_state_ptr` | `*bf16` | conv state pool, `[slot + 1][CONV_DIM][CONV_STATE_STRIDE]` (pool row 0 is the null block) |
| `slots` | `u64` | request `i`'s state slot in bits `4i .. 4i+3` |
| `accepted` | `u64` | request `i`'s accepted snapshot row in bits `4i .. 4i+3` |

Constants `CONV_DIM = 10240`, `CONV_STATE_STRIDE = 7`, `SNAPSHOT_TOKENS = 5`, and a channel block
size `BLOCK_C` of your choice. Grid `(B, cdiv(10240, BLOCK_C), 1)` where `B` is the number of
committing requests (1 to 16). The two scalars exist so a commit uploads no index buffer.

For each request the kernel copies snapshot row `accepted_i` of slot `slot_i` into the first three
history columns of that slot's conv state, for all `CONV_DIM` channels. That is exactly what the
strided copy does today. Nibbles above the request count are not part of the launch and may hold
anything.

## Requirements

- Byte-identical to the copies for every 16-bit pattern, including NaN payloads, infinities and
  negative zero. The kernel moves bits; it does no arithmetic on the values.
- Nothing outside the three history columns of the committing slots is written.
- Existing kernels in `kernels/layer0/gdn.py` stay as they are.

## Evidence that proves done

- An interpreter test in `tests/test_gdn_kernels.py` (`TRITON_INTERPRET=1`, see
  `docs/kernels-layer0.md` for the pinned environment) at the shipped constants for 1 to 16
  requests against a NumPy model of the strided copies. The test must be able to fail: show that
  it tells one snapshot row from another and that it notices a write outside the history columns.
- Regenerate `docs/kernels-layer0.manifest.json` if your environment can; say so if it cannot.
- `python3 -m unittest discover -s tests` passes.

No GPU. The device comparison and the serving A/B come later.
