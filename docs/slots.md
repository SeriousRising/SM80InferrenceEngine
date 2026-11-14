# Request slots (`--slots`)

Every executor (rank 0, rank 1 and the MTP drafter) keeps device state for a
fixed number of request slots. `--slots S` (1..=16, default 16) sets that
number on `sm80-serve` and `sm80-generate`. Fewer slots free device memory
for a larger `--max-context`. With the default, every allocation, buffer
offset and kernel argument is what it was before the flag existed.

    sm80-serve ... --max-context 262144 --slots 5 --max-batch 4 --prefix-cache 1

## What a slot is

A slot is one request's region in each per-slot pool. A cached prompt prefix
(`--prefix-cache`) and a start-group member each hold one slot too. The rules
at startup are:

    --max-batch <= --slots
    --max-batch + --prefix-cache <= --slots

Both are errors, not clamps. The scheduler does not rely on them: it reads
the slot count from the executors (the smallest of rank 0, rank 1 and the
drafter) and counts cache entries against it (docs/prefix-cache.md).

The slot table (`Layer0Executor::slots`) has exactly `S` entries. `acquire`
and `fork` hand out a free entry or return `SlotExhausted`, and every other
call checks its handle against the table first. Each per-slot pool is
allocated with `S` regions, so a handle that passed the check indexes inside
every pool. The conv kernels take the pool's line count, `S + 1`, as their
`num_cache_lines` argument.

No kernel bakes in a slot count. `gdn_restore_conv` packs a slot index into
four bits, which is why 16 stays the upper limit.

## Pool inventory

`C` is `--max-context`. Sizes are device bytes. "Row" is the unit a kernel
indexes.

Pools that scale with `S` (per GDN layer):

| Pool | Element | Rows | Bytes per slot |
|---|---|---|---|
| `conv` | BF16 `[10240, 7]` | `S + 1` (row 0 unused) | 143,360 |
| `recurrent` | FP32 `[48, 128, 128]` | `1 + 5 S` (row 0 unused) | 15,728,640 |
| `conv_snapshots` | BF16 `[10240, 3]` | `5 S` | 307,200 |

That is 16,179,200 bytes (15.43 MiB) per slot per GDN layer, plus 3,289,088
bytes of unused row 0.

Pools that scale with `S` (the PLE layer, rank 0 only):

| Pool | Element | Rows | Bytes per slot |
|---|---|---|---|
| `state` | BF16 `[10240, 9]` | `S + 1` (row 0 unused) | 184,320 |
| `snapshots` | BF16 `[10240, 9]` | `5 S` | 921,600 |

Pools that scale with `S` and `C` (per QSA layer):

| Pool | Element | Rows | Bytes per slot |
|---|---|---|---|
| `key`, `value` | BF16 `[512]` | `S C` each | `1024 C` each |
| `compressed` | BF16 `[128]` | `S C / 4` | `64 C` |
| `ring` | BF16 `[8, 128]` | `S` | 2,048 (no `C`) |

That is `2112 C + 2048` bytes per slot per QSA layer.

Pools that scale with `C` only:

| Pool | Element | Bytes |
|---|---|---|
| `scores`, per QSA layer | FP32, 80 step rows by `C / 4` | `80 C` |
| `cos_sin`, per executor with a QSA layer | BF16 `[C, 64]` | `128 C` |
| `page_table`, per executor with a QSA layer | i32, 16 batch rows by `C / 64` | `C` |

Everything else is unchanged by either flag: weights, step scratch (sized
for 80 flattened rows), index tables (sized for 16 batch rows), zero
sources, the head, graph buckets, and the host arrays.

At load each executor prints its per-slot total before it allocates
anything, so the cost of a choice is visible even when the load then fails
the memory check:

    layers 0-25: 5 slots, context 262144: per-slot pools 18298920960 bytes (17.042 GiB)

The layers name the executor: with `--pp-split 26`, 0-25 is rank 0, 26-47
is rank 1 and 48 is the drafter. The total includes the unused row 0 of the
`S + 1` pools. `Layer0Executor::slot_pool_bytes()` returns the same number,
and the load-time footprint check uses the same slot count.

## Picking S for a context

The target model has 36 GDN layers and 12 QSA layers (3, 7, ..., 47). The
drafter is one more QSA layer on GPU 1. At `--pp-split 26` rank 0 holds 20
GDN layers, the PLE layer and 6 QSA layers. GPU 1 holds 16 GDN layers and 7
QSA layers. Per slot:

    GPU 0: 309.7 MiB + 12,672 bytes per context token
    GPU 1: 246.9 MiB + 14,784 bytes per context token

Measured on VM131 with 16 slots (used memory of 65,536 MiB per card):

| `--max-context` | GPU 0 | GPU 1 |
|---|---|---|
| 16,384 | 50,268 MiB | 46,558 MiB |
| 65,536 | 59,806 MiB | 57,692 MiB |

The slopes are 0.194 and 0.2265 MiB per context token. The formulas give
0.1939 and 0.2264. Anchored on the 16,384 row they predict 59,801 and
57,684 MiB for the 65,536 row, within 8 MiB of the measurement.

Predicted use at `--max-context 262144`, from the same anchor. These rows
are estimates. No context above 65,536 and no slot count below 16 has been
loaded on the GPUs.

| `--slots` | GPU 0 | GPU 1 | Free on the tighter card |
|---|---|---|---|
| 4 | 56,199 MiB | 54,875 MiB | 9,337 MiB |
| 5 | 59,676 MiB | 58,818 MiB | 5,860 MiB |
| 6 | 63,154 MiB | 62,761 MiB | 2,382 MiB |
| 7 | 66,632 MiB | 66,704 MiB | does not fit |

Six slots fit on paper with about 2.3 GiB to spare. Five leave about
5.7 GiB and are the safer first load. To size another context, take the
anchor row, subtract 16 slots at 16,384 tokens and add `S` slots at `C`
with the per-slot figures above. The context-only buffers add another 609
and 818 bytes per context token on the two cards whatever `S` is.

## Tests

`runtime/src/executor/tests/slots.rs` and the `four_slots_*` and
`default_slots_*` tests in `runtime/src/serve/engine.rs` run on the mock
CUDA driver and the fake backend. The default-slot traces were recorded on
the commit before the flag existed. The four-slot tests cover pool sizes,
the estimate, equal outputs against sixteen slots, exhaustion, the highest
slot's bounds, startup validation and the scheduler's capacity, eviction
and group admission.
