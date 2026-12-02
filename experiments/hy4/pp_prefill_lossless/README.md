# Exact Hy4 prefill handoff packing

The prototype reduces a packed ticket from 24,576 to 19,200 bytes per row (21.875%, 1.28×). It reproduced every BF16 word in the archived inputs and an exhaustive desktop test. The CPU codec exceeds the peer-copy budget at all four widths. The SM80 pack and unpack compiled with zero spills. Physical parity and latency remain open, so the experiment has no Hy4 serving switch.

## Handoff and baseline

The source is `76e278706f0f4d2acf37769dbaa2101a2dee1d90`. Rank 0 owns layers `0..split` and rank 1 owns `split..42`. The tensor to copy is the output **after** the final MLP residual injection on rank 0. The corresponding capture keys for splits 21, 22 and 23 are `layer.20.streams`, `layer.21.streams` and `layer.22.streams`. The layout is row → stream → 3,072 contiguous channels, stored as unsigned 16-bit BF16 words. Each rank has one activation scratch, shared by all slots, and transfers only the prefix for the active ticket. Head projection is downstream of rank 1. [Split and tensor constants](../../../runtime/src/executor/hy4/mod.rs#L35) · [Residual write and observation](../../../runtime/src/executor/hy4_resident/layer.rs#L469)

Peer delivery fences the source stream, calls `cuMemcpyPeerAsync` on rank 1 and fences rank 1. At startup Hy4 selects the host route if rank 1 cannot access rank 0. The host route enqueues rank-0 D2H and fences a source event before the CPU copies between two pinned buffers. It then enqueues rank-1 H2D and fences the destination stream. Each host route moves one payload per DMA direction plus one pinned-memory CPU copy. An error enabling peer access fails startup. The source has a distinct legacy Qwen flag with a variable-length V3 format. Its parser, dependency on MoE overlap and peer-only path are specific to Qwen. [Hy4 transport](../../../runtime/src/executor/hy4_resident/mod.rs#L678) · [Route selection](../../../runtime/src/executor/hy4_resident/mod.rs#L902) · [Host event fence](../../../runtime/src/cuda/mod.rs#L1652)

W17's serial K5 CUDA trace has 62 single-row, four P32, two P36 and two P45 copies. All are rank 1 P2P observations with the exact raw byte count and no dispatch or boundary error. The observations have no request scope. The sole sampled P2P event is the 24,576-byte transfer at 32.992 µs. W21's long-prefill audit establishes the P64 split-22 path and its one live slot. W22's P64 jobs execute isolated synthetic attention and index work. The archived P512 normal HTTP campaign has CPU preflight. These last three artifacts supply geometry and workload context. The W17 event and two-size physical copy calibration are the transport evidence used here.

## Codec and bandwidth

A 128-word tile keeps 128 sign/mantissa bytes and 64 bytes of four-bit exponent codes. A one-byte base is the maximum finite exponent minus fourteen, floored at zero. Codes 0–14 are unsigned deltas. Code 15 takes one literal exponent from the seven-byte escape tail. Integer operations preserve subnormals, both zeros, both infinities and all NaN payloads. A tile requiring eight escapes sets a rank-0 flag and sends the original BF16 payload for the entire ticket. The separate control read is 4 B whether packed or raw, and no packed bytes move on raw fallback.

The genuine W15 arrays have 32 cold rows and 36 chat rows per split. The matching native cold/chat archives have the same raw words at these splits. The upstream HF eager BOS and the archived three-row native split witness supply additional words. Only P32 is a contiguous cold prefill capture at the measured width. P45 and P64 concatenate rows from short captures. P512 repeats a concatenation of 71 archived rows to measure work and capacity. Their results cannot establish the fallback frequency on real long tickets. Each timed split/width case used at most two escapes per tile. The modeled V3 variable-width format was slightly larger, including its per-tile headers and offsets. P32 V3 used 617,456–618,592 B versus the fixed format's 614,400 B. Full raw and packed digests are in the fixture manifest and desktop JSON.

The nine archived rank-0→rank-1 peer samples have medians of 24.065 µs at 20 KiB and 46.433 ms at 64 MiB. Their two-point fit is approximately 9.90 µs + 0.692 ns/B. That calibration enqueued on the source's default stream. The serving path enqueues on the destination stream, as the component gate does. The table treats the slope as a planning estimate. Host staging uses a separately measured rank-1 H2D fit of 0.613 ns/B. Rank-0 D2H and pinned memcpy latency have no matching archived calibration, so only the H2D part is shown.

| Rows | Raw B | Packed B | Peer copy µs, raw → packed estimate | Available pack + unpack + control budget, µs | Host rank-1 H2D savings, µs |
|---:|---:|---:|---:|---:|---:|
| 32 | 786,432 | 614,400 | 554 → 435 | 119 | 105 |
| 45 | 1,105,920 | 864,000 | 775 → 608 | 167 | 148 |
| 64 | 1,572,864 | 1,228,800 | 1,098 → 860 | 238 | 211 |
| 512 | 12,582,912 | 9,830,400 | 8,714 → 6,810 | 1,904 | 1,687 |

The desktop reference was a single pinned Ryzen 7 9800X3D thread with GCC `-O3 -march=native`. There were eleven timed encodes and eleven timed decodes per case after two warmups, with call order alternating. The machine was shared. The approximate paired phase medians by width were 0.63 + 0.50 ms, 0.88 + 0.70 ms, 1.27 + 1.00 ms, and 9.97 + 7.91 ms on the first pass. Release-code wall times excluded file reads, allocation and comparison. Each output was compared to the original bytes. The CPU reference costs about nine times the estimated peer serialization savings. The fitted peer slope implies at most about 52 ms of payload savings across the archived 14K prompt and 3.90 s across 1,048,540 rows if all tickets compress, before all added work and overlap. The archived W18 P64 cold 14K request took 2,273.699 s to first content. W21 and W22 contain no matched long HTTP comparison for this codec.

## Conditional native integration

Use one candidate-rank cubin and authenticate it before allocating. Thread a default-off eligibility choice through **prefill** dispatch, at both serial and paired entry points. Verification and decode can share this handoff call, so choose eligibility at the HTTP backend instead of treating every multirow target plan as prefill. Use `32 <= rows <= 512` for a first qualification. The wire helper's checked maximum has 49,152 tiles and launch grid X 12,288. Keep `usize` checked byte arithmetic for capacities and range validation, then convert the checked tile count to `u32`.

| Extra allocation with packing enabled | Rank 0 | Rank 1 |
|---|---:|---:|
| Device | `min(stage_rows, 512) * 19200 + 4` | `min(stage_rows, 512) * 19200` |
| Pinned host | 4 B | 0 B |
| At stage capacity P512, device B | 9,830,404 | 9,830,400 |

Keep the raw scratch and, on host transport, both original raw-size pinned buffers. At P512 those existing buffers are 12,582,912 B each. Account for the incremental device allocations in each rank's live workspace before the peak/max calculation and actual free-memory admission. No per-slot replicas are required for the current fence schedule. The guarded test allocates both staging buffers on both routes for direct comparison and adds canaries. Its receipt reports these test allocations separately.

1. On rank 0, clear the device flag, enqueue pack behind the final residual write and enqueue its 4-byte pinned readback in the same stream. Wait for that event. If the flag is set, choose the original raw pointer. CUDA errors take the existing failure path.
2. Peer mode copies the exact payload on rank 1. Host mode enqueues D2H of only the chosen payload, waits for it, copies the pinned prefix and enqueues H2D. Enqueue unpack after a packed copy on rank 1. Fence rank 1 before allowing the source scratch or host stage to be reused. Rank-1 kernels consume the original raw layout.
3. Serial ownership is published as `pending = Some(ticket)` only after delivery and drain complete. Rank 1 checks the same ticket. Cancellation releases the pending handoff before reuse. Paired prefill requires distinct slots, one layout and no pending handoff. Its order is A0, deliver A, A1, B0, optional A head, deliver B, B1 and optional B head, then both fences. B0 may overlap A1. B's rank-1 copy/unpack is queued after A1, protecting the single destination scratch. The normal scopes end before the copy. A native implementation should record handoff mode/bytes with an explicit ticket attribution, including metadata and each staging direction, without smearing the prefill rank timing into another slot.
4. On partial CUDA submission, drain both streams and retire on a failed fence before reuse. No ticket advances on failed delivery. A pair discards both staged tickets on forward error. The worker retires on partial commit. Physical checks should inject errors at pack, flag, copy, unpack and fence, and cover unequal ticket widths and canceled slots. Overflow is a successful raw delivery of the same ticket.

[Serial ownership and drains](../../../runtime/src/executor/hy4_resident/mod.rs#L1033) · [Paired dependency order](../../../runtime/src/executor/hy4_resident/mod.rs#L1256) · [Paired backend cleanup](../../../runtime/src/serve/hy4_native/backend.rs#L475)

## Reproduction and operator gate

Run the desktop verification from this checkout, with `archive` pointing to the private W15/W17/W21/W22 evidence root and `toolchain` pointing to an installed CUDA toolchain. Use the resulting manifest's recorded hash to validate the files. All artifacts are private and can be relocated together with the source tree.

```bash
src=experiments/hy4/pp_prefill_lossless
out=.local/pp-prefill-lossless-pack
mkdir -p "$out"
g++ -O3 -march=native -shared -fPIC -Wall -Wextra -Werror "$src/host.cpp" -o "$out/host.so"
"$toolchain/bin/nvcc" -O3 -arch=sm_80 --cubin -Xptxas=-v "$src/pack.cu" -o "$out/pack.sm80.cubin"
python3 -B "$src/measure.py" --archive "$archive" --host-library "$out/host.so" \
  --image "$out/pack.sm80.cubin" --out "$out/fixtures" > "$out/desktop.json"
python3 -B "$src/gate.py" --manifest "$out/fixtures/manifest.json" \
  --manifest-sha256 "$manifest_sha" --image "$out/pack.sm80.cubin"
```

The last command defaults to CPU verification. Inside the controller's approved exclusive window, use the same pins and append `--execute` for the physical gate. The operator's existing lock and restoration guard remain responsible for ownership and service state. The gate checks pinned UUIDs, PCI addresses, CUDA architecture, SM count, 175 W caps and idle memory/processes. It runs peer and forced pinned-host delivery, seven timed off/on/off triplets per case after two warmups, plus byte and canary comparisons outside the timing. The cases cover all splits and all widths, a tile with seven escapes, overflow fallback and every possible BF16 word. Rankwise byte receipts include the 4-byte flag and the distinct host-copy legs. The expected packed stream is produced independently on the CPU. The desktop build reports pack at 26 registers and unpack at 22, with zero stack, shared, local and spill bytes for both.

Advance to a same-ELF native off/on/off HTTP test only for widths where the packed component's full handoff beats both raw flanks beyond run-to-run noise. Gather real boundary distributions from those exact normal requests. Use fresh processes with identical request IDs, physical widths, split, model, packs, prefix policy, token limits and scheduler settings. Compare C1 serial and C2 distinct-slot overlap, exact output IDs and boundary words, staged ticket counts, raw fallback rates, rankwise copy sizes and measured memory peaks. Keep instrumented parity runs separate from uninstrumented TTFT/completion measurements and preserve both successful and failed receipts. If the component misses the copy budget, stop at the component result.

Each handoff records host wall time and an elapsed interval on rank 1's CUDA clock. The start event completes before rank 0 submits work. The end event follows the transfer and any unpack on rank 1. This device-clock interval includes dependency waits and host staging.

The first two-card run verified 16 fixtures on both routes and recorded host wall time. At split 22 and P64, peer medians were 983.082, 820.567 and 984.443 µs for raw, packed and raw. Pinned-host medians were 1334.472, 1109.055 and 1346.244 µs. The P64 input was assembled from shorter captures. Destination-clock timing and normal serving are separate qualification steps.
