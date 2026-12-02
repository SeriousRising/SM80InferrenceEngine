# Pack32 singleton routed experts

The default serving route uses the W9 ordered expert projection. Add `--hy4-ordered-expert-pack32-v1 DIR` to select the released Pack32 image for ordinary ordered k0 decoding or ordered k5 serial Q1 verification. The flag accepts the directory containing `manifest.json` and `ordered.cubin`. It works alongside either routed prefill width selector.

The selector checks each target ticket before routed execution. One plain or serial verification row uses three `[48, 16, 1]` launches at every routed layer. They consume the existing Marlin planes, ascending IDs, and hit counts. The activation and ordered weighted reduction keep their existing kernels. A paired submission has two independent tickets. At split 22 each selected ticket records 63 rank-0 launches and 60 rank-1 launches. Prefill, multirow verification, independent Q1 and the separate DFly2 proposer use their existing routes. Pack32 adds no tensor workspace.

The released manifest is `fdefbd4cb62ef351b6fa2dc4b043731304d2020b76c6bbcd596a4ef12f0cc411`. The cubin is `a6e1ed12ceef87a797006d1c4d5b992ce346f9ab4743099a960a7617b3e36a14`. The release was built from `900abe404158b8995d69b742ddd479c0dd47609c`. The serving selector requires the qualified W9 fidelity cubin `dbce8f8abfb6ead37538328f5390380493734b2578d18d59ee4b2cbc2276811c`.

## Component observations

Both CMP 170HX ordinals matched all six trained layer-1 and layer-22 rows. Replaying the guarded raw logs reproduced seven measured pairs and four warmup pairs per case, card and scope. Every timed readback matched the golden words, including the ordered reduction, normalized output and residual streams.

Across the twelve cases the routed CUDA-event medians were 0.539–0.550 ms for W9 and 0.286–0.288 ms for Pack32. Adding the residual stages gave 0.772–0.795 ms for W9 and 0.518–0.532 ms for Pack32. Host enqueue for the routed component was 47.2–49.7 µs for W9 and 47.1–51.8 µs for Pack32. The host intervals begin before event recording. The synchronized host interval ends after event synchronization. Initialization, poison writes and readbacks are outside the event and host intervals. This evidence covers the component on the two physical cards.

## Normal HTTP qualification

The versioned operator package wraps [the Pack32 runner](pack32_serving.py) in the existing exclusive-window and authenticated restoration guard. Its frozen W22 Profile A commands run six fresh processes. Each policy runs off, on and off on the same executable, with strict Q1, ordered KV-reuse prefill, zero prefix reuse and paired decode on split 22. Each arm runs six C1 waves, six C2 waves and six cold32 chains. C2 qualifies only when both fully committed prompts overlap for a positive interval on two distinct slots. Partial arms retain their receipts and stay out of the matched comparison.

The runner retains raw per-request streams, native target decisions, rank-local launch counts, slot residency, time to first content, and host wall times. Paired round time is recorded once per group. The router contract supplies the active cohort size of 16 experts per layer per physical singleton call. The sealed cold32 oracle includes all 32 IDs through EOS. Both policies compare exact output, finish reason and target decisions across their own three arms. HTTP serving timings and full-model device efficiency remain unmeasured for Pack32. Datacenter CUPTI hardware counters are unsupported on this CMP rig. [Profiler observations](normal-profiling.md)

Use the reviewed Pack32 operator bundle with the matching serving ELF. The guard checks the 8,400-second reservation before takeover. The job has 7,450 seconds for six 1,200-second arms and their supervision. Each arm permits up to 900 seconds for startup and up to 100 seconds per wave within the arm cap. A supervisor timeout makes that repetition incomplete even when the client has already saved its response.

```sh
cd "$PACK32_OPERATOR"
sha256sum -c inventory.sha256
python3 -B launch.py --series pack32-serving --execute \
  --launcher /home/charrison/SM80InferrenceEngine/.local/deploy/serve-18420.sh \
  --pause-seconds 8400
```
