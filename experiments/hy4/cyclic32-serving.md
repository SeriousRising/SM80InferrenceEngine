# Hy4 cyclic32 native prefill trial

`sm80-serve hy4 --hy4-reuse-project-cyclic32 DIR` enables the trial. Use it with `--hy4-reuse-kv-prefill --prefill-chunk 64`. `DIR` contains the released `manifest.json` and `cyclic32-593c9f64761717fd.cubin`. Startup authenticates both files, the W12 control packs, and the candidate's SM80 launch attributes. The candidate loads once on each rank. The startup receipt records those loads and the round trace records `cyclic32_launches_by_rank` on every prefill ticket.

The selector applies to ordinary 32-head indexed tickets with 13,952 committed rows and exactly 48 or 64 query rows. Both slabs have eight four-head stripes. The first capacity is 13,984 and the second capacity is 14,000 or 14,016. The candidate uses grid `[192, 4, 7]` and block `[128, 1, 1]` on each stripe. At split 22, seven indexed layers on rank 0 and five on rank 1 produce 112 and 80 candidate launches, respectively. The scorer, selected IDs, per-slab map, argument addresses, scratch allocation, and strict in-place Q/output consumer use the existing path. The consumer follows the projection on the same stream. W12 serves all other KV-reuse geometries, including the 40-row tail at 80,960 in the optional 81K request. Verification and singleton decode keep their existing dispatches.

## Evidence and limit

The [archive checker](cyclic32_evidence.py) sums the raw per-stripe CUDA intervals for each of six orders, then takes the median of those six sums. It verifies both cards and the strict aliased output counts. The [original component replay](../../kernels/hy4_prefill_cuda/reuse_project_cyclic32.md) checked live BF16 expansion words, unused output slots, buffer guards and the strict consumer. Its full scope starts with the map on the first stripe of each slab and ends after the strict consumer. The CUDA intervals exclude diagnostic writes, copies and host readbacks.

| Synthetic operands, ticket at 13,952 | Card 0 W12 → cyclic32, ms | Card 1 W12 → cyclic32, ms |
|---|---:|---:|
| 48 rows, common | 31.252 → 27.875 | 31.254 → 27.721 |
| 48 rows, spread | 97.932 → 79.941 | 97.807 → 79.527 |
| 48 rows, ties | 31.230 → 27.834 | 31.263 → 27.728 |
| 48 rows, signed | 48.642 → 41.527 | 48.542 → 41.398 |
| 64 rows, common | 35.372 → 31.995 | 35.720 → 32.096 |
| 64 rows, spread | 123.578 → 100.168 | 124.648 → 100.921 |

Each row won 6 of 6 full-path pairs, 96 of 96 full-path stripe pairs and 48 of 48 projection stripe pairs per slab on each card. The 1M synthetic P64 spread case won 6 of 6 full-path pairs per card and went from 547.207 to 448.652 ms and from 540.988 to 447.152 ms. Its two 65,440-position unions, one-head stripes, and synthetic 64-row ticket at 1,048,512 do not represent the real 28-row tail. The timed synthetic P28 and 244K cases remain outside the trial.

The trained, 80-shape W19 14K capture confirms the exact P48 ticket and launch geometry. Its indexed union lengths are 4,652–9,872 in the first slab and 3,876–5,048 in the second. The synthetic comparison exercised different live unions at the same launch geometry. Native knows the past length, slab size, capacity and head stripe before it enqueues the map. The scorer and map produce the actual union on the device. Choosing a measured live-union class on the host would require a readback and stream wait. The flag admits the two exact host geometries for physical qualification of arbitrary operand values at those shapes. It adds no union observation or synchronization. Actual trained parity and timing require the HTTP trial.

Earlier trained L0 sparse P7 at past 2,111 won all six pairs on both cards and remains outside the trial. Cold32, BOS and Q36 had mixed or flat results. Card 0 lost one full P48 SWA pair. All these shapes remain on the serving control. The 81K arm crosses 13,952 with 64 rows, exercises that same-depth component geometry and then keeps W12 at deeper tickets. The sweep alone cannot predict a request-level speedup from replacing one ticket.

## Reproduce the native release and stage the comparison

Use the archived W22 and 80-shape W19 data from the controller checkout. Build the ELF twice with Rust 1.99.1 in distinct source and target directories. The candidate cubin comes from the original CUDA 12.8.93 release. The [component package builder](../../tools/package_hy4_project_cyclic32.py) can rebuild that cubin and checks the SASS, resource attributes, ABI layout and released digest.

```bash
private="$PWD/.local/cyclic32"
mkdir -p "$private"
git ls-files -z runtime experiments/bend/admission_cases.txt.gz experiments/bend/lifecycle_cases.txt.gz |
  tar --mtime=@0 --owner=0 --group=0 --numeric-owner --null --files-from=- -cf "$private/runtime-source.tar"

for leg in a b; do
  root="$private/$leg"
  mkdir -p "$root/source" "$root/target"
  tar -xf "$private/runtime-source.tar" -C "$root/source"
  (
    cd "$root/source"
    export CARGO_TARGET_DIR="$root/target"
    export RUSTFLAGS="--remap-path-prefix=$root/source=/sm80-source --remap-path-prefix=$root/target=/sm80-target"
    cargo build --offline --locked --release --manifest-path runtime/Cargo.toml --bin sm80-serve
  )
done
cmp "$private"/{a,b}/target/release/sm80-serve

python3 -B tools/stage_hy4_cyclic32_native.py --controller "$controller_worktree" \
  --elf "$private/a/target/release/sm80-serve" --repeat-elf "$private/b/target/release/sm80-serve" \
  --source "$private/runtime-source.tar" --out "$private/operator"

python3 -B "$private/operator/launch.py" --series all --desktop-root "$controller_worktree"
```

The staged launcher defaults to CPU preflight. Each physical series runs the six-order raw component suite before and after the native HTTP comparison, with the established 1,800-second and 16,384 MiB component caps. The HTTP job uses three fresh Profile 1M processes on the same ELF, at split 22 with zero prefix cache, serial k5, strict Q1 and the physically successful 80-shape W19 ordered projection mode. Each process runs one sealed needle followed by cold32. The runner saves raw SSE and compares its decoded response with the native trace. Native prompt IDs, output IDs through EOS, and speculative decisions must match the pinned physical archives. The candidate arm must record the expected projection counts on its one target ticket. The off arms and cold32 must record zero candidate launches. The 81K final tail must also record zero. One observation per arm establishes the requested comparison and cannot distinguish a small latency change from run-to-run variation.

The start budget is 2,400 seconds per arm. Needle deadlines are 3,600 seconds for 14K and 12,600 for 81K. Cold32 has 180 seconds. The W22 guard requires a 23,715-second reservation for 14K or a separate 50,715-second reservation for optional 81K, including both component flanks and service handback. It verifies both physical cards, exclusive ownership, and authenticated restoration of the incumbent. A timeout, mismatched archive or missing flank leaves the comparison incomplete.

```bash
cd "$private/operator"
sha256sum -c inventory.sha256
python3 -B launch.py --series 14K-50 --execute \
  --launcher /home/charrison/SM80InferrenceEngine/.local/deploy/serve-18420.sh \
  --pause-seconds 23715
```

Physical execution requires the approved shared rig window described in [the execution handoff](../../docs/execution.md).
