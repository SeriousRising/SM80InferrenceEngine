# Wider packed consumer for the frozen 14K request

The split-22 request made 219 ordinary prefill submissions. It used 218 64-row submissions and one 48-row tail. The W12 dispatch geometry yields 35,076 chronological consumer launches across both ranks. The normal archived request reached first content in 696.400 seconds and spent 695.521 seconds in its prefill submissions.

| Selection | Tickets with any packed launches | Rank 0 launches | Rank 1 launches | W12 consumer event seconds across ranks |
|---|---:|---:|---:|---:|
| Current two-cut control | 2 | 228 | 180 | 0.985 measured |
| All exact wide geometries qualified by the two archives | 6 | 444 | 360 | 2.191 estimated |
| Entire 14K request, if all new cases qualify | 219 | 19,366 | 15,710 | 111.189 estimated |

The nine-cut archive adds DSA and SWA at past 0, 960 and 4,032, plus DSA at 8,192. SWA at 8,192 still needs physical qualification. The five trained timing anchors are 0, 960, 4,032, 8,128 and 13,952 past tokens. The estimate interpolates rank-local consumer times, uses the full SWA window from past 512, and scales the P48 endpoint by 64/48 only when estimating a nearby P64 submission. The all-pass estimate is 60.38 seconds on rank 0 and 50.81 seconds on rank 1. The summed event time is 16.0% of the archived TTFT. This measures the available work under an interpolation model. The trained triplet measures the actual TTFT difference.

## Component qualification

Staging replays each series on the CPU and seals its full preflight. Acquisition replay verifies that digest before accepting the binary header, per-row visible counts, slab unions and stripe geometry for either card.

The plan binds each new case to an exact past position, query width and head kind from the frozen request. The slab and final-stripe calculation is checked against the archived rank traces and replayed launches. DSA uses synthetic common and per-row spread selections, reversed page IDs, rank-local page strides and poisoned inactive buffers. Before 2,048 visible keys all earlier groups are compulsory and both DSA patterns select the same keys. SWA uses the deterministic wrapped ring. The W12 map and projection, aliased output, CUDA stream and graph timing primitives come from the original packed replay. The cubins retain their release digests.

Each exact case checks raw output and compares six alternating pairs after two warmups. The replay requires both physical cards, the joined W22 acquisition and authenticated handback, and matching raw output hashes for every timing. Promotion requires six wins and disjoint ranges for each stripe, the stripe-summed consumer, and map through consumer on both cards and every applicable pattern. A word mismatch records the failed card and retains the rejected raw files outside the verified inventory. A failed, slower, or missing comparison cannot qualify that head kind. The other head kind can qualify independently.

The historical job took 50.43 seconds with approximately 11.66 seconds of graph events including inferred warmups. The nine-cut job took 25.79 seconds with approximately 9.09 seconds of events. The staged plan uses the larger residual per card-case, inflates it and the rounded-up depth-specific event estimate by 1.75, and adds 25 seconds per selection. It schedules 610 new cases per card over ten independent 600-second caps, with 346–417 seconds estimated per selection and 4,054 seconds estimated in total before handback. W22 reserves 1,365 seconds per selection including restoration, with a 2,048 MiB cap per card.

| Selection | Past positions | Cases per card | Additional launch opportunity | Estimated trained consumer seconds |
|---|---|---:|---:|---:|
| packed-wide-01 | 64–2,432 | 81 | 3,276 | 12.77 |
| packed-wide-02 | 2,496–3,968 | 72 | 2,592 | 11.65 |
| packed-wide-03 | 4,096–5,440 | 66 | 2,904 | 11.73 |
| packed-wide-04 | 5,504–6,848 | 66 | 3,264 | 11.91 |
| packed-wide-05 | 6,912–8,320 | 64 | 3,384 | 11.80 |
| packed-wide-06 | 8,384–9,472 | 54 | 3,312 | 10.01 |
| packed-wide-07 | 9,536–10,624 | 54 | 3,672 | 10.09 |
| packed-wide-08 | 10,688–11,776 | 54 | 4,020 | 10.17 |
| packed-wide-09 | 11,840–12,928 | 54 | 4,104 | 10.26 |
| packed-wide-10 | 12,992–13,888 | 45 | 3,744 | 8.61 |

## Guarded handoff

The component bundle stages independently of any serving build. Keep `controller`, `private` and `incumbent_launcher` set to their approved paths. The launcher defaults to CPU preflight. Live execution requires the agreed VM131 window and the existing pinned incumbent.

```bash
python3 -B tools/stage_hy4_packed_wide.py --controller "$controller" \
  --components "$private/components" --report "$private/component-coverage"

(
  cd "$private/components"
  sha256sum -c inventory.sha256
  python3 -B launch.py --list
  python3 -B launch.py --desktop-root "$controller"
  python3 -B launch.py --series packed-wide-01 --execute \
    --launcher "$incumbent_launcher" --pause-seconds 1365 --output "$private/physical-component"
)
```

After handback, pass each returned archive with a repeated `--archive`. Pass the SHA-256 from the original component bundle seal with `--components-pin`. The desktop replay verifies each archive independently and reports all card/case verdicts. It writes a qualification file containing only the selected exact geometries and source event-log hashes. Run the [independent release builds](cyclic32-serving.md) from the combined controller source before staging the serving comparison.

```bash
python3 -B tools/stage_hy4_packed_wide.py --controller "$controller" \
  --components "$private/components" --components-pin "$component_pin" \
  --archive "$completed_selection" --report "$private/replayed-coverage" \
  --serving "$private/serving" --elf "$elf" --repeat-elf "$repeat_elf" --source "$source_tar"

(
  cd "$private/serving"
  sha256sum -c inventory.sha256
  python3 -B launch.py --series 14K-50 --desktop-root "$controller"
  python3 -B launch.py --series 14K-50 --execute \
    --launcher "$incumbent_launcher" --pause-seconds 20115 --output "$private/physical-http"
)
```

The serving comparison retains the frozen 14K and cold32 wires, the original 80-shape projection pack, strict serial Q1 and zero prefix cache. All three arms use the same ELF. Only the on arm supplies the detached qualification digest. The original flag without the detached digest still enables exactly the original two cuts. Missing head kinds and other ticket shapes use the W12 entry. The public receipt and request trace record the qualification digest and actual successful per-rank launches. The dry comparison also validates the frozen 81K wire and checks that the allocation plan matches across arms.

The archived-only serving stage exercises the wider receipt path with 804 launches from known synthetic component evidence. The remaining 34,272 require new physical measurements. The desktop mock uses a separately generated synthetic selector to exercise the upcoming widths and positions and cannot be promoted by the physical replay.
