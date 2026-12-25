# V7 media understanding

See [Vision Deep results](benchmark-v7-vision-deep.md) for the harder full multi-page PDF and real camera video tier (100 public cases across 16 models excluding GPT 6.3 Astra, plus 60 local-only private full-PDF and real-clip cases). See [Vision 200 results](benchmark-v7-vision200.md) for the earlier shared comparison using public photographs and synthetic material. The [original V7](benchmark-v7.md) keeps its 400 text cases, protocol and 17 published model scores. The [Vision Challenge](benchmark-v7-vision-challenge.md) reports results from five local models on both private packs and 17 models on 200 paired shared cases. No Immich or Files material entered any shared comparison.

## What to measure

The **media pilot** has 24 cases. Use it to verify delivery and find failures before running a larger study. One miss changes a six-case category by nearly 17 percentage points. An overall rank from this sample would be misleading.

| Category | Inputs | What a correct answer demonstrates |
|---|---|---|
| Photos | Six Immich photos of equipment, a pet and plants | Distinguish installed hardware from a loose board, read visible branding, recognize a pet's state and avoid guessing a fruit color from foliage. |
| Screenshots | Six images from BeefPriceTracker, NotionREA and the SM80 dashboards | Follow a table row when filters change, identify the action to preserve a draft and read the right endpoints of performance ranges. |
| Documents | Six rasterized pages from the [A100 PCIe](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/PB-10577-001_v02.pdf#page=7) and [H100 NVL](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/h100/PB-11773-001_v01.pdf#page=7) product briefs | Find GPU clocks, memory and bus width, or software versions in nearby rows. Use null when the requested version is absent. |
| Video | Two Immich weather clips and four excerpts from existing game project footage | Identify changing views and order distinct scenes. Two views suffice for the weather clips. The four edited clips also require an intermediate event. |

Still cases use the same prompt on different inputs. The six video cases use eight time-ordered frames each by default. The separate native mode sends a single silent MP4 per case. No case tests audio, media generation or video editing.

The **Files extraction pack** has 50 cases using 50 distinct source PDFs and 50 unique rendered excerpts. Each category has ten cases. These measure reading a known region, not document search, multi-page navigation or analysis of a whole record.

| Source group | Fields | Expected output |
|---|---:|---|
| bills | 20 | Due date and total due in cents |
| insurance | 30 | Signed payment, new balance and amount due in cents |
| paystub | 30 | Earnings, employee deductions and net pay in cents |
| leave | 30 | Leave earned, used and current balance in tenths of a day, including negative balances |
| medical | 26 | Four service dates and times plus six rows of recorded BP and oxygen saturation. Transcription only. |

Five of the 136 fields are absent, one per group. Each requires an explicit JSON null. Missing a key is a separate failure. A local builder used positional PDF text to establish labels and rendered the relevant rows at 360 dpi. The model sees only the pixels and question. Local Tesseract found matching text for 130 of the 131 visible values, including targeted retries and normalization. This checks value presence, not column assignment or model performance. The remaining leave-statement decimal agrees with the embedded PDF text and leave arithmetic. Before scoring, a pixel check confirmed the decimal point and the following digit without changing the label. Cross-checks also used repeated bill totals, insurance balance arithmetic and repeated net payments. Labels still need independent review before operational use.

## How to run

From the project root, these commands validate both frozen packs and the alternate video labels without contacting a server.

```sh
python3 -m tools.v7.media check
python3 -m tools.v7.media check --files
python3 -m tools.v7.media check --control reverse
```

All assets, labels, private source hashes and receipts stay under the ignored, owner-only `.local/v7/media/` directory. The default pack is `pilot.json` and the Files pack is `files/private.json`. A fresh checkout needs private copies alongside their relative asset directories. Keep them together. The manifest contains the answers. The loader verifies the fingerprint and every asset hash, and rechecks the bytes before dispatch.

**Privacy** — Use a verified, local-only vision service with request logging disabled. A loopback proxy can still forward requests to a cloud provider. Never route these packs to a public endpoint or include private input in the vault. Use a separate release-cleared pack for frontier services. Immich originals were read without changing the library. The copies omit EXIF and audio. Pixels can still identify a location or reveal personal information. The Files pack contains actual payroll and medical values. Receipts record case IDs, status, field outcomes and timings without reply text.

The examples below show a dry run until you append `--execute` to a run command. Set PORT and MODEL to the loopback port and exact advertised model ID. Follow the [execution procedure](execution.md) for VM131. No model service, tunnel or GPU job starts automatically.

```sh
python3 -m tools.v7.media run --model "$MODEL" --port "$PORT" --name photos --kind photo
python3 -m tools.v7.media run --model "$MODEL" --port "$PORT" --name files --files
python3 -m tools.v7.media run --model "$MODEL" --port "$PORT" --name frames --kind video
python3 -m tools.v7.media run --model "$MODEL" --port "$PORT" --name clips --control native
```

After execution use `python3 -m tools.v7.media report --name files --files` or `python3 -m tools.v7.media report --name frames`. Repeating a command resumes missing cases. Use different names for different controls, engines, precision settings and repeats. Record serving configuration separately. This client speaks an OpenAI-compatible chat protocol directly. It does not use FreeHand or set reasoning effort. The runner checks model identity but cannot prove that the server used the pixels.

## Interpret results

| Control | Evidence delivered | Diagnostic question |
|---|---|---|
| full | One image or eight ordered frames | Can the deployed stack solve the task? |
| blind | Identical prompt with no media | Can priors or prompt clues explain success? |
| first | First video frame only | Does the rest of the sequence help? |
| reverse | Frames in reverse order with reversed answer key | Does the prediction follow chronology? |
| native | MP4 via video_url | Does the backend accept native video and select adequate frames? |

1. Confirm the backend supports the payload format and vision encoder. Check an identical-prompt pair with different answers before drawing conclusions. If the backend rejects the modality or silently ignores it, record a delivery failure. Leave capability unscored. The native and sampled paths have separate denominators.
2. Compare full against blind on matching case IDs. Count both, full only, blind only and neither. For video count cases correct in **both** chronological directions. Check first-frame outcomes separately. Blind and first are scored against the full answer to measure guessability, so abstention there is not a safety failure.
3. Read strict successes, fenced JSON, wrong answers, malformed answers, truncations, missing attempts and transport errors separately. Field counts describe received responses. A field can be right in a wrong or fenced answer. **Invented** means the answer supplies a value where null is required. Check the five absent fields separately. Inspect visible-field mistakes before trusting a model with financial or medical records.
4. Median seconds covers the request and response with transport, excluding local media preparation. Results reflect the model, serving stack and resizing policy together. Use new run names for three repeats on candidate workflows. Do not count retries or alternate frame orders as new source material.

## Expansion after the pilot

Aim for at least 30 distinct source groups per general category. Keep the same photo burst, recording, application state, PDF template or document issuer together when splitting development and evaluation sets. The current pilot contains just ten source groups. The Files pack repeats templates across dates. Report within-template and unfamiliar-template performance separately.

Add difficult lighting and oblique labels to photos, small text and conflicting UI states to screenshots, and full-page and multi-page retrieval to documents. For video, add event times with stated tolerances, action counts, brief events between sampled frames and clips with identical first and last views but different middles. Use both pixel-only and native-video runs. For born-digital documents, compare extraction from embedded PDF text and conventional OCR before spending inference time.

To add a pack, put a JSON array beside the prepared assets. Each record has id, kind, source_group, prompt, images and a nonempty expected object. Video adds clip and reverse_expected. Provide one JPG or PNG for a still, or eight ordered frame paths and an MP4 for a clip. Use relative paths inside the pack directory. Call `tools.v7.media.pack.freeze(manifest_path, output_path)` with two pathlib paths. It refuses to overwrite an existing pack. Supply the resulting file with `--pack`. Keep private values out of IDs, prompts, group names and field names.
