# V7 Vision Challenge

December 18, 2026 · 3,400 shared answers from 17 models · 370 private answers from five local models

**Use local models to prefill a review screen for familiar documents.** All five matched 136 of 136 requested fields in 50 real excerpts, including all five fields that needed a null. Each model saw the same crops. These are 136 distinct field checks repeated across five models. No personal cases went to cloud providers.

**Flash Next needs a tolerant JSON parser.** Four local models returned all 50 answers as exact JSON. Flash Next returned 13 directly and enclosed 37 correct answers in Markdown fences. A parser that unwraps a single fenced object and then enforces the same schema recovers every one. The “Fields” column counts correct values inside either form. “Invented” counts values supplied for absent fields. All other scores use strict JSON unless explicitly labeled.

**Qwen4 35B A3B, GPT 6.3 Astra and Claude Fable 5.2** each got all 100 pairs right on the shared challenge. The strongest local result shows that structured visual tasks are a practical target for local inference. It provides little evidence about open-ended research, planning, coding or tool use.

## Private media

| Model | Exact /74 | Files /50 | Briefs /6 | Photos /6 | Screens /6 | Frames /6 | Wrong | Fenced | Invalid | Cut off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 74 | 50 | 6 | 6 | 6 | 6 | 0 | 0 | 0 | 0 |
| Qwen4 35B A3B | 73 | 50 | 6 | 5 | 6 | 6 | 1 | 0 | 0 | 0 |
| Qwen 3.8 27B | 73 | 50 | 6 | 6 | 6 | 5 | 0 | 0 | 0 | 1 |
| NemoChonk Nano | 72 | 50 | 6 | 6 | 6 | 4 | 2 | 0 | 0 | 0 |
| Qwen 3.8 Flash Next | 33 | 13 | 6 | 3 | 6 | 5 | 0 | 40 | 0 | 1 |

## Private Files excerpts

| Model | Bills /10 | Insurance /10 | Paystubs /10 | Leave /10 | Medical /10 | Fields /136 | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | 10 | 10 | 10 | 10 | 10 | 136 | 0 |
| Inkling 2 Mini | 10 | 10 | 10 | 10 | 10 | 136 | 0 |
| Qwen 3.8 27B | 10 | 10 | 10 | 10 | 10 | 136 | 0 |
| NemoChonk Nano | 10 | 10 | 10 | 10 | 10 | 136 | 0 |
| Qwen 3.8 Flash Next | 3 | 0 | 6 | 0 | 4 | 136 | 0 |

## What a change to the local parser recovers

| Model | Private /74 | With fences /74 | Files /50 | With fences /50 | Shared /200 | With fences /200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | 73 | 73 | 50 | 50 | 200 | 200 |
| Inkling 2 Mini | 74 | 74 | 50 | 50 | 196 | 196 |
| Qwen 3.8 27B | 73 | 73 | 50 | 50 | 193 | 193 |
| NemoChonk Nano | 72 | 72 | 50 | 50 | 193 | 194 |
| Qwen 3.8 Flash Next | 33 | 73 | 13 | 50 | 174 | 192 |

## What I would use locally

Start with **Inkling 2 Mini** for a draft extraction workflow on the same document layouts. It matched every requested field across the 50 Files excerpts and passed all 24 private pilot questions. Keep the original excerpt beside every draft. Verify the document type and period first, convert displayed units in code and require review before a payroll, benefits or medical record changes. Ten examples per family give little evidence about rare failures.

**Qwen4 35B A3B** is a strong candidate for a local photo search or dashboard assistant. It got both sides of all 100 challenge pairs right. On the private pilot it missed a photo. For a photo library, let the application provide stable IDs and star metadata and let the model tag the subjects. Avoid reconstructing that metadata from a screenshot when the application already has it.

**Keep real video in the evaluation.** NemoChonk and Qwen 3.8 27B got every synthetic sequence right, but each missed at least one private sequence. One private clip accounted for a wrong answer from NemoChonk and output limits on both Qwen 3.8 variants. Inkling and Qwen4 answered it correctly. Test brief events at different frame rates and retain the original clip for verification.

## Where the benchmark still falls short

Qwen4, GPT 6.3 Astra and Claude Fable 5.2 tied on all 200 challenge cases. These tasks test bounded visual extraction, state tracking and arithmetic with explicit output keys. They reuse layouts and public photographs, and the two cases in a pair are related. This is weak evidence for ranking general vision capability. The task mix also differs from the first Vision 200, so a score increase can reflect which tasks changed.

A manual check after seeing the errors found a wording issue. Eighteen photo questions say “tabletop” to denote the shot of a lit lamp reflected in a mirror. Other tiles also show objects on tables. The key remains frozen. The last column of the challenge table shows a sensitivity check that removes all nine affected pairs for every model. This exclusion was chosen after inspecting outcomes. It estimates how much the wording matters. The primary scores still include all 200 cases.

Across all 17 models, the 18 ambiguous questions accounted for **30 of 31 wrong photo answers** and all 15 photo cutoffs. There were 257 strict passes in 306 attempts on these questions, compared with 541 in 544 attempts on the other photo questions. Seven models scored 182/182 after excluding the nine pairs. In a future pack, name the visible object directly and include multiple unfamiliar scenes for each target.

There were 145 of 200 cases that every model passed under the strict rule. Allowing one JSON fence increased that count to 173. All five locals passed all 50 synthetic frame sequences. Three struggled with at least one private sequence. That gap makes unscripted clips and full documents from unfamiliar issuers higher priorities than adding more examples from these templates.

Read “Both” as pairs with two exact answers, “One” as pairs with one exact answer and “Neither” as pairs with no exact answers. The Vision 200 column is the earlier sample. All category columns describe the new challenge.

## Challenge set

| Model | Vision 200 /200 | Challenge /200 | Docs /50 | Photos /50 | Screens /50 | Frames /50 | Both /100 | Excl. tabletop /182 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | 196 | 200 | 50 | 50 | 50 | 50 | 100 | 182 |
| Claude Fable 5.2 | 200 | 200 | 50 | 50 | 50 | 50 | 100 | 182 |
| GPT 6.3 Astra | 200 | 200 | 50 | 50 | 50 | 50 | 100 | 182 |
| Gemini 4 Carbon | 199 | 198 | 50 | 48 | 50 | 50 | 99 | 182 |
| Gemini 4 Hydrogen | 200 | 198 | 50 | 48 | 50 | 50 | 99 | 182 |
| Gemini Helium | 198 | 198 | 50 | 48 | 50 | 50 | 99 | 182 |
| Claude Opus 5.5 | 200 | 198 | 48 | 50 | 50 | 50 | 98 | 180 |
| Claude Sonnet 5.5 | 194 | 198 | 50 | 50 | 50 | 48 | 98 | 180 |
| Gemini 4 Neon | 200 | 197 | 50 | 48 | 49 | 50 | 98 | 181 |
| Inkling 2 Mini | 196 | 196 | 50 | 47 | 49 | 50 | 97 | 181 |
| Qwen 3.8 27B | 197 | 193 | 50 | 44 | 49 | 50 | 95 | 181 |
| NemoChonk Nano | 199 | 193 | 50 | 44 | 49 | 50 | 93 | 179 |
| DeepSeek V4.1 Flash | 200 | 193 | 50 | 44 | 49 | 50 | 95 | 181 |
| Muse Ember 1.1 | 200 | 193 | 50 | 43 | 50 | 50 | 95 | 182 |
| GLM 5.4 | 196 | 191 | 49 | 49 | 43 | 50 | 92 | 174 |
| Claude Haiku 5.5 | 179 | 176 | 40 | 43 | 44 | 49 | 79 | 164 |
| Qwen 3.8 Flash Next | 163 | 174 | 49 | 42 | 33 | 50 | 85 | 164 |

## Challenge misses and pair consistency

| Model | Exact | Fenced | Wrong | Invalid | Cut off | Both | One | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | 200 | 0 | 0 | 0 | 0 | 100 | 0 | 0 |
| Claude Fable 5.2 | 200 | 0 | 0 | 0 | 0 | 100 | 0 | 0 |
| GPT 6.3 Astra | 200 | 0 | 0 | 0 | 0 | 100 | 0 | 0 |
| Gemini 4 Carbon | 198 | 0 | 2 | 0 | 0 | 99 | 0 | 1 |
| Gemini 4 Hydrogen | 198 | 0 | 2 | 0 | 0 | 99 | 0 | 1 |
| Gemini Helium | 198 | 0 | 2 | 0 | 0 | 99 | 0 | 1 |
| Claude Opus 5.5 | 198 | 0 | 0 | 2 | 0 | 98 | 2 | 0 |
| Claude Sonnet 5.5 | 198 | 0 | 1 | 1 | 0 | 98 | 2 | 0 |
| Gemini 4 Neon | 197 | 1 | 2 | 0 | 0 | 98 | 1 | 1 |
| Inkling 2 Mini | 196 | 0 | 1 | 0 | 3 | 97 | 2 | 1 |
| Qwen 3.8 27B | 193 | 0 | 1 | 1 | 5 | 95 | 3 | 2 |
| NemoChonk Nano | 193 | 1 | 6 | 0 | 0 | 93 | 7 | 0 |
| DeepSeek V4.1 Flash | 193 | 0 | 7 | 0 | 0 | 95 | 3 | 2 |
| Muse Ember 1.1 | 193 | 0 | 5 | 2 | 0 | 95 | 3 | 2 |
| GLM 5.4 | 191 | 2 | 4 | 3 | 0 | 92 | 7 | 1 |
| Claude Haiku 5.5 | 176 | 19 | 5 | 0 | 0 | 79 | 18 | 3 |
| Qwen 3.8 Flash Next | 174 | 18 | 0 | 0 | 8 | 85 | 4 | 11 |

## How the challenge works

Each of 100 pairs asks the same question twice. The input changes and the correct answer must change. Every pair has two distinct answers and exactly one differing image. In the 25 sequence pairs, only one of the six interior frames changes. All first and last frames match within a pair. The requests were issued separately in a fixed shuffled order. The pairs measure whether a model can handle both variants. A pair score does not prove a model used a specific reasoning process.

| Challenge family | Cases | Changes from Vision 200 |
|---|---:|---|
| Document revisions | 50 | Read a synthetic weekly ledger with nine revisions, status changes, shuffled columns, withheld values, credits and unit conversions. Some forms are skewed, compressed and grayscale. |
| Photo search | 50 | Find four subjects in a grid of nine public photographs, return asset numbers in request order and separately sort the starred subset. A pair moves two tiles. The photographs come from the public Vision 200 material. |
| Application screens | 50 | Reconcile CI retries, compute replica memory, compare whole-pack prices and stock, find overlapping free slots or read consecutive power excursions. |
| Frame sequences | 50 | Recover state changes and playback indices for alerts, backups, irrigation, deployment steps or moving objects. Preserve returns to an earlier value. |

Every visual input passed a hash and uniqueness check. The 400 ordered PNG samples were cross-checked against their MP4 clips. The maximum mean absolute RGB difference was under 0.72 on a 0–255 scale. These tasks measure understanding of eight supplied images. The models did not process audio or decode video.

### Private evidence and limits

The separate local runs cover 50 excerpts from Files and a 24-case pilot. The pilot contains six photos, six screenshots, six document questions on two briefs and six clips. Some questions reuse underlying material. Ten examples per Files family cannot establish reliability on new issuers, layouts or complete PDFs. The medical tasks transcribe visible facts. They do not test clinical judgment.

One leave-statement decimal had failed OCR. Before running the benchmark, the source PDF text and leave-balance arithmetic were checked again. A separate pixel check found the decimal point and matched the following digit against a reference glyph. The key did not change. Only local endpoints received the private inputs. The runner retained hashes, grade categories, field outcomes, timing and attempt counts. It did not retain model answer text. That limits later diagnosis of incorrect responses and prevents independent rescoring from text.

### Serving and scoring

The original Vision 200 remains unchanged. The challenge has different questions, category weights and synthetic templates. Score differences describe the two samples and cannot isolate model improvements. The strict requirement was one JSON object with exactly the requested keys, values, types and array order. A correct object in a single Markdown fence counts separately. Across the private set, Flash Next goes from 33/74 to 73/74 if the consumer permits that wrapper. Its remaining failure was a truncated sequence answer. Wrong means a parsed object disagreed with the key. Invalid includes extra commentary or no parseable final answer. Cut off means the output limit was reached. The denominator includes all of these. An unresolved transport failure blocks publication of that run.

All local inference ran on VM131 with 175 W per GPU, temperature zero and a 3,072-token output budget. NemoChonk used the SM80 image server with RGB transport. Qwen 3.8 27B and Flash Next used the retained vLLM build. Flash Next ran across both GPUs. Qwen4 and Inkling used a temporary vLLM environment with the native chat encoder and complete vision checkpoint respectively. Flash Next used xhigh because its template does not accept high. The other runs requested high where available. The local clients used the chat completions API directly for image delivery with thinking enabled. They bypassed the FreeHand text harness.

Cloud runs used the same 12 model routes as Vision 200. The cloud runner accepted only the frozen challenge fingerprint and verified each PNG under the public pack directory. Image adapters rejected paths outside the pack. Provider framing, preprocessing and reasoning budgets may differ. The comparison provides no controlled timing or cost ranking.

See [Vision 200](benchmark-v7-vision200.md) for the original comparison and [V7 media](benchmark-v7-media.md) for input preparation and controls.

## Reproduction

The private workspace is `.local/v7/vision-hard`. The portable `challenge200.zip` contains the public and synthetic pack, 600 media files and source credits. No personal files, private questions or outputs are in the ZIP. Keep the pack’s answer keys out of inference requests.

```sh
python3 -m tools.v7.media check --pack .local/v7/vision-hard/hard/pack.json
python3 -m tools.v7.media check --pack .local/v7/vision-hard/hard/pack.json --control reverse
python3 -m tools.v7.vision_challenge
```

The first two commands check the shared pack offline. The final command requires the local private packs, all 17 model folders and saved receipts. It rejects unrecognized fields, incomplete case sets, changed fingerprints, invalid pairings and unresolved transport errors. It summarizes recorded grades without printing private content. Two cloud requests timed out on the same photo grid. Both returned wrong answers on retry. All other requests finished on the first attempt. A model's matched-pair score counts a pair only when both answers passed the strict JSON rule.

- Shared pack fingerprint `72b9925619da8feadd7bb9bf028dd7122d736c33152b98406f017571a4433e57`
- Archive SHA-256 `db5d0f387357b416bbed5f146315a8c7dcd39c7297f73b4514a82798966051a5`
