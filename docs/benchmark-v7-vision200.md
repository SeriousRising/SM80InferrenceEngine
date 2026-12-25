# V7 Vision 200

December 18, 2026 · 17 models · 3,400 scored answers · no unresolved transport errors

**Use NemoChonk Nano as the first local option for structured visual work.** It scored 199/200 under the exact JSON rule. Qwen 3.8 27B scored 197, and Inkling 2 Mini and Qwen4 each scored 196. For ordered frame review, NemoChonk and Flash Next both scored 40/40. Only these two local models kept the repeated event in the irrigation clip.

**Flash Next depends heavily on your parser.** Its score rises from 163/200 to 191/200 if an application unwraps correct JSON inside a single Markdown code fence. All nine remaining misses were leave statements. Keep the strict score for applications that consume the raw output directly.

The shared comparison contains public and synthetic material only. See the [Vision Challenge](benchmark-v7-vision-challenge.md) for a separate comparison of 100 matched pairs and a local-only evaluation of 74 private cases. These scores are separate from the 400-case V7 text benchmark.

## Strict results

Each task column counts exact passes. The four columns on the right account for all misses. Ties are listed alphabetically.

### Local models

| Model | Exact /200 | Docs /50 | Photos /40 | Screens /70 | Frames /40 | Wrong | Fenced | Invalid | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NemoChonk Nano | 199 | 50 | 39 | 70 | 40 | 1 | 0 | 0 | 0 |
| Qwen 3.8 27B | 197 | 48 | 40 | 70 | 39 | 2 | 0 | 0 | 1 |
| Inkling 2 Mini | 196 | 50 | 39 | 70 | 37 | 2 | 0 | 0 | 2 |
| Qwen4 35B A3B | 196 | 48 | 40 | 70 | 38 | 3 | 0 | 1 | 0 |
| Qwen 3.8 Flash Next (xhigh) | 163 | 33 | 34 | 56 | 40 | 9 | 28 | 0 | 0 |

### Cloud models

| Model | Exact /200 | Docs /50 | Photos /40 | Screens /70 | Frames /40 | Wrong | Fenced | Invalid | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| Claude Opus 5.5 | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| DeepSeek V4.1 Flash | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| GPT 6.3 Astra | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| Gemini 4 Hydrogen | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| Gemini 4 Neon | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| Muse Ember 1.1 | 200 | 50 | 40 | 70 | 40 | 0 | 0 | 0 | 0 |
| Gemini 4 Carbon | 199 | 50 | 39 | 70 | 40 | 1 | 0 | 0 | 0 |
| Gemini Helium | 198 | 50 | 40 | 68 | 40 | 0 | 2 | 0 | 0 |
| GLM 5.4 | 196 | 50 | 40 | 67 | 39 | 1 | 1 | 2 | 0 |
| Claude Sonnet 5.5 | 194 | 50 | 40 | 64 | 40 | 1 | 0 | 5 | 0 |
| Claude Haiku 5.5 | 179 | 44 | 37 | 62 | 36 | 5 | 16 | 0 | 0 |

### Which document tasks could run locally?

These counts accept a correct object in a Markdown code fence. Every field must still match. Each column has ten synthetic examples.

| Local model | Bills | Insurance | Paystubs | Medical readings | Leave statements |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano | 10 | 10 | 10 | 10 | 10 |
| Inkling 2 Mini | 10 | 10 | 10 | 10 | 10 |
| Qwen 3.8 27B | 10 | 10 | 10 | 10 | 8 |
| Qwen4 35B A3B | 10 | 10 | 10 | 10 | 8 |
| Qwen 3.8 Flash Next (xhigh) | 10 | 10 | 10 | 10 | 1 |

With strict JSON, Flash Next passed 33 of 50 documents. Eight more were correct inside fences. All nine wrong answers were leave statements. Only unwrap a single complete fenced JSON object, then validate keys, types and units. Avoid extracting arbitrary numbers from prose.

## Practical limits

**Start with local extraction and tagging.** NemoChonk Nano returned exact JSON for all 50 synthetic documents, 70 screenshots and 40 ordered frame sequences. It missed one photo detail. For an app, use it to prefill reviewable fields, summarize a CI screenshot, flag a dashboard state change or suggest photo tags. Preserve a link to the source and let the user correct the draft.

**Keep calculations in code.** Qwen 3.8 27B and Qwen4 both copied some leave balances in days when the requested unit was tenths of a day. For example, both returned the number of days shown on a statement where the app expected ten times that number. Ask for the displayed number and unit separately. Convert, reconcile totals and validate dates in the application. Require review before committing a real payroll, insurance or medical record.

**Seven cloud models got every case right.** This set can catch broken attachment delivery, incorrect units and unreliable JSON. It cannot resolve small quality differences at the top. Ten examples per form type reuse layouts. A one-case gap is half a percentage point. No result here establishes that one model is generally better at vision or can replace a frontier model on open-ended work.

Three misses illustrate what to examine before deploying a model.

- NemoChonk named the food in a tightly cropped market photo but invented a container. Check whether the model leaves unseen details null.
- Gemini Carbon named the food in another photo but left the container null. The frozen key names a container. The object also resembles another kind, so this item deserves review. The published score keeps the original key.
- Qwen 3.8 27B exhausted its output budget on an irrigation sequence. Qwen4, Inkling, GLM and Haiku omitted a repeated zone on that same sequence. Preserve repeats when reviewing event order.

For the next difficulty tier, vary document layouts, rotate and blur scans, add partial occlusion, vary dashboard scales and require timestamps for brief events. Use matched images where one changed digit or frame changes the answer. Keep real Immich and Files material in a separate local-only evaluation.

## Serving conditions

VM131 ran at the existing 175 W limit per GPU. NemoChonk Nano used the SM80 server with W8A16 weights and lossless RGB transport. The other local runs used vLLM. The retained PP2 build served Qwen 3.8 27B on one GPU and Qwen 3.8 Flash Next across both. An isolated vLLM build at `4dbe93475` served Qwen4 35B A3B with its native chat encoder and Inkling 2 Mini with its complete vision weights. The text-only Inkling export omits the vision tensors. Local requests used temperature zero and a 3,072-token output limit. The local visual runs used the chat completions API directly because FreeHand's headless path did not deliver images.

Cloud runs used Claude Code, Codex, Gemini through Antigravity, the configured GLM plan, DeepSeek through DSH and Muse through OpenRouter. They received only the shared images, question and answer instructions. Gemini Carbon needed a longer timeout on one photograph. The first two attempts timed out. Only the returned answer counted. A short 27B startup sample was set aside before the full run. The two interrupted Inkling tracking requests were resumed from missing receipts. Both reached the output limit.

## What those scores cover

| Work | Cases | Evidence supplied |
|---|---:|---|
| Document extraction | 50 | Ten synthetic examples each for bills, insurance, paystubs, leave and earnings statements, and medical readings. The model selects current values over earlier ones and must leave ten unavailable fields null. |
| Photo tagging | 40 | Public Wikimedia Commons photographs of food, plants, pets, tools, vehicles and places. The questions use a short list of categories and ask for a second visible detail. |
| Screenshot reasoning | 70 | Ten examples each for price comparison, calendar availability, CI attempts, VM inventory, latency, power and maps. Some require filtering rows or doing arithmetic. |
| Sequence understanding | 40 | Twenty clips track an object through a grid. Twenty show state changes in power, irrigation, file sync and deployment dashboards. Each request contains eight frames in order. |

All 200 visual inputs are distinct, but there are just 43 distinct question texts. All documents, screenshots and clips are synthetic. The 40 photographs comprise 29 CC0 and 11 public-domain files. The archive includes per-image credit and source URLs. All 320 frame samples were checked against the encoded clips. The largest mean absolute RGB difference was 1.42 or less on a 0–255 scale. Neither audio nor native video decoding was scored.

Each case asks for a single JSON object. A strict pass requires the expected keys, value types, values and array order. Whitespace and object key order do not matter. A correct object wrapped in a Markdown code fence counts as *fenced*. A parsed object with any incorrect or extra field counts as *wrong*. Extra commentary, malformed JSON and missing final answers count as *invalid*. Output cut off at a generation limit counts as *cut off*. These all stay in the denominator. Transport failures must be resolved before a row qualifies for the table.

The comparison uses one scored answer per case. The harness requested high effort and thinking where available. Flash Next rejected high and accepted only low, medium or xhigh. It used xhigh, its default and highest setting. Providers differ in budgets, system instructions, image preprocessing and concurrency. No timing ranking is implied. The attachment checks were outside the score. The reference and reverse-answer checks validate the pack offline. Blind and reversed model responses were not scored.

## Reproduce the comparison

The companion files live under the ignored project directory `.local/v7/vision200/`. The portable `vision200.zip` contains only the consolidated pack, its 520 assets and the photograph provenance file. Keep the answer key separate from requests. The existing V7 media CLI accepts the extracted pack through `--pack`. Its default action is offline.

```sh
python3 -m tools.v7.media check --pack .local/v7/vision200/vision200.json
python3 -m tools.v7.media check --pack .local/v7/vision200/vision200.json --control reverse
python3 -m tools.v7.vision200
```

The last command needs the original five batch manifests, assets and local receipts in the workspace. It verifies the frozen pack and batch fingerprints, rejects missing or duplicate cases, and recomputes the grades and field outcomes. Pass one or more run directory names, such as `nemo`, to audit a subset. The private execution adapters and outputs stay in the ignored directory. The consolidated pack reproduces the original prompts and media bytes for every case.

- Pack SHA-256 fingerprint `a9f9167f8868ae73dcbd506306167fe18ba390497078782448294295d1e8473f`
- Portable archive SHA-256 `31e41f1ef40bb6aaee3a92b96ae5e87e3fbb328b8118eac537cb704674847a6f`
