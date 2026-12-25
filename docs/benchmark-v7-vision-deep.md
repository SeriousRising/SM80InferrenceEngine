# V7 Vision Deep — Full Multi-Page Documents & Real Camera Videos

December 18, 2026 · 1,900 public answers from 19 models (13 cloud excluding GPT 6.3 Astra + 6 local VM131 models) · 360 local-only private answers from 6 local models

**This tier finally separates frontier cloud models, mid-tier cloud models, and local SM80 models.** Switching from cropped single-page forms and synthetic clips to **full uncropped multi-page PDFs (1–5 pages at 150–155 DPI)** and **real unscripted camera videos** dropped local scores from 193–200/200 down into a wide `67–97/100` spread while separating cloud models from `74/100` (GLM 5.4) to `99/100` (Claude Fable 5.2 and Gemini 4 Neon). **Meta Muse Glimmer 1.5 30B NVFP4** (dense 30B + 50L ViT-G/14 on 1× CMP 170HX) took **#1 among all local models** at **`97/100` public (`48/50` docs, `49/50` real videos, `0` truncations, `0` fences)** and **`52/52` (100%) verified private**, outperforming Claude Opus 5.5 (`94` strict / `96` fenced), DeepSeek V4.1 Flash (`87`), Claude Haiku 5.5 (`78`/`86`), and GLM 5.4 (`74`/`75`).

- **GPT 6.3 Astra** was intentionally excluded at user request to preserve usage quota.
- **Zero private files left VM131.** All 45 full personal PDFs and 15 local-only videos (Immich + local cutscenes) ran exclusively on VM131 with both CMP 170HX GPUs capped at `175 W`, and no raw model replies or PII were logged or stored.
- **Provider rate-limit disclosure:** `v7-haiku-5-5-high` completed 99 of 100 public cases and hit Claude's session quota limit (`quota`) on 1 case (`doc-cen-05`) across three retries; it is reported transparently with 1 unresolved provider error.

## Key takeaways for local vs. cloud workflows

1. **New #1 all-around local vision default: Muse Glimmer 1.5 30B NVFP4 (`97/100` public, `52/52` verified private, `0` truncations, `0` fences).** On 1× CMP 170HX (`35.65 GiB` VRAM, 175 W, via Microsoft FreeHand 0.1.5 ACP), its 50L ViT-G/14 Perception Encoder scored `48/50` on dense multi-page public documents (`5/5` on IRS EIC, `5/5` on Fed Z.1, `5/5` on IRS W-4, `5/5` on TI Datasheets, `4/5` on Census P60, `4/5` on Fed H.8), `49/50` on public real camera videos, and a perfect `52/52` (`37/37` clean full PDFs + `15/15` local videos) on the verified private subset (`17.5–21.1 s` median) — beating every other local model and cloud Claude Opus 5.5 (`94/96`), DeepSeek V4.1 Flash (`87`), Haiku 5.5 (`78/86`), and GLM 5.4 (`74/75`).
2. **Runner-up all-around local vision model: NemoChonk Nano (`93/100` public, `51/52` verified private).** Zero truncations and zero Markdown code fences across all 160 cases, `46/50` on dense multi-page public documents (including `4/5` on the 4-page IRS EIC grid and `3/5` on 3-page landscape Census tables).
3. **Fastest local real-video & personal-PDF speedster: Qwen4 35B A3B (`49/50` public real videos, `52/52` verified private, `9.8–14.4 s` median).** On real camera clips (public + private Immich/cutscenes), Qwen4 35B scored **`64/65` (98.5%)** — matching top frontier models and Muse Glimmer 1.5 (`64/65`) at 1.5–2× faster latency. Its clear weakness is ultra-dense small-font multi-column public tables (`0/5` on IRS EIC, `2/5` on Fed Z.1, `40/50` public docs overall).
4. **Why Inkling 2 Mini collapsed on Vision Deep (`67/100` public, `45/52` verified private):** Inkling did **not** misread the images — it had only **1 wrong answer out of 68 completed public cases (98.5% precision!)** — but it exhausted the 4,096-token thinking/output budget on **32 of 100 public cases** (22 docs, 10 videos) and **6 of 60 private cases** (5 three-page utility bills, 1 cutscene). In any app using Inkling on multi-page PDFs or real videos, raise `max_tokens` to 8,192–12,288 or lower reasoning effort.
5. **Qwen 3.8 Flash Next PP2 (`79/100` strict → `86/100` with fenced JSON; `47/52` → `51/52` verified private):** Only **3 wrong answers** on the entire 100-case public pack, with 11 budget truncations and 7 Markdown-fenced JSON replies. It ran at ~250 tok/s across both GPUs (`13.8 s` median private).
6. **Where frontier cloud still clearly wins:** Ultra-dense, unfamiliar multi-page numerical tables (`census-p60`, `fed-h8`). Eight frontier cloud models (Fable 5.2, Opus 5.6, Sonnet 5.6, Gemini 4 Neon/Carbon/Hydrogen/Helium, Sonnet 5.5) scored **`50/50` (100%)** on all 50 full multi-page public documents with zero truncations. For ad-hoc unfamiliar tax tables, financial filings, or regulatory PDFs where a single misread column is costly, use frontier cloud (or extract text with `pdftotext`/OCR and verify arithmetically in code).

## Public 100 results (50 full multi-page PDFs + 50 real camera videos)

Sorted by `Allow fences /100`, then `Strict /100`. `Excl. vid-jug-02 /99` removes the single post-run audited ambiguous juggling frame question (frozen scores remain untouched).

| Model | Host | Strict /100 | Allow fences /100 | Docs /50 (F+) | Videos /50 (F+) | Excl. vid-jug-02 /99 | Wrong | Cut off | Invalid | Err | Median (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | Cloud | 99 | 99 | 50 (50) | 49 (49) | 99 | 1 | 0 | 0 | 0 | 4.3 |
| Claude Opus 5.6 | Cloud | 99 | 99 | 50 (50) | 49 (49) | 98 | 1 | 0 | 0 | 0 | 4.4 |
| Claude Sonnet 5.6 | Cloud | 99 | 99 | 50 (50) | 49 (49) | 99 | 1 | 0 | 0 | 0 | 4.7 |
| Gemini 4 Neon | Cloud | 99 | 99 | 50 (50) | 49 (49) | 99 | 1 | 0 | 0 | 0 | 12.6 |
| Gemini 4 Carbon | Cloud | 98 | 98 | 50 (50) | 48 (48) | 98 | 2 | 0 | 0 | 0 | 37.0 |
| Gemini 4 Hydrogen | Cloud | 98 | 98 | 50 (50) | 48 (48) | 98 | 2 | 0 | 0 | 0 | 7.6 |
| Gemini Helium | Cloud | 98 | 98 | 50 (50) | 48 (48) | 98 | 2 | 0 | 0 | 0 | 7.1 |
| Claude Sonnet 5.5 | Cloud | 98 | 98 | 50 (50) | 48 (48) | 98 | 2 | 0 | 0 | 0 | 4.8 |
| Muse Ember 1.1 | Cloud | 98 | 98 | 48 (48) | 50 (50) | 97 | 1 | 0 | 1 | 0 | 3.8 |
| **Muse Glimmer 1.5 30B NVFP4** | **VM131** | **97** | **97** | **48 (48)** | **49 (49)** | **96** | **3** | **0** | **0** | **0** | **21.1** |
| Claude Opus 5.5 | Cloud | 94 | 96 | 49 (49) | 45 (47) | 96 | 4 | 0 | 0 | 0 | 4.3 |
| **NemoChonk Nano** | **VM131** | **93** | **93** | **46 (46)** | **47 (47)** | **92** | **7** | **0** | **0** | **0** | **27.4** |
| **Qwen4 35B A3B** | **VM131** | **89** | **89** | **40 (40)** | **49 (49)** | **88** | **9** | **1** | **1** | **0** | **14.4** |
| DeepSeek V4.1 Flash | Cloud | 87 | 87 | 42 (42) | 45 (45) | 87 | 13 | 0 | 0 | 0 | 5.3 |
| **Qwen 3.8 Flash Next** | **VM131** | **79** | **86** | **41 (41)** | **38 (45)** | **86** | **3** | **11** | **0** | **0** | **24.3** |
| Claude Haiku 5.5 | Cloud | 78 | 86 | 42 (46) | 36 (40) | 85 | 13 | 0 | 0 | 1* | 4.2 |
| **Qwen 3.8 27B** | **VM131** | **70** | **80** | **33 (40)** | **37 (40)** | **79** | **4** | **15** | **1** | **0** | **58.6** |
| GLM 5.4 | Cloud | 74 | 75 | 31 (32) | 43 (43) | 75 | 15 | 6 | 4 | 0 | 8.3 |
| **Inkling 2 Mini** | **VM131** | **67** | **67** | **28 (28)** | **39 (39)** | **67** | **1** | **32** | **0** | **0** | **40.1** |

*\*Haiku 5.5 had 1 unresolved `quota` rate-limit error on `doc-cen-05` after the 399-request Claude burst.*

Claude Opus 5.6 and Claude Sonnet 5.6 (high) were added on 2026-12-21, one run each, zero errors. Both passed all 50 documents and 49 of 50 videos. Opus 5.5 scored 94 strict (96 with fences) and Sonnet 5.5 scored 98. The top scores are within one or two cases of each other, so they do not rank these models.

Agent-Venus 35B, a Qwen4 35B finetune, was tested on 2026-12-24: 74 strict (76 with fences) public and 49/52 verified private. It is not in these tables because the auditor still expects six local models. See [its results](agent-venus-35b.md).

### Public document family breakdown (local VM131 models, pass + fenced)

| Document family | Pages/case | Cases | Glimmer 1.5 | NemoChonk | Qwen4 35B | Flash Next | Qwen 27B | Inkling 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IRS EIC Tables (Pub 1040) | 4 | 5 | **5/5** | 4/5 | 0/5 | 1/5 | 1/5 | 0/5 |
| US Census P60-282 (landscape) | 3 | 5 | **4/5** | 3/5 | 3/5 | 2/5 | 1/5 | 0/5 |
| Federal Reserve Z.1 | 3 | 5 | **5/5** | 4/5 | 2/5 | 5/5 | 5/5 | 1/5 |
| IRS Form W-4 (2026) | 5 | 5 | **5/5** | 5/5 | 5/5 | 4/5 | 5/5 | 0/5 |
| TI Datasheets (INA219/LM358/TPS54302) | 3 | 5 | **5/5** | 5/5 | 5/5 | 4/5 | 4/5 | 3/5 |
| Federal Reserve G.19 | 3 | 5 | **5/5** | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 |
| Federal Reserve H.8 | 4 | 5 | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 |
| IRS Pub 15-T (2027) | 4 | 5 | **5/5** | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| FDA Label / NIST FIPS 197 / arXiv Papers | 3 | 10 | **10/10** | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |

## Private 60 local-only results (45 full uncropped Files PDFs + 15 real local videos)

All 360 private evaluations ran strictly on VM131 with zero errors and zero cloud transmission.

| Model | Frozen /60 (F+) | Verified /52 (F+) | Clean Full PDFs /37 | Local Videos /15 (F+) | Wrong (frozen) | Cut off | Invalid | Median (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Muse Glimmer 1.5 30B NVFP4** | **52 (52)** | **52 (52)** | **37/37** | **15/15 (15)** | 8 | **0** | **0** | 17.5 |
| **Qwen4 35B A3B** | 52 (52) | **52 (52)** | **37/37** | **15/15 (15)** | 6 | 2 | 0 | **9.8** |
| **NemoChonk Nano** | 51 (51) | **51 (52)** | **37/37** | **14/15 (14)** | 9 | 0 | 0 | 24.4 |
| **Qwen 3.8 Flash Next** | 47 (51) | **47 (51)** | **37/37** | 10/15 (**14**) | 8 | 1 | 0 | 13.8 |
| **Qwen 3.8 27B** | 50 (50) | **50 (50)** | **37/37** | 13/15 (13) | 7 | 2 | 1 | 37.3 |
| **Inkling 2 Mini** | 45 (45) | **45 (45)** | 32/37 (5T) | 13/15 (13) | 9 | 6 | 0 | 21.9 |

### Private breakdown by source group (pass + fenced)

| Source group | Full pages / clips | Cases | Glimmer 1.5 | Qwen4 35B | NemoChonk | Flash Next | Qwen 27B | Inkling 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utility bills | 3 full pages | 10 | **10/10** | 10/10 | 10/10 | 10/10 | 10/10 | 5/10 (5T) |
| Telecom bills | 3–4 full pages | 8 | **8/8** | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| Home Insurance (cleanly keyed) | 2 full pages | 7 | **7/7** | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| Leave statements (uncropped full page) | 1 full dense page | 7 | **7/7** | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| Medical records (vitals transcription) | 2–5 full pages | 5 | **5/5** | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Immich real clips (weather, lightning, concert) | 8 frames each | 10 | **10/10** | 10/10 | 10/10 | 10/10 | 9/10 | 9/10 |
| Local verified cutscenes | 8 frames each | 5 | **5/5** | 5/5 | 4/5 | 4/5 (1T) | 4/5 (1T) | 4/5 (1T) |
| *Audit-flagged parser bugs (see below)* | 2 full pages | 8 | *0/8* | *0/8* | *0/8* | *0/8* | *0/8* | *0/8* |

## Post-run audit disclosures (frozen packs preserved untouched)

Inspecting unanimous or near-unanimous misses caught two benchmark construction issues that we document transparently without mutating frozen scores:

1. **Public pack — `vid-jug-02` (1 case):** 9 of 11 cloud models missed the one frame it asks for. Visual inspection confirmed that two frames fit the wording of the question. Removing `vid-jug-02` brings Fable 5.2 and Gemini 4 Neon to `99/99` (`100%`) while preserving all rank orderings.
2. **Private pack — 8 miskeyed document cases (`paystub-full` × 7, `pdoc-insurance-full-19` × 1):**
   - On all 7 two-page paystubs, the local builder mapped `employer_contributions_cents` to column 5 of Page 1's summary row (`Adjustments (Added)`), whereas Employer Contributions are printed in a separate table on Page 2. All 5 local models correctly extracted `earnings_cents`, `employee_deductions_cents`, and `net_pay_cents` on every non-truncated paystub (with one `35b` miss on `employee_deductions_cents`) and read the real Page 2 Employer Contributions value.
   - On `pdoc-insurance-full-19` (a new-policy bill with no `PRIOR BALANCE` row), `PAYMENTS RECEIVED` shifted up 11 pt from `y=299` to `y=288`. Our coordinate parser expected `payments_cents = null` and put `NEW POLICY PREMIUM` into `prior_balance_cents`; all 5 local models correctly returned `prior_balance_cents = null` and the printed payment amount.
   - Because all 5 local models passed **37/37** cleanly keyed multi-page personal PDFs (except Inkling's 5 utility bills, cut off at the token budget), local models are genuinely reliable for full-page extraction on your recurring personal statement layouts — provided you validate column math in application code and watch token budgets.

## Protocol, hardware & artifacts

- **Transport & serving:** Direct OpenAI-compatible chat APIs (bypassing FreeHand), `temperature=0`, `max_tokens=4096`, thinking enabled (`reasoning_effort="high"`, except Qwen 3.8 Flash Next using `"xhigh"` because its template rejects `"high"`). Every local model passed a 2-image public attachment probe before scoring.
- **VM131 state:** Both CMP 170HX GPUs stayed capped at `175 W` throughout (`51–76 °C`, thermal guard active at `83 °C`), then released cleanly to `0 MiB` VRAM allocated, `0` compute apps, `175.00 W` limits intact, and `/dev/shm` at `0%`.
- **Verification:** Offline receipt auditor [`tools/v7/vision_deep.py`](../tools/v7/vision_deep.py) verified all 2,260 receipts (2,259 graded + 1 Haiku quota error), exact pack SHA-256 fingerprints (`public`: `093a8a98...`, `private`: `f17c34c6...`), Astra exclusion, and zero private leakage under cloud models.
- **Artifacts:**
  - Machine-readable audited scores: `.local/v7/vision-deep/scores.json`
  - Portable 100-case public pack (zero private assets): `.local/v7/vision-deep/vision-deep-public100.zip` (`66.6 MB`, 313 files, verified via clean temp extraction)
  - Interactive comparison chart: `.local/v7/vision-deep/comparison.html`
