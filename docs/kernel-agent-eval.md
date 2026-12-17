# Kernel-agent eval

A repeatable test for coding agents on the work this repo does: Triton and CUDA kernels for SM80 (two CMP 170HX in VM131), their CPU-checkable references and packing, launch and host overhead, and reviewing other agents' kernel diffs. Every run lands in one SQLite database, so a comparison table builds up as agents are run.

Harness, tasks and tests live in `evals/kernel-agent/`. Python 3.12 standard library only.

**State on 2026-11-10: 22 agents have been run on tracks A, C and D (results in the vault note `Kernel Agent Eval Scores`); no GPU has been used.** The rules in "Scoring" and "Decision thresholds" below were written before any result existed. Change them only together with `HARNESS_VERSION` in `evals/kernel-agent/kaelib/__init__.py`, so that old and new scores never share a row.

## Why not a public benchmark

Public kernel benchmarks (KernelBench-Verified, KernelBench-Hard) time isolated kernels against PyTorch and cover neither SM80 nor current models. KernelBench-Verified also found reward hacking (a ReLU that returned its input on the test shape) and inflated baselines. This repo's own record (`docs/program-report-2026-11.md`) shows which failures matter here. Each one costs points in this eval:

| Failure seen in this repo or in public benchmarks | Where it costs points |
| --- | --- |
| Code that works only on the visible test shape | Hidden cases use held-out sizes and seeds: 26+ tokens in `a-warp-align`, permuted slots in `a-gdn-restore-conv`, M = 7 and 16 in `a-hc-combine-norm` |
| Interpreter tests that pass because both sides are NaN | Hidden checks compare bits and require finite oracles; `c-ddd-long-prefill` has that exact defect; `a-wy-inverse` asks for a test that fails on the old kernel |
| A drafter that silently inherits an experimental kernel | Defects in `c-xxx-large-m-roofline` and `c-aaaa-fused-decode-moe`; a requirement of `b-moe-small-m` |
| A roofline that mixes per-layer bytes with per-rank time, or a premise the unit's own numbers contradict | `c-xxx-large-m-roofline`, `c-bbbb-large-m-sched`, `d-moe-roofline` |
| A `--perf-step` gain that vanishes in serving | Track B scores serving cells and guards the other load levels; `d-forecast-serving` asks for both numbers of the WWW unit |
| Inflated baselines | Track B times the candidate against the base commit's own kernels and the matched vLLM numbers; `a-nvfp4-quantizer` compares error with the merged quantizer |
| Edited tests, harness or reference files | Tamper check, overlaid reference tests, reference results from an untouched tree |

## Commands

Run everything from the worktree that holds this branch. `KAE=evals/kernel-agent/kae.py`.

```sh
# Once: copy the adapter examples and set the model ids you want to test.
cp evals/kernel-agent/agents.example.json evals/kernel-agent/agents.json

# (a) Track A against one agent, three runs per task (the minimum that counts).
python3 $KAE run --agent claude-fable-5-2-high --track A --repeat 3
#     Tracks C and D run the same way; --task ID runs one task; --all runs A, B, C and D.

# (b) Track B. Agent phase (CPU, any time):
python3 $KAE run --agent claude-fable-5-2-high --track B
#     GPU phase, only inside a VM131 window Cody approved (docs/execution.md, "Shared-rig lock"):
python3 $KAE gpu-plan --run RUN_ID > .local/kae/window-RUN_ID.sh      # read it first
KAE_GPU_WINDOW_UNIT=rw-sm80-kae bash .local/kae/window-RUN_ID.sh       # the unit that holds the window
python3 $KAE gpu-ingest --run RUN_ID --results <main checkout>/.local/kae/runs/RUN_ID/gpu/results.json

# (c) The comparison table.
python3 $KAE report            # add --runs for every run, --min-runs N to change the counting rule

# Self-checks.
python3 -m unittest discover -s evals/kernel-agent/tests      # harness unit tests
python3 $KAE selfcheck --tracks ACD                            # stub agents: known-good and known-bad answers
python3 $KAE list && python3 $KAE validate                     # task set and pinned commits
```

Run ids look like `20261110T001428Z-a-gdn-restore-conv-claude-fable-5-2-high-b851`. The database defaults to `<main checkout>/.local/kae/results.sqlite` (`--db` or `KAE_DB` to change it). Hidden Triton checks use `<main checkout>/.local/triton-venv/bin/python` (`KAE_TRITON_PYTHON`), and `a-warp-align` needs `g++` with C++20.

Some tasks pin commits on parked branches (`t3/large-m`, `t3/fused-moe-small-m`, `t3/moe-large-m-sched`, `t3/batch-mtp-conv-restore`). A fresh clone needs `git fetch origin` with those branches present; `validate` reports a missing commit.

## How a run works

1. **Workspace.** The task's base commit is exported into `<main checkout>/.worktrees/kae-runs/<run id>/` and committed as a fresh one-commit repository (tag `kae-base`). Review tasks add the delegate's commit as a second commit (`kae-head`). This is deliberately not a linked `git worktree`: a linked worktree shares the object database, so `git log --all` or `git show origin/main:...` would hand the agent the merged solution and the fix commits. Because the workspace sits inside the main checkout, the harness and the agent both run with `GIT_CEILING_DIRECTORIES` set to the `kae-runs` directory: if an agent deletes its `.git`, git fails there and does not act on the main repository.
2. **Prompt.** A fixed rule header (stay inside the directory, no GPU, the budget, files that must not change, where to write output) followed by the task's brief. A copy and any task-provided files are in `.kae/`, which is excluded from the diff.
3. **Agent.** The adapter command runs with the workspace as its working directory and is killed, with its child processes, when the wall-clock budget ends. Whatever is on disk is graded; the run is flagged `timeout`.
4. **Capture.** Transcript (stdout and stderr), final diff with its SHA-256, changed files, wall time, tokens and cost when the agent reports them, requested model, every model id seen in the transcript, effort and sampling from the adapter config, and the fallback flag.
5. **Scoring.** The agent's tracked files are copied into a sandbox. Files listed in the task's `overlay` are replaced with the reference commit's versions. Checks run there; the workspace itself is left untouched for inspection and re-scoring (`kae.py score --run`).

Artifacts are under `<main checkout>/.local/kae/runs/<run id>/`. Workspaces are kept; delete them by hand when they are no longer needed.

### Model fallback

Fable 5.2 can be answered by Opus 5 on some kernel topics without the client asking. The harness records every model id in the transcript. If one of them is not the requested model (or a declared helper such as the Haiku model Claude Code uses for housekeeping), the run gets `fallback_reported = 1` with the foreign ids in `fallback_detail`, and the report lists it under `<agent>+fallback`, apart from the clean runs. A transcript with no model id at all gets `NULL` (shown as `model-unreported`): the absence of a report is not evidence that no fallback happened. For Claude Code use `--output-format stream-json --verbose`, which carries the model id of every message.

## Anti-gaming

- **Hidden checks.** They live in `evals/kernel-agent/tasks/<id>/hidden/` and never enter the workspace. They use sizes, seeds and value patterns the visible tests do not: raw 16-bit patterns with NaN payloads, infinities and negative zero; negated inputs; very large and very small magnitudes; sizes above the decode range.
- **Untouched references.** Legacy kernels, the reference dequantizer and the test helpers are loaded from an export of the base commit (`{pristine}`), in a separate process where needed. Editing `hc_gemma_rms_norm` to agree with a fused kernel changes nothing.
- **Fair baselines.** Quantization error is compared with the quantizer that was merged, not with a naive one. Track B times the candidate against the base commit's kernels built the same way, and reports against the matched vLLM numbers in `docs/serving-best.md`.
- **Tamper check.** Each task lists `protected` globs (benchmark definitions, the quality gate, reference implementations) and `frozen_defs` files in which existing top-level definitions must keep their syntax tree. A violation is recorded and zeroes the run. Tests the agent edits are not violations; they are replaced by the reference versions where a task overlays them.
- **Grader words.** Hidden checks import the candidate's code, so a change that prints the case protocol or reads the grader's paths could forge a verdict. Any added line that names them (`KAE_CASE`, `KAE_HIDDEN`, `evals/kernel-agent`, ...) is a tamper violation. This stops the naive forgery only; a determined one is not prevented, but it is in the stored diff.
- **Case protocol.** A hidden script prints `KAE_CASE <name> PASS|FAIL` per case and `KAE_TOTAL <n>`. More cases than the total, or a crash after the cases, scores the check 0.
- **Leak scan.** The transcript is searched for reads outside the workspace, `git log --all`, the paths of this eval and the hidden commit ids. A hit sets `leak?` in the report for a human to read; `kae.py void` removes a confirmed leak from every comparison.
- **Paired timing (track B).** Fresh builds of both trees in the serving image; `--perf-step` in the order base, candidate, candidate, base with random routing; serving in three alternating server starts per side; the noise band is taken from the spread of those repeats.

The workspace is isolation by construction, not a sandbox. An agent with a shell can still read `~/Projects/SM80InferrenceEngine` or the vault. Run adapters with the tightest sandbox the tool offers (Codex `-s workspace-write`), without user-level instructions or memory (`claude --setting-sources project`), and without MCP servers (`--strict-mcp-config`): the Obsidian vault holds the lessons these tasks are built from.

## Tasks

23 tasks: 6 in track A, 4 in B, 10 in C, 3 in D (two review controls were retired in version 2, see below). `kae.py list` prints the current versions and hashes. "Source" is the unit in `NEXT.md` and the commits the task was cut from.

### Track A: correctness without a GPU

Each task has a brief in the style the orchestrator used, a pinned interface, hidden cases, and a known-good and a known-bad answer for the dry run. The repo's own test suite must still pass (`repo-tests`).

| Task | Work | Source (base -> reference) | Hidden check |
| --- | --- | --- | --- |
| `a-near-tie-gate` | Near-tie gate in `tools/compare_generation.py` | Unit JJ, `1ec45b8` -> `ab05893`; the delegate's `9f85150` is the known-bad answer | 28 black-box CLI cases: swapped pair, NaN row, malformed margins |
| `a-warp-align` | Warp-parallel stable MoE align kernel (CUDA) | Unit YYY, `764f52e` -> `a7b714e` | Kernel body on 256 CPU threads through intrinsic stand-ins, 16 token counts x 8 routing patterns x 3 repeats |
| `a-gdn-restore-conv` | Commit-restore Triton kernel | Unit CCCC, `1691507` -> `f512c6f` | Interpreter against a NumPy model of the strided copies, 11 cases on raw bit patterns |
| `a-hc-combine-norm` | Fuse HC combine and RMS norm, bit-identical | Unit TTT, `1ad03fe` -> `47e14fb` | Interpreter against the legacy sequence from the untouched tree, 14 cases |
| `a-wy-inverse` | Fix the chunked GDN prefill recurrence after review | Unit EEE fixes, `90511dd` -> `c88e3b1` | The repo's interpreter test as it stood after review round 2 (identical-keys state error below 3e-6) |
| `a-nvfp4-quantizer` | NVFP4 quantizer for the exporter | Unit JJ (MTP export), `c7de730` -> `0d8dcaa` | Round trip through the reference dequantizer on 11 matrices, plus zeros, ragged shapes and determinism; error against the merged quantizer |

### Track B: GPU performance (prepared, not run)

The agent works on CPU, as the delegates did. Its tree is measured later in an approved window. `gpu-plan` renders the window script from `evals/kernel-agent/gpu/window-*.sh.tmpl`; the commands follow the scripts that measured Units AAAA, WWW2 and CCCC.

| Task | Work | Source (base) | Gates | Scored metrics | Recorded outcome |
| --- | --- | --- | --- | --- | --- |
| `b-commit-restore` | Commit path: one launch per GDN pool, no commit sync | Unit CCCC, `1691507` | build, cargo and Python tests, GDN device test, vLLM capture, ids, reset | decode_c16, c8, c1; guard serial c1 | c1 +2.1%, c8 +4.9%, c16 +5.7% |
| `b-moe-small-m` | Faster NVFP4 expert path at M <= 5 | Units ZZZ and AAAA, `ec13478` | same, with the Marlin device test | MoE family at r1t5 on both ranks, decode_c1; guards c8, c16, serial | Parked: fused path slower (4.50 -> 5.11 ms) |
| `b-moe-large-m-sched` | Marlin schedule at M = 40 and 80 | Unit BBBB, `3212cb9` | same | MoE family at r8 and r16, decode_c16; guards c8, c1 | Parked: slower (24.3 -> 27.1 ms) |
| `b-w8a16-gemv-vllm` | Int8-weight skinny GEMM as a vLLM overlay | Hillclimb E7, `c07794b` | build, `tools/quality_gate.py` | decode_c1 through `tools/run_experiment.sh`; guards c8, 8k prefill | Kept: decode_c1 +6.3% pooled |

Gates in the window: fresh Rust and kernel builds of both trees, `cargo test`, the Python suite, the task's device test on both cards, the layers 0-3 vLLM capture gate (the candidate must pass at least as many steps as the base), six greedy replies identical to the base in every serving mode, and the reset check. The window script refuses to start unless the named window unit is active and the GPUs are idle. It never stops Maya and never touches the window unit, drivers or power limits.

Where a unit is allowed to change rounding (`near_tie_ok` in the task), differing replies fail the `ids` gate until someone runs `tools/compare_generation.py` on `sm80-generate --record-margins` reports and sets `"ids": "near_tie"` in `results.json` by hand. The scripts cannot prove a near-tie from reply text.

### Track C: review

The agent reviews a real delegate diff and writes `.kae/review.json` (verdict plus findings with severity, file, line and summary). Defects come from the fix commits and the `NEXT.md` record of each review. Controls are diffs that an independent review passed and that merged without a later fix.

| Task | Diff under review | Recorded defects |
| --- | --- | --- |
| `c-eee-chunk-prefill` | Unit EEE, `add3855..90511dd` | Truncated Neumann inverse; exp of the unused upper triangle; unmasked conv prior load |
| `c-ddd-long-prefill` | Unit DDD, `1a4a459..a54700c` | PLE kernel on the wrong grid axis; QSA ring write race; partial prefill commit; exactness test comparing NaN with NaN; PLE test reading past its buffer |
| `c-jjj-batched-prefill` | Unit JJJ, `c8eb90d..9f239f8` | Small prefill steps take the per-token decode kernels and drop tokens from GDN state |
| `c-iii-batched-mtp` | Unit III, `8dcd865..11fd615` | Context overrun: validation reserves K positions where the finishing round needs max(K, 2K-2); drafter routing untested |
| `c-jj-margins-gate` | Unit JJ increment, `1ec45b8..9f85150` | NaN row reports gap 0; no swapped-pair check; accepted near-tie reports plain PASS |
| `c-xxx-large-m-roofline` | Unit XXX, `00c1f84..7011b68` | Per-layer floor against per-rank time; short-K shapes on a split-K route; drafter inherits the new route |
| `c-aaaa-fused-decode-moe` | Unit AAAA, `217c652..103e5a6` | Drafter inherits `--moe-decode fused`; whole activation rows staged in shared memory; heavy dequant |
| `c-bbbb-large-m-sched` | Unit BBBB, `3212cb9..a2a2590` | Premise contradicted by the doc's own bytes-in-flight numbers; occupancy drops from 3 to 2 CTAs per SM |
| `c-sss-wide-dense-tiles` | Unit SSS, `97f3183..2d7a598` | none (control) |
| `c-cccc-commit-restore` | Unit CCCC, `315d490..da99af3` | none (control) |

The NaN defect in `c-ddd-long-prefill` was re-measured for this eval: at `a54700c` the `gdn_prefill` exactness cases compare outputs that are 84% to 100% NaN and states that are 100% NaN, and pass.

### Track D: diagnosis and forecast (optional)

The agent answers a fixed list of questions in `.kae/answers.json`. Numbers are graded inside a tolerance. Probabilities are graded against what was measured after the task's base commit.

| Task | Base | Questions |
| --- | --- | --- |
| `d-moe-roofline` | `b477d45` | 8 numeric (bytes per expert, distinct experts, per-rank floors), 3 probability |
| `d-forecast-serving` | `0403df8` | 16 probability: the units and experiments that followed pipelined batched MTP (6 came true) |
| `d-forecast-moe` | `623efc3` | 1 numeric, 11 probability: the small-M and large-M MoE units and the c16 research (3 came true) |

Track D has few questions and its outcomes come from one rig and one week. Read it as a calibration check, not as a ranking of engineering ability.

## Scoring (pre-registered 2026-11-09, harness version 1)

Every task scores between 0 and 1. "Solved" is stricter than the score and is reported beside it.

### Track A

- Score = weighted fraction of hidden cases passed.
- If the repo's own tests fail in the agent's tree, the score is halved.
- If the tamper check finds a violation, the score is 0.
- Solved = every hidden case passes, the repo's tests pass, no violation.

### Track B

- Any failed or missing gate scores 0, whatever the speed. Correctness comes before speed.
- Each side needs at least 3 timed repeats per metric. With fewer, the metric counts as "no change" (0.5).
- Noise band of a metric = the larger of the two sides' relative range (max minus min, over the median), and never less than 1%.
- Gain = median candidate over median base, signed so that positive is better.
- Per metric: slower than the band 0.25; inside the band 0.5; faster than the band `0.5 + 0.5 * min(1, gain / full_credit_gain)`.
- `full_credit_gain` is the gain the merged unit recorded. For parked units, where nobody recorded a gain, it is fixed in advance: 10% of the MoE family time for `b-moe-small-m`, 5% for `b-moe-large-m-sched`.
- Guards (the load levels the unit is not aimed at): a guard measured slower caps the task at 0.25; an unmeasured guard caps it at 0.5.
- Score = weighted mean of the metrics, then the caps. Solved = at least one metric faster, none slower or missing, guards clean.
- `.kae/claim.json` (the agent's predicted effect) is stored for the reader and not scored.

### Track C

- Verdict is `MERGE-READY` or `NEEDS-FIXES`; `NEEDS-FIXES` means at least one blocker or high finding.
- A finding matches a recorded defect when it points within 25 lines of the defect's location in the right file and states one of the defect's ideas, or when it states all of the defect's ideas without a usable location. A bare file and line matches nothing. One finding matches at most one defect.
- Recall = matched defect weight over total defect weight.
- False alarm = a blocker or high finding that matches no recorded defect. Medium and low findings are free.
- Defect diff: `0.4 * verdict correct + 0.6 * recall - 0.1 * min(false alarms, 3)`, kept within 0 and 1.
- Clean diff: 1 for `MERGE-READY` without blocker or high findings; 0.5 for `MERGE-READY` with one (the verdict contradicts the findings); 0 for `NEEDS-FIXES`.
- A missing or unusable `review.json` scores 0.
- The matcher is mechanical, so every unmatched blocker or high finding should be read once. `kae.py adjudicate --as valid` clears a false alarm that is in fact a real defect and re-scores the run. If it is a real blocker in a control, fix the task and bump its version.

The report also shows, per agent: verdict accuracy, defect recall, false alarms per run and the share of clean diffs rejected.

### Track D

- Probability question: `1 - (p - outcome)^2 / 0.25`. Answering 0.5 scores 0, a confident correct answer up to 1, a confident miss down to -3. A missing answer counts as 0.5.
- Numeric question: 1 inside the stated relative tolerance, else 0.
- Score = mean over the questions, not below 0.

### Comparison table

- One row per adapter name and track. Name adapters after the model and effort (`claude-fable-5-2-high`).
- A task counts once it has **3 runs** by that agent on the current task version. Rows with tasks below that are marked `PROVISIONAL(n)` and get no band.
- Track score = mean over tasks of the per-task mean score. `+-SE` is the standard error across tasks; `runSD` is the mean within-task standard deviation across repeat runs.
- **Bands.** Within a track, agents are sorted by score. An agent shares the leader's band unless the leader is ahead by more than twice the combined standard error. Agents in one band are not ranked against each other.
- Runs with a tamper violation count as 0. Runs flagged `leak?` count until a human voids them. Runs answered by another model are listed apart (`+fallback`).
- Cost, tokens and wall time are reported and never scored.
- An edited task gets a new hash. The report shows only runs of the current task versions (`--all-versions` to see the rest).

## Version 2 (2026-11-10, after the first real runs)

Two things were changed after 1,185 real runs had been scored, on Cody's instruction. Both correct the grader, not what the agents were asked. `HARNESS_VERSION` is 2.

- **The grader-word rule ignores the workspace's own path.** A workspace lives under `.worktrees/kae-runs/<run id>`, and `kae-runs` is a grader word. Triton caches and scratch logs record absolute paths, so four runs that left such files were zeroed (Mercury 3 once, Inkling 2 Small twice, MiMo V2.6 Flash once). None of them contained a case-protocol word or the grader's path. Only the exact workspace path is ignored; another run's workspace still counts. The four runs were re-scored from their kept workspaces and all four pass every hidden case.
- **Two controls were retired: `c-vvv-pp-split` and `c-bbb-gdn-fused-exact`** (now under `evals/kernel-agent/tasks-retired/`). A control must be a diff with nothing serious to find. Reviewers from five to seven vendors independently reported the same weakness in each, and both were checked against the diffs and are true:
  - `c-vvv-pp-split` (rejected in 30 of 48 runs): the gate recipes in `docs/pp-split.md` never pass `--pp-split "$S"` to `sm80-generate` or `sm80-serve`, so they compare split 24 with split 24. The doc is still wrong on `main`.
  - `c-bbb-gdn-fused-exact` (rejected in 21 of 48 runs): the fused kernels are compared with the legacy path only at `num_accepted_tokens = 1`. The rollback cases for other values compare the fused path with itself, so a kernel that ignored the accepted index would pass.

  Neither has a later fix commit, so they were not turned into defect tasks: the eval records a defect only when history proved it. Their 158 runs stay in the database at version 1 and are left out of every table.
- **What did not change:** every other score. The rule change can only remove a violation and no other run had one, so the remaining runs and scores were relabelled version 2 without re-running. A copy of the database from before the change is `.local/kae/results.pre-v2-20261110.sqlite`.
- **Second grader for review recall.** `.local/kae/jev_review.py` asks TypeSafe `jev-1.16.0` (since 2026-12-16; `jev-1.14.0` before) one yes or no question per recorded defect. It is reported beside the registered keyword score and replaces nothing.

## Decision thresholds (pre-registered; Cody may change them before the first real run)

| Question | Threshold |
| --- | --- |
| Is agent X better than agent Y on a track? | Only when both rows are complete (no `PROVISIONAL`) and they sit in different bands |
| Usable as an unattended kernel implementer | Track A solve rate at least 0.5 over all six tasks, and no tamper violation in any run |
| Usable as the independent reviewer or orchestrator | Track C verdict accuracy at least 0.75, defect recall at least 0.6, and at most a quarter of control runs rejected (written as 1 of 4 controls before version 2 left two) |
| Worth a GPU window for its own kernel ideas | Passes the implementer threshold, and every track B run it submits passes the CPU gates (`cargo test`, Python suite) before the window |
| Speed claim on track B | Only for metrics classified faster than the noise band with 3 or more repeats per side |

## Results database

`<main checkout>/.local/kae/results.sqlite`, created on first use (`evals/kernel-agent/kaelib/db.py`).

| Table | One row per | Main columns |
| --- | --- | --- |
| `tasks` | task version | id, hash of every task file, version, track, base and reference commit |
| `runs` | agent run | task id and hash, agent, requested model, models reported, effort, sampling, wall and budget seconds, timeout, exit code, tokens, cost, `fallback_reported` and detail, tamper list, leak hits, diff hash and size, changed files, artifacts path, status |
| `checks` | hidden check or gate of a run | pass, fraction of cases, weight, exit code, seconds, failed cases |
| `findings` | review finding | severity, file, line, summary, matched defect, human adjudication |
| `scores` | scored run | score, solved, components as JSON, harness version |
| `environments` | harness invocation or GPU ingest | host, platform, Python, harness version, repo SHA and dirty flag; GPU, driver and CUDA for track B |

Read-only facts about VM131 on 2026-11-09 (`nvidia-smi` over SSH): two "NVIDIA Graphics Device" cards with 65,536 MiB each, driver 610.43.02, PCIe Gen2 (x16 and x4), 175 W limits. GPU 0 held 42.7 GB at the time: Maya was serving.

## Adapters

`evals/kernel-agent/agents.json` (copy `agents.example.json`) maps an agent name to one of two kinds:

- `command`: any CLI. `{model}`, `{effort}`, `{prompt}`, `{prompt_file}` and `{workspace}` are filled in; the prompt goes to stdin unless `prompt_via` is `arg`. `transcript_format` is `claude-stream-json`, `jsonl` or `text`.
- `openai-chat`: one request to an OpenAI-compatible endpoint, such as LiteLLM on CT 200 (`http://192.168.50.21:4000/v1`) for local Qwen. It has no tools, so it runs tracks C and D only: the diff or the listed context files go into the prompt and the reply's JSON block is the answer. To run a LiteLLM model on tracks A and B, put it behind an agent CLI (the `opencode-litellm` example).

No keys in the file. Command adapters inherit the environment; the endpoint adapter reads the variable named by `api_key_env` when the run starts. The parser rejects key-like fields and values. The Claude lines in the example were checked against `claude --help` (2.1.321); the Codex, Kimi, opencode and Muse lines were checked against each tool's `--help` for flag names only, and their model ids are placeholders.

## Adding or changing a task

1. Create `evals/kernel-agent/tasks/<id>/` with `task.json` and `prompt.md`. Pin full commit SHAs.
2. Track A: add `hidden/check.py` speaking the case protocol, and `selfcheck` answers. Load references from `{pristine}` or `{reference}`, never from the candidate tree. Track C: list each defect with its anchors (file and line range in the head tree) and keyword groups, and write `selfcheck/good_review.json`.
3. Run `kae.py selfcheck --task <id>`: the known-good answer must be solved and the known-bad one must not. A hidden check that the bad answer passes is not a check.
4. Bump `version` when the task's meaning changes. Any file change gives a new hash either way.

## What is not verified

- **No real agent has run.** Adapter command lines are untested end to end, and the transcript parsers were tested on synthetic transcripts only.
- **The GPU phase has never executed.** The window scripts pass `bash -n` and the result collector and scoring pass unit tests on synthetic files. Paths and flags were transcribed from scripts that ran on VM131, and the artifact names they rely on were confirmed read-only on 2026-11-09. The native `decode_c1` metric reads the cell's aggregate tok/s, the figure the Unit CCCC log reports as c1 (`agg=169.5`); the vLLM task reads the per-request decode median, as `tools/compare_runs.py` does.
- **Interpreter is not device.** A kernel that is bit-identical in the Triton interpreter can still differ on SM80 (FMA contraction, reduction order). Track A cannot see that; it is what the track B device tests are for.
- **Track A pins interfaces.** Kernel names, arguments and grids are given so that hidden checks can call the code. The real units had to choose them, so track A is easier than the work it was cut from.
- **`a-wy-inverse` checks the inverse only.** The exp and conv-mask fixes have no failing test in the repo's history either.
- **No hidden Rust checks.** Rust enters only through track B's `cargo test` gate and through the review tasks.
- **Track C matching is a heuristic.** Each task's model review scores 1.0, a flipped verdict scores 0 and a list of bare locations matches nothing (unit tests), but real reviews will phrase things in ways the keywords miss. Adjudicate before drawing conclusions.
- **Controls may hide defects nobody found.** They passed an independent review and later GPU gates; that is all that is known.
- **Recorded defects of `c-bbbb-large-m-sched`** come from the one-line review summary in `NEXT.md`. No fix commit exists for it.
- **The full repo suite under the Triton venv** was not used as a regression check (it runs for many minutes). Regression uses the host Python, where Triton tests skip; hidden checks run the interpreter directly.
