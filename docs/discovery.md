# Local model discovery pilot

The most promising use for Qwen4-35B in this sample is checking a proposed statement against an archived note. Try it as a second reader for project handoffs. Keep the source visible and ask the user to review disputed claims. A model can agree with a note that was wrong when written.

## December 17, 2026 pilot

The private set has 100 samples from 100 different sessions, dated July 1 through December 9, 2026. Each row below represents ten sessions. The primary result requires one exact JSON object with the requested fields and values. A second, retrospective check strips a single outer Markdown code fence and changes nothing else. That column includes the strict passes. It shows how much a small application adapter could recover.

| Workflow | Script | Qwen exact | Qwen after fence removal | Proposed use |
|---|---:|---:|---:|---|
| Check two claims against a note | 0 | 10 | 10 | Flag unsupported claims for review |
| Extract a number and status from progress notes | 0 | 6 | 9 | Draft project status with a link to the original |
| Route a personal request and identify change intent | 8 | 6 | 9 | Suggest a destination, retain an unassigned inbox |
| Extract run count, publication request and effort | 8 | 6 | 9 | Prefill a form for review |
| Recognize action boundaries | 9 | 6 | 6 | Keep authorization outside the model |
| Extract primary worker names and effort | 8 | 2 | 2 | Require explicit selections |
| Index the innermost Python exception | 10 | 10 | 10 | Use a parser |
| Deduplicate PR links | 10 | 9 | 10 | Use a parser |
| Total memory of running VMs | 10 | 9 | 10 | Use a parser |
| Calculate net lines and churn | 10 | 7 | 7 | Use arithmetic |

All 100 requests finished normally. Qwen returned 71 exact answers and another 11 with only a code fence around the correct answer. Five worker responses used nested objects instead of the requested array of names. Three returned an empty list. One handoff omitted the container number. One instruction forbidding another run became conditional. The worker prompt did not provide a filled example, so these results measure that particular interface.

The script column uses four parsers on already isolated records, four simple keyword rules on user requests, and two deliberately weak controls on prose. The handoff control takes the first number and assumes false. The note control calls both claims supported. Neither control estimates the best possible retrieval system. All note pairs have at least one unsupported or contradicted claim. Add pairs with two true claims, harder near misses and missing information before relying on this in an app.

### Collection and limits

The archive had 38,637 indexed entries. It includes benchmark replays, worker sessions, wrappers and empty logs. I screened locally, deduplicated opening requests, and selected complete task inputs with inspectable outcomes. The workload mix is a deliberate sample. It cannot estimate how often the user needs each workflow. The archive labels 53 sources Codex, 32 Claude, 6 Antigravity, 4 Hermes, 4 Pi and 1 DSH. Export labels can describe copies of a conversation.

- Forty cases use real user turns with manually assigned labels. These include benchmark requests, model switches, conditional permission and personal topics such as gardening, food, books and music.
- Twenty use archived assistant reports with new questions and manually assigned answers. These measure extraction and agreement with the supplied text. A handoff here is two fields, not a complete project summary. The fact checks use archived answers, not a live Obsidian search.
- Forty use selected fields and lines from real tool output. Paths, URLs, addresses and exception details were reduced where applicable. The PR inputs retain repository paths. The scripts and model see the same prepared input.
- Nineteen source sessions also appear in V6. This is a separate task design, not an independent holdout from V6. No prior agent's chosen next action is the answer key.
- The collection uses no external judge or live tools. It measures single-turn application tasks. It does not assess autonomous coding, user acceptance, time saved or frontier parity. The same author selected examples and wrote the labels. There was no independent label review. Each case is worth ten percentage points within its workflow.

### Execution record

The SM80 server ran Qwen4-35B-A3B NVFP4 with DFlash2 QSA, binary a341b929, on VM131 GPU 1 only. The temporary process used a 32,768-token context and a loopback endpoint through SSH. Each call requested temperature zero and at most 2,048 completion tokens. The default run disabled thinking. The server reported the requested model. Sequential request times totaled 11.84 seconds including transport, excluding model startup. This is a single pass with some prefix caching.

An additional thinking-on pass stopped after 36 recorded responses when the existing workload on GPU 0 reached 85°C. The guard terminated the temporary GPU 1 process. GPU 0 continued serving. On those same 36 inputs, thinking on returned 34 exact answers in 12.50 seconds and thinking off returned 28 in 4.22 seconds. This partial comparison is exploratory. Do not impute the remaining 64.

## Replay privately

Run from the repository root on the workstation holding the original case file. All input and response files stay in the ignored, owner-only directory `.local/discovery/`. The public runner alone contains no conversations. Keep this directory private. A fresh checkout needs the frozen case file. The private sampling and curation scripts document selection, but their row numbers depend on the archived snapshot.

Frozen cases SHA-256: `bc1b1cbb978aaa54be643dcfa536bfb632cddff7d9b530e2997c2f012980ccde`.

Offline checks make no model requests.

```bash
python3 tools/discovery.py --verify-archive ~/Documents/AI-Transcript-Archive
python3 tools/discovery.py --report .local/discovery/qwen-direct.jsonl
python3 tools/discovery.py --report .local/discovery/qwen-thinking.jsonl
```

The provenance check verifies the original message digest and location for every case. It does not validate editorial choices or labels. Each local JSONL case needs a unique id, session and input, a workflow, an instruction, and an expected object. Provide a baseline object for new workflows. Only the instruction and input go into the chat request.

For an approved GPU window, follow [the execution guide](execution.md). Use a trusted local OpenAI-compatible server or an SSH forward to one. Confirm the endpoint accepts the Qwen thinking flag. The runner checks the served model identifier, disables proxies and redirects, and has no credentials or cloud fallback. The command below assumes an already verified tunnel. It does not start a server, reserve a GPU or monitor temperatures.

```bash
python3 tools/discovery.py --port 18437 --model qwen4-35b-a3b --tokens 2048 --run fresh-direct --execute
```

Use a new run name per independent pass. Repeating a command resumes the saved prefix only when the request settings and case digest match. For the interrupted run use `--thinking --tokens 2048 --run qwen-thinking` with the same model and approved setup. Changed prompts or grader experiments should have separate versioned inputs.

The next useful comparison is a fresh set of longer notes with unseen questions, including cases where the requested fact is missing. Record source evidence, false acceptance, corrections and time to review. Compare the same inputs across models before setting a routing policy.
