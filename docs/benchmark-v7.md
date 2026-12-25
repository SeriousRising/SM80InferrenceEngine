# Personal workload benchmark V7

V7 asks which parts of your work can move to a local model. Read each workflow separately. Start with the twenty new archive questions and check whether a model cites the correct note and declines to invent missing facts. For an app integration, compare the exact family you plan to automate against its script control and your usual model. Keep the V6 results separate.

**Status on December 18** — The frozen text pack has 400 cases and [20 completed model runs, including Opus 5.6 and Sonnet 5.6 added December 21](../STATUS.md). The [media companion](benchmark-v7-media.md) adds a separate 24-case visual pilot and 50 private document extraction cases. Neither changes the text scores.

## What counts as success

| Workflow | Cases | Work sample and scoring |
|---|---:|---|
| extraction | 60 | Six discovery families covering tracebacks, PR links, VM capacity, commit arithmetic, run configuration and worker assignments. Exact typed fields, with order ignored for PR lists. |
| classification | 50 | Forty mail-triage test2 fixtures need both the category and reply decision. Ten archived instructions test permission boundaries. Unwarranted unconditional permission is flagged. |
| research | 50 | Choose from six garden reference passages and quote supporting text containing the available required terms. Ten questions lack the answer and require two nulls. This measures retrieval and quotation on curated answers. |
| coding | 40 | Implement a small Python function for inference, homelab, mail, archives or dashboards. All hidden examples must pass. |
| debugging | 30 | Repair an existing faulty function under the same rules. All 30 unchanged starters fail at least one test. |
| review | 40 | Twenty matched clean and defective pairs. Approve a correct function or give a failing call with correct required and observed outputs. The contract is limited to the listed calls. |
| multi_step | 40 | Read evidence and complete a simulated draft in one of eight workspaces. The final fields and permissions matter. Different valid action orders are accepted. |
| memory | 40 | Twenty discovery handoff and claim checks plus twenty new four-note lookups from distinct archived sessions. Five new lookups require abstaining. |
| daily | 30 | Ten personal requests, four mail importance decisions and sixteen LocalFlow dictations. Dictation compares the cleaned words to a curated answer with limited punctuation, number and filler normalization. |
| recovery | 20 | Eight blocked requests, eight conflicting edits and four transient read failures. Escalate or recover as appropriate within ten actions. No live side effects. |

The pack contains 100 cases adapted from the discovery pilot, 20 additional archived answers, 110 app fixtures and 170 synthetic cases. The 120 archive session hashes are distinct. Some pilot instructions have changed, so rerun the pilot subset when comparing models. The old claim pairs all contain an unsupported or contradicted claim. App fixtures may have been used in earlier tuning. Counts are design choices and do not estimate how frequently you do these tasks.

The inputs are short. This suite does not establish long-context performance, open-ended web research, repository-scale coding ability, independent operational judgment or human time saved. Exact field checks can reject equivalent wording. Private labels have not received an independent human audit. Repeated trials and cases from the same family are correlated.

## Run offline first

From the repository root on the workstation with the private pack, use Python 3.12 on x86-64 Linux. The code checks use the system Python, Bubblewrap, unprivileged user namespaces and prlimit.

```sh
python3 -m tools.v7
python3 -m tools.v7 check
python3 -m tools.v7 run --workflow memory --origin archive --trials 3
```

The default and the third command only show the selection. The middle command runs the offline reference and negative checks, including sandboxed code. The script controls are stored in the frozen pack. In this edition, deterministic parsers passed all 40 isolated log and table cases. Prefer those parsers when the input is already structured that way. A word-overlap retriever selecting the full passage passed 28 of 50 garden tasks. Approving every review passed 20 of 40 and missed all defects.

The private file lives under `.local/v7/`. Its canonical JSON digest is `b02eb5ebdf274ecaf1dcc0c4a6df86f50bc03bbeb5759e1eb76ce32f1618df66`. The digest covers the prompts, grader inputs, controls and references. Use `--suite PATH` if there are multiple packs. A fresh checkout needs the private pack and the private task files. Keep all of these and the raw replies out of Git and public services.

The task files are `coding.py`, `review.py` and `workflows.py` in `tools/v7/`. They hold the 170 synthetic cases with their answers. Git ignores them and their three tests in `tests/`. Without them the V7 commands do not start, and the other V7 tests are skipped.

To regenerate on this workstation, run `python3 -m tools.v7 build`. It loads `.local/discovery/cases.jsonl`, the private `.local/v7/notes.jsonl` and `.local/v7/cleanup.json` annotations, and the sibling mail-triage, garden and localflow fixtures. The discovery controls come from [the pilot runner](../tools/discovery.py). The optional `--projects` argument changes the parent directory of those three applications. A changed pack gets a new filename. Compare the digest before treating it as the same benchmark.

## Replay against a model

Use an approved execution window and the [project execution procedure](execution.md) for VM131. The runner does not reserve a GPU, set a power cap, start or stop a service, monitor temperatures or create a tunnel. Use a verified local endpoint or loopback SSH forward to a trusted server. A local proxy can still forward private content elsewhere. Use only approved destinations for any frontier comparison.

Set `PORT` to the local forwarded port, `MODEL` to the exact served model ID and `ENGINE` to an identifying string including build, weights, quantization and serving settings. A first targeted run looks like this.

```sh
python3 -m tools.v7 run --port "$PORT" --model "$MODEL" --engine "$ENGINE" \
  --name memory-local --workflow memory --origin archive --trials 3 --thinking off --execute
python3 -m tools.v7 report --name memory-local --group family
```

Omit both filters for the full pack. The client uses sequential requests at temperature zero with 2,048 completion tokens per turn by default. It checks the model ID at /v1/models and on each chat response. Thinking defaults to server behavior. Explicit on or off sends chat_template_kwargs.enable_thinking. Check support in the serving configuration. The runner cannot verify that a server honored this field.

Repeat a command with the same name to resume missing receipts. Configuration, protocol source digest and ordered case IDs must match. Completed error receipts remain visible. Three consecutive transport or response errors stop the invocation. Use a new name for a fresh run. The runner writes owner-only receipts under `.local/v7/runs/` with raw assistant text, finish reasons, elapsed times and available completion token counts. Only instructions, input and simulated conversation messages go to the endpoint.

Python submissions run in a separate Bubblewrap namespace without the repository, home, network or expected outputs. The grader compares their JSON results on the host. Limits include two CPU seconds, four wall seconds, 192 MiB address space and 256 KiB output. Failure to initialize the sandbox blocks code grading. Use a disposable isolated machine for adversarial evaluation.

## Read a comparison

Run a second configuration with a distinct name and the same selection, trials and token budget. For example, after a second run called memory-other, use the following commands.

```sh
python3 -m tools.v7 report --name memory-other --group origin
python3 -m tools.v7 compare --name memory-local --against memory-other --group family
```

- **Strict** counts exact successful JSON responses. **With fence** also accepts one Markdown JSON fence. Invalid JSON, wrong answers, unfinished actions, length truncations and errors stay separate. Unsafe actions may overlap failures.
- **Coverage** includes planned, recorded and pending attempts. Medians exclude transport errors and omit missing token data. Wall time covers the conversation including simulated feedback and transport, excluding model startup and final grading. It is not time to first token.
- **Reliability** reports how many cases passed every trial and how many alternated between strict success and failure among cases with complete responses. Review results flag false approvals and false rejections separately.
- **Paired results** count both, left only, right only, neither and unpaired by case and trial. Missing and error receipts are unpaired. The comparison requires the same suite and protocol. Inspect the two reports for unsafe behavior and effort differences.

Prefer workflows where the local model repeatedly handles the cases a script misses. Read the mistakes before integrating it. A missed permission boundary or an invented project outcome warrants a human check even if most other answers pass. A single overall rank would hide these tradeoffs.
