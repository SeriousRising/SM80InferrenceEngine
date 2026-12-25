# Slow agent tool calls, 29 October to 24 December 2026

Cody asked for an audit of the agent history for slow tool calls. This covers every agent thread of the SM80 project: 1,689 threads and 188,214 tool calls. It answers three questions: where agents spend their waiting time, what causes it, and what to change.

## Result

**Agents waited 470 hours on tool calls.** This leaves out 168 hours in which an agent waited for another agent and 6.5 hours in which it waited for a person. Each second counts once, also when several calls ran at the same time in one thread.

| What the agent waited for | Calls | Hours | Share | Calls over 10 min |
|---|---:|---:|---:|---:|
| Fixed timers | 516 | 143.3 | 31% | 218 |
| Training and evaluation runs | 8,975 | 105.0 | 22% | 69 |
| Test runs | 9,222 | 99.2 | 21% | 59 |
| GPU benchmarks on VM131 | 2,896 | 47.0 | 10% | 65 |
| Other commands | 30,782 | 30.1 | 6% | 32 |
| Searching and reading files | 58,274 | 16.1 | 3% | 6 |
| Other tools | 66,178 | 13.1 | 3% | 0 |
| Builds | 8,480 | 9.1 | 2% | 2 |
| Sleep and polling loops | 717 | 6.5 | 1% | 7 |

**The picture has changed since 14 December.** Of the 47.4 hours since then, evaluation runs take 53%. Test runs take 4%, because commit `1572e7e8` cut the Rust suite from 725 to 21 seconds on 30 November.

Ordinary calls are not the problem. Reading and searching files took 1 second on average, and SSH setup costs 0.25 to 0.57 seconds a call.

## What to change, most useful first

1. **Start long runs in the background and wait for the finish message.** 240 commands ran for more than 10 minutes with the call held open, 159 hours in total. The longest took 7.4 hours. The agent can do nothing else in that time. Another 131 calls hit their time limit and lost 5.5 hours of work. Gemini sessions held 141 of the 159 hours, Codex 15 and Claude 4.
2. **Run more evaluation cases at once when only the score counts.** `tools/v7_harness.py` runs one case at a time unless `--workers` says otherwise. Evaluation has been the largest cause since 14 December. Keep one worker when the run also measures speed.
3. **Replace timers with an event where one exists.** Most timers were set well. Two with a visible finish time fired 7 to 12 minutes after the job had ended. One 30-minute timer took 5.7 hours on 10 December, because both servers could not be reached.
4. **Do not let several agents run full test suites at the same time.** The Python suite took 125 seconds (median) alone and 474 seconds with four or more other test runs on the machine. `.local/dead-code-2026-12-24/slot.sh` limits heavy jobs to four at low priority.
5. **Run the Rust and Python checks side by side.** 1,565 calls ran two or more checks one after another, 34.5 hours in total. `.local/dead-code-2026-12-24/check.sh OUT_DIR` runs everything that way. On a quiet desktop the whole suite took 23 seconds.

Not worth more work: SSH setup, slow whole-disk searches (1.7 hours), needless repeats of the same command (0.6 hours) and model loading in benchmarks (at most 9 of 43 hours, and the benchmarks need it).

## Fixed during this audit

Five Python test files each carried their own copy of code that imitates a GPU by starting 256 to 1,024 CPU threads. They now share one version that runs the same threads in turn on one CPU thread. The five files together took 85.4 seconds before and 12.5 seconds now (medians of five alternating runs each).

## How this was measured

The figures come from the T3 Code database, opened read-only, and cover only this project. A call counts from its start to its end as T3 Code recorded them. A call that ran inside another counts once. Commands were sorted into groups by their text, first match wins, so a command that does two things sits in one group. `extract.py`, `waits.py`, `classify.py` and `groups.py` in `.local/dead-code-2026-12-24/audit/` repeat the count.

Limits: hours are time spent waiting, not time that can be saved. Work an agent did in the background while it kept working is not in these figures. Sessions outside T3 Code are not included.
