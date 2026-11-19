# Reusing shared prefill across synchronized groups on VM131

With `--group-prefix-cache`, a later group of three clients could resume a 96k document after 96,080 cached tokens. Median time to first streamed text went from **68.48 to 1.02 seconds** across six matched groups. Every group improved. The median paired reduction was **98.5%**. Three early markers in one source document produced separate cache keys. The three question templates stayed the same across visits, and each visit changed their trailing review-pass marker. [Paired native measurements](../baselines/2026-11-19-shared-group-cache.json)

| Context | First / later groups per arm | First group, seconds off → on | Later group, seconds off → on | Cached tokens per member on a later visit |
|---|---:|---:|---:|---:|
| 8k | 3 / 6 | 5.70 → 5.73 | 5.67 → 0.30 | 8,320 |
| 96k | 3 / 6 | 68.49 → 68.13 | 68.48 → 1.02 | 96,080 |
| 185k | 1 / 1 | 139.97 → 141.42 | 137.34 → 1.91 | 184,640 |

The 185k result is one document and one later visit. All first visits reported zero prior-cache tokens. The 96k result also held for the last client to see text, with a median paired reduction of 98.5%. Across all nine 96k groups, including the three cold first visits and all three clients' replies, the sum of group completion times fell from **631.63 to 226.05 seconds** (64.2%). The scheduler avoided 576,480 common prompt rows per model.

At 96k, the six later groups spent a median of 1.71 and 1.66 seconds from first text until all three replies finished, with reuse off and on. Between groups, preparing the next round, including the harness's three explicit tokenization calls, took 0.89 and 0.89 seconds. The complete 18-group 8k/96k run took 707 and 268 seconds, measured with a one-second job clock.

## Cold cost and output checks

The separate cold sweep used ten groups with a distinct document prefix and 512 outputs per client. At 8k the matched first-text change was +0.45%, and at 96k it was +0.44% (positive means a longer wait). These measurements include the first snapshot copy when the option is on. In a separate cached single-client sweep, the matched decode-rate changes at 8k, 96k and 185k were +0.25%, +0.63% and -0.35%. Each policy ran in one process. Process order and temperature limit what these small differences establish.

All **41,472 generated token IDs per arm** matched across 144 requests. This included greedy groups, seeded groups, ordinary requests, and five pairs of cached single-client replies at each depth. All replies reached their 128- or 512-token limit with matching text and finish reason. In the cross-use cases an ordinary request supplied 3,760 cached rows to a partially matching group and 8,320 to a fully matching one. First text moved from 5.67 to 3.34 seconds on the partial hit and from 5.70 to 0.32 seconds on the full hit. An ordinary request reused 8,320 rows saved by an earlier group and reached first text in 0.10 seconds. Full and partial hits, cancellation, fork failure, retention limits and mixed per-member caps are covered in the scheduler tests. [Cache behavior and capacity](prefix-cache.md#reusing-a-start-group-prefix)

The 37 periodic MTP verification blocks published across the cold, recurring, deep and seeded group workloads matched on block boundaries, draft acceptance, emitted counts and calls. The server reports these blocks periodically.

## New questions on three document excerpts

Each group sent three different questions about one 320,000-character excerpt. At the next visit, all three clients asked new questions about that excerpt. The three excerpts occupy disjoint ranges of the archived corpus. Each process used five slots, three active clients, two retained entries and 80-token chunks. The cache-enabled process ran first. The second process used the same binary and arguments with group reuse disabled. Each group ran once per policy.

| Group in submission order | Cached rows per client with reuse | Latest client’s first text, reuse off | Latest client’s first text, reuse on |
|---|---:|---:|---:|
| A, first three questions | 0 | 64.673 s | 64.685 s |
| A, changed early marker | 0 | 58.492 s | 58.606 s |
| A, three new questions | 93,040 | 59.492 s | 1.044 s |
| B, first three questions | 0 | 68.456 s | 66.616 s |
| B, three new questions | 95,520 | 63.925 s | 1.196 s |
| C, first three questions | 0 | 77.624 s | 72.274 s |
| C, three new questions | 102,720 | 73.531 s | 1.159 s |
| A, same three new questions after eviction | 0 | 66.076 s | 62.935 s |

For the three visits with new questions, the latest client received its first text 98.13–98.42% sooner. Changing the early marker prevented a match even with the same excerpt. After B and C filled the two cache entries, replaying A’s exact prompts required a cold prefill. All eight cache-off groups and all five cache-on controls reported zero cached rows. The first-text clock starts at the earliest completion POST. Both processes validated all prompts against the offline tokenizer manifest before that clock began. The 128-token replies finished with `length`, and all 3,072 native output IDs and text hashes per process matched. Across the five paired zero-hit controls, the latest first text ranged from 6.89% faster to 0.20% slower. GPU 0’s median SM clock during C’s first visit was 1,275 MHz with reuse on and 1,185 MHz with it off. The comparison supports the measured benefit on a cache hit. Cold throughput remains inconclusive. [Per-group clocks, token hashes and cache counts](../baselines/2026-11-19-cmp170-heldout-group-cache.json)

To reproduce, generate the same corpus using the [archive recipe](cmp170-native-2026-11-18.md#how-the-serving-comparisons-were-made). Run these commands on the native server host with its local model tokenizer snapshot. Use the client from `dddb253` or a later revision containing its JSON manifest fix. The original cache-off attempt stopped in preflight before any completion POST. The successful sequence used a fresh idle server with reuse on, then a fresh idle server with reuse off. Both ran binary SHA-256 `8e65d8c6d3dd687412baf2229c70a9a2479d5fb63d792df9f6c6f8765721c804`, with rank 0 on GPU 0 and rank 1 and the drafter on GPU 1. The 24 preparatory tokenizer requests took 7.504 s with reuse on and 7.308 s with it off. The whole jobs took 348.656 and 552.415 seconds respectively. Each server’s controller state JSON supplies `pid` and `cmd`, and the log must be that process’s stderr. Use the 11-entry parallel decode selector pack with the original scorer. One process adds `--group-prefix-cache`. Supply each process’s own state file and log.

```bash
python3 tools/bench_cmp170_cache_questions.py
python3 tools/bench_cmp170_cache_questions.py --offline-tokenizer "$tokenizer_snapshot" \
  --doc "$doc" > "$out/prompts.json"

python3 tools/bench_cmp170_cache_questions.py --execute --policy "$policy" \
  --doc "$doc" --manifest "$out/prompts.json" --server-state "$state" \
  --log "$server_log" --out "$out/$policy.json"
python3 tools/bench_cmp170_cache_questions.py --compare "$out/off.json" "$out/on.json"
```

## Reproduce the group workloads

Use the [corpus recipe](cmp170-native-2026-11-18.md#how-the-serving-comparisons-were-made) to build the 994,437-byte document at `.local/tf/long-prefix.txt`. The tested file has SHA-256 `7adeafe169dc4f3c1dadfe25ab1f91474be5920a6e5bc77e8c597e72a5074470`. Start with five slots, three active clients, two prefix-cache entries, MTP4, overlapped batched prefill and 80-token chunks. The selected QSA pack uses its parallel selector for decode and the original score kernel. Add `--group-prefix-cache` to test persistence across groups. Each arm starts from a fresh process with its own log and new receipt filenames.

The first command prints the workload without submitting it. Set the log path to the active benchmark server and the output directory to an existing private directory. These workloads require exclusive access to the server and its request log. For the paired runs, the server first processed an uncached 96k prompt with an eight-token reply.

```bash
url=http://127.0.0.1:18431
doc=.local/tf/long-prefix.txt
log=/path/to/benchmark-server.log
out=/path/to/private/receipts
run=(python3 tools/bench_cmp170_groups.py --url "$url" --doc "$doc" --log "$log")
"${run[@]}" --family 201:203 --depths 8k 96k --rounds 3
"${run[@]}" --execute --out "$out/cold.ndjson" --depths 8k 96k --rounds 5
"${run[@]}" --execute --out "$out/recurring.ndjson" --family 201:203 --depths 8k 96k --rounds 3
"${run[@]}" --execute --out "$out/deep.ndjson" --family 205 --depths 185k --rounds 2
"${run[@]}" --execute --out "$out/seeded.ndjson" --family 207 --depths 8k 96k --rounds 2 --sampling sample --seed 26
```

The five cold groups at each depth use a different prefix for every case and generate 512 tokens per client. The three recurring families use the same source corpus with distinct markers near the start, so the cache keys differ. The three clients ask different questions. Each later visit uses those same three question templates with a different trailing `Review pass N` marker. Each client generates 128 tokens. Thinking is off. The client first obtains the token IDs to calculate the shared-prefix hint, then times the three completion requests on a common clock from the earliest POST. This includes request admission, model work and streamed delivery through the first nonempty text. The last completion is timed at `[DONE]`. The server tokenizes the chat request as usual. The preparatory `/tokenize` calls finish before the common clock starts.

For a group with prompt lengths `A, B, C`, a fork cut `P` and a previously restored prefix of `H` rows, each model logically processes `A + B + C − 2P − H` prompt rows. The owner processes the common part once and each member processes its own suffix. On a hit, the usage response credits `H` cached tokens to each member. One later group therefore saves `H` rows of shared prefill on each target rank and the drafter. The scheduler cut and the checked usage supply this row calculation.

## Preparing the group on the client

A client that already knows the server's context limit can send it as an upper bound in `shared_prefixes`. For example, `tools/bench_branches.py --group --shared-prefix-limit 262144` skips the three preliminary `/tokenize` requests for a three-client group. The native scheduler checks the actual token IDs across all group members, allows one common lookahead token for the drafter, and rounds the fork down to the 80-token boundary. Clients requesting explicit token alignment still tokenize for that operation.

On one group-cache-enabled VM131 process we alternated the exact hint and the upper bound over six matched visits per depth. Each visit changed a trailing prompt marker. All six warm pairs at each depth reached first text sooner with the upper bound when measured from the start of client preparation. The 8k groups restored 8,320 tokens per client. The 96k groups restored 96,080.

| Warm group | Median preparation, exact / upper bound | Median preparation through first text, exact / upper bound | Median paired reduction | Median earliest POST through first text, exact / upper bound |
|---|---:|---:|---:|---:|
| 8k | 89 ms / <0.1 ms | 0.432 / 0.346 s | 20.1% | 0.342 / 0.345 s |
| 96k | 876 ms / <0.1 ms | 1.979 / 1.074 s | 45.8% | 1.090 / 1.072 s |

At 96k, median time from the start of preparation through all three clients' completion fell from 3.365 to 2.473 seconds. The original group-cache timings above start at the earliest POST. The separate cold process ran one exact-first comparison per depth, which provides an output and cache-miss check with limited timing evidence. The timed pairs matched prompt hashes, cache credits, decoded text, finish reason and all 5,376 generated IDs per hint mode. Every client reached its 128-token cap. [Per-branch clocks, paired changes and native output digests](../baselines/2026-11-19-group-client-hint.json)
