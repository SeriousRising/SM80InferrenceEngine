# Automatic prompt-prefix cache (Unit JJJJ)

An agent harness resends the whole conversation on every turn. Without this
unit the batched server prefills it from token 0 each time: about 9 s for a
9,000-token conversation with the ranks serial, about 5 s overlapped
(`STATUS.md`, Unit IIII). `sm80-serve --max-batch N --prefix-cache K` keeps a
copy of a request's state near the end of its prompt. A later request whose
prompt starts with the same tokens forks the copy and prefills only the rest.
The client does nothing.

The default is `--prefix-cache 0`. The VM131 measurements below compare two
cache policies with two retained entries and the deployed 80-token chunk.

`--prefix-cache-fine-cut` optionally uses a 64-token grid for ordinary
retention and learned sibling cuts when `--prefill-chunk` is a multiple
of 64. The existing chunk grid applies for other chunk sizes. An ordinary
leaf keeps at least one suffix token, including the token used as the
drafter's lookahead. Reusing that leaf for an exact repeat leaves 1–64
tokens to prefill. The start-group fork cut still follows its configured
chunk grid.

The fine cut can split a cold prefill chunk. CPU tests cover scheduler
boundaries, the lookahead key, and seeded and greedy reuse. Numerical
parity between the two grids and latency on VM131 still need device tests.

## Data shape

- **A retained prefix** is `RetainedPrefix { tokens, slot, shared }`
  (`runtime/src/serve/engine.rs`). `slot` is a backend slot holding the
  committed state after `P = tokens.len() - 1` prompt tokens on rank 0, rank 1
  and the drafter. `tokens` are the first `P + 1` prompt tokens of the request
  the copy came from. A flag identifies copies taken at a learned sibling
  cut or a start-group fork.
- **A retained slot is not a request.** It is not in the scheduler's request
  list, is never stepped, and has no pending step at any time. On the MTP
  backend it joins no pipeline group and is not counted as a live request
  (`BatchBackend::retain`), so pipeline balance and the round-gap timing see
  the same requests as with the cache off.
- **The cache** is `PrefixCache { limit, entries, stats }`, owned by
  `BatchedScheduler`. `entries` is in use order, least recently used first.
- **A copy that is still owed** is part of the request's prefill phase:
  `SchedPhase::Prefilling { prefilled, retain_at }`. A request that is `Held`
  or `Decoding` cannot owe one.

## The P + 1 rule

State cannot be rewound, and the drafter builds its row for position `P - 1`
from token `P`. An entry at `P` is therefore usable only by a prompt that
shares `P + 1` tokens with it: `prompt.starts_with(entry.tokens)`. A prompt
that shares exactly `P` tokens misses. This is the rule `prefix_cut` already
applies to start groups, and the same function picks `P`.

The rule is applied with and without `--mtp`. Without a drafter `P` shared
tokens would be enough; one rule keeps the two modes alike.

## Taking a copy

At admission an ungrouped request normally uses `P`, the deepest multiple of
`--prefill-chunk` that leaves at least one prompt token after it:
`floor((len - 1) / chunk) * chunk`. It owes a copy at `P` unless `P` is 0 or
it was itself forked from the entry at `P`. A deeper entry of the same
conversation does not stand in for it: a prompt that branches below that
entry leaves its own copy, so the branch's next turn has one to fork.

On a miss, the scheduler compares the prompt with each ordinary retained
key. For a longest common prefix of `L` tokens, the deepest usable cut is
`min(P, floor(max(L - 1, 0) / chunk) * chunk)`. The extra token supplies
the drafter's lookahead. The scheduler chooses the greatest positive cut
across entries and uses the prompt's own `P` if there is none.

Both prompts that establish a shared cut prefill from zero. The second
takes a snapshot at the cut and remembers the deeper of the two leaf
positions. Sibling hits keep that snapshot, even in a one-entry cache.
A later turn whose `P` exceeds the remembered depth can advance the copy.

The copy position is a prefill limit, the mechanism that stops a start-group
owner at its cut. Under `--pp-overlap-prefill` the step that reaches the cut
is a boundary step, drained in its own turn. The MTP pipeline is drained
before every prefill step. So when the step returns, the request's state at
the copy position is committed on all three executors and nothing is
pending. In that same scheduler step the scheduler forks the request's slot
into a retained slot, and the request goes on with the rest of its prompt.

The copy is skipped, and the request is not delayed, when:

- an entry already holds the same `P + 1` tokens (two requests with one
  prompt in flight together leave one entry);
- no executor slot can be spared (see the capacity rule);
- a step through the proposed snapshot position carried another request.
  Under `--batched-prefill` the kernel rounds by the flattened row count
  ([batched serving](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/batched-serving.md)). A shared step clears the pending
  copy because that state can differ at a near-tie from a solo prefill.
  The rule also applies after a request forks from an existing entry. If
  the request has already saved a solo snapshot, subsequent batched suffix
  steps leave that snapshot available.
- the fork fails. The error is logged and the engine stays alive.

At the limit `K` one entry is released first, then the copy is taken. The
entry released is the least recently used one that the new copy extends (an
earlier position of the same prompt), and if there is none, the least
recently used entry of all.

So a request that was forked from an entry at `Q` leaves a new entry at its
own, deeper `P`, and:

- with room to spare both stay. A prompt that leaves the conversation
  between `Q` and `P` (a regenerated turn) can still fork at `Q`;
- with the cache full the entry at `Q` goes, not another conversation's.
  `K` conversations taking turns therefore each keep one entry. Plain least
  recently used eviction would drop another conversation's entry on every
  turn, because the entry just forked is the most recently used.

## Using a copy

At admission of an ungrouped request the scheduler picks the entry with the
most tokens among those the prompt starts with, forks it, and starts the
request at `Prefilling { prefilled: P }`. The entry becomes the most recently
used. The fork goes through `BatchBackend::fork`, so the new slot gets its
pipeline group exactly as an admitted one does. With no usable entry, or if
the fork fails, the request is admitted with a fresh slot as before.

A fork cannot run behind a staged prefill step (the generator rejects it), so
a hit first drains the staged step, as `cancel` does. Staged chunks are
mid-prompt and the drain emits nothing.

`P` is on the chunk grid counted from token 0, and the request prefills the
rest on that grid. It runs the same chunks as a fresh request from `P` on.

## Reusing a start-group prefix

Use `--slots 5 --max-batch 3 --prefix-cache 2 --group-prefix-cache` to let
start groups reuse earlier prefill. The group option is off by default and
requires a batched server with at least one cache entry. A group needs at
least two members and a nonzero fork cut to participate.

The scheduler computes the group's usual fork cut from its hints, the
longest common prefix of all members, and the chunk grid. It looks for the
deepest cached position at or before that cut whose key matches every
member through the lookahead token. Both ordinary and group entries can
match. On a hit the scheduler forks the retained state into the leader's
slot. The leader prefills any rows between the cached position and the
group's cut, then forks into the siblings' slots in group order. An exact
hit goes directly to the sibling forks and suffix prefill. Every member
still waits at the start barrier until all members have their first token.

At the cut, the leader can save one copy for later requests. The usual
rules apply for shared prefill steps, duplicate entries, available slots,
and eviction. All group members reserve their slots before the leader
prefills. A failed cache restore falls back to fresh prefill. A failed
sibling fork still fails the group.

A group's cold prefill is shared within the group and reports zero cached
tokens. On a hit, every member reports the number of rows restored from the
retained entry. Any rows computed by the leader during this submission
are excluded from the cached count.

On the two CMP 170HX cards, later three-client groups restored 96,080 tokens per member on the 96k test. The first visit still processed the full shared document. [Timing by context and reproduction commands](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/shared-prefill-2026-11-19.md)

## Capacity rule

Every entry holds one of the slots each executor has (`--slots`, 16 by
default; docs/slots.md).

    --max-batch + --prefix-cache <= --slots

`sm80-serve` checks this at startup and names the largest `--prefix-cache`
that fits. With the rule, a full cache can never take a slot that an admitted
request needs, and never lowers the number of concurrent requests below
`--max-batch`. A copy at the limit gives its slot back before it takes one,
so `--max-batch` requests plus `K` entries never need one slot more.

`--prefix-cache` is ignored with a startup line when `--max-batch` is 1.

The scheduler does not rely on the startup check. It reads the slot count
from the backend. `capacity()` is
`min(max_batch, slots - entries) - (requests + unforked group members)`, and a
copy is taken only if `requests + unforked members + entries` stays at
`slots` or below. A scheduler built with too many entries admits fewer requests; it
never admits one it has no slot for.

Retained slots are released on eviction, when a scheduler step fails (the
engine is dead and its requests' slots still release), and when the engine is
dropped, which is how both shutdown and a dead worker end.

## What misses, and why

- **A conversation that switches thinking on or off, or changes its
  `reasoning_effort` level, between turns.** The level words the system
  block: `low` and `high` (the template's `xhigh`, also its default) each
  put their own instruction there and `medium` puts none, and thinking off
  puts none either. A turn whose system block differs from the previous
  turn's diverges near the start. That turn misses, and it leaves a copy that
  only later turns with the same setting can use. A conversation that keeps
  thinking on at one level for every turn hits like one that keeps it off:
  measured with
  the checkpoint tokenizer, a prompt is an exact token prefix of the next
  turn's prompt when the history carries each reply's `reasoning_content`,
  and all but its last token when it does not (docs/native-serve.md,
  Thinking).
- **A prompt that shares at most `P` tokens** with an entry misses that entry.
- **The first request of a conversation**, and any request after a server
  restart.
- **A prompt shorter than one chunk plus one token.** `P` is 0, so it leaves
  no entry either.
- **A prompt whose entry was evicted.** `K` conversations or fewer taking
  turns each keep an entry.
- **A start-group member on a server without `--group-prefix-cache`.**
- **A turn whose previous turn shared a prefill step before saving its
  copy.** That step cancels the pending copy under `--batched-prefill`.
- **Any request on a `--max-batch 1` server.** The serial path is unchanged.

A hit prefills `len - P` tokens: the previous turn's last partial chunk, its
reply, and the new turn.

## Reporting

- `usage.prompt_tokens_details.cached_tokens` is `P` for a request that used
  an entry and 0 otherwise, in the completion body and in the streamed usage
  chunk. The field is always present, on the serial server too.
- The per-request log line ends with `cached_tokens=P`.
- Every 16 lookups the scheduler logs
  `sm80-serve: prefix cache: H hits, M misses, E evictions, n of K entries held`.
  Each participating start group counts as one lookup.
- The startup line reports `prefix cache K`.

## Cost of taking a snapshot

A request that leaves a copy pays for the fork: the QSA key and value rows up
to `P`, the compressed rows, the ring, the GDN and PLE state, on rank 0, rank
1 and the drafter. Under `--pp-overlap-prefill` the chunk that ends at `P`
also runs its device-1 half alone, so two chunks per prompt run back to back
where one did. Both are paid once per request with a new `P`, including
requests whose copy is never used.

## Why replies should not change

1. A fork is exact on the GPUs (Unit EEEE control, 12 of 12 members).
2. The copy is taken where a start group forks: after a drained limit step,
   with nothing pending.
3. `P` is on the chunk grid from token 0, the source reached it on that grid
   in steps that carried no other request, and the forked request continues
   on that grid.
4. The scheduler's request list order is unchanged and the executors take
   batch rows in input order. For arrivals that all miss, batch rows are
   those of the cache-off run. A hit finishes prefill earlier, so every later
   batch has different members than in the cache-off run, and a reply then
   depends on batch composition exactly as it does when arrival times change
   with the cache off (`docs/batched-serving.md`).

Two things are new on the GPUs and are not covered by an earlier unit:

- **A fork at admission while a pipelined MTP group is staged on rank 0.**
  `admit` already runs stream work there. The mock driver accepts the fork in
  host and peer modes.
- **A request in a higher slot index than it would have had.** A retained
  slot takes the lowest free index when its copy is made. A solo conversation
  keeps slot 0, because the request holds it while its copy is made. After
  concurrent load an entry can sit in slot 0, and a later solo request then
  runs in slot 1. From the code, the slot index selects state memory and
  batch rows follow input order; whether replies are independent of the slot
  index has not been measured.

## CPU evidence

Fake backend (`serve::engine` tests named `prefix_cache_*`), all scheduler
modes: MTP off and on, pipelined MTP, batched prefill, overlapped prefill.

- A three-turn conversation: each turn's tokens and finish equal the
  cache-off request; turns 2 and 3 prefill only the rows after the previous
  turn's position, on a fresh request's chunks; `submit` reports that
  position; copies come from the request's own slot at 20, 36 and 48.
- The P + 1 rule: prompts sharing 20, 21, 22 and 10 tokens with an entry at
  20, and prompts that end at 20 and 21. The fake now fails a prefill chunk
  that does not start with the token its drafter absorbed.
- Deepest usable entry; least recently used eviction; a full cache keeping
  one entry per conversation; one entry per shared prefix; a full cache
  beside `max_batch` concurrent requests; entries
  counted in `capacity()`; no copy without a spare slot (the fake now has 16
  slots); no copy of a request whose prefill step carried another request
  (chunk 40, two 100-token prompts, steps `[40, 40], [40, 40], [20, 20]`;
  chunk 50 packed off the grid), and a copy at 80 of the same prompt
  prefilled alone; a branch below a deeper entry leaves its own entry.
- Copies go through `BatchBackend::retain`: the fake counts them apart from
  forks.
- A source cancelled before and after its copy; a failed copy; a failed fork
  at admission; a failed step at the copy position; the engine dropped.
- A fork at admission behind a staged prefill step drains it first.
- Seven requests and a start group under load answer as they do alone.
- A start group with the cache on has the steps, chunks and forks of the
  cache-off group.
- With `--group-prefix-cache`, three-member groups with different suffixes
  match the cache-off token IDs, finish reasons, first-token order, and
  per-request decode round counts in the fake backend. The tests cover
  greedy and seeded requests, partial and exact hits from ordinary entries,
  the lookahead token, packed prefill, the five-slot limit, LRU eviction,
  cancellation, and copy and fork failures.
- With the cache off, the mixed-load scenario of the overlap tests gives the
  trace digests recorded on `52bd546`, the commit before this unit.

Mock driver (`executor::tests`): a retained slot copies all three executors,
joins no group and no live count, is forked while a pipelined group is
staged, and is released once.

HTTP (`serve::http` tests): `cached_tokens` in the completion and in the
streamed usage chunk for ordinary requests and cold and warm start groups,
text equal across paired runs, and a fatal engine error releasing the
retained slots.

## Learned prefix measurements on VM131

Five questions about the same 185k-token document shared their first 184,694
tokens. The existing snapshot at 184,720 included part of the question and
missed on all five first submissions. With the learned cut, the first two
questions still needed full prefill. The next three each reused 184,640
tokens and reached first content in 0.63–0.64 seconds.

| Five 185k questions, in submission order | Previous policy | Learned cut |
|---|---:|---:|
| Median time to first content on first submission | 136.65 s | 0.64 s |
| Sum of time to first content across all five first submissions | 683.46 s | 275.72 s |
| Prompt rows processed on first submissions | 923,647 | 369,727 |
| Median time to first content on immediate exact repeat | 0.54 s | 0.63 s |
| Prompt rows processed across five exact repeats | 47 | 367 |

The sum captures the cost of learning the boundary on the second request.
Four immediate repeats each processed 80 additional prompt rows. The 8k and
96k controls retained the same cache hit counts. Both executables returned
the same 15,360 generated IDs across the three depths, five questions per
depth, and their immediate repeats. Each response was capped at 512 tokens.
These times measure the start of the HTTP request through its first nonempty
text event on the two CMP 170HX cards. They come from one process per policy.

A separate five-question fixture used sampled responses with seeds 21–25
and 7,521–7,524 prompt tokens. The last three questions reused 7,440 tokens.
Median first content fell from 4.84 s to 0.135 s on first submission, while
exact repeats rose from 0.050 s to 0.137 s. All 1,280 generated IDs matched.
The ordinary 128-token workload also matched all 3,072 IDs, with equal cache
counts and finish reasons. [Paired native measurements](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-18-learned-prefix.json)

## Original cache-on versus cache-off test plan

Use an approved VM131 window, the best batched flags and `--pp-split 26
--max-context 16384`. The cache needs `--max-batch 12 --prefix-cache 4` (or
any pair that sums to `--slots` or less), so run the cache-off side at
`--max-batch 12` too. Alternate server starts.

1. **Ids, one conversation.** Build three turns with thinking off on the
   fixed prefix `baselines/branch-groups-prefix.txt`: turn n + 1 is turn n
   plus the reply and a new user message. Send them in order to the cache-off
   server, then to the cache-on server. Per turn the `generated_ids` in the
   server log must be identical. This unit changes where state comes from,
   not arithmetic, so a near-tie pass is not enough.
2. **Reported position.** `cached_tokens` is 0 for turn 1 and
   `floor((previous prompt_tokens - 1) / chunk) * chunk` for turns 2 and 3.
3. **First text.** Turns 2 and 3 on the cache-on server against the cache-off
   server (about 9 s serial, about 5 s with `--pp-overlap-prefill` for a
   9,000-token prompt). Record the `prefill tokens = prompt_tokens -
   cached_tokens` beside each time.
4. **Cost of a miss.** Turn 1 first text with the cache on against off, with
   and without `--pp-overlap-prefill`.
5. **Repeat with** `--pp-pipeline-mtp`, with `--pp-overlap-prefill`, and with
   `--pp-peer off`.
6. **Fork at admission under load.** Keep one long request decoding (so a
   pipelined group is staged), send turn 2 of the conversation, and compare
   its ids with item 1.
7. **Slot index.** Send a short and a long request together so that the
   short one finishes first and the long one's copy lands in slot 0. When
   both are done, send a solo request and compare its ids with the same
   request on a fresh cache-off server. A difference means replies depend on
   the slot index, and the cache then changes solo replies after concurrent
   load.
8. **Thinking on.** A three-turn conversation with thinking on for every
   turn (`reasoning_effort: "high"`), each reply sent back with its
   `reasoning_content`: `cached_tokens` follows item 2 for turns 2 and 3,
   and the ids are identical to the cache-off server's. The same
   conversation with turn 2 sent with thinking off reports
   `cached_tokens: 0` for turn 2.
9. **Ordinary serving.** `tools/bench_suite.py` c1 and c8 and the reset check
   with the cache on and off. The bench resends fixed prompts, so hits are
   expected and prefill time falls; compare decode throughput, and report
   the hit count from the periodic log line. `bench_suite.py` divides
   `prompt_tokens` by the first-text time and does not read `cached_tokens`,
   so its `prefill_tokens_per_second` overstates prefill speed on a hit.
10. **Memory.** `nvidia-smi` used memory with the cache on equals the
    cache-off figure: entries live in slots that are already allocated.
