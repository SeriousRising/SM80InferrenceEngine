# Lookup-draft shadow measurement (`--lookup-shadow`, Unit PPPP)

Agent replies copy a lot from their context: file contents, quoted code, tool arguments. A lookup draft uses that: when the last few tokens of the sequence also occur earlier in prompt + reply, draft the tokens that followed there. Before building it, this unit measures on real traffic how often such a draft exists and how much of it the reply then really produces. The lookup draft is never used. Replies, tokens and device launches are the same with the flag on and off.

Not run on live traffic yet.

## What is measured

`sm80-serve --max-batch N --mtp K --lookup-shadow` (ignored, with a notice, without batched MTP). Off, the default, builds nothing and prints nothing.

Per request the scheduler keeps the token sequence (the whole prompt, also on a prefix-cache hit or a start-group fork, then every reply token as it is emitted) and a hash map from each 4 consecutive tokens to the position just after their most recent occurrence. It is built at the request's first MTP round and its build time is logged with the request.

At each MTP round of the request, with the sequence at length `p` (before that round's tokens):

1. Look up the last 4 tokens. A hit is an earlier occurrence, checked token by token; the last 4 tokens themselves are never a hit. The most recent occurrence wins.
2. Match length `L`: how many tokens are equal going backwards from the hit and from the end of the sequence, capped at 64. A hit has `L >= 4`.
3. Lookup draft: up to 8 tokens that followed the earlier occurrence. It ends where the sequence ended at that round, so a hit close to the end gives fewer than 8.
4. Later, when the reply has 8 tokens from `p` on, or when the request ends (then against the tokens there are): `a4` is the length of the common prefix of the first 4 draft tokens with the reply, `a8` the same for 8.
5. The MTP draft's score for the round is its accepted count as the backend reported it, before the scheduler cuts the round at `max_tokens` or an end token.

Rounds are counted in four buckets by `L`: unmatched, 4 to 7, 8 to 15, 16 and over.

## The line

One line on stderr when a request ends: finished, cancelled, or still running when a failed step or a shutdown drops the engine. A request that never ran an MTP round prints nothing.

```
sm80-serve lookup-shadow: prompt_tokens=41250 reply_tokens=612 index_ms=0.731 rounds=240 unmatched=(150,214) l4=(30,41,62,81) l8=(22,35,70,118) l16=(38,71,150,296)
```

- `reply_tokens`: reply tokens emitted, the first one (from prefill) included.
- `index_ms`: time to build the index from the prompt, on the engine thread.
- `rounds`: MTP rounds of the request; the four buckets add up to it.
- `unmatched=(rounds,mtp)`: rounds with no hit, and the MTP drafts accepted over them.
- `l4`, `l8`, `l16` `=(rounds,mtp,a4,a8)`: rounds with `L` in 4-7, 8-15, 16 and over; the MTP drafts accepted over them; the sums of `a4` and of `a8`.

## The report

```bash
python3 tools/lookup_shadow_report.py SERVER.log [MORE.log ...]
python3 tools/lookup_shadow_report.py --self-check
```

It sums the lines, overall and by prompt size (under 20,000 tokens, 20,000 to 100,000, over 100,000), and prints for each group:

- the share of rounds in each bucket, with the mean MTP accepted count and the mean `a4` and `a8` of that bucket;
- `MTP alone`: mean accepted drafts per round as served (a round emits one token more than it accepts);
- for thresholds 4, 8 and 16, the hybrid "use the lookup draft when `L >= T`, else the MTP draft": mean accepted per round with the lookup rounds at draft width 4 (`a4`) and at width 8 (`a8`).

Reading it: a hybrid row above `MTP alone` is the gain a lookup draft could give at that threshold. Compare a bucket's `a4` with its own MTP accepted count to see whether the lookup draft beats the drafter where it matches; a low threshold that pulls the hybrid below a higher one means short matches are worse than the MTP draft.

## Known bias and limits

- **Round boundaries are the MTP run's.** Each round is scored at the position where an MTP round really started. A real hybrid that accepts more tokens in a round starts its next round later, so it would run fewer rounds and look up at other positions. The per-round means are an estimate of the gain, not a tok/s forecast.
- **Width 8 is not free.** `a8` assumes an 8-wide verify. Today's rounds verify 4 drafts; the report does not price the wider step.
- **The draft does not wrap.** An occurrence that overlaps the end of the sequence (a short repeating pattern) gives a draft of fewer than 8 tokens, although a copy that continues into its own output could go on. Repetition is undercounted.
- **Only the request's own sequence.** No index across requests, and tokens the tokenizer splits differently in two places do not match.
- **A hash collision is a miss.** The 4 tokens are hashed to 64 bits and the map keeps one position per hash, so a colliding later n-gram hides an earlier one. Not expected to be visible in the totals.
- **A drained round of a cancelled request is not counted** (its tokens are discarded with the request).

## Cost (estimate; measured only on a desktop CPU, a Ryzen 7 9800X3D, release build)

- Index build, once per request, on the engine thread: 0.29 ms for a 20,000-token prompt, 1.4 ms for 100,000, 4.7 ms for 262,000. Expect a few times that on VM131's CPU.
- Per round: one hash lookup, a backwards compare of up to 64 tokens, and one map insert per emitted token; about 0.1 microsecond in the same test. The map grows with the reply, so a long reply pays an occasional rehash (milliseconds at a 262k-token sequence).
- Memory per request: 4 bytes per token for the sequence and about 16 to 32 bytes per token for the map (up to about 10 MiB at 262,144 tokens).

## Tests

- `serve::lookup_shadow`: most recent earlier occurrence; the suffix never matches itself; a forced hash collision is a miss; match length and its cap; extension by emitted tokens; a draft shorter than 8 near the end.
- `serve::engine`: `lookup_shadow_totals_match_a_hand_scored_stream` (two scripted requests, one cancelled mid-reply, one round resolved at request end with 4 truth tokens, identical events with the flag off) and `lookup_shadow_leaves_replies_and_rounds_unchanged` (whole runs on the fake backend, serial and pipelined).
- `tests/test_lookup_shadow_report.py` runs the report tool's self-check.
