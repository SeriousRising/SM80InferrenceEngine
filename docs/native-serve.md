# Native OpenAI-compatible serving (`sm80-serve`, Unit CCC)

The native server has been measured on both VM131 GPUs. The dated
[results](../STATUS.md) identify the build, workload and features exercised.
Use the [execution handoff](execution.md) before running the device gates below.

`sm80-serve` loads the native two-rank engine once (the exact
`sm80-generate` load path: ranks, MTP drafter, draft head/vocab, peer PP
payload) and serves it over the same OpenAI-compatible HTTP API the
retained vLLM server exposes, so milestone 4's `sm80-frontend` (Bend
admission + Rust runtime) can front the native engine instead of vLLM,
and `tools/bench_suite.py` can measure both end to end identically.

## API surface

| Route | Behavior |
|---|---|
| `GET /health` | `{"status":"ok","busy":bool,"inflight":n}` once the engine is loaded; **503** `{"status":"engine_dead",...}` after a fatal engine error (below) |
| `GET /v1/models` | one model, id from `--model` (default `qwen3.8-flash-next`); with `--max-batch` > 1 it also carries `"capabilities": {"synchronized_start": true}` |
| `POST /v1/chat/completions` | chat template via the checkpoint tokenizer; streaming SSE or one JSON body; `usage` always set |
| `POST /tokenize` | `--max-batch` > 1 only (404 otherwise): the chat request's rendered prompt as token ids (below) |
| anything else | 404 JSON error |

Request fields honored: `model` (must match the served id when present),
`messages` (string content or text parts; all roles pass to the template;
tool history as described under Tools below), `tools` and `tool_choice`
(Tools below), `max_tokens` / `max_completion_tokens` (the latter wins; default
`--default-max-tokens`, 256), `stream`, `stream_options.include_usage`,
`chat_template_kwargs` and `reasoning_effort` (Thinking below; thinking
is off unless the request or `--thinking on` turns it on — matching
`sm80-generate`).
Generation stops on the checkpoint EOS ids (union of `config.json` and
`generation_config.json`) and on a generated `<|im_start|>` (Unit RRRR):
`finish_reason` is `"stop"`, else `"length"` at the cap. A generated
`<|im_start|>` is the model opening a made-up next turn, so it ends the
reply like an EOS. Its id is read from `tokenizer_config.json` in
`--checkpoint-dir` (the `added_tokens_decoder` entry whose `content` is
`<|im_start|>`; 248045 for this checkpoint, so the server prints
`eos token ids: [248044, 248046, 248045]`). Without that file or that
entry the set is the EOS ids alone. `--eos-id N` replaces the whole set
with `N` and adds nothing. `usage` counts templated prompt tokens and
every generated token including the terminating one, which renders no text.
`usage.prompt_tokens_details.cached_tokens` is the number of prompt tokens
a retained prefix supplied (`--prefix-cache`, below), 0 otherwise.
`max_tokens` is a cap, not a demand: when prompt + `max_tokens` + MTP
drafts (K, or max(K, 2K - 2) under `--max-batch` > 1) would pass
`--max-context`, the cap is lowered to the room the prompt leaves and
the reply ends with `finish_reason: "length"` there. Agent harnesses
send 32768 or 65536 on every request, so this is the normal case for
them. A value above `--max-context` itself (including huge values like
`2^64-1`) is lowered to the context at parse time, before allocation.
A prompt that leaves no room for one token is a 400 before any
streaming starts, in OpenAI's form so gateways and harnesses recognise
it and compact the conversation (Unit RRRR), with `N` = the prompt's tokens
and `C` as described below the example:

```json
{"error": {"message": "This model's maximum context length is C tokens. However, your messages resulted in N tokens. Please reduce the length of the messages.",
           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
```

`C` is the room a prompt can use: `--max-context` less the positions MTP
reserves for drafts (`K` on the serial path, `max(K, 2K - 2)` on the batched
one; `/tokenize` still reports `--max-context` as `max_model_len`), so a refused prompt is never shorter than the limit the message names.
Every other 400 keeps `{"message", "type": "invalid_request_error", "code":
"invalid_request_error"}`, including the one the other members of a start
group get when a member is refused this way; theirs says only that the
member's prompt does not fit. `sm80-generate` shares the end set, so it
also stops on a generated `<|im_start|>`. `/tokenize` never refuses on
length. Requests that fit are unchanged. The response does not say that
the cap was lowered. Oversized bodies (>8 MiB) are 413.

**Sampling (Unit NNNN, `--max-batch` > 1).** A request with a
temperature above 0 is sampled; temperature 0 is greedy, as before. How
the tokens are drawn, why speculative decoding stays exact, and the GPU
check: `docs/sampling.md`.

| Field | Accepted values | When the request omits it |
|---|---|---|
| `temperature` | 0 or more; 0 is greedy | `--temperature` (default 0); the model card's value for the reply mode under `--model-card-sampling` |
| `top_p` | above 0, at most 1 | `--top-p` (default 1); the card's value under `--model-card-sampling` |
| `top_k` | an integer of -1 or more; -1 and 0 turn it off | `--top-k` (default 64); the card's value under `--model-card-sampling` |
| `seed` | an integer | a fresh seed per request |
| `presence_penalty`, `frequency_penalty` | -2 to 2 | 0; presence 1.5 on a non-thinking reply under `--model-card-sampling` |
| `repetition_penalty` | above 0, at most 100 | 1 |

- **`top_k` is at most 64.** The device hands the sampler the 64 largest
  logits of a row. A `top_k` above 64, or off, means 64, and `top_p`
  and the penalties work inside those 64 candidates.
- **Penalties count generated tokens only.** A token is penalized for
  its occurrences in the reply so far, reasoning included. Prompt
  tokens are not counted.
- **The same seed gives the same reply** for the same prompt and
  parameters, whatever else the server is running.
- **Server defaults.** With no sampling flag the server is greedy for
  every request that sends no temperature, so existing clients and
  bench scripts get the replies they got before. To serve the
  checkpoint's own `generation_config.json`, start with
  `--temperature 1.0 --top-k 20 --top-p 0.95`.
- **`--model-card-sampling`** (Unit VVVV, default off, needs
  `--max-batch` > 1) replaces those three flags: a request that omits a
  field takes the model card's value for its reply mode. Thinking:
  temperature 1.0, top_p 0.95, top_k 20, presence penalty 0.
  Non-thinking: 0.7, 0.8, 20, 1.5. A field the request sends wins, and
  its own `temperature: 0` is greedy. Not with `--temperature`,
  `--top-p`, `--top-k` or `--allow-nongreedy-as-greedy`. CPU checks
  only; `docs/sampling.md`.
- **Never silently greedy.** A value out of range is a 400. So is a
  request that ends at temperature 0 but itself sets a sampling value
  (`top_p` below 1, `top_k` of 1 or more, a penalty), and any
  `min_p` other than 0. With `--max-batch 1` the server cannot sample:
  a request with a temperature above 0 is a 400 there, and
  `--temperature` above 0 is refused at startup.
- **`--allow-nongreedy-as-greedy`** keeps its meaning: every sampling
  field is accepted unchecked and the reply is decoded greedily. It
  overrides `--temperature`. Use it for A/B runs against sampling.
- **`--draft-sampling`** (Unit SSSS, default off, only with
  `--max-batch` > 1 and `--mtp K`; ignored with a notice otherwise): a
  sampled request's MTP drafts are drawn from the drafter's own
  distribution and verified with the speculative-sampling rule, so more
  of them can be accepted. The reply keeps the target's distribution.
  A seeded reply with the flag on is not the flag-off reply for the
  same seed; greedy requests are unaffected. Not measured on the GPUs
  yet. Rule, proof and GPU steps: `docs/sampling.md`.

`n > 1`, `stop`, `logprobs`, `response_format`, and a `tool_choice` of
`"required"` or a named function are 400s too (unsupported, not
ignored). An unknown `reasoning_effort` value is a 400 as well. Unknown
fields (`store`, ...) are ignored, as other OpenAI servers do.

Streaming emits OpenAI chunks: a role chunk, one chunk per nonempty text
delta, a finish chunk, an optional usage chunk (`choices: []`, only with
`stream_options.include_usage`), then `data: [DONE]`. This is the exact
shape `tools/bench_chat.py` consumes (verified against `--mock-engine`
locally: `first_generated_text_seconds`, usage, finish reason all land).

### Tools (Unit KKKK)

Hermes and the DeepSeek harness call the server with native `tools` and
read `tool_calls` back. The checkpoint's chat template does the model
side: it renders `tools` into the system block and teaches the reply
format

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

**Request.**

- `tools`: a list of `{"type": "function", "function": {"name",
  "description"?, "parameters"?}}`, passed to the template as sent.
  `[]` and `null` mean no tools.
- `tool_choice`: absent, `null` and `"auto"` are the same. `"none"`
  renders the prompt without the tools and answers as a request without
  tools. `"required"` and a named function are a 400: greedy decoding
  cannot force a call.
- Assistant messages may have `content: null`, `tool_calls` and
  `reasoning_content`; `role: "tool"` messages carry `tool_call_id` and
  string content; `name` passes through. Each tool call's
  `function.arguments` is the usual JSON text of an object (an object
  itself is accepted too, and `""` or `null` mean `{}`); it reaches the
  template as an object. Text that is not a JSON object is a 400 that
  names the message, e.g. `messages[2].tool_calls: arguments of
  "get_weather" must be a JSON object`.
- `/tokenize` takes the same fields, so its count is the chat
  endpoint's prompt.

**Reply.** Only a request that declared tools has its reply parsed.
Each well-formed `<tool_call>` block becomes one tool call, with
`finish_reason: "tool_calls"` when there is at least one (otherwise
`stop` or `length` as before). Non-streaming, `message.tool_calls`
holds them and `message.content` the text outside the blocks, `null`
when there is none. Streaming, each call is one `delta.tool_calls`
entry with `index`, `id`, `type: "function"`, `function.name` and
`function.arguments` complete, sent when its block closes. Ids are
`call_<created>_<request>_<index>`.

A block is opened and closed by the `<tool_call>` and `</tool_call>`
tokens, never by the same strings written as plain text (Unit UUUU; see
"Reply tags are tokens" under Design notes). A model that quotes a whole
block in its answer, for example while reading a chat template, makes no
call and the quote is delivered as content.

- Each `<parameter=ARG>` value is typed from that property's schema in
  the named tool's `parameters`. Three things are read from it: `type`
  (a name or a list of names), `enum` (the JSON types of its members)
  and every `anyOf` / `oneOf` branch, read the same way. When these
  allow a string, the value stays the raw text unless it is JSON of
  another type they declare: with `"type": ["string", "null"]` or
  `anyOf: [{"type": "string"}, {"type": "null"}]` (an `Optional[str]`),
  `123` and `{"a":1}` are strings and `null` is null. When they do not
  allow a string, or declare nothing, the value is parsed as JSON and
  stays the raw text when it does not parse. Not read: `$ref`, `allOf`,
  `const`, `format`. So a bare `$ref` property, an undeclared property
  and an undeclared function all get "JSON when it parses", and a
  `$ref` branch next to a string branch adds no type (an object written
  for it stays text). `function.arguments` is always JSON text of an
  object.
- While streaming, nothing of an open block reaches `delta.content`.
  Text is not held back for a tag that might follow: a tag token arrives
  whole. A block the reply ends inside (for example at the
  `max_tokens` cap) is delivered as content at that point. Of a closed
  block that does not parse, only the `<tool_call>` tag is content and
  the text after it is read again, so a `<tool_call>` mentioned in
  prose, or written twice, does not hide the call that follows. No
  generated text is lost either way. Whitespace that only separates a
  block from the start of the reply, from another block or from the end
  is dropped.
- A reply cut by `max_tokens` after at least one complete call keeps
  `finish_reason: "tool_calls"`, not `length`: the harnesses act on the
  calls. The text of the block it was cut inside arrives as content,
  after the calls.
- A function name the request did not declare is still returned as a
  call; the client decides what to do with it.
- A value ends at the first `</parameter>` that is followed by another
  parameter or by the end of the function, and a block ends at the
  first `</tool_call>` token that follows `</function>` (whitespace
  between them allowed), so a value may contain `</parameter>`,
  `</tool_call>` or angle brackets. A value that quotes the end of this
  format as plain text, `</function>` then `</tool_call>`, no longer
  ends the block. What remains ambiguous is a value that holds
  `</function>` followed by the `</tool_call>` token itself: it ends the
  block there, which then comes out as a shorter call (when
  `</parameter>` came just before) or as content.

A round trip (`--mock-engine` cannot show this; the model writes the
block):

```bash
curl -s http://127.0.0.1:18431/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen3.8-flash-next","temperature":0,"max_tokens":32768,
  "messages":[{"role":"user","content":"Weather in Paris?"}],
  "tools":[{"type":"function","function":{"name":"get_weather",
    "description":"Weather for a city","parameters":{"type":"object",
    "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
    "required":["city"]}}}]}'
# -> "message": {"role":"assistant","content":null,"tool_calls":[
#      {"id":"call_1762992000_7_0","type":"function","function":
#       {"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
#    "finish_reason":"tool_calls"

# The client runs the tool and sends the call and its result back:
curl -s http://127.0.0.1:18431/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen3.8-flash-next","temperature":0,"max_tokens":32768,
  "messages":[{"role":"user","content":"Weather in Paris?"},
    {"role":"assistant","content":null,"tool_calls":[
      {"id":"call_1762992000_7_0","type":"function","function":
       {"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
    {"role":"tool","tool_call_id":"call_1762992000_7_0","content":"sunny, 21 C"}],
  "tools":[ ...the same list... ]}'
# -> "message": {"role":"assistant","content":"It is sunny in Paris, 21 C."},
#    "finish_reason":"stop"
```

The same first request with `"stream": true` sends, after the role
chunk:

```text
data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1762992000_7_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
data: {...,"choices":[],"usage":{...}}          (with stream_options.include_usage)
data: [DONE]
```

Not done: object keys in `tools` and in history `arguments` reach the
template in alphabetical order, because `serde_json` is built without
`preserve_order`. A harness that sends sampling fields needs
`--max-batch` above 1, or `--allow-nongreedy-as-greedy`.

### Thinking and `reasoning_content` (Unit MMMM)

Whether a request thinks is decided per request, by the first of these
that applies:

1. `chat_template_kwargs.enable_thinking`, `true` or `false` (anything
   else but `null` is a 400).
2. Top-level `reasoning_effort` turns thinking on for `"low"`, `"medium"`,
   `"high"`, `"xhigh"` and `"max"`. The values `"none"`, `"off"`,
   `"minimal"` and `"disabled"` turn it off. When this field decides
   whether to think, an unrecognized non-null value returns HTTP 400.
3. Without a top-level effort, `chat_template_kwargs.reasoning_effort`
   turns thinking on for a supported thinking level and off for `"off"`.
4. The server default, `--thinking on|off`. The default is `off`, so a
   server started without the flag answers a request that sends neither
   field exactly as it did before this unit.

The decision reaches the chat template as `enable_thinking`, on the
chat endpoint and on `/tokenize` alike, so `/tokenize` counts the prompt
the chat request runs.

With thinking on, an explicit `chat_template_kwargs.reasoning_effort`
takes precedence over the [top-level mapping](../runtime/src/serve/openai.rs).
The server rejects a null or unknown nested level with HTTP 400.
The model's chat template determines which levels it can render.

| Top-level `reasoning_effort` | Qwen3.8 template | Qwen4 template |
|---|---|---|
| `"low"` | `low` | `low` |
| `"medium"` | `medium` | Unsupported by the Qwen4 template |
| `"high"`, `"xhigh"`, `"max"` | `xhigh` | `xhigh` |
| Both levels omitted, thinking enabled | `xhigh` | `high` |

To request Qwen4's native `high` level even if the client sends top-level
`"reasoning_effort": "high"`, include this field in the request body.

```json
{
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high"
  }
}
```

Effort changes the prompt. It does not limit the number of reasoning tokens.
Use top-level `thinking_budget` to cap them per turn, or
`thinking_answer_reserve` to reserve space for the final answer.
Keep `max_tokens` large enough for both phases and the closing token.
The [Qwen4 text V7 comparison](qwen4-reasoning.md) tested the
[native high profile with a 4,096-token budget](../profiles/qwen4-35b-reasoning.json).

The level is part of the system block, which is the start of the
prompt the prefix cache matches on. A conversation should keep one
level for all its turns: a turn sent at another level misses the cache
(docs/prefix-cache.md, What misses).

With thinking on, the Qwen3.8 prompt ends with `<think>\n`. The
Qwen4 prompt ends with `<think>` without a trailing newline. The server
splits the reply at the first `</think>` token. A literal `</think>`
quoted as plain text in the reasoning stays in
`reasoning_content`, and in the answer it stays in `content`.

- The reasoning is `message.reasoning_content`, and when streaming it
  arrives as `delta.reasoning_content` chunks, as it is generated,
  before any `content` or `tool_calls` chunk. The newline before
  `</think>` and the two after it are the template's and belong to
  neither part; the model's own blank lines are kept. A newline that
  could still be the one before the tag is held back until the next
  text arrives.
- The answer is `content`, as without thinking. Tool calls are looked
  for in the answer only: a `<tool_call>` block written inside the
  reasoning stays reasoning text.
- A reply that ends before `</think>` (the `max_tokens` cap, or a model
  that never closes it) is all reasoning: `content` is `""` and
  `finish_reason` is what the engine reported.
- A reply that starts with `</think>` has no `reasoning_content` field.
- `usage.completion_tokens_details.reasoning_tokens` counts the
  generated tokens up to and including the `</think>` token, or every
  generated token when the reasoning never closed.
  It is counted from the token ids, never estimated, and is absent with
  thinking off.

A request with thinking off is answered byte for byte as before: no
`reasoning_content`, no `completion_tokens_details`, and a `</think>`
in its reply, token or plain text, is ordinary text.

```bash
curl -s http://127.0.0.1:18431/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen3.8-flash-next","temperature":0,"max_tokens":32768,
  "reasoning_effort":"high",
  "messages":[{"role":"user","content":"What is 2 + 2?"}]}'
# -> "message": {"role":"assistant","content":"It is 4.",
#      "reasoning_content":"Two plus two."},
#    "finish_reason":"stop",
#    "usage": {...,"completion_tokens_details":{"reasoning_tokens":6}}
```

Streamed, after the role chunk:

```text
data: {...,"choices":[{"index":0,"delta":{"reasoning_content":"Two plus"},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{"reasoning_content":" two."},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{"content":"It is 4."},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
```

A client should send each assistant turn back with its
`reasoning_content`. The template renders it into the history, and the
prefix cache then matches the whole previous prompt (Prefix cache
below).

### Start groups and `/tokenize` (`--max-batch` > 1, Unit FFFF)

A client that sends N requests sharing a long prompt prefix can have the
prefix prefilled once and all N start decoding together. The wire format
is the one the qwen-parallel-lab client uses (docs/tensorfold-port.md).

`POST /tokenize` takes a chat-completions body (`messages`,
`chat_template_kwargs`; other chat fields are validated the same way and
otherwise unused) and answers

```json
{"count": 4, "max_model_len": 4096, "tokens": [257, 97, 98, 99]}
```

`tokens` are the ids `/v1/chat/completions` would prefill for that body,
generation prompt included (`add_generation_prompt` is ignored),
`max_model_len` is `--max-context`. `max_tokens` is not applied here (a
chat request lowers it to the room the prompt leaves). `tools` and tool
history are rendered exactly as the chat endpoint renders them. Chat
and `/tokenize` share the `--max-batch + --max-queued` admission limit.
At capacity, both return 429 with `Retry-After: 1`. One prompt helper
encodes requests in arrival order while the engine continues to step
active generations. The server answers `/tokenize` as soon as its
encode completes, regardless of engine slot availability.

Two optional chat-completions fields:

- `start_group: {"id": string, "count": int, "index": int}`: this request
  is member `index` (0-based) of a group of `count` requests named `id`.
- `shared_prefixes: [int]`: token positions up to which the group's
  prompts may be shared. Only read on grouped requests.

Rules:

- Members wait in the server until all `count` have arrived. A group
  still incomplete 10 s after its first member fails every waiting
  member with a 400 (`start group "id" timed out: 2 of 3 members ...`).
  The deadline runs even while the prompt helper is busy.
- A member whose prompt fails encoding or exceeds the context limit
  gets its own HTTP error. The server fails its waiting peers before
  sending streaming headers, using the same status and a group error
  message (`start group "id" failed: member 1 was rejected: ...`).
  A later member with the same id starts a new group.
- Once every member arrives, the group holds its first member's
  place in the queue. The server admits the whole group when every
  prompt is ready and `count` slots are free. The 10 s group deadline
  applies only to member arrival.
- A waiting group, complete or not, fails once one member's client is
  gone (400, `a start group member disconnected before the group
  started`). A disconnect wakes the scheduler even if it is idle
  and the helper is busy. The group leaves the queue and frees its
  admission capacity. Use a fresh id for each attempt so a member
  that arrives late from a failed attempt cannot join a retry.
- The shared prefix is the deepest `shared_prefixes` value, clamped to
  the longest common token prefix of the members, kept at least one
  token short of that prefix, and rounded down to a multiple of
  `--prefill-chunk`. With no hint, or a result of 0, nothing is shared:
  the members prefill separately and still start decode together.
  Clients that want to share every eligible row can send the server's
  context limit as their hint. For a 262,144-token server, send
  `"shared_prefixes": [262144]` on each group member. The scheduler checks
  the rendered token IDs of every member before it chooses the fork.
  `tools/bench_branches.py --group --shared-prefix-limit 262144` exercises
  this path and skips the preparatory `/tokenize` calls. Its output records
  the requested limit. To measure the exact shared-token count on the
  client, use the benchmark's default `--group` mode.
- Members are admitted in index order whatever their arrival order, so a group is reproducible run to run. The lowest index prefills the shared prefix in its slot;
  the other members' slots are copies of it, and each member then
  prefills only its own tail, ahead of requests admitted after the
  group.
- No member decodes until every member has finished prefill. Each
  member's first token is held until then, so all first tokens leave in
  the same scheduler step. Other requests keep decoding meanwhile.
- Until that step, a member that disconnects takes the whole group
  with it: the others end with the same 400 as a waiting group. A slot
  that cannot be forked ends every member with a 500 (`the start group
  failed before its first decode round ...`). Both are an SSE error
  event on a streaming request. After that step, members are ordinary
  independent requests.
- Each member's text and `usage` equal the same request sent alone.

400s: a malformed `start_group` or `shared_prefixes`; `count` above
`--max-batch` (so every grouped request with `count` > 1 is a 400 on a
serial server); an `index` already taken in its group; a `count` that
differs from the group's first member. The last two reject only the
offending request; the group keeps waiting.

`tools/bench_branches.py --group` drives this flow.

### Prompt-prefix cache (`--max-batch` > 1, `--prefix-cache K`, Unit JJJJ)

A harness that resends its whole conversation every turn needs no client
change. With `--prefix-cache K` the server keeps the state of up to `K`
prompt prefixes. For an ungrouped request it normally saves the last multiple
of `--prefill-chunk` that leaves a prompt token after it. A later ungrouped
request whose prompt starts with an entry's tokens, one token past its
position included, is forked from it and prefills only the rest.
`cached_tokens` in `usage` and in the per-request log line is that position.

- Each entry holds an executor slot: `--max-batch` + `--prefix-cache` must
  be at most `--slots` (default 16, docs/slots.md), checked at startup.
  Default 0 is off and changes nothing.
- The least recently used entry goes first, except that a conversation's
  deeper copy replaces its own shallower entry when the cache is full.
- On a miss, the scheduler finds the deepest common chunk boundary with an
  ordinary retained key, including one shared lookahead token. It keeps a
  learned cut across sibling prompts until a turn passes the deeper leaf.
- With `--group-prefix-cache`, a synchronized group can save a shared
  prefix at its fork and reuse a compatible snapshot from an earlier
  group or ordinary request. Each member reports the previously cached
  token count in usage. The first group to compute a prefix reports zero
  cached tokens for that work. Without this flag the cache serves
  ungrouped requests only.
- Thinking does not stop the cache from hitting, as long as a
  conversation keeps it on, or keeps it off, for every turn: the
  previous prompt is a token prefix of the next one when the history
  carries `reasoning_content`, and all but its last token when it does
  not. A conversation that switches between on and off changes the
  system block near the start of the prompt, and that turn misses.

See the [prefix-cache guide](prefix-cache.md) for snapshot capacity,
lookahead matching and the measured effects on serving.

### Lookup-draft shadow measurement (`--lookup-shadow`, Unit PPPP)

Diagnostic, default off, only with `--max-batch` > 1 and `--mtp K`. At
each MTP round the server works out the draft a lookup in the request's
own prompt and reply would have given, scores it against the tokens the
reply then produced, and prints one `sm80-serve lookup-shadow:` line
when the request ends. The draft is never used: replies and device
launches are unchanged. Line format, the report tool
(`tools/lookup_shadow_report.py`) and the bias of the numbers:
`docs/lookup-shadow.md`. Not yet run on live traffic.

### Tool-call header newline (`--max-batch` > 1, `--tool-call-header-newline`, Unit WWWW)

With `--tool-call-header-newline`, the token after a tool call's
`<function=NAME>` is the newline, whatever the model chose. Default off.
The server refuses the flag without `--max-batch` 2 or more.

**Why.** The saved production logs hold 4,712 tool-call blocks (counted
2026-11-16). Every block opens with the same tokens: `<tool_call>` (id
248058), `\n` (198), `<` (27), `function` (1628), the name tokens (the
first starts with `=`), then `>` (29). In 4,706 blocks the next tokens
are `\n<parameter` or `\n</function`. In the other 6 the model skips
the newline and writes `<` directly after the `>`. Four of those 6 went
on to text such as `<function=bash><arg>`, which does not parse, so the
harness received text instead of a call. The fault occurs under greedy
decoding and under sampling. It is one missing token, and the flag
supplies it.

**The rule.** `forced_next` in `runtime/src/serve/tool_calls.rs` is a
pure function of the end of a reply. It returns the newline when the
reply ends in exactly these tokens: `<tool_call>`, `\n`, `<`,
`function`, 1 to 16 name tokens none of which is `\n`, `<` or `>`, and
`>`. It returns nothing for every other ending, so nothing else in a
reply is constrained. Two limits follow from the wording:

- `<tool_call>` must be the token. The same text written in ordinary
  tokens, as in a quoted block, does not match.
- Only reply tokens count. A prompt that ends in a header forces
  nothing.

**How a step applies it.** The scheduler keeps each request's reply.
Before a step it works out which rows of the step are forced: row `r`
yields the token after the reply and the first `r` drafts. The backend
sets a forced row's token before it accepts drafts (`forced_accept` in
`runtime/src/executor/mtp.rs`), on the two-rank generator and in the
mock alike. The result is the same in every mode (greedy, sampled,
`--draft-sampling`, serial and pipelined MTP, plain decode steps):

- The forced row emits the newline.
- A draft at that row is accepted only if it is the newline.
- The rows behind an accepted draft count as they always do.

A sampled request still draws its random numbers for a forced row, and
the draw is discarded. Each number is a function of the seed, the token
position and the stream, so no other row's draw moves. A reply in which
the model writes the newline itself is the same reply with the flag on
and off, sampled tokens included.

**Token ids.** The server reads the five ids at start through the
helper's `token_ids` op: `<tool_call>` from the added vocabulary, and
`\n`, `<`, `function` and `>` each encoded as plain text. Each text
must encode to exactly one id and the five ids must differ. If not, the
rule stays off and the server prints one line with the reason. With the
rule on, the server prints the five ids. Without the flag the helper is
not asked.

**Log.** Each replaced token prints one line. `request` is the worker's
request counter and `reply token` is the token's index in that
request's `generated_ids`:

```text
sm80-serve: tool-call header newline: request 7, reply token 12: the model wrote token 27 after <function=NAME>, replaced by the newline (3 since start)
```

**Limits.**

- Batched path only. The solo path (`--max-batch 1`) and
  `sm80-generate` are unchanged.
- The rule supplies the newline after the header and nothing else. A
  block that is malformed in another place still does not parse.
- A function name of more than 16 tokens is not matched. In the 4,712 logged blocks a name is 1 to 4 tokens.
- With `--draft-sampling`, the draw a token gets depends on the round
  it falls in. After a replaced token, the rest of a sampled reply can
  differ from the tokens the flag-off server drew at the same
  positions.
- Checked on CPU only: the mock engine, the two-rank backend on the
  fake CUDA driver, and fake tokenizers. Not run on a GPU. This code
  has not yet read the five ids from the real tokenizer. The first
  start with the flag must print `<tool_call> 248058, newline 198,
  < 27, function 1628, > 29`.

### Thinking budget and answer reserve (`--thinking-budget N`, `--thinking-answer-reserve R`, per-request overrides)

With `--thinking-budget N`, a thinking reply that has `N` reply tokens
and no `</think>` token among them gets the `</think>` token as its
next token, whatever the model chose. After that token nothing is
constrained, and the model writes its answer. `N` is 1 or more. Default
off.

With `--thinking-answer-reserve R` (`R >= 1`, default off), the server
derives a per-request cap from each request's effective completion
budget `max_tokens` (already clamped via `fit_max_tokens` against
`max_context - prompt_tokens`, minus any MTP/DFlash2 context reserve):
`reserve_cap = max(1, max_tokens.saturating_sub(R + 1))`. Whenever
`max_tokens >= R + 2`, forcing `</think>` at reply index `reserve_cap`
leaves at least `R` answer tokens after `</think>` so long-prompt or
tight-budget agent turns still close reasoning and emit a final answer
or tool call instead of truncating inside `<think>`. When both an
explicit budget and an answer reserve are active, the scheduler applies
`min(explicit_budget, reserve_cap)`.

Both flags work on any batched server (`--max-batch` 2 or more) and on
single-slot DFlash2 servers (`--dflash2-package --max-batch 1`, which
run through `BatchedScheduler`). The server refuses both flags on the
non-DFlash2 solo path (`--max-batch 1`).

**Per-request API overrides.** `/v1/chat/completions` accepts optional
positive-integer fields `thinking_budget` and `thinking_answer_reserve`
(null or omitted inherits the server default; 0 or non-integer returns
HTTP 400). On batched and DFlash2 servers, per-request overrides work
even when `--thinking-budget` was not passed at startup (the server
resolves the tokenizer's `</think>` id best-effort). On a non-batched
`--max-batch 1` server, any chat completion request carrying
`thinking_budget` or `thinking_answer_reserve` is rejected with HTTP 400
(leaving the worker healthy). On a batched or DFlash2 server whose
tokenizer has no `</think>` token, any thinking request requiring a cap
is rejected with HTTP 400 without leaking a slot.

**Why.** Coding agents wait on this server for about 95% of a run's
wall time. On 1,351 logged agent requests, 83% of all generated tokens
are reasoning, the text before `</think>`. The tail is long: the median
reply has about 400 reasoning tokens, 5% of replies have more than
5,000, and the longest has 24,000. On long prompts or tight `max_tokens`
caps, unbounded thinking also exhausts the entire completion budget
before closing `</think>`, leaving an empty answer. `--thinking-budget`,
`--thinking-answer-reserve`, and the per-request fields bound reasoning
without any weight changes or training cost.

**The rule.** It applies to a request that thinks, as the HTTP layer
decided (see "Thinking and `reasoning_content`"). That decision reaches
the scheduler as a field of the submission (`GroupMember::thinking`),
together with `GroupMember::thinking_budget` and
`GroupMember::thinking_answer_reserve`.
The scheduler does not read the prompt for it. The scheduler keeps two
things per request: the count of reply tokens, and whether the
reasoning is still open. The reasoning is open until a reply token is
the `</think>` token. Prompt tokens are never counted and never close
it. Reply tokens are numbered from 0, and token 0 comes from the
prefill. When the reasoning is still open after `N` tokens, reply token
`N` is `</think>` (`budget_forced_row` in
`runtime/src/serve/engine.rs`). So a cut reply has exactly `N`
reasoning tokens.

A reply that closes its reasoning within the budget, including a reply
whose own token `N` is `</think>`, is the same reply as with the flag
off, sampled tokens included. So is every reply that does not think.

**How a step applies it.** The rule uses the forced rows of
`--tool-call-header-newline` above, with the same results in every mode
(greedy, sampled, `--draft-sampling`, serial and pipelined MTP, DFlash2
speculative verify, plain decode steps):

- Row `r` of a step yields reply token `count + r`. The row of token
  `N` is forced when no draft before it is `</think>`.
- The drafts before the forced row are verified as always. A draft at
  the forced row is accepted only if it is `</think>`. Any other draft
  there ends the round, and the rows behind it are unused.
- A forced token past `max_tokens` is not delivered, not counted and
  not logged. With `N` equal to `max_tokens` or more, the rule never
  shows.
- In a start group each member has its own count and effective budget.

Both rules can be on. If both would fix the same row, the `</think>`
stands (`forced_rows`).

**Token id.** The server reads the id of `</think>` at start from the
helper's added vocabulary (`token_ids`, as for `<tool_call>`). If either
`--thinking-budget` or `--thinking-answer-reserve` is set and the
tokenizer has no such token, the server does not start: a run that
asked for a guard must not serve unguarded. When neither CLI flag is
set, the server still resolves `</think>` best-effort so per-request
API overrides work out of the box.

**Log.** Each forced close prints one line. `request` is the worker's
request counter and `reply token` is the token's index in that
request's `generated_ids`, which equals the request's effective cap
`N`:

```text
sm80-serve: thinking budget: request 7, reply token 512: the model wrote token 1234 with its reasoning still open, replaced by </think> (3 since start)
```

A reply whose own token `N` is `</think>` prints no line.

**In the response.** A cut reply is split like any other. Its
`reasoning_content` is the first `N` tokens and `content` is what
follows the `</think>`. `reasoning_tokens` counts through the closing
token, as it does for a reply that closes itself, so a cut reply
reports `N + 1`. The finish reason and the request summary line are
unchanged, and no field is added.

**Limits.**

- Batched and DFlash2 paths only. The non-DFlash2 solo path
  (`--max-batch 1`) returns HTTP 400 if a request specifies
  `thinking_budget` or `thinking_answer_reserve` (and is otherwise
  unchanged); `sm80-generate` is unchanged.
- No automatic budget lookup by `reasoning_effort` (callers set
  `thinking_budget` and/or `thinking_answer_reserve` explicitly or via
  server defaults).
- The cut is abrupt. The reasoning can stop in the middle of a
  sentence, and the model is not told to wrap up.
- When `max_tokens < reserve + 2`, the earliest forced close is reply
  token 1 (after the prefill-emitted token 0), leaving
  `max_tokens.saturating_sub(2)` answer tokens.
- After a forced close the model can write `</think>` again by itself.
  Only the first closing token splits a reply, so a later one reaches
  the client as text in `content`.
- If the model's own token at the budget is the end token, it is
  replaced too and the reply goes on.
- A tool-call block the model opened inside its reasoning is cut like
  any other reasoning: the block's tail then reaches the client as text
  in `content`. Without the flag that call is lost as well (the whole
  block stays in the reasoning). In 1,367 logged agent replies no tool
  call came before the close.
- With `--draft-sampling`, the draw a token gets depends on the round
  it falls in. After a forced close, the rest of a sampled reply can
  differ from the tokens the flag-off server drew at the same
  positions.
- Checked on CPU only: the mock engine and the mock tokenizer. Not run
  on a GPU. This code has not yet read the `</think>` id from the real
  tokenizer.

## Design

- **One worker thread owns everything.** The executors are not `Send`
  (CUDA `Rc`/`RefCell` bookkeeping), so the engine is loaded on the
  worker thread by a factory (`serve::http::spawn_worker`) and never
  moves. The tokio/hyper front door parses and validates requests,
  then hands jobs to that thread over a channel.
- **Request slots and waiting capacity.** The server runs a single
  sequence by default. Set `--max-batch` above 1 for continuous
  batching. Up to `--max-queued` additional requests can wait
  (default 16). Once the limit is reached, the server returns 429 with
  `Retry-After: 1`. The frontend can apply an earlier limit through
  `--max-requests`. [Batched serving](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/batched-serving.md) · [Frontend admission](worker-contract.md)

  A batched scheduler pass releases the waiting place of a disconnected
  single request even when all engine slots are occupied. A disconnected
  member of a waiting start group still fails the group. When a running
  client disconnects, the batched worker cancels its slot before the next
  scheduler step. The serial worker checks for disconnects on committed
  batches and resets the engine for the next request.
- **Fatal engine errors stop the worker (dead-engine policy).** An
  executor error mid-step can leave a slot with an uncommitted step
  (`pending_step`), after which `reset()` → `release()` fails with
  `StepPending` forever — recovery in-process is not trusted. So: any
  engine `Err` during generation, or a worker-thread panic, marks the
  engine **dead**; that request gets its 500, the worker thread exits,
  `/health` returns **503 `engine_dead`**, and later chat requests get
  503. The process stays up only to report this; a supervisor (or the
  operator) must restart `sm80-serve`. Health never says `ok` for an
  engine that can only fail.
- **Shared setup, no forked flags.** `serve::engine::EngineConfig` owns
  every engine flag and `load_engine` owns construction (package load
  order, draft vocab/head, peer-payload probe and fallback logging).
  `sm80-generate` now parses through the same config and loads through
  the same function, keeping only its reporting loop; `sm80-serve` adds
  listen/model/queue flags on top. Each native worker owns the CUDA contexts
  until its executors finish. For Qwen, `--parallel-rank-load` loads rank 0
  alongside rank 1 and its drafter when the devices differ and startup
  autotuning is off. Both ranks load serially by default.
- **Prefill projection cache.** With `--marlin-dense-dequant-cublas`,
  `--prefill-dequant-cache-mib N` reserves up to N MiB per device for immutable
  BF16 projections. Rank 1 and its drafter share the allowance. The default
  of zero uses the existing dequantization scratch.
- **Configurable prefill chunks.** `--prefill-chunk N` is shared with
  `sm80-generate`, accepts 1..=80 and defaults to 5. Larger chunks are eager,
  use final-state-only GDN/PLE kernels and leave decode/MTP at five rows. See
  [docs/long-prefill.md](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/long-prefill.md) for numerics and the GPU gate.
- **Async detokenization in both modes (Units MMM + QQQ).** A dedicated
  detokenization thread owns a *second* tokenizer helper and all
  `decode` + event delivery. The batched engine thread forwards one
  token batch per request per scheduler step (Unit MMM; that was a
  measured 12 ms gap per round); the serial (`--max-batch 1`) engine
  thread forwards each committed batch from its emit callback and
  steps again immediately, aborting only on the disconnect flag or a
  detok notice (Unit QQQ). Both modes deliver decoded text without
  blocking the engine thread. Design and gates are in
  [docs/batched-serving.md](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/batched-serving.md) stages 5 and 8.
- **Prompt encoding.** In batched mode, a dedicated thread owns the
  first tokenizer helper. The scheduler keeps the backlog within the
  HTTP admission limit and sends one encode at a time. A disconnect
  or group expiry frees admission capacity while the current encode
  runs to completion or the helper times out. The scheduler validates
  prompt length before opening a chat stream. In serial mode, the
  engine thread encodes prompts before starting generation.
- **Quoted markers stay text (Unit OOOO).** Added-token strings inside request
  strings (message content, `reasoning_content`, tool-call names and
  arguments, tool results, `tools`) are tokenized as plain text, so a message
  that quotes `<|im_end|>` or `<think>` cannot forge a turn; control ids come
  only from the template. That includes `<tool_response>` in a user turn:
  tool results arrive as `role: "tool"` messages. `chat_template_kwargs`
  accepts only the variables the template reads (`enable_thinking`,
  `reasoning_effort`, `preserve_thinking`, `add_vision_id`); any other key
  is a 400. Check against the real
  tokenizer: `tools/check_content_markers.py --checkpoint-dir DIR`.
- **Reply tags are tokens (Unit UUUU).** `<think>`, `</think>`,
  `<tool_call>` and `</tool_call>` are single tokens (added tokens that
  are not flagged special, so a decode renders them as their text), and
  a model can also write the same strings out of ordinary tokens when
  it quotes them. The helper's `decode_marked` op tells the two apart
  for the server (`decode` stays plain text; the server asks for
  `decode_marked` once at start and refuses a helper from an older
  tree): each of the four tokens is written with its `<` replaced by
  U+FDD1, a Unicode noncharacter, and the splitters in `thinking.rs`
  and `tool_calls.rs` search for those marked forms only. Everything
  sent to the client (reasoning, content, tool-call names and values, a
  block that did not parse) is unmarked first, so a tag token that
  split nothing reads as its text. A U+FDD1 the model wrote itself is
  escaped by the helper as U+FDD2 `1`, and a U+FDD2 as U+FDD2 `2`: two
  characters, because a decode can yield any single character and a
  lone surrogate cannot cross the JSON line protocol. Both come back
  unchanged. The helper finds the four ids in the tokenizer by content
  and decodes the id list in runs around them. That gives the same text
  as one decode: the ByteLevel decoder joins the bytes of all tokens
  and decodes once, a tag is ASCII, and an ASCII byte is never part of
  a multi-byte sequence. A mark is one character and an escape comes
  from one decoded character, so a window or delta boundary cannot
  split either. The one-shot `--decode-ids` prints unmarked text.
  Check against the real tokenizer: `tools/check_content_markers.py
  --checkpoint-dir DIR`, cases `(e)`.
- **Tokenizer helpers.** `tools/tokenize_prompt.py
  --serve` (usually via `--tokenizer-command ../tools/tokenize_image.sh`,
  which passes `-i` to Docker in this mode) speaks JSON lines.
  `{"op":"encode_chat","messages":[...],"tools":[...],"chat_template_kwargs":...}` →
  `{"prompt_ids":[...]}`, `{"op":"encode_raw","text":"..."}` → `{"prompt_ids":[...]}`,
  `{"op":"decode_marked","ids":[...]}` → `{"text":...}` (see "Reply tags
  are tokens" above), and
  `{"op":"token_ids","added":"<tool_call>","plain":["\n","<"]}` →
  `{"added":248058,"plain":[[198],[27]]}`. The server uses token lookups
  for tool-call headers and thinking markers.
  Each worker normally starts its helper during engine startup.
  A dead helper is respawned once per failed call. Helper-level errors
  such as invalid template input surface as 400s without a respawn.
  Every helper call has a read deadline
  (`--tokenizer-timeout-secs`, default 30 s): on expiry the helper is
  killed and respawned, that request fails 500 (not 400), and an
  unrecoverable helper (respawn/second failure) is 503.
  Detokenization in `sm80-generate` was this helper's one-shot
  `--decode-ids` at the end of the run; serve needs it incrementally.
- **`--fast-native-tokenizer`** encodes supported Qwen3.8 ASCII text and chat
  in-process with a bounded BPE piece cache. The runtime verifies the tokenizer
  files and chat template before using the fast path. Unicode, literal control
  markers, tools, and chat fields outside the supported text-only format go
  through the Python helper. With `--fast-native-detokenizer` also active, the
  workers share one tokenizer file parse and each starts its helper on its first
  fallback. Both flags default off and use no VRAM.
- **Incremental detokenization.** Both serving modes forward committed
  batches to a detokenization thread. `WindowDetokenizer` decodes the
  trailing IDs on each batch. Once the window grows beyond 32 IDs, it
  tries to commit a segment and retain 16 trailing IDs. The segment
  must match the start of the window decode and end at a clean boundary.
  A failed prefix check keeps the IDs for the next batch.
  The worker tracks byte counts for the committed text and the text
  already sent. It emits the new suffix from the current window and
  holds back trailing replacement characters until more IDs arrive.
  At finish a full decode supplies the authoritative text and final
  delta. The per-request `detokenize_ms` measures tokenizer calls.
  A CPU fixture also measures the Rust work to deliver each delta.
  [Workstation measurements and repeat command](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-18-stream-deltas.json)
- **`--mock-engine`** swaps in a byte-level mock tokenizer (token id =
  byte, EOS 256) and a scripted engine, no GPU or checkpoint. It exists
  for CPU smoke tests of the wire shape (curl, bench harness, frontend);
  its text is not model output.

## Tests (CPU, in `cargo test`)

- `serve::openai`: parsing (greedy-nothink bench body, defaults,
  `max_completion_tokens` precedence, text parts), every sampling
  field with its range, the flag defaults, each sampling
  rejection and malformed body → 400, SSE framing, usage math, and
  `PrefixDetokenizer` across split 2- and 4-byte characters.
- `serve::tokenizer`: mock byte tokenizer split-UTF-8 behavior; the
  persistent client against a scripted fake helper (protocol, helper
  errors without respawn, one respawn after a crash, read-timeout
  kill+respawn against a hanging helper).
  `tests/test_tokenize_prompt.py` covers the Python side of `--serve`.
- `serve::engine` `prefix_cache_*`, `serve::http` `batched_prefix_cache_*`
  and `batched_engine_death_releases_retained_prefixes`: the prefix cache
  (list in `docs/prefix-cache.md`, CPU evidence).
- `serve::engine`: shared flag parsing/cross-checks, draft-vocab
  (incl. negative/non-integer id rejection) and EOS parsing (moved
  from `sm80-generate`'s tests), mock engine EOS/cap/abort/context
  behavior, checked-arithmetic validation, injected mid-step failure.
- `serve::http`: mock-engine end-to-end HTTP — non-streaming JSON +
  usage, `length` finish, streaming SSE byte-exact reassembly of
  `café 😀` with usage chunk and `[DONE]`, error statuses (400 sampling
  / context / tokenizer, 500 engine), health/models/404, queue-full
  429 + `Retry-After`, recovery after a mid-stream disconnect, huge
  `max_completion_tokens` (2^64-1) as a survivable 400, mid-step
  engine failure → 500 then `/health` 503 + chat 503 (dead-engine
  policy), 413 oversized bodies, and bounded-window detokenize
  exactness/total-decode bounds over split UTF-8. Batched async detok
  (Unit MMM): per-request routing/ordering over split UTF-8 direct
  against the detok thread, engine keeps stepping behind a blocked
  decode gate (`ControlledMockTokenizer`), slow-detok concurrent ==
  sequential text/usage, a decode error failing only its request, and
  detok drain + join on shutdown — see batched-serving.md stage 5.
  Serial async detok (Unit QQQ), same detok thread: engine keeps
  stepping behind the blocked gate (a second request is admitted
  while the first detokenizes), slow-detok streamed/final text and
  usage equal the synchronous `WindowDetokenizer` reference over split
  multi-byte UTF-8 incl. the held-back U+FFFD tail, disconnect frees
  the engine and the next reply is exact, a decode error fails only
  that request, a detok notice aborts a never-finishing engine, and
  an engine error stays fatal with its own message in the 500 body
  and the SSE error event after the queued deltas — see
  batched-serving.md stage 8.
- Start groups (Unit FFFF). `serve::engine`: each member's tokens equal
  its solo run for 2, 3 and 12 members across MTP, pipelined MTP and
  batched prefill; prefill rows equal the cut plus the tails on the
  solo chunk grid; one release step and one first decode round while
  another request keeps decoding; the cut rules; cancel before and
  after decode, fork failure, and all-or-nothing admission.
  `serve::http`: field 400s, `/tokenize`, the capability flag, group
  text and usage equal to sequential requests, a group waiting for its
  slots, the incomplete-group timeout and a failed group's errors.
  `executor`: `BatchedMtpBackend::fork` on the mock driver.
- Tools and the `max_tokens` clamp (Unit KKKK). `serve::tool_calls`:
  one and several calls, text before a call, values typed from the
  schema, values with newlines and angle brackets, undeclared functions,
  unclosed and malformed blocks, held text released, a mentioned or
  stuttered tag before a call, `</tool_call>` inside a value, nullable
  and union string schemas, a call followed by a cut-off block, and the
  same calls and content for a reply split at every byte, also over 300
  generated replies of text, blocks and stray tags. `serve::openai`: the
  harness request shape, `tools` / `tool_choice` forms, tool-history
  400s naming the message. `serve::http`, serial and batched, streaming
  and not: `tool_calls` with `finish_reason: "tool_calls"` and usage, a
  tool-result turn reaching the tokenizer with object arguments, a
  request without tools served as before, the 400s, `max_tokens` past
  the room clamped to it, and `/tokenize` ids equal to the chat
  request's. `tests/test_tokenize_prompt.py`: the helper passes `tools`
  and tool messages to `apply_chat_template`.
- Stop on `<|im_start|>` and the context error (Unit RRRR).
  `serve::engine`: the id is read from `tokenizer_config.json` by
  content, a missing file or entry and `--eos-id` leave the set alone,
  and the batched scheduler cuts a reply at a second end id with and
  without MTP. `serve::http`, serial and batched (plain and MTP),
  streaming and not: the reply ends at the token with `finish_reason:
  "stop"`, it is counted and renders no text, and an end set without it
  runs on as before; a prompt that fills the context gets the exact
  `context_length_exceeded` body, `/tokenize` still answers, one position
  of room still gets its one token, and another 400 keeps its shape.
- Tool-call header newline (Unit WWWW). `serve::tool_calls`:
  `forced_next` on the exact header, a quoted `<tool_call>`, a name of
  17 tokens, every other `>` in a block, and the header cut at each
  position; `HeaderIds::read` against tokenizers with a missing or
  split token. `executor::mtp`: `forced_accept` row by row.
  `serve::engine`, through the batched scheduler with a scripted mock
  model that writes `<` after the header: the newline is delivered and
  the block parses, in every scheduling mode, greedy and sampled, with
  the header ending on each row of a verify step, with a draft that is
  the newline and one that is not, and with drawn drafts; a reply that
  has the newline is identical with the flag on and off.
  `executor::tests::sampling`: forced rows on the two-rank backend
  (fake CUDA driver), serial and pipelined, the commit on both ranks,
  the drafter's absorb, and a sampled row.
  `tests/test_tokenize_prompt.py`: the helper's `token_ids` op.
- Thinking budget (Unit XXXX). `serve::engine`, through the batched
  scheduler with a scripted mock model that never closes its
  reasoning: the `</think>` lands on reply token `N` and nowhere else,
  for `N` from 1 to 11, in every scheduling mode, greedy and sampled,
  with drawn drafts; the token falls on each row of a verify step, with
  a draft that is `</think>` and one that is not; a reply that closes
  earlier or at token `N` itself, and a reply that does not think, are
  identical with the flag on and off; a `</think>` id in the prompt and
  a cap at or below `N`; both rules on one row; a start group whose
  members think, close themselves or do not think; `budget_forced_row`
  and `forced_rows` row by row. `serve::thinking`: `close_id` against
  the mock tokenizer and one that cannot answer. `serve::http`: a cut
  reply's `reasoning_content`, `content`, `reasoning_tokens` and finish
  reason, streamed and not, with and without MTP drafts.
- `sm80-frontend`: upstream 400/429 pass through unchanged (status,
  body, `Retry-After`) while 5xx stays 502; the reservation reads
  `max_completion_tokens` with precedence over `max_tokens`.
- `sm80-frontend` `frontend_in_front_of_native_serve_mock`: the real
  frontend (admission + HTTP worker) in front of the real serve HTTP
  layer with the native worker mocked — streaming and non-streaming
  pass through byte-identical, usage survives both hops, reservations
  release.
- `sm80-serve` binary: `--mock-engine` needs no packages, native mode
  refuses to start without them.

## GPU acceptance run (VM131, approved window)

Current production serving builds the single native server binary from this checkout:

```sh
cd ~/SM80InferrenceEngine/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-serve || exit
```

The historical multi-binary (`sm80-frontend` + `sm80-generate`) acceptance procedure below was archived at commit `660fd5d7` (run it from a full `660fd5d7` checkout if ever needed). Ports: native `18431`, frontend
`18430` (the frontend's established bench port). With Maya paused per `docs/execution.md`:

```sh
# Run from a full 660fd5d7 archive checkout:
cd ~/SM80InferrenceEngine-660fd5d7/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-serve --bin sm80-frontend --bin sm80-generate || exit
# Kernel sets must already exist under ../build/kernels/:
#   layer0, qsa (docs/kernels-layer0.md), marlin_moe (docs/kernels-moe.md),
#   marlin_dense (docs/marlin-dense.md).
ls ../build/kernels/layer0 ../build/kernels/qsa ../build/kernels/marlin_moe ../build/kernels/marlin_dense || exit

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
# Best-known native flags (STATUS.md, 146.5 tok/s at 7a2b795 / Unit ZZ):
ENGINE="--rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"

# 0. Same-prompt id check against sm80-generate with identical flags:
#    the served text (steps 2-3) must equal its generated text exactly,
#    so capture this BEFORE starting the server (both need both GPUs) (same engine,
#    same flags, greedy; anything else is a serving bug, not a near-tie).
cargo run --release --bin sm80-generate -- $ENGINE --max-tokens 256 \
  --prompt "Explain how a hash table handles collisions." \
  --output ../.local/generation/ccc-generate-hash.json || exit

# 1. Start the native server (loads once; wait for the serving line).
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 $ENGINE \
  > ../.local/generation/ccc-serve.log 2>&1 &
#    ...in another shell, same runtime/ directory and exports:
curl -s http://127.0.0.1:18431/health; echo
curl -s http://127.0.0.1:18431/v1/models; echo

# 2. Smoke: non-streaming correctness anchor (vLLM's known answer),
#    sampling rejection, and a second request (engine reset works).
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"max_tokens":64,
    "messages":[{"role":"user","content":"List the integers from 1 through 20, separated by spaces."}]}'; echo
#    -> content "1 2 3 ... 20", finish_reason "stop", usage counts set.
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"temperature":1.0}'
#    -> 400 with --max-batch 1 (the solo path is greedy-only); a batched
#       server samples this request (docs/sampling.md).
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"max_tokens":32,
    "messages":[{"role":"user","content":"What is 17 times 23? Answer with just the number."}]}'; echo
#    -> "391" (a fresh request after reset, not a continuation).

# 3. Streaming smoke (role chunk, text deltas, finish, usage, [DONE]).
curl -sN -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"top_p":1.0,"top_k":-1,
    "chat_template_kwargs":{"enable_thinking":false},
    "messages":[{"role":"user","content":"Explain how a hash table handles collisions."}],
    "max_tokens":256,"stream":true,"stream_options":{"include_usage":true}}'

# 4. Reset check: prior requests must leave no trace in later output.
#    Sequence: hash prompt -> long (>2048-position) prompt -> an MTP
#    stream aborted mid-flight -> the hash prompt again. The two hash
#    replies must be byte-identical AND their server-logged generated
#    ids (the `generated_ids=[...]` field of the per-request log line)
#    must be identical. Run from runtime/ against the step-1 server.
GEN=../.local/generation
python3 - <<'PY'
import json, pathlib
gen = pathlib.Path("../.local/generation")
def body(text, max_tokens, stream=False):
    return {"model": "qwen3.8-flash-next", "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": max_tokens, "stream": stream,
            "messages": [{"role": "user", "content": text}]}
hash_prompt = "Explain how a hash table handles collisions."
long_prompt = ("alpha " * 2600) + "\nHow many times does the word alpha appear above? Answer with just the number."
(gen / "ccc-hash.json").write_text(json.dumps(body(hash_prompt, 256)))
(gen / "ccc-long.json").write_text(json.dumps(body(long_prompt, 32)))
(gen / "ccc-hash-stream.json").write_text(json.dumps(body(hash_prompt, 256, stream=True)))
PY
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN/ccc-hash.json > $GEN/ccc-hash-1.out.json || exit
#    Long prompt: expect prompt_tokens > 2048 in usage (check the file).
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN/ccc-long.json > $GEN/ccc-long.out.json || exit
#    Aborted MTP stream: client vanishes ~1 s in, mid-generation.
curl -sN --max-time 1 -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN/ccc-hash-stream.json > /dev/null || true
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN/ccc-hash.json > $GEN/ccc-hash-2.out.json || exit
python3 - <<'PY'
import json, pathlib, re, sys
gen = pathlib.Path("../.local/generation")
def content(name):
    data = json.loads((gen / name).read_text())
    return data["choices"][0]["message"]["content"], data["usage"]
first, _ = content("ccc-hash-1.out.json")
second, _ = content("ccc-hash-2.out.json")
_, long_usage = content("ccc-long.out.json")
assert long_usage["prompt_tokens"] > 2048, f"long prompt only {long_usage} tokens"
assert first == second, "hash reply changed after long/aborted requests (reset bug)"
log = (gen / "ccc-serve.log").read_text()
lines = [l for l in log.splitlines() if "generated_ids=[" in l][-4:]
ids = [re.search(r"generated_ids=(\[[^]]*\])", l).group(1) for l in lines]
assert ids[0] == ids[3], f"generated ids differ:\n{ids[0]}\n{ids[3]}"
print("reset check OK: identical text and generated_ids; long prompt_tokens =", long_usage["prompt_tokens"])
PY

# 5. Frontend in front of the native server (Bend admission).
#    --max-requests 16 lets the bench's concurrent warmup queue at the
#    native server instead of shedding at the frontend; the native
#    queue serializes. (Use 1 when the frontend itself should shed.)
cargo run --release --bin sm80-frontend -- \
  --listen 127.0.0.1:18430 --upstream http://127.0.0.1:18431/v1 \
  --model qwen3.8-flash-next --max-requests 16 --policy bend \
  > ../.local/generation/ccc-frontend.log 2>&1 &
curl -s http://127.0.0.1:18430/health; echo
curl -s http://127.0.0.1:18430/v1/models; echo   # proxied from sm80-serve

# 6. Matched bench, native direct vs through the frontend. NOTE:
#    bench_suite always warms up with a decode_c8 pass first; against
#    the single-sequence engine those queue and serialize, so each
#    invocation below takes several minutes. That is expected.
cd ..
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18431/v1 --label ccc-native-direct \
  --output .local/bench/ccc-native-direct.json || exit
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18430/v1 --label ccc-native-via-frontend \
  --output .local/bench/ccc-native-via-frontend.json || exit
```

Pass criteria:

- Steps 2–3: exact `"1 2 ... 20"` and `391` texts, `finish_reason:
  "stop"`, sane usage (prompt ≈ 27 for the counting prompt), 400 for
  `temperature: 1.0` on a `--max-batch 1` server, second request
  independent of the first.
- Step 0 vs 3: served text byte-identical to `ccc-generate-hash.json`'s
  `text` (read the streamed text from step 3 or re-ask non-streaming).
- Step 4 (reset check): the script prints `reset check OK` — long
  prompt actually exceeded 2048 prompt tokens, and the hash prompt
  after the long request and the aborted MTP stream returns
  byte-identical text with identical server-logged `generated_ids`
  to its first run. Any difference is a reset/state-leak bug; capture
  the four log lines and both reply files before restarting anything.
  Also eyeball the four log lines' `detokenize_ms`: it should be a
  small fraction of `total_ms` (one decode per MTP round over a
  ≤32-id window, not per token over the whole prefix).
- Step 6: `errors=0` both ways; `decode_c1_256` decode medians in the
  family of the 146.5 tok/s `sm80-generate` figure (±run spread), with
  the frontend number within noise of direct (the milestone-4 result
  against vLLM). Report `short_outputs` honestly: prompts that hit EOS
  before 256 tokens count as short on both servers.
- A client that disconnects mid-stream (Ctrl-C a `curl -N` at 2,000
  `max_tokens` with `--max-context` raised for that run) frees the
  engine: the next request answers.

Teardown is the operator's usual window close: stop both processes and
restore the paused workload per `docs/execution.md`.

### Unit QQQ gates (serial async detok; standing single-user gates)

Serial startup now spawns **two** tokenizer helpers (two `sm80-tok-*`
containers / processes), exactly as batched mode has since Unit MMM;
both must come up or startup fails. Run these in the same approved
window, reusing `$ENGINE` above plus the best-known additions from
STATUS.md (`--gdn-kernels fused-exact --prefill-chunk 80`). The A/B
reference is the pre-QQQ `origin/main` serial build (0403df8), last
measured at 147.5 tok/s end to end on 2026-11-03 (before Unit MMM;
vLLM matched greedy-nothink c1 144.8).

```sh
# Serial path, best-known flags + overlapped prefill, before and after
# (build once from 0403df8 as qqq-before, once from this branch):
BEST="$ENGINE --gdn-kernels fused-exact --prefill-chunk 80 --pp-overlap-prefill"
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 1 $BEST > ../.local/generation/qqq-serial-serve.log 2>&1 &
curl -fsS http://127.0.0.1:18431/health; echo
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-qqq-serial --cells decode_c1_256 \
  --sampling greedy-nothink --output .local/generation/qqq-bench-serial.json) || exit
# Same cell on the batched path, for comparison (Unit OOO flags):
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 --mtp 4 --batched-prefill --pp-pipeline-mtp $BEST \
  > ../.local/generation/qqq-batched-serve.log 2>&1 &
curl -fsS http://127.0.0.1:18431/health; echo
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-qqq-batched8 --cells decode_c1_256 \
  --sampling greedy-nothink --output .local/generation/qqq-bench-batched8.json) || exit
```

(`$BEST` already carries `--mtp 4` from `$ENGINE`. When this recipe was
written the batched server ignored `--pp-overlap-prefill` with a log
line. Since Unit IIII it honours the flag, so drop it from `$BEST` for
the batched cell to repeat the Unit QQQ configuration.)

Gates:

1. **Single-user throughput, both paths (standing).** Report
   `decode_c1_256` end-to-end + decode median for `--max-batch 1`
   before (0403df8) and after this unit, with `--pp-overlap-prefill`
   on, and for `--max-batch 8 --mtp 4 --batched-prefill
   --pp-pipeline-mtp` (Unit OOO reference: c1 155.3; vLLM matched
   144.8). The serial number must not regress against its own before
   run; the mechanism expectation is the per-request log's
   `detokenize_ms` no longer sitting between rounds. **Every future
   serving unit reruns this cell on both paths and reports both
   numbers** — the single-user figure is not batched-only any more.
   Any bench `errors>0`, a `/health` 503, or a request log line
   without a finish status is a fail, not a throughput number.
2. **Text equals `sm80-generate`.** Step 0 vs the serial server with
   identical flags: byte-identical text (Unit QQQ changes no
   numerics — a divergence is a serving bug, not a near-tie).
3. **Reset check.** Step 4's sequence against the serial server with
   `--pp-overlap-prefill`: identical text and logged `generated_ids`
   before/after the 2,629-token request and the aborted stream.
4. **2,629-token request time.** The step-4 long request end to end
   with `--pp-overlap-prefill` stays in the Unit FFF family
   (~1.75 s served; time to first token incl. drafter absorb ~2.0 s
   in `sm80-generate`). Report the wall time from the bench/log, not
   just pass/fail.
5. **Controls.** `--max-batch 1` without `--pp-overlap-prefill` and
   without `--mtp` still serve the steps 2–3 smokes; batched mode is
   unchanged (stage 5/7 gates); `sm80-generate` ids unchanged.

### Prompt encoding during native generation

On November 18, VM131 ran the same Qwen checkpoint and production settings on two CMP 170HX cards, with the reference at `2b11946` and the encoder at `4c94176`. One client streamed 256 tokens from a cached 8,381-token prompt. A second process started its request after the eighth content event. Each gap below is the longest interval between content events overlapping the second request, measured on the client.

| Second request | Trials per build | Reference median gap | Encoder median gap |
|---|---:|---:|---:|
| Tokenize 184,695 tokens | 5 | 525.3 ms | 21.5 ms |
| Tokenize 39 tokens | 5 | 23.0 ms | 21.1 ms |
| Admit a valid 96k chat, through response headers | 3 | 346.7 ms | 89.7 ms |
| Reject an oversized chat before streaming headers | 3 | 821.1 ms | 22.3 ms |
| Reject an oversized start-group member before streaming headers | 3 | 821.8 ms | 22.3 ms |

During the 184,695-token encode, the active stream finished in a median 2.211 s with the worker, down from 2.714 s. The tokenization round trip rose from 551.4 to 561.5 ms. The short encode rose from 42.1 to 49.5 ms under the same active load. For valid chats, the active stream delivered 16–17 events during admission, up from two. Median contender header time rose from 299.1 to 345.9 ms. The first contender required cold prefill and the next two reused 96,080 tokens. All oversized requests received HTTP 400. Median time to receive that error rose by 91 ms for the ordinary chat and 101 ms for the group member.

With an idle server, seven alternating short/long pairs took median round trips of
2.87 and 519.34 ms on the later stock process, and 2.97 and 521.25 ms on the
encoder process. The returned token IDs matched on all calls.

All 18,944 generated IDs in 56 ordered requests matched, including the fixed-seed controls. Repeated 512-token dialogues changed median matched decode throughput by −0.31%, −0.24% and −0.28% at 8k, 96k and 185k respectively. The two-member start group and both participants in each concurrent chat also matched on generated IDs and text. [Paired observations](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-18-async-encoder.json)

### Reusing tokenization across document questions

Set `SM80_TOKENIZER_PREFIX_CACHE=1` when starting `sm80-serve` to let its
persistent Qwen2 tokenizer reuse an already encoded document prefix. The
shipped `tools/tokenize_image.sh` forwards the setting into the helper. Each
new request still renders the complete chat template with its own messages,
tools and thinking settings. The helper compares the rendered text before
reusing any IDs. It also keeps the plain-text path for quoted model markers
separate from the normal template path.

The helper checks the running tokenizer's normalization, splitting and added
token rules at startup. With the supported Qwen2 split, a newline followed by
an ASCII letter is a tokenization boundary. The helper checks the boundary
again on reuse and encodes the remaining suffix. Other tokenizer configurations
use the full encoder. An opt-in startup line reports which path is available.

The tokenizer prefix cache retains two prefixes by default. With
`--fast-tokenizer-ipc` the helper can retain eight prefixes and four exact
encodings and learns shared boundaries on misses. It considers text between
10,241 and 2,097,152 characters and stores at most 262,144 IDs per entry. Entries expire on eviction or helper restart. GPU prefix-cache credits
continue to report prompt rows that the engine restored from GPU state. Both
options can be used together.

#### Changed-question latency on VM131

With GPU group-prefix reuse enabled in both processes, keeping an exact
tokenized prefix cut the last client's wait for first text on all five
96k revisits. Each revisit asked three new questions about the same excerpt.
Times below start at the earliest of the three completion POSTs. The first
two columns show the median of each arm. The reduction is the median of
the five matched percentage changes.

| Revisit | First text for all clients, helper cache off | First text for all clients, helper cache on | Paired reduction | Last `[DONE]`, off → on |
|---|---:|---:|---:|---:|
| 8k | 0.309 s | 0.253 s | 20.23% | 1.857 → 1.797 s |
| 96k | 1.015 s | 0.299 s | 69.81% | 2.710 → 2.003 s |

All 60 tokenized prompts, 7,680 generated IDs and GPU cache credits matched
across arms. Both served a further 10,240 identical output IDs in the
singleton decode controls. The paired median changes for first-text latency
on first visits were −0.20% at 8k and −0.25% at 96k. Warm decode throughput
changed by −1.21% and −0.34%, respectively. The single 96k prime took
3.87% longer to first text with the setting enabled. Both policies ran
that prime before the timed groups.

VM131 ran one fresh process per setting, cache off first. Combined idle
proportional set size for its two helper processes was 1,876.6 MiB with the
cache off and 1,892.8 MiB with it on. These process snapshots bracketed the
group workload and follow-up prompt checks. [Per-branch clocks, output digests, memory and device telemetry](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-19-cmp170-tokenizer-prefix.json)

#### Reproduce the three-client tokenizer comparison

Build the measured Rust server from `7ace25325dda1b1d4225d419bf641432a5f89e02`
and start one fresh process per arm with the same checkpoint, model packages
and kernels. Start from `server.argv_after_listen` in the
[retained native launch](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-18-native-serving.json). Listen on
`127.0.0.1:18431`, use `qsa-parallel-stockscore` for `--qsa-kernels`, and add
`--group-prefix-cache`. This keeps split 26, 80-token prefill chunks,
262,144 context tokens, MTP4, five slots, three active clients, and two GPU
prefix entries. Point `--tokenizer-command` at this checkout's absolute
`tools/tokenize_image.sh` path. Use the same retained tokenizer image for both
processes. Set `SM80_TOKENIZER_PREFIX_CACHE=0` for stock and `=1` for reuse in
the server environment. The reuse helper prints `tokenizer prompt encoding
cache enabled` on startup.

Generate the 994,437-byte document and set `doc` to its path. [Corpus recipe](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/cmp170-native-2026-11-18.md#how-the-serving-comparisons-were-made)

Set `fresh_plan` to a new file under `.local/`. Generate the request plan
from this checkout with the local tokenizer Python and snapshot, then verify
its measured SHA-256 before starting either arm.

```sh
umask 077
python3 tools/bench_cmp170_tokenizer_groups.py
"$tokenizer_python" tools/bench_cmp170_tokenizer_groups.py \
  --freeze "$snapshot" --doc "$doc" --plan "$fresh_plan"
printf '%s  %s\n' cff9182d5fb03b33f8c4bee4e5081100546ad896ff6b2a244617e7fcfb5b5c13 "$fresh_plan" | sha256sum -c -
```

Prime each ready server with the same eight-token request. Then run the
groups once per server with its own log and fresh receipt paths.

```sh
python3 tools/bench_cmp170_replay.py --execute --workload cold --tokens 8 \
  --url http://127.0.0.1:18431 --doc "$doc" --log "$server_log" \
  --out "$prime_receipt" 96k:1727:greedy
python3 tools/bench_cmp170_tokenizer_groups.py --execute \
  --doc "$doc" --plan "$fresh_plan" --log "$server_log" --out "$receipt"
```

At each of 8k and 96k, five excerpts each get a cold three-client group and
an immediate revisit with three changed questions. Every request sends the
262,144-token upper-bound hint and requests 128 output tokens with thinking
off. The fifth excerpt at each depth uses fixed-seed sampling. The receipt
reports first nonempty text for the earliest and latest client, and makespan
through the last client's `[DONE]`. Both clocks start at the earliest
completion POST. The runner checks all 60 live prompt hashes after the timed
groups and checks cache counts and native output IDs as each group finishes.

## Known limitations

- No logprobs/stop strings/forced tool choice (all 400, above), no
  `min_p`, and sampling only on the batched path (Sampling above). The
  November 14 and 15 [serving results](../STATUS.md) cover tool round trips,
  thinking replies and quoted tag handling.
- Batched serving has one ordered prompt encoder. A long prompt can
  delay the headers of requests waiting for that encoder while active
  streams continue to decode. The serial engine encodes on its own
  worker. Both modes wait for tokenization and context validation before
  sending streaming headers so validation failures reach the client as
  HTTP errors. The batched request log starts `total_ms` when the
  scheduler dequeues the HTTP job. It includes time waiting for encoding
  and an engine slot. Earlier batched single-request logs started when
  a slot opened. Use request-start client clocks for cross-version
  comparisons under load. Streaming detokenization decodes a sliding window
  for each committed batch. With `--fast-tokenizer-ipc`, ready windows from
  up to 16 distinct streams can share one helper call (4,096 token IDs in
  total). Older helpers use scalar decoding. The request log records
  `detokenize_ms`. In both modes detokenization runs on its own thread with its
  own helper (Unit MMM batched, Unit QQQ serial), behind an unbounded
  queue, so a lagging detokenizer delays text delivery (and inflight
  release) but never a GPU round. Startup therefore launches two
  tokenizer helpers in both modes. In serial mode a decode failure
  is learned from a detok notice once the detok thread reaches the
  failing batch, so rounds keep running until then (up to the end of
  generation if detokenization lags); those tokens are dropped by the
  detok thread, never delivered.
- After a fatal engine error the process reports 503 on `/health`
  and chat until restarted (dead-engine policy above); there is no
  in-process engine reload.
- `/health` reports this process only, not upstream liveness; there is
  no auth, matching the loopback vLLM baseline it replaces.
