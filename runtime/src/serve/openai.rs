//! OpenAI-compatible chat-completion parsing and response shaping (pure,
//! no I/O). The native engine is greedy-only, so sampling controls that
//! would change the distribution are rejected here rather than ignored.

use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    pub stream: bool,
    pub include_usage: bool,
    pub chat_template_kwargs: Option<Value>,
    /// Batched mode only: start this request with the rest of its group.
    pub start_group: Option<StartGroup>,
    /// Token positions up to which the group's prompts may be shared.
    pub shared_prefixes: Vec<usize>,
}

/// `start_group` of a chat request: member `index` of `count` requests
/// that prefill a shared prefix once and enter decode together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartGroup {
    pub id: String,
    pub count: usize,
    pub index: usize,
}

/// An error that maps straight onto an HTTP status + OpenAI error body.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub code: &'static str,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            code: "invalid_request_error",
        }
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
            code: "not_found",
        }
    }
    pub fn too_many_requests(message: impl Into<String>) -> Self {
        Self {
            status: 429,
            message: message.into(),
            code: "rate_limit_exceeded",
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
            code: "internal_error",
        }
    }
    pub fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: 413,
            message: message.into(),
            code: "invalid_request_error",
        }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            message: message.into(),
            code: "service_unavailable",
        }
    }
    pub fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.code, "code": self.code}})
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.status, self.message)
    }
}
impl std::error::Error for ApiError {}

fn content_text(content: &Value) -> Result<String, ApiError> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                let obj = part.as_object().ok_or_else(|| {
                    ApiError::bad_request("message content parts must be objects")
                })?;
                match obj.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text.push_str(obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ApiError::bad_request("text content part needs a string text field")
                        })?)
                    }
                    other => {
                        return Err(ApiError::bad_request(format!(
                            "unsupported message content part type {other:?}; only text is served"
                        )));
                    }
                }
            }
            Ok(text)
        }
        _ => Err(ApiError::bad_request(
            "message content must be a string or a list of text parts",
        )),
    }
}

fn positive_tokens(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    max_context: usize,
) -> Result<Option<usize>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            // Reject before any cast/allocation: a u64::MAX cap cast to
            // usize and added into a context check wraps in release and
            // later panics Vec::with_capacity. No completion can exceed
            // the context, so anything above it is a plain 400.
            let count = value.as_u64().filter(|count| *count > 0).ok_or_else(|| {
                ApiError::bad_request(format!("{key} must be a positive integer"))
            })?;
            if count > max_context as u64 {
                return Err(ApiError::bad_request(format!(
                    "{key} ({count}) exceeds the {max_context}-position context"
                )));
            }
            Ok(Some(count as usize))
        }
    }
}

fn number(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f64>, ApiError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::bad_request(format!("{key} must be a number"))),
    }
}

/// Parses and validates one `POST /v1/chat/completions` body.
/// `allow_nongreedy_as_greedy` is the explicit operator opt-in
/// (`--allow-nongreedy-as-greedy`); without it any request that asks for
/// sampling is a 400, never silently greedified.
pub fn parse_chat_request(
    body: &[u8],
    served_model: &str,
    default_max_tokens: usize,
    max_context: usize,
    allow_nongreedy_as_greedy: bool,
) -> Result<ChatRequest, ApiError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| ApiError::bad_request("request body must be a JSON object"))?;

    let model = match obj.get("model") {
        None | Some(Value::Null) => served_model.to_owned(),
        Some(value) => {
            let model = value
                .as_str()
                .ok_or_else(|| ApiError::bad_request("model must be a string"))?;
            if model != served_model {
                return Err(ApiError::bad_request(format!(
                    "model {model:?} is not served here (served model: {served_model:?})"
                )));
            }
            model.to_owned()
        }
    };

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or_else(|| ApiError::bad_request("messages must be a nonempty list"))?;
    let mut messages = Vec::with_capacity(raw_messages.len());
    for raw in raw_messages {
        let item = raw
            .as_object()
            .ok_or_else(|| ApiError::bad_request("each message must be an object"))?;
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .filter(|role| !role.is_empty())
            .ok_or_else(|| ApiError::bad_request("each message needs a string role"))?;
        let content = item
            .get("content")
            .ok_or_else(|| ApiError::bad_request("each message needs content"))?;
        messages.push(Message {
            role: role.to_owned(),
            content: content_text(content)?,
        });
    }

    // max_completion_tokens wins over the deprecated max_tokens (OpenAI).
    let max_tokens = positive_tokens(obj, "max_completion_tokens", max_context)?
        .or(positive_tokens(obj, "max_tokens", max_context)?)
        .unwrap_or(default_max_tokens.min(max_context));

    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| ApiError::bad_request("stream must be a boolean"))?,
    };
    let chat_template_kwargs = match obj.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(value @ Value::Object(_)) => Some(value.clone()),
        Some(_) => {
            return Err(ApiError::bad_request(
                "chat_template_kwargs must be an object",
            ));
        }
    };

    let start_group = match obj.get("start_group") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let id = value.get("id").and_then(Value::as_str);
            let field = |key: &str| value.get(key).and_then(Value::as_u64);
            match (id, field("count"), field("index")) {
                (Some(id), Some(count), Some(index)) if !id.is_empty() && index < count => {
                    Some(StartGroup {
                        id: id.to_owned(),
                        count: count as usize,
                        index: index as usize,
                    })
                }
                _ => {
                    return Err(ApiError::bad_request(
                        "start_group must be {id: nonempty string, count: integer, index: integer below count}",
                    ));
                }
            }
        }
    };
    let shared_prefixes = match obj.get("shared_prefixes") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => value
            .as_array()
            .and_then(|items| {
                items
                    .iter()
                    .map(|item| item.as_u64().map(|position| position as usize))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| {
                ApiError::bad_request("shared_prefixes must be a list of token positions")
            })?,
    };

    if !allow_nongreedy_as_greedy {
        reject_sampling(obj)?;
    }
    match obj.get("n") {
        None | Some(Value::Null) => {}
        Some(value) if value.as_u64() == Some(1) => {}
        Some(_) => return Err(ApiError::bad_request("n > 1 is not supported")),
    }
    for key in [
        "stop",
        "tools",
        "tool_choice",
        "logprobs",
        "response_format",
    ] {
        match obj.get(key) {
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) if items.is_empty() => {}
            Some(Value::Bool(false)) if key == "logprobs" => {}
            Some(_) => {
                return Err(ApiError::bad_request(format!(
                    "{key} is not supported by the native greedy engine"
                )));
            }
        }
    }

    let include_usage = match obj.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(value) => {
            let options = value
                .as_object()
                .ok_or_else(|| ApiError::bad_request("stream_options must be an object"))?;
            match options.get("include_usage") {
                None | Some(Value::Null) => false,
                Some(flag) => flag.as_bool().ok_or_else(|| {
                    ApiError::bad_request("stream_options.include_usage must be a boolean")
                })?,
            }
        }
    };

    Ok(ChatRequest {
        model,
        messages,
        max_tokens,
        stream,
        include_usage,
        chat_template_kwargs,
        start_group,
        shared_prefixes,
    })
}

/// Everything that would make the output distribution non-greedy is a 400.
/// `top_p`/`top_k` only matter with temperature, but a request that sets
/// them to sampling values without temperature still asks to sample.
fn reject_sampling(obj: &serde_json::Map<String, Value>) -> Result<(), ApiError> {
    const GREEDY: &str = "the native engine is greedy-only; send temperature 0 \
        (or start sm80-serve with --allow-nongreedy-as-greedy to accept and ignore sampling)";
    if let Some(temperature) = number(obj, "temperature")?
        && temperature != 0.0
    {
        return Err(ApiError::bad_request(format!(
            "temperature {temperature} is not supported: {GREEDY}"
        )));
    }
    if let Some(top_p) = number(obj, "top_p")?
        && top_p < 1.0
    {
        return Err(ApiError::bad_request(format!(
            "top_p {top_p} is not supported: {GREEDY}"
        )));
    }
    if let Some(top_k) = obj.get("top_k").filter(|v| !v.is_null()) {
        // vLLM/OpenAI conventions: -1 or 0 disables top-k; k >= 1 samples.
        let sampling = top_k
            .as_i64()
            .map(|k| k >= 1)
            .ok_or_else(|| ApiError::bad_request("top_k must be an integer"))?;
        if sampling {
            return Err(ApiError::bad_request(format!(
                "top_k is not supported: {GREEDY}"
            )));
        }
    }
    for key in ["presence_penalty", "frequency_penalty"] {
        if let Some(penalty) = number(obj, key)?
            && penalty != 0.0
        {
            return Err(ApiError::bad_request(format!(
                "{key} is not supported: {GREEDY}"
            )));
        }
    }
    // Neutral values: repetition_penalty 1.0 (no scaling), min_p 0.0 (off).
    if let Some(penalty) = number(obj, "repetition_penalty")?
        && penalty != 1.0
    {
        return Err(ApiError::bad_request(format!(
            "repetition_penalty is not supported: {GREEDY}"
        )));
    }
    if let Some(min_p) = number(obj, "min_p")?
        && min_p != 0.0
    {
        return Err(ApiError::bad_request(format!(
            "min_p is not supported: {GREEDY}"
        )));
    }
    Ok(())
}

/// `cached_tokens` are the prompt tokens a retained prefix supplied
/// (`--prefix-cache`), reported the way OpenAI reports prompt caching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
}

pub fn usage_json(usage: Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
    })
}

/// `synchronized_start` advertises start groups (batched mode); without
/// it the listing is unchanged.
pub fn models_json(model: &str, created: u64, synchronized_start: bool) -> Value {
    let mut entry =
        json!({"id": model, "object": "model", "created": created, "owned_by": "sm80-native"});
    if synchronized_start {
        entry["capabilities"] = json!({"synchronized_start": true});
    }
    json!({"object": "list", "data": [entry]})
}

/// `POST /tokenize` reply, with the field names vLLM uses.
pub fn tokenize_json(tokens: &[i64], max_model_len: usize) -> Value {
    json!({"count": tokens.len(), "max_model_len": max_model_len, "tokens": tokens})
}

pub fn completion_json(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish_reason: &str,
    usage: Usage,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason,
        }],
        "usage": usage_json(usage),
    })
}

pub fn chunk_json(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

pub fn usage_chunk_json(id: &str, created: u64, model: &str, usage: Usage) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage_json(usage),
    })
}

/// One SSE event: `data: <json>\n\n` (the blank line is the separator
/// `tools/bench_chat.py` waits for before yielding the payload).
pub fn sse_event(value: &Value) -> String {
    format!("data: {value}\n\n")
}

pub fn sse_done() -> &'static str {
    "data: [DONE]\n\n"
}

/// Incremental detokenization over whole-prefix decodes.
///
/// The tokenizer decodes every generated id so far (`decode(ids)`,
/// special tokens skipped). While a multi-byte UTF-8 character is split
/// across tokens, that decode ends in U+FFFD; those trailing replacement
/// characters are held back until a later token completes the character
/// (or `finish` flushes them), so streamed deltas never contain a
/// half-character and concatenating them reproduces the final decode.
#[derive(Default)]
pub struct PrefixDetokenizer {
    emitted: String,
}

impl PrefixDetokenizer {
    /// Returns the new text to stream for the latest whole-prefix decode.
    pub fn push(&mut self, decoded: &str, finish: bool) -> String {
        let ready: &str = if finish {
            decoded
        } else {
            decoded.trim_end_matches('\u{fffd}')
        };
        if let Some(delta) = ready.strip_prefix(&self.emitted) {
            let delta = delta.to_owned();
            self.emitted = ready.to_owned();
            return delta;
        }
        // Decodes are prefix-stable for byte-level BPE once the trailing
        // partial character is held; if a decode ever rewrites emitted
        // text, stream only what extends past the emitted length rather
        // than re-sending (already delivered text cannot be retracted).
        let common = self
            .emitted
            .chars()
            .zip(ready.chars())
            .take_while(|(a, b)| a == b)
            .map(|(a, _)| a.len_utf8())
            .sum::<usize>();
        let from = common.max(self.emitted.len().min(ready.len()));
        if from >= ready.len() {
            return String::new();
        }
        let boundary = (from..=ready.len())
            .find(|index| ready.is_char_boundary(*index))
            .unwrap_or(ready.len());
        let delta = ready[boundary..].to_owned();
        self.emitted = ready.to_owned();
        delta
    }

    pub fn emitted(&self) -> &str {
        &self.emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: &str) -> Result<ChatRequest, ApiError> {
        parse_chat_request(body.as_bytes(), "qwen3.8-flash-next", 128, 4096, false)
    }

    #[test]
    fn greedy_bench_request_parses() {
        // tools/bench_suite.py "greedy-nothink" over tools/bench_chat.py's body.
        let req = parse(
            r#"{"temperature":0,"top_p":1.0,"top_k":-1,"seed":0,"reasoning_effort":"medium",
                "chat_template_kwargs":{"enable_thinking":false},"model":"qwen3.8-flash-next",
                "messages":[{"role":"user","content":"hi"}],"max_tokens":256,"stream":true,
                "stream_options":{"include_usage":true}}"#,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 256);
        assert!(req.stream && req.include_usage);
        assert_eq!(req.messages[0].content, "hi");
        assert_eq!(
            req.chat_template_kwargs.unwrap()["enable_thinking"],
            Value::Bool(false)
        );
    }

    #[test]
    fn defaults_and_max_completion_tokens_precedence() {
        let req = parse(r#"{"messages":[{"role":"user","content":"x"}]}"#).unwrap();
        assert_eq!(req.max_tokens, 128);
        assert!(!req.stream);
        let req = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":9,"max_completion_tokens":5}"#,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 5);
    }

    #[test]
    fn huge_max_tokens_is_400_at_parse_time() {
        // Regression (H1): u64::MAX used to wrap the context check in
        // release and then panic Vec::with_capacity on the worker.
        for body in [
            r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":18446744073709551615}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":18446744073709551615}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":4097}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":99999}"#,
        ] {
            assert_eq!(parse(body).unwrap_err().status, 400, "{body}");
        }
        // Exactly the context is parseable (the worker still applies the
        // prompt + drafts check), and neutral sampling values pass.
        let req = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":4096,
                "repetition_penalty":1.0,"min_p":0.0}"#,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 4096);
    }

    #[test]
    fn text_parts_flatten_and_roles_pass_through() {
        let req = parse(
            r#"{"messages":[{"role":"system","content":"sys"},
               {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        assert_eq!(req.messages[1].content, "ab");
        assert_eq!(req.messages[0].role, "system");
    }

    #[test]
    fn sampling_requests_are_400_never_silent() {
        for body in [
            r#"{"messages":[{"role":"user","content":"x"}],"temperature":1.0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"temperature":0.2}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_p":0.95}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"top_k":20}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"presence_penalty":0.5}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"repetition_penalty":1.05}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"repetition_penalty":0.9}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"min_p":0.05}"#,
        ] {
            let error = parse(body).unwrap_err();
            assert_eq!(error.status, 400, "{body}");
            assert!(error.message.contains("greedy"), "{body}: {error}");
        }
        // The explicit operator opt-in accepts them as greedy.
        let req = parse_chat_request(
            br#"{"messages":[{"role":"user","content":"x"}],"temperature":1.0}"#,
            "qwen3.8-flash-next",
            128,
            4096,
            true,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 128);
    }

    #[test]
    fn malformed_requests_are_400() {
        for body in [
            "not json",
            "[]",
            r#"{"messages":[]}"#,
            r#"{"messages":[{"content":"x"}]}"#,
            r#"{"messages":[{"role":"user"}]}"#,
            r#"{"messages":[{"role":"user","content":3}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":-1}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":1.5}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"stream":"yes"}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"model":"other"}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"n":2}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"stop":["END"]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"chat_template_kwargs":[1]}"#,
        ] {
            assert_eq!(parse(body).unwrap_err().status, 400, "{body}");
        }
    }

    #[test]
    fn sse_framing_and_usage_accounting() {
        let chunk = chunk_json("chatcmpl-1", 7, "m", json!({"content": "hi"}), None);
        let framed = sse_event(&chunk);
        assert!(framed.starts_with("data: {"));
        assert!(framed.ends_with("\n\n"));
        assert_eq!(sse_done(), "data: [DONE]\n\n");
        let counts = Usage {
            prompt_tokens: 11,
            completion_tokens: 5,
            cached_tokens: 8,
        };
        assert_eq!(usage_json(counts)["total_tokens"], 16);
        assert_eq!(
            usage_json(counts)["prompt_tokens_details"],
            json!({"cached_tokens": 8})
        );
        let usage = usage_chunk_json("chatcmpl-1", 7, "m", counts);
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["completion_tokens"], 5);
        let done = completion_json("chatcmpl-1", 7, "m", "hi", "stop", counts);
        assert_eq!(done["object"], "chat.completion");
        assert_eq!(done["usage"]["total_tokens"], 16);
    }

    #[test]
    fn prefix_detokenizer_holds_split_utf8() {
        // Lossy decodes of a byte stream whose tokens split 'é' (C3 A9)
        // and an emoji (F0 9F 98 80) across token boundaries.
        let mut detok = PrefixDetokenizer::default();
        let mut streamed = String::new();
        for decoded in [
            "caf",
            "caf\u{fffd}",
            "café",
            "café \u{fffd}",
            "café \u{fffd}",
        ] {
            streamed.push_str(&detok.push(decoded, false));
        }
        assert_eq!(streamed, "café ");
        streamed.push_str(&detok.push("café 😀!", false));
        streamed.push_str(&detok.push("café 😀!", true));
        assert_eq!(streamed, "café 😀!");
        // A legitimately emitted replacement char flushes at finish.
        let mut detok = PrefixDetokenizer::default();
        assert_eq!(detok.push("a\u{fffd}", false), "a");
        assert_eq!(detok.push("a\u{fffd}", true), "\u{fffd}");
    }
}
