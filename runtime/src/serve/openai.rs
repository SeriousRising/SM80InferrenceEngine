//! OpenAI-compatible chat-completion parsing and response shaping (pure,
//! no I/O). A request's sampling fields are honoured, or refused with a
//! 400 where the server cannot honour them; they are never silently
//! ignored without the operator's opt-in ([`SamplingPolicy`]).

use std::hash::{BuildHasher, Hasher};

use serde_json::{Map, Value, json};

use super::thinking::ReplyFormat;
use super::tool_calls::ToolCall;
use crate::executor::hy4::VOCAB as HY4_VOCAB;
use crate::executor::sample::{Sampling, TOP_K_MAX};

/// What the server does with a request's sampling fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplingPolicy {
    /// `--allow-nongreedy-as-greedy`: accept them unchecked and decode greedily.
    Ignore,
    /// The worker only supports greedy decoding. A sampled request is a 400.
    GreedyOnly,
    /// The batched path samples. A request that omits a field takes it
    /// from the set of its reply mode. `--temperature`, `--top-p` and
    /// `--top-k` give both modes one set ([`SamplingPolicy::flags`]);
    /// `--model-card-sampling` selects the checkpoint's defaults.
    Sample {
        thinking: Sampling,
        non_thinking: Sampling,
    },
}

/// Qwen model-card sampling for a reply that thinks.
pub const MODEL_CARD_THINKING: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
    ..Sampling::GREEDY
};

/// Qwen model-card sampling for a reply that does not think.
pub const MODEL_CARD_NON_THINKING: Sampling = Sampling {
    temperature: 0.7,
    top_k: 20,
    top_p: 0.8,
    presence_penalty: 1.5,
    ..Sampling::GREEDY
};

/// Tencent Hy4-flash `generation_config.json` at d88c9df. Both reply modes
/// use temperature 0.9, top_p 1 and disabled top-k over all 120832 logits.
pub const HY4_MODEL_CARD: Sampling = Sampling {
    temperature: 0.9,
    top_k: HY4_VOCAB as u32,
    top_p: 1.0,
    ..Sampling::GREEDY
};

/// Resolve the Hy4 OpenAI or CLI top-k to the number of vocabulary entries.
pub fn hy4_top_k(raw: i64) -> Result<u32, String> {
    match raw {
        -1 | 0 => Ok(HY4_VOCAB as u32),
        1.. if raw <= HY4_VOCAB as i64 => Ok(raw as u32),
        _ => Err(format!(
            "Hy4 top_k must be -1, 0, or an integer in 1..={HY4_VOCAB}, got {raw}"
        )),
    }
}

impl SamplingPolicy {
    /// Qwen `--model-card-sampling`.
    pub const MODEL_CARD: Self = Self::Sample {
        thinking: MODEL_CARD_THINKING,
        non_thinking: MODEL_CARD_NON_THINKING,
    };

    /// One set of defaults for both reply modes.
    pub const fn flags(defaults: Sampling) -> Self {
        Self::Sample {
            thinking: defaults,
            non_thinking: defaults,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: String,
    /// Plain text. Hy4 keeps content-part lists intact in `extra` for the template.
    pub content: String,
    /// The request had fields or content forms outside native text-only chat.
    pub native_fallback: bool,
    /// `tool_calls` (each call's `arguments` as an object, which is what
    /// the chat template iterates), `tool_call_id`, `name` and
    /// `reasoning_content`, handed to the template as they are. Hy4 also reads
    /// `reasoning`, `id` and structured text tool results.
    pub extra: Map<String, Value>,
}

impl Message {
    /// The message as the chat template receives it.
    pub fn to_json(&self) -> Value {
        let mut message = self.extra.clone();
        message.insert("role".to_owned(), self.role.as_str().into());
        message
            .entry("content")
            .or_insert_with(|| self.content.as_str().into());
        Value::Object(message)
    }
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    /// Declared function tools, as sent. Empty when the request has
    /// none or sets `tool_choice: "none"`; only a request with tools
    /// has its reply parsed for tool calls.
    pub tools: Vec<Value>,
    pub max_tokens: usize,
    pub stream: bool,
    pub return_token_ids: bool,
    pub include_usage: bool,
    /// The request's object with `enable_thinking` set to `thinking`
    /// and, when thinking, `reasoning_effort` set to the template's
    /// level for the request's, unless the client set that key.
    pub chat_template_kwargs: Option<Value>,
    /// Whether the reply starts with reasoning ([`decide_thinking`]).
    pub thinking: bool,
    /// Batched mode only: start this request with the rest of its group.
    pub start_group: Option<StartGroup>,
    /// Token positions up to which the group's prompts may be shared.
    pub shared_prefixes: Vec<usize>,
    /// How the reply's tokens are drawn; greedy unless the request (or
    /// the server defaults) set a temperature above 0.
    pub sampling: Sampling,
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
    /// OpenAI's wording and code for a prompt that leaves no room for a
    /// reply: gateways and harnesses match on them to compact the
    /// conversation.
    pub fn context_length_exceeded(max_context: usize, prompt_tokens: usize) -> Self {
        Self {
            status: 400,
            message: format!(
                "This model's maximum context length is {max_context} tokens. However, your \
                 messages resulted in {prompt_tokens} tokens. Please reduce the length of the \
                 messages."
            ),
            code: "context_length_exceeded",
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
        if self.code == "context_length_exceeded" {
            return json!({"error": {"message": self.message, "type": "invalid_request_error",
                "param": "messages", "code": self.code}});
        }
        json!({"error": {"message": self.message, "type": self.code, "code": self.code}})
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.status, self.message)
    }
}
impl std::error::Error for ApiError {}

fn text_part(part: &Value) -> Result<&str, ApiError> {
    let obj = part
        .as_object()
        .ok_or_else(|| ApiError::bad_request("message content parts must be objects"))?;
    match obj.get("type").and_then(Value::as_str) {
        Some("text") => obj
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad_request("text content part needs a string text field")),
        other => Err(ApiError::bad_request(format!(
            "unsupported message content part type {other:?}; only text is served"
        ))),
    }
}

fn content_text(content: &Value) -> Result<String, ApiError> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                text.push_str(text_part(part)?);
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
            // Clamp before any cast/allocation: a u64::MAX cap cast to
            // usize and added into a context check wraps in release and
            // later panics Vec::with_capacity. No completion can exceed
            // the context, and agent harnesses send 32768 or 65536 as
            // "no limit", so a larger cap means the context. The worker
            // then fits it to the room the prompt leaves.
            let count = value.as_u64().filter(|count| *count > 0).ok_or_else(|| {
                ApiError::bad_request(format!("{key} must be a positive integer"))
            })?;
            Ok(Some(count.min(max_context as u64) as usize))
        }
    }
}

/// One assistant tool call as the chat template wants it: the call as
/// sent, with `function.arguments` a mapping instead of JSON text.
fn template_tool_call(
    call: &Value,
    message: usize,
    format: ReplyFormat,
) -> Result<Value, ApiError> {
    let bad =
        |what: String| ApiError::bad_request(format!("messages[{message}].tool_calls: {what}"));
    let function = call
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("each tool call needs a function object".to_owned()))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| bad("each tool call needs a function name".to_owned()))?;
    let not_an_object = || {
        bad(format!(
            "arguments of {name:?} must be a JSON object, as text or as an object"
        ))
    };
    let arguments = match function.get("arguments") {
        None | Some(Value::Null) => json!({}),
        // Clients send "" for a call without arguments.
        Some(Value::String(text)) if text.trim().is_empty() => json!({}),
        Some(Value::String(text)) => serde_json::from_str::<Value>(text)
            .ok()
            .filter(Value::is_object)
            .ok_or_else(not_an_object)?,
        Some(value @ Value::Object(_)) => value.clone(),
        Some(_) => return Err(not_an_object()),
    };
    let mut call = call.clone();
    call["function"]["arguments"] = arguments;
    if format == ReplyFormat::Qwen {
        call.sort_all_objects();
    }
    Ok(call)
}

/// `tools` and `tool_choice`. Greedy decoding cannot force a call, so
/// `"required"` and a named function are refused rather than ignored.
fn declared_tools(obj: &Map<String, Value>) -> Result<Vec<Value>, ApiError> {
    let tools = match obj.get("tools") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(ApiError::bad_request("tools must be a list")),
    };
    for (index, tool) in tools.iter().enumerate() {
        let function = &tool["function"];
        let valid = tool["type"] == "function"
            && function["name"]
                .as_str()
                .is_some_and(|name| !name.is_empty())
            && matches!(function["description"], Value::Null | Value::String(_))
            && matches!(function["parameters"], Value::Null | Value::Object(_));
        if !valid {
            return Err(ApiError::bad_request(format!(
                "tools[{index}] must be {{type: \"function\", function: {{name, description?, parameters?}}}}"
            )));
        }
    }
    match obj.get("tool_choice") {
        None | Some(Value::Null) => Ok(tools.to_vec()),
        Some(Value::String(choice)) if choice == "auto" => Ok(tools.to_vec()),
        Some(Value::String(choice)) if choice == "none" => Ok(Vec::new()),
        Some(choice) => Err(ApiError::bad_request(format!(
            "tool_choice {choice} is not supported: the native greedy engine cannot force a \
             tool call; send \"auto\" or \"none\""
        ))),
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

const EFFORT_OFF: [&str; 4] = ["none", "off", "minimal", "disabled"];
const EFFORT_ON: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
/// Whether a request thinks: an explicit
/// `chat_template_kwargs.enable_thinking`, else `reasoning_effort`,
/// else the server default (`--thinking`).
fn decide_thinking(
    obj: &Map<String, Value>,
    chat_template_kwargs: Option<&Value>,
    default_thinking: bool,
) -> Result<bool, ApiError> {
    match chat_template_kwargs.and_then(|kwargs| kwargs.get("enable_thinking")) {
        None | Some(Value::Null) => {}
        Some(Value::Bool(enable)) => return Ok(*enable),
        Some(_) => {
            return Err(ApiError::bad_request(
                "chat_template_kwargs.enable_thinking must be a boolean",
            ));
        }
    }
    match obj.get("reasoning_effort") {
        None | Some(Value::Null) => {
            if let Some(effort) = chat_template_kwargs
                .and_then(|kwargs| kwargs.get("reasoning_effort"))
                .and_then(Value::as_str)
            {
                if effort == "off" {
                    return Ok(false);
                }
                if TEMPLATE_EFFORTS.contains(&effort) {
                    return Ok(true);
                }
            }
            Ok(default_thinking)
        }
        Some(Value::String(effort)) if EFFORT_OFF.contains(&effort.as_str()) => Ok(false),
        Some(Value::String(effort)) if EFFORT_ON.contains(&effort.as_str()) => Ok(true),
        Some(effort) => Err(ApiError::bad_request(format!(
            "reasoning_effort {effort} is not supported: send one of {EFFORT_ON:?} to think \
                 or one of {EFFORT_OFF:?} not to"
        ))),
    }
}

/// The levels the Qwen chat templates render; they raise on any other.
/// Qwen3.8 uses `low`, `medium`, `xhigh`; Qwen4 uses `low`, `high`, `xhigh`, `off`.
const TEMPLATE_EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "off"];

/// The Qwen template level for the request's `reasoning_effort`, when that
/// is a thinking level.
fn template_effort(obj: &Map<String, Value>) -> Option<&'static str> {
    match obj.get("reasoning_effort").and_then(Value::as_str) {
        Some("low") => Some("low"),
        Some("medium") => Some("medium"),
        Some("high" | "xhigh" | "max") => Some("xhigh"),
        _ => None,
    }
}

fn request_template(
    obj: &Map<String, Value>,
    format: ReplyFormat,
    default_thinking: bool,
) -> Result<(bool, Value), ApiError> {
    let mut kwargs = match obj.get("chat_template_kwargs") {
        None | Some(Value::Null) => json!({}),
        Some(value @ Value::Object(_)) => value.clone(),
        Some(_) => {
            return Err(ApiError::bad_request(
                "chat_template_kwargs must be an object",
            ));
        }
    };
    if format == ReplyFormat::Hy4 {
        let effort = match kwargs
            .get("reasoning_effort")
            .or_else(|| obj.get("reasoning_effort").filter(|v| !v.is_null()))
        {
            None if default_thinking => "high",
            None => "no_think",
            Some(Value::String(e)) if matches!(e.as_str(), "high" | "no_think" | "max") => {
                e.as_str()
            }
            Some(e) => {
                return Err(ApiError::bad_request(format!(
                    "unsupported Hy4 reasoning_effort {e}; expected high, no_think or max"
                )));
            }
        };
        let thinking =
            effort != "no_think" || kwargs["fallback_strategy"] == "reasoning_toolcall_retry";
        kwargs["reasoning_effort"] = effort.to_owned().into();
        return Ok((thinking, kwargs));
    }
    let thinking = decide_thinking(obj, Some(&kwargs), default_thinking)?;
    kwargs["enable_thinking"] = thinking.into();
    if thinking {
        match kwargs.get("reasoning_effort") {
            None => {
                if let Some(level) = template_effort(obj) {
                    kwargs["reasoning_effort"] = level.into();
                }
            }
            Some(Value::String(level)) if TEMPLATE_EFFORTS.contains(&level.as_str()) => {}
            Some(level) => {
                return Err(ApiError::bad_request(format!(
                    "chat_template_kwargs.reasoning_effort {level} is not a level of the chat \
                             template: send one of {TEMPLATE_EFFORTS:?}, or leave it out and send \
                             reasoning_effort"
                )));
            }
        }
    }
    Ok((thinking, kwargs))
}

/// Parses and validates one `POST /v1/chat/completions` body for Qwen
/// (default [`ReplyFormat::Qwen`]).
pub fn parse_chat_request(
    body: &[u8],
    served_model: &str,
    default_max_tokens: usize,
    max_context: usize,
    sampling: SamplingPolicy,
    default_thinking: bool,
) -> Result<ChatRequest, ApiError> {
    parse_chat_request_with_format(
        body,
        served_model,
        default_max_tokens,
        max_context,
        sampling,
        default_thinking,
        ReplyFormat::Qwen,
    )
}

/// Parses and validates one `POST /v1/chat/completions` body.
/// A request whose sampling fields the server cannot honour under `sampling` is a
/// 400, never silently greedified (`request_sampling`).
pub fn parse_chat_request_with_format(
    body: &[u8],
    served_model: &str,
    default_max_tokens: usize,
    max_context: usize,
    sampling: SamplingPolicy,
    default_thinking: bool,
    reply_format: ReplyFormat,
) -> Result<ChatRequest, ApiError> {
    let mut value: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?;
    // Hy4 renders JSON object keys in the caller's insertion order. Qwen's
    // existing prompt contract used serde_json's sorted maps.
    if reply_format == ReplyFormat::Qwen {
        value.sort_all_objects();
    }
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
    for (index, raw) in raw_messages.iter().enumerate() {
        let item = raw
            .as_object()
            .ok_or_else(|| ApiError::bad_request("each message must be an object"))?;
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .filter(|role| !role.is_empty())
            .ok_or_else(|| ApiError::bad_request("each message needs a string role"))?;
        let mut extra = Map::new();
        let content = match item.get("content") {
            // An assistant turn that only calls tools has no content.
            None | Some(Value::Null) if role == "assistant" => String::new(),
            None => return Err(ApiError::bad_request("each message needs content")),
            Some(content @ Value::Array(parts)) if reply_format == ReplyFormat::Hy4 => {
                for part in parts {
                    if part.is_string() {
                        continue;
                    }
                    if role == "tool"
                        && part["type"] == "tool_search_output"
                        && part["tools"].is_array()
                    {
                        continue;
                    }
                    if role == "tool"
                        && let Some(output) = part.get("output")
                    {
                        content_text(output)?;
                        continue;
                    }
                    text_part(part)?;
                }
                extra.insert("content".into(), content.clone());
                String::new()
            }
            Some(content) => content_text(content)?,
        };
        let extra_keys: &[&str] = if reply_format == ReplyFormat::Hy4 {
            &[
                "tool_call_id",
                "id",
                "name",
                "reasoning_content",
                "reasoning",
            ]
        } else {
            &["tool_call_id", "name", "reasoning_content"]
        };
        for &key in extra_keys {
            match item.get(key) {
                None | Some(Value::Null) => {}
                Some(value @ Value::String(_)) => {
                    extra.insert(key.to_owned(), value.clone());
                }
                Some(_) => {
                    return Err(ApiError::bad_request(format!(
                        "messages[{index}].{key} must be a string"
                    )));
                }
            }
        }
        match item.get("tool_calls") {
            None | Some(Value::Null) => {}
            Some(Value::Array(calls)) if calls.is_empty() => {}
            Some(Value::Array(calls)) => {
                let calls = calls
                    .iter()
                    .map(|call| template_tool_call(call, index, reply_format))
                    .collect::<Result<Vec<_>, _>>()?;
                extra.insert("tool_calls".to_owned(), Value::Array(calls));
            }
            Some(_) => {
                return Err(ApiError::bad_request(format!(
                    "messages[{index}].tool_calls must be a list"
                )));
            }
        }
        messages.push(Message {
            role: role.to_owned(),
            content,
            native_fallback: !item.get("content").is_some_and(Value::is_string)
                || item.keys().any(|key| {
                    !matches!(key.as_str(), "role" | "content")
                        && !(role == "assistant" && key == "reasoning_content")
                }),
            extra,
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
    let (thinking, chat_template_kwargs) = request_template(obj, reply_format, default_thinking)?;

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

    let sampling = request_sampling(obj, sampling, thinking, reply_format)?;
    match obj.get("n") {
        None | Some(Value::Null) => {}
        Some(value) if value.as_u64() == Some(1) => {}
        Some(_) => return Err(ApiError::bad_request("n > 1 is not supported")),
    }
    let tools = declared_tools(obj)?;
    for key in ["stop", "logprobs", "response_format"] {
        match obj.get(key) {
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) if items.is_empty() => {}
            Some(Value::Bool(false)) if key == "logprobs" => {}
            Some(_) => {
                return Err(ApiError::bad_request(format!(
                    "{key} is not supported by the native engine"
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

    let return_token_ids = match (reply_format, obj.get("return_token_ids")) {
        (ReplyFormat::Hy4, Some(Value::Bool(value))) => *value,
        (ReplyFormat::Hy4, Some(value)) if !value.is_null() => {
            return Err(ApiError::bad_request("return_token_ids must be a boolean"));
        }
        _ => false,
    };
    Ok(ChatRequest {
        return_token_ids,
        model,
        messages,
        tools,
        max_tokens,
        stream,
        include_usage,
        chat_template_kwargs: Some(chat_template_kwargs),
        thinking,
        start_group,
        shared_prefixes,
        sampling,
    })
}

/// A seed for a request that sends none: fresh per request, with no
/// dependency (the standard library seeds `RandomState` from the OS).
fn random_seed() -> u64 {
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

/// The request's sampling parameters under the server's policy, with
/// range checks. A field the request omits takes the server default of
/// its reply mode (`thinking`): `--temperature`, `--top-p`, `--top-k`
/// (greedy when not given), or the model card's with
/// `--model-card-sampling`.
/// An omitted `top_k` inherits that default. For Hy4, -1 or 0 selects the
/// entire vocabulary. Qwen caps positive values and off at [`TOP_K_MAX`].
///
/// The resident Hy4 target applies reply penalties before greedy argmax.
/// Qwen and serial greedy-only workers reject explicit sampling fields they
/// would ignore. Positive temperature requires a worker that supports sampling.
fn request_sampling(
    obj: &serde_json::Map<String, Value>,
    policy: SamplingPolicy,
    thinking: bool,
    reply_format: ReplyFormat,
) -> Result<Sampling, ApiError> {
    const IGNORE: &str =
        "start sm80-serve with --allow-nongreedy-as-greedy to accept and ignore sampling fields";
    let defaults = match policy {
        SamplingPolicy::Ignore => return Ok(Sampling::GREEDY),
        SamplingPolicy::GreedyOnly => Sampling::GREEDY,
        SamplingPolicy::Sample { thinking: set, .. } if thinking => set,
        SamplingPolicy::Sample { non_thinking, .. } => non_thinking,
    };
    let checked = |key: &str, valid: fn(f64) -> bool, range: &str| match number(obj, key)? {
        Some(value) if !valid(value) => Err(ApiError::bad_request(format!(
            "{key} {value} is out of range: it must be {range}"
        ))),
        value => Ok(value),
    };
    let temperature = checked(
        "temperature",
        |t| t == 0.0 || (1e-6..=100.0).contains(&t),
        "0 or between 1e-6 and 100",
    )?;
    let top_p = checked("top_p", |p| p > 0.0 && p <= 1.0, "above 0 and at most 1")?;
    let presence = checked("presence_penalty", |p| p.abs() <= 2.0, "between -2 and 2")?;
    let frequency = checked("frequency_penalty", |p| p.abs() <= 2.0, "between -2 and 2")?;
    // Bounded so the f32 cast stays finite: an infinite penalty times a zero logit is NaN.
    let repetition = checked(
        "repetition_penalty",
        |p| p > 0.0 && p <= 100.0,
        "above 0 and at most 100",
    )?;
    if reply_format == ReplyFormat::Hy4 {
        for (name, value) in [("top_p", top_p), ("repetition_penalty", repetition)] {
            if value.is_some_and(|p| p as f32 == 0.0) {
                return Err(ApiError::bad_request(format!(
                    "{name} is too small to represent as a positive sampler value"
                )));
            }
        }
    }
    // vLLM/OpenAI conventions: -1 or 0 turns top-k off.
    let top_k = match obj.get("top_k").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => Some(
            value
                .as_i64()
                .filter(|k| *k >= -1)
                .ok_or_else(|| ApiError::bad_request("top_k must be an integer of -1 or more"))?,
        ),
    };
    let seed = match obj.get("seed").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => Some(
            value
                .as_u64()
                .or_else(|| value.as_i64().map(|seed| seed as u64))
                .ok_or_else(|| ApiError::bad_request("seed must be an integer"))?,
        ),
    };
    if let Some(min_p) = number(obj, "min_p")?
        && min_p != 0.0
    {
        return Err(ApiError::bad_request(format!(
            "min_p {min_p} is not supported: send 0 or leave it out ({IGNORE} and decode greedily)"
        )));
    }
    let sampling = Sampling {
        temperature: temperature.map_or(defaults.temperature, |t| t as f32),
        top_k: match (reply_format, top_k) {
            (_, None) => defaults.top_k,
            (ReplyFormat::Hy4, Some(k)) => hy4_top_k(k).map_err(ApiError::bad_request)?,
            (ReplyFormat::Qwen, Some(-1 | 0)) => TOP_K_MAX as u32,
            (ReplyFormat::Qwen, Some(k)) => k.min(TOP_K_MAX as i64) as u32,
        },
        top_p: top_p.map_or(defaults.top_p, |p| p as f32),
        repetition_penalty: repetition.map_or(defaults.repetition_penalty, |p| p as f32),
        presence_penalty: presence.map_or(defaults.presence_penalty, |p| p as f32),
        frequency_penalty: frequency.map_or(defaults.frequency_penalty, |p| p as f32),
        seed: seed.unwrap_or_else(random_seed),
    };
    if sampling.is_greedy() {
        let asks = [
            ("top_p", top_p.is_some_and(|p| p < 1.0)),
            ("top_k", top_k.is_some_and(|k| k >= 1)),
            ("presence_penalty", presence.is_some_and(|p| p != 0.0)),
            ("frequency_penalty", frequency.is_some_and(|p| p != 0.0)),
            ("repetition_penalty", repetition.is_some_and(|p| p != 1.0)),
        ];
        // On the resident Hy4 path penalties can change the greedy winner.
        // Valid top-k/top-p filters keep that winner at every cutoff.
        let resident_hy4 =
            reply_format == ReplyFormat::Hy4 && matches!(policy, SamplingPolicy::Sample { .. });
        if !resident_hy4 && let Some((key, _)) = asks.iter().find(|(_, set)| *set) {
            return Err(ApiError::bad_request(format!(
                "{key} asks for sampling, but the request's temperature is 0, which decodes \
                 greedily and ignores it: send a temperature above 0, or leave {key} out (or \
                 {IGNORE})"
            )));
        }
        return Ok(match reply_format {
            ReplyFormat::Hy4 => Sampling {
                seed: seed.unwrap_or(Sampling::GREEDY.seed),
                ..sampling
            },
            ReplyFormat::Qwen => Sampling::GREEDY,
        });
    }
    if policy == SamplingPolicy::GreedyOnly {
        return Err(ApiError::bad_request(format!(
            "temperature {} asks for sampling, which needs the batched path: this server runs \
             with --max-batch 1 and is greedy-only. Start it with --max-batch 2 or more, send \
             temperature 0 (or {IGNORE})",
            sampling.temperature
        )));
    }
    Ok(sampling)
}

/// `cached_tokens` are the prompt tokens a retained prefix supplied
/// (`--prefix-cache`), reported the way OpenAI reports prompt caching.
/// `reasoning_tokens` are the completion tokens up to and including
/// `</think>`; `None` (thinking off, or not counted) leaves the field out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: Option<usize>,
}

pub fn usage_json(usage: Usage) -> Value {
    let mut value = json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
    });
    if let Some(reasoning_tokens) = usage.reasoning_tokens {
        value["completion_tokens_details"] = json!({"reasoning_tokens": reasoning_tokens});
    }
    value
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

/// One returned tool call. A streamed one also carries its `index`.
pub fn tool_call_json(id: &str, call: &ToolCall) -> Value {
    json!({
        "id": id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    })
}

/// `tool_calls` are [`tool_call_json`] values; with any, `text` is the
/// content outside the calls and an empty one is reported as null.
pub fn completion_json(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    tool_calls: Vec<Value>,
    finish_reason: &str,
    usage: Usage,
) -> Value {
    let mut message = json!({"role": "assistant", "content": text});
    if !tool_calls.is_empty() {
        if text.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = Value::Array(tool_calls);
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": usage_json(usage),
    })
}

/// A completion whose message also carries the reply's reasoning.
pub fn with_reasoning(mut completion: Value, reasoning: &str) -> Value {
    completion["choices"][0]["message"]["reasoning_content"] = reasoning.into();
    completion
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
        parse_chat_request(
            body.as_bytes(),
            "qwen3.8-flash-next",
            128,
            4096,
            SamplingPolicy::GreedyOnly,
            false,
        )
    }

    #[test]
    fn sampling_and_message_errors_have_bad_request_status() {
        for fields in [
            r#""temperature": 0.8"#,
            r#""temperature": -1"#,
            r#""top_p": 2"#,
            r#""top_k": -2"#,
            r#""frequency_penalty": 3"#,
            r#""presence_penalty": -3"#,
            r#""reasoning_effort": 3"#,
            r#""tools": [{}]"#,
        ] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{fields}}}"#);
            assert_eq!(parse(&body).unwrap_err().status, 400, "{fields}");
        }
        assert_eq!(parse(r#"{"messages":[]}"#).unwrap_err().status, 400);
    }

    #[test]
    fn thinking_precedence_and_sampling_follow_the_request_mode() {
        for default in [false, true] {
            for (fields, expected) in [
                ("", default),
                (r#","reasoning_effort":"high""#, true),
                (r#","reasoning_effort":"none""#, false),
                (
                    r#","reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}"#,
                    false,
                ),
                (
                    r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#,
                    true,
                ),
            ] {
                let body = format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":12,"max_completion_tokens":3{fields}}}"#
                );
                let request = parse_chat_request(
                    body.as_bytes(),
                    "test",
                    128,
                    4096,
                    SamplingPolicy::MODEL_CARD,
                    default,
                )
                .unwrap();
                assert_eq!(request.thinking, expected);
                assert_eq!(request.max_tokens, 3);
                assert_eq!(
                    request.sampling.temperature,
                    if expected {
                        MODEL_CARD_THINKING.temperature
                    } else {
                        MODEL_CARD_NON_THINKING.temperature
                    }
                );
            }
        }
    }

    #[test]
    fn qwen4_and_qwen38_reasoning_effort_kwargs_and_assistant_reasoning_validate_cleanly() {
        // Explicit chat_template_kwargs.reasoning_effort accepts both Qwen3.8 (low/medium/xhigh)
        // and Qwen4 (low/high/xhigh/off) levels while rejecting unknown levels.
        for level in ["low", "medium", "high", "xhigh"] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"chat_template_kwargs":{{"enable_thinking":true,"reasoning_effort":"{level}"}}}}"#
            );
            let req = parse(&body).unwrap();
            assert!(req.thinking);
            assert_eq!(
                req.chat_template_kwargs.as_ref().unwrap()["reasoning_effort"],
                level
            );
        }
        // Qwen4 effort="off" in chat_template_kwargs disables thinking even when server default is on.
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"off"}}"#;
        let req = parse_chat_request(
            body.as_bytes(),
            "qwen4-35b-a3b",
            128,
            4096,
            SamplingPolicy::GreedyOnly,
            true,
        )
        .unwrap();
        assert!(!req.thinking);
        assert_eq!(
            req.chat_template_kwargs.as_ref().unwrap()["enable_thinking"],
            false
        );
        assert_eq!(
            req.chat_template_kwargs.as_ref().unwrap()["reasoning_effort"],
            "off"
        );
        // Unknown level in chat_template_kwargs.reasoning_effort is still rejected with 400.
        let bad = r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"turbo"}}"#;
        assert_eq!(parse(bad).unwrap_err().status, 400);

        // Multi-turn assistant message with reasoning_content stays native-eligible (native_fallback == false),
        // while assistant tool_calls still sets native_fallback == true.
        let multi = r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"r"},{"role":"user","content":"q2"}]}"#;
        let req = parse(multi).unwrap();
        assert!(!req.messages[1].native_fallback);
        assert_eq!(req.messages[1].extra["reasoning_content"], "r");

        let with_tool = r#"{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}"#;
        let req = parse(with_tool).unwrap();
        assert!(req.messages[1].native_fallback);
    }
}
