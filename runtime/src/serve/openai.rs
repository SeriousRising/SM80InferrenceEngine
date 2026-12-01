//! OpenAI-compatible chat-completion parsing and response shaping (pure,
//! no I/O). A request's sampling fields are honoured, or refused with a
//! 400 where the server cannot honour them; they are never silently
//! ignored without the operator's opt-in ([`SamplingPolicy`]).

use std::hash::{BuildHasher, Hasher};

use serde_json::{Map, Value, json};

use super::thinking::ReplyFormat;
use super::tool_calls::ToolCall;
use crate::executor::sample::{Sampling, TOP_K_MAX};

/// What the server does with a request's sampling fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplingPolicy {
    /// `--allow-nongreedy-as-greedy`: accept them unchecked and decode greedily.
    Ignore,
    /// `--max-batch 1`: the one-at-a-time path cannot sample, so a request
    /// that would is a 400.
    GreedyOnly,
    /// The batched path samples. A request that omits a field takes it
    /// from the set of its reply mode. `--temperature`, `--top-p` and
    /// `--top-k` give both modes one set ([`SamplingPolicy::flags`]);
    /// `--model-card-sampling` gives [`SamplingPolicy::MODEL_CARD`].
    Sample {
        thinking: Sampling,
        non_thinking: Sampling,
    },
}

/// The model card's recommended sampling for a reply that thinks.
pub const MODEL_CARD_THINKING: Sampling = Sampling {
    temperature: 1.0,
    top_k: 20,
    top_p: 0.95,
    ..Sampling::GREEDY
};

/// The model card's recommended sampling for a reply that does not think.
pub const MODEL_CARD_NON_THINKING: Sampling = Sampling {
    temperature: 0.7,
    top_k: 20,
    top_p: 0.8,
    presence_penalty: 1.5,
    ..Sampling::GREEDY
};

impl SamplingPolicy {
    /// `--model-card-sampling`.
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
    /// Flattened text; empty for an assistant message without content.
    pub content: String,
    /// The request had fields or content forms outside native text-only chat.
    pub native_fallback: bool,
    /// `tool_calls` (each call's `arguments` as an object, which is what
    /// the chat template iterates), `tool_call_id`, `name` and
    /// `reasoning_content`, handed to the template as they are.
    pub extra: Map<String, Value>,
}

impl Message {
    /// The message as the chat template receives it.
    pub fn to_json(&self) -> Value {
        let mut message = self.extra.clone();
        message.insert("role".to_owned(), self.role.as_str().into());
        message.insert("content".to_owned(), self.content.as_str().into());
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
fn template_tool_call(call: &Value, message: usize) -> Result<Value, ApiError> {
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
const INKLING2_EFFORT_OFF: [&str; 3] = ["none", "off", "disabled"];
const INKLING2_EFFORT_ON: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];
const INKLING2_TEMPLATE_EFFORTS: [&str; 7] =
    ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

fn valid_effort_number(value: &Value) -> Option<f64> {
    let number = value.as_f64()?;
    (number.is_finite() && (0.0..=0.99).contains(&number)).then_some(number)
}

fn parse_inkling2_effort(
    value: &Value,
    field_name: &str,
    allow_aliases: bool,
) -> Result<(bool, Value), ApiError> {
    if let Some(number) = valid_effort_number(value) {
        return Ok((number > 0.0, json!(number)));
    }
    if let Some(level) = value.as_str() {
        let trimmed = level.trim();
        if INKLING2_EFFORT_ON.contains(&trimmed) {
            return Ok((true, trimmed.into()));
        }
        if trimmed == "none" {
            return Ok((
                false,
                if allow_aliases {
                    json!(0.0)
                } else {
                    "none".into()
                },
            ));
        }
        if allow_aliases && INKLING2_EFFORT_OFF.contains(&trimmed) {
            return Ok((false, json!(0.0)));
        }
    }
    if allow_aliases {
        Err(ApiError::bad_request(format!(
            "{field_name} {value} is not supported: send one of {INKLING2_EFFORT_ON:?} \
             to think, one of {INKLING2_EFFORT_OFF:?} not to, or a number in 0.0..=0.99"
        )))
    } else {
        Err(ApiError::bad_request(format!(
            "{field_name} {value} is not valid for Inkling-2: \
             send one of {INKLING2_TEMPLATE_EFFORTS:?} or a number in 0.0..=0.99"
        )))
    }
}

/// Whether a request thinks: an explicit
/// `chat_template_kwargs.enable_thinking`, else `reasoning_effort`,
/// else the server default (`--thinking`).
fn decide_thinking(
    obj: &Map<String, Value>,
    chat_template_kwargs: Option<&Value>,
    default_thinking: bool,
    reply_format: ReplyFormat,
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
    match reply_format {
        ReplyFormat::Qwen => match obj.get("reasoning_effort") {
            None | Some(Value::Null) => Ok(default_thinking),
            Some(Value::String(effort)) if EFFORT_OFF.contains(&effort.as_str()) => Ok(false),
            Some(Value::String(effort)) if EFFORT_ON.contains(&effort.as_str()) => Ok(true),
            Some(effort) => Err(ApiError::bad_request(format!(
                "reasoning_effort {effort} is not supported: send one of {EFFORT_ON:?} to think \
                 or one of {EFFORT_OFF:?} not to"
            ))),
        },
        ReplyFormat::Inkling2 => {
            if let Some(kwargs_effort) = chat_template_kwargs
                .and_then(|kwargs| kwargs.get("reasoning_effort"))
                .filter(|value| !value.is_null())
            {
                let (thinks, _) = parse_inkling2_effort(
                    kwargs_effort,
                    "chat_template_kwargs.reasoning_effort",
                    false,
                )?;
                return Ok(thinks);
            }
            match obj.get("reasoning_effort") {
                None | Some(Value::Null) => Ok(default_thinking),
                Some(effort) => {
                    let (thinks, _) = parse_inkling2_effort(effort, "reasoning_effort", true)?;
                    Ok(thinks)
                }
            }
        }
    }
}

/// The levels the Qwen chat template renders; it raises on any other.
const TEMPLATE_EFFORTS: [&str; 3] = ["low", "medium", "xhigh"];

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

/// The Inkling-2 template effort value for a request's top-level
/// `reasoning_effort`, when that is a thinking level.
fn inkling2_template_effort(obj: &Map<String, Value>) -> Option<Value> {
    let effort = obj.get("reasoning_effort")?;
    if let Some(level) = effort.as_str() {
        let trimmed = level.trim();
        return INKLING2_EFFORT_ON
            .contains(&trimmed)
            .then(|| trimmed.into());
    }
    valid_effort_number(effort)
        .filter(|number| *number > 0.0)
        .map(|number| json!(number))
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

/// Parses and validates one `POST /v1/chat/completions` body under `reply_format`.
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
    for (index, raw) in raw_messages.iter().enumerate() {
        let item = raw
            .as_object()
            .ok_or_else(|| ApiError::bad_request("each message must be an object"))?;
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .filter(|role| !role.is_empty())
            .ok_or_else(|| ApiError::bad_request("each message needs a string role"))?;
        let content = match item.get("content") {
            // An assistant turn that only calls tools has no content.
            None | Some(Value::Null) if role == "assistant" => String::new(),
            None => return Err(ApiError::bad_request("each message needs content")),
            Some(content) => content_text(content)?,
        };
        let mut extra = Map::new();
        for key in ["tool_call_id", "name", "reasoning_content"] {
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
                    .map(|call| template_tool_call(call, index))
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
                || item
                    .keys()
                    .any(|key| !matches!(key.as_str(), "role" | "content")),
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
    let chat_template_kwargs = match obj.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(value @ Value::Object(_)) => Some(value.clone()),
        Some(_) => {
            return Err(ApiError::bad_request(
                "chat_template_kwargs must be an object",
            ));
        }
    };
    let thinking = decide_thinking(
        obj,
        chat_template_kwargs.as_ref(),
        default_thinking,
        reply_format,
    )?;
    let mut chat_template_kwargs = chat_template_kwargs.unwrap_or_else(|| json!({}));
    chat_template_kwargs["enable_thinking"] = thinking.into();
    match reply_format {
        ReplyFormat::Qwen => {
            if thinking {
                match chat_template_kwargs.get("reasoning_effort") {
                    None => {
                        if let Some(level) = template_effort(obj) {
                            chat_template_kwargs["reasoning_effort"] = level.into();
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
        }
        ReplyFormat::Inkling2 => {
            let kwargs_effort = chat_template_kwargs
                .get("reasoning_effort")
                .filter(|value| !value.is_null())
                .cloned();
            if chat_template_kwargs
                .get("reasoning_effort")
                .is_some_and(Value::is_null)
                && let Some(map) = chat_template_kwargs.as_object_mut()
            {
                map.remove("reasoning_effort");
            }
            if let Some(level) = kwargs_effort {
                let (effort_thinks, normalized) =
                    parse_inkling2_effort(&level, "chat_template_kwargs.reasoning_effort", false)?;
                if !thinking {
                    chat_template_kwargs["reasoning_effort"] = json!(0.0);
                } else if !effort_thinks {
                    return Err(ApiError::bad_request(
                        "chat_template_kwargs.enable_thinking=true conflicts with \
                         chat_template_kwargs.reasoning_effort=0",
                    ));
                } else {
                    chat_template_kwargs["reasoning_effort"] = normalized;
                }
            } else if !thinking {
                chat_template_kwargs["reasoning_effort"] = json!(0.0);
            } else if let Some(level) = inkling2_template_effort(obj) {
                chat_template_kwargs["reasoning_effort"] = level;
            }
        }
    }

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

    let sampling = request_sampling(obj, sampling, thinking)?;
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

    Ok(ChatRequest {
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
/// `top_k` above [`TOP_K_MAX`], or off (-1, 0, absent), means
/// `TOP_K_MAX`: the sampler only ever sees that many candidates.
///
/// Never silently greedy: a request that ends at temperature 0 but
/// itself sets a sampling value (`top_p` below 1, `top_k` of 1 or more,
/// any penalty) is a 400, and so is a sampled request on a server that
/// cannot sample. `min_p` other than 0 is not supported.
fn request_sampling(
    obj: &serde_json::Map<String, Value>,
    policy: SamplingPolicy,
    thinking: bool,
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
        top_k: match top_k {
            None => defaults.top_k,
            Some(k) if k >= 1 => k.min(TOP_K_MAX as i64) as u32,
            Some(_) => TOP_K_MAX as u32,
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
        if let Some((key, _)) = asks.iter().find(|(_, set)| *set) {
            return Err(ApiError::bad_request(format!(
                "{key} asks for sampling, but the request's temperature is 0, which decodes \
                 greedily and ignores it: send a temperature above 0, or leave {key} out (or \
                 {IGNORE})"
            )));
        }
        return Ok(Sampling::GREEDY);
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
    fn native_tokenizer_fallback_keeps_the_existing_helper_message() {
        let request = parse(
            r#"{"messages":[
                {"role":"user","content":"plain"},
                {"role":"user","content":"unknown","custom":"value"},
                {"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":" two"}]},
                {"role":"assistant","content":null}
            ]}"#,
        ).unwrap();
        assert!(!request.messages[0].native_fallback);
        assert!(request.messages[1..].iter().all(|msg| msg.native_fallback));
        let helper_messages: Vec<_> = request.messages.iter().map(Message::to_json).collect();
        assert_eq!(
            helper_messages,
            [
                json!({"role":"user","content":"plain"}),
                json!({"role":"user","content":"unknown"}),
                json!({"role":"user","content":"one two"}),
                json!({"role":"assistant","content":""}),
            ]
        );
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
    fn huge_max_tokens_is_clamped_to_the_context_at_parse_time() {
        // Regression (H1): u64::MAX used to wrap the context check in
        // release and then panic Vec::with_capacity on the worker.
        for body in [
            r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":18446744073709551615}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":18446744073709551615}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":4097}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":65536}"#,
        ] {
            assert_eq!(parse(body).unwrap().max_tokens, 4096, "{body}");
        }
        // Up to the context the cap is kept (the worker fits it to the
        // room the prompt leaves), and neutral sampling values pass.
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
            SamplingPolicy::Ignore,
            false,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 128);
        assert_eq!(req.sampling, Sampling::GREEDY);
    }

    fn sampled(fields: &str, policy: SamplingPolicy) -> Result<Sampling, ApiError> {
        sampled_in_mode(fields, policy, false)
    }

    fn sampled_in_mode(
        fields: &str,
        policy: SamplingPolicy,
        default_thinking: bool,
    ) -> Result<Sampling, ApiError> {
        parse_chat_request(
            format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{fields}}}"#).as_bytes(),
            "qwen3.8-flash-next",
            128,
            4096,
            policy,
            default_thinking,
        )
        .map(|request| request.sampling)
    }

    /// A batched server started without sampling flags.
    const BATCHED: SamplingPolicy = SamplingPolicy::flags(Sampling::GREEDY);

    #[test]
    fn each_sampling_field_parses_and_is_range_checked() {
        let all = sampled(
            r#","temperature":0.5,"top_p":0.9,"top_k":20,"seed":42,"presence_penalty":0.5,
                "frequency_penalty":-0.25,"repetition_penalty":1.25"#,
            BATCHED,
        )
        .unwrap();
        assert_eq!(
            all,
            Sampling {
                temperature: 0.5,
                top_k: 20,
                top_p: 0.9,
                repetition_penalty: 1.25,
                presence_penalty: 0.5,
                frequency_penalty: -0.25,
                seed: 42,
            }
        );
        // top_k above the 64 candidates, or off, means all 64.
        for (top_k, kept) in [
            ("1", 1),
            ("64", 64),
            ("65", 64),
            ("100000", 64),
            ("-1", 64),
            ("0", 64),
            ("null", 64),
        ] {
            let got = sampled(&format!(r#","temperature":1,"top_k":{top_k}"#), BATCHED).unwrap();
            assert_eq!(got.top_k, kept, "top_k {top_k}");
        }
        // A negative seed is a seed; without one each request gets its own.
        let negative = sampled(r#","temperature":1,"seed":-1"#, BATCHED).unwrap();
        assert_eq!(negative.seed, u64::MAX);
        let unseeded: Vec<u64> = (0..4)
            .map(|_| sampled(r#","temperature":1"#, BATCHED).unwrap().seed)
            .collect();
        assert!(
            unseeded.windows(2).any(|pair| pair[0] != pair[1]),
            "{unseeded:?}"
        );
        // Neutral values are plain greedy, whatever the seed.
        let neutral = sampled(
            r#","temperature":0,"top_p":1.0,"top_k":-1,"seed":9,"presence_penalty":0,
                "frequency_penalty":0.0,"repetition_penalty":1.0,"min_p":0"#,
            BATCHED,
        )
        .unwrap();
        assert_eq!(neutral, Sampling::GREEDY);
        for fields in [
            r#","temperature":-0.1"#,
            r#","temperature":1e-9"#,
            r#","temperature":101.0"#,
            r#","temperature":"hot""#,
            r#","temperature":1,"top_p":0"#,
            r#","temperature":1,"top_p":1.5"#,
            r#","temperature":1,"top_p":-0.5"#,
            r#","temperature":1,"top_k":-2"#,
            r#","temperature":1,"top_k":1.5"#,
            r#","temperature":1,"top_k":"many""#,
            r#","temperature":1,"presence_penalty":2.5"#,
            r#","temperature":1,"frequency_penalty":-3"#,
            r#","temperature":1,"repetition_penalty":0"#,
            r#","temperature":1,"repetition_penalty":-1"#,
            r#","temperature":1,"seed":1.5"#,
            r#","temperature":1,"seed":"lucky""#,
            r#","temperature":1,"min_p":0.05"#,
        ] {
            let error = sampled(fields, BATCHED).unwrap_err();
            assert_eq!(error.status, 400, "{fields}");
        }
    }

    #[test]
    fn omitted_sampling_fields_take_the_server_flags() {
        let flags = Sampling {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            ..Sampling::GREEDY
        };
        let policy = SamplingPolicy::flags(flags);
        let plain = sampled("", policy).unwrap();
        assert_eq!(
            plain,
            Sampling {
                seed: plain.seed,
                ..flags
            }
        );
        // The request's own fields win, one by one.
        let own = sampled(r#","temperature":0.5,"top_k":5,"seed":1"#, policy).unwrap();
        assert_eq!(
            own,
            Sampling {
                temperature: 0.5,
                top_k: 5,
                seed: 1,
                ..flags
            }
        );
        assert_eq!(sampled(r#","top_k":0"#, policy).unwrap().top_k, 64);
        assert_eq!(sampled(r#","top_p":1"#, policy).unwrap().top_p, 1.0);
        // temperature 0 stays greedy on a sampling server (the bench body).
        assert_eq!(
            sampled(
                r#","temperature":0,"top_p":1.0,"top_k":-1,"seed":0"#,
                policy
            )
            .unwrap(),
            Sampling::GREEDY
        );
        // Without flags a request that sends nothing is greedy, as before.
        assert_eq!(sampled("", BATCHED).unwrap(), Sampling::GREEDY);
        assert_eq!(
            sampled("", SamplingPolicy::GreedyOnly).unwrap(),
            Sampling::GREEDY
        );
    }

    #[test]
    fn model_card_defaults_follow_the_reply_mode_field_by_field() {
        let card = SamplingPolicy::MODEL_CARD;
        let thinking = Sampling {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 7,
        };
        let non_thinking = Sampling {
            temperature: 0.7,
            top_p: 0.8,
            presence_penalty: 1.5,
            ..thinking
        };
        // The mode is the request's own decision, else the server default.
        for (mode_fields, default_thinking, expected) in [
            ("", true, thinking),
            ("", false, non_thinking),
            (r#","reasoning_effort":"high""#, false, thinking),
            (r#","reasoning_effort":"none""#, true, non_thinking),
            (
                r#","chat_template_kwargs":{"enable_thinking":true}"#,
                false,
                thinking,
            ),
            (
                r#","chat_template_kwargs":{"enable_thinking":false}"#,
                true,
                non_thinking,
            ),
        ] {
            let resolve = |fields: &str| {
                sampled_in_mode(
                    &format!(r#"{mode_fields},"seed":7{fields}"#),
                    card,
                    default_thinking,
                )
                .unwrap_or_else(|error| panic!("{mode_fields} {fields}: {error:?}"))
            };
            assert_eq!(resolve(""), expected, "{mode_fields}");
            // A field the request sends wins; the others keep the mode's value.
            for (fields, sent) in [
                (
                    r#","temperature":0.3"#,
                    Sampling {
                        temperature: 0.3,
                        ..expected
                    },
                ),
                (
                    r#","top_p":0.5"#,
                    Sampling {
                        top_p: 0.5,
                        ..expected
                    },
                ),
                (
                    r#","top_k":5"#,
                    Sampling {
                        top_k: 5,
                        ..expected
                    },
                ),
                (
                    r#","top_k":0"#,
                    Sampling {
                        top_k: 64,
                        ..expected
                    },
                ),
                (
                    r#","presence_penalty":0.25"#,
                    Sampling {
                        presence_penalty: 0.25,
                        ..expected
                    },
                ),
                (
                    r#","presence_penalty":0"#,
                    Sampling {
                        presence_penalty: 0.0,
                        ..expected
                    },
                ),
                (
                    r#","frequency_penalty":0.5"#,
                    Sampling {
                        frequency_penalty: 0.5,
                        ..expected
                    },
                ),
                (
                    r#","repetition_penalty":1.1"#,
                    Sampling {
                        repetition_penalty: 1.1,
                        ..expected
                    },
                ),
            ] {
                assert_eq!(resolve(fields), sent, "{mode_fields} {fields}");
            }
            // The request's own temperature 0 is greedy: the default
            // presence penalty is not something the request asked for.
            assert_eq!(resolve(r#","temperature":0"#), Sampling::GREEDY);
            // A sampling value the request itself sends beside it is still a 400.
            for fields in [r#","top_p":0.8"#, r#","presence_penalty":1.5"#] {
                let error = sampled_in_mode(
                    &format!(r#"{mode_fields},"temperature":0{fields}"#),
                    card,
                    default_thinking,
                )
                .unwrap_err();
                assert_eq!(error.status, 400, "{mode_fields} {fields}");
            }
        }
    }

    #[test]
    fn a_request_the_server_cannot_sample_is_a_400() {
        // --max-batch 1: the solo path is greedy only.
        let error = sampled(r#","temperature":0.7"#, SamplingPolicy::GreedyOnly).unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains("--max-batch 2"), "{error:?}");
        // Batched, but the request ends at temperature 0 and still sets a
        // sampling value: refused, not decoded greedily behind its back.
        for fields in [
            r#","top_p":0.9"#,
            r#","top_k":20"#,
            r#","temperature":0,"presence_penalty":0.5"#,
            r#","frequency_penalty":0.5"#,
            r#","repetition_penalty":1.1"#,
        ] {
            let error = sampled(fields, BATCHED).unwrap_err();
            assert_eq!(error.status, 400, "{fields}");
            assert!(error.message.contains("temperature"), "{fields}: {error:?}");
        }
        // The operator opt-in ignores every sampling field, unchecked.
        assert_eq!(
            sampled(
                r#","temperature":0.7,"top_p":7,"min_p":0.05,"seed":"x""#,
                SamplingPolicy::Ignore
            )
            .unwrap(),
            Sampling::GREEDY
        );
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
    fn agent_harness_request_parses_with_tools_and_tool_history() {
        // What Hermes and the DeepSeek harness send on a second turn.
        let req = parse(
            r#"{"model":"qwen3.8-flash-next","stream":true,"stream_options":{"include_usage":true},
                "max_tokens":65536,"reasoning_effort":"high","store":false,
                "tools":[{"type":"function","function":{"name":"read_file","description":"Read a file",
                    "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
                "messages":[
                    {"role":"system","content":"sys"},
                    {"role":"user","content":"open it"},
                    {"role":"assistant","content":null,"reasoning_content":"I should read it",
                     "tool_calls":[{"id":"call_1","type":"function",
                        "function":{"name":"read_file","arguments":"{\"path\": \"a.txt\", \"lines\": [1, 2]}"}}]},
                    {"role":"tool","tool_call_id":"call_1","name":"read_file","content":"hello"},
                    {"role":"assistant","content":"done","tool_calls":[]}]}"#,
        )
        .unwrap();
        assert_eq!(req.max_tokens, 4096);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0]["function"]["name"], "read_file");
        let rendered: Vec<Value> = req.messages.iter().map(Message::to_json).collect();
        assert_eq!(
            rendered[2..],
            [
                // Null content is empty text; arguments are an object.
                json!({"role": "assistant", "content": "", "reasoning_content": "I should read it",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {
                        "name": "read_file", "arguments": {"path": "a.txt", "lines": [1, 2]}}}]}),
                json!({"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "hello"}),
                json!({"role": "assistant", "content": "done"}),
            ]
        );
        // A plain message renders as role and content only, as before tools.
        assert_eq!(rendered[1], json!({"role": "user", "content": "open it"}));
    }

    #[test]
    fn tools_and_tool_choice_forms() {
        let with = |extra: &str| {
            parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#
            ))
        };
        let tool = r#"{"type":"function","function":{"name":"f"}}"#;
        for none in [
            String::new(),
            r#","tools":[]"#.to_owned(),
            r#","tools":null,"tool_choice":null"#.to_owned(),
            r#","tools":[],"tool_choice":"auto""#.to_owned(),
            // "none" renders and answers as a request without tools.
            format!(r#","tools":[{tool}],"tool_choice":"none""#),
        ] {
            assert!(with(&none).unwrap().tools.is_empty(), "{none}");
        }
        for some in [
            format!(r#","tools":[{tool}]"#),
            format!(r#","tools":[{tool}],"tool_choice":"auto""#),
        ] {
            assert_eq!(with(&some).unwrap().tools.len(), 1, "{some}");
        }
        for (bad, says) in [
            (
                format!(r#","tools":[{tool}],"tool_choice":"required""#),
                "tool_choice",
            ),
            (
                format!(
                    r#","tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"f"}}}}"#
                ),
                "tool_choice",
            ),
            (
                r#","tools":{"type":"function"}"#.to_owned(),
                "tools must be a list",
            ),
            (r#","tools":[{"type":"function"}]"#.to_owned(), "tools[0]"),
            (
                format!(r#","tools":[{tool},{{"type":"retrieval","function":{{"name":"g"}}}}]"#),
                "tools[1]",
            ),
            (
                r#","tools":[{"type":"function","function":{"name":"f","parameters":[]}}]"#
                    .to_owned(),
                "tools[0]",
            ),
        ] {
            let error = with(&bad).unwrap_err();
            assert_eq!(error.status, 400, "{bad}");
            assert!(error.message.contains(says), "{bad}: {error}");
        }
    }

    #[test]
    fn tool_history_errors_name_the_message() {
        let with = |assistant: &str| {
            parse(&format!(
                r#"{{"messages":[{{"role":"user","content":"x"}},{assistant}]}}"#
            ))
        };
        let call = |arguments: &str| {
            format!(
                r#"{{"role":"assistant","content":null,"tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":{arguments}}}}}]}}"#
            )
        };
        for arguments in [r#""not json""#, r#""[1, 2]""#, r#""7""#, "7", "[]"] {
            let error = with(&call(arguments)).unwrap_err();
            assert_eq!(error.status, 400, "{arguments}");
            assert!(
                error.message.contains("messages[1]") && error.message.contains("JSON object"),
                "{arguments}: {error}"
            );
        }
        // An object, and the empty text clients send for no arguments, pass.
        for (arguments, expected) in [
            (r#"{"a": 1}"#, json!({"a": 1})),
            (r#""""#, json!({})),
            ("null", json!({})),
        ] {
            let req = with(&call(arguments)).unwrap();
            assert_eq!(
                req.messages[1].extra["tool_calls"][0]["function"]["arguments"], expected,
                "{arguments}"
            );
        }
        for (bad, says) in [
            (
                r#"{"role":"assistant","content":null,"tool_calls":{}}"#,
                "messages[1].tool_calls",
            ),
            (
                r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c"}]}"#,
                "messages[1].tool_calls",
            ),
            (
                r#"{"role":"tool","content":"r","tool_call_id":5}"#,
                "messages[1].tool_call_id",
            ),
            (
                r#"{"role":"assistant","content":"a","reasoning_content":[]}"#,
                "messages[1].reasoning_content",
            ),
            // Only an assistant message may leave content out.
            (r#"{"role":"tool","tool_call_id":"c"}"#, "content"),
            (r#"{"role":"user","content":null}"#, "content"),
        ] {
            let error = with(bad).unwrap_err();
            assert_eq!(error.status, 400, "{bad}");
            assert!(error.message.contains(says), "{bad}: {error}");
        }
    }

    #[test]
    fn completion_with_tool_calls_has_null_content_only_when_there_is_none() {
        let counts = Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            cached_tokens: 0,
            reasoning_tokens: None,
        };
        let call = ToolCall {
            name: "f".into(),
            arguments: r#"{"a":1}"#.into(),
        };
        let entry = tool_call_json("call_9", &call);
        assert_eq!(
            entry,
            json!({"id": "call_9", "type": "function",
                "function": {"name": "f", "arguments": "{\"a\":1}"}})
        );
        let only = completion_json("c", 7, "m", "", vec![entry.clone()], "tool_calls", counts);
        assert_eq!(
            only["choices"][0]["message"],
            json!({"role": "assistant", "content": null, "tool_calls": [entry]})
        );
        let both = completion_json("c", 7, "m", "text", vec![entry], "tool_calls", counts);
        assert_eq!(both["choices"][0]["message"]["content"], "text");
        // No calls: the message is what it was before tools existed.
        let plain = completion_json("c", 7, "m", "", Vec::new(), "stop", counts);
        assert_eq!(
            plain["choices"][0]["message"],
            json!({"role": "assistant", "content": ""})
        );
    }

    #[test]
    fn thinking_is_decided_by_kwargs_then_effort_then_the_server_default() {
        let decide = |extra: &str, default_thinking: bool| {
            parse_chat_request(
                format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes(),
                "qwen3.8-flash-next",
                128,
                4096,
                SamplingPolicy::GreedyOnly,
                default_thinking,
            )
        };
        let kwargs =
            |enable: &str| format!(r#","chat_template_kwargs":{{"enable_thinking":{enable}}}"#);
        let effort = |effort: &str| format!(r#","reasoning_effort":{effort}"#);
        for default_thinking in [false, true] {
            // Neither field (or nulls): the server default.
            for neither in [
                String::new(),
                effort("null"),
                kwargs("null"),
                r#","chat_template_kwargs":{"preserve_thinking":true}"#.to_owned(),
            ] {
                let req = decide(&neither, default_thinking).unwrap();
                assert_eq!(req.thinking, default_thinking, "{neither}");
            }
            for (value, thinks) in [
                ("none", false),
                ("off", false),
                ("minimal", false),
                ("disabled", false),
                ("low", true),
                ("medium", true),
                ("high", true),
                ("xhigh", true),
                ("max", true),
            ] {
                let quoted = format!("{value:?}");
                let req = decide(&effort(&quoted), default_thinking).unwrap();
                assert_eq!(req.thinking, thinks, "{value}");
                // An explicit enable_thinking wins over the effort, both ways.
                for explicit in [false, true] {
                    let both = kwargs(&explicit.to_string()) + &effort(&quoted);
                    let req = decide(&both, default_thinking).unwrap();
                    assert_eq!(req.thinking, explicit, "{both}");
                }
            }
            for bad in ["\"extreme\"", "\"High\"", "\"\"", "3", "true"] {
                let error = decide(&effort(bad), default_thinking).unwrap_err();
                assert_eq!(error.status, 400, "{bad}");
                for accepted in EFFORT_ON.iter().chain(&EFFORT_OFF) {
                    assert!(error.message.contains(accepted), "{bad}: {error}");
                }
                // Not consulted under an explicit enable_thinking.
                let both = kwargs("false") + &effort(bad);
                assert!(!decide(&both, default_thinking).unwrap().thinking);
            }
            for bad in ["\"true\"", "1", "[]"] {
                let error = decide(&kwargs(bad), default_thinking).unwrap_err();
                assert_eq!(error.status, 400, "{bad}");
                assert!(error.message.contains("enable_thinking"), "{error}");
            }
            // A null enable_thinking is no decision: the effort decides.
            for (value, thinks) in [("\"none\"", false), ("\"high\"", true)] {
                let both = kwargs("null") + &effort(value);
                assert_eq!(decide(&both, default_thinking).unwrap().thinking, thinks);
            }
        }
        // The template is always told, and the other kwargs are kept.
        let req = decide(
            r#","reasoning_effort":"high","chat_template_kwargs":{"preserve_thinking":true}"#,
            false,
        )
        .unwrap();
        assert_eq!(
            req.chat_template_kwargs,
            Some(json!({"preserve_thinking": true, "enable_thinking": true,
                "reasoning_effort": "xhigh"}))
        );
        let req = decide("", false).unwrap();
        assert_eq!(
            req.chat_template_kwargs,
            Some(json!({"enable_thinking": false}))
        );
    }

    #[test]
    fn effort_level_reaches_the_template_as_one_of_its_own() {
        let kwargs = |extra: &str, default_thinking: bool| {
            parse_chat_request(
                format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes(),
                "qwen3.8-flash-next",
                128,
                4096,
                SamplingPolicy::GreedyOnly,
                default_thinking,
            )
            .map(|req| req.chat_template_kwargs.unwrap())
        };
        for (sent, level) in [
            ("low", "low"),
            ("medium", "medium"),
            ("high", "xhigh"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ] {
            let effort = format!(r#","reasoning_effort":"{sent}""#);
            for default_thinking in [false, true] {
                assert_eq!(
                    kwargs(&effort, default_thinking).unwrap(),
                    json!({"enable_thinking": true, "reasoning_effort": level}),
                    "{sent}"
                );
            }
            // With thinking on by enable_thinking the level still passes.
            let on = effort.clone() + r#","chat_template_kwargs":{"enable_thinking":true}"#;
            assert_eq!(kwargs(&on, false).unwrap()["reasoning_effort"], level);
            // Thinking off: no level.
            let off = effort + r#","chat_template_kwargs":{"enable_thinking":false}"#;
            assert_eq!(
                kwargs(&off, true).unwrap(),
                json!({"enable_thinking": false})
            );
        }
        // Thinking on without an effort: the template's default applies.
        for on in [
            "",
            r#","chat_template_kwargs":{"enable_thinking":true}"#,
            r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#,
        ] {
            assert_eq!(
                kwargs(on, true).unwrap(),
                json!({"enable_thinking": true}),
                "{on}"
            );
        }
        for off in ["", r#","reasoning_effort":"none""#] {
            assert_eq!(
                kwargs(off, false).unwrap(),
                json!({"enable_thinking": false})
            );
        }
        // The client's own key wins, untouched.
        assert_eq!(
            kwargs(
                r#","reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"}"#,
                false
            )
            .unwrap(),
            json!({"enable_thinking": true, "reasoning_effort": "low"})
        );
        // A level the template would raise on is refused here.
        for bad in ["\"high\"", "\"none\"", "3", "null"] {
            let extra = format!(r#","chat_template_kwargs":{{"reasoning_effort":{bad}}}"#);
            let error = kwargs(&extra, true).unwrap_err();
            assert_eq!(error.status, 400, "{bad}");
            assert!(
                error
                    .message
                    .contains("chat_template_kwargs.reasoning_effort")
                    && error.message.contains("xhigh"),
                "{error}"
            );
            // The template does not read it with thinking off.
            assert_eq!(kwargs(&extra, false).unwrap()["enable_thinking"], false);
        }
    }

    #[test]
    fn reasoning_shapes_in_usage_and_message() {
        let counts = Usage {
            prompt_tokens: 3,
            completion_tokens: 9,
            cached_tokens: 0,
            reasoning_tokens: Some(6),
        };
        assert_eq!(
            usage_json(counts),
            json!({"prompt_tokens": 3, "completion_tokens": 9, "total_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 6}})
        );
        let done = completion_json("c", 7, "m", "4", Vec::new(), "stop", counts);
        assert_eq!(
            with_reasoning(done, "2+2")["choices"][0]["message"],
            json!({"role": "assistant", "content": "4", "reasoning_content": "2+2"})
        );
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
            reasoning_tokens: None,
        };
        assert_eq!(usage_json(counts)["total_tokens"], 16);
        // Without reasoning the usage is what it was before thinking.
        assert_eq!(
            usage_json(counts),
            json!({"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16,
                "prompt_tokens_details": {"cached_tokens": 8}})
        );
        let usage = usage_chunk_json("chatcmpl-1", 7, "m", counts);
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["completion_tokens"], 5);
        let done = completion_json("chatcmpl-1", 7, "m", "hi", Vec::new(), "stop", counts);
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

    #[test]
    fn inkling2_reasoning_effort_supports_strings_and_floats() {
        let parse_i2 = |extra: &str, default_thinking: bool| {
            parse_chat_request_with_format(
                format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes(),
                "inkling-2-mini",
                128,
                4096,
                SamplingPolicy::GreedyOnly,
                default_thinking,
                ReplyFormat::Inkling2,
            )
        };
        for (sent, thinks, expected_effort) in [
            (r#""none""#, false, Some(json!(0.0))),
            (r#""off""#, false, Some(json!(0.0))),
            (r#""disabled""#, false, Some(json!(0.0))),
            (r#""minimal""#, true, Some(json!("minimal"))),
            (r#""low""#, true, Some(json!("low"))),
            (r#""medium""#, true, Some(json!("medium"))),
            (r#""high""#, true, Some(json!("high"))),
            (r#""xhigh""#, true, Some(json!("xhigh"))),
            (r#""max""#, true, Some(json!("max"))),
            ("0", false, Some(json!(0.0))),
            ("0.0", false, Some(json!(0.0))),
            ("0.1", true, Some(json!(0.1))),
            ("0.5", true, Some(json!(0.5))),
            ("0.99", true, Some(json!(0.99))),
        ] {
            let req = parse_i2(&format!(r#","reasoning_effort":{sent}"#), false).unwrap();
            assert_eq!(req.thinking, thinks, "{sent}");
            let kwargs = req.chat_template_kwargs.unwrap();
            assert_eq!(
                kwargs.get("reasoning_effort").cloned(),
                expected_effort,
                "{sent}"
            );
        }
        // Default thinking off -> reasoning_effort 0.0; default thinking on -> omitted (template uses 0.9).
        assert_eq!(
            parse_i2("", false).unwrap().chat_template_kwargs.unwrap(),
            json!({"enable_thinking": false, "reasoning_effort": 0.0})
        );
        assert_eq!(
            parse_i2("", true).unwrap().chat_template_kwargs.unwrap(),
            json!({"enable_thinking": true})
        );
        // Client chat_template_kwargs.reasoning_effort reconciles with request.thinking.
        for (valid, default_thinking, expected_thinking, expected_kwarg) in [
            (r#""high""#, false, true, json!("high")),
            (r#""minimal""#, false, true, json!("minimal")),
            (r#""none""#, true, false, json!(0.0)),
            ("0.0", true, false, json!(0.0)),
            ("0.75", false, true, json!(0.75)),
            ("0.99", false, true, json!(0.99)),
        ] {
            let extra = format!(r#","chat_template_kwargs":{{"reasoning_effort":{valid}}}"#);
            let req = parse_i2(&extra, default_thinking).unwrap();
            assert_eq!(req.thinking, expected_thinking, "{valid}");
            assert_eq!(
                req.chat_template_kwargs.unwrap()["reasoning_effort"],
                expected_kwarg,
                "{valid}"
            );
        }
        // Explicit enable_thinking=false overrides kwargs.reasoning_effort so prompt & runtime agree.
        let disabled = parse_i2(
            r#","chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"high"}"#,
            true,
        )
        .unwrap();
        assert!(!disabled.thinking);
        assert_eq!(
            disabled.chat_template_kwargs.unwrap()["reasoning_effort"],
            json!(0.0)
        );
        // Explicit enable_thinking=true with kwargs.reasoning_effort=none/0 is rejected as conflicting.
        assert_eq!(
            parse_i2(
                r#","chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"none"}"#,
                true,
            )
            .unwrap_err()
            .status,
            400
        );
        // chat_template_kwargs.reasoning_effort=null is treated as omitted.
        let null_kw =
            parse_i2(r#","chat_template_kwargs":{"reasoning_effort":null}"#, true).unwrap();
        assert!(null_kw.thinking);
        assert_eq!(
            null_kw.chat_template_kwargs.unwrap(),
            json!({"enable_thinking": true})
        );
        for bad in [r#""extreme""#, "-0.01", "1.0", "3", "true"] {
            assert_eq!(
                parse_i2(&format!(r#","reasoning_effort":{bad}"#), false)
                    .unwrap_err()
                    .status,
                400,
                "{bad}"
            );
            assert_eq!(
                parse_i2(
                    &format!(r#","chat_template_kwargs":{{"reasoning_effort":{bad}}}"#),
                    true
                )
                .unwrap_err()
                .status,
                400,
                "kwargs {bad}"
            );
        }
        // Qwen parse_chat_request stays unchanged and rejects numeric reasoning_effort.
        for qwen_bad in ["0.5", "0.0", "1.0"] {
            assert_eq!(
                parse(&format!(
                    r#"{{"messages":[{{"role":"user","content":"x"}}],"reasoning_effort":{qwen_bad}}}"#
                ))
                .unwrap_err()
                .status,
                400,
                "qwen {qwen_bad}"
            );
        }
    }
}
