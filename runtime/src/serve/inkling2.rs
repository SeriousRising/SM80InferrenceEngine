//! Inkling-2 reply parsing and protocol helpers (pure, no I/O).
//!
//! Inkling-2 frames every generated block with dedicated special tokens, which
//! the tokenizer's `decode_marked` writes with [`MARK`](super::tokenizer::MARK)
//! in place of the leading `<`:
//!
//! ```text
//! <|message_model|><|content_thinking|>...reasoning...<|end_message|>
//! <|message_model|><|content_text|>...visible text...<|end_message|>
//! <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! Because prompt generation ends with `<|message_model|>`, the stream starts
//! in `MessageHeader` mode. Optional author-name text between
//! `<|message_model|>` and a content-kind marker is metadata and is discarded
//! when the content-kind marker arrives. Plain-text (unmarked) marker strings
//! inside reasoning or content never trigger transitions.

use serde_json::Value;

use crate::executor::inkling2::UNPADDED_VOCAB_SIZE;

use super::thinking::Part;
use super::tokenizer::{ESCAPE, MARK, Tokenizer, unmark};
use super::tool_calls::ToolCall;

/// Raw Inkling-2 special token spellings (for `token_ids` lookups).
pub const RAW_MESSAGE_MODEL: &str = "<|message_model|>";
pub const RAW_MESSAGE_USER: &str = "<|message_user|>";
pub const RAW_MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const RAW_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const RAW_END_OF_TEXT: &str = "<|endoftext|>";
pub const RAW_BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
pub const RAW_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const RAW_CONTENT_TEXT: &str = "<|content_text|>";
pub const RAW_CONTENT_IMAGE: &str = "<|content_image|>";
pub const RAW_CONTENT_XML: &str = "<|content_xml|>";
pub const RAW_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const RAW_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const RAW_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const RAW_END_MESSAGE: &str = "<|end_message|>";
pub const RAW_CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";

const INKLING2_CONTROL_MARKERS: [&str; 15] = [
    RAW_MESSAGE_MODEL,
    RAW_MESSAGE_USER,
    RAW_MESSAGE_SYSTEM,
    RAW_MESSAGE_TOOL,
    RAW_END_OF_TEXT,
    RAW_BEGIN_OF_TEXT,
    RAW_CONTENT_THINKING,
    RAW_CONTENT_TEXT,
    RAW_CONTENT_IMAGE,
    RAW_CONTENT_XML,
    RAW_CONTENT_INVOKE_TOOL_JSON,
    RAW_CONTENT_INVOKE_TOOL_TEXT,
    RAW_CONTENT_TOOL_ERROR,
    RAW_END_MESSAGE,
    RAW_CONTENT_MODEL_END_SAMPLING,
];

const REASONING_MARKERS: [&str; 8] = [
    RAW_CONTENT_THINKING,
    RAW_END_MESSAGE,
    RAW_CONTENT_MODEL_END_SAMPLING,
    RAW_MESSAGE_MODEL,
    RAW_CONTENT_TEXT,
    RAW_CONTENT_TOOL_ERROR,
    RAW_CONTENT_INVOKE_TOOL_TEXT,
    RAW_CONTENT_INVOKE_TOOL_JSON,
];

/// Marked Inkling-2 special tokens as emitted by `decode_marked`.
pub const MESSAGE_MODEL: &str = "\u{fdd1}|message_model|>";
pub const CONTENT_THINKING: &str = "\u{fdd1}|content_thinking|>";
pub const CONTENT_TEXT: &str = "\u{fdd1}|content_text|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "\u{fdd1}|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_TEXT: &str = "\u{fdd1}|content_invoke_tool_text|>";
pub const CONTENT_TOOL_ERROR: &str = "\u{fdd1}|content_tool_error|>";
pub const END_MESSAGE: &str = "\u{fdd1}|end_message|>";
pub const CONTENT_MODEL_END_SAMPLING: &str = "\u{fdd1}|content_model_end_sampling|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Marker {
    MessageModel,
    ContentThinking,
    ContentText,
    ContentInvokeToolJson,
    ContentInvokeToolText,
    ContentToolError,
    EndMessage,
    ContentModelEndSampling,
}

const MARKERS: [(Marker, &str); 8] = [
    (Marker::MessageModel, MESSAGE_MODEL),
    (Marker::ContentThinking, CONTENT_THINKING),
    (Marker::ContentText, CONTENT_TEXT),
    (Marker::ContentInvokeToolJson, CONTENT_INVOKE_TOOL_JSON),
    (Marker::ContentInvokeToolText, CONTENT_INVOKE_TOOL_TEXT),
    (Marker::ContentToolError, CONTENT_TOOL_ERROR),
    (Marker::EndMessage, END_MESSAGE),
    (Marker::ContentModelEndSampling, CONTENT_MODEL_END_SAMPLING),
];

/// Returns `true` when `tokenizer` exposes the Inkling-2 structural special tokens.
pub fn is_inkling2_tokenizer(tokenizer: &mut dyn Tokenizer) -> bool {
    for token in [
        RAW_CONTENT_MODEL_END_SAMPLING,
        RAW_CONTENT_THINKING,
        RAW_CONTENT_INVOKE_TOOL_JSON,
    ] {
        match tokenizer.token_ids(token, &[]) {
            Ok((Some(_), _)) => {}
            _ => return false,
        }
    }
    true
}

/// Structural Inkling-2 token ids resolved once per detokenizer for exact,
/// split-invariant `reasoning_tokens` accounting (matching [`Inkling2ReplyStream`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2TokenIds {
    pub content_thinking: i32,
    exit_ids: Vec<i32>,
}

impl Inkling2TokenIds {
    pub fn resolve(tokenizer: &mut dyn Tokenizer) -> Option<Self> {
        let [thinking_marker, exit_markers @ ..] = REASONING_MARKERS;
        let content_thinking = tokenizer
            .token_ids(thinking_marker, &[])
            .ok()?
            .0
            .and_then(|id| i32::try_from(id).ok())?;
        let mut exit_ids = Vec::with_capacity(7);
        for token in exit_markers {
            if let Ok((Some(id), _)) = tokenizer.token_ids(token, &[])
                && let Ok(id32) = i32::try_from(id)
                && !exit_ids.contains(&id32)
            {
                exit_ids.push(id32);
            }
        }
        Some(Self {
            content_thinking,
            exit_ids,
        })
    }

    pub fn resolve_strict(tokenizer: &mut dyn Tokenizer) -> Result<Self, String> {
        let [content_thinking, exit_ids @ ..] =
            resolve_required_markers(tokenizer, REASONING_MARKERS)?;
        Ok(Self {
            content_thinking,
            exit_ids: exit_ids.to_vec(),
        })
    }

    pub fn exit_ids(&self) -> &[i32] {
        &self.exit_ids
    }

    pub fn is_reasoning_exit(&self, token: i32) -> bool {
        self.exit_ids.contains(&token)
    }

    pub fn step_in_thinking(&self, in_thinking: bool, token: i32) -> bool {
        if in_thinking {
            !self.is_reasoning_exit(token)
        } else {
            token == self.content_thinking
        }
    }

    pub fn advance_thinking(&self, in_thinking: bool, tokens: &[i32]) -> bool {
        tokens.iter().fold(in_thinking, |state, &token| {
            self.step_in_thinking(state, token)
        })
    }

    pub fn extend_loop_cd_row_mask(
        &self,
        mut in_thinking: bool,
        tokens: &[i32],
        mask: &mut Vec<bool>,
    ) {
        mask.extend(tokens.iter().map(|&token| {
            in_thinking = self.step_in_thinking(in_thinking, token);
            !in_thinking
        }));
    }
}

fn unpadded_token_id(id: i64) -> Option<i32> {
    i32::try_from(id)
        .ok()
        .filter(|id| (0..UNPADDED_VOCAB_SIZE as i32).contains(id))
}

fn resolve_required_markers<const N: usize>(
    tokenizer: &mut dyn Tokenizer,
    markers: [&str; N],
) -> Result<[i32; N], String> {
    let mut ids = [0; N];
    let mut unresolved = Vec::new();
    for (marker, id) in markers.into_iter().zip(&mut ids) {
        let raw_id = tokenizer.token_ids(marker, &[]).ok().and_then(|(id, _)| id);
        match raw_id.and_then(unpadded_token_id) {
            Some(resolved) => *id = resolved,
            None => unresolved.push(match raw_id {
                Some(id) => format!("{marker} (ID {id} outside 0..{UNPADDED_VOCAB_SIZE})"),
                None => marker.to_owned(),
            }),
        }
    }
    if !unresolved.is_empty() {
        return Err(format!(
            "missing or invalid Inkling-2 tokenizer markers: {}",
            unresolved.join(", ")
        ));
    }
    Ok(ids)
}

/// Resolve the required Inkling-2 markers and protect all specials in the unpadded vocabulary.
pub fn control_token_ids(tokenizer: &mut dyn Tokenizer) -> Result<Vec<i32>, String> {
    let mut ids = Vec::from(resolve_required_markers(
        tokenizer,
        INKLING2_CONTROL_MARKERS,
    )?);
    let specials = tokenizer
        .special_token_ids()
        .map_err(|error| format!("cannot list Inkling-2 special token IDs: {error}"))?;
    ids.extend(specials.into_iter().filter_map(unpadded_token_id));
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// Resolves Inkling-2 stop token ids (`<|content_model_end_sampling|>`,
/// `<|endoftext|>`, `<|message_user|>`) from `tokenizer`.
pub fn stop_token_ids(tokenizer: &mut dyn Tokenizer) -> Result<Vec<i64>, String> {
    let mut ids = Vec::new();
    for token in [
        RAW_CONTENT_MODEL_END_SAMPLING,
        RAW_END_OF_TEXT,
        RAW_MESSAGE_USER,
    ] {
        let (id, _) = tokenizer
            .token_ids(token, &[])
            .map_err(|error| error.to_string())?;
        if let Some(id) = id
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        return Err("the tokenizer has no Inkling-2 stop tokens".to_owned());
    }
    Ok(ids)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    MessageHeader,
    Idle,
    Reasoning,
    Content,
    ToolJson,
}

/// Streaming parser for Inkling-2 typed content blocks.
///
/// Safe across arbitrary chunk boundaries (including single-char and
/// `PrefixDetokenizer`-mediated single-byte splits).
pub struct Inkling2ReplyStream {
    state: State,
    tools_enabled: bool,
    held: String,
    header_buf: String,
    tool_buf: String,
}

impl Inkling2ReplyStream {
    pub fn new(tools: Vec<Value>) -> Self {
        Self {
            state: State::MessageHeader,
            tools_enabled: !tools.is_empty(),
            held: String::new(),
            header_buf: String::new(),
            tool_buf: String::new(),
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        self.held.push_str(text);
        let mut parts = Vec::new();
        loop {
            if self.held.is_empty() {
                break;
            }
            if let Some((marker, len)) = starts_with_marker(&self.held) {
                self.held.drain(..len);
                self.handle_marker(marker, &mut parts);
                continue;
            }
            if is_strict_marker_prefix(&self.held) {
                break;
            }
            let search_from = if self.held.starts_with(MARK) {
                MARK.len_utf8()
            } else {
                0
            };
            if let Some(rel) = self.held[search_from..].find(MARK) {
                let cut = search_from + rel;
                let rest = self.held.split_off(cut);
                let chunk = std::mem::replace(&mut self.held, rest);
                self.push_text(chunk, &mut parts);
                continue;
            }
            // Hold a trailing `ESCAPE` so a split `\u{fdd2}1` / `\u{fdd2}2`
            // reassembles before `unmark` runs.
            let safe_len = if self.held.ends_with(ESCAPE) {
                self.held.len() - ESCAPE.len_utf8()
            } else {
                self.held.len()
            };
            if safe_len > 0 {
                let rest = self.held.split_off(safe_len);
                let chunk = std::mem::replace(&mut self.held, rest);
                self.push_text(chunk, &mut parts);
            }
            break;
        }
        parts
    }

    /// Flushes any held text at end-of-stream. Unclosed header or tool-call
    /// blocks safely degrade to `Part::Content`.
    pub fn finish(&mut self) -> Vec<Part> {
        let mut parts = Vec::new();
        if !self.held.is_empty() {
            let tail = std::mem::take(&mut self.held);
            self.push_text(tail, &mut parts);
        }
        match self.state {
            State::MessageHeader => {
                if !self.header_buf.is_empty() {
                    let text = unmark(std::mem::take(&mut self.header_buf));
                    push_content(&mut parts, text);
                }
            }
            State::ToolJson => {
                if !self.tool_buf.is_empty() {
                    let text = unmark(std::mem::take(&mut self.tool_buf));
                    push_content(&mut parts, text);
                }
            }
            State::Idle | State::Reasoning | State::Content => {}
        }
        parts
    }

    /// `false` while currently inside a `<|content_thinking|>` block.
    pub fn answering(&self) -> bool {
        !matches!(self.state, State::Reasoning)
    }

    fn push_text(&mut self, chunk: String, parts: &mut Vec<Part>) {
        if chunk.is_empty() {
            return;
        }
        match self.state {
            State::MessageHeader => self.header_buf.push_str(&chunk),
            State::ToolJson => self.tool_buf.push_str(&chunk),
            State::Reasoning => push_reasoning(parts, unmark(chunk)),
            State::Content | State::Idle => push_content(parts, unmark(chunk)),
        }
    }

    fn handle_marker(&mut self, marker: Marker, parts: &mut Vec<Part>) {
        match marker {
            Marker::EndMessage | Marker::ContentModelEndSampling => {
                match self.state {
                    State::MessageHeader => {
                        if !self.header_buf.is_empty() {
                            let text = unmark(std::mem::take(&mut self.header_buf));
                            push_content(parts, text);
                        }
                    }
                    State::ToolJson => self.finalize_tool_json(parts),
                    State::Idle | State::Reasoning | State::Content => {}
                }
                self.state = State::Idle;
            }
            Marker::MessageModel => {
                if self.state == State::ToolJson {
                    self.finalize_tool_json(parts);
                }
                self.header_buf.clear();
                self.state = State::MessageHeader;
            }
            Marker::ContentThinking => {
                if self.state == State::ToolJson {
                    self.finalize_tool_json(parts);
                }
                self.header_buf.clear();
                self.state = State::Reasoning;
            }
            Marker::ContentText | Marker::ContentToolError | Marker::ContentInvokeToolText => {
                if self.state == State::ToolJson {
                    self.finalize_tool_json(parts);
                }
                self.header_buf.clear();
                self.state = State::Content;
            }
            Marker::ContentInvokeToolJson => {
                if self.state == State::ToolJson {
                    self.finalize_tool_json(parts);
                }
                self.header_buf.clear();
                self.tool_buf.clear();
                self.state = State::ToolJson;
            }
        }
    }

    fn finalize_tool_json(&mut self, parts: &mut Vec<Part>) {
        let raw = unmark(std::mem::take(&mut self.tool_buf));
        if raw.is_empty() {
            return;
        }
        if self.tools_enabled
            && let Some(call) = parse_tool_json(&raw)
        {
            parts.push(Part::Call(call));
            return;
        }
        push_content(parts, raw);
    }
}

/// Parses an Inkling-2 JSON tool-call payload `{"name": "...", "args": {...}}`,
/// supporting `"args"`, `"arguments"`, or `"parameters"` fallback.
pub fn parse_tool_json(raw: &str) -> Option<ToolCall> {
    let parsed: Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = parsed.as_object()?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())?;
    let arguments = match ["args", "arguments", "parameters"]
        .into_iter()
        .find_map(|key| obj.get(key))
    {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(value @ Value::Object(_)) => value.to_string(),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                "{}".to_owned()
            } else {
                let inner: Value = serde_json::from_str(text).ok()?;
                if !inner.is_object() {
                    return None;
                }
                inner.to_string()
            }
        }
        Some(_) => return None,
    };
    Some(ToolCall {
        name: name.to_owned(),
        arguments,
    })
}

fn starts_with_marker(text: &str) -> Option<(Marker, usize)> {
    if !text.starts_with(MARK) {
        return None;
    }
    MARKERS
        .iter()
        .find(|(_, literal)| text.starts_with(*literal))
        .map(|(marker, literal)| (*marker, literal.len()))
}

fn is_strict_marker_prefix(text: &str) -> bool {
    if !text.starts_with(MARK) {
        return false;
    }
    MARKERS
        .iter()
        .any(|(_, literal)| text.len() < literal.len() && literal.starts_with(text))
}

fn push_content(parts: &mut Vec<Part>, text: String) {
    if text.is_empty() {
        return;
    }
    match parts.last_mut() {
        Some(Part::Content(last)) => last.push_str(&text),
        _ => parts.push(Part::Content(text)),
    }
}

fn push_reasoning(parts: &mut Vec<Part>, text: String) {
    if text.is_empty() {
        return;
    }
    match parts.last_mut() {
        Some(Part::Reasoning(last)) => last.push_str(&text),
        _ => parts.push(Part::Reasoning(text)),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::serve::engine::EngineConfig;
    use crate::serve::openai::PrefixDetokenizer;

    #[test]
    fn loop_cd_startup_rejects_partial_thinking_markers() {
        use crate::serve::tokenizer::{MOCK_INKLING2_CONTENT_THINKING, MockTokenizer};

        let mut config = EngineConfig::default();
        config.inkling_loop_cd_logits = true;
        config.inkling_loop_cd_preserve_control_tokens = false;
        let mut tokenizer = MockTokenizer::inkling2();
        tokenizer
            .specials
            .retain(|&id, _| id == MOCK_INKLING2_CONTENT_THINKING);
        let error = config
            .resolve_inkling_loop_cd_tokens(&mut tokenizer)
            .unwrap_err();
        for marker in &REASONING_MARKERS[1..] {
            assert!(error.contains(marker), "{error}");
        }
        assert!(!error.contains(RAW_CONTENT_THINKING), "{error}");
    }

    #[test]
    fn loop_cd_startup_rejects_partial_control_markers() {
        use crate::executor::inkling2::VOCAB_SIZE;
        use crate::serve::tokenizer::{
            MOCK_INKLING2_CONTENT_XML, MOCK_INKLING2_MESSAGE_SYSTEM, MockTokenizer,
        };

        let mut config = EngineConfig::default();
        config.inkling_loop_cd_logits = true;
        let mut tokenizer = MockTokenizer::inkling2();
        tokenizer.specials.remove(&MOCK_INKLING2_MESSAGE_SYSTEM);
        tokenizer.specials.remove(&MOCK_INKLING2_CONTENT_XML);
        tokenizer
            .specials
            .insert(VOCAB_SIZE as i32, RAW_CONTENT_XML.to_owned());
        let error = config
            .resolve_inkling_loop_cd_tokens(&mut tokenizer)
            .unwrap_err();
        assert!(error.contains(RAW_MESSAGE_SYSTEM), "{error}");
        assert!(error.contains(RAW_CONTENT_XML), "{error}");
        assert!(!error.contains(RAW_MESSAGE_MODEL), "{error}");
    }

    #[test]
    fn loop_cd_strict_resolvers_reject_a_required_marker_in_vocab_padding() {
        use crate::serve::tokenizer::{MOCK_INKLING2_END_MESSAGE, MockTokenizer};

        let mut tokenizer = MockTokenizer::inkling2();
        tokenizer.specials.remove(&MOCK_INKLING2_END_MESSAGE);
        tokenizer
            .specials
            .insert(UNPADDED_VOCAB_SIZE as i32, RAW_END_MESSAGE.to_owned());

        let thinking_error = Inkling2TokenIds::resolve_strict(&mut tokenizer).unwrap_err();
        let control_error = control_token_ids(&mut tokenizer).unwrap_err();
        for error in [thinking_error, control_error] {
            assert!(
                error.contains(&format!(
                    "{RAW_END_MESSAGE} (ID {UNPADDED_VOCAB_SIZE} outside 0..{UNPADDED_VOCAB_SIZE})"
                )),
                "{error}"
            );
        }
    }

    #[test]
    fn loop_cd_resolves_all_control_markers_and_follows_block_transitions() {
        use crate::serve::tokenizer::*;

        let mut tokenizer = MockTokenizer::inkling2();
        let last_token = UNPADDED_VOCAB_SIZE as i32 - 1;
        tokenizer
            .specials
            .insert(last_token, "<|reserved|>".to_owned());
        tokenizer.specials.insert(-1, "negative".to_owned());
        tokenizer
            .specials
            .insert(UNPADDED_VOCAB_SIZE as i32, "padding".to_owned());
        assert_eq!(
            control_token_ids(&mut tokenizer).unwrap(),
            vec![
                MOCK_INKLING2_MESSAGE_MODEL,
                MOCK_INKLING2_CONTENT_THINKING,
                MOCK_INKLING2_CONTENT_TEXT,
                MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON,
                MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT,
                MOCK_INKLING2_CONTENT_TOOL_ERROR,
                MOCK_INKLING2_END_MESSAGE,
                MOCK_INKLING2_END_SAMPLING,
                MOCK_INKLING2_EOT,
                MOCK_INKLING2_MESSAGE_USER,
                MOCK_INKLING2_MESSAGE_SYSTEM,
                MOCK_INKLING2_MESSAGE_TOOL,
                MOCK_INKLING2_CONTENT_IMAGE,
                MOCK_INKLING2_CONTENT_XML,
                MOCK_INKLING2_BEGIN_OF_TEXT,
                last_token,
            ]
        );
        let ids = Inkling2TokenIds::resolve_strict(&mut tokenizer).unwrap();
        assert!(ids.step_in_thinking(false, MOCK_INKLING2_CONTENT_THINKING));
        assert!(ids.step_in_thinking(true, 42));
        assert!(!ids.step_in_thinking(false, 42));
        for exit in [
            MOCK_INKLING2_MESSAGE_MODEL,
            MOCK_INKLING2_CONTENT_TEXT,
            MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON,
            MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT,
            MOCK_INKLING2_CONTENT_TOOL_ERROR,
            MOCK_INKLING2_END_MESSAGE,
            MOCK_INKLING2_END_SAMPLING,
        ] {
            assert!(!ids.step_in_thinking(true, exit));
        }
        let mut mask = Vec::new();
        ids.extend_loop_cd_row_mask(
            false,
            &[
                MOCK_INKLING2_CONTENT_THINKING,
                42,
                MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON,
                43,
                MOCK_INKLING2_CONTENT_THINKING,
                MOCK_INKLING2_CONTENT_TEXT,
                44,
            ],
            &mut mask,
        );
        assert_eq!(mask, [false, false, true, true, false, true, true]);
    }

    fn tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                }
            }
        })]
    }

    fn collect(tools: Vec<Value>, pushes: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut stream = Inkling2ReplyStream::new(tools);
        let mut parts: Vec<Part> = pushes.iter().flat_map(|chunk| stream.push(chunk)).collect();
        parts.extend(stream.finish());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for part in parts {
            match part {
                Part::Reasoning(text) => reasoning.push_str(&text),
                Part::Content(text) => content.push_str(&text),
                Part::Call(call) => calls.push(call),
            }
        }
        (reasoning, content, calls)
    }

    /// Runs `reply` whole, split at every char boundary, one char at a time,
    /// and one byte at a time through `PrefixDetokenizer`, asserting identical output.
    fn every_split(tools: Vec<Value>, reply: &str) -> (String, String, Vec<ToolCall>) {
        let expected = collect(tools.clone(), &[reply]);
        for (cut, _) in reply.char_indices() {
            let (head, tail) = reply.split_at(cut);
            assert_eq!(
                collect(tools.clone(), &[head, tail]),
                expected,
                "char split at {cut}"
            );
        }
        let chars: Vec<&str> = reply.split_inclusive(|_| true).collect();
        assert_eq!(
            collect(tools.clone(), &chars),
            expected,
            "one char per push"
        );

        let bytes = reply.as_bytes();
        let through_detok = |cuts: &[usize]| {
            let mut detok = PrefixDetokenizer::default();
            let mut deltas: Vec<String> = cuts
                .iter()
                .map(|cut| detok.push(&String::from_utf8_lossy(&bytes[..*cut]), false))
                .collect();
            deltas.push(detok.push(reply, true));
            let slices: Vec<&str> = deltas.iter().map(String::as_str).collect();
            collect(tools.clone(), &slices)
        };
        let every_byte: Vec<usize> = (0..=bytes.len()).collect();
        assert_eq!(through_detok(&every_byte), expected, "one byte per delta");
        expected
    }

    #[test]
    fn thinking_content_multiple_tool_calls_and_interleaved_text() {
        let reply = format!(
            "{CONTENT_THINKING}Need weather for SF and NYC.{END_MESSAGE}\
             {MESSAGE_MODEL}{CONTENT_TEXT}Checking both cities. {END_MESSAGE}\
             {MESSAGE_MODEL}get_weather{CONTENT_INVOKE_TOOL_JSON}\
             {{\"name\":\"get_weather\",\"args\":{{\"city\":\"SF\"}}}}{END_MESSAGE}\
             {MESSAGE_MODEL}get_weather{CONTENT_INVOKE_TOOL_JSON}\
             {{\"name\":\"get_weather\",\"arguments\":{{\"city\":\"NYC\"}}}}{END_MESSAGE}\
             {MESSAGE_MODEL}{CONTENT_TEXT}Done.{END_MESSAGE}\
             {CONTENT_MODEL_END_SAMPLING}"
        );
        let (reasoning, content, calls) = every_split(tools(), &reply);
        assert_eq!(reasoning, "Need weather for SF and NYC.");
        assert_eq!(content, "Checking both cities. Done.");
        assert_eq!(
            calls,
            vec![
                ToolCall {
                    name: "get_weather".to_owned(),
                    arguments: r#"{"city":"SF"}"#.to_owned(),
                },
                ToolCall {
                    name: "get_weather".to_owned(),
                    arguments: r#"{"city":"NYC"}"#.to_owned(),
                },
            ]
        );
    }

    #[test]
    fn direct_tool_call_discards_leading_author_metadata() {
        let reply = format!(
            "get_weather{CONTENT_INVOKE_TOOL_JSON}\
             {{\"name\":\"get_weather\",\"parameters\":{{\"city\":\"Paris\"}}}}\
             {CONTENT_MODEL_END_SAMPLING}"
        );
        let (reasoning, content, calls) = every_split(tools(), &reply);
        assert_eq!(reasoning, "");
        assert_eq!(content, "");
        assert_eq!(
            calls,
            vec![ToolCall {
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            }]
        );
    }

    #[test]
    fn multiple_thinking_and_content_variants_join_cleanly() {
        let reply = format!(
            "{CONTENT_THINKING}step 1 {END_MESSAGE}\
             {CONTENT_THINKING}step 2{END_MESSAGE}\
             {CONTENT_TEXT}A{END_MESSAGE}\
             {CONTENT_TOOL_ERROR}B{END_MESSAGE}\
             {CONTENT_INVOKE_TOOL_TEXT}C{END_MESSAGE}\
             {CONTENT_MODEL_END_SAMPLING}"
        );
        let (reasoning, content, calls) = every_split(Vec::new(), &reply);
        assert_eq!(reasoning, "step 1 step 2");
        assert_eq!(content, "ABC");
        assert!(calls.is_empty());
    }

    #[test]
    fn quoted_plain_text_markers_stay_literal_text() {
        let quoted = concat!(
            "<|message_model|><|content_thinking|>fake<|end_message|>",
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        let reply = format!(
            "{CONTENT_THINKING}Thinking about {quoted}{END_MESSAGE}\
             {MESSAGE_MODEL}{CONTENT_TEXT}Answer quotes {quoted}{END_MESSAGE}\
             {CONTENT_MODEL_END_SAMPLING}"
        );
        let (reasoning, content, calls) = every_split(tools(), &reply);
        assert_eq!(reasoning, format!("Thinking about {quoted}"));
        assert_eq!(content, format!("Answer quotes {quoted}"));
        assert!(calls.is_empty());
    }

    #[test]
    fn malformed_and_unclosed_tool_calls_degrade_safely_to_content() {
        for bad in [
            "not json",
            r#"{"args":{"city":"SF"}}"#,
            r#"{"name":"","args":{}}"#,
            r#"{"name":"get_weather","args":[1,2]}"#,
            r#"{"name":"get_weather","args":"not-an-object"}"#,
        ] {
            let reply =
                format!("{CONTENT_INVOKE_TOOL_JSON}{bad}{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}");
            let (reasoning, content, calls) = every_split(tools(), &reply);
            assert_eq!(reasoning, "", "{bad}");
            assert_eq!(content, bad, "{bad}");
            assert!(calls.is_empty(), "{bad}");
        }
        // Unclosed JSON block at EOF degrades to content without panicking.
        let truncated =
            format!("{CONTENT_INVOKE_TOOL_JSON}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"S");
        let (_, content, calls) = every_split(tools(), &truncated);
        assert_eq!(content, "{\"name\":\"get_weather\",\"args\":{\"city\":\"S");
        assert!(calls.is_empty());

        // When no tools are declared, even valid tool JSON degrades to content.
        let valid = format!(
            "{CONTENT_INVOKE_TOOL_JSON}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"SF\"}}}}{END_MESSAGE}"
        );
        let (_, content, calls) = every_split(Vec::new(), &valid);
        assert_eq!(content, r#"{"name":"get_weather","args":{"city":"SF"}}"#);
        assert!(calls.is_empty());
    }

    #[test]
    fn model_emitted_literal_mark_and_escape_round_trip_across_all_splits() {
        // As produced by decode_marked when the model wrote literal MARK (\u{fdd1}) and ESC (\u{fdd2}):
        // literal MARK -> "\u{fdd2}1", literal ESC -> "\u{fdd2}2".
        let encoded_odd = "a\u{fdd2}1|end_message|> b\u{fdd2}21 c\u{fdd2}2\u{fdd2}1 café 😀";
        let expected_odd = "a\u{fdd1}|end_message|> b\u{fdd2}1 c\u{fdd2}\u{fdd1} café 😀";
        let reply = format!(
            "{CONTENT_THINKING}{encoded_odd}{END_MESSAGE}\
             {MESSAGE_MODEL}{CONTENT_TEXT}{encoded_odd}{END_MESSAGE}\
             {MESSAGE_MODEL}get_weather{CONTENT_INVOKE_TOOL_JSON}\
             {{\"name\":\"get_weather\",\"args\":{{\"city\":\"{encoded_odd}\"}}}}{END_MESSAGE}\
             {CONTENT_MODEL_END_SAMPLING}"
        );
        let (reasoning, content, calls) = every_split(tools(), &reply);
        assert_eq!(reasoning, expected_odd);
        assert_eq!(content, expected_odd);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let parsed_args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed_args, json!({"city": expected_odd}));
    }

    #[test]
    fn bare_header_text_without_content_kind_flushes_at_end_or_finish() {
        let (reasoning, content, calls) = every_split(Vec::new(), "plain answer");
        assert_eq!(reasoning, "");
        assert_eq!(content, "plain answer");
        assert!(calls.is_empty());

        let with_end = format!("plain answer{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}");
        let (_, content, _) = every_split(Vec::new(), &with_end);
        assert_eq!(content, "plain answer");
    }

    #[test]
    fn answering_reflects_reasoning_state_accurately() {
        let mut stream = Inkling2ReplyStream::new(Vec::new());
        assert!(stream.answering());
        let _ = stream.push(CONTENT_THINKING);
        assert!(!stream.answering());
        let _ = stream.push("thought");
        assert!(!stream.answering());
        let _ = stream.push(END_MESSAGE);
        assert!(stream.answering());
    }
}
