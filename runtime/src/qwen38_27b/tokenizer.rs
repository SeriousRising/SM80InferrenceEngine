//! Native Rust tokenizer & Jinja chat template renderer for `Qwen3.8-27B`
//! using `tokenizers` + `minijinja`, with Qwen3.5/3.8 `<|im_start|>`/`<|im_end|>`,
//! `<think>`/`</think>`, `enable_thinking`, and `<tool_call>` parsing reusing
//! `crate::serve::thinking` and `crate::serve::tool_calls`.

use std::collections::HashSet;
use std::path::Path;

use minijinja::Environment;
use serde_json::{Map, Value};
use tokenizers::Tokenizer as HfTokenizer;

use crate::serve::thinking::{Part, ReplyStream};
use crate::serve::tokenizer::{ESCAPE, MARK};
use crate::serve::tool_calls::ToolCall;

const QWEN_TAG_PAIRS: [(&str, &str); 4] = [
    ("<think>", "\u{fdd1}think>"),
    ("</think>", "\u{fdd1}/think>"),
    ("<tool_call>", "\u{fdd1}tool_call>"),
    ("</tool_call>", "\u{fdd1}/tool_call>"),
];

/// Fallback Qwen3.5/3.8 chat template used only when a checkpoint provides
/// neither `chat_template.jinja` nor `tokenizer_config.json["chat_template"]`.
pub const FALLBACK_QWEN38_CHAT_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages and messages[0]['role'] == 'system' %}
{{- messages[0]['content'] + '\n\n' }}
{%- endif %}
{{- '# Tools\n\nYou have access to the following functions:\n\n<tools>' }}
{%- for tool in tools %}
{{- '\n' + (tool | tojson) }}
{%- endfor %}
{{- '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n' }}
{%- else %}
{%- if messages and messages[0]['role'] == 'system' %}
{{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
{%- endif %}
{%- endif %}
{%- for message in messages %}
{%- if message['role'] == 'system' and loop.first %}
{%- elif message['role'] == 'user' %}
{{- '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}
{%- elif message['role'] == 'assistant' %}
{{- '<|im_start|>assistant\n' }}
{%- if message.get('reasoning_content') %}
{{- '<think>\n' + message['reasoning_content'] + '\n</think>\n\n' }}
{%- endif %}
{{- message.get('content', '') or '' }}
{%- if message.get('tool_calls') %}
{%- for tc in message['tool_calls'] %}
{%- set fn = tc['function'] if 'function' in tc else tc %}
{{- '\n<tool_call>\n<function=' + fn['name'] + '>\n' }}
{%- if fn.get('arguments') is mapping %}
{%- for k, v in fn['arguments'] | items %}
{{- '<parameter=' + k + '>\n' + (v if v is string else (v | tojson)) + '\n</parameter>\n' }}
{%- endfor %}
{%- endif %}
{{- '</function>\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message['role'] == 'tool' %}
{{- '<|im_start|>user\n<tool_response>\n' + message['content'] + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif %}
{%- endif %}"#;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedAssistantReply {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub reasoning_tokens: usize,
}

pub struct Qwen38Tokenizer {
    inner: HfTokenizer,
    chat_template: String,
    pub im_start_id: Option<i32>,
    pub im_end_id: Option<i32>,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub tool_call_open_id: Option<i32>,
    pub tool_call_close_id: Option<i32>,
    pub eos_ids: Vec<i32>,
    reply_tags: Vec<(i32, &'static str)>,
}

impl Qwen38Tokenizer {
    pub fn from_dir(model_dir: &Path, config_eos_ids: &[i32]) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = HfTokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;

        let cfg_path = model_dir.join("tokenizer_config.json");
        let tok_cfg: Option<Value> = if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
            Some(
                serde_json::from_str(&text)
                    .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?,
            )
        } else {
            None
        };

        let jinja_path = model_dir.join("chat_template.jinja");
        let chat_template = if jinja_path.is_file() {
            std::fs::read_to_string(&jinja_path)
                .map_err(|e| format!("read {}: {e}", jinja_path.display()))?
        } else if let Some(tpl) = tok_cfg
            .as_ref()
            .and_then(|v| v.get("chat_template"))
            .and_then(|v| v.as_str())
        {
            tpl.to_owned()
        } else {
            FALLBACK_QWEN38_CHAT_TEMPLATE.to_owned()
        };

        Self::from_parts(inner, chat_template, tok_cfg.as_ref(), config_eos_ids)
    }

    pub fn from_parts(
        inner: HfTokenizer,
        chat_template: String,
        tok_cfg: Option<&Value>,
        config_eos_ids: &[i32],
    ) -> Result<Self, String> {
        let lookup = |s: &str| inner.token_to_id(s).and_then(|id| i32::try_from(id).ok());

        let im_start_id = lookup("<|im_start|>");
        let im_end_id = lookup("<|im_end|>");
        let endoftext_id = lookup("<|endoftext|>");
        let think_open_id = lookup("<think>");
        let think_close_id = lookup("</think>");
        let tool_call_open_id = lookup("<tool_call>");
        let tool_call_close_id = lookup("</tool_call>");

        let mut eos_set = HashSet::new();
        let mut eos_ids = Vec::new();
        let mut push_eos = |id: i32| {
            if eos_set.insert(id) {
                eos_ids.push(id);
            }
        };
        if let Some(id) = im_end_id {
            push_eos(id);
        }
        if let Some(id) = endoftext_id {
            push_eos(id);
        }
        if let Some(eos_str) = tok_cfg
            .and_then(|v| v.get("eos_token"))
            .and_then(|v| v.as_str().or_else(|| v.get("content").and_then(|c| c.as_str())))
            && let Some(id) = lookup(eos_str)
        {
            push_eos(id);
        }
        for &id in config_eos_ids {
            push_eos(id);
        }

        let mut reply_tags = Vec::with_capacity(QWEN_TAG_PAIRS.len());
        for (raw, marked) in QWEN_TAG_PAIRS {
            if let Some(id) = lookup(raw) {
                reply_tags.push((id, marked));
            }
        }

        Ok(Self {
            inner,
            chat_template,
            im_start_id,
            im_end_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
            eos_ids,
            reply_tags,
        })
    }

    pub fn is_eos(&self, token_id: i32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.inner
            .token_to_id(token)
            .and_then(|id| i32::try_from(id).ok())
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<i32>, String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Renders the checkpoint's Jinja chat template with OpenAI messages, optional tools,
    /// `enable_thinking`, and extra `chat_template_kwargs`.
    pub fn render_chat_prompt(
        &self,
        messages: &[Value],
        tools: &[Value],
        enable_thinking: bool,
        extra_kwargs: Option<&Map<String, Value>>,
    ) -> Result<String, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", |v: minijinja::Value| -> Result<String, minijinja::Error> {
            serde_json::to_string(&v).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })
        });
        env.add_template("chat", &self.chat_template)
            .map_err(|e| format!("compile chat_template: {e}"))?;

        let norm_messages: Vec<Value> = messages.iter().map(normalize_message_for_jinja).collect();

        let mut ctx = Map::new();
        ctx.insert("messages".to_owned(), Value::Array(norm_messages));
        if !tools.is_empty() {
            ctx.insert("tools".to_owned(), Value::Array(tools.to_vec()));
        }
        ctx.insert("add_generation_prompt".to_owned(), Value::Bool(true));
        ctx.insert("enable_thinking".to_owned(), Value::Bool(enable_thinking));
        ctx.insert("bos_token".to_owned(), Value::String(String::new()));
        ctx.insert("eos_token".to_owned(), Value::String("<|im_end|>".to_owned()));

        if let Some(extra) = extra_kwargs {
            for (k, v) in extra {
                if k != "messages" && k != "add_generation_prompt" {
                    ctx.insert(k.clone(), v.clone());
                }
            }
        }

        let tmpl = env
            .get_template("chat")
            .map_err(|e| format!("get chat template: {e}"))?;
        tmpl.render(Value::Object(ctx))
            .map_err(|e| format!("render chat template: {e}"))
    }

    /// Renders and tokenizes a chat prompt, returning `(token_ids, prompt_opens_think)`.
    pub fn encode_chat(
        &self,
        messages: &[Value],
        tools: &[Value],
        enable_thinking: bool,
        extra_kwargs: Option<&Map<String, Value>>,
    ) -> Result<(Vec<i32>, bool), String> {
        let rendered = self.render_chat_prompt(messages, tools, enable_thinking, extra_kwargs)?;
        let trimmed = rendered.trim_end_matches('\n');
        let prompt_opens_think = trimmed.ends_with("<think>");
        let ids = self.encode_text(&rendered)?;
        Ok((ids, prompt_opens_think))
    }

    #[inline]
    fn reply_tag_for(&self, id: i32) -> Option<&'static str> {
        self.reply_tags
            .iter()
            .find(|&&(tid, _)| tid == id)
            .map(|&(_, marked)| marked)
    }

    /// Decodes token IDs with `crate::serve::thinking` / `crate::serve::tool_calls`
    /// marker conventions (`MARK = '\u{fdd1}'` for real tag tokens, literal `MARK`/`ESCAPE`
    /// escaped as `\u{fdd2}1` / `\u{fdd2}2`, special tokens skipped).
    pub fn decode_marked(&self, ids: &[i32]) -> Result<String, String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let mut out = String::with_capacity(ids.len() * 4);
        let mut run: Vec<u32> = Vec::with_capacity(ids.len());

        let flush_run = |run: &mut Vec<u32>, out: &mut String| -> Result<(), String> {
            if run.is_empty() {
                return Ok(());
            }
            let text = self
                .inner
                .decode(run, true)
                .map_err(|e| format!("tokenizer decode error: {e}"))?;
            push_escaped_marked_text(out, &text);
            run.clear();
            Ok(())
        };

        for &id in ids {
            if id < 0 {
                continue;
            }
            if let Some(marked) = self.reply_tag_for(id) {
                flush_run(&mut run, &mut out)?;
                out.push_str(marked);
            } else if !self.is_eos(id) {
                run.push(id as u32);
            }
        }
        flush_run(&mut run, &mut out)?;
        Ok(out)
    }

    /// Plain text decode (skipping special tokens).
    pub fn decode_plain(&self, ids: &[i32]) -> Result<String, String> {
        let u32_ids: Vec<u32> = ids.iter().copied().filter(|&x| x >= 0).map(|x| x as u32).collect();
        self.inner
            .decode(&u32_ids, true)
            .map_err(|e| format!("tokenizer decode error: {e}"))
    }

    /// Counts reasoning tokens in `ids`. If `prompt_opens_think` is true, tokens start
    /// inside `<think>` until `</think>` is seen.
    pub fn count_reasoning_tokens(&self, ids: &[i32], prompt_opens_think: bool) -> usize {
        let mut in_think = prompt_opens_think;
        let mut count = 0usize;
        for &id in ids {
            if Some(id) == self.think_open_id {
                in_think = true;
                continue;
            }
            if Some(id) == self.think_close_id {
                in_think = false;
                continue;
            }
            if in_think && !self.is_eos(id) {
                count += 1;
            }
        }
        count
    }

    /// Parses generated token IDs into `(reasoning_content, content, tool_calls, reasoning_tokens)`
    /// by routing marked text through `crate::serve::thinking::ReplyStream`.
    pub fn parse_assistant_output(
        &self,
        ids: &[i32],
        prompt_opens_think: bool,
        tools: &[Value],
    ) -> Result<ParsedAssistantReply, String> {
        let marked = self.decode_marked(ids)?;
        // Handle both prompt-opened `<think>` and model-emitted leading `<think>` cleanly.
        let (thinking_mode, body) = if prompt_opens_think {
            (true, marked.as_str())
        } else if let Some(rest) = marked.strip_prefix("\u{fdd1}think>") {
            (true, rest.strip_prefix('\n').unwrap_or(rest))
        } else {
            (false, marked.as_str())
        };

        let mut stream = ReplyStream::new(thinking_mode, tools.to_vec());
        let mut parts = stream.push(body);
        parts.extend(stream.finish());

        let mut reply = ParsedAssistantReply {
            reasoning_tokens: self.count_reasoning_tokens(ids, prompt_opens_think),
            ..Default::default()
        };
        for part in parts {
            match part {
                Part::Reasoning(s) => reply.reasoning_content.push_str(&s),
                Part::Content(s) => reply.content.push_str(&s),
                Part::Call(c) => reply.tool_calls.push(c),
            }
        }
        Ok(reply)
    }
}

/// Incremental UTF-8-safe streaming parser wrapping `crate::serve::thinking::ReplyStream`.
pub struct StreamingReplyParser {
    token_ids: Vec<i32>,
    prev_marked_len: usize,
    reply_stream: ReplyStream,
}

impl StreamingReplyParser {
    pub fn new(prompt_opens_think: bool, tools: Vec<Value>) -> Self {
        Self {
            token_ids: Vec::new(),
            prev_marked_len: 0,
            reply_stream: ReplyStream::new(prompt_opens_think, tools),
        }
    }

    /// Appends one generated token ID and emits any newly complete reasoning/content/tool parts.
    pub fn push_token(&mut self, tokenizer: &Qwen38Tokenizer, id: i32) -> Result<Vec<Part>, String> {
        self.token_ids.push(id);
        let full = tokenizer.decode_marked(&self.token_ids)?;
        // Hold trailing UTF-8 replacement char until multi-byte sequence completes.
        let safe_end = if full.ends_with('\u{FFFD}') {
            full.len() - '\u{FFFD}'.len_utf8()
        } else {
            full.len()
        };
        if safe_end <= self.prev_marked_len {
            return Ok(Vec::new());
        }
        if !full.is_char_boundary(self.prev_marked_len) {
            return Ok(Vec::new());
        }
        let delta = &full[self.prev_marked_len..safe_end];
        self.prev_marked_len = safe_end;
        Ok(self.reply_stream.push(delta))
    }

    pub fn finish(&mut self, tokenizer: &Qwen38Tokenizer) -> Result<Vec<Part>, String> {
        let mut parts = Vec::new();
        let full = tokenizer.decode_marked(&self.token_ids)?;
        if full.len() > self.prev_marked_len && full.is_char_boundary(self.prev_marked_len) {
            parts.extend(self.reply_stream.push(&full[self.prev_marked_len..]));
            self.prev_marked_len = full.len();
        }
        parts.extend(self.reply_stream.finish());
        Ok(parts)
    }
}

fn push_escaped_marked_text(out: &mut String, text: &str) {
    if !text.contains([MARK, ESCAPE]) {
        out.push_str(text);
        return;
    }
    for ch in text.chars() {
        if ch == MARK {
            out.push_str("\u{fdd2}1");
        } else if ch == ESCAPE {
            out.push_str("\u{fdd2}2");
        } else {
            out.push(ch);
        }
    }
}

/// Normalizes an OpenAI message JSON object for HuggingFace Jinja chat templates:
/// - Flattens array `content` parts of type `"text"` into a single string
/// - Parses `tool_calls[].function.arguments` JSON strings into JSON objects so
///   Jinja templates iterating `arguments | items` work seamlessly.
fn normalize_message_for_jinja(msg: &Value) -> Value {
    let Some(obj) = msg.as_object() else {
        return msg.clone();
    };
    let mut out = obj.clone();
    if let Some(content_val) = obj.get("content") {
        match content_val {
            Value::String(_) => {}
            Value::Array(parts) => {
                let mut text = String::new();
                for p in parts {
                    if p.get("type").and_then(|v| v.as_str()) == Some("text")
                        && let Some(t) = p.get("text").and_then(|v| v.as_str())
                    {
                        text.push_str(t);
                    }
                }
                out.insert("content".to_owned(), Value::String(text));
            }
            Value::Null => {
                out.insert("content".to_owned(), Value::String(String::new()));
            }
            other => {
                out.insert("content".to_owned(), Value::String(other.to_string()));
            }
        }
    } else {
        out.insert("content".to_owned(), Value::String(String::new()));
    }

    if let Some(Value::Array(tcs)) = obj.get("tool_calls") {
        let norm_tcs: Vec<Value> = tcs
            .iter()
            .map(|tc| {
                let mut tc_obj = tc.as_object().cloned().unwrap_or_default();
                if let Some(Value::Object(fn_obj)) = tc_obj.get_mut("function")
                    && let Some(Value::String(arg_str)) = fn_obj.get("arguments")
                    && let Ok(parsed) = serde_json::from_str::<Value>(arg_str)
                    && parsed.is_object()
                {
                    fn_obj.insert("arguments".to_owned(), parsed);
                }
                Value::Object(tc_obj)
            })
            .collect();
        out.insert("tool_calls".to_owned(), Value::Array(norm_tcs));
    }

    Value::Object(out)
}

/// Resolves `enable_thinking` and optional `reasoning_effort` from OpenAI request fields.
pub fn resolve_thinking_mode(
    chat_template_kwargs: Option<&Map<String, Value>>,
    reasoning_effort: Option<&str>,
) -> Result<(bool, Option<String>), String> {
    let effort = match reasoning_effort {
        None => None,
        Some(raw) => {
            let norm = raw.trim().to_ascii_lowercase();
            match norm.as_str() {
                "none" | "off" | "disabled" => Some("none".to_owned()),
                "low" | "medium" | "high" | "xhigh" => Some(norm),
                _ => {
                    return Err(format!(
                        "invalid reasoning_effort `{raw}` (expected none|low|medium|high|xhigh)"
                    ));
                }
            }
        }
    };

    let explicit = chat_template_kwargs
        .and_then(|m| m.get("enable_thinking"))
        .and_then(|v| v.as_bool());

    let enable_thinking = match (explicit, effort.as_deref()) {
        (Some(b), _) => b,
        (None, Some("none")) => false,
        (None, _) => true,
    };
    Ok((enable_thinking, effort))
}

/// Builds a synthetic byte-level Qwen tokenizer in memory for unit tests.
#[cfg(test)]
pub(crate) fn synthetic_qwen_tokenizer() -> Qwen38Tokenizer {
    use tokenizers::AddedToken;
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTok;
    use tokenizers::processors::byte_level::ByteLevel as ByteLevelPost;

    let vocab: tokenizers::models::bpe::Vocab = ahash_or_std_vocab().into_iter().collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .unwrap();
    let mut tok = HfTokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevelPreTok::new(false, false, false)));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));
    tok.with_post_processor(Some(ByteLevelPost::new(false, false, false)));

    let specials = [
        ("<|endoftext|>", true),
        ("<|im_start|>", true),
        ("<|im_end|>", true),
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ];
    let added: Vec<AddedToken> = specials
        .iter()
        .map(|&(s, sp)| AddedToken::from(s, sp))
        .collect();
    tok.add_tokens(added).unwrap();

    Qwen38Tokenizer::from_parts(tok, FALLBACK_QWEN38_CHAT_TEMPLATE.to_owned(), None, &[])
        .unwrap()
}

#[cfg(test)]
fn ahash_or_std_vocab() -> std::collections::HashMap<String, u32> {
    let mut map = std::collections::HashMap::with_capacity(256);
    for b in 0u8..=255u8 {
        let ch = crate::serve::tokenizer::gpt2_byte_to_char(b);
        map.insert(ch.to_string(), b as u32);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_template_supports_enable_thinking_on_and_off() {
        let tok = synthetic_qwen_tokenizer();
        let msgs = vec![
            json!({"role": "system", "content": "Be concise."}),
            json!({"role": "user", "content": "2+2?"}),
        ];
        let (ids_on, opens_on) = tok.encode_chat(&msgs, &[], true, None).unwrap();
        assert!(opens_on);
        assert!(ids_on.contains(&tok.im_start_id.unwrap()));
        assert!(ids_on.contains(&tok.think_open_id.unwrap()));

        let (ids_off, opens_off) = tok.encode_chat(&msgs, &[], false, None).unwrap();
        assert!(!opens_off);
        assert!(ids_off.contains(&tok.think_close_id.unwrap()));
    }

    #[test]
    fn parse_thinking_and_tool_calls_reuses_serve_splitters() {
        let tok = synthetic_qwen_tokenizer();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        })];

        let mut gen_ids = Vec::new();
        gen_ids.extend(tok.encode_text("Check Zurich weather.\n").unwrap());
        gen_ids.push(tok.think_close_id.unwrap());
        gen_ids.extend(tok.encode_text("\n\n").unwrap());
        gen_ids.push(tok.tool_call_open_id.unwrap());
        gen_ids.extend(
            tok.encode_text("\n<function=get_weather>\n<parameter=city>\nZurich\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n")
                .unwrap(),
        );
        gen_ids.push(tok.tool_call_close_id.unwrap());
        gen_ids.push(tok.im_end_id.unwrap());

        let parsed = tok.parse_assistant_output(&gen_ids, true, &tools).unwrap();
        assert_eq!(parsed.reasoning_content, "Check Zurich weather.");
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"city": "Zurich", "days": 3})
        );
        assert!(parsed.reasoning_tokens > 0);
    }

    #[test]
    fn streaming_parser_matches_oneshot_parse() {
        let tok = synthetic_qwen_tokenizer();
        let mut gen_ids = Vec::new();
        gen_ids.extend(tok.encode_text("step 1\n").unwrap());
        gen_ids.push(tok.think_close_id.unwrap());
        gen_ids.extend(tok.encode_text("\n\n42").unwrap());

        let mut streamer = StreamingReplyParser::new(true, Vec::new());
        let mut r = String::new();
        let mut c = String::new();
        for &id in &gen_ids {
            for part in streamer.push_token(&tok, id).unwrap() {
                match part {
                    Part::Reasoning(s) => r.push_str(&s),
                    Part::Content(s) => c.push_str(&s),
                    Part::Call(_) => panic!("unexpected call"),
                }
            }
        }
        for part in streamer.finish(&tok).unwrap() {
            match part {
                Part::Reasoning(s) => r.push_str(&s),
                Part::Content(s) => c.push_str(&s),
                Part::Call(_) => panic!("unexpected call"),
            }
        }
        assert_eq!(r, "step 1");
        assert_eq!(c, "42");
    }

    #[test]
    fn resolve_thinking_mode_respects_explicit_flag_and_effort() {
        let mut m = Map::new();
        m.insert("enable_thinking".to_owned(), Value::Bool(false));
        assert_eq!(resolve_thinking_mode(Some(&m), Some("high")).unwrap(), (false, Some("high".to_owned())));
        assert_eq!(resolve_thinking_mode(None, Some("none")).unwrap(), (false, Some("none".to_owned())));
        assert_eq!(resolve_thinking_mode(None, Some("medium")).unwrap(), (true, Some("medium".to_owned())));
        assert!(resolve_thinking_mode(None, Some("bogus")).is_err());
    }
}
