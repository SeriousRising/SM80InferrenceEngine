//! Native Rust tokenizer, Jinja chat template renderer (`chat_template.jinja`),
//! image `<|patch|>` expansion, and ATEM channel parser (`to=self` / `to=user` /
//! `to=commentary` / `<atem:function_calls>`) for `Muse-Glimmer-1.5-30B`.

use std::path::Path;

use minijinja::Environment;
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer as HfTokenizer;

use crate::serve::tool_calls::ToolCall;

use super::config::{
    DEFAULT_EOM_TOKEN_ID, DEFAULT_EOS_TOKEN_ID, DEFAULT_EOT_TOKEN_ID, DEFAULT_IMAGE_END_ID,
    DEFAULT_IMAGE_START_ID, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_MESSAGE_TOKEN_ID,
    DEFAULT_START_TOKEN_ID,
};

// Private-use sentinels injected ONLY when decoding actual special token IDs from generation,
// guaranteeing zero collision with ordinary UTF-8 text.
const SENTINEL_START: &str = "\u{fdd0}";
const SENTINEL_MESSAGE: &str = "\u{fdd1}";
const SENTINEL_EOM: &str = "\u{fdd2}";
const SENTINEL_EOT: &str = "\u{fdd3}";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedAtemReply {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub reasoning_tokens: usize,
}

pub struct MuseTokenizer {
    inner: HfTokenizer,
    chat_template: String,
    pub start_id: i32,
    pub message_id: i32,
    pub eom_id: i32,
    pub eot_id: i32,
    pub eos_id: i32,
    pub image_start_id: i32,
    pub image_end_id: i32,
    pub patch_id: i32,
    pub eos_ids: Vec<i32>,
}

fn strip_generation_tags(src: &str) -> String {
    src.replace("{%- generation %}", "")
        .replace("{% generation %}", "")
        .replace("{%- endgeneration %}", "")
        .replace("{% endgeneration %}", "")
}

/// Normalize OpenAI-style `messages` so `chat_template.jinja` renders cleanly:
/// - Deserializes string `tool_calls[*].function.arguments` into JSON objects (required by template).
/// - Leaves content strings and multimodal content part arrays intact.
fn normalize_messages_for_template(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|msg| {
            let mut obj = match msg.as_object() {
                Some(m) => m.clone(),
                None => return msg.clone(),
            };
            if let Some(Value::Array(tcs)) = obj.get_mut("tool_calls") {
                for tc in tcs.iter_mut() {
                    if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
                        match fn_obj.get("arguments") {
                            Some(Value::String(arg_str)) => {
                                let parsed = serde_json::from_str::<Value>(arg_str)
                                    .unwrap_or_else(|_| Value::Object(Map::new()));
                                let mapped = if parsed.is_object() {
                                    parsed
                                } else {
                                    let mut wrap = Map::new();
                                    wrap.insert("value".to_owned(), parsed);
                                    Value::Object(wrap)
                                };
                                fn_obj.insert("arguments".to_owned(), mapped);
                            }
                            Some(Value::Null) | None => {
                                fn_obj.insert("arguments".to_owned(), Value::Object(Map::new()));
                            }
                            _ => {}
                        }
                    }
                }
            }
            Value::Object(obj)
        })
        .collect()
}

pub fn resolve_reasoning_effort(raw: Option<&str>, enable_thinking: Option<bool>) -> &'static str {
    if enable_thinking == Some(false) {
        return "low";
    }
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") | Some("max") => "xhigh",
        _ => "high",
    }
}

impl MuseTokenizer {
    pub fn from_dir(model_dir: &Path, config_eos_ids: &[i32]) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = HfTokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;

        let jinja_path = model_dir.join("chat_template.jinja");
        let raw_template = if jinja_path.is_file() {
            std::fs::read_to_string(&jinja_path)
                .map_err(|e| format!("failed to read {}: {e}", jinja_path.display()))?
        } else {
            let tc_path = model_dir.join("tokenizer_config.json");
            let raw = std::fs::read_to_string(&tc_path)
                .map_err(|e| format!("failed to read {}: {e}", tc_path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid {}: {e}", tc_path.display()))?;
            val.get("chat_template")
                .and_then(Value::as_str)
                .ok_or_else(|| "chat_template not found in model dir".to_owned())?
                .to_owned()
        };
        let chat_template = strip_generation_tags(&raw_template);

        let tid = |s: &str, fallback: i32| -> i32 {
            inner
                .token_to_id(s)
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(fallback)
        };
        let start_id = tid("<|start|>", DEFAULT_START_TOKEN_ID);
        let message_id = tid("<|message|>", DEFAULT_MESSAGE_TOKEN_ID);
        let eom_id = tid("<|eom|>", DEFAULT_EOM_TOKEN_ID);
        let eot_id = tid("<|eot|>", DEFAULT_EOT_TOKEN_ID);
        let eos_id = tid("<|end_of_text|>", DEFAULT_EOS_TOKEN_ID);
        let image_start_id = tid("<|image_start|>", DEFAULT_IMAGE_START_ID);
        let image_end_id = tid("<|image_end|>", DEFAULT_IMAGE_END_ID);
        let patch_id = tid("<|patch|>", DEFAULT_IMAGE_TOKEN_ID);

        let mut eos_ids = Vec::new();
        for &id in config_eos_ids {
            if id != eom_id && !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        for id in [eos_id, eot_id] {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }

        Ok(Self {
            inner,
            chat_template,
            start_id,
            message_id,
            eom_id,
            eot_id,
            eos_id,
            image_start_id,
            image_end_id,
            patch_id,
            eos_ids,
        })
    }

    pub fn render_chat_prompt(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        reasoning_effort: &str,
        response_format: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        env.add_function("strftime_now", |_fmt: String| -> String {
            "2026-12-18".to_owned()
        });
        env.add_filter(
            "tojson",
            |val: minijinja::Value, kwargs: minijinja::value::Kwargs| -> Result<String, minijinja::Error> {
                let indent: Option<usize> = kwargs.get("indent").ok();
                let res = if indent.unwrap_or(0) > 0 {
                    serde_json::to_string_pretty(&val)
                } else {
                    serde_json::to_string(&val)
                };
                res.map_err(|e| {
                    minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        format!("tojson failed: {e}"),
                    )
                })
            },
        );
        env.add_template("chat", &self.chat_template)
            .map_err(|e| format!("failed to compile chat_template.jinja: {e}"))?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| format!("template lookup failed: {e}"))?;

        let norm_msgs = normalize_messages_for_template(messages);
        let mut ctx = Map::new();
        ctx.insert("messages".to_owned(), Value::Array(norm_msgs));
        ctx.insert(
            "add_generation_prompt".to_owned(),
            Value::Bool(add_generation_prompt),
        );
        ctx.insert(
            "reasoning_effort".to_owned(),
            Value::String(reasoning_effort.to_owned()),
        );
        if let Some(t) = tools
            && !t.is_empty()
        {
            ctx.insert("tools".to_owned(), Value::Array(t.to_vec()));
        }
        if let Some(rf) = response_format {
            ctx.insert("response_format".to_owned(), rf.clone());
        }
        tmpl.render(Value::Object(ctx))
            .map_err(|e| format!("chat template render failed: {e}"))
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, String> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| format!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Expands each `<|patch|>` token in `ids` into
    /// `[<|image_start|>, <|patch|> * image_token_counts[i], <|image_end|>]`,
    /// returning `(expanded_ids, patch_positions)` where `patch_positions` holds the exact
    /// sequence indices of every `<|patch|>` placeholder for vision embedding scatter.
    pub fn expand_image_patches(
        &self,
        ids: &[i32],
        image_token_counts: &[usize],
    ) -> Result<(Vec<i32>, Vec<i32>), String> {
        if image_token_counts.is_empty() {
            return Ok((ids.to_vec(), Vec::new()));
        }
        let mut out = Vec::with_capacity(
            ids.len() + image_token_counts.iter().sum::<usize>() + image_token_counts.len() * 2,
        );
        let mut positions = Vec::with_capacity(image_token_counts.iter().sum());
        let mut img_idx = 0usize;
        for &tok in ids {
            if tok == self.patch_id {
                let count = *image_token_counts.get(img_idx).ok_or_else(|| {
                    format!(
                        "more <|patch|> placeholders than images ({img_idx} >= {})",
                        image_token_counts.len()
                    )
                })?;
                img_idx += 1;
                out.push(self.image_start_id);
                for _ in 0..count {
                    positions.push(out.len() as i32);
                    out.push(self.patch_id);
                }
                out.push(self.image_end_id);
            } else {
                out.push(tok);
            }
        }
        if img_idx != image_token_counts.len() {
            return Err(format!(
                "fewer <|patch|> placeholders ({img_idx}) than images ({})",
                image_token_counts.len()
            ));
        }
        Ok((out, positions))
    }

    /// Decodes generated token IDs into a string where only real special control tokens
    /// (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>`) are mapped to
    /// unambiguous private-use sentinels for ATEM channel parsing.
    pub fn decode_with_atem_sentinels(&self, ids: &[i32]) -> Result<String, String> {
        let mut out = String::new();
        let mut chunk: Vec<u32> = Vec::new();
        let flush = |chunk: &mut Vec<u32>, out: &mut String| -> Result<(), String> {
            if !chunk.is_empty() {
                let s = self
                    .inner
                    .decode(chunk, true)
                    .map_err(|e| format!("tokenizer decode failed: {e}"))?;
                out.push_str(&s);
                chunk.clear();
            }
            Ok(())
        };
        for &id in ids {
            if id == self.start_id {
                flush(&mut chunk, &mut out)?;
                out.push_str(SENTINEL_START);
            } else if id == self.message_id {
                flush(&mut chunk, &mut out)?;
                out.push_str(SENTINEL_MESSAGE);
            } else if id == self.eom_id {
                flush(&mut chunk, &mut out)?;
                out.push_str(SENTINEL_EOM);
            } else if id == self.eot_id || id == self.eos_id {
                flush(&mut chunk, &mut out)?;
                out.push_str(SENTINEL_EOT);
            } else if id >= 0 {
                chunk.push(id as u32);
            }
        }
        flush(&mut chunk, &mut out)?;
        Ok(out)
    }

    pub fn parse_generated_tokens(&self, ids: &[i32]) -> Result<ParsedAtemReply, String> {
        self.parse_generated_tokens_streaming(ids, true)
    }

    pub fn parse_generated_tokens_streaming(
        &self,
        ids: &[i32],
        finished: bool,
    ) -> Result<ParsedAtemReply, String> {
        let marked = self.decode_with_atem_sentinels(ids)?;
        let mut parsed = parse_atem_reply_streaming(&marked, finished);
        // Count reasoning tokens approximately by locating tokens inside `to=self` spans.
        let mut in_self = false;
        let mut r_toks = 0usize;
        let mut seg_buf: Vec<u32> = Vec::new();
        let mut after_start = true; // generation prompt ends with `<|start|>assistant`
        for &id in ids {
            if id == self.start_id {
                in_self = false;
                after_start = true;
                seg_buf.clear();
            } else if id == self.message_id {
                if after_start {
                    let hdr = self.inner.decode(&seg_buf, true).unwrap_or_default();
                    in_self = extract_recipient(&hdr) == "self";
                    after_start = false;
                    seg_buf.clear();
                }
            } else if id == self.eom_id || id == self.eot_id || id == self.eos_id {
                in_self = false;
                after_start = false;
                seg_buf.clear();
            } else if after_start {
                if id >= 0 {
                    seg_buf.push(id as u32);
                }
            } else if in_self {
                r_toks += 1;
            }
        }
        parsed.reasoning_tokens = r_toks;
        Ok(parsed)
    }

    pub fn decode_plain(&self, ids: &[i32]) -> Result<String, String> {
        let u32_ids: Vec<u32> = ids.iter().filter(|&&id| id >= 0).map(|&id| id as u32).collect();
        self.inner
            .decode(&u32_ids, true)
            .map_err(|e| format!("tokenizer decode failed: {e}"))
    }
}

fn extract_recipient(header: &str) -> &str {
    let h = header.trim();
    if let Some(idx) = h.find("to=") {
        let rest = &h[idx + 3..];
        rest.split_whitespace().next().unwrap_or("user")
    } else if h.is_empty() || h == "assistant" {
        "user"
    } else {
        h
    }
}

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Parses ATEM `<atem:function_calls>...</atem:function_calls>` blocks from a tool channel body.
fn parse_atem_tool_calls(body: &str, call_counter: &mut usize) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(inv_start) = rest.find("<atem:invoke") {
        let after_tag = &rest[inv_start + "<atem:invoke".len()..];
        let Some(tag_end) = after_tag.find('>') else {
            break;
        };
        let header = &after_tag[..tag_end];
        let name = extract_xml_attr(header, "name")
            .map(|s| unescape_xml_attr(&s))
            .unwrap_or_default();
        let after_open = &after_tag[tag_end + 1..];
        let Some(inv_close) = after_open.find("</atem:invoke>") else {
            break;
        };
        let params_block = &after_open[..inv_close];
        let mut args = Map::new();
        let mut prest = params_block;
        while let Some(p_start) = prest.find("<atem:parameter") {
            let pafter = &prest[p_start + "<atem:parameter".len()..];
            let Some(ptag_end) = pafter.find('>') else {
                break;
            };
            let pheader = &pafter[..ptag_end];
            let pname = extract_xml_attr(pheader, "name")
                .map(|s| unescape_xml_attr(&s))
                .unwrap_or_default();
            let pbody_after = &pafter[ptag_end + 1..];
            let Some(pclose) = pbody_after.find("</atem:parameter>") else {
                break;
            };
            let raw_val = &pbody_after[..pclose];
            let parsed_val = parse_atem_param_value(raw_val);
            if !pname.is_empty() {
                args.insert(pname, parsed_val);
            }
            prest = &pbody_after[pclose + "</atem:parameter>".len()..];
        }
        if !name.is_empty() {
            *call_counter += 1;
            let arguments = serde_json::to_string(&Value::Object(args))
                .unwrap_or_else(|_| "{}".to_owned());
            calls.push(ToolCall {
                name,
                arguments,
            });
        }
        rest = &after_open[inv_close + "</atem:invoke>".len()..];
    }
    calls
}

fn extract_xml_attr(tag_attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = tag_attrs.find(&needle)? + needle.len();
    let end = tag_attrs[start..].find('"')?;
    Some(tag_attrs[start..start + end].to_owned())
}

fn parse_atem_param_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    if !trimmed.is_empty() {
        if let Ok(i) = trimmed.parse::<i64>() {
            return Value::Number(i.into());
        }
        if let Ok(f) = trimmed.parse::<f64>()
            && f.is_finite()
            && let Some(n) = serde_json::Number::from_f64(f)
        {
            return Value::Number(n);
        }
    }
    Value::String(raw.to_owned())
}

/// Parses sentinel-delimited Muse Glimmer 1.5 ATEM output (finalized).
pub fn parse_atem_reply(marked: &str) -> ParsedAtemReply {
    parse_atem_reply_streaming(marked, true)
}

/// Streaming-safe ATEM parser (`finished = false` holds back incomplete headers, ambiguous
/// commentary that may be reclassified once `to=user` arrives, and partial `<atem:` tool markup).
pub fn parse_atem_reply_streaming(marked: &str, finished: bool) -> ParsedAtemReply {
    let mut out = ParsedAtemReply::default();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut user_parts: Vec<String> = Vec::new();
    let mut commentary_parts: Vec<String> = Vec::new();
    let mut call_counter = 0usize;

    // Strip anything at or after `<|eot|>` / `<|end_of_text|>`.
    let active = marked.split(SENTINEL_EOT).next().unwrap_or(marked);

    // Split into message blocks separated by `<|start|>`. Note the very first block
    // begins directly after the prompt's `<|start|>assistant` (e.g. ` to=self\u{fdd1}...`).
    for (idx, block) in active.split(SENTINEL_START).enumerate() {
        let block = block.trim_end_matches(SENTINEL_EOM);
        if block.is_empty() {
            continue;
        }
        if let Some((header, body_raw)) = block.split_once(SENTINEL_MESSAGE) {
            let body = body_raw.split(SENTINEL_EOM).next().unwrap_or(body_raw);
            let recipient = extract_recipient(header);
            match recipient {
                "self" => {
                    if !body.is_empty() {
                        reasoning_parts.push(body.to_owned());
                    }
                }
                "user" => {
                    if !body.is_empty() {
                        user_parts.push(body.to_owned());
                    }
                }
                "commentary" => {
                    if !body.is_empty() {
                        commentary_parts.push(body.to_owned());
                    }
                }
                "developer" => {
                    // Administrative channel: drop.
                }
                _tool_name => {
                    let tcs = parse_atem_tool_calls(body, &mut call_counter);
                    if !tcs.is_empty() {
                        out.tool_calls.extend(tcs);
                    } else if finished
                        && !body.is_empty()
                        && !body.contains("<atem:")
                        && !body.contains("</atem:")
                    {
                        // Only fall back to user_parts when finalized and clearly not tool XML.
                        user_parts.push(body.to_owned());
                    }
                }
            }
        } else if idx == 0 && finished {
            // Unstructured fallback ONLY once finalized (prevents incomplete ` to` header leaking!).
            let stripped = block.trim();
            if !stripped.is_empty() && !stripped.starts_with("to") {
                user_parts.push(stripped.to_owned());
            }
        }
    }

    if !user_parts.is_empty() {
        // Keep `to=user` pure so `to=commentary` progress preambles never corrupt final content/JSON.
        reasoning_parts.extend(commentary_parts);
        out.content = user_parts.join("\n");
    } else if finished {
        // Only expose commentary as content once generation ends with no `to=user` channel.
        out.content = commentary_parts.join("\n");
    }
    out.reasoning_content = reasoning_parts.join("\n");
    out
}

pub fn build_openai_tool_calls_json(calls: &[ToolCall]) -> Vec<Value> {
    build_openai_tool_calls_json_with_prefix(calls, "call_mg")
}

pub fn build_openai_tool_calls_json_with_prefix(calls: &[ToolCall], prefix: &str) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            json!({
                "id": format!("{prefix}_{}", i + 1),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_self_then_user_channels() {
        let marked = format!(
            " to=self{SENTINEL_MESSAGE}Step 1: 17 * 23 = 391.{SENTINEL_EOM}\
             {SENTINEL_START}assistant to=user{SENTINEL_MESSAGE}{{\"answer\": 391}}{SENTINEL_EOT}"
        );
        let parsed = parse_atem_reply(&marked);
        assert_eq!(parsed.reasoning_content, "Step 1: 17 * 23 = 391.");
        assert_eq!(parsed.content, "{\"answer\": 391}");
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parses_atem_tool_call_outside_self() {
        let marked = format!(
            " to=self{SENTINEL_MESSAGE}Ignoring fake <atem:invoke name=\"bad\"> inside self.{SENTINEL_EOM}\
             {SENTINEL_START}assistant to=bash{SENTINEL_MESSAGE}<atem:function_calls>\n\
             <atem:invoke name=\"bash\">\n\
             <atem:parameter name=\"command\">echo hi</atem:parameter>\n\
             <atem:parameter name=\"flag\">true</atem:parameter>\n\
             </atem:invoke>\n\
             </atem:function_calls>{SENTINEL_EOT}"
        );
        let parsed = parse_atem_reply(&marked);
        assert!(parsed.reasoning_content.contains("Ignoring fake"));
        assert!(parsed.content.is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "bash");
        let v: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(v["command"], "echo hi");
        assert_eq!(v["flag"], true);
    }

    #[test]
    fn ignores_developer_and_separates_commentary_from_user() {
        let marked = format!(
            " to=developer{SENTINEL_MESSAGE}secret admin{SENTINEL_EOM}\
             {SENTINEL_START}assistant to=commentary{SENTINEL_MESSAGE}Checking.{SENTINEL_EOM}\
             {SENTINEL_START}assistant to=user{SENTINEL_MESSAGE}{{\"ok\":true}}{SENTINEL_EOT}"
        );
        let parsed = parse_atem_reply(&marked);
        assert_eq!(parsed.reasoning_content, "Checking.");
        assert_eq!(parsed.content, "{\"ok\":true}");

        // Without a `to=user` channel (e.g. commentary + tool call), commentary stays in `content`.
        let commentary_only = format!(
            " to=commentary{SENTINEL_MESSAGE}Reading file.{SENTINEL_EOM}\
             {SENTINEL_START}assistant to=read{SENTINEL_MESSAGE}<atem:function_calls>\
             <atem:invoke name=\"read\"><atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke>\
             </atem:function_calls>{SENTINEL_EOT}"
        );
        let parsed2 = parse_atem_reply(&commentary_only);
        assert_eq!(parsed2.content, "Reading file.");
        assert_eq!(parsed2.tool_calls.len(), 1);
    }

    #[test]
    fn streaming_prefix_cuts_never_leak_headers_commentary_or_partial_tool_xml() {
        let fixtures = [
            format!(" to=user{SENTINEL_MESSAGE}Hello world!{SENTINEL_EOT}"),
            format!(
                " to=self{SENTINEL_MESSAGE}Think step 1.{SENTINEL_EOM}\
                 {SENTINEL_START}assistant to=user{SENTINEL_MESSAGE}Final answer.{SENTINEL_EOT}"
            ),
            format!(
                " to=commentary{SENTINEL_MESSAGE}Checking.{SENTINEL_EOM}\
                 {SENTINEL_START}assistant to=user{SENTINEL_MESSAGE}{{\"ok\":true}}{SENTINEL_EOT}"
            ),
            format!(
                " to=bash{SENTINEL_MESSAGE}<atem:function_calls>\
                 <atem:invoke name=\"bash\"><atem:parameter name=\"count\">42</atem:parameter></atem:invoke>\
                 </atem:function_calls>{SENTINEL_EOT}"
            ),
        ];
        for full in &fixtures {
            let expected = parse_atem_reply(full);
            let mut acc_r = String::new();
            let mut acc_c = String::new();
            let mut sent_r = 0usize;
            let mut sent_c = 0usize;
            for (b_idx, _) in full.char_indices() {
                let prefix = &full[..b_idx];
                let p = parse_atem_reply_streaming(prefix, false);
                if p.reasoning_content.len() > sent_r {
                    acc_r.push_str(&p.reasoning_content[sent_r..]);
                    sent_r = p.reasoning_content.len();
                }
                if p.content.len() > sent_c {
                    acc_c.push_str(&p.content[sent_c..]);
                    sent_c = p.content.len();
                }
            }
            let fin = parse_atem_reply_streaming(full, true);
            if fin.reasoning_content.len() > sent_r {
                acc_r.push_str(&fin.reasoning_content[sent_r..]);
            }
            if fin.content.len() > sent_c {
                acc_c.push_str(&fin.content[sent_c..]);
            }
            assert_eq!(acc_r, expected.reasoning_content);
            assert_eq!(acc_c, expected.content);
        }
    }
}
