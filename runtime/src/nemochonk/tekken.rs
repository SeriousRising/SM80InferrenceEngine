//! Native Rust Tekken v15 tokenizer & Mistral 5 chat template formatter
//! (`tekken.json`, 262,144 vocab, 1,000 special tokens).

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{PreTokenizedString, PreTokenizer, SplitDelimiterBehavior};

const DEFAULT_TEKKEN_V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Format a `serde_json::Value` identically to Python's `json.dumps(obj, ensure_ascii=False)`
/// (default separators `(", ", ": ")`), matching `mistral-common`'s `InstructTokenizerV15`.
pub fn format_python_json(val: &serde_json::Value) -> String {
    fn write_val(v: &serde_json::Value, out: &mut String) {
        match v {
            serde_json::Value::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_val(item, out);
                }
                out.push(']');
            }
            serde_json::Value::Object(map) => {
                out.push('{');
                for (i, (k, item)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push_str(": ");
                    write_val(item, out);
                }
                out.push('}');
            }
            other => {
                out.push_str(&serde_json::to_string(other).unwrap_or_default());
            }
        }
    }
    let mut out = String::new();
    write_val(val, &mut out);
    out
}

pub const TOK_BOS: i32 = 1;
pub const TOK_EOS: i32 = 2;
pub const TOK_INST: i32 = 3;
pub const TOK_INST_END: i32 = 4;
pub const TOK_AVAILABLE_TOOLS: i32 = 5;
pub const TOK_AVAILABLE_TOOLS_END: i32 = 6;
pub const TOK_TOOL_RESULTS: i32 = 7;
pub const TOK_TOOL_RESULTS_END: i32 = 8;
pub const TOK_TOOL_CALLS: i32 = 9;
pub const TOK_IMG: i32 = 10;
pub const TOK_IMG_BREAK: i32 = 12;
pub const TOK_IMG_END: i32 = 13;
pub const TOK_SYSTEM: i32 = 17;
pub const TOK_SYSTEM_END: i32 = 18;
pub const TOK_TOOL_CONTENT: i32 = 19;
pub const TOK_ARGS: i32 = 32;
pub const TOK_CALL_ID: i32 = 33;
pub const TOK_THINK: i32 = 34;
pub const TOK_THINK_END: i32 = 35;
pub const TOK_MODEL_SETTINGS: i32 = 36;
pub const TOK_MODEL_SETTINGS_END: i32 = 37;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            _ => Err(format!("invalid reasoning_effort `{s}` (expected low|high|max)")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallSpec {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Optional assistant reasoning text (`[THINK]...[/THINK]`).
    pub reasoning_content: Option<String>,
    /// Optional assistant tool calls (`[TOOL_CALLS]name[ARGS]{json}`).
    pub tool_calls: Vec<ToolCallSpec>,
    /// Optional image grids `(nrows, ncols)` attached to this user turn.
    pub image_grids: Vec<(usize, usize)>,
}

#[derive(Deserialize)]
struct TekkenJsonConfig {
    default_num_special_tokens: usize,
    default_vocab_size: usize,
    #[serde(default)]
    pattern: Option<String>,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenJsonConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialEntry>,
}

pub struct TekkenTokenizer {
    pub vocab_size: usize,
    pub num_special_tokens: usize,
    /// Token bytes by ID (for ID >= num_special_tokens).
    id_to_bytes: Vec<Vec<u8>>,
    /// Special token strings by ID (0..num_special_tokens).
    special_id_to_str: HashMap<i32, String>,
    /// Byte-sequence -> rank (0..vocab_len) for BPE merge encoding.
    bytes_to_rank: HashMap<Vec<u8>, usize>,
    /// Exact Tekken v15 Oniguruma regex pre-tokenizer loaded from `tekken.json`.
    pre_tokenizer: Split,
}

impl TekkenTokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("tekken.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let parsed: TekkenFile = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = parsed.config.default_vocab_size;

        let mut special_id_to_str = HashMap::with_capacity(parsed.special_tokens.len());
        for sp in parsed.special_tokens {
            special_id_to_str.insert(sp.rank as i32, sp.token_str);
        }

        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut bytes_to_rank = HashMap::with_capacity(parsed.vocab.len());
        for entry in parsed.vocab {
            let raw = decode_base64(&entry.token_bytes)?;
            let id = entry.rank + num_special;
            if id < vocab_size {
                id_to_bytes[id] = raw.clone();
                bytes_to_rank.insert(raw, entry.rank);
            }
        }

        let pattern = parsed
            .config
            .pattern
            .unwrap_or_else(|| DEFAULT_TEKKEN_V15_PATTERN.to_owned());
        let pre_tokenizer = Split::new(
            SplitPattern::Regex(pattern),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| format!("failed to compile Tekken regex pattern: {e}"))?;

        Ok(Self {
            vocab_size,
            num_special_tokens: num_special,
            id_to_bytes,
            special_id_to_str,
            bytes_to_rank,
            pre_tokenizer,
        })
    }

    /// Build a tiny in-memory tokenizer for CPU unit tests.
    pub fn synthetic_ascii() -> Self {
        let num_special = 1000usize;
        let vocab_size = num_special + 256;
        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut bytes_to_rank = HashMap::with_capacity(256);
        for b in 0u8..=255 {
            let v = vec![b];
            id_to_bytes[num_special + b as usize] = v.clone();
            bytes_to_rank.insert(v, b as usize);
        }
        let mut special_id_to_str = HashMap::new();
        special_id_to_str.insert(TOK_BOS, "<s>".to_owned());
        special_id_to_str.insert(TOK_EOS, "</s>".to_owned());
        special_id_to_str.insert(TOK_INST, "[INST]".to_owned());
        special_id_to_str.insert(TOK_INST_END, "[/INST]".to_owned());
        special_id_to_str.insert(TOK_AVAILABLE_TOOLS, "[AVAILABLE_TOOLS]".to_owned());
        special_id_to_str.insert(TOK_AVAILABLE_TOOLS_END, "[/AVAILABLE_TOOLS]".to_owned());
        special_id_to_str.insert(TOK_TOOL_RESULTS, "[TOOL_RESULTS]".to_owned());
        special_id_to_str.insert(TOK_TOOL_RESULTS_END, "[/TOOL_RESULTS]".to_owned());
        special_id_to_str.insert(TOK_TOOL_CALLS, "[TOOL_CALLS]".to_owned());
        special_id_to_str.insert(TOK_ARGS, "[ARGS]".to_owned());
        special_id_to_str.insert(TOK_CALL_ID, "[CALL_ID]".to_owned());
        special_id_to_str.insert(TOK_THINK, "[THINK]".to_owned());
        special_id_to_str.insert(TOK_THINK_END, "[/THINK]".to_owned());
        special_id_to_str.insert(TOK_MODEL_SETTINGS, "[MODEL_SETTINGS]".to_owned());
        special_id_to_str.insert(TOK_MODEL_SETTINGS_END, "[/MODEL_SETTINGS]".to_owned());
        let pre_tokenizer = Split::new(
            SplitPattern::Regex(DEFAULT_TEKKEN_V15_PATTERN.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .expect("default Tekken v15 regex must compile");
        Self {
            vocab_size,
            num_special_tokens: num_special,
            id_to_bytes,
            special_id_to_str,
            bytes_to_rank,
            pre_tokenizer,
        }
    }

    /// Split text into exact Tekken v15 pre-token chunks using the `tekken.json` regex.
    pub fn pretokenize_chunks(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut pts = PreTokenizedString::from(text);
        if self.pre_tokenizer.pre_tokenize(&mut pts).is_ok() {
            pts.get_splits(
                tokenizers::OffsetReferential::Original,
                tokenizers::OffsetType::Byte,
            )
            .into_iter()
            .map(|(s, _, _)| s.to_owned())
            .collect()
        } else {
            vec![text.to_owned()]
        }
    }

    /// Encode plain UTF-8 text using exact Tekken v15 regex pre-tokenization + BPE rank merges.
    pub fn encode_text(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for piece in self.pretokenize_chunks(text) {
            self.bpe_encode_bytes(piece.as_bytes(), &mut out);
        }
        out
    }

    fn bpe_encode_bytes(&self, bytes: &[u8], out: &mut Vec<i32>) {
        if bytes.is_empty() {
            return;
        }
        if let Some(&rank) = self.bytes_to_rank.get(bytes) {
            out.push((rank + self.num_special_tokens) as i32);
            return;
        }
        // Standard Byte-Pair Encoding: start with 1-byte parts and repeatedly merge lowest-rank adjacent pair.
        let mut parts: Vec<usize> = (0..=bytes.len()).collect();
        while parts.len() > 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..parts.len() - 2 {
                let slice = &bytes[parts[i]..parts[i + 2]];
                if let Some(&rank) = self.bytes_to_rank.get(slice)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            if let Some(idx) = best_idx {
                parts.remove(idx + 1);
            } else {
                break;
            }
        }
        for i in 0..parts.len() - 1 {
            let slice = &bytes[parts[i]..parts[i + 1]];
            if let Some(&rank) = self.bytes_to_rank.get(slice) {
                out.push((rank + self.num_special_tokens) as i32);
            } else {
                for &b in slice {
                    if let Some(&r) = self.bytes_to_rank.get(&[b][..]) {
                        out.push((r + self.num_special_tokens) as i32);
                    }
                }
            }
        }
    }

    /// Decode a sequence of token IDs to UTF-8 text (skipping control tokens by default).
    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if id < 0 || id as usize >= self.vocab_size {
                continue;
            }
            if (id as usize) < self.num_special_tokens {
                if !skip_special
                    && let Some(s) = self.special_id_to_str.get(&id)
                {
                    raw.extend_from_slice(s.as_bytes());
                }
            } else {
                raw.extend_from_slice(&self.id_to_bytes[id as usize]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id >= self.num_special_tokens as i32 && (id as usize) < self.vocab_size {
            &self.id_to_bytes[id as usize]
        } else {
            &[]
        }
    }

    /// Format Mistral 5 v15 chat prompt with optional `reasoning_effort` and Pixtral image grids.
    pub fn format_chat(&self, messages: &[ChatMessage], effort: Option<ReasoningEffort>) -> Vec<i32> {
        self.format_chat_with_tools(messages, None, effort)
    }

    /// Format Mistral 5 v15 (`InstructTokenizerV15`) chat prompt with optional tools, reasoning effort,
    /// assistant thinking/tool_calls, tool results, and Pixtral image grids.
    pub fn format_chat_with_tools(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        effort: Option<ReasoningEffort>,
    ) -> Vec<i32> {
        let mut ids = vec![TOK_BOS];
        let has_user = messages.iter().any(|m| m.role == "user");
        let mut emitted_tools_settings = false;

        let emit_tools_settings = |ids: &mut Vec<i32>| {
            if let Some(tj) = tools_json
                && !tj.is_empty()
            {
                ids.push(TOK_AVAILABLE_TOOLS);
                ids.extend(self.encode_text(tj));
                ids.push(TOK_AVAILABLE_TOOLS_END);
            }
            if let Some(eff) = effort {
                ids.push(TOK_MODEL_SETTINGS);
                let settings_json = format!(r#"{{"reasoning_effort": "{}"}}"#, eff.as_str());
                ids.extend(self.encode_text(&settings_json));
                ids.push(TOK_MODEL_SETTINGS_END);
            }
        };

        if !has_user {
            emit_tools_settings(&mut ids);
            emitted_tools_settings = true;
        }

        for msg in messages {
            match msg.role.as_str() {
                "system" | "developer" => {
                    ids.push(TOK_SYSTEM);
                    ids.extend(self.encode_text(&msg.content));
                    ids.push(TOK_SYSTEM_END);
                }
                "user" => {
                    if !emitted_tools_settings {
                        emit_tools_settings(&mut ids);
                        emitted_tools_settings = true;
                    }
                    ids.push(TOK_INST);
                    for &(nrows, ncols) in &msg.image_grids {
                        for r in 0..nrows {
                            for _ in 0..ncols {
                                ids.push(TOK_IMG);
                            }
                            if r + 1 < nrows {
                                ids.push(TOK_IMG_BREAK);
                            } else {
                                ids.push(TOK_IMG_END);
                            }
                        }
                    }
                    ids.extend(self.encode_text(&msg.content));
                    ids.push(TOK_INST_END);
                }
                "assistant" => {
                    if let Some(ref think) = msg.reasoning_content
                        && !think.is_empty()
                    {
                        ids.push(TOK_THINK);
                        ids.extend(self.encode_text(think));
                        ids.push(TOK_THINK_END);
                    }
                    if !msg.content.is_empty() {
                        ids.extend(self.encode_text(&msg.content));
                    }
                    for tc in &msg.tool_calls {
                        ids.push(TOK_TOOL_CALLS);
                        ids.extend(self.encode_text(&tc.name));
                        ids.push(TOK_ARGS);
                        let norm_args = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                            .map(|v| format_python_json(&v))
                            .unwrap_or_else(|_| tc.arguments.clone());
                        ids.extend(self.encode_text(&norm_args));
                    }
                    ids.push(TOK_EOS);
                }
                "tool" => {
                    ids.push(TOK_TOOL_RESULTS);
                    ids.extend(self.encode_text(&msg.content));
                    ids.push(TOK_TOOL_RESULTS_END);
                }
                _ => {
                    ids.push(TOK_INST);
                    ids.extend(self.encode_text(&msg.content));
                    ids.push(TOK_INST_END);
                }
            }
        }
        ids
    }

    /// Parse generated Mistral v15 token IDs into `(reasoning_content, content, tool_calls)`.
    /// Supports native V13/V15 `[TOOL_CALLS]name[ARGS]{json}` (multiple sequential calls),
    /// optional V11 `[CALL_ID]` skipping, and legacy JSON-array `[TOOL_CALLS][{...}]`.
    pub fn parse_assistant_output(&self, ids: &[i32]) -> (String, String, Vec<ToolCallSpec>) {
        let mut reasoning_ids = Vec::new();
        let mut content_ids = Vec::new();
        let mut tool_calls = Vec::new();

        let mut in_think = false;
        let mut i = 0usize;
        while i < ids.len() {
            let id = ids[i];
            if id == TOK_EOS {
                break;
            }
            if id == TOK_THINK {
                in_think = true;
                i += 1;
                continue;
            }
            if id == TOK_THINK_END {
                in_think = false;
                i += 1;
                continue;
            }
            if in_think {
                reasoning_ids.push(id);
                i += 1;
                continue;
            }
            if id == TOK_TOOL_CALLS {
                i += 1;
                // Collect tokens until next TOK_TOOL_CALLS or TOK_EOS
                let start = i;
                while i < ids.len() && ids[i] != TOK_TOOL_CALLS && ids[i] != TOK_EOS {
                    i += 1;
                }
                let seg = &ids[start..i];
                if let Some(args_pos) = seg.iter().position(|&t| t == TOK_ARGS) {
                    let name_end = seg[..args_pos]
                        .iter()
                        .position(|&t| t == TOK_CALL_ID)
                        .unwrap_or(args_pos);
                    let name = self.decode(&seg[..name_end], true).trim().to_owned();
                    let raw_args = self.decode(&seg[args_pos + 1..], true).trim().to_owned();
                    let arguments = if raw_args.is_empty() {
                        "{}".to_owned()
                    } else {
                        raw_args
                    };
                    if !name.is_empty() {
                        tool_calls.push(ToolCallSpec { name, arguments });
                    }
                } else {
                    // Fallback: legacy JSON array/object following [TOOL_CALLS]
                    let raw = self.decode(seg, true);
                    let trimmed = raw.trim();
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                        let items: Vec<&serde_json::Value> = match &val {
                            serde_json::Value::Array(arr) => arr.iter().collect(),
                            serde_json::Value::Object(_) => vec![&val],
                            _ => vec![],
                        };
                        for item in items {
                            let name = item
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .trim()
                                .to_owned();
                            if name.is_empty() {
                                continue;
                            }
                            let arguments = match item.get("arguments") {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(other) => other.to_string(),
                                None => "{}".to_owned(),
                            };
                            tool_calls.push(ToolCallSpec { name, arguments });
                        }
                    } else if !trimmed.is_empty() {
                        content_ids.extend_from_slice(seg);
                    }
                }
                continue;
            }
            content_ids.push(id);
            i += 1;
        }

        (
            self.decode(&reasoning_ids, true),
            self.decode(&content_ids, true),
            tool_calls,
        )
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return Err(format!("invalid base64 byte {b}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_roundtrip_and_chat_format() {
        let tok = TekkenTokenizer::synthetic_ascii();
        let ids = tok.encode_text("Hello world 123!");
        assert_eq!(tok.decode(&ids, true), "Hello world 123!");
        let chat = tok.format_chat(
            &[ChatMessage {
                role: "user".to_owned(),
                content: "Hi".to_owned(),
                reasoning_content: None,
                tool_calls: vec![],
                image_grids: vec![(2, 3)],
            }],
            Some(ReasoningEffort::High),
        );
        assert_eq!(chat[0], TOK_BOS);
        assert_eq!(chat[1], TOK_MODEL_SETTINGS);
        // Must contain 2*3 = 6 [IMG], 1 [IMG_BREAK], 1 [IMG_END]
        assert_eq!(chat.iter().filter(|&&t| t == TOK_IMG).count(), 6);
        assert_eq!(chat.iter().filter(|&&t| t == TOK_IMG_BREAK).count(), 1);
        assert_eq!(chat.iter().filter(|&&t| t == TOK_IMG_END).count(), 1);
    }

    #[test]
    fn v15_tools_format_and_parse_roundtrip() {
        let tok = TekkenTokenizer::synthetic_ascii();
        let tools_json = r#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]"#;
        let msgs = vec![
            ChatMessage {
                role: "system".to_owned(),
                content: "You are helpful.".to_owned(),
                reasoning_content: None,
                tool_calls: vec![],
                image_grids: vec![],
            },
            ChatMessage {
                role: "user".to_owned(),
                content: "Run ls".to_owned(),
                reasoning_content: None,
                tool_calls: vec![],
                image_grids: vec![],
            },
            ChatMessage {
                role: "assistant".to_owned(),
                content: String::new(),
                reasoning_content: Some("Need ls.".to_owned()),
                tool_calls: vec![ToolCallSpec {
                    name: "bash".to_owned(),
                    arguments: r#"{"command":"ls"}"#.to_owned(),
                }],
                image_grids: vec![],
            },
            ChatMessage {
                role: "tool".to_owned(),
                content: "Cargo.toml".to_owned(),
                reasoning_content: None,
                tool_calls: vec![],
                image_grids: vec![],
            },
        ];
        let prompt = tok.format_chat_with_tools(&msgs, Some(tools_json), Some(ReasoningEffort::High));
        // Order: BOS -> SYSTEM -> AVAILABLE_TOOLS -> MODEL_SETTINGS -> INST -> assistant(THINK+TOOL_CALLS+ARGS+EOS) -> TOOL_RESULTS
        let pos = |t: i32| prompt.iter().position(|&x| x == t).unwrap();
        assert_eq!(prompt[0], TOK_BOS);
        assert!(pos(TOK_SYSTEM) < pos(TOK_AVAILABLE_TOOLS));
        assert!(pos(TOK_AVAILABLE_TOOLS) < pos(TOK_MODEL_SETTINGS));
        assert!(pos(TOK_MODEL_SETTINGS) < pos(TOK_INST));
        assert!(pos(TOK_THINK) < pos(TOK_TOOL_CALLS));
        assert!(pos(TOK_TOOL_CALLS) < pos(TOK_ARGS));
        assert!(pos(TOK_ARGS) < pos(TOK_TOOL_RESULTS));

        // Parse multi-call assistant output
        let mut out_ids = vec![TOK_THINK];
        out_ids.extend(tok.encode_text("check files"));
        out_ids.push(TOK_THINK_END);
        out_ids.push(TOK_TOOL_CALLS);
        out_ids.extend(tok.encode_text("bash"));
        out_ids.push(TOK_ARGS);
        out_ids.extend(tok.encode_text(r#"{"command":"pwd"}"#));
        out_ids.push(TOK_TOOL_CALLS);
        out_ids.extend(tok.encode_text("read_file"));
        out_ids.push(TOK_CALL_ID);
        out_ids.extend(tok.encode_text("abc123456"));
        out_ids.push(TOK_ARGS);
        out_ids.extend(tok.encode_text(r#"{"path":"README.md"}"#));
        out_ids.push(TOK_EOS);
        let (r, c, calls) = tok.parse_assistant_output(&out_ids);
        assert_eq!(r, "check files");
        assert_eq!(c, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments, r#"{"command":"pwd"}"#);
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments, r#"{"path":"README.md"}"#);
    }

    #[test]
    fn exact_v15_pretokenizer_and_python_json_match_mistral_common() {
        let tok = TekkenTokenizer::synthetic_ascii();
        assert_eq!(
            tok.pretokenize_chunks(r#"{"reasoning_effort": "high"}"#),
            vec!["{\"", "reasoning", "_effort", "\":", " \"", "high", "\"}"]
        );
        assert_eq!(
            tok.pretokenize_chunks("def foo(x: int = 12345) -> bool:\n    return x != 0\n"),
            vec![
                "def", " foo", "(x", ":", " int", " =", " ", "12", "345", ")", " ->", " bool",
                ":\n", "   ", " return", " x", " !=", " ", "0", "\n"
            ]
        );
        let v = serde_json::json!([{"type": "function", "function": {"name": "bash"}}]);
        assert_eq!(
            format_python_json(&v),
            r#"[{"type": "function", "function": {"name": "bash"}}]"#
        );
    }
}
