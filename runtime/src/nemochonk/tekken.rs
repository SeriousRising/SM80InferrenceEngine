//! Native Rust Tekken v15 tokenizer & Mistral 5 chat template formatter
//! (`tekken.json`, 262,144 vocab, 1,000 special tokens).

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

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

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Optional image grids `(nrows, ncols)` attached to this user turn.
    pub image_grids: Vec<(usize, usize)>,
}

#[derive(Deserialize)]
struct TekkenJsonConfig {
    default_num_special_tokens: usize,
    default_vocab_size: usize,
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

        Ok(Self {
            vocab_size,
            num_special_tokens: num_special,
            id_to_bytes,
            special_id_to_str,
            bytes_to_rank,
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
        special_id_to_str.insert(TOK_THINK, "[THINK]".to_owned());
        special_id_to_str.insert(TOK_THINK_END, "[/THINK]".to_owned());
        Self {
            vocab_size,
            num_special_tokens: num_special,
            id_to_bytes,
            special_id_to_str,
            bytes_to_rank,
        }
    }

    /// Encode plain UTF-8 text using byte-pair rank merges (exact Tiktoken/Tekken BPE).
    pub fn encode_text(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for piece in split_pretoken_chunks(text) {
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
        let mut ids = vec![TOK_BOS];
        if let Some(eff) = effort {
            ids.push(TOK_MODEL_SETTINGS);
            let settings_json = format!(r#"{{"reasoning_effort":"{}"}}"#, eff.as_str());
            ids.extend(self.encode_text(&settings_json));
            ids.push(TOK_MODEL_SETTINGS_END);
        }
        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    ids.push(TOK_SYSTEM);
                    ids.extend(self.encode_text(&msg.content));
                    ids.push(TOK_SYSTEM_END);
                }
                "user" => {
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
                    ids.extend(self.encode_text(&msg.content));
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
}

/// Lightweight whitespace/punctuation/word pre-tokenizer matching Tekken's split boundaries.
fn split_pretoken_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b == b'\r' || b == b'\n' {
            i += 1;
            while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
        } else if b == b' ' {
            i += 1;
            if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else if i < bytes.len() && bytes[i] == b' ' {
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
            }
        } else if b.is_ascii_alphabetic() {
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            let mut cnt = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() && cnt < 3 {
                i += 1;
                cnt += 1;
            }
        } else {
            // Single UTF-8 char
            let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            i += ch_len;
        }
        chunks.push(&text[start..i]);
    }
    chunks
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
}
