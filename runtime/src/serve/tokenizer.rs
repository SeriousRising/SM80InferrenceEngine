//! Tokenizer access for sm80-serve. By default, workers use persistent
//! Python helpers over a JSON line protocol. Native ByteLevel encoding and
//! decoding are opt-in and delegate unsupported requests to the same helper.
//! Tests also use [`MockTokenizer`], a byte-level stand-in.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::openai::Message;

/// How a tokenizer call failed, so the HTTP layer can keep helper-level
/// input errors as 400 while timeouts/unavailable helpers are 500/503.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenizerError {
    /// The helper rejected the input (bad messages/template): HTTP 400.
    Helper(String),
    /// No reply within the read timeout; helper killed + respawned: 500.
    Timeout(String),
    /// Helper unreachable even after a respawn: HTTP 503.
    Unavailable(String),
}

impl TokenizerError {
    pub fn helper(message: impl Into<String>) -> Self {
        Self::Helper(message.into())
    }
    fn unavailable(message: impl Into<String>) -> Self {
        Self::Unavailable(message.into())
    }
    pub fn message(&self) -> &str {
        match self {
            Self::Helper(message) | Self::Timeout(message) | Self::Unavailable(message) => message,
        }
    }
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message())
    }
}
impl std::error::Error for TokenizerError {}

pub(super) const MAX_DECODE_ROWS: usize = 16;
// 16 KiB of token IDs, also bounding the worst-case decimal JSON payload.
pub(super) const MAX_BATCH_IDS: usize = 4096;
pub type DecodedRow = Result<String, TokenizerError>;

pub trait Tokenizer {
    /// Applies the checkpoint chat template. `chat_template_kwargs` is the
    /// request's object with `enable_thinking` as the server decided it
    /// (null leaves it false in the helper). `tools` are the
    /// request's declared tools (empty for none), rendered by the
    /// template into the system block.
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError>;
    /// Decodes ids with special tokens skipped (EOS renders as nothing).
    /// A `<think>`, `</think>`, `<tool_call>` or `</tool_call>` token is
    /// written with [`MARK`] in place of its `<`, so the reply splitters
    /// can tell the token from the same string written as plain text;
    /// [`unmark`] gives the text itself.
    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError>;
    /// Returns one independent marked decode result per input window, in order.
    fn decode_marked_batch(&mut self, rows: &[&[i32]]) -> Vec<DecodedRow> {
        rows.iter().map(|ids| self.decode(ids)).collect()
    }

    /// The id of `added` when it is one of the vocabulary's added tokens,
    /// and for each of `plain` the ids its text encodes to with no added
    /// token matched. Asked at start by `--tool-call-header-newline`
    /// and `--thinking-budget` only; a tokenizer that cannot answer
    /// leaves those rules off.
    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let _ = (added, plain);
        Err(TokenizerError::helper(
            "this tokenizer cannot look up token ids",
        ))
    }

    /// IDs registered as special by the tokenizer, including added special tokens.
    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        Ok(Vec::new())
    }
}

/// Stands for the `<` of a real tag token in decoded text. A Unicode
/// noncharacter, as the prompt side's sentinel is (Unit OOOO).
pub const MARK: char = '\u{fdd1}';
/// A `MARK` or `ESCAPE` the model wrote itself is `ESCAPE` plus a digit:
/// a decode can yield any character, so no single one is free.
pub const ESCAPE: char = '\u{fdd2}';
const LITERAL_MARK: &str = "\u{fdd2}1";
const LITERAL_ESCAPE: &str = "\u{fdd2}2";

/// Decoded text as the text it stands for. A piece of decoded text can
/// be unmarked on its own when it does not cut an escape in two: the
/// detokenizers cut where a decode ended and the splitters beside a
/// tag, a newline or whitespace, and an escape is one decoded character.
pub fn unmark(text: String) -> String {
    if !text.contains([MARK, ESCAPE]) {
        return text;
    }
    text.replace(MARK, "<")
        .replace(LITERAL_MARK, "\u{fdd1}")
        .replace(LITERAL_ESCAPE, "\u{fdd2}")
}

const GPT2_CHAR_TABLE_LEN: usize = 324; // U+0143 + 1

const fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next_cp: u32 = 256;
    let mut byte: usize = 0;
    while byte < 256 {
        let is_direct = (byte >= b'!' as usize && byte <= b'~' as usize)
            || (byte >= 0xA1 && byte <= 0xAC)
            || (byte >= 0xAE && byte <= 0xFF);
        if is_direct {
            table[byte] = match char::from_u32(byte as u32) {
                Some(ch) => ch,
                None => unreachable!(),
            };
        } else {
            table[byte] = match char::from_u32(next_cp) {
                Some(ch) => ch,
                None => unreachable!(),
            };
            next_cp += 1;
        }
        byte += 1;
    }
    table
}

const fn build_gpt2_char_to_byte() -> [Option<u8>; GPT2_CHAR_TABLE_LEN] {
    let forward = build_gpt2_byte_to_char();
    let mut inverse = [None; GPT2_CHAR_TABLE_LEN];
    let mut byte: usize = 0;
    while byte < 256 {
        let cp = forward[byte] as usize;
        inverse[cp] = Some(byte as u8);
        byte += 1;
    }
    inverse
}

const GPT2_BYTE_TO_CHAR: [char; 256] = build_gpt2_byte_to_char();
const GPT2_CHAR_TO_BYTE: [Option<u8>; GPT2_CHAR_TABLE_LEN] = build_gpt2_char_to_byte();

/// Exact GPT-2 `bytes_to_unicode()` forward mapping for byte `0x00..=0xFF`.
#[inline]
pub const fn gpt2_byte_to_char(byte: u8) -> char {
    GPT2_BYTE_TO_CHAR[byte as usize]
}

/// Exact inverse of GPT-2 `bytes_to_unicode()`: maps one of the 256 GPT-2
/// Unicode codepoints back to its raw `u8` byte, or `None` for any other char.
#[inline]
pub const fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < GPT2_CHAR_TABLE_LEN {
        GPT2_CHAR_TO_BYTE[cp]
    } else {
        None
    }
}

const TOKEN_FLAG_PRESENT: u8 = 1 << 0;
const TOKEN_FLAG_SPECIAL: u8 = 1 << 1;
const TOKEN_FLAG_ADDED: u8 = 1 << 2;
const TOKEN_FLAG_NEEDS_FALLBACK: u8 = 1 << 3;
const MAX_NATIVE_VOCAB_ID: usize = 16_000_000;

const QWEN_REPLY_TAGS: [(&str, &str); 4] = [
    ("<think>", "\u{fdd1}think>"),
    ("</think>", "\u{fdd1}/think>"),
    ("<tool_call>", "\u{fdd1}tool_call>"),
    ("</tool_call>", "\u{fdd1}/tool_call>"),
];

const INKLING2_DETECT_TOKENS: [&str; 3] = [
    super::inkling2::RAW_CONTENT_MODEL_END_SAMPLING,
    super::inkling2::RAW_CONTENT_THINKING,
    super::inkling2::RAW_CONTENT_INVOKE_TOOL_JSON,
];

const INKLING2_REPLY_TAGS: [(&str, &str); 8] = [
    (
        super::inkling2::RAW_MESSAGE_MODEL,
        super::inkling2::MESSAGE_MODEL,
    ),
    (
        super::inkling2::RAW_CONTENT_THINKING,
        super::inkling2::CONTENT_THINKING,
    ),
    (
        super::inkling2::RAW_CONTENT_TEXT,
        super::inkling2::CONTENT_TEXT,
    ),
    (
        super::inkling2::RAW_CONTENT_INVOKE_TOOL_JSON,
        super::inkling2::CONTENT_INVOKE_TOOL_JSON,
    ),
    (
        super::inkling2::RAW_CONTENT_INVOKE_TOOL_TEXT,
        super::inkling2::CONTENT_INVOKE_TOOL_TEXT,
    ),
    (
        super::inkling2::RAW_CONTENT_TOOL_ERROR,
        super::inkling2::CONTENT_TOOL_ERROR,
    ),
    (
        super::inkling2::RAW_END_MESSAGE,
        super::inkling2::END_MESSAGE,
    ),
    (
        super::inkling2::RAW_CONTENT_MODEL_END_SAMPLING,
        super::inkling2::CONTENT_MODEL_END_SAMPLING,
    ),
];

#[derive(Clone, Copy, Debug, Default)]
struct TokenEntry {
    offset: u32,
    len: u32,
    flags: u8,
}

impl TokenEntry {
    #[inline]
    const fn is_present(self) -> bool {
        (self.flags & TOKEN_FLAG_PRESENT) != 0
    }

    #[inline]
    const fn is_special(self) -> bool {
        (self.flags & TOKEN_FLAG_SPECIAL) != 0
    }

    #[inline]
    const fn needs_fallback(self) -> bool {
        (self.flags & TOKEN_FLAG_NEEDS_FALLBACK) != 0
    }
}

/// Native in-process Rust `ByteLevel` BPE detokenizer parsed once from
/// `<checkpoint_dir>/tokenizer.json` (`--fast-native-detokenizer`).
///
/// Eliminates per-step stdin/stdout IPC round-trips to the Python tokenizer
/// helper while preserving exact byte-for-byte parity with `tools/tokenize_prompt.py`
/// (`decode_ids`, `decode_marked`, `decode_marked_batch`, multi-byte UTF-8 splits,
/// special-token skipping, and `MARK`/`ESCAPE` handling).
#[derive(Debug)]
pub struct NativeByteLevelDetokenizer {
    arena: Vec<u8>,
    entries: Vec<TokenEntry>,
    reply_tags: Vec<(i32, &'static str)>,
    vocab_count: usize,
    added_count: usize,
    inkling2: bool,
}

impl NativeByteLevelDetokenizer {
    /// Parses `<checkpoint_dir>/tokenizer.json` (and checks optional
    /// `<checkpoint_dir>/tokenizer_config.json`) into a native detokenizer.
    /// Returns `Err(reason)` if the file is missing or uses an unsupported
    /// decoder/normalizer/cleanup configuration so callers can fall back cleanly.
    pub fn load_from_checkpoint_dir(checkpoint_dir: &Path) -> Result<Self, String> {
        let (root, config) = read_checkpoint_tokenizer(checkpoint_dir)?;
        Self::from_checkpoint_values(&root, config.as_ref())
    }

    fn from_checkpoint_values(root: &Value, config: Option<&Value>) -> Result<Self, String> {
        if config.and_then(|cfg| cfg["clean_up_tokenization_spaces"].as_bool()) == Some(true) {
            return Err("tokenizer_config.json enables clean_up_tokenization_spaces".to_owned());
        }
        let mut detok = Self::from_value(root)?;
        if let Some(cfg) = config {
            detok.reconcile_tokenizer_config(cfg)?;
        }
        Ok(detok)
    }

    /// Parses a `tokenizer.json` string directly (primarily for unit tests).
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid tokenizer.json: {e}"))?;
        Self::from_value(&root)
    }

    fn from_value(root: &Value) -> Result<Self, String> {
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer.json missing model object".to_owned())?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            return Err(format!(
                "unsupported model.type {:?}",
                model.get("type").and_then(Value::as_str)
            ));
        }

        let decoder = root
            .get("decoder")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer.json missing ByteLevel decoder object".to_owned())?;
        if decoder.get("type").and_then(Value::as_str) != Some("ByteLevel") {
            return Err(format!(
                "unsupported decoder.type {:?}",
                decoder.get("type").and_then(Value::as_str)
            ));
        }
        match decoder.get("add_prefix_space") {
            None | Some(Value::Bool(false)) => {}
            Some(other) => {
                return Err(format!("unsupported decoder.add_prefix_space {other}"));
            }
        }

        match root.get("normalizer") {
            None | Some(Value::Null) => {}
            Some(Value::Object(norm))
                if norm.get("type").and_then(Value::as_str) == Some("NFC") => {}
            Some(other) => {
                return Err(format!(
                    "unsupported normalizer {:?}",
                    other.get("type").and_then(Value::as_str)
                ));
            }
        }

        let vocab = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer.json missing model.vocab object".to_owned())?;
        let added_tokens = match root.get("added_tokens") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(items)) => items.as_slice(),
            Some(_) => return Err("tokenizer.json added_tokens must be an array".to_owned()),
        };

        let mut max_id: Option<usize> = None;
        for id_val in vocab.values() {
            let id = parse_token_id(id_val, "model.vocab")?;
            max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
        }
        for item in added_tokens {
            let obj = item
                .as_object()
                .ok_or_else(|| "tokenizer.json added_tokens entry must be an object".to_owned())?;
            let id = obj
                .get("id")
                .ok_or_else(|| "tokenizer.json added_tokens entry missing id".to_owned())
                .and_then(|v| parse_token_id(v, "added_tokens"))?;
            max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
        }

        let table_len = max_id.map_or(0, |id| id + 1);
        let mut entries = vec![TokenEntry::default(); table_len];
        let mut arena = Vec::with_capacity(vocab.len().saturating_mul(8));

        let mut scratch = Vec::with_capacity(64);
        for (token_str, id_val) in vocab {
            let id = parse_token_id(id_val, "model.vocab")?;
            scratch.clear();
            let mut valid_byte_level = true;
            for ch in token_str.chars() {
                if let Some(b) = gpt2_char_to_byte(ch) {
                    scratch.push(b);
                } else {
                    valid_byte_level = false;
                    break;
                }
            }
            if valid_byte_level {
                let offset = u32::try_from(arena.len())
                    .map_err(|_| "tokenizer arena exceeds 4 GiB".to_owned())?;
                let len = u32::try_from(scratch.len())
                    .map_err(|_| "token byte length exceeds u32".to_owned())?;
                arena.extend_from_slice(&scratch);
                entries[id] = TokenEntry {
                    offset,
                    len,
                    flags: TOKEN_FLAG_PRESENT,
                };
            } else {
                entries[id] = TokenEntry {
                    offset: 0,
                    len: 0,
                    flags: TOKEN_FLAG_PRESENT | TOKEN_FLAG_NEEDS_FALLBACK,
                };
            }
        }

        let mut added_vocab: HashMap<String, i32> = HashMap::with_capacity(added_tokens.len());
        for item in added_tokens {
            let obj = item.as_object().expect("validated above");
            let id = parse_token_id(obj.get("id").expect("validated above"), "added_tokens")?;
            let content = obj
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| "tokenizer.json added_tokens entry missing content".to_owned())?;
            let special = obj.get("special").and_then(Value::as_bool).unwrap_or(false);
            let lstrip = obj.get("lstrip").and_then(Value::as_bool).unwrap_or(false);
            let rstrip = obj.get("rstrip").and_then(Value::as_bool).unwrap_or(false);

            let bytes = content.as_bytes();
            let offset = u32::try_from(arena.len())
                .map_err(|_| "tokenizer arena exceeds 4 GiB".to_owned())?;
            let len = u32::try_from(bytes.len())
                .map_err(|_| "added token byte length exceeds u32".to_owned())?;
            arena.extend_from_slice(bytes);

            let mut flags = TOKEN_FLAG_PRESENT | TOKEN_FLAG_ADDED;
            if special {
                flags |= TOKEN_FLAG_SPECIAL;
            }
            if lstrip || rstrip {
                flags |= TOKEN_FLAG_NEEDS_FALLBACK;
            }
            entries[id] = TokenEntry { offset, len, flags };
            let id_i32 =
                i32::try_from(id).map_err(|_| "added token id exceeds i32::MAX".to_owned())?;
            added_vocab.insert(content.to_owned(), id_i32);
        }

        let inkling2 = INKLING2_DETECT_TOKENS
            .iter()
            .all(|token| added_vocab.contains_key(*token));
        let tag_defs: &[(&str, &str)] = if inkling2 {
            &INKLING2_REPLY_TAGS
        } else {
            &QWEN_REPLY_TAGS
        };
        let mut reply_tags = Vec::with_capacity(tag_defs.len());
        for &(raw, marked) in tag_defs {
            if let Some(&id) = added_vocab.get(raw) {
                reply_tags.push((id, marked));
            }
        }

        Ok(Self {
            arena,
            entries,
            reply_tags,
            vocab_count: vocab.len(),
            added_count: added_tokens.len(),
            inkling2,
        })
    }

    fn reconcile_tokenizer_config(&mut self, cfg: &Value) -> Result<(), String> {
        let Some(decoder_map) = cfg.get("added_tokens_decoder").and_then(Value::as_object) else {
            return Ok(());
        };
        for (id_str, item) in decoder_map {
            let Ok(id) = id_str.parse::<usize>() else {
                continue;
            };
            let Some(obj) = item.as_object() else {
                continue;
            };
            let special = obj.get("special").and_then(Value::as_bool).unwrap_or(false);
            let lstrip = obj.get("lstrip").and_then(Value::as_bool).unwrap_or(false);
            let rstrip = obj.get("rstrip").and_then(Value::as_bool).unwrap_or(false);
            if id < self.entries.len() && self.entries[id].is_present() {
                if special {
                    self.entries[id].flags |= TOKEN_FLAG_SPECIAL;
                }
                if lstrip || rstrip {
                    self.entries[id].flags |= TOKEN_FLAG_NEEDS_FALLBACK;
                }
            }
        }
        Ok(())
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab_count
    }

    pub fn added_len(&self) -> usize {
        self.added_count
    }

    pub fn is_inkling2(&self) -> bool {
        self.inkling2
    }

    #[inline]
    fn entry_bytes(&self, entry: TokenEntry) -> &[u8] {
        let start = entry.offset as usize;
        let end = start + entry.len as usize;
        &self.arena[start..end]
    }

    #[inline]
    fn reply_tag_for(&self, id: i32) -> Option<&'static str> {
        self.reply_tags
            .iter()
            .find(|&&(tag_id, _)| tag_id == id)
            .map(|&(_, marked)| marked)
    }

    /// Attempts to decode `ids` in-process without reply-tag marking.
    /// Returns `None` if any token requires fallback to the Python helper
    /// (e.g. out-of-range id, `lstrip`/`rstrip` added token, or non-ByteLevel vocab entry).
    pub fn try_decode_ids(
        &self,
        ids: &[i32],
        skip_special_tokens: bool,
    ) -> Option<Result<String, TokenizerError>> {
        if ids.is_empty() {
            return Some(Ok(String::new()));
        }
        let mut raw = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if id < 0 {
                return Some(Err(TokenizerError::helper(
                    "tokenizer helper: ids must be a list of nonnegative integers",
                )));
            }
            let entry = *self.entries.get(id as usize)?;
            if !entry.is_present() || entry.needs_fallback() {
                return None;
            }
            if skip_special_tokens && entry.is_special() {
                continue;
            }
            raw.extend_from_slice(self.entry_bytes(entry));
        }
        Some(Ok(String::from_utf8_lossy(&raw).into_owned()))
    }

    /// Decodes `ids` in-process without reply-tag marking.
    pub fn decode_ids(
        &self,
        ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<String, TokenizerError> {
        self.try_decode_ids(ids, skip_special_tokens)
            .ok_or_else(|| {
                TokenizerError::helper(
                    "native detokenizer encountered an unknown or fallback-only token id",
                )
            })?
    }

    /// Attempts to decode `ids` in-process with exact `decode_marked` semantics
    /// matching `tools/tokenize_prompt.py`. Returns `None` if any token requires
    /// fallback to the Python helper.
    pub fn try_decode_marked(&self, ids: &[i32]) -> Option<Result<String, TokenizerError>> {
        if ids.is_empty() {
            return Some(Ok(String::new()));
        }
        // Validate every id upfront (and check whether fallback is required) so a negative
        // id always produces the helper error while an unknown/strip token cleanly delegates.
        let mut has_tag = false;
        for &id in ids {
            if id < 0 {
                return Some(Err(TokenizerError::helper(
                    "tokenizer helper: ids must be a list of nonnegative integers",
                )));
            }
            let entry = *self.entries.get(id as usize)?;
            if !entry.is_present() || entry.needs_fallback() {
                return None;
            }
            if !has_tag && self.reply_tag_for(id).is_some() {
                has_tag = true;
            }
        }

        let mut raw = Vec::with_capacity(ids.len().saturating_mul(4));
        if !has_tag {
            for &id in ids {
                let entry = self.entries[id as usize];
                if !entry.is_special() {
                    raw.extend_from_slice(self.entry_bytes(entry));
                }
            }
            let text = String::from_utf8_lossy(&raw);
            return Some(Ok(escape_marked_text(&text)));
        }

        let mut out = String::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            if let Some(marked_tag) = self.reply_tag_for(id) {
                if !raw.is_empty() {
                    let run_text = String::from_utf8_lossy(&raw);
                    push_escaped_marked_text(&mut out, &run_text);
                    raw.clear();
                }
                out.push_str(marked_tag);
            } else {
                let entry = self.entries[id as usize];
                if !entry.is_special() {
                    raw.extend_from_slice(self.entry_bytes(entry));
                }
            }
        }
        if !raw.is_empty() {
            let run_text = String::from_utf8_lossy(&raw);
            push_escaped_marked_text(&mut out, &run_text);
        }
        Some(Ok(out))
    }

    /// Decodes `ids` in-process with exact `decode_marked` semantics.
    pub fn decode_marked(&self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.try_decode_marked(ids).ok_or_else(|| {
            TokenizerError::helper(
                "native detokenizer encountered an unknown or fallback-only token id",
            )
        })?
    }

    /// Batch version of [`Self::decode_marked`], returning one independent result per row.
    pub fn decode_marked_batch(&self, rows: &[&[i32]]) -> Vec<DecodedRow> {
        rows.iter().map(|ids| self.decode_marked(ids)).collect()
    }
}

fn read_checkpoint_tokenizer(checkpoint_dir: &Path) -> Result<(Value, Option<Value>), String> {
    fn read_json(path: &Path) -> Result<Option<Value>, String> {
        match std::fs::File::open(path) {
            Ok(file) => serde_json::from_reader(BufReader::new(file))
                .map(Some)
                .map_err(|error| format!("could not parse {}: {error}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("could not open {}: {error}", path.display())),
        }
    }

    let tokenizer_path = checkpoint_dir.join("tokenizer.json");
    let root = read_json(&tokenizer_path)?.ok_or_else(|| {
        format!(
            "could not open {}: file not found",
            tokenizer_path.display()
        )
    })?;
    let config = read_json(&checkpoint_dir.join("tokenizer_config.json"))?;
    Ok((root, config))
}

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
// Qwen3.8 Flash Next checkpoint chat_template, including whitespace.
const QWEN_TEMPLATE_SHA256: [u8; 32] = [
    0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3, 0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
    0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a, 0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
];
const QWEN_REASONING_INSTRUCTIONS: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const QWEN_TEMPLATE_ATOMS: [&str; 4] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
const PIECE_CACHE_CAPACITY: usize = 65_536;
const MAX_CACHED_PIECE_BYTES: usize = 64;
const SHORT_PIECE_BYTES: usize = 16;

type PieceCache = HashMap<Box<[u8]>, Box<[i64]>>;
type MergeTable = HashMap<(u32, u32), (u32, u32)>;

#[derive(Debug)]
struct NativeByteLevelTokenizer {
    bytes: [u32; 128],
    merges: MergeTable,
    added: HashMap<String, i64>,
    special_ids: Vec<i64>,
    atoms: [i64; QWEN_TEMPLATE_ATOMS.len()],
}

impl NativeByteLevelTokenizer {
    fn from_checkpoint_values(
        checkpoint_dir: &Path,
        root: &Value,
        config: Option<&Value>,
    ) -> Result<Self, String> {
        let config = config.ok_or("tokenizer_config.json is required for native encoding")?;
        let verified =
            |template: &str| Sha256::digest(template.as_bytes()).as_slice() == QWEN_TEMPLATE_SHA256;
        if !config["chat_template"].as_str().is_some_and(verified) {
            return Err("unrecognized Qwen3.8 chat template".to_owned());
        }
        match std::fs::read_to_string(checkpoint_dir.join("chat_template.jinja")) {
            Ok(template) if verified(&template) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            _ => return Err("unrecognized chat_template.jinja override".to_owned()),
        }
        for name in [
            "chat_templates",
            "added_tokens.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
        ] {
            if checkpoint_dir
                .join(name)
                .try_exists()
                .map_err(|e| format!("{name}: {e}"))?
            {
                return Err(format!("unsupported tokenizer override {name}"));
            }
        }
        Self::from_values(root, config)
    }

    fn from_values(root: &Value, config: &Value) -> Result<Self, String> {
        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
        });
        let pre_tokenizer = json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated", "invert": false},
                byte_level,
            ]
        });
        if root["version"] != "1.0"
            || root["normalizer"] != json!({"type": "NFC"})
            || root["pre_tokenizer"] != pre_tokenizer
            || root["post_processor"] != byte_level
            || !root["padding"].is_null()
            || !root["truncation"].is_null()
        {
            return Err("unsupported Qwen3.8 ByteLevel tokenizer pipeline".to_owned());
        }
        let model = &root["model"];
        if model["type"] != "BPE"
            || !model["dropout"].is_null()
            || !model["unk_token"].is_null()
            || ["continuing_subword_prefix", "end_of_word_suffix"]
                .iter()
                .any(|key| !model[key].is_null() && model[key] != "")
            || ["fuse_unk", "byte_fallback", "ignore_merges"]
                .iter()
                .any(|key| !matches!(model[key], Value::Null | Value::Bool(false)))
        {
            return Err("unsupported tokenizer BPE settings".to_owned());
        }
        let vocab = model["vocab"].as_object().ok_or("missing model.vocab")?;
        let merge_rows = model["merges"].as_array().ok_or("missing model.merges")?;
        let mut vocab_ids = HashSet::with_capacity(vocab.len());
        for id in vocab.values() {
            if !vocab_ids.insert(parse_token_id(id, "model.vocab")?) {
                return Err("duplicate tokenizer vocabulary ID".to_owned());
            }
        }
        let id_for = |token: &str| {
            vocab
                .get(token)
                .ok_or_else(|| format!("BPE token {token:?} missing from vocabulary"))
                .and_then(|id| parse_token_id(id, "model.vocab"))
                .map(|id| id as u32)
        };
        let mut bytes = [0; 128];
        for (byte, id) in bytes.iter_mut().enumerate() {
            *id = id_for(gpt2_byte_to_char(byte as u8).encode_utf8(&mut [0; 4]))?;
        }

        let mut merges = HashMap::with_capacity(merge_rows.len());
        for (rank, row) in merge_rows.iter().enumerate() {
            let pair = if let Some(text) = row.as_str() {
                text.split_once(' ')
                    .filter(|(_, right)| !right.contains(' '))
            } else if let Some([left, right]) = row.as_array().map(Vec::as_slice) {
                left.as_str().zip(right.as_str())
            } else {
                None
            };
            let (left, right) = pair.ok_or("invalid tokenizer BPE merge")?;
            let merged_id = id_for(&format!("{left}{right}"))?;
            if merges
                .insert((id_for(left)?, id_for(right)?), (rank as u32, merged_id))
                .is_some()
            {
                return Err("duplicate tokenizer BPE merge pair".to_owned());
            }
        }

        let added_rows = root["added_tokens"]
            .as_array()
            .ok_or("missing added_tokens")?;
        let config_rows = config["added_tokens_decoder"]
            .as_object()
            .ok_or("missing tokenizer config added_tokens_decoder")?;
        if added_rows.len() != config_rows.len() {
            return Err("tokenizer config added tokens differ from tokenizer.json".to_owned());
        }
        let mut added = HashMap::with_capacity(added_rows.len());
        let mut special_ids = Vec::new();
        for (offset, row) in added_rows.iter().enumerate() {
            let token = row["content"]
                .as_str()
                .ok_or("missing added token content")?;
            let id = parse_token_id(&row["id"], "added_tokens")?;
            if !token
                .strip_prefix('<')
                .and_then(|t| t.strip_suffix('>'))
                .is_some_and(|inner| {
                    !inner.is_empty()
                        && inner
                            .bytes()
                            .all(|b| b.is_ascii_graphic() && b != b'<' && b != b'>')
                })
                || ["single_word", "lstrip", "rstrip", "normalized"]
                    .iter()
                    .any(|key| row[key] != false)
                || !row["special"].is_boolean()
                // Hugging Face assigns new added IDs in file order after the model vocab.
                || id != vocab.len() + offset
                || vocab.contains_key(token)
                || !vocab_ids.insert(id)
                || added.insert(token.to_owned(), id as i64).is_some()
            {
                return Err(format!("unsupported added token {token:?}"));
            }
            let mut definition = row.as_object().ok_or("invalid added token")?.clone();
            definition.remove("id");
            if config_rows.get(&id.to_string()) != Some(&Value::Object(definition)) {
                return Err(format!(
                    "tokenizer config differs for added token {token:?}"
                ));
            }
            if row["special"] == true {
                special_ids.push(id as i64);
            }
        }

        // Qwen2 can reconstruct the pipeline from tokenizer_config.json and
        // register more tokens. Accept only the verified config's options.
        let config_keys = [
            "tokenizer_class",
            "chat_template",
            "model_max_length",
            "added_tokens_decoder",
            "add_bos_token",
            "add_prefix_space",
            "split_special_tokens",
            "errors",
            "clean_up_tokenization_spaces",
            "pretokenize_regex",
            "bos_token",
            "eos_token",
            "pad_token",
            "unk_token",
            "additional_special_tokens",
            "extra_special_tokens",
        ];
        if !config
            .as_object()
            .is_some_and(|cfg| cfg.keys().all(|key| config_keys.contains(&key.as_str())))
            || config["tokenizer_class"] != "Qwen2Tokenizer"
            || config["pretokenize_regex"] != QWEN_SPLIT
            || config["errors"] != "replace"
            || [
                "add_bos_token",
                "add_prefix_space",
                "split_special_tokens",
                "clean_up_tokenization_spaces",
            ]
            .iter()
            .any(|key| config[key] != false)
        {
            return Err("unsupported Qwen3.8 tokenizer_config.json settings".to_owned());
        }
        let is_special = |value: &Value| {
            value
                .as_str()
                .and_then(|token| added.get(token))
                .is_some_and(|id| special_ids.contains(id))
        };
        if ["bos_token", "eos_token", "pad_token", "unk_token"]
            .iter()
            .any(|key| !config[key].is_null() && !is_special(&config[key]))
            || !config["additional_special_tokens"]
                .as_array()
                .is_some_and(|items| items.iter().all(is_special))
            || !config["extra_special_tokens"]
                .as_object()
                .is_some_and(|items| items.values().all(is_special))
        {
            return Err("unsupported Qwen3.8 special token registration".to_owned());
        }

        special_ids.sort_unstable();
        let [Some(start), Some(end), Some(think), Some(think_end)] =
            QWEN_TEMPLATE_ATOMS.map(|atom| added.get(atom).copied())
        else {
            return Err("missing Qwen3.8 chat template markers".to_owned());
        };
        if INKLING2_DETECT_TOKENS
            .iter()
            .all(|token| added.contains_key(*token))
        {
            return Err(
                "Inkling-2 markers are incompatible with native Qwen3.8 encoding".to_owned(),
            );
        }
        Ok(Self {
            bytes,
            merges,
            added,
            special_ids,
            atoms: [start, end, think, think_end],
        })
    }

    fn supports_text(&self, text: &str) -> bool {
        text.is_ascii()
            && !text.contains("|>")
            && !text.match_indices('<').any(|(at, _)| {
                let suffix = &text[at..];
                suffix.starts_with("<|")
                    || self.added.keys().any(|token| suffix.starts_with(token))
                    || QWEN_REPLY_TAGS
                        .iter()
                        .any(|(tag, _)| suffix.starts_with(tag))
            })
    }

    fn try_encode_raw(&self, text: &str, cache: &mut PieceCache) -> Option<Vec<i64>> {
        if !self.supports_text(text) {
            return None;
        }
        let mut ids = Vec::with_capacity(text.len() / 4);
        self.append_plain(&mut ids, text, cache);
        Some(ids)
    }

    fn try_encode_chat(
        &self,
        messages: &[Message],
        tools: &[Value],
        kwargs: Option<&Value>,
        cache: &mut PieceCache,
    ) -> Option<Vec<i64>> {
        let thinking = match kwargs {
            None | Some(Value::Null) => false,
            Some(Value::Object(map)) if map.is_empty() => false,
            Some(Value::Object(map)) if map.len() == 1 => map.get("enable_thinking")?.as_bool()?,
            _ => return None,
        };
        if !tools.is_empty() || !messages.iter().any(|message| message.role == "user") {
            return None;
        }
        let mut bytes = 0;
        for (index, message) in messages.iter().enumerate() {
            if !matches!(
                (index, message.role.as_str()),
                (0, "system") | (_, "user" | "assistant")
            ) || message.native_fallback
                || !message.extra.is_empty()
                || !self.supports_text(&message.content)
            {
                return None;
            }
            let text = trim_template_text(&message.content);
            // The helper's prompt guard switches to piecewise encoding on a
            // partial added token at a message edge. Let it handle those seams.
            if self.added.keys().any(|token| {
                (1..token.len())
                    .any(|i| text.starts_with(&token[i..]) || text.ends_with(&token[..i]))
            }) {
                return None;
            }
            bytes += text.len();
        }

        let [start, end, think, think_end] = self.atoms;
        let mut ids = Vec::with_capacity(bytes / 4 + messages.len() * 8 + 12);
        let system = messages.first().filter(|message| message.role == "system");
        let system_text = system.map_or("", |message| trim_template_text(&message.content));
        if thinking || !system_text.is_empty() {
            ids.push(start);
            let mut text = String::from("system\n");
            if thinking {
                text.push_str(QWEN_REASONING_INSTRUCTIONS);
                if !system_text.is_empty() {
                    text.push_str("\n\n");
                }
            }
            text.push_str(system_text);
            self.append_plain(&mut ids, &text, cache);
            ids.push(end);
            self.append_plain(&mut ids, "\n", cache);
        }
        for message in &messages[usize::from(system.is_some())..] {
            ids.push(start);
            let text = trim_template_text(&message.content);
            if message.role == "assistant" {
                self.append_plain(&mut ids, "assistant\n", cache);
                ids.push(think);
                self.append_plain(&mut ids, "\n\n", cache);
                ids.push(think_end);
                self.append_after_newlines(&mut ids, "\n\n", text, cache);
            } else {
                self.append_after_newlines(&mut ids, "user\n", text, cache);
            }
            ids.push(end);
            self.append_plain(&mut ids, "\n", cache);
        }
        ids.push(start);
        self.append_plain(&mut ids, "assistant\n", cache);
        ids.push(think);
        if thinking {
            self.append_plain(&mut ids, "\n", cache);
        } else {
            self.append_plain(&mut ids, "\n\n", cache);
            ids.push(think_end);
            self.append_plain(&mut ids, "\n\n", cache);
        }
        Some(ids)
    }

    fn append_after_newlines(
        &self,
        ids: &mut Vec<i64>,
        prefix: &str,
        text: &str,
        cache: &mut PieceCache,
    ) {
        // The template trims content. Its first byte therefore cannot
        // extend the preceding newline match or be prefixed by that LF.
        self.append_plain(ids, prefix, cache);
        self.append_plain(ids, text, cache);
    }

    fn append_plain(&self, ids: &mut Vec<i64>, text: &str, cache: &mut PieceCache) {
        let mut rest = text.as_bytes();
        while !rest.is_empty() {
            let end = qwen_ascii_piece_len(rest);
            let piece = &rest[..end];
            rest = &rest[end..];
            if let [byte] = piece {
                ids.push(i64::from(self.bytes[usize::from(*byte)]));
                continue;
            }
            if let Some(cached) = cache.get(piece) {
                ids.extend_from_slice(cached);
                continue;
            }
            let start = ids.len();
            if piece.len() <= SHORT_PIECE_BYTES {
                let mut symbols = [0; SHORT_PIECE_BYTES];
                for (&byte, id) in piece.iter().zip(symbols.iter_mut()) {
                    *id = self.bytes[usize::from(byte)];
                }
                let mut len = piece.len();
                while let Some((_, left, merged)) = symbols[..len]
                    .windows(2)
                    .enumerate()
                    .filter_map(|(left, pair)| {
                        let &(rank, merged) = self.merges.get(&(pair[0], pair[1]))?;
                        Some((rank, left, merged))
                    })
                    .min()
                {
                    symbols[left] = merged;
                    symbols.copy_within(left + 2..len, left + 1);
                    len -= 1;
                }
                ids.extend(symbols[..len].iter().map(|&id| i64::from(id)));
            } else {
                self.merge_long_piece(piece, ids);
            }
            if piece.len() <= MAX_CACHED_PIECE_BYTES {
                if cache.len() == PIECE_CACHE_CAPACITY {
                    cache.clear();
                }
                cache.insert(piece.into(), ids[start..].into());
            }
        }
    }

    fn merge_long_piece(&self, piece: &[u8], ids: &mut Vec<i64>) {
        struct Symbol {
            id: u32,
            prev: usize,
            next: usize,
        }
        let len = piece.len();
        // Keep original positions for leftmost tie-breaking. Stale heap
        // entries are discarded after either neighbor has been merged.
        let mut symbols: Vec<_> = piece
            .iter()
            .enumerate()
            .map(|(pos, &byte)| Symbol {
                id: self.bytes[usize::from(byte)],
                prev: pos.checked_sub(1).unwrap_or(len),
                next: pos + 1,
            })
            .collect();
        let mut heap = BinaryHeap::new();
        let queue = |heap: &mut BinaryHeap<_>, symbols: &[Symbol], left: usize| {
            if let Some(right) = symbols.get(symbols[left].next)
                && let Some(&(rank, merged)) = self.merges.get(&(symbols[left].id, right.id))
            {
                heap.push(Reverse((rank, left, merged)));
            }
        };
        for left in 0..len - 1 {
            queue(&mut heap, &symbols, left);
        }
        while let Some(Reverse((rank, left, merged))) = heap.pop() {
            let right = symbols[left].next;
            if right == len
                || self.merges.get(&(symbols[left].id, symbols[right].id)) != Some(&(rank, merged))
            {
                continue;
            }
            let next = symbols[right].next;
            symbols[right].next = len;
            symbols[left].id = merged;
            symbols[left].next = next;
            if next != len {
                symbols[next].prev = left;
            }
            let prev = symbols[left].prev;
            if prev != len {
                queue(&mut heap, &symbols, prev);
            }
            queue(&mut heap, &symbols, left);
        }
        let mut pos = 0;
        while pos != len {
            ids.push(i64::from(symbols[pos].id));
            pos = symbols[pos].next;
        }
    }
}

fn qwen_ascii_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

fn trim_template_text(text: &str) -> &str {
    // Python str.strip (Jinja's trim) also strips ASCII information separators.
    text.trim_matches(|ch: char| matches!(ch, ' ' | '\t'..='\r' | '\x1c'..='\x1f'))
}

fn qwen_ascii_piece_len(input: &[u8]) -> usize {
    let first = input[0];
    let linebreak = |b| matches!(b, b'\r' | b'\n');
    let punctuation = |b: u8| !qwen_ascii_space(b) && !b.is_ascii_alphanumeric();
    if first == b'\'' {
        match input.get(1).map(u8::to_ascii_lowercase) {
            Some(b's' | b't' | b'm' | b'd') => return 2,
            Some(b'r' | b'v') if input.get(2).is_some_and(|b| b.eq_ignore_ascii_case(&b'e')) => {
                return 3;
            }
            Some(b'l') if input.get(2).is_some_and(|b| b.eq_ignore_ascii_case(&b'l')) => return 3,
            _ => {}
        }
    }

    let prefix = usize::from(!first.is_ascii_alphanumeric() && !linebreak(first));
    let letters = input[prefix..]
        .iter()
        .take_while(|b| b.is_ascii_alphabetic())
        .count();
    if letters != 0 {
        return prefix + letters;
    }
    if first.is_ascii_digit() {
        return 1;
    }

    let prefix = usize::from(first == b' ');
    let punct = input[prefix..]
        .iter()
        .take_while(|&&b| punctuation(b))
        .count();
    if punct != 0 {
        let end = prefix + punct;
        return end + input[end..].iter().take_while(|&&b| linebreak(b)).count();
    }

    let mut end = 0;
    let mut last_linebreak = 0;
    while end < input.len() && qwen_ascii_space(input[end]) {
        end += 1;
        if linebreak(input[end - 1]) {
            last_linebreak = end;
        }
    }
    if last_linebreak != 0 {
        last_linebreak
    } else if end < input.len() && end > 1 {
        // Greedy \s+ backtracks by one to satisfy (?!\S).
        end - 1
    } else {
        end
    }
}

fn parse_token_id(value: &Value, context: &str) -> Result<usize, String> {
    let raw = value
        .as_i64()
        .ok_or_else(|| format!("tokenizer.json {context} id must be an integer"))?;
    if raw < 0 {
        return Err(format!("tokenizer.json {context} has negative id {raw}"));
    }
    let id = usize::try_from(raw).map_err(|_| format!("tokenizer.json {context} id overflow"))?;
    if id > MAX_NATIVE_VOCAB_ID {
        return Err(format!(
            "tokenizer.json {context} id {id} exceeds max supported vocab size {MAX_NATIVE_VOCAB_ID}"
        ));
    }
    Ok(id)
}

#[inline]
fn escape_marked_text(text: &str) -> String {
    if !text.contains([MARK, ESCAPE]) {
        return text.to_owned();
    }
    text.replace(ESCAPE, LITERAL_ESCAPE)
        .replace(MARK, LITERAL_MARK)
}

#[inline]
fn push_escaped_marked_text(out: &mut String, text: &str) {
    if !text.contains([MARK, ESCAPE]) {
        out.push_str(text);
    } else {
        out.push_str(
            &text
                .replace(ESCAPE, LITERAL_ESCAPE)
                .replace(MARK, LITERAL_MARK),
        );
    }
}

/// How to spawn the persistent helper: either an explicit command
/// (`--tokenizer-command`, e.g. tools/tokenize_image.sh) or
/// `python tools/tokenize_prompt.py` (`--python` / `--tokenizer-helper`).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug)]
pub struct TokenizerCommand {
    pub python: PathBuf,
    pub helper: PathBuf,
    pub command: Option<PathBuf>,
    pub checkpoint_dir: PathBuf,
    /// Per-call reply deadline; on expiry the helper is killed and
    /// respawned and the call fails (see `PersistentTokenizer`).
    pub read_timeout: Duration,
    /// Pass `SM80_TOKENIZER_PREFIX_CACHE=1` to the helper (`--fast-tokenizer-ipc`).
    pub prefix_cache: bool,
    /// Parse `<checkpoint_dir>/tokenizer.json` once at startup for in-process
    /// `ByteLevel` detokenization (`--fast-native-detokenizer`, default false).
    pub native_detokenizer: bool,
    /// Encode supported Qwen3.8 ASCII prompts in-process (default off).
    pub native_tokenizer: bool,
}

type LineResult = Result<String, String>;
type WriteResult = Result<(), String>;

/// Write side of the helper: a thread owns the blocking stdin pipe so a wedged helper (full
/// pipe buffer, never reading) cannot block the worker past the deadline.
struct Writer {
    lines: mpsc::Sender<String>,
    acks: mpsc::Receiver<WriteResult>,
}

static CONTAINER_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn spawn_writer(mut stdin: ChildStdin) -> Writer {
    let (line_tx, line_rx) = mpsc::channel::<String>();
    let (ack_tx, ack_rx) = mpsc::channel::<WriteResult>();
    std::thread::spawn(move || {
        for line in line_rx {
            let result = writeln!(stdin, "{line}")
                .and_then(|()| stdin.flush())
                .map_err(|e| format!("tokenizer write failed: {e}"));
            let failed = result.is_err();
            if ack_tx.send(result).is_err() || failed {
                break;
            }
        }
    });
    Writer {
        lines: line_tx,
        acks: ack_rx,
    }
}

impl TokenizerCommand {
    fn spawn(
        &self,
    ) -> Result<
        (
            Child,
            ChildStdin,
            mpsc::Receiver<LineResult>,
            Option<String>,
        ),
        String,
    > {
        // tools/tokenize_image.sh names its container from this variable so a timed-out
        // helper can be `docker kill`ed (SIGKILL to the wrapper would orphan sudo/docker).
        let mut container = None;
        let mut command = if let Some(path) = &self.command {
            let name = format!(
                "sm80-tok-{}-{}",
                std::process::id(),
                CONTAINER_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            );
            let mut command = Command::new(path);
            command.env("SM80_TOKENIZER_CONTAINER", &name);
            container = Some(name);
            command
        } else {
            let mut command = Command::new(&self.python);
            command.arg(&self.helper);
            command
        };
        if self.prefix_cache {
            command.env("SM80_TOKENIZER_PREFIX_CACHE", "2");
        }
        let mut child = command
            .arg("--checkpoint-dir")
            .arg(&self.checkpoint_dir)
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("could not spawn the tokenizer helper: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "tokenizer helper has no stdin".to_owned())?;
        let stdout: ChildStdout = child
            .stdout
            .take()
            .ok_or_else(|| "tokenizer helper has no stdout".to_owned())?;
        // A reader thread owns the blocking pipe so callers can bound
        // every reply with recv_timeout; it exits on EOF/kill.
        let (tx, rx) = mpsc::channel::<LineResult>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                let result = match reader.read_line(&mut line) {
                    Ok(0) => Err("tokenizer helper exited".to_owned()),
                    Ok(_) => Ok(line),
                    Err(error) => Err(format!("tokenizer read failed: {error}")),
                };
                let done = result.is_err();
                if tx.send(result).is_err() || done {
                    break;
                }
            }
        });
        Ok((child, stdin, rx, container))
    }
}

#[derive(Clone, Default)]
struct NativeTokenizerModels {
    encoder: Option<Arc<NativeByteLevelTokenizer>>,
    decoder: Option<Arc<NativeByteLevelDetokenizer>>,
}

impl NativeTokenizerModels {
    fn load(spec: &TokenizerCommand) -> Self {
        if !spec.native_tokenizer && !spec.native_detokenizer {
            return Self::default();
        }
        let files = read_checkpoint_tokenizer(&spec.checkpoint_dir);
        let encoder = spec
            .native_tokenizer
            .then(|| match &files {
                Ok((root, config)) => NativeByteLevelTokenizer::from_checkpoint_values(
                    &spec.checkpoint_dir,
                    root,
                    config.as_ref(),
                ),
                Err(reason) => Err(reason.clone()),
            })
            .and_then(|encoder| match encoder {
                Ok(encoder) => {
                    eprintln!("native byte-level tokenizer: on");
                    Some(Arc::new(encoder))
                }
                Err(reason) => {
                    eprintln!(
                        "native byte-level tokenizer: falling back to helper subprocess ({reason})"
                    );
                    None
                }
            });
        let decoder = spec.native_detokenizer.then(|| match &files {
            Ok((root, config)) => NativeByteLevelDetokenizer::from_checkpoint_values(root, config.as_ref()),
            Err(reason) => Err(reason.clone()),
        }).and_then(|decoder| match decoder {
            Ok(decoder) => {
                eprintln!(
                    "native byte-level detokenizer: on (vocab={}, added={}, inkling2={})",
                    decoder.vocab_len(),
                    decoder.added_len(),
                    decoder.is_inkling2()
                );
                Some(Arc::new(decoder))
            }
            Err(reason) => {
                eprintln!("native byte-level detokenizer: falling back to helper subprocess ({reason})");
                None
            }
        });
        Self { encoder, decoder }
    }

    fn is_complete(&self) -> bool {
        self.encoder.is_some() && self.decoder.is_some()
    }
}

/// One long-lived helper process; a transport-failed call is retried
/// once against a freshly spawned helper. A call that exceeds
/// `spec.read_timeout` is not retried (it would likely time out again):
/// the helper is killed and respawned so the next request starts clean,
/// and this call fails with [`TokenizerError::Timeout`].
pub struct PersistentTokenizer {
    scalar_decode_only: bool,
    spec: TokenizerCommand,
    native: NativeTokenizerModels,
    piece_cache: PieceCache,
    child: Option<Child>,
    writer: Option<Writer>,
    lines: Option<mpsc::Receiver<LineResult>>,
    container: Option<String>,
}

impl PersistentTokenizer {
    pub fn new(spec: TokenizerCommand) -> Result<Self, String> {
        let native = NativeTokenizerModels::load(&spec);
        Self::with_native(spec, native)
    }

    /// The two worker threads share one immutable model load. Each owns its
    /// cache and fallback subprocess, so a blocked fallback cannot lock the peer.
    pub fn worker_startup(
        spec: TokenizerCommand,
    ) -> (
        impl FnOnce() -> Result<Self, String> + Send,
        impl FnOnce() -> Result<Self, String> + Send,
    ) {
        let shared = Arc::new(OnceLock::<NativeTokenizerModels>::new());
        let prompt_shared = Arc::clone(&shared);
        let mut prompt = spec.clone();
        (
            move || {
                if prompt.native_tokenizer {
                    let native = prompt_shared
                        .get_or_init(|| NativeTokenizerModels::load(&prompt))
                        .clone();
                    Self::with_native(prompt, native)
                } else {
                    prompt.native_detokenizer = false;
                    Self::new(prompt)
                }
            },
            move || {
                if spec.native_tokenizer {
                    let native = shared
                        .get_or_init(|| NativeTokenizerModels::load(&spec))
                        .clone();
                    Self::with_native(spec, native)
                } else {
                    Self::new(spec)
                }
            },
        )
    }

    fn with_native(spec: TokenizerCommand, native: NativeTokenizerModels) -> Result<Self, String> {
        let mut tokenizer = Self {
            scalar_decode_only: false,
            spec,
            native,
            piece_cache: PieceCache::new(),
            child: None,
            writer: None,
            lines: None,
            container: None,
        };
        if !tokenizer.native.is_complete() {
            tokenizer.start_helper()?;
        }
        Ok(tokenizer)
    }

    fn start_helper(&mut self) -> Result<(), String> {
        self.respawn()?;
        // The reply splitters require marked tags, including after lazy startup.
        if let Err(error) =
            self.call_once(&json!({"op": "decode_marked", "ids": []}), parse_response)
        {
            self.kill();
            return Err(format!(
                "the tokenizer helper does not answer decode_marked ({error}); \
                 the server binary and tools/tokenize_prompt.py must come from the same tree"
            ));
        }
        Ok(())
    }

    /// Returns `true` when in-process native ByteLevel detokenization is active.
    pub fn has_native_detokenizer(&self) -> bool {
        self.native.decoder.is_some()
    }

    /// Encodes raw text without a chat template or wrapping special tokens.
    pub fn encode_raw(&mut self, text: &str) -> Result<Vec<i64>, TokenizerError> {
        if let Some(native) = &self.native.encoder
            && let Some(ids) = native.try_encode_raw(text, &mut self.piece_cache)
        {
            return Ok(ids);
        }
        self.call(
            &json!({"op": "encode_raw", "text": text}),
            parse_prompt_response,
        )?
        .into_ids(true)
    }

    fn decode_via_helper(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let response = self.call(&json!({"op": "decode_marked", "ids": ids}), parse_response)?;
        response["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper returned no text"))
    }

    fn respawn(&mut self) -> Result<(), String> {
        self.kill();
        let (child, stdin, lines, container) = self.spec.spawn()?;
        self.child = Some(child);
        self.writer = Some(spawn_writer(stdin));
        self.lines = Some(lines);
        self.container = container;
        Ok(())
    }

    fn kill(&mut self) {
        self.writer = None;
        self.lines = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let (Some(name), Some(path)) = (self.container.take(), &self.spec.command) {
            let _ = Command::new(path)
                .arg("--kill-container")
                .arg(&name)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    fn call_once<T>(
        &mut self,
        request: &Value,
        parse: fn(&str) -> Result<T, TokenizerError>,
    ) -> Result<T, TokenizerError> {
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper is not running"))?;
        writer
            .lines
            .send(request.to_string())
            .map_err(|_| TokenizerError::unavailable("tokenizer helper is not running"))?;
        match writer.acks.recv_timeout(self.spec.read_timeout) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(TokenizerError::unavailable(error)),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(TokenizerError::unavailable("tokenizer helper exited"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let timeout = self.spec.read_timeout;
                return Err(match self.respawn() {
                    Ok(()) => TokenizerError::Timeout(format!(
                        "tokenizer helper did not accept the request within {timeout:?}; killed and respawned"
                    )),
                    Err(error) => TokenizerError::unavailable(format!(
                        "tokenizer helper write timed out after {timeout:?}; respawn failed: {error}"
                    )),
                });
            }
        }
        let lines = self
            .lines
            .as_ref()
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper is not running"))?;
        let line = match lines.recv_timeout(self.spec.read_timeout) {
            Ok(Ok(line)) => line,
            Ok(Err(error)) => return Err(TokenizerError::unavailable(error)),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(TokenizerError::unavailable("tokenizer helper exited"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let timeout = self.spec.read_timeout;
                // Kill + respawn for the next request; this one fails.
                match self.respawn() {
                    Ok(()) => {
                        return Err(TokenizerError::Timeout(format!(
                            "tokenizer helper did not reply within {timeout:?}; killed and respawned"
                        )));
                    }
                    Err(error) => {
                        return Err(TokenizerError::unavailable(format!(
                            "tokenizer helper timed out after {timeout:?}; respawn failed: {error}"
                        )));
                    }
                }
            }
        };
        parse(line.trim())
    }

    fn call<T>(
        &mut self,
        request: &Value,
        parse: fn(&str) -> Result<T, TokenizerError>,
    ) -> Result<T, TokenizerError> {
        if self.child.is_none() && self.native.is_complete() {
            self.start_helper().map_err(TokenizerError::unavailable)?;
        }
        match self.call_once(request, parse) {
            Ok(response) => Ok(response),
            // Helper-level errors are input problems on a live process;
            // timeouts already respawned inside call_once. Neither retries.
            Err(error @ (TokenizerError::Helper(_) | TokenizerError::Timeout(_))) => Err(error),
            Err(first) => {
                self.respawn().map_err(|e| {
                    TokenizerError::unavailable(format!("{first}; respawn failed: {e}"))
                })?;
                self.call_once(request, parse)
            }
        }
    }
}

impl Drop for PersistentTokenizer {
    fn drop(&mut self) {
        self.kill();
    }
}

fn parse_response(line: &str) -> Result<Value, TokenizerError> {
    let response: Value = serde_json::from_str(line).map_err(|e| {
        TokenizerError::unavailable(format!("tokenizer returned invalid JSON: {e}"))
    })?;
    if let Some(error) = response.get("error").and_then(Value::as_str) {
        return Err(TokenizerError::helper(format!("tokenizer helper: {error}")));
    }
    Ok(response)
}

enum PromptResponse {
    Ids(Vec<i64>),
    Other(Value),
}

fn parse_prompt_response(line: &str) -> Result<PromptResponse, TokenizerError> {
    if let Some(ids) = parse_python_prompt_ids(line) {
        return Ok(PromptResponse::Ids(ids));
    }
    parse_response(line).map(PromptResponse::Other)
}

fn parse_python_prompt_ids(line: &str) -> Option<Vec<i64>> {
    // Python emits this wrapper and comma-space separators. Limit the
    // accumulator to nine digits. Other replies go through the JSON parser.
    let mut input = line
        .strip_prefix(r#"{"prompt_ids": ["#)?
        .strip_suffix("]}")?
        .as_bytes();
    let mut ids = Vec::new();
    if input.is_empty() {
        return Some(ids);
    }
    loop {
        let [first @ b'0'..=b'9', rest @ ..] = input else {
            return None;
        };
        let mut id = i64::from(first - b'0');
        input = rest;
        if id != 0 {
            for _ in 0..8 {
                let [digit @ b'0'..=b'9', rest @ ..] = input else {
                    break;
                };
                id = 10 * id + i64::from(digit - b'0');
                input = rest;
            }
        }
        ids.push(id);
        if input.is_empty() {
            return Some(ids);
        }
        input = input.strip_prefix(b", ")?;
    }
}

impl PromptResponse {
    fn into_ids(self, allow_empty: bool) -> Result<Vec<i64>, TokenizerError> {
        let ids = match self {
            Self::Ids(ids) => ids,
            Self::Other(response) => response["prompt_ids"]
                .as_array()
                .ok_or_else(|| {
                    TokenizerError::unavailable("tokenizer helper returned no prompt_ids")
                })?
                .iter()
                .map(|id| {
                    id.as_i64().ok_or_else(|| {
                        TokenizerError::unavailable("tokenizer returned a non-integer id")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if !allow_empty && ids.is_empty() {
            return Err(TokenizerError::helper("the templated prompt is empty"));
        }
        Ok(ids)
    }
}

impl Tokenizer for PersistentTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        if let Some(native) = &self.native.encoder
            && let Some(ids) =
                native.try_encode_chat(messages, tools, chat_template_kwargs, &mut self.piece_cache)
        {
            return Ok(ids);
        }
        let messages: Vec<Value> = messages.iter().map(Message::to_json).collect();
        self.call(
            &json!({
                "op": "encode_chat",
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": chat_template_kwargs,
            }),
            parse_prompt_response,
        )?
        .into_ids(false)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        if let Some(native) = &self.native.decoder
            && let Some(result) = native.try_decode_marked(ids)
        {
            return result;
        }
        self.decode_via_helper(ids)
    }

    fn decode_marked_batch(&mut self, rows: &[&[i32]]) -> Vec<DecodedRow> {
        if let Some(native) = self.native.decoder.clone() {
            return rows
                .iter()
                .map(|ids| {
                    if let Some(result) = native.try_decode_marked(ids) {
                        result
                    } else {
                        self.decode_via_helper(ids)
                    }
                })
                .collect();
        }
        if self.scalar_decode_only
            || rows.len() < 2
            || rows.len() > MAX_DECODE_ROWS
            || rows.iter().map(|row| row.len()).sum::<usize>() > MAX_BATCH_IDS
        {
            return rows.iter().map(|ids| self.decode(ids)).collect();
        }
        let response = match self.call(
            &json!({"op": "decode_marked_batch", "rows": rows}),
            parse_response,
        ) {
            Ok(value) if value.get("rows").is_some() => value,
            // Legacy helpers either reject the operation or return their scalar response.
            Err(TokenizerError::Helper(_)) | Ok(_) => {
                self.scalar_decode_only = true;
                return rows.iter().map(|ids| self.decode(ids)).collect();
            }
            Err(error) => return vec![Err(error); rows.len()],
        };
        let Some(results) = response["rows"]
            .as_array()
            .filter(|r| r.len() == rows.len())
        else {
            return vec![
                Err(TokenizerError::unavailable(
                    "wrong batch decode response shape"
                ));
                rows.len()
            ];
        };
        results
            .iter()
            .map(|row| {
                if let Some(error) = row["error"].as_str() {
                    Err(TokenizerError::helper(format!("tokenizer helper: {error}")))
                } else {
                    row["text"]
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| TokenizerError::unavailable("invalid batch decode row"))
                }
            })
            .collect()
    }

    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        if let Some(native) = &self.native.encoder
            && plain.iter().all(|text| text.is_ascii())
        {
            let ids = plain
                .iter()
                .map(|text| {
                    let mut ids = Vec::new();
                    native.append_plain(&mut ids, text, &mut self.piece_cache);
                    ids
                })
                .collect();
            return Ok((native.added.get(added).copied(), ids));
        }
        let response = self.call(
            &json!({"op": "token_ids", "added": added, "plain": plain}),
            parse_response,
        )?;
        let malformed = || TokenizerError::unavailable("tokenizer helper returned no token ids");
        let ids = response["plain"]
            .as_array()
            .filter(|lists| lists.len() == plain.len())
            .ok_or_else(malformed)?
            .iter()
            .map(|list| {
                list.as_array()?
                    .iter()
                    .map(Value::as_i64)
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(malformed)?;
        Ok((response["added"].as_i64(), ids))
    }

    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        if let Some(native) = &self.native.encoder {
            return Ok(native.special_ids.clone());
        }
        let response = self.call(&json!({"op": "special_token_ids"}), parse_response)?;
        response["ids"]
            .as_array()
            .and_then(|ids| ids.iter().map(Value::as_i64).collect())
            .ok_or_else(|| {
                TokenizerError::unavailable("tokenizer helper returned invalid special token IDs")
            })
    }
}

/// Byte-level mock: token ids 0..=255 are raw bytes, `SPECIAL_BASE + n`
/// are special tokens that decode to nothing. `encode_chat` concatenates
/// message contents as bytes, so prompt lengths are exact and UTF-8
/// splits across generated tokens behave like a real byte BPE. A
/// message's extra fields and each declared tool follow as their JSON
/// bytes, and `MOCK_THINKING` ends a prompt rendered with
/// `enable_thinking` true, after the bytes of any `reasoning_effort`,
/// so a test can read back what reached the tokenizer.
pub struct MockTokenizer {
    pub specials: HashMap<i32, String>,
    /// Pre-programmed encode result; overrides the byte encoding.
    pub encoded: Option<Vec<i64>>,
    pub fail_encode: bool,
    /// When true, acts as an Inkling-2 tokenizer (exposes Inkling-2 added
    /// tokens in `token_ids` and marks Inkling-2 structural tags in `decode`).
    pub inkling2: bool,
    /// Total ids passed to `decode` across calls (bounded-window checks).
    pub decoded_ids: usize,
    pub decode_calls: usize,
}

pub const MOCK_EOS: i32 = 256;
pub const MOCK_THINKING: i64 = 259;
/// The word `function` as one token, as the checkpoint's vocabulary has
/// it (the tool-call header rule needs it to be one). Only a reply that
/// holds this id uses it: text is still spelled in bytes.
pub const MOCK_FUNCTION: i32 = 264;
/// The Qwen tag tokens, by the marked text they decode to.
const MOCK_TAGS: [(i32, &str); 4] = [
    (260, "\u{fdd1}think>"),
    (261, "\u{fdd1}/think>"),
    (262, "\u{fdd1}tool_call>"),
    (263, "\u{fdd1}/tool_call>"),
];

/// Mock Inkling-2 structural token ids (matching `inkling2.rs` markers).
pub const MOCK_INKLING2_MESSAGE_MODEL: i32 = 270;
pub const MOCK_INKLING2_CONTENT_THINKING: i32 = 271;
pub const MOCK_INKLING2_CONTENT_TEXT: i32 = 272;
pub const MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON: i32 = 273;
pub const MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT: i32 = 274;
pub const MOCK_INKLING2_CONTENT_TOOL_ERROR: i32 = 275;
pub const MOCK_INKLING2_END_MESSAGE: i32 = 276;
pub const MOCK_INKLING2_END_SAMPLING: i32 = 277;
pub const MOCK_INKLING2_EOT: i32 = 278;
pub const MOCK_INKLING2_MESSAGE_USER: i32 = 279;
pub const MOCK_INKLING2_MESSAGE_SYSTEM: i32 = 280;
pub const MOCK_INKLING2_MESSAGE_TOOL: i32 = 281;
pub const MOCK_INKLING2_CONTENT_IMAGE: i32 = 282;
pub const MOCK_INKLING2_CONTENT_XML: i32 = 283;
pub const MOCK_INKLING2_BEGIN_OF_TEXT: i32 = 284;

const MOCK_INKLING2_TAGS: [(i32, &str); 8] = [
    (MOCK_INKLING2_MESSAGE_MODEL, super::inkling2::MESSAGE_MODEL),
    (
        MOCK_INKLING2_CONTENT_THINKING,
        super::inkling2::CONTENT_THINKING,
    ),
    (MOCK_INKLING2_CONTENT_TEXT, super::inkling2::CONTENT_TEXT),
    (
        MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON,
        super::inkling2::CONTENT_INVOKE_TOOL_JSON,
    ),
    (
        MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT,
        super::inkling2::CONTENT_INVOKE_TOOL_TEXT,
    ),
    (
        MOCK_INKLING2_CONTENT_TOOL_ERROR,
        super::inkling2::CONTENT_TOOL_ERROR,
    ),
    (MOCK_INKLING2_END_MESSAGE, super::inkling2::END_MESSAGE),
    (
        MOCK_INKLING2_END_SAMPLING,
        super::inkling2::CONTENT_MODEL_END_SAMPLING,
    ),
];

impl MockTokenizer {
    pub fn inkling2() -> Self {
        use super::inkling2;

        let specials = MOCK_INKLING2_TAGS
            .into_iter()
            .map(|(id, marked)| (id, marked.replace(MARK, "<")))
            .chain(
                [
                    (MOCK_INKLING2_EOT, inkling2::RAW_END_OF_TEXT),
                    (MOCK_INKLING2_MESSAGE_USER, inkling2::RAW_MESSAGE_USER),
                    (MOCK_INKLING2_MESSAGE_SYSTEM, inkling2::RAW_MESSAGE_SYSTEM),
                    (MOCK_INKLING2_MESSAGE_TOOL, inkling2::RAW_MESSAGE_TOOL),
                    (MOCK_INKLING2_CONTENT_IMAGE, inkling2::RAW_CONTENT_IMAGE),
                    (MOCK_INKLING2_CONTENT_XML, inkling2::RAW_CONTENT_XML),
                    (MOCK_INKLING2_BEGIN_OF_TEXT, inkling2::RAW_BEGIN_OF_TEXT),
                ]
                .map(|(id, raw)| (id, raw.to_owned())),
            )
            .collect();
        Self {
            specials,
            inkling2: true,
            ..Self::default()
        }
    }
}

impl Default for MockTokenizer {
    fn default() -> Self {
        Self {
            specials: HashMap::from([(MOCK_EOS, "<|im_end|>".to_owned())]),
            encoded: None,
            fail_encode: false,
            inkling2: false,
            decoded_ids: 0,
            decode_calls: 0,
        }
    }
}

impl Tokenizer for MockTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        if self.fail_encode {
            return Err(TokenizerError::helper("mock tokenizer encode failure"));
        }
        if let Some(ids) = &self.encoded {
            return Ok(ids.clone());
        }
        // One marker token per message plus the content bytes, so prompt
        // token counts in tests are obvious: sum(1 + len(content bytes)).
        let mut ids = Vec::new();
        for message in messages {
            ids.push(257);
            ids.extend(message.content.bytes().map(i64::from));
            if !message.extra.is_empty() {
                let extra = Value::Object(message.extra.clone()).to_string();
                ids.extend(extra.bytes().map(i64::from));
            }
        }
        for tool in tools {
            ids.push(258);
            ids.extend(tool.to_string().bytes().map(i64::from));
        }
        if let Some(kwargs) = chat_template_kwargs {
            if let Some(level) = kwargs["reasoning_effort"].as_str() {
                ids.extend(level.bytes().map(i64::from));
            } else if let Some(level) = kwargs["reasoning_effort"].as_f64() {
                ids.extend(level.to_string().bytes().map(i64::from));
            }
            if kwargs["enable_thinking"] == true {
                ids.push(MOCK_THINKING);
            }
        }
        if ids.is_empty() {
            return Err(TokenizerError::helper("the templated prompt is empty"));
        }
        Ok(ids)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.decode_calls += 1;
        self.decoded_ids += ids.len();
        let active_tags: &[(i32, &str)] = if self.inkling2 {
            &MOCK_INKLING2_TAGS
        } else {
            &MOCK_TAGS
        };
        let tag = |id: &i32| active_tags.iter().find(|(tag, _)| tag == id);
        let mut text = String::new();
        // Runs of byte ids around the tag tokens, as the helper decodes.
        for run in ids.split_inclusive(|id| tag(id).is_some()) {
            let bytes: Vec<u8> = run
                .iter()
                .flat_map(|id| match *id {
                    0..=255 => vec![*id as u8],
                    MOCK_FUNCTION => b"function".to_vec(),
                    _ => Vec::new(),
                })
                .collect();
            // Lossy on purpose: an incomplete trailing sequence becomes
            // U+FFFD, exactly the signal PrefixDetokenizer holds back.
            text.push_str(
                &String::from_utf8_lossy(&bytes)
                    .replace(ESCAPE, LITERAL_ESCAPE)
                    .replace(MARK, LITERAL_MARK),
            );
            if let Some((_, marked)) = run.last().and_then(tag) {
                text.push_str(marked);
            }
        }
        Ok(text)
    }

    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let tag = if self.inkling2 {
            self.specials
                .iter()
                .find(|(_, raw)| raw.as_str() == added)
                .map(|(id, _)| i64::from(*id))
        } else {
            MOCK_TAGS
                .iter()
                .find(|(_, marked)| marked.replace(MARK, "<") == added)
                .map(|(id, _)| i64::from(*id))
        };
        let ids = plain
            .iter()
            .map(|text| match *text {
                "function" => vec![i64::from(MOCK_FUNCTION)],
                text => text.bytes().map(i64::from).collect(),
            })
            .collect();
        Ok((tag, ids))
    }

    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        let mut ids: Vec<_> = self.specials.keys().copied().map(i64::from).collect();
        ids.sort_unstable();
        Ok(ids)
    }
}

/// Shared control for [`ControlledMockTokenizer`]: tests hold an `Arc`
/// to gate, delay, or fail `decode` calls while the tokenizer itself is
/// owned by the (possibly separate) detokenization thread. Encoding is
/// never gated, so admission stays fast while detokenization lags.
pub struct DetokControl {
    gate_open: std::sync::Mutex<bool>,
    gate_cvar: std::sync::Condvar,
    fail_token: std::sync::Mutex<Option<i32>>,
    delay: std::sync::Mutex<Duration>,
    pub decode_started: AtomicU64,
}

impl DetokControl {
    pub fn new(gate_open: bool) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            gate_open: std::sync::Mutex::new(gate_open),
            gate_cvar: std::sync::Condvar::new(),
            fail_token: std::sync::Mutex::new(None),
            delay: std::sync::Mutex::new(Duration::ZERO),
            decode_started: AtomicU64::new(0),
        })
    }

    pub fn release_gate(&self) {
        *self.gate_open.lock().unwrap() = true;
        self.gate_cvar.notify_all();
    }

    pub fn set_fail_token(&self, token: Option<i32>) {
        *self.fail_token.lock().unwrap() = token;
    }

    pub fn set_delay(&self, delay: Duration) {
        *self.delay.lock().unwrap() = delay;
    }

    fn wait_gate(&self) {
        let mut open = self.gate_open.lock().unwrap();
        while !*open {
            open = self.gate_cvar.wait(open).unwrap();
        }
    }
}

/// A [`MockTokenizer`] whose `decode` can block, sleep, or fail on a
/// chosen token id, driven through a shared [`DetokControl`]. Failing on
/// a token fails only requests whose decode window contains it, which
/// lets HTTP tests fail exactly one concurrent request. Every `decode`
/// increments `control.decode_started` *before* waiting on the gate, so
/// a test can prove detokenization is blocked while other work proceeds.
pub struct ControlledMockTokenizer {
    pub inner: MockTokenizer,
    pub control: std::sync::Arc<DetokControl>,
}

impl Tokenizer for ControlledMockTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        self.inner
            .encode_chat(messages, tools, chat_template_kwargs)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.control.decode_started.fetch_add(1, Ordering::Relaxed);
        self.control.wait_gate();
        let delay = *self.control.delay.lock().unwrap();
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        if let Some(token) = *self.control.fail_token.lock().unwrap()
            && ids.contains(&token)
        {
            return Err(TokenizerError::helper(
                "controlled mock decode failure".to_owned(),
            ));
        }
        self.inner.decode(ids)
    }
}

/// Token ids for a mock reply string plus a trailing mock EOS. A tag
/// written marked (`"\u{fdd1}/think>"`) is its token; anything else,
/// the same tag as plain text included, is spelled out in byte ids. So
/// a reply without a lone `MARK` or `ESCAPE` decodes to `text`.
pub fn mock_reply_ids(text: &str) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let len = match MOCK_TAGS.iter().find(|(_, tag)| rest.starts_with(tag)) {
            Some((id, tag)) => {
                ids.push(*id);
                tag.len()
            }
            None => {
                ids.extend(rest[..first.len_utf8()].bytes().map(i32::from));
                first.len_utf8()
            }
        };
        rest = &rest[len..];
    }
    ids.push(MOCK_EOS);
    ids
}

/// Token ids for a mock Inkling-2 reply string plus a trailing
/// `<|content_model_end_sampling|>` EOS if not already present. Marked tags
/// (`"\u{fdd1}|content_thinking|>"`, etc.) become their mock special token
/// ids; anything else (including plain-text `"<|content_thinking|>"`) is
/// spelled out in byte ids.
pub fn mock_inkling2_reply_ids(text: &str) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let len = match MOCK_INKLING2_TAGS
            .iter()
            .find(|(_, tag)| rest.starts_with(tag))
        {
            Some((id, tag)) => {
                ids.push(*id);
                tag.len()
            }
            None => {
                ids.extend(rest[..first.len_utf8()].bytes().map(i32::from));
                first.len_utf8()
            }
        };
        rest = &rest[len..];
    }
    if ids.last() != Some(&MOCK_INKLING2_END_SAMPLING) {
        ids.push(MOCK_INKLING2_END_SAMPLING);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_replies_preserve_helper_error_and_id_validation() {
        let ids = |line: &str| parse_prompt_response(line)?.into_ids(false);
        assert_eq!(
            ids(r#"{"prompt_ids": [0, 9, 999999999]}"#).unwrap(),
            [0, 9, 999999999]
        );
        assert_eq!(
            ids(r#"{"prompt_ids": [1000000000, -9223372036854775808, 9223372036854775807]}"#)
                .unwrap(),
            [1_000_000_000, i64::MIN, i64::MAX]
        );
        assert_eq!(
            ids(r#"{"error": null, "prompt_ids": [false], "prompt\u005fids": [7], "extra": {}}"#)
                .unwrap(),
            [7]
        );
        assert_eq!(
            ids(r#"{"prompt_ids": [false], "error": "template blew up"}"#),
            Err(TokenizerError::helper("tokenizer helper: template blew up"))
        );
        assert_eq!(
            ids(r#"{"prompt_ids": []}"#),
            Err(TokenizerError::helper("the templated prompt is empty"))
        );
        for line in [
            r#"{"prompt_ids": [-0]}"#,
            r#"{"prompt_ids": [1e0]}"#,
            r#"{"prompt_ids": [9223372036854775808]}"#,
            r#"{"prompt_ids": [false]}"#,
        ] {
            assert_eq!(
                ids(line),
                Err(TokenizerError::unavailable(
                    "tokenizer returned a non-integer id"
                ))
            );
        }
        for line in [r#"{"prompt_ids": null}"#, "[[1]]"] {
            assert_eq!(
                ids(line),
                Err(TokenizerError::unavailable(
                    "tokenizer helper returned no prompt_ids"
                ))
            );
        }
        for invalid in [
            r#"{"prompt_ids": [1, ]}"#,
            r#"{"prompt_ids": [01]}"#,
            r#"{"prompt_ids": [1, 2]} trailing]}"#,
        ] {
            assert_eq!(
                ids(invalid).unwrap_err(),
                parse_response(invalid).unwrap_err()
            );
        }
    }

    #[test]
    fn mock_tokenizer_round_trips_and_splits_utf8() {
        let mut tokenizer = MockTokenizer::default();
        let ids = tokenizer
            .encode_chat(
                &[Message {
                    role: "user".into(),
                    content: "hé".into(),
                    native_fallback: false,
                    extra: serde_json::Map::new(),
                }],
                &[],
                None,
            )
            .unwrap();
        assert_eq!(ids, [257, b'h' as i64, 0xC3, 0xA9]);
        // Half of 'é' decodes lossy; the full pair is exact; EOS is silent.
        assert_eq!(tokenizer.decode(&[0xC3]).unwrap(), "\u{fffd}");
        assert_eq!(tokenizer.decode(&[0xC3, 0xA9, MOCK_EOS]).unwrap(), "é");
        // The one word token, and the ids the header rule asks for.
        assert_eq!(
            tokenizer.decode(&[60, MOCK_FUNCTION, 61]).unwrap(),
            "<function="
        );
        assert_eq!(
            tokenizer
                .token_ids("</think>", &["function", "ab"])
                .unwrap(),
            (Some(261), vec![vec![264], vec![97, 98]])
        );
        assert_eq!(tokenizer.token_ids("function", &[]).unwrap().0, None);
    }

    #[test]
    fn mock_tokenizer_marks_tag_tokens_only() {
        let mut tokenizer = MockTokenizer::default();
        for (id, marked) in MOCK_TAGS {
            let plain = marked.replace(MARK, "<");
            let reply = format!("quoted {plain} then {marked}é");
            let ids = mock_reply_ids(&reply);
            assert_eq!(ids.iter().filter(|other| **other > 255).count(), 2);
            assert!(ids.contains(&id));
            assert_eq!(tokenizer.decode(&ids).unwrap(), reply);
            assert_eq!(unmark(reply), format!("quoted {plain} then {plain}é"));
        }
        // A mark or an escape the model wrote, spelled in byte ids, is
        // neither, and comes back.
        let literal = "a\u{fdd1}/think>\u{fdd2}1\u{fdd2}\u{fdd2}2\u{fdd1}";
        let bytes: Vec<i32> = literal.bytes().map(i32::from).collect();
        let decoded = tokenizer.decode(&bytes).unwrap();
        assert_eq!(
            decoded,
            "a\u{fdd2}1/think>\u{fdd2}21\u{fdd2}2\u{fdd2}22\u{fdd2}1"
        );
        assert_eq!(unmark(decoded), literal);
        // A character split by a tag token stays split, as in the
        // helper: the tag is ASCII and ends the byte run.
        assert_eq!(
            tokenizer.decode(&[0xC3, 261, 0xA9]).unwrap(),
            "\u{fffd}\u{fdd1}/think>\u{fffd}"
        );
    }

    #[test]
    fn persistent_tokenizer_speaks_the_line_protocol() {
        // A tiny shell stand-in for tools/tokenize_prompt.py --serve, so
        // the spawn/line/error/respawn paths run without a checkpoint.
        let dir = std::env::temp_dir().join(format!("sm80-serve-tok-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake_tokenizer.py");
        std::fs::write(
            &script,
            "import json,sys\n\
             for line in sys.stdin:\n\
             \x20   r=json.loads(line)\n\
             \x20   if r.get('explode'): sys.exit(3)\n\
             \x20   op=r['op']\n\
             \x20   out={'prompt_ids':[4,5]} if op=='encode_chat' else {'text':'ok'}\n\
             \x20   if op=='decode_marked_batch' and r['rows'][0]==[3]: out={'rows':[{'text':'batch row'}, {'error':'bad row'}]}\n\
             \x20   if op=='decode': out={'error':'this server must ask for decode_marked'}\n\
             \x20   if op=='token_ids': out={'added':7 if r['added']=='<tool_call>' else None,'plain':[[1],[2,3]]}\n\
             \x20   if op=='special_token_ids': out={'ids':[7,199998]}\n\
             \x20   if r.get('ids')==[2]: out={'text':'a\\ufdd1/think>\\ufdd21\\ufdd22'}\n\
             \x20   if r.get('tools'): out={'prompt_ids':list(json.dumps([r['messages'],r['tools']]).encode())}\n\
             \x20   if r.get('bad'): out={'error':'template blew up'}\n\
             \x20   print(json.dumps(out,ensure_ascii=False),flush=True)\n",
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script.clone(),
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
            native_tokenizer: false,
            native_detokenizer: false,
        };
        let mut tokenizer = PersistentTokenizer::new(spec).unwrap();
        let mut messages = vec![Message {
            role: "user".into(),
            content: "hi".into(),
            native_fallback: false,
            extra: serde_json::Map::new(),
        }];
        assert_eq!(tokenizer.encode_chat(&messages, &[], None).unwrap(), [4, 5]);
        // Tools and a message's extra fields reach the helper as sent:
        // this stand-in answers a tools request with the bytes it got.
        let tools = [json!({"type": "function", "function": {"name": "get_weather"}})];
        let call = json!({"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": {"city": "Paris"}}});
        messages.push(Message {
            role: "assistant".into(),
            content: String::new(),
            native_fallback: false,
            extra: serde_json::Map::from_iter([("tool_calls".to_owned(), json!([call]))]),
        });
        let echoed = tokenizer.encode_chat(&messages, &tools, None).unwrap();
        let echoed: Vec<u8> = echoed.iter().map(|id| *id as u8).collect();
        assert_eq!(
            serde_json::from_slice::<Value>(&echoed).unwrap(),
            json!([
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                ],
                tools,
            ])
        );
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        // Marks and escapes cross the line protocol as the helper
        // prints them, raw UTF-8.
        let marked = tokenizer.decode(&[2]).unwrap();
        assert_eq!(marked, "a\u{fdd1}/think>\u{fdd2}1\u{fdd2}2");
        assert_eq!(unmark(marked), "a</think>\u{fdd1}\u{fdd2}");
        assert_eq!(
            tokenizer.decode_marked_batch(&[&[3], &[2]]),
            [
                Ok("batch row".into()),
                Err(TokenizerError::helper("tokenizer helper: bad row"))
            ]
        );
        assert!(!tokenizer.scalar_decode_only);
        assert_eq!(
            tokenizer.decode_marked_batch(&[&[1], &[2]]),
            [
                Ok("ok".into()),
                Ok("a\u{fdd1}/think>\u{fdd2}1\u{fdd2}2".into())
            ]
        );
        assert!(tokenizer.scalar_decode_only);
        // The header-token lookup: an added token's id or none, and one
        // id list per text; an answer of another shape is an error.
        assert_eq!(
            tokenizer.token_ids("<tool_call>", &["a", "b"]).unwrap(),
            (Some(7), vec![vec![1], vec![2, 3]])
        );
        assert_eq!(tokenizer.token_ids("x", &["a", "b"]).unwrap().0, None);
        assert!(tokenizer.token_ids("<tool_call>", &["a"]).is_err());
        assert_eq!(tokenizer.special_token_ids().unwrap(), [7, 199998]);
        let error = tokenizer
            .call(
                &json!({"op": "decode_marked", "ids": [1], "bad": true}),
                parse_response,
            )
            .unwrap_err();
        assert!(error.message().contains("template blew up"), "{error}");
        assert!(matches!(error, TokenizerError::Helper(_)));
        // A crashed helper respawns once and the retry succeeds.
        let _ = tokenizer.call(
            &json!({"op": "decode_marked", "ids": [1], "explode": true}),
            parse_response,
        );
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        drop(tokenizer);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn persistent_tokenizer_times_out_kills_and_respawns() {
        let dir =
            std::env::temp_dir().join(format!("sm80-serve-tok-hang-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("hanging_tokenizer.py");
        std::fs::write(
            &script,
            "import json,sys,time\n\
             for line in sys.stdin:\n\
             \x20   r=json.loads(line)\n\
             \x20   if r.get('hang'): time.sleep(60)\n\
             \x20   print(json.dumps({'text':'ok'}),flush=True)\n",
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script,
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_millis(300),
            prefix_cache: false,
            native_tokenizer: false,
            native_detokenizer: false,
        };
        let mut tokenizer = PersistentTokenizer::new(spec).unwrap();
        let started = std::time::Instant::now();
        let error = tokenizer
            .call(
                &json!({"op": "decode_marked", "ids": [1], "hang": true}),
                parse_response,
            )
            .unwrap_err();
        assert!(matches!(error, TokenizerError::Timeout(_)), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5), "timeout fired");
        // Killed + respawned: the next call succeeds on the fresh helper.
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        drop(tokenizer);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn encode_gpt2_bytes(bytes: &[u8]) -> String {
        bytes.iter().map(|&b| gpt2_byte_to_char(b)).collect()
    }

    fn build_qwen_test_tokenizer_json() -> Value {
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(gpt2_byte_to_char(b).to_string(), json!(b as u64));
        }
        // Multi-byte pieces including spaces (`Ġ`), newlines (`Ċ`), emoji split, CJK split, and plain tag text.
        vocab.insert(encode_gpt2_bytes(b" hello"), json!(256));
        vocab.insert(encode_gpt2_bytes(b"\nworld"), json!(257));
        vocab.insert(encode_gpt2_bytes(&[0xF0, 0x9F]), json!(258)); // first 2 bytes of 😀 (F0 9F 98 80)
        vocab.insert(encode_gpt2_bytes(&[0x98, 0x80]), json!(259)); // last 2 bytes of 😀
        vocab.insert(encode_gpt2_bytes(&[0xE4, 0xB8]), json!(260)); // first 2 bytes of 中 (E4 B8 AD)
        vocab.insert(encode_gpt2_bytes(&[0xAD]), json!(261)); // last byte of 中
        vocab.insert(encode_gpt2_bytes(b"</think>"), json!(262)); // plain-text </think> in BPE vocab
        vocab.insert(
            encode_gpt2_bytes("\u{fdd1}x\u{fdd2}1".as_bytes()),
            json!(263),
        ); // literal MARK/ESCAPE
        // Overlapping id 300 in model.vocab will be overwritten by added_tokens (<|im_end|>, special=true).
        vocab.insert(encode_gpt2_bytes(b"OVERWRITTEN"), json!(300));

        json!({
            "version": "1.0",
            "normalizer": {"type": "NFC"},
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            },
            "added_tokens": [
                {"id": 300, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 301, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 302, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 303, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 304, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 305, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 306, "content": "<tool_response>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 307, "content": "<strip_tok>", "single_word": false, "lstrip": true, "rstrip": false, "normalized": false, "special": false}
            ]
        })
    }

    fn native_tokenizer_fixture() -> (Value, Value) {
        let mut root = build_qwen_test_tokenizer_json();
        let mut vocab: serde_json::Map<_, _> = (0u8..=255)
            .map(|byte| (gpt2_byte_to_char(byte).to_string(), json!(byte)))
            .collect();
        for (id, token) in (256..).zip(["aa", "ab", "bc", "baa"]) {
            vocab.insert(token.to_owned(), json!(id));
        }
        let added = root["added_tokens"].as_array_mut().unwrap();
        added.pop(); // Strip flags are deliberately unsupported by the encoder.
        for (offset, row) in added.iter_mut().enumerate() {
            row["id"] = json!(vocab.len() + offset);
        }
        root["model"]["vocab"] = Value::Object(vocab);
        root["pre_tokenizer"] = json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated", "invert": false},
                root["decoder"],
            ],
        });
        root["post_processor"] = root["decoder"].clone();
        let config_rows = root["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let mut definition = row.as_object().unwrap().clone();
                let id = definition.remove("id").unwrap().to_string();
                (id, Value::Object(definition))
            })
            .collect::<serde_json::Map<_, _>>();
        let config = json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "added_tokens_decoder": config_rows,
            "add_bos_token": false, "add_prefix_space": false,
            "split_special_tokens": false, "clean_up_tokenization_spaces": false,
            "errors": "replace", "pretokenize_regex": QWEN_SPLIT,
            "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
            "extra_special_tokens": {},
        });
        (root, config)
    }

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_owned(),
            content: content.to_owned(),
            native_fallback: false,
            extra: Default::default(),
        }
    }

    #[test]
    fn native_tokenizer_ascii_split_matches_regex_order() {
        for (text, expected) in [
            (
                "I'm can't we'd you've we're he'll it's",
                &[
                    "I", "'m", " can", "'t", " we", "'d", " you", "'ve", " we", "'re", " he",
                    "'ll", " it", "'s",
                ][..],
            ),
            (
                "'S 'T\n'Re\n'Ve\n'M\n'LL\n'D",
                &[
                    "'S", " '", "T", "\n", "'Re", "\n", "'Ve", "\n", "'M", "\n", "'LL", "\n", "'D",
                ],
            ),
            ("A123 B42", &["A", "1", "2", "3", " B", "4", "2"]),
            ("hi!??\r\nbye", &["hi", "!??\r\n", "bye"]),
            (" \t\r\n  \n\t  Y", &[" \t\r\n  \n", "\t ", " Y"]),
            (
                "X \t 42 \x0b\x0c",
                &["X", " \t", " ", "4", "2", " \x0b\x0c"],
            ),
            (
                "!\x1c!\x0b!\x0c!\tword\x1fZ",
                &["!\x1c!", "\x0b", "!", "\x0c", "!", "\tword", "\x1fZ"],
            ),
            (
                "a   b   !   4 ",
                &["a", "  ", " b", "  ", " !", "  ", " ", "4", " "],
            ),
        ] {
            let mut rest = text;
            let mut got = Vec::new();
            while !rest.is_empty() {
                let len = qwen_ascii_piece_len(rest.as_bytes());
                assert!(len != 0);
                let (piece, tail) = rest.split_at(len);
                got.push(piece);
                rest = tail;
            }
            assert_eq!(got, expected, "{text:?}");
        }
    }

    #[test]
    fn native_tokenizer_bpe_resolves_rank_and_leftmost_ties() {
        let (mut root, config) = native_tokenizer_fixture();
        root["model"]["merges"] = json!(["b c", ["a", "a"], "a b", ["b", "aa"]]);
        let model = NativeByteLevelTokenizer::from_values(&root, &config).unwrap();
        let mut cache = PieceCache::new();
        for _ in 0..2 {
            // bc outranks ab; in aaa the leftmost aa wins.
            assert_eq!(
                model.try_encode_raw("abc aaa", &mut cache).unwrap(),
                [97, 258, 32, 256, 97]
            );
            // Exercise the heap and stale candidates beyond the short-piece limit.
            assert_eq!(
                model
                    .try_encode_raw("baaaabaaaaaaabaaaa", &mut cache)
                    .unwrap(),
                [259, 256, 259, 256, 256, 257, 256, 256],
            );
        }
        let piece = "a".repeat(131_073);
        let ids = model.try_encode_raw(&piece, &mut cache).unwrap();
        assert_eq!(ids.len(), 65_537);
        assert!(ids[..65_536].iter().all(|&id| id == 256));
        assert_eq!(ids[65_536], 97);
        assert!(!cache.contains_key(piece.as_bytes()));
    }

    #[test]
    fn native_tokenizer_renders_both_qwen_thinking_modes() {
        let (root, config) = native_tokenizer_fixture();
        let model = NativeByteLevelTokenizer::from_values(&root, &config).unwrap();
        let mut cache = PieceCache::new();
        fn render(ids: Vec<i64>) -> String {
            ids.into_iter()
                .map(|id| match id {
                    260 => "<|im_end|>".to_owned(),
                    261 => "<|im_start|>".to_owned(),
                    262 => "<think>".to_owned(),
                    263 => "</think>".to_owned(),
                    byte => char::from(byte as u8).to_string(),
                })
                .collect()
        }
        let messages = [
            message("system", "\x1c Be terse. \x1f"),
            message("user", "  Hi!\n"),
            message("assistant", "\tHello. "),
        ];
        let history = "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello.<|im_end|>\n";
        let off = format!(
            "<|im_start|>system\nBe terse.<|im_end|>\n{history}<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let on = format!(
            "<|im_start|>system\n{QWEN_REASONING_INSTRUCTIONS}\n\nBe terse.<|im_end|>\n{history}<|im_start|>assistant\n<think>\n"
        );
        for (kwargs, expected) in [
            (None, &off),
            (Some(json!({"enable_thinking": false})), &off),
            (Some(json!({"enable_thinking": true})), &on),
        ] {
            let ids = model
                .try_encode_chat(&messages, &[], kwargs.as_ref(), &mut cache)
                .unwrap();
            assert_eq!(&render(ids), expected);
        }

        let empty_system = [message("system", " \n "), message("user", "")];
        for (thinking, system) in [
            (false, String::new()),
            (
                true,
                format!("<|im_start|>system\n{QWEN_REASONING_INSTRUCTIONS}<|im_end|>\n"),
            ),
        ] {
            let ids = model
                .try_encode_chat(
                    &empty_system,
                    &[],
                    Some(&json!({"enable_thinking": thinking})),
                    &mut cache,
                )
                .unwrap();
            let end = if thinking { "" } else { "\n</think>\n\n" };
            assert_eq!(
                render(ids),
                format!(
                    "{system}<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n{end}"
                )
            );
        }
    }

    #[test]
    fn native_tokenizer_defers_unsupported_inputs() {
        let (root, config) = native_tokenizer_fixture();
        assert!(
            NativeByteLevelTokenizer::from_checkpoint_values(Path::new("."), &root, Some(&config))
                .unwrap_err()
                .contains("unrecognized")
        );
        let mut wrong_ids = root.clone();
        let mut wrong_config = config.clone();
        wrong_ids["added_tokens"][0]["id"] = json!(999);
        let config_tokens = wrong_config["added_tokens_decoder"]
            .as_object_mut()
            .unwrap();
        let old = config_tokens.remove("260").unwrap();
        config_tokens.insert("999".to_owned(), old);
        assert!(NativeByteLevelTokenizer::from_values(&wrong_ids, &wrong_config).is_err());

        let model = NativeByteLevelTokenizer::from_values(&root, &config).unwrap();
        let mut cache = PieceCache::new();
        for text in [
            "cafe\u{261}",
            "<tool_response>",
            "<|unknown",
            "x|>y",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ] {
            assert!(model.try_encode_raw(text, &mut cache).is_none(), "{text:?}");
            assert!(
                model
                    .try_encode_chat(&[message("user", text)], &[], None, &mut cache)
                    .is_none()
            );
        }
        let messages = [message("user", "hi")];
        for kwargs in [
            json!(false),
            json!({"enable_thinking": 0}),
            json!({"enable_thinking": true, "reasoning_effort": "medium"}),
            json!({"other": false}),
        ] {
            assert!(
                model
                    .try_encode_chat(&messages, &[], Some(&kwargs), &mut cache)
                    .is_none()
            );
        }
        assert!(
            model
                .try_encode_chat(&messages, &[json!({"tool": 1})], None, &mut cache)
                .is_none()
        );

        let mut extra = message("user", "hi");
        extra.extra.insert("name".to_owned(), json!("sender"));
        let mut multipart = message("user", "hi");
        multipart.native_fallback = true;
        for messages in [
            vec![message("assistant", "no user")],
            vec![message("user", "hi"), message("developer", "unknown")],
            vec![message("user", "hi"), message("system", "late")],
            vec![message("user", "a<thi")],
            vec![message("user", "/think> here")],
            vec![extra],
            vec![multipart],
        ] {
            assert!(
                model
                    .try_encode_chat(&messages, &[], None, &mut cache)
                    .is_none()
            );
        }
    }

    #[test]
    fn native_tokenizer_and_detokenizer_start_helper_on_first_fallback() {
        let dir =
            std::env::temp_dir().join(format!("sm80-native-tokenizer-lazy-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let script = dir.join("fake_helper.py");
        let spawned = dir.join("spawned");
        std::fs::write(
            &script,
            r#"import json, os, pathlib, sys
with open(pathlib.Path(__file__).with_name("spawned"), "a") as f:
    print(os.getpid(), file=f)
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "decode_marked":
        out = {"text": "helper" if req["ids"] else ""}
    elif op == "encode_raw":
        out = {"prompt_ids": [900]}
    else:
        out = {"prompt_ids": [901]}
    print(json.dumps(out), flush=True)
"#,
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script,
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
            native_tokenizer: true,
            native_detokenizer: true,
        };
        let (root, config) = native_tokenizer_fixture();
        let native = NativeTokenizerModels {
            encoder: Some(Arc::new(
                NativeByteLevelTokenizer::from_values(&root, &config).unwrap(),
            )),
            decoder: Some(Arc::new(
                NativeByteLevelDetokenizer::from_value(&root).unwrap(),
            )),
        };
        let mut tokenizer = PersistentTokenizer::with_native(spec, native).unwrap();
        assert_eq!(tokenizer.encode_raw("ok").unwrap(), [111, 107]);
        assert_eq!(tokenizer.decode(&[111, 107]).unwrap(), "ok");
        assert_eq!(
            tokenizer.token_ids("</think>", &["\n"]).unwrap(),
            (Some(263), vec![vec![10]])
        );
        assert_eq!(tokenizer.special_token_ids().unwrap(), [260, 261]);
        assert_eq!(
            tokenizer
                .encode_chat(&[message("user", "ok")], &[], None)
                .unwrap()[0],
            261
        );
        assert!(!spawned.exists());
        assert_eq!(tokenizer.encode_raw("caf\u{e9}").unwrap(), [900]);
        assert_eq!(
            tokenizer
                .encode_chat(&[message("user", "<think>")], &[], None)
                .unwrap(),
            [901]
        );
        assert_eq!(tokenizer.decode(&[1000]).unwrap(), "helper");
        assert_eq!(
            std::fs::read_to_string(&spawned).unwrap().lines().count(),
            1
        );
        drop(tokenizer);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gpt2_bytes_to_unicode_round_trips_all_256_bytes() {
        let mut seen_chars = std::collections::HashSet::new();
        for b in 0u8..=255 {
            let ch = gpt2_byte_to_char(b);
            assert!(
                seen_chars.insert(ch),
                "duplicate GPT-2 char {ch:?} for byte {b:#04x}"
            );
            assert_eq!(
                gpt2_char_to_byte(ch),
                Some(b),
                "inverse mismatch for byte {b:#04x}"
            );
        }
        assert_eq!(seen_chars.len(), 256);
        // Verify canonical GPT-2 anchor points.
        assert_eq!(gpt2_byte_to_char(0x00), '\u{0100}'); // Ā
        assert_eq!(gpt2_byte_to_char(0x0A), '\u{010A}'); // Ċ (LF)
        assert_eq!(gpt2_byte_to_char(0x20), '\u{0120}'); // Ġ (space)
        assert_eq!(gpt2_byte_to_char(0x21), '!');
        assert_eq!(gpt2_byte_to_char(0x7E), '~');
        assert_eq!(gpt2_byte_to_char(0x7F), '\u{0121}');
        assert_eq!(gpt2_byte_to_char(0xAD), '\u{0143}'); // soft hyphen -> Ń
        assert_eq!(gpt2_byte_to_char(0xFF), 'ÿ');
        // Characters outside the 256-codepoint GPT-2 set return None.
        assert_eq!(gpt2_char_to_byte(' '), None);
        assert_eq!(gpt2_char_to_byte('\n'), None);
        assert_eq!(gpt2_char_to_byte('\u{0144}'), None);
        assert_eq!(gpt2_char_to_byte('中'), None);
    }

    #[test]
    fn native_detokenizer_handles_split_utf8_added_tokens_and_marked_tags() {
        let detok = NativeByteLevelDetokenizer::from_json_str(
            &build_qwen_test_tokenizer_json().to_string(),
        )
        .unwrap();
        assert!(!detok.is_inkling2());
        assert_eq!(detok.added_len(), 8);

        // Basic BPE tokens with space and newline.
        assert_eq!(
            detok.decode_ids(&[256, 257], true).unwrap(),
            " hello\nworld"
        );

        // Multi-byte UTF-8 split across 2+ consecutive BPE tokens (critical for streaming WindowDetokenizer).
        // 2-byte 'é' (C3 A9):
        assert_eq!(detok.decode_ids(&[0xC3], true).unwrap(), "\u{fffd}");
        assert_eq!(detok.decode_ids(&[0xC3, 0xA9], true).unwrap(), "é");
        // 3-byte CJK '中' (E4 B8 AD):
        assert_eq!(detok.decode_ids(&[260], true).unwrap(), "\u{fffd}");
        assert_eq!(detok.decode_ids(&[260, 261], true).unwrap(), "中");
        // 4-byte emoji '😀' (F0 9F 98 80):
        assert_eq!(detok.decode_ids(&[258], true).unwrap(), "\u{fffd}");
        assert_eq!(detok.decode_ids(&[258, 259], true).unwrap(), "😀");
        // Split emoji rejoined across a skipped special=true token (<|im_end|> = 300).
        // When not skipped, [0xF0, 0x9F] is one incomplete 4-byte prefix (1 U+FFFD) while
        // [0x98, 0x80] are two lone continuation bytes (2 U+FFFD), matching Python utf-8 replace.
        assert_eq!(detok.decode_ids(&[258, 300, 259], true).unwrap(), "😀");
        assert_eq!(
            detok.decode_ids(&[258, 300, 259], false).unwrap(),
            "\u{fffd}<|im_end|>\u{fffd}\u{fffd}"
        );

        // Added tokens: special=true skipped when skip_special_tokens=true, kept when false;
        // special=false (<tool_response>=306) always kept.
        assert_eq!(
            detok.decode_ids(&[301, 256, 306, 300], true).unwrap(),
            " hello<tool_response>"
        );
        assert_eq!(
            detok.decode_ids(&[301, 256, 306, 300], false).unwrap(),
            "<|im_start|> hello<tool_response><|im_end|>"
        );

        // decode_marked marks ONLY real reply tag tokens, never plain-text BPE `</think>` (id 262),
        // escapes literal MARK/ESCAPE, and splits multi-byte sequences around tag tokens identically
        // to tools/tokenize_prompt.py.
        let marked = detok
            .decode_marked(&[302, 256, 262, 263, 303, 304, 306, 305, 300])
            .unwrap();
        assert_eq!(
            marked,
            "\u{fdd1}think> hello</think>\u{fdd2}1x\u{fdd2}21\u{fdd1}/think>\u{fdd1}tool_call><tool_response>\u{fdd1}/tool_call>"
        );
        assert_eq!(
            unmark(marked),
            "<think> hello</think>\u{fdd1}x\u{fdd2}1</think><tool_call><tool_response></tool_call>"
        );

        // Multi-byte UTF-8 split by a reply tag token stays split around the tag.
        assert_eq!(
            detok.decode_marked(&[0xC3, 303, 0xA9]).unwrap(),
            "\u{fffd}\u{fdd1}/think>\u{fffd}"
        );

        // decode_marked_batch returns independent per-row results including per-row negative-id error.
        let batch = detok.decode_marked_batch(&[&[258, 259], &[-1], &[302, 260, 261, 303]]);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0], Ok("😀".to_owned()));
        assert!(matches!(batch[1], Err(TokenizerError::Helper(_))));
        assert_eq!(batch[2], Ok("\u{fdd1}think>中\u{fdd1}/think>".to_owned()));

        // Token with lstrip=true (id 307) triggers clean fallback (`None`) from `try_decode_*`.
        assert!(detok.try_decode_ids(&[307], true).is_none());
        assert!(detok.try_decode_marked(&[256, 307]).is_none());
        // Out-of-range id triggers clean fallback (`None`).
        assert!(detok.try_decode_marked(&[9999]).is_none());
    }

    #[test]
    fn native_detokenizer_marks_inkling2_special_reply_tags() {
        let json = json!({
            "version": "1.0",
            "normalizer": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false},
            "model": {
                "type": "BPE",
                "vocab": { encode_gpt2_bytes(b"hi"): 0 }
            },
            "added_tokens": [
                {"id": 10, "content": "<|message_model|>", "special": true},
                {"id": 11, "content": "<|content_thinking|>", "special": true},
                {"id": 12, "content": "<|content_text|>", "special": true},
                {"id": 13, "content": "<|content_invoke_tool_json|>", "special": true},
                {"id": 14, "content": "<|end_message|>", "special": true},
                {"id": 15, "content": "<|content_model_end_sampling|>", "special": true},
                {"id": 16, "content": "<|endoftext|>", "special": true}
            ]
        });
        let detok = NativeByteLevelDetokenizer::from_json_str(&json.to_string()).unwrap();
        assert!(detok.is_inkling2());
        // Inkling-2 reply tags are special=true yet MUST still be emitted marked in decode_marked,
        // while non-reply specials like <|endoftext|> are skipped.
        assert_eq!(
            detok.decode_marked(&[10, 11, 0, 14, 16, 15]).unwrap(),
            "\u{fdd1}|message_model|>\u{fdd1}|content_thinking|>hi\u{fdd1}|end_message|>\u{fdd1}|content_model_end_sampling|>"
        );
    }

    #[test]
    fn native_detokenizer_rejects_unsupported_configs_and_missing_files() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-serve-native-detok-reject-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Missing tokenizer.json -> Err.
        assert!(NativeByteLevelDetokenizer::load_from_checkpoint_dir(&dir).is_err());

        // Non-ByteLevel decoder (Metaspace) -> Err.
        let metaspace = json!({
            "decoder": {"type": "Metaspace"},
            "model": {"type": "BPE", "vocab": {"a": 0}},
            "added_tokens": []
        });
        assert!(NativeByteLevelDetokenizer::from_json_str(&metaspace.to_string()).is_err());

        // Sequence post-decoder -> Err.
        let sequence = json!({
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteLevel"}]},
            "model": {"type": "BPE", "vocab": {"a": 0}},
            "added_tokens": []
        });
        assert!(NativeByteLevelDetokenizer::from_json_str(&sequence.to_string()).is_err());

        // ByteLevel with add_prefix_space: true -> Err.
        let prefix_space = json!({
            "decoder": {"type": "ByteLevel", "add_prefix_space": true},
            "model": {"type": "BPE", "vocab": {"a": 0}},
            "added_tokens": []
        });
        assert!(NativeByteLevelDetokenizer::from_json_str(&prefix_space.to_string()).is_err());

        // Valid tokenizer.json + tokenizer_config.json with clean_up_tokenization_spaces=true -> Err.
        std::fs::write(
            dir.join("tokenizer.json"),
            build_qwen_test_tokenizer_json().to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"clean_up_tokenization_spaces": true}"#,
        )
        .unwrap();
        assert!(NativeByteLevelDetokenizer::load_from_checkpoint_dir(&dir).is_err());

        // Flip clean_up_tokenization_spaces to false -> Ok.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"clean_up_tokenization_spaces": false}"#,
        )
        .unwrap();
        assert!(NativeByteLevelDetokenizer::load_from_checkpoint_dir(&dir).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn persistent_tokenizer_native_detokenizer_opt_in_bypass_and_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-serve-native-detok-ipc-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            build_qwen_test_tokenizer_json().to_string(),
        )
        .unwrap();
        // Fake helper returns "FROM_HELPER" for non-empty decode_marked so we can prove
        // which path handled each call.
        let script = dir.join("fake_native_test_helper.py");
        std::fs::write(
            &script,
            "import json,sys\n\
             for line in sys.stdin:\n\
             \x20   r=json.loads(line)\n\
             \x20   op=r['op']\n\
             \x20   if op=='encode_chat': out={'prompt_ids':[10,20]}\n\
             \x20   elif op=='decode_marked': out={'text':'' if not r['ids'] else 'FROM_HELPER'}\n\
             \x20   elif op=='decode_marked_batch': out={'rows':[{'text':'FROM_HELPER_BATCH'} for _ in r['rows']]}\n\
             \x20   else: out={'error':'unsupported'}\n\
             \x20   print(json.dumps(out,ensure_ascii=False),flush=True)\n",
        )
        .unwrap();

        // 1. Default OFF (`native_detokenizer: false`) leaves IPC path untouched.
        let off_spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script.clone(),
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
            native_tokenizer: false,
            native_detokenizer: false,
        };
        let mut tok_off = PersistentTokenizer::new(off_spec).unwrap();
        assert!(!tok_off.has_native_detokenizer());
        assert_eq!(tok_off.decode(&[256]).unwrap(), "FROM_HELPER");
        assert_eq!(
            tok_off.decode_marked_batch(&[&[256], &[257]]),
            vec![
                Ok("FROM_HELPER_BATCH".to_owned()),
                Ok("FROM_HELPER_BATCH".to_owned())
            ]
        );
        drop(tok_off);

        // 2. Opt-in ON (`native_detokenizer: true`) decodes in-process, keeps encode_chat on helper,
        // and falls back per-call to the helper for lstrip=true tokens (id 307).
        let on_spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script.clone(),
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
            native_tokenizer: false,
            native_detokenizer: true,
        };
        let mut tok_on = PersistentTokenizer::new(on_spec).unwrap();
        assert!(tok_on.has_native_detokenizer());
        let msg = [Message {
            role: "user".into(),
            content: "hi".into(),
            native_fallback: false,
            extra: serde_json::Map::new(),
        }];
        assert_eq!(tok_on.encode_chat(&msg, &[], None).unwrap(), vec![10, 20]);
        assert_eq!(tok_on.decode(&[256, 258, 259, 300]).unwrap(), " hello😀");
        assert_eq!(
            tok_on.decode_marked_batch(&[&[256, 302], &[260, 261], &[307]]),
            vec![
                Ok(" hello\u{fdd1}think>".to_owned()),
                Ok("中".to_owned()),
                Ok("FROM_HELPER".to_owned()),
            ]
        );
        drop(tok_on);

        // 3. Opt-in ON with unsupported decoder falls back cleanly to helper without failing startup.
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"decoder":{"type":"Metaspace"},"model":{"type":"BPE","vocab":{}},"added_tokens":[]}"#,
        )
        .unwrap();
        let fallback_spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script,
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
            native_tokenizer: false,
            native_detokenizer: true,
        };
        let mut tok_fb = PersistentTokenizer::new(fallback_spec).unwrap();
        assert!(!tok_fb.has_native_detokenizer());
        assert_eq!(tok_fb.decode(&[256]).unwrap(), "FROM_HELPER");
        drop(tok_fb);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
