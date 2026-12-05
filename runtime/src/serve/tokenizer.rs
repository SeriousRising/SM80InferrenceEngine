//! Tokenizer access for sm80-serve. By default, workers use persistent
//! Python helpers over a JSON line protocol. Native ByteLevel encoding and
//! decoding are opt-in and delegate unsupported requests to the same helper.
//! [`Hy4Tokenizer`] runs the pinned Hugging Face pipeline in-process.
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

pub use super::hy4::Hy4Tokenizer;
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
}

impl NativeByteLevelDetokenizer {
    /// Parses `<checkpoint_dir>/tokenizer.json` (and checks optional
    /// `<checkpoint_dir>/tokenizer_config.json`) into a native detokenizer.
    /// Returns `Err(reason)` if the file is missing or uses an unsupported
    /// decoder/normalizer/cleanup configuration so callers can fall back cleanly.
    pub fn load_from_checkpoint_dir(checkpoint_dir: &Path) -> Result<Self, String> {
        let (_, root, config) = read_checkpoint_tokenizer(checkpoint_dir)?;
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

        let mut reply_tags = Vec::with_capacity(QWEN_REPLY_TAGS.len());
        for (raw, marked) in QWEN_REPLY_TAGS {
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

/// Prefer `tokenizer-compat/` when the checkpoint root lacks a standard fast
/// `tokenizer.json` (matching `tools/tokenize_prompt.py:resolve_tokenizer_dir`).
fn resolve_tokenizer_dir(checkpoint_dir: &Path) -> PathBuf {
    let compat = checkpoint_dir.join("tokenizer-compat");
    if !checkpoint_dir.join("tokenizer.json").is_file()
        && compat.is_dir()
        && (compat.join("tokenizer.json").is_file()
            || compat.join("tokenizer_config.json").is_file())
    {
        return compat;
    }
    checkpoint_dir.to_path_buf()
}

fn read_checkpoint_tokenizer_from(dir: &Path) -> Result<(PathBuf, Value, Option<Value>), String> {
    fn read_json(path: &Path) -> Result<Option<Value>, String> {
        match std::fs::File::open(path) {
            Ok(file) => serde_json::from_reader(BufReader::new(file))
                .map(Some)
                .map_err(|error| format!("could not parse {}: {error}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("could not open {}: {error}", path.display())),
        }
    }

    let tokenizer_path = dir.join("tokenizer.json");
    let root = read_json(&tokenizer_path)?.ok_or_else(|| {
        format!(
            "could not open {}: file not found",
            tokenizer_path.display()
        )
    })?;
    let config = read_json(&dir.join("tokenizer_config.json"))?;
    Ok((dir.to_path_buf(), root, config))
}

fn read_checkpoint_tokenizer(
    checkpoint_dir: &Path,
) -> Result<(PathBuf, Value, Option<Value>), String> {
    let target = resolve_tokenizer_dir(checkpoint_dir);
    match read_checkpoint_tokenizer_from(&target) {
        Ok(loaded) => Ok(loaded),
        Err(err) => {
            let compat = checkpoint_dir.join("tokenizer-compat");
            if target != compat && compat.join("tokenizer.json").is_file() {
                read_checkpoint_tokenizer_from(&compat)
            } else {
                Err(err)
            }
        }
    }
}

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
// Qwen3.8 Flash Next checkpoint chat_template, including whitespace.
const QWEN_TEMPLATE_SHA256: [u8; 32] = [
    0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3, 0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
    0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a, 0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
];
// Qwen4-35B-A3B checkpoint tokenizer-compat/chat_template.jinja, including whitespace.
// SHA-256: 50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78
const QWEN4_TEMPLATE_SHA256: [u8; 32] = [
    0x50, 0x38, 0x38, 0x41, 0xda, 0x44, 0xf2, 0x07, 0xc2, 0x96, 0x3a, 0x78, 0x51, 0x71, 0xaf, 0x04,
    0x35, 0x76, 0xcd, 0x16, 0x0e, 0x90, 0x51, 0x40, 0x87, 0x85, 0x37, 0xcf, 0x72, 0xdd, 0x4e, 0x78,
];
const QWEN_REASONING_INSTRUCTIONS: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const QWEN_TEMPLATE_ATOMS: [&str; 4] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
const PIECE_CACHE_CAPACITY: usize = 65_536;
const MAX_CACHED_PIECE_BYTES: usize = 64;
const SHORT_PIECE_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChatTemplateKind {
    Qwen38,
    Qwen4,
}

impl ChatTemplateKind {
    fn detect(template: &str) -> Option<Self> {
        let digest = Sha256::digest(template.as_bytes());
        Self::detect_digest(digest.as_slice())
    }

    fn detect_digest(digest: &[u8]) -> Option<Self> {
        if digest == QWEN_TEMPLATE_SHA256 {
            Some(Self::Qwen38)
        } else if digest == QWEN4_TEMPLATE_SHA256 {
            Some(Self::Qwen4)
        } else {
            None
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Qwen38 => "qwen3.8",
            Self::Qwen4 => "qwen4",
        }
    }
}

type PieceCache = HashMap<Box<[u8]>, Box<[i64]>>;
type MergeTable = HashMap<(u32, u32), (u32, u32)>;

#[derive(Debug)]
struct NativeByteLevelTokenizer {
    template: ChatTemplateKind,
    nfc_normalize: bool,
    utf8_split: tokenizers::pre_tokenizers::split::Split,
    bytes: [u32; 256],
    /// Populated only when `model.ignore_merges == true` (Qwen4 / tiktoken-compat):
    /// whole pre-tokenized UTF-8 pieces in `model.vocab` bypass BPE merge rules.
    whole_piece: HashMap<Box<[u8]>, u32>,
    merges: MergeTable,
    added: HashMap<String, i64>,
    special_ids: Vec<i64>,
    atoms: [i64; QWEN_TEMPLATE_ATOMS.len()],
}

impl NativeByteLevelTokenizer {
    fn from_checkpoint_values(
        tokenizer_dir: &Path,
        root: &Value,
        config: Option<&Value>,
    ) -> Result<Self, String> {
        let config = config.ok_or("tokenizer_config.json is required for native encoding")?;
        // HuggingFace prioritizes `chat_template.jinja` over `tokenizer_config.json["chat_template"]`
        // (including `tokenizer-compat/chat_template.jinja` checkpoints where `tokenizer_config.json`
        // omits inline `chat_template`). Any unrecognized template falls back cleanly to the Python
        // tokenizer helper subprocess.
        let template = match std::fs::read_to_string(tokenizer_dir.join("chat_template.jinja")) {
            Ok(text) => ChatTemplateKind::detect(&text)
                .ok_or_else(|| "unrecognized chat_template.jinja override".to_owned())?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => config["chat_template"]
                .as_str()
                .and_then(ChatTemplateKind::detect)
                .ok_or_else(|| "unrecognized Qwen chat template".to_owned())?,
            Err(error) => return Err(format!("could not read chat_template.jinja: {error}")),
        };
        // Qwen4's `tokenizer-compat/` ships `vocab.json` and `merges.txt` alongside `tokenizer.json`
        // with `tokenizer_class: "TokenizersBackend"`, which loads `tokenizer.json` directly.
        let forbidden_overrides: &[&str] = match template {
            ChatTemplateKind::Qwen38 => &[
                "chat_templates",
                "added_tokens.json",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
            ],
            ChatTemplateKind::Qwen4 => &[
                "chat_templates",
                "added_tokens.json",
                "special_tokens_map.json",
            ],
        };
        for name in forbidden_overrides {
            if tokenizer_dir
                .join(name)
                .try_exists()
                .map_err(|e| format!("{name}: {e}"))?
            {
                return Err(format!("unsupported tokenizer override {name}"));
            }
        }
        Self::from_values_with_template(root, config, template)
    }

    #[cfg(test)]
    fn from_values(root: &Value, config: &Value) -> Result<Self, String> {
        Self::from_values_with_template(root, config, ChatTemplateKind::Qwen38)
    }

    fn from_values_with_template(
        root: &Value,
        config: &Value,
        template: ChatTemplateKind,
    ) -> Result<Self, String> {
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
        let nfc_normalize = root["normalizer"] == json!({"type": "NFC"});
        let normalizer_ok = match template {
            ChatTemplateKind::Qwen38 => nfc_normalize,
            ChatTemplateKind::Qwen4 => root["normalizer"].is_null() || nfc_normalize,
        };
        if root["version"] != "1.0"
            || !normalizer_ok
            || root["pre_tokenizer"] != pre_tokenizer
            || root["post_processor"] != byte_level
            || !root["padding"].is_null()
            || !root["truncation"].is_null()
        {
            return Err(format!(
                "unsupported {} ByteLevel tokenizer pipeline",
                template.name()
            ));
        }
        let model = &root["model"];
        let ignore_merges = match &model["ignore_merges"] {
            Value::Null | Value::Bool(false) => false,
            Value::Bool(true) if template == ChatTemplateKind::Qwen4 => true,
            _ => return Err("unsupported tokenizer BPE settings".to_owned()),
        };
        if model["type"] != "BPE"
            || !model["dropout"].is_null()
            || !model["unk_token"].is_null()
            || ["continuing_subword_prefix", "end_of_word_suffix"]
                .iter()
                .any(|key| !model[key].is_null() && model[key] != "")
            || ["fuse_unk", "byte_fallback"]
                .iter()
                .any(|key| !matches!(model[key], Value::Null | Value::Bool(false)))
        {
            return Err("unsupported tokenizer BPE settings".to_owned());
        }
        let vocab = model["vocab"].as_object().ok_or("missing model.vocab")?;
        let merge_rows = model["merges"].as_array().ok_or("missing model.merges")?;
        let mut vocab_ids = HashSet::with_capacity(vocab.len());
        let mut whole_piece: HashMap<Box<[u8]>, u32> = HashMap::new();
        let mut scratch = Vec::with_capacity(64);
        for (token_str, id_val) in vocab {
            let id = parse_token_id(id_val, "model.vocab")?;
            if !vocab_ids.insert(id) {
                return Err("duplicate tokenizer vocabulary ID".to_owned());
            }
            if ignore_merges {
                scratch.clear();
                let mut valid_bytes = true;
                for ch in token_str.chars() {
                    if let Some(byte) = gpt2_char_to_byte(ch) {
                        scratch.push(byte);
                    } else {
                        valid_bytes = false;
                        break;
                    }
                }
                if valid_bytes && scratch.len() > 1 {
                    whole_piece.insert(scratch.as_slice().into(), id as u32);
                }
            }
        }
        let id_for = |token: &str| {
            vocab
                .get(token)
                .ok_or_else(|| format!("BPE token {token:?} missing from vocabulary"))
                .and_then(|id| parse_token_id(id, "model.vocab"))
                .map(|id| id as u32)
        };
        let mut bytes = [0u32; 256];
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

        // Qwen2/TokenizersBackend can reconstruct the pipeline from tokenizer_config.json and
        // register more tokens. Accept only the verified config's options.
        let config_keys: &[&str] = match template {
            ChatTemplateKind::Qwen38 => &[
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
            ],
            ChatTemplateKind::Qwen4 => &[
                "tokenizer_class",
                "chat_template",
                "model_max_length",
                "model_input_names",
                "response_template",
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
            ],
        };
        let tokenizer_class_ok = match template {
            ChatTemplateKind::Qwen38 => config["tokenizer_class"] == "Qwen2Tokenizer",
            ChatTemplateKind::Qwen4 => matches!(
                config["tokenizer_class"].as_str(),
                Some("TokenizersBackend" | "Qwen2Tokenizer" | "Qwen2TokenizerFast")
            ),
        };
        if !config
            .as_object()
            .is_some_and(|cfg| cfg.keys().all(|key| config_keys.contains(&key.as_str())))
            || !tokenizer_class_ok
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
            return Err(format!(
                "unsupported {} tokenizer_config.json settings",
                template.name()
            ));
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
            return Err(format!(
                "unsupported {} special token registration",
                template.name()
            ));
        }

        special_ids.sort_unstable();
        let [Some(start), Some(end), Some(think), Some(think_end)] =
            QWEN_TEMPLATE_ATOMS.map(|atom| added.get(atom).copied())
        else {
            return Err(format!("missing {} chat template markers", template.name()));
        };
        let utf8_split = tokenizers::pre_tokenizers::split::Split::new(
            tokenizers::pre_tokenizers::split::SplitPattern::Regex(QWEN_SPLIT.to_owned()),
            tokenizers::SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| format!("failed to compile Qwen UTF-8 split regex: {e}"))?;
        Ok(Self {
            template,
            nfc_normalize,
            utf8_split,
            bytes,
            whole_piece,
            merges,
            added,
            special_ids,
            atoms: [start, end, think, think_end],
        })
    }

    fn supports_text(&self, text: &str) -> bool {
        !text.contains("|>")
            && !text.match_indices('<').any(|(at, _)| {
                let suffix = &text[at..];
                suffix.starts_with("<|")
                    || self.added.keys().any(|token| suffix.starts_with(token))
                    || QWEN_REPLY_TAGS
                        .iter()
                        .any(|(tag, _)| suffix.starts_with(tag))
            })
    }

    fn has_partial_added_token_edge(&self, text: &str) -> bool {
        self.added.keys().any(|token| {
            (1..token.len()).any(|i| text.starts_with(&token[i..]) || text.ends_with(&token[..i]))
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
        match self.template {
            ChatTemplateKind::Qwen38 => self.try_encode_chat_qwen38(messages, tools, kwargs, cache),
            ChatTemplateKind::Qwen4 => self.try_encode_chat_qwen4(messages, tools, kwargs, cache),
        }
    }

    fn try_encode_chat_qwen38(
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
            if self.has_partial_added_token_edge(text) {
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

    fn try_encode_chat_qwen4(
        &self,
        messages: &[Message],
        tools: &[Value],
        kwargs: Option<&Value>,
        cache: &mut PieceCache,
    ) -> Option<Vec<i64>> {
        if !tools.is_empty() || messages.is_empty() {
            return None;
        }
        // Match `tools/tokenize_prompt.py:encode_chat` (starts with `enable_thinking=False` and
        // overlays `chat_template_kwargs`) plus `tokenizer-compat/chat_template.jinja` lines 99-124.
        let (enable_thinking, reasoning_effort, preserve_thinking) = match kwargs {
            None | Some(Value::Null) => (Some(false), None, true),
            Some(Value::Object(map)) => {
                if map.keys().any(|k| {
                    !matches!(
                        k.as_str(),
                        "enable_thinking" | "reasoning_effort" | "preserve_thinking"
                    )
                }) {
                    return None;
                }
                let enable_thinking = match map.get("enable_thinking") {
                    None => Some(false),
                    Some(Value::Null) => None,
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => return None,
                };
                let reasoning_effort = match map.get("reasoning_effort") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s))
                        if matches!(s.as_str(), "xhigh" | "high" | "low" | "off") =>
                    {
                        Some(s.as_str())
                    }
                    Some(_) => return None,
                };
                let preserve_thinking = match map.get("preserve_thinking") {
                    None | Some(Value::Null) => true,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => return None,
                };
                (enable_thinking, reasoning_effort, preserve_thinking)
            }
            Some(_) => return None,
        };
        let effort = match (enable_thinking, reasoning_effort) {
            (None, Some(e)) => e,
            (None, None) => "high",
            (Some(true), Some("off")) => return None,
            (Some(true), Some(e)) => e,
            (Some(true), None) => "high",
            (Some(false), None | Some("off")) => "off",
            (Some(false), Some(_)) => return None,
        };

        let mut bytes = 0usize;
        for message in messages {
            if message.native_fallback
                || !self.supports_text(&message.content)
                || self.has_partial_added_token_edge(&message.content)
                || self.has_partial_added_token_edge(trim_template_text(&message.content))
            {
                return None;
            }
            match message.role.as_str() {
                "system" | "developer" | "user" => {
                    if !message.extra.is_empty() {
                        return None;
                    }
                    bytes += message.content.len();
                }
                "assistant" => {
                    for (key, value) in &message.extra {
                        if !matches!(key.as_str(), "reasoning_content" | "reasoning") {
                            return None;
                        }
                        match value {
                            Value::Null => {}
                            Value::String(text) => {
                                if !self.supports_text(text)
                                    || self.has_partial_added_token_edge(text)
                                    || self.has_partial_added_token_edge(trim_template_text(text))
                                {
                                    return None;
                                }
                                bytes += text.len();
                            }
                            _ => return None,
                        }
                    }
                    bytes += trim_template_text(&message.content).len();
                }
                _ => return None,
            }
        }

        let last_user = if preserve_thinking {
            None
        } else {
            messages.iter().rposition(|message| message.role == "user")
        };

        let [start, end, think, think_end] = self.atoms;
        let mut ids = Vec::with_capacity(bytes / 4 + messages.len() * 8 + 20);
        ids.push(start);
        self.append_plain(
            &mut ids,
            match effort {
                "xhigh" => "system\nReasoning effort is set to xhigh.",
                "high" => "system\nReasoning effort is set to high.",
                "low" => "system\nReasoning effort is set to low.",
                "off" => "system\nReasoning effort is set to off.",
                _ => unreachable!(),
            },
            cache,
        );
        ids.push(end);
        self.append_plain(&mut ids, "\n", cache);

        for (index, message) in messages.iter().enumerate() {
            ids.push(start);
            match message.role.as_str() {
                "system" | "developer" => {
                    self.append_role_content(&mut ids, "system", &message.content, cache);
                }
                "user" => {
                    self.append_role_content(&mut ids, "user", &message.content, cache);
                }
                "assistant" => {
                    let reasoning = if last_user.is_some_and(|lu| index < lu) {
                        ""
                    } else if let Some(val) = message.extra.get("reasoning_content") {
                        val.as_str().map(trim_template_text).unwrap_or("")
                    } else if let Some(val) = message.extra.get("reasoning") {
                        val.as_str().map(trim_template_text).unwrap_or("")
                    } else {
                        ""
                    };
                    let content = trim_template_text(&message.content);
                    self.append_plain(&mut ids, "assistant\n", cache);
                    ids.push(think);
                    if !reasoning.is_empty() {
                        self.append_plain(&mut ids, reasoning, cache);
                    }
                    ids.push(think_end);
                    if !content.is_empty() {
                        self.append_plain(&mut ids, content, cache);
                    }
                }
                _ => unreachable!(),
            }
            ids.push(end);
            self.append_plain(&mut ids, "\n", cache);
        }

        ids.push(start);
        self.append_plain(&mut ids, "assistant\n", cache);
        ids.push(think);
        if effort == "off" {
            ids.push(think_end);
        }
        Some(ids)
    }

    fn append_role_content(
        &self,
        ids: &mut Vec<i64>,
        role: &str,
        content: &str,
        cache: &mut PieceCache,
    ) {
        // Qwen4 does not trim `system`/`developer`/`user` content. When content begins with
        // whitespace (e.g. `\n` or ` \n`), the preceding `\n` can merge into the same
        // pre-tokenization piece, so encode `{role}\n{content}` as one span.
        if content
            .chars()
            .next()
            .is_some_and(|ch| ch.is_whitespace() || matches!(ch, '\x1c'..='\x1f'))
        {
            let mut joined = String::with_capacity(role.len() + 1 + content.len());
            joined.push_str(role);
            joined.push('\n');
            joined.push_str(content);
            self.append_plain(ids, &joined, cache);
        } else {
            self.append_plain(ids, role, cache);
            self.append_plain(ids, "\n", cache);
            self.append_plain(ids, content, cache);
        }
    }

    fn append_after_newlines(
        &self,
        ids: &mut Vec<i64>,
        prefix: &str,
        text: &str,
        cache: &mut PieceCache,
    ) {
        // The template trims content. Its first char therefore cannot
        // extend the preceding newline match or be prefixed by that LF.
        self.append_plain(ids, prefix, cache);
        self.append_plain(ids, text, cache);
    }

    fn append_plain(&self, ids: &mut Vec<i64>, text: &str, cache: &mut PieceCache) {
        if text.is_ascii() {
            let mut rest = text.as_bytes();
            while !rest.is_empty() {
                let end = qwen_ascii_piece_len(rest);
                let piece = &rest[..end];
                rest = &rest[end..];
                self.encode_piece_bytes(ids, piece, cache);
            }
            return;
        }
        use tokenizers::{Normalizer, PreTokenizedString, PreTokenizer};
        let mut pts = if self.nfc_normalize {
            let mut ns = tokenizers::NormalizedString::from(text);
            let _ = tokenizers::normalizers::unicode::NFC.normalize(&mut ns);
            PreTokenizedString::from(ns)
        } else {
            PreTokenizedString::from(text)
        };
        if self.utf8_split.pre_tokenize(&mut pts).is_ok() {
            for (piece, _, _) in
                pts.get_splits(tokenizers::OffsetReferential::Original, tokenizers::OffsetType::Byte)
            {
                if !piece.is_empty() {
                    self.encode_piece_bytes(ids, piece.as_bytes(), cache);
                }
            }
        }
    }

    fn encode_piece_bytes(&self, ids: &mut Vec<i64>, piece: &[u8], cache: &mut PieceCache) {
        if let [byte] = piece {
            ids.push(i64::from(self.bytes[usize::from(*byte)]));
            return;
        }
        if !self.whole_piece.is_empty()
            && let Some(&id) = self.whole_piece.get(piece)
        {
            ids.push(i64::from(id));
            return;
        }
        if let Some(cached) = cache.get(piece) {
            ids.extend_from_slice(cached);
            return;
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
    // Python str.strip (Jinja's trim) strips Unicode whitespace plus ASCII information separators.
    text.trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, '\x1c'..='\x1f'))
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
pub(super) fn push_escaped_marked_text(out: &mut String, text: &str) {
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
                Ok((tokenizer_dir, root, config)) => {
                    NativeByteLevelTokenizer::from_checkpoint_values(
                        tokenizer_dir,
                        root,
                        config.as_ref(),
                    )
                }
                Err(reason) => Err(reason.clone()),
            })
            .and_then(|encoder| match encoder {
                Ok(encoder) => {
                    eprintln!(
                        "native byte-level tokenizer: on (template={})",
                        encoder.template.name()
                    );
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
            Ok((_, root, config)) => {
                NativeByteLevelDetokenizer::from_checkpoint_values(root, config.as_ref())
            }
            Err(reason) => Err(reason.clone()),
        }).and_then(|decoder| match decoder {
            Ok(decoder) => {
                eprintln!(
                    "native byte-level detokenizer: on (vocab={}, added={})",
                    decoder.vocab_len(),
                    decoder.added_len(),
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

impl Default for MockTokenizer {
    fn default() -> Self {
        Self {
            specials: HashMap::from([(MOCK_EOS, "<|im_end|>".to_owned())]),
            encoded: None,
            fail_encode: false,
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
        let tag = |id: &i32| MOCK_TAGS.iter().find(|(tag, _)| tag == id);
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
        let tag = MOCK_TAGS
            .iter()
            .find(|(_, marked)| marked.replace(MARK, "<") == added)
            .map(|(id, _)| i64::from(*id));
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

#[cfg(test)]
mod tests {
    use super::*;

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
        // UTF-8 non-ASCII now encodes natively in-process without spawning the helper!
        assert_eq!(tokenizer.encode_raw("caf\u{e9}").unwrap(), [99, 97, 102, 195, 169]);
        assert!(!spawned.exists());
        // Special/added token still triggers lazy fallback to the helper subprocess.
        assert_eq!(tokenizer.encode_raw("<think>").unwrap(), [900]);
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
    fn native_byte_level_detokenizer_preserves_split_bytes_and_marks() {
        let decoder =
            NativeByteLevelDetokenizer::from_value(&build_qwen_test_tokenizer_json()).unwrap();
        let cases: &[(&[i32], &str)] = &[
            (&[256, 258], " hello�"),
            (&[256, 258, 259, 300], " hello😀"),
            (&[260, 261, 302, 303], "中\u{fdd1}think>\u{fdd1}/think>"),
        ];
        for (ids, expected) in cases {
            assert_eq!(decoder.decode_marked(ids).unwrap(), *expected, "{ids:?}");
        }
        assert!(decoder.decode_marked(&[307]).is_err());
    }

    #[test]
    fn tokenizer_compat_dir_resolves_and_falls_back_cleanly_on_custom_chat_template() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-tokenizer-compat-{}",
            std::process::id()
        ));
        let compat = dir.join("tokenizer-compat");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&compat).unwrap();

        let (root, mut config) = native_tokenizer_fixture();
        // Simulate a Qwen4-35B-A3B checkpoint where root has no `tokenizer.json` and
        // `tokenizer-compat/` holds `tokenizer.json`, `tokenizer_config.json` (without inline
        // `chat_template`), and a distinct `chat_template.jinja`.
        config.as_object_mut().unwrap().remove("chat_template");
        std::fs::write(
            compat.join("tokenizer.json"),
            serde_json::to_vec(&root).unwrap(),
        )
        .unwrap();
        std::fs::write(
            compat.join("tokenizer_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        std::fs::write(
            compat.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        )
        .unwrap();

        assert_eq!(resolve_tokenizer_dir(&dir), compat);
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: PathBuf::from("unused.py"),
            command: None,
            read_timeout: DEFAULT_READ_TIMEOUT,
            prefix_cache: false,
            native_tokenizer: true,
            native_detokenizer: true,
            checkpoint_dir: dir.clone(),
        };
        let models = NativeTokenizerModels::load(&spec);
        // Unrecognized `tokenizer-compat/chat_template.jinja` falls back cleanly to Python helper
        // for encoding while still enabling the native detokenizer from `tokenizer-compat/`.
        assert!(models.encoder.is_none());
        assert!(models.decoder.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn qwen4_tokenizer_fixture() -> (Value, Value) {
        let (mut root, mut config) = native_tokenizer_fixture();
        // Match RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/{tokenizer.json,tokenizer_config.json}:
        // - normalizer: null
        // - model.ignore_merges: true
        // - vocab contains a whole-piece token (`foo`, id 260) with no merge rule, plus `\n\n` merge
        // - added_tokens mark <think>, </think>, <tool_call>, </tool_call> as special=true
        // - tokenizer_config.json uses TokenizersBackend, model_input_names, and response_template
        let mut vocab: serde_json::Map<_, _> = (0u8..=255)
            .map(|byte| (gpt2_byte_to_char(byte).to_string(), json!(byte)))
            .collect();
        let nl = gpt2_byte_to_char(b'\n').to_string();
        let dnl = format!("{nl}{nl}");
        vocab.insert("foo".to_owned(), json!(256)); // direct vocab token with NO merge rule (tests ignore_merges)
        vocab.insert(dnl.clone(), json!(257));
        root["model"]["vocab"] = Value::Object(vocab);
        root["model"]["merges"] = json!([format!("{nl} {nl}")]);
        root["model"]["ignore_merges"] = json!(true);
        root["normalizer"] = Value::Null;

        let added = root["added_tokens"].as_array_mut().unwrap();
        for (offset, row) in added.iter_mut().enumerate() {
            row["id"] = json!(258 + offset);
            row["special"] = json!(true);
        }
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
        config["tokenizer_class"] = json!("TokenizersBackend");
        config["added_tokens_decoder"] = Value::Object(config_rows);
        config["model_input_names"] = json!(["input_ids", "attention_mask"]);
        config["response_template"] = json!({"start_anchor": "<|im_start|>assistant\n"});
        config["additional_special_tokens"] = json!([
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>"
        ]);
        config.as_object_mut().unwrap().remove("chat_template");
        (root, config)
    }

    fn decode_prompt_verbatim(detok: &NativeByteLevelDetokenizer, ids: &[i64]) -> String {
        let ids_i32: Vec<i32> = ids.iter().map(|&id| i32::try_from(id).unwrap()).collect();
        detok.decode_ids(&ids_i32, false).unwrap()
    }

    #[test]
    fn qwen4_template_sha256_and_pipeline_detection() {
        let hex: String = QWEN4_TEMPLATE_SHA256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
        );
        assert_eq!(
            ChatTemplateKind::detect_digest(&QWEN4_TEMPLATE_SHA256),
            Some(ChatTemplateKind::Qwen4)
        );
        assert_eq!(
            ChatTemplateKind::detect_digest(&QWEN_TEMPLATE_SHA256),
            Some(ChatTemplateKind::Qwen38)
        );
        assert_eq!(ChatTemplateKind::detect("unrecognized template"), None);

        let (root, config) = qwen4_tokenizer_fixture();
        // Qwen4 accepts TokenizersBackend + normalizer:null + ignore_merges:true + extra metadata keys.
        let qwen4 =
            NativeByteLevelTokenizer::from_values_with_template(&root, &config, ChatTemplateKind::Qwen4)
                .unwrap();
        assert_eq!(qwen4.template, ChatTemplateKind::Qwen4);
        // Qwen3.8 keeps its strict pipeline/config validation and rejects Qwen4's settings.
        assert!(
            NativeByteLevelTokenizer::from_values_with_template(
                &root,
                &config,
                ChatTemplateKind::Qwen38,
            )
            .is_err()
        );

        // Verify `ignore_merges: true` emits the direct vocab ID (256) for `foo` without BPE merges.
        let mut cache = PieceCache::new();
        assert_eq!(qwen4.try_encode_raw("foo", &mut cache).unwrap(), vec![256]);
    }

    #[test]
    fn qwen4_native_chat_renders_all_efforts_and_roles_exactly() {
        let (root, config) = qwen4_tokenizer_fixture();
        let qwen4 =
            NativeByteLevelTokenizer::from_values_with_template(&root, &config, ChatTemplateKind::Qwen4)
                .unwrap();
        let detok = NativeByteLevelDetokenizer::from_value(&root).unwrap();
        let mut cache = PieceCache::new();
        let user_hi = vec![message("user", "hi")];

        let cases: &[(Option<Value>, &str, &str)] = &[
            (None, "off", "</think>"),
            (Some(json!({})), "off", "</think>"),
            (Some(json!({"enable_thinking": false})), "off", "</think>"),
            (
                Some(json!({"enable_thinking": false, "reasoning_effort": "off"})),
                "off",
                "</think>",
            ),
            (
                Some(json!({"enable_thinking": null, "reasoning_effort": "off"})),
                "off",
                "</think>",
            ),
            (Some(json!({"enable_thinking": true})), "high", ""),
            (Some(json!({"enable_thinking": null})), "high", ""),
            (
                Some(json!({"enable_thinking": true, "reasoning_effort": "high"})),
                "high",
                "",
            ),
            (
                Some(json!({"enable_thinking": true, "reasoning_effort": "xhigh"})),
                "xhigh",
                "",
            ),
            (
                Some(json!({"enable_thinking": true, "reasoning_effort": "low"})),
                "low",
                "",
            ),
            (
                Some(json!({"enable_thinking": null, "reasoning_effort": "xhigh"})),
                "xhigh",
                "",
            ),
        ];
        for (kwargs, effort, close_think) in cases {
            let ids = qwen4
                .try_encode_chat(&user_hi, &[], kwargs.as_ref(), &mut cache)
                .expect("supported Qwen4 effort must encode natively");
            let rendered = decode_prompt_verbatim(&detok, &ids);
            let expected = format!(
                "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n\
                 <|im_start|>user\nhi<|im_end|>\n\
                 <|im_start|>assistant\n<think>{close_think}"
            );
            assert_eq!(rendered, expected, "kwargs={kwargs:?}");
        }

        // System + developer roles both render as separate `<|im_start|>system` blocks after the
        // effort header, and system/developer/user content is NOT trimmed (matching Jinja line 192).
        let msgs = vec![
            message("system", "sys prompt"),
            message("developer", "dev rules"),
            message("user", "  keep spaces\n"),
        ];
        let ids = qwen4
            .try_encode_chat(
                &msgs,
                &[],
                Some(&json!({"enable_thinking": true, "reasoning_effort": "high"})),
                &mut cache,
            )
            .unwrap();
        assert_eq!(
            decode_prompt_verbatim(&detok, &ids),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nsys prompt<|im_end|>\n\
             <|im_start|>system\ndev rules<|im_end|>\n\
             <|im_start|>user\n  keep spaces\n<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );

        // Leading newline in user content merges with `user\n` into the single `\n\n` token (257).
        let leading_nl = vec![message("user", "\nhi")];
        let ids = qwen4
            .try_encode_chat(&leading_nl, &[], None, &mut cache)
            .unwrap();
        assert!(
            ids.contains(&257),
            "expected merged double-newline token 257 in {ids:?}"
        );
        assert_eq!(
            decode_prompt_verbatim(&detok, &ids),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\n\nhi<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn qwen4_native_chat_respects_preserve_thinking_and_trims_assistant_history() {
        let (root, config) = qwen4_tokenizer_fixture();
        let qwen4 =
            NativeByteLevelTokenizer::from_values_with_template(&root, &config, ChatTemplateKind::Qwen4)
                .unwrap();
        let detok = NativeByteLevelDetokenizer::from_value(&root).unwrap();
        let mut cache = PieceCache::new();

        let mut a1 = message("assistant", "  ans1  ");
        a1.extra
            .insert("reasoning_content".to_owned(), json!("  thought1 \n"));
        let mut a2 = message("assistant", "\nans2\n");
        a2.extra.insert("reasoning".to_owned(), json!(" thought2 "));
        let messages = vec![
            message("user", "q1"),
            a1,
            message("user", "q2"),
            a2,
        ];

        // Default preserve_thinking=true keeps reasoning on ALL assistant turns (no newlines around <think>).
        for kwargs in [
            json!({"enable_thinking": true}),
            json!({"enable_thinking": true, "preserve_thinking": true}),
            json!({"enable_thinking": true, "preserve_thinking": null}),
        ] {
            let ids = qwen4
                .try_encode_chat(&messages, &[], Some(&kwargs), &mut cache)
                .unwrap();
            assert_eq!(
                decode_prompt_verbatim(&detok, &ids),
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
                 <|im_start|>user\nq1<|im_end|>\n\
                 <|im_start|>assistant\n<think>thought1</think>ans1<|im_end|>\n\
                 <|im_start|>user\nq2<|im_end|>\n\
                 <|im_start|>assistant\n<think>thought2</think>ans2<|im_end|>\n\
                 <|im_start|>assistant\n<think>",
                "kwargs={kwargs:?}"
            );
        }

        // preserve_thinking=false drops reasoning on assistant turns BEFORE the last user turn,
        // while keeping reasoning on assistant turns AFTER the last user turn.
        let ids = qwen4
            .try_encode_chat(
                &messages,
                &[],
                Some(&json!({"enable_thinking": true, "preserve_thinking": false})),
                &mut cache,
            )
            .unwrap();
        assert_eq!(
            decode_prompt_verbatim(&detok, &ids),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\nq1<|im_end|>\n\
             <|im_start|>assistant\n<think></think>ans1<|im_end|>\n\
             <|im_start|>user\nq2<|im_end|>\n\
             <|im_start|>assistant\n<think>thought2</think>ans2<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn qwen4_native_chat_falls_back_cleanly_on_tools_tool_calls_media_and_conflicts() {
        let (root, config) = qwen4_tokenizer_fixture();
        let qwen4 =
            NativeByteLevelTokenizer::from_values_with_template(&root, &config, ChatTemplateKind::Qwen4)
                .unwrap();
        let mut cache = PieceCache::new();
        let hi = vec![message("user", "hi")];

        // Non-empty tools -> fallback.
        let tool = json!({"type": "function", "function": {"name": "ls"}});
        assert!(
            qwen4
                .try_encode_chat(&hi, &[tool], Some(&json!({"enable_thinking": true})), &mut cache)
                .is_none()
        );

        // Non-ASCII UTF-8 (accented Latin, CJK, emoji, UTF-8 reasoning) encodes natively!
        let mut utf8_reasoning = message("assistant", "ok");
        utf8_reasoning
            .extra
            .insert("reasoning_content".to_owned(), json!("caf\u{e9}"));
        for msgs in [
            vec![message("user", "Z\u{fc}rich, Krak\u{f3}w, M\u{e1}laga \u{2014} caf\u{e9} na\u{ef}ve r\u{e9}sum\u{e9}.")],
            vec![message("user", "hi"), utf8_reasoning],
        ] {
            assert!(
                qwen4
                    .try_encode_chat(&msgs, &[], Some(&json!({"enable_thinking": true})), &mut cache)
                    .is_some(),
                "expected native UTF-8 encoding for {msgs:?}"
            );
        }

        // Assistant tool_calls, tool role, media/native_fallback, unknown role, empty messages,
        // and added-token seams -> fallback.
        let mut with_tool_calls = message("assistant", "");
        with_tool_calls.extra.insert(
            "tool_calls".to_owned(),
            json!([{"id": "1", "function": {"name": "ls", "arguments": {}}}]),
        );
        let mut with_media = message("user", "look");
        with_media.native_fallback = true;
        let mut bad_reasoning = message("assistant", "ok");
        bad_reasoning
            .extra
            .insert("reasoning_content".to_owned(), json!("has <think> tag"));

        for msgs in [
            vec![],
            vec![message("user", "hi"), with_tool_calls],
            vec![message("user", "hi"), message("tool", "output")],
            vec![with_media],
            vec![message("custom", "hi")],
            vec![message("user", "use <think> tag")],
            vec![message("user", "edge<thi")],
            vec![message("user", "/think>edge")],
            vec![message("user", "hi"), bad_reasoning],
        ] {
            assert!(
                qwen4
                    .try_encode_chat(&msgs, &[], Some(&json!({"enable_thinking": true})), &mut cache)
                    .is_none(),
                "expected fallback for {msgs:?}"
            );
        }

        // Conflicting or invalid chat_template_kwargs -> fallback so Python raises the exact error.
        for bad_kwargs in [
            json!({"enable_thinking": true, "reasoning_effort": "off"}),
            json!({"enable_thinking": false, "reasoning_effort": "high"}),
            json!({"enable_thinking": true, "reasoning_effort": "medium"}),
            json!({"enable_thinking": true, "unknown_key": 1}),
            json!({"preserve_thinking": "yes"}),
            json!("not-an-object"),
        ] {
            assert!(
                qwen4
                    .try_encode_chat(&hi, &[], Some(&bad_kwargs), &mut cache)
                    .is_none(),
                "expected fallback for kwargs={bad_kwargs:?}"
            );
        }
    }
}
