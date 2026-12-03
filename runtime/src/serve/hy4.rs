//! Text serving for tencent/Hy4-flash at d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959.

use std::{
    collections::HashSet,
    fmt::Write as _,
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

use minijinja::{Environment, Error, ErrorKind, value::Kwargs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::{
    Model as _, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer as HfTokenizer,
};

use super::openai::Message;
use super::tokenizer::{Tokenizer, TokenizerError, push_escaped_marked_text};

pub(super) struct Marker {
    pub id: i32,
    pub raw: &'static str,
    pub marked: &'static str,
}

macro_rules! marker {
    ($id:literal, $name:literal) => {
        Marker {
            id: $id,
            raw: concat!("<", $name, ":opensource>"),
            marked: concat!("\u{fdd1}", $name, ":opensource>"),
        }
    };
}

pub(super) const THINK: Marker = marker!(120029, "think");
pub(super) const THINK_END: Marker = marker!(120030, "/think");
pub(super) const CALL: Marker = marker!(120033, "tool_call");
pub(super) const CALL_END: Marker = marker!(120034, "/tool_call");
pub(super) const CALLS: Marker = marker!(120035, "tool_calls");
pub(super) const CALLS_END: Marker = marker!(120036, "/tool_calls");
pub(super) const KEY: Marker = marker!(120040, "arg_key");
pub(super) const KEY_END: Marker = marker!(120041, "/arg_key");
pub(super) const VALUE: Marker = marker!(120042, "arg_value");
pub(super) const VALUE_END: Marker = marker!(120043, "/arg_value");

const REPLY_MARKERS: &[Marker] = &[
    THINK, THINK_END, CALL, CALL_END, CALLS, CALLS_END, KEY, KEY_END, VALUE, VALUE_END,
];

const MIN_CACHE_BYTES: usize = 256;
const MIN_PREFIX_BYTES: usize = 256;
const MAX_CACHE_ENTRIES: usize = 8;
const MAX_ENTRY_BYTES: usize = 1024 * 1024;
const MAX_TOTAL_CACHE_BYTES: usize = 4 * 1024 * 1024;

struct CachedPrompt {
    text: String,
    ids: Vec<i64>,
    starts: Vec<usize>,
    ends: Vec<usize>,
}

#[derive(Default)]
struct PromptPrefixCache {
    entries: Vec<CachedPrompt>,
    total_bytes: usize,
}

struct PrefixCacheConfig {
    enabled: bool,
    added_ids: HashSet<i64>,
    max_added_bytes: usize,
}

struct PrefixCandidate {
    cut_tok: usize,
    cut: usize,
    left_tok: Option<usize>,
    left_start: usize,
    expected_window_ids: Vec<i64>,
    prefix_ids: Vec<i64>,
    prefix_starts: Vec<usize>,
    prefix_ends: Vec<usize>,
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
}

fn normalizer_is_noop(bpe: &HfTokenizer) -> bool {
    let Some(norm) = bpe.get_normalizer() else {
        return true;
    };
    match serde_json::to_value(norm) {
        Ok(Value::Null) => true,
        Ok(Value::Object(map)) => {
            map.get("type").and_then(Value::as_str) == Some("Sequence")
                && map
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
        }
        _ => false,
    }
}

fn build_prefix_cache_config(bpe: &HfTokenizer) -> PrefixCacheConfig {
    let mut added_ids = HashSet::new();
    let mut max_added_bytes = 1usize;
    let mut added_safe = true;
    for (&id, tok) in bpe.get_added_vocabulary().get_added_tokens_decoder() {
        if tok.lstrip || tok.rstrip || tok.single_word || tok.normalized {
            added_safe = false;
            break;
        }
        added_ids.insert(i64::from(id));
        max_added_bytes = max_added_bytes.max(tok.content.len());
    }
    let enabled = !env_flag("HY4_DISABLE_W15_TOKENIZER_CACHE")
        && added_safe
        && bpe.get_padding().is_none()
        && bpe.get_truncation().is_none()
        && normalizer_is_noop(bpe);
    PrefixCacheConfig {
        enabled,
        added_ids,
        max_added_bytes,
    }
}

fn lcp_bytes(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0usize;
    while i + 64 <= len && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}

fn next_char_boundary(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn is_clean_text_boundary(bytes: &[u8], cut: usize) -> bool {
    if cut == 0 || cut >= bytes.len() {
        return false;
    }
    let prev = bytes[cut - 1];
    let next = bytes[cut];
    if prev == b'\n' {
        next != b'\n' && next != b'\r' && !next.is_ascii_whitespace()
    } else {
        prev == b' ' && next.is_ascii_alphabetic()
    }
}

impl PromptPrefixCache {
    fn lookup_exact(&mut self, text: &str) -> Option<Vec<i64>> {
        let pos = self.entries.iter().position(|e| e.text == text)?;
        let last = self.entries.len() - 1;
        if pos != last {
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
        }
        Some(self.entries.last().unwrap().ids.clone())
    }

    fn plan_prefix(&self, text: &str, cfg: &PrefixCacheConfig) -> Option<PrefixCandidate> {
        let text_bytes = text.as_bytes();
        let (best_idx, lcp) = self
            .entries
            .iter()
            .enumerate()
            .map(|(idx, e)| (idx, lcp_bytes(e.text.as_bytes(), text_bytes)))
            .max_by_key(|&(_, n)| n)?;
        if lcp < MIN_PREFIX_BYTES {
            return None;
        }
        let entry = &self.entries[best_idx];
        let limit = lcp.saturating_sub(cfg.max_added_bytes);
        if limit < MIN_PREFIX_BYTES {
            return None;
        }
        let hi_tok = entry.ends.partition_point(|&e| e <= limit);
        if hi_tok == 0 {
            return None;
        }

        // Case 1: Deepest added-token boundary (zero BPE verification needed).
        let mut added_cut: Option<(usize, usize)> = None;
        for k in (1..=hi_tok).rev() {
            if cfg.added_ids.contains(&entry.ids[k - 1]) {
                let cut = entry.ends[k - 1];
                if cut >= MIN_PREFIX_BYTES
                    && cut < text.len()
                    && text.is_char_boundary(cut)
                    && entry.starts.get(k).copied().unwrap_or(cut) == cut
                {
                    added_cut = Some((k, cut));
                    break;
                }
            }
        }
        let min_plain_cut = added_cut.map_or(MIN_PREFIX_BYTES, |(_, c)| c);

        // Case 2: Deepest plain-text boundary strictly deeper than any added-token cut.
        let mut checked = 0usize;
        for k in (1..=hi_tok).rev() {
            let cut = entry.ends[k - 1];
            if cut <= min_plain_cut {
                break;
            }
            if cut >= text.len()
                || !text.is_char_boundary(cut)
                || entry.starts.get(k) != Some(&cut)
                || cfg.added_ids.contains(&entry.ids[k - 1])
                || !is_clean_text_boundary(text_bytes, cut)
            {
                continue;
            }
            checked += 1;
            if checked > 16 {
                break;
            }
            // Locate a non-added anchor token `left_tok < k` ~32..256 bytes before `cut`.
            let mut left_choice = None;
            for l in (0..k).rev() {
                if cfg.added_ids.contains(&entry.ids[l]) {
                    break;
                }
                let start = entry.starts[l];
                let dist = cut.saturating_sub(start);
                if dist > 256 {
                    break;
                }
                if dist >= 32
                    && text.is_char_boundary(start)
                    && (start == 0
                        || (l > 0 && cfg.added_ids.contains(&entry.ids[l - 1]))
                        || is_clean_text_boundary(text_bytes, start))
                {
                    left_choice = Some((l, start));
                    break;
                }
            }
            if let Some((left_tok, left_start)) = left_choice {
                return Some(PrefixCandidate {
                    cut_tok: k,
                    cut,
                    left_tok: Some(left_tok),
                    left_start,
                    expected_window_ids: entry.ids[left_tok..k].to_vec(),
                    prefix_ids: entry.ids[..k].to_vec(),
                    prefix_starts: entry.starts[..k].to_vec(),
                    prefix_ends: entry.ends[..k].to_vec(),
                });
            }
        }

        added_cut.map(|(k, cut)| PrefixCandidate {
            cut_tok: k,
            cut,
            left_tok: None,
            left_start: 0,
            expected_window_ids: Vec::new(),
            prefix_ids: entry.ids[..k].to_vec(),
            prefix_starts: entry.starts[..k].to_vec(),
            prefix_ends: entry.ends[..k].to_vec(),
        })
    }

    fn insert(&mut self, entry: CachedPrompt) {
        let len = entry.text.len();
        if len < MIN_CACHE_BYTES || len > MAX_ENTRY_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.text == entry.text) {
            let old = self.entries.remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.text.len());
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_CACHE_ENTRIES
                || self.total_bytes + len > MAX_TOTAL_CACHE_BYTES)
        {
            let evicted = self.entries.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(evicted.text.len());
        }
        self.total_bytes += len;
        self.entries.push(entry);
    }
}

/// Clones share the immutable BPE, compiled checkpoint template, and bounded prefix cache.
#[derive(Clone)]
pub struct Hy4Tokenizer(Arc<Model>);

struct Model {
    bpe: HfTokenizer,
    vocab_size: usize,
    template: Environment<'static>,
    prefix_cfg: PrefixCacheConfig,
    cache: Mutex<PromptPrefixCache>,
}

fn pinned(dir: &Path, file: &str, sha256: &str) -> Result<Vec<u8>, String> {
    let _time = crate::hy4_startup::span("tokenizer_file_read_sha");
    let path = dir.join(file);
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != sha256 {
        return Err(format!(
            "{} differs from pinned tencent/Hy4-flash d88c9df",
            path.display()
        ));
    }
    crate::hy4_startup::verified("tokenizer_read_sha", &path, bytes.len() as u64);
    Ok(bytes)
}

/// Transformers' tojson(ensure_ascii=False) uses Python json.dumps separators,
/// insertion order, and signed, two-digit exponents.
pub(super) fn python_json(value: &Value) -> String {
    fn write_value(out: &mut String, value: &Value) {
        match value {
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    write_value(out, item);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (key, item)) in map.iter().enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(key).unwrap());
                    out.push_str(": ");
                    write_value(out, item);
                }
                out.push('}');
            }
            Value::Number(n) if n.is_f64() => {
                // serde_json rounds shortest-decimal ties to even, like CPython.
                let shortest = n.to_string();
                if let Some((mantissa, exp)) = shortest.split_once('e') {
                    let exp: i32 = exp.parse().expect("Rust formatted the exponent");
                    write!(out, "{mantissa}e{exp:+03}").unwrap();
                } else if let Some(digits) = shortest.trim_start_matches('-').strip_prefix("0.0000")
                {
                    // serde_json prints exponent -5 in fixed point. Python
                    // switches to scientific notation at that exponent.
                    if shortest.starts_with('-') {
                        out.push('-');
                    }
                    out.push_str(&digits[..1]);
                    if digits.len() > 1 {
                        out.push('.');
                        out.push_str(&digits[1..]);
                    }
                    out.push_str("e-05");
                } else {
                    out.push_str(&shortest);
                }
            }
            scalar => write!(out, "{scalar}").unwrap(),
        }
    }
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

fn chat_environment(source: String) -> Result<Environment<'static>, String> {
    let mut env = Environment::new();
    env.set_lstrip_blocks(true);
    env.set_trim_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    env.add_filter(
        "tojson",
        |v: minijinja::Value, kwargs: Kwargs| -> Result<String, Error> {
            let _: Option<bool> = kwargs.get("ensure_ascii")?;
            kwargs.assert_all_used()?;
            let json = serde_json::to_value(v)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(python_json(&json))
        },
    );
    env.add_template_owned("chat", source)
        .map_err(|e| format!("chat_template.jinja: {e}"))?;
    Ok(env)
}

fn encode(bpe: &HfTokenizer, text: &str) -> Result<Vec<i64>, TokenizerError> {
    let encoding = bpe
        .encode_fast(text, false)
        .map_err(|e| TokenizerError::helper(e.to_string()))?;
    Ok(encoding.get_ids().iter().copied().map(i64::from).collect())
}

fn encode_with_offsets(
    bpe: &HfTokenizer,
    text: &str,
) -> Result<(Vec<i64>, Vec<usize>, Vec<usize>), TokenizerError> {
    let encoding = bpe
        .encode(text, false)
        .map_err(|e| TokenizerError::helper(e.to_string()))?;
    let ids: Vec<i64> = encoding.get_ids().iter().copied().map(i64::from).collect();
    let offsets = encoding.get_offsets();
    let mut starts = Vec::with_capacity(offsets.len());
    let mut ends = Vec::with_capacity(offsets.len());
    for &(s, e) in offsets {
        starts.push(s);
        ends.push(e);
    }
    Ok((ids, starts, ends))
}

fn plain_ids(bpe: &HfTokenizer, text: &str) -> tokenizers::Result<Vec<i64>> {
    // The pinned normalizer is empty. Run the same pre-tokenizer and BPE
    // without matching added tokens, as required by the token_ids contract.
    let mut split = PreTokenizedString::from(text);
    bpe.get_pre_tokenizer()
        .expect("verified Hy4 pre-tokenizer")
        .pre_tokenize(&mut split)?;
    split.tokenize(|s| bpe.get_model().tokenize(s.get()))?;
    let enc = split.into_encoding(None, 0, OffsetType::None)?;
    Ok(enc.get_ids().iter().copied().map(i64::from).collect())
}

impl Hy4Tokenizer {
    pub fn load(dir: &Path) -> Result<Self, String> {
        pinned(
            dir,
            "tokenizer_config.json",
            "99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc",
        )?;
        let bytes = pinned(
            dir,
            "tokenizer.json",
            "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83",
        )?;
        let bpe = HfTokenizer::from_bytes(bytes).map_err(|e| format!("tokenizer.json: {e}"))?;
        let template = pinned(
            dir,
            "chat_template.jinja",
            "63ddd5de294df36f10c8f2c8e5f7b2a9dc2011c8481335422f04554256aee4ad",
        )?;
        let template = chat_environment(String::from_utf8(template).map_err(|e| e.to_string())?)?;
        let vocab_size = bpe.get_vocab_size(true);
        let prefix_cfg = build_prefix_cache_config(&bpe);
        Ok(Self(Arc::new(Model {
            bpe,
            template,
            vocab_size,
            prefix_cfg,
            cache: Mutex::new(PromptPrefixCache::default()),
        })))
    }

    pub fn encode_raw(&self, text: &str) -> Result<Vec<i64>, TokenizerError> {
        let cfg = &self.0.prefix_cfg;
        if !cfg.enabled || text.len() < MIN_CACHE_BYTES || text.len() > MAX_ENTRY_BYTES {
            return encode(&self.0.bpe, text);
        }
        let plan = {
            let mut guard = self.0.cache.lock().unwrap();
            if let Some(ids) = guard.lookup_exact(text) {
                return Ok(ids);
            }
            guard.plan_prefix(text, cfg)
        };
        if let Some(mut cand) = plan {
            let verified = if cand.left_tok.is_some() {
                let right_end =
                    next_char_boundary(text, (cand.cut + cfg.max_added_bytes.max(64)).min(text.len()));
                let win_left = encode(&self.0.bpe, &text[cand.left_start..cand.cut])?;
                if win_left == cand.expected_window_ids {
                    let win_right = encode(&self.0.bpe, &text[cand.cut..right_end])?;
                    let win_combined = encode(&self.0.bpe, &text[cand.left_start..right_end])?;
                    win_combined.len() == win_left.len() + win_right.len()
                        && win_combined[..win_left.len()] == win_left[..]
                        && win_combined[win_left.len()..] == win_right[..]
                } else {
                    false
                }
            } else {
                true
            };
            if verified {
                let (tail_ids, tail_starts, tail_ends) =
                    encode_with_offsets(&self.0.bpe, &text[cand.cut..])?;
                debug_assert_eq!(cand.prefix_ids.len(), cand.cut_tok);
                cand.prefix_ids.extend_from_slice(&tail_ids);
                cand.prefix_starts
                    .extend(tail_starts.into_iter().map(|s| s + cand.cut));
                cand.prefix_ends
                    .extend(tail_ends.into_iter().map(|e| e + cand.cut));
                let out = cand.prefix_ids.clone();
                let mut guard = self.0.cache.lock().unwrap();
                guard.insert(CachedPrompt {
                    text: text.to_owned(),
                    ids: cand.prefix_ids,
                    starts: cand.prefix_starts,
                    ends: cand.prefix_ends,
                });
                return Ok(out);
            }
        }
        let (ids, starts, ends) = encode_with_offsets(&self.0.bpe, text)?;
        let out = ids.clone();
        let mut guard = self.0.cache.lock().unwrap();
        guard.insert(CachedPrompt {
            text: text.to_owned(),
            ids,
            starts,
            ends,
        });
        Ok(out)
    }

    fn checked_id(&self, id: i32) -> Result<u32, TokenizerError> {
        u32::try_from(id)
            .ok()
            .filter(|id| (*id as usize) < self.0.vocab_size)
            .ok_or_else(|| TokenizerError::helper(format!("unknown Hy4 token ID {id}")))
    }

    /// Decode the checkpoint text, optionally retaining BOS, EOS and other
    /// special tokens. The serving trait additionally marks structural tokens.
    pub fn decode_ids(
        &self,
        ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<String, TokenizerError> {
        let raw = ids
            .iter()
            .map(|&id| self.checked_id(id))
            .collect::<Result<Vec<_>, _>>()?;
        self.0
            .bpe
            .decode(&raw, skip_special_tokens)
            .map_err(|e| TokenizerError::helper(e.to_string()))
    }

    pub fn render_chat(
        &self,
        messages: &[Message],
        tools: &[Value],
        kwargs: Option<&Value>,
    ) -> Result<String, TokenizerError> {
        let mut context = match kwargs {
            None | Some(Value::Null) => json!({}),
            Some(v @ Value::Object(_)) => v.clone(),
            _ => {
                return Err(TokenizerError::helper(
                    "chat_template_kwargs must be an object",
                ));
            }
        };
        context["messages"] = messages
            .iter()
            .map(Message::to_json)
            .collect::<Vec<_>>()
            .into();
        context["tools"] = tools.into();
        context["add_generation_prompt"] = true.into();
        self.0
            .template
            .get_template("chat")
            .and_then(|t| t.render(context))
            .map_err(|e| TokenizerError::helper(format!("Hy4 chat template: {e}")))
    }
}

impl Tokenizer for Hy4Tokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        self.encode_raw(&self.render_chat(messages, tools, kwargs)?)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        let bpe = &self.0.bpe;
        let mut out = String::new();
        let mut run = Vec::with_capacity(ids.len());
        let flush = |out: &mut String, run: &mut Vec<u32>| -> Result<(), TokenizerError> {
            if !run.is_empty() {
                let text = bpe
                    .decode(run, true)
                    .map_err(|e| TokenizerError::helper(e.to_string()))?;
                push_escaped_marked_text(out, &text);
                run.clear();
            }
            Ok(())
        };
        for &id in ids {
            if let Some(marker) = REPLY_MARKERS.iter().find(|m| m.id == id) {
                flush(&mut out, &mut run)?;
                out.push_str(marker.marked);
            } else {
                run.push(self.checked_id(id)?);
            }
        }
        flush(&mut out, &mut run)?;
        Ok(out)
    }

    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let bpe = &self.0.bpe;
        let id = bpe
            .get_added_vocabulary()
            .get_vocab()
            .get(added)
            .copied()
            .map(i64::from);
        let ids = plain
            .iter()
            .map(|text| plain_ids(bpe, text))
            .collect::<tokenizers::Result<_>>()
            .map_err(|e| TokenizerError::helper(e.to_string()))?;
        Ok((id, ids))
    }

    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        let mut ids: Vec<_> = self
            .0
            .bpe
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .iter()
            .filter_map(|(&id, t)| t.special.then_some(i64::from(id)))
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;
    use tokenizers::AddedToken;

    fn test_tokenizer() -> Hy4Tokenizer {
        // Build a real ByteLevel BPE + Regex Split tokenizer with special added tokens
        // mirroring Hy4's structure (empty normalizer, regex pre-tokenizer, ByteLevel BPE).
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        // Include ByteLevel printable alphabet bytes so every UTF-8 byte maps cleanly.
        let mut bs: Vec<u32> = (33..=126)
            .chain(161..=172)
            .chain(174..=255)
            .collect();
        let mut cs = bs.clone();
        let mut n = 0u32;
        for b in 0u32..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for c in cs {
            let s = char::from_u32(c).unwrap().to_string();
            vocab.insert(s, json!(next_id));
            next_id += 1;
        }
        let extra = [
            "Ġthe", "Ġand", "Ġof", "Ġto", "Ġin", "Ġis", "Ġfor", "Ġa", "ĠQuestion", "ĠAnswer",
            "Section", "Paragraph", "Ġtoken", "Ġcache", "Ġprefix", "123", "456", "789", "ĊĊ",
        ];
        let mut merges = Vec::new();
        for tok in extra {
            let chars: Vec<String> = tok.chars().map(|c| c.to_string()).collect();
            let mut cur = chars[0].clone();
            for ch in &chars[1..] {
                let merged = format!("{cur}{ch}");
                if !vocab.contains_key(&merged) {
                    merges.push(json!([cur, ch]));
                    vocab.insert(merged.clone(), json!(next_id));
                    next_id += 1;
                }
                cur = merged;
            }
        }
        let spec = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        let mut bpe = HfTokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).unwrap();
        bpe.add_special_tokens([
            AddedToken::from("<|hy_bos|>", true),
            AddedToken::from("<|hy_user|>", true),
            AddedToken::from("<|hy_assistant|>", true),
            AddedToken::from("<think:opensource>", true),
        ])
        .unwrap();
        let vocab_size = bpe.get_vocab_size(true);
        let prefix_cfg = build_prefix_cache_config(&bpe);
        assert!(prefix_cfg.enabled);
        Hy4Tokenizer(Arc::new(Model {
            bpe,
            vocab_size,
            template: Environment::new(),
            prefix_cfg,
            cache: Mutex::new(PromptPrefixCache::default()),
        }))
    }

    #[test]
    fn prefix_cache_matches_uncached_bpe_across_single_doc_multiturn_utf8_and_eviction() {
        let tok = test_tokenizer();
        let mut doc = String::from("<|hy_bos|><|hy_user|>Shared system context.\n");
        for i in 0..120 {
            let _ = writeln!(
                doc,
                "Section {i}: Paragraph of the shared prefix cache document with numbers 123456789 and UTF-8 中文🚀."
            );
        }

        // 1. Cold prompt (~12 KB).
        let p1 = format!("{doc}\nQuestion 1: What is the prefix cache?\n<|hy_assistant|><think:opensource>\n");
        let ids1 = tok.encode_raw(&p1).unwrap();
        let ref1 = encode(&tok.0.bpe, &p1).unwrap();
        assert_eq!(ids1, ref1);

        // 2. Exact match cache hit.
        assert_eq!(tok.encode_raw(&p1).unwrap(), ref1);

        // 3. Single-message warm prefix (differing suffix inside same user message, NO added token near cut).
        let p2 = format!("{doc}\nQuestion 2: Summarize section 99 in detail.\n<|hy_assistant|><think:opensource>\n");
        {
            let guard = tok.0.cache.lock().unwrap();
            let cand = guard
                .plan_prefix(&p2, &tok.0.prefix_cfg)
                .expect("expected deep plain-text prefix hit");
            assert!(
                cand.cut > doc.len() - 512,
                "expected deep cut near end of shared doc, got {} vs {}",
                cand.cut,
                doc.len()
            );
            assert!(cand.left_tok.is_some());
        }
        let ids2 = tok.encode_raw(&p2).unwrap();
        let ref2 = encode(&tok.0.bpe, &p2).unwrap();
        assert_eq!(ids2, ref2);

        // 4. Multi-turn advancing prompt ending at added token + adversarial digit/whitespace/UTF-8 tails.
        let p3 = format!("{p2}Answer 2: Done.<|hy_user|>111111111111   \n\n中文测试<|hy_assistant|><think:opensource>\n");
        let ids3 = tok.encode_raw(&p3).unwrap();
        let ref3 = encode(&tok.0.bpe, &p3).unwrap();
        assert_eq!(ids3, ref3);

        // 5. LRU eviction stays bounded at MAX_CACHE_ENTRIES.
        for k in 0..12 {
            let pk = format!("{doc}\nQuestion extra {k}: Testing bounded eviction.\n<|hy_assistant|>");
            assert_eq!(tok.encode_raw(&pk).unwrap(), encode(&tok.0.bpe, &pk).unwrap());
        }
        let guard = tok.0.cache.lock().unwrap();
        assert!(guard.entries.len() <= MAX_CACHE_ENTRIES);
        assert!(guard.total_bytes <= MAX_TOTAL_CACHE_BYTES);
    }
}
