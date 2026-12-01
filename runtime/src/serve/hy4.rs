//! Text serving for tencent/Hy4-flash at d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959.

use std::{fmt::Write as _, fs, path::Path, sync::Arc};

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

/// Clones share the immutable BPE and compiled checkpoint template.
#[derive(Clone)]
pub struct Hy4Tokenizer(Arc<Model>);

struct Model {
    bpe: HfTokenizer,
    vocab_size: usize,
    template: Environment<'static>,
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
        Ok(Self(Arc::new(Model {
            bpe,
            template,
            vocab_size,
        })))
    }

    pub fn encode_raw(&self, text: &str) -> Result<Vec<i64>, TokenizerError> {
        encode(&self.0.bpe, text)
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
