//! Reasoning in generated text (pure, no I/O). With thinking on, the
//! Qwen template ends the prompt with `<think>\n`, so the reply is
//!
//! ```text
//! REASONING
//! </think>
//!
//! ANSWER
//! ```
//!
//! [`ThinkSplit`] separates the two in text that arrives in pieces and
//! [`ReplyStream`] puts it in front of the tool-call parser, which then
//! reads the answer only.
//!
//! The tag is the `</think>` token, which the tokenizer's decode writes
//! marked ([`MARK`](super::tokenizer::MARK)). `</think>` written as
//! plain text (a quoted template, this file) is text on either side.
//! Hy4 uses suffixed delimiters and retains the newlines on both sides.

use serde_json::Value;

use super::hy4_reply;
use super::tokenizer::unmark;
use super::tool_calls::{Piece, ToolCall, ToolCallStream};

/// Wire format of generated replies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplyFormat {
    #[default]
    Qwen,
    Hy4,
}

/// The `</think>` token as decoded.
pub const CLOSE: &str = "\u{fdd1}/think>";

/// The tokenizer ID for `</think>`, used by `--thinking-budget`.
pub fn close_id(tokenizer: &mut dyn super::tokenizer::Tokenizer) -> Result<i32, String> {
    let (close, _) = tokenizer
        .token_ids("</think>", &[])
        .map_err(|error| error.to_string())?;
    if let Some(id) = close.and_then(|id| i32::try_from(id).ok()) {
        return Ok(id);
    }
    Err("the tokenizer has no </think> token".to_owned())
}

/// Splits a thinking reply at its first `</think>` token. Both sides
/// come out as decoded, marks included. The newline the
/// template puts before the tag and the two after it belong to neither
/// side; the model's own blank lines do. Text that could still become
/// that newline and tag is held until it is known not to. A reply that
/// never closes is reasoning throughout.
#[derive(Default)]
pub struct ThinkSplit {
    held: String,
    /// `Some` once the tag was seen: how many of the template's two
    /// newlines after it may still be dropped.
    framing: Option<u8>,
}

impl ThinkSplit {
    /// The new (reasoning, answer) text.
    pub fn push(&mut self, text: &str) -> (String, String) {
        let mut reasoning = String::new();
        let mut answer = match self.framing {
            Some(_) => text.to_owned(),
            None => {
                self.held.push_str(text);
                let Some(at) = self.held.find(CLOSE) else {
                    // `get`: the mark is three bytes, not every length is a cut.
                    let partial = (1..CLOSE.len())
                        .rev()
                        .find(|len| {
                            CLOSE
                                .get(..*len)
                                .is_some_and(|start| self.held.ends_with(start))
                        })
                        .unwrap_or(0);
                    let mut from = self.held.len() - partial;
                    if self.held[..from].ends_with('\n') {
                        from -= 1;
                    }
                    let rest = self.held.split_off(from);
                    return (std::mem::replace(&mut self.held, rest), String::new());
                };
                let answer = self.held.split_off(at + CLOSE.len());
                self.held.truncate(at);
                reasoning = std::mem::take(&mut self.held);
                if reasoning.ends_with('\n') {
                    reasoning.pop();
                }
                self.framing = Some(2);
                answer
            }
        };
        let framing = self.framing.as_mut().expect("the tag was seen");
        while *framing > 0 && !answer.is_empty() {
            if answer.starts_with('\n') {
                answer.remove(0);
                *framing -= 1;
            } else {
                *framing = 0;
            }
        }
        (reasoning, answer)
    }

    /// The reply ended: whatever is still held is reasoning.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Whether `</think>` was seen.
    pub fn answering(&self) -> bool {
        self.framing.is_some()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Reasoning(String),
    Content(String),
    Call(ToolCall),
}

enum Reasoning {
    Qwen(ThinkSplit),
    Hy4(hy4_reply::Reasoning),
}

enum Calls {
    Qwen(ToolCallStream),
    Hy4(hy4_reply::ToolStream),
}

/// Splits the selected model's reasoning and tool calls into OpenAI fields.
pub struct ReplyStream {
    think: Option<Reasoning>,
    tools: Option<Calls>,
}

impl ReplyStream {
    pub fn new(thinking: bool, tools: Vec<Value>) -> Self {
        Self::with_format(ReplyFormat::Qwen, thinking, tools)
    }

    pub fn with_format(format: ReplyFormat, thinking: bool, tools: Vec<Value>) -> Self {
        Self {
            think: thinking.then(|| match format {
                ReplyFormat::Qwen => Reasoning::Qwen(ThinkSplit::default()),
                ReplyFormat::Hy4 => Reasoning::Hy4(hy4_reply::Reasoning::default()),
            }),
            tools: (!tools.is_empty()).then(|| match format {
                ReplyFormat::Qwen => Calls::Qwen(ToolCallStream::new(tools)),
                ReplyFormat::Hy4 => Calls::Hy4(hy4_reply::ToolStream::new(tools)),
            }),
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        let Self { think, tools } = self;
        let (reasoning, answer) = match think {
            Some(Reasoning::Qwen(think)) => think.push(text),
            Some(Reasoning::Hy4(think)) => think.push(text),
            None => (String::new(), text.to_owned()),
        };
        let mut parts = Vec::new();
        if !reasoning.is_empty() {
            parts.push(Part::Reasoning(unmark(reasoning)));
        }
        match tools {
            Some(tools) => {
                let pieces = match tools {
                    Calls::Qwen(tools) => tools.push(&answer),
                    Calls::Hy4(tools) => tools.push(&answer),
                };
                parts.extend(pieces.into_iter().map(Part::from));
            }
            None if answer.is_empty() => {}
            None => parts.push(Part::Content(unmark(answer))),
        }
        parts
    }

    pub(super) fn complete(&mut self, text: &str) -> Vec<Part> {
        let hy4_thinking = matches!(self.think, Some(Reasoning::Hy4(_)));
        if !hy4_thinking && !matches!(self.tools, Some(Calls::Hy4(_))) {
            let mut parts = self.push(text);
            parts.extend(self.finish());
            return parts;
        }
        let (thought, answer) = if hy4_thinking {
            hy4_reply::complete_reasoning(text)
        } else {
            ("", text)
        };
        let mut out = Vec::new();
        if !thought.is_empty() {
            out.push(Part::Reasoning(unmark(thought.to_owned())));
        }
        if let Some(Calls::Hy4(tools)) = &self.tools {
            out.extend(tools.complete(answer).into_iter().map(Part::from));
        } else if !answer.is_empty() {
            out.push(Part::Content(unmark(answer.to_owned())));
        }
        out
    }

    /// The reply ended: whatever is still held comes out.
    pub fn finish(&mut self) -> Vec<Part> {
        let Self { think, tools } = self;
        let mut parts = Vec::new();
        let reasoning = think.as_mut().map(|think| match think {
            Reasoning::Qwen(think) => think.finish(),
            Reasoning::Hy4(think) => think.finish(),
        });
        if let Some(reasoning) = reasoning.filter(|text| !text.is_empty()) {
            parts.push(Part::Reasoning(unmark(reasoning)));
        }
        if let Some(tools) = tools {
            let pieces = match tools {
                Calls::Qwen(tools) => tools.finish(),
                Calls::Hy4(tools) => tools.finish(),
            };
            parts.extend(pieces.into_iter().map(Part::from));
        }
        parts
    }

    /// Whether new text is answer content.
    pub fn answering(&self) -> bool {
        self.think.as_ref().is_none_or(|think| match think {
            Reasoning::Qwen(think) => think.answering(),
            Reasoning::Hy4(think) => think.answering,
        })
    }
}

impl From<Piece> for Part {
    fn from(piece: Piece) -> Self {
        match piece {
            Piece::Content(text) => Self::Content(text),
            Piece::Call(call) => Self::Call(call),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::openai::PrefixDetokenizer;

    fn split(pushes: &[&str]) -> (String, String) {
        let mut think = ThinkSplit::default();
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for text in pushes {
            let (thought, said) = think.push(text);
            // Nothing is reasoning once the answer began.
            assert!(thought.is_empty() || answer.is_empty(), "{pushes:?}");
            reasoning.push_str(&thought);
            answer.push_str(&said);
        }
        reasoning.push_str(&think.finish());
        (reasoning, answer)
    }

    fn every_split(reply: &str) -> (String, String) {
        let expected = split(&[reply]);
        let bytes = reply.as_bytes();
        let through_detokenizer = |cuts: &[usize]| {
            let mut detok = PrefixDetokenizer::default();
            let mut deltas: Vec<String> = cuts
                .iter()
                .map(|cut| detok.push(&String::from_utf8_lossy(&bytes[..*cut]), false))
                .collect();
            deltas.push(detok.push(reply, true));
            let deltas: Vec<&str> = deltas.iter().map(String::as_str).collect();
            split(&deltas)
        };
        for cut in 0..=bytes.len() {
            assert_eq!(through_detokenizer(&[cut]), expected, "split at byte {cut}");
        }
        let every_byte: Vec<usize> = (0..=bytes.len()).collect();
        assert_eq!(
            through_detokenizer(&every_byte),
            expected,
            "one byte per delta"
        );
        expected
    }

    #[test]
    fn thinking_split_is_independent_of_byte_boundaries() {
        for (reply, thought, content) in [
            (format!("café{CLOSE}answer"), "café", "answer"),
            (format!("\nreason\n{CLOSE}\n\nanswer"), "\nreason", "answer"),
            (format!("{CLOSE}\n\nanswer"), "", "answer"),
            (
                "quoted </think> is text 😀".into(),
                "quoted </think> is text 😀",
                "",
            ),
            ("unclosed\n".into(), "unclosed\n", ""),
        ] {
            assert_eq!(
                every_split(&reply),
                (thought.to_owned(), content.to_owned()),
                "{reply:?}"
            );
        }
    }
}
