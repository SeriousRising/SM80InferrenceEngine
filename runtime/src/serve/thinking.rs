//! Reasoning in generated text (pure, no I/O). With thinking on, the
//! chat template ends the prompt with `<think>\n`, so the reply is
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

use serde_json::Value;

use super::inkling2::Inkling2ReplyStream;
use super::tokenizer::unmark;
use super::tool_calls::{Piece, ToolCall, ToolCallStream};

/// Wire format of generated replies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplyFormat {
    #[default]
    Qwen,
    Inkling2,
}

/// The `</think>` token as decoded.
pub const CLOSE: &str = "\u{fdd1}/think>";

/// The id of the real thinking-close token as `tokenizer` has it
/// (`--thinking-budget`). For Qwen checkpoints this is `</think>`; for
/// Inkling-2 checkpoints it is `<|end_message|>`. The error names what
/// is missing.
pub fn close_id(tokenizer: &mut dyn super::tokenizer::Tokenizer) -> Result<i32, String> {
    let (close, _) = tokenizer
        .token_ids("</think>", &[])
        .map_err(|error| error.to_string())?;
    if let Some(id) = close.and_then(|id| i32::try_from(id).ok()) {
        return Ok(id);
    }
    if super::inkling2::is_inkling2_tokenizer(tokenizer) {
        return close_id_for(ReplyFormat::Inkling2, tokenizer);
    }
    Err("the tokenizer has no </think> token".to_owned())
}

/// The id of the thinking-open token when a format requires an explicit opener
/// inside the reply before `--thinking-budget` starts counting (Inkling-2 emits
/// `<|content_thinking|>` inside the reply; Qwen already opened `<think>\n` in
/// the prompt, so its open id is `None`).
pub fn open_id_for(
    format: ReplyFormat,
    tokenizer: &mut dyn super::tokenizer::Tokenizer,
) -> Result<Option<i32>, String> {
    match format {
        ReplyFormat::Qwen => Ok(None),
        ReplyFormat::Inkling2 => {
            let (open, _) = tokenizer
                .token_ids(super::inkling2::RAW_CONTENT_THINKING, &[])
                .map_err(|error| error.to_string())?;
            open.and_then(|id| i32::try_from(id).ok())
                .map(Some)
                .ok_or_else(|| {
                    format!(
                        "the tokenizer has no {} token",
                        super::inkling2::RAW_CONTENT_THINKING
                    )
                })
        }
    }
}

/// The id of the thinking-close token for an explicit [`ReplyFormat`].
pub fn close_id_for(
    format: ReplyFormat,
    tokenizer: &mut dyn super::tokenizer::Tokenizer,
) -> Result<i32, String> {
    let token = match format {
        ReplyFormat::Qwen => "</think>",
        ReplyFormat::Inkling2 => super::inkling2::RAW_END_MESSAGE,
    };
    let (close, _) = tokenizer
        .token_ids(token, &[])
        .map_err(|error| error.to_string())?;
    close
        .and_then(|id| i32::try_from(id).ok())
        .ok_or_else(|| format!("the tokenizer has no {token} token"))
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

enum ReplyInner {
    Qwen {
        think: Option<ThinkSplit>,
        tools: Option<ToolCallStream>,
    },
    Inkling2(Inkling2ReplyStream),
}

/// A reply in pieces as what the client is sent: reasoning up to
/// `</think>` for a Qwen thinking request, then content, with the tool
/// calls of a request that declared tools taken out of the content; or
/// typed Inkling-2 blocks when created with [`ReplyFormat::Inkling2`].
/// What comes out is unmarked: a tag token that split nothing is its text.
pub struct ReplyStream {
    inner: ReplyInner,
}

impl ReplyStream {
    pub fn new(thinking: bool, tools: Vec<Value>) -> Self {
        Self::new_with_format(ReplyFormat::Qwen, thinking, tools)
    }

    pub fn new_with_format(format: ReplyFormat, thinking: bool, tools: Vec<Value>) -> Self {
        let inner = match format {
            ReplyFormat::Qwen => ReplyInner::Qwen {
                think: thinking.then(ThinkSplit::default),
                tools: (!tools.is_empty()).then(|| ToolCallStream::new(tools)),
            },
            ReplyFormat::Inkling2 => ReplyInner::Inkling2(Inkling2ReplyStream::new(tools)),
        };
        Self { inner }
    }

    pub fn format(&self) -> ReplyFormat {
        match &self.inner {
            ReplyInner::Qwen { .. } => ReplyFormat::Qwen,
            ReplyInner::Inkling2(_) => ReplyFormat::Inkling2,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        match &mut self.inner {
            ReplyInner::Qwen { think, tools } => {
                let (reasoning, answer) = match think {
                    Some(think) => think.push(text),
                    None => (String::new(), text.to_owned()),
                };
                let mut parts = Vec::new();
                if !reasoning.is_empty() {
                    parts.push(Part::Reasoning(unmark(reasoning)));
                }
                match tools {
                    Some(tools) => parts.extend(tools.push(&answer).into_iter().map(Part::from)),
                    None if answer.is_empty() => {}
                    None => parts.push(Part::Content(unmark(answer))),
                }
                parts
            }
            ReplyInner::Inkling2(stream) => stream.push(text),
        }
    }

    /// The reply ended: whatever is still held comes out.
    pub fn finish(&mut self) -> Vec<Part> {
        match &mut self.inner {
            ReplyInner::Qwen { think, tools } => {
                let mut parts = Vec::new();
                let reasoning = think.as_mut().map(ThinkSplit::finish);
                if let Some(reasoning) = reasoning.filter(|text| !text.is_empty()) {
                    parts.push(Part::Reasoning(unmark(reasoning)));
                }
                if let Some(tools) = tools {
                    parts.extend(tools.finish().into_iter().map(Part::from));
                }
                parts
            }
            ReplyInner::Inkling2(stream) => stream.finish(),
        }
    }

    /// Whether new text is answer: always, unless a thinking reply has
    /// not closed its reasoning yet (or Inkling-2 is currently inside a
    /// `<|content_thinking|>` block).
    pub fn answering(&self) -> bool {
        match &self.inner {
            ReplyInner::Qwen { think, .. } => think.as_ref().is_none_or(ThinkSplit::answering),
            ReplyInner::Inkling2(stream) => stream.answering(),
        }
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
    use serde_json::json;

    use super::*;
    use crate::serve::openai::PrefixDetokenizer;

    /// (reasoning, answer) of a pushed sequence.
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

    /// `split` of the whole text, after checking that the text cut in
    /// two at every byte and delivered a byte at a time gives the same.
    /// Cuts inside a multi-byte character go through the detokenizer
    /// that holds them back in serving.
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

    fn pair(reasoning: &str, answer: &str) -> (String, String) {
        (reasoning.to_owned(), answer.to_owned())
    }

    #[test]
    fn reasoning_then_answer_without_the_template_framing() {
        assert_eq!(
            every_split(&format!("Two plus two.\n{CLOSE}\n\nIt is 4.")),
            pair("Two plus two.", "It is 4.")
        );
    }

    #[test]
    fn only_the_token_splits_and_the_tag_as_plain_text_is_text() {
        // The tag quoted with the template's framing, a cut one, other
        // tag tokens and multi-byte text: all reasoning.
        let reasoning = "\u{fdd1}think> I could \u{fdd1}tool_call>\n<function=f>\n</function>\n\u{fdd1}/tool_call> \
                         but 1 < 2 > 0, </thin is not a tag, the template writes \n</think>\n\n here, né 😀 </";
        let answer = format!("Döne 😀 </think> once, {CLOSE} twice");
        assert_eq!(
            every_split(&format!("{reasoning}\n{CLOSE}\n\n{answer}")),
            pair(reasoning, &answer)
        );
    }

    #[test]
    fn empty_reasoning_gives_only_the_answer() {
        for (before, after) in [("", "\n\n"), ("\n", "\n\n"), ("", "")] {
            let reply = format!("{before}{CLOSE}{after}Hi.");
            assert_eq!(every_split(&reply), pair("", "Hi."), "{reply:?}");
        }
        assert_eq!(every_split(CLOSE), pair("", ""));
        assert_eq!(every_split(&format!("{CLOSE}\n\n")), pair("", ""));
    }

    #[test]
    fn a_reply_that_never_closes_is_all_reasoning() {
        for reply in [
            "Still thinking",
            "ends on a newline\n",
            "the tag as text\n</think>\n\nstill reasoning",
            "cut in the token\n\u{fdd1}/thi",
            "\u{fdd1}tool_call>\n<function=f>\n</function>\n\u{fdd1}/tool_call>",
        ] {
            assert_eq!(every_split(reply), pair(reply, ""), "{reply:?}");
        }
    }

    #[test]
    fn only_the_template_newlines_are_removed() {
        // The model's own blank lines stay, on both sides.
        assert_eq!(
            every_split(&format!("\na\n\nb\n\n\n{CLOSE}\n\n\n\nc\n")),
            pair("\na\n\nb\n\n", "\n\nc\n")
        );
        // Less framing than the template writes: nothing else is taken.
        assert_eq!(every_split(&format!("a{CLOSE}\nb")), pair("a", "b"));
        assert_eq!(every_split(&format!("a {CLOSE} b")), pair("a ", " b"));
        assert_eq!(every_split(&format!("a\n{CLOSE}b\n\n")), pair("a", "b\n\n"));
    }

    #[test]
    fn only_a_newline_that_could_frame_the_token_is_held() {
        let mut think = ThinkSplit::default();
        assert_eq!(think.push("a\n"), pair("a", ""));
        // The tag as plain text, cut across pushes: it cannot become
        // the token, so nothing of it waits.
        assert_eq!(think.push("</thi"), pair("\n</thi", ""));
        assert_eq!(think.push("nk> b\n"), pair("nk> b", ""));
        assert!(!think.answering());
        assert_eq!(think.push(&format!("{CLOSE}\n")), pair("", ""));
        assert!(think.answering());
        assert_eq!(think.push("\nc"), pair("", "c"));
        let again = format!("\n{CLOSE}\n");
        assert_eq!(think.push(&again), pair("", &again));
        assert_eq!(think.finish(), "");
        // A cut token (no decode writes one) waits until it is known
        // not to be the tag.
        let mut think = ThinkSplit::default();
        assert_eq!(think.push("a\n\u{fdd1}/thi"), pair("a", ""));
        assert_eq!(think.push("ck> b"), pair("\n\u{fdd1}/thick> b", ""));
    }

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"s": {"type": "string"}}}}}),
        ]
    }

    /// A block between its two tokens, and the same block as text.
    const CALL: &str = "\u{fdd1}tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n</function>\n\u{fdd1}/tool_call>";
    const CALL_TEXT: &str =
        "<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n</function>\n</tool_call>";

    /// (reasoning, content, arguments of each call) of a pushed sequence.
    fn reply(thinking: bool, tools: Vec<Value>, pushes: &[&str]) -> (String, String, Vec<Value>) {
        let mut stream = ReplyStream::new(thinking, tools);
        let mut parts: Vec<Part> = pushes.iter().flat_map(|text| stream.push(text)).collect();
        parts.extend(stream.finish());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for part in parts {
            match part {
                Part::Reasoning(text) => {
                    assert!(content.is_empty() && calls.is_empty(), "{pushes:?}");
                    reasoning.push_str(&text);
                }
                Part::Content(text) => content.push_str(&text),
                Part::Call(call) => calls.push(serde_json::from_str(&call.arguments).unwrap()),
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn a_call_after_the_reasoning_is_returned_and_one_inside_it_is_not() {
        let whole = format!("Maybe {CALL}?\n{CLOSE}\n\nCalling.\n\n{CALL}");
        let expected = (
            format!("Maybe {CALL_TEXT}?"),
            "Calling.\n\n".to_owned(),
            vec![json!({"s": "a"})],
        );
        assert_eq!(reply(true, tools(), &[&whole]), expected);
        for (cut, _) in whole.char_indices() {
            let (head, tail) = whole.split_at(cut);
            assert_eq!(
                reply(true, tools(), &[head, tail]),
                expected,
                "cut at {cut}"
            );
        }
        let characters: Vec<&str> = whole.split_inclusive(|_| true).collect();
        assert_eq!(reply(true, tools(), &characters), expected);
        // A call is the whole answer: no content, as without thinking.
        assert_eq!(
            reply(true, tools(), &[&format!("Go.\n{CLOSE}\n\n{CALL}")]),
            ("Go.".to_owned(), String::new(), vec![json!({"s": "a"})])
        );
        // Never closed: the call was only thought about.
        assert_eq!(
            reply(true, tools(), &[CALL]),
            (CALL_TEXT.to_owned(), String::new(), Vec::new())
        );
        // No tools declared: a block in the answer is content.
        assert_eq!(
            reply(true, Vec::new(), &[&format!("x\n{CLOSE}\n\n{CALL}")]),
            ("x".to_owned(), CALL_TEXT.to_owned(), Vec::new())
        );
    }

    #[test]
    fn tags_quoted_as_plain_text_split_nothing_and_make_no_call() {
        // An agent quoting this format: the closing tag with its framing
        // and a whole block, in the reasoning and again in the answer.
        let quoted = format!("the template writes \n</think>\n\n then {CALL_TEXT}.");
        let whole = format!("So {quoted}\n{CLOSE}\n\nAnswer: {quoted}\n\n{CALL}");
        let expected = (
            format!("So {quoted}"),
            format!("Answer: {quoted}\n\n"),
            vec![json!({"s": "a"})],
        );
        // Whole: the token arrives in the same push as the quoted tags.
        assert_eq!(reply(true, tools(), &[&whole]), expected);
        // Cut anywhere: a quoted tag straddles two pushes.
        for (cut, _) in whole.char_indices() {
            let (head, tail) = whole.split_at(cut);
            assert_eq!(
                reply(true, tools(), &[head, tail]),
                expected,
                "cut at {cut}"
            );
        }
        let characters: Vec<&str> = whole.split_inclusive(|_| true).collect();
        assert_eq!(reply(true, tools(), &characters), expected);
        // Thinking off and no tools: the whole reply is content.
        let quoted_only = format!("{quoted} and {quoted}");
        for (thinking, tools) in [(false, Vec::new()), (false, tools())] {
            assert_eq!(
                reply(thinking, tools, &[&quoted_only]),
                (String::new(), quoted_only.clone(), Vec::new())
            );
        }
        // Thinking on: never closed, so reasoning throughout.
        assert_eq!(
            reply(true, tools(), &[&quoted_only]),
            (quoted_only.clone(), String::new(), Vec::new())
        );
        // A cut token held to the end (no decode writes one) is text too.
        assert_eq!(
            reply(true, tools(), &["cut\n\u{fdd1}/thi"]),
            ("cut\n</thi".to_owned(), String::new(), Vec::new())
        );
    }

    #[test]
    fn tag_tokens_that_split_nothing_and_literal_marks_come_out_as_their_text() {
        // As decoded: a `<think>` token, then a mark and an escape
        // character the model wrote itself, the mark before `/think>`.
        let odd = "\u{fdd1}think> \u{fdd2}1/think> \u{fdd2}2";
        let text = "<think> \u{fdd1}/think> \u{fdd2}";
        let call = CALL.replace("\na\n", &format!("\n{odd}\n"));
        let whole = format!("{odd}\n{CLOSE}\n\n{odd} {CLOSE}{call}");
        let expected = |thinking: bool, tools: bool| {
            let reasoning = if thinking { text } else { "" };
            let before = if thinking {
                String::new()
            } else {
                format!("{text}\n</think>\n\n")
            };
            let call_text = CALL_TEXT.replace("\na\n", &format!("\n{text}\n"));
            let (after, calls) = match tools {
                true => (String::new(), vec![json!({"s": text})]),
                false => (call_text, Vec::new()),
            };
            (
                reasoning.to_owned(),
                format!("{before}{text} </think>{after}"),
                calls,
            )
        };
        // An escape is one decoded character, so no delta cuts it.
        let cuts: Vec<usize> = whole
            .char_indices()
            .map(|(at, _)| at)
            .filter(|at| !whole[..*at].ends_with('\u{fdd2}'))
            .collect();
        for thinking in [true, false] {
            for with_tools in [true, false] {
                let declared = || if with_tools { tools() } else { Vec::new() };
                let expected = expected(thinking, with_tools);
                assert_eq!(reply(thinking, declared(), &[&whole]), expected);
                for cut in &cuts {
                    let (head, tail) = whole.split_at(*cut);
                    assert_eq!(
                        reply(thinking, declared(), &[head, tail]),
                        expected,
                        "thinking {thinking}, tools {with_tools}, cut at {cut}"
                    );
                }
            }
        }
    }

    #[test]
    fn without_thinking_the_closing_token_is_ordinary_text() {
        let text = format!("a\n{CLOSE}\n\nb {CALL}");
        assert_eq!(
            reply(false, Vec::new(), &[&text]),
            (
                String::new(),
                format!("a\n</think>\n\nb {CALL_TEXT}"),
                Vec::new()
            )
        );
        assert_eq!(
            reply(false, tools(), &[&text]),
            (
                String::new(),
                "a\n</think>\n\nb ".to_owned(),
                vec![json!({"s": "a"})]
            )
        );
        assert!(ReplyStream::new(false, Vec::new()).answering());
        assert!(!ReplyStream::new(true, Vec::new()).answering());
    }

    #[test]
    fn generated_replies_split_anywhere_lose_nothing() {
        // The tags as plain text, cut and whole, beside the tokens.
        const FRAGMENTS: [&str; 16] = [
            "word ",
            "1 < 2",
            "\n",
            "\n\n",
            "é😀",
            "<",
            "</",
            "</thi",
            "<think>",
            "</think>",
            "\n</think>\n\n",
            "\u{fdd1}/thi",
            "\u{fdd1}think>",
            "\u{fdd1}/think>",
            "\n\u{fdd1}/think>\n\n",
            "\u{fdd1}tool_call>",
        ];
        let mut seed = 0x5eed_u64;
        let mut below = |limit: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % limit
        };
        let mut closed = 0;
        for _ in 0..400 {
            let mut reply = String::new();
            for _ in 0..=below(8) {
                reply.push_str(FRAGMENTS[below(FRAGMENTS.len())]);
            }
            let whole = split(&[&reply]);
            // What the split must give, from the text as a whole.
            let expected = match reply.split_once(CLOSE) {
                None => pair(&reply, ""),
                Some((reasoning, answer)) => {
                    closed += 1;
                    let answer = answer.strip_prefix('\n').unwrap_or(answer);
                    pair(
                        reasoning.strip_suffix('\n').unwrap_or(reasoning),
                        answer.strip_prefix('\n').unwrap_or(answer),
                    )
                }
            };
            assert_eq!(whole, expected, "{reply:?}");
            for (cut, _) in reply.char_indices() {
                let (head, tail) = reply.split_at(cut);
                assert_eq!(split(&[head, tail]), whole, "{reply:?} cut at {cut}");
            }
            let characters: Vec<&str> = reply.split_inclusive(|_| true).collect();
            assert_eq!(split(&characters), whole, "{reply:?} by character");
        }
        assert!(closed > 100, "{closed} replies closed their reasoning");
    }

    #[test]
    fn close_id_is_the_tokenizers_added_token_or_an_error() {
        use crate::serve::tokenizer::{
            MOCK_INKLING2_END_MESSAGE, MockTokenizer, Tokenizer, TokenizerError,
        };
        assert_eq!(close_id(&mut MockTokenizer::default()), Ok(261));
        assert_eq!(
            close_id(&mut MockTokenizer::inkling2()),
            Ok(MOCK_INKLING2_END_MESSAGE)
        );
        assert_eq!(
            close_id_for(ReplyFormat::Inkling2, &mut MockTokenizer::inkling2()),
            Ok(MOCK_INKLING2_END_MESSAGE)
        );
        assert!(close_id_for(ReplyFormat::Inkling2, &mut MockTokenizer::default()).is_err());
        /// A tokenizer that keeps the default `token_ids`.
        struct Old;
        impl Tokenizer for Old {
            fn encode_chat(
                &mut self,
                _messages: &[crate::serve::openai::Message],
                _tools: &[Value],
                _chat_template_kwargs: Option<&Value>,
            ) -> Result<Vec<i64>, TokenizerError> {
                Ok(vec![1])
            }
            fn decode(&mut self, _ids: &[i32]) -> Result<String, TokenizerError> {
                Ok(String::new())
            }
        }
        assert!(close_id(&mut Old).is_err());
    }

    #[test]
    fn reply_stream_selects_inkling2_format() {
        use crate::serve::inkling2;
        let mut stream = ReplyStream::new_with_format(ReplyFormat::Inkling2, true, tools());
        assert_eq!(stream.format(), ReplyFormat::Inkling2);
        let input = format!(
            "{}think{}{}text{}{}{{\"name\":\"f\",\"args\":{{\"s\":\"ok\"}}}}{}{}",
            inkling2::CONTENT_THINKING,
            inkling2::END_MESSAGE,
            inkling2::CONTENT_TEXT,
            inkling2::END_MESSAGE,
            inkling2::CONTENT_INVOKE_TOOL_JSON,
            inkling2::END_MESSAGE,
            inkling2::CONTENT_MODEL_END_SAMPLING,
        );
        let mut parts = stream.push(&input);
        parts.extend(stream.finish());
        assert_eq!(
            parts,
            vec![
                Part::Reasoning("think".to_owned()),
                Part::Content("text".to_owned()),
                Part::Call(ToolCall {
                    name: "f".to_owned(),
                    arguments: r#"{"s":"ok"}"#.to_owned(),
                }),
            ]
        );
    }
}
