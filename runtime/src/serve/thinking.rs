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

use serde_json::Value;

use super::tool_calls::{Piece, ToolCall, ToolCallStream};

pub const CLOSE: &str = "</think>";

/// Splits a thinking reply at its first `</think>`. The newline the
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
                    let partial = (1..CLOSE.len())
                        .rev()
                        .find(|len| self.held.ends_with(&CLOSE[..*len]))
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

/// A reply in pieces as what the client is sent: reasoning up to
/// `</think>` for a thinking request, then content, with the tool
/// calls of a request that declared tools taken out of the content. A
/// `<tool_call>` inside the reasoning is reasoning.
pub struct ReplyStream {
    think: Option<ThinkSplit>,
    tools: Option<ToolCallStream>,
}

impl ReplyStream {
    pub fn new(thinking: bool, tools: Vec<Value>) -> Self {
        Self {
            think: thinking.then(ThinkSplit::default),
            tools: (!tools.is_empty()).then(|| ToolCallStream::new(tools)),
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        let (reasoning, answer) = match &mut self.think {
            Some(think) => think.push(text),
            None => (String::new(), text.to_owned()),
        };
        let mut parts = Vec::new();
        if !reasoning.is_empty() {
            parts.push(Part::Reasoning(reasoning));
        }
        match &mut self.tools {
            Some(tools) => parts.extend(tools.push(&answer).into_iter().map(Part::from)),
            None if answer.is_empty() => {}
            None => parts.push(Part::Content(answer)),
        }
        parts
    }

    /// The reply ended: whatever is still held comes out.
    pub fn finish(&mut self) -> Vec<Part> {
        let mut parts = Vec::new();
        let reasoning = self.think.as_mut().map(ThinkSplit::finish);
        if let Some(reasoning) = reasoning.filter(|text| !text.is_empty()) {
            parts.push(Part::Reasoning(reasoning));
        }
        if let Some(tools) = &mut self.tools {
            parts.extend(tools.finish().into_iter().map(Part::from));
        }
        parts
    }

    /// Whether new text is answer: always, unless a thinking reply has
    /// not closed its reasoning yet.
    pub fn answering(&self) -> bool {
        self.think.as_ref().is_none_or(ThinkSplit::answering)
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
            every_split("Two plus two.\n</think>\n\nIt is 4."),
            pair("Two plus two.", "It is 4.")
        );
    }

    #[test]
    fn tags_brackets_and_multibyte_text_inside_the_reasoning_stay_reasoning() {
        let reasoning = "<think> I could <tool_call>\n<function=f>\n</function>\n</tool_call> \
                         but 1 < 2 > 0, </thin is not a tag, né 😀 </";
        assert_eq!(
            every_split(&format!("{reasoning}\n</think>\n\nDöne 😀 </think> twice")),
            pair(reasoning, "Döne 😀 </think> twice")
        );
    }

    #[test]
    fn empty_reasoning_gives_only_the_answer() {
        for reply in ["</think>\n\nHi.", "\n</think>\n\nHi.", "</think>Hi."] {
            assert_eq!(every_split(reply), pair("", "Hi."), "{reply:?}");
        }
        assert_eq!(every_split("</think>"), pair("", ""));
        assert_eq!(every_split("</think>\n\n"), pair("", ""));
    }

    #[test]
    fn a_reply_that_never_closes_is_all_reasoning() {
        for reply in [
            "Still thinking",
            "ends on a newline\n",
            "cut in the tag\n</thi",
            "<tool_call>\n<function=f>\n</function>\n</tool_call>",
        ] {
            assert_eq!(every_split(reply), pair(reply, ""), "{reply:?}");
        }
    }

    #[test]
    fn only_the_template_newlines_are_removed() {
        // The model's own blank lines stay, on both sides.
        assert_eq!(
            every_split("\na\n\nb\n\n\n</think>\n\n\n\nc\n"),
            pair("\na\n\nb\n\n", "\n\nc\n")
        );
        // Less framing than the template writes: nothing else is taken.
        assert_eq!(every_split("a</think>\nb"), pair("a", "b"));
        assert_eq!(every_split("a </think> b"), pair("a ", " b"));
        assert_eq!(every_split("a\n</think>b\n\n"), pair("a", "b\n\n"));
    }

    #[test]
    fn held_text_is_released_as_soon_as_it_is_not_the_tag() {
        let mut think = ThinkSplit::default();
        assert_eq!(think.push("a\n"), pair("a", ""));
        assert_eq!(think.push("</thi"), pair("", ""));
        assert_eq!(think.push("ck> b"), pair("\n</thick> b", ""));
        assert!(!think.answering());
        assert_eq!(think.push("\n</think>\n"), pair("", ""));
        assert!(think.answering());
        assert_eq!(think.push("\nc"), pair("", "c"));
        assert_eq!(think.push("\n</think>\n"), pair("", "\n</think>\n"));
        assert_eq!(think.finish(), "");
    }

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"s": {"type": "string"}}}}}),
        ]
    }

    const CALL: &str =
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
        let whole = format!("Maybe {CALL}?\n</think>\n\nCalling.\n\n{CALL}");
        let expected = (
            format!("Maybe {CALL}?"),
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
            reply(true, tools(), &[&format!("Go.\n</think>\n\n{CALL}")]),
            ("Go.".to_owned(), String::new(), vec![json!({"s": "a"})])
        );
        // Never closed: the call was only thought about.
        assert_eq!(
            reply(true, tools(), &[CALL]),
            (CALL.to_owned(), String::new(), Vec::new())
        );
        // No tools declared: a block in the answer is content.
        assert_eq!(
            reply(true, Vec::new(), &[&format!("x\n</think>\n\n{CALL}")]),
            ("x".to_owned(), CALL.to_owned(), Vec::new())
        );
    }

    #[test]
    fn without_thinking_the_closing_tag_is_ordinary_text() {
        let text = format!("a\n</think>\n\nb {CALL}");
        assert_eq!(
            reply(false, Vec::new(), &[&text]),
            (String::new(), text.clone(), Vec::new())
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
        const FRAGMENTS: [&str; 12] = [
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
            "<tool_call>",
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
}
