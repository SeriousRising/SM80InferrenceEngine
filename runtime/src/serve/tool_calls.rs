//! Tool calls in generated text (pure, no I/O). The checkpoint's chat
//! template teaches the model to answer a tool-using turn with
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=ARG>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! [`parse_block`] turns one such block into an OpenAI tool call and
//! [`ToolCallStream`] finds the blocks in text that arrives in pieces.
//! Text that is not a well-formed block is always delivered as content.

use serde_json::{Map, Value};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const PARAMETER_END: &str = "</parameter>";

/// `arguments` is the JSON text of an object, as OpenAI returns it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Content(String),
    Call(ToolCall),
}

/// A value the schema declares a string stays the raw text; anything
/// else (another declared type, or no schema for it) is JSON when it
/// parses and the raw text when it does not.
fn typed(raw: &str, declared: &Value) -> Value {
    if declared == "string" {
        return Value::String(raw.to_owned());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
}

/// Parses one whole `<tool_call>...</tool_call>` block. `tools` are the
/// request's declared tools; a parameter is typed from the `parameters`
/// schema of the tool with the block's function name. `None` when the
/// block does not have the shape above.
pub fn parse_block(block: &str, tools: &[Value]) -> Option<ToolCall> {
    let body = block.strip_prefix(OPEN)?.strip_suffix(CLOSE)?.trim();
    let body = body
        .strip_prefix("<function=")?
        .strip_suffix("</function>")?;
    let (name, mut rest) = body.split_once('>')?;
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let properties = tools
        .iter()
        .map(|tool| &tool["function"])
        .find(|function| function["name"] == name)
        .map_or(
            &Value::Null,
            |function| &function["parameters"]["properties"],
        );
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (argument, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let argument = argument.trim();
        // A value may contain `</parameter>` itself (XML, this very
        // format), so the value ends at the first one that is followed
        // by the next parameter or by the end of the function.
        let mut from = 0;
        let end = loop {
            let at = from + after[from..].find(PARAMETER_END)?;
            let tail = after[at + PARAMETER_END.len()..].trim_start();
            if tail.is_empty() || tail.starts_with("<parameter=") {
                break at;
            }
            from = at + PARAMETER_END.len();
        };
        // The template frames a value with one newline on each side.
        let raw = &after[..end];
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        arguments.insert(
            argument.to_owned(),
            typed(raw, &properties[argument]["type"]),
        );
        rest = &after[end + PARAMETER_END.len()..];
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: Value::Object(arguments).to_string(),
    })
}

/// Splits a reply that arrives in pieces into content and tool calls.
/// Text that could still become `<tool_call>` is held until it is known
/// not to; an open block is held until it closes. A block that does not
/// parse, or never closes, comes out as content. Whitespace that only
/// separates a block from the start, from another block or from the end
/// is dropped; all other text comes out exactly once, in order.
pub struct ToolCallStream {
    tools: Vec<Value>,
    held: String,
    in_block: bool,
    /// Held whitespace is still a separator: no other text since the
    /// start or the last parsed block.
    separator: bool,
    calls: usize,
}

fn content(pieces: &mut Vec<Piece>, text: String) {
    match pieces.last_mut() {
        _ if text.is_empty() => {}
        Some(Piece::Content(last)) => last.push_str(&text),
        _ => pieces.push(Piece::Content(text)),
    }
}

impl ToolCallStream {
    pub fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            held: String::new(),
            in_block: false,
            separator: true,
            calls: 0,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut pieces = Vec::new();
        loop {
            if self.in_block {
                let Some(end) = self.held.find(CLOSE) else {
                    break;
                };
                let rest = self.held.split_off(end + CLOSE.len());
                let block = std::mem::replace(&mut self.held, rest);
                match parse_block(&block, &self.tools) {
                    Some(call) => {
                        self.calls += 1;
                        self.separator = true;
                        pieces.push(Piece::Call(call));
                    }
                    None => content(&mut pieces, block),
                }
                self.in_block = false;
                continue;
            }
            if self.separator {
                let text = self.held.trim_start();
                if text.len() < OPEN.len() && OPEN.starts_with(text) {
                    break;
                }
                if text.starts_with(OPEN) {
                    self.held = text.to_owned();
                }
                self.separator = false;
            }
            match self.held.find(OPEN) {
                Some(at) => {
                    let rest = self.held.split_off(at);
                    content(&mut pieces, std::mem::replace(&mut self.held, rest));
                    self.in_block = true;
                }
                None => {
                    let keep = (1..OPEN.len())
                        .rev()
                        .find(|len| self.held.ends_with(&OPEN[..*len]))
                        .unwrap_or(0);
                    let rest = self.held.split_off(self.held.len() - keep);
                    content(&mut pieces, std::mem::replace(&mut self.held, rest));
                    break;
                }
            }
        }
        pieces
    }

    /// The reply ended: whatever is still held is content.
    pub fn finish(&mut self) -> Vec<Piece> {
        let held = std::mem::take(&mut self.held);
        let mut pieces = Vec::new();
        if !(self.separator && self.calls > 0 && held.trim().is_empty()) {
            content(&mut pieces, held);
        }
        pieces
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::serve::openai::PrefixDetokenizer;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "metric": {"type": "boolean"},
                    "where": {"type": "object"},
                    "tags": {"type": "array"},
                    "unit": {"type": "null"},
                },
            }}}),
            json!({"type": "function", "function": {"name": "no_schema"}}),
        ]
    }

    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let mut text = format!("<tool_call>\n<function={name}>\n");
        for (argument, value) in parameters {
            text.push_str(&format!("<parameter={argument}>\n{value}\n</parameter>\n"));
        }
        text + "</function>\n</tool_call>"
    }

    /// (content, calls as (name, arguments parsed back)) of a pushed sequence.
    fn collect(pushes: &[&str]) -> (String, Vec<(String, Value)>) {
        let mut stream = ToolCallStream::new(tools());
        let mut pieces: Vec<Piece> = pushes.iter().flat_map(|text| stream.push(text)).collect();
        pieces.extend(stream.finish());
        let mut text = String::new();
        let mut calls = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Content(part) => text.push_str(&part),
                Piece::Call(call) => calls.push((
                    call.name,
                    serde_json::from_str(&call.arguments).expect("arguments are JSON text"),
                )),
            }
        }
        (text, calls)
    }

    #[test]
    fn one_call_is_returned_without_content() {
        let reply = block("get_weather", &[("city", "Paris")]);
        assert_eq!(
            collect(&[&reply]),
            (
                String::new(),
                vec![("get_weather".to_owned(), json!({"city": "Paris"}))]
            )
        );
        // No parameters at all is an empty object.
        let (_, calls) = collect(&[&block("no_schema", &[])]);
        assert_eq!(calls, [("no_schema".to_owned(), json!({}))]);
    }

    #[test]
    fn several_calls_keep_their_order_and_the_text_before_them() {
        let reply = format!(
            "Let me check both.\n\n{}\n{}\n",
            block("get_weather", &[("city", "Paris")]),
            block("get_weather", &[("city", "Oslo"), ("days", "3")]),
        );
        let (text, calls) = collect(&[&reply]);
        assert_eq!(text, "Let me check both.\n\n");
        assert_eq!(
            calls,
            [
                ("get_weather".to_owned(), json!({"city": "Paris"})),
                ("get_weather".to_owned(), json!({"city": "Oslo", "days": 3})),
            ]
        );
    }

    #[test]
    fn parameters_are_typed_from_the_schema() {
        let reply = block(
            "get_weather",
            &[
                ("city", "123"),
                ("days", "3"),
                ("ratio", "0.5"),
                ("metric", "true"),
                ("where", r#"{"lat": 1, "names": ["a"]}"#),
                ("tags", r#"["x", 2]"#),
                ("unit", "null"),
            ],
        );
        let (_, calls) = collect(&[&reply]);
        assert_eq!(
            calls[0].1,
            json!({
                // Declared a string: digits stay text.
                "city": "123",
                "days": 3,
                "ratio": 0.5,
                "metric": true,
                "where": {"lat": 1, "names": ["a"]},
                "tags": ["x", 2],
                "unit": null,
            })
        );
        // A value that is not valid JSON for its declared type stays the raw text.
        let (_, calls) = collect(&[&block("get_weather", &[("days", "three"), ("tags", "[1,")])]);
        assert_eq!(calls[0].1, json!({"days": "three", "tags": "[1,"}));
    }

    #[test]
    fn arguments_are_json_text_of_an_object() {
        let call = parse_block(&block("get_weather", &[("days", "3")]), &tools()).unwrap();
        assert_eq!(call.arguments, r#"{"days":3}"#);
    }

    #[test]
    fn values_keep_newlines_and_angle_brackets() {
        let value = "fn main() {\n    let a: Vec<u8> = vec![];\n\n    if 1 < 2 {}\n}\n</parameter> is text here\n<b>bold</b>";
        let reply = block("get_weather", &[("city", value), ("days", "2")]);
        let (text, calls) = collect(&[&reply]);
        assert_eq!(text, "");
        assert_eq!(calls[0].1, json!({"city": value, "days": 2}));
    }

    #[test]
    fn unknown_function_and_missing_schema_parse_json_when_it_parses() {
        for name in ["not_declared", "no_schema"] {
            let reply = block(
                name,
                &[
                    ("count", "7"),
                    ("label", "seven"),
                    ("flags", r#"{"a": true}"#),
                ],
            );
            let (_, calls) = collect(&[&reply]);
            assert_eq!(
                calls,
                [(
                    name.to_owned(),
                    json!({"count": 7, "label": "seven", "flags": {"a": true}})
                )]
            );
        }
        // A parameter the schema does not list is treated the same way.
        let (_, calls) = collect(&[&block("get_weather", &[("extra", "1"), ("city", "1")])]);
        assert_eq!(calls[0].1, json!({"extra": 1, "city": "1"}));
    }

    #[test]
    fn unclosed_block_is_delivered_as_content() {
        let reply = "On it.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        assert_eq!(collect(&[reply]), (reply.to_owned(), Vec::new()));
        // Only whitespace generated: nothing was a separator, so it is content.
        assert_eq!(collect(&["\n\n"]), ("\n\n".to_owned(), Vec::new()));
    }

    #[test]
    fn malformed_blocks_are_delivered_as_content() {
        for reply in [
            "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>\n</tool_call>",
            "<tool_call>\n<function=>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\nstray text\n</function>\n</tool_call>",
            "<tool_call></tool_call>",
        ] {
            assert_eq!(collect(&[reply]), (reply.to_owned(), Vec::new()), "{reply}");
        }
        // Text around a malformed block and a good block after it both survive.
        let good = block("get_weather", &[("city", "Paris")]);
        let reply = format!("a <tool_call>oops</tool_call> b {good} c");
        let (text, calls) = collect(&[&reply]);
        assert_eq!(text, "a <tool_call>oops</tool_call> b  c");
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn held_text_is_released_when_it_is_not_a_block() {
        let mut stream = ToolCallStream::new(tools());
        assert_eq!(stream.push("a <"), [Piece::Content("a ".into())]);
        assert_eq!(stream.push("tool_ca"), []);
        // Not a block after all: everything held comes out with the new text.
        assert_eq!(
            stream.push("ke> b"),
            [Piece::Content("<tool_cake> b".into())]
        );
        assert_eq!(stream.push(" x <tool_call"), [Piece::Content(" x ".into())]);
        assert_eq!(stream.finish(), [Piece::Content("<tool_call".into())]);
    }

    #[test]
    fn nothing_of_an_open_block_reaches_content() {
        let mut stream = ToolCallStream::new(tools());
        let reply = block("get_weather", &[("city", "Paris")]);
        let (head, tail) = reply.split_at(reply.len() - 1);
        assert_eq!(stream.push("Sure. "), [Piece::Content("Sure. ".into())]);
        for character in head.chars() {
            assert_eq!(stream.push(&character.to_string()), [], "{character:?}");
        }
        assert!(matches!(stream.push(tail)[..], [Piece::Call(_)]));
        assert_eq!(stream.finish(), []);
    }

    #[test]
    fn every_split_point_gives_the_same_calls_and_content() {
        // 'é' and the emoji are multi-byte, so some byte splits fall inside a
        // character; the detokenizer in front holds those back, as in serving.
        let reply = format!(
            "Chécking 😀 <tool> first.\n\n{}\n{}",
            block("get_weather", &[("city", "Orléans <😀>\nFrance")]),
            block("no_schema", &[("n", "4")]),
        );
        let expected = collect(&[&reply]);
        assert_eq!(expected.0, "Chécking 😀 <tool> first.\n\n");
        assert_eq!(
            expected.1,
            [
                (
                    "get_weather".to_owned(),
                    json!({"city": "Orléans <😀>\nFrance"})
                ),
                ("no_schema".to_owned(), json!({"n": 4})),
            ]
        );
        let bytes = reply.as_bytes();
        let through_detokenizer = |cuts: &[usize]| {
            let mut detok = PrefixDetokenizer::default();
            let mut deltas: Vec<String> = cuts
                .iter()
                .map(|cut| detok.push(&String::from_utf8_lossy(&bytes[..*cut]), false))
                .collect();
            deltas.push(detok.push(&reply, true));
            let deltas: Vec<&str> = deltas.iter().map(String::as_str).collect();
            collect(&deltas)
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
    }
}
