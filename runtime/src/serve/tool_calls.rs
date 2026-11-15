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
//!
//! A block's `<tool_call>` and `</tool_call>` are the tokens, which the
//! tokenizer's decode writes marked ([`MARK`](super::tokenizer::MARK)).
//! The same strings as plain text are text: a quoted block makes no
//! call. Content, names and values come out unmarked.

use serde_json::{Map, Value};

use super::tokenizer::unmark;

/// The `<tool_call>` and `</tool_call>` tokens as decoded.
const OPEN: &str = "\u{fdd1}tool_call>";
const CLOSE: &str = "\u{fdd1}/tool_call>";
const FUNCTION_END: &str = "</function>";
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

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The JSON Schema type names a property schema declares: its `type` (a
/// name or a list), the types of its `enum` members, and those of every
/// `anyOf` / `oneOf` branch. Anything else (`$ref`, `allOf`, `const`)
/// declares nothing here.
fn declared<'a>(schema: &'a Value, types: &mut Vec<&'a str>) {
    match &schema["type"] {
        Value::String(name) => types.push(name),
        Value::Array(names) => types.extend(names.iter().filter_map(Value::as_str)),
        _ => {}
    }
    if let Some(members) = schema["enum"].as_array() {
        types.extend(members.iter().map(|member| json_type(member)));
    }
    for union in ["anyOf", "oneOf"] {
        for branch in schema[union].as_array().into_iter().flatten() {
            declared(branch, types);
        }
    }
}

/// Where the schema allows a string, the value is the raw text unless
/// it is JSON of another type the schema declares (the `null` of an
/// optional string). Otherwise (other declared types, or nothing this
/// reads) it is JSON when it parses and the raw text when it does not.
fn typed(raw: &str, schema: &Value) -> Value {
    let mut types = Vec::new();
    declared(schema, &mut types);
    let fits = |value: &Value| {
        !value.is_string()
            && types.iter().any(|name| {
                *name == json_type(value)
                    || (*name == "integer" && (value.is_i64() || value.is_u64()))
            })
    };
    match serde_json::from_str(raw) {
        Ok(value) if !types.contains(&"string") || fits(&value) => value,
        _ => Value::String(raw.to_owned()),
    }
}

/// Parses one whole `<tool_call>...</tool_call>` block. `tools` are the
/// request's declared tools; a parameter is typed from the `parameters`
/// schema of the tool with the block's function name. `None` when the
/// block does not have the shape above.
pub fn parse_block(block: &str, tools: &[Value]) -> Option<ToolCall> {
    let body = block.strip_prefix(OPEN)?.strip_suffix(CLOSE)?.trim();
    let body = unmark(body.to_owned());
    let body = body
        .strip_prefix("<function=")?
        .strip_suffix(FUNCTION_END)?;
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
        arguments.insert(argument.to_owned(), typed(raw, &properties[argument]));
        rest = &after[end + PARAMETER_END.len()..];
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: Value::Object(arguments).to_string(),
    })
}

/// Splits a reply that arrives in pieces into content and tool calls.
/// Text that could still become `<tool_call>` is held until it is known
/// not to; an open block is held until it closes, at a `</tool_call>`
/// that follows `</function>`. A block that never closes comes out as
/// content; of one that does not parse only the opening tag does, and
/// the text after the tag is read again. Whitespace that only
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
    let text = unmark(text);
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
                // A value may contain `</tool_call>`; the block's own
                // one follows `</function>`.
                let end = self.held.match_indices(CLOSE).find_map(|(at, _)| {
                    let before = self.held[..at].trim_end();
                    before.ends_with(FUNCTION_END).then_some(at + CLOSE.len())
                });
                let Some(end) = end else {
                    break;
                };
                let call = parse_block(&self.held[..end], &self.tools);
                // Not a block: the tag was a mention or a stutter, and
                // the real block may start inside what follows it.
                let cut = if call.is_some() { end } else { OPEN.len() };
                let rest = self.held.split_off(cut);
                let head = std::mem::replace(&mut self.held, rest);
                match call {
                    Some(call) => {
                        self.calls += 1;
                        self.separator = true;
                        pieces.push(Piece::Call(call));
                    }
                    None => content(&mut pieces, head),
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
                    // `get`: the mark is three bytes, not every length is a cut.
                    let keep = (1..OPEN.len())
                        .rev()
                        .find(|len| {
                            OPEN.get(..*len)
                                .is_some_and(|start| self.held.ends_with(start))
                        })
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
            json!({"type": "function", "function": {"name": "search", "parameters": {
                "type": "object",
                "properties": {
                    "days": {"type": "string"},
                    "note": {"type": ["string", "null"]},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "pick": {"enum": ["1", "2"]},
                    "id": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                    "model": {"$ref": "#/$defs/model"},
                },
            }}}),
            json!({"type": "function", "function": {"name": "no_schema"}}),
        ]
    }

    /// A block between its two tokens, as decoded.
    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let mut text = format!("{OPEN}\n<function={name}>\n");
        for (argument, value) in parameters {
            text.push_str(&format!("<parameter={argument}>\n{value}\n</parameter>\n"));
        }
        text + "</function>\n" + CLOSE
    }

    /// `text` with its tags as the tokens, as decoded.
    fn real(text: &str) -> String {
        text.replace("<tool_call>", OPEN)
            .replace("</tool_call>", CLOSE)
    }

    fn pieces(pushes: &[&str]) -> Vec<Piece> {
        let mut stream = ToolCallStream::new(tools());
        let mut pieces: Vec<Piece> = pushes.iter().flat_map(|text| stream.push(text)).collect();
        pieces.extend(stream.finish());
        pieces
    }

    /// (content, calls as (name, arguments parsed back)) of a pushed sequence.
    fn collect(pushes: &[&str]) -> (String, Vec<(String, Value)>) {
        let mut text = String::new();
        let mut calls = Vec::new();
        for piece in pieces(pushes) {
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
        assert_eq!(collect(&[&real(reply)]), (reply.to_owned(), Vec::new()));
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
            // Passed on as the text the tokens stand for.
            assert_eq!(
                collect(&[&real(reply)]),
                (reply.to_owned(), Vec::new()),
                "{reply}"
            );
        }
        // Text around a malformed block and a good block after it both survive.
        let good = block("get_weather", &[("city", "Paris")]);
        let reply = format!("a <tool_call>oops</tool_call> b {good} c");
        let (text, calls) = collect(&[&real(&reply)]);
        assert_eq!(text, "a <tool_call>oops</tool_call> b  c");
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn held_text_is_released_when_it_is_not_a_block() {
        let mut stream = ToolCallStream::new(tools());
        // The tag as plain text cannot become the token: nothing waits.
        assert_eq!(
            stream.push("a <tool_ca"),
            [Piece::Content("a <tool_ca".into())]
        );
        // A cut token (no decode writes one) is held.
        assert_eq!(stream.push(" b \u{fdd1}"), [Piece::Content(" b ".into())]);
        assert_eq!(stream.push("tool_ca"), []);
        // Not a block after all: everything held comes out with the new text.
        assert_eq!(
            stream.push("ke> c"),
            [Piece::Content("<tool_cake> c".into())]
        );
        assert_eq!(
            stream.push(" x \u{fdd1}tool_call"),
            [Piece::Content(" x ".into())]
        );
        assert_eq!(stream.finish(), [Piece::Content("<tool_call".into())]);
    }

    #[test]
    fn a_block_written_as_plain_text_is_text_and_makes_no_call() {
        let quoted = block("get_weather", &[("city", "Paris")]).replace('\u{fdd1}', "<");
        assert!(quoted.starts_with("<tool_call>") && quoted.ends_with("</tool_call>"));
        assert_eq!(every_split(&quoted), (quoted.clone(), Vec::new()));
        // Beside a real call, and quoted again as that call's value.
        let reply = format!(
            "Like {quoted}:\n\n{}",
            block("get_weather", &[("city", &quoted)])
        );
        assert_eq!(
            every_split(&reply),
            (
                format!("Like {quoted}:\n\n"),
                vec![("get_weather".to_owned(), json!({"city": quoted}))]
            )
        );
    }

    #[test]
    fn tag_tokens_inside_text_and_literal_marks_come_out_as_their_text() {
        // As decoded: a `<think>` token, then a mark and an escape
        // character the model wrote itself, the mark before `tool_call>`.
        let odd = "\u{fdd1}think> \u{fdd2}1tool_call> \u{fdd2}2";
        let text = "<think> \u{fdd1}tool_call> \u{fdd2}";
        let reply = format!("{odd} {}", block("no_schema", &[("v", odd)]));
        assert_eq!(
            collect(&[&reply]),
            (
                format!("{text} "),
                vec![("no_schema".to_owned(), json!({"v": text}))]
            )
        );
        // A block that never closes is content, tokens and all.
        assert_eq!(
            collect(&[&format!("{OPEN}{odd}{CLOSE}")]),
            (format!("<tool_call>{text}</tool_call>"), Vec::new())
        );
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

    /// What `reply` gives whole, after checking that it gives the same
    /// cut in two at every byte and delivered one byte at a time. Some
    /// cuts fall inside a multi-byte character; the detokenizer in front
    /// holds those back, as in serving.
    fn every_split(reply: &str) -> (String, Vec<(String, Value)>) {
        let expected = collect(&[reply]);
        let bytes = reply.as_bytes();
        let through_detokenizer = |cuts: &[usize]| {
            let mut detok = PrefixDetokenizer::default();
            let mut deltas: Vec<String> = cuts
                .iter()
                .map(|cut| detok.push(&String::from_utf8_lossy(&bytes[..*cut]), false))
                .collect();
            deltas.push(detok.push(reply, true));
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
        expected
    }

    #[test]
    fn every_split_point_gives_the_same_calls_and_content() {
        let reply = format!(
            "Chécking 😀 <tool> first.\n\n{}\n{}",
            block("get_weather", &[("city", "Orléans <😀>\nFrance")]),
            block("no_schema", &[("n", "4")]),
        );
        let (text, calls) = every_split(&reply);
        assert_eq!(text, "Chécking 😀 <tool> first.\n\n");
        assert_eq!(
            calls,
            [
                (
                    "get_weather".to_owned(),
                    json!({"city": "Orléans <😀>\nFrance"})
                ),
                ("no_schema".to_owned(), json!({"n": 4})),
            ]
        );
    }

    #[test]
    fn a_mentioned_or_stuttered_tag_does_not_swallow_the_call_after_it() {
        // Every tag here is the token: mentions the model made with it.
        let call = block("f", &[("s", "a")]);
        let calls = [("f".to_owned(), json!({"s": "a"}))];
        assert_eq!(
            every_split(&real(&format!("Use <tool_call> now.\n\n{call}"))),
            ("Use <tool_call> now.\n\n".to_owned(), calls.to_vec())
        );
        assert_eq!(
            every_split(&real(&format!("<tool_call>\n{call}"))),
            ("<tool_call>\n".to_owned(), calls.to_vec())
        );
        // A block that closes but does not parse, with a mention inside it.
        assert_eq!(
            every_split(&real(&format!(
                "<tool_call>\n<function=f>\n<tool_call>\n</function>\n</tool_call>\n{call}"
            ))),
            (
                "<tool_call>\n<function=f>\n<tool_call>\n</function>\n</tool_call>\n".to_owned(),
                calls.to_vec()
            )
        );
    }

    #[test]
    fn a_value_may_contain_the_closing_tag() {
        // As plain text in two values, and as the token in a third.
        let value = "find(\"</tool_call>\")";
        let reply = format!(
            "{} after",
            block("f", &[("s", value), ("t", "</tool_call>"), ("u", CLOSE)])
        );
        assert_eq!(
            every_split(&reply),
            (
                " after".to_owned(),
                vec![(
                    "f".to_owned(),
                    json!({"s": value, "t": "</tool_call>", "u": "</tool_call>"})
                )]
            )
        );
    }

    #[test]
    fn a_schema_that_allows_a_string_keeps_text_that_looks_like_other_json() {
        for parameter in ["note", "opt"] {
            for (raw, value) in [
                ("123", json!("123")),
                (r#"{"a":1}"#, json!(r#"{"a":1}"#)),
                ("true", json!("true")),
                (r#""quoted""#, json!(r#""quoted""#)),
                ("plain", json!("plain")),
                // The other declared type.
                ("null", json!(null)),
            ] {
                let (_, calls) = every_split(&block("search", &[(parameter, raw)]));
                assert_eq!(calls[0].1, json!({parameter: value}), "{parameter} {raw}");
            }
        }
        let typed = |parameter: &str, raw: &str| {
            every_split(&block("search", &[(parameter, raw)])).1[0].1[parameter].clone()
        };
        // An enum of strings is a string.
        assert_eq!(typed("pick", "1"), json!("1"));
        assert_eq!(typed("id", "7"), json!(7));
        assert_eq!(typed("id", "7.5"), json!("7.5"));
        assert_eq!(typed("id", "[7]"), json!("[7]"));
        // A schema that is not understood: JSON when it parses.
        assert_eq!(typed("model", "7"), json!(7));
        assert_eq!(typed("model", r#"{"a":1}"#), json!({"a": 1}));
        assert_eq!(typed("model", "seven"), json!("seven"));
    }

    #[test]
    fn a_string_value_keeps_its_own_blank_lines_and_spaces() {
        let value = "\n\n  indented\n\ttext  \n\n ";
        let (_, calls) = every_split(&block("get_weather", &[("city", value)]));
        assert_eq!(calls[0].1, json!({"city": value}));
    }

    #[test]
    fn a_parameter_is_typed_from_the_schema_of_the_named_tool() {
        // `days` is an integer in the first tool and a string in the second.
        let reply = format!(
            "{}{}",
            block("search", &[("days", "3")]),
            block("get_weather", &[("days", "3")])
        );
        assert_eq!(
            every_split(&reply).1,
            [
                ("search".to_owned(), json!({"days": "3"})),
                ("get_weather".to_owned(), json!({"days": 3})),
            ]
        );
    }

    #[test]
    fn a_block_cut_off_after_a_call_is_delivered_as_content() {
        let cut = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOs";
        let reply = format!(
            "{}\n{}",
            block("get_weather", &[("city", "Paris")]),
            real(cut)
        );
        assert_eq!(
            every_split(&reply),
            (
                cut.to_owned(),
                vec![("get_weather".to_owned(), json!({"city": "Paris"}))]
            )
        );
    }

    #[test]
    fn generated_replies_split_anywhere_lose_nothing() {
        // The tags as plain text, cut and whole, beside the tokens.
        const FRAGMENTS: [&str; 16] = [
            "word ",
            "1 < 2",
            "\n\n",
            "é😀",
            "<",
            "<tool_",
            "<tool_call>",
            "</tool_call>",
            "\u{fdd1}tool_",
            "\u{fdd1}tool_call>",
            "\u{fdd1}/tool_call>",
            "<function=f>",
            "</function>",
            "<parameter=a>",
            "</parameter>",
            "\n",
        ];
        const VALUES: [&str; 3] = ["x", "say </tool_call> ok", "a <b>\n\nc"];
        let mut seed = 0x5eed_u64;
        let mut below = |limit: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % limit
        };
        // Without whitespace, each token as its text.
        let solid =
            |text: &str| -> String { text.replace('\u{fdd1}', "<").split_whitespace().collect() };
        let mut calls = 0;
        for _ in 0..300 {
            let mut reply = String::new();
            for _ in 0..=below(8) {
                if below(3) == 0 {
                    let parameters: Vec<(&str, &str)> = ["a", "b"][..below(3)]
                        .iter()
                        .map(|name| (*name, VALUES[below(VALUES.len())]))
                        .collect();
                    reply.push_str(&block("f", &parameters));
                } else {
                    reply.push_str(FRAGMENTS[below(FRAGMENTS.len())]);
                }
            }
            let whole = pieces(&[&reply]);
            let mut rendered = String::new();
            for piece in &whole {
                match piece {
                    Piece::Content(text) => rendered.push_str(text),
                    Piece::Call(call) => {
                        calls += 1;
                        let arguments: Map<String, Value> =
                            serde_json::from_str(&call.arguments).unwrap();
                        let parameters: Vec<(&str, &str)> = arguments
                            .iter()
                            .map(|(name, value)| (name.as_str(), value.as_str().unwrap()))
                            .collect();
                        rendered.push_str(&block(&call.name, &parameters));
                    }
                }
            }
            assert_eq!(solid(&rendered), solid(&reply), "{reply:?}");
            let whole = collect(&[&reply]);
            let cuts: Vec<usize> = reply.char_indices().map(|(at, _)| at).collect();
            for cut in &cuts {
                let (head, tail) = reply.split_at(*cut);
                assert_eq!(collect(&[head, tail]), whole, "{reply:?} cut at {cut}");
            }
            let characters: Vec<&str> = reply.split_inclusive(|_| true).collect();
            assert_eq!(collect(&characters), whole, "{reply:?} by character");
        }
        assert!(calls > 300, "{calls} calls parsed");
    }
}
