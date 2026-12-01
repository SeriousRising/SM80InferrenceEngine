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
//!
//! [`forced_next`] is the generation side of the same shape: the token
//! that must follow a block's `<function=NAME>` line
//! (`--tool-call-header-newline`, docs/native-serve.md).

use serde_json::{Map, Value};

use super::tokenizer::{Tokenizer, unmark};

/// The `<tool_call>` and `</tool_call>` tokens as decoded.
const OPEN: &str = "\u{fdd1}tool_call>";
const CLOSE: &str = "\u{fdd1}/tool_call>";
const FUNCTION_END: &str = "</function>";
const PARAMETER_END: &str = "</parameter>";

/// The token ids of a tool call's header, `<tool_call>\n<function=NAME>`,
/// as the checkpoint's tokenizer writes it. `tool_call` is the added
/// token; the other four are ordinary vocabulary tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeaderIds {
    pub tool_call: i64,
    pub newline: i64,
    pub lt: i64,
    pub function: i64,
    pub gt: i64,
}

impl HeaderIds {
    /// Tokens of a function name at most.
    pub const NAME_TOKENS: usize = 16;
    /// The longest header in tokens: [`forced_next`] reads no further back.
    pub const LONGEST: usize = 4 + Self::NAME_TOKENS + 1;

    /// Reads the five ids from `tokenizer`: `<tool_call>` as an added
    /// token, each of the others as the single id its text encodes to.
    /// The error names what is missing.
    pub fn read(tokenizer: &mut dyn Tokenizer) -> Result<Self, String> {
        let texts = ["\n", "<", "function", ">"];
        let (tool_call, plain) = tokenizer
            .token_ids("<tool_call>", &texts)
            .map_err(|error| error.to_string())?;
        let tool_call =
            tool_call.ok_or_else(|| "the tokenizer has no <tool_call> token".to_owned())?;
        let single = |index: usize| match plain.get(index).map(Vec::as_slice) {
            Some([id]) => Ok(*id),
            other => Err(format!(
                "{:?} is not one token (ids {:?})",
                texts[index],
                other.unwrap_or(&[])
            )),
        };
        let ids = Self {
            tool_call,
            newline: single(0)?,
            lt: single(1)?,
            function: single(2)?,
            gt: single(3)?,
        };
        let mut all = [ids.tool_call, ids.newline, ids.lt, ids.function, ids.gt];
        all.sort_unstable();
        if all.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(format!("two of the header tokens share an id ({ids:?})"));
        }
        Ok(ids)
    }
}

/// The token that must come next when `tail`, the end of a reply so far,
/// is exactly a tool call's header: the `<tool_call>` token, `\n`, `<`,
/// `function`, 1 to [`HeaderIds::NAME_TOKENS`] name tokens none of which
/// is `\n`, `<` or `>`, then `>`. That token is `\n`: the template's
/// format puts every `<function=NAME>` on its own line, and a model that
/// skips the newline there goes on to write a block that does not parse.
/// None for every other tail. `tail` holds reply tokens only, never
/// prompt tokens, and may start anywhere before the header.
pub fn forced_next(tail: &[i64], ids: &HeaderIds) -> Option<i64> {
    let (last, before) = tail.split_last()?;
    if *last != ids.gt {
        return None;
    }
    // Back from the `>` to the nearest `\n`, `<` or `>`: `function` and the name.
    let line = before
        .iter()
        .rev()
        .take_while(|token| ![ids.newline, ids.lt, ids.gt].contains(token))
        .count();
    let (opening, line) = before.split_at(before.len() - line);
    let named = (1..=HeaderIds::NAME_TOKENS).contains(&line.len().saturating_sub(1));
    (named && line[0] == ids.function && opening.ends_with(&[ids.tool_call, ids.newline, ids.lt]))
        .then_some(ids.newline)
}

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
    let mut arguments = Value::Object(arguments);
    arguments.sort_all_objects();
    Some(ToolCall {
        name: name.to_owned(),
        arguments: arguments.to_string(),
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
    /// Byte offset inside `held` from which the next `CLOSE` scan resumes
    /// while `in_block` is true (always a UTF-8 char boundary, retaining at
    /// least `CLOSE.len() - 1` overlap bytes for markers split across pushes).
    scan_cursor: usize,
    /// Held whitespace is still a separator: no other text since the
    /// start or the last parsed block.
    separator: bool,
    calls: usize,
    #[cfg(test)]
    scanned_bytes: usize,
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
            scan_cursor: 0,
            separator: true,
            calls: 0,
            #[cfg(test)]
            scanned_bytes: 0,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut pieces = Vec::new();
        loop {
            if self.in_block {
                // A value may contain `</tool_call>`; the block's own
                // one follows `</function>`.
                let start = self.scan_cursor;
                #[cfg(test)]
                {
                    self.scanned_bytes += self.held.len() - start;
                }
                let end = self.held[start..]
                    .match_indices(CLOSE)
                    .find_map(|(rel, _)| {
                        let at = start + rel;
                        let before = self.held[..at].trim_end();
                        before.ends_with(FUNCTION_END).then_some(at + CLOSE.len())
                    });
                let Some(end) = end else {
                    let next = self
                        .held
                        .len()
                        .saturating_sub(CLOSE.len().saturating_sub(1));
                    self.scan_cursor = self.held.floor_char_boundary(next);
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
                self.scan_cursor = 0;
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
                    self.scan_cursor = 0;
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
        self.in_block = false;
        self.scan_cursor = 0;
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

    fn block(name: &str, parameters: &[(&str, &str)]) -> String {
        let mut text = format!("{OPEN}\n<function={name}>\n");
        for (argument, value) in parameters {
            text.push_str(&format!("<parameter={argument}>\n{value}\n</parameter>\n"));
        }
        text + "</function>\n" + CLOSE
    }

    fn pieces(pushes: &[&str]) -> Vec<Piece> {
        let mut stream = ToolCallStream::new(tools());
        let mut pieces: Vec<Piece> = pushes.iter().flat_map(|text| stream.push(text)).collect();
        pieces.extend(stream.finish());
        pieces
    }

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
    fn typed_calls_and_literal_tags_survive_every_split() {
        let call = block(
            "get_weather",
            &[("city", "Zürich"), ("days", "3"), ("metric", "true")],
        );
        let next = block("search", &[("days", "12")]);
        let incomplete = format!("{OPEN}\n<function=get_weather>\n");
        let reply = format!("literal <tool_call>\n{call}{next}{incomplete}");
        let (content, calls) = every_split(&reply);
        assert_eq!(
            content,
            "literal <tool_call>\n<tool_call>\n<function=get_weather>\n"
        );
        assert_eq!(
            calls,
            [
                (
                    "get_weather".to_owned(),
                    json!({"city":"Zürich", "days":3, "metric":true})
                ),
                ("search".to_owned(), json!({"days":"12"})),
            ]
        );
    }
}
