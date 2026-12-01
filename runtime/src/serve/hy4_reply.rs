//! HYV4 reasoning and compact tool calls. The pinned model uses :opensource.
//! Matches the vLLM HY4 Rust tool parser's one delta per complete function.

use percent_encoding::percent_decode_str;
use serde_json::{Map, Value};

use super::hy4::{
    CALL, CALL_END, CALLS, CALLS_END, KEY, KEY_END, THINK, THINK_END, VALUE, VALUE_END, python_json,
};
use super::tokenizer::{MARK, unmark};
use super::tool_calls::{Piece, ToolCall};

fn partial_marker(text: &str, markers: &[&str]) -> usize {
    markers
        .iter()
        .filter_map(|marker| {
            (1..marker.len())
                .rev()
                .find(|&n| marker.get(..n).is_some_and(|s| text.ends_with(s)))
        })
        .max()
        .unwrap_or(0)
}

fn next_marker<'a>(text: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    text.match_indices([MARK, '<']).find_map(|(at, _)| {
        markers
            .iter()
            .copied()
            .find(|m| text[at..].starts_with(m))
            .map(|m| (at, m))
    })
}

pub(super) fn complete_reasoning(text: &str) -> (&str, &str) {
    let body =
        next_marker(text, &[THINK.marked, THINK.raw]).map_or(text, |(at, m)| &text[at + m.len()..]);
    next_marker(body, &[THINK_END.marked, THINK_END.raw])
        .map_or((body, ""), |(at, m)| (&body[..at], &body[at + m.len()..]))
}

#[derive(Default)]
pub(super) struct Reasoning {
    pending: String,
    pub answering: bool,
}

impl Reasoning {
    pub fn push(&mut self, text: &str) -> (String, String) {
        if self.answering {
            return (String::new(), text.to_owned());
        }
        self.pending.push_str(text);
        let markers = [THINK.marked, THINK_END.marked, THINK.raw, THINK_END.raw];
        let mut thought = String::new();
        let mut rest = self.pending.as_str();
        while let Some((at, marker)) = next_marker(rest, &markers) {
            thought.push_str(&rest[..at]);
            rest = &rest[at + marker.len()..];
            if marker == THINK_END.marked || marker == THINK_END.raw {
                self.answering = true;
                let answer = rest.to_owned();
                self.pending.clear();
                return (thought, answer);
            }
        }
        let keep = partial_marker(rest, &markers);
        thought.push_str(&rest[..rest.len() - keep]);
        self.pending.drain(..self.pending.len() - keep);
        (thought, String::new())
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// The template normally supplies the opening token. vLLM excludes both
/// delimiters, including an explicit opening emitted by some continuations.
pub(super) fn reasoning_tokens(ids: &[i32], thinking: bool) -> usize {
    if !thinking {
        return 0;
    }
    let thought = ids.strip_prefix(&[THINK.id]).unwrap_or(ids);
    thought
        .iter()
        .position(|&id| id == THINK_END.id)
        .unwrap_or(thought.len())
}

fn local_ref<'a>(root: &'a Value, fragment: &str) -> Option<&'a Value> {
    fn anchor<'a>(v: &'a Value, name: &str, depth: usize) -> Option<&'a Value> {
        if depth > 8 {
            return None;
        }
        match v {
            Value::Object(map) if map.get("$anchor").and_then(Value::as_str) == Some(name) => {
                Some(v)
            }
            Value::Object(map) => map.values().rev().find_map(|v| anchor(v, name, depth + 1)),
            Value::Array(seq) => seq.iter().rev().find_map(|v| anchor(v, name, depth + 1)),
            _ => None,
        }
    }
    if fragment.is_empty() {
        return Some(root);
    }
    let Some(path) = fragment.strip_prefix('/') else {
        return anchor(root, &percent_decode_str(fragment).decode_utf8().ok()?, 0);
    };
    let mut target = root;
    for token in path.split('/') {
        let key = percent_decode_str(token)
            .decode_utf8()
            .ok()?
            .replace("~1", "/")
            .replace("~0", "~");
        target = match target {
            Value::Object(map) => map.get(&key)?,
            Value::Array(seq) => seq.get(key.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(target)
}

fn schema_types<'a>(root: &'a Value, schema: &'a Value, hops: usize, types: &mut Vec<&'a str>) {
    match &schema["type"] {
        Value::String(t) => types.push(t),
        Value::Array(ts) => types.extend(ts.iter().filter_map(Value::as_str)),
        _ => {
            if let Some(branches) = schema
                .get("anyOf")
                .or_else(|| schema.get("oneOf"))
                .and_then(Value::as_array)
            {
                for branch in branches {
                    schema_types(root, branch, hops, types);
                }
            } else if hops < 3
                && let Some(pointer) = schema["$ref"].as_str().and_then(|s| s.strip_prefix('#'))
                && let Some(target) = local_ref(root, pointer)
            {
                schema_types(root, target, hops + 1, types);
            } else {
                types.push("string");
            }
        }
    }
}

fn typed_argument(raw: &str, root: &Value, key: &str) -> Value {
    let mut types = Vec::new();
    schema_types(root, &root["properties"][key], 0, &mut types);
    for t in &mut types {
        *t = match *t {
            "str" | "text" | "varchar" | "char" | "enum" => "string",
            "bool" | "binary" => "boolean",
            "list" => "array",
            "map" | "dict" => "object",
            "double" => "number",
            t if ["int", "uint", "long", "short", "unsigned"]
                .iter()
                .any(|p| t.starts_with(p)) =>
            {
                "integer"
            }
            t if t.starts_with("num") || t.starts_with("float") => "number",
            t => t,
        };
    }
    if raw == "null" && types.contains(&"null") {
        return Value::Null;
    }
    if types.contains(&"boolean") {
        if raw.eq_ignore_ascii_case("true") {
            return true.into();
        }
        if raw.eq_ignore_ascii_case("false") {
            return false.into();
        }
    }
    if types.contains(&"integer") || types.contains(&"number") {
        let num = raw.trim();
        if let Ok(i) = num.parse::<i64>() {
            return i.into();
        }
        if let Ok(i) = num.parse::<u64>() {
            return i.into();
        }
        if types.contains(&"number")
            && let Ok(f) = num.parse::<f64>()
            && f.is_finite()
        {
            return f.into();
        }
    }
    if (types.contains(&"array") || types.contains(&"object") || !types.contains(&"string"))
        && let Ok(v) = serde_json::from_str(raw)
    {
        return v;
    }
    Value::String(raw.to_owned())
}

fn parse_call(body: &str, tools: &[Value]) -> Option<ToolCall> {
    let (name, mut args) = body.split_at(body.find(KEY.marked).unwrap_or(body.len()));
    let name = unmark(name.trim().to_owned());
    if name.is_empty() {
        return None;
    }
    let root = tools
        .iter()
        .map(|t| &t["function"])
        .find(|f| f["name"] == name)
        .map_or(&Value::Null, |f| &f["parameters"]);
    let mut arguments = Map::new();
    while !args.trim_start().is_empty() {
        let (key, rest) = args
            .trim_start()
            .strip_prefix(KEY.marked)?
            .split_once(KEY_END.marked)?;
        let (raw, rest) = rest
            .trim_start()
            .strip_prefix(VALUE.marked)?
            .split_once(VALUE_END.marked)?;
        let key = unmark(key.to_owned());
        let value = typed_argument(&unmark(raw.to_owned()), root, &key);
        arguments.insert(key, value);
        args = rest;
    }
    Some(ToolCall {
        name,
        arguments: python_json(&Value::Object(arguments)),
    })
}

enum ToolPhase {
    Text,
    Calls { scan: usize, emitted: bool },
    Verbatim,
    Done,
}

pub(super) struct ToolStream {
    tools: Vec<Value>,
    pending: String,
    phase: ToolPhase,
}

impl ToolStream {
    pub fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            pending: String::new(),
            phase: ToolPhase::Text,
        }
    }

    /// vLLM's non-streaming parser validates the entire envelope before
    /// exposing calls. A single bare call can omit the outer tags.
    pub fn complete(&self, text: &str) -> Vec<Piece> {
        let raw = || vec![Piece::Content(unmark(text.to_owned()))];
        let Some((at, marker)) = next_marker(text, &[CALLS.marked, CALL.marked]) else {
            return raw();
        };
        let block = if marker == CALLS.marked {
            let Some((body, _)) = text[at + marker.len()..].split_once(CALLS_END.marked) else {
                return raw();
            };
            body
        } else {
            text[at..]
                .split_once(CALLS_END.marked)
                .map_or(&text[at..], |(body, _)| body)
        };
        let mut calls = Vec::new();
        let mut parts = block.split(CALL.marked);
        if parts
            .next()
            .is_some_and(|prefix| prefix.contains(CALL_END.marked))
        {
            return raw();
        }
        for part in parts {
            let Some((body, tail)) = part.split_once(CALL_END.marked) else {
                return raw();
            };
            if tail.contains(CALL_END.marked) {
                return raw();
            }
            let Some(call) = parse_call(body, &self.tools) else {
                return raw();
            };
            calls.push(Piece::Call(call));
        }
        if calls.is_empty() {
            return raw();
        }
        if at > 0 {
            calls.insert(0, Piece::Content(unmark(text[..at].to_owned())));
        }
        calls
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        if matches!(self.phase, ToolPhase::Done) {
            return Vec::new();
        }
        self.pending.push_str(text);
        let mut out = Vec::new();
        let mut rest = self.pending.as_str();
        loop {
            match &mut self.phase {
                ToolPhase::Text => {
                    // vLLM also recovers a bare <tool_call> without its envelope.
                    let open = [CALLS.marked, CALL.marked];
                    let at = next_marker(rest, &open).map(|(at, _)| at);
                    let cut = at.unwrap_or_else(|| rest.len() - partial_marker(rest, &open));
                    if cut > 0 {
                        out.push(Piece::Content(unmark(rest[..cut].to_owned())));
                    }
                    rest = &rest[cut..];
                    if at.is_none() {
                        break;
                    }
                    self.phase = ToolPhase::Calls {
                        scan: 0,
                        emitted: false,
                    };
                }
                ToolPhase::Calls { scan, emitted } => {
                    let ends = [CALL_END.marked, CALLS_END.marked];
                    let end = next_marker(&rest[*scan..], &ends).map(|(at, m)| (*scan + at, m));
                    let Some((at, end)) = end else {
                        // Resume near the tail, including markers split across deltas.
                        *scan = rest.len() - partial_marker(rest, &ends);
                        break;
                    };
                    let length = at + end.len();
                    if end == CALLS_END.marked {
                        if *emitted {
                            self.phase = ToolPhase::Done;
                            rest = "";
                            break;
                        }
                        self.phase = ToolPhase::Verbatim;
                        continue;
                    }
                    let call = rest[..at]
                        .split_once(CALL.marked)
                        .and_then(|(_, body)| parse_call(body, &self.tools));
                    match call {
                        Some(call) => {
                            *emitted = true;
                            out.push(Piece::Call(call));
                        }
                        None => out.push(Piece::Content(unmark(rest[..length].to_owned()))),
                    }
                    rest = &rest[length..];
                    *scan = 0;
                }
                ToolPhase::Verbatim => {
                    if !rest.is_empty() {
                        out.push(Piece::Content(unmark(rest.to_owned())));
                    }
                    rest = "";
                    break;
                }
                ToolPhase::Done => break,
            }
        }
        self.pending.drain(..self.pending.len() - rest.len());
        out
    }

    pub fn finish(&mut self) -> Vec<Piece> {
        let raw = std::mem::take(&mut self.pending);
        if raw.is_empty()
            || matches!(
                self.phase,
                ToolPhase::Done | ToolPhase::Calls { emitted: true, .. }
            )
        {
            Vec::new()
        } else {
            vec![Piece::Content(unmark(raw))]
        }
    }
}
