//! Parts the Muse, Qwen3.8 and NemoChonk chat servers share.

use std::convert::Infallible;
use std::fmt::Display;
use std::str::FromStr;

use bytes::Bytes;
use http_body_util::Full;
use hyper::body::{Body, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use crate::serve::openai::tool_call_json;
use crate::serve::tool_calls::ToolCall;

/// The command line value that follows `flag`.
pub fn flag_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub fn flag_number<T: FromStr<Err: Display>>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    flag_value(args, flag)?
        .parse()
        .map_err(|e| format!("invalid {flag}: {e}"))
}

/// Unwraps a startup step. An error is printed and ends the process.
pub fn or_exit<T>(step: Result<T, String>) -> T {
    step.unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    })
}

/// Answers the requests of every connection with `handler`, for ever.
pub async fn serve_connections<H, F, B>(listener: TcpListener, handler: H)
where
    H: Fn(Request<Incoming>) -> F + Clone + Send + 'static,
    F: Future<Output = Result<Response<B>, Infallible>> + Send + 'static,
    B: Body<Data = Bytes, Error = Infallible> + Send + 'static,
{
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let handler = handler.clone();
        tokio::spawn(async move {
            let _ = http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service_fn(handler))
                .await;
        });
    }
}

pub fn json_response<B: From<Full<Bytes>>>(status: StatusCode, body: Value) -> Response<B> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())).into())
        .unwrap()
}

pub fn error_response<B: From<Full<Bytes>>>(status: StatusCode, message: &str) -> Response<B> {
    json_response(status, json!({"error": message}))
}

/// The `/v1/models` reply.
pub fn models_json(model: &str, owned_by: &str) -> Value {
    json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": owned_by}]})
}

/// One piece of a streamed reply.
pub fn chunk_json(model: &str, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    })
}

/// `tool_calls` when the reply calls tools, unless it was cut off at the token limit.
pub fn finish_reason<'a>(calls: &[ToolCall], engine_reason: &'a str) -> &'a str {
    if calls.is_empty() || engine_reason == "length" {
        engine_reason
    } else {
        "tool_calls"
    }
}

/// The `tool_calls` entries of a reply. `id` names the calls, counted from 1.
pub fn tool_calls_json(calls: &[ToolCall], id: impl Fn(usize) -> String) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, call)| tool_call_json(&id(i + 1), call))
        .collect()
}

/// The entries of [`tool_calls_json`] for a stream, where each starts with its `index`.
pub fn indexed_tool_calls(calls: Vec<Value>) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(i, mut call)| {
            let mut entry = json!({"index": i});
            entry
                .as_object_mut()
                .unwrap()
                .append(call.as_object_mut().unwrap());
            entry
        })
        .collect()
}

/// The part of `text` that a stream has not sent yet, if there is any.
/// `sent` counts the bytes sent and moves to the end of `text`.
pub fn unsent<'t>(text: &'t str, sent: &mut usize) -> Option<&'t str> {
    let new = text.get(*sent..).filter(|new| !new.is_empty())?;
    *sent = text.len();
    Some(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsent_returns_each_byte_once() {
        let mut sent = 0;
        assert_eq!(unsent("", &mut sent), None);
        assert_eq!(unsent("ab", &mut sent), Some("ab"));
        assert_eq!(unsent("ab", &mut sent), None);
        assert_eq!(unsent("ab\u{20ac}", &mut sent), Some("\u{20ac}"));
        assert_eq!(unsent("a", &mut sent), None);
        assert_eq!(
            unsent("abc\u{20ac}!", &mut sent),
            None,
            "byte 5 is inside a character"
        );
        assert_eq!(sent, 5);
    }

    #[test]
    fn streamed_tool_calls_start_with_their_index() {
        let calls = [ToolCall {
            name: "f".to_owned(),
            arguments: "{}".to_owned(),
        }];
        let plain = tool_calls_json(&calls, |n| format!("call_{n}"));
        let call = r#""id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}"#;
        assert_eq!(plain[0].to_string(), format!("{{{call}"));
        assert_eq!(
            indexed_tool_calls(plain)[0].to_string(),
            format!("{{\"index\":0,{call}")
        );
    }
}
