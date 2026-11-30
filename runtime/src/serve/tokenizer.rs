//! Tokenizer access for sm80-serve. The real tokenizer is one persistent
//! Python helper (`tools/tokenize_prompt.py --serve`, usually through
//! `tools/tokenize_image.sh`) spawned once and driven over a JSON line
//! protocol; tests use [`MockTokenizer`], a byte-level stand-in whose
//! tokens split multi-byte characters exactly like a byte BPE can.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{Value, json};

use super::openai::Message;

/// How a tokenizer call failed, so the HTTP layer can keep helper-level
/// input errors as 400 while timeouts/unavailable helpers are 500/503.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenizerError {
    /// The helper rejected the input (bad messages/template): HTTP 400.
    Helper(String),
    /// No reply within the read timeout; helper killed + respawned: 500.
    Timeout(String),
    /// Helper unreachable even after a respawn: HTTP 503.
    Unavailable(String),
}

impl TokenizerError {
    pub fn helper(message: impl Into<String>) -> Self {
        Self::Helper(message.into())
    }
    fn unavailable(message: impl Into<String>) -> Self {
        Self::Unavailable(message.into())
    }
    pub fn message(&self) -> &str {
        match self {
            Self::Helper(message) | Self::Timeout(message) | Self::Unavailable(message) => message,
        }
    }
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message())
    }
}
impl std::error::Error for TokenizerError {}

pub(super) const MAX_DECODE_ROWS: usize = 16;
// 16 KiB of token IDs, also bounding the worst-case decimal JSON payload.
pub(super) const MAX_BATCH_IDS: usize = 4096;
pub type DecodedRow = Result<String, TokenizerError>;

pub trait Tokenizer {
    /// Applies the checkpoint chat template. `chat_template_kwargs` is the
    /// request's object with `enable_thinking` as the server decided it
    /// (null leaves it false in the helper). `tools` are the
    /// request's declared tools (empty for none), rendered by the
    /// template into the system block.
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError>;
    /// Decodes ids with special tokens skipped (EOS renders as nothing).
    /// A `<think>`, `</think>`, `<tool_call>` or `</tool_call>` token is
    /// written with [`MARK`] in place of its `<`, so the reply splitters
    /// can tell the token from the same string written as plain text;
    /// [`unmark`] gives the text itself.
    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError>;
    /// Returns one independent marked decode result per input window, in order.
    fn decode_marked_batch(&mut self, rows: &[&[i32]]) -> Vec<DecodedRow> {
        rows.iter().map(|ids| self.decode(ids)).collect()
    }

    /// The id of `added` when it is one of the vocabulary's added tokens,
    /// and for each of `plain` the ids its text encodes to with no added
    /// token matched. Asked at start by `--tool-call-header-newline`
    /// and `--thinking-budget` only; a tokenizer that cannot answer
    /// leaves those rules off.
    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let _ = (added, plain);
        Err(TokenizerError::helper(
            "this tokenizer cannot look up token ids",
        ))
    }

    /// IDs registered as special by the tokenizer, including added special tokens.
    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        Ok(Vec::new())
    }
}

/// Stands for the `<` of a real tag token in decoded text. A Unicode
/// noncharacter, as the prompt side's sentinel is (Unit OOOO).
pub const MARK: char = '\u{fdd1}';
/// A `MARK` or `ESCAPE` the model wrote itself is `ESCAPE` plus a digit:
/// a decode can yield any character, so no single one is free.
pub const ESCAPE: char = '\u{fdd2}';
const LITERAL_MARK: &str = "\u{fdd2}1";
const LITERAL_ESCAPE: &str = "\u{fdd2}2";

/// Decoded text as the text it stands for. A piece of decoded text can
/// be unmarked on its own when it does not cut an escape in two: the
/// detokenizers cut where a decode ended and the splitters beside a
/// tag, a newline or whitespace, and an escape is one decoded character.
pub fn unmark(text: String) -> String {
    if !text.contains([MARK, ESCAPE]) {
        return text;
    }
    text.replace(MARK, "<")
        .replace(LITERAL_MARK, "\u{fdd1}")
        .replace(LITERAL_ESCAPE, "\u{fdd2}")
}

/// How to spawn the persistent helper: either an explicit command
/// (`--tokenizer-command`, e.g. tools/tokenize_image.sh) or
/// `python tools/tokenize_prompt.py` (`--python` / `--tokenizer-helper`).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug)]
pub struct TokenizerCommand {
    pub python: PathBuf,
    pub helper: PathBuf,
    pub command: Option<PathBuf>,
    pub checkpoint_dir: PathBuf,
    /// Per-call reply deadline; on expiry the helper is killed and
    /// respawned and the call fails (see `PersistentTokenizer`).
    pub read_timeout: Duration,
    /// Pass `SM80_TOKENIZER_PREFIX_CACHE=1` to the helper (`--fast-tokenizer-ipc`).
    pub prefix_cache: bool,
}

type LineResult = Result<String, String>;
type WriteResult = Result<(), String>;

/// Write side of the helper: a thread owns the blocking stdin pipe so a wedged helper (full
/// pipe buffer, never reading) cannot block the worker past the deadline.
struct Writer {
    lines: mpsc::Sender<String>,
    acks: mpsc::Receiver<WriteResult>,
}

static CONTAINER_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn spawn_writer(mut stdin: ChildStdin) -> Writer {
    let (line_tx, line_rx) = mpsc::channel::<String>();
    let (ack_tx, ack_rx) = mpsc::channel::<WriteResult>();
    std::thread::spawn(move || {
        for line in line_rx {
            let result = writeln!(stdin, "{line}")
                .and_then(|()| stdin.flush())
                .map_err(|e| format!("tokenizer write failed: {e}"));
            let failed = result.is_err();
            if ack_tx.send(result).is_err() || failed {
                break;
            }
        }
    });
    Writer {
        lines: line_tx,
        acks: ack_rx,
    }
}

impl TokenizerCommand {
    fn spawn(
        &self,
    ) -> Result<
        (
            Child,
            ChildStdin,
            mpsc::Receiver<LineResult>,
            Option<String>,
        ),
        String,
    > {
        // tools/tokenize_image.sh names its container from this variable so a timed-out
        // helper can be `docker kill`ed (SIGKILL to the wrapper would orphan sudo/docker).
        let mut container = None;
        let mut command = if let Some(path) = &self.command {
            let name = format!(
                "sm80-tok-{}-{}",
                std::process::id(),
                CONTAINER_SEQUENCE.fetch_add(1, Ordering::Relaxed)
            );
            let mut command = Command::new(path);
            command.env("SM80_TOKENIZER_CONTAINER", &name);
            container = Some(name);
            command
        } else {
            let mut command = Command::new(&self.python);
            command.arg(&self.helper);
            command
        };
        if self.prefix_cache {
            command.env("SM80_TOKENIZER_PREFIX_CACHE", "2");
        }
        let mut child = command
            .arg("--checkpoint-dir")
            .arg(&self.checkpoint_dir)
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("could not spawn the tokenizer helper: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "tokenizer helper has no stdin".to_owned())?;
        let stdout: ChildStdout = child
            .stdout
            .take()
            .ok_or_else(|| "tokenizer helper has no stdout".to_owned())?;
        // A reader thread owns the blocking pipe so callers can bound
        // every reply with recv_timeout; it exits on EOF/kill.
        let (tx, rx) = mpsc::channel::<LineResult>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                let result = match reader.read_line(&mut line) {
                    Ok(0) => Err("tokenizer helper exited".to_owned()),
                    Ok(_) => Ok(line),
                    Err(error) => Err(format!("tokenizer read failed: {error}")),
                };
                let done = result.is_err();
                if tx.send(result).is_err() || done {
                    break;
                }
            }
        });
        Ok((child, stdin, rx, container))
    }
}

/// One long-lived helper process; a transport-failed call is retried
/// once against a freshly spawned helper. A call that exceeds
/// `spec.read_timeout` is not retried (it would likely time out again):
/// the helper is killed and respawned so the next request starts clean,
/// and this call fails with [`TokenizerError::Timeout`].
pub struct PersistentTokenizer {
    scalar_decode_only: bool,
    spec: TokenizerCommand,
    child: Option<Child>,
    writer: Option<Writer>,
    lines: Option<mpsc::Receiver<LineResult>>,
    container: Option<String>,
}

impl PersistentTokenizer {
    pub fn new(spec: TokenizerCommand) -> Result<Self, String> {
        let mut tokenizer = Self {
            scalar_decode_only: false,
            spec,
            child: None,
            writer: None,
            lines: None,
            container: None,
        };
        tokenizer.respawn()?;
        // The splitters act on marked tags only: with a helper that cannot
        // mark them no reply would ever close its thinking or return a
        // tool call, silently. A helper from an older tree fails here.
        tokenizer
            .call_once(&json!({"op": "decode_marked", "ids": []}), parse_response)
            .map_err(|error| {
                format!(
                    "the tokenizer helper does not answer decode_marked ({error}); \
                     the server binary and tools/tokenize_prompt.py must come from the same tree"
                )
            })?;
        Ok(tokenizer)
    }

    fn respawn(&mut self) -> Result<(), String> {
        self.kill();
        let (child, stdin, lines, container) = self.spec.spawn()?;
        self.child = Some(child);
        self.writer = Some(spawn_writer(stdin));
        self.lines = Some(lines);
        self.container = container;
        Ok(())
    }

    fn kill(&mut self) {
        self.writer = None;
        self.lines = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let (Some(name), Some(path)) = (self.container.take(), &self.spec.command) {
            let _ = Command::new(path)
                .arg("--kill-container")
                .arg(&name)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    fn call_once<T>(
        &mut self,
        request: &Value,
        parse: fn(&str) -> Result<T, TokenizerError>,
    ) -> Result<T, TokenizerError> {
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper is not running"))?;
        writer
            .lines
            .send(request.to_string())
            .map_err(|_| TokenizerError::unavailable("tokenizer helper is not running"))?;
        match writer.acks.recv_timeout(self.spec.read_timeout) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(TokenizerError::unavailable(error)),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(TokenizerError::unavailable("tokenizer helper exited"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let timeout = self.spec.read_timeout;
                return Err(match self.respawn() {
                    Ok(()) => TokenizerError::Timeout(format!(
                        "tokenizer helper did not accept the request within {timeout:?}; killed and respawned"
                    )),
                    Err(error) => TokenizerError::unavailable(format!(
                        "tokenizer helper write timed out after {timeout:?}; respawn failed: {error}"
                    )),
                });
            }
        }
        let lines = self
            .lines
            .as_ref()
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper is not running"))?;
        let line = match lines.recv_timeout(self.spec.read_timeout) {
            Ok(Ok(line)) => line,
            Ok(Err(error)) => return Err(TokenizerError::unavailable(error)),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(TokenizerError::unavailable("tokenizer helper exited"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let timeout = self.spec.read_timeout;
                // Kill + respawn for the next request; this one fails.
                match self.respawn() {
                    Ok(()) => {
                        return Err(TokenizerError::Timeout(format!(
                            "tokenizer helper did not reply within {timeout:?}; killed and respawned"
                        )));
                    }
                    Err(error) => {
                        return Err(TokenizerError::unavailable(format!(
                            "tokenizer helper timed out after {timeout:?}; respawn failed: {error}"
                        )));
                    }
                }
            }
        };
        parse(line.trim())
    }

    fn call<T>(
        &mut self,
        request: &Value,
        parse: fn(&str) -> Result<T, TokenizerError>,
    ) -> Result<T, TokenizerError> {
        match self.call_once(request, parse) {
            Ok(response) => Ok(response),
            // Helper-level errors are input problems on a live process;
            // timeouts already respawned inside call_once. Neither retries.
            Err(error @ (TokenizerError::Helper(_) | TokenizerError::Timeout(_))) => Err(error),
            Err(first) => {
                self.respawn().map_err(|e| {
                    TokenizerError::unavailable(format!("{first}; respawn failed: {e}"))
                })?;
                self.call_once(request, parse)
            }
        }
    }
}

impl Drop for PersistentTokenizer {
    fn drop(&mut self) {
        self.kill();
    }
}

fn parse_response(line: &str) -> Result<Value, TokenizerError> {
    let response: Value = serde_json::from_str(line).map_err(|e| {
        TokenizerError::unavailable(format!("tokenizer returned invalid JSON: {e}"))
    })?;
    if let Some(error) = response.get("error").and_then(Value::as_str) {
        return Err(TokenizerError::helper(format!("tokenizer helper: {error}")));
    }
    Ok(response)
}

enum PromptResponse {
    Ids(Vec<i64>),
    Other(Value),
}

fn parse_prompt_response(line: &str) -> Result<PromptResponse, TokenizerError> {
    if let Some(ids) = parse_python_prompt_ids(line) {
        return Ok(PromptResponse::Ids(ids));
    }
    parse_response(line).map(PromptResponse::Other)
}

fn parse_python_prompt_ids(line: &str) -> Option<Vec<i64>> {
    // Python emits this wrapper and comma-space separators. Limit the
    // accumulator to nine digits. Other replies go through the JSON parser.
    let mut input = line
        .strip_prefix(r#"{"prompt_ids": ["#)?
        .strip_suffix("]}")?
        .as_bytes();
    let mut ids = Vec::new();
    if input.is_empty() {
        return Some(ids);
    }
    loop {
        let [first @ b'0'..=b'9', rest @ ..] = input else {
            return None;
        };
        let mut id = i64::from(first - b'0');
        input = rest;
        if id != 0 {
            for _ in 0..8 {
                let [digit @ b'0'..=b'9', rest @ ..] = input else {
                    break;
                };
                id = 10 * id + i64::from(digit - b'0');
                input = rest;
            }
        }
        ids.push(id);
        if input.is_empty() {
            return Some(ids);
        }
        input = input.strip_prefix(b", ")?;
    }
}

impl PromptResponse {
    fn into_ids(self) -> Result<Vec<i64>, TokenizerError> {
        let ids = match self {
            Self::Ids(ids) => ids,
            Self::Other(response) => response["prompt_ids"]
                .as_array()
                .ok_or_else(|| {
                    TokenizerError::unavailable("tokenizer helper returned no prompt_ids")
                })?
                .iter()
                .map(|id| {
                    id.as_i64().ok_or_else(|| {
                        TokenizerError::unavailable("tokenizer returned a non-integer id")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if ids.is_empty() {
            return Err(TokenizerError::helper("the templated prompt is empty"));
        }
        Ok(ids)
    }
}

impl Tokenizer for PersistentTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        let messages: Vec<Value> = messages.iter().map(Message::to_json).collect();
        self.call(
            &json!({
                "op": "encode_chat",
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": chat_template_kwargs,
            }),
            parse_prompt_response,
        )?
        .into_ids()
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let response = self.call(&json!({"op": "decode_marked", "ids": ids}), parse_response)?;
        response["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| TokenizerError::unavailable("tokenizer helper returned no text"))
    }

    fn decode_marked_batch(&mut self, rows: &[&[i32]]) -> Vec<DecodedRow> {
        if self.scalar_decode_only
            || rows.len() < 2
            || rows.len() > MAX_DECODE_ROWS
            || rows.iter().map(|row| row.len()).sum::<usize>() > MAX_BATCH_IDS
        {
            return rows.iter().map(|ids| self.decode(ids)).collect();
        }
        let response = match self.call(
            &json!({"op": "decode_marked_batch", "rows": rows}),
            parse_response,
        ) {
            Ok(value) if value.get("rows").is_some() => value,
            // Legacy helpers either reject the operation or return their scalar response.
            Err(TokenizerError::Helper(_)) | Ok(_) => {
                self.scalar_decode_only = true;
                return rows.iter().map(|ids| self.decode(ids)).collect();
            }
            Err(error) => return vec![Err(error); rows.len()],
        };
        let Some(results) = response["rows"]
            .as_array()
            .filter(|r| r.len() == rows.len())
        else {
            return vec![
                Err(TokenizerError::unavailable(
                    "wrong batch decode response shape"
                ));
                rows.len()
            ];
        };
        results
            .iter()
            .map(|row| {
                if let Some(error) = row["error"].as_str() {
                    Err(TokenizerError::helper(format!("tokenizer helper: {error}")))
                } else {
                    row["text"]
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| TokenizerError::unavailable("invalid batch decode row"))
                }
            })
            .collect()
    }

    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let response = self.call(
            &json!({"op": "token_ids", "added": added, "plain": plain}),
            parse_response,
        )?;
        let malformed = || TokenizerError::unavailable("tokenizer helper returned no token ids");
        let ids = response["plain"]
            .as_array()
            .filter(|lists| lists.len() == plain.len())
            .ok_or_else(malformed)?
            .iter()
            .map(|list| {
                list.as_array()?
                    .iter()
                    .map(Value::as_i64)
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(malformed)?;
        Ok((response["added"].as_i64(), ids))
    }

    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        let response = self.call(&json!({"op": "special_token_ids"}), parse_response)?;
        response["ids"]
            .as_array()
            .and_then(|ids| ids.iter().map(Value::as_i64).collect())
            .ok_or_else(|| {
                TokenizerError::unavailable("tokenizer helper returned invalid special token IDs")
            })
    }
}

/// Byte-level mock: token ids 0..=255 are raw bytes, `SPECIAL_BASE + n`
/// are special tokens that decode to nothing. `encode_chat` concatenates
/// message contents as bytes, so prompt lengths are exact and UTF-8
/// splits across generated tokens behave like a real byte BPE. A
/// message's extra fields and each declared tool follow as their JSON
/// bytes, and `MOCK_THINKING` ends a prompt rendered with
/// `enable_thinking` true, after the bytes of any `reasoning_effort`,
/// so a test can read back what reached the tokenizer.
pub struct MockTokenizer {
    pub specials: HashMap<i32, String>,
    /// Pre-programmed encode result; overrides the byte encoding.
    pub encoded: Option<Vec<i64>>,
    pub fail_encode: bool,
    /// When true, acts as an Inkling-2 tokenizer (exposes Inkling-2 added
    /// tokens in `token_ids` and marks Inkling-2 structural tags in `decode`).
    pub inkling2: bool,
    /// Total ids passed to `decode` across calls (bounded-window checks).
    pub decoded_ids: usize,
    pub decode_calls: usize,
}

pub const MOCK_EOS: i32 = 256;
pub const MOCK_THINKING: i64 = 259;
/// The word `function` as one token, as the checkpoint's vocabulary has
/// it (the tool-call header rule needs it to be one). Only a reply that
/// holds this id uses it: text is still spelled in bytes.
pub const MOCK_FUNCTION: i32 = 264;
/// The Qwen tag tokens, by the marked text they decode to.
const MOCK_TAGS: [(i32, &str); 4] = [
    (260, "\u{fdd1}think>"),
    (261, "\u{fdd1}/think>"),
    (262, "\u{fdd1}tool_call>"),
    (263, "\u{fdd1}/tool_call>"),
];

/// Mock Inkling-2 structural token ids (matching `inkling2.rs` markers).
pub const MOCK_INKLING2_MESSAGE_MODEL: i32 = 270;
pub const MOCK_INKLING2_CONTENT_THINKING: i32 = 271;
pub const MOCK_INKLING2_CONTENT_TEXT: i32 = 272;
pub const MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON: i32 = 273;
pub const MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT: i32 = 274;
pub const MOCK_INKLING2_CONTENT_TOOL_ERROR: i32 = 275;
pub const MOCK_INKLING2_END_MESSAGE: i32 = 276;
pub const MOCK_INKLING2_END_SAMPLING: i32 = 277;
pub const MOCK_INKLING2_EOT: i32 = 278;
pub const MOCK_INKLING2_MESSAGE_USER: i32 = 279;
pub const MOCK_INKLING2_MESSAGE_SYSTEM: i32 = 280;
pub const MOCK_INKLING2_MESSAGE_TOOL: i32 = 281;
pub const MOCK_INKLING2_CONTENT_IMAGE: i32 = 282;
pub const MOCK_INKLING2_CONTENT_XML: i32 = 283;
pub const MOCK_INKLING2_BEGIN_OF_TEXT: i32 = 284;

const MOCK_INKLING2_TAGS: [(i32, &str); 8] = [
    (MOCK_INKLING2_MESSAGE_MODEL, super::inkling2::MESSAGE_MODEL),
    (
        MOCK_INKLING2_CONTENT_THINKING,
        super::inkling2::CONTENT_THINKING,
    ),
    (MOCK_INKLING2_CONTENT_TEXT, super::inkling2::CONTENT_TEXT),
    (
        MOCK_INKLING2_CONTENT_INVOKE_TOOL_JSON,
        super::inkling2::CONTENT_INVOKE_TOOL_JSON,
    ),
    (
        MOCK_INKLING2_CONTENT_INVOKE_TOOL_TEXT,
        super::inkling2::CONTENT_INVOKE_TOOL_TEXT,
    ),
    (
        MOCK_INKLING2_CONTENT_TOOL_ERROR,
        super::inkling2::CONTENT_TOOL_ERROR,
    ),
    (MOCK_INKLING2_END_MESSAGE, super::inkling2::END_MESSAGE),
    (
        MOCK_INKLING2_END_SAMPLING,
        super::inkling2::CONTENT_MODEL_END_SAMPLING,
    ),
];

impl MockTokenizer {
    pub fn inkling2() -> Self {
        use super::inkling2;

        let specials = MOCK_INKLING2_TAGS
            .into_iter()
            .map(|(id, marked)| (id, marked.replace(MARK, "<")))
            .chain(
                [
                    (MOCK_INKLING2_EOT, inkling2::RAW_END_OF_TEXT),
                    (MOCK_INKLING2_MESSAGE_USER, inkling2::RAW_MESSAGE_USER),
                    (MOCK_INKLING2_MESSAGE_SYSTEM, inkling2::RAW_MESSAGE_SYSTEM),
                    (MOCK_INKLING2_MESSAGE_TOOL, inkling2::RAW_MESSAGE_TOOL),
                    (MOCK_INKLING2_CONTENT_IMAGE, inkling2::RAW_CONTENT_IMAGE),
                    (MOCK_INKLING2_CONTENT_XML, inkling2::RAW_CONTENT_XML),
                    (MOCK_INKLING2_BEGIN_OF_TEXT, inkling2::RAW_BEGIN_OF_TEXT),
                ]
                .map(|(id, raw)| (id, raw.to_owned())),
            )
            .collect();
        Self {
            specials,
            inkling2: true,
            ..Self::default()
        }
    }
}

impl Default for MockTokenizer {
    fn default() -> Self {
        Self {
            specials: HashMap::from([(MOCK_EOS, "<|im_end|>".to_owned())]),
            encoded: None,
            fail_encode: false,
            inkling2: false,
            decoded_ids: 0,
            decode_calls: 0,
        }
    }
}

impl Tokenizer for MockTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        if self.fail_encode {
            return Err(TokenizerError::helper("mock tokenizer encode failure"));
        }
        if let Some(ids) = &self.encoded {
            return Ok(ids.clone());
        }
        // One marker token per message plus the content bytes, so prompt
        // token counts in tests are obvious: sum(1 + len(content bytes)).
        let mut ids = Vec::new();
        for message in messages {
            ids.push(257);
            ids.extend(message.content.bytes().map(i64::from));
            if !message.extra.is_empty() {
                let extra = Value::Object(message.extra.clone()).to_string();
                ids.extend(extra.bytes().map(i64::from));
            }
        }
        for tool in tools {
            ids.push(258);
            ids.extend(tool.to_string().bytes().map(i64::from));
        }
        if let Some(kwargs) = chat_template_kwargs {
            if let Some(level) = kwargs["reasoning_effort"].as_str() {
                ids.extend(level.bytes().map(i64::from));
            } else if let Some(level) = kwargs["reasoning_effort"].as_f64() {
                ids.extend(level.to_string().bytes().map(i64::from));
            }
            if kwargs["enable_thinking"] == true {
                ids.push(MOCK_THINKING);
            }
        }
        if ids.is_empty() {
            return Err(TokenizerError::helper("the templated prompt is empty"));
        }
        Ok(ids)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.decode_calls += 1;
        self.decoded_ids += ids.len();
        let active_tags: &[(i32, &str)] = if self.inkling2 {
            &MOCK_INKLING2_TAGS
        } else {
            &MOCK_TAGS
        };
        let tag = |id: &i32| active_tags.iter().find(|(tag, _)| tag == id);
        let mut text = String::new();
        // Runs of byte ids around the tag tokens, as the helper decodes.
        for run in ids.split_inclusive(|id| tag(id).is_some()) {
            let bytes: Vec<u8> = run
                .iter()
                .flat_map(|id| match *id {
                    0..=255 => vec![*id as u8],
                    MOCK_FUNCTION => b"function".to_vec(),
                    _ => Vec::new(),
                })
                .collect();
            // Lossy on purpose: an incomplete trailing sequence becomes
            // U+FFFD, exactly the signal PrefixDetokenizer holds back.
            text.push_str(
                &String::from_utf8_lossy(&bytes)
                    .replace(ESCAPE, LITERAL_ESCAPE)
                    .replace(MARK, LITERAL_MARK),
            );
            if let Some((_, marked)) = run.last().and_then(tag) {
                text.push_str(marked);
            }
        }
        Ok(text)
    }

    fn token_ids(
        &mut self,
        added: &str,
        plain: &[&str],
    ) -> Result<(Option<i64>, Vec<Vec<i64>>), TokenizerError> {
        let tag = if self.inkling2 {
            self.specials
                .iter()
                .find(|(_, raw)| raw.as_str() == added)
                .map(|(id, _)| i64::from(*id))
        } else {
            MOCK_TAGS
                .iter()
                .find(|(_, marked)| marked.replace(MARK, "<") == added)
                .map(|(id, _)| i64::from(*id))
        };
        let ids = plain
            .iter()
            .map(|text| match *text {
                "function" => vec![i64::from(MOCK_FUNCTION)],
                text => text.bytes().map(i64::from).collect(),
            })
            .collect();
        Ok((tag, ids))
    }

    fn special_token_ids(&mut self) -> Result<Vec<i64>, TokenizerError> {
        let mut ids: Vec<_> = self.specials.keys().copied().map(i64::from).collect();
        ids.sort_unstable();
        Ok(ids)
    }
}

/// Shared control for [`ControlledMockTokenizer`]: tests hold an `Arc`
/// to gate, delay, or fail `decode` calls while the tokenizer itself is
/// owned by the (possibly separate) detokenization thread. Encoding is
/// never gated, so admission stays fast while detokenization lags.
pub struct DetokControl {
    gate_open: std::sync::Mutex<bool>,
    gate_cvar: std::sync::Condvar,
    fail_token: std::sync::Mutex<Option<i32>>,
    delay: std::sync::Mutex<Duration>,
    pub decode_started: AtomicU64,
}

impl DetokControl {
    pub fn new(gate_open: bool) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            gate_open: std::sync::Mutex::new(gate_open),
            gate_cvar: std::sync::Condvar::new(),
            fail_token: std::sync::Mutex::new(None),
            delay: std::sync::Mutex::new(Duration::ZERO),
            decode_started: AtomicU64::new(0),
        })
    }

    pub fn release_gate(&self) {
        *self.gate_open.lock().unwrap() = true;
        self.gate_cvar.notify_all();
    }

    pub fn set_fail_token(&self, token: Option<i32>) {
        *self.fail_token.lock().unwrap() = token;
    }

    pub fn set_delay(&self, delay: Duration) {
        *self.delay.lock().unwrap() = delay;
    }

    fn wait_gate(&self) {
        let mut open = self.gate_open.lock().unwrap();
        while !*open {
            open = self.gate_cvar.wait(open).unwrap();
        }
    }
}

/// A [`MockTokenizer`] whose `decode` can block, sleep, or fail on a
/// chosen token id, driven through a shared [`DetokControl`]. Failing on
/// a token fails only requests whose decode window contains it, which
/// lets HTTP tests fail exactly one concurrent request. Every `decode`
/// increments `control.decode_started` *before* waiting on the gate, so
/// a test can prove detokenization is blocked while other work proceeds.
pub struct ControlledMockTokenizer {
    pub inner: MockTokenizer,
    pub control: std::sync::Arc<DetokControl>,
}

impl Tokenizer for ControlledMockTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, TokenizerError> {
        self.inner
            .encode_chat(messages, tools, chat_template_kwargs)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        self.control.decode_started.fetch_add(1, Ordering::Relaxed);
        self.control.wait_gate();
        let delay = *self.control.delay.lock().unwrap();
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        if let Some(token) = *self.control.fail_token.lock().unwrap()
            && ids.contains(&token)
        {
            return Err(TokenizerError::helper(
                "controlled mock decode failure".to_owned(),
            ));
        }
        self.inner.decode(ids)
    }
}

/// Token ids for a mock reply string plus a trailing mock EOS. A tag
/// written marked (`"\u{fdd1}/think>"`) is its token; anything else,
/// the same tag as plain text included, is spelled out in byte ids. So
/// a reply without a lone `MARK` or `ESCAPE` decodes to `text`.
pub fn mock_reply_ids(text: &str) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let len = match MOCK_TAGS.iter().find(|(_, tag)| rest.starts_with(tag)) {
            Some((id, tag)) => {
                ids.push(*id);
                tag.len()
            }
            None => {
                ids.extend(rest[..first.len_utf8()].bytes().map(i32::from));
                first.len_utf8()
            }
        };
        rest = &rest[len..];
    }
    ids.push(MOCK_EOS);
    ids
}

/// Token ids for a mock Inkling-2 reply string plus a trailing
/// `<|content_model_end_sampling|>` EOS if not already present. Marked tags
/// (`"\u{fdd1}|content_thinking|>"`, etc.) become their mock special token
/// ids; anything else (including plain-text `"<|content_thinking|>"`) is
/// spelled out in byte ids.
pub fn mock_inkling2_reply_ids(text: &str) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let len = match MOCK_INKLING2_TAGS
            .iter()
            .find(|(_, tag)| rest.starts_with(tag))
        {
            Some((id, tag)) => {
                ids.push(*id);
                tag.len()
            }
            None => {
                ids.extend(rest[..first.len_utf8()].bytes().map(i32::from));
                first.len_utf8()
            }
        };
        rest = &rest[len..];
    }
    if ids.last() != Some(&MOCK_INKLING2_END_SAMPLING) {
        ids.push(MOCK_INKLING2_END_SAMPLING);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_replies_preserve_helper_error_and_id_validation() {
        let ids = |line: &str| parse_prompt_response(line)?.into_ids();
        assert_eq!(
            ids(r#"{"prompt_ids": [0, 9, 999999999]}"#).unwrap(),
            [0, 9, 999999999]
        );
        assert_eq!(
            ids(r#"{"prompt_ids": [1000000000, -9223372036854775808, 9223372036854775807]}"#)
                .unwrap(),
            [1_000_000_000, i64::MIN, i64::MAX]
        );
        assert_eq!(
            ids(r#"{"error": null, "prompt_ids": [false], "prompt\u005fids": [7], "extra": {}}"#)
                .unwrap(),
            [7]
        );
        assert_eq!(
            ids(r#"{"prompt_ids": [false], "error": "template blew up"}"#),
            Err(TokenizerError::helper("tokenizer helper: template blew up"))
        );
        assert_eq!(
            ids(r#"{"prompt_ids": []}"#),
            Err(TokenizerError::helper("the templated prompt is empty"))
        );
        for line in [
            r#"{"prompt_ids": [-0]}"#,
            r#"{"prompt_ids": [1e0]}"#,
            r#"{"prompt_ids": [9223372036854775808]}"#,
            r#"{"prompt_ids": [false]}"#,
        ] {
            assert_eq!(
                ids(line),
                Err(TokenizerError::unavailable(
                    "tokenizer returned a non-integer id"
                ))
            );
        }
        for line in [r#"{"prompt_ids": null}"#, "[[1]]"] {
            assert_eq!(
                ids(line),
                Err(TokenizerError::unavailable(
                    "tokenizer helper returned no prompt_ids"
                ))
            );
        }
        for invalid in [
            r#"{"prompt_ids": [1, ]}"#,
            r#"{"prompt_ids": [01]}"#,
            r#"{"prompt_ids": [1, 2]} trailing]}"#,
        ] {
            assert_eq!(
                ids(invalid).unwrap_err(),
                parse_response(invalid).unwrap_err()
            );
        }
    }

    #[test]
    fn mock_tokenizer_round_trips_and_splits_utf8() {
        let mut tokenizer = MockTokenizer::default();
        let ids = tokenizer
            .encode_chat(
                &[Message {
                    role: "user".into(),
                    content: "hé".into(),
                    extra: serde_json::Map::new(),
                }],
                &[],
                None,
            )
            .unwrap();
        assert_eq!(ids, [257, b'h' as i64, 0xC3, 0xA9]);
        // Half of 'é' decodes lossy; the full pair is exact; EOS is silent.
        assert_eq!(tokenizer.decode(&[0xC3]).unwrap(), "\u{fffd}");
        assert_eq!(tokenizer.decode(&[0xC3, 0xA9, MOCK_EOS]).unwrap(), "é");
        // The one word token, and the ids the header rule asks for.
        assert_eq!(
            tokenizer.decode(&[60, MOCK_FUNCTION, 61]).unwrap(),
            "<function="
        );
        assert_eq!(
            tokenizer
                .token_ids("</think>", &["function", "ab"])
                .unwrap(),
            (Some(261), vec![vec![264], vec![97, 98]])
        );
        assert_eq!(tokenizer.token_ids("function", &[]).unwrap().0, None);
    }

    #[test]
    fn mock_tokenizer_marks_tag_tokens_only() {
        let mut tokenizer = MockTokenizer::default();
        for (id, marked) in MOCK_TAGS {
            let plain = marked.replace(MARK, "<");
            let reply = format!("quoted {plain} then {marked}é");
            let ids = mock_reply_ids(&reply);
            assert_eq!(ids.iter().filter(|other| **other > 255).count(), 2);
            assert!(ids.contains(&id));
            assert_eq!(tokenizer.decode(&ids).unwrap(), reply);
            assert_eq!(unmark(reply), format!("quoted {plain} then {plain}é"));
        }
        // A mark or an escape the model wrote, spelled in byte ids, is
        // neither, and comes back.
        let literal = "a\u{fdd1}/think>\u{fdd2}1\u{fdd2}\u{fdd2}2\u{fdd1}";
        let bytes: Vec<i32> = literal.bytes().map(i32::from).collect();
        let decoded = tokenizer.decode(&bytes).unwrap();
        assert_eq!(
            decoded,
            "a\u{fdd2}1/think>\u{fdd2}21\u{fdd2}2\u{fdd2}22\u{fdd2}1"
        );
        assert_eq!(unmark(decoded), literal);
        // A character split by a tag token stays split, as in the
        // helper: the tag is ASCII and ends the byte run.
        assert_eq!(
            tokenizer.decode(&[0xC3, 261, 0xA9]).unwrap(),
            "\u{fffd}\u{fdd1}/think>\u{fffd}"
        );
    }

    #[test]
    fn persistent_tokenizer_speaks_the_line_protocol() {
        // A tiny shell stand-in for tools/tokenize_prompt.py --serve, so
        // the spawn/line/error/respawn paths run without a checkpoint.
        let dir = std::env::temp_dir().join(format!("sm80-serve-tok-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake_tokenizer.py");
        std::fs::write(
            &script,
            "import json,sys\n\
             for line in sys.stdin:\n\
             \x20   r=json.loads(line)\n\
             \x20   if r.get('explode'): sys.exit(3)\n\
             \x20   op=r['op']\n\
             \x20   out={'prompt_ids':[4,5]} if op=='encode_chat' else {'text':'ok'}\n\
             \x20   if op=='decode_marked_batch' and r['rows'][0]==[3]: out={'rows':[{'text':'batch row'}, {'error':'bad row'}]}\n\
             \x20   if op=='decode': out={'error':'this server must ask for decode_marked'}\n\
             \x20   if op=='token_ids': out={'added':7 if r['added']=='<tool_call>' else None,'plain':[[1],[2,3]]}\n\
             \x20   if op=='special_token_ids': out={'ids':[7,199998]}\n\
             \x20   if r.get('ids')==[2]: out={'text':'a\\ufdd1/think>\\ufdd21\\ufdd22'}\n\
             \x20   if r.get('tools'): out={'prompt_ids':list(json.dumps([r['messages'],r['tools']]).encode())}\n\
             \x20   if r.get('bad'): out={'error':'template blew up'}\n\
             \x20   print(json.dumps(out,ensure_ascii=False),flush=True)\n",
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script.clone(),
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_secs(5),
            prefix_cache: false,
        };
        let mut tokenizer = PersistentTokenizer::new(spec).unwrap();
        let mut messages = vec![Message {
            role: "user".into(),
            content: "hi".into(),
            extra: serde_json::Map::new(),
        }];
        assert_eq!(tokenizer.encode_chat(&messages, &[], None).unwrap(), [4, 5]);
        // Tools and a message's extra fields reach the helper as sent:
        // this stand-in answers a tools request with the bytes it got.
        let tools = [json!({"type": "function", "function": {"name": "get_weather"}})];
        let call = json!({"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": {"city": "Paris"}}});
        messages.push(Message {
            role: "assistant".into(),
            content: String::new(),
            extra: serde_json::Map::from_iter([("tool_calls".to_owned(), json!([call]))]),
        });
        let echoed = tokenizer.encode_chat(&messages, &tools, None).unwrap();
        let echoed: Vec<u8> = echoed.iter().map(|id| *id as u8).collect();
        assert_eq!(
            serde_json::from_slice::<Value>(&echoed).unwrap(),
            json!([
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                ],
                tools,
            ])
        );
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        // Marks and escapes cross the line protocol as the helper
        // prints them, raw UTF-8.
        let marked = tokenizer.decode(&[2]).unwrap();
        assert_eq!(marked, "a\u{fdd1}/think>\u{fdd2}1\u{fdd2}2");
        assert_eq!(unmark(marked), "a</think>\u{fdd1}\u{fdd2}");
        assert_eq!(
            tokenizer.decode_marked_batch(&[&[3], &[2]]),
            [
                Ok("batch row".into()),
                Err(TokenizerError::helper("tokenizer helper: bad row"))
            ]
        );
        assert!(!tokenizer.scalar_decode_only);
        assert_eq!(
            tokenizer.decode_marked_batch(&[&[1], &[2]]),
            [
                Ok("ok".into()),
                Ok("a\u{fdd1}/think>\u{fdd2}1\u{fdd2}2".into())
            ]
        );
        assert!(tokenizer.scalar_decode_only);
        // The header-token lookup: an added token's id or none, and one
        // id list per text; an answer of another shape is an error.
        assert_eq!(
            tokenizer.token_ids("<tool_call>", &["a", "b"]).unwrap(),
            (Some(7), vec![vec![1], vec![2, 3]])
        );
        assert_eq!(tokenizer.token_ids("x", &["a", "b"]).unwrap().0, None);
        assert!(tokenizer.token_ids("<tool_call>", &["a"]).is_err());
        assert_eq!(tokenizer.special_token_ids().unwrap(), [7, 199998]);
        let error = tokenizer
            .call(
                &json!({"op": "decode_marked", "ids": [1], "bad": true}),
                parse_response,
            )
            .unwrap_err();
        assert!(error.message().contains("template blew up"), "{error}");
        assert!(matches!(error, TokenizerError::Helper(_)));
        // A crashed helper respawns once and the retry succeeds.
        let _ = tokenizer.call(
            &json!({"op": "decode_marked", "ids": [1], "explode": true}),
            parse_response,
        );
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        drop(tokenizer);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn persistent_tokenizer_times_out_kills_and_respawns() {
        let dir =
            std::env::temp_dir().join(format!("sm80-serve-tok-hang-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("hanging_tokenizer.py");
        std::fs::write(
            &script,
            "import json,sys,time\n\
             for line in sys.stdin:\n\
             \x20   r=json.loads(line)\n\
             \x20   if r.get('hang'): time.sleep(60)\n\
             \x20   print(json.dumps({'text':'ok'}),flush=True)\n",
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script,
            command: None,
            checkpoint_dir: dir.clone(),
            read_timeout: Duration::from_millis(300),
            prefix_cache: false,
        };
        let mut tokenizer = PersistentTokenizer::new(spec).unwrap();
        let started = std::time::Instant::now();
        let error = tokenizer
            .call(
                &json!({"op": "decode_marked", "ids": [1], "hang": true}),
                parse_response,
            )
            .unwrap_err();
        assert!(matches!(error, TokenizerError::Timeout(_)), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5), "timeout fired");
        // Killed + respawned: the next call succeeds on the fresh helper.
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        drop(tokenizer);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
