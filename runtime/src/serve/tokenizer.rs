//! Tokenizer access for sm80-serve. The real tokenizer is one persistent
//! Python helper (`tools/tokenize_prompt.py --serve`, usually through
//! `tools/tokenize_image.sh`) spawned once and driven over a JSON line
//! protocol; tests use [`MockTokenizer`], a byte-level stand-in whose
//! tokens split multi-byte characters exactly like a byte BPE can.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

use super::openai::Message;

pub trait Tokenizer {
    /// Applies the checkpoint chat template. `chat_template_kwargs` is the
    /// request's object (or null); `enable_thinking` defaults to false in
    /// the helper when the request does not set it.
    fn encode_chat(
        &mut self,
        messages: &[Message],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, String>;
    /// Decodes ids with special tokens skipped (EOS renders as nothing).
    fn decode(&mut self, ids: &[i32]) -> Result<String, String>;
}

/// How to spawn the persistent helper: either an explicit command
/// (`--tokenizer-command`, e.g. tools/tokenize_image.sh) or
/// `python tools/tokenize_prompt.py` (`--python` / `--tokenizer-helper`).
#[derive(Clone, Debug)]
pub struct TokenizerCommand {
    pub python: PathBuf,
    pub helper: PathBuf,
    pub command: Option<PathBuf>,
    pub checkpoint_dir: PathBuf,
}

impl TokenizerCommand {
    fn spawn(&self) -> Result<(Child, ChildStdin, BufReader<ChildStdout>), String> {
        let mut command = if let Some(path) = &self.command {
            Command::new(path)
        } else {
            let mut command = Command::new(&self.python);
            command.arg(&self.helper);
            command
        };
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
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| "tokenizer helper has no stdout".to_owned())?,
        );
        Ok((child, stdin, stdout))
    }
}

/// One long-lived helper process; a failed call is retried once against a
/// freshly spawned helper (the request that killed it is not replayed
/// beyond that single retry, and a second failure surfaces as an error).
pub struct PersistentTokenizer {
    spec: TokenizerCommand,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

impl PersistentTokenizer {
    pub fn new(spec: TokenizerCommand) -> Result<Self, String> {
        let mut tokenizer = Self {
            spec,
            child: None,
            stdin: None,
            stdout: None,
        };
        tokenizer.respawn()?;
        Ok(tokenizer)
    }

    fn respawn(&mut self) -> Result<(), String> {
        self.kill();
        let (child, stdin, stdout) = self.spec.spawn()?;
        self.child = Some(child);
        self.stdin = Some(stdin);
        self.stdout = Some(stdout);
        Ok(())
    }

    fn kill(&mut self) {
        self.stdin = None;
        self.stdout = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn call_once(&mut self, request: &Value) -> Result<Value, String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "tokenizer helper is not running".to_owned())?;
        writeln!(stdin, "{request}").map_err(|e| format!("tokenizer write failed: {e}"))?;
        stdin
            .flush()
            .map_err(|e| format!("tokenizer write failed: {e}"))?;
        let stdout = self
            .stdout
            .as_mut()
            .ok_or_else(|| "tokenizer helper is not running".to_owned())?;
        let mut line = String::new();
        let read = stdout
            .read_line(&mut line)
            .map_err(|e| format!("tokenizer read failed: {e}"))?;
        if read == 0 {
            return Err("tokenizer helper exited".to_owned());
        }
        let response: Value = serde_json::from_str(line.trim())
            .map_err(|e| format!("tokenizer returned invalid JSON: {e}"))?;
        if let Some(error) = response.get("error").and_then(Value::as_str) {
            return Err(format!("tokenizer helper: {error}"));
        }
        Ok(response)
    }

    fn call(&mut self, request: &Value) -> Result<Value, String> {
        match self.call_once(request) {
            Ok(response) => Ok(response),
            Err(first) => {
                // Helper-level errors (bad messages, template failures) come
                // back on a live process; only transport deaths respawn.
                let alive = self
                    .child
                    .as_mut()
                    .is_some_and(|child| matches!(child.try_wait(), Ok(None)));
                if alive && first.starts_with("tokenizer helper:") {
                    return Err(first);
                }
                self.respawn()
                    .map_err(|e| format!("{first}; respawn failed: {e}"))?;
                self.call_once(request)
            }
        }
    }
}

impl Drop for PersistentTokenizer {
    fn drop(&mut self) {
        self.kill();
    }
}

impl Tokenizer for PersistentTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, String> {
        let messages: Vec<Value> = messages
            .iter()
            .map(|m| json!({"role": m.role, "content": m.content}))
            .collect();
        let response = self.call(&json!({
            "op": "encode_chat",
            "messages": messages,
            "chat_template_kwargs": chat_template_kwargs,
        }))?;
        let ids = response["prompt_ids"]
            .as_array()
            .ok_or_else(|| "tokenizer helper returned no prompt_ids".to_owned())?
            .iter()
            .map(|id| {
                id.as_i64()
                    .ok_or_else(|| "tokenizer returned a non-integer id".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        if ids.is_empty() {
            return Err("the templated prompt is empty".to_owned());
        }
        Ok(ids)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let response = self.call(&json!({"op": "decode", "ids": ids}))?;
        response["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| "tokenizer helper returned no text".to_owned())
    }
}

/// Byte-level mock: token ids 0..=255 are raw bytes, `SPECIAL_BASE + n`
/// are special tokens that decode to nothing. `encode_chat` concatenates
/// message contents as bytes, so prompt lengths are exact and UTF-8
/// splits across generated tokens behave like a real byte BPE.
pub struct MockTokenizer {
    pub specials: HashMap<i32, String>,
    /// Pre-programmed encode result; overrides the byte encoding.
    pub encoded: Option<Vec<i64>>,
    pub fail_encode: bool,
}

pub const MOCK_EOS: i32 = 256;

impl Default for MockTokenizer {
    fn default() -> Self {
        Self {
            specials: HashMap::from([(MOCK_EOS, "<|im_end|>".to_owned())]),
            encoded: None,
            fail_encode: false,
        }
    }
}

impl Tokenizer for MockTokenizer {
    fn encode_chat(
        &mut self,
        messages: &[Message],
        _chat_template_kwargs: Option<&Value>,
    ) -> Result<Vec<i64>, String> {
        if self.fail_encode {
            return Err("mock tokenizer encode failure".to_owned());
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
        }
        if ids.is_empty() {
            return Err("the templated prompt is empty".to_owned());
        }
        Ok(ids)
    }

    fn decode(&mut self, ids: &[i32]) -> Result<String, String> {
        let bytes: Vec<u8> = ids
            .iter()
            .filter(|id| (0..=255).contains(*id))
            .map(|id| *id as u8)
            .collect();
        // Lossy on purpose: an incomplete trailing sequence becomes
        // U+FFFD, exactly the signal PrefixDetokenizer holds back.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Token ids for a mock reply string plus a trailing mock EOS.
pub fn mock_reply_ids(text: &str) -> Vec<i32> {
    let mut ids: Vec<i32> = text.bytes().map(i32::from).collect();
    ids.push(MOCK_EOS);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_tokenizer_round_trips_and_splits_utf8() {
        let mut tokenizer = MockTokenizer::default();
        let ids = tokenizer
            .encode_chat(
                &[Message {
                    role: "user".into(),
                    content: "hé".into(),
                }],
                None,
            )
            .unwrap();
        assert_eq!(ids, [257, b'h' as i64, 0xC3, 0xA9]);
        // Half of 'é' decodes lossy; the full pair is exact; EOS is silent.
        assert_eq!(tokenizer.decode(&[0xC3]).unwrap(), "\u{fffd}");
        assert_eq!(tokenizer.decode(&[0xC3, 0xA9, MOCK_EOS]).unwrap(), "é");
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
             \x20   if r.get('bad'): out={'error':'template blew up'}\n\
             \x20   print(json.dumps(out),flush=True)\n",
        )
        .unwrap();
        let spec = TokenizerCommand {
            python: PathBuf::from("python3"),
            helper: script.clone(),
            command: None,
            checkpoint_dir: dir.clone(),
        };
        let mut tokenizer = PersistentTokenizer::new(spec).unwrap();
        let messages = [Message {
            role: "user".into(),
            content: "hi".into(),
        }];
        assert_eq!(tokenizer.encode_chat(&messages, None).unwrap(), [4, 5]);
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        let error = tokenizer
            .call(&json!({"op": "decode", "ids": [1], "bad": true}))
            .unwrap_err();
        assert!(error.contains("template blew up"), "{error}");
        // A crashed helper respawns once and the retry succeeds.
        let _ = tokenizer.call(&json!({"op": "decode", "ids": [1], "explode": true}));
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "ok");
        drop(tokenizer);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
