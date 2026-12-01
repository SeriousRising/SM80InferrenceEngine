use serde_json::{Value, json};
use sm80_runtime::serve::openai::Message;
use sm80_runtime::serve::tokenizer::{PersistentTokenizer, Tokenizer, TokenizerCommand};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [python, helper, fixture, samples] = args.as_slice() else {
        return Err("usage: bench-prompt-id-replay PYTHON HELPER FIXTURE_DIR SAMPLES".into());
    };
    let samples: usize = samples.to_str().ok_or("invalid sample count")?.parse()?;
    let fixture = PathBuf::from(fixture);
    let request: Value = serde_json::from_slice(&fs::read(fixture.join("request.json"))?)?;
    let [message] = request["messages"]
        .as_array()
        .ok_or("missing messages")?
        .as_slice()
    else {
        return Err("expected one fixture message".into());
    };
    let messages = [Message {
        role: message["role"].as_str().ok_or("missing role")?.into(),
        content: message["content"].as_str().ok_or("missing content")?.into(),
        native_fallback: false,
        extra: Default::default(),
    }];
    let tools = request["tools"].as_array().ok_or("missing tools")?;
    let kwargs = Some(&request["chat_template_kwargs"]);
    let reply: Value = serde_json::from_slice(&fs::read(fixture.join("reply.json"))?)?;
    let expected: Vec<i64> = serde_json::from_value(reply["prompt_ids"].clone())?;

    let mut tokenizer = PersistentTokenizer::new(TokenizerCommand {
        python: python.into(),
        helper: helper.into(),
        command: None,
        checkpoint_dir: fixture,
        read_timeout: Duration::from_secs(10),
        prefix_cache: false,
        native_tokenizer: false,
        native_detokenizer: false,
    })?;
    let mut wall_ns = Vec::with_capacity(samples);
    for _ in 0..8 {
        let ids = tokenizer.encode_chat(&messages, tools, kwargs)?;
        assert!(ids == expected, "prompt IDs differ during warmup");
    }
    for _ in 0..samples {
        let start = Instant::now();
        let ids = tokenizer.encode_chat(&messages, tools, kwargs)?;
        wall_ns.push(start.elapsed().as_nanos());
        assert!(ids == expected, "prompt IDs differ during replay");
    }
    println!("{}", json!({"ids": expected.len(), "wall_ns": wall_ns}));
    Ok(())
}
