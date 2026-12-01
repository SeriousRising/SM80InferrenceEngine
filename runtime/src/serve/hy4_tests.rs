use std::{path::PathBuf, sync::OnceLock};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use serde_json::{Value, json};

use crate::executor::sample::Sampling;

use super::{
    Hy4Tokenizer, ReplyFormat, ServeConfig, Server, Tokenizer,
    hy4::{CALL, CALL_END, CALLS, CALLS_END, KEY, KEY_END, THINK, THINK_END, VALUE, VALUE_END},
    openai::{ChatRequest, SamplingPolicy, parse_chat_request_with_format},
    thinking::{Part, ReplyStream},
    tokenizer::unmark,
    tool_calls::ToolCall,
};

fn request_sampling(
    config: &ServeConfig,
    mut fields: Value,
) -> Result<Sampling, super::openai::ApiError> {
    fields["messages"] = json!([{"role":"user","content":"hi"}]);
    parse_chat_request_with_format(
        &serde_json::to_vec(&fields).unwrap(),
        &config.model,
        config.default_max_tokens,
        config.max_context,
        config.sampling_policy(),
        config.thinking,
        config.reply_format,
    )
    .map(|request| request.sampling)
}

#[test]
fn hy4_sampling_inherits_flags_or_tencent_generation_config_in_both_modes() {
    let settings = Sampling {
        temperature: 0.6,
        top_p: 0.8,
        top_k: 64,
        ..Sampling::GREEDY
    };
    let mut cfg = ServeConfig {
        reply_format: ReplyFormat::Hy4,
        single_slot_sampling: true,
        sampling: settings,
        ..ServeConfig::default()
    };
    for card in [false, true] {
        cfg.model_card_sampling = card;
        for effort in ["high", "no_think"] {
            let mut fields = json!({"reasoning_effort":effort, "seed":37});
            // d88c9df generation_config.json: do_sample=true, temperature=0.9, top_p=1, top_k=-1.
            let expected = if card {
                Sampling {
                    temperature: 0.9,
                    top_p: 1.0,
                    top_k: 120832,
                    seed: 37,
                    ..Sampling::GREEDY
                }
            } else {
                Sampling {
                    seed: 37,
                    ..settings
                }
            };
            assert_eq!(request_sampling(&cfg, fields.clone()).unwrap(), expected);
            fields["temperature"] = json!(0.75);
            fields["top_k"] = Value::Null;
            assert_eq!(
                request_sampling(&cfg, fields).unwrap(),
                Sampling {
                    temperature: 0.75,
                    ..expected
                }
            );
        }
    }
    cfg.model_card_sampling = false;
    cfg.sampling = Sampling {
        temperature: 0.0,
        top_k: 120832,
        ..Sampling::GREEDY
    };
    let greedy = request_sampling(&cfg, json!({})).unwrap();
    assert!(greedy.is_greedy());
    assert_eq!(greedy.top_k, 120832);
    assert_eq!(
        request_sampling(&cfg, json!({"temperature":0.9}))
            .unwrap()
            .top_k,
        120832
    );
    let seeded = request_sampling(&cfg, json!({"top_k":-1,"temperature":0,"seed":7})).unwrap();
    assert_eq!((seeded.top_k, seeded.seed), (120832, 7));
    cfg.sampling.presence_penalty = 1.5;
    assert_eq!(request_sampling(&cfg, json!({})).unwrap(), cfg.sampling);
    // The original serial worker has no per-request sampler.
    cfg.single_slot_sampling = false;
    assert_eq!(
        request_sampling(&cfg, json!({"presence_penalty":1.5}))
            .unwrap_err()
            .status,
        400
    );
}

#[test]
fn qwen_sampling_keeps_its_candidate_limit_and_reply_mode_defaults() {
    let mut cfg = ServeConfig {
        max_batch: 2,
        ..ServeConfig::default()
    };
    assert_eq!(request_sampling(&cfg, json!({})).unwrap(), Sampling::GREEDY);
    for fields in [
        json!({"temperature":0,"top_k":20}),
        json!({"temperature":0,"presence_penalty":1.5}),
    ] {
        assert_eq!(request_sampling(&cfg, fields).unwrap_err().status, 400);
    }
    for (raw, width) in [
        (-1, 64),
        (0, 64),
        (20, 20),
        (64, 64),
        (65, 64),
        (128, 64),
        (120833, 64),
    ] {
        assert_eq!(
            request_sampling(&cfg, json!({"temperature":0.9,"top_k":raw}))
                .unwrap()
                .top_k,
            width
        );
    }
    cfg.model_card_sampling = true;
    for (effort, temp, p, penalty) in [("high", 1.0, 0.95, 0.0), ("none", 0.7, 0.8, 1.5)] {
        let s = request_sampling(&cfg, json!({"reasoning_effort":effort})).unwrap();
        assert_eq!(
            (s.temperature, s.top_k, s.top_p, s.presence_penalty),
            (temp, 20, p, penalty)
        );
    }
    cfg.max_batch = 1;
    assert_eq!(
        request_sampling(&cfg, json!({"temperature":0.9}))
            .unwrap_err()
            .status,
        400
    );
}

fn prepared(
    body: &Value,
    format: ReplyFormat,
    thinking: bool,
) -> Result<ChatRequest, super::openai::ApiError> {
    parse_chat_request_with_format(
        &serde_json::to_vec(body).unwrap(),
        "test",
        128,
        4096,
        SamplingPolicy::GreedyOnly,
        thinking,
        format,
    )
}

#[test]
fn hy4_effort_controls_the_prompt_and_reply_together() {
    let mut body = json!({"messages":[{"role":"user","content":"hi"}]});
    for (default, top, nested, expected) in [
        (true, None, None, "high"),
        (false, None, None, "no_think"),
        (true, Some("no_think"), None, "no_think"),
        (false, Some("high"), None, "high"),
        (true, Some("high"), Some("no_think"), "no_think"),
        (false, Some("no_think"), Some("high"), "high"),
    ] {
        body["reasoning_effort"] = top.into();
        // enable_thinking is a Qwen option. The Hy4 template reads reasoning_effort.
        body["chat_template_kwargs"] = json!({"enable_thinking": false});
        if let Some(e) = nested {
            body["chat_template_kwargs"]["reasoning_effort"] = e.into();
        }
        let req = prepared(&body, ReplyFormat::Hy4, default).unwrap();
        assert_eq!(req.thinking, expected != "no_think");
        assert_eq!(
            req.chat_template_kwargs.unwrap()["reasoning_effort"],
            expected
        );
    }
    body["chat_template_kwargs"] = json!({"reasoning_effort":"medium"});
    assert_eq!(
        prepared(&body, ReplyFormat::Hy4, true).unwrap_err().status,
        400
    );
    body["chat_template_kwargs"] = json!({});
    assert_eq!(
        prepared(&body, ReplyFormat::Qwen, false)
            .unwrap_err()
            .status,
        400
    );
    body["reasoning_effort"] = "high".into();
    let req = prepared(&body, ReplyFormat::Qwen, false).unwrap();
    assert_eq!(
        req.chat_template_kwargs.unwrap()["reasoning_effort"],
        "xhigh"
    );
}

fn tools() -> Vec<Value> {
    vec![
        json!({"type":"function","function":{"name":"record","parameters":{
        "type":"object", "$defs":{"counter":{"type":"integer"}},
        "properties":{
            " count ":{"$ref":"#/$defs/counter"}, "city":{"type":"string"},
            "flag":{"type":"boolean"}, "options":{"anyOf":[{"type":"string"},{"type":"object"}]},
            "optional":{"type":["null","string"]}
        }}}}),
    ]
}

#[test]
fn hy4_json_matches_python_decimal_boundaries_and_halfway_rounding() {
    let halfway = 1_219_257_003_517_627.0 + 0.25;
    let values = json!([1e-4, 1e-5, -2.5e-5, 1e-6, 1e16, -0.0, halfway]);
    assert_eq!(
        super::hy4::python_json(&values),
        "[0.0001, 1e-05, -2.5e-05, 1e-06, 1e+16, -0.0, 1219257003517627.2]"
    );
}

fn marked_call(name: &str, params: &[(&str, &str)]) -> String {
    let mut text = format!("{}{name}", CALL.marked);
    for (key, value) in params {
        text.push_str(
            &[
                KEY.marked,
                key,
                KEY_END.marked,
                VALUE.marked,
                value,
                VALUE_END.marked,
            ]
            .concat(),
        );
    }
    text.push_str(CALL_END.marked);
    text
}

fn collect(thinking: bool, tools: Vec<Value>, chunks: &[&str]) -> (String, String, Vec<ToolCall>) {
    let mut parser = ReplyStream::with_format(ReplyFormat::Hy4, thinking, tools);
    let mut parts: Vec<_> = chunks.iter().flat_map(|s| parser.push(s)).collect();
    parts.extend(parser.finish());
    let (mut thought, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for p in parts {
        match p {
            Part::Reasoning(text) => thought.push_str(&text),
            Part::Content(text) => content.push_str(&text),
            Part::Call(call) => calls.push(call),
        }
    }
    (thought, content, calls)
}

#[test]
fn hy4_upstream_reasoning_and_tool_cases_at_every_character_boundary() {
    // vLLM 683e390, rust/src/parser/src/unified/hy/hy_v4.rs and
    // tests/tool_parsers/test_hy_v4_tool_parser.py (exact whitespace in keys).
    let record = marked_call(
        "record",
        &[
            ("city", " 上海 "),
            (" count ", "007"),
            ("flag", "TRUE"),
            ("options", r#"{"x": 1}"#),
            ("optional", "null"),
            ("unspecified", "123"),
        ],
    );
    let empty = marked_call("get_current_date", &[]);
    let calls = vec![
        ToolCall {name:"record".into(), arguments:r#"{"city": " 上海 ", " count ": 7, "flag": true, "options": {"x": 1}, "optional": null, "unspecified": "123"}"#.into()},
        ToolCall {name:"get_current_date".into(), arguments:"{}".into()},
    ];
    for (thinking, prefix, reason) in [
        (
            true,
            [THINK.marked, "\n推理\n", THINK_END.marked, "\nanswer "].concat(),
            "\n推理\n",
        ),
        (false, "\nanswer ".into(), ""),
    ] {
        let reply = [
            prefix.as_str(),
            CALLS.marked,
            &record,
            &empty,
            CALLS_END.marked,
            "discarded trailer",
        ]
        .concat();
        let expected = (reason.to_owned(), "\nanswer ".to_owned(), calls.clone());
        for (at, _) in reply.char_indices() {
            assert_eq!(
                collect(thinking, tools(), &[&reply[..at], &reply[at..]]),
                expected,
                "at {at}"
            );
        }
        let chars: Vec<_> = reply
            .char_indices()
            .map(|(i, c)| &reply[i..i + c.len_utf8()])
            .collect();
        assert_eq!(collect(thinking, tools(), &chars), expected);
    }
    let counted = super::hy4_reply::reasoning_tokens;
    assert_eq!(counted(&[THINK.id, 1, 2, THINK_END.id, 3], true), 2);
    assert_eq!(counted(&[1, 2, THINK_END.id, 3], true), 2);
    assert_eq!(counted(&[THINK.id, 1, 2], true), 2);
    assert_eq!(counted(&[THINK_END.id, 1, 2], false), 0);
    let mut parser = ReplyStream::with_format(ReplyFormat::Hy4, false, tools());
    assert_eq!(
        parser.push("ordinary <tool_calls:opensource>"),
        vec![Part::Content("ordinary <tool_calls:opensource>".into())]
    );
    assert_eq!(parser.push(&record), vec![Part::Call(calls[0].clone())]);
    assert_eq!(
        collect(true, vec![], &["still reasoning</think:open"]).0,
        "still reasoning</think:open"
    );
    let malformed = [CALLS.marked, CALL.marked, "partial"].concat();
    assert_eq!(collect(false, tools(), &[&malformed]).1, unmark(malformed));
    assert_eq!(
        collect(false, vec![], &[THINK_END.marked, &record]).1,
        unmark([THINK_END.marked, &record].concat())
    );
}

#[test]
fn hy4_strict_buffered_output_recovers_bare_calls_and_retains_malformed_text() {
    let call = marked_call("record", &[(" count ", "42")]);
    let complete =
        |text: &str| ReplyStream::with_format(ReplyFormat::Hy4, false, tools()).complete(text);
    let expected = Part::Call(ToolCall {
        name: "record".into(),
        arguments: r#"{" count ": 42}"#.into(),
    });
    assert_eq!(complete(&call), vec![expected.clone()]);
    assert_eq!(
        complete(&["prefix", CALLS.marked, &call, CALLS_END.marked, "tail"].concat()),
        vec![Part::Content("prefix".into()), expected]
    );
    for invalid in [
        [CALLS.marked, &call].concat(),
        [
            CALLS.marked,
            &call,
            CALL.marked,
            "broken",
            KEY.marked,
            "x",
            CALL_END.marked,
            CALLS_END.marked,
        ]
        .concat(),
    ] {
        assert_eq!(complete(&invalid), vec![Part::Content(unmark(invalid))]);
    }
    let full = [
        "legacy preamble",
        THINK.marked,
        "\nreason\n",
        THINK_END.marked,
        "\nanswer",
    ]
    .concat();
    let mut parser = ReplyStream::with_format(ReplyFormat::Hy4, true, vec![]);
    assert_eq!(
        parser.complete(&full),
        vec![
            Part::Reasoning("\nreason\n".into()),
            Part::Content("\nanswer".into())
        ]
    );
    let schema = json!({"type":"function","function":{"name":"f","parameters":{
        "$defs":{"type/value":{"type":"integer"},"number":{"$anchor":"ratio","type":"number"}},
        "properties":{"i":{"$ref":"#/$defs/type%2Fvalue"},"n":{"$ref":"#ratio"}}
    }}});
    let output = marked_call("f", &[("i", "07"), ("n", "1.25")]);
    let mut parser = ReplyStream::with_format(ReplyFormat::Hy4, false, vec![schema]);
    assert_eq!(
        parser.complete(&output),
        vec![Part::Call(ToolCall {
            name: "f".into(),
            arguments: r#"{"i": 7, "n": 1.25}"#.into()
        })]
    );
}

fn checkpoint() -> Hy4Tokenizer {
    static TOKENIZER: OnceLock<Hy4Tokenizer> = OnceLock::new();
    TOKENIZER
        .get_or_init(|| {
            let path = PathBuf::from(
                std::env::var_os("SM80_HY4_TOKENIZER_DIR")
                    .expect("set SM80_HY4_TOKENIZER_DIR to pinned tencent/Hy4-flash"),
            );
            Hy4Tokenizer::load(&path).unwrap()
        })
        .clone()
}

fn rich_request() -> Value {
    json!({
        "messages":[
            {"role":"system","content":"  答え\r\n"},
            {"role":"user","content":[{"type":"text","text":" e\u{301}😀 "}]},
            {"role":"assistant","content":null,"reasoning_content":"second","reasoning":"first",
             "tool_calls":[
                 {"id":"id2","type":"function","function":{"name":"record","arguments":{"z":"Ω","b":[3,2],"a":1e-7}}},
                 {"id":"id1","type":"function","function":{"name":"hidden","arguments":{}}}
             ]},
            {"role":"tool","content":"ONE","tool_call_id":"id1"},
            {"role":"tool","content":"TWO","tool_call_id":"id2"},
            {"role":"user","content":"继续"}
        ],
        "tools":[
            {"type":"function","function":{
                "name":"record","description":"保存 <b>& 😀","parameters":{
                    "type":"object","properties":{
                        "z":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}},
                        "a":{"type":"number","minimum":1e-7}
                    }
                },"strict":true
            }},
            {"type":"function","function":{"name":"hidden","defer_loading":true}}
        ]
    })
}

#[test]
#[ignore = "requires the pinned tokenizer.json, tokenizer_config.json and chat_template.jinja"]
fn hy4_pinned_tokenizer_and_template_goldens() {
    let mut tokenizer = checkpoint();
    // Produced by transformers' TokenizersBackend at the pinned checkpoint.
    for (raw, ids, decoded) in [
        (
            "A😀 café e\u{301} 中國，かなカナ\r\n१२٣45",
            &[
                32, 22206, 222, 75970, 319, 20639, 220, 19325, 298, 45626, 11835, 19135, 201, 198,
                65429, 54554, 87317, 2208,
            ][..],
            "A😀 café e\u{301} 中國，かなカナ\r\n१२٣45",
        ),
        (
            "\0𐍈\u{200d}🪐\u{fdd1}\u{fdd2}",
            &[
                188, 172, 238, 235, 230, 23429, 3784, 103, 238, 171, 115, 239, 171, 115, 240,
            ],
            "\0𐍈\u{200d}🪐\u{fdd1}\u{fdd2}",
        ),
        (
            "<think:opensource>quoted </think>",
            &[120029, 388, 10983, 2101, 37023, 29],
            "<think:opensource>quoted </think>",
        ),
        ("a<｜hy_end:opensource｜>b", &[64, 120025, 65], "ab"),
    ] {
        assert_eq!(tokenizer.encode_raw(raw).unwrap(), ids);
        let ids: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        assert_eq!(tokenizer.decode_ids(&ids, false).unwrap(), raw);
        assert_eq!(unmark(tokenizer.decode(&ids).unwrap()), decoded);
    }
    let (marker, plain) = tokenizer
        .token_ids(THINK_END.raw, &[THINK_END.raw])
        .unwrap();
    assert_eq!(marker, Some(i64::from(THINK_END.id)));
    let plain: Vec<i32> = plain[0].iter().map(|i| *i as i32).collect();
    assert_eq!(tokenizer.decode(&plain).unwrap(), THINK_END.raw);
    assert_eq!(tokenizer.decode(&[THINK_END.id]).unwrap(), THINK_END.marked);
    let special = tokenizer.special_token_ids().unwrap();
    assert!(special.contains(&120025));
    assert!(!special.contains(&i64::from(THINK_END.id)));
    let simple = json!({"messages":[{"role":"user","content":"你好😀"}]});
    let rich = rich_request();
    for (mut body, mode, text_hash, ids_hash) in [
        (
            simple.clone(),
            None,
            "0f17acc12c786936cd64ae8bcf7c5d0bfc4f93bbb47bd7d87b4b30eadc7cc360",
            "ff0578d79943ddbaf67460447cbdd97e149f18975fb340345c1d01e9be1476ac",
        ),
        (
            simple,
            Some("no_think"),
            "3a7dc636e1e36ab89f57b28533b237b6db0182a061d00720a2aebc04ef2a3323",
            "0bfd4f020227e03e2c2fe203424d11f316ce1cd2c7757686d0cef51c2a990dca",
        ),
        (
            rich.clone(),
            None,
            "009377e059dc07583998376289a0c3463214cccec619d3646e2da8326b2ea48b",
            "6a49be660fd8e3000a809bd86db8da51c4494a68e627702e12ca27a357b88b6e",
        ),
        (
            rich,
            Some("no_think"),
            "32181605f8047bb718a6585e9ebc7deb349857b7c90f5b390b9d90dd5d1dbe16",
            "213f715f79115c2f04c55ac40f4ec22ce4bdcef6d4936b5569042ef83bfcc99c",
        ),
    ] {
        body["reasoning_effort"] = mode.into();
        if mode.is_some()
            && let Some(calls) = body
                .pointer_mut("/messages/2/tool_calls")
                .and_then(Value::as_array_mut)
        {
            // OpenAI clients also replay arguments as serialized JSON strings.
            for call in calls {
                let args = &mut call["function"]["arguments"];
                *args = args.to_string().into();
            }
        }
        let req = prepared(&body, ReplyFormat::Hy4, true).unwrap();
        let kwargs = req.chat_template_kwargs.as_ref();
        let text = tokenizer
            .render_chat(&req.messages, &req.tools, kwargs)
            .unwrap();
        let hash = crate::execution_package::sha256;
        assert_eq!(hash(text.as_bytes()).hex(), text_hash, "{text}");
        let ids = tokenizer
            .encode_chat(&req.messages, &req.tools, kwargs)
            .unwrap();
        let bytes: Vec<_> = ids
            .iter()
            .flat_map(|&id| (id as u32).to_le_bytes())
            .collect();
        assert_eq!(hash(&bytes).hex(), ids_hash);
    }
}

#[test]
#[ignore = "requires the pinned checkpoint and SM80_HY4_PYTHON with transformers"]
fn hy4_transformers_differential() {
    // The Python process is solely the test oracle. Production encodes and
    // renders on CPU in Rust, including ordinary Unicode and added tokens.
    let reference = r#"
import json, random, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
rich = json.loads(sys.argv[2])
def emit(x):
    print(json.dumps(x, ensure_ascii=True))
rng = random.Random(0x485934)
chars = " \r\n\f\t'_.aZéöΩж！一龥𠀋。൧١२3４e\u0301\u2028\u00a0\u200d🧑🏻‍💻あ぀カヿ\ufdd1\ufdd2"
for i in range(420):
    def char():
        if rng.random() < .12:
            return chr(rng.choice([rng.randrange(0xd800), rng.randrange(0xe000, 0x110000)]))
        return rng.choice(chars)
    text = ''.join(char() for _ in range(rng.randrange(101)))
    ids = t.encode(text, add_special_tokens=False)
    emit(dict(text=text, ids=ids, decoded=t.decode(ids, skip_special_tokens=True)))
for token in t.get_added_vocab():
    text = 'α' + token + '✅'
    ids = t.encode(text, add_special_tokens=False)
    emit(dict(text=text, ids=ids, decoded=t.decode(ids, skip_special_tokens=True)))
for _ in range(128):
    ids = [rng.choice([rng.randrange(256), rng.randrange(120000), rng.randrange(120025, 120044)])
           for _ in range(rng.randrange(1, 65))]
    emit(dict(decode_only=True, ids=ids, text=t.decode(ids, skip_special_tokens=False),
              decoded=t.decode(ids, skip_special_tokens=True)))
h, tools = rich['messages'], rich['tools']
for history in [h, h[:-1], h[:3], h[1:], h[:-1]+[dict(role='assistant',content='raw...')],
                h[:2]+[dict(role='assistant',content='done',reasoning='r'),dict(role='user',content='next')],
                [dict(role='tool',content=[dict(type='tool_search_output',tools=tools), dict(type='text',text='Z')])]]:
    for kw in [{},dict(reasoning_effort='high',preserved_thinking=False),dict(reasoning_effort='no_think'),
               dict(raw_last_assistant=True),dict(fallback_strategy='reasoning_toolcall_retry'),dict(reasoning_effort='max')]:
        for opts in [{},dict(tools=tools),dict(tools=tools,tool_choice='none')]:
            declared = opts.get('tools') if opts.get('tool_choice')!='none' else None
            text = t.apply_chat_template(history, tools=declared, add_generation_prompt=True, tokenize=False, **kw)
            ids = t.encode(text, add_special_tokens=False)
            emit(dict(request=dict(messages=history,chat_template_kwargs=kw,**opts),text=text,ids=ids))
"#;
    let path = std::env::var_os("SM80_HY4_TOKENIZER_DIR").unwrap();
    let py = std::env::var_os("SM80_HY4_PYTHON").unwrap_or_else(|| "python3".into());
    let output = std::process::Command::new(py)
        .args(["-c", reference])
        .arg(path)
        .arg(rich_request().to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut tokenizer = checkpoint();
    let (mut raw_count, mut chat_count, mut decode_count) = (0, 0, 0);
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let case: Value = serde_json::from_str(line).unwrap();
        let text = case["text"].as_str().unwrap();
        if case["decode_only"] == true {
            decode_count += 1;
            let ids: Vec<i32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tokenizer.decode_ids(&ids, false).unwrap(), text);
            assert_eq!(unmark(tokenizer.decode(&ids).unwrap()), case["decoded"]);
            continue;
        }
        let ids = match case.get("request") {
            Some(body) => {
                chat_count += 1;
                let req = prepared(body, ReplyFormat::Hy4, true).unwrap();
                let kwargs = req.chat_template_kwargs.as_ref();
                assert_eq!(
                    tokenizer
                        .render_chat(&req.messages, &req.tools, kwargs)
                        .unwrap(),
                    text,
                    "{body}"
                );
                tokenizer
                    .encode_chat(&req.messages, &req.tools, kwargs)
                    .unwrap()
            }
            None => {
                raw_count += 1;
                let ids = tokenizer.encode_raw(text).unwrap();
                let ids32: Vec<_> = ids.iter().map(|&i| i as i32).collect();
                assert_eq!(tokenizer.decode_ids(&ids32, false).unwrap(), text);
                assert_eq!(unmark(tokenizer.decode(&ids32).unwrap()), case["decoded"]);
                ids
            }
        };
        assert_eq!(json!(ids), case["ids"], "{text:?}");
    }
    assert_eq!((raw_count, chat_count, decode_count), (1252, 126, 128));
}

async fn http_post(
    client: &Client<HttpConnector, Full<Bytes>>,
    server: &Server,
    path: &str,
    body: &Value,
) -> (StatusCode, String) {
    let request = Request::post(format!("http://{}{path}", server.address))
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .unwrap();
    let response = client.request(request).await.unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

#[tokio::test]
async fn hy4_sampling_reaches_the_worker_from_chat_completions() {
    use super::http::{Event, WorkerHandle};

    let cases = [
        (0.9_f64, -1, 120832),
        (0.6, -1, 120832),
        (0.6, 0, 120832),
        (0.6, 1, 1),
        (0.6, 20, 20),
        (0.6, 64, 64),
        (0.6, 65, 65),
        (0.6, 128, 128),
        (0.6, 120832, 120832),
    ];
    let config = ServeConfig {
        reply_format: ReplyFormat::Hy4,
        single_slot_sampling: true,
        ..ServeConfig::default()
    };
    let (worker, mut jobs) = WorkerHandle::test_channel();
    let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let chat = async |mut fields: Value| {
        fields["messages"] = json!([{"role":"user","content":"hi"}]);
        http_post(&client, &server, "/v1/chat/completions", &fields).await
    };
    // Observe the actual job dispatched by the HTTP handler and complete it on CPU.
    let received = tokio::spawn(async move {
        let mut received = Vec::new();
        for id in 0..=cases.len() {
            let job = jobs.recv().await.unwrap();
            received.push(job.request.sampling);
            job.events
                .send(Event::Started {
                    prompt_tokens: 1,
                    worker_id: id as u64,
                })
                .unwrap();
            job.events
                .send(Event::Finished {
                    token_ids: vec![],
                    finish_reason: "stop",
                    prompt_tokens: 1,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    reasoning_tokens: None,
                    text: String::new(),
                    reasoning: None,
                    tool_calls: vec![],
                })
                .unwrap();
        }
        received
    });
    let mut expected = Vec::new();
    for (temp, raw, width) in cases {
        let stream = raw == -1;
        let (status, body) =
            chat(json!({"temperature":temp,"top_p":1,"top_k":raw,"seed":37,"stream":stream})).await;
        assert_eq!(status, StatusCode::OK, "top_k={raw}");
        if stream {
            assert!(body.ends_with("data: [DONE]\n\n"));
        } else {
            assert_eq!(
                serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        }
        expected.push(Sampling {
            temperature: temp as f32,
            top_p: 1.0,
            top_k: width,
            seed: 37,
            ..Sampling::GREEDY
        });
    }
    let (status, _) = chat(json!({"temperature":0,"top_p":0.8,"top_k":65,"seed":19,
        "presence_penalty":1.5,"frequency_penalty":-0.5,"repetition_penalty":1.25}))
    .await;
    assert_eq!(status, StatusCode::OK);
    expected.push(Sampling {
        temperature: 0.0,
        top_p: 0.8,
        top_k: 65,
        seed: 19,
        presence_penalty: 1.5,
        frequency_penalty: -0.5,
        repetition_penalty: 1.25,
    });
    assert_eq!(received.await.unwrap(), expected);
    for (key, bad) in [
        ("top_k", json!(-2)),
        ("top_k", json!(120833)),
        ("top_k", json!(1.5)),
        ("top_k", json!(1.0)),
        ("top_k", json!("64")),
        ("top_k", json!(true)),
        ("top_k", json!([])),
        ("top_k", json!(u64::MAX)),
        ("top_p", json!(1e-100)),
        ("repetition_penalty", json!(1e-100)),
    ] {
        let (status, body) = chat(json!({"temperature":0.9,(key):bad})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{key}={bad}");
        assert!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["message"]
                .as_str()
                .unwrap()
                .contains(key),
            "{key}={bad}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires the pinned checkpoint"]
async fn hy4_http_tokenize_completion_and_sse() {
    use super::{MockEngine, spawn_worker};

    let tokenizer = checkpoint();
    let call = unmark(
        [
            CALLS.marked,
            &marked_call("record", &[(" count ", "7")]),
            CALLS_END.marked,
        ]
        .concat(),
    );
    let thought = "考えてみる\u{fdd1}\n";
    let answer = "\n答え😀\u{fdd2} ";
    let mut replies = std::collections::VecDeque::new();
    for thinking in [true, false] {
        let raw = if thinking {
            [THINK.raw, thought, THINK_END.raw, answer, &call].concat()
        } else {
            [answer, &call].concat()
        };
        let ids: Vec<i32> = tokenizer
            .encode_raw(&raw)
            .unwrap()
            .into_iter()
            .map(|i| i as i32)
            .collect();
        replies.extend([ids.clone(), ids]);
    }
    let count = tokenizer.encode_raw(thought).unwrap().len();
    let worker = spawn_worker(vec![120025], move || {
        Ok((
            Box::new(MockEngine {
                replies,
                ..MockEngine::default()
            }),
            Box::new(tokenizer.clone()),
            Box::new(tokenizer),
        ))
    })
    .unwrap();
    let config = ServeConfig {
        reply_format: ReplyFormat::Hy4,
        thinking: true,
        default_max_tokens: 128,
        ..ServeConfig::default()
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), config, &worker).unwrap();
    let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let post = async |path: &str, body: &Value| {
        let (status, body) = http_post(&client, &server, path, body).await;
        assert!(status.is_success(), "{status} {body}");
        body
    };
    for high in [true, false] {
        let mut body = json!({"messages":[{"role":"user","content":"你好😀"}]});
        if !high {
            body["reasoning_effort"] = "no_think".into();
        }
        let tokens: Value = serde_json::from_str(&post("/tokenize", &body).await).unwrap();
        assert_eq!(
            tokens["tokens"].as_array().unwrap().last().unwrap(),
            if high { THINK.id } else { THINK_END.id }
        );
        body["tools"] = tools().into();
        let result: Value =
            serde_json::from_str(&post("/v1/chat/completions", &body).await).unwrap();
        let choice = &result["choices"][0];
        assert_eq!(choice["message"]["content"], answer);
        assert_eq!(
            choice["message"]["reasoning_content"].as_str(),
            high.then_some(thought)
        );
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"],
            json!({"name":"record","arguments":"{\" count \": 7}"})
        );
        assert_eq!(choice["finish_reason"], "tool_calls");
        let expected_count = if high { count } else { 0 };
        assert_eq!(
            result["usage"]["completion_tokens_details"]["reasoning_tokens"],
            expected_count
        );
        body["stream"] = true.into();
        body["stream_options"] = json!({"include_usage":true});
        let wire = post("/v1/chat/completions", &body).await;
        assert!(wire.ends_with("data: [DONE]\n\n"));
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let mut finish = Value::Null;
        let mut usage = Value::Null;
        for line in wire
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .take_while(|s| *s != "[DONE]")
        {
            let chunk: Value = serde_json::from_str(line).unwrap();
            let choice = &chunk["choices"][0];
            let delta = &choice["delta"];
            if let Some(s) = delta["reasoning_content"].as_str() {
                reasoning.push_str(s);
            }
            if let Some(s) = delta["content"].as_str() {
                content.push_str(s);
            }
            if let Some(entries) = delta["tool_calls"].as_array() {
                calls.extend(entries.clone());
            }
            if !choice["finish_reason"].is_null() {
                finish = choice["finish_reason"].clone();
            }
            if !chunk["usage"].is_null() {
                usage = chunk["usage"].clone();
            }
        }
        assert_eq!(reasoning, if high { thought } else { "" });
        assert_eq!(content, answer);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["index"], 0);
        assert_eq!(
            calls[0]["function"],
            choice["message"]["tool_calls"][0]["function"]
        );
        assert_eq!(finish, "tool_calls");
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"],
            expected_count
        );
    }
}
