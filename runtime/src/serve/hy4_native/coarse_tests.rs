use super::*;
use crate::cuda::{
    ffi::mock::{self, Operation},
    profile,
};
use crate::executor::hy4_resident::{mock_head_scores, mock_rank_pair};
use std::{env, fs, path::PathBuf, sync::mpsc};

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn coarse_capture_is_opt_in_and_isolated() {
    let parse = |arg: &[&str]| Options::parse(arg.iter().map(ToString::to_string).collect());
    assert!(parse(&[]).unwrap().coarse_phases.is_none());
    let flags = [
        "--no-pp-pipeline",
        "--round-trace",
        "rounds",
        "--hy4-coarse-phases",
        "phases",
    ];
    assert!(parse(&flags).unwrap().coarse_phases.is_some());
    for wrong in [
        vec!["--pp-pipeline"],
        vec!["--pp-overlap-prefill"],
        vec!["--trace-experts"],
        vec!["--hy4-nvtx"],
        vec!["--hy4-cuda-profile", "dispatch"],
        vec!["--prefix-cache", "1"],
    ] {
        let args = [flags.as_slice(), &wrong].concat();
        assert!(parse(&args).is_err(), "{wrong:?}");
    }
    assert!(parse(&flags[2..]).is_err());
    assert!(parse(&["--no-pp-pipeline", "--hy4-coarse-phases", "phases"]).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires authenticated L0..2/L41 and DFly packages, W20 packs and body, and local tokenizer; uses CUDA mock"]
async fn w20_coarse_mock_replays_six_requests_per_policy() {
    let get = |name: &str| env::var(name).unwrap_or_else(|_| panic!("missing {name}"));
    let root = PathBuf::from(get("HY4_C1_MOCK_OUTPUT"));
    let body = PathBuf::from(get("HY4_C1_BODY"));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let tokenizer_dir = PathBuf::from(get("HY4_C1_TOKENIZER"));
    let expected = [40, 1134, 17024, 302];
    let blocks = [
        [683, 76, 1, 46, 15975],
        [21281, 373, 259, 3051, 3804],
        [302, 8608, 302, 259, 3382],
    ];
    let profile = Options::parse(vec!["--profile".into(), "A".into()])
        .unwrap()
        .profile;
    let mut stream_identities = Vec::new();
    for serial in [false, true] {
        let mode = if serial { "serial-k5" } else { "plain-k0" };
        let leg = root.join(mode);
        fs::create_dir(&leg).unwrap();
        let round_path = leg.join("rounds.jsonl");
        let phase_path = leg.join("phases.jsonl");
        let instance = format!("mock-{mode}");
        let mut options = Options::parse(vec!["--instance-id".into(), instance.clone()]).unwrap();
        options.serve.thinking = false;
        let trace = trace::Trace::open(
            &round_path,
            instance.clone(),
            false,
            false,
            config::OrderedPrefill::ReuseKv,
            true,
            "ordered-fidelity",
            serial.then_some("ordered"),
            None,
            crate::executor::hy4::ResidentSplit::DEFAULT,
        )
        .unwrap();
        let (report, reports) = mpsc::channel();
        let (phase, epoch) = (phase_path.clone(), instance.clone());
        let (encoder, decoder) = (
            Hy4Tokenizer::load(&tokenizer_dir).unwrap(),
            Hy4Tokenizer::load(&tokenizer_dir).unwrap(),
        );
        let worker = spawn_worker_batched_with_contexts(false, move |contexts| {
            let ctx = contexts.mock_sm80_pair()?;
            let layout = CacheLayout::new(profile.context, profile.slots, 0, 64)
                .map_err(|e| e.to_string())?;
            let (target, store) = mock_rank_pair(ctx, layout)?;
            eprintln!("{mode}: authenticated rank slices loaded");
            let draft = if serial {
                let model = DflyModel::load(
                    Path::new(&get("HY4_RESIDENT_DFLY_PACKAGE")),
                    &get("HY4_RESIDENT_DFLY_MANIFEST_SHA256"),
                    Path::new(&get("HY4_RESIDENT_CHECKPOINT")),
                )
                .unwrap();
                let pack = DflyKernelPack::open(
                    Path::new(&get("HY4_RESIDENT_DFLY_CUBIN")),
                    &get("HY4_RESIDENT_DFLY_CUBIN_SHA256"),
                )
                .unwrap();
                let (ctx, stream, _, _, _) = target.rank1_device();
                let draft = ResidentDfly::load(&model, ctx, stream, &pack)?;
                eprintln!("{mode}: authenticated draft loaded");
                Some(draft)
            } else {
                None
            };
            for _ in 0..6 {
                mock_head_scores(&target, &expected);
                if let Some(draft) = &draft {
                    for tokens in blocks {
                        draft.mock_proposal_ids(tokens);
                    }
                }
            }
            let capture = profile::Session::prepare(&phase, None, &epoch, ctx, &[])?.activate()?;
            mock::calibrate_events();
            let ranges = nvtx::RequestRanges::new(
                None,
                epoch,
                [0, 1],
                profile.slots,
                config::OrderedPrefill::ReuseKv,
            )
            .with_cuda(Some(capture));
            let policy = if serial {
                config::VerificationPolicy::SerialQ1
            } else {
                config::VerificationPolicy::PlainQ1
            };
            let backend = Backend::new(
                Device { target, draft },
                store,
                0,
                false,
                policy,
                Some(trace),
                ranges,
            );
            Ok((
                Box::new(MockReport {
                    engine: scheduler(backend, profile, 64),
                    report,
                }),
                Box::new(encoder),
                Box::new(decoder),
            ))
        })
        .unwrap();
        let server = Server::start("127.0.0.1:0".parse().unwrap(), options.serve, &worker).unwrap();
        for repeat in 0..6 {
            let client_path = leg.join(format!("{repeat:02}.json"));
            let status = tokio::process::Command::new("python3")
                .args(["-B", "-m", "experiments.hy4.coarse_c1.http_clock"])
                .arg(format!("http://{}", server.address))
                .arg(&body)
                .arg(&client_path)
                .current_dir(repo)
                .status()
                .await
                .unwrap();
            assert!(status.success());
            let client = &lines(&client_path)[0];
            let data = fs::read(client_path.with_extension("sse")).unwrap();
            let rows: Vec<Value> = std::str::from_utf8(&data)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .take_while(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            let usage = &rows.last().unwrap()["usage"];
            assert_eq!(usage["completion_tokens"], 4);
            assert_eq!(usage["prompt_tokens"], 32);
            assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
            let native = &lines(&round_path)[repeat];
            assert_eq!(native["response_id"], rows[0]["id"]);
            assert_eq!(native["output_ids"], json!(expected));
            assert!(
                std::str::from_utf8(&data)
                    .unwrap()
                    .trim_end()
                    .ends_with("data: [DONE]")
            );
            let expected_ops = reports
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            let phase_rows = lines(&phase_path);
            let worker_id = native["response_id"].as_str().unwrap().rsplit('-').next().unwrap()
                .parse::<u64>().unwrap();
            let handoffs: Vec<_> = phase_rows.iter()
                .filter(|r| r["record"] == "token_handoff" && r["worker_id"] == worker_id)
                .collect();
            assert_eq!(handoffs.len(), expected.len());
            assert_eq!(handoffs[0]["token_ids"], json!([expected[0]]));
            let native_clock = &phase_rows[0]["host_clock"];
            let client_clock = &client["http_clock"];
            for field in ["name", "boot_id", "time_namespace"] {
                assert_eq!(native_clock[field], client_clock[field]);
            }
            assert!(client_clock["send_ns"].as_u64() < handoffs[0]["start_ns"].as_u64());
            assert!(handoffs[0]["start_ns"].as_u64() <= client_clock["first_content_ns"].as_u64());
            assert!(handoffs.last().unwrap()["end_ns"].as_u64() <= client_clock["done_ns"].as_u64());
            let observed: Vec<_> = phase_rows
                .into_iter()
                .filter(|r| {
                    r["record"] == "device_span"
                        && r["scope"]["response_id"] == native["response_id"]
                })
                .collect();
            assert_eq!(observed.len(), 20 + if serial { 54 } else { 0 });
            assert_eq!(expected_ops.len(), observed.len());
            for (r, ops) in observed.iter().zip(expected_ops) {
                assert_eq!(
                    r["cuda_ms"].as_f64().unwrap() as f32,
                    mock::TIMED_OPERATION_MS * ops.len() as f32
                );
                let phase = r["phase"].as_str().unwrap();
                let rank = usize::from(phase != "target_rank0");
                assert_eq!(r["rank"], rank);
                assert_eq!(r["device"], rank);
                stream_identities.push((
                    rank,
                    r["context"].as_u64().unwrap(),
                    r["stream"].as_u64().unwrap(),
                ));
                match phase {
                    "handoff_peer" => assert_eq!(ops, [Operation::CopyPeer]),
                    "target_logits_d2h" | "dfly_record_d2h" => {
                        assert_eq!(ops, [Operation::CopyDeviceToHost])
                    }
                    "target_head" | "dfly_correction" | "dfly_draw" | "dfly_head"
                    | "dfly_backbone" | "target_rank0" | "target_rank1" => {
                        assert!(ops.contains(&Operation::LaunchKernel), "{phase}");
                        assert!(!ops.contains(&Operation::CopyPeer), "{phase}");
                    }
                    "dfly_block" => assert_eq!(ops.last(), Some(&Operation::CopyDeviceToHost)),
                    other => panic!("unexpected phase {other}"),
                }
            }
            let decisions = native["rounds"].as_array().unwrap();
            assert_eq!(decisions.len(), 3);
            for (index, row) in decisions.iter().enumerate() {
                assert_eq!(row["accepted"], usize::from(serial && index == 2));
                assert_eq!(row["emitted_ids"], json!([expected[index + 1]]));
                assert_eq!(
                    row["proposed_ids"],
                    if serial {
                        json!(blocks[index])
                    } else {
                        json!([])
                    }
                );
            }
        }
        drop(server);
        drop(worker);
    }
    let identities: std::collections::HashSet<_> = stream_identities.into_iter().collect();
    assert_eq!(identities.len(), 4);
}

struct MockReport<'a> {
    engine: Box<dyn BatchedEngine + 'a>,
    report: mpsc::Sender<Vec<Vec<Operation>>>,
}

impl BatchedEngine for MockReport<'_> {
    fn validate(&self, prompt: usize, max: usize) -> Result<(), super::super::openai::ApiError> {
        self.engine.validate(prompt, max)
    }
    fn capacity(&self) -> usize {
        self.engine.capacity()
    }
    fn submit_request(
        &mut self,
        request: super::super::engine::GroupMember,
    ) -> Result<usize, super::super::openai::ApiError> {
        self.engine.submit_request(request)
    }
    fn is_idle(&self) -> bool {
        self.engine.is_idle()
    }
    fn submit_group(
        &mut self,
        members: Vec<super::super::engine::GroupMember>,
        prefixes: &[usize],
    ) -> Result<(), super::super::openai::ApiError> {
        self.engine.submit_group(members, prefixes)
    }
    fn cancel(&mut self, id: u64) -> Result<(), super::super::openai::ApiError> {
        self.engine.cancel(id)
    }
    fn step(
        &mut self,
        events: &mut Vec<super::super::engine::BatchEvent>,
    ) -> Result<(), super::super::openai::ApiError> {
        self.engine.step(events)?;
        if self.engine.is_idle() {
            self.report.send(mock::timed_operations()).unwrap();
        }
        Ok(())
    }
}
