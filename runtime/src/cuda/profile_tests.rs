use super::*;
use crate::cuda::CaptureMode;
use crate::cuda::ffi::mock::{self, Operation, StreamOp};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Log(PathBuf);

impl Log {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self(std::env::temp_dir().join(format!(
            "hy4-cuda-profile-{}-{}.jsonl",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }

    fn read(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.0)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn start(&self, ctx: [&Context; 2], every: u32) -> SessionGuard {
        Session::prepare(&self.0, NonZeroU32::new(every).unwrap(), "mock", ctx, None, None, None)
            .unwrap()
            .activate()
            .unwrap()
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn contexts() -> [Context; 2] {
    mock::reset();
    // Reverse the ordinals so equating device number with rank would fail.
    [1, 0].map(|device| Context::with_driver(mock::driver(), device).unwrap())
}

fn scoped(id: &str, rank: usize, slot: usize, index: usize) -> ScopeGuard {
    enter(Rc::new(Scope {
        response_id: id.into(),
        group_id: Some("paired".into()),
        slot,
        rank,
        phase: "verify",
        round: Some(4),
        forward_index: Some(index),
        rows: Some(1),
        prefill_start: None,
    }))
}

fn observations(fence: &Value) -> impl Iterator<Item = &Value> {
    fence["batches"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|batch| batch["observations"].as_array().unwrap())
}

#[test]
fn disabled_dispatch_adds_no_cuda_calls() {
    let [ctx, _] = contexts();
    let stream = ctx.stream().unwrap();
    let module = ctx.load_module(b"module").unwrap();
    let function = module.get_function("kernel").unwrap();
    let host = ctx.allocate_pinned::<u16>(4).unwrap();
    let device = ctx.allocate::<u16>(4).unwrap();
    mock::clear_calls();
    let _scope = scoped("off", 0, 0, 0);
    stream
        .launch(&function, LaunchConfig::one_dimensional(1, 32), &[])
        .unwrap();
    stream.copy_from_host_async(&host, &device).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        mock::calls(),
        [
            Operation::LaunchKernel,
            Operation::CopyHostToDevice,
            Operation::StreamSynchronize
        ]
    );
}

#[test]
fn interleaved_ranks_lanes_and_old_fences_preserve_actual_dispatches() {
    let [a, b] = contexts();
    let s0 = a.stream().unwrap();
    let s1 = b.stream().unwrap();
    let module0 = a.load_module(b"module").unwrap();
    let module1 = b.load_module(b"module").unwrap();
    let left = module0.get_function("rank0_body").unwrap();
    let right = module1.get_function("rank1_body").unwrap();
    let head = module1.get_function("rank1_head").unwrap();
    let src = a.allocate::<u16>(8).unwrap();
    let dst = b.allocate::<u16>(8).unwrap();
    let upload = a.allocate_pinned::<u16>(2).unwrap();
    let download = b.allocate_pinned::<u16>(3).unwrap();
    let log = Log::new();
    let session = log.start([&a, &b], 1);
    mock::clear_calls();
    mock::clear_stream_log();
    let config = LaunchConfig::new([1, 2, 3], [32, 2, 1], 64);
    {
        let _guard = scoped("A", 0, 2, 1);
        s0.copy_from_host_prefix_async(&upload, &src, 2).unwrap();
        s0.launch(&left, config, &[]).unwrap();
    }
    s0.synchronize().unwrap();
    s1.copy_peer_range(&src, &a, 0, &dst, 0, 7).unwrap();
    s1.synchronize().unwrap();
    {
        let _guard = scoped("A", 1, 2, 1);
        s1.launch(&right, config, &[]).unwrap();
    }
    let a_body = s1.record_event().unwrap();
    {
        let _guard = scoped("B", 0, 3, 2);
        s0.launch(&left, config, &[]).unwrap();
    }
    {
        let _guard = scoped("A", 1, 2, 1);
        s1.launch(&head, config, &[]).unwrap();
        s1.copy_to_host_range_len_async(&dst, 0, &download, 3)
            .unwrap();
    }
    let before = mock::calls()
        .iter()
        .filter(|&&o| o == Operation::EventElapsedTime)
        .count();
    a_body.synchronize().unwrap();
    assert_eq!(
        mock::calls()
            .iter()
            .filter(|&&o| o == Operation::EventElapsedTime)
            .count(),
        before + 1
    );
    let rows = log.read();
    let a_first: Vec<_> = observations(rows.last().unwrap()).collect();
    assert_eq!(a_first.len(), 1);
    assert_eq!(a_first[0]["dispatch"]["name"], "rank1_body");
    assert_eq!(a_first[0]["scope"]["response_id"], "A");
    {
        let _guard = scoped("B", 1, 3, 2);
        s1.launch(&right, config, &[]).unwrap();
    }
    s0.synchronize().unwrap();
    s1.synchronize().unwrap();
    let rows = log.read();
    let records: Vec<_> = rows
        .iter()
        .filter(|line| line["record"] == "fence")
        .flat_map(|line| observations(line).map(move |cell| (line, cell)))
        .collect();
    assert_eq!(records.len(), 8);
    let row = |rank: usize, name: &str, id: Option<&str>| {
        records
            .iter()
            .find(|(fence, cell)| {
                fence["rank"] == rank
                    && cell["dispatch"]["name"] == name
                    && cell["scope"]["response_id"].as_str() == id
            })
            .unwrap()
            .1
    };
    assert_eq!(row(0, "h2d", Some("A"))["submitted_copy_bytes"], 4);
    assert_eq!(row(1, "p2p", None)["submitted_copy_bytes"], 14);
    assert_eq!(row(1, "d2h", Some("A"))["submitted_copy_bytes"], 6);
    let a_head = row(1, "rank1_head", Some("A"));
    assert_eq!(a_head["dispatch"]["grid"], json!([1, 2, 3]));
    assert_eq!(a_head["dispatch"]["block"], json!([32, 2, 1]));
    assert_eq!(a_head["dispatch"]["shared_memory_bytes"], 64);
    assert_eq!(a_head["scope"]["forward_index"], 1);
    assert_eq!(a_head["cuda_ms_sum"], 1.25);
    for (rank, name) in [(0, "rank0_body"), (1, "rank1_body")] {
        let cell = row(rank, name, Some("B"));
        assert_eq!(cell["scope"]["slot"], 3);
        assert_eq!(cell["scope"]["forward_index"], 2);
        assert_eq!(cell["scope"]["rows"], 1);
        assert_eq!(cell["eligible"], 1);
        assert_eq!(cell["timed"], 1);
    }
    let calls = mock::calls();
    assert_eq!(
        calls
            .iter()
            .filter(|&&o| o == Operation::StreamSynchronize)
            .count(),
        4
    );
    assert_eq!(
        calls
            .iter()
            .filter(|&&o| o == Operation::EventSynchronize)
            .count(),
        1
    );
    let stream_log = mock::stream_log();
    for i in 1..stream_log.len() - 1 {
        if let StreamOp::Launch { stream } = stream_log[i] {
            assert!(matches!(stream_log[i - 1], StreamOp::Record { stream: s, .. } if s == stream));
            assert!(matches!(stream_log[i + 1], StreamOp::Record { stream: s, .. } if s == stream));
        }
    }
    s0.close().unwrap();
    s1.close().unwrap();
    drop(session);
    assert_eq!(log.read().last().unwrap()["record"], "end");
}

#[test]
fn faults_and_opaque_capture_report_missing_measurements() {
    let [a, b] = contexts();
    let log = Log::new();
    let session = log.start([&a, &b], 1);
    let stream = a.stream().unwrap();
    let module = a.load_module(b"module").unwrap();
    let kernel = module.get_function("kernel").unwrap();
    let launch = || stream.launch(&kernel, LaunchConfig::one_dimensional(1, 32), &[]);
    stream.begin_capture(CaptureMode::ThreadLocal).unwrap();
    mock::clear_calls();
    launch().unwrap();
    assert_eq!(mock::calls(), [Operation::LaunchKernel]);
    let graph = stream.end_capture().unwrap();
    let exec = graph.instantiate().unwrap();
    stream.launch_graph(&exec).unwrap();
    stream.synchronize().unwrap();
    let initial = log.read();
    let captured: Vec<_> = observations(initial.last().unwrap()).collect();
    assert_eq!(captured.len(), 2);
    assert!(
        captured
            .iter()
            .all(|c| c["unsupported"] == 1 && c["cuda_ms_sum"].is_null())
    );

    mock::fail_once(Operation::EventElapsedTime);
    launch().unwrap();
    stream.synchronize().unwrap();
    let failed = log.read();
    let cell = observations(failed.last().unwrap()).next().unwrap();
    assert_eq!(cell["incomplete"], 1);
    assert!(
        cell["event_error"]
            .as_str()
            .unwrap()
            .contains("cuEventElapsedTime")
    );

    launch().unwrap();
    mock::fail_once(Operation::StreamSynchronize);
    assert!(stream.synchronize().is_err());
    let failed = log.read();
    let fence = failed.last().unwrap();
    assert!(
        fence["boundary_error"]
            .as_str()
            .unwrap()
            .contains("cuStreamSynchronize")
    );
    assert_eq!(observations(fence).next().unwrap()["incomplete"], 1);

    mock::fail_once(Operation::EventRecord);
    launch().unwrap();
    launch().unwrap();
    stream.synchronize().unwrap();
    let failed = log.read();
    let cell = observations(failed.last().unwrap()).next().unwrap();
    assert_eq!(cell["selected"], 2);
    assert_eq!(cell["timed"], 0);
    assert_eq!(cell["incomplete"], 1);
    assert_eq!(cell["dropped_samples"], 1);
    stream.close().unwrap();
    drop(session);
}

#[test]
fn setup_checks_both_devices_and_refuses_existing_output() {
    let [a, b] = contexts();
    let log = Log::new();
    mock::queue_elapsed_times([1.0, f32::NAN]);
    let result = Session::prepare(&log.0, DEFAULT_EVERY, "mock", [&a, &b], None, None, None);
    assert!(result.err().unwrap().contains("rank 1 device 0"));
    let unavailable = &log.read()[0];
    assert_eq!(unavailable["record"], "unavailable");
    assert_eq!(unavailable["rank"], 1);
    mock::clear_calls();
    let result = Session::prepare(&log.0, DEFAULT_EVERY, "mock", [&a, &b], None, None, None);
    assert!(result.err().unwrap().contains("File exists"));
    assert!(mock::calls().is_empty());
}

#[test]
fn sampling_preserves_eligible_count_and_successful_copy_bytes() {
    let [a, b] = contexts();
    let log = Log::new();
    let _session = log.start([&a, &b], 16);
    let stream = a.stream().unwrap();
    let host = a.allocate_pinned::<u16>(8).unwrap();
    let device = a.allocate::<u16>(8).unwrap();
    mock::fail_once(Operation::CopyHostToDevice);
    assert!(stream.copy_from_host_async(&host, &device).is_err());
    let source = a.allocate::<u16>(8).unwrap();
    for _ in 0..128 {
        stream.copy_device_range(&source, 0, &device, 0, 7).unwrap();
    }
    stream.synchronize().unwrap();
    let rows = log.read();
    let fence = rows.last().unwrap();
    let row = |name| {
        observations(fence)
            .find(|c| c["dispatch"]["name"] == name)
            .unwrap()
    };
    assert_eq!(row("h2d")["failed_dispatch"], 1);
    assert_eq!(row("h2d")["submitted_copy_bytes"], 0);
    let d2d = row("d2d");
    assert_eq!(d2d["eligible"], 128);
    assert_eq!(d2d["submitted_copy_bytes"], 128 * 14);
    assert_eq!(d2d["selected"], d2d["timed"]);
    let samples = d2d["timed"].as_u64().unwrap();
    assert!((1..128).contains(&samples));
}

#[test]
fn cell_and_event_limits_drop_observations_without_blocking_work() {
    let [a, b] = contexts();
    let log = Log::new();
    let _session = log.start([&a, &b], 1);
    let stream = a.stream().unwrap();
    let module = a.load_module(b"module").unwrap();
    let kernel = module.get_function("kernel").unwrap();
    mock::clear_calls();
    let launch = |grid| stream.launch(&kernel, LaunchConfig::one_dimensional(grid, 32), &[]);
    for grid in 1..=MAX_CELLS as u32 {
        launch(grid).unwrap();
    }
    launch(1).unwrap();
    launch(MAX_CELLS as u32 + 1).unwrap();
    assert!(!mock::calls().contains(&Operation::StreamSynchronize));
    stream.synchronize().unwrap();
    let rows = log.read();
    let fence = rows.last().unwrap();
    assert_eq!(fence["dropped_cell_dispatches"], 1);
    assert_eq!(observations(fence).count(), MAX_CELLS);
    assert_eq!(
        observations(fence)
            .filter(|cell| cell["dropped_samples"] == 1)
            .count(),
        1
    );
    assert_eq!(mock::launches().len(), MAX_CELLS + 2);
}
