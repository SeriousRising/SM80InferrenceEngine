use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use sm80_runtime::{BendPolicy, Policy, Reservation, Usage, WorkerCapacities};

#[derive(Clone, Copy)]
struct Case([u64; 8], bool);

struct NodePolicy {
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl NodePolicy {
    fn new() -> Self {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bend");
        let mut child = Command::new("node")
            .arg(directory.join("policy_worker.mjs"))
            .current_dir(directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = BufWriter::new(child.stdin.take().unwrap());
        let output = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            input,
            output,
        }
    }

    fn admit(&mut self, case: Case) -> bool {
        writeln!(
            self.input,
            "{} {} {} {} {} {} {} {}",
            case.0[0], case.0[1], case.0[2], case.0[3], case.0[4], case.0[5], case.0[6], case.0[7]
        )
        .unwrap();
        self.input.flush().unwrap();
        let mut line = String::new();
        self.output.read_line(&mut line).unwrap();
        match line.trim_end() {
            "0" => false,
            "1" => true,
            response => panic!("Bend worker failed: {response:?}"),
        }
    }
}

impl Drop for NodePolicy {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn fields(case: Case) -> (WorkerCapacities, Usage, Reservation) {
    (
        WorkerCapacities {
            max_requests: case.0[0] as usize,
            tokens: case.0[1],
            cache: case.0[2],
        },
        Usage {
            admitted: case.0[3] as usize,
            reserved: Reservation {
                tokens: case.0[4],
                cache: case.0[5],
            },
        },
        Reservation {
            tokens: case.0[6],
            cache: case.0[7],
        },
    )
}

fn corpus() -> Vec<Case> {
    include_str!(concat!(env!("OUT_DIR"), "/admission_cases.txt"))
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let fields: Vec<u64> = line
                .split(' ')
                .map(|field| field.parse().unwrap())
                .collect();
            assert_eq!(fields.len(), 9);
            Case(fields[..8].try_into().unwrap(), fields[8] == 1)
        })
        .collect()
}

fn measure(mut admit: impl FnMut(Case) -> bool, cases: &[Case], decisions: usize) {
    for case in cases {
        assert_eq!(admit(*case), case.1);
    }
    for _ in 0..1_000 {
        admit(cases[0]);
    }
    let mut samples = Vec::with_capacity(decisions);
    for index in 0..decisions {
        let case = cases[index % cases.len()];
        let started = Instant::now();
        assert_eq!(admit(case), case.1);
        samples.push(started.elapsed());
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99).div_ceil(100) - 1];
    println!(
        "cases={} decisions={decisions} median={} p99={}",
        cases.len(),
        DisplayDuration(median),
        DisplayDuration(p99)
    );
}

struct DisplayDuration(Duration);

impl std::fmt::Display for DisplayDuration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:.3}us", self.0.as_secs_f64() * 1_000_000.0)
    }
}

fn main() {
    let decisions = std::env::args()
        .nth(1)
        .map(|value| value.parse().unwrap())
        .unwrap_or(20_000);
    assert!(decisions >= 10_000);
    let cases = corpus();
    assert_eq!(cases.len(), 8_609);
    let policy = BendPolicy::new();
    print!("ffi ");
    measure(
        |case| {
            let (capacities, usage, reservation) = fields(case);
            policy.admit(capacities, usage, reservation)
        },
        &cases,
        decisions,
    );
    let mut policy = NodePolicy::new();
    print!("node-line ");
    measure(|case| policy.admit(case), &cases, decisions);
}
