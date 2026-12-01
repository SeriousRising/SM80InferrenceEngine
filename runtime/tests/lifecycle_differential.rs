use sm80_runtime::{
    EventHeader, Generation, ModelFingerprint, Request, RequestId, Reservation, Runtime,
    SubmissionId, Usage, WorkerCapacities, WorkerEvent, WorkerIo,
};

fn request() -> Request {
    Request {
        id: RequestId(1),
        generation: Generation(1),
        model: ModelFingerprint::from("fake-model-v1"),
        reservation: Reservation {
            tokens: 10,
            cache: 20,
        },
    }
}

fn worker_event(kind: u32, header: EventHeader) -> Option<WorkerEvent> {
    match kind {
        1 => Some(WorkerEvent::Started(header)),
        2 => Some(WorkerEvent::Token {
            header,
            text: "token".to_owned(),
        }),
        3 => Some(WorkerEvent::Completed(header)),
        4 => Some(WorkerEvent::Failed {
            header,
            error: "failure".to_owned(),
        }),
        6 => Some(WorkerEvent::CancellationAcknowledged(header)),
        _ => None,
    }
}

fn send(worker: &mut Option<WorkerIo>, event: WorkerEvent) {
    if let Some(worker) = worker {
        worker.events.send(event).unwrap();
    }
}

#[test]
fn runtime_matches_compiled_bend_on_exhaustive_lifecycle_sequences() {
    let input = include_str!(concat!(env!("OUT_DIR"), "/lifecycle_cases.txt"));
    let mut checked = 0;
    for (index, line) in input.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (sequence, trace) = line.split_once(' ').unwrap();
        assert_eq!(sequence.len(), trace.len(), "case {}: {line}", index + 1);
        if sequence == "-" {
            assert_eq!(trace, "-");
            checked += 1;
            continue;
        }

        let (mut runtime, worker) = Runtime::new(
            WorkerCapacities {
                max_requests: 1,
                tokens: 10,
                cache: 20,
            },
            ModelFingerprint::from("fake-model-v1"),
        );
        let mut worker = Some(worker);
        let mut submission = None;
        let mut accept_submit = true;
        for (step, (input, expected)) in sequence
            .chars()
            .zip(trace.chars())
            .map(|(input, expected)| (input.to_digit(16).unwrap(), expected.to_digit(36).unwrap()))
            .enumerate()
        {
            let kind = input >> 1;
            let generation = Generation(u64::from(input & 1));
            let expected_state = expected / 4;
            let expected_deliver = expected & 2 != 0;
            let expected_release = expected & 1 != 0;
            assert!(expected_state <= 4, "case {} step {step}", index + 1);
            let header = EventHeader {
                submission_id: submission.unwrap_or(SubmissionId(1)),
                request_id: RequestId(1),
                generation,
            };
            let before = runtime.usage();
            let mut emitted = None;

            match kind {
                0 if generation == Generation(1) && accept_submit => {
                    submission = Some(runtime.submit(request()).unwrap());
                    accept_submit = false;
                }
                5 if generation == Generation(1) => {
                    runtime.cancel(header.submission_id);
                }
                7 if generation == Generation(1) => {
                    worker = None;
                    accept_submit = false;
                }
                0 | 5 | 7 => {}
                _ => {
                    let event = worker_event(kind, header).unwrap();
                    send(&mut worker, event.clone());
                    emitted = Some(event);
                }
            }

            let delivered = runtime.poll();
            let after = runtime.usage();
            assert_eq!(
                delivered.len(),
                usize::from(expected_deliver),
                "delivery case {} step {step}: {line}",
                index + 1
            );
            if expected_deliver {
                assert_eq!(delivered, vec![emitted.unwrap()]);
            }
            assert_eq!(
                before.admitted == 1 && after.admitted == 0,
                expected_release,
                "release case {} step {step}: {line}",
                index + 1
            );
            let active = matches!(expected_state, 1..=3);
            assert_eq!(
                after,
                Usage {
                    admitted: usize::from(active),
                    reserved: if active {
                        request().reservation
                    } else {
                        Reservation::default()
                    },
                },
                "usage case {} step {step}: {line}",
                index + 1
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 69905);
}
