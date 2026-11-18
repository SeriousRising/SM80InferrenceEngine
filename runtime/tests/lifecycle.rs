use std::collections::HashMap;
use std::thread;
use std::time::Duration;

use sm80_runtime::{
    EventHeader, FakeBehavior, FakeWorker, Generation, ModelFingerprint, ReferencePolicy, Request,
    RequestId, Reservation, Runtime, Submission, SubmissionId, SubmitError, Usage,
    WorkerCapacities, WorkerEvent,
};

fn capacities() -> WorkerCapacities {
    WorkerCapacities {
        max_requests: 4,
        tokens: 100,
        cache: 100,
    }
}

fn request(id: u64, generation: u64) -> Request {
    Request {
        id: RequestId(id),
        generation: Generation(generation),
        model: ModelFingerprint::from("fake-model-v1"),
        reservation: Reservation {
            tokens: 10,
            cache: 20,
        },
    }
}

fn header(submission_id: SubmissionId, request: &Request) -> EventHeader {
    EventHeader::new(&Submission {
        submission_id,
        request: request.clone(),
    })
}

fn assert_clean(runtime: &Runtime) {
    assert_eq!(runtime.usage(), Usage::default());
}

fn wait_until(runtime: &mut Runtime, done: impl Fn(&Runtime) -> bool) -> Vec<WorkerEvent> {
    let mut events = Vec::new();
    for _ in 0..1_000 {
        events.extend(runtime.poll());
        if done(runtime) {
            return events;
        }
        thread::sleep(Duration::from_millis(1));
    }
    panic!("fake worker did not reach the expected state");
}

#[test]
fn reference_policy_matches_bend_laws_and_examples() {
    for capacity in 0..32 {
        for pending in 0..32 {
            let plan = ReferencePolicy::plan(capacity, pending);
            assert_eq!(plan.admitted + plan.queued, pending);
            assert!(plan.admitted <= capacity);
        }
    }
    let examples: Vec<_> = [(4, 7), (4, 2), (0, 3), (4, 0)]
        .into_iter()
        .map(|(capacity, pending)| {
            let plan = ReferencePolicy::plan(capacity, pending);
            (plan.admitted, plan.queued)
        })
        .collect();
    assert_eq!(examples, [(4, 3), (2, 0), (0, 3), (0, 0)]);
}

#[test]
fn bounded_admission_rejects_excess_count_and_reservations() {
    let (mut runtime, io) = Runtime::new(
        WorkerCapacities {
            max_requests: 1,
            tokens: 15,
            cache: 25,
        },
        ModelFingerprint::from("fake-model-v1"),
    );
    let first = runtime.submit(request(1, 1)).unwrap();
    assert_eq!(
        runtime.submit(request(2, 1)),
        Err(SubmitError::AdmissionRejected)
    );
    io.events
        .send(WorkerEvent::Completed(header(first, &request(1, 1))))
        .unwrap();
    assert_eq!(runtime.poll().len(), 1);
    assert_clean(&runtime);

    let oversized = Request {
        reservation: Reservation {
            tokens: 16,
            cache: 20,
        },
        ..request(3, 1)
    };
    assert_eq!(
        runtime.submit(oversized),
        Err(SubmitError::AdmissionRejected)
    );
    assert_clean(&runtime);
}

#[test]
fn fake_worker_emits_tokens_and_completes() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let _worker = FakeWorker::spawn(
        io,
        FakeBehavior::EmitTokens(vec!["hello".to_owned(), " world".to_owned()]),
    );
    runtime.submit(request(1, 1)).unwrap();
    let events = wait_until(&mut runtime, |runtime| runtime.usage().admitted == 0);
    assert!(matches!(
        events.as_slice(),
        [
            WorkerEvent::Started(_),
            WorkerEvent::Token { .. },
            WorkerEvent::Token { .. },
            WorkerEvent::Completed(_)
        ]
    ));
    assert_clean(&runtime);
}

#[test]
fn cancellation_stops_delivery_and_holds_reservation_until_ack() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let request = request(1, 1);
    let submission = runtime.submit(request.clone()).unwrap();
    let header = header(submission, &request);
    io.events.send(WorkerEvent::Started(header)).unwrap();
    assert_eq!(runtime.poll().len(), 1);

    assert!(runtime.cancel(submission));
    assert!(!runtime.cancel(submission));
    assert_eq!(runtime.usage().admitted, 1);
    io.events
        .send(WorkerEvent::Token {
            header,
            text: "hidden".to_owned(),
        })
        .unwrap();
    assert!(runtime.poll().is_empty());
    assert_eq!(runtime.usage().admitted, 1);
    assert_eq!(runtime.usage().reserved, request.reservation);

    io.events
        .send(WorkerEvent::CancellationAcknowledged(header))
        .unwrap();
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
    io.events
        .send(WorkerEvent::CancellationAcknowledged(header))
        .unwrap();
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
}

#[test]
fn completion_racing_cancellation_releases_without_delivery() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let request = request(1, 1);
    let submission = runtime.submit(request.clone()).unwrap();
    let header = header(submission, &request);
    assert!(runtime.cancel(submission));
    io.events.send(WorkerEvent::Completed(header)).unwrap();
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
    io.events
        .send(WorkerEvent::CancellationAcknowledged(header))
        .unwrap();
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
}

#[test]
fn fake_worker_cancellation_delivers_nothing() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let _worker = FakeWorker::spawn(io, FakeBehavior::EmitTokens(vec!["hidden".to_owned()]));
    let submission = runtime.submit(request(1, 1)).unwrap();
    assert!(runtime.cancel(submission));
    let events = wait_until(&mut runtime, |runtime| runtime.usage().admitted == 0);
    assert!(events.is_empty());
    assert_clean(&runtime);
}

#[test]
fn duplicate_completion_is_ignored_without_double_release() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let _worker = FakeWorker::spawn(io, FakeBehavior::DuplicateCompletion);
    runtime.submit(request(1, 1)).unwrap();
    let events = wait_until(&mut runtime, |runtime| runtime.usage().admitted == 0);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, WorkerEvent::Completed(_)))
            .count(),
        1
    );
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
}

#[test]
fn stale_generation_completion_does_not_release_new_request() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let old_request = request(1, 1);
    let old_submission = runtime.submit(old_request.clone()).unwrap();
    let old_header = header(old_submission, &old_request);
    io.events.send(WorkerEvent::Completed(old_header)).unwrap();
    runtime.poll();

    let new_request = request(1, 2);
    let new_submission = runtime.submit(new_request.clone()).unwrap();
    io.events.send(WorkerEvent::Completed(old_header)).unwrap();
    assert!(runtime.poll().is_empty());
    assert_eq!(runtime.usage().admitted, 1);
    assert_eq!(runtime.usage().reserved, new_request.reservation);

    io.events
        .send(WorkerEvent::Completed(header(new_submission, &new_request)))
        .unwrap();
    assert_eq!(runtime.poll().len(), 1);
    assert_clean(&runtime);
}

#[test]
fn fake_worker_stale_generation_completion_is_ignored() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let _worker = FakeWorker::spawn(io, FakeBehavior::StaleGenerationCompletion);
    runtime.submit(request(1, 1)).unwrap();
    let events = wait_until(&mut runtime, |runtime| runtime.usage().admitted == 0);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, WorkerEvent::Completed(_)))
            .count(),
        1
    );
    assert_clean(&runtime);
}

#[test]
fn mid_request_failure_releases_exactly_once() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let _worker = FakeWorker::spawn(io, FakeBehavior::FailMidRequest);
    runtime.submit(request(1, 1)).unwrap();
    let events = wait_until(&mut runtime, |runtime| runtime.usage().admitted == 0);
    assert!(matches!(
        events.as_slice(),
        [
            WorkerEvent::Started(_),
            WorkerEvent::Token { .. },
            WorkerEvent::Failed { .. }
        ]
    ));
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
}

#[test]
fn worker_death_releases_every_reservation_exactly_once() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    runtime.submit(request(1, 1)).unwrap();
    runtime.submit(request(2, 1)).unwrap();
    assert_eq!(runtime.usage().admitted, 2);
    let _worker = FakeWorker::spawn(io, FakeBehavior::Die);
    wait_until(&mut runtime, |runtime| !runtime.worker_alive());
    assert_clean(&runtime);
    assert!(runtime.poll().is_empty());
    assert_clean(&runtime);
    assert_eq!(
        runtime.submit(request(3, 1)),
        Err(SubmitError::WorkerUnavailable)
    );
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ExpectedDelivery {
    Running,
    Cancelling,
}

#[derive(Clone)]
struct ExpectedRequest {
    request: Request,
    delivery: ExpectedDelivery,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.0 = value;
        value.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn index(&mut self, length: usize) -> usize {
        (self.next() % length as u64) as usize
    }
}

#[test]
fn randomized_interleavings_conserve_reservations_after_each_step() {
    let (mut runtime, io) = Runtime::new(capacities(), ModelFingerprint::from("fake-model-v1"));
    let mut rng = Rng(0x5eed_cafe_f00d_d00d);
    let mut expected: HashMap<SubmissionId, ExpectedRequest> = HashMap::new();
    let mut retired = Vec::new();
    let mut generations = HashMap::new();

    for step in 0..500 {
        let operation = rng.index(9);
        match operation {
            0 => {
                let id = RequestId(rng.index(8) as u64);
                let generation = generations.get(&id).copied().unwrap_or(0) + 1;
                let mut request = request(id.0, generation);
                request.reservation = Reservation {
                    tokens: 1 + rng.index(15) as u64,
                    cache: 1 + rng.index(20) as u64,
                };
                if let Ok(submission) = runtime.submit(request.clone()) {
                    generations.insert(id, generation);
                    expected.insert(
                        submission,
                        ExpectedRequest {
                            request,
                            delivery: ExpectedDelivery::Running,
                        },
                    );
                }
            }
            1..=5 if !expected.is_empty() => {
                let submission =
                    expected.keys().copied().collect::<Vec<_>>()[rng.index(expected.len())];
                let current = expected.get(&submission).unwrap().clone();
                let header = header(submission, &current.request);
                match operation {
                    1 => {
                        runtime.cancel(submission);
                        expected.get_mut(&submission).unwrap().delivery =
                            ExpectedDelivery::Cancelling;
                    }
                    2 => {
                        io.events
                            .send(WorkerEvent::Token {
                                header,
                                text: "random".to_owned(),
                            })
                            .unwrap();
                    }
                    3 | 4 => {
                        let event = if operation == 3 {
                            WorkerEvent::Completed(header)
                        } else {
                            WorkerEvent::Failed {
                                header,
                                error: "random failure".to_owned(),
                            }
                        };
                        io.events.send(event).unwrap();
                        let finished = expected.remove(&submission).unwrap();
                        retired.push((submission, finished.request));
                    }
                    5 => {
                        io.events
                            .send(WorkerEvent::CancellationAcknowledged(header))
                            .unwrap();
                        if current.delivery == ExpectedDelivery::Cancelling {
                            let finished = expected.remove(&submission).unwrap();
                            retired.push((submission, finished.request));
                        }
                    }
                    _ => unreachable!(),
                }
            }
            6 | 7 if !retired.is_empty() => {
                let (submission, request) = retired[rng.index(retired.len())].clone();
                let mut header = header(submission, &request);
                if operation == 7 {
                    header.generation = Generation(header.generation.0.wrapping_sub(1));
                }
                io.events.send(WorkerEvent::Completed(header)).unwrap();
            }
            _ => {}
        }

        runtime.poll();
        let reserved = expected
            .values()
            .fold(Reservation::default(), |total, active| Reservation {
                tokens: total.tokens + active.request.reservation.tokens,
                cache: total.cache + active.request.reservation.cache,
            });
        assert_eq!(
            runtime.usage(),
            Usage {
                admitted: expected.len(),
                reserved,
            },
            "conservation failed at step {step}, operation {operation}"
        );
    }

    let final_requests: Vec<_> = expected.drain().collect();
    let mut remaining = final_requests.len();
    for (submission, active) in final_requests {
        let header = header(submission, &active.request);
        let event = if active.delivery == ExpectedDelivery::Cancelling {
            WorkerEvent::CancellationAcknowledged(header)
        } else {
            WorkerEvent::Completed(header)
        };
        io.events.send(event).unwrap();
        runtime.poll();
        remaining -= 1;
        assert_eq!(runtime.usage().admitted, remaining);
    }
    assert_clean(&runtime);
    drop(io);
    runtime.poll();
    assert_clean(&runtime);
}
