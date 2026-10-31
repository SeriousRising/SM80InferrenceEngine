use std::collections::HashMap;
use std::thread::{self, JoinHandle};

use crate::{EventHeader, Generation, Submission, WorkerCommand, WorkerEvent, WorkerIo};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FakeBehavior {
    Complete,
    EmitTokens(Vec<String>),
    FailMidRequest,
    DuplicateCompletion,
    StaleGenerationCompletion,
    Die,
}

pub struct FakeWorker;

impl FakeWorker {
    pub fn spawn(io: WorkerIo, behavior: FakeBehavior) -> JoinHandle<()> {
        thread::spawn(move || run(io, behavior))
    }
}

fn run(io: WorkerIo, behavior: FakeBehavior) {
    let mut known = HashMap::new();
    while let Ok(command) = io.commands.recv() {
        match command {
            WorkerCommand::Submit(submission) => {
                let header = EventHeader::new(&submission);
                known.insert(submission.submission_id, header);
                if send(&io, WorkerEvent::Started(header)).is_err() {
                    return;
                }
                match &behavior {
                    FakeBehavior::Complete => complete(&io, &submission),
                    FakeBehavior::EmitTokens(tokens) => {
                        for text in tokens {
                            if send(
                                &io,
                                WorkerEvent::Token {
                                    header,
                                    text: text.clone(),
                                },
                            )
                            .is_err()
                            {
                                return;
                            }
                        }
                        complete(&io, &submission);
                    }
                    FakeBehavior::FailMidRequest => {
                        if send(
                            &io,
                            WorkerEvent::Token {
                                header,
                                text: "partial".to_owned(),
                            },
                        )
                        .is_err()
                        {
                            return;
                        }
                        if send(
                            &io,
                            WorkerEvent::Failed {
                                header,
                                error: "injected failure".to_owned(),
                            },
                        )
                        .is_err()
                        {
                            return;
                        }
                    }
                    FakeBehavior::DuplicateCompletion => {
                        complete(&io, &submission);
                        complete(&io, &submission);
                    }
                    FakeBehavior::StaleGenerationCompletion => {
                        complete(&io, &submission);
                        let stale = EventHeader {
                            generation: Generation(header.generation.0.wrapping_sub(1)),
                            ..header
                        };
                        if send(&io, WorkerEvent::Completed(stale)).is_err() {
                            return;
                        }
                    }
                    FakeBehavior::Die => return,
                }
            }
            WorkerCommand::Cancel { submission_id } => {
                if let Some(header) = known.get(&submission_id)
                    && send(&io, WorkerEvent::CancellationAcknowledged(*header)).is_err()
                {
                    return;
                }
            }
        }
    }
}

fn complete(io: &WorkerIo, submission: &Submission) {
    let _ = send(io, WorkerEvent::Completed(EventHeader::new(submission)));
}

fn send(io: &WorkerIo, event: WorkerEvent) -> Result<(), std::sync::mpsc::SendError<WorkerEvent>> {
    io.events.send(event)
}
