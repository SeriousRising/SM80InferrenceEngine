use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

use crate::{
    Generation, ModelFingerprint, Policy, ReferencePolicy, RequestId, Reservation, Submission,
    SubmissionId, Usage, WorkerCapacities, WorkerCommand, WorkerEvent, WorkerIo,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Delivery {
    Running { started: bool },
    Cancelling,
}

#[derive(Clone, Debug)]
struct ActiveRequest {
    id: RequestId,
    generation: Generation,
    reservation: Reservation,
    delivery: Delivery,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SubmitError {
    AdmissionRejected,
    DuplicateRequest,
    ModelMismatch,
    WorkerUnavailable,
}

pub struct Runtime {
    capacities: WorkerCapacities,
    model: ModelFingerprint,
    policy: Box<dyn Policy>,
    commands: Sender<WorkerCommand>,
    events: Receiver<WorkerEvent>,
    active: HashMap<SubmissionId, ActiveRequest>,
    buffered_events: Vec<WorkerEvent>,
    usage: Usage,
    next_submission: u64,
    worker_alive: bool,
}

impl Runtime {
    pub fn new(capacities: WorkerCapacities, model: ModelFingerprint) -> (Self, WorkerIo) {
        Self::with_policy(capacities, model, ReferencePolicy)
    }

    pub fn with_policy<P: Policy + 'static>(
        capacities: WorkerCapacities,
        model: ModelFingerprint,
        policy: P,
    ) -> (Self, WorkerIo) {
        let (command_tx, command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        (
            Self {
                capacities,
                model,
                policy: Box::new(policy),
                commands: command_tx,
                events: event_rx,
                active: HashMap::new(),
                buffered_events: Vec::new(),
                usage: Usage::default(),
                next_submission: 1,
                worker_alive: true,
            },
            WorkerIo {
                commands: command_rx,
                events: event_tx,
            },
        )
    }

    pub fn submit(&mut self, request: crate::Request) -> Result<SubmissionId, SubmitError> {
        if !self.worker_alive {
            return Err(SubmitError::WorkerUnavailable);
        }
        if request.model != self.model {
            return Err(SubmitError::ModelMismatch);
        }
        if self.active.values().any(|active| active.id == request.id) {
            return Err(SubmitError::DuplicateRequest);
        }
        if !self
            .policy
            .admit(self.capacities, self.usage, request.reservation)
        {
            return Err(SubmitError::AdmissionRejected);
        }

        let submission_id = SubmissionId(self.next_submission);
        self.next_submission += 1;
        let submission = Submission {
            submission_id,
            request,
        };
        self.usage.reserve(submission.request.reservation);
        self.active.insert(
            submission_id,
            ActiveRequest {
                id: submission.request.id,
                generation: submission.request.generation,
                reservation: submission.request.reservation,
                delivery: Delivery::Running { started: false },
            },
        );
        if self
            .commands
            .send(WorkerCommand::Submit(submission))
            .is_err()
        {
            self.release(submission_id);
            self.drain_queued_events();
            self.worker_died();
            return Err(SubmitError::WorkerUnavailable);
        }
        Ok(submission_id)
    }

    pub fn cancel(&mut self, submission_id: SubmissionId) -> bool {
        let Some(active) = self.active.get_mut(&submission_id) else {
            return false;
        };
        if active.delivery == Delivery::Cancelling {
            return false;
        }
        active.delivery = Delivery::Cancelling;
        if self
            .commands
            .send(WorkerCommand::Cancel { submission_id })
            .is_err()
        {
            self.drain_queued_events();
            self.worker_died();
        }
        true
    }

    pub fn poll(&mut self) -> Vec<WorkerEvent> {
        let mut delivered = std::mem::take(&mut self.buffered_events);
        loop {
            match self.events.try_recv() {
                Ok(event) => self.handle_event(event, &mut delivered),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.worker_died();
                    break;
                }
            }
        }
        delivered
    }

    pub fn usage(&self) -> Usage {
        self.usage
    }

    pub fn worker_alive(&self) -> bool {
        self.worker_alive
    }

    fn handle_event(&mut self, event: WorkerEvent, delivered: &mut Vec<WorkerEvent>) {
        let header = event.header();
        let Some(active) = self.active.get(&header.submission_id) else {
            return;
        };
        if active.id != header.request_id || active.generation != header.generation {
            return;
        }

        match event {
            WorkerEvent::CancellationAcknowledged(_) => {
                if active.delivery == Delivery::Cancelling {
                    self.release(header.submission_id);
                }
            }
            // A terminal event means the worker holds nothing for this submission, so it
            // releases even while cancelling; a worker need not ack a cancel for finished work.
            WorkerEvent::Completed(_)
            | WorkerEvent::Failed { .. }
            | WorkerEvent::UpstreamError { .. }
                if active.delivery == Delivery::Cancelling =>
            {
                self.release(header.submission_id);
            }
            WorkerEvent::Started(_) if active.delivery == Delivery::Cancelling => {}
            WorkerEvent::Token { .. } if active.delivery == Delivery::Cancelling => {}
            WorkerEvent::Started(_) => {
                let Delivery::Running { started } = &mut self
                    .active
                    .get_mut(&header.submission_id)
                    .expect("active request remains present")
                    .delivery
                else {
                    unreachable!()
                };
                if !*started {
                    *started = true;
                    delivered.push(event);
                }
            }
            WorkerEvent::Completed(_)
            | WorkerEvent::Failed { .. }
            | WorkerEvent::UpstreamError { .. } => {
                self.release(header.submission_id);
                delivered.push(event);
            }
            WorkerEvent::Token { .. } => delivered.push(event),
        }
    }

    fn release(&mut self, submission_id: SubmissionId) {
        if let Some(active) = self.active.remove(&submission_id) {
            self.usage.release(active.reservation);
        }
    }

    fn drain_queued_events(&mut self) {
        let mut drained = Vec::new();
        while let Ok(event) = self.events.try_recv() {
            self.handle_event(event, &mut drained);
        }
        self.buffered_events.extend(drained);
    }

    fn worker_died(&mut self) {
        if !self.worker_alive && self.active.is_empty() {
            return;
        }
        self.worker_alive = false;
        let submissions: Vec<_> = self.active.keys().copied().collect();
        for submission_id in submissions {
            self.release(submission_id);
        }
    }
}
