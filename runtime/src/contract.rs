use std::sync::mpsc::{Receiver, Sender};

pub const CONTRACT_VERSION: &str = "sm80-worker/v0";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RequestId(pub u64);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Generation(pub u64);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SubmissionId(pub u64);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelFingerprint(pub String);

impl From<&str> for ModelFingerprint {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Reservation {
    pub tokens: u64,
    pub cache: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkerCapacities {
    pub max_requests: usize,
    pub tokens: u64,
    pub cache: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub admitted: usize,
    pub reserved: Reservation,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Request {
    pub id: RequestId,
    pub generation: Generation,
    pub model: ModelFingerprint,
    pub reservation: Reservation,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Submission {
    pub submission_id: SubmissionId,
    pub request: Request,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventHeader {
    pub submission_id: SubmissionId,
    pub request_id: RequestId,
    pub generation: Generation,
}

impl EventHeader {
    pub fn new(submission: &Submission) -> Self {
        Self {
            submission_id: submission.submission_id,
            request_id: submission.request.id,
            generation: submission.request.generation,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkerCommand {
    Submit(Submission),
    Cancel { submission_id: SubmissionId },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkerEvent {
    Started(EventHeader),
    Token {
        header: EventHeader,
        text: String,
    },
    Completed(EventHeader),
    Failed {
        header: EventHeader,
        error: String,
    },
    /// The upstream answered with a client-visible HTTP error (4xx,
    /// e.g. its own 400 validation body or a 429 shed) before any
    /// generation started. Terminal like `Failed` (releases the
    /// reservation), but the frontend passes status/body/`Retry-After`
    /// through to the client unchanged instead of masking it as 502.
    UpstreamError {
        header: EventHeader,
        status: u16,
        body: String,
        retry_after: Option<String>,
    },
    CancellationAcknowledged(EventHeader),
}

impl WorkerEvent {
    pub fn header(&self) -> EventHeader {
        match self {
            Self::Started(header)
            | Self::Completed(header)
            | Self::CancellationAcknowledged(header) => *header,
            Self::Token { header, .. }
            | Self::Failed { header, .. }
            | Self::UpstreamError { header, .. } => *header,
        }
    }

    /// Terminal events end the submission and release its reservation.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed(_) | Self::Failed { .. } | Self::UpstreamError { .. }
        )
    }
}

pub struct WorkerIo {
    pub commands: Receiver<WorkerCommand>,
    pub events: Sender<WorkerEvent>,
}

impl Usage {
    pub(crate) fn fits(self, capacities: WorkerCapacities, reservation: Reservation) -> bool {
        self.admitted < capacities.max_requests
            && self
                .reserved
                .tokens
                .checked_add(reservation.tokens)
                .is_some_and(|tokens| tokens <= capacities.tokens)
            && self
                .reserved
                .cache
                .checked_add(reservation.cache)
                .is_some_and(|cache| cache <= capacities.cache)
    }

    pub(crate) fn reserve(&mut self, reservation: Reservation) {
        self.admitted += 1;
        self.reserved.tokens += reservation.tokens;
        self.reserved.cache += reservation.cache;
    }

    pub(crate) fn release(&mut self, reservation: Reservation) {
        self.admitted = self
            .admitted
            .checked_sub(1)
            .expect("admission count released exactly once");
        self.reserved.tokens = self
            .reserved
            .tokens
            .checked_sub(reservation.tokens)
            .expect("token reservation released exactly once");
        self.reserved.cache = self
            .reserved
            .cache
            .checked_sub(reservation.cache)
            .expect("cache reservation released exactly once");
    }
}
