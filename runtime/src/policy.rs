use crate::{Reservation, Usage, WorkerCapacities};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdmissionPlan {
    pub admitted: usize,
    pub queued: usize,
}

pub trait Policy: Send {
    fn admit(&self, capacities: WorkerCapacities, usage: Usage, reservation: Reservation) -> bool;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReferencePolicy;

impl ReferencePolicy {
    pub fn plan(capacity: usize, pending: usize) -> AdmissionPlan {
        let admitted = capacity.min(pending);
        AdmissionPlan {
            admitted,
            queued: pending - admitted,
        }
    }
}

impl Policy for ReferencePolicy {
    fn admit(&self, capacities: WorkerCapacities, usage: Usage, reservation: Reservation) -> bool {
        usage.fits(capacities, reservation)
    }
}
