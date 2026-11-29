use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Policy, Reservation, Usage, WorkerCapacities};

unsafe extern "C" {
    fn sm80_admit(
        max_requests: u64,
        token_budget: u64,
        cache_budget: u64,
        admitted: u64,
        reserved_tokens: u64,
        reserved_cache: u64,
        request_tokens: u64,
        request_cache: u64,
    ) -> i32;
}

/// Maximum immediate Nat value supported by the Bend policy runtime (`2^24 - 1`).
pub const BEND_NAT_MAX: u64 = (1u64 << 24) - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BendPolicyError;

impl fmt::Display for BendPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Bend admission input exceeds its checked Nat range")
    }
}

impl std::error::Error for BendPolicyError {}

#[derive(Debug, Default)]
pub struct BendPolicy {
    failures: AtomicU64,
}

impl BendPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates that worker capacities fit within Bend's 24-bit `Nat` immediate range.
    pub fn validate_capacities(capacities: WorkerCapacities) -> Result<(), BendPolicyError> {
        if (capacities.max_requests as u64) > BEND_NAT_MAX
            || capacities.tokens > BEND_NAT_MAX
            || capacities.cache > BEND_NAT_MAX
        {
            return Err(BendPolicyError);
        }
        Ok(())
    }

    pub fn try_admit(
        &self,
        capacities: WorkerCapacities,
        usage: Usage,
        reservation: Reservation,
    ) -> Result<bool, BendPolicyError> {
        let decision = unsafe {
            sm80_admit(
                capacities.max_requests as u64,
                capacities.tokens,
                capacities.cache,
                usage.admitted as u64,
                usage.reserved.tokens,
                usage.reserved.cache,
                reservation.tokens,
                reservation.cache,
            )
        };
        match decision {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BendPolicyError),
        }
    }

    pub fn failure_count(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }
}

impl Policy for BendPolicy {
    fn admit(&self, capacities: WorkerCapacities, usage: Usage, reservation: Reservation) -> bool {
        self.try_admit(capacities, usage, reservation)
            .unwrap_or_else(|error| {
                self.failures.fetch_add(1, Ordering::Relaxed);
                eprintln!("Bend policy failed closed: {error}");
                false
            })
    }
}
