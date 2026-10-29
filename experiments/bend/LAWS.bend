import Base
import ./scheduler.bend as Scheduler

# These are the experiment's proposed laws, not an approved engine spec.
law conserves_requests:
  for +capacity: Nat
  for +pending: Nat
  {Nat.add(Scheduler.admitted(capacity, pending), Scheduler.queued(capacity, pending)) == pending : Nat}

law respects_capacity:
  for +capacity: Nat
  for pending: Nat
  {Nat.is_le(Scheduler.admitted(capacity, pending), capacity) == True{} : Bool}

law examples:
  {Scheduler.main() == [(4n, 3n), (2n, 0n), (0n, 3n), (0n, 0n)] : List<(Nat & Nat)>}
