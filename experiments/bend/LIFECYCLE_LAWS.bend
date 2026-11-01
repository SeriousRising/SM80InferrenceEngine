import Base
import ./lifecycle.bend as Lifecycle

law stale_event_changes_nothing:
  for +state: Lifecycle.State
  for +expected_generation: Nat
  for +kind: Lifecycle.EventKind
  for +generation: Nat
  for stale: {Nat.is_eq(expected_generation, generation) == False{} : Bool}
  {Lifecycle.transition(state, expected_generation, Lifecycle.Input{kind, generation}) == Lifecycle.Step{state, False{}, False{}} : Lifecycle.Step}

law released_absorbing:
  for +expected_generation: Nat
  for +kind: Lifecycle.EventKind
  for +generation: Nat
  {Lifecycle.transition(Lifecycle.Released{}, expected_generation, Lifecycle.Input{kind, generation}) == Lifecycle.Step{Lifecycle.Released{}, False{}, False{}} : Lifecycle.Step}

law release_enters_released:
  for +state: Lifecycle.State
  for +expected_generation: Nat
  for +kind: Lifecycle.EventKind
  for +generation: Nat
  for released: {Lifecycle.step_release(Lifecycle.transition(state, expected_generation, Lifecycle.Input{kind, generation})) == True{} : Bool}
  {Lifecycle.step_state(Lifecycle.transition(state, expected_generation, Lifecycle.Input{kind, generation})) == Lifecycle.Released{} : Lifecycle.State}

law cancelling_delivers_nothing:
  for +expected_generation: Nat
  for +kind: Lifecycle.EventKind
  for +generation: Nat
  {Lifecycle.step_deliver(Lifecycle.transition(Lifecycle.Cancelling{}, expected_generation, Lifecycle.Input{kind, generation})) == False{} : Bool}

law cancel_ack_before_cancel_changes_nothing:
  for +started: Bool
  for +expected_generation: Nat
  for +generation: Nat
  {Lifecycle.transition(Lifecycle.Running{started}, expected_generation, Lifecycle.Input{Lifecycle.CancelAck{}, generation}) == Lifecycle.Step{Lifecycle.Running{started}, False{}, False{}} : Lifecycle.Step}

law cancel_holds_reservation:
  for +started: Bool
  for +expected_generation: Nat
  for +generation: Nat
  for matching: {Nat.is_eq(expected_generation, generation) == True{} : Bool}
  {Lifecycle.transition(Lifecycle.Running{started}, expected_generation, Lifecycle.Input{Lifecycle.Cancel{}, generation}) == Lifecycle.Step{Lifecycle.Cancelling{}, False{}, False{}} : Lifecycle.Step}

law cancellation_ack_releases:
  for +expected_generation: Nat
  for +generation: Nat
  for matching: {Nat.is_eq(expected_generation, generation) == True{} : Bool}
  {Lifecycle.transition(Lifecycle.Cancelling{}, expected_generation, Lifecycle.Input{Lifecycle.CancelAck{}, generation}) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}

law worker_died_running_releases:
  for +started: Bool
  for +expected_generation: Nat
  for +generation: Nat
  for matching: {Nat.is_eq(expected_generation, generation) == True{} : Bool}
  {Lifecycle.transition(Lifecycle.Running{started}, expected_generation, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}

law worker_died_cancelling_releases:
  for +expected_generation: Nat
  for +generation: Nat
  for matching: {Nat.is_eq(expected_generation, generation) == True{} : Bool}
  {Lifecycle.transition(Lifecycle.Cancelling{}, expected_generation, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}
