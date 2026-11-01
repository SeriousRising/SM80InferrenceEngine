import Base
import ./lifecycle.bend as Lifecycle
import ./LIFECYCLE_LAWS.bend as Laws

def false_is_empty(value: Bool) -> Type:
  match value:
    case False{}:
      Empty
    case True{}:
      Unit

def true_false_empty(proof: {True{} == False{} : Bool}) -> Empty:
  %proof : {false_is_empty(_) : Type}
  Unit{}

def false_true_empty(proof: {False{} == True{} : Bool}) -> Empty:
  true_false_empty(Equal.sym(Bool, False{}, True{}, proof))

def empty_elim(-A: Type, empty: Empty) -> A:
  match empty:

def stale_event_changes_nothing_with(state: Lifecycle.State, expected_generation: Nat, kind: Lifecycle.EventKind, generation: Nat, current: Bool, stale: {current == False{} : Bool}) -> {Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current) == Lifecycle.Step{state, False{}, False{}} : Lifecycle.Step}:
  match current:
    case False{}:
      {==}
    case True{}:
      empty_elim({Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current) == Lifecycle.Step{state, False{}, False{}} : Lifecycle.Step}, true_false_empty(stale))

def released_absorbing_with(current: Bool, expected_generation: Nat, kind: Lifecycle.EventKind, generation: Nat) -> {Lifecycle.transition_with(Lifecycle.Released{}, Lifecycle.Input{kind, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, False{}} : Lifecycle.Step}:
  match current:
    case False{}:
      {==}
    case True{}:
      match kind:
        case Lifecycle.Submit{}:
          {==}
        case Lifecycle.Started{}:
          {==}
        case Lifecycle.Token{}:
          {==}
        case Lifecycle.Completed{}:
          {==}
        case Lifecycle.Failed{}:
          {==}
        case Lifecycle.Cancel{}:
          {==}
        case Lifecycle.CancelAck{}:
          {==}
        case Lifecycle.WorkerDied{}:
          {==}

def started_release_empty(started: Bool, released: {Lifecycle.step_release(Lifecycle.start(started)) == True{} : Bool}) -> Empty:
  match started:
    case False{}:
      false_true_empty(released)
    case True{}:
      false_true_empty(released)

def release_enters_released_with(current: Bool, state: Lifecycle.State, expected_generation: Nat, kind: Lifecycle.EventKind, generation: Nat, released: {Lifecycle.step_release(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == True{} : Bool}) -> {Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}:
  match current:
    case False{}:
      empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
    case True{}:
      match state:
        case Lifecycle.Idle{}:
          match kind:
            case Lifecycle.Submit{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Started{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Token{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Completed{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Failed{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Cancel{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.CancelAck{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.WorkerDied{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
        case Lifecycle.Running{started}:
          match kind:
            case Lifecycle.Submit{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Started{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, started_release_empty(started, released))
            case Lifecycle.Token{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Completed{}:
              {==}
            case Lifecycle.Failed{}:
              {==}
            case Lifecycle.Cancel{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.CancelAck{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.WorkerDied{}:
              {==}
        case Lifecycle.Cancelling{}:
          match kind:
            case Lifecycle.Submit{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Started{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Token{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Completed{}:
              {==}
            case Lifecycle.Failed{}:
              {==}
            case Lifecycle.Cancel{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.CancelAck{}:
              {==}
            case Lifecycle.WorkerDied{}:
              {==}
        case Lifecycle.Released{}:
          match kind:
            case Lifecycle.Submit{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Started{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Token{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Completed{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Failed{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.Cancel{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.CancelAck{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))
            case Lifecycle.WorkerDied{}:
              empty_elim({Lifecycle.step_state(Lifecycle.transition_with(state, Lifecycle.Input{kind, generation}, current)) == Lifecycle.Released{} : Lifecycle.State}, false_true_empty(released))

def cancelling_delivers_nothing_with(current: Bool, expected_generation: Nat, kind: Lifecycle.EventKind, generation: Nat) -> {Lifecycle.step_deliver(Lifecycle.transition_with(Lifecycle.Cancelling{}, Lifecycle.Input{kind, generation}, current)) == False{} : Bool}:
  match current:
    case False{}:
      {==}
    case True{}:
      match kind:
        case Lifecycle.Submit{}:
          {==}
        case Lifecycle.Started{}:
          {==}
        case Lifecycle.Token{}:
          {==}
        case Lifecycle.Completed{}:
          {==}
        case Lifecycle.Failed{}:
          {==}
        case Lifecycle.Cancel{}:
          {==}
        case Lifecycle.CancelAck{}:
          {==}
        case Lifecycle.WorkerDied{}:
          {==}

def cancel_ack_before_cancel_changes_nothing_with(started: Bool, expected_generation: Nat, generation: Nat, current: Bool) -> {Lifecycle.transition_with(Lifecycle.Running{started}, Lifecycle.Input{Lifecycle.CancelAck{}, generation}, current) == Lifecycle.Step{Lifecycle.Running{started}, False{}, False{}} : Lifecycle.Step}:
  match current:
    case False{}:
      {==}
    case True{}:
      {==}

def cancel_holds_reservation_with(started: Bool, expected_generation: Nat, generation: Nat, current: Bool, matching: {current == True{} : Bool}) -> {Lifecycle.transition_with(Lifecycle.Running{started}, Lifecycle.Input{Lifecycle.Cancel{}, generation}, current) == Lifecycle.Step{Lifecycle.Cancelling{}, False{}, False{}} : Lifecycle.Step}:
  match current:
    case False{}:
      empty_elim({Lifecycle.transition_with(Lifecycle.Running{started}, Lifecycle.Input{Lifecycle.Cancel{}, generation}, current) == Lifecycle.Step{Lifecycle.Cancelling{}, False{}, False{}} : Lifecycle.Step}, false_true_empty(matching))
    case True{}:
      {==}

def cancellation_ack_releases_with(expected_generation: Nat, generation: Nat, current: Bool, matching: {current == True{} : Bool}) -> {Lifecycle.transition_with(Lifecycle.Cancelling{}, Lifecycle.Input{Lifecycle.CancelAck{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}:
  match current:
    case False{}:
      empty_elim({Lifecycle.transition_with(Lifecycle.Cancelling{}, Lifecycle.Input{Lifecycle.CancelAck{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}, false_true_empty(matching))
    case True{}:
      {==}

def worker_died_running_releases_with(started: Bool, expected_generation: Nat, generation: Nat, current: Bool, matching: {current == True{} : Bool}) -> {Lifecycle.transition_with(Lifecycle.Running{started}, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}:
  match current:
    case False{}:
      empty_elim({Lifecycle.transition_with(Lifecycle.Running{started}, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}, false_true_empty(matching))
    case True{}:
      {==}

def worker_died_cancelling_releases_with(expected_generation: Nat, generation: Nat, current: Bool, matching: {current == True{} : Bool}) -> {Lifecycle.transition_with(Lifecycle.Cancelling{}, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}:
  match current:
    case False{}:
      empty_elim({Lifecycle.transition_with(Lifecycle.Cancelling{}, Lifecycle.Input{Lifecycle.WorkerDied{}, generation}, current) == Lifecycle.Step{Lifecycle.Released{}, False{}, True{}} : Lifecycle.Step}, false_true_empty(matching))
    case True{}:
      {==}

def Laws.stale_event_changes_nothing(state, expected_generation, kind, generation, stale):
  stale_event_changes_nothing_with(state, expected_generation, kind, generation, Nat.is_eq(expected_generation, generation), stale)

def Laws.released_absorbing(expected_generation, kind, generation):
  released_absorbing_with(Nat.is_eq(expected_generation, generation), expected_generation, kind, generation)

def Laws.release_enters_released(state, expected_generation, kind, generation, released):
  release_enters_released_with(Nat.is_eq(expected_generation, generation), state, expected_generation, kind, generation, released)

def Laws.cancelling_delivers_nothing(expected_generation, kind, generation):
  cancelling_delivers_nothing_with(Nat.is_eq(expected_generation, generation), expected_generation, kind, generation)

def Laws.cancel_ack_before_cancel_changes_nothing(started, expected_generation, generation):
  cancel_ack_before_cancel_changes_nothing_with(started, expected_generation, generation, Nat.is_eq(expected_generation, generation))

def Laws.cancel_holds_reservation(started, expected_generation, generation, matching):
  cancel_holds_reservation_with(started, expected_generation, generation, Nat.is_eq(expected_generation, generation), matching)

def Laws.cancellation_ack_releases(expected_generation, generation, matching):
  cancellation_ack_releases_with(expected_generation, generation, Nat.is_eq(expected_generation, generation), matching)

def Laws.worker_died_running_releases(started, expected_generation, generation, matching):
  worker_died_running_releases_with(started, expected_generation, generation, Nat.is_eq(expected_generation, generation), matching)

def Laws.worker_died_cancelling_releases(expected_generation, generation, matching):
  worker_died_cancelling_releases_with(expected_generation, generation, Nat.is_eq(expected_generation, generation), matching)
