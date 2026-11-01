import Base

type State is Data:
  Idle{}
  Running{started: Bool}
  Cancelling{}
  Released{}

type EventKind is Data:
  Submit{}
  Started{}
  Token{}
  Completed{}
  Failed{}
  Cancel{}
  CancelAck{}
  WorkerDied{}

type LifecycleEvent is Data:
  Input{kind: EventKind, generation: Nat}

type Step is Data:
  Step{state: State, deliver: Bool, release: Bool}

def event_kind(+event: LifecycleEvent) -> EventKind:
  match event:
    case Input{kind, _}:
      kind

def event_generation(+event: LifecycleEvent) -> Nat:
  match event:
    case Input{_, generation}:
      generation

def unchanged(state: State) -> Step:
  Step{state, False{}, False{}}

def start(started: Bool) -> Step:
  match started:
    case False{}:
      Step{Running{True{}}, True{}, False{}}
    case True{}:
      unchanged(Running{True{}})

def transition_current(state: State, kind: EventKind) -> Step:
  match state:
    case Idle{}:
      match kind:
        case Submit{}:
          Step{Running{False{}}, False{}, False{}}
        case WorkerDied{}:
          Step{Released{}, False{}, False{}}
        case Started{}:
          unchanged(Idle{})
        case Token{}:
          unchanged(Idle{})
        case Completed{}:
          unchanged(Idle{})
        case Failed{}:
          unchanged(Idle{})
        case Cancel{}:
          unchanged(Idle{})
        case CancelAck{}:
          unchanged(Idle{})
    case Running{started}:
      match kind:
        case Started{}:
          start(started)
        case Token{}:
          Step{Running{started}, True{}, False{}}
        case Completed{}:
          Step{Released{}, True{}, True{}}
        case Failed{}:
          Step{Released{}, True{}, True{}}
        case Cancel{}:
          Step{Cancelling{}, False{}, False{}}
        case WorkerDied{}:
          Step{Released{}, False{}, True{}}
        case Submit{}:
          unchanged(Running{started})
        case CancelAck{}:
          unchanged(Running{started})
    case Cancelling{}:
      match kind:
        case Completed{}:
          Step{Released{}, False{}, True{}}
        case Failed{}:
          Step{Released{}, False{}, True{}}
        case CancelAck{}:
          Step{Released{}, False{}, True{}}
        case WorkerDied{}:
          Step{Released{}, False{}, True{}}
        case Submit{}:
          unchanged(Cancelling{})
        case Started{}:
          unchanged(Cancelling{})
        case Token{}:
          unchanged(Cancelling{})
        case Cancel{}:
          unchanged(Cancelling{})
    case Released{}:
      match kind:
        case Submit{}:
          unchanged(Released{})
        case Started{}:
          unchanged(Released{})
        case Token{}:
          unchanged(Released{})
        case Completed{}:
          unchanged(Released{})
        case Failed{}:
          unchanged(Released{})
        case Cancel{}:
          unchanged(Released{})
        case CancelAck{}:
          unchanged(Released{})
        case WorkerDied{}:
          unchanged(Released{})

def transition_with(state: State, +event: LifecycleEvent, current: Bool) -> Step:
  match current:
    case False{}:
      unchanged(state)
    case True{}:
      transition_current(state, event_kind(event))

def transition(state: State, expected_generation: Nat, +event: LifecycleEvent) -> Step:
  transition_with(state, event, Nat.is_eq(expected_generation, event_generation(event)))

def step_state(step: Step) -> State:
  match step:
    case Step{state, _, _}:
      state

def step_deliver(step: Step) -> Bool:
  match step:
    case Step{_, deliver, _}:
      deliver

def step_release(step: Step) -> Bool:
  match step:
    case Step{_, _, release}:
      release

def main() -> List<Bool>:
  [
    step_release(transition(Running{False{}}, 1n, Input{CancelAck{}, 1n})),
    step_release(transition(Running{False{}}, 1n, Input{Cancel{}, 1n})),
    step_release(transition(Cancelling{}, 1n, Input{Completed{}, 1n})),
    step_release(transition(Running{False{}}, 1n, Input{Completed{}, 2n}))
  ]
