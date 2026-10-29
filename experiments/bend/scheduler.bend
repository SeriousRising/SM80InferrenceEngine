import Base

# A batch reserves at most capacity request slots. These are request counts,
# not tensor data or GPU kernels; Nat keeps the laws independent of overflow.
def admitted(capacity: Nat, pending: Nat) -> Nat:
  match capacity pending:
    case 0n _:
      0n
    case 1n+c 0n:
      0n
    case 1n+c 1n+p:
      1n+admitted(c, p)

def queued(capacity: Nat, pending: Nat) -> Nat:
  match capacity pending:
    case 0n p:
      p
    case 1n+c 0n:
      0n
    case 1n+c 1n+p:
      queued(c, p)

def plan(+capacity: Nat, +pending: Nat) -> Nat & Nat:
  ready waiting = admitted(capacity, pending) queued(capacity, pending)
  (ready, waiting)

def main() -> List<(Nat & Nat)>:
  [plan(4n, 7n), plan(4n, 2n), plan(0n, 3n), plan(4n, 0n)]
