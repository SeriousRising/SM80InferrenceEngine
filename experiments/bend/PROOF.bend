import Base
import ./scheduler.bend as Scheduler
import ./LAWS.bend as Laws

def Laws.conserves_requests(capacity, pending):
  match capacity pending:
    case 0n _:
      {==}
    case 1n+c 0n:
      {==}
    case 1n+c 1n+p:
      %Laws.conserves_requests(c, p) : {1n+Nat.add(Scheduler.admitted(c, p), Scheduler.queued(c, p)) == 1n+_ : Nat}
      {==}

def Laws.respects_capacity(capacity, pending):
  match capacity pending:
    case 0n _:
      {==}
    case 1n+c 0n:
      {==}
    case 1n+c 1n+p:
      Laws.respects_capacity(c, p)

def Laws.examples():
  {==}
