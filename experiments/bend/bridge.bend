import Base
import ./policy.bend as Policy

def main() -> IO((@+max_requests:Nat -> @+token_budget:Nat -> @+cache_budget:Nat -> @+admitted:Nat -> @+reserved_tokens:Nat -> @+reserved_cache:Nat -> @+request_tokens:Nat -> @+request_cache:Nat -> Bool)):
  IO.pure((@+max_requests:Nat -> @+token_budget:Nat -> @+cache_budget:Nat -> @+admitted:Nat -> @+reserved_tokens:Nat -> @+reserved_cache:Nat -> @+request_tokens:Nat -> @+request_cache:Nat -> Bool), Policy.admit)
