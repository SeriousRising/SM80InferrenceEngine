import Base

def valid(
  +max_requests: Nat,
  +token_budget: Nat,
  +cache_budget: Nat,
  +admitted: Nat,
  +reserved_tokens: Nat,
  +reserved_cache: Nat
) -> Bool:
  Nat.is_le(admitted, max_requests) &&
  (Nat.is_le(reserved_tokens, token_budget) &&
  Nat.is_le(reserved_cache, cache_budget))

def admit(
  +max_requests: Nat,
  +token_budget: Nat,
  +cache_budget: Nat,
  +admitted: Nat,
  +reserved_tokens: Nat,
  +reserved_cache: Nat,
  +request_tokens: Nat,
  +request_cache: Nat
) -> Bool:
  Nat.is_lt(admitted, max_requests) &&
  (Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget) &&
  Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget))

def next_admitted_with(decision: Bool, +admitted: Nat) -> Nat:
  match decision:
    case False{}:
      admitted
    case True{}:
      1n+admitted

def next_tokens_with(decision: Bool, +reserved_tokens: Nat, +request_tokens: Nat) -> Nat:
  match decision:
    case False{}:
      reserved_tokens
    case True{}:
      Nat.add(reserved_tokens, request_tokens)

def next_cache_with(decision: Bool, +reserved_cache: Nat, +request_cache: Nat) -> Nat:
  match decision:
    case False{}:
      reserved_cache
    case True{}:
      Nat.add(reserved_cache, request_cache)

def next_admitted(
  +max_requests: Nat,
  +token_budget: Nat,
  +cache_budget: Nat,
  +admitted: Nat,
  +reserved_tokens: Nat,
  +reserved_cache: Nat,
  +request_tokens: Nat,
  +request_cache: Nat
) -> Nat:
  next_admitted_with(
    admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache),
    admitted
  )

def next_tokens(
  +max_requests: Nat,
  +token_budget: Nat,
  +cache_budget: Nat,
  +admitted: Nat,
  +reserved_tokens: Nat,
  +reserved_cache: Nat,
  +request_tokens: Nat,
  +request_cache: Nat
) -> Nat:
  next_tokens_with(
    admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache),
    reserved_tokens,
    request_tokens
  )

def next_cache(
  +max_requests: Nat,
  +token_budget: Nat,
  +cache_budget: Nat,
  +admitted: Nat,
  +reserved_tokens: Nat,
  +reserved_cache: Nat,
  +request_tokens: Nat,
  +request_cache: Nat
) -> Nat:
  next_cache_with(
    admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache),
    reserved_cache,
    request_cache
  )

def main() -> List<Bool>:
  [
    admit(1n, 10n, 10n, 0n, 0n, 0n, 10n, 10n),
    admit(1n, 10n, 10n, 1n, 0n, 0n, 0n, 0n),
    admit(2n, 10n, 10n, 0n, 9n, 0n, 2n, 0n),
    admit(2n, 10n, 10n, 0n, 0n, 9n, 0n, 2n)
  ]
