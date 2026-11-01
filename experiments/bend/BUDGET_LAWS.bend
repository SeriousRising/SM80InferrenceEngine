import Base
import ./policy.bend as Policy

law reject_conserves_admitted:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == admitted : Nat}

law reject_conserves_tokens:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == reserved_tokens : Nat}

law reject_conserves_cache:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == reserved_cache : Nat}

law admit_conserves_admitted:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == 1n+admitted : Nat}

law admit_conserves_tokens:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == Nat.add(reserved_tokens, request_tokens) : Nat}

law admit_conserves_cache:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == Nat.add(reserved_cache, request_cache) : Nat}

law accepted_respects_max_requests:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Nat.is_le(Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), max_requests) == True{} : Bool}

law accepted_respects_token_budget:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Nat.is_le(Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), token_budget) == True{} : Bool}

law accepted_respects_cache_budget:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Nat.is_le(Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), cache_budget) == True{} : Bool}

law rejected_respects_max_requests:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for valid: {Policy.valid(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache) == True{} : Bool}
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Nat.is_le(Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), max_requests) == True{} : Bool}

law rejected_respects_token_budget:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for valid: {Policy.valid(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache) == True{} : Bool}
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Nat.is_le(Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), token_budget) == True{} : Bool}

law rejected_respects_cache_budget:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for valid: {Policy.valid(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache) == True{} : Bool}
  for rejected: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == False{} : Bool}
  {Nat.is_le(Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), cache_budget) == True{} : Bool}

law admission_monotone:
  for +max_requests: Nat
  for +token_budget: Nat
  for +cache_budget: Nat
  for +admitted: Nat
  for +reserved_tokens: Nat
  for +reserved_cache: Nat
  for +smaller_admitted: Nat
  for +smaller_tokens: Nat
  for +smaller_cache: Nat
  for +request_tokens: Nat
  for +request_cache: Nat
  for smaller_count: {Nat.is_le(smaller_admitted, admitted) == True{} : Bool}
  for smaller_token_usage: {Nat.is_le(smaller_tokens, reserved_tokens) == True{} : Bool}
  for smaller_cache_usage: {Nat.is_le(smaller_cache, reserved_cache) == True{} : Bool}
  for accepted: {Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache) == True{} : Bool}
  {Policy.admit(max_requests, token_budget, cache_budget, smaller_admitted, smaller_tokens, smaller_cache, request_tokens, request_cache) == True{} : Bool}
