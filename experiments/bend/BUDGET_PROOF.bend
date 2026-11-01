import Base
import ./policy.bend as Policy
import ./BUDGET_LAWS.bend as Laws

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

def and_left(a: Bool, +b: Bool, proof: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case False{}:
      empty_elim({a == True{} : Bool}, false_true_empty(proof))
    case True{}:
      {==}

def and_right(a: Bool, +b: Bool, proof: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case False{}:
      empty_elim({b == True{} : Bool}, false_true_empty(proof))
    case True{}:
      proof

def and_intro(a: Bool, +b: Bool, left: {a == True{} : Bool}, right: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  match a:
    case False{}:
      empty_elim({Bool.and(a, b) == True{} : Bool}, false_true_empty(left))
    case True{}:
      right

def le_refl(a: Nat) -> {Nat.is_le(a, a) == True{} : Bool}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      le_refl(p)

def le_succ(a: Nat, b: Nat, proof: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(a, 1n+b) == True{} : Bool}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      empty_elim({Nat.is_le(a, 1n+b) == True{} : Bool}, false_true_empty(proof))
    case 1n+ap 1n+bp:
      le_succ(ap, bp, proof)

def zero_le(a: Nat) -> {Nat.is_le(0n, a) == True{} : Bool}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      {==}

def succ_le_of_lt(a: Nat, b: Nat, proof: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(1n+a, b) == True{} : Bool}:
  match a b:
    case 0n 0n:
      empty_elim({Nat.is_le(1n+a, b) == True{} : Bool}, false_true_empty(proof))
    case 0n 1n+bp:
      zero_le(bp)
    case 1n+ap 0n:
      empty_elim({Nat.is_le(1n+a, b) == True{} : Bool}, false_true_empty(proof))
    case 1n+ap 1n+bp:
      succ_le_of_lt(ap, bp, proof)

def le_trans(a: Nat, b: Nat, c: Nat, ab: {Nat.is_le(a, b) == True{} : Bool}, bc: {Nat.is_le(b, c) == True{} : Bool}) -> {Nat.is_le(a, c) == True{} : Bool}:
  match a b c:
    case 0n _ _:
      zero_le(c)
    case 1n+ap 0n _:
      empty_elim({Nat.is_le(a, c) == True{} : Bool}, false_true_empty(ab))
    case 1n+ap 1n+bp 0n:
      empty_elim({Nat.is_le(a, c) == True{} : Bool}, false_true_empty(bc))
    case 1n+ap 1n+bp 1n+cp:
      le_trans(ap, bp, cp, ab, bc)

def le_lt_trans(a: Nat, b: Nat, c: Nat, ab: {Nat.is_le(a, b) == True{} : Bool}, bc: {Nat.is_lt(b, c) == True{} : Bool}) -> {Nat.is_lt(a, c) == True{} : Bool}:
  match a b c:
    case 0n 0n 0n:
      empty_elim({Nat.is_lt(a, c) == True{} : Bool}, false_true_empty(bc))
    case 0n 1n+bp 0n:
      empty_elim({Nat.is_lt(a, c) == True{} : Bool}, false_true_empty(bc))
    case 0n _ 1n+cp:
      {==}
    case 1n+ap 0n _:
      empty_elim({Nat.is_lt(a, c) == True{} : Bool}, false_true_empty(ab))
    case 1n+ap 1n+bp 0n:
      empty_elim({Nat.is_lt(a, c) == True{} : Bool}, false_true_empty(bc))
    case 1n+ap 1n+bp 1n+cp:
      le_lt_trans(ap, bp, cp, ab, bc)

def add_le_left(a: Nat, b: Nat, +c: Nat, proof: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(Nat.add(a, c), Nat.add(b, c)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      le_refl(c)
    case 0n 1n++bp:
      le_succ(c, Nat.add(bp, c), add_le_left(0n, bp, c, zero_le(bp)))
    case 1n+ap 0n:
      empty_elim({Nat.is_le(Nat.add(a, c), Nat.add(b, c)) == True{} : Bool}, false_true_empty(proof))
    case 1n+ap 1n+bp:
      add_le_left(ap, bp, c, proof)

def reject_admitted_with(decision: Bool, +admitted: Nat, rejected: {decision == False{} : Bool}) -> {Policy.next_admitted_with(decision, admitted) == admitted : Nat}:
  match decision:
    case False{}:
      {==}
    case True{}:
      empty_elim({Policy.next_admitted_with(decision, admitted) == admitted : Nat}, true_false_empty(rejected))

def reject_tokens_with(decision: Bool, +reserved_tokens: Nat, +request_tokens: Nat, rejected: {decision == False{} : Bool}) -> {Policy.next_tokens_with(decision, reserved_tokens, request_tokens) == reserved_tokens : Nat}:
  match decision:
    case False{}:
      {==}
    case True{}:
      empty_elim({Policy.next_tokens_with(decision, reserved_tokens, request_tokens) == reserved_tokens : Nat}, true_false_empty(rejected))

def reject_cache_with(decision: Bool, +reserved_cache: Nat, +request_cache: Nat, rejected: {decision == False{} : Bool}) -> {Policy.next_cache_with(decision, reserved_cache, request_cache) == reserved_cache : Nat}:
  match decision:
    case False{}:
      {==}
    case True{}:
      empty_elim({Policy.next_cache_with(decision, reserved_cache, request_cache) == reserved_cache : Nat}, true_false_empty(rejected))

def accept_admitted_with(decision: Bool, +admitted: Nat, accepted: {decision == True{} : Bool}) -> {Policy.next_admitted_with(decision, admitted) == 1n+admitted : Nat}:
  match decision:
    case False{}:
      empty_elim({Policy.next_admitted_with(decision, admitted) == 1n+admitted : Nat}, false_true_empty(accepted))
    case True{}:
      {==}

def accept_tokens_with(decision: Bool, +reserved_tokens: Nat, +request_tokens: Nat, accepted: {decision == True{} : Bool}) -> {Policy.next_tokens_with(decision, reserved_tokens, request_tokens) == Nat.add(reserved_tokens, request_tokens) : Nat}:
  match decision:
    case False{}:
      empty_elim({Policy.next_tokens_with(decision, reserved_tokens, request_tokens) == Nat.add(reserved_tokens, request_tokens) : Nat}, false_true_empty(accepted))
    case True{}:
      {==}

def accept_cache_with(decision: Bool, +reserved_cache: Nat, +request_cache: Nat, accepted: {decision == True{} : Bool}) -> {Policy.next_cache_with(decision, reserved_cache, request_cache) == Nat.add(reserved_cache, request_cache) : Nat}:
  match decision:
    case False{}:
      empty_elim({Policy.next_cache_with(decision, reserved_cache, request_cache) == Nat.add(reserved_cache, request_cache) : Nat}, false_true_empty(accepted))
    case True{}:
      {==}

def Laws.reject_conserves_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, rejected):
  reject_admitted_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), admitted, rejected)

def Laws.reject_conserves_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, rejected):
  reject_tokens_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_tokens, request_tokens, rejected)

def Laws.reject_conserves_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, rejected):
  reject_cache_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_cache, request_cache, rejected)

def Laws.admit_conserves_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  accept_admitted_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), admitted, accepted)

def Laws.admit_conserves_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  accept_tokens_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_tokens, request_tokens, accepted)

def Laws.admit_conserves_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  accept_cache_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_cache, request_cache, accepted)

def Laws.accepted_respects_max_requests(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  +accepted = accepted
  %Equal.sym(Nat, Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), 1n+admitted, accept_admitted_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), admitted, accepted)) : {Nat.is_le(_, max_requests) == True{} : Bool}
  succ_le_of_lt(admitted, max_requests, and_left(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted))

def Laws.accepted_respects_token_budget(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  +accepted = accepted
  %Equal.sym(Nat, Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), Nat.add(reserved_tokens, request_tokens), accept_tokens_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_tokens, request_tokens, accepted)) : {Nat.is_le(_, token_budget) == True{} : Bool}
  and_left(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget), and_right(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted))

def Laws.accepted_respects_cache_budget(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, accepted):
  +accepted = accepted
  %Equal.sym(Nat, Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), Nat.add(reserved_cache, request_cache), accept_cache_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_cache, request_cache, accepted)) : {Nat.is_le(_, cache_budget) == True{} : Bool}
  and_right(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget), and_right(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted))

def Laws.rejected_respects_max_requests(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, valid, rejected):
  +valid = valid
  +rejected = rejected
  %Equal.sym(Nat, Policy.next_admitted(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), admitted, reject_admitted_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), admitted, rejected)) : {Nat.is_le(_, max_requests) == True{} : Bool}
  and_left(Nat.is_le(admitted, max_requests), Bool.and(Nat.is_le(reserved_tokens, token_budget), Nat.is_le(reserved_cache, cache_budget)), valid)

def Laws.rejected_respects_token_budget(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, valid, rejected):
  +valid = valid
  +rejected = rejected
  %Equal.sym(Nat, Policy.next_tokens(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_tokens, reject_tokens_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_tokens, request_tokens, rejected)) : {Nat.is_le(_, token_budget) == True{} : Bool}
  and_left(Nat.is_le(reserved_tokens, token_budget), Nat.is_le(reserved_cache, cache_budget), and_right(Nat.is_le(admitted, max_requests), Bool.and(Nat.is_le(reserved_tokens, token_budget), Nat.is_le(reserved_cache, cache_budget)), valid))

def Laws.rejected_respects_cache_budget(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache, valid, rejected):
  +valid = valid
  +rejected = rejected
  %Equal.sym(Nat, Policy.next_cache(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_cache, reject_cache_with(Policy.admit(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache), reserved_cache, request_cache, rejected)) : {Nat.is_le(_, cache_budget) == True{} : Bool}
  and_right(Nat.is_le(reserved_tokens, token_budget), Nat.is_le(reserved_cache, cache_budget), and_right(Nat.is_le(admitted, max_requests), Bool.and(Nat.is_le(reserved_tokens, token_budget), Nat.is_le(reserved_cache, cache_budget)), valid))

def Laws.admission_monotone(max_requests, token_budget, cache_budget, admitted, reserved_tokens, reserved_cache, smaller_admitted, smaller_tokens, smaller_cache, request_tokens, request_cache, smaller_count, smaller_token_usage, smaller_cache_usage, accepted):
  +accepted = accepted
  and_intro(
    Nat.is_lt(smaller_admitted, max_requests),
    Bool.and(Nat.is_le(Nat.add(smaller_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(smaller_cache, request_cache), cache_budget)),
    le_lt_trans(smaller_admitted, admitted, max_requests, smaller_count, and_left(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted)),
    and_intro(
      Nat.is_le(Nat.add(smaller_tokens, request_tokens), token_budget),
      Nat.is_le(Nat.add(smaller_cache, request_cache), cache_budget),
      le_trans(Nat.add(smaller_tokens, request_tokens), Nat.add(reserved_tokens, request_tokens), token_budget, add_le_left(smaller_tokens, reserved_tokens, request_tokens, smaller_token_usage), and_left(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget), and_right(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted))),
      le_trans(Nat.add(smaller_cache, request_cache), Nat.add(reserved_cache, request_cache), cache_budget, add_le_left(smaller_cache, reserved_cache, request_cache, smaller_cache_usage), and_right(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget), and_right(Nat.is_lt(admitted, max_requests), Bool.and(Nat.is_le(Nat.add(reserved_tokens, request_tokens), token_budget), Nat.is_le(Nat.add(reserved_cache, request_cache), cache_budget)), accepted)))
    )
  )
