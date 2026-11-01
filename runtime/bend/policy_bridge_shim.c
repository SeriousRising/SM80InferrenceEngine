#ifdef __clang__
#define BEND_MUSTTAIL __attribute__((musttail))
#else
#define BEND_MUSTTAIL
#endif
#define main bend_policy_unused_main
#include "policy_bridge.c"
#undef main

int sm80_admit(
  uint64_t max_requests,
  uint64_t token_budget,
  uint64_t cache_budget,
  uint64_t admitted,
  uint64_t reserved_tokens,
  uint64_t reserved_cache,
  uint64_t request_tokens,
  uint64_t request_cache
) {
  const uint64_t inputs[] = {
    max_requests, token_budget, cache_budget, admitted,
    reserved_tokens, reserved_cache, request_tokens, request_cache
  };
  for (unsigned i = 0; i < 8; i++) {
    if (inputs[i] > NAT_IMM) return -1;
  }
  if (reserved_tokens > NAT_IMM - request_tokens
      || reserved_cache > NAT_IMM - request_cache) return -1;
  Env env = { NULL, NULL };
  Term decision = 0;
  if (spin_3(env, &decision, max_requests, token_budget, cache_budget,
      admitted, reserved_tokens, reserved_cache, request_tokens,
      request_cache) == 0 || decision > 1) return -1;
  return (int)decision;
}
