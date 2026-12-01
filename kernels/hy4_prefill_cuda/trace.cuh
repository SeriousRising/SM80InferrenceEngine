#pragma once

// Only the standalone diagnostic cubins have these extra arguments. Expanded
// operands have a separate plane per query CTA, since selected unions overlap.
#ifdef HY4_PREFILL_TRACE
#define ATT_TRACE_ARGS , bf16* expansion, bf16* scaled, bf16* probability, bf16* ungated, bf16* sigmoid_out
#define ATT_TRACE_INPUT , expansion, scaled, probability, ungated, sigmoid_out
#define IDX_TRACE_ARGS , float* raw_dots
#else
#define ATT_TRACE_ARGS
#define ATT_TRACE_INPUT
#define IDX_TRACE_ARGS
#endif
