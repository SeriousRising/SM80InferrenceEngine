//! Strict direct-Q1 launches on the same chronological compact gather as ordered decode.
use super::RankDevice;
use crate::cuda::KernelArg;

pub(super) const PACK: &str = "direct_q1";
pub const DIRECT_Q1_MANIFEST_SHA256: &str =
    "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3";
pub const DIRECT_Q1_CUBIN_SHA256: &str =
    "11fe50d2e78b7f6762870d4d35c6319cd473141010eea92c57b668d04e6e6301";
const SCORES: &str = "hy4_direct_q1_scores";
const ATTENTION: &str = "hy4_direct_q1_attention";
pub(super) const ABI: &[(&str, &str)] = &[
    (
        SCORES,
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 past:i32 absolute_query:i32 output_groups:i32 page_stride_groups:i32",
    ),
    (
        ATTENTION,
        "query:*bf16 gathered:*bf16 expanded_kv:*bf16 groups:*i32 sinks:*fp32 gate:*bf16 output:*bf16 visible:i32 context_rows:i32",
    ),
];

pub(super) fn scores<'c>(
    dev: &RankDevice<'c>,
    pointers: [KernelArg<'c, '_>; 6],
    past: usize,
    absolute_query: usize,
    output_groups: usize,
    page_stride_groups: i32,
) -> Result<(), String> {
    if past > absolute_query
        || absolute_query >= 1_048_576
        || output_groups == 0
        || output_groups < (absolute_query + 1) / 4
        || output_groups > 262_144
        || page_stride_groups < 16
    {
        return Err("invalid Hy4 direct-Q1 index span or physical group stride".into());
    }
    let [q, h, old, pages, fresh, out] = pointers;
    dev.launch(
        SCORES,
        [output_groups.div_ceil(4) as u32, 1, 1],
        &[
            q,
            h,
            old,
            pages,
            fresh,
            out,
            (past as i32).into(),
            (absolute_query as i32).into(),
            (output_groups as i32).into(),
            page_stride_groups.into(),
        ],
    )
}

pub(super) fn attention<'c>(
    dev: &RankDevice<'c>,
    pointers: [KernelArg<'c, '_>; 7],
    heads: usize,
    visible: usize,
    context_rows: usize,
) -> Result<(), String> {
    if !(1..=1_048_576).contains(&context_rows)
        || !matches!(heads, 32 | 64)
        || visible != super::attention::visible_tokens(heads == 32, context_rows - 1)
    {
        return Err("invalid Hy4 direct-Q1 compact causal extent".into());
    }
    let [q, kv, expanded, groups, sinks, gate, out] = pointers;
    dev.launch(
        ATTENTION,
        [heads as u32, 1, 1],
        &[
            q,
            kv,
            expanded,
            groups,
            sinks,
            gate,
            out,
            (visible as i32).into(),
            (context_rows as i32).into(),
        ],
    )
}
