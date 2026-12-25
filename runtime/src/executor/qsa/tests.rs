use super::*;
use crate::executor::MAX_FLAT_ROWS;

/// Any count up to 80 keeps the 128-CTA split target.
const SMS: u32 = 74;

fn ops_within(step: &QsaStep, max_flat_rows: usize) -> Result<Vec<Op>, ExecutorError> {
    let model = QwenModelSpec::QWEN38_FLASH_NEXT;
    attention_ops(step, false, false, max_flat_rows, model)
}

fn ops(step: &QsaStep) -> Result<Vec<Op>, ExecutorError> {
    ops_within(step, MAX_FLAT_ROWS)
}

fn step(tokens: u32, requests: u32, max_position: u32, splits: u32) -> QsaStep {
    QsaStep {
        tokens,
        requests,
        max_position,
        max_context: 4096,
        splits,
        prefill: false,
        cuda_graph: false,
    }
}

fn launches(ops: &[Op]) -> Vec<(&'static str, u32)> {
    ops.iter().map(|op| (op.kernel, op.n)).collect()
}

#[test]
fn short_context_skips_scoring_and_splits_attention() {
    let ops = ops(&step(5, 1, 46, default_splits_for_sms(5, 46, SMS))).unwrap();
    assert_eq!(
        launches(&ops),
        [
            ("bf16_gemm", QKV_INDEX_ROWS as u32),
            ("qsa_qk_norm_rope_cache", 1),
            ("qsa_index_prep", 1),
            ("qsa_select", 1),
            ("qsa_attention_split", 2),
            ("qsa_attention_merge", 1),
            ("bf16_gemm", 2560),
        ]
    );
}

#[test]
fn stable_splits_plan_empty_splits_and_single_launch_attention() {
    for (tokens, expected) in [(1, 8), (8, 8), (9, 8), (10, 7), (15, 5), (16, 1), (64, 1)] {
        assert_eq!(
            stable_splits_for_sms(tokens, SMS),
            expected,
            "tokens={tokens}"
        );
    }

    for (tokens, expected) in [
        (
            1,
            vec![("qsa_attention_split", 8), ("qsa_attention_merge", 1)],
        ),
        (16, vec![("qsa_attention", 1)]),
    ] {
        let ops = ops(&step(tokens, 1, 0, stable_splits_for_sms(tokens, SMS))).unwrap();
        let attention: Vec<_> = launches(&ops)
            .into_iter()
            .filter(|(kernel, _)| kernel.starts_with("qsa_attention"))
            .collect();
        assert_eq!(attention, expected);
    }
}

#[test]
fn over_budget_context_scores_every_visible_block() {
    let ops = ops(&step(80, 16, 3000, 1)).unwrap();
    assert_eq!(
        launches(&ops),
        [
            ("bf16_gemm", QKV_INDEX_ROWS as u32),
            ("qsa_qk_norm_rope_cache", 1),
            ("qsa_index_prep", 1),
            ("qsa_index_scores", 3001 / COMPRESS_RATIO as u32),
            ("qsa_select", 1),
            ("qsa_attention", 1),
            ("bf16_gemm", 2560),
        ]
    );
    assert_eq!(default_splits_for_sms(80, 3000, SMS), 1);
    assert_eq!(default_splits_for_sms(1, 0, SMS), 1);
    assert_eq!(default_splits_for_sms(1, 4000, SMS), 16);
}

#[test]
fn graphed_decode_scores_the_full_context_but_graphed_prefill_does_not() {
    let score_grid = |step: QsaStep| {
        let ops = ops(&step).unwrap();
        ops.iter()
            .find(|op| op.kernel == "qsa_index_scores")
            .unwrap()
            .n
    };
    assert_eq!(
        score_grid(QsaStep {
            cuda_graph: true,
            ..step(1, 1, 3000, 1)
        }),
        4096 / COMPRESS_RATIO as u32
    );
    assert_eq!(
        score_grid(QsaStep {
            cuda_graph: true,
            prefill: true,
            ..step(1, 1, 3000, 1)
        }),
        3001 / COMPRESS_RATIO as u32
    );
}

#[test]
fn select_is_passed_the_scratch_with_a_row_for_candidates_and_group_maxima() {
    let ops = ops(&QsaStep {
        max_context: 262_144,
        ..step(5, 1, 185_000, 1)
    })
    .unwrap();
    let select = ops.iter().find(|op| op.kernel == "qsa_select").unwrap();
    // 4,096 candidates and one maximum for each 8 of the 65,536 blocks.
    assert_eq!(
        select.args[4..],
        [
            Operand::Buffer(Buffer::SelectScratch),
            Operand::I32(4096 + 8192)
        ]
    );
}

#[test]
fn plan_rejects_shapes_outside_the_package_bounds() {
    assert!(ops(&step(80, 1, 79, 1)).is_ok());
    for bad in [
        step(81, 1, 10, 1),
        step(0, 1, 10, 1),
        step(81, 17, 10, 1),
        step(5, 1, 4096, 1),
        step(5, 1, 10, 0),
        step(5, 1, 10, 17),
        QsaStep {
            max_context: 100,
            ..step(5, 1, 10, 1)
        },
    ] {
        assert!(
            matches!(ops(&bad), Err(ExecutorError::InvalidBatch(_))),
            "{bad:?}"
        );
    }
}

#[test]
fn long_prefill_defers_ring_writes_until_after_index_preparation() {
    let ops = ops(&QsaStep {
        prefill: true,
        ..step(80, 1, 79, 1)
    })
    .unwrap();
    let names: Vec<_> = ops.iter().map(|op| op.kernel).collect();
    let prep = names
        .iter()
        .position(|name| *name == "qsa_index_prep")
        .unwrap();
    let write = names
        .iter()
        .position(|name| *name == "qsa_index_ring_write")
        .unwrap();
    let select = names.iter().position(|name| *name == "qsa_select").unwrap();
    assert!(prep < write && write < select, "{names:?}");
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "qsa_index_ring_write")
            .count(),
        1
    );
}

#[test]
fn attention_ops_support_dynamic_large_prefill_up_to_256() {
    let chunk256 = QsaStep {
        prefill: true,
        max_context: 16_384,
        ..step(256, 1, 10_000, 1)
    };
    assert!(matches!(
        ops(&chunk256),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let ops = ops_within(&chunk256, 256).unwrap();
    for kernel in ["qsa_index_scores", "qsa_attention"] {
        assert!(
            ops.iter()
                .any(|op| (op.kernel, op.m, op.b) == (kernel, 256, 1))
        );
    }
    let over = QsaStep {
        prefill: true,
        ..step(257, 1, 256, 1)
    };
    assert!(matches!(
        ops_within(&over, 256),
        Err(ExecutorError::InvalidBatch(_))
    ));
}
