use super::*;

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
    ops.iter()
        .filter_map(|op| match op {
            Op::Launch { kernel, n, .. } => Some((*kernel, *n)),
            Op::Copy { .. } => None,
        })
        .collect()
}

const MIX: [(&str, u32); 5] = [
    ("hc_gemma_rms_norm", 1),
    ("bf16_gemm", 336),
    ("hc_lowrank_silu", 1),
    ("bf16_gemm", 10240),
    ("hc_gated_mix", 1),
];
const MOE: [(&str, u32); 9] = [
    ("bf16_gemm", 512),
    ("router_top10", 1),
    ("nvfp4_gate_up", 1),
    ("nvfp4_down", 1),
    ("bf16_gemm", 1280),
    ("silu_and_mul", 1),
    ("bf16_gemm", 2560),
    ("bf16_gemm", 1),
    ("moe_reduce_shared_gate", 1),
];

fn golden(attention: &[(&'static str, u32)]) -> Vec<(&'static str, u32)> {
    let mut expected = vec![("hc_combine", 1)];
    expected.extend(MIX);
    expected.push(("bf16_gemm", QKV_INDEX_ROWS as u32));
    expected.extend(attention);
    expected.extend([("bf16_gemm", 2560), ("hc_combine", 1)]);
    expected.extend(MIX);
    expected.extend(MOE);
    expected
}

#[test]
fn short_context_skips_scoring_and_splits_attention() {
    let ops = plan(&step(5, 1, 46, default_splits(5, 46))).unwrap();
    assert_eq!(
        launches(&ops),
        golden(&[
            ("qsa_qk_norm_rope_cache", 1),
            ("qsa_index_prep", 1),
            ("qsa_select", 1),
            ("qsa_attention_split", 2),
            ("qsa_attention_merge", 1),
        ])
    );
    let copies = ops
        .iter()
        .filter(|op| matches!(op, Op::Copy { .. }))
        .count();
    assert_eq!(copies, 2 * 2 * 5);
}

#[test]
fn stable_splits_plan_empty_splits_and_single_launch_attention() {
    for (tokens, expected) in [(1, 8), (8, 8), (9, 8), (10, 7), (15, 5), (16, 1), (64, 1)] {
        assert_eq!(stable_splits(tokens), expected, "tokens={tokens}");
    }

    for (tokens, expected) in [
        (
            1,
            vec![("qsa_attention_split", 8), ("qsa_attention_merge", 1)],
        ),
        (16, vec![("qsa_attention", 1)]),
    ] {
        let ops = attention_ops(&step(tokens, 1, 0, stable_splits(tokens))).unwrap();
        let attention: Vec<_> = launches(&ops)
            .into_iter()
            .filter(|(kernel, _)| kernel.starts_with("qsa_attention"))
            .collect();
        assert_eq!(attention, expected);
    }
}

#[test]
fn over_budget_context_scores_every_visible_block() {
    let ops = plan(&step(80, 16, 3000, 1)).unwrap();
    assert_eq!(
        launches(&ops),
        golden(&[
            ("qsa_qk_norm_rope_cache", 1),
            ("qsa_index_prep", 1),
            ("qsa_index_scores", 3001 / COMPRESS_RATIO as u32),
            ("qsa_select", 1),
            ("qsa_attention", 1),
        ])
    );
    assert_eq!(default_splits(80, 3000), 1);
    assert_eq!(default_splits(1, 0), 1);
    assert_eq!(default_splits(1, 4000), 16);
}

#[test]
fn graphed_decode_scores_the_full_context_but_graphed_prefill_does_not() {
    let score_grid = |step: QsaStep| {
        attention_ops(&step)
            .unwrap()
            .iter()
            .find_map(|op| match op {
                Op::Launch {
                    kernel: "qsa_index_scores",
                    n,
                    ..
                } => Some(*n),
                _ => None,
            })
            .unwrap()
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
    let ops = attention_ops(&QsaStep {
        max_context: 262_144,
        ..step(5, 1, 185_000, 1)
    })
    .unwrap();
    let select = ops
        .iter()
        .find_map(|op| match op {
            Op::Launch {
                kernel: "qsa_select",
                args,
                ..
            } => Some(args),
            _ => None,
        })
        .unwrap();
    // 4,096 candidates and one maximum for each 8 of the 65,536 blocks.
    assert_eq!(
        select[4..],
        [
            Operand::Buffer(Buffer::SelectScratch),
            Operand::I32(4096 + 8192)
        ]
    );
}

#[test]
fn plan_rejects_shapes_outside_the_package_bounds() {
    assert!(plan(&step(80, 1, 79, 1)).is_ok());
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
            matches!(plan(&bad), Err(ExecutorError::InvalidBatch(_))),
            "{bad:?}"
        );
    }
}

#[test]
fn long_prefill_defers_ring_writes_until_after_index_preparation() {
    let ops = attention_ops(&QsaStep {
        prefill: true,
        ..step(80, 1, 79, 1)
    })
    .unwrap();
    let names: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            Op::Launch { kernel, .. } => Some(*kernel),
            Op::Copy { .. } => None,
        })
        .collect();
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
fn attention_ops_are_the_plan_between_the_attention_mix_and_o_proj() {
    let case = step(5, 1, 46, 2);
    let whole = plan(&case).unwrap();
    let attention = attention_ops(&case).unwrap();
    let start = whole.iter().position(|op| *op == attention[0]).unwrap();
    assert_eq!(&whole[start..start + attention.len()], attention.as_slice());
    assert!(matches!(
        attention.last(),
        Some(Op::Launch {
            kernel: "bf16_gemm",
            n: 2560,
            ..
        })
    ));
}

#[test]
fn attention_ops_with_fast_supports_dynamic_large_prefill_up_to_256() {
    let chunk256 = QsaStep {
        prefill: true,
        max_context: 16_384,
        ..step(256, 1, 10_000, 1)
    };
    assert!(matches!(
        attention_ops(&chunk256),
        Err(ExecutorError::InvalidBatch(_))
    ));
    let ops = attention_ops_with_fast(&chunk256, false, 256).unwrap();
    assert!(ops.iter().any(|op| matches!(
        op,
        Op::Launch {
            kernel: "qsa_index_scores",
            m: 256,
            b: 1,
            ..
        }
    )));
    assert!(ops.iter().any(|op| matches!(
        op,
        Op::Launch {
            kernel: "qsa_attention",
            m: 256,
            b: 1,
            ..
        }
    )));
    let over = QsaStep {
        prefill: true,
        ..step(257, 1, 256, 1)
    };
    assert!(matches!(
        attention_ops_with_fast(&over, false, 256),
        Err(ExecutorError::InvalidBatch(_))
    ));
}
