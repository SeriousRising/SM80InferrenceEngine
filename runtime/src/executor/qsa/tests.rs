use super::*;
use crate::cuda::ffi::mock;
use crate::execution_package::sha256;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const LAYER0_MANIFEST: &str = include_str!("../../../../docs/kernels-layer0.manifest.json");
const QSA_MANIFEST: &str = include_str!("../../../../docs/kernels-qsa.manifest.json");
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Directory(PathBuf);

impl Directory {
    /// The manifest with every cubin replaced by a mock image and its hash.
    fn with_mock_cubins(manifest: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "sm80-qsa-plan-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        let mut text = manifest.to_owned();
        for spec in KernelManifest::parse_any(manifest).unwrap().kernels {
            for build in std::iter::once(&spec).chain(&spec.variants) {
                let image = format!("mock cubin for {}", build.cubin);
                let hex =
                    |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
                text = text.replace(
                    &hex(&build.sha256),
                    &hex(sha256(image.as_bytes()).as_bytes()),
                );
                std::fs::write(path.join(&build.cubin), image).unwrap();
            }
        }
        std::fs::write(path.join("manifest.json"), text).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn step(tokens: u32, requests: u32, max_position: u32, splits: u32) -> QsaStep {
    QsaStep {
        tokens,
        requests,
        max_position,
        max_context: 4096,
        splits,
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
fn over_budget_context_scores_every_visible_block() {
    let ops = plan(&step(80, 16, 3000, 1)).unwrap();
    assert_eq!(
        launches(&ops),
        golden(&[
            ("qsa_qk_norm_rope_cache", 1),
            ("qsa_index_prep", 1),
            ("qsa_index_scores", 750),
            ("qsa_select", 1),
            ("qsa_attention", 1),
        ])
    );
    assert_eq!(default_splits(80, 3000), 1);
    assert_eq!(default_splits(1, 0), 1);
    assert_eq!(default_splits(1, 4000), 16);
}

#[test]
fn plan_rejects_shapes_outside_the_package_bounds() {
    for bad in [
        step(6, 1, 10, 1),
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
fn every_operand_matches_its_kernel_signature_and_buffer_dtype() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let scratch = QsaScratch::new(&ctx, 4096, 4).unwrap();
    for case in [step(5, 1, 46, 2), step(80, 16, 3000, 1)] {
        for op in plan(&case).unwrap() {
            let Op::Launch { kernel, args, .. } = op else {
                continue;
            };
            let expected = expected_arguments(kernel)
                .or_else(|| qsa_expected_arguments(kernel))
                .unwrap();
            assert_eq!(args.len(), expected.len(), "{kernel}");
            for (operand, (name, kind)) in args.iter().zip(expected) {
                let ok = match operand {
                    Operand::Buffer(buffer) => match *kind {
                        "*bf16" => scratch.bf16(*buffer).is_some(),
                        "*i32" => scratch.i32(*buffer).is_some(),
                        "*fp32" => scratch.f32.contains_key(buffer),
                        _ => false,
                    },
                    Operand::Weight(_) => kind.starts_with('*'),
                    Operand::I32(_) => *kind == "i32",
                    Operand::F32(_) => *kind == "fp32",
                };
                assert!(ok, "{kernel}.{name}: {operand:?} for {kind}");
            }
        }
    }
}

fn tiny_package() -> Vec<u8> {
    let weights = [
        ("attn_hyper_connection.hc_norm.weight", "bf16", "row-major"),
        (
            "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
            "bf16",
            "hc-down-inject-v1",
        ),
        (
            "attn_hyper_connection.input_mix_weight_up.weight",
            "bf16",
            "row-major",
        ),
        ("mlp_hyper_connection.hc_norm.weight", "bf16", "row-major"),
        (
            "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
            "bf16",
            "hc-down-inject-v1",
        ),
        (
            "mlp_hyper_connection.input_mix_weight_up.weight",
            "bf16",
            "row-major",
        ),
        ("self_attn.qkv_index_proj.weight", "bf16", "row-major"),
        ("self_attn.q_norm.weight", "bf16", "row-major"),
        ("self_attn.k_norm.weight", "bf16", "row-major"),
        ("self_attn.indexer.q_layernorm.weight", "bf16", "row-major"),
        ("self_attn.indexer.k_layernorm.weight", "bf16", "row-major"),
        ("self_attn.o_proj.weight", "bf16", "row-major"),
        ("mlp.gate.weight", "bf16", "row-major"),
        ("mlp.shared_expert_gate.weight", "bf16", "row-major"),
        ("mlp.shared_expert.gate_up_proj.weight", "bf16", "row-major"),
        ("mlp.shared_expert.down_proj.weight", "bf16", "row-major"),
        ("mlp.experts.w13_weight", "u8", "modelopt-nvfp4-weight-v1"),
        (
            "mlp.experts.w13_weight_scale",
            "fp8e4m3",
            "modelopt-nvfp4-block-scale-v1",
        ),
        (
            "mlp.experts.w13_weight_scale_2",
            "f32",
            "modelopt-nvfp4-global-scale-v1",
        ),
        ("mlp.experts.w2_weight", "u8", "modelopt-nvfp4-weight-v1"),
        (
            "mlp.experts.w2_weight_scale",
            "fp8e4m3",
            "modelopt-nvfp4-block-scale-v1",
        ),
        (
            "mlp.experts.w2_weight_scale_2",
            "f32",
            "modelopt-nvfp4-global-scale-v1",
        ),
    ];
    let data = [0_u8; 4];
    let header = |file_bytes: usize, first: usize| {
        let mut lines = vec![
            "sm80-exec/v2".to_owned(),
            "model synthetic".to_owned(),
            format!("config_sha256 {}", "00".repeat(32)),
            format!("checkpoint synthetic {}", "00".repeat(32)),
            format!("kernel synthetic v1 {}", "00".repeat(32)),
            "exporter synthetic v2".to_owned(),
            "shape qsa_decode 3 1 16 4".to_owned(),
            "alignment 256".to_owned(),
            format!("file_bytes {file_bytes}"),
            "state qsa_key bf16 4096,2,256 qsa-paged-v1".to_owned(),
            "state qsa_value bf16 4096,2,256 qsa-paged-v1".to_owned(),
            "state qsa_index_ring bf16 8,128 row-major".to_owned(),
            "state qsa_index_compressed bf16 1024,128 qsa-paged-v1".to_owned(),
            "state hc_streams bf16 5,4,2560 row-major".to_owned(),
            "state position i64 1 row-major".to_owned(),
        ];
        for (name, tolerance) in [
            ("layer_output", "0.02"),
            ("qsa_attention", "0.02"),
            ("hc_pending", "0.02"),
            ("logits", "0.05"),
        ] {
            lines.push(format!("tolerance {name} {tolerance} {tolerance}"));
        }
        lines.push(format!("tensor_count {}", weights.len()));
        let hash = sha256(&data)
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        for (index, (name, dtype, layout)) in weights.iter().enumerate() {
            let shape = match *dtype {
                "bf16" => "2",
                "f32" => "1",
                _ => "4",
            };
            lines.push(format!(
                "tensor layers.3.{name} {dtype} {shape} {layout} {} 4 {hash}",
                first + index * 256
            ));
        }
        for (name, _, _) in weights {
            lines.push(format!("provenance layers.3.{name} copy synthetic"));
        }
        lines.push("end".to_owned());
        lines.join("\n") + "\n"
    };
    let first = header(0, 0).len().div_ceil(256) * 256 + 256;
    let file_bytes = first + (weights.len() - 1) * 256 + 4;
    let mut bytes = header(file_bytes, first).into_bytes();
    assert!(bytes.len() <= first);
    for index in 0..weights.len() {
        bytes.resize(first + index * 256, 0);
        bytes.extend_from_slice(&data);
    }
    bytes
}

#[test]
fn enqueue_issues_the_plan_through_verified_kernels() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = ctx.stream().unwrap();
    let layer0 = Directory::with_mock_cubins(LAYER0_MANIFEST);
    let qsa = Directory::with_mock_cubins(QSA_MANIFEST);
    let package = tiny_package();
    let layer = QsaLayer::load(
        &ctx,
        &stream,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0.0,
        &qsa.0,
        4096,
        4,
    )
    .unwrap();
    mock::clear_launches();
    mock::clear_device_copies();
    layer.enqueue(&stream, &step(5, 1, 46, 2)).unwrap();
    let actual: Vec<_> = mock::launches()
        .into_iter()
        .map(|launch| (launch.name, launch.grid, launch.block[0]))
        .collect();
    let expected: Vec<_> = [
        ("hc_combine_kernel", [5, 4, 1], 128),
        ("hc_gemma_rms_norm_kernel", [5, 4, 1], 128),
        ("bf16_gemm_kernel", [1, 11, 1], 128),
        ("hc_lowrank_silu_kernel", [5, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 320, 1], 128),
        ("hc_gated_mix_kernel", [5, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 436, 1], 128),
        ("qsa_qk_norm_rope_cache_kernel", [5, 28, 1], 128),
        ("qsa_index_prep_kernel", [5, 5, 1], 64),
        ("qsa_select_kernel", [5, 1, 1], 128),
        ("qsa_attention_kernel", [5, 2, 2], 128),
        ("qsa_attention_merge_kernel", [5, 24, 1], 128),
        ("bf16_gemm_kernel", [1, 80, 1], 128),
        ("hc_combine_kernel", [5, 4, 1], 128),
        ("hc_gemma_rms_norm_kernel", [5, 4, 1], 128),
        ("bf16_gemm_kernel", [1, 11, 1], 128),
        ("hc_lowrank_silu_kernel", [5, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 320, 1], 128),
        ("hc_gated_mix_kernel", [5, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 16, 1], 128),
        ("router_top10_kernel", [5, 1, 1], 128),
        ("nvfp4_gate_up_kernel", [1000, 1, 1], 128),
        ("nvfp4_down_kernel", [4000, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 40, 1], 128),
        ("silu_and_mul_kernel", [5, 1, 1], 128),
        ("bf16_gemm_kernel", [1, 80, 1], 128),
        ("bf16_gemm_kernel", [1, 1, 1], 128),
        ("moe_reduce_shared_gate_kernel", [5, 1, 1], 128),
    ]
    .into_iter()
    .map(|(name, grid, block)| (name.to_owned(), grid, block))
    .collect();
    assert_eq!(actual, expected);
    assert_eq!(mock::device_copies().len(), 20);
}

#[test]
fn load_rejects_a_tampered_qsa_cubin() {
    mock::reset();
    let ctx = Context::with_driver(mock::driver(), 0).unwrap();
    let stream = ctx.stream().unwrap();
    let layer0 = Directory::with_mock_cubins(LAYER0_MANIFEST);
    let qsa = Directory::with_mock_cubins(QSA_MANIFEST);
    std::fs::write(qsa.0.join("qsa_select.cubin"), "tampered").unwrap();
    let package = tiny_package();
    let error = QsaLayer::load(
        &ctx,
        &stream,
        ExecutionPackage::parse(&package).unwrap(),
        &layer0.0,
        &qsa.0,
        4096,
        4,
    )
    .err()
    .unwrap();
    assert!(matches!(error, ExecutorError::KernelHashMismatch(name) if name == "qsa_select"));
}
