//! Grouped dense Marlin, head isolation and batch-decode dispatch.

use super::*;

pub(super) fn marlin_dense_kernels_v4b() -> Directory {
    use marlin_dense::{DEQUANT_BF16, DEQUANT_U4, GATHER_U4, QUANTIZE_U4, REPACK_U4};
    use serde_json::json;

    let dir = marlin_dense_kernels_with_p1();
    let path = dir.0.join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let entries = manifest["kernels"].as_array_mut().unwrap();
    let template = |name: &str| entries.iter().find(|e| e["name"] == name).unwrap().clone();
    let dense = template("marlin_dense_u8_m8_k128_n64_t128_s3");
    let dequant = template(DEQUANT_BF16);
    let repack = template("marlin_dense_repack_u8");
    let mut append = |name: &str, mut entry: serde_json::Value| {
        let cubin = if name.starts_with("marlin_dense_u8_") {
            "marlin_dense_m64.cubin"
        } else if name.starts_with("marlin_dense_u4_") {
            "marlin_dense_w4.cubin"
        } else {
            "repack_w4.cubin"
        };
        let image = format!("mock {cubin}");
        std::fs::write(dir.0.join(cubin), image.as_bytes()).unwrap();
        entry["cubin"] = json!(cubin);
        entry["sha256"] = json!(digest_hex(sha256(image.as_bytes()).as_bytes()));
        entry["entry_symbol"] = json!(name);
        entry["name"] = json!(name);
        entries.push(entry);
    };
    for (name, m, k, n, threads, stages, shared, bits) in [
        (
            "marlin_dense_u8_m64_k64_n128_t128_s3",
            64,
            64,
            128,
            128,
            3,
            49_920,
            8,
        ),
        (
            "marlin_dense_u8_m64_k128_n64_t128_s3_sk4",
            64,
            128,
            64,
            128,
            3,
            74_112,
            8,
        ),
        (
            "marlin_dense_u4_g128_m8_k64_n128_t128_s3",
            8,
            64,
            128,
            128,
            3,
            19_200,
            4,
        ),
        (
            "marlin_dense_u4_g128_m8_k128_n64_t128_s3",
            8,
            128,
            64,
            128,
            3,
            24_960,
            4,
        ),
        (
            "marlin_dense_u4_g128_m8_k128_n128_t256",
            8,
            128,
            128,
            256,
            4,
            50_176,
            4,
        ),
        (
            "marlin_dense_u4_g128_m16_k64_n128_t128_s3",
            16,
            64,
            128,
            128,
            3,
            19_200,
            4,
        ),
        (
            "marlin_dense_u4_g128_m32_k64_n128_t128_s3",
            32,
            64,
            128,
            128,
            3,
            25_344,
            4,
        ),
        (
            "marlin_dense_u4_g128_m64_k64_n256_t256",
            64,
            64,
            256,
            256,
            4,
            68_608,
            4,
        ),
    ] {
        let mut spec = dense.clone();
        spec["constexprs"] = json!({"M_BLOCK_8": i32::from(m == 8), "M_BLOCKS": (m + 15) / 16,
            "THREAD_K": k, "THREAD_N": n, "THREADS": threads, "STAGES": stages,
            "PER_CHANNEL": i32::from(bits == 8)});
        if bits == 4 {
            spec["constexprs"]["GROUP_BLOCKS"] = json!(8);
        }
        spec["num_warps"] = json!(threads / 32);
        spec["num_stages"] = json!(stages);
        spec["shared_memory_bytes"] = json!(shared);
        append(name, spec);
    }
    for name in [QUANTIZE_U4, GATHER_U4] {
        let mut spec = dequant.clone();
        let mut args = vec![
            ("x", "*bf16"),
            ("q_packed", "*u32"),
            ("scales_bf16", "*bf16"),
        ];
        if name == GATHER_U4 {
            args.push(("ids", "*i32"));
        }
        args.extend([("rows", "i32"), ("cols", "i32")]);
        spec["arguments"] = json!(
            args.into_iter()
                .map(|(name, ty)| json!({"name": name, "type": ty}))
                .collect::<Vec<_>>()
        );
        append(name, spec);
    }
    let mut spec = repack;
    spec["shared_memory_bytes"] = json!(4096);
    append(REPACK_U4, spec);
    append(DEQUANT_U4, dequant);
    assert_eq!(entries.len(), 47);
    std::fs::write(path, manifest.to_string()).unwrap();
    dir
}

#[test]
fn v4b_m64_batch_dispatch_uses_existing_workspace_and_old_pack_falls_back() {
    let ctx = context();
    let stream = ctx.stream().unwrap();
    let current = marlin_dense_kernels_v4b();
    let legacy = marlin_dense_kernels_with_p1();
    let load = |dir: &Directory, enabled: bool| {
        marlin_dense::MarlinDenseBackend::load_with_p1_options(
            &ctx,
            &stream,
            &dir.0,
            MarlinDenseTiles::Wide,
            true,
            None,
            false,
            true,
            false,
            enabled,
            false,
            0,
            None,
            false,
        )
        .unwrap()
    };
    let old = load(&legacy, true);
    let off = load(&current, false);
    let on = load(&current, true);
    assert_eq!(off.c_tmp_buffer().len(), on.c_tmp_buffer().len());
    assert_eq!(on.c_tmp_buffer().len(), 1_212_416);
    for m in [49, 63, 64] {
        for (n, k, expected, shared, grid) in [
            (
                2_560,
                6_144,
                "marlin_dense_u8_m64_k128_n64_t128_s3_sk4",
                74_112,
                160,
            ),
            (
                16_384,
                2_560,
                "marlin_dense_u8_m64_k64_n128_t128_s3",
                49_920,
                128,
            ),
            (
                13_952,
                2_560,
                "marlin_dense_u8_m64_k64_n128_t128_s3",
                49_920,
                109,
            ),
        ] {
            let selected = on.select(m, n, k).unwrap();
            assert_eq!(
                (
                    selected.spec.name.as_str(),
                    selected.shared_memory,
                    selected.grid
                ),
                (expected, shared, grid)
            );
            assert_ne!(old.select(m, n, k).unwrap().spec.name, expected);
            assert_ne!(off.select(m, n, k).unwrap().spec.name, expected);
        }
    }
    // An OFF load must succeed without even opening the new CUDA images.
    for module in [
        "marlin_dense_m64.cubin",
        "marlin_dense_w4.cubin",
        "repack_w4.cubin",
    ] {
        std::fs::remove_file(current.0.join(module)).unwrap();
    }
    assert_eq!(
        load(&current, false).c_tmp_buffer().len(),
        off.c_tmp_buffer().len()
    );
}

#[test]
fn v4b_draft_gathers_on_gpu_maps_ids_and_leaves_target_head_alone() {
    let ctx = context();
    let (glue, records) = mtp_glue_directory();
    let package = mtp_package(&records);
    let (directory, qsa, dense) = (kernels(), qsa_kernels(), marlin_dense_kernels_v4b());
    let vocab = Arc::new(DraftVocab::new((0..65_545).rev().collect()).unwrap());
    let base = ExecutorOptions {
        mtp_head: true,
        external_lm_head: true,
        qsa_kernels: Some(qsa.0.clone()),
        marlin_dense_kernels: Some(dense.0.clone()),
        ..ple_options(&package, &glue)
    };
    let bf16 = load_range(&ctx, &package, &directory, &base).unwrap();
    let mut draft = load_range(
        &ctx,
        &package,
        &directory,
        &ExecutorOptions {
            draft_head: DraftHead::W4a16,
            draft_vocab: Some(Arc::clone(&vocab)),
            ..base
        },
    )
    .unwrap();
    let rows = 65_664;
    let resident = rows * (HIDDEN_SIZE / 2 + HIDDEN_SIZE / 128 * 2 + 4);
    assert_eq!(
        draft.footprint().weights,
        bf16.footprint().weights + resident
    );
    assert_eq!(DraftHead::W4a16.device_bytes(Some(&vocab)), resident);
    let donor = ctx.allocate::<u16>(VOCAB_SIZE * HIDDEN_SIZE).unwrap();
    mock::clear_launches();
    draft
        .install_w4_lm_head(SharedLmHead {
            buffer: donor.share(),
        })
        .unwrap();
    let launches = mock::launches();
    assert_eq!(
        launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        [marlin_dense::GATHER_U4, marlin_dense::REPACK_U4]
    );
    assert_eq!(
        launches[0].grid,
        [rows as u32 / 4, HIDDEN_SIZE as u32 / 128, 1]
    );
    assert_eq!(launches[0].arguments[0], donor.raw_address());
    assert!(
        draft
            .install_w4_lm_head(SharedLmHead { buffer: donor })
            .is_err()
    );
    mock::clear_launches();
    let req = draft.acquire().unwrap();
    draft.step(&[decode(req, 1)]).unwrap();
    let launches = mock::launches();
    let gemm = launches
        .iter()
        .find(|l| l.name.starts_with("marlin_dense_u4_"))
        .unwrap();
    assert_eq!(gemm.name, "marlin_dense_u4_g128_m8_k128_n128_t256");
    assert_eq!(
        &gemm.arguments[9..12],
        &[1, rows as u64, HIDDEN_SIZE as u64]
    );
    let argmax = launches
        .iter()
        .find(|l| l.name == "lm_argmax_kernel")
        .unwrap();
    assert_eq!(&argmax.arguments[3..5], &[rows as u64, 1]);
    assert_ne!(argmax.arguments[2], 0);

    // A target executor carrying this option keeps the original backend and footprint.
    let pkg = tiny_package();
    let target = load_with(&ctx, &pkg, &directory, &ExecutorOptions::default()).unwrap();
    let draft_flag = load_with(
        &ctx,
        &pkg,
        &directory,
        &ExecutorOptions {
            draft_head: DraftHead::W4a16,
            ..ExecutorOptions::default()
        },
    )
    .unwrap();
    assert!(draft_flag.marlin_dense.is_none() && draft_flag.projections.is_empty());
    assert_eq!(
        target.footprint().allocated(),
        draft_flag.footprint().allocated()
    );
}

#[test]
fn v4b_int4_replacement_accounts_load_scratch_and_dispatches_by_m() {
    let ctx = context();
    let (directory, dense) = (kernels(), marlin_dense_kernels_v4b());
    let package = package_with_gemm_weights();
    let base = ExecutorOptions {
        gemm: GemmBackend::MockCublas,
        w8a16_backend: W8a16Backend::Marlin,
        marlin_dense_tiles: MarlinDenseTiles::Wide,
        marlin_dense_kernels: Some(dense.0.clone()),
        max_step_tokens: Some(512),
        marlin_dense_dequant_cublas: true,
        ..ExecutorOptions::default()
    };
    let off = load_with(&ctx, &package, &directory, &base).unwrap();
    let name = "layers.0.linear_attn.out_proj.weight";
    let (n, k) = (2560, 6144);
    let packed = n * (k / 2);
    let resident = packed + n * (k / 128) * 2;
    for replace in [false, true] {
        mock::clear_launches();
        let mut exec = load_with(
            &ctx,
            &package,
            &directory,
            &ExecutorOptions {
                int4_projections: vec![Int8ProjectionFamily::GdnOut],
                int4_projections_replace: replace,
                ..base.clone()
            },
        )
        .unwrap();
        assert!(
            mock::launches()
                .iter()
                .any(|l| l.name == marlin_dense::QUANTIZE_U4)
        );
        assert_eq!(exec.tensors.contains_key(name), !replace);
        assert_eq!(
            exec.footprint().weights,
            off.footprint().weights + resident - if replace { n * k * 2 } else { 0 }
        );
        let p = &exec.projections[name];
        assert_eq!(
            projection_memory(std::slice::from_ref(p), false),
            (
                resident + packed,
                resident,
                if replace { n * k * 2 } else { 0 }
            )
        );
        for m in [5, 512] {
            let req = exec.acquire().unwrap();
            exec.initialize_fresh(req).unwrap();
            mock::clear_launches();
            if m == 5 {
                exec.step(&[decode(req, m)]).unwrap();
            } else {
                exec.bench_step_prefill(&[decode(req, m)]).unwrap();
            }
            let launches = mock::launches();
            assert_eq!(
                launches
                    .iter()
                    .any(|l| l.name.starts_with("marlin_dense_u4_g128_")),
                m == 5
            );
            assert_eq!(
                launches.iter().any(|l| l.name == marlin_dense::DEQUANT_U4),
                m == 512 && replace
            );
        }
    }
}
