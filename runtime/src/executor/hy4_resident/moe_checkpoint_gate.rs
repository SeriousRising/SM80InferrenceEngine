//! Opt-in device test of authenticated prepacking and both resident MoE arithmetic modes.
use super::*;
use crate::{
    executor::e1::{bf16_to_f32, f32_to_bf16},
    host_tensors::MappedFile,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
};

fn readback<'c, T: Element>(
    stream: &Stream<'c>,
    src: &DeviceBuffer<'c, T>,
    first: usize,
    n: usize,
) -> Checked<Vec<T>> {
    let host = stream.allocate_pinned(n)?;
    stream.copy_to_host_range_len(src, first, &host, n)?;
    Ok(host.as_slice()?.to_vec())
}

fn upload<'c, T: Element>(
    stream: &Stream<'c>,
    dst: &DeviceBuffer<'c, T>,
    values: &[T],
) -> Checked<()> {
    let mut host = stream.allocate_pinned(values.len())?;
    host.as_mut_slice()?.copy_from_slice(values);
    stream.copy_from_host(&host, dst)?;
    Ok(())
}

fn ordered(value: f32) -> i32 {
    let bits = f32_to_bf16(value);
    let mag = i32::from(bits & 0x7fff);
    if bits & 0x8000 == 0 {
        0x8000 + mag
    } else {
        0x8000 - mag
    }
}

struct Case<'a> {
    data: &'a Value,
    rows: usize,
    mode: &'static str,
    passed: bool,
}

impl Case<'_> {
    fn bf(&self, key: &str) -> Checked<Vec<u16>> {
        Ok(serde_json::from_value(self.data[key].clone())?)
    }

    fn compare(
        &mut self,
        scope: &str,
        stage: &str,
        actual: &[f32],
        expected: &[f32],
        abs_limit: f32,
    ) {
        assert_eq!(actual.len(), expected.len(), "{stage}");
        let mut max_ulp = 0;
        let mut max_abs = 0f32;
        let mut different = 0usize;
        let mut bit_differences = 0usize;
        let mut signed_zero_differences = 0usize;
        let mut over_one = 0usize;
        let mut outside = 0usize;
        let mut first_bad = None;
        let mut worst = None;
        for (index, (&x, &y)) in actual.iter().zip(expected).enumerate() {
            let ulp = ordered(x).abs_diff(ordered(y));
            let error = (x - y).abs();
            different += usize::from(x != y);
            let bits_differ = x.to_bits() != y.to_bits();
            bit_differences += usize::from(bits_differ);
            signed_zero_differences += usize::from(bits_differ && x == 0.0 && y == 0.0);
            if ulp > max_ulp {
                max_ulp = ulp;
                worst = Some(json!({"index":index, "actual":x, "expected":y}));
            }
            max_abs = max_abs.max(error);
            over_one += usize::from(ulp > 1);
            if !x.is_finite() || !y.is_finite() || ulp > 1 || error > abs_limit {
                outside += 1;
                first_bad.get_or_insert_with(
                    || json!({"index": index, "actual": x, "expected": y, "ulp": ulp}),
                );
            }
        }
        println!(
            "{}",
            json!({"layer":self.data["layer"],"tokens":self.data["tokens"],"math":self.mode,"M":self.rows,"scope":scope,"stage":stage,
            "elements":actual.len(),"different":different,"bit_differences":bit_differences,
            "signed_zero_differences":signed_zero_differences,"max_abs":max_abs,"max_bf16_ulp":max_ulp,
            "over_one_bf16_ulp":over_one,"out_of_tolerance":outside,"first_failure":first_bad,"worst_ulp":worst})
        );
        self.passed &= outside == 0;
        if self.mode == "fidelity" && matches!(stage, "logits" | "weights") {
            self.passed &= bit_differences == 0;
        }
    }

    fn compare_bf(&mut self, scope: &str, name: &str, data: &[u16]) -> Checked<()> {
        let actual: Vec<_> = data.iter().copied().map(bf16_to_f32).collect();
        let words = self.bf(name)?;
        if name == "output" && self.data["ffn_post"].is_array() {
            let patch: Vec<_> = data
                .iter()
                .zip(&words)
                .enumerate()
                .filter_map(|(i, (&a, &b))| (a != b).then_some((i, a)))
                .collect();
            println!(
                "{}",
                json!({"layer":self.data["layer"],"tokens":self.data["tokens"],
                "math":self.mode,"scope":scope,"output_bf16_patch":patch})
            );
        }
        let expected: Vec<_> = words.into_iter().map(bf16_to_f32).collect();
        self.compare(scope, name, &actual, &expected, f32::INFINITY);
        Ok(())
    }

    fn check_buffer<'c>(
        &mut self,
        stream: &Stream<'c>,
        scope: &str,
        name: &str,
        buf: &DeviceBuffer<'c, u16>,
    ) -> Checked<()> {
        self.compare_bf(scope, name, &readback(stream, buf, 0, buf.len())?)
    }
}

#[test]
fn bf16_distance_rejects_two_steps_across_zero() {
    let step = f32::from_bits(1 << 16);
    assert_eq!(ordered(-0.), ordered(0.));
    let mut case = Case {
        data: &Value::Null,
        rows: 1,
        mode: "test",
        passed: true,
    };
    case.compare("test", "one_step", &[-step, step], &[0., 0.], f32::INFINITY);
    assert!(case.passed);
    case.compare("test", "two_steps", &[-step], &[step], f32::INFINITY);
    assert!(!case.passed);
}

// Verify all original E2M1 nibbles and E4M3 bytes on the selected trained experts,
// including subnormals, by downloading the actual streamed/repacked device allocations.
fn verify_packing<'c>(
    stream: &Stream<'c>,
    source: &ReferencePackage<'_>,
    layer: usize,
    name: &str,
    projection: &Projection<'c>,
    experts: &BTreeSet<usize>,
) -> Checked<bool> {
    let prefix = format!("model.layers.{layer}.mlp.experts.{name}_proj.weight");
    let weights = Plane::open(
        source,
        &prefix,
        DType::U8,
        Layout::ModeloptNvfp4WeightV1,
        &[E, L, L / 2],
    )?;
    let scales = Plane::open(
        source,
        &format!("{prefix}_scale"),
        DType::Fp8E4m3,
        Layout::ModeloptNvfp4BlockScaleV1,
        &[E, L, L / 16],
    )?;
    let globals = checked_bytes(
        source,
        &format!("{prefix}_scale_2"),
        DType::F32,
        Layout::ModeloptNvfp4GlobalScaleV1,
        &[E],
    )?;
    let device_globals = readback(stream, &projection.g, 0, 2 * E)?;
    let mut original_w = vec![0; CODE_BYTES];
    let mut original_s = vec![0; SCALE_BYTES];
    let (mut codes_bad, mut scales_bad, mut globals_bad, mut subnormals) =
        (0usize, 0usize, 0usize, 0usize);
    let mut scale2 = vec![];
    for &e in experts {
        let host_g = f32::from_le_bytes(globals[e * 4..e * 4 + 4].try_into()?);
        globals_bad += device_globals[e * 2..e * 2 + 2]
            .iter()
            .filter(|g| g.to_bits() != host_g.to_bits())
            .count();
        scale2.push((e, host_g));
        weights.source.file.read_exact_at(
            &mut original_w,
            weights.source.offset + (e * CODE_BYTES) as u64,
        )?;
        scales.source.file.read_exact_at(
            &mut original_s,
            scales.source.offset + (e * SCALE_BYTES) as u64,
        )?;
        let packed_w = readback(stream, &projection.w, e * CODE_BYTES, CODE_BYTES)?;
        let packed_s = readback(stream, &projection.s, e * SCALE_BYTES, SCALE_BYTES)?;
        subnormals += original_s.iter().filter(|&&q| q > 0 && q < 8).count();
        for n in 0..L {
            let t = (n & !63) + (n % 8) * 8 + (n % 64) / 8;
            let column = (t & !3) + 2 * (t & 1) + (t & 2) / 2;
            for group in 0..L / 16 {
                scales_bad +=
                    usize::from(packed_s[group * L + column] != original_s[n * (L / 16) + group]);
                let tile = (group * (L / 64) + n / 64) * 128;
                for pair in 0..8 {
                    let word = tile + 16 * (n % 8) + 4 * (pair % 4) + (n % 64) / 16;
                    let value = u32::from_le_bytes(packed_w[4 * word..4 * word + 4].try_into()?);
                    let shift = 4 * (2 * ((n % 16) / 8) + pair / 4);
                    let expected = original_w[(n * L / 16 + group) * 8 + pair];
                    codes_bad += usize::from(((value >> shift) & 15) as u8 != expected & 15);
                    codes_bad += usize::from(((value >> (shift + 16)) & 15) as u8 != expected >> 4);
                }
            }
        }
    }
    println!(
        "{}",
        json!({"layer":layer,"projection":name,"experts_checked":experts.len(),"e2m1_checked":experts.len()*L*L,
        "e4m3_checked":experts.len()*SCALE_BYTES,"subnormal_scales":subnormals,"expert_global_scales":scale2,
        "e2m1_mismatches":codes_bad,"e4m3_mismatches":scales_bad,"global_mismatches":globals_bad})
    );
    Ok(codes_bad == 0 && scales_bad == 0 && globals_bad == 0)
}

fn check_case<'c>(
    ctx: &'c Context,
    stream: &Stream<'c>,
    kernels: &MoeKernels<'c>,
    moe: &MoeLayer<'c>,
    data: &Value,
) -> Checked<bool> {
    let rows = data["tokens"]
        .as_array()
        .ok_or("missing input tokens")?
        .len();
    assert!((1..=MAX_CHUNK).contains(&rows));
    let mode = if kernels.fidelity {
        "fidelity"
    } else {
        "marlin"
    };
    let mut case = Case {
        data,
        rows,
        mode,
        passed: true,
    };
    let mut ws = MoeWorkspace::new(ctx, rows)?;
    let x = ctx.allocate(rows * H)?;
    let out = ctx.allocate(rows * H)?;
    let zero = ctx.allocate::<u16>(rows * L)?;
    upload(stream, &zero, &vec![0; rows * L])?;
    upload(stream, &x, &case.bf("input")?)?;
    let mut values = vec![];
    moe.forward_observed::<false>(
        stream,
        kernels,
        &mut ws,
        &x,
        &out,
        rows,
        |name, buf, offset, n| {
            values.push((name, readback(stream, buf, offset, n)?));
            Ok(())
        },
    )?;
    let ids = readback(stream, &ws.ids, 0, rows * TOP)?;
    let native_weights = readback(stream, &ws.weights, 0, rows * TOP)?;
    let expected_ids: Vec<i32> = serde_json::from_value(data["ids"].clone())?;
    case.passed &= ids == expected_ids;
    println!(
        "{}",
        json!({"layer":data["layer"],"tokens":data["tokens"],"math":mode,"M":rows,"expert_ids_match":case.passed,"actual_ids":ids,"expected_ids":expected_ids})
    );
    for (name, dev, atol) in [
        ("logits", &ws.logits, f32::INFINITY),
        ("weights", &ws.weights, 5e-7),
    ] {
        let wanted: Vec<f32> = serde_json::from_value(data[name].clone())?;
        case.compare(
            "chain",
            name,
            &readback(stream, dev, 0, dev.len())?,
            &wanted,
            atol,
        );
    }
    for (name, actual) in values {
        case.compare_bf("chain", name, &actual)?;
    }
    // A zero second operand isolates each rounded linear product in the fused join.
    for (name, routed, shared) in [
        ("routed_post", &ws.pre, &zero),
        ("shared_down", &zero, &ws.shared_gate),
    ] {
        moe.output_projections(stream, kernels, routed, shared, &out, 0, rows, rows == 1)?;
        case.check_buffer(stream, "chain", name, &out)?;
    }

    // Inject each recorded eager operand only after the complete unmodified serving forward.
    // This distinguishes inherited error from an error local to a packed dot or BF16 operation.
    let expected_logits: Vec<f32> = serde_json::from_value(data["logits"].clone())?;
    let expected_weights: Vec<f32> = serde_json::from_value(data["weights"].clone())?;
    upload(stream, &ws.logits, &expected_logits)?;
    kernels.launch(
        stream,
        kernels.route_op(),
        [rows as u32, 1, 1],
        &[
            ws.logits.as_arg(),
            moe.bias.as_arg(),
            ws.ids.as_arg(),
            ws.weights.as_arg(),
        ],
    )?;
    let isolated_ids = readback(stream, &ws.ids, 0, rows * TOP)?;
    let isolated_weights = readback(stream, &ws.weights, 0, rows * TOP)?;
    case.passed &= isolated_ids == expected_ids;
    case.compare(
        "eager_operands",
        "weights",
        &isolated_weights,
        &expected_weights,
        5e-7,
    );
    if ids == expected_ids && isolated_ids == expected_ids && data["ffn_post"].is_array() {
        println!(
            "{}",
            json!({"layer":data["layer"],"tokens":data["tokens"],"math":mode,
            "native_weights":native_weights,"native_weights_with_eager_logits":isolated_weights})
        );
        // Freeze all down and shared activations. Vary only the routing weights, then
        // run the serving reductions/projections through combine_output_norm. Report the
        // counterfactuals separately from the qualification stages.
        upload(stream, &ws.up, &case.bf("routed_down")?)?;
        upload(stream, &ws.shared_gate, &case.bf("shared_act")?)?;
        for (scope, weights) in [
            ("native_weights_on_eager_down", &native_weights),
            ("native_top16_on_eager_logits_and_down", &isolated_weights),
            ("eager_weights_on_eager_down", &expected_weights),
        ] {
            let mut diagnostic = Case {
                data,
                rows,
                mode,
                passed: true,
            };
            upload(stream, &ws.weights, weights)?;
            kernels.launch(
                stream,
                Op::Reduce,
                [(rows * L / 256) as u32, 1, 1],
                &[
                    ws.up.as_arg(),
                    ws.weights.as_arg(),
                    ws.pre.as_arg(),
                    (rows as i32).into(),
                ],
            )?;
            diagnostic.check_buffer(stream, scope, "weighted_reduce", &ws.pre)?;
            moe.output_projections(
                stream,
                kernels,
                &ws.pre,
                &ws.shared_gate,
                &out,
                0,
                rows,
                rows == 1,
            )?;
            diagnostic.check_buffer(stream, scope, "joined", &out)?;
            kernels.launch(
                stream,
                Op::Norm,
                [rows as u32, 1, 1],
                &[out.as_arg(), moe.norm.as_arg(), out.as_arg()],
            )?;
            diagnostic.check_buffer(stream, scope, "output", &out)?;
        }
    }
    if ids == expected_ids && isolated_ids == expected_ids {
        upload(stream, &ws.pre, &case.bf("pre")?)?;
        moe.gate
            .run(stream, kernels, &ws, &ws.pre, &ws.gate, rows, TOP)?;
        moe.up
            .run(stream, kernels, &ws, &ws.pre, &ws.up, rows, TOP)?;
        case.check_buffer(stream, "eager_operands", "routed_gate", &ws.gate)?;
        case.check_buffer(stream, "eager_operands", "routed_up", &ws.up)?;
        upload(stream, &ws.gate, &case.bf("routed_gate")?)?;
        upload(stream, &ws.up, &case.bf("routed_up")?)?;
        kernels.swiglu(stream, &ws.gate, &ws.up, &ws.gate, rows * TOP * L, true)?;
        case.check_buffer(stream, "eager_operands", "routed_act", &ws.gate)?;
        upload(stream, &ws.gate, &case.bf("routed_act")?)?;
        moe.down
            .run(stream, kernels, &ws, &ws.gate, &ws.up, rows * TOP, 1)?;
        case.check_buffer(stream, "eager_operands", "routed_down", &ws.up)?;
    }
    upload(stream, &ws.up, &case.bf("routed_down")?)?;
    upload(stream, &ws.weights, &expected_weights)?;
    kernels.launch(
        stream,
        Op::Reduce,
        [(rows * L / 256) as u32, 1, 1],
        &[
            ws.up.as_arg(),
            ws.weights.as_arg(),
            ws.pre.as_arg(),
            (rows as i32).into(),
        ],
    )?;
    case.check_buffer(stream, "eager_operands", "weighted_reduce", &ws.pre)?;
    upload(stream, &ws.shared_gate, &case.bf("shared_gate")?)?;
    upload(stream, &ws.shared_up, &case.bf("shared_up")?)?;
    kernels.swiglu(
        stream,
        &ws.shared_gate,
        &ws.shared_up,
        &ws.shared_gate,
        rows * L,
        false,
    )?;
    case.check_buffer(stream, "eager_operands", "shared_act", &ws.shared_gate)?;
    upload(stream, &ws.pre, &case.bf("weighted_reduce")?)?;
    upload(stream, &ws.shared_gate, &case.bf("shared_act")?)?;
    for (name, routed, shared) in [
        ("routed_post", &ws.pre, &zero),
        ("shared_down", &zero, &ws.shared_gate),
        ("joined", &ws.pre, &ws.shared_gate),
    ] {
        moe.output_projections(stream, kernels, routed, shared, &out, 0, rows, rows == 1)?;
        case.check_buffer(stream, "eager_operands", name, &out)?;
    }
    upload(stream, &out, &case.bf("joined")?)?;
    kernels.launch(
        stream,
        Op::Norm,
        [rows as u32, 1, 1],
        &[out.as_arg(), moe.norm.as_arg(), out.as_arg()],
    )?;
    case.check_buffer(stream, "eager_operands", "output", &out)?;
    println!(
        "{}",
        json!({"layer":data["layer"],"tokens":data["tokens"],"math":mode,"M":rows,"passed":case.passed})
    );
    Ok(case.passed)
}

#[test]
#[ignore = "requires the authenticated checkpoint package, CPU eager cases, and an explicitly selected SM80 device"]
fn matches_eager_routed_layer_on_device() -> Checked<()> {
    let paths = env::var_os("HY4_MOE_CASE").ok_or("expected HY4_MOE_CASE")?;
    let paths: Vec<_> = env::split_paths(&paths).collect();
    let pins = env::var("HY4_MOE_CASE_SHA256").ok();
    let pins: Vec<_> = pins
        .as_deref()
        .map(|p| p.split(':').collect())
        .unwrap_or_default();
    if !pins.is_empty() && pins.len() != paths.len() {
        return Err("expected one HY4_MOE_CASE_SHA256 digest per case".into());
    }
    let mut cases = BTreeMap::<usize, Vec<Value>>::new();
    for (n, path) in paths.iter().enumerate() {
        let bytes = std::fs::read(path)?;
        let hash = crate::execution_package::sha256(&bytes).hex();
        if !pins.is_empty() && pins[n] != hash {
            return Err(format!("MoE case SHA-256 mismatch for {}", path.display()).into());
        }
        let data: Value = serde_json::from_slice(&bytes)?;
        let layer = data["layer"].as_u64().ok_or("missing MoE layer")? as usize;
        if !(1..=41).contains(&layer) {
            return Err("invalid routed layer in MoE case".into());
        }
        assert_eq!(
            data["checkpoint"],
            "f9eac06cf022cfd3dc2e8ed423922466b2adcd87"
        );
        assert_eq!(
            data["transformers"],
            "0522432a32b2e89b0020fe28e8ffed350992b561"
        );
        println!(
            "{}",
            json!({"phase":"case_preflight","layer":layer,"tokens":data["tokens"],"sha256":hash,
            "archive_sha256":data["archive_sha256"],"weight_provenance":data["weight_provenance"]})
        );
        cases.entry(layer).or_default().push(data);
    }
    let choice = env::var("HY4_MOE_MATH").unwrap_or_else(|_| "fidelity".into());
    let modes: &[bool] = match choice.as_str() {
        "marlin" => &[false],
        "fidelity" => &[true],
        "both" => &[false, true],
        _ => return Err("HY4_MOE_MATH must be fidelity, marlin or both".into()),
    };
    let package_path = env::var("HY4_MOE_PACKAGE")?;
    let digest = env::var("HY4_MOE_MANIFEST_SHA256")?;
    let checkpoint = env::var("HY4_MOE_CHECKPOINT")?;
    let pack = env::var("HY4_MOE_PACK")?;
    let ordinal: i32 = env::var("HY4_MOE_DEVICE")?.parse()?;
    let file = MappedFile::open(Path::new(&package_path))?;
    let layers: Vec<_> = cases.keys().copied().collect();
    let source =
        ReferencePackage::open_for_layers(file.bytes(), &digest, Path::new(&checkpoint), &layers)?;
    let ctx = Context::new(ordinal)?;
    let stream = ctx.stream()?;
    let mut kernels = MoeKernels::load_for_math(&ctx, Path::new(&pack), modes.contains(&true))?;
    let mut passed = true;
    for (layer, group) in cases {
        let moe = MoeLayer::load(&ctx, &stream, &kernels, &source, layer)?;
        let mut experts = BTreeSet::new();
        for data in &group {
            let ids: Vec<usize> = serde_json::from_value(data["ids"].clone())?;
            assert!(ids.iter().all(|e| *e < E));
            experts.extend(ids);
        }
        for (name, proj) in [("gate", &moe.gate), ("up", &moe.up), ("down", &moe.down)] {
            passed &= verify_packing(&stream, &source, layer, name, proj, &experts)?;
        }
        for &fidelity in modes {
            kernels.fidelity = fidelity;
            for data in &group {
                passed &= check_case(&ctx, &stream, &kernels, &moe, data)?;
            }
        }
    }
    assert!(passed, "resident MoE checkpoint parity failed");
    Ok(())
}
