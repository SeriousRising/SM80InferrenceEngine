use sm80_runtime::execution_package::{ExecutionPackage, ExecutionShape, PackageError};

const FIXTURE: &[u8] = include_bytes!("fixtures/tiny.qep");

fn replace_once(mut bytes: Vec<u8>, old: &[u8], new: &[u8]) -> Vec<u8> {
    assert_eq!(old.len(), new.len());
    let position = bytes
        .windows(old.len())
        .position(|window| window == old)
        .expect("replacement target");
    bytes.splice(position..position + old.len(), new.iter().copied());
    bytes
}

fn validate(
    bytes: &[u8],
) -> Result<sm80_runtime::execution_package::ValidatedPackage<'_>, PackageError> {
    ExecutionPackage::parse(bytes)?.validate()
}

#[test]
fn well_formed_fixture_exposes_checked_tensor_bytes() {
    let package = validate(FIXTURE).unwrap();
    let manifest = package.manifest();
    assert_eq!(manifest.tensors.len(), 2);
    assert!(matches!(
        manifest.shape,
        ExecutionShape::GdnDecode(shape)
            if shape.layers() == (0..=0)
                && shape.batch.min() == 1
                && shape.batch.max() == 16
                && shape.max_speculative_tokens == 4
    ));
    let (_, weight) = package.tensor("tiny.weight").unwrap();
    assert_eq!(weight, [0, 0, 128, 63, 0, 64, 64, 64]);
    let (_, scale) = package.tensor("tiny.scale").unwrap();
    assert_eq!(scale, [0, 0, 0, 63, 0, 0, 160, 191]);
    assert!(package.tensor("missing").is_none());
}

#[test]
fn rejects_unknown_version() {
    let bytes = replace_once(FIXTURE.to_vec(), b"sm80-exec/v2", b"sm80-exec/v1");
    assert_eq!(
        ExecutionPackage::parse(&bytes).err().unwrap(),
        PackageError::UnknownVersion("sm80-exec/v1".to_owned())
    );
}

#[test]
fn rejects_duplicate_tensor_names() {
    let bytes = replace_once(FIXTURE.to_vec(), b"tiny.scale f32 2", b"tiny.weight u8 2");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::DuplicateName {
            kind: "tensor",
            name: "tiny.weight".to_owned(),
        }
    );
}

#[test]
fn rejects_missing_tensors() {
    let bytes = replace_once(FIXTURE.to_vec(), b"tensor_count 2", b"tensor_count 3");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingTensors {
            declared: 3,
            actual: 2,
        }
    );
}

#[test]
fn rejects_zero_shape_dimensions() {
    let bytes = replace_once(
        FIXTURE.to_vec(),
        b"tiny.weight bf16 2,2",
        b"tiny.weight bf16 2,0",
    );
    assert!(matches!(
        ExecutionPackage::parse(&bytes),
        Err(PackageError::MalformedLine {
            reason: "dimensions must be positive integers",
            ..
        })
    ));
}

#[test]
fn rejects_unknown_dtype() {
    let bytes = replace_once(FIXTURE.to_vec(), b"tiny.weight bf16", b"tiny.weight f64 ");
    assert_eq!(
        ExecutionPackage::parse(&bytes).err().unwrap(),
        PackageError::UnknownDType("f64".to_owned())
    );
}

#[test]
fn rejects_dtype_derived_byte_length_mismatch() {
    let bytes = replace_once(
        FIXTURE.to_vec(),
        b"tiny.weight bf16 2,2",
        b"tiny.weight f32  2,2",
    );
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::ByteLengthMismatch {
            tensor: "tiny.weight".to_owned(),
            expected: 16,
            declared: 8,
        }
    );
}

#[test]
fn rejects_declared_byte_length_mismatch() {
    let bytes = replace_once(FIXTURE.to_vec(), b"row-major 1280 8 ", b"row-major 1280 9 ");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::ByteLengthMismatch {
            tensor: "tiny.weight".to_owned(),
            expected: 8,
            declared: 9,
        }
    );
}

#[test]
fn rejects_misaligned_offsets() {
    let bytes = replace_once(FIXTURE.to_vec(), b"row-major 1536 8 ", b"row-major 1537 8 ");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MisalignedOffset {
            tensor: "tiny.scale".to_owned(),
            offset: 1537,
        }
    );
}

#[test]
fn rejects_overlapping_offsets() {
    let bytes = replace_once(FIXTURE.to_vec(), b"row-major 1536 8 ", b"row-major 1280 8 ");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::OverlappingTensors {
            first: "tiny.weight".to_owned(),
            second: "tiny.scale".to_owned(),
        }
    );
}

#[test]
fn rejects_hash_mismatch() {
    let mut bytes = FIXTURE.to_vec();
    bytes[1280] ^= 1;
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::HashMismatch("tiny.weight".to_owned())
    );
}

#[test]
fn rejects_file_size_mismatch() {
    let bytes = replace_once(FIXTURE.to_vec(), b"file_bytes 1544", b"file_bytes 1545");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::FileSizeMismatch {
            declared: 1545,
            actual: 1544,
        }
    );
}

#[test]
fn rejects_unknown_layout() {
    let bytes = replace_once(FIXTURE.to_vec(), b"row-major", b"badlayout");
    assert_eq!(
        ExecutionPackage::parse(&bytes).err().unwrap(),
        PackageError::UnknownLayout("badlayout".to_owned())
    );
}

#[test]
fn rejects_missing_required_state() {
    let bytes = replace_once(FIXTURE.to_vec(), b"state gdn_conv", b"state gdn_none");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingState("gdn_conv".to_owned())
    );
}

#[test]
fn rejects_missing_required_tolerance() {
    let bytes = replace_once(FIXTURE.to_vec(), b"tolerance logits", b"tolerance logitx");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingTolerance("logits".to_owned())
    );
}

#[test]
fn rejects_missing_provenance() {
    let record = b"provenance tiny.weight copy synthetic.tiny.weight\n";
    let mut bytes = FIXTURE.to_vec();
    let position = bytes
        .windows(record.len())
        .position(|window| window == record)
        .expect("provenance record");
    bytes.drain(position..position + record.len());
    bytes = replace_once(bytes, b"file_bytes 1544", b"file_bytes 1494");
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingProvenance("tiny.weight".to_owned())
    );
}

#[test]
fn rejects_provenance_for_unknown_tensor() {
    let bytes = replace_once(
        FIXTURE.to_vec(),
        b"provenance tiny.weight",
        b"provenance tiny.otherx",
    );
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::UnknownProvenanceTensor("tiny.otherx".to_owned())
    );
}

/// The tiny fixture's tensors behind a QSA manifest; tensor offsets stay at 1280 and 1536.
fn qsa_fixture(states: &str, tolerances: &str) -> Vec<u8> {
    let text = std::str::from_utf8(&FIXTURE[..1280]).unwrap();
    let end = text.find("end\n").unwrap() + 4;
    let mut lines: Vec<String> = text[..end]
        .lines()
        .filter(|line| !line.starts_with("state ") && !line.starts_with("tolerance "))
        .map(|line| line.replace("shape gdn_decode 0", "shape qsa_decode 3"))
        .collect();
    let at = lines
        .iter()
        .position(|line| line.starts_with("tensor_count"))
        .unwrap();
    lines.splice(
        at..at,
        states.lines().chain(tolerances.lines()).map(str::to_owned),
    );
    let mut bytes = (lines.join("\n") + "\n").into_bytes();
    assert!(bytes.len() <= 1280);
    bytes.resize(1280, 0);
    bytes.extend_from_slice(&FIXTURE[1280..]);
    bytes
}

const QSA_STATES: &str = "state qsa_key bf16 64,2,4 qsa-paged-v1
state qsa_value bf16 64,2,4 qsa-paged-v1
state qsa_index_ring bf16 8,4 row-major
state qsa_index_compressed bf16 16,4 qsa-paged-v1
state hc_streams bf16 2,4,3 row-major
state position i64 1 row-major";
const QSA_TOLERANCES: &str = "tolerance layer_output 0.02 0.02
tolerance qsa_attention 0.02 0.02
tolerance hc_pending 0.02 0.02
tolerance logits 0.05 0.05";

#[test]
fn accepts_qsa_decode_packages_for_any_layer() {
    let bytes = qsa_fixture(QSA_STATES, QSA_TOLERANCES);
    let package = validate(&bytes).unwrap();
    assert!(matches!(
        package.manifest().shape,
        ExecutionShape::QsaDecode(shape)
            if shape.layer_index == 3 && shape.batch.max() == 16 && shape.max_speculative_tokens == 4
    ));
}

#[test]
fn qsa_packages_require_their_cache_states_and_attention_tolerance() {
    let bytes = qsa_fixture(
        &QSA_STATES.replace("qsa_index_ring", "qsa_index_rinx"),
        QSA_TOLERANCES,
    );
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingState("qsa_index_ring".to_owned())
    );
    let bytes = qsa_fixture(
        QSA_STATES,
        &QSA_TOLERANCES.replace("qsa_attention", "qsa_attentioX"),
    );
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingTolerance("qsa_attention".to_owned())
    );
    // A GDN package's states do not satisfy a QSA shape.
    let bytes = replace_once(
        FIXTURE.to_vec(),
        b"shape gdn_decode 0",
        b"shape qsa_decode 3",
    );
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingState("qsa_key".to_owned())
    );
}

#[test]
fn hybrid_ranges_need_both_layer_kinds_records() {
    let hybrid = |extra: &str| {
        with_manifest(|header| {
            // Optional records make room for the QSA ones before the first tensor.
            let header: String = header
                .replace("shape gdn_decode 0 1", "shape hybrid_decode 0-3 1")
                .lines()
                .filter(|line| !line.starts_with("state hc_pending"))
                .map(|line| format!("{line}\n"))
                .collect();
            let at = header.find("tensor_count").unwrap();
            format!("{}{extra}{}", &header[..at], &header[at..])
        })
    };
    // The GDN fixture's states alone do not satisfy a hybrid range.
    assert_eq!(
        validate(&hybrid("")).err().unwrap(),
        PackageError::MissingState("qsa_key".to_owned())
    );
    let qsa_states: String = [
        "qsa_key",
        "qsa_value",
        "qsa_index_ring",
        "qsa_index_compressed",
    ]
    .iter()
    .map(|name| format!("state {name} bf16 1 row-major\n"))
    .collect();
    assert_eq!(
        validate(&hybrid(&qsa_states)).err().unwrap(),
        PackageError::MissingTolerance("qsa_attention".to_owned())
    );
    let bytes = hybrid(&(qsa_states + "tolerance qsa_attention 0.02 0.02\n"));
    let package = validate(&bytes).unwrap();
    let ExecutionShape::HybridDecode(shape) = package.manifest().shape else {
        panic!("hybrid_decode shape")
    };
    assert_eq!(shape.layers(), 0..=3);
    assert_eq!(package.manifest().shape.layer_range(), Some(shape));
    // A QSA package is one layer.
    let bytes =
        with_manifest(|header| header.replace("shape gdn_decode 0 1", "shape qsa_decode 3-4 1"));
    assert!(matches!(
        ExecutionPackage::parse(&bytes).err().unwrap(),
        PackageError::InvalidExecutionShape(_)
    ));
}

#[test]
#[ignore = "requires SM80_EXECUTION_PACKAGE to name a real exported package"]
fn validates_real_package_from_env() {
    let path = std::env::var_os("SM80_EXECUTION_PACKAGE").expect("SM80_EXECUTION_PACKAGE");
    let path = std::path::PathBuf::from(path);
    let bytes = std::fs::read(&path).unwrap();
    let package = validate(&bytes).unwrap();
    println!(
        "validated {}: {} tensors, {} bytes",
        path.display(),
        package.manifest().tensors.len(),
        package.manifest().file_bytes
    );
}

/// The fixture with its manifest text edited in place; tensor offsets stay valid while the
/// header fits before the first tensor at byte 1280.
fn with_manifest(edit: impl Fn(String) -> String) -> Vec<u8> {
    let end = FIXTURE
        .windows(4)
        .position(|window| window == b"end\n")
        .unwrap()
        + 4;
    let header = edit(String::from_utf8(FIXTURE[..end].to_vec()).unwrap());
    assert!(
        header.len() <= 1280,
        "edited manifest overlaps the first tensor"
    );
    let mut bytes = header.into_bytes();
    bytes.resize(1280, 0);
    bytes.extend_from_slice(&FIXTURE[1280..]);
    bytes
}

const HOST_TENSOR: &str = "host_tensor tiny.table fp8e4m3 4,2 row-major table-00000.safetensors 96 8 \
    8257b0f35a291561bd5a8aaaacb1209383014803c40a5cb57a06f86cc218bc57\n";

fn with_host_tensor(record: &str, provenance: bool) -> Vec<u8> {
    with_manifest(|header| {
        let mut extra = record.to_owned();
        if provenance {
            extra.push_str("provenance tiny.table copy synthetic.table.shard_0\n");
        }
        // The optional HC pending state records make room for the extra lines.
        header
            .replace("state hc_pending_block bf16 2,3 row-major\n", "")
            .replace("state hc_pending_injection bf16 2,4 row-major\n", "")
            .replace("end\n", &(extra + "end\n"))
    })
}

#[test]
fn layer_ranges_parse_and_must_ascend() {
    let bytes = with_manifest(|header| header.replace("gdn_decode 0 1", "gdn_decode 0-2 1"));
    let package = validate(&bytes).unwrap();
    let ExecutionShape::GdnDecode(shape) = package.manifest().shape else {
        panic!("gdn_decode shape")
    };
    assert_eq!(shape.layers(), 0..=2);
    let bytes = with_manifest(|header| header.replace("gdn_decode 0 1", "gdn_decode 2-1 1"));
    assert!(matches!(
        ExecutionPackage::parse(&bytes).err().unwrap(),
        PackageError::InvalidExecutionShape(_)
    ));
}

#[test]
fn host_tensors_are_described_but_not_stored_in_the_package() {
    let bytes = with_host_tensor(HOST_TENSOR, true);
    let package = validate(&bytes).unwrap();
    let table = &package.manifest().host_tensors[0];
    assert_eq!(
        (table.file.as_str(), table.offset, table.byte_length),
        ("table-00000.safetensors", 96, 8)
    );
    assert!(package.tensor("tiny.table").is_none());
    assert_eq!(package.manifest().tensors.len(), 2);

    assert_eq!(
        validate(&with_host_tensor(HOST_TENSOR, false))
            .err()
            .unwrap(),
        PackageError::MissingProvenance("tiny.table".to_owned())
    );
    assert!(matches!(
        validate(&with_host_tensor(&HOST_TENSOR.replace("4,2", "4,3"), true))
            .err()
            .unwrap(),
        PackageError::ByteLengthMismatch {
            expected: 12,
            declared: 8,
            ..
        }
    ));
    assert!(matches!(
        ExecutionPackage::parse(&with_host_tensor(
            &HOST_TENSOR.replace("table-00000", "../table-0"),
            true
        ))
        .err()
        .unwrap(),
        PackageError::MalformedLine { .. }
    ));
    assert!(matches!(
        validate(&with_host_tensor(
            &HOST_TENSOR.replace("tiny.table", "tiny.scale"),
            true
        ))
        .err()
        .unwrap(),
        PackageError::DuplicateName { kind: "tensor", .. }
    ));
}

#[test]
fn python_exported_layer_range_round_trips_with_its_host_table() {
    use sm80_runtime::host_tensors::HostTensors;
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/range-ple");
    let bytes = std::fs::read(directory.join("range.qep")).unwrap();
    let package = validate(&bytes).unwrap();
    let manifest = package.manifest();
    let ExecutionShape::GdnDecode(shape) = manifest.shape else {
        panic!("gdn_decode shape")
    };
    assert_eq!(shape.layers(), 0..=2);
    assert_eq!(
        (manifest.tensors.len(), manifest.host_tensors.len()),
        (85, 2)
    );
    assert!(package.tensor("layers.2.mlp.experts.w2_weight").is_some());
    assert!(package.tensor("layers.1.ple.kv_proj.weight").is_some());
    let table = HostTensors::open(&manifest.host_tensors, &directory).unwrap();
    let (descriptor, rows) = table
        .get("layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight")
        .unwrap();
    assert_eq!(descriptor.file, "table-1.safetensors");
    assert_eq!(rows, (36..72).collect::<Vec<u8>>());
    let mut tampered = manifest.host_tensors.clone();
    tampered[0].offset += 1;
    assert!(HostTensors::open(&tampered, &directory).is_err());
}

#[test]
fn standalone_qsa_reference_weights_round_trips_from_python_exporter() {
    use sm80_runtime::host_tensors::{HostTensors, VerifiedHostCache};

    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");
    let unique = format!(
        "sm80-qsa-ref-e2e-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let temp_dir = std::env::temp_dir().join(unique);
    let ckpt_dir = temp_dir.join("ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();

    let helper = format!(
        "import sys; from pathlib import Path; \
         sys.path.insert(0, {tests_dir:?}); \
         sys.path.insert(0, {tools_dir:?}); \
         from test_export_package import make_checkpoint; \
         from export_package import export_package; \
         ckpt = Path({ckpt:?}); out = Path({out:?}); \
         make_checkpoint(ckpt, layers=(3,)); \
         export_package(3, ckpt, out / 'layer3_emb.qep', reference_weights=False); \
         export_package(3, ckpt, out / 'layer3_ref.qep', reference_weights=True)",
        tests_dir = repo_root.join("tests").to_str().unwrap(),
        tools_dir = repo_root.join("tools").to_str().unwrap(),
        ckpt = ckpt_dir.to_str().unwrap(),
        out = temp_dir.to_str().unwrap(),
    );
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(helper)
        .output()
        .expect("run python3 export_package helper");
    assert!(
        output.status.success(),
        "python export_package failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let emb_bytes = std::fs::read(temp_dir.join("layer3_emb.qep")).unwrap();
    let ref_bytes = std::fs::read(temp_dir.join("layer3_ref.qep")).unwrap();
    let emb_pkg = validate(&emb_bytes).unwrap();
    let ref_pkg = validate(&ref_bytes).unwrap();

    assert!(matches!(
        ref_pkg.manifest().shape,
        ExecutionShape::QsaDecode(shape) if shape.layer_index == 3
    ));
    assert_eq!(ref_pkg.manifest().declared_tensor_count, 0);
    assert!(ref_pkg.manifest().tensors.is_empty());
    assert_eq!(ref_pkg.manifest().device_tensors.len(), 22);

    let mut cache = VerifiedHostCache::new();
    let host = HostTensors::open_with_device_cached(
        &ref_pkg.manifest().host_tensors,
        &ref_pkg.manifest().device_tensors,
        &ckpt_dir,
        Some(&mut cache),
    )
    .unwrap();

    for desc in &emb_pkg.manifest().tensors {
        let (e_dt, e_shape, e_layout, e_bytes) = emb_pkg
            .tensor_with_host(&desc.name, None)
            .expect("embedded tensor");
        let (r_dt, r_shape, r_layout, r_bytes) = ref_pkg
            .tensor_with_host(&desc.name, Some(&host))
            .expect("referenced device tensor");
        assert_eq!((r_dt, r_shape, r_layout), (e_dt, e_shape, e_layout));
        assert_eq!(r_bytes.as_ref(), e_bytes.as_ref(), "{}", desc.name);
    }

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn rejects_empty_v2_qsa_package_without_embedded_or_device_tensors() {
    let text = std::str::from_utf8(&FIXTURE[..1280]).unwrap();
    let end = text.find("end\n").unwrap() + 4;
    let mut lines: Vec<String> = text[..end]
        .lines()
        .filter(|line| {
            !line.starts_with("state ")
                && !line.starts_with("tolerance ")
                && !line.starts_with("tensor ")
                && !line.starts_with("provenance ")
        })
        .map(|line| {
            line.replace("shape gdn_decode 0", "shape qsa_decode 3")
                .replace("tensor_count 2", "tensor_count 0")
        })
        .collect();
    let at = lines
        .iter()
        .position(|line| line.starts_with("tensor_count"))
        .unwrap();
    lines.splice(
        at..at,
        QSA_STATES
            .lines()
            .chain(QSA_TOLERANCES.lines())
            .map(str::to_owned),
    );
    let mut header = lines.join("\n") + "\n";
    // Converge file_bytes to header length.
    for _ in 0..4 {
        let len = header.len();
        header = header
            .lines()
            .map(|line| {
                if line.starts_with("file_bytes ") {
                    format!("file_bytes {len}")
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        if header
            .lines()
            .any(|line| line == format!("file_bytes {}", header.len()))
        {
            break;
        }
    }
    let bytes = header.into_bytes();
    assert_eq!(
        validate(&bytes).err().unwrap(),
        PackageError::MissingTensors {
            declared: 0,
            actual: 0,
        }
    );
}
