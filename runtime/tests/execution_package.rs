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
            if shape.layer_index == 0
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
fn gdn_packages_stay_layer_zero_only() {
    let bytes = replace_once(
        FIXTURE.to_vec(),
        b"shape gdn_decode 0",
        b"shape gdn_decode 3",
    );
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
