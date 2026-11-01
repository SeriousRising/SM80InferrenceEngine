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
    let ExecutionShape::GdnDecode(shape) = package.manifest().shape;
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
    let ExecutionShape::GdnDecode(shape) = manifest.shape;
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
