use sha2::{Digest, Sha256};
use sm80_runtime::execution_package::hy4::{Encoding, Head, Part, ReferencePackage};
use sm80_runtime::execution_package::{DType, ExecutionPackage, ExecutionShape, PackageError};
use sm80_runtime::host_tensors::{HostTensorError, MappedFile};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

const DFLY_DIGEST: &str = "5fee9a53ddb395a0cf070d6a9c3b6733c42ef0971883c976547653ea29812def";

fn temp_dir(purpose: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sm80-hy4-{purpose}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    dir
}

// Python reads the pinned index and all 50 headers. Target ranges have placeholder payload
// digests in these metadata tests. DFly2 uses separately measured real payload digests.
static PACKAGES: LazyLock<[(String, String); 3]> = LazyLock::new(|| {
    let dir = temp_dir("headers");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/test_hy4_package.py");
    let output = Command::new("python3")
        .arg(script)
        .arg("--write-header-test-packages")
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result = ["rank0", "rank1", "dfly2"].map(|part| {
        let name = format!("{part}.ref.qep");
        (
            fs::read_to_string(dir.join(&name)).unwrap(),
            fs::read_to_string(dir.join(format!("{name}.manifest.sha256")))
                .unwrap()
                .trim()
                .to_owned(),
        )
    });
    fs::remove_dir_all(dir).unwrap();
    result
});

fn changed_manifest(index: usize, old: &str, new: &str) -> String {
    let (text, _) = &PACKAGES[index];
    assert!(text.contains(old), "missing {old}");
    let mut text = text.replacen(old, new, 1);
    loop {
        let line = text.lines().find(|l| l.starts_with("file_bytes ")).unwrap();
        let actual = format!("file_bytes {}", text.len());
        if line == actual {
            return text;
        }
        text = text.replacen(line, &actual, 1);
    }
}

fn validation_error(text: &str) -> PackageError {
    let digest: String = Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    ExecutionPackage::parse_with_manifest_sha256(text.as_bytes(), &digest)
        .and_then(ExecutionPackage::validate)
        .err()
        .expect("reject mutated package")
}

#[test]
fn python_manifests_validate_for_both_ranks_and_the_complete_drafter() {
    for ((text, digest), (part, first, last, hosts, devices)) in PACKAGES.iter().zip([
        (Part::Rank0, 0, 21, 10, 993),
        (Part::Rank1, 22, 41, 3, 844),
        (Part::Dfly2, 0, 4, 0, 138),
    ]) {
        let p = ExecutionPackage::parse_with_manifest_sha256(text.as_bytes(), digest)
            .unwrap()
            .validate()
            .unwrap();
        let m = p.manifest();
        let ExecutionShape::Hy4Flash(shape) = m.shape else {
            panic!("Hy4 shape")
        };
        assert_eq!(
            (shape.part, shape.first_layer, shape.last_layer, shape.head),
            (part, first, last, Head::Native)
        );
        assert_eq!(
            (m.host_tensors.len(), m.device_tensors.len()),
            (hosts, devices)
        );
        assert!(m.tensors.is_empty());
        if part == Part::Dfly2 {
            assert_eq!(digest, DFLY_DIGEST);
            for t in m
                .device_tensors
                .iter()
                .filter(|t| t.name.ends_with("weight_scale_2"))
            {
                assert_eq!(t.dtype, DType::F32);
                assert!(t.shape.is_empty());
                assert_eq!(t.ranges[0].byte_length, 4);
            }
        }
        if part == Part::Rank1 {
            assert!(
                m.device_tensors
                    .iter()
                    .any(|t| t.name == "lm_head.weight" && t.dtype == DType::Bf16)
            );
            assert!(m.provenance.iter().any(|p| p.tensor
                == "model.layers.31.engram_layer.multi_head_embedding.embedding.weight_scale"
                && Encoding::from_provenance(p) == Ok(Encoding::Fp8RowScale)));
        }
    }
}

#[test]
fn independent_digest_is_required_and_covers_the_manifest() {
    let bytes = PACKAGES[2].0.as_bytes();
    assert!(matches!(
        ExecutionPackage::parse(bytes),
        Err(PackageError::MissingRecord(_))
    ));
    assert_eq!(
        ExecutionPackage::parse_with_manifest_sha256(bytes, &"0".repeat(64)).err(),
        Some(PackageError::HashMismatch("manifest".to_owned()))
    );
    let text = changed_manifest(2, "bf16 3072 ", "bf16 3027 ");
    assert!(matches!(
        ExecutionPackage::parse_with_manifest_sha256(text.as_bytes(), DFLY_DIGEST),
        Err(PackageError::HashMismatch(n)) if n == "manifest"
    ));
}

#[test]
fn a_rehashed_manifest_still_must_match_physical_types_ranges_and_placement() {
    for (index, old, new) in [
        (0, "fp8e4m3 164994380,96", "fp8e4m3 96,164994380"),
        (
            1,
            "lm_head.weight bf16 120832,3072",
            "lm_head.weight f16 120832,3072",
        ),
        (
            2,
            "f32 scalar modelopt-nvfp4-global-scale-v1",
            "f32 1 modelopt-nvfp4-global-scale-v1",
        ),
        (
            2,
            "fp8-block128-scale model.dfly_layers.0.self_attn",
            "fp8-row-scale model.dfly_layers.0.self_attn",
        ),
        (
            2,
            "model-nonexpert-09.safetensors 742465248 14155776",
            "model-nonexpert-09.safetensors 742465249 14155776",
        ),
        (
            2,
            "provenance model.dfly_layers.0.mlp.down_proj.weight nvfp4-e2m1 model.dfly_layers.0.mlp.down_proj.weight",
            "provenance model.dfly_layers.0.mlp.down_proj.weight nvfp4-e2m1 model.dfly_layers.1.mlp.down_proj.weight",
        ),
        (
            1,
            "hy4_flash rank1 22-41 native",
            "hy4_flash rank1 21-41 native",
        ),
        (
            1,
            "hy4_flash rank1 22-41 native",
            "hy4_flash rank1 22-41 native+w8-head",
        ),
        (
            2,
            "hy4_flash dfly2 0-4 native",
            "hy4_flash dfly2 0-4 native+w8-head",
        ),
    ] {
        assert!(
            matches!(
                validation_error(&changed_manifest(index, old, new)),
                PackageError::InvalidExecutionShape(_) | PackageError::LayoutDTypeMismatch(_)
            ),
            "{old}"
        );
    }
    let (rank0, _) = &PACKAGES[0];
    let embed = rank0
        .lines()
        .find(|l| l.starts_with("host_tensor model.embed_tokens.weight "))
        .unwrap();
    let f: Vec<_> = embed.split_whitespace().collect();
    let misplaced = format!(
        "device_tensor {} {} {} {} 1 0\ndevice_range {} {} {} {} {}",
        f[1], f[2], f[3], f[4], f[1], f[5], f[6], f[7], f[8]
    );
    assert!(matches!(
        validation_error(&changed_manifest(0, embed, &misplaced)),
        PackageError::InvalidExecutionShape(_)
    ));
    let (_, digest) = &PACKAGES[2];
    assert_eq!(digest, DFLY_DIGEST);
    let old_shard = "c7a3843ef61b6e54d9e6315c9ed315143d233927a44355bf4becf7227f84fb51";
    assert!(matches!(
        validation_error(&changed_manifest(2, old_shard, &"0".repeat(64))),
        PackageError::HashMismatch(_)
    ));
}

#[test]
fn external_reference_open_rejects_a_truncated_real_shard() {
    let dir = temp_dir("truncated");
    fs::write(dir.join("model-nonexpert-09.safetensors"), [0; 64]).unwrap();
    let (text, digest) = &PACKAGES[2];
    assert!(matches!(
        ReferencePackage::open(text.as_bytes(), digest, &dir),
        Err(HostTensorError::Package(PackageError::TensorOutOfBounds(_)))
    ));
    fs::remove_dir_all(dir).unwrap();
}

/// CPU integration gate for a caller-supplied package, independent digest, and local HF snapshot.
/// SM80_HY4_PACKAGE is a .qep path, SM80_HY4_MANIFEST_SHA256 is a trusted 64-hex digest, and
/// SM80_HY4_CHECKPOINT is the checkpoint directory. All referenced ranges are checked at open.
#[test]
#[ignore = "requires staged Hy4 weights"]
fn open_staged_hy4_reference() {
    let package = std::env::var("SM80_HY4_PACKAGE").unwrap();
    let digest = std::env::var("SM80_HY4_MANIFEST_SHA256").unwrap();
    let checkpoint = std::env::var("SM80_HY4_CHECKPOINT").unwrap();
    let mapped = MappedFile::open(Path::new(&package)).unwrap();
    let reader = ReferencePackage::open(mapped.bytes(), &digest, Path::new(&checkpoint)).unwrap();
    let m = reader.manifest();
    let smallest = m
        .device_tensors
        .iter()
        .min_by_key(|t| t.ranges[0].byte_length)
        .unwrap();
    let (_, _, _, value) = reader
        .tensor(&smallest.name)
        .expect("verified CPU read")
        .expect("manifest tensor");
    assert_eq!(value.len() as u64, smallest.ranges[0].byte_length);
    println!(
        "{:?}, {} host tensors, {} device ranges, {} inline tensors",
        m.shape,
        m.host_tensors.len(),
        m.device_tensors.len(),
        m.tensors.len()
    );
}
