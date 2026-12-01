use super::*;
use crate::cuda::ffi::mock::{self, Operation};
use crate::executor::cuda_pack_test::TempDir;
use crate::hy4_startup::Receipt;
use serde_json::{Value, json};
use std::fs::{self, File};

#[test]
fn resident_upload_with_startup_trace_preserves_driver_calls_and_rejects_bad_sha() {
    let dir = TempDir::new("hy4-startup-upload");
    let path = dir.0.join("weights");
    let bytes = vec![0x37; (4 << 20) + 17];
    fs::write(&path, &bytes).unwrap();
    let source = DeviceRangeSource {
        file: &File::open(&path).unwrap(),
        path: &path,
        offset: 0,
        byte_length: bytes.len(),
        is_device_only_file: false,
    };
    let expected: [u8; 32] = Sha256::digest(&bytes).into();
    let run = |digest| {
        mock::reset();
        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        mock::clear_calls();
        let result = upload::<u8>(&ctx, &stream, &source, digest, "sentinel").map(drop);
        (result, mock::calls())
    };
    let (off, baseline) = run(&expected);
    off.unwrap();
    let receipt_path = dir.0.join("read.jsonl");
    let receipt = Receipt::create(&receipt_path, json!({"mock_driver":true})).unwrap();
    {
        let _scope = receipt.observer.enter("rank0");
        let (on, calls) = run(&expected);
        on.unwrap();
        assert_eq!(baseline, calls);
        assert_eq!(
            calls
                .iter()
                .filter(|&&c| c == Operation::StreamSynchronize)
                .count(),
            2
        );
        assert!(run(&[0u8; 32]).0.unwrap_err().contains("SHA-256 mismatch"));
    }
    receipt.finish("probe", Value::Null).unwrap();
    let raw = fs::read_to_string(receipt_path).unwrap();
    let end: Value = serde_json::from_str(raw.lines().last().unwrap()).unwrap();
    assert_eq!(end["verified_files"][0]["verified_bytes"], bytes.len());
    assert_eq!(end["verified_files"][0]["ranges"], 1);
    assert_eq!(
        end["pinned_h2d"][0],
        json!({"scope":"rank0","bytes_per_copy":17,"copies":2,"submitted_bytes":34})
    );
    assert_eq!(end["pinned_h2d"][1]["submitted_bytes"], 2 * (4 << 20));
}
