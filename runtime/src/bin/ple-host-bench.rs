//! CPU benchmark of the PLE host path the executor runs before each step: n-gram ids, row
//! gather from the mapped FP8 table and BF16 dequantization, against the previous per-value
//! path (checked bit-identical every iteration).
//!
//! `ple-host-bench --package P.qep --ple-dir DIR [--iterations N] INPUTS.npz...`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use sm80_runtime::execution_package::ExecutionPackage;
use sm80_runtime::executor::e1::f32_to_bf16;
use sm80_runtime::executor::npz::NpzFile;
use sm80_runtime::host_tensors::HostTensors;
use sm80_runtime::ple::PleHost;

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2] * 1e3
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut package = None;
    let mut ple_dir = None;
    let mut iterations = 200;
    let mut inputs = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--package" => package = arguments.next().map(PathBuf::from),
            "--ple-dir" => ple_dir = arguments.next().map(PathBuf::from),
            "--iterations" => iterations = arguments.next().ok_or("--iterations N")?.parse()?,
            _ => inputs.push(PathBuf::from(argument)),
        }
    }
    let bytes = std::fs::read(package.ok_or("--package is required")?)?;
    let parsed = ExecutionPackage::parse(&bytes)?;
    let started = Instant::now();
    let host = Arc::new(HostTensors::open(
        &parsed.manifest().host_tensors,
        &ple_dir.ok_or("--ple-dir is required")?,
    )?);
    eprintln!(
        "host tables opened in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let package = parsed.validate()?;
    let ple = (0..64)
        .find_map(|layer| PleHost::from_package(&package, Arc::clone(&host), layer).transpose())
        .ok_or("the package has no PLE layer")??;
    for path in inputs {
        let input = NpzFile::read(&path)?;
        let mut requests = Vec::new();
        while let Ok(ids) = input.get(&format!("request_{}_token_ids", requests.len())) {
            let context = input.get(&format!("request_{}_ngram_context", requests.len()))?;
            requests.push((ids.i64()?, context.i64()?));
        }
        let tokens: usize = requests.iter().map(|(ids, _)| ids.len()).sum();
        let embed = ple.hash.heads() * ple.row_bytes();
        let mut fp8 = vec![0u8; tokens * embed];
        let mut bf16 = vec![0u16; tokens * embed];
        let mut old = vec![0u16; tokens * embed];
        let (mut ids_t, mut gather_t, mut dequant_t, mut old_t) = (vec![], vec![], vec![], vec![]);
        for _ in 0..iterations {
            // The executor's path: ids, row gather, BF16 dequant table.
            let started = Instant::now();
            let ids: Vec<i64> = requests
                .iter()
                .flat_map(|(tokens, context)| ple.hash.ids(tokens, context))
                .collect();
            ids_t.push(started.elapsed().as_secs_f64());
            let started = Instant::now();
            ple.gather(&ids, &mut fp8)?;
            gather_t.push(started.elapsed().as_secs_f64());
            let started = Instant::now();
            ple.dequantize(&fp8, &mut bf16);
            dequant_t.push(started.elapsed().as_secs_f64());
            // The path before the dequant table: f32 embeddings, then BF16 rounding per value.
            let started = Instant::now();
            let mut offset = 0;
            for (tokens, context) in &requests {
                let values = ple.embeddings(tokens, context)?;
                for (target, value) in old[offset..offset + values.len()].iter_mut().zip(values) {
                    *target = f32_to_bf16(value);
                }
                offset += tokens.len() * embed;
            }
            old_t.push(started.elapsed().as_secs_f64());
            assert_eq!(
                bf16, old,
                "dequant table must match the per-value path bit for bit"
            );
        }
        println!(
            "{} tokens={tokens} ids_ms={:.4} gather_ms={:.4} dequant_ms={:.4} old_ids_gather_dequant_ms={:.4}",
            path.display(),
            median(&mut ids_t),
            median(&mut gather_t),
            median(&mut dequant_t),
            median(&mut old_t),
        );
    }
    Ok(())
}
