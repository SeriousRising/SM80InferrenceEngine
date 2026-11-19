//! Measure host sampling and MTP acceptance for five verification rows.
//! Write per-round results separately so two revisions can compare every draw.

use sm80_runtime::executor::mtp::{Accepted, greedy_accept};
use sm80_runtime::executor::sample::{Proposal, SlotSampler, TOP_K_MAX, draft};
use sm80_runtime::serve::MODEL_CARD_THINKING;
use std::error::Error;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const ROWS: usize = 5;
const BATCH: usize = 64;
const PROMPT: u64 = 256;
const RECORD: usize = (ROWS * 3 + 1) * 4;

struct Fixture {
    logits: Vec<f32>,
    ids: Vec<i32>,
    argmax: [i32; ROWS],
    inputs: [i64; ROWS],
    drafts: [i32; ROWS - 1],
    proposals: Vec<Proposal>,
}

fn fixture(seed: usize, at: u64) -> Fixture {
    let sampling = MODEL_CARD_THINKING;
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut argmax = [0; ROWS];
    let mut inputs = [seed as i64 % 128; ROWS];
    let mut proposals = Vec::new();
    for row in 0..ROWS {
        let offset = (seed * 117 + row * 17) as i32 % 4096;
        let row_ids = std::array::from_fn::<_, TOP_K_MAX, _>(|i| (offset + i as i32 * 137) % 8192);
        let row_logits = std::array::from_fn::<_, TOP_K_MAX, _>(|i| {
            let scale = (14 + (seed + row) % 14) as f32 / 100.0;
            7.0 - i as f32 * scale
                - if seed.is_multiple_of(8) && i > 0 {
                    10.0
                } else {
                    0.0
                }
        });
        argmax[row] = row_ids[0];
        logits.extend(row_logits);
        ids.extend(row_ids);
        if row < ROWS - 1 {
            let mut draft_ids = row_ids;
            // A varying amount of agreement with the target head.
            if !seed.is_multiple_of(8) {
                draft_ids.rotate_left((seed + row * 3) % 12);
            }
            let proposal = draft(&row_logits, &draft_ids, &sampling, at + row as u64 + 1).unwrap();
            inputs[row + 1] = i64::from(proposal.token);
            proposals.push(proposal);
        }
    }
    let drafts = std::array::from_fn(|i| inputs[i + 1] as i32);
    Fixture {
        logits,
        ids,
        argmax,
        inputs,
        drafts,
        proposals,
    }
}

fn draw(sampler: &SlotSampler, fixture: &Fixture, at: u64) -> Vec<i32> {
    sampler.rows(
        &fixture.logits,
        &fixture.ids,
        &fixture.argmax,
        &fixture.inputs,
        at,
        0,
    )
}

fn round(sampler: &mut SlotSampler, fixture: &Fixture, at: u64) -> (Vec<i32>, Accepted) {
    let targets = draw(sampler, fixture, at);
    let accepted = greedy_accept(&fixture.drafts, &targets).unwrap();
    sampler.commit(&fixture.inputs[..=accepted.count], at);
    (targets, accepted)
}

fn write_record(
    trace: &mut impl Write,
    fixture: &Fixture,
    targets: &[i32],
    accepted: &Accepted,
) -> std::io::Result<()> {
    let mut record = [0; RECORD];
    let committed = fixture.inputs[..=accepted.count]
        .iter()
        .map(|id| *id as i32);
    let values = std::iter::once(accepted.count as i32)
        .chain(targets.iter().copied())
        .chain(
            accepted
                .emitted
                .iter()
                .copied()
                .chain(std::iter::repeat(-1))
                .take(ROWS),
        )
        .chain(committed.chain(std::iter::repeat(-1)).take(ROWS));
    for (bytes, value) in record.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    trace.write_all(&record)
}

fn run_case(
    dest: &Path,
    batches: usize,
    history_len: usize,
    penalties: bool,
    proposals: bool,
) -> Result<(), Box<dyn Error>> {
    let case = format!(
        "h{history_len}-pen{}-prop{}",
        u8::from(penalties),
        u8::from(proposals)
    );
    let at = PROMPT + history_len as u64;
    let history: Vec<i64> = (0..history_len)
        .map(|i| ((i * 811 + 43) % 8192) as i64)
        .collect();
    let sampling = if penalties {
        sm80_runtime::executor::sample::Sampling {
            repetition_penalty: 1.1,
            presence_penalty: 0.5,
            frequency_penalty: -0.25,
            ..MODEL_CARD_THINKING
        }
    } else {
        MODEL_CARD_THINKING
    };
    let new_start = Instant::now();
    let mut snapshot = SlotSampler::new(sampling, PROMPT);
    snapshot.commit(&history, PROMPT);
    let history_setup = new_start.elapsed();

    let fixtures: Vec<_> = (0..BATCH).map(|seed| fixture(seed, at)).collect();
    let mut trace =
        BufWriter::with_capacity(256 * 1024, File::create(dest.join(format!("{case}.bin")))?);
    let mut slots = Vec::with_capacity(BATCH);
    let mut results = Vec::with_capacity(BATCH);
    let mut setup = Duration::ZERO;
    let mut timed = Duration::ZERO;
    let mut accept_histogram = [0usize; ROWS];

    for batch in 0..(batches + 32) {
        let measured = batch >= 32;
        let start = Instant::now();
        slots.extend((0..BATCH).map(|i| {
            let mut sampler = snapshot.clone();
            if proposals {
                sampler.set_proposals(fixtures[(i + batch) % BATCH].proposals.clone());
            }
            sampler
        }));
        let setup_elapsed = start.elapsed();

        let start = Instant::now();
        for (i, sampler) in slots.iter_mut().enumerate() {
            let fixture = &fixtures[(i + batch) % BATCH];
            results.push(black_box(round(sampler, fixture, at)));
        }
        let elapsed = start.elapsed();

        if measured {
            timed += elapsed;
            setup += setup_elapsed;
            for (i, (targets, accepted)) in results.iter().enumerate() {
                accept_histogram[accepted.count] += 1;
                write_record(
                    &mut trace,
                    &fixtures[(i + batch) % BATCH],
                    targets,
                    accepted,
                )?;
            }
        }
        slots.clear();
        results.clear();
    }
    trace.flush()?;
    let rounds = batches * BATCH;
    assert_eq!(accept_histogram.iter().sum::<usize>(), rounds);
    assert!(accept_histogram[0] > 0 && accept_histogram[0] < rounds);
    let accepted: usize = accept_histogram
        .iter()
        .enumerate()
        .map(|(k, v)| k * v)
        .sum();
    println!(
        "{case}\t{rounds}\t{:.6}\t{:.6}\t{:.3}\t{accepted}\t{}\t{}\t{:?}\t0",
        timed.as_secs_f64() * 1e6 / rounds as f64,
        setup.as_secs_f64() * 1e6 / rounds as f64,
        history_setup.as_secs_f64() * 1e6,
        rounds + accepted,
        rounds * ROWS,
        accept_histogram,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "bench-slot-sampler --execute NEW_OUTPUT_DIR BATCHES";
    match args.next().as_deref() {
        None | Some("--help") => {
            println!("Dry run. {usage}");
            return Ok(());
        }
        Some("--execute") => {}
        _ => return Err(usage.into()),
    }
    let dest = args.next().ok_or(usage)?;
    let dest = Path::new(&dest);
    let batches: usize = args.next().ok_or(usage)?.parse()?;
    if batches == 0 || args.next().is_some() {
        return Err(usage.into());
    }
    std::fs::create_dir(dest)?;
    println!(
        "case\trounds\tus_per_round\tsetup_us_per_round\thistory_setup_us\taccepted_drafts\tcommitted_tokens\ttarget_draws\taccept_histogram\terrors"
    );
    eprintln!("slot_stack_bytes={}", std::mem::size_of::<SlotSampler>());
    for history in [32, 24_000] {
        for penalties in [false, true] {
            for proposals in [false, true] {
                run_case(dest, batches, history, penalties, proposals)?;
            }
        }
    }
    Ok(())
}
