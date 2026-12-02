//! Isolated qualification route for the trained DFly2 KV expansion.
use super::*;
use crate::execution_package::sha256;
use serde_json::json;
use std::cell::Cell;

pub(super) const ENTRY: &str = "dfly_kv_b_ordered_v1";
pub(super) const N: usize = HEADS * EXPANDED;
const TILE_ROWS: usize = 4;
const THREADS: u32 = 32;
const GUARD: usize = 32;
const CANARY: u16 = 0x7ac3;
const REPEAT: usize = 8;
const IMAGE: &str = "ca1660ce14089689c9838daa9250aba54883b5792909c891ec0f1ef5393fd9bc";

pub(super) fn eligible([m, n, k]: [usize; 3]) -> bool {
    matches!(m, 7 | 38..=40) && n == N && k == KV_RANK
}

pub(super) struct Candidate<'c> {
    function: Function<'c>,
    pub(super) measure: Cell<bool>,
}

impl<'c> Candidate<'c> {
    pub(super) fn bind(ctx: &'c Context, path: &Path, physical: bool) -> Result<Self, String> {
        let image = std::fs::read(path).map_err(err)?;
        if sha256(&image).hex() != IMAGE {
            return Err("DFly KV projection image differs from its offline pin".into());
        }
        let function = ctx
            .load_module(&image)
            .map_err(err)?
            .get_function(ENTRY)
            .map_err(err)?;
        if physical {
            let attributes = function.launch_attributes().map_err(err)?;
            if attributes != (80, 32, 4608, 0, 60) {
                return Err(format!(
                    "unexpected DFly KV projection resources {attributes:?}"
                ));
            }
        }
        Ok(Self {
            function,
            measure: Cell::new(false),
        })
    }

    pub(super) fn project(
        &self,
        run: &DeviceRun<'_, 'c>,
        layer: &str,
        x: &DeviceBuffer<'c, u16>,
        w: &DeviceBuffer<'c, u16>,
        out: &DeviceBuffer<'c, u16>,
        m: usize,
    ) -> Result<(), String> {
        if x.len() < m * KV_RANK || w.len() != N * KV_RANK || out.len() < m * N {
            return Err("invalid DFly KV projection buffer extents".into());
        }
        let stream = run.stream;
        let launch = |output: KernelArg<'c, '_>| {
            stream
                .launch(
                    &self.function,
                    LaunchConfig::new(
                        [N as u32 / THREADS, m.div_ceil(TILE_ROWS) as u32, 1],
                        [THREADS, 1, 1],
                        0,
                    ),
                    &[x.as_arg(), w.as_arg(), output, (m as u32).into()],
                )
                .map_err(err)
        };
        if self.measure.get() {
            let incumbent = || {
                run.launch(
                    "dfly_ordered_matmul",
                    [N.div_ceil(128) as u32, m as u32, 1],
                    &[
                        x.as_arg(),
                        w.as_arg(),
                        out.as_arg(),
                        (m as i32).into(),
                        (N as i32).into(),
                        (KV_RANK as i32).into(),
                    ],
                )
            };
            let words = m * N;
            let result = run.model.ctx.allocate_pinned::<u16>(words).map_err(err)?;
            incumbent()?;
            stream.copy_to_host_range(out, 0, &result).map_err(err)?;
            let expected = result.as_slice().map_err(err)?.to_vec();

            let guarded = run
                .model
                .ctx
                .allocate::<u16>(words + 2 * GUARD)
                .map_err(err)?;
            let mut initialized = run
                .model
                .ctx
                .allocate_pinned::<u16>(guarded.len())
                .map_err(err)?;
            let init = initialized.as_mut_slice().map_err(err)?;
            init.fill(CANARY);
            for (dst, src) in init[GUARD..GUARD + words].iter_mut().zip(&expected) {
                *dst = !src;
            }
            stream.copy_from_host(&initialized, &guarded).map_err(err)?;
            launch(guarded.as_arg_at(GUARD).map_err(err)?)?;
            let checked = run
                .model
                .ctx
                .allocate_pinned::<u16>(guarded.len())
                .map_err(err)?;
            stream.copy_to_host(&guarded, &checked).map_err(err)?;
            let got = checked.as_slice().map_err(err)?;
            if got[GUARD..GUARD + words] != expected
                || !got[..GUARD]
                    .iter()
                    .chain(&got[GUARD + words..])
                    .all(|&word| word == CANARY)
            {
                return Err(format!(
                    "DFly KV output or canary differs at layer {layer}, M={m}"
                ));
            }
            let mut poisoned = run.model.ctx.allocate_pinned::<u16>(words).map_err(err)?;
            poisoned
                .as_mut_slice()
                .map_err(err)?
                .copy_from_slice(&initialized.as_slice().map_err(err)?[GUARD..GUARD + words]);
            let mut samples = Vec::with_capacity(REPEAT);
            for pair in 0..REPEAT + 2 {
                let mut times = [0f32; 2];
                for side in [pair % 2, 1 - pair % 2] {
                    stream
                        .copy_from_host_range(&poisoned, out, 0)
                        .map_err(err)?;
                    let start = stream.record_event().map_err(err)?;
                    if side == 0 {
                        incumbent()?;
                    } else {
                        launch(out.as_arg())?;
                    }
                    let stop = stream.record_event().map_err(err)?;
                    stop.synchronize().map_err(err)?;
                    times[side] = start.elapsed_time(&stop).map_err(err)?;
                    if !times[side].is_finite() || times[side] <= 0.0 {
                        return Err("missing DFly KV projection CUDA interval".into());
                    }
                    stream.copy_to_host_range(out, 0, &result).map_err(err)?;
                    if result.as_slice().map_err(err)? != expected {
                        return Err(format!(
                            "timed DFly KV projection differs at layer {layer}, M={m}, side={side}"
                        ));
                    }
                }
                if pair >= 2 {
                    samples.push(times);
                }
            }
            println!(
                "DFLY_KV_EVENTS {}",
                json!({
                    "draft_layer": layer.parse::<usize>().map_err(err)?, "m": m, "n": N, "k": KV_RANK,
                    "raw_words": words, "guard_words": 2 * GUARD, "warmup_pairs": 2,
                    "arms": ["incumbent", "candidate"], "pairs_ms": samples,
                    "cubin_sha256": IMAGE,
                })
            );
        }
        launch(out.as_arg())
    }
}
