use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{Value, json};

use super::{MAX_STEP_TOKENS, StepTiming};

pub(crate) const POSITIONS: [usize; 8] = [7920, 8000, 63920, 64000, 95920, 96000, 179920, 180000];

pub(super) struct LaneTiming {
    origin: Instant,
    start_ms: f64,
    end_ms: f64,
    pub(super) commit_ms: f64,
    pub(super) draft_glue_ms: Option<f64>,
    pub(super) step: StepTiming,
}

impl LaneTiming {
    pub(super) fn new(origin: Instant) -> Self {
        Self {
            origin,
            start_ms: elapsed_ms(origin),
            end_ms: 0.0,
            commit_ms: 0.0,
            draft_glue_ms: None,
            step: StepTiming::default(),
        }
    }

    pub(super) fn finish(&mut self, step: StepTiming) {
        self.step = step;
        self.end_ms = elapsed_ms(self.origin);
    }

    pub(super) fn record(
        &self,
        stage: &str,
        rank: u32,
        device: i32,
        position: usize,
        layers: &[u32],
    ) -> Value {
        let step = &self.step;
        let mut groups = BTreeMap::<_, BTreeMap<_, (usize, f64)>>::new();
        for kernel in &step.kernels {
            let (calls, seconds) = groups
                .entry((kernel.family, kernel.layer_kind, kernel.name.as_str()))
                .or_default()
                .entry(kernel.layer)
                .or_default();
            *calls += 1;
            *seconds += kernel.gpu_seconds;
        }
        let kernels: Vec<_> = groups
            .into_iter()
            .map(|((family, layer_kind, name), layers)| {
                let calls: usize = layers.values().map(|(count, _)| count).sum();
                let gpu_ms = ms(layers.values().map(|(_, seconds)| seconds).sum());
                let layers: Vec<_> = layers.into_keys().collect();
                json!({
                    "family": family, "name": name, "layer_kind": layer_kind,
                    "layers": layers, "calls": calls, "gpu_ms": gpu_ms,
                })
            })
            .collect();
        let step_gpu_ms = ms(step.gpu_seconds);
        let event_gpu_ms = ms(step.kernels.iter().map(|kernel| kernel.gpu_seconds).sum());
        json!({
            "stage": stage, "rank": rank, "device": device, "position": position,
            "rows": MAX_STEP_TOKENS, "layers": layers,
            "start_ms": self.start_ms, "end_ms": self.end_ms,
            "step_gpu_ms": step_gpu_ms, "event_gpu_ms": event_gpu_ms,
            "step_minus_events_ms": step_gpu_ms - event_gpu_ms,
            "timed_launches": step.kernels.len(), "graph_replay": step.graph.replay,
            "host_ms": {
                "stage_inputs": ms(step.stage_inputs_seconds),
                "stage_embed": ms(step.stage.embed_seconds),
                "stage_ple_prefetch": ms(step.stage.ple_prefetch_seconds),
                "stage_ple_ids": ms(step.ple.ids_seconds),
                "stage_ple_gather": ms(step.ple.gather_seconds),
                "stage_ple_dequant": ms(step.ple.dequant_seconds),
                "stage_ple_upload": ms(step.ple.upload_seconds),
                "stage_qsa": ms(step.stage.qsa_seconds),
                "stage_uploads": ms(step.stage.uploads_seconds),
                "stage_fence": ms(step.stage.fence_seconds),
                "stage_other": ms(step.stage.other_seconds),
                "enqueue_after_stage": ms(step.host_enqueue_seconds - step.stage_inputs_seconds),
                "step_wait": ms(step.wait_seconds),
                "output_download": ms(step.output_download_seconds),
                "argmax_download": ms(step.argmax_download_seconds),
                "payload_download": ms(step.payload_download_seconds),
                "multi_download": ms(step.multi_download_seconds),
                "commit": self.commit_ms,
                "draft_glue": self.draft_glue_ms,
            },
            "kernels": kernels,
        })
    }
}

pub(super) struct Rank1Timing {
    pub(super) origin: Instant,
    pub(super) return_ms: f64,
    pub(super) peer_copy_ms: Option<f64>,
    pub(super) target: Option<LaneTiming>,
    pub(super) drafter: Option<LaneTiming>,
}

impl Rank1Timing {
    pub(super) fn new(origin: Instant) -> Self {
        Self {
            origin,
            return_ms: 0.0,
            peer_copy_ms: None,
            target: None,
            drafter: None,
        }
    }
}

pub(super) fn elapsed_ms(start: Instant) -> f64 {
    ms(start.elapsed().as_secs_f64())
}

pub(super) fn ms(seconds: f64) -> f64 {
    seconds * 1000.0
}
