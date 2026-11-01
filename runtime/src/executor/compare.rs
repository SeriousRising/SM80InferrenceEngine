use std::collections::BTreeMap;

use crate::execution_package::Tolerance;

pub const ENVELOPE_SCALE: f64 = 1.5;

#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub p99: f64,
    pub max: f64,
}

// docs/reference-layer0.md, capture 2026-11-01: greatest per-output p99 and max over all nine steps.
pub const VLLM_ENVELOPE_2026_11_01: &[(&str, Envelope)] = &[
    (
        "streams",
        Envelope {
            p99: 0.00022489780560135955,
            max: 0.00160256028175354,
        },
    ),
    (
        "pending_block",
        Envelope {
            p99: 0.007121767690405254,
            max: 0.04630017280578613,
        },
    ),
    (
        "pending_injection",
        Envelope {
            p99: 0.26145263671874985,
            max: 0.27130889892578125,
        },
    ),
    (
        "conv_history",
        Envelope {
            p99: 0.018169517517089846,
            max: 0.0804290771484375,
        },
    ),
    (
        "recurrent",
        Envelope {
            p99: 0.00019275846891105139,
            max: 0.028310775756835938,
        },
    ),
    (
        "router_weights",
        Envelope {
            p99: 0.0026791304349899282,
            max: 0.0031527280807495117,
        },
    ),
];

pub fn envelope(name: &str) -> Option<Envelope> {
    VLLM_ENVELOPE_2026_11_01
        .iter()
        .find_map(|(candidate, envelope)| (*candidate == name).then_some(*envelope))
}

#[derive(Clone, Debug, Default)]
pub struct ErrorStats {
    errors: Vec<f64>,
    fixed_failures: usize,
    nonfinite: usize,
}

impl ErrorStats {
    pub fn record(&mut self, actual: f32, reference: f32, tolerance: Tolerance) {
        if !actual.is_finite() || !reference.is_finite() {
            self.nonfinite += 1;
            self.fixed_failures += 1;
            self.errors.push(f64::INFINITY);
            return;
        }
        let error = f64::from((actual - reference).abs());
        self.errors.push(error);
        if error > tolerance.absolute + tolerance.relative * f64::from(reference.abs()) {
            self.fixed_failures += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.errors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.errors.is_empty()
    }

    pub fn max(&self) -> f64 {
        self.errors.iter().copied().fold(0.0, f64::max)
    }

    pub fn p50(&self) -> f64 {
        self.percentile(0.50)
    }

    pub fn p99(&self) -> f64 {
        self.percentile(0.99)
    }

    fn percentile(&self, probability: f64) -> f64 {
        if self.errors.is_empty() {
            return 0.0;
        }
        let mut sorted = self.errors.clone();
        sorted.sort_by(f64::total_cmp);
        let position = (sorted.len() - 1) as f64 * probability;
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        sorted[lower] + (position - lower as f64) * (sorted[upper] - sorted[lower])
    }

    pub fn fixed_pass(&self) -> bool {
        self.fixed_failures == 0
    }

    pub fn envelope_pass(&self, name: &str) -> bool {
        let Some(envelope) = envelope(name) else {
            return false;
        };
        self.nonfinite == 0
            && self.p99() <= ENVELOPE_SCALE * envelope.p99
            && self.max() <= ENVELOPE_SCALE * envelope.max
    }

    pub fn print(&self, name: &str) {
        println!(
            "{name} n={} p50={:.9} p99={:.9} max={:.9} fixed={} vllm-envelope={}",
            self.len(),
            self.p50(),
            self.p99(),
            self.max(),
            verdict(self.fixed_pass()),
            verdict(self.envelope_pass(name)),
        );
    }
}

#[derive(Default)]
pub struct OutputComparisons {
    pub values: BTreeMap<String, ErrorStats>,
    pub router_mismatches: usize,
    pub router_tie_exceptions: usize,
    pub position_mismatches: usize,
}

impl OutputComparisons {
    pub fn record(&mut self, name: &str, actual: f32, reference: f32, tolerance: Tolerance) {
        self.values
            .entry(name.to_owned())
            .or_default()
            .record(actual, reference, tolerance);
    }

    pub fn fixed_pass(&self) -> bool {
        self.values.values().all(ErrorStats::fixed_pass)
            && self.router_mismatches == 0
            && self.position_mismatches == 0
    }

    pub fn envelope_pass(&self) -> bool {
        self.values.len() == VLLM_ENVELOPE_2026_11_01.len()
            && self
                .values
                .iter()
                .all(|(name, stats)| stats.envelope_pass(name))
            && self.router_mismatches == 0
            && self.position_mismatches == 0
    }

    pub fn compared_values(&self) -> usize {
        self.values.values().map(ErrorStats::len).sum()
    }

    pub fn maximum_absolute_error(&self) -> f64 {
        self.values
            .values()
            .map(ErrorStats::max)
            .fold(0.0, f64::max)
    }

    pub fn envelope_failures(&self) -> Vec<String> {
        let mut failures = Vec::new();
        for (name, _) in VLLM_ENVELOPE_2026_11_01 {
            if !self.values.contains_key(*name) {
                failures.push(format!("missing comparison output {name}"));
            }
        }
        for (name, stats) in &self.values {
            if !stats.envelope_pass(name) {
                failures.push(format!("{name} failed the vLLM envelope"));
            }
        }
        if self.router_mismatches != 0 {
            failures.push(format!(
                "router expert mismatches: {}",
                self.router_mismatches
            ));
        }
        if self.position_mismatches != 0 {
            failures.push(format!("position mismatches: {}", self.position_mismatches));
        }
        failures
    }

    pub fn print(&self) {
        for (name, stats) in &self.values {
            stats.print(name);
        }
        println!(
            "router_indices mismatches={} tie_exceptions={} {}",
            self.router_mismatches,
            self.router_tie_exceptions,
            verdict(self.router_mismatches == 0),
        );
        println!(
            "positions mismatches={} {}",
            self.position_mismatches,
            verdict(self.position_mismatches == 0),
        );
        println!("fixed-tolerance {}", verdict(self.fixed_pass()));
        println!("vllm-envelope {}", verdict(self.envelope_pass()));
    }
}

pub fn compare_router_sets(
    actual: &[i32],
    reference: &[i32],
    reference_logits: Option<&[f32]>,
    top_k: usize,
    comparisons: &mut OutputComparisons,
) {
    for token in 0..actual.len() / top_k {
        let actual = &actual[token * top_k..(token + 1) * top_k];
        let reference = &reference[token * top_k..(token + 1) * top_k];
        let matches = actual.iter().all(|expert| reference.contains(expert))
            && reference.iter().all(|expert| actual.contains(expert));
        if matches {
            continue;
        }
        let tied = reference_logits.is_some_and(|logits| {
            let mut row = logits[token * 512..(token + 1) * 512].to_vec();
            row.sort_by(f32::total_cmp);
            row[512 - top_k] == row[512 - top_k - 1]
        });
        if tied {
            comparisons.router_tie_exceptions += 1;
        } else {
            comparisons.router_mismatches += 1;
        }
    }
}

pub fn verdict(passed: bool) -> &'static str {
    if passed { "PASS" } else { "FAIL" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_uses_p99_and_max_and_permits_only_cutoff_ties() {
        let tolerance = Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        let mut stats = ErrorStats::default();
        for _ in 0..100 {
            stats.record(0.0, 0.0, tolerance);
        }
        stats.record(0.001, 0.0, tolerance);
        assert!(!stats.fixed_pass());
        assert!(stats.envelope_pass("streams"));

        let mut comparisons = OutputComparisons::default();
        let mut logits = vec![0.0; 512];
        logits[0] = 2.0;
        logits[1] = 2.0;
        compare_router_sets(&[0; 10], &[1; 10], Some(&logits), 10, &mut comparisons);
        assert_eq!(comparisons.router_mismatches, 0);
        assert_eq!(comparisons.router_tie_exceptions, 1);
        for (expert, logit) in logits.iter_mut().take(11).enumerate() {
            *logit = expert as f32;
        }
        compare_router_sets(&[0; 10], &[1; 10], Some(&logits), 10, &mut comparisons);
        assert_eq!(comparisons.router_mismatches, 1);
    }
}
