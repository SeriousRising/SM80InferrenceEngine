use std::collections::BTreeMap;

use crate::execution_package::Tolerance;

pub const ENVELOPE_SCALE: f64 = 1.5;

#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub p99: f64,
    pub max: f64,
}

// `vllm_envelope` from tools/compare_layer0.py on capture 2026-11-01: greatest per-request p99 and max
// over all nine steps, router tie/near-tie tokens excluded from MoE-derived outputs (revision 2026-11-01-ENV).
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
            p99: 0.001161567158997059,
            max: 0.0073767900466918945,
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

// Outputs vLLM stores in BF16 (the capture's float32 values have zero low mantissa halves); router weights and recurrent state are float32.
pub const BF16_OUTPUTS: &[&str] = &[
    "streams",
    "pending_block",
    "pending_injection",
    "conv_history",
    "ple_conv",
    "qsa_attention",
    "kv_key",
    "kv_value",
];

/// Outputs every layer must compare; GDN layers add their state, QSA layers their attention.
const COMMON_OUTPUTS: &[&str] = &[
    "streams",
    "pending_block",
    "pending_injection",
    "router_weights",
];
const GDN_OUTPUTS: &[&str] = &["conv_history", "recurrent"];
const QSA_OUTPUTS: &[&str] = &["qsa_attention"];

/// One BF16 ulp at |value|: 2^(floor(log2|value|) - 7), with zero and subnormals using the subnormal spacing 2^-133.
pub fn bf16_ulp(value: f32) -> f64 {
    let biased = (value.to_bits() >> 23) & 0xff;
    let exponent = i32::try_from(biased).unwrap().max(1) - 127;
    2f64.powi(exponent - 7)
}

/// Chained reference-vs-vLLM envelopes for layers 1 and 2 (each layer fed the reference's own
/// previous-layer output, as native capture and E1 runs are), from
/// `tools/compare_layer0.py --layers 0-2` on capture layers0-3-20261101 (`vllm_envelope_layers`,
/// `.local/captures/compare-range.json`). `ple_conv` is layer 1's PLE short-convolution history.
/// Layer 3 (QSA) comes from `--layers 0-3` (`.local/captures/compare-range0-3.json`): its cache
/// is rebuilt teacher-forced from the capture, so `kv_key`/`kv_value` carry layers 0-2's drift.
pub const VLLM_ENVELOPE_LAYERS_2026_11_01: &[(u32, &[(&str, Envelope)])] = &[
    (
        1,
        &[
            (
                "streams",
                Envelope {
                    p99: 0.0009015227574855184,
                    max: 0.013627886772155762,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0007950876676477492,
                    max: 0.0016245096921920776,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.2599143600463867,
                    max: 0.26819801330566406,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.04588648408651374,
                    max: 0.1448068618774414,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 0.0001121242181397966,
                    max: 0.003684699535369873,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.003496655449271201,
                    max: 0.004376262426376343,
                },
            ),
            (
                "ple_conv",
                Envelope {
                    p99: 0.007485288381576565,
                    max: 0.18322086334228516,
                },
            ),
        ],
    ),
    (
        2,
        &[
            (
                "streams",
                Envelope {
                    p99: 0.0011285993200726816,
                    max: 0.012033343315124512,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0032254119962453866,
                    max: 0.020539283752441406,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.2216567420959472,
                    max: 0.33288097381591797,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.07652318477630615,
                    max: 0.23394161462783813,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 0.0001974920005886827,
                    max: 0.006547987461090088,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.009314121305942525,
                    max: 0.012058854103088379,
                },
            ),
        ],
    ),
    (
        3,
        &[
            (
                "streams",
                Envelope {
                    p99: 0.001934855,
                    max: 0.04447865,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.001232446,
                    max: 0.004352674,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.2484645,
                    max: 0.2755184,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.004511257,
                    max: 0.007956862,
                },
            ),
            (
                "qsa_attention",
                Envelope {
                    p99: 0.004113573,
                    max: 0.04521045,
                },
            ),
            (
                "kv_key",
                Envelope {
                    p99: 0.09367798,
                    max: 0.1875,
                },
            ),
            (
                "kv_value",
                Envelope {
                    p99: 0.03515625,
                    max: 0.1003418,
                },
            ),
        ],
    ),
];

pub const P99_MIN_SAMPLES: usize = 1000;

pub fn envelope(name: &str) -> Option<Envelope> {
    envelope_for(0, name)
}

/// The envelope of one output of one layer; None for layers or outputs never measured.
pub fn envelope_for(layer: u32, name: &str) -> Option<Envelope> {
    let table = if layer == 0 {
        VLLM_ENVELOPE_2026_11_01
    } else {
        VLLM_ENVELOPE_LAYERS_2026_11_01
            .iter()
            .find_map(|(candidate, table)| (*candidate == layer).then_some(*table))?
    };
    table
        .iter()
        .find_map(|(candidate, envelope)| (*candidate == name).then_some(*envelope))
}

#[derive(Clone, Debug, Default)]
pub struct ErrorStats {
    errors: Vec<f64>,
    ulps: Vec<f64>,
    fixed_failures: usize,
    nonfinite: usize,
    pub excluded_tokens: usize,
}

impl ErrorStats {
    pub fn record(&mut self, actual: f32, reference: f32, tolerance: Tolerance) {
        if !actual.is_finite() || !reference.is_finite() {
            self.nonfinite += 1;
            self.fixed_failures += 1;
            self.errors.push(f64::INFINITY);
            self.ulps.push(0.0);
            return;
        }
        let error = f64::from((actual - reference).abs());
        self.errors.push(error);
        self.ulps.push(bf16_ulp(reference));
        if error > tolerance.absolute + tolerance.relative * f64::from(reference.abs()) {
            self.fixed_failures += 1;
        }
    }

    /// Records one token's values; a router-exception token only has to be finite.
    pub fn record_token(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        tolerance: Tolerance,
        excluded: bool,
    ) {
        if !excluded {
            for (&actual, &reference) in actual.iter().zip(reference) {
                self.record(actual, reference, tolerance);
            }
            return;
        }
        self.excluded_tokens += 1;
        for _ in actual
            .iter()
            .chain(reference)
            .filter(|value| !value.is_finite())
        {
            self.record(f32::NAN, 0.0, tolerance);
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

    /// Elements above `limit`, split into (within one BF16 ulp of the expected value, failed).
    /// Only BF16 outputs get the ulp allowance.
    pub fn over_limit(&self, name: &str, limit: f64) -> (usize, usize) {
        let bf16 = BF16_OUTPUTS.contains(&name);
        let mut allowed = 0;
        let mut failed = 0;
        for (&error, &ulp) in self.errors.iter().zip(&self.ulps) {
            if error.is_finite() && error <= limit {
                continue;
            }
            if bf16 && error <= ulp {
                allowed += 1;
            } else {
                failed += 1;
            }
        }
        (allowed, failed)
    }

    /// The p99 gate only applies with at least `P99_MIN_SAMPLES` values: below that, p99 is the max or
    /// next to it, which turns the p99 limit into a tighter second max limit.
    pub fn p99_within(&self, limit: f64) -> bool {
        self.len() < P99_MIN_SAMPLES || self.p99() <= limit
    }

    pub fn envelope_pass(&self, layer: u32, name: &str) -> bool {
        let Some(envelope) = envelope_for(layer, name) else {
            return false;
        };
        self.nonfinite == 0
            && self.p99_within(ENVELOPE_SCALE * envelope.p99)
            && self.max() <= ENVELOPE_SCALE * envelope.max
    }

    pub fn print(&self, layer: u32, name: &str) {
        println!(
            "{name} n={} excluded_tokens={} p50={:.9} p99={:.9} max={:.9} fixed={} vllm-envelope={}",
            self.len(),
            self.excluded_tokens,
            self.p50(),
            self.p99(),
            self.max(),
            verdict(self.fixed_pass()),
            verdict(self.envelope_pass(layer, name)),
        );
    }
}

/// Whether two packed QSA selections (request-relative token indices, -1 padding, trailing count)
/// differ only by blocks tied at the top-k cutoff: the same open-group tail, as many blocks
/// gained as lost, and every differing block's `scores` entry (the indexer score per complete
/// block, from the side that ran the top-k) exactly equal to the lowest selected score. Indexer
/// scores are sums of ReLU'd terms, so exact ties (often 0.0) are likely once there are more
/// blocks than the budget, and vLLM's persistent top-k does not order ties.
pub fn selection_tie(actual: &[i32], expected: &[i32], scores: &[f32], ratio: usize) -> bool {
    let blocks = |row: &[i32]| -> Option<(Vec<usize>, Vec<i32>)> {
        let count = usize::try_from(*row.last()?).ok()?;
        let mut blocks = Vec::new();
        let mut tail = Vec::new();
        for &token in row.get(..count)? {
            let block = usize::try_from(token).ok()? / ratio;
            if block < scores.len() {
                blocks.push(block);
            } else {
                tail.push(token);
            }
        }
        blocks.sort_unstable();
        blocks.dedup();
        Some((blocks, tail))
    };
    let (Some((actual, actual_tail)), Some((expected, expected_tail))) =
        (blocks(actual), blocks(expected))
    else {
        return false;
    };
    let gained: Vec<_> = actual
        .iter()
        .filter(|block| !expected.contains(block))
        .collect();
    let lost: Vec<_> = expected
        .iter()
        .filter(|block| !actual.contains(block))
        .collect();
    let Some(cutoff) = actual
        .iter()
        .map(|&block| scores[block])
        .min_by(f32::total_cmp)
    else {
        return false;
    };
    actual_tail == expected_tail
        && !gained.is_empty()
        && gained.len() == lost.len()
        && gained
            .iter()
            .chain(&lost)
            .all(|&&block| scores[block].to_bits() == cutoff.to_bits())
}

#[derive(Default)]
pub struct OutputComparisons {
    /// Decoder layer whose envelope gates these outputs.
    pub layer: u32,
    pub values: BTreeMap<String, ErrorStats>,
    pub router_mismatches: usize,
    pub router_tie_exceptions: usize,
    pub router_near_tie_exceptions: usize,
    pub position_mismatches: usize,
    /// QSA layers: tokens whose packed top-k selection differs (must be exact).
    pub selection_mismatches: usize,
    /// QSA layers: differing selections whose differing blocks all score exactly the top-k
    /// cutoff ([`selection_tie`]); allowed and counted.
    pub selection_tie_exceptions: usize,
    pub qsa: bool,
}

impl OutputComparisons {
    pub fn record(&mut self, name: &str, actual: f32, reference: f32, tolerance: Tolerance) {
        self.values
            .entry(name.to_owned())
            .or_default()
            .record(actual, reference, tolerance);
    }

    pub fn record_token(
        &mut self,
        name: &str,
        actual: &[f32],
        reference: &[f32],
        tolerance: Tolerance,
        excluded: bool,
    ) {
        self.values
            .entry(name.to_owned())
            .or_default()
            .record_token(actual, reference, tolerance, excluded);
    }

    fn required(&self) -> impl Iterator<Item = &&'static str> {
        let kind = if self.qsa { QSA_OUTPUTS } else { GDN_OUTPUTS };
        COMMON_OUTPUTS.iter().chain(kind)
    }

    fn gates_pass(&self) -> bool {
        self.router_mismatches == 0
            && self.position_mismatches == 0
            && self.selection_mismatches == 0
    }

    pub fn fixed_pass(&self) -> bool {
        self.values.values().all(ErrorStats::fixed_pass) && self.gates_pass()
    }

    pub fn envelope_pass(&self) -> bool {
        self.required().all(|name| self.values.contains_key(*name))
            && self
                .values
                .iter()
                .all(|(name, stats)| stats.envelope_pass(self.layer, name))
            && self.gates_pass()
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
        for name in self.required() {
            if !self.values.contains_key(*name) {
                failures.push(format!("missing comparison output {name}"));
            }
        }
        for (name, stats) in &self.values {
            if !stats.envelope_pass(self.layer, name) {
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
        if self.selection_mismatches != 0 {
            failures.push(format!(
                "QSA selection mismatches: {}",
                self.selection_mismatches
            ));
        }
        failures
    }

    pub fn print(&self) {
        for (name, stats) in &self.values {
            stats.print(self.layer, name);
        }
        println!(
            "router_indices mismatches={} tie_exceptions={} near_tie_exceptions={} {}",
            self.router_mismatches,
            self.router_tie_exceptions,
            self.router_near_tie_exceptions,
            verdict(self.router_mismatches == 0),
        );
        println!(
            "positions mismatches={} {}",
            self.position_mismatches,
            verdict(self.position_mismatches == 0),
        );
        if self.qsa {
            println!(
                "qsa_selection mismatches={} tie_exceptions={} {}",
                self.selection_mismatches,
                self.selection_tie_exceptions,
                verdict(self.selection_mismatches == 0),
            );
        }
        println!("fixed-tolerance {}", verdict(self.fixed_pass()));
        println!("vllm-envelope {}", verdict(self.envelope_pass()));
    }
}

/// A set mismatch is allowed when the expected logits' 10th/11th gap is at most one BF16 ulp of the
/// 10th logit: an exact tie, or a near-tie that BF16 logit rounding can flip. Anything else fails.
/// Returns, per token, whether it is such an allowed exception; its MoE-derived outputs
/// (pending block, router weights) then follow a different expert set and are excluded from the
/// element gates.
pub fn compare_router_sets(
    actual: &[i32],
    reference: &[i32],
    reference_logits: Option<&[f32]>,
    top_k: usize,
    comparisons: &mut OutputComparisons,
) -> Vec<bool> {
    let mut exceptions = vec![false; actual.len() / top_k];
    for token in 0..actual.len() / top_k {
        let actual = &actual[token * top_k..(token + 1) * top_k];
        let reference = &reference[token * top_k..(token + 1) * top_k];
        let matches = actual.iter().all(|expert| reference.contains(expert))
            && reference.iter().all(|expert| actual.contains(expert));
        if matches {
            continue;
        }
        let cutoff = reference_logits.map(|logits| {
            let mut row = logits[token * 512..(token + 1) * 512].to_vec();
            row.sort_by(f32::total_cmp);
            (row[512 - top_k], row[512 - top_k - 1])
        });
        match cutoff {
            Some((tenth, eleventh)) if tenth == eleventh => comparisons.router_tie_exceptions += 1,
            Some((tenth, eleventh)) if f64::from(tenth - eleventh) <= bf16_ulp(tenth) => {
                comparisons.router_near_tie_exceptions += 1;
            }
            _ => {
                comparisons.router_mismatches += 1;
                continue;
            }
        }
        exceptions[token] = true;
    }
    exceptions
}

pub fn verdict(passed: bool) -> &'static str {
    if passed { "PASS" } else { "FAIL" }
}

#[cfg(test)]
mod selection_tests {
    use super::selection_tie;

    /// Packed row of `blocks` (4 tokens each) plus the open tail, padded to `width`.
    fn row(blocks: &[i32], tail: &[i32], width: usize) -> Vec<i32> {
        let mut tokens: Vec<i32> = blocks
            .iter()
            .flat_map(|block| (0..4).map(move |offset| block * 4 + offset))
            .chain(tail.iter().copied())
            .collect();
        let count = tokens.len() as i32;
        tokens.resize(width - 1, -1);
        tokens.push(count);
        tokens
    }

    #[test]
    fn only_blocks_tied_at_the_cutoff_may_swap() {
        // Five complete blocks, budget three: block 1 and 3 tie at the cutoff score 0.0.
        let scores = [5.0, 0.0, 4.0, 0.0, -0.0];
        let expected = row(&[0, 1, 2], &[20, 21], 20);
        assert!(selection_tie(
            &row(&[0, 2, 3], &[20, 21], 20),
            &expected,
            &scores,
            4
        ));
        // -0.0 is not bitwise 0.0, a higher block is not at the cutoff, tails must match.
        assert!(!selection_tie(
            &row(&[0, 2, 4], &[20, 21], 20),
            &expected,
            &scores,
            4
        ));
        assert!(!selection_tie(
            &row(&[1, 2, 3], &[20, 21], 20),
            &expected,
            &scores,
            4
        ));
        assert!(!selection_tie(
            &row(&[0, 2, 3], &[20], 20),
            &expected,
            &scores,
            4
        ));
        // Identical rows are not a tie exception, and a dropped block is not a swap.
        assert!(!selection_tie(&expected, &expected, &scores, 4));
        assert!(!selection_tie(
            &row(&[0, 2], &[20, 21], 20),
            &expected,
            &scores,
            4
        ));
        assert!(!selection_tie(
            &row(&[0, 2, 3], &[20, 21], 20),
            &expected,
            &[],
            4
        ));
    }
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
        assert!(stats.envelope_pass(0, "streams"));
        assert!(!stats.envelope_pass(4, "streams"));
        assert!(envelope_for(1, "ple_conv").is_some());
        assert!(envelope_for(0, "ple_conv").is_none());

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

    #[test]
    fn p99_gate_skips_small_samples() {
        let tolerance = Tolerance {
            absolute: 1.0,
            relative: 0.0,
        };
        let mut small = ErrorStats::default();
        for _ in 0..40 {
            small.record(0.5, 0.0, tolerance);
        }
        assert!(small.p99_within(0.1));
        let mut large = ErrorStats::default();
        for _ in 0..P99_MIN_SAMPLES {
            large.record(0.5, 0.0, tolerance);
        }
        assert!(!large.p99_within(0.1));
        assert!(large.p99_within(0.5));
    }

    #[test]
    fn bf16_ulp_follows_the_binade_and_floors_at_subnormal_spacing() {
        assert_eq!(bf16_ulp(16.0), 0.125);
        assert_eq!(bf16_ulp(-31.9), 0.125);
        assert_eq!(bf16_ulp(1.5), 0.0078125);
        assert_eq!(bf16_ulp(0.0), 2f64.powi(-133));
        assert_eq!(bf16_ulp(-0.0), 2f64.powi(-133));
        assert_eq!(bf16_ulp(f32::MIN_POSITIVE / 4.0), 2f64.powi(-133));
        assert_eq!(bf16_ulp(f32::MIN_POSITIVE), 2f64.powi(-133));
    }

    #[test]
    fn bf16_outputs_pass_within_one_ulp_above_the_limit_and_fail_beyond() {
        let tolerance = Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        let mut stats = ErrorStats::default();
        stats.record(16.125, 16.0, tolerance);
        assert_eq!(stats.over_limit("conv_history", 0.1), (1, 0));
        assert_eq!(stats.over_limit("recurrent", 0.1), (0, 1));
        stats.record(16.25, 16.0, tolerance);
        assert_eq!(stats.over_limit("conv_history", 0.1), (1, 1));

        let mut zeros = ErrorStats::default();
        zeros.record(0.0, 0.0, tolerance);
        zeros.record(1e-30, 0.0, tolerance);
        assert_eq!(zeros.over_limit("streams", 0.0), (0, 1));
        assert_eq!(zeros.over_limit("streams", 1e-29), (0, 0));

        let mut nonfinite = ErrorStats::default();
        nonfinite.record(f32::NAN, 1.0, tolerance);
        assert_eq!(nonfinite.over_limit("streams", f64::INFINITY), (0, 1));
    }

    #[test]
    fn router_allows_bf16_near_ties_and_fails_real_mismatches() {
        let mut comparisons = OutputComparisons::default();
        let mut logits = vec![0.0; 512];
        for (expert, logit) in logits.iter_mut().take(10).enumerate() {
            *logit = 3.0 + expert as f32;
        }
        logits[10] = 3.0 - 0.015625;
        compare_router_sets(&[0; 10], &[1; 10], Some(&logits), 10, &mut comparisons);
        assert_eq!(comparisons.router_near_tie_exceptions, 1);
        assert_eq!(comparisons.router_tie_exceptions, 0);
        assert_eq!(comparisons.router_mismatches, 0);

        logits[10] = 3.0 - 0.03125;
        compare_router_sets(&[0; 10], &[1; 10], Some(&logits), 10, &mut comparisons);
        assert_eq!(comparisons.router_mismatches, 1);
        compare_router_sets(&[0; 10], &[1; 10], None, 10, &mut comparisons);
        assert_eq!(comparisons.router_mismatches, 2);
    }
}
