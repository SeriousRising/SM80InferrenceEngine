use std::collections::{BTreeMap, BTreeSet};

use crate::execution_package::Tolerance;

pub const ENVELOPE_SCALE: f64 = 1.5;

#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub p99: f64,
    pub max: f64,
}

// Decode-only `vllm_envelope` from tools/compare_layer0.py on capture 2026-11-01, revision
// 2026-11-02-TIES. Prefill stays in the report as a diagnostic but never sets native limits.
pub const VLLM_ENVELOPE_2026_11_02: &[(&str, Envelope)] = &[
    (
        "streams",
        Envelope {
            p99: 0.00012038839980959931,
            max: 0.0008529499173164368,
        },
    ),
    (
        "pending_block",
        Envelope {
            p99: 0.0012209476530551913,
            max: 0.007600605487823486,
        },
    ),
    (
        "pending_injection",
        Envelope {
            p99: 0.23182533264160152,
            max: 0.23914718627929688,
        },
    ),
    (
        "conv_history",
        Envelope {
            p99: 0.014189720153808594,
            max: 0.0804290771484375,
        },
    ),
    (
        "recurrent",
        Envelope {
            p99: 8.088350296020508e-05,
            max: 0.0247652530670166,
        },
    ),
    (
        "router_weights",
        Envelope {
            p99: 0.003458368480205536,
            max: 0.0034599602222442627,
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

/// Decode-only chained reference-vs-vLLM envelopes from `--layers 0-3` on capture
/// layers0-3-20261101, revision 2026-11-02-TIES
/// (`.local/captures/compare-range0-3-ties-decode-20261102.json`). Prefill remains diagnostic.
pub const VLLM_ENVELOPE_LAYERS_2026_11_02: &[(u32, &[(&str, Envelope)])] = &[
    (
        1,
        &[
            (
                "streams",
                Envelope {
                    p99: 0.0002322275005280972,
                    max: 0.0027862414717674255,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0004997347109019758,
                    max: 0.001631312072277069,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.1348374938964843,
                    max: 0.145538330078125,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.011332483440637618,
                    max: 0.06534767150878906,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 3.724227601196637e-05,
                    max: 0.001528419554233551,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.003154887184500694,
                    max: 0.0033677220344543457,
                },
            ),
            (
                "ple_conv",
                Envelope {
                    p99: 0.004323944449424744,
                    max: 0.1823711395263672,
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
                    p99: 0.00024190559983253558,
                    max: 0.0028114765882492065,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0009434929117560394,
                    max: 0.003353416919708252,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.20874097824096674,
                    max: 0.217010498046875,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.015866994857788086,
                    max: 0.05546760559082031,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 5.790256895124926e-05,
                    max: 0.0015085041522979736,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.0037648428976535756,
                    max: 0.0047533512115478516,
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
                    p99: 0.0003198822215199472,
                    max: 0.002801336348056793,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.00048658802174031743,
                    max: 0.001195887103676796,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.11230875015258786,
                    max: 0.11777114868164062,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.004591265618801116,
                    max: 0.004791051149368286,
                },
            ),
            (
                "qsa_attention",
                Envelope {
                    p99: 0.0015859747678041464,
                    max: 0.00859743356704712,
                },
            ),
            (
                "kv_key",
                Envelope {
                    p99: 0.0234375,
                    max: 0.046875,
                },
            ),
            (
                "kv_value",
                Envelope {
                    p99: 0.0087890625,
                    max: 0.015625,
                },
            ),
        ],
    ),
];

/// Decode-only isolated reference-vs-vLLM envelopes: each layer fed vLLM's own captured
/// inputs, same capture and revision as the chained table above
/// (`.local/captures/compare-range0-3-ties-decode-20261102.json`, `vllm_envelope_layers.*.isolated`).
pub const VLLM_ENVELOPE_ISOLATED_2026_11_02: &[(u32, &[(&str, Envelope)])] = &[
    (
        1,
        &[
            (
                "streams",
                Envelope {
                    p99: 0.0001201578602194787,
                    max: 0.002460658550262451,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0005159906484186649,
                    max: 0.0012698210775852203,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.15117500305175777,
                    max: 0.15853309631347656,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.006362438201904297,
                    max: 0.05567359924316406,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 2.5438860757276676e-05,
                    max: 0.0010062754154205322,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.0034344477206468575,
                    max: 0.0037119686603546143,
                },
            ),
            (
                "ple_conv",
                Envelope {
                    p99: 0.0037760138511657715,
                    max: 0.1490316390991211,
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
                    p99: 0.00010462176054716125,
                    max: 0.000446908175945282,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.0006764438003301625,
                    max: 0.0029414892196655273,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.1215565109252929,
                    max: 0.13152313232421875,
                },
            ),
            (
                "conv_history",
                Envelope {
                    p99: 0.006309032440185547,
                    max: 0.035843849182128906,
                },
            ),
            (
                "recurrent",
                Envelope {
                    p99: 3.3915823441930124e-05,
                    max: 0.0014594495296478271,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.0030114740133285506,
                    max: 0.0034529268741607666,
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
                    p99: 0.000124700926244259,
                    max: 0.0008133202791213989,
                },
            ),
            (
                "pending_block",
                Envelope {
                    p99: 0.000348726793890819,
                    max: 0.0009293556213378906,
                },
            ),
            (
                "pending_injection",
                Envelope {
                    p99: 0.08957324981689449,
                    max: 0.09630584716796875,
                },
            ),
            (
                "router_weights",
                Envelope {
                    p99: 0.003849194198846815,
                    max: 0.00438334047794342,
                },
            ),
            (
                "qsa_attention",
                Envelope {
                    p99: 0.0010931694507598888,
                    max: 0.004922926425933838,
                },
            ),
            (
                "kv_key",
                Envelope {
                    p99: 0.015625,
                    max: 0.03125,
                },
            ),
            (
                "kv_value",
                Envelope {
                    p99: 0.00390625,
                    max: 0.015625,
                },
            ),
        ],
    ),
];

/// Whether a comparison feeds each layer its own captured inputs (isolated) or the
/// previous layer's outputs (chained). Layer 0 has no predecessor: the modes agree there.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EnvelopeMode {
    Isolated,
    #[default]
    Chained,
}

impl EnvelopeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Isolated => "isolated",
            Self::Chained => "chained",
        }
    }
}

pub const P99_MIN_SAMPLES: usize = 1000;

pub fn envelope(name: &str) -> Option<Envelope> {
    envelope_for(0, name)
}

/// The chained envelope of one output of one layer; None for layers or outputs never measured.
pub fn envelope_for(layer: u32, name: &str) -> Option<Envelope> {
    envelope_for_mode(EnvelopeMode::Chained, layer, name)
}

/// The envelope of one output of one layer under `mode`; layer 0 is mode-independent.
pub fn envelope_for_mode(mode: EnvelopeMode, layer: u32, name: &str) -> Option<Envelope> {
    let layers = match mode {
        EnvelopeMode::Chained => VLLM_ENVELOPE_LAYERS_2026_11_02,
        EnvelopeMode::Isolated => VLLM_ENVELOPE_ISOLATED_2026_11_02,
    };
    let table = if layer == 0 {
        VLLM_ENVELOPE_2026_11_02
    } else {
        layers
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
        self.ulps.push(bf16_ulp(reference).min(bf16_ulp(actual)));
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
        self.envelope_pass_mode(EnvelopeMode::Chained, layer, name)
    }

    pub fn envelope_pass_mode(&self, mode: EnvelopeMode, layer: u32, name: &str) -> bool {
        let Some(envelope) = envelope_for_mode(mode, layer, name) else {
            return false;
        };
        let (_, failed) = self.over_limit(name, ENVELOPE_SCALE * envelope.max);
        self.nonfinite == 0 && failed == 0 && self.p99_within(ENVELOPE_SCALE * envelope.p99)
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

pub const MAX_SELECTION_TIE_SWAPS: usize = 16;

/// Whether two packed QSA selections differ only by a bounded number of swaps inside the
/// NumPy reference's exact cutoff-tie set. The reference, not either native implementation,
/// supplies `tied_blocks`; missing evidence never permits an exception.
pub fn selection_tie(
    actual: &[i32],
    expected: &[i32],
    complete_blocks: usize,
    tied_blocks: Option<&BTreeSet<usize>>,
    ratio: usize,
) -> bool {
    let Some(tied_blocks) = tied_blocks.filter(|blocks| blocks.len() > 1) else {
        return false;
    };
    let parse_row = |row: &[i32]| -> Option<(BTreeMap<usize, u64>, Vec<i32>, usize)> {
        if ratio == 0 || ratio > 64 {
            return None;
        }
        let count = usize::try_from(*row.last()?).ok()?;
        let body = row.get(..row.len().checked_sub(1)?)?;
        let active = body.get(..count)?;
        if body[count..].iter().any(|&v| v != -1) {
            return None;
        }
        let mut block_masks: BTreeMap<usize, u64> = BTreeMap::new();
        let mut tail = Vec::new();
        for &token in active {
            let pos = usize::try_from(token).ok()?;
            let block = pos / ratio;
            if block < complete_blocks {
                let bit = 1u64 << (pos % ratio);
                let mask = block_masks.entry(block).or_insert(0);
                if (*mask & bit) != 0 {
                    // Duplicate token inside a selected complete block.
                    return None;
                }
                *mask |= bit;
            } else {
                tail.push(token);
            }
        }
        Some((block_masks, tail, count))
    };
    let (
        Some((actual_masks, actual_tail, actual_count)),
        Some((expected_masks, expected_tail, expected_count)),
    ) = (parse_row(actual), parse_row(expected))
    else {
        return false;
    };
    let full_mask = if ratio == 64 {
        u64::MAX
    } else {
        (1u64 << ratio) - 1
    };
    let expected_all_full = expected_masks.values().all(|&m| m == full_mask);
    if expected_all_full && !actual_masks.values().all(|&m| m == full_mask) {
        // Real QSA selections emit every token of each complete block; partial blocks fail.
        return false;
    }
    let actual_blocks: BTreeSet<usize> = actual_masks.keys().copied().collect();
    let expected_blocks: BTreeSet<usize> = expected_masks.keys().copied().collect();
    for shared in actual_blocks.intersection(&expected_blocks) {
        if actual_masks[shared] != expected_masks[shared] {
            return false;
        }
    }
    let gained: Vec<_> = actual_blocks
        .difference(&expected_blocks)
        .copied()
        .collect();
    let lost: Vec<_> = expected_blocks
        .difference(&actual_blocks)
        .copied()
        .collect();
    let mut gained_counts: Vec<u32> = gained
        .iter()
        .map(|b| actual_masks[b].count_ones())
        .collect();
    let mut lost_counts: Vec<u32> = lost
        .iter()
        .map(|b| expected_masks[b].count_ones())
        .collect();
    gained_counts.sort_unstable();
    lost_counts.sort_unstable();
    actual_count == expected_count
        && actual_tail == expected_tail
        && !gained.is_empty()
        && gained.len() == lost.len()
        && gained.len() <= MAX_SELECTION_TIE_SWAPS
        && gained_counts == lost_counts
        && gained
            .iter()
            .chain(&lost)
            .all(|block| tied_blocks.contains(block))
}

#[derive(Default)]
pub struct OutputComparisons {
    /// Decoder layer whose envelope gates these outputs.
    pub layer: u32,
    pub values: BTreeMap<String, ErrorStats>,
    pub router_mismatches: usize,
    pub router_tie_exceptions: usize,
    pub router_near_tie_exceptions: usize,
    pub router_rounding_swap_exceptions: usize,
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
            "layer={} router_indices mismatches={} tie_exceptions={} near_tie_exceptions={} rounding_swap_exceptions={} {}",
            self.layer,
            self.router_mismatches,
            self.router_tie_exceptions,
            self.router_near_tie_exceptions,
            self.router_rounding_swap_exceptions,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouterException {
    Tie,
    NearTie,
    RoundingSwap,
}

/// Absolute distance in BF16 representable values after round-to-nearest-even. Signed zeroes
/// coincide and nonfinite inputs have no step distance.
pub fn bf16_steps_between(left: f32, right: f32) -> Option<u32> {
    if !left.is_finite() || !right.is_finite() {
        return None;
    }
    let ordered = |value: f32| {
        let bits = super::e1::f32_to_bf16(value);
        let magnitude = u32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            0x8000 + magnitude
        } else {
            0x8000 - magnitude
        }
    };
    Some(ordered(left).abs_diff(ordered(right)))
}

/// Classify one expert-set difference against the captured row. `actual_logits` is the native row
/// for native gates and the reference row for reference gates. It is required only for the two-step
/// rounding class; the original exact/one-step classes need captured evidence alone.
pub fn router_set_exception(
    actual: &[i32],
    expected: &[i32],
    actual_logits: Option<&[f32]>,
    expected_logits: &[f32],
    top_k: usize,
) -> Option<RouterException> {
    if actual.len() != top_k
        || expected.len() != top_k
        || top_k == 0
        || top_k >= expected_logits.len()
    {
        return None;
    }
    let differing: Vec<i32> = actual
        .iter()
        .filter(|expert| !expected.contains(expert))
        .chain(expected.iter().filter(|expert| !actual.contains(expert)))
        .copied()
        .collect();
    if differing.is_empty()
        || differing
            .iter()
            .any(|&expert| expert < 0 || expert as usize >= expected_logits.len())
    {
        return None;
    }
    let mut ordered = expected_logits.to_vec();
    ordered.sort_by(f32::total_cmp);
    let tenth = ordered[ordered.len() - top_k];
    let eleventh = ordered[ordered.len() - top_k - 1];
    let ulp = bf16_ulp(tenth);
    if f64::from(tenth - eleventh) <= ulp
        && differing
            .iter()
            .all(|&expert| f64::from((expected_logits[expert as usize] - tenth).abs()) <= ulp)
    {
        return Some(if tenth == eleventh {
            RouterException::Tie
        } else {
            RouterException::NearTie
        });
    }
    let actual_logits = actual_logits.filter(|row| row.len() == expected_logits.len())?;
    let cutoff_rounding = bf16_steps_between(tenth, eleventh)? <= 2;
    let row_rounding = actual_logits
        .iter()
        .zip(expected_logits)
        .all(|(&actual, &expected)| matches!(bf16_steps_between(actual, expected), Some(0 | 1)));
    let differing_near_cutoff = differing.iter().all(|&expert| {
        matches!(
            bf16_steps_between(expected_logits[expert as usize], tenth),
            Some(0..=2)
        )
    });
    if !cutoff_rounding || !row_rounding || !differing_near_cutoff {
        return None;
    }
    Some(RouterException::RoundingSwap)
}

/// Returns, per token, whether an expert-set difference is an allowed exception. Its MoE-derived
/// outputs (pending block, router weights) are excluded from the gates.
pub fn compare_router_sets(
    actual: &[i32],
    reference: &[i32],
    actual_logits: Option<&[f32]>,
    reference_logits: Option<&[f32]>,
    top_k: usize,
    comparisons: &mut OutputComparisons,
) -> Vec<bool> {
    if top_k == 0 {
        comparisons.router_mismatches += 1;
        return Vec::new();
    }
    let mut exceptions = vec![false; actual.len() / top_k];
    if actual.len() != reference.len() || top_k >= 512 {
        comparisons.router_mismatches += 1;
        return exceptions;
    }
    for token in 0..actual.len() / top_k {
        let actual_ids = &actual[token * top_k..(token + 1) * top_k];
        let reference_ids = &reference[token * top_k..(token + 1) * top_k];
        let actual_row =
            actual_logits.and_then(|logits| logits.get(token * 512..(token + 1) * 512));
        let exception = reference_logits
            .and_then(|logits| logits.get(token * 512..(token + 1) * 512))
            .and_then(|reference_row| {
                router_set_exception(actual_ids, reference_ids, actual_row, reference_row, top_k)
            });
        match exception {
            Some(RouterException::Tie) => comparisons.router_tie_exceptions += 1,
            Some(RouterException::NearTie) => comparisons.router_near_tie_exceptions += 1,
            Some(RouterException::RoundingSwap) => {
                comparisons.router_rounding_swap_exceptions += 1;
            }
            None if actual_ids
                .iter()
                .all(|expert| reference_ids.contains(expert))
                && reference_ids
                    .iter()
                    .all(|expert| actual_ids.contains(expert)) =>
            {
                continue;
            }
            None => {
                comparisons.router_mismatches += 1;
                continue;
            }
        }
        exceptions[token] = true;
    }
    exceptions
}

/// (actual, expected) weights for experts selected on both sides, aligned by expert ID.
pub fn shared_router_weights(
    ids: &[i32],
    weights: &[f32],
    expected_ids: &[i32],
    expected_weights: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    ids.iter()
        .zip(weights)
        .filter_map(|(expert, &weight)| {
            expected_ids
                .iter()
                .position(|candidate| candidate == expert)
                .map(|index| (weight, expected_weights[index]))
        })
        .unzip()
}

/// Per (layer position, request): the first upstream exception as `(layer, token)`.
pub type UpstreamExceptions = Vec<Vec<Option<(u32, usize)>>>;

/// First native router tie/near-tie/rounding-swap exception upstream of each (layer position, request):
/// `exceptions[position][request]` is that layer's per-token exception flags. Result entry
/// `(layer, token)` means the chained comparison at that position for that request is a
/// drift report only; the exception's own layer is still gated. Layer 0 is never skipped.
pub fn upstream_exceptions(exceptions: &[Vec<Vec<bool>>], layers: &[u32]) -> UpstreamExceptions {
    exceptions
        .iter()
        .enumerate()
        .map(|(position, requests)| {
            requests
                .iter()
                .enumerate()
                .map(|(request, _)| {
                    (0..position).find_map(|earlier| {
                        exceptions[earlier][request]
                            .iter()
                            .position(|flag| *flag)
                            .map(|token| (layers[earlier], token))
                    })
                })
                .collect()
        })
        .collect()
}

pub fn verdict(passed: bool) -> &'static str {
    if passed { "PASS" } else { "FAIL" }
}

#[cfg(test)]
mod selection_tests {
    use std::collections::BTreeSet;

    use super::{MAX_SELECTION_TIE_SWAPS, selection_tie};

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
    fn only_reference_cutoff_ties_may_swap_and_swaps_are_capped() {
        let expected = row(&[0, 1, 2], &[20, 21], 20);
        let tied = BTreeSet::from([1, 3]);
        assert!(selection_tie(
            &row(&[0, 2, 3], &[20, 21], 20),
            &expected,
            5,
            Some(&tied),
            4
        ));
        for actual in [
            row(&[0, 2, 4], &[20, 21], 20),
            row(&[1, 2, 3], &[20, 21], 20),
            row(&[0, 2, 3], &[20], 20),
            row(&[0, 2], &[20, 21], 20),
            expected.clone(),
        ] {
            assert!(!selection_tie(&actual, &expected, 5, Some(&tied), 4));
        }
        assert!(!selection_tie(
            &row(&[0, 2, 3], &[20, 21], 20),
            &expected,
            5,
            None,
            4
        ));

        let count = MAX_SELECTION_TIE_SWAPS + 1;
        let expected_blocks: Vec<i32> = (0..count as i32).collect();
        let actual_blocks: Vec<i32> = (count as i32..2 * count as i32).collect();
        let tied: BTreeSet<usize> = (0..2 * count).collect();
        assert!(!selection_tie(
            &row(&actual_blocks, &[], 4 * 2 * count + 1),
            &row(&expected_blocks, &[], 4 * 2 * count + 1),
            2 * count,
            Some(&tied),
            4
        ));

        // Duplicate / incomplete block tokens must NEVER be excused as a cutoff tie (Astra B16).
        let mut dup_block = row(&[0, 2, 3], &[20, 21], 20);
        dup_block[9] = 12; // duplicate token 12 inside block 3 instead of 13
        assert!(!selection_tie(&dup_block, &expected, 5, Some(&tied), 4));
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
        let actual: Vec<i32> = (0..10).collect();
        let mut reference = actual.clone();
        reference[0] = 10;
        let mut logits = vec![2.0; 512];
        compare_router_sets(
            &actual,
            &reference,
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
        assert_eq!(comparisons.router_mismatches, 0);
        assert_eq!(comparisons.router_tie_exceptions, 1);
        for (expert, logit) in logits.iter_mut().take(11).enumerate() {
            *logit = expert as f32;
        }
        compare_router_sets(
            &actual,
            &reference,
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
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

        let mut below_power = ErrorStats::default();
        below_power.record(15.9375, 16.0, tolerance);
        assert_eq!(below_power.over_limit("conv_history", 0.0), (1, 0));
        assert!(below_power.envelope_pass(0, "streams"));
        below_power.record(15.875, 16.0, tolerance);
        assert_eq!(below_power.over_limit("conv_history", 0.0), (1, 1));
        assert!(!below_power.envelope_pass(0, "streams"));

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
    fn router_allows_only_near_tie_differences_and_aligns_weights_by_expert() {
        let actual: Vec<i32> = (0..10).collect();
        let mut reference = actual.clone();
        reference[0] = 10;
        let mut comparisons = OutputComparisons::default();
        let mut logits = vec![0.0; 512];
        for (expert, logit) in logits.iter_mut().take(10).enumerate() {
            *logit = 3.0 + expert as f32;
        }
        logits[10] = 3.0 - 0.015625;
        compare_router_sets(
            &actual,
            &reference,
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
        assert_eq!(comparisons.router_near_tie_exceptions, 1);
        assert_eq!(comparisons.router_tie_exceptions, 0);
        assert_eq!(comparisons.router_mismatches, 0);

        logits[10] = 3.0 - 0.03125;
        compare_router_sets(
            &actual,
            &reference,
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
        assert_eq!(comparisons.router_mismatches, 1);
        logits[10] = 3.0 - 0.015625;
        logits[0] = 4.5;
        compare_router_sets(
            &actual,
            &reference,
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
        assert_eq!(comparisons.router_mismatches, 2);
        compare_router_sets(&actual, &reference, None, None, 10, &mut comparisons);
        assert_eq!(comparisons.router_mismatches, 3);
        let excluded = compare_router_sets(
            &actual,
            &reference[..9],
            None,
            Some(&logits),
            10,
            &mut comparisons,
        );
        assert_eq!(excluded, [false]);
        assert_eq!(comparisons.router_mismatches, 4);

        let (weights, expected) =
            shared_router_weights(&[2, 1], &[0.2, 0.1], &[1, 2], &[10.0, 20.0]);
        assert_eq!(weights, [0.2, 0.1]);
        assert_eq!(expected, [20.0, 10.0]);
    }

    #[test]
    fn rounding_swap_accepts_layer36_and_rejects_each_wider_difference() {
        let expected: Vec<i32> = (0..10).collect();
        let mut actual = expected.clone();
        actual[0] = 10;
        let mut captured = vec![-20.0; 512];
        captured[..10].fill(-5.0);
        captured[10] = -5.0625;
        let mut native = captured.clone();
        native[0] = -5.03125;
        native[10] = -5.03125;

        assert_eq!(
            router_set_exception(&actual, &expected, Some(&native), &captured, 10),
            Some(RouterException::RoundingSwap)
        );
        let mut comparisons = OutputComparisons::default();
        let excluded = compare_router_sets(
            &actual,
            &expected,
            Some(&native),
            Some(&captured),
            10,
            &mut comparisons,
        );
        assert_eq!(excluded, [true]);
        assert_eq!(comparisons.router_rounding_swap_exceptions, 1);
        assert_eq!(comparisons.router_near_tie_exceptions, 0);
        assert_eq!(comparisons.router_mismatches, 0);

        let mut three_step = captured.clone();
        three_step[10] = -5.09375;
        let mut three_step_native = native.clone();
        three_step_native[10] = -5.0625;
        assert_eq!(
            router_set_exception(
                &actual,
                &expected,
                Some(&three_step_native),
                &three_step,
                10
            ),
            None
        );

        let mut two_step_native = native.clone();
        two_step_native[10] = -5.125;
        assert_eq!(
            router_set_exception(&actual, &expected, Some(&two_step_native), &captured, 10),
            None
        );

        let mut row_outlier = native.clone();
        row_outlier[400] = 0.0;
        assert_eq!(
            router_set_exception(&actual, &expected, Some(&row_outlier), &captured, 10),
            None
        );

        let far_actual: Vec<i32> = (1..10).chain([11]).collect();
        let mut far_below = captured.clone();
        far_below[11] = -6.0;
        assert_eq!(
            router_set_exception(&far_actual, &expected, Some(&far_below), &far_below, 10),
            None
        );
    }

    #[test]
    fn isolated_envelopes_cover_layers_1_to_3_and_layer_0_is_mode_independent() {
        for (layer, names) in [
            (
                1,
                &[
                    "streams",
                    "pending_block",
                    "pending_injection",
                    "conv_history",
                    "recurrent",
                    "router_weights",
                    "ple_conv",
                ][..],
            ),
            (
                2,
                &[
                    "streams",
                    "pending_block",
                    "pending_injection",
                    "conv_history",
                    "recurrent",
                    "router_weights",
                ][..],
            ),
            (
                3,
                &[
                    "streams",
                    "pending_block",
                    "pending_injection",
                    "router_weights",
                    "qsa_attention",
                    "kv_key",
                    "kv_value",
                ][..],
            ),
        ] {
            for name in names {
                let isolated = envelope_for_mode(EnvelopeMode::Isolated, layer, name)
                    .unwrap_or_else(|| panic!("isolated layer {layer} {name}"));
                assert!(isolated.p99 > 0.0 && isolated.max >= isolated.p99);
            }
        }
        // Measured decode values (compare-range0-3-ties-decode-20261102.json).
        let conv2 = envelope_for_mode(EnvelopeMode::Isolated, 2, "conv_history").unwrap();
        assert_eq!(
            (conv2.p99, conv2.max),
            (0.006309032440185547, 0.035843849182128906)
        );
        let key3 = envelope_for_mode(EnvelopeMode::Isolated, 3, "kv_key").unwrap();
        assert_eq!((key3.p99, key3.max), (0.015625, 0.03125));
        for name in ["streams", "recurrent", "router_weights"] {
            let chained = envelope_for(0, name).unwrap();
            let isolated = envelope_for_mode(EnvelopeMode::Isolated, 0, name).unwrap();
            assert_eq!((chained.p99, chained.max), (isolated.p99, isolated.max));
        }
        assert!(envelope_for_mode(EnvelopeMode::Isolated, 4, "streams").is_none());
    }

    #[test]
    fn upstream_skip_names_the_first_exception_and_gates_its_own_layer() {
        let layers = [0, 1, 2, 3];
        let exceptions = vec![
            vec![vec![false, false], vec![false, false]],
            vec![vec![false, true], vec![false, false]],
            vec![vec![true, false], vec![false, false]],
            vec![vec![false, false], vec![false, false]],
        ];
        let upstream = upstream_exceptions(&exceptions, &layers);
        assert_eq!(upstream[0], [None, None]);
        assert_eq!(upstream[1], [None, None]);
        assert_eq!(upstream[2], [Some((1, 1)), None]);
        assert_eq!(upstream[3], [Some((1, 1)), None]);
        let clean = vec![vec![vec![false]]; 4];
        assert!(
            upstream_exceptions(&clean, &layers)
                .iter()
                .flatten()
                .all(Option::is_none)
        );
    }
}
