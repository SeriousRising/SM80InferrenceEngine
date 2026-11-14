//! Host sampler for the batched serving path (docs/sampling.md): one
//! token from the `lm_topk` candidates of a head row.

use std::collections::HashMap;

/// Candidates `lm_topk` writes per head row (its `CANDIDATES`). `top_k`
/// is clamped to it, and penalties reorder only these candidates.
pub const TOP_K_MAX: usize = 64;

/// One request's sampling parameters, fixed for its whole reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 decodes greedily: the device argmax, with no other field read.
    pub temperature: f32,
    /// Candidates kept after the penalties, `1..=TOP_K_MAX`.
    pub top_k: u32,
    pub top_p: f32,
    /// 1 is off.
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: TOP_K_MAX as u32,
        top_p: 1.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0,
    };

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The uniform draw in `[0, 1)` for the token at absolute `position` of a
/// sequence (prompt tokens included): splitmix64 output number `position`
/// of the stream `seed` names. A function of the two only, so batching,
/// draft alignment and prefix-cache hits cannot change a reply.
pub fn uniform(seed: u64, position: u64) -> f64 {
    let state =
        mix(seed).wrapping_add(position.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (mix(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// The token at absolute `position`, drawn from one head row. `logits`
/// and `ids` are the row's candidates in `lm_topk` order, `argmax` is the
/// device argmax of the row, and `count(id)` is how often the reply so
/// far contains `id`.
///
/// Order: repetition penalty (divide a positive logit, multiply a
/// negative one), presence and frequency penalties, temperature, top-k,
/// top-p (the shortest descending prefix whose mass reaches `top_p`),
/// then an inverse-CDF draw. A greedy request, and a row whose largest
/// logit is not finite (a NaN row, or nothing but infinities), takes
/// `argmax`, which is what greedy decoding emits for it.
pub fn sample(
    logits: &[f32],
    ids: &[i32],
    argmax: i32,
    sampling: &Sampling,
    position: u64,
    count: impl Fn(i32) -> u32,
) -> i32 {
    if sampling.is_greedy() || !logits.first().is_some_and(|top| top.is_finite()) {
        return argmax;
    }
    let mut scored: Vec<(f64, i32)> = logits
        .iter()
        .zip(ids)
        .map(|(&logit, &id)| {
            let seen = count(id);
            let mut logit = f64::from(logit);
            if seen > 0 {
                let repetition = f64::from(sampling.repetition_penalty);
                logit = if logit > 0.0 {
                    logit / repetition
                } else {
                    logit * repetition
                };
                logit -= f64::from(sampling.presence_penalty)
                    + f64::from(sampling.frequency_penalty) * f64::from(seen);
            }
            (logit, id)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let kept = (sampling.top_k as usize).clamp(1, scored.len());
    let top = scored[0].0;
    let temperature = f64::from(sampling.temperature);
    let weights: Vec<f64> = scored[..kept]
        .iter()
        .map(|(logit, _)| ((logit - top) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let (mut nucleus, mut mass) = (0, 0.0);
    for weight in &weights {
        mass += weight;
        nucleus += 1;
        if mass >= f64::from(sampling.top_p) * total {
            break;
        }
    }
    let mut draw = uniform(sampling.seed, position) * mass;
    for (weight, (_, id)) in weights[..nucleus].iter().zip(&scored) {
        if draw < *weight {
            return *id;
        }
        draw -= weight;
    }
    // Rounding left the draw at the end of the nucleus.
    scored[nucleus - 1].1
}

/// Whether `logits` and `ids` are what `lm_topk` must write for the row
/// `values` (`--check-topk`): its largest values in descending order,
/// lowest id first among equal ones, or for a row with a NaN the first
/// NaN's id with a NaN logit in front.
pub fn candidates_match(values: &[f32], logits: &[f32], ids: &[i32]) -> bool {
    if let Some(nan) = values.iter().position(|value| value.is_nan()) {
        return logits[0].is_nan() && ids[0] == nan as i32;
    }
    let mut order: Vec<usize> = (0..values.len()).collect();
    // -0.0 and +0.0 are one logit, so compare with ==, which total_cmp does not.
    order.sort_by(|a, b| {
        values[*b]
            .partial_cmp(&values[*a])
            .expect("no NaN in this row")
            .then(a.cmp(b))
    });
    order
        .iter()
        .zip(logits.iter().zip(ids))
        .all(|(index, (logit, id))| *index as i32 == *id && values[*index] == *logit)
}

/// A sampled request's state between steps: its parameters and how often
/// each token occurs in the reply so far. Prompt tokens are not counted.
#[derive(Clone, Debug)]
pub struct SlotSampler {
    sampling: Sampling,
    /// Absolute index of the first reply token (the prompt's length). A
    /// short last prefill chunk runs as a decode step, so the step kind
    /// cannot tell prompt tokens from reply tokens; the index can.
    reply_start: u64,
    counts: HashMap<i32, u32>,
}

impl SlotSampler {
    pub fn new(sampling: Sampling, reply_start: u64) -> Self {
        Self {
            sampling,
            reply_start,
            counts: HashMap::new(),
        }
    }

    /// The reply tokens among `inputs`, whose first sits at absolute index `at`.
    fn reply<'a>(&self, inputs: &'a [i64], at: u64) -> &'a [i64] {
        let prompt = self.reply_start.saturating_sub(at).min(inputs.len() as u64);
        &inputs[prompt as usize..]
    }

    /// Samples the head rows `first..` of one step. `inputs` holds every
    /// token the step feeds, row by row, the first at absolute index `at`;
    /// row `r` yields the token at `at + r + 1` and counts the reply
    /// tokens among `inputs[..=r]` (the current token, then the drafts).
    pub fn rows(
        &self,
        logits: &[f32],
        ids: &[i32],
        argmax: &[i32],
        inputs: &[i64],
        at: u64,
        first: usize,
    ) -> Vec<i32> {
        argmax
            .iter()
            .enumerate()
            .map(|(row, &argmax)| {
                let step_row = first + row;
                let fed = self.reply(&inputs[..inputs.len().min(step_row + 1)], at);
                sample(
                    &logits[row * TOP_K_MAX..(row + 1) * TOP_K_MAX],
                    &ids[row * TOP_K_MAX..(row + 1) * TOP_K_MAX],
                    argmax,
                    &self.sampling,
                    at + step_row as u64 + 1,
                    |id| {
                        self.counts.get(&id).copied().unwrap_or(0)
                            + fed.iter().filter(|fed| **fed == i64::from(id)).count() as u32
                    },
                )
            })
            .collect()
    }

    /// Counts the reply tokens among a step's committed inputs, the first
    /// of which sits at absolute index `at`.
    pub fn commit(&mut self, tokens: &[i64], at: u64) {
        for token in self.reply(tokens, at) {
            *self.counts.entry(*token as i32).or_insert(0) += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mtp::greedy_accept;
    use super::*;

    fn warm(temperature: f32) -> Sampling {
        Sampling {
            temperature,
            ..Sampling::GREEDY
        }
    }

    /// Emitted-token frequencies over `seeds` draws of one row.
    fn frequencies(
        logits: &[f32],
        ids: &[i32],
        sampling: Sampling,
        count: impl Fn(i32) -> u32,
    ) -> HashMap<i32, f64> {
        let seeds = 20_000;
        let mut seen = HashMap::new();
        for seed in 0..seeds {
            let sampling = Sampling { seed, ..sampling };
            *seen
                .entry(sample(logits, ids, ids[0], &sampling, 7, &count))
                .or_insert(0.0) += 1.0 / seeds as f64;
        }
        seen
    }

    fn close(actual: Option<&f64>, expected: f64) -> bool {
        // 20,000 draws: a frequency's standard deviation is at most 0.0036.
        (actual.copied().unwrap_or(0.0) - expected).abs() < 0.015
    }

    #[test]
    fn temperature_zero_and_top_k_one_take_the_argmax() {
        let (logits, ids) = ([2.0, 1.5, 1.0], [40, 41, 42]);
        for seed in 0..200 {
            let greedy = Sampling {
                seed,
                ..Sampling::GREEDY
            };
            // Greedy returns the device argmax even when it is not candidate 0.
            assert_eq!(sample(&logits, &ids, 99, &greedy, seed, |_| 5), 99);
            let top1 = Sampling {
                seed,
                top_k: 1,
                ..warm(1.0)
            };
            assert_eq!(sample(&logits, &ids, 99, &top1, seed, |_| 0), 40);
        }
    }

    #[test]
    fn a_row_without_a_finite_top_logit_takes_the_argmax() {
        let ids = [3, 4];
        for top in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(sample(&[top, 0.0], &ids, 3, &warm(1.0), 0, |_| 0), 3);
        }
    }

    #[test]
    fn temperature_scales_the_distribution() {
        // ln 2 apart: 2:1 at temperature 1, 4:1 at 0.5.
        let (logits, ids) = ([2.0_f32.ln(), 0.0], [1, 2]);
        let cold = frequencies(&logits, &ids, warm(0.5), |_| 0);
        assert!(
            close(cold.get(&1), 0.8) && close(cold.get(&2), 0.2),
            "{cold:?}"
        );
        let unit = frequencies(&logits, &ids, warm(1.0), |_| 0);
        assert!(close(unit.get(&1), 2.0 / 3.0), "{unit:?}");
    }

    #[test]
    fn top_k_and_top_p_truncate_a_hand_written_row() {
        // Probabilities 0.5, 0.25, 0.125, 0.125.
        let logits = [0.0, -(2.0_f32.ln()), -(4.0_f32.ln()), -(4.0_f32.ln())];
        let ids = [10, 11, 12, 13];
        let top2 = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 2,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(close(top2.get(&10), 2.0 / 3.0) && close(top2.get(&11), 1.0 / 3.0));
        assert_eq!(top2.len(), 2, "{top2:?}");
        // 0.5 + 0.25 reaches 0.7, so two tokens stay; 0.5 alone reaches 0.5.
        let nucleus = frequencies(
            &logits,
            &ids,
            Sampling {
                top_p: 0.7,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(
            close(nucleus.get(&10), 2.0 / 3.0) && nucleus.len() == 2,
            "{nucleus:?}"
        );
        let half = frequencies(
            &logits,
            &ids,
            Sampling {
                top_p: 0.5,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert_eq!(half.len(), 1, "{half:?}");
        // top-p applies to the mass top-k kept: 0.5 of {0.5, 0.25} needs both.
        let both = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 2,
                top_p: 0.7,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert_eq!(both.len(), 2, "{both:?}");
        // A top_k above the candidate count keeps them all.
        let all = frequencies(
            &logits,
            &ids,
            Sampling {
                top_k: 64,
                ..warm(1.0)
            },
            |_| 0,
        );
        assert!(
            close(all.get(&12), 0.125) && close(all.get(&13), 0.125),
            "{all:?}"
        );
    }

    #[test]
    fn each_penalty_moves_only_tokens_already_in_the_reply() {
        let ln2 = 2.0_f32.ln();
        let seen = |id| if id == 1 { 2 } else { 0 };
        // Presence: token 1 falls from ln 2 to 0 once, however often it occurred.
        let presence = Sampling {
            presence_penalty: ln2,
            ..warm(1.0)
        };
        let got = frequencies(&[ln2, 0.0], &[1, 2], presence, seen);
        assert!(close(got.get(&1), 0.5), "{got:?}");
        // Frequency: ln 2 for each of its two occurrences, to -ln 2 (1:2).
        let frequency = Sampling {
            frequency_penalty: ln2,
            ..warm(1.0)
        };
        let got = frequencies(&[ln2, 0.0], &[1, 2], frequency, seen);
        assert!(close(got.get(&1), 1.0 / 3.0), "{got:?}");
        // Repetition divides a positive logit: 2 ln 2 / 2 = ln 2 (2:1, was 4:1) ...
        let repetition = Sampling {
            repetition_penalty: 2.0,
            ..warm(1.0)
        };
        let got = frequencies(&[2.0 * ln2, 0.0], &[1, 2], repetition, seen);
        assert!(close(got.get(&1), 2.0 / 3.0), "{got:?}");
        // ... and multiplies a negative one: -ln 2 * 2 against 0 (1:4).
        let got = frequencies(&[0.0, -ln2], &[2, 1], repetition, seen);
        assert!(close(got.get(&1), 0.2), "{got:?}");
        // A penalized top-1 no longer wins top-k 1.
        let top1 = Sampling {
            top_k: 1,
            ..presence
        };
        assert_eq!(sample(&[0.5, 0.0], &[1, 2], 1, &top1, 0, seen), 2);
        // No penalty touches a token the reply does not contain.
        let got = frequencies(
            &[ln2, 0.0],
            &[3, 4],
            Sampling {
                frequency_penalty: 9.0,
                ..presence
            },
            seen,
        );
        assert!(close(got.get(&3), 2.0 / 3.0), "{got:?}");
    }

    #[test]
    fn the_draw_depends_on_the_seed_and_on_the_position() {
        let draws: Vec<f64> = (0..64).map(|position| uniform(1, position)).collect();
        assert!(draws.iter().all(|draw| (0.0..1.0).contains(draw)));
        let mut distinct = draws.clone();
        distinct.sort_by(f64::total_cmp);
        distinct.dedup();
        assert_eq!(distinct.len(), draws.len(), "one seed, 64 positions");
        assert_ne!(uniform(1, 5), uniform(2, 5));
        assert_eq!(uniform(1, 5), uniform(1, 5));
    }

    /// Sample-then-compare keeps the target distribution: over many seeds
    /// the first emitted token follows the row-0 probabilities whether its
    /// draft was accepted or rejected, and after an accepted draft the
    /// second token follows row 1's, independently of the first.
    #[test]
    fn accepting_only_equal_samples_keeps_the_target_distribution() {
        let ids = [5, 6, 7];
        // Row 0: 0.5, 0.3, 0.2. Row 1: 0.2, 0.2, 0.6.
        let row0 = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
        let row1 = [0.2_f32.ln(), 0.2_f32.ln(), 0.6_f32.ln()];
        let drafts = [6, 7];
        let seeds = 40_000;
        let mut first = HashMap::new();
        let mut second_after_accept = HashMap::new();
        let (mut accepted, mut rejected) = (0, 0);
        for seed in 0..seeds {
            let sampling = Sampling { seed, ..warm(1.0) };
            let targets = [
                sample(&row0, &ids, 5, &sampling, 100, |_| 0),
                sample(&row1, &ids, 7, &sampling, 101, |_| 0),
                sample(&row0, &ids, 5, &sampling, 102, |_| 0),
            ];
            let round = greedy_accept(&drafts, &targets).unwrap();
            *first.entry(round.emitted[0]).or_insert(0.0) += 1.0;
            if round.count == 0 {
                rejected += 1;
                assert_ne!(
                    round.emitted[0], drafts[0],
                    "a rejected draft is not emitted"
                );
            } else {
                accepted += 1;
                assert_eq!(round.emitted[0], drafts[0]);
                *second_after_accept.entry(round.emitted[1]).or_insert(0.0) += 1.0;
            }
        }
        // Standard deviations are below 0.0025 (40,000 draws) and 0.0045
        // (about 12,000 accepted rounds); the tolerance is 0.015.
        let scale = |counts: &HashMap<i32, f64>, total: f64| -> HashMap<i32, f64> {
            counts.iter().map(|(id, n)| (*id, n / total)).collect()
        };
        let first = scale(&first, seeds as f64);
        assert!(
            close(first.get(&5), 0.5) && close(first.get(&6), 0.3) && close(first.get(&7), 0.2),
            "{first:?}"
        );
        assert!(close(Some(&(f64::from(accepted) / seeds as f64)), 0.3));
        assert_eq!(accepted + rejected, seeds as i32);
        let second = scale(&second_after_accept, f64::from(accepted));
        assert!(
            close(second.get(&5), 0.2) && close(second.get(&6), 0.2) && close(second.get(&7), 0.6),
            "{second:?}"
        );
    }

    #[test]
    fn candidates_match_only_the_exact_descending_lowest_id_first_order() {
        let values = [1.0, 3.0, -0.0, 3.0, 0.0, f32::NEG_INFINITY, 2.0];
        // 3.0 twice (ids 1, 3), then 2.0, 1.0, the two zeros by id.
        let (logits, ids) = ([3.0, 3.0, 2.0, 1.0, 0.0], [1, 3, 6, 0, 2]);
        assert!(candidates_match(&values, &logits, &ids));
        assert!(candidates_match(&values, &[3.0, 3.0, 2.0, 1.0, -0.0], &ids));
        assert!(
            !candidates_match(&values, &logits, &[3, 1, 6, 0, 2]),
            "tie order"
        );
        assert!(
            !candidates_match(&values, &logits, &[1, 3, 6, 0, 4]),
            "zero order"
        );
        assert!(
            !candidates_match(&values, &[3.0, 3.0, 2.0, 1.5, 0.0], &ids),
            "value"
        );
        assert!(!candidates_match(
            &values,
            &[3.0, 2.0, 1.0, 0.0, 0.0],
            &[1, 6, 0, 2, 4]
        ));
        let with_nan = [1.0, f32::NAN, 5.0, f32::NAN];
        assert!(candidates_match(&with_nan, &[f32::NAN, 5.0], &[1, 2]));
        assert!(!candidates_match(&with_nan, &[f32::NAN, 5.0], &[3, 2]));
        assert!(!candidates_match(&with_nan, &[5.0, 1.0], &[2, 0]));
    }

    #[test]
    fn slot_rows_count_the_reply_and_the_drafts_before_each_row() {
        // Two candidates 9 and 8 with equal logits; a presence penalty large
        // enough that a token already in the reply is never drawn.
        let sampling = Sampling {
            presence_penalty: 100.0,
            seed: 3,
            ..warm(1.0)
        };
        let mut logits = vec![f32::NEG_INFINITY; 3 * TOP_K_MAX];
        let mut ids = vec![0; 3 * TOP_K_MAX];
        for row in 0..3 {
            logits[row * TOP_K_MAX..row * TOP_K_MAX + 2].fill(1.0);
            ids[row * TOP_K_MAX..row * TOP_K_MAX + 2].copy_from_slice(&[8, 9]);
        }
        let mut sampler = SlotSampler::new(sampling, 0);
        // Row 0 was fed 8, so it draws 9; row 1 was fed 8 then 9: both are
        // penalized alike, so either may come; row 2 the same.
        let rows = sampler.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0);
        assert_eq!(rows[0], 9);
        // A prefill step feeds no reply tokens: nothing is penalized, and
        // the draw is the plain one for that position.
        let plain = SlotSampler::new(
            Sampling {
                presence_penalty: 0.0,
                ..sampling
            },
            0,
        );
        let unpenalized = plain.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0);
        assert_eq!(
            sampler.rows(&logits, &ids, &[8, 8, 8], &[], 49, 0),
            unpenalized
        );
        // Tokens before the reply's first index are the prompt: a short last
        // prefill chunk feeds them through a decode step, and they are
        // neither counted for its rows nor committed to the counts.
        let mut after_prompt = SlotSampler::new(sampling, 52);
        assert_eq!(
            after_prompt.rows(&logits, &ids, &[8, 8, 8], &[8, 9, 8], 49, 0),
            unpenalized
        );
        after_prompt.commit(&[8, 9, 8], 49);
        assert_eq!(
            after_prompt.rows(&logits, &ids, &[8, 8, 8], &[], 49, 0),
            unpenalized
        );
        // The same tokens one index later: the last one is the reply's first.
        after_prompt.commit(&[8, 9, 8], 50);
        for at in 0..50 {
            assert_eq!(after_prompt.rows(&logits, &ids, &[8], &[], at, 0), [9]);
        }
        // Committed tokens stay counted in later steps.
        sampler.commit(&[9], 0);
        for at in 0..50 {
            assert_eq!(sampler.rows(&logits, &ids, &[8], &[], at, 0), [8]);
        }
    }
}
