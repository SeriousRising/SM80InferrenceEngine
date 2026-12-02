//! Detached, release-audited CPU references produced by tools/hy4_reference_q1.py.
//! Each target and head call in this qualification must have really executed one row.
use super::*;
use crate::execution_package::sha256;
use crate::executor::hy4::EOS;
use crate::executor::sample::{self, Proposal, Sampling, SlotSampler};
use crate::hy4_dfly::{DraftBlock, HeadCandidates, Verified};

pub(super) fn snapshot(path: &Path, expected: &str) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(err)?;
    let actual: String = sha256(&raw)
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != expected {
        return Err(format!("{}: detached SHA-256 differs", path.display()));
    }
    Ok(raw)
}

fn text<'a>(meta: &'a Value, k: &str) -> Result<&'a str, String> {
    meta[k]
        .as_str()
        .ok_or_else(|| format!("missing text field {k}"))
}
fn filename(root: &Path, spec: &Value) -> Result<PathBuf, String> {
    let name = Path::new(text(spec, "file")?);
    if name.file_name().is_none_or(|n| Path::new(n) != name) {
        return Err("expected a fixture filename in the sealed directory".into());
    }
    Ok(root.join(name))
}

pub(super) fn capture(root: &Path, spec: &Value) -> Result<Oracle, String> {
    let case = Case {
        path: filename(root, spec)?,
        sha256: text(spec, "sha256")?.to_owned(),
        policy: CaptureTrust::Audited,
    };
    let o = case.open()?;
    let meta = o.checked.metadata()?;
    let calls: Value = serde_json::from_str(text(&meta, "schedule_calls")?).map_err(err)?;
    let expected:Vec<_>=o.ids.iter().enumerate().map(|(i,&token)|json!({
        "name":if i==0{"prefill_q1"}else{"target_q1"},"past":i,"query":[token],"head_rows":1,"retained_query_rows":1
    })).collect();
    if meta["schedule_schema"] != "hy4-hf-schedule-v1"
        || meta["schedule_terminal_head"] != "q1-last-row"
        || calls != json!(expected)
        || spec["tokens"] != json!(o.ids)
        || spec["query_calls"] != calls
        || !spec["terminal_head_q1"].as_bool().unwrap_or(false)
    {
        return Err("target reference lacks its genuine cached Q1 query and head schedule".into());
    }
    Ok(o)
}

struct Sidecar {
    header: Value,
    raw: Vec<u8>,
    start: usize,
}
impl Sidecar {
    fn open(root: &Path, spec: &Value) -> Result<Self, String> {
        let raw = snapshot(&filename(root, spec)?, text(spec, "sha256")?)?;
        let size = u64::from_le_bytes(
            raw.get(..8)
                .ok_or("truncated sidecar")?
                .try_into()
                .map_err(err)?,
        );
        let start = 8usize
            .checked_add(usize::try_from(size).map_err(err)?)
            .ok_or("sidecar offset overflow")?;
        let header = serde_json::from_slice(raw.get(8..start).ok_or("truncated sidecar header")?)
            .map_err(err)?;
        Ok(Self { header, raw, start })
    }
    fn tensor(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        item: usize,
    ) -> Result<&[u8], String> {
        let d = &self.header[name];
        let bounds: [usize; 2] = serde_json::from_value(d["data_offsets"].clone()).map_err(err)?;
        let bytes = shape
            .iter()
            .try_fold(item, |s, &n| s.checked_mul(n))
            .ok_or("invalid sidecar tensor size")?;
        if d["dtype"] != dtype
            || d["shape"] != json!(shape)
            || bounds[1].checked_sub(bounds[0]) != Some(bytes)
        {
            return Err(format!("invalid sidecar {name} layout"));
        }
        self.raw[self.start..]
            .get(bounds[0]..bounds[1])
            .ok_or_else(|| format!("invalid sidecar {name} extent"))
    }
    fn probabilities(&self, name: &str, n: usize) -> Result<Vec<f64>, String> {
        let p: Vec<_> = self
            .tensor(name, "F64", &[n, VOCAB], 8)?
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if p.chunks_exact(VOCAB).any(|row| {
            row.iter()
                .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
                || (row.iter().sum::<f64>() - 1.0).abs() > 1e-10
        }) {
            return Err(format!("invalid {name} probability mass"));
        }
        Ok(p)
    }
}
pub(super) struct Fixture {
    pub full: Oracle,
    pub release: Oracle,
    pub next: Oracle,
    pub visible: Vec<u8>,
    pub accepted: usize,
    pub anchor: u32,
    sampling: Sampling,
    p: Vec<f64>,
    block: DraftBlock,
    emitted: Vec<i32>,
}

pub(super) struct Evaluation {
    pub decision: Verified,
    pub anchor: u32,
    pub reference_failures: usize,
    probabilities: Vec<f64>,
}

impl Evaluation {
    pub(super) fn compare_native(&self, serial: &Self, phase: &str) -> usize {
        let changed = self
            .probabilities
            .iter()
            .zip(&serial.probabilities)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let law_ok = changed == 0 && self.probabilities.len() == serial.probabilities.len();
        let decision_ok = self.decision.accepted == serial.decision.accepted
            && self.decision.emitted == serial.decision.emitted
            && self.decision.committed_inputs == serial.decision.committed_inputs;
        println!(
            "{}",
            json!({"phase":phase,"stage":"full_target_law_native_vs_native",
            "checked_probabilities":self.probabilities.len(),"different_probability_words":changed,
            "law_passed":law_ok,"decision_passed":decision_ok,
            "one_ticket_emitted":self.decision.emitted,"serial_emitted":serial.decision.emitted,
            "one_ticket_accepted":self.decision.accepted,"serial_accepted":serial.decision.accepted})
        );
        usize::from(!law_ok) + usize::from(!decision_ok)
    }
}

#[test]
fn native_law_requires_exact_probabilities_and_committed_inputs() {
    let evaluation = |p, input| Evaluation {
        decision: Verified {
            accepted: 0,
            emitted: vec![17],
            committed_inputs: vec![input],
        },
        anchor: 17,
        reference_failures: 0,
        probabilities: vec![p, 1.0 - p],
    };
    let batch = evaluation(0.5, 220);
    let p = 0.5_f64.next_up();
    assert_eq!(batch.compare_native(&evaluation(0.5, 220), "test"), 0);
    assert_eq!(batch.compare_native(&evaluation(p, 220), "test"), 1);
    assert_eq!(batch.compare_native(&evaluation(0.5, 42), "test"), 1);
}

impl Fixture {
    pub(super) fn open(root: &Path, spec: &Value) -> Result<Self, String> {
        let full = capture(root, &spec["full"])?;
        let release = capture(root, &spec["release"])?;
        let next = capture(root, &spec["after_pending_q1"])?;
        let meta = full.checked.metadata()?;
        if [release.checked.metadata()?, next.checked.metadata()?]
            .iter()
            .any(|x| x["cpu_provenance"] != meta["cpu_provenance"])
        {
            return Err("Q1 reference CPU arithmetic differs".into());
        }
        let accepted: usize =
            serde_json::from_value(spec["accepted_drafts"].clone()).map_err(err)?;
        let anchor: u32 = serde_json::from_value(spec["pending_anchor"].clone()).map_err(err)?;
        let draws: [i32; 5] = serde_json::from_value(spec["draws"].clone()).map_err(err)?;
        if full.ids.len() != 7
            || accepted > 5
            || release.ids != full.ids[..accepted + 2]
            || next.ids != [release.ids.as_slice(), &[anchor]].concat()
            || full.ids[2..].iter().map(|&v| v as i32).ne(draws)
            || spec["committed_tokens"] != json!(release.ids)
            || spec["bonus"] != json!(accepted == 5)
            || release.checked.metadata()?["schedule_pending_anchor"] != anchor.to_string()
            || spec["target_verification_logits_rows"] != json!([1, 2, 3, 4, 5, 6])
        {
            return Err("invalid Q1 acceptance, rollback or bonus references".into());
        }
        let law = Sidecar::open(root, &spec["law"])?;
        let header = &law.header["__metadata__"];
        if header["schema"] != "hy4-cached-q1-verification-v1"
            || header["target_sha256"] != full.checked.sha256()
            || header["release_sha256"] != release.checked.sha256()
            || header["ordered_q_sha256"] != spec["ordered_q_sha256"]
        {
            return Err("Q1 sidecar provenance differs".into());
        }
        let p = law.probabilities("p", 6)?;
        let q = law.probabilities("q", 5)?;
        let visible = law
            .tensor("attention_visible", "BOOL", &[7, LAYERS, 7], 1)?
            .to_vec();
        for (i, mask) in visible.chunks_exact(7).enumerate() {
            let row = i / LAYERS;
            if mask.iter().any(|&x| x > 1)
                || mask[row] != 1
                || mask[row + 1..].iter().any(|&x| x != 0)
            {
                return Err("noncausal or invalid HF visibility".into());
            }
        }
        let top = spec["top_k"].as_i64().ok_or("missing top-k")?;
        let sampling = Sampling {
            temperature: spec["temperature"].as_f64().ok_or("missing temperature")? as f32,
            top_k: if top == -1 {
                VOCAB as u32
            } else {
                u32::try_from(top).map_err(err)?
            },
            top_p: spec["top_p"].as_f64().ok_or("missing top-p")? as f32,
            seed: spec["seed"].as_u64().ok_or("missing seed")?,
            ..Sampling::GREEDY
        };
        if !sampling.temperature.is_finite()
            || sampling.temperature < 0.0
            || !(1..=VOCAB as u32).contains(&sampling.top_k)
            || !(0.0 < sampling.top_p && sampling.top_p <= 1.0)
            || spec["repetition_penalty"] != 1.0
            || spec["presence_penalty"] != 0.0
            || spec["frequency_penalty"] != 0.0
        {
            return Err("unsupported Q1 fixture sampling law".into());
        }
        let proposals = std::array::from_fn(|i| Proposal {
            position: i as u64 + 2,
            token: draws[i],
            q: q[i * VOCAB..(i + 1) * VOCAB]
                .iter()
                .enumerate()
                .filter(|&(_, w)| *w > 0.)
                .map(|(id, &w)| (id as i32, w))
                .collect(),
        });
        let block = DraftBlock::test_proposals(1, full.ids[1] as i32, proposals, sampling);
        let emitted = serde_json::from_value(spec["emitted_after_anchor"].clone()).map_err(err)?;
        let out = Self {
            full,
            release,
            next,
            visible,
            accepted,
            anchor,
            sampling,
            p,
            block,
            emitted,
        };
        // Verify the physical comparison's probabilities and acceptance implementation first
        // on the independently computed real trained operands, including every zero token.
        let logits = out
            .full
            .boundary
            .output_f32("target.logits")
            .ok_or("missing Q1 logits")?
            .1;
        let batch = out.distribution("hf_cpu_control", &logits[VOCAB..], false)?;
        let serial = out.distribution("hf_cpu_control.serial", &logits[VOCAB..], true)?;
        if batch.reference_failures + serial.reference_failures != 0
            || batch.compare_native(&serial, "hf_cpu_control") != 0
        {
            return Err("HF Q1 reference and production sampler disagree at preflight".into());
        }
        Ok(out)
    }

    pub(super) fn distribution(
        &self,
        phase: &str,
        logits: &[f32],
        serial: bool,
    ) -> Result<Evaluation, String> {
        if logits.len() != 6 * VOCAB || logits.iter().any(|x| !x.is_finite()) {
            return Err("incomplete or nonfinite Q1 logits".into());
        }
        let heads = logits
            .chunks_exact(VOCAB)
            .map(HeadCandidates::from_dense)
            .collect::<Result<Vec<_>, _>>()?;
        let mut probabilities = vec![0.0f64; logits.len()];
        let mut above = 0;
        let mut max = 0.0f64;
        let mut total_variation = Vec::new();
        for (i, ((row, want), p)) in logits
            .chunks_exact(VOCAB)
            .zip(self.p.chunks_exact(VOCAB))
            .zip(probabilities.chunks_exact_mut(VOCAB))
            .enumerate()
        {
            if self.sampling.is_greedy() {
                p[heads[i].argmax() as usize] = 1.;
            } else {
                for (id, w) in sample::draft_dense(row, &self.sampling, i as u64 + 2).q {
                    p[id as usize] = w;
                }
            }
            let mut tv = 0.;
            for (&a, &b) in p.iter().zip(want) {
                let delta = (a - b).abs();
                max = max.max(delta);
                above += usize::from(delta > 1e-12);
                tv += delta;
            }
            total_variation.push(tv / 2.);
        }
        let mut sampler = SlotSampler::new(self.sampling, 1);
        let stop = |token| i64::from(token) == EOS;
        let decision = if serial {
            let mut result = Verified {
                accepted: 0,
                emitted: Vec::new(),
                committed_inputs: Vec::new(),
            };
            for (i, (head, input)) in heads.iter().zip(self.block.target_inputs()).enumerate() {
                let at = i as u64 + 1;
                let (token, matched) = self.block.verify_q1(i, head, &sampler, at, input as i32)?;
                sampler.commit(&[input], at);
                result.emitted.push(token);
                result.committed_inputs.push(input);
                result.accepted += usize::from(matched);
                if !matched || stop(token) {
                    break;
                }
            }
            result
        } else {
            self.block.verify(&heads, &sampler, stop)?
        };
        let anchor =
            u32::try_from(*decision.emitted.last().ok_or("empty Q1 verification")?).map_err(err)?;
        let law_ok = above == 0;
        let decision_ok = decision.accepted == self.accepted
            && decision.emitted == self.emitted
            && decision
                .committed_inputs
                .iter()
                .copied()
                .eq(self.release.ids[1..].iter().map(|&n| i64::from(n)))
            && anchor == self.anchor;
        println!(
            "{}",
            json!({"phase":phase,"stage":"full_target_law","comparison":"trained_hf","checked_probabilities":self.p.len(),"over_1e_minus_12":above,"max_abs":max,"row_total_variation":total_variation,
            "actual_accepted":decision.accepted,"emitted":decision.emitted,"pending_anchor":anchor,"law_passed":law_ok,"decision_passed":decision_ok})
        );
        Ok(Evaluation {
            decision,
            anchor,
            reference_failures: usize::from(!law_ok) + usize::from(!decision_ok),
            probabilities,
        })
    }
}
