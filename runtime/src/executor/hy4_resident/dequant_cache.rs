use crate::execution_package::{DType, Manifest};
use std::{cmp::Reverse, ops::Range};

pub(super) struct Entry<'a> {
    pub base: &'a str,
    pub n: usize,
    pub k: usize,
}

impl Entry<'_> {
    fn bytes(&self) -> u64 {
        (self.n * self.k * size_of::<u16>()) as u64
    }
}

#[derive(Default)]
pub(super) struct Plan<'a> {
    pub entries: Vec<Entry<'a>>,
    pub bytes: u64,
}

impl<'a> Plan<'a> {
    pub fn select(manifest: &'a Manifest, span: Range<usize>, mib: u64) -> Result<Self, String> {
        let mut plan = Self::default();
        if mib == 0 {
            return Ok(plan);
        }
        let cap = mib
            .checked_mul(1 << 20)
            .ok_or("Hy4 prefill dequant cache MiB overflow")?;
        let mut eligible = Vec::new();
        for tensor in &manifest.device_tensors {
            let Some(base) = tensor.name.strip_suffix(".weight") else {
                continue;
            };
            let Some((layer, proj)) = base
                .strip_prefix("model.layers.")
                .and_then(|name| name.split_once(".self_attn."))
            else {
                continue;
            };
            if tensor.dtype != DType::Fp8E4m3
                || !matches!(proj, "q_b_proj" | "linear_gate" | "o_proj")
            {
                continue;
            }
            let layer = layer
                .parse::<usize>()
                .map_err(|_| format!("invalid Hy4 layer in {base}"))?;
            if !span.contains(&layer) {
                continue;
            }
            let [n, k] = tensor.shape.as_slice() else {
                return Err(format!(
                    "{base}: expected a matrix in the Hy4 prefill dequant cache"
                ));
            };
            let (n, k) = (usize::try_from(n.get()), usize::try_from(k.get()));
            let (Ok(n), Ok(k)) = (n, k) else {
                return Err(format!("{base}: invalid dimensions"));
            };
            if n.checked_mul(k)
                .is_none_or(|size| size > super::device::DEQUANT_ELEMENTS)
            {
                return Err(format!("{base}: exceeds Hy4 dequant scratch bounds"));
            }
            eligible.push((layer, Entry { base, n, k }));
        }
        // Every eligible projection runs once per multirow chunk. Spend the budget on the
        // largest avoided expansions first, then break ties by layer and projection.
        eligible
            .sort_unstable_by_key(|(layer, weight)| (Reverse(weight.bytes()), *layer, weight.base));
        for (_, weight) in eligible {
            let bytes = weight.bytes();
            if bytes <= cap - plan.bytes {
                plan.bytes += bytes;
                plan.entries.push(weight);
            }
        }
        Ok(plan)
    }
}
