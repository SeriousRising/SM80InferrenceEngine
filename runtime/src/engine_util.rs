//! Helpers shared by the Muse, Qwen3.8 and NemoChonk engines.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value};

use crate::cuda::{Context, DeviceBuffer, Element, KernelArg, Stream};

/// Persistent 128-thread argmax grid (`8` CTAs/SM): `592` on 74 SMs, `976` on 122 SMs, `1008` on 126 SMs.
pub(crate) fn argmax_splits(sm_count: u32) -> u32 {
    sm_count.max(1).saturating_mul(8)
}

/// Persistent 128-thread GEMV grid (`8` CTAs/SM), at most `blocks`.
pub(crate) fn persistent_grid_8(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(8))
        .max(1)
}

/// Persistent 256-thread dequant/elementwise grid (`16` CTAs/SM = 2 full SM80 waves), at most `blocks`:
/// `1184` on 74 SMs, `1952` on 122 SMs, `2016` on 126 SMs.
pub(crate) fn persistent_grid_16(blocks: usize, sm_count: u32) -> u32 {
    (blocks as u32)
        .min(sm_count.max(1).saturating_mul(16))
        .max(1)
}

/// Pointer argument that is null when the buffer is absent.
pub(crate) fn ptr_or_null<'ctx, 'b, T: Element>(
    buf: Option<&'b DeviceBuffer<'ctx, T>>,
) -> KernelArg<'ctx, 'b> {
    buf.map_or_else(|| KernelArg::from(0u64), |b| b.as_arg())
}

/// Allocates a device buffer for `data` and enqueues the copy; `what` names it in errors.
pub(crate) fn upload<'ctx, T: Element>(
    ctx: &'ctx Context,
    stream: &Stream<'ctx>,
    data: &[T],
    what: &str,
) -> Result<DeviceBuffer<'ctx, T>, String> {
    let buf = ctx
        .allocate::<T>(data.len())
        .map_err(|e| format!("alloc {what}: {e}"))?;
    stream
        .copy_from_host_slice_at_async(data, &buf, 0)
        .map_err(|e| format!("upload {what}: {e}"))?;
    Ok(buf)
}

/// The tokens generated so far for one request, with the thinking part kept within its budget.
pub(crate) struct Completion<'r> {
    pub(crate) tokens: Vec<i32>,
    pub(crate) finish_reason: String,
    pub(crate) max_tokens: usize,
    pub(crate) eos_ids: &'r [i32],
    pub(crate) think_open_id: Option<i32>,
    pub(crate) think_close_id: Option<i32>,
    pub(crate) think_cap: Option<usize>,
    pub(crate) think_tokens: usize,
    pub(crate) in_think: bool,
}

impl Completion<'_> {
    /// Adds `tok`, or the closing think tag instead of it once the thinking budget is used up, and passes it to
    /// `on_token`, which returns `false` to cancel. Returns the token added and whether to go on.
    pub(crate) fn push(&mut self, tok: i32, on_token: &mut impl FnMut(i32) -> bool) -> (i32, bool) {
        let mut actual = tok;
        if self.in_think {
            self.think_tokens += 1;
            if let Some(close_id) = self.think_close_id
                && self.near_think_cap(0)
            {
                actual = close_id;
            }
        }
        if Some(actual) == self.think_open_id {
            self.in_think = true;
        } else if Some(actual) == self.think_close_id {
            self.in_think = false;
        }
        if self.eos_ids.contains(&actual) {
            self.finish_reason = "stop".to_owned();
            return (actual, false);
        }
        self.tokens.push(actual);
        if !on_token(actual) {
            self.finish_reason = "cancelled".to_owned();
            return (actual, false);
        }
        (actual, self.tokens.len() < self.max_tokens)
    }

    /// Whether `n` more thinking tokens use up the budget.
    pub(crate) fn near_think_cap(&self, n: usize) -> bool {
        self.in_think
            && self
                .think_cap
                .is_some_and(|cap| self.think_tokens + n >= cap)
    }
}

/// Speed of the decode loop. The first of the `tokens` comes from the prefill.
pub(crate) fn decode_tok_s(tokens: usize, decode_ms: f64) -> f64 {
    if decode_ms > 0.0 && tokens > 1 {
        (tokens - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    }
}

pub(crate) fn json_usize(obj: &Value, key: &str) -> Option<usize> {
    obj.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

pub(crate) fn json_f32(obj: &Value, key: &str) -> Option<f32> {
    obj.get(key).and_then(|v| v.as_f64()).map(|n| n as f32)
}

pub(crate) fn json_bool(obj: &Value, key: &str) -> Option<bool> {
    obj.get(key).and_then(|v| v.as_bool())
}

pub(crate) fn parse_eos_ids(val: Option<&Value>) -> Vec<i32> {
    match val {
        Some(Value::Number(n)) => n
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

/// Opens a safetensors file. Returns it with its header and the file offset of the tensor data.
pub(crate) fn open_safetensors(path: &Path) -> Result<(File, Map<String, Value>, u64), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let root: Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| format!("parse header {}: {e}", path.display()))?;
    let Value::Object(header) = root else {
        return Err(format!(
            "safetensors header not object in {}",
            path.display()
        ));
    };
    Ok((f, header, 8 + hdr_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completion(max_tokens: usize, think_cap: Option<usize>) -> Completion<'static> {
        Completion {
            tokens: Vec::new(),
            finish_reason: "length".to_owned(),
            max_tokens,
            eos_ids: &[2],
            think_open_id: Some(34),
            think_close_id: Some(35),
            think_cap,
            think_tokens: 0,
            in_think: false,
        }
    }

    #[test]
    fn completion_closes_thinking_at_its_budget() {
        let mut c = completion(9, Some(3));
        let mut seen = Vec::new();
        let used = [34, 7, 8, 9, 10, 2].map(|tok| {
            c.push(tok, &mut |t| {
                seen.push(t);
                true
            })
        });
        assert_eq!(
            used,
            [
                (34, true),
                (7, true),
                (8, true),
                (35, true),
                (10, true),
                (2, false)
            ]
        );
        assert_eq!(c.tokens, [34, 7, 8, 35, 10]);
        assert_eq!(seen, c.tokens);
        assert_eq!(c.finish_reason, "stop");
    }

    #[test]
    fn completion_stops_at_max_tokens_and_on_cancel() {
        let mut c = completion(1, None);
        assert_eq!(c.push(7, &mut |_| true), (7, false));
        assert_eq!(c.finish_reason, "length");
        let mut c = completion(9, None);
        assert_eq!(c.push(7, &mut |_| false), (7, false));
        assert_eq!((c.tokens, c.finish_reason.as_str()), (vec![7], "cancelled"));
    }
}
