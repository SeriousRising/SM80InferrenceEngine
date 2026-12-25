use serde_json::Value;

use super::ExecutorError;

pub const TUNING_FORMAT: &str = "sm80-w8a16-tuning/v1";

/// Use `variant` for GEMMs of shape (n, k) whose M is at most `m_max` (and above the next
/// smaller bound for the same shape).
#[derive(Clone, Debug, PartialEq)]
pub struct TuningEntry {
    pub n: u32,
    pub k: u32,
    pub m_max: u32,
    pub variant: String,
}

/// W8A16 tile choice per (N, K, M bucket). A table's `measurements` are for the record only.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct W8a16Tuning {
    pub entries: Vec<TuningEntry>,
}

pub const MOE_TUNING_FORMAT: &str = "sm80-moe-tuning/v1";

#[derive(Clone, Debug, PartialEq)]
pub struct MoeTuningEntry {
    pub kernel: String,
    pub m_max: u32,
    pub variant: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MoeTuning {
    pub entries: Vec<MoeTuningEntry>,
}

impl MoeTuning {
    pub fn parse(text: &str) -> Result<Self, ExecutorError> {
        let error = |message: &str| ExecutorError::Tuning(message.to_owned());
        let root: Value = serde_json::from_str(text)
            .map_err(|source| ExecutorError::Tuning(source.to_string()))?;
        if root.get("format").and_then(Value::as_str) != Some(MOE_TUNING_FORMAT) {
            return Err(error("unsupported MoE tuning table format"));
        }
        let mut entries = Vec::new();
        for entry in root
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| error("entries must be an array"))?
        {
            let string = |key: &str| {
                entry
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| {
                        ExecutorError::Tuning(format!("entry {key} must be a nonempty string"))
                    })
            };
            let parsed = MoeTuningEntry {
                kernel: string("kernel")?.to_owned(),
                m_max: entry
                    .get("m_max")
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok())
                    .filter(|value| *value > 0)
                    .ok_or_else(|| error("entry m_max must be a positive u32"))?,
                variant: string("variant")?.to_owned(),
            };
            if entries.iter().any(|other: &MoeTuningEntry| {
                (other.kernel.as_str(), other.m_max) == (parsed.kernel.as_str(), parsed.m_max)
            }) {
                return Err(error("duplicate (kernel, m_max) entry"));
            }
            entries.push(parsed);
        }
        Ok(Self { entries })
    }

    pub fn select(&self, kernel: &str, m: u32) -> Option<&str> {
        self.entries
            .iter()
            .filter(|entry| entry.kernel == kernel && entry.m_max >= m)
            .min_by_key(|entry| entry.m_max)
            .map(|entry| entry.variant.as_str())
    }
}

impl W8a16Tuning {
    pub fn parse(text: &str) -> Result<Self, ExecutorError> {
        let error = |message: &str| ExecutorError::Tuning(message.to_owned());
        let root: Value = serde_json::from_str(text)
            .map_err(|source| ExecutorError::Tuning(source.to_string()))?;
        if root.get("format").and_then(Value::as_str) != Some(TUNING_FORMAT) {
            return Err(error("unsupported tuning table format"));
        }
        let field = |entry: &Value, key: &str| {
            entry
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| ExecutorError::Tuning(format!("entry {key} must be a positive u32")))
        };
        let mut entries = Vec::new();
        for entry in root
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| error("entries must be an array"))?
        {
            let parsed = TuningEntry {
                n: field(entry, "n")?,
                k: field(entry, "k")?,
                m_max: field(entry, "m_max")?,
                variant: entry
                    .get("variant")
                    .and_then(Value::as_str)
                    .ok_or_else(|| error("entry variant must be a string"))?
                    .to_owned(),
            };
            if entries.iter().any(|other: &TuningEntry| {
                (other.n, other.k, other.m_max) == (parsed.n, parsed.k, parsed.m_max)
            }) {
                return Err(error("duplicate (n, k, m_max) entry"));
            }
            entries.push(parsed);
        }
        Ok(Self { entries })
    }

    /// The variant of the smallest bucket that holds `m`, or None when no bucket does.
    pub fn select(&self, n: u32, k: u32, m: u32) -> Option<&str> {
        self.entries
            .iter()
            .filter(|entry| entry.n == n && entry.k == k && entry.m_max >= m)
            .min_by_key(|entry| entry.m_max)
            .map(|entry| entry.variant.as_str())
    }
}
