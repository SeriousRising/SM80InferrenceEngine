//! Host-side PLE pieces shared by the CPU reference and the executor: n-gram hashing and the
//! row lookup into the host-resident FP8 table.
//!
//! Sources (recovered vLLM, `vllm/models/qwen4_exp/nvidia/`): the hash is the CUDA path
//! `ops/ple.py:24-113`; the table is checkpoint-split into equal row shards
//! (`ngram_embedding.py:1003-1035`); dequantization is `embeddings.to(bf16) * scale.to(bf16)`
//! (`ngram_embedding.py:406-417`).

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::execution_package::{DType, ValidatedPackage};
use crate::executor::e1::f32_to_bf16;
use crate::host_tensors::{HostTensorRef, HostTensors, prefetch_mapped, touch_mapped};
use crate::reference::{decode_bf16, decode_fp8_e4m3};

/// Minimum token count before [`PleGatherPool::stage_embed_and_ple_parallel`] wakes helper
/// threads: `c1` (`1..=8` tokens, up to `--mtp-c1-drafts 7` verify `M=8`) stays 100% inline on
/// the calling thread with zero condvar wakeups, while `c2+` decode (`>= 10` tokens) and prefill
/// chunks run in one single-wake dispatch.
pub const PARALLEL_TOKEN_THRESHOLD: usize = 9;

/// Minimum PLE row count before [`PleGatherPool::gather_dequant_parallel_with`] wakes helper
/// threads (`9` tokens x `8` heads = `72` rows, keeping `c1` `M=8` verify inline).
pub const PARALLEL_PLE_ROW_THRESHOLD: usize = 72;

/// Maximum background `ple-prefetch-*` threads (capped at 2 so speculative page-in
/// never contends with GPU 1's drafter/commit threads).
pub const MAX_PREFETCH_THREADS: usize = 2;

const PREFETCH_QUEUE_PER_WORKER: usize = 4;

/// Default participating thread count (1 caller + up to 7 persistent `ple-gather-*` helpers).
pub fn default_gather_threads() -> usize {
    thread::available_parallelism()
        .map_or(4, usize::from)
        .div_euclid(2)
        .clamp(2, 8)
}

/// Default background prefetch worker count (strictly capped at [`MAX_PREFETCH_THREADS`] = 2).
pub fn default_prefetch_threads() -> usize {
    MAX_PREFETCH_THREADS
}

/// Copies one BF16 embedding row (`hidden_size` values, little-endian in `table`) into `target`,
/// repeating it once per HC stream (`target.len() / hidden_size` times). Bit-identical across
/// little-endian and big-endian targets.
#[inline]
pub fn embed_token_row(table: &[u8], id: i64, hidden_size: usize, target: &mut [u16]) {
    assert!(hidden_size > 0, "embed_token_row requires hidden_size > 0");
    let row_bytes = hidden_size
        .checked_mul(2)
        .expect("embed_token_row hidden_size overflow");
    let uid = usize::try_from(id).expect("embed_token_row negative token id");
    let row = uid
        .checked_mul(row_bytes)
        .expect("embed_token_row offset overflow");
    let end = row
        .checked_add(row_bytes)
        .expect("embed_token_row end overflow");
    let src = &table[row..end];
    debug_assert_eq!(target.len() % hidden_size, 0);
    #[cfg(target_endian = "little")]
    {
        // Copy straight from cached mmap bytes into each stream in pinned memory
        // so we never read back from pinned host memory.
        for stream in target.chunks_exact_mut(hidden_size) {
            // SAFETY: `stream` has `hidden_size` initialized `u16` elements
            // (`row_bytes` bytes) and `src` is a disjoint slice of `row_bytes`
            // bytes; on little-endian targets `u16` matches LE bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    stream.as_mut_ptr() as *mut u8,
                    row_bytes,
                );
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        if let Some((first, rest)) = target.split_at_mut_checked(hidden_size) {
            for (value, bytes) in first.iter_mut().zip(src.as_chunks::<2>().0) {
                *value = u16::from_le_bytes(*bytes);
            }
            for stream in rest.chunks_exact_mut(hidden_size) {
                stream.copy_from_slice(first);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn prefetch_slice_l1(bytes: &[u8]) {
    const CACHE_LINE: usize = 64;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut offset = 0;
    while offset < len {
        // SAFETY: `offset < len`, so `ptr.add(offset)` is strictly inside the live `bytes`
        // slice; `_mm_prefetch` is a non-faulting hint.
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                ptr.add(offset).cast::<i8>(),
            );
        }
        offset += CACHE_LINE;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn prefetch_embed_row_l1(table: &[u8], id: i64, row_bytes: usize) {
    let Ok(uid) = usize::try_from(id) else { return };
    let Some(start) = uid.checked_mul(row_bytes) else {
        return;
    };
    let Some(end) = start.checked_add(row_bytes) else {
        return;
    };
    let Some(row) = table.get(start..end) else {
        return;
    };
    const PAGE: usize = 4096;
    let ptr = row.as_ptr();
    let mut offset = 0;
    while offset < row.len() {
        // SAFETY: `offset < row.len()`, so `ptr.add(offset)` is strictly inside the live `row`
        // slice; `_mm_prefetch` is a non-faulting hint.
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
                ptr.add(offset).cast::<i8>(),
            );
        }
        offset += PAGE;
    }
}

#[inline]
fn prefetch_embed_row_madvise(table: &[u8], id: i64, row_bytes: usize) {
    let Ok(uid) = usize::try_from(id) else { return };
    let Some(start) = uid.checked_mul(row_bytes) else {
        return;
    };
    let Some(end) = start.checked_add(row_bytes) else {
        return;
    };
    if let Some(row) = table.get(start..end) {
        prefetch_mapped(row);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NgramHash {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    eos: i64,
}

impl NgramHash {
    pub fn new(
        multipliers: Vec<i64>,
        sizes: Vec<i64>,
        offsets: Vec<i64>,
        eos: i64,
    ) -> Result<Self, String> {
        if multipliers.len() < 2
            || sizes.is_empty()
            || sizes.len() != offsets.len()
            || !sizes.len().is_multiple_of(multipliers.len() - 1)
            || sizes.iter().any(|size| *size <= 0)
        {
            return Err("invalid n-gram hash layout".to_owned());
        }
        Ok(Self {
            multipliers,
            sizes,
            offsets,
            eos,
        })
    }

    /// Tokens of context before the step: `ngram_size - 1`.
    pub fn context_len(&self) -> usize {
        self.multipliers.len() - 1
    }

    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    pub fn eos(&self) -> i64 {
        self.eos
    }

    /// One request's ids, `[tokens.len(), heads]` row-major. `context` holds the
    /// `context_len()` tokens before `tokens[0]`, oldest first.
    pub fn ids(&self, tokens: &[i64], context: &[i64]) -> Vec<i64> {
        let mut ids = Vec::with_capacity(tokens.len() * self.heads());
        self.ids_into(tokens, context, &mut ids);
        ids
    }

    /// Appends one request's ids into `out` without per-token heap allocations.
    pub fn ids_into(&self, tokens: &[i64], context: &[i64], out: &mut Vec<i64>) {
        let context_len = self.context_len();
        assert_eq!(context.len(), context_len, "n-gram context length");
        let heads = self.heads();
        let heads_per_ngram = heads / context_len;
        out.reserve(tokens.len() * heads);
        let mut stack = [0i64; 64];
        let mut heap = if heads > stack.len() {
            vec![0i64; heads]
        } else {
            Vec::new()
        };
        let mixed = if heads <= stack.len() {
            &mut stack[..heads]
        } else {
            &mut heap[..]
        };
        for (position, &token) in tokens.iter().enumerate() {
            mixed.fill(token.wrapping_mul(self.multipliers[0]));
            let mut crossed = false;
            for shift in 1..=context_len {
                let mut candidate = if position >= shift {
                    tokens[position - shift]
                } else {
                    context[context_len - shift + position]
                };
                // Older positions stay behind the first EOS boundary.
                if crossed {
                    candidate = self.eos;
                }
                crossed |= candidate == self.eos;
                let term = candidate.wrapping_mul(self.multipliers[shift]);
                for (head, value) in mixed.iter_mut().enumerate() {
                    if head / heads_per_ngram + 2 > shift {
                        *value ^= term;
                    }
                }
            }
            for (head, &value) in mixed.iter().enumerate() {
                out.push(value.rem_euclid(self.sizes[head]) + self.offsets[head]);
            }
        }
    }

    /// Tree-aware n-gram hashing (`parents[0] == -1`, `0 <= parents[i] < i`).
    /// For each node, walks `parents` for preceding tokens along its own branch,
    /// falling back to `context` past the root with identical EOS clamping.
    pub fn ids_into_tree(
        &self,
        tokens: &[i64],
        parents: &[i8],
        context: &[i64],
        out: &mut Vec<i64>,
    ) {
        let context_len = self.context_len();
        assert_eq!(context.len(), context_len, "n-gram context length");
        assert_eq!(tokens.len(), parents.len(), "tree tokens/parents length");
        let heads = self.heads();
        let heads_per_ngram = heads / context_len;
        out.reserve(tokens.len() * heads);
        let mut stack = [0i64; 64];
        let mut heap = if heads > stack.len() {
            vec![0i64; heads]
        } else {
            Vec::new()
        };
        let mixed = if heads <= stack.len() {
            &mut stack[..heads]
        } else {
            &mut heap[..]
        };
        for (node, &token) in tokens.iter().enumerate() {
            mixed.fill(token.wrapping_mul(self.multipliers[0]));
            let mut crossed = false;
            let mut cur = parents[node];
            let mut past = 0usize;
            for shift in 1..=context_len {
                let mut candidate = if cur >= 0 {
                    let anc = cur as usize;
                    cur = parents[anc];
                    tokens[anc]
                } else {
                    past += 1;
                    context[context_len - past]
                };
                if crossed {
                    candidate = self.eos;
                }
                crossed |= candidate == self.eos;
                let term = candidate.wrapping_mul(self.multipliers[shift]);
                for (head, value) in mixed.iter_mut().enumerate() {
                    if head / heads_per_ngram + 2 > shift {
                        *value ^= term;
                    }
                }
            }
            for (head, &value) in mixed.iter().enumerate() {
                out.push(value.rem_euclid(self.sizes[head]) + self.offsets[head]);
            }
        }
    }

    /// The context after accepting `accepted`, oldest first.
    pub fn advance(&self, context: &[i64], accepted: &[i64]) -> Vec<i64> {
        let joined: Vec<i64> = context.iter().chain(accepted).copied().collect();
        joined[joined.len() - self.context_len()..].to_vec()
    }
}

/// Advances the executor's two-token context without allocating.
pub(crate) fn advance_ngram_context_2(context: [i64; 2], accepted: &[i64]) -> [i64; 2] {
    match accepted {
        [] => context,
        [token] => [context[1], *token],
        [.., previous, last] => [*previous, *last],
    }
}

/// Everything the host needs to turn token ids into one PLE layer's embedding rows.
pub struct PleHost {
    pub hash: NgramHash,
    pub scale: f32,
    /// BF16 value of every FP8 byte times the scale; dequantization is per byte, so a lookup
    /// gives the same bits as computing it per value.
    bf16: [u16; 256],
    host: Arc<HostTensors>,
    shards: Vec<HostTensorRef>,
    shard_rows: usize,
    row_bytes: usize,
}

impl PleHost {
    /// The PLE inputs of `layer`, or None when the package has no PLE for it.
    pub fn from_package(
        package: &ValidatedPackage<'_>,
        host: Arc<HostTensors>,
        layer: u32,
    ) -> Result<Option<Self>, String> {
        Self::from_tensor_lookup(
            |name, host_ref| Ok(package.tensor_with_host(name, Some(host_ref))),
            host,
            layer,
        )
    }

    /// Same as [`Self::from_package`], taking a fallible tensor lookup closure so
    /// single-pass loaders can verify the tiny PLE metadata tensors on-the-fly.
    pub(crate) fn from_tensor_lookup<'a, F>(
        lookup: F,
        host: Arc<HostTensors>,
        layer: u32,
    ) -> Result<Option<Self>, String>
    where
        F: Fn(
            &str,
            &'a HostTensors,
        ) -> Result<Option<crate::execution_package::TensorWithHost<'a>>, String>,
    {
        // Hold a raw pointer only for the lifetime of `lookup` calls inside this function;
        // `host` is not mutated or dropped until after `lookup` returns.
        let host_ptr: *const HostTensors = Arc::as_ptr(&host);
        let read_tensor = |name: &str| {
            // SAFETY: `host` stays alive and immutable across all `read_tensor` calls in this scope.
            let host_ref: &'a HostTensors = unsafe { &*host_ptr };
            lookup(name, host_ref)
        };
        let prefix = format!("layers.{layer}.ple.ple_embedding.");
        if read_tensor(&format!("{prefix}layer_multipliers"))?.is_none() {
            return Ok(None);
        }
        let i64s = |name: &str| -> Result<Vec<i64>, String> {
            let name = format!("{prefix}{name}");
            let (dtype, _, _, bytes) =
                read_tensor(&name)?.ok_or_else(|| format!("missing tensor {name}"))?;
            if dtype != DType::I64 {
                return Err(format!("{name} must be i64"));
            }
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk))
                .collect())
        };
        let eos = i64s("eos_token_id")?;
        let hash = NgramHash::new(
            i64s("layer_multipliers")?,
            i64s("ngram_heads_vocab_sizes")?,
            i64s("ngram_heads_offsets")?,
            *eos.first().ok_or("empty eos_token_id")?,
        )?;
        let scale_name = format!("{prefix}ngram_embedding.weight_scale");
        let (dtype, _, _, bytes) =
            read_tensor(&scale_name)?.ok_or_else(|| format!("missing tensor {scale_name}"))?;
        if dtype != DType::Bf16 || bytes.len() != 2 {
            return Err(format!("{scale_name} must be one bf16 value"));
        }
        let scale = decode_bf16(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut shards = Vec::new();
        let mut shard_rows = 0;
        let mut row_bytes = 0;
        while let Some((descriptor, _)) = host.get(&format!(
            "{prefix}ngram_embedding.shard_{}.weight",
            shards.len()
        )) {
            let shape: Vec<u64> = descriptor.shape.iter().map(|value| value.get()).collect();
            if descriptor.dtype != DType::Fp8E4m3 || shape.len() != 2 {
                return Err(format!("{} must be a 2-D fp8 table", descriptor.name));
            }
            if shards.is_empty() {
                (shard_rows, row_bytes) = (shape[0] as usize, shape[1] as usize);
            } else if shape[1] as usize != row_bytes || shape[0] as usize > shard_rows {
                return Err(format!("{} breaks the equal-shard layout", descriptor.name));
            }
            let tensor_ref = host
                .tensor_ref(&descriptor.name)
                .ok_or_else(|| format!("missing host tensor ref {}", descriptor.name))?;
            shards.push(tensor_ref);
        }
        if shards.is_empty() {
            return Err(format!(
                "missing host table {prefix}ngram_embedding.shard_0.weight"
            ));
        }
        // vLLM dequantizes as bf16(fp8) * bf16(scale), one BF16 rounding (ngram_embedding.py:417).
        let bf16 = std::array::from_fn(|byte| f32_to_bf16(decode_fp8_e4m3(byte as u8) * scale));
        Ok(Some(Self {
            hash,
            scale,
            bf16,
            host,
            shards,
            shard_rows,
            row_bytes,
        }))
    }

    /// Bytes per table row (one n-gram head's embedding slice).
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn row(&self, id: i64) -> Result<&[u8], String> {
        let id = usize::try_from(id).map_err(|_| format!("negative PLE row {id}"))?;
        let (shard, row) = (id / self.shard_rows, id % self.shard_rows);
        let bytes = self
            .shards
            .get(shard)
            .map(|&tensor_ref| self.host.bytes_at(tensor_ref))
            .filter(|bytes| (row + 1) * self.row_bytes <= bytes.len())
            .ok_or_else(|| format!("PLE row {id} is outside the table"))?;
        Ok(&bytes[row * self.row_bytes..(row + 1) * self.row_bytes])
    }

    /// Starts paging in the table rows of `ids` without blocking, so a
    /// later [`Self::gather`] of the same ids overlaps the I/O instead of
    /// faulting on each scattered row serially. Pure hint: rows outside
    /// the table are skipped (the gather still reports them), and no
    /// bytes are read here.
    pub fn prefetch(&self, ids: &[i64]) {
        for &id in ids {
            if let Ok(row) = self.row(id) {
                crate::host_tensors::prefetch_mapped(row);
            }
        }
    }

    /// Copies the FP8 table rows of `ids` into `out`, `row_bytes()` each.
    pub fn gather(&self, ids: &[i64], out: &mut [u8]) -> Result<(), String> {
        if out.len() != ids.len() * self.row_bytes {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        for (target, &id) in out.chunks_exact_mut(self.row_bytes).zip(ids) {
            target.copy_from_slice(self.row(id)?);
        }
        Ok(())
    }

    /// Exact 256-entry FP8-byte -> scaled BF16 lookup table (512 bytes) for GPU-side PLE dequant.
    pub fn bf16_lut(&self) -> &[u16; 256] {
        &self.bf16
    }

    /// Copies raw FP8 table rows of `ids` into `out` with x86_64 L1 software prefetching.
    pub fn gather_raw_prefetched(&self, ids: &[i64], out: &mut [u8]) -> Result<(), String> {
        if out.len() != ids.len() * self.row_bytes {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        const PREFETCH_DIST: usize = 4;
        #[cfg(target_arch = "x86_64")]
        for &id in ids.iter().take(PREFETCH_DIST) {
            if let Ok(row) = self.row(id) {
                prefetch_slice_l1(row);
            }
        }
        for (i, (target, &id)) in out.chunks_exact_mut(self.row_bytes).zip(ids).enumerate() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&ahead_id) = ids.get(i + PREFETCH_DIST)
                && let Ok(ahead_row) = self.row(ahead_id)
            {
                prefetch_slice_l1(ahead_row);
            }
            target.copy_from_slice(self.row(id)?);
        }
        Ok(())
    }

    /// BF16 embeddings of gathered FP8 rows, bit-identical to vLLM's lookup.
    pub fn dequantize(&self, fp8: &[u8], out: &mut [u16]) {
        assert_eq!(fp8.len(), out.len(), "PLE dequantize length");
        for (target, &byte) in out.iter_mut().zip(fp8) {
            *target = self.bf16[usize::from(byte)];
        }
    }

    /// Fused gather + BF16 dequantization directly into `out`, bit-identical
    /// to [`Self::gather`] followed by [`Self::dequantize`].
    pub fn gather_dequant_into(&self, ids: &[i64], out: &mut [u16]) -> Result<(), String> {
        if out.len() != ids.len() * self.row_bytes {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        for (target, &id) in out.chunks_exact_mut(self.row_bytes).zip(ids) {
            let src = self.row(id)?;
            for (dst, &byte) in target.iter_mut().zip(src) {
                *dst = self.bf16[usize::from(byte)];
            }
        }
        Ok(())
    }

    /// Fused gather + BF16 dequantization directly into `out` with x86_64 L1 software
    /// prefetching 4 rows ahead, bit-identical to [`Self::gather_dequant_into`].
    pub fn gather_dequant_into_prefetched(
        &self,
        ids: &[i64],
        out: &mut [u16],
    ) -> Result<(), String> {
        if out.len() != ids.len() * self.row_bytes {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        const PREFETCH_DIST: usize = 4;
        #[cfg(target_arch = "x86_64")]
        for &id in ids.iter().take(PREFETCH_DIST) {
            if let Ok(row) = self.row(id) {
                prefetch_slice_l1(row);
            }
        }
        for (i, (target, &id)) in out.chunks_exact_mut(self.row_bytes).zip(ids).enumerate() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&ahead_id) = ids.get(i + PREFETCH_DIST)
                && let Ok(ahead_row) = self.row(ahead_id)
            {
                prefetch_slice_l1(ahead_row);
            }
            let src = self.row(id)?;
            for (dst, &byte) in target.iter_mut().zip(src) {
                *dst = self.bf16[usize::from(byte)];
            }
        }
        Ok(())
    }

    /// One request's embeddings `[tokens, heads * row_bytes]` as f32, i.e. FP8 value times scale.
    pub fn embeddings(&self, tokens: &[i64], context: &[i64]) -> Result<Vec<f32>, String> {
        let mut values = Vec::with_capacity(tokens.len() * self.hash.heads() * self.row_bytes);
        for id in self.hash.ids(tokens, context) {
            values.extend(
                self.row(id)?
                    .iter()
                    .map(|&byte| decode_fp8_e4m3(byte) * self.scale),
            );
        }
        Ok(values)
    }
}

/// Read-only reference to the host-mapped BF16 token embedding table (`embed_tokens.weight`)
/// for asynchronous speculative prefetch alongside PLE rows.
#[derive(Clone)]
pub struct EmbedHostRef {
    host: Arc<HostTensors>,
    tensor: HostTensorRef,
    row_bytes: usize,
}

impl EmbedHostRef {
    pub fn new(host: Arc<HostTensors>, tensor: HostTensorRef, row_bytes: usize) -> Self {
        Self {
            host,
            tensor,
            row_bytes,
        }
    }

    #[inline]
    pub fn row(&self, id: i64) -> Option<&[u8]> {
        let id = usize::try_from(id).ok()?;
        let start = id.checked_mul(self.row_bytes)?;
        let end = start.checked_add(self.row_bytes)?;
        self.host.bytes_at(self.tensor).get(start..end)
    }

    #[inline]
    pub fn prefetch_row(&self, id: i64) {
        if let Some(bytes) = self.row(id) {
            prefetch_mapped(bytes);
        }
    }

    #[inline]
    pub fn touch_row(&self, id: i64) {
        if let Some(bytes) = self.row(id) {
            touch_mapped(bytes);
        }
    }
}

/// One request's upcoming tokens and preceding n-gram context for background prefetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchRequest {
    pub context: Vec<i64>,
    pub tokens: Vec<i64>,
}

struct PrefetchQueue {
    tasks: VecDeque<Vec<PrefetchRequest>>,
    shutdown: bool,
}

struct PrefetchShared {
    queue: Mutex<PrefetchQueue>,
    cv: Condvar,
    shutdown_flag: AtomicBool,
    max_queue: usize,
    #[cfg(test)]
    dropped_chunks: AtomicU64,
}

impl PrefetchShared {
    fn enqueue_chunks(&self, split: Vec<Vec<PrefetchRequest>>) -> usize {
        let pushed = split.len();
        if pushed == 0 {
            return 0;
        }
        {
            let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if queue.shutdown {
                return 0;
            }
            while queue.tasks.len() + pushed > self.max_queue {
                if queue.tasks.pop_front().is_none() {
                    break;
                }
                #[cfg(test)]
                self.dropped_chunks.fetch_add(1, Ordering::Relaxed);
            }
            for chunk in split {
                queue.tasks.push_back(chunk);
            }
        }
        if pushed == 1 {
            self.cv.notify_one();
        } else {
            self.cv.notify_all();
        }
        pushed
    }
}

fn prefetch_worker_loop(
    shared: Arc<PrefetchShared>,
    ple: Option<Arc<PleHost>>,
    embed: Option<EmbedHostRef>,
    gather_active: Arc<AtomicBool>,
) {
    let mut ids_buf: Vec<i64> = Vec::new();
    loop {
        let requests = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            while queue.tasks.is_empty() && !queue.shutdown {
                queue = shared.cv.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
            if queue.shutdown {
                return;
            }
            match queue.tasks.pop_front() {
                Some(task) => task,
                None => continue,
            }
        };
        if shared.shutdown_flag.load(Ordering::Acquire) {
            return;
        }
        // Phase 1: compute n-gram IDs and issue non-blocking MADV_WILLNEED hints so all
        // scattered NVMe reads enter the submission queue concurrently.
        if let Some(embed) = &embed {
            for req in &requests {
                for &token in &req.tokens {
                    embed.prefetch_row(token);
                }
            }
        }
        ids_buf.clear();
        if let Some(ple) = &ple {
            let ctx_len = ple.hash.context_len();
            for req in &requests {
                if req.context.len() == ctx_len && !req.tokens.is_empty() {
                    ple.hash.ids_into(&req.tokens, &req.context, &mut ids_buf);
                }
            }
            ple.prefetch(&ids_buf);
        }
        // Phase 2: fault each row's 4 KiB pages into the process PTEs while GPU 0 is
        // busy on the other pipeline group. Abort immediately if shutting down or if a
        // critical-path parallel gather starts.
        if shared.shutdown_flag.load(Ordering::Acquire) || gather_active.load(Ordering::Acquire) {
            continue;
        }
        if let Some(embed) = &embed {
            'embed_touch: for req in &requests {
                for &token in &req.tokens {
                    if shared.shutdown_flag.load(Ordering::Acquire)
                        || gather_active.load(Ordering::Acquire)
                    {
                        break 'embed_touch;
                    }
                    embed.touch_row(token);
                }
            }
        }
        if let Some(ple) = &ple {
            for &id in &ids_buf {
                if shared.shutdown_flag.load(Ordering::Acquire)
                    || gather_active.load(Ordering::Acquire)
                {
                    break;
                }
                if let Ok(row) = ple.row(id) {
                    touch_mapped(row);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

// SAFETY: only used to distribute strictly disjoint mutable ranges across fork-join
// worker chunks whose lifetime is bounded by the caller's `RunGuard`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}
// SAFETY: same as above.
unsafe impl<T: Send> Send for SendMutPtr<T> {}

#[derive(Clone, Copy)]
struct PoolJob {
    func: unsafe fn(*const (), usize, usize),
    data: *const (),
    num_chunks: usize,
}

// SAFETY: `PoolJob` is published only while the caller's `RunGuard` keeps `data` alive
// (with `F: Sync`) and is cleared before `RunGuard` returns or unwinds.
unsafe impl Send for PoolJob {}

struct PoolState {
    generation: u64,
    job: Option<PoolJob>,
    active_helpers: usize,
    worker_panicked: bool,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

/// Panic-safe completion guard for [`PleGatherPool::run_parallel`]: guarantees every
/// dispatched helper thread has finished accessing the caller's stack closure and clears
/// `gather_active` before `run_parallel` returns or unwinds.
struct RunGuard<'a> {
    shared: &'a PoolShared,
    gather_active: &'a AtomicBool,
    finished: bool,
}

impl RunGuard<'_> {
    fn finish(&mut self) -> bool {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.active_helpers > 0 {
            state = self
                .shared
                .done_cv
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        state.job = None;
        let panicked = state.worker_panicked;
        self.finished = true;
        panicked
    }
}

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finish();
        }
        self.gather_active.store(false, Ordering::Release);
    }
}

/// Persistent worker pool for Unit P26v2 (`--fast-ple-stage`):
///
/// - Dedicated fork-join gather helpers (`ple-gather-*`, `0%` idle CPU via `Mutex` + `Condvar`)
///   for single-wake fused embedding + PLE staging (with optional per-chunk parallel `madvise`
///   for unprefetched prefill chunks).
/// - Lightweight 2-thread background speculative prefetcher (`ple-prefetch-*`, capped at
///   [`MAX_PREFETCH_THREADS`] = 2) that pages in upcoming decode bonus + draft rows 7-22 ms
///   ahead of rank-0 staging and immediately yields Phase 2 page touches whenever a
///   critical-path `run_parallel` gather starts.
pub struct PleGatherPool {
    ple: Option<Arc<PleHost>>,
    embed: Option<EmbedHostRef>,
    gather_threads: usize,
    prefetch_threads: usize,
    shared: Arc<PoolShared>,
    gather_active: Arc<AtomicBool>,
    call_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
    prefetch_shared: Arc<PrefetchShared>,
    prefetch_workers: Vec<JoinHandle<()>>,
    prefetch_batches_submitted: AtomicU64,
    prefetch_tokens_submitted: AtomicU64,
    #[cfg(test)]
    dispatch_count: AtomicUsize,
    #[cfg(test)]
    madvise_chunks: AtomicUsize,
    #[cfg(test)]
    prefetch_log: Mutex<Vec<Vec<PrefetchRequest>>>,
}

impl PleGatherPool {
    pub fn new(ple: Option<Arc<PleHost>>, embed: Option<EmbedHostRef>) -> Self {
        Self::with_hosts_and_threads(
            ple,
            embed,
            default_gather_threads(),
            default_prefetch_threads(),
        )
    }

    pub fn with_threads(gather_threads: usize) -> Self {
        Self::with_hosts_and_threads(None, None, gather_threads, 0)
    }

    pub fn with_hosts_and_threads(
        ple: Option<Arc<PleHost>>,
        embed: Option<EmbedHostRef>,
        gather_threads: usize,
        prefetch_threads: usize,
    ) -> Self {
        let requested_gather = gather_threads.max(1);
        let requested_prefetch = if ple.is_some() || embed.is_some() {
            prefetch_threads.min(MAX_PREFETCH_THREADS)
        } else {
            0
        };
        let gather_active = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                job: None,
                active_helpers: 0,
                worker_panicked: false,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(requested_gather.saturating_sub(1));
        for worker_id in 1..requested_gather {
            let shared_clone = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("ple-gather-{worker_id}"))
                .spawn(move || {
                    let mut my_generation = 0u64;
                    loop {
                        let job = {
                            let mut state =
                                shared_clone.state.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if state.shutdown {
                                    return;
                                }
                                if state.generation != my_generation {
                                    my_generation = state.generation;
                                    if let Some(job) = state.job
                                        && worker_id < job.num_chunks
                                    {
                                        break job;
                                    }
                                }
                                state = shared_clone
                                    .work_cv
                                    .wait(state)
                                    .unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let panicked =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                // SAFETY: `RunGuard` keeps `job.data` live until `active_helpers == 0`.
                                unsafe { (job.func)(job.data, worker_id, job.num_chunks) };
                            }))
                            .is_err();
                        let mut state =
                            shared_clone.state.lock().unwrap_or_else(|e| e.into_inner());
                        if panicked {
                            state.worker_panicked = true;
                        }
                        state.active_helpers -= 1;
                        if state.active_helpers == 0 {
                            shared_clone.done_cv.notify_one();
                        }
                    }
                });
            match spawned {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        let prefetch_shared = Arc::new(PrefetchShared {
            queue: Mutex::new(PrefetchQueue {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            shutdown_flag: AtomicBool::new(false),
            max_queue: requested_prefetch.max(1) * PREFETCH_QUEUE_PER_WORKER,
            #[cfg(test)]
            dropped_chunks: AtomicU64::new(0),
        });
        let mut prefetch_workers = Vec::with_capacity(requested_prefetch);
        for worker_id in 0..requested_prefetch {
            let shared_clone = Arc::clone(&prefetch_shared);
            let ple_clone = ple.clone();
            let embed_clone = embed.clone();
            let gather_active_clone = Arc::clone(&gather_active);
            let spawned = thread::Builder::new()
                .name(format!("ple-prefetch-{worker_id}"))
                .spawn(move || {
                    prefetch_worker_loop(shared_clone, ple_clone, embed_clone, gather_active_clone)
                });
            match spawned {
                Ok(handle) => prefetch_workers.push(handle),
                Err(_) => break,
            }
        }
        let actual_threads = 1 + workers.len();
        let actual_prefetch = prefetch_workers.len();
        Self {
            ple,
            embed,
            gather_threads: actual_threads,
            prefetch_threads: actual_prefetch,
            shared,
            gather_active,
            call_lock: Mutex::new(()),
            workers,
            prefetch_shared,
            prefetch_workers,
            prefetch_batches_submitted: AtomicU64::new(0),
            prefetch_tokens_submitted: AtomicU64::new(0),
            #[cfg(test)]
            dispatch_count: AtomicUsize::new(0),
            #[cfg(test)]
            madvise_chunks: AtomicUsize::new(0),
            #[cfg(test)]
            prefetch_log: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn idle_at_startup(&self) -> bool {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.job.is_none() && state.active_helpers == 0 && self.prefetch_batches_submitted() == 0
    }

    pub fn gather_threads(&self) -> usize {
        self.gather_threads
    }

    pub fn prefetch_threads(&self) -> usize {
        self.prefetch_threads
    }

    pub fn prefetch_batches_submitted(&self) -> u64 {
        self.prefetch_batches_submitted.load(Ordering::Relaxed)
    }

    pub fn prefetch_tokens_submitted(&self) -> u64 {
        self.prefetch_tokens_submitted.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn dispatch_count(&self) -> usize {
        self.dispatch_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn madvise_chunks(&self) -> usize {
        self.madvise_chunks.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn prefetch_dropped_chunks(&self) -> u64 {
        self.prefetch_shared.dropped_chunks.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn take_prefetch_log(&self) -> Vec<Vec<PrefetchRequest>> {
        std::mem::take(&mut *self.prefetch_log.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Submits upcoming `(context, tokens)` requests for non-blocking background
    /// n-gram hashing, `madvise(MADV_WILLNEED)`, and page-table population.
    /// Any invalid/OOB id or mismatched context length is safely ignored here;
    /// actual gather still validates and reports errors.
    pub fn prefetch_async(&self, mut items: Vec<PrefetchRequest>) {
        if items.is_empty()
            || self.prefetch_threads == 0
            || (self.ple.is_none() && self.embed.is_none())
        {
            return;
        }
        let token_count: u64 = items.iter().map(|req| req.tokens.len() as u64).sum();
        if token_count == 0 {
            return;
        }
        self.prefetch_batches_submitted
            .fetch_add(1, Ordering::Relaxed);
        self.prefetch_tokens_submitted
            .fetch_add(token_count, Ordering::Relaxed);
        #[cfg(test)]
        {
            self.prefetch_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(items.clone());
        }
        let chunks = items.len().min(self.prefetch_threads);
        let total = items.len();
        let mut split = Vec::with_capacity(chunks);
        let mut taken = 0usize;
        for c in 0..chunks {
            let end = (c + 1) * total / chunks;
            let count = end - taken;
            taken = end;
            let chunk: Vec<PrefetchRequest> = items.drain(..count).collect();
            if !chunk.is_empty() {
                split.push(chunk);
            }
        }
        self.prefetch_shared.enqueue_chunks(split);
    }

    pub(crate) fn run_parallel<F>(&self, num_chunks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let num_chunks = num_chunks.clamp(1, self.gather_threads);
        if num_chunks <= 1 {
            f(0, 1);
            return;
        }
        #[cfg(test)]
        self.dispatch_count.fetch_add(1, Ordering::Relaxed);
        let _call_guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            data: *const (),
            chunk_idx: usize,
            num_chunks: usize,
        ) {
            // SAFETY: caller's `RunGuard` keeps `data` live until all helpers finish.
            let func = unsafe { &*data.cast::<F>() };
            func(chunk_idx, num_chunks);
        }
        let job = PoolJob {
            func: trampoline::<F>,
            data: (&f as *const F).cast::<()>(),
            num_chunks,
        };
        let mut guard = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job = Some(job);
            state.active_helpers = num_chunks - 1;
            state.worker_panicked = false;
            state.generation = state.generation.wrapping_add(1);
            self.gather_active.store(true, Ordering::Release);
            let guard = RunGuard {
                shared: &self.shared,
                gather_active: &self.gather_active,
                finished: false,
            };
            self.shared.work_cv.notify_all();
            guard
        };
        f(0, num_chunks);
        let panicked = guard.finish();
        drop(guard);
        if panicked {
            panic!("ple-gather worker panicked");
        }
    }

    /// Single-wake fused staging of token embeddings and (optional) PLE gather+dequantization.
    ///
    /// Below [`PARALLEL_TOKEN_THRESHOLD`] tokens (`c1` decode `1..=5`), runs 100% inline on
    /// the calling thread with zero condvar wakeups. At `>= PARALLEL_TOKEN_THRESHOLD`, dispatches
    /// a single fork-join pass across `gather_threads.min(tokens / 2).max(2)` chunks where each
    /// chunk stages its disjoint slice of both `inputs_out` and `ple_out`.
    ///
    /// When `prefetch_madvise` is `true` (used for unprefetched prefill chunks), each worker
    /// first issues `madvise(MADV_WILLNEED)` for its disjoint slice of embed + PLE rows in
    /// parallel before gathering and dequantizing them.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_embed_and_ple_parallel(
        &self,
        token_ids: &[i64],
        embed_table: &[u8],
        hidden_size: usize,
        hc_streams: usize,
        inputs_out: &mut [u16],
        ple: Option<(&PleHost, &[i64], &mut [u16])>,
        prefetch_madvise: bool,
    ) -> Result<(), String> {
        let tokens = token_ids.len();
        if hidden_size == 0 || hc_streams == 0 {
            return Err("embedding dimensions must be non-zero".to_owned());
        }
        let row_bytes = hidden_size
            .checked_mul(2)
            .ok_or_else(|| "embedding row byte length overflow".to_owned())?;
        let hc_width = hidden_size
            .checked_mul(hc_streams)
            .ok_or_else(|| "embedding HC width overflow".to_owned())?;
        let expected_inputs_len = tokens
            .checked_mul(hc_width)
            .ok_or_else(|| "embedding staging buffer length overflow".to_owned())?;
        if inputs_out.len() != expected_inputs_len {
            return Err("embedding staging buffer has the wrong length".to_owned());
        }
        let ple_meta = if let Some((ple_host, ple_ids, ref ple_out)) = ple {
            let heads = ple_host.hash.heads();
            let ple_embed = heads
                .checked_mul(ple_host.row_bytes())
                .ok_or_else(|| "PLE embedding width overflow".to_owned())?;
            let expected_ple_ids = tokens
                .checked_mul(heads)
                .ok_or_else(|| "PLE id count overflow".to_owned())?;
            let expected_ple_out = tokens
                .checked_mul(ple_embed)
                .ok_or_else(|| "PLE gather buffer length overflow".to_owned())?;
            if ple_ids.len() != expected_ple_ids || ple_out.len() != expected_ple_out {
                return Err("PLE gather buffer has the wrong length".to_owned());
            }
            Some((heads, ple_embed))
        } else {
            None
        };
        if tokens == 0 {
            return Ok(());
        }
        let vocab = embed_table.len() / row_bytes;
        let stage_embed_slice = |ids: &[i64], out: &mut [u16]| -> Result<(), String> {
            const EMBED_PREFETCH_DIST: usize = 2;
            #[cfg(target_arch = "x86_64")]
            for &id in ids.iter().take(EMBED_PREFETCH_DIST) {
                prefetch_embed_row_l1(embed_table, id, row_bytes);
            }
            for (i, (&id, target)) in ids.iter().zip(out.chunks_exact_mut(hc_width)).enumerate() {
                #[cfg(target_arch = "x86_64")]
                if let Some(&ahead_id) = ids.get(i + EMBED_PREFETCH_DIST) {
                    prefetch_embed_row_l1(embed_table, ahead_id, row_bytes);
                }
                let uid = usize::try_from(id)
                    .ok()
                    .filter(|&u| u < vocab)
                    .ok_or_else(|| format!("token id {id} is outside the embedding table"))?;
                embed_token_row(embed_table, uid as i64, hidden_size, target);
            }
            Ok(())
        };

        if tokens < PARALLEL_TOKEN_THRESHOLD || self.gather_threads <= 1 {
            if prefetch_madvise {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                for &id in token_ids {
                    prefetch_embed_row_madvise(embed_table, id, row_bytes);
                }
                if let Some((ple_host, ple_ids, _)) = &ple {
                    ple_host.prefetch(ple_ids);
                }
            }
            stage_embed_slice(token_ids, inputs_out)?;
            if let Some((ple_host, ple_ids, ple_out)) = ple {
                ple_host.gather_dequant_into_prefetched(ple_ids, ple_out)?;
            }
            return Ok(());
        }

        let num_chunks = self.gather_threads.min(tokens / 2).max(2);
        let base = tokens / num_chunks;
        let rem = tokens % num_chunks;
        let inputs_ptr = SendMutPtr(inputs_out.as_mut_ptr());
        let ple_parts = ple.map(|(ple_host, ple_ids, ple_out)| {
            let (heads, ple_embed) = ple_meta.expect("ple metadata");
            (
                ple_host,
                ple_ids,
                SendMutPtr(ple_out.as_mut_ptr()),
                heads,
                ple_embed,
            )
        });
        // Key errors by (phase, chunk_idx) with phase 0 = embed and phase 1 = PLE so
        // inline and parallel paths return the exact same error even on simultaneous faults.
        let first_error: Mutex<Option<((u8, usize), String)>> = Mutex::new(None);
        let record_error = |phase: u8, chunk_idx: usize, err: String| {
            let key = (phase, chunk_idx);
            let mut slot = first_error.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|(prev, _)| key < *prev) {
                *slot = Some((key, err));
            }
        };

        self.run_parallel(num_chunks, |chunk_idx, _total_chunks| {
            let tok_start = chunk_idx * base + chunk_idx.min(rem);
            let tok_len = base + usize::from(chunk_idx < rem);
            let tok_end = tok_start + tok_len;
            if prefetch_madvise {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                for &id in &token_ids[tok_start..tok_end] {
                    prefetch_embed_row_madvise(embed_table, id, row_bytes);
                }
                if let Some((ple_host, ple_ids, _, heads, _)) = ple_parts {
                    ple_host.prefetch(&ple_ids[tok_start * heads..tok_end * heads]);
                }
            }
            // SAFETY: checked_mul verified `tokens * hc_width == inputs_out.len()` without
            // overflow, and chunks strictly partition `0..tokens` into disjoint ranges.
            let chunk_inputs = unsafe {
                std::slice::from_raw_parts_mut(
                    inputs_ptr.as_ptr().add(tok_start * hc_width),
                    tok_len * hc_width,
                )
            };
            if let Err(err) = stage_embed_slice(&token_ids[tok_start..tok_end], chunk_inputs) {
                record_error(0, chunk_idx, err);
                return;
            }
            if let Some((ple_host, ple_ids, ple_ptr, heads, ple_embed)) = ple_parts {
                // SAFETY: checked_mul verified `tokens * ple_embed == ple_out.len()` without
                // overflow, and chunks strictly partition `0..tokens` into disjoint ranges.
                let chunk_ple = unsafe {
                    std::slice::from_raw_parts_mut(
                        ple_ptr.as_ptr().add(tok_start * ple_embed),
                        tok_len * ple_embed,
                    )
                };
                if let Err(err) = ple_host.gather_dequant_into_prefetched(
                    &ple_ids[tok_start * heads..tok_end * heads],
                    chunk_ple,
                ) {
                    record_error(1, chunk_idx, err);
                }
            }
        });

        if let Some((_, err)) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    /// Wave v16 (Neon A3): Parallel gather of 1x BF16 embeddings (`[tokens, hidden_size]`) and
    /// raw FP8 PLE rows (`[tokens, ple_embed]` u8) for GPU-side broadcast + LUT dequantization.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_embed_1x_and_ple_raw_fp8_parallel(
        &self,
        token_ids: &[i64],
        embed_table: &[u8],
        hidden_size: usize,
        embed_1x_out: &mut [u16],
        ple: Option<(&PleHost, &[i64], &mut [u8])>,
        prefetch_madvise: bool,
    ) -> Result<(), String> {
        let tokens = token_ids.len();
        if hidden_size == 0 {
            return Err("embedding dimensions must be non-zero".to_owned());
        }
        let row_bytes = hidden_size
            .checked_mul(2)
            .ok_or_else(|| "embedding row byte length overflow".to_owned())?;
        let expected_embed_len = tokens
            .checked_mul(hidden_size)
            .ok_or_else(|| "embedding staging buffer length overflow".to_owned())?;
        if embed_1x_out.len() != expected_embed_len {
            return Err("embedding 1x staging buffer has the wrong length".to_owned());
        }
        let ple_meta = if let Some((ple_host, ple_ids, ref ple_fp8_out)) = ple {
            let heads = ple_host.hash.heads();
            let ple_embed = heads
                .checked_mul(ple_host.row_bytes())
                .ok_or_else(|| "PLE embedding width overflow".to_owned())?;
            let expected_ple_ids = tokens
                .checked_mul(heads)
                .ok_or_else(|| "PLE id count overflow".to_owned())?;
            let expected_ple_out = tokens
                .checked_mul(ple_embed)
                .ok_or_else(|| "PLE raw gather buffer length overflow".to_owned())?;
            if ple_ids.len() != expected_ple_ids || ple_fp8_out.len() != expected_ple_out {
                return Err("PLE raw gather buffer has the wrong length".to_owned());
            }
            Some((heads, ple_embed))
        } else {
            None
        };
        if tokens == 0 {
            return Ok(());
        }
        let vocab = embed_table.len() / row_bytes;
        let stage_embed_slice = |ids: &[i64], out: &mut [u16]| -> Result<(), String> {
            const EMBED_PREFETCH_DIST: usize = 2;
            #[cfg(target_arch = "x86_64")]
            for &id in ids.iter().take(EMBED_PREFETCH_DIST) {
                prefetch_embed_row_l1(embed_table, id, row_bytes);
            }
            for (i, (&id, target)) in ids
                .iter()
                .zip(out.chunks_exact_mut(hidden_size))
                .enumerate()
            {
                #[cfg(target_arch = "x86_64")]
                if let Some(&ahead_id) = ids.get(i + EMBED_PREFETCH_DIST) {
                    prefetch_embed_row_l1(embed_table, ahead_id, row_bytes);
                }
                let uid = usize::try_from(id)
                    .ok()
                    .filter(|&u| u < vocab)
                    .ok_or_else(|| format!("token id {id} is outside the embedding table"))?;
                embed_token_row(embed_table, uid as i64, hidden_size, target);
            }
            Ok(())
        };

        if tokens < PARALLEL_TOKEN_THRESHOLD || self.gather_threads <= 1 {
            if prefetch_madvise {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                for &id in token_ids {
                    prefetch_embed_row_madvise(embed_table, id, row_bytes);
                }
                if let Some((ple_host, ple_ids, _)) = &ple {
                    ple_host.prefetch(ple_ids);
                }
            }
            stage_embed_slice(token_ids, embed_1x_out)?;
            if let Some((ple_host, ple_ids, ple_fp8_out)) = ple {
                ple_host.gather_raw_prefetched(ple_ids, ple_fp8_out)?;
            }
            return Ok(());
        }

        let num_chunks = self.gather_threads.min(tokens / 2).max(2);
        let base = tokens / num_chunks;
        let rem = tokens % num_chunks;
        let embed_ptr = SendMutPtr(embed_1x_out.as_mut_ptr());
        let ple_parts = ple.map(|(ple_host, ple_ids, ple_fp8_out)| {
            let (heads, ple_embed) = ple_meta.expect("ple metadata");
            (
                ple_host,
                ple_ids,
                SendMutPtr(ple_fp8_out.as_mut_ptr()),
                heads,
                ple_embed,
            )
        });
        let first_error: Mutex<Option<((u8, usize), String)>> = Mutex::new(None);
        let record_error = |phase: u8, chunk_idx: usize, err: String| {
            let key = (phase, chunk_idx);
            let mut slot = first_error.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|(prev, _)| key < *prev) {
                *slot = Some((key, err));
            }
        };

        self.run_parallel(num_chunks, |chunk_idx, _total_chunks| {
            let tok_start = chunk_idx * base + chunk_idx.min(rem);
            let tok_len = base + usize::from(chunk_idx < rem);
            let tok_end = tok_start + tok_len;
            if prefetch_madvise {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                for &id in &token_ids[tok_start..tok_end] {
                    prefetch_embed_row_madvise(embed_table, id, row_bytes);
                }
                if let Some((ple_host, ple_ids, _, heads, _)) = ple_parts {
                    ple_host.prefetch(&ple_ids[tok_start * heads..tok_end * heads]);
                }
            }
            let chunk_embed = unsafe {
                std::slice::from_raw_parts_mut(
                    embed_ptr.as_ptr().add(tok_start * hidden_size),
                    tok_len * hidden_size,
                )
            };
            if let Err(err) = stage_embed_slice(&token_ids[tok_start..tok_end], chunk_embed) {
                record_error(0, chunk_idx, err);
                return;
            }
            if let Some((ple_host, ple_ids, ple_ptr, heads, ple_embed)) = ple_parts {
                let chunk_ple = unsafe {
                    std::slice::from_raw_parts_mut(
                        ple_ptr.as_ptr().add(tok_start * ple_embed),
                        tok_len * ple_embed,
                    )
                };
                if let Err(err) = ple_host
                    .gather_raw_prefetched(&ple_ids[tok_start * heads..tok_end * heads], chunk_ple)
                {
                    record_error(1, chunk_idx, err);
                }
            }
        });

        if let Some((_, err)) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    /// Parallel PLE gather+dequantization fallback when embeddings are not fused (e.g.
    /// `tokens_bf16` provided or mixed batch). Below [`PARALLEL_PLE_ROW_THRESHOLD`] rows,
    /// runs inline with zero condvar wakeups.
    ///
    /// When `prefetch_madvise` is `true`, each worker issues `madvise(MADV_WILLNEED)` for
    /// its disjoint slice of PLE rows in parallel before gathering and dequantizing them.
    pub fn gather_dequant_parallel_with(
        &self,
        ple: &PleHost,
        ids: &[i64],
        out: &mut [u16],
        prefetch_madvise: bool,
    ) -> Result<(), String> {
        let row_bytes = ple.row_bytes();
        let expected_len = ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| "PLE gather buffer length overflow".to_owned())?;
        if out.len() != expected_len {
            return Err("PLE gather buffer has the wrong length".to_owned());
        }
        if ids.len() < PARALLEL_PLE_ROW_THRESHOLD || self.gather_threads <= 1 {
            if prefetch_madvise && !ids.is_empty() {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                ple.prefetch(ids);
            }
            return ple.gather_dequant_into_prefetched(ids, out);
        }
        let rows = ids.len();
        let num_chunks = self.gather_threads.min(rows / 8).max(2);
        let base = rows / num_chunks;
        let rem = rows % num_chunks;
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let first_error: Mutex<Option<(usize, String)>> = Mutex::new(None);
        self.run_parallel(num_chunks, |chunk_idx, _total_chunks| {
            let row_start = chunk_idx * base + chunk_idx.min(rem);
            let row_len = base + usize::from(chunk_idx < rem);
            let row_end = row_start + row_len;
            if prefetch_madvise {
                #[cfg(test)]
                self.madvise_chunks.fetch_add(1, Ordering::Relaxed);
                ple.prefetch(&ids[row_start..row_end]);
            }
            // SAFETY: chunks partition `0..rows` into strictly disjoint slices of `out`.
            let chunk_out = unsafe {
                std::slice::from_raw_parts_mut(
                    out_ptr.as_ptr().add(row_start * row_bytes),
                    row_len * row_bytes,
                )
            };
            if let Err(err) =
                ple.gather_dequant_into_prefetched(&ids[row_start..row_end], chunk_out)
            {
                let mut slot = first_error.lock().unwrap_or_else(|e| e.into_inner());
                if slot.as_ref().is_none_or(|(prev, _)| chunk_idx < *prev) {
                    *slot = Some((chunk_idx, err));
                }
            }
        });
        if let Some((_, err)) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    /// Copies pre-gathered 1x BF16 embedding rows (`[tokens, hidden_size]`), broadcasting
    /// each row `hc_streams` times into `inputs_out` (`[tokens, hidden_size * hc_streams]`),
    /// together with optional pre-gathered PLE rows (`[tokens, ple_embed]`) into `ple_out`
    /// in one single-wake parallel pass across `gather_threads` chunks (Wave Q16).
    pub fn copy_prestaged_embed_and_ple_parallel(
        &self,
        embed_in: &[u16],
        hidden_size: usize,
        hc_streams: usize,
        inputs_out: &mut [u16],
        ple: Option<(&[u16], &mut [u16], usize)>,
    ) -> Result<(), String> {
        if hidden_size == 0 || hc_streams == 0 {
            return Err("embedding dimensions must be non-zero".to_owned());
        }
        if !embed_in.len().is_multiple_of(hidden_size) {
            return Err("pre-staged embedding buffer has the wrong length".to_owned());
        }
        let tokens = embed_in.len() / hidden_size;
        let hc_width = hidden_size
            .checked_mul(hc_streams)
            .ok_or_else(|| "embedding HC width overflow".to_owned())?;
        let expected_inputs_len = tokens
            .checked_mul(hc_width)
            .ok_or_else(|| "embedding staging buffer length overflow".to_owned())?;
        if inputs_out.len() != expected_inputs_len {
            return Err("embedding staging buffer has the wrong length".to_owned());
        }
        if let Some((ple_in, ref ple_out, ple_embed)) = ple {
            if ple_embed == 0 {
                return Err("PLE embedding width must be non-zero".to_owned());
            }
            let expected_ple = tokens
                .checked_mul(ple_embed)
                .ok_or_else(|| "PLE staging buffer length overflow".to_owned())?;
            if ple_in.len() != expected_ple || ple_out.len() != expected_ple {
                return Err("PLE staging buffer has the wrong length".to_owned());
            }
        }
        if tokens == 0 {
            return Ok(());
        }
        let copy_embed_slice = |src: &[u16], dst: &mut [u16]| {
            for (row, target) in src
                .chunks_exact(hidden_size)
                .zip(dst.chunks_exact_mut(hc_width))
            {
                for stream in target.chunks_exact_mut(hidden_size) {
                    stream.copy_from_slice(row);
                }
            }
        };
        if tokens < PARALLEL_TOKEN_THRESHOLD || self.gather_threads <= 1 {
            copy_embed_slice(embed_in, inputs_out);
            if let Some((ple_in, ple_out, _)) = ple {
                ple_out.copy_from_slice(ple_in);
            }
            return Ok(());
        }
        let num_chunks = self.gather_threads.min(tokens / 2).max(2);
        let base = tokens / num_chunks;
        let rem = tokens % num_chunks;
        let inputs_ptr = SendMutPtr(inputs_out.as_mut_ptr());
        let ple_parts = ple.map(|(ple_in, ple_out, ple_embed)| {
            (ple_in, SendMutPtr(ple_out.as_mut_ptr()), ple_embed)
        });
        self.run_parallel(num_chunks, |chunk_idx, _total_chunks| {
            let tok_start = chunk_idx * base + chunk_idx.min(rem);
            let tok_len = base + usize::from(chunk_idx < rem);
            let tok_end = tok_start + tok_len;
            // SAFETY: checked_mul verified `tokens * hc_width == inputs_out.len()` without
            // overflow, and chunks strictly partition `0..tokens` into disjoint ranges.
            let chunk_inputs = unsafe {
                std::slice::from_raw_parts_mut(
                    inputs_ptr.as_ptr().add(tok_start * hc_width),
                    tok_len * hc_width,
                )
            };
            copy_embed_slice(
                &embed_in[tok_start * hidden_size..tok_end * hidden_size],
                chunk_inputs,
            );
            if let Some((ple_in, ple_ptr, ple_embed)) = ple_parts {
                // SAFETY: checked_mul verified `tokens * ple_embed == ple_out.len()` without
                // overflow, and chunks strictly partition `0..tokens` into disjoint ranges.
                let chunk_ple = unsafe {
                    std::slice::from_raw_parts_mut(
                        ple_ptr.as_ptr().add(tok_start * ple_embed),
                        tok_len * ple_embed,
                    )
                };
                chunk_ple.copy_from_slice(&ple_in[tok_start * ple_embed..tok_end * ple_embed]);
            }
        });
        Ok(())
    }
}

impl Default for PleGatherPool {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl Drop for PleGatherPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.active_helpers > 0 {
                state = self
                    .shared
                    .done_cv
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
            state.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        self.prefetch_shared
            .shutdown_flag
            .store(true, Ordering::Release);
        {
            let mut queue = self
                .prefetch_shared
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            queue.shutdown = true;
            queue.tasks.clear();
            self.prefetch_shared.cv.notify_all();
        }
        for handle in self.prefetch_workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Lightweight cloneable handle to submit asynchronous speculative PLE/embedding
/// prefetches from another thread (e.g. GPU 1's verify/draft pipeline worker).
#[derive(Clone)]
pub struct PlePrefetcher(Arc<PleGatherPool>);

impl PlePrefetcher {
    pub fn from_pool(pool: Arc<PleGatherPool>) -> Self {
        Self(pool)
    }

    pub fn prefetch_async(&self, items: Vec<PrefetchRequest>) {
        self.0.prefetch_async(items);
    }

    pub fn prefetch_batches_submitted(&self) -> u64 {
        self.0.prefetch_batches_submitted()
    }

    pub fn prefetch_tokens_submitted(&self) -> u64 {
        self.0.prefetch_tokens_submitted()
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PleHost>();
    assert_send_sync::<EmbedHostRef>();
    assert_send_sync::<PleGatherPool>();
    assert_send_sync::<PlePrefetcher>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn ngram_ids_match_the_numpy_golden_case() {
        // tests/test_reference_layer0.py GOLDEN_NGRAM_IDS (computed there by the CPU shift path).
        let hash = NgramHash::new(
            vec![0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D],
            vec![11, 13, 17, 19],
            vec![0, 11, 24, 41],
            7,
        )
        .unwrap();
        assert_eq!(
            hash.ids(&[3, 7, 5, 9], &[1, 2]),
            [1, 12, 36, 59, 6, 14, 33, 56, 0, 22, 35, 57, 5, 14, 26, 46]
        );
        assert_eq!(hash.advance(&[1, 2], &[3]), [2, 3]);
        assert_eq!(hash.advance(&[1, 2], &[3, 7, 5]), [7, 5]);
    }

    #[test]
    fn ids_into_edge_cases_and_heap_fallback() {
        let hash = NgramHash::new(
            vec![3, 5, 7],
            vec![101, 103, 107, 109],
            vec![0, 101, 204, 311],
            999,
        )
        .unwrap();
        // Empty tokens appends nothing.
        let mut out = vec![42];
        hash.ids_into(&[], &[1, 2], &mut out);
        assert_eq!(out, [42]);
        // Single token and multi-token append to non-empty buffer.
        let one = hash.ids(&[12], &[1, 2]);
        hash.ids_into(&[12], &[1, 2], &mut out);
        assert_eq!(out[0], 42);
        assert_eq!(&out[1..], one.as_slice());

        // >64 heads exercises the heap fallback path and matches manual modulo arithmetic.
        let heads = 70usize;
        let big = NgramHash::new(
            vec![3, 5, 7],
            vec![101; heads],
            (0..heads).map(|i| (i * 101) as i64).collect(),
            999,
        )
        .unwrap();
        let got = big.ids(&[12, 999, 45], &[1, 2]);
        assert_eq!(got.len(), 3 * heads);
        let mut appended = vec![7];
        big.ids_into(&[12, 999, 45], &[1, 2], &mut appended);
        assert_eq!(&appended[1..], got.as_slice());
    }

    #[test]
    fn fused_gather_dequant_matches_serial_bit_for_bit() {
        use crate::execution_package::{HostTensorDescriptor, Layout, sha256};
        use std::num::NonZeroU64;

        let dir = std::env::temp_dir().join(format!("sm80-ple-fused-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let row_bytes = 16usize;
        let shard_rows = 64usize;
        let shard0: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let shard1: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 53 + 29) % 256) as u8)
            .collect();
        std::fs::write(dir.join("s0.bin"), &shard0).unwrap();
        std::fs::write(dir.join("s1.bin"), &shard1).unwrap();
        let make_desc = |name: &str, file: &str, data: &[u8]| HostTensorDescriptor {
            name: name.to_owned(),
            dtype: DType::Fp8E4m3,
            shape: vec![
                NonZeroU64::new(shard_rows as u64).unwrap(),
                NonZeroU64::new(row_bytes as u64).unwrap(),
            ],
            layout: Layout::RowMajor,
            file: file.to_owned(),
            offset: 0,
            byte_length: data.len() as u64,
            sha256: sha256(data),
        };
        let host = Arc::new(
            HostTensors::open(
                &[
                    make_desc("s0", "s0.bin", &shard0),
                    make_desc("s1", "s1.bin", &shard1),
                ],
                &dir,
            )
            .unwrap(),
        );
        let scale = 0.125f32;
        let ple = PleHost {
            hash: NgramHash::new(vec![3, 5], vec![128], vec![0], 0).unwrap(),
            scale,
            bf16: std::array::from_fn(|b| f32_to_bf16(decode_fp8_e4m3(b as u8) * scale)),
            shards: vec![
                host.tensor_ref("s0").unwrap(),
                host.tensor_ref("s1").unwrap(),
            ],
            host,
            shard_rows,
            row_bytes,
        };
        for count in [0usize, 1, 17, 127, 128, 129, 333] {
            let ids: Vec<i64> = (0..count).map(|i| ((i * 19 + 7) % 128) as i64).collect();
            let mut fp8 = vec![0u8; count * row_bytes];
            let mut expected = vec![0u16; count * row_bytes];
            ple.gather(&ids, &mut fp8).unwrap();
            ple.dequantize(&fp8, &mut expected);
            let mut got = vec![0u16; count * row_bytes];
            ple.gather_dequant_into(&ids, &mut got).unwrap();
            assert_eq!(got, expected, "count={count}");
        }
        // Out-of-bounds and negative ids return Err.
        for bad_id in [-1i64, 999] {
            let mut bad_ids = vec![0i64; 16];
            bad_ids[7] = bad_id;
            let mut out = vec![0u16; 16 * row_bytes];
            assert!(ple.gather_dequant_into(&bad_ids, &mut out).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_test_ple(
        tag: &str,
        heads: usize,
        row_bytes: usize,
        shard_rows: usize,
    ) -> (std::path::PathBuf, PleHost) {
        use crate::execution_package::{HostTensorDescriptor, Layout, sha256};
        use std::num::NonZeroU64;

        let dir = std::env::temp_dir().join(format!("sm80-ple-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shard0: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let shard1: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 53 + 29) % 256) as u8)
            .collect();
        std::fs::write(dir.join("s0.bin"), &shard0).unwrap();
        std::fs::write(dir.join("s1.bin"), &shard1).unwrap();
        let make_desc = |name: &str, file: &str, data: &[u8]| HostTensorDescriptor {
            name: name.to_owned(),
            dtype: DType::Fp8E4m3,
            shape: vec![
                NonZeroU64::new(shard_rows as u64).unwrap(),
                NonZeroU64::new(row_bytes as u64).unwrap(),
            ],
            layout: Layout::RowMajor,
            file: file.to_owned(),
            offset: 0,
            byte_length: data.len() as u64,
            sha256: sha256(data),
        };
        let host = Arc::new(
            HostTensors::open(
                &[
                    make_desc("s0", "s0.bin", &shard0),
                    make_desc("s1", "s1.bin", &shard1),
                ],
                &dir,
            )
            .unwrap(),
        );
        let scale = 0.125f32;
        let total_rows = (shard_rows * 2) as i64;
        let ple = PleHost {
            hash: NgramHash::new(
                vec![3, 5],
                vec![total_rows / heads as i64; heads],
                (0..heads)
                    .map(|h| (h as i64) * (total_rows / heads as i64))
                    .collect(),
                0,
            )
            .unwrap(),
            scale,
            bf16: std::array::from_fn(|b| f32_to_bf16(decode_fp8_e4m3(b as u8) * scale)),
            shards: vec![
                host.tensor_ref("s0").unwrap(),
                host.tensor_ref("s1").unwrap(),
            ],
            host,
            shard_rows,
            row_bytes,
        };
        (dir, ple)
    }

    #[test]
    fn fast_ple_pool_matches_serial_bit_for_bit_across_counts_and_threads() {
        let heads = 8usize;
        let row_bytes = 320usize;
        let shard_rows = 64usize;
        let total_ple_rows = shard_rows * 2;
        let ple_embed = heads * row_bytes;
        let hidden_size = 64usize;
        let hc_streams = 4usize;
        let hc_width = hidden_size * hc_streams;
        let vocab = 37usize;
        let embed_table: Vec<u8> = (0..(vocab * hidden_size))
            .flat_map(|i| (((i * 251 + 17) & 0xFFFF) as u16).to_le_bytes())
            .collect();

        let (dir, ple) = make_test_ple("pool-parity", heads, row_bytes, shard_rows);
        assert!((2..=8).contains(&default_gather_threads()));

        for threads in [1usize, 2, 4, 8] {
            let pool = PleGatherPool::with_threads(threads);
            assert_eq!(pool.gather_threads(), threads);

            for tokens in [0usize, 1, 5, 7, 8, 9, 17, 40, 80, 160, 256] {
                let token_ids: Vec<i64> =
                    (0..tokens).map(|i| ((i * 7 + 3) % vocab) as i64).collect();
                let ple_ids: Vec<i64> = (0..(tokens * heads))
                    .map(|i| ((i * 19 + 5) % total_ple_rows) as i64)
                    .collect();

                // Serial reference: embed_token_row + gather + dequantize.
                let mut expected_inputs = vec![0u16; tokens * hc_width];
                for (tok, &id) in token_ids.iter().enumerate() {
                    embed_token_row(
                        &embed_table,
                        id,
                        hidden_size,
                        &mut expected_inputs[tok * hc_width..(tok + 1) * hc_width],
                    );
                }
                let mut fp8 = vec![0u8; tokens * ple_embed];
                let mut expected_ple = vec![0u16; tokens * ple_embed];
                ple.gather(&ple_ids, &mut fp8).unwrap();
                ple.dequantize(&fp8, &mut expected_ple);

                // Direct prefetched gather+dequant matches serial bit-for-bit.
                let mut got_prefetched = vec![0u16; tokens * ple_embed];
                ple.gather_dequant_into_prefetched(&ple_ids, &mut got_prefetched)
                    .unwrap();
                assert_eq!(
                    got_prefetched, expected_ple,
                    "prefetched mismatch tokens={tokens}"
                );

                // Single-wake fused embed + PLE staging (both decode prefetch_madvise=false
                // and prefill prefetch_madvise=true must match serial bit-for-bit).
                for prefetch_madvise in [false, true] {
                    let before_dispatches = pool.dispatch_count();
                    let before_madvise = pool.madvise_chunks();
                    let mut got_inputs = vec![0xBEEFu16; tokens * hc_width];
                    let mut got_ple = vec![0xCAFEu16; tokens * ple_embed];
                    pool.stage_embed_and_ple_parallel(
                        &token_ids,
                        &embed_table,
                        hidden_size,
                        hc_streams,
                        &mut got_inputs,
                        Some((&ple, &ple_ids, &mut got_ple)),
                        prefetch_madvise,
                    )
                    .unwrap();
                    let dispatches = pool.dispatch_count() - before_dispatches;
                    let expected_dispatches =
                        usize::from(tokens >= PARALLEL_TOKEN_THRESHOLD && threads > 1);
                    assert_eq!(
                        dispatches, expected_dispatches,
                        "fused dispatch count threads={threads} tokens={tokens} madvise={prefetch_madvise}"
                    );
                    let madvise_delta = pool.madvise_chunks() - before_madvise;
                    if prefetch_madvise && tokens > 0 {
                        assert!(
                            madvise_delta >= 1,
                            "expected madvise chunks threads={threads} tokens={tokens}"
                        );
                    } else {
                        assert_eq!(
                            madvise_delta, 0,
                            "unexpected madvise chunks threads={threads} tokens={tokens}"
                        );
                    }
                    assert_eq!(
                        got_inputs, expected_inputs,
                        "fused inputs mismatch threads={threads} tokens={tokens} madvise={prefetch_madvise}"
                    );
                    assert_eq!(
                        got_ple, expected_ple,
                        "fused ple mismatch threads={threads} tokens={tokens} madvise={prefetch_madvise}"
                    );
                }

                // Embed-only path (ple = None).
                let mut got_embed_only = vec![0xDEADu16; tokens * hc_width];
                pool.stage_embed_and_ple_parallel(
                    &token_ids,
                    &embed_table,
                    hidden_size,
                    hc_streams,
                    &mut got_embed_only,
                    None,
                    false,
                )
                .unwrap();
                assert_eq!(
                    got_embed_only, expected_inputs,
                    "embed-only mismatch threads={threads} tokens={tokens}"
                );

                // Fallback PLE-only parallel gather (both prefetch_madvise=false and true).
                for prefetch_madvise in [false, true] {
                    let before_ple_dispatches = pool.dispatch_count();
                    let mut got_ple_only = vec![0xABCDu16; tokens * ple_embed];
                    pool.gather_dequant_parallel_with(
                        &ple,
                        &ple_ids,
                        &mut got_ple_only,
                        prefetch_madvise,
                    )
                    .unwrap();
                    let ple_dispatches = pool.dispatch_count() - before_ple_dispatches;
                    let expected_ple_dispatches =
                        usize::from(ple_ids.len() >= PARALLEL_PLE_ROW_THRESHOLD && threads > 1);
                    assert_eq!(
                        ple_dispatches, expected_ple_dispatches,
                        "ple-only dispatch count threads={threads} tokens={tokens} madvise={prefetch_madvise}"
                    );
                    assert_eq!(
                        got_ple_only, expected_ple,
                        "ple-only mismatch threads={threads} tokens={tokens} madvise={prefetch_madvise}"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_ple_pool_reports_lowest_index_error_deterministically() {
        let heads = 8usize;
        let row_bytes = 16usize;
        let shard_rows = 32usize;
        let ple_embed = heads * row_bytes;
        let hidden_size = 16usize;
        let hc_streams = 4usize;
        let hc_width = hidden_size * hc_streams;
        let embed_table = vec![0u8; 16 * hidden_size * 2];
        let (dir, ple) = make_test_ple("pool-errors", heads, row_bytes, shard_rows);
        let pool = PleGatherPool::with_threads(4);

        // Inline path (< 8 tokens) and parallel path (>= 8 tokens) both pick the lowest bad index.
        for tokens in [5usize, 16usize, 40usize] {
            let token_ids = vec![0i64; tokens];
            let mut ple_ids = vec![0i64; tokens * heads];
            // Put two distinct invalid ids in different chunks: the lower index (-7) must win.
            ple_ids[2 * heads + 3] = -7;
            ple_ids[(tokens - 1) * heads + 5] = 9999;

            let mut inputs_out = vec![0u16; tokens * hc_width];
            let mut ple_out = vec![0u16; tokens * ple_embed];
            let err = pool
                .stage_embed_and_ple_parallel(
                    &token_ids,
                    &embed_table,
                    hidden_size,
                    hc_streams,
                    &mut inputs_out,
                    Some((&ple, &ple_ids, &mut ple_out)),
                    false,
                )
                .unwrap_err();
            assert!(
                err.contains("-7"),
                "tokens={tokens}: expected lowest-index error (-7), got {err}"
            );

            let err_ple = pool
                .gather_dequant_parallel_with(&ple, &ple_ids, &mut ple_out, false)
                .unwrap_err();
            assert!(
                err_ple.contains("-7"),
                "tokens={tokens}: expected lowest-index PLE-only error (-7), got {err_ple}"
            );

            // Reverse: out-of-bounds positive id first, negative later.
            ple_ids.fill(0);
            ple_ids[1 * heads + 1] = 8888;
            ple_ids[(tokens - 1) * heads + 2] = -3;
            let err2 = pool
                .stage_embed_and_ple_parallel(
                    &token_ids,
                    &embed_table,
                    hidden_size,
                    hc_streams,
                    &mut inputs_out,
                    Some((&ple, &ple_ids, &mut ple_out)),
                    true,
                )
                .unwrap_err();
            assert!(
                err2.contains("8888"),
                "tokens={tokens}: expected lowest-index error (8888), got {err2}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_ple_pool_drop_and_panic_guard_cleanly_join_helpers() {
        // Repeated create / run / drop must never hang or leak threads.
        for threads in [1usize, 2, 4, 8] {
            let pool = PleGatherPool::with_threads(threads);
            let sum = AtomicUsize::new(0);
            pool.run_parallel(threads, |chunk, _total| {
                sum.fetch_add(chunk + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), threads * (threads + 1) / 2);
            drop(pool);
        }

        // Caller panic and worker panic both wait for helpers and keep the pool healthy.
        let pool = PleGatherPool::with_threads(4);
        let helpers_done = AtomicUsize::new(0);
        let caller_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_parallel(4, |chunk, _| {
                if chunk == 0 {
                    panic!("simulated caller panic");
                }
                helpers_done.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(caller_panic.is_err());
        assert_eq!(
            helpers_done.load(Ordering::Relaxed),
            3,
            "RunGuard must wait for all helpers before unwinding"
        );

        let worker_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_parallel(4, |chunk, _| {
                if chunk == 2 {
                    panic!("simulated worker panic");
                }
            });
        }));
        assert!(worker_panic.is_err());

        // Pool remains usable after caught panics and drops cleanly.
        let ok = AtomicUsize::new(0);
        pool.run_parallel(4, |_, _| {
            ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn fast_ple_pool_rejects_overflow_zero_dims_and_preserves_embed_error_precedence() {
        let pool = PleGatherPool::with_threads(4);
        let token_ids = [0i64; 8];
        let mut small_buf = [0u16; 8];

        // Wrapping multiplication (8 * ((1 << 61) + 1) == 8 mod 2^64 on 64-bit) must return Err.
        let wrap_hidden = (usize::MAX / 8).wrapping_add(2);
        let err = pool
            .stage_embed_and_ple_parallel(
                &token_ids,
                &[0u8; 64],
                wrap_hidden,
                1,
                &mut small_buf,
                None,
                false,
            )
            .unwrap_err();
        assert!(
            err.contains("overflow") || err.contains("wrong length"),
            "got {err}"
        );

        // Zero hidden_size or hc_streams must return Err rather than panicking in chunks_exact_mut(0).
        let mut empty_buf = [];
        assert!(
            pool.stage_embed_and_ple_parallel(
                &token_ids,
                &[0u8; 64],
                0,
                4,
                &mut empty_buf,
                None,
                false,
            )
            .is_err()
        );
        assert!(
            pool.stage_embed_and_ple_parallel(
                &token_ids,
                &[0u8; 64],
                4,
                0,
                &mut empty_buf,
                None,
                false,
            )
            .is_err()
        );

        // embed_token_row must never silently wrap negative/huge ids in release builds.
        let neg_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = [0u16; 2];
            embed_token_row(&[0u8; 16], -(1i64 << 62), 2, &mut dst);
        }));
        assert!(neg_panic.is_err());

        // Simultaneous chunk-0 PLE error and chunk-2 embed error must report embed error on BOTH
        // inline (1 thread) and parallel (4 threads) paths.
        let (dir, ple) = make_test_ple("prec", 8, 16, 64);
        let hidden_size = 8usize;
        let hc_streams = 4usize;
        let embed_table = vec![0u8; 64 * hidden_size * 2];
        let heads = ple.hash.heads();
        let ple_embed = heads * ple.row_bytes();
        let mut bad_tokens = vec![0i64; 16];
        bad_tokens[12] = 99999; // chunk 3 embed error
        let mut bad_ple_ids = vec![0i64; 16 * heads];
        bad_ple_ids[0] = -5; // chunk 0 PLE error
        let mut inputs_inline = vec![0u16; 16 * hidden_size * hc_streams];
        let mut ple_inline = vec![0u16; 16 * ple_embed];
        let err_inline = PleGatherPool::with_threads(1)
            .stage_embed_and_ple_parallel(
                &bad_tokens,
                &embed_table,
                hidden_size,
                hc_streams,
                &mut inputs_inline,
                Some((&ple, &bad_ple_ids, &mut ple_inline)),
                false,
            )
            .unwrap_err();
        let mut inputs_par = vec![0u16; 16 * hidden_size * hc_streams];
        let mut ple_par = vec![0u16; 16 * ple_embed];
        let err_par = pool
            .stage_embed_and_ple_parallel(
                &bad_tokens,
                &embed_table,
                hidden_size,
                hc_streams,
                &mut inputs_par,
                Some((&ple, &bad_ple_ids, &mut ple_par)),
                true,
            )
            .unwrap_err();
        assert_eq!(err_inline, err_par);
        assert!(
            err_par.contains("99999"),
            "expected embed error, got {err_par}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_test_ple_and_embed(
        tag: &str,
    ) -> (std::path::PathBuf, Arc<PleHost>, EmbedHostRef, Vec<u8>) {
        use crate::execution_package::{HostTensorDescriptor, Layout, sha256};
        use std::num::NonZeroU64;

        let dir = std::env::temp_dir().join(format!("sm80-ple-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let row_bytes = 16usize;
        let shard_rows = 64usize;
        let shard0: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let shard1: Vec<u8> = (0..(shard_rows * row_bytes))
            .map(|i| ((i * 53 + 29) % 256) as u8)
            .collect();
        let embed_vocab = 128usize;
        let embed_row_bytes = 64usize; // 32 BF16 values per row
        let embed_data: Vec<u8> = (0..(embed_vocab * embed_row_bytes))
            .map(|i| ((i * 17 + 3) % 256) as u8)
            .collect();
        std::fs::write(dir.join("s0.bin"), &shard0).unwrap();
        std::fs::write(dir.join("s1.bin"), &shard1).unwrap();
        std::fs::write(dir.join("embed.bin"), &embed_data).unwrap();
        let make_desc =
            |name: &str, file: &str, dtype: DType, rows: usize, cols: usize, data: &[u8]| {
                HostTensorDescriptor {
                    name: name.to_owned(),
                    dtype,
                    shape: vec![
                        NonZeroU64::new(rows as u64).unwrap(),
                        NonZeroU64::new(cols as u64).unwrap(),
                    ],
                    layout: Layout::RowMajor,
                    file: file.to_owned(),
                    offset: 0,
                    byte_length: data.len() as u64,
                    sha256: sha256(data),
                }
            };
        let host = Arc::new(
            HostTensors::open(
                &[
                    make_desc(
                        "s0",
                        "s0.bin",
                        DType::Fp8E4m3,
                        shard_rows,
                        row_bytes,
                        &shard0,
                    ),
                    make_desc(
                        "s1",
                        "s1.bin",
                        DType::Fp8E4m3,
                        shard_rows,
                        row_bytes,
                        &shard1,
                    ),
                    make_desc(
                        "embed",
                        "embed.bin",
                        DType::Bf16,
                        embed_vocab,
                        embed_row_bytes / 2,
                        &embed_data,
                    ),
                ],
                &dir,
            )
            .unwrap(),
        );
        let scale = 0.125f32;
        let ple = Arc::new(PleHost {
            hash: NgramHash::new(vec![3, 5, 7], vec![64, 64], vec![0, 64], 0).unwrap(),
            scale,
            bf16: std::array::from_fn(|b| f32_to_bf16(decode_fp8_e4m3(b as u8) * scale)),
            shards: vec![
                host.tensor_ref("s0").unwrap(),
                host.tensor_ref("s1").unwrap(),
            ],
            host: Arc::clone(&host),
            shard_rows,
            row_bytes,
        });
        let embed = EmbedHostRef::new(
            Arc::clone(&host),
            host.tensor_ref("embed").unwrap(),
            embed_row_bytes,
        );
        (dir, ple, embed, embed_data)
    }

    #[test]
    fn ple_prefetcher_async_bounds_drop_oldest_and_clean_shutdown() {
        let (dir, ple, embed, embed_data) = make_test_ple_and_embed("prefetch-async");

        // No host tables -> 0 prefetch threads; host tables -> strictly capped at MAX_PREFETCH_THREADS (2).
        assert_eq!(MAX_PREFETCH_THREADS, 2);
        assert_eq!(default_prefetch_threads(), 2);
        let empty_pool = PleGatherPool::new(None, None);
        assert_eq!(empty_pool.prefetch_threads(), 0);
        drop(empty_pool);

        let capped_pool = PleGatherPool::with_hosts_and_threads(
            Some(Arc::clone(&ple)),
            Some(embed.clone()),
            4,
            8,
        );
        assert_eq!(capped_pool.prefetch_threads(), MAX_PREFETCH_THREADS);
        drop(capped_pool);

        let pool = Arc::new(PleGatherPool::new(
            Some(Arc::clone(&ple)),
            Some(embed.clone()),
        ));
        assert_eq!(pool.prefetch_threads(), MAX_PREFETCH_THREADS);
        let prefetcher = PlePrefetcher::from_pool(Arc::clone(&pool));

        // Concurrent async prefetch submission (with valid, OOB, negative, mismatched context,
        // and empty-token items) alongside active parallel fused staging must never panic or hang.
        let hidden_size = 32usize;
        let hc_streams = 4usize;
        let hc_width = hidden_size * hc_streams;
        let heads = ple.hash.heads();
        let ple_embed = heads * ple.row_bytes();
        let tokens = 32usize;
        let token_ids: Vec<i64> = (0..tokens).map(|i| (i % 128) as i64).collect();
        let ple_ids: Vec<i64> = (0..(tokens * heads)).map(|i| (i % 128) as i64).collect();
        let mut expected_inputs = vec![0u16; tokens * hc_width];
        for (tok, &id) in token_ids.iter().enumerate() {
            embed_token_row(
                &embed_data,
                id,
                hidden_size,
                &mut expected_inputs[tok * hc_width..(tok + 1) * hc_width],
            );
        }
        let mut expected_ple = vec![0u16; tokens * ple_embed];
        ple.gather_dequant_into(&ple_ids, &mut expected_ple)
            .unwrap();

        std::thread::scope(|scope| {
            for t in 0..4 {
                let pf = prefetcher.clone();
                scope.spawn(move || {
                    for iter in 0..25 {
                        let base = (t * 10 + iter) as i64;
                        pf.prefetch_async(vec![
                            PrefetchRequest {
                                context: vec![base % 64, (base + 1) % 64],
                                tokens: vec![(base + 2) % 128, -1, 999999],
                            },
                            PrefetchRequest {
                                context: vec![1], // wrong context len: safely ignored
                                tokens: vec![3, 4],
                            },
                            PrefetchRequest {
                                context: vec![0, 0],
                                tokens: vec![], // empty tokens: safely ignored
                            },
                        ]);
                    }
                });
            }
            let mut got_inputs = vec![0u16; tokens * hc_width];
            let mut got_ple = vec![0u16; tokens * ple_embed];
            for step in 0..20 {
                pool.stage_embed_and_ple_parallel(
                    &token_ids,
                    &embed_data,
                    hidden_size,
                    hc_streams,
                    &mut got_inputs,
                    Some((ple.as_ref(), &ple_ids, &mut got_ple)),
                    step % 2 == 1,
                )
                .unwrap();
                assert_eq!(got_inputs, expected_inputs);
                assert_eq!(got_ple, expected_ple);
            }
        });

        assert_eq!(prefetcher.prefetch_batches_submitted(), 100);
        assert_eq!(prefetcher.prefetch_tokens_submitted(), 500);
        assert_eq!(pool.take_prefetch_log().len(), 100);

        // Deterministic bounded queue drop-oldest check: enqueue 13 single chunks into a
        // max_queue=8 queue without workers draining it -> drops oldest 5, retains newest 8.
        let shared = PrefetchShared {
            queue: Mutex::new(PrefetchQueue {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            shutdown_flag: AtomicBool::new(false),
            max_queue: 8,
            dropped_chunks: AtomicU64::new(0),
        };
        for i in 0..13i64 {
            shared.enqueue_chunks(vec![vec![PrefetchRequest {
                context: vec![0, 0],
                tokens: vec![i],
            }]]);
        }
        assert_eq!(shared.dropped_chunks.load(Ordering::Relaxed), 5);
        let retained: Vec<i64> = shared
            .queue
            .lock()
            .unwrap()
            .tasks
            .iter()
            .map(|chunk| chunk[0].tokens[0])
            .collect();
        assert_eq!(retained, vec![5, 6, 7, 8, 9, 10, 11, 12]);

        drop(prefetcher);
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn advance_and_draft_token_context_2_match_ngram_hash() {
        use crate::executor::generate::draft_token_context_2;

        let hash = NgramHash::new(
            vec![0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D],
            vec![11, 13, 17, 19],
            vec![0, 11, 24, 41],
            7,
        )
        .unwrap();
        let start = [11i64, 22i64];
        for accepted in [
            &[][..],
            &[33][..],
            &[33, 44][..],
            &[33, 7, 55][..],
            &[33, 44, 55, 66, 77][..],
        ] {
            let expected = hash.advance(&start, accepted);
            let actual = advance_ngram_context_2(start, accepted);
            assert_eq!(
                actual.as_slice(),
                expected.as_slice(),
                "accepted={accepted:?}"
            );
        }

        // Verify per-token streaming contexts match full-step NgramHash::ids([bonus, d0, d1, d2, d3]).
        let next_ctx = [101i64, 202i64];
        let bonus = 303i64;
        let drafts = [404i32, 7, 505, 606];
        assert_eq!(draft_token_context_2(next_ctx, bonus, &[]), next_ctx);

        let full_tokens = [
            bonus,
            i64::from(drafts[0]),
            i64::from(drafts[1]),
            i64::from(drafts[2]),
            i64::from(drafts[3]),
        ];
        let full_ids = hash.ids(&full_tokens, &next_ctx);
        let mut streamed_ids = hash.ids(&[bonus], &next_ctx);
        for step in 0..drafts.len() {
            let ctx = draft_token_context_2(next_ctx, bonus, &drafts[..=step]);
            streamed_ids.extend(hash.ids(&[i64::from(drafts[step])], &ctx));
        }
        assert_eq!(streamed_ids, full_ids);
    }

    #[test]
    fn copy_prestaged_embed_and_ple_parallel_matches_fused_stage() {
        let (dir, ple_host) = make_test_ple("copy-prestaged", 4, 8, 64);
        let ple_host = Arc::new(ple_host);
        let hidden = 16usize;
        let hc_streams = 4usize;
        let hc_width = hidden * hc_streams;
        let vocab = 32usize;
        let mut embed_table = vec![0u8; vocab * hidden * 2];
        for (i, pair) in embed_table.chunks_exact_mut(2).enumerate() {
            let bits = (0x3c00u16).wrapping_add((i * 13 + 7) as u16);
            pair.copy_from_slice(&bits.to_le_bytes());
        }
        let ple_embed = ple_host.hash.heads() * ple_host.row_bytes();
        let pool = PleGatherPool::with_threads(4);

        // Cover both inline (< PARALLEL_TOKEN_THRESHOLD) and parallel (>= 8) lengths,
        // with and without PLE.
        for tokens in [0usize, 1, 5, 8, 17, 33] {
            let token_ids: Vec<i64> = (0..tokens).map(|i| ((i * 7 + 3) % vocab) as i64).collect();
            let ple_ids = ple_host.hash.ids(&token_ids, &[2]);

            let mut expected_inputs = vec![0u16; tokens * hc_width];
            let mut expected_ple = vec![0u16; tokens * ple_embed];
            pool.stage_embed_and_ple_parallel(
                &token_ids,
                &embed_table,
                hidden,
                hc_streams,
                &mut expected_inputs,
                Some((ple_host.as_ref(), &ple_ids, &mut expected_ple)),
                false,
            )
            .unwrap();

            // Pre-stage 1x embed + PLE, then broadcast-copy into staging buffers.
            let mut prestaged_embed = vec![0u16; tokens * hidden];
            let mut prestaged_ple = vec![0u16; tokens * ple_embed];
            pool.stage_embed_and_ple_parallel(
                &token_ids,
                &embed_table,
                hidden,
                1,
                &mut prestaged_embed,
                Some((ple_host.as_ref(), &ple_ids, &mut prestaged_ple)),
                false,
            )
            .unwrap();

            let mut actual_inputs = vec![0u16; tokens * hc_width];
            let mut actual_ple = vec![0u16; tokens * ple_embed];
            pool.copy_prestaged_embed_and_ple_parallel(
                &prestaged_embed,
                hidden,
                hc_streams,
                &mut actual_inputs,
                Some((&prestaged_ple, &mut actual_ple, ple_embed)),
            )
            .unwrap();
            assert_eq!(actual_inputs, expected_inputs, "tokens={tokens} inputs");
            assert_eq!(actual_ple, expected_ple, "tokens={tokens} ple");

            // Embed-only path (no PLE).
            let mut actual_inputs_no_ple = vec![0u16; tokens * hc_width];
            pool.copy_prestaged_embed_and_ple_parallel(
                &prestaged_embed,
                hidden,
                hc_streams,
                &mut actual_inputs_no_ple,
                None,
            )
            .unwrap();
            assert_eq!(
                actual_inputs_no_ple, expected_inputs,
                "tokens={tokens} embed-only"
            );
        }

        // Reject malformed buffer sizes cleanly.
        assert!(
            pool.copy_prestaged_embed_and_ple_parallel(
                &[0u16; 3],
                hidden,
                hc_streams,
                &mut [],
                None
            )
            .is_err()
        );
        assert!(
            pool.copy_prestaged_embed_and_ple_parallel(
                &vec![0u16; hidden],
                hidden,
                hc_streams,
                &mut vec![0u16; hc_width - 1],
                None,
            )
            .is_err()
        );

        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ids_into_tree_matches_branch_by_branch_ids_into_including_eos_isolation() {
        let hash = NgramHash::new(
            vec![101, 203, 307],
            vec![997, 991, 983, 977],
            vec![0, 1000, 2000, 3000],
            42, // EOS token id
        )
        .unwrap();
        let context = [11i64, 22i64];

        // 1. Linear chain parity with `ids_into`.
        let chain_tokens = [10i64, 20, 42, 30, 40, 50, 60, 70];
        let chain_parents = [-1i8, 0, 1, 2, 3, 4, 5, 6];
        let mut linear_out = Vec::new();
        let mut tree_out = Vec::new();
        hash.ids_into(&chain_tokens, &context, &mut linear_out);
        hash.ids_into_tree(&chain_tokens, &chain_parents, &context, &mut tree_out);
        assert_eq!(tree_out, linear_out);

        // 2. Branching tree (Fork2) with EOS placed ONLY on node 1: branch 0->6->7 must NOT
        //    inherit EOS clamping from node 1, while node 2 (child of 1) MUST clamp at EOS.
        let fork2_parents = [-1i8, 0, 1, 2, 3, 1, 0, 6];
        let fork2_tokens = [100i64, 42, 200, 201, 202, 205, 300, 301];
        let mut tree_ids = Vec::new();
        hash.ids_into_tree(&fork2_tokens, &fork2_parents, &context, &mut tree_ids);
        let heads = hash.heads();
        for node in 0..fork2_tokens.len() {
            // Reconstruct exact root-to-node path tokens and run scalar `ids_into`.
            let mut path = Vec::new();
            let mut cur = node as i8;
            while cur >= 0 {
                path.push(fork2_tokens[cur as usize]);
                cur = fork2_parents[cur as usize];
            }
            path.reverse();
            let mut expected = Vec::new();
            hash.ids_into(&path, &context, &mut expected);
            let expected_row = &expected[(path.len() - 1) * heads..path.len() * heads];
            let actual_row = &tree_ids[node * heads..(node + 1) * heads];
            assert_eq!(actual_row, expected_row, "node {node} mismatch");
        }
    }
}
