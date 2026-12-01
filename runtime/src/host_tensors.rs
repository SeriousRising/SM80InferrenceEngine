//! Checkpoint-backed package tensors, hash-checked before use. PLE and embeddings use read-only
//! mappings; unchanged device weights use checked `pread` from the same validated files instead
//! of being duplicated in the package or accessed through truncation-unsafe device-range mappings.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use crate::execution_package::{
    DeviceTensorDescriptor, HostTensorDescriptor, PackageError, Sha256,
};
use crate::sha256_mb::sha256_equal_batch;

#[derive(Debug)]
pub enum HostTensorError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Package(PackageError),
}

impl fmt::Display for HostTensorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Package(error) => write!(formatter, "invalid host tensor: {error}"),
        }
    }
}

impl Error for HostTensorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Package(error) => Some(error),
        }
    }
}

/// A read-only private mapping of a whole file.
struct Mapping {
    address: *mut c_void,
    length: usize,
}

// SAFETY: the mapping is read-only and owned; shared references only read it.
unsafe impl Send for Mapping {}
// SAFETY: as above, no interior mutation through the mapping.
unsafe impl Sync for Mapping {}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_RANDOM: i32 = 1;
const MADV_SEQUENTIAL: i32 = 2;
const MADV_WILLNEED: i32 = 3;
#[cfg(all(target_os = "linux", target_arch = "s390x"))]
const POSIX_FADV_DONTNEED: i32 = 6;
#[cfg(all(target_os = "linux", not(target_arch = "s390x")))]
const POSIX_FADV_DONTNEED: i32 = 4;

/// Minimum range length (`64 KiB`) before issuing `POSIX_FADV_DONTNEED` for
/// one-shot device-only weight reads. Skipping tiny ranges (e.g. 4-byte scales)
/// avoids tens of thousands of redundant syscalls while still reclaiming bulk
/// weight pages.
pub const DEVICE_RANGE_DONTNEED_MIN_BYTES: usize = 64 * 1024;

const HOST_HASH_MAX_BATCH: usize = 8;
const LARGE_RUN_TAIL_SPLIT_MIN_BYTES: usize = 64 * 1024 * 1024;
const LARGE_RUN_TAIL_CHUNK: usize = 1;

/// Maximum total in-flight buffer bytes (`3 GiB`) allocated simultaneously across all
/// worker threads during [`HostTensors::preverify_device_ranges`].
pub const DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES: usize = 3 * 1024 * 1024 * 1024;

const DEVICE_PREVERIFY_MAX_WORKERS: usize = 16;
const DEVICE_PREVERIFY_MAX_BATCH: usize = 8;
const DEVICE_PREVERIFY_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// Asks the kernel to page `bytes` in without blocking (`MADV_WILLNEED`).
/// Best-effort: a hint for a mapped range about to be read, so the later
/// read overlaps the I/O instead of faulting serially. The address is
/// aligned down to a page boundary as `madvise` requires; failures only
/// lose the hint.
pub fn prefetch_mapped(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    const PAGE: usize = 4096;
    let start = bytes.as_ptr() as usize & !(PAGE - 1);
    let length = bytes.as_ptr() as usize - start + bytes.len();
    // SAFETY: the aligned range covers only the caller's live mapped bytes
    // (plus the partial first page that contains them).
    unsafe {
        madvise(start as *mut c_void, length, MADV_WILLNEED);
    }
}

/// Touches one byte per 4 KiB page of `bytes` via volatile read so the kernel
/// finishes any pending page-in and installs the PTE before a critical-path
/// gather reads the row. Pure read; has no effect on the mapped bytes.
#[inline]
pub fn touch_mapped(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    const PAGE: usize = 4096;
    let mut offset = 0usize;
    while offset < bytes.len() {
        // SAFETY: `offset < bytes.len()` is inside the caller's live read-only slice.
        unsafe {
            std::ptr::read_volatile(bytes.as_ptr().add(offset));
        }
        offset += PAGE;
    }
    let last = bytes.len() - 1;
    let last_stepped = offset - PAGE;
    let base = bytes.as_ptr() as usize;
    if (base + last) / PAGE != (base + last_stepped) / PAGE {
        // SAFETY: `last < bytes.len()` is inside the caller's live read-only slice.
        unsafe {
            std::ptr::read_volatile(bytes.as_ptr().add(last));
        }
    }
}

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> i32;
    fn madvise(address: *mut c_void, length: usize, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

impl Mapping {
    fn open(path: &Path) -> std::io::Result<(Self, File)> {
        let file = File::open(path)?;
        let length = usize::try_from(file.metadata()?.len())
            .map_err(|_| std::io::Error::other("file does not fit the address space"))?;
        if length == 0 {
            return Err(std::io::Error::other("cannot map an empty file"));
        }
        // SAFETY: a fresh read-only private mapping of an open descriptor; the result is checked.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if address as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok((Self { address, length }, file))
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is live for &self and covers `length` readable bytes. Writers to the
        // underlying checkpoint file would break this; checkpoint files are treated as immutable.
        unsafe { std::slice::from_raw_parts(self.address.cast::<u8>(), self.length) }
    }

    fn advise(&self, advice: i32) {
        // SAFETY: advice on our own live mapping; failure only loses a paging hint.
        unsafe { madvise(self.address, self.length, advice) };
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmapping the region this value mapped; no borrows outlive &self.
        unsafe { munmap(self.address, self.length) };
    }
}

/// A whole file mapped read-only, e.g. a multi-gigabyte execution package: its pages come
/// from the page cache on demand instead of a heap copy.
pub struct MappedFile(Mapping);

impl MappedFile {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let (mapping, _) = Mapping::open(path)?;
        mapping.advise(MADV_SEQUENTIAL);
        Ok(Self(mapping))
    }

    pub fn bytes(&self) -> &[u8] {
        self.0.bytes()
    }
}

pub struct DeviceRangeSource<'a> {
    pub shard_file_index: usize,
    pub file: &'a File,
    pub path: &'a Path,
    pub offset: u64,
    pub byte_length: usize,
    pub is_device_only_file: bool,
}

/// Best-effort page-cache release hint (`POSIX_FADV_DONTNEED`) for a one-shot
/// device-only weight range after its bytes have been read and verified.
///
/// Never touches files that also hold host tensors (`embed_tokens`, PLE shards)
/// and skips small ranges (`< DEVICE_RANGE_DONTNEED_MIN_BYTES`) so tiny scales
/// do not incur syscall overhead.
pub fn drop_device_range_page_cache(source: &DeviceRangeSource<'_>) {
    if !source.is_device_only_file || source.byte_length < DEVICE_RANGE_DONTNEED_MIN_BYTES {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        if let (Ok(offset), Ok(len)) = (
            i64::try_from(source.offset),
            i64::try_from(source.byte_length),
        ) {
            // SAFETY: advisory kernel hint on a live open file descriptor; the kernel
            // validates bounds and ignores/returns errors without mutating file data.
            unsafe {
                let _ = posix_fadvise(source.file.as_raw_fd(), offset, len, POSIX_FADV_DONTNEED);
            }
        }
    }
}

/// Plans AVX2 multi-buffer SHA-256 batches for LPT-sorted host tensor lengths.
///
/// Consecutive equal-length items are normally grouped in batches of up to 8.
/// For large equal-length runs (`>= 64 MiB`) that spill past a single wave of
/// `available_workers` cores and have enough idle cores in the final wave to
/// absorb the final batch individually, that final batch (up to 8 items) is
/// split into 1-item chunks so idle cores run single-buffer `sha256` in
/// parallel instead of paying full 8-lane AVX2 latency on one straggler core
/// or padding redundant AVX2 lanes.
fn plan_host_hash_batches(
    lengths: &[usize],
    available_workers: usize,
) -> Vec<std::ops::Range<usize>> {
    let workers = available_workers.max(1);
    let mut batches = Vec::new();
    let mut run_start = 0usize;
    while run_start < lengths.len() {
        let target_len = lengths[run_start];
        let mut run_end = run_start + 1;
        while run_end < lengths.len() && lengths[run_end] == target_len {
            run_end += 1;
        }
        let run_len = run_end - run_start;
        let full_batches = run_len.div_ceil(HOST_HASH_MAX_BATCH);
        let tail_len = match run_len % HOST_HASH_MAX_BATCH {
            0 => HOST_HASH_MAX_BATCH,
            rem => rem,
        };
        let tail_workers = workers - ((batches.len() + full_batches - 1) % workers);
        let split_tail = workers > 1
            && target_len >= LARGE_RUN_TAIL_SPLIT_MIN_BYTES
            && run_len > HOST_HASH_MAX_BATCH
            && batches.len() + full_batches > workers
            && tail_workers >= tail_len;
        if split_tail {
            let bulk_end = run_end - tail_len;
            let mut pos = run_start;
            while pos < bulk_end {
                let next = (pos + HOST_HASH_MAX_BATCH).min(bulk_end);
                batches.push(pos..next);
                pos = next;
            }
            while pos < run_end {
                let next = (pos + LARGE_RUN_TAIL_CHUNK).min(run_end);
                batches.push(pos..next);
                pos = next;
            }
        } else {
            let mut pos = run_start;
            while pos < run_end {
                let next = (pos + HOST_HASH_MAX_BATCH).min(run_end);
                batches.push(pos..next);
                pos = next;
            }
        }
        run_start = run_end;
    }
    batches
}

#[derive(Clone, Copy, Debug)]
pub struct HostTensorRef {
    mapping: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileIdentity {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileIdentity {
    pub fn from_open_file(path: &Path, file: &File) -> std::io::Result<Self> {
        let metadata = file.metadata()?;
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        Ok(Self {
            path: canonical,
            len: metadata.len(),
            modified: metadata.modified().ok(),
            #[cfg(unix)]
            dev: metadata.dev(),
            #[cfg(unix)]
            ino: metadata.ino(),
            #[cfg(unix)]
            ctime: metadata.ctime(),
            #[cfg(unix)]
            ctime_nsec: metadata.ctime_nsec(),
        })
    }
}

type CacheKey = (FileIdentity, u64, u64);

/// Plans `(active_workers, batch_items)` for an equal-length tier of `group_count`
/// device ranges of size `byte_length` under a strict [`DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES`]
/// (`3 GiB`) host RAM cap across at most `min(max_workers, 16)` threads and up to 8-wide
/// AVX2 multi-buffer SHA-256 batches.
pub(crate) fn plan_device_preverify_tier(
    byte_length: usize,
    group_count: usize,
    max_workers: usize,
) -> (usize, usize) {
    if group_count == 0 {
        return (0, 0);
    }
    let workers_cap = max_workers.clamp(1, DEVICE_PREVERIFY_MAX_WORKERS);
    if byte_length == 0 {
        let batch_width = group_count.min(DEVICE_PREVERIFY_MAX_BATCH);
        let num_batches = group_count.div_ceil(batch_width);
        return (workers_cap.min(num_batches), batch_width);
    }
    let max_total_items = DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES / byte_length;
    if max_total_items == 0 {
        // Single range exceeds 3 GiB: stream-hash 1 range at a time in 64 MiB chunks.
        return (1, 1);
    }
    let batch_width = group_count
        .min(DEVICE_PREVERIFY_MAX_BATCH)
        .min(max_total_items);
    let num_batches = group_count.div_ceil(batch_width);
    let max_workers_by_mem = (max_total_items / batch_width).max(1);
    let active_workers = workers_cap.min(num_batches).min(max_workers_by_mem);
    (active_workers, batch_width)
}

/// Thread-safe (`Send + Sync`) cache of actual SHA-256 digests computed from external
/// checkpoint device ranges (`(FileIdentity, offset, byte_length) -> Sha256`).
///
/// Stores the actual computed `Sha256` digest of the disk bytes even when it mismatches
/// a descriptor's expected `sha256` so subsequent deterministic tensor loads report the
/// exact same `PackageError::HashMismatch(tensor_name)` in canonical load order, while
/// `DP=2` replicas share verified range digests with zero duplicate SHA-256 work.
///
/// # Immutability & Tamper Detection
///
/// Checkpoint files are expected to remain immutable while mapped or loaded (not mutated
/// through an already-dirty external `MAP_SHARED` mapping, matching [`Mapping::bytes`]).
/// Against filesystem modifications, [`FileIdentity`] records canonical path, `len`,
/// `modified`, and (on Unix) `(dev, ino, ctime, ctime_nsec)` from `fstat` on the open FD:
/// [`HostTensors::preverify_device_ranges_into`] snapshots `FileIdentity` before reading
/// and re-stats each involved open file after all worker batches complete (committing
/// digests only when the post-read `FileIdentity` still matches), and downstream readers
/// re-stat the open file via [`Self::get_for_source`] after `read_exact_at` (or directly
/// on the open FD in `load_embed_source`). Together, before-preverify + after-preverify +
/// post-`read_exact_at` `fstat` checks catch file replacement, resize, in-place write,
/// and in-place write + `mtime` restoration (`utimensat` / `File::set_modified`).
#[derive(Clone, Debug, Default)]
pub struct VerifiedDeviceRanges {
    entries: HashMap<CacheKey, Sha256>,
}

impl VerifiedDeviceRanges {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, identity: &FileIdentity, offset: u64, byte_length: u64) -> Option<Sha256> {
        self.entries
            .get(&(identity.clone(), offset, byte_length))
            .copied()
    }

    pub fn get_for_source(&self, source: &DeviceRangeSource<'_>) -> Option<Sha256> {
        let len_u64 = u64::try_from(source.byte_length).ok()?;
        let identity = FileIdentity::from_open_file(source.path, source.file).ok()?;
        self.entries
            .get(&(identity, source.offset, len_u64))
            .copied()
    }
}

struct DevicePreverifyItem {
    file_idx: usize,
    offset: u64,
    byte_length: usize,
    key: CacheKey,
}

fn stream_hash_large_range(
    file: &File,
    path: &Path,
    offset: u64,
    byte_length: usize,
    chunk_buf: &mut [u8],
) -> Result<Sha256, HostTensorError> {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    let mut remaining = byte_length;
    let mut pos = offset;
    while remaining > 0 {
        let step = remaining.min(chunk_buf.len());
        file.read_exact_at(&mut chunk_buf[..step], pos)
            .map_err(|source| HostTensorError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        hasher.update(&chunk_buf[..step]);
        remaining -= step;
        pos += step as u64;
    }
    Ok(Sha256::from_bytes(hasher.finalize().into()))
}

fn hash_device_batches(
    files: &[File],
    paths: &[PathBuf],
    batches: &[&[DevicePreverifyItem]],
    active_workers: usize,
    max_batch_bytes: usize,
    io_parallelism: usize,
    out_staged: &mut Vec<(usize, CacheKey, Sha256)>,
) -> Result<(), HostTensorError> {
    if batches.is_empty() {
        return Ok(());
    }
    if active_workers <= 1 {
        let mut scratch = vec![0u8; max_batch_bytes];
        for batch in batches {
            let byte_len = batch[0].byte_length;
            if byte_len == 0 {
                for item in *batch {
                    files[item.file_idx]
                        .read_exact_at(&mut [], item.offset)
                        .map_err(|source| HostTensorError::Io {
                            path: paths[item.file_idx].clone(),
                            source,
                        })?;
                }
                let empty_slices: Vec<&[u8]> = vec![&[]; batch.len()];
                let digests = sha256_equal_batch(&empty_slices);
                for (item, digest) in batch.iter().zip(digests) {
                    out_staged.push((item.file_idx, item.key.clone(), digest));
                }
                continue;
            }

            let used = &mut scratch[..batch.len() * byte_len];
            if batch.len() > 1 && io_parallelism > 1 && byte_len >= 16 * 1024 * 1024 {
                let mut lane_err: Option<(usize, HostTensorError)> = None;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = used
                        .chunks_exact_mut(byte_len)
                        .zip(batch.iter())
                        .enumerate()
                        .map(|(lane_idx, (dst, item))| {
                            let file = &files[item.file_idx];
                            let path = &paths[item.file_idx];
                            let offset = item.offset;
                            scope.spawn(move || {
                                file.read_exact_at(dst, offset).map_err(|source| {
                                    (
                                        lane_idx,
                                        HostTensorError::Io {
                                            path: path.clone(),
                                            source,
                                        },
                                    )
                                })
                            })
                        })
                        .collect();
                    for handle in handles {
                        if let Err((idx, err)) = handle.join().expect("pread lane panicked")
                            && lane_err.as_ref().is_none_or(|(prev, _)| idx < *prev)
                        {
                            lane_err = Some((idx, err));
                        }
                    }
                });
                if let Some((_, err)) = lane_err {
                    return Err(err);
                }
            } else {
                for (dst, item) in used.chunks_exact_mut(byte_len).zip(batch.iter()) {
                    files[item.file_idx]
                        .read_exact_at(dst, item.offset)
                        .map_err(|source| HostTensorError::Io {
                            path: paths[item.file_idx].clone(),
                            source,
                        })?;
                }
            }
            let slices: Vec<&[u8]> = used.chunks_exact(byte_len).collect();
            let digests = sha256_equal_batch(&slices);
            for (item, digest) in batch.iter().zip(digests) {
                out_staged.push((item.file_idx, item.key.clone(), digest));
            }
        }
        return Ok(());
    }

    let workers = active_workers.min(batches.len());
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let (earliest_err, all_verified) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let next = &next;
                let failed = &failed;
                scope.spawn(move || {
                    let mut scratch = vec![0u8; max_batch_bytes];
                    let mut local_out: Vec<(usize, CacheKey, Sha256)> = Vec::new();
                    let mut worker_err: Option<(usize, usize, HostTensorError)> = None;
                    while !failed.load(Ordering::Relaxed) {
                        let batch_idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(batch) = batches.get(batch_idx) else {
                            break;
                        };
                        let byte_len = batch[0].byte_length;
                        if byte_len == 0 {
                            let mut io_failed = false;
                            for (lane_idx, item) in batch.iter().enumerate() {
                                if let Err(source) =
                                    files[item.file_idx].read_exact_at(&mut [], item.offset)
                                {
                                    failed.store(true, Ordering::Relaxed);
                                    worker_err = Some((
                                        batch_idx,
                                        lane_idx,
                                        HostTensorError::Io {
                                            path: paths[item.file_idx].clone(),
                                            source,
                                        },
                                    ));
                                    io_failed = true;
                                    break;
                                }
                            }
                            if io_failed {
                                break;
                            }
                            let empty_slices: Vec<&[u8]> = vec![&[]; batch.len()];
                            let digests = sha256_equal_batch(&empty_slices);
                            for (item, digest) in batch.iter().zip(digests) {
                                local_out.push((item.file_idx, item.key.clone(), digest));
                            }
                            continue;
                        }

                        let used = &mut scratch[..batch.len() * byte_len];
                        let mut io_failed = false;
                        for (lane_idx, (dst, item)) in used
                            .chunks_exact_mut(byte_len)
                            .zip(batch.iter())
                            .enumerate()
                        {
                            if let Err(source) =
                                files[item.file_idx].read_exact_at(dst, item.offset)
                            {
                                failed.store(true, Ordering::Relaxed);
                                worker_err = Some((
                                    batch_idx,
                                    lane_idx,
                                    HostTensorError::Io {
                                        path: paths[item.file_idx].clone(),
                                        source,
                                    },
                                ));
                                io_failed = true;
                                break;
                            }
                        }
                        if io_failed {
                            break;
                        }
                        let mut slices: [&[u8]; DEVICE_PREVERIFY_MAX_BATCH] =
                            [&[]; DEVICE_PREVERIFY_MAX_BATCH];
                        for (slot, chunk) in slices.iter_mut().zip(used.chunks_exact(byte_len)) {
                            *slot = chunk;
                        }
                        let digests = sha256_equal_batch(&slices[..batch.len()]);
                        for (item, digest) in batch.iter().zip(digests) {
                            local_out.push((item.file_idx, item.key.clone(), digest));
                        }
                    }
                    (worker_err, local_out)
                })
            })
            .collect();

        let mut earliest: Option<(usize, usize, HostTensorError)> = None;
        let mut combined: Vec<(usize, CacheKey, Sha256)> = Vec::new();
        for handle in handles {
            let (err, local_out) = handle.join().expect("device preverify worker panicked");
            if let Some(candidate) = err {
                let take = match &earliest {
                    None => true,
                    Some((b_idx, l_idx, _)) => (candidate.0, candidate.1) < (*b_idx, *l_idx),
                };
                if take {
                    earliest = Some(candidate);
                }
            }
            combined.extend(local_out);
        }
        (earliest, combined)
    });

    if let Some((_, _, err)) = earliest_err {
        return Err(err);
    }
    out_staged.extend(all_verified);
    Ok(())
}

/// Process-local cache of SHA-256 digests already verified against immutable
/// checkpoint files during startup (e.g. `rank0` -> `rank1` -> `drafter`).
///
/// Keys capture canonical path, file length, modification time, and (on Unix)
/// `(dev, ino, ctime, ctime_nsec)` from the open file descriptor so replaced or
/// modified files (including in-place writes that restore `mtime`) miss and are
/// re-hashed. Cached digests are still compared against each package's expected
/// `sha256`, preserving exact `HashMismatch` rejection.
#[derive(Clone, Debug, Default)]
pub struct VerifiedHostCache {
    entries: HashMap<CacheKey, Sha256>,
    hits: usize,
    misses: usize,
}

impl VerifiedHostCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub fn misses(&self) -> usize {
        self.misses
    }
}

fn is_deferred_ple_shard_name(name: &str) -> bool {
    name.contains(".ple_embedding.ngram_embedding.shard_")
}

fn hash_host_work(
    work: &mut [(&str, &[u8], &Sha256, Option<CacheKey>)],
    seed_mismatch: Option<&str>,
    max_workers: Option<usize>,
) -> (Option<String>, Vec<(CacheKey, Sha256)>) {
    if work.is_empty() {
        return (None, Vec::new());
    }
    // Schedule largest host tensors first (LPT) so a large table such as
    // embed_tokens starts immediately instead of creating a straggler tail,
    // then group consecutive equal-length entries into batches of up to 8
    // for AVX2 multi-buffer SHA-256.
    work.sort_by(|left, right| {
        right
            .1
            .len()
            .cmp(&left.1.len())
            .then_with(|| left.0.cmp(right.0))
    });
    let available_workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(max_workers.unwrap_or(usize::MAX).max(1));
    let lengths: Vec<usize> = work.iter().map(|(_, bytes, _, _)| bytes.len()).collect();
    let batches = plan_host_hash_batches(&lengths, available_workers);
    let next = AtomicUsize::new(0);
    let workers = available_workers.min(batches.len().max(1));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let next = &next;
                let work = &*work;
                let batches = &batches;
                scope.spawn(move || {
                    let mut bound: Option<&str> = seed_mismatch;
                    let mut found: Option<&str> = None;
                    let mut verified: Vec<(CacheKey, Sha256)> = Vec::new();
                    let mut active_indices: Vec<usize> = Vec::with_capacity(8);
                    let mut active_slices: Vec<&[u8]> = Vec::with_capacity(8);
                    while let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                        active_indices.clear();
                        active_slices.clear();
                        for idx in batch.clone() {
                            let (name, bytes, _, _) = &work[idx];
                            if bound.is_some_and(|prev| *name >= prev) {
                                break;
                            }
                            active_indices.push(idx);
                            active_slices.push(*bytes);
                        }
                        if active_slices.is_empty() {
                            continue;
                        }
                        let digests = sha256_equal_batch(&active_slices);
                        for (idx, actual) in active_indices.iter().copied().zip(digests) {
                            let (name, _, expected, key) = &work[idx];
                            if bound.is_some_and(|prev| *name >= prev) {
                                break;
                            }
                            if actual != **expected {
                                bound = Some(*name);
                                found = Some(*name);
                            } else if let Some(cache_key) = key.as_ref() {
                                verified.push((cache_key.clone(), actual));
                            }
                        }
                    }
                    (found.map(str::to_owned), verified)
                })
            })
            .collect();
        let mut earliest: Option<String> = None;
        let mut all_verified = Vec::new();
        for handle in handles {
            let (worker_mismatch, worker_verified) = handle.join().expect("hash worker panicked");
            if let Some(name) = worker_mismatch {
                match &mut earliest {
                    None => earliest = Some(name),
                    Some(prev) if name < *prev => *prev = name,
                    Some(_) => {}
                }
            }
            all_verified.extend(worker_verified);
        }
        (earliest, all_verified)
    })
}

struct DeferredHostItem {
    name: String,
    mapping_idx: usize,
    start: usize,
    end: usize,
    expected: Sha256,
    cache_key: Option<CacheKey>,
}

/// Pending SHA-256 verification for host-only PLE shard tables and, under
/// `--fast-startup-ordered-io`, the rank-0 token embedding table.
///
/// Callers MUST invoke [`Self::verify`] and check its `Result` before returning
/// an executor built against the associated [`HostTensors`], so every byte of
/// every host shard is cryptographically verified before serving.
pub struct DeferredHostHash {
    host: Arc<HostTensors>,
    cache: Option<Arc<Mutex<VerifiedHostCache>>>,
    items: Vec<DeferredHostItem>,
    deferred_files: Vec<usize>,
    distinct_file_count: usize,
}

impl DeferredHostHash {
    /// Verifies all deferred PLE shard tables across `min(distinct_files, max_workers.clamp(1, 4))`
    /// worker threads using 8-wide AVX2 multi-buffer SHA-256, preserving deterministic
    /// lowest-lexicographic `PackageError::HashMismatch` reporting.
    pub fn verify(self, max_workers: usize) -> Result<(), HostTensorError> {
        let cap = self.distinct_file_count.clamp(1, max_workers.clamp(1, 4));
        let mut work: Vec<(&str, &[u8], &Sha256, Option<CacheKey>)> = self
            .items
            .iter()
            .map(|item| {
                let bytes = &self.host.mappings[item.mapping_idx]
                    .as_ref()
                    .expect("deferred PLE host file is mapped")
                    .bytes()[item.start..item.end];
                (
                    item.name.as_str(),
                    bytes,
                    &item.expected,
                    item.cache_key.clone(),
                )
            })
            .collect();
        let (mismatch, verified_entries) = hash_host_work(&mut work, None, Some(cap));
        for &index in &self.deferred_files {
            if let Some(mapping) = self.host.mappings[index].as_ref() {
                mapping.advise(MADV_RANDOM);
            }
        }
        if let Some(name) = mismatch {
            return Err(HostTensorError::Package(PackageError::HashMismatch(name)));
        }
        if let Some(cache) = self.cache {
            let mut guard = cache.lock().expect("verified host cache mutex poisoned");
            for (key, digest) in verified_entries {
                guard.entries.insert(key, digest);
            }
        }
        Ok(())
    }

    /// Number of deferred PLE shard tensors pending verification.
    pub fn pending_tensors(&self) -> usize {
        self.items.len()
    }

    /// Number of distinct checkpoint files covered by the deferred PLE shards.
    pub fn distinct_files(&self) -> usize {
        self.distinct_file_count
    }
}

pub struct HostTensors {
    mappings: Vec<Option<Mapping>>,
    files: Vec<File>,
    paths: Vec<PathBuf>,
    host_file_flags: Vec<bool>,
    tensors: HashMap<String, (HostTensorDescriptor, usize)>,
    device_tensors: HashMap<String, (DeviceTensorDescriptor, Vec<usize>)>,
}

impl fmt::Debug for HostTensors {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostTensors")
            .field("files", &self.mappings.len())
            .field("tensors", &self.tensors.len())
            .field("device_tensors", &self.device_tensors.len())
            .finish()
    }
}

impl HostTensors {
    pub fn open(
        descriptors: &[HostTensorDescriptor],
        directory: &Path,
    ) -> Result<Self, HostTensorError> {
        Self::open_with_device(descriptors, &[], directory)
    }

    /// Maps each referenced file once, checks bounds, validates host tensors in parallel,
    /// and retains ordered ranges for hash-checked device upload. Validation is not optional.
    pub fn open_with_device(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
    ) -> Result<Self, HostTensorError> {
        Self::open_with_device_cached(descriptors, device_descriptors, directory, None)
    }

    /// Same as [`Self::open_with_device`], reusing SHA-256 digests already verified for
    /// identical `(FileIdentity, offset, byte_length)` ranges in `cache` when supplied.
    /// Every unique range is still SHA-256 verified against disk bytes at least once per
    /// startup, and cached digests are still checked against each descriptor's expected
    /// `sha256` with global lexicographic `.min()` mismatch precedence.
    pub fn open_with_device_cached(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        mut cache: Option<&mut VerifiedHostCache>,
    ) -> Result<Self, HostTensorError> {
        let mut files: Vec<String> = Vec::new();
        let mut file_index = |file: &str| match files.iter().position(|known| known == file) {
            Some(index) => index,
            None => {
                files.push(file.to_owned());
                files.len() - 1
            }
        };
        let mut tensors = HashMap::new();
        for descriptor in descriptors {
            let index = file_index(&descriptor.file);
            tensors.insert(descriptor.name.clone(), (descriptor.clone(), index));
        }
        let mut device_tensors = HashMap::new();
        for descriptor in device_descriptors {
            let indices: Vec<usize> = descriptor
                .ranges
                .iter()
                .map(|range| file_index(&range.file))
                .collect();
            device_tensors.insert(descriptor.name.clone(), (descriptor.clone(), indices));
        }
        let host_files: std::collections::HashSet<usize> =
            tensors.values().map(|(_, index)| *index).collect();
        let mut mappings = Vec::with_capacity(files.len());
        let mut file_lengths = Vec::with_capacity(files.len());
        let mut sources = Vec::with_capacity(files.len());
        let mut paths = Vec::with_capacity(files.len());
        for (index, file) in files.iter().enumerate() {
            let path = directory.join(file);
            if host_files.contains(&index) {
                let (mapping, source) =
                    Mapping::open(&path).map_err(|source| HostTensorError::Io {
                        path: path.clone(),
                        source,
                    })?;
                file_lengths.push(mapping.length as u64);
                mappings.push(Some(mapping));
                sources.push(source);
            } else {
                // Device-only safetensors shards are read exclusively with `pread`;
                // skip `mmap()` / `munmap()` VMA setup on startup.
                let source = File::open(&path).map_err(|source| HostTensorError::Io {
                    path: path.clone(),
                    source,
                })?;
                let length = source
                    .metadata()
                    .map_err(|source| HostTensorError::Io {
                        path: path.clone(),
                        source,
                    })?
                    .len();
                file_lengths.push(length);
                mappings.push(None);
                sources.push(source);
            }
            paths.push(path);
        }
        for (descriptor, index) in tensors.values() {
            let end = descriptor.offset.checked_add(descriptor.byte_length);
            if end.is_none_or(|end| end > file_lengths[*index]) {
                return Err(HostTensorError::Package(PackageError::TensorOutOfBounds(
                    descriptor.name.clone(),
                )));
            }
        }
        for (descriptor, indices) in device_tensors.values() {
            for (range, &index) in descriptor.ranges.iter().zip(indices) {
                let end = range.offset.checked_add(range.byte_length);
                if end.is_none_or(|end| end > file_lengths[index]) {
                    return Err(HostTensorError::Package(PackageError::TensorOutOfBounds(
                        descriptor.name.clone(),
                    )));
                }
            }
        }
        let identities = if cache.is_some() {
            let mut ids = Vec::with_capacity(files.len());
            for (path, source) in paths.iter().zip(&sources) {
                let id = FileIdentity::from_open_file(path, source).map_err(|source| {
                    HostTensorError::Io {
                        path: path.clone(),
                        source,
                    }
                })?;
                ids.push(id);
            }
            Some(ids)
        } else {
            None
        };
        let mut cached_mismatch: Option<String> = None;
        let mut work = Vec::new();
        let mut uncached_files = std::collections::HashSet::new();
        for (descriptor, index) in tensors.values() {
            let key = identities.as_ref().map(|ids| {
                (
                    ids[*index].clone(),
                    descriptor.offset,
                    descriptor.byte_length,
                )
            });
            if let (Some(cache_ref), Some(cache_key)) = (cache.as_deref_mut(), key.as_ref()) {
                if let Some(&cached_digest) = cache_ref.entries.get(cache_key) {
                    cache_ref.hits += 1;
                    if cached_digest != descriptor.sha256 {
                        match &mut cached_mismatch {
                            None => cached_mismatch = Some(descriptor.name.clone()),
                            Some(prev) if descriptor.name < *prev => {
                                *prev = descriptor.name.clone();
                            }
                            Some(_) => {}
                        }
                    }
                    continue;
                }
                cache_ref.misses += 1;
            }
            let start = descriptor.offset as usize;
            let end = start + descriptor.byte_length as usize;
            uncached_files.insert(*index);
            work.push((
                descriptor.name.as_str(),
                &mappings[*index]
                    .as_ref()
                    .expect("host tensor file is mapped")
                    .bytes()[start..end],
                &descriptor.sha256,
                key,
            ));
        }
        for &index in &uncached_files {
            if let Some(mapping) = mappings[index].as_ref() {
                mapping.advise(MADV_SEQUENTIAL);
            }
        }
        let (uncached_mismatch, verified_entries) =
            hash_host_work(&mut work, cached_mismatch.as_deref(), None);
        let mismatch = match (cached_mismatch, uncached_mismatch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(name) = mismatch {
            return Err(HostTensorError::Package(PackageError::HashMismatch(name)));
        }
        if let Some(cache_ref) = cache {
            for (key, digest) in verified_entries {
                cache_ref.entries.insert(key, digest);
            }
        }
        // After the sequential hash pass, files holding host tensors (the
        // PLE shards, the embedding shard) are read by scattered row
        // lookups: MADV_RANDOM stops readahead from amplifying each row
        // fault into a large speculative read that also evicts other
        // rows. Device-only shards are not mapped at all (`pread` only).
        let host_file_flags: Vec<bool> = (0..mappings.len())
            .map(|index| host_files.contains(&index))
            .collect();
        for (index, mapping) in mappings.iter().enumerate() {
            if let Some(mapping) = mapping {
                mapping.advise(if host_file_flags[index] || device_descriptors.is_empty() {
                    MADV_RANDOM
                } else {
                    MADV_SEQUENTIAL
                });
            }
        }
        Ok(Self {
            mappings,
            files: sources,
            paths,
            host_file_flags,
            tensors,
            device_tensors,
        })
    }

    /// Thread-safe variant of [`Self::open_with_device_cached`] taking a shared
    /// `Mutex<VerifiedHostCache>`. Locks the mutex only briefly for lookups and
    /// insertions, never during SHA-256 hashing, so multiple ranks can open host
    /// tensors concurrently.
    pub fn open_with_device_shared_cache(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        cache: &Mutex<VerifiedHostCache>,
        max_workers: Option<usize>,
    ) -> Result<Self, HostTensorError> {
        let (host, deferred) = Self::open_with_device_split_shared_cache(
            descriptors,
            device_descriptors,
            directory,
            Some(cache),
            None,
            false,
            false,
            max_workers,
        )?;
        debug_assert!(deferred.is_none());
        Ok(Arc::try_unwrap(host).expect("unique Arc when deferred hash is disabled"))
    }

    /// Opens and maps host/device checkpoint files immediately, verifies all
    /// non-PLE-shard host tensors synchronously (e.g. `embed_tokens.weight` and
    /// any GPU-uploaded host tensors), and returns an optional [`DeferredHostHash`]
    /// covering uncached host-only PLE shard tables (`*.ple_embedding.ngram_embedding.shard_*`)
    /// so their parallel SHA-256 verification can overlap with GPU H2D weight upload.
    pub fn open_with_device_deferred_ple_shared_cache(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        cache: Option<Arc<Mutex<VerifiedHostCache>>>,
        eager_max_workers: Option<usize>,
    ) -> Result<(Arc<Self>, Option<DeferredHostHash>), HostTensorError> {
        Self::open_with_device_deferred_host_tables(
            descriptors,
            device_descriptors,
            directory,
            cache,
            eager_max_workers,
            false,
        )
    }

    pub(crate) fn open_with_device_deferred_host_tables(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        cache: Option<Arc<Mutex<VerifiedHostCache>>>,
        eager_max_workers: Option<usize>,
        defer_embedding: bool,
    ) -> Result<(Arc<Self>, Option<DeferredHostHash>), HostTensorError> {
        Self::open_with_device_split_shared_cache(
            descriptors,
            device_descriptors,
            directory,
            None,
            cache,
            true,
            defer_embedding,
            eager_max_workers,
        )
    }

    fn open_with_device_split_shared_cache(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        borrowed_cache: Option<&Mutex<VerifiedHostCache>>,
        owned_cache: Option<Arc<Mutex<VerifiedHostCache>>>,
        defer_ple_shards: bool,
        defer_embedding: bool,
        max_workers: Option<usize>,
    ) -> Result<(Arc<Self>, Option<DeferredHostHash>), HostTensorError> {
        let mut files: Vec<String> = Vec::new();
        let mut file_index = |file: &str| match files.iter().position(|known| known == file) {
            Some(index) => index,
            None => {
                files.push(file.to_owned());
                files.len() - 1
            }
        };
        let mut tensors = HashMap::new();
        for descriptor in descriptors {
            let index = file_index(&descriptor.file);
            tensors.insert(descriptor.name.clone(), (descriptor.clone(), index));
        }
        let mut device_tensors = HashMap::new();
        for descriptor in device_descriptors {
            let indices: Vec<usize> = descriptor
                .ranges
                .iter()
                .map(|range| file_index(&range.file))
                .collect();
            device_tensors.insert(descriptor.name.clone(), (descriptor.clone(), indices));
        }
        let host_files: HashSet<usize> = tensors.values().map(|(_, index)| *index).collect();
        let mut mappings = Vec::with_capacity(files.len());
        let mut file_lengths = Vec::with_capacity(files.len());
        let mut sources = Vec::with_capacity(files.len());
        let mut paths = Vec::with_capacity(files.len());
        for (index, file) in files.iter().enumerate() {
            let path = directory.join(file);
            if host_files.contains(&index) {
                let (mapping, source) =
                    Mapping::open(&path).map_err(|source| HostTensorError::Io {
                        path: path.clone(),
                        source,
                    })?;
                file_lengths.push(mapping.length as u64);
                mappings.push(Some(mapping));
                sources.push(source);
            } else {
                let source = File::open(&path).map_err(|source| HostTensorError::Io {
                    path: path.clone(),
                    source,
                })?;
                let length = source
                    .metadata()
                    .map_err(|source| HostTensorError::Io {
                        path: path.clone(),
                        source,
                    })?
                    .len();
                file_lengths.push(length);
                mappings.push(None);
                sources.push(source);
            }
            paths.push(path);
        }
        for (descriptor, index) in tensors.values() {
            let end = descriptor.offset.checked_add(descriptor.byte_length);
            if end.is_none_or(|end| end > file_lengths[*index]) {
                return Err(HostTensorError::Package(PackageError::TensorOutOfBounds(
                    descriptor.name.clone(),
                )));
            }
        }
        for (descriptor, indices) in device_tensors.values() {
            for (range, &index) in descriptor.ranges.iter().zip(indices) {
                let end = range.offset.checked_add(range.byte_length);
                if end.is_none_or(|end| end > file_lengths[index]) {
                    return Err(HostTensorError::Package(PackageError::TensorOutOfBounds(
                        descriptor.name.clone(),
                    )));
                }
            }
        }
        let cache_ref: Option<&Mutex<VerifiedHostCache>> =
            borrowed_cache.or(owned_cache.as_deref());
        let identities = if cache_ref.is_some() {
            let mut ids = Vec::with_capacity(files.len());
            for (path, source) in paths.iter().zip(&sources) {
                let id = FileIdentity::from_open_file(path, source).map_err(|source| {
                    HostTensorError::Io {
                        path: path.clone(),
                        source,
                    }
                })?;
                ids.push(id);
            }
            Some(ids)
        } else {
            None
        };
        let mut cached_mismatch: Option<String> = None;
        let mut eager_work = Vec::new();
        let mut deferred_items = Vec::new();
        let mut eager_files = HashSet::new();
        let mut deferred_file_set = HashSet::new();
        {
            let mut guard =
                cache_ref.map(|mutex| mutex.lock().expect("verified host cache mutex poisoned"));
            for (descriptor, index) in tensors.values() {
                let key = identities.as_ref().map(|ids| {
                    (
                        ids[*index].clone(),
                        descriptor.offset,
                        descriptor.byte_length,
                    )
                });
                if let (Some(cache_guard), Some(cache_key)) = (guard.as_deref_mut(), key.as_ref()) {
                    if let Some(&cached_digest) = cache_guard.entries.get(cache_key) {
                        cache_guard.hits += 1;
                        if cached_digest != descriptor.sha256 {
                            match &mut cached_mismatch {
                                None => cached_mismatch = Some(descriptor.name.clone()),
                                Some(prev) if descriptor.name < *prev => {
                                    *prev = descriptor.name.clone();
                                }
                                Some(_) => {}
                            }
                        }
                        continue;
                    }
                    cache_guard.misses += 1;
                }
                let start = descriptor.offset as usize;
                let end = start + descriptor.byte_length as usize;
                if (defer_ple_shards && is_deferred_ple_shard_name(&descriptor.name))
                    || (defer_embedding && descriptor.name == crate::executor::EMBEDDING)
                {
                    deferred_file_set.insert(*index);
                    deferred_items.push(DeferredHostItem {
                        name: descriptor.name.clone(),
                        mapping_idx: *index,
                        start,
                        end,
                        expected: descriptor.sha256,
                        cache_key: key,
                    });
                } else {
                    eager_files.insert(*index);
                    eager_work.push((
                        descriptor.name.as_str(),
                        &mappings[*index]
                            .as_ref()
                            .expect("host tensor file is mapped")
                            .bytes()[start..end],
                        &descriptor.sha256,
                        key,
                    ));
                }
            }
        }
        for &index in eager_files.union(&deferred_file_set) {
            if let Some(mapping) = mappings[index].as_ref() {
                mapping.advise(MADV_SEQUENTIAL);
            }
        }
        let (uncached_mismatch, verified_entries) =
            hash_host_work(&mut eager_work, cached_mismatch.as_deref(), max_workers);
        let mismatch = match (cached_mismatch, uncached_mismatch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(name) = mismatch {
            return Err(HostTensorError::Package(PackageError::HashMismatch(name)));
        }
        if let Some(mutex) = cache_ref
            && !verified_entries.is_empty()
        {
            let mut guard = mutex.lock().expect("verified host cache mutex poisoned");
            for (key, digest) in verified_entries {
                guard.entries.insert(key, digest);
            }
        }
        let host_file_flags: Vec<bool> = (0..mappings.len())
            .map(|index| host_files.contains(&index))
            .collect();
        for (index, mapping) in mappings.iter().enumerate() {
            if let Some(mapping) = mapping {
                // Keep files with pending deferred PLE hashes in MADV_SEQUENTIAL until
                // `DeferredHostHash::verify` completes, then switch them to MADV_RANDOM.
                if deferred_file_set.contains(&index) {
                    continue;
                }
                mapping.advise(if host_file_flags[index] || device_descriptors.is_empty() {
                    MADV_RANDOM
                } else {
                    MADV_SEQUENTIAL
                });
            }
        }
        let host = Arc::new(Self {
            mappings,
            files: sources,
            paths,
            host_file_flags,
            tensors,
            device_tensors,
        });
        let deferred = if deferred_items.is_empty() {
            None
        } else {
            let distinct_file_count = deferred_file_set.len();
            let mut deferred_files: Vec<usize> = deferred_file_set.into_iter().collect();
            deferred_files.sort_unstable();
            Some(DeferredHostHash {
                host: Arc::clone(&host),
                cache: owned_cache,
                items: deferred_items,
                deferred_files,
                distinct_file_count,
            })
        };
        Ok((host, deferred))
    }

    pub fn get(&self, name: &str) -> Option<(&HostTensorDescriptor, &[u8])> {
        self.tensors.get(name).map(|(descriptor, index)| {
            let start = descriptor.offset as usize;
            let end = start + descriptor.byte_length as usize;
            (
                descriptor,
                &self.mappings[*index]
                    .as_ref()
                    .expect("host tensor file is mapped")
                    .bytes()[start..end],
            )
        })
    }

    pub fn tensor_ref(&self, name: &str) -> Option<HostTensorRef> {
        self.tensors.get(name).map(|(descriptor, index)| {
            let start = descriptor.offset as usize;
            let end = start + descriptor.byte_length as usize;
            HostTensorRef {
                mapping: *index,
                start,
                end,
            }
        })
    }

    #[inline]
    pub fn bytes_at(&self, tensor: HostTensorRef) -> &[u8] {
        &self.mappings[tensor.mapping]
            .as_ref()
            .expect("host tensor file is mapped")
            .bytes()[tensor.start..tensor.end]
    }

    pub fn device(
        &self,
        name: &str,
    ) -> Option<(&DeviceTensorDescriptor, Vec<DeviceRangeSource<'_>>)> {
        self.device_tensors.get(name).map(|(descriptor, indices)| {
            let ranges = descriptor
                .ranges
                .iter()
                .zip(indices)
                .map(|(range, &index)| DeviceRangeSource {
                    shard_file_index: index,
                    file: &self.files[index],
                    path: &self.paths[index],
                    offset: range.offset,
                    byte_length: range.byte_length as usize,
                    is_device_only_file: !self.host_file_flags[index],
                })
                .collect();
            (descriptor, ranges)
        })
    }

    /// Best-effort whole-file page-cache release (`POSIX_FADV_DONTNEED`, `len = 0`) across
    /// every backing checkpoint file that holds NO host tensors (`!host_file_flags[index]`).
    ///
    /// Used after concurrent `DP=2` GPU uploads finish so Replica 0 does not evict `19 GB`
    /// of safetensors pages while Replica 1 is still reading them, while still reclaiming
    /// all device-only pages before serving traffic.
    pub fn drop_all_device_only_page_cache(&self) {
        #[cfg(target_os = "linux")]
        {
            for (index, file) in self.files.iter().enumerate() {
                if !self.host_file_flags[index] {
                    // SAFETY: advisory kernel hint on a live open file descriptor (`len = 0`
                    // advises through EOF); never mutates file contents or mappings.
                    unsafe {
                        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
    }

    /// Pre-reads and SHA-256 hashes all unique `(file, offset, byte_length)` device ranges
    /// across `self.device_tensors` not already present in `existing`, grouping equal-length
    /// ranges into up to 8-wide AVX2 multi-buffer SHA-256 batches across up to 16 worker
    /// threads under a strict [`DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES`] (`<= 3 GiB`) RAM cap.
    ///
    /// Never calls `POSIX_FADV_DONTNEED` so OS page cache stays warm for subsequent GPU
    /// uploads, and stores actual computed disk digests even when a range mismatches its
    /// descriptor's expected `sha256` so downstream deterministic tensor loads report the
    /// exact same `PackageError::HashMismatch(tensor_name)`.
    pub fn preverify_device_ranges(
        &self,
        existing: Option<&VerifiedDeviceRanges>,
    ) -> Result<VerifiedDeviceRanges, HostTensorError> {
        let mut verified = existing.cloned().unwrap_or_default();
        self.preverify_device_ranges_into(&mut verified)?;
        Ok(verified)
    }

    /// Same as [`Self::preverify_device_ranges`], inserting newly computed range digests into
    /// `verified` and returning the number of newly cached unique ranges.
    ///
    /// Snapshots each open file's [`FileIdentity`] before reading and re-stats every involved
    /// open file after all worker batches complete, committing `(key, digest)` entries only
    /// for files whose post-read `FileIdentity` still equals `identities_before[file_idx]`.
    pub fn preverify_device_ranges_into(
        &self,
        verified: &mut VerifiedDeviceRanges,
    ) -> Result<usize, HostTensorError> {
        self.preverify_device_ranges_inner(verified, || {})
    }

    fn preverify_device_ranges_inner(
        &self,
        verified: &mut VerifiedDeviceRanges,
        after_read_hook: impl FnOnce(),
    ) -> Result<usize, HostTensorError> {
        if self.device_tensors.is_empty() {
            return Ok(0);
        }
        let mut identities_before = Vec::with_capacity(self.files.len());
        for (path, file) in self.paths.iter().zip(&self.files) {
            let id =
                FileIdentity::from_open_file(path, file).map_err(|source| HostTensorError::Io {
                    path: path.clone(),
                    source,
                })?;
            identities_before.push(id);
        }

        let mut seen: HashSet<(usize, u64, usize)> = HashSet::new();
        let mut involved_files = vec![false; self.files.len()];
        let mut items: Vec<DevicePreverifyItem> = Vec::new();
        for (descriptor, indices) in self.device_tensors.values() {
            for (range, &file_idx) in descriptor.ranges.iter().zip(indices) {
                let byte_length = usize::try_from(range.byte_length).map_err(|_| {
                    HostTensorError::Package(PackageError::TensorOutOfBounds(
                        descriptor.name.clone(),
                    ))
                })?;
                if !seen.insert((file_idx, range.offset, byte_length)) {
                    continue;
                }
                let key = (
                    identities_before[file_idx].clone(),
                    range.offset,
                    range.byte_length,
                );
                if verified.entries.contains_key(&key) {
                    continue;
                }
                involved_files[file_idx] = true;
                items.push(DevicePreverifyItem {
                    file_idx,
                    offset: range.offset,
                    byte_length,
                    key,
                });
            }
        }
        if items.is_empty() {
            return Ok(0);
        }

        items.sort_by_key(|item| (Reverse(item.byte_length), item.file_idx, item.offset));
        let mut staged: Vec<(usize, CacheKey, Sha256)> = Vec::with_capacity(items.len());

        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, DEVICE_PREVERIFY_MAX_WORKERS);
        let small_tier_max_bytes =
            DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES / (max_workers * DEVICE_PREVERIFY_MAX_BATCH);
        let split_idx = items.partition_point(|item| item.byte_length > small_tier_max_bytes);

        // 1. Large equal-length tiers (`byte_length > small_tier_max_bytes`): run one tier at
        //    a time with memory-bounded `(active_workers, batch_width)` so peak concurrent
        //    buffers never exceed `3 GiB`.
        let large_items = &items[..split_idx];
        let mut run_start = 0usize;
        while run_start < large_items.len() {
            let byte_len = large_items[run_start].byte_length;
            let mut run_end = run_start + 1;
            while run_end < large_items.len() && large_items[run_end].byte_length == byte_len {
                run_end += 1;
            }
            let run = &large_items[run_start..run_end];
            if byte_len > DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES {
                let mut stream_buf = vec![0u8; DEVICE_PREVERIFY_STREAM_CHUNK_BYTES];
                for item in run {
                    let digest = stream_hash_large_range(
                        &self.files[item.file_idx],
                        &self.paths[item.file_idx],
                        item.offset,
                        item.byte_length,
                        &mut stream_buf,
                    )?;
                    staged.push((item.file_idx, item.key.clone(), digest));
                }
            } else {
                let (active_workers, batch_width) =
                    plan_device_preverify_tier(byte_len, run.len(), max_workers);
                debug_assert!(
                    active_workers
                        .saturating_mul(batch_width)
                        .saturating_mul(byte_len)
                        <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES
                );
                let batches: Vec<&[DevicePreverifyItem]> = run.chunks(batch_width).collect();
                hash_device_batches(
                    &self.files,
                    &self.paths,
                    &batches,
                    active_workers,
                    batch_width * byte_len,
                    max_workers,
                    &mut staged,
                )?;
            }
            run_start = run_end;
        }

        // 2. Small/medium equal-length tiers (`byte_length <= small_tier_max_bytes`): batch
        //    each equal-length run up to 8-wide and dispatch all batches across one scoped
        //    worker pool (`workers * 8 * max_small_len <= 3 GiB`).
        let small_items = &items[split_idx..];
        if !small_items.is_empty() {
            let max_small_len = small_items[0].byte_length;
            let mut batches: Vec<&[DevicePreverifyItem]> = Vec::new();
            let mut pos = 0usize;
            while pos < small_items.len() {
                let target_len = small_items[pos].byte_length;
                let mut end = pos + 1;
                while end < small_items.len() && small_items[end].byte_length == target_len {
                    end += 1;
                }
                for chunk in small_items[pos..end].chunks(DEVICE_PREVERIFY_MAX_BATCH) {
                    batches.push(chunk);
                }
                pos = end;
            }
            let active_workers = max_workers.min(batches.len());
            debug_assert!(
                active_workers
                    .saturating_mul(DEVICE_PREVERIFY_MAX_BATCH)
                    .saturating_mul(max_small_len)
                    <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES
            );
            hash_device_batches(
                &self.files,
                &self.paths,
                &batches,
                active_workers,
                DEVICE_PREVERIFY_MAX_BATCH * max_small_len,
                max_workers,
                &mut staged,
            )?;
        }

        after_read_hook();

        let mut file_unchanged = vec![false; self.files.len()];
        for (file_idx, &involved) in involved_files.iter().enumerate() {
            if !involved {
                continue;
            }
            let after = FileIdentity::from_open_file(&self.paths[file_idx], &self.files[file_idx])
                .map_err(|source| HostTensorError::Io {
                    path: self.paths[file_idx].clone(),
                    source,
                })?;
            file_unchanged[file_idx] = after == identities_before[file_idx];
        }

        let mut inserted_count = 0usize;
        for (file_idx, key, digest) in staged {
            if file_unchanged[file_idx] {
                verified.entries.insert(key, digest);
                inserted_count += 1;
            }
        }

        Ok(inserted_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::{DType, Layout, Sha256, sha256};
    use std::num::NonZeroU64;

    fn descriptor(name: &str, file: &str, offset: u64, bytes: &[u8]) -> HostTensorDescriptor {
        HostTensorDescriptor {
            name: name.to_owned(),
            dtype: DType::Fp8E4m3,
            shape: vec![NonZeroU64::new(bytes.len() as u64).unwrap()],
            layout: Layout::RowMajor,
            file: file.to_owned(),
            offset,
            byte_length: bytes.len() as u64,
            sha256: sha256(bytes),
        }
    }

    #[test]
    fn maps_hash_checks_and_rejects_changes() {
        let directory = std::env::temp_dir().join(format!("sm80-host-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let data: Vec<u8> = (0..=255).cycle().take(5000).collect();
        std::fs::write(directory.join("a.bin"), &data).unwrap();
        std::fs::write(directory.join("b.bin"), &data[..100]).unwrap();
        let descriptors = vec![
            descriptor("first", "a.bin", 8, &data[8..1008]),
            descriptor("second", "a.bin", 1008, &data[1008..5000]),
            descriptor("third", "b.bin", 0, &data[..100]),
        ];
        let tensors = HostTensors::open(&descriptors, &directory).unwrap();
        // Prefetch is a non-blocking hint over mapped bytes (incl. an
        // unaligned interior slice); it must not change what reads return.
        prefetch_mapped(&[]);
        prefetch_mapped(&tensors.get("second").unwrap().1[7..123]);
        touch_mapped(&[]);
        touch_mapped(&tensors.get("second").unwrap().1[7..123]);
        touch_mapped(tensors.get("second").unwrap().1);
        assert_eq!(tensors.get("second").unwrap().1, &data[1008..5000]);
        assert_eq!(tensors.get("third").unwrap().1, &data[..100]);
        assert!(tensors.get("missing").is_none());

        let mut corrupt = descriptors.clone();
        corrupt[1].sha256 = Sha256::from_bytes([0; 32]);
        assert!(matches!(
            HostTensors::open(&corrupt, &directory),
            Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "second"
        ));
        let mut long = descriptors.clone();
        long[2].offset = 1;
        assert!(matches!(
            HostTensors::open(&long, &directory),
            Err(HostTensorError::Package(PackageError::TensorOutOfBounds(_)))
        ));
        let mut missing = descriptors;
        missing[0].file = "absent.bin".to_owned();
        assert!(matches!(
            HostTensors::open(&missing, &directory),
            Err(HostTensorError::Io { .. })
        ));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn validates_heterogeneous_host_tensors_largest_first_with_deterministic_mismatch() {
        let directory = std::env::temp_dir().join(format!("sm80-host-lpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let large: Vec<u8> = (0..=255).cycle().take(64 * 1024).collect();
        std::fs::write(directory.join("weights.bin"), &large).unwrap();
        let mut descriptors = Vec::new();
        // Mix many small tensors whose names sort BEFORE one large tensor so LPT
        // schedules the large tensor first while lexicographic `.min()` must still
        // select the earliest corrupt small tensor across all workers and corrupt counts.
        for idx in 0..72usize {
            let offset = (idx * 256) as u64;
            let name = format!("a_ple_{idx:02}");
            descriptors.push(descriptor(
                &name,
                "weights.bin",
                offset,
                &large[idx * 256..(idx + 1) * 256],
            ));
        }
        descriptors.push(descriptor("z_embed_tokens", "weights.bin", 0, &large));

        let opened = HostTensors::open(&descriptors, &directory).unwrap();
        assert_eq!(opened.get("z_embed_tokens").unwrap().1, large.as_slice());
        assert_eq!(
            opened.get("a_ple_17").unwrap().1,
            &large[17 * 256..18 * 256]
        );

        // Case 1: corrupt a large tensor that sorts AFTER a smaller corrupt tensor.
        let mut corrupt_pair = descriptors.clone();
        corrupt_pair[5].sha256 = Sha256::from_bytes([0xaa; 32]);
        corrupt_pair.last_mut().unwrap().sha256 = Sha256::from_bytes([0xbb; 32]);
        for _ in 0..8 {
            assert!(matches!(
                HostTensors::open(&corrupt_pair, &directory),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "a_ple_05"
            ));
        }

        // Case 2: multi-corrupt (> 32 small corrupt tensors + 1 large tensor) so
        // corrupt_count > workers on every host; global `.min()` must still return "a_ple_05".
        let mut corrupt_many = descriptors;
        for desc in &mut corrupt_many[5..72] {
            desc.sha256 = Sha256::from_bytes([0xcc; 32]);
        }
        corrupt_many.last_mut().unwrap().sha256 = Sha256::from_bytes([0xdd; 32]);
        for _ in 0..8 {
            assert!(matches!(
                HostTensors::open(&corrupt_many, &directory),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "a_ple_05"
            ));
        }
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn verified_host_cache_reuses_digests_on_unchanged_files() {
        let directory =
            std::env::temp_dir().join(format!("sm80-host-cache-hit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let data: Vec<u8> = (0..=255).cycle().take(16 * 1024).collect();
        std::fs::write(directory.join("embed.bin"), &data).unwrap();
        let descriptors = vec![
            descriptor("embed_tokens.weight", "embed.bin", 0, &data[..8192]),
            descriptor("ple.shard_0", "embed.bin", 8192, &data[8192..16384]),
        ];

        let mut cache = VerifiedHostCache::new();
        assert!(cache.is_empty());
        let first =
            HostTensors::open_with_device_cached(&descriptors, &[], &directory, Some(&mut cache))
                .unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 0);
        assert_eq!(first.get("embed_tokens.weight").unwrap().1, &data[..8192]);

        // Second open with the same unchanged file hits cache for both descriptors.
        let second =
            HostTensors::open_with_device_cached(&descriptors, &[], &directory, Some(&mut cache))
                .unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);
        assert_eq!(second.get("embed_tokens.weight").unwrap().1, &data[..8192]);
        assert_eq!(second.get("ple.shard_0").unwrap().1, &data[8192..16384]);

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn verified_host_cache_rejects_corrupt_expected_hash_with_global_min_order() {
        let directory =
            std::env::temp_dir().join(format!("sm80-host-cache-corrupt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let data: Vec<u8> = (0..=255).cycle().take(16 * 1024).collect();
        std::fs::write(directory.join("weights.bin"), &data).unwrap();

        let cached_a = descriptor("b_cached_mid", "weights.bin", 0, &data[..4096]);
        let cached_b = descriptor("z_cached_late", "weights.bin", 4096, &data[4096..8192]);
        let mut cache = VerifiedHostCache::new();
        HostTensors::open_with_device_cached(
            &[cached_a.clone(), cached_b.clone()],
            &[],
            &directory,
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.len(), 2);

        // Case 1: cached range with wrong expected sha256 is still rejected on cache hit.
        let mut bad_cached = cached_a.clone();
        bad_cached.sha256 = Sha256::from_bytes([0xaa; 32]);
        let hits_before = cache.hits();
        assert!(matches!(
            HostTensors::open_with_device_cached(
                &[bad_cached.clone(), cached_b.clone()],
                &[],
                &directory,
                Some(&mut cache),
            ),
            Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                if name == "b_cached_mid"
        ));
        assert_eq!(cache.hits(), hits_before + 2);

        // Case 2: uncached earlier mismatch ("a_uncached_early") beats cached mismatch ("b_cached_mid").
        let mut bad_uncached_early =
            descriptor("a_uncached_early", "weights.bin", 8192, &data[8192..12288]);
        bad_uncached_early.sha256 = Sha256::from_bytes([0xbb; 32]);
        let mut bad_uncached_late =
            descriptor("m_uncached_late", "weights.bin", 12288, &data[12288..16384]);
        bad_uncached_late.sha256 = Sha256::from_bytes([0xcc; 32]);
        for _ in 0..8 {
            assert!(matches!(
                HostTensors::open_with_device_cached(
                    &[
                        bad_cached.clone(),
                        bad_uncached_early.clone(),
                        bad_uncached_late.clone(),
                    ],
                    &[],
                    &directory,
                    Some(&mut cache),
                ),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "a_uncached_early"
            ));
        }

        // Case 3: cached mismatch ("b_cached_mid") beats uncached later mismatch ("m_uncached_late").
        for _ in 0..8 {
            assert!(matches!(
                HostTensors::open_with_device_cached(
                    &[bad_cached.clone(), bad_uncached_late.clone()],
                    &[],
                    &directory,
                    Some(&mut cache),
                ),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "b_cached_mid"
            ));
        }

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn verified_host_cache_invalidates_when_file_replaced_or_resized() {
        let directory =
            std::env::temp_dir().join(format!("sm80-host-cache-inval-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        let file_path = directory.join("embed.bin");
        let original: Vec<u8> = (0..=255).cycle().take(4096).collect();
        std::fs::write(&file_path, &original).unwrap();
        let desc = descriptor("embed_tokens.weight", "embed.bin", 0, &original);

        let mut cache = VerifiedHostCache::new();
        HostTensors::open_with_device_cached(&[desc.clone()], &[], &directory, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        // Atomically replace the file with corrupted bytes of the same length (new inode).
        let tmp_path = directory.join("embed.bin.tmp");
        let mut corrupted = original.clone();
        corrupted[123] ^= 0xff;
        std::fs::write(&tmp_path, &corrupted).unwrap();
        std::fs::rename(&tmp_path, &file_path).unwrap();

        assert!(matches!(
            HostTensors::open_with_device_cached(
                &[desc.clone()],
                &[],
                &directory,
                Some(&mut cache)
            ),
            Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                if name == "embed_tokens.weight"
        ));
        assert_eq!(
            cache.misses(),
            2,
            "replaced file must miss cache and re-hash"
        );
        assert_eq!(cache.hits(), 0);

        // Resizing the file in place with corrupted initial bytes also misses and detects corruption.
        let mut extended = corrupted;
        extended.extend_from_slice(&[0x55; 64]);
        std::fs::write(&file_path, &extended).unwrap();
        assert!(matches!(
            HostTensors::open_with_device_cached(
                &[desc.clone()],
                &[],
                &directory,
                Some(&mut cache)
            ),
            Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                if name == "embed_tokens.weight"
        ));
        assert_eq!(cache.misses(), 3, "resized file must miss cache");

        // Updating expected descriptor to match the new file succeeds and caches the new identity.
        let updated_desc = descriptor("embed_tokens.weight", "embed.bin", 0, &extended[..4096]);
        HostTensors::open_with_device_cached(
            &[updated_desc.clone()],
            &[],
            &directory,
            Some(&mut cache),
        )
        .unwrap();
        assert_eq!(cache.misses(), 4);
        HostTensors::open_with_device_cached(&[updated_desc], &[], &directory, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.hits(), 1);

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn batched_equal_length_host_tensors_validate_cache_and_preserve_min_mismatch() {
        let directory =
            std::env::temp_dir().join(format!("sm80-host-equal-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let payload: Vec<u8> = (0usize..64 * 1024)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 4) ^ 0x33) & 0xff) as u8)
            .collect();
        std::fs::write(directory.join("ple.bin"), &payload).unwrap();

        // 24 equal-length 1024-byte tensors (3 full 8-way batches) + 1 large 8192-byte
        // tensor that sorts last lexicographically + 3 smaller 256-byte equal-length tensors.
        let mut descriptors = Vec::new();
        for idx in 0..24usize {
            let offset = idx * 1024;
            descriptors.push(descriptor(
                &format!("b_ple_shard_{idx:02}"),
                "ple.bin",
                offset as u64,
                &payload[offset..offset + 1024],
            ));
        }
        descriptors.push(descriptor("z_embed_large", "ple.bin", 0, &payload[..8192]));
        for idx in 0..3usize {
            let offset = 32 * 1024 + idx * 256;
            descriptors.push(descriptor(
                &format!("a_small_{idx:02}"),
                "ple.bin",
                offset as u64,
                &payload[offset..offset + 256],
            ));
        }

        let mut cache = VerifiedHostCache::new();
        let opened =
            HostTensors::open_with_device_cached(&descriptors, &[], &directory, Some(&mut cache))
                .unwrap();
        assert_eq!(cache.len(), 28);
        assert_eq!(cache.misses(), 28);
        assert_eq!(cache.hits(), 0);
        for idx in 0..24usize {
            let offset = idx * 1024;
            assert_eq!(
                opened.get(&format!("b_ple_shard_{idx:02}")).unwrap().1,
                &payload[offset..offset + 1024]
            );
        }
        assert_eq!(opened.get("z_embed_large").unwrap().1, &payload[..8192]);

        // Reopen with populated cache hits all 28 entries.
        let reopened =
            HostTensors::open_with_device_cached(&descriptors, &[], &directory, Some(&mut cache))
                .unwrap();
        assert_eq!(cache.hits(), 28);
        assert_eq!(
            reopened.get("a_small_02").unwrap().1,
            &payload[32 * 1024 + 512..32 * 1024 + 768]
        );

        // Corrupt multiple tensors across batches (large tensor, mid-batch equal-length tensors,
        // and a smaller tensor whose name sorts earlier than all others); global lexicographic
        // minimum must win deterministically across repeated parallel runs.
        let mut corrupt = descriptors.clone();
        corrupt[24].sha256 = Sha256::from_bytes([0x11; 32]); // z_embed_large
        corrupt[19].sha256 = Sha256::from_bytes([0x22; 32]); // b_ple_shard_19 (batch 2)
        corrupt[10].sha256 = Sha256::from_bytes([0x33; 32]); // b_ple_shard_10 (batch 1)
        corrupt[6].sha256 = Sha256::from_bytes([0x44; 32]); // b_ple_shard_06 (batch 0)
        corrupt[26].sha256 = Sha256::from_bytes([0x55; 32]); // a_small_01 (small batch)
        for _ in 0..8 {
            let mut fresh_cache = VerifiedHostCache::new();
            assert!(matches!(
                HostTensors::open_with_device_cached(
                    &corrupt,
                    &[],
                    &directory,
                    Some(&mut fresh_cache),
                ),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "a_small_01"
            ));
            assert!(
                fresh_cache.is_empty(),
                "failed open must not commit cache entries"
            );
        }

        // Now corrupt only within the equal-length 24-tensor group across 3 batches;
        // earliest lexicographic mismatch inside batch 0 ("b_ple_shard_03") must win.
        let mut corrupt_ple = descriptors;
        corrupt_ple[3].sha256 = Sha256::from_bytes([0x66; 32]);
        corrupt_ple[7].sha256 = Sha256::from_bytes([0x77; 32]);
        corrupt_ple[11].sha256 = Sha256::from_bytes([0x88; 32]);
        corrupt_ple[22].sha256 = Sha256::from_bytes([0x99; 32]);
        for _ in 0..8 {
            assert!(matches!(
                HostTensors::open_with_device_cached(&corrupt_ple, &[], &directory, None),
                Err(HostTensorError::Package(PackageError::HashMismatch(name)))
                    if name == "b_ple_shard_03"
            ));
        }

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn plan_host_hash_batches_splits_large_run_tail_only_when_spilling() {
        // 1 embed_tokens (1.27 GiB) + 128 PLE shards (400 MiB) on 16 workers:
        // must produce 1 + 15x8 + 8x1 = 24 batches covering 0..129 once each.
        let embed_len = 1_365_000_000usize;
        let ple_len = 400 * 1024 * 1024usize;
        let mut items: Vec<(String, usize)> = Vec::with_capacity(129);
        items.push(("embed_tokens.weight".to_owned(), embed_len));
        for idx in 0..128usize {
            items.push((format!("layers.1.ple.shard_{idx:03}"), ple_len));
        }
        let lengths: Vec<usize> = items.iter().map(|(_, len)| *len).collect();
        let batches = plan_host_hash_batches(&lengths, 16);
        let sizes: Vec<usize> = batches.iter().map(|r| r.len()).collect();
        let mut expected_sizes = vec![1usize];
        expected_sizes.extend(std::iter::repeat_n(8usize, 15));
        expected_sizes.extend(std::iter::repeat_n(1usize, 8));
        assert_eq!(sizes, expected_sizes);

        // Every index 0..129 covered exactly once in strictly ascending order, and
        // names within each batch remain strictly ascending.
        let mut covered = Vec::with_capacity(129);
        for batch in &batches {
            for idx in batch.clone() {
                covered.push(idx);
            }
            for pair in items[batch.clone()].windows(2) {
                assert!(
                    pair[0].0 < pair[1].0,
                    "names within batch must stay ascending: {} vs {}",
                    pair[0].0,
                    pair[1].0
                );
            }
        }
        assert_eq!(covered, (0..129).collect::<Vec<_>>());

        // Non-multiple-of-8 large spillover run: 1 embed + 125 PLE shards on 16 workers ->
        // 1 + 15x8 + 5x1.
        let batches_125 = plan_host_hash_batches(&lengths[..126], 16);
        let sizes_125: Vec<usize> = batches_125.iter().map(|r| r.len()).collect();
        let mut expected_125 = vec![1usize];
        expected_125.extend(std::iter::repeat_n(8usize, 15));
        expected_125.extend(std::iter::repeat_n(1usize, 5));
        assert_eq!(sizes_125, expected_125);

        // No spillover: 128 large shards alone on 16 workers -> 16x8 (single wave).
        let no_spill = plan_host_hash_batches(&lengths[1..], 16);
        assert_eq!(
            no_spill.iter().map(|r| r.len()).collect::<Vec<_>>(),
            vec![8usize; 16]
        );

        // Single-worker host never splits large runs (keeps full 8-wide AVX2 batches).
        let single_worker = plan_host_hash_batches(&lengths[1..17], 1);
        assert_eq!(
            single_worker.iter().map(|r| r.len()).collect::<Vec<_>>(),
            vec![8usize, 8]
        );

        // Congested final wave: 1 embed + 25x8 (200) shards on 16 workers has 10
        // batches in wave 2 (9 non-tail batches), leaving only 7 workers (< 8 tail items),
        // so keep full 8-wide AVX2 batches.
        let mut congested = vec![embed_len];
        congested.extend(std::iter::repeat_n(ple_len, 25 * 8));
        let congested_batches = plan_host_hash_batches(&congested, 16);
        let mut expected_congested = vec![1usize];
        expected_congested.extend(std::iter::repeat_n(8usize, 25));
        assert_eq!(
            congested_batches
                .iter()
                .map(|r| r.len())
                .collect::<Vec<_>>(),
            expected_congested
        );

        // run_len <= 8 never splits even when spilling past workers.
        let short_large = plan_host_hash_batches(&lengths[..9], 1);
        assert_eq!(
            short_large.iter().map(|r| r.len()).collect::<Vec<_>>(),
            vec![1usize, 8]
        );

        // Small tensors (< 64 MiB) always batch in 8s even when spilling past workers.
        let mut small_lengths = vec![embed_len];
        small_lengths.extend(std::iter::repeat_n(1024 * 1024usize, 128));
        let small_batches = plan_host_hash_batches(&small_lengths, 16);
        let mut expected_small = vec![1usize];
        expected_small.extend(std::iter::repeat_n(8usize, 16));
        assert_eq!(
            small_batches.iter().map(|r| r.len()).collect::<Vec<_>>(),
            expected_small
        );
    }

    #[test]
    fn device_range_source_marks_device_only_files_and_fadvise_is_safe() {
        use crate::execution_package::DeviceRangeDescriptor;
        use std::os::unix::fs::FileExt;

        let directory = std::env::temp_dir().join(format!(
            "sm80-host-device-only-fadvise-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let shared_bytes: Vec<u8> = (0usize..128 * 1024)
            .map(|i| ((i.wrapping_mul(17) ^ 0x42) & 0xff) as u8)
            .collect();
        let device_only_bytes: Vec<u8> = (0usize..160 * 1024)
            .map(|i| ((i.wrapping_mul(31) ^ 0xa5) & 0xff) as u8)
            .collect();
        std::fs::write(directory.join("shared.bin"), &shared_bytes).unwrap();
        std::fs::write(directory.join("device_only.bin"), &device_only_bytes).unwrap();

        let host_descs = vec![descriptor(
            "embed_tokens.weight",
            "shared.bin",
            0,
            &shared_bytes[..4096],
        )];
        let device_descs = vec![
            DeviceTensorDescriptor {
                name: "layers.0.shared_device_weight".to_owned(),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new(65536).unwrap()],
                layout: Layout::RowMajor,
                range_count: 1,
                zero_tail_bytes: 0,
                ranges: vec![DeviceRangeDescriptor {
                    file: "shared.bin".to_owned(),
                    offset: 4096,
                    byte_length: 65536,
                    sha256: sha256(&shared_bytes[4096..4096 + 65536]),
                }],
            },
            DeviceTensorDescriptor {
                name: "layers.0.moe.w13_weight".to_owned(),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new((4 + 96 * 1024) as u64).unwrap()],
                layout: Layout::RowMajor,
                range_count: 2,
                zero_tail_bytes: 0,
                ranges: vec![
                    DeviceRangeDescriptor {
                        file: "device_only.bin".to_owned(),
                        offset: 0,
                        byte_length: 4,
                        sha256: sha256(&device_only_bytes[..4]),
                    },
                    DeviceRangeDescriptor {
                        file: "device_only.bin".to_owned(),
                        offset: 4096,
                        byte_length: 96 * 1024,
                        sha256: sha256(&device_only_bytes[4096..4096 + 96 * 1024]),
                    },
                ],
            },
        ];

        let opened = HostTensors::open_with_device(&host_descs, &device_descs, &directory).unwrap();
        let (_, shared_ranges) = opened.device("layers.0.shared_device_weight").unwrap();
        assert_eq!(shared_ranges.len(), 1);
        assert!(
            !shared_ranges[0].is_device_only_file,
            "file shared with host_tensors must have is_device_only_file == false"
        );

        let (_, device_only_ranges) = opened.device("layers.0.moe.w13_weight").unwrap();
        assert_eq!(device_only_ranges.len(), 2);
        assert!(
            device_only_ranges
                .iter()
                .all(|range| range.is_device_only_file),
            "file referenced only by device_tensors must have is_device_only_file == true"
        );

        // Advisory page-cache drop must safely handle shared files, small (< 64 KiB) ranges,
        // zero-length ranges, and large (>= 64 KiB) device-only ranges without altering reads.
        drop_device_range_page_cache(&shared_ranges[0]);
        drop_device_range_page_cache(&device_only_ranges[0]);
        drop_device_range_page_cache(&device_only_ranges[1]);
        let zero_range = DeviceRangeSource {
            shard_file_index: 0,
            file: device_only_ranges[0].file,
            path: device_only_ranges[0].path,
            offset: 0,
            byte_length: 0,
            is_device_only_file: true,
        };
        drop_device_range_page_cache(&zero_range);

        let mut verify_buf = vec![0u8; 96 * 1024];
        device_only_ranges[1]
            .file
            .read_exact_at(&mut verify_buf, device_only_ranges[1].offset)
            .unwrap();
        assert_eq!(verify_buf, &device_only_bytes[4096..4096 + 96 * 1024]);
        assert_eq!(
            opened.get("embed_tokens.weight").unwrap().1,
            &shared_bytes[..4096]
        );

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn plan_device_preverify_tier_enforces_strict_3gib_ram_bound() {
        assert_eq!(plan_device_preverify_tier(4096, 0, 16), (0, 0));
        assert_eq!(plan_device_preverify_tier(0, 20, 16), (3, 8));

        // 4 KiB small ranges: full 16 workers x 8-way AVX2 batching (512 KiB << 3 GiB).
        let (w_4k, b_4k) = plan_device_preverify_tier(4 * 1024, 256, 16);
        assert_eq!((w_4k, b_4k), (16, 8));
        assert!(w_4k * b_4k * 4 * 1024 <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES);

        // Exact 24 MiB threshold: 16 workers x 8 items x 24 MiB == 3 GiB exact.
        let (w_24m, b_24m) = plan_device_preverify_tier(24 * 1024 * 1024, 128, 16);
        assert_eq!((w_24m, b_24m), (16, 8));
        assert_eq!(
            w_24m * b_24m * 24 * 1024 * 1024,
            DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES
        );

        // 340 MiB NVFP4 w13 ranges (20 layers): 1 worker x 8-way AVX2 = 2,720 MiB <= 3,072 MiB.
        let len_340m = 340 * 1024 * 1024;
        let (w_340m, b_340m) = plan_device_preverify_tier(len_340m, 20, 16);
        assert_eq!((w_340m, b_340m), (1, 8));
        assert!(w_340m * b_340m * len_340m <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES);

        // 162 MiB NVFP4 w2 ranges (20 layers): 2 workers x 8-way AVX2 = 2,592 MiB <= 3,072 MiB.
        let len_162m = 162 * 1024 * 1024;
        let (w_162m, b_162m) = plan_device_preverify_tier(len_162m, 20, 16);
        assert_eq!((w_162m, b_162m), (2, 8));
        assert!(w_162m * b_162m * len_162m <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES);

        // Oversized > 3 GiB single range falls back to (1, 1) streaming mode.
        let len_4g = 4 * 1024 * 1024 * 1024;
        assert_eq!(plan_device_preverify_tier(len_4g, 2, 16), (1, 1));

        // Exhaustive sweep across sizes, counts, and host thread counts (>16 clamped to 16).
        for &byte_len in &[
            1usize,
            4096,
            65536,
            14 * 1024 * 1024,
            24 * 1024 * 1024,
            25 * 1024 * 1024,
            41 * 1024 * 1024,
            162 * 1024 * 1024,
            324 * 1024 * 1024,
            340 * 1024 * 1024,
            648 * 1024 * 1024,
            884 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES,
        ] {
            for &count in &[1usize, 2, 4, 7, 8, 9, 20, 128] {
                for &workers in &[1usize, 2, 4, 16, 64] {
                    let (active_w, batch_w) = plan_device_preverify_tier(byte_len, count, workers);
                    assert!((1..=DEVICE_PREVERIFY_MAX_WORKERS).contains(&active_w));
                    assert!((1..=DEVICE_PREVERIFY_MAX_BATCH).contains(&batch_w));
                    assert!(
                        active_w
                            .checked_mul(batch_w)
                            .and_then(|n| n.checked_mul(byte_len))
                            .is_some_and(|total| total <= DEVICE_PREVERIFY_MAX_INFLIGHT_BYTES),
                        "exceeded 3 GiB bound for len={byte_len}, count={count}, workers={workers}: ({active_w}, {batch_w})"
                    );
                }
            }
        }
    }

    #[test]
    fn preverify_device_ranges_batches_equal_lengths_deduplicates_and_detects_bit_flip() {
        use crate::execution_package::DeviceRangeDescriptor;

        let directory = std::env::temp_dir().join(format!(
            "sm80-device-preverify-batch-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let mut shard: Vec<u8> = (0usize..256 * 1024)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 5) ^ 0x5a) & 0xff) as u8)
            .collect();
        let shard_path = directory.join("model.safetensors");
        std::fs::write(&shard_path, &shard).unwrap();

        let mut device_descs = Vec::new();
        // 20 equal-length 4096-byte ranges (2x8 + 1x4 AVX2 batches)
        for idx in 0..20usize {
            let offset = idx * 4096;
            device_descs.push(DeviceTensorDescriptor {
                name: format!("layers.{idx}.w13"),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new(4096).unwrap()],
                layout: Layout::RowMajor,
                range_count: 1,
                zero_tail_bytes: 0,
                ranges: vec![DeviceRangeDescriptor {
                    file: "model.safetensors".to_owned(),
                    offset: offset as u64,
                    byte_length: 4096,
                    sha256: sha256(&shard[offset..offset + 4096]),
                }],
            });
        }
        // 9 equal-length 513-byte unaligned ranges + 1 duplicate alias of layers.0.w13
        let base_unaligned = 100 * 1024usize;
        for idx in 0..9usize {
            let offset = base_unaligned + idx * 521;
            device_descs.push(DeviceTensorDescriptor {
                name: format!("layers.{idx}.unaligned"),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new(513).unwrap()],
                layout: Layout::RowMajor,
                range_count: 1,
                zero_tail_bytes: 0,
                ranges: vec![DeviceRangeDescriptor {
                    file: "model.safetensors".to_owned(),
                    offset: offset as u64,
                    byte_length: 513,
                    sha256: sha256(&shard[offset..offset + 513]),
                }],
            });
        }
        device_descs.push(DeviceTensorDescriptor {
            name: "tied_alias".to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(4096).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: "model.safetensors".to_owned(),
                offset: 0,
                byte_length: 4096,
                sha256: sha256(&shard[..4096]),
            }],
        });

        let ht = HostTensors::open_with_device(&[], &device_descs, &directory).unwrap();
        let mut verified = VerifiedDeviceRanges::new();
        let newly_hashed = ht.preverify_device_ranges_into(&mut verified).unwrap();
        // 20 + 9 unique ranges (tied_alias shares offset=0, len=4096).
        assert_eq!(newly_hashed, 29);
        assert_eq!(verified.len(), 29);

        // Second call (e.g. DP=2 Replica 1 or incremental DSpark merge) hashes 0 duplicates.
        assert_eq!(ht.preverify_device_ranges_into(&mut verified).unwrap(), 0);

        for desc in &device_descs {
            let (_, sources) = ht.device(&desc.name).unwrap();
            assert_eq!(
                verified.get_for_source(&sources[0]),
                Some(desc.ranges[0].sha256),
                "digest mismatch for {}",
                desc.name
            );
        }

        // Flip 1 bit in layers.13.w13 on disk before opening + pre-verifying:
        // preverify_device_ranges stores the mutated disk digest so downstream load
        // catches the exact mismatch only on layers.13.w13.
        shard[13 * 4096 + 777] ^= 0x01;
        std::fs::write(&shard_path, &shard).unwrap();
        let ht_corrupt = HostTensors::open_with_device(&[], &device_descs, &directory).unwrap();
        let verified_corrupt = ht_corrupt.preverify_device_ranges(None).unwrap();
        for desc in &device_descs {
            let (_, sources) = ht_corrupt.device(&desc.name).unwrap();
            let actual = verified_corrupt.get_for_source(&sources[0]).unwrap();
            if desc.name == "layers.13.w13" {
                assert_ne!(actual, desc.ranges[0].sha256);
                assert_eq!(actual, sha256(&shard[13 * 4096..14 * 4096]));
            } else {
                assert_eq!(actual, desc.ranges[0].sha256);
            }
        }

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn preverify_device_ranges_invalidates_when_backing_file_replaced_or_modified() {
        use crate::execution_package::DeviceRangeDescriptor;
        use std::time::Duration;

        let directory = std::env::temp_dir().join(format!(
            "sm80-device-preverify-inval-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let shard_path = directory.join("weights.safetensors");
        let original: Vec<u8> = (0usize..16 * 1024)
            .map(|i| ((i.wrapping_mul(29) ^ 0x11) & 0xff) as u8)
            .collect();
        std::fs::write(&shard_path, &original).unwrap();

        let device_descs = vec![DeviceTensorDescriptor {
            name: "layers.0.wq".to_owned(),
            dtype: DType::U8,
            shape: vec![NonZeroU64::new(8192).unwrap()],
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: "weights.safetensors".to_owned(),
                offset: 0,
                byte_length: 8192,
                sha256: sha256(&original[..8192]),
            }],
        }];

        let ht1 = HostTensors::open_with_device(&[], &device_descs, &directory).unwrap();
        let verified = ht1.preverify_device_ranges(None).unwrap();
        let (_, src1) = ht1.device("layers.0.wq").unwrap();
        assert_eq!(
            verified.get_for_source(&src1[0]),
            Some(device_descs[0].ranges[0].sha256)
        );

        // 1. Atomic replacement via rename (same length, new inode, 1-bit flip).
        let tmp_path = directory.join("weights.safetensors.tmp");
        let mut replaced = original.clone();
        replaced[42] ^= 0x80;
        std::fs::write(&tmp_path, &replaced).unwrap();
        std::fs::rename(&tmp_path, &shard_path).unwrap();

        let ht2 = HostTensors::open_with_device(&[], &device_descs, &directory).unwrap();
        let (_, src2) = ht2.device("layers.0.wq").unwrap();
        assert_eq!(
            verified.get_for_source(&src2[0]),
            None,
            "replaced file with new inode must miss VerifiedDeviceRanges"
        );

        // 2. In-place modification that ALSO restores the original `mtime` (`set_modified(orig_mtime)`):
        //    Unix `ctime` / `ctime_nsec` cannot be rolled back by userspace `utimensat`, so
        //    `VerifiedDeviceRanges::get_for_source` still misses on the live open FD.
        let verified2 = ht2.preverify_device_ranges(None).unwrap();
        assert!(verified2.get_for_source(&src2[0]).is_some());
        std::thread::sleep(Duration::from_millis(20));
        {
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(&shard_path)
                .unwrap();
            let orig_mtime = f.metadata().unwrap().modified().unwrap();
            f.write_all_at(&[replaced[0] ^ 0x01], 0).unwrap();
            f.set_modified(orig_mtime).unwrap();
            assert_eq!(
                f.metadata().unwrap().modified().unwrap(),
                orig_mtime,
                "test setup must restore exact mtime"
            );
        }
        assert_eq!(
            verified2.get_for_source(&src2[0]),
            None,
            "in-place modified file with restored mtime must miss VerifiedDeviceRanges via ctime"
        );

        // 3. Mid-preverify concurrent write + mtime restoration: `preverify_device_ranges_into`
        //    re-stats each involved open file after worker batches finish and drops digests for
        //    any file whose post-read `FileIdentity` diverged from `identities_before`, while
        //    preserving untouched files in the same `HostTensors`.
        let untouched_path = directory.join("untouched.safetensors");
        std::fs::write(&untouched_path, &original).unwrap();
        let two_file_descs = vec![
            device_descs[0].clone(),
            DeviceTensorDescriptor {
                name: "layers.0.wk".to_owned(),
                dtype: DType::U8,
                shape: vec![NonZeroU64::new(8192).unwrap()],
                layout: Layout::RowMajor,
                range_count: 1,
                zero_tail_bytes: 0,
                ranges: vec![DeviceRangeDescriptor {
                    file: "untouched.safetensors".to_owned(),
                    offset: 0,
                    byte_length: 8192,
                    sha256: sha256(&original[..8192]),
                }],
            },
        ];
        let ht_mid = HostTensors::open_with_device(&[], &two_file_descs, &directory).unwrap();
        let mut verified_mid = VerifiedDeviceRanges::new();
        let inserted = ht_mid
            .preverify_device_ranges_inner(&mut verified_mid, || {
                std::thread::sleep(Duration::from_millis(20));
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&shard_path)
                    .unwrap();
                let orig_mtime = f.metadata().unwrap().modified().unwrap();
                f.write_all_at(&[0xfe], 17).unwrap();
                f.set_modified(orig_mtime).unwrap();
                assert_eq!(f.metadata().unwrap().modified().unwrap(), orig_mtime);
            })
            .unwrap();
        assert_eq!(
            inserted, 1,
            "only the untouched file may commit into VerifiedDeviceRanges"
        );
        assert_eq!(verified_mid.len(), 1);
        let (_, src_mutated) = ht_mid.device("layers.0.wq").unwrap();
        let (_, src_untouched) = ht_mid.device("layers.0.wk").unwrap();
        assert_eq!(
            verified_mid.get_for_source(&src_mutated[0]),
            None,
            "file mutated mid-preverify must not poison VerifiedDeviceRanges"
        );
        assert_eq!(
            verified_mid.get_for_source(&src_untouched[0]),
            Some(two_file_descs[1].ranges[0].sha256)
        );

        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn w2_deferred_embedding_rejects_the_same_corruption_at_join() {
        let directory = std::env::temp_dir().join(format!("sm80-w2-embed-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("embed.bin");
        let good = [9, 7, 5, 3];
        let descriptor = HostTensorDescriptor {
            name: crate::executor::EMBEDDING.to_owned(),
            dtype: DType::Bf16,
            shape: vec![NonZeroU64::new(2).unwrap(), NonZeroU64::new(1).unwrap()],
            layout: Layout::RowMajor,
            file: "embed.bin".to_owned(),
            offset: 0,
            byte_length: good.len() as u64,
            sha256: sha256(&good),
        };
        let descriptors = std::slice::from_ref(&descriptor);
        std::fs::write(&path, good).unwrap();
        let (_, deferred) = HostTensors::open_with_device_deferred_host_tables(
            descriptors,
            &[],
            &directory,
            None,
            Some(1),
            true,
        )
        .unwrap();
        deferred.unwrap().verify(1).unwrap();

        std::fs::write(&path, [9, 7, 5, 4]).unwrap();
        let eager_error = HostTensors::open_with_device_deferred_ple_shared_cache(
            descriptors,
            &[],
            &directory,
            None,
            Some(1),
        )
        .err()
        .unwrap();
        let (_, deferred) = HostTensors::open_with_device_deferred_host_tables(
            descriptors,
            &[],
            &directory,
            None,
            Some(1),
            true,
        )
        .unwrap();
        let deferred_error = deferred.unwrap().verify(1).unwrap_err();
        assert!(
            matches!(&eager_error, HostTensorError::Package(PackageError::HashMismatch(name)) if name == &descriptor.name)
        );
        assert_eq!(eager_error.to_string(), deferred_error.to_string());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn deferred_ple_shard_hash_verifies_multi_file_and_rejects_single_flipped_byte() {
        let directory = std::env::temp_dir().join(format!(
            "sm80-host-deferred-ple-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();

        let embed_bytes: Vec<u8> = (0..4096).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        std::fs::write(directory.join("embed.safetensors"), &embed_bytes).unwrap();
        let mut descriptors = vec![HostTensorDescriptor {
            name: "embed_tokens.weight".to_owned(),
            dtype: DType::Bf16,
            shape: vec![NonZeroU64::new(64).unwrap(), NonZeroU64::new(32).unwrap()],
            layout: Layout::RowMajor,
            file: "embed.safetensors".to_owned(),
            offset: 0,
            byte_length: embed_bytes.len() as u64,
            sha256: sha256(&embed_bytes),
        }];
        let mut shard_payloads = Vec::new();
        for idx in 0..6usize {
            let file_name = format!("ple_shard_{}.safetensors", idx % 4);
            let data: Vec<u8> = (0..8192)
                .map(|i| (((i * 29) ^ (idx * 71 + 3)) & 0xff) as u8)
                .collect();
            shard_payloads.push((file_name, data));
        }
        // Write 4 distinct safetensors files (files 0 and 1 hold 2 shards each, files 2 and 3 hold 1).
        let mut file_offsets: HashMap<String, u64> = HashMap::new();
        let mut file_buffers: HashMap<String, Vec<u8>> = HashMap::new();
        for (idx, (file_name, data)) in shard_payloads.iter().enumerate() {
            let offset = *file_offsets.get(file_name).unwrap_or(&0);
            file_buffers
                .entry(file_name.clone())
                .or_default()
                .extend_from_slice(data);
            file_offsets.insert(file_name.clone(), offset + data.len() as u64);
            descriptors.push(HostTensorDescriptor {
                name: format!("layers.0.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"),
                dtype: DType::Fp8E4m3,
                shape: vec![NonZeroU64::new(64).unwrap(), NonZeroU64::new(128).unwrap()],
                layout: Layout::RowMajor,
                file: file_name.clone(),
                offset,
                byte_length: data.len() as u64,
                sha256: sha256(data),
            });
        }
        for (file_name, buf) in &file_buffers {
            std::fs::write(directory.join(file_name), buf).unwrap();
        }

        // 1. Valid multi-file open: embed verified eagerly, 6 PLE shards across 4 files deferred.
        let shared_cache = Arc::new(Mutex::new(VerifiedHostCache::new()));
        let (host, deferred) = HostTensors::open_with_device_deferred_ple_shared_cache(
            &descriptors,
            &[],
            &directory,
            Some(Arc::clone(&shared_cache)),
            Some(4),
        )
        .unwrap();
        let deferred = deferred.expect("uncached PLE shards must be deferred");
        assert_eq!(deferred.pending_tensors(), 6);
        assert_eq!(deferred.distinct_files(), 4);
        assert_eq!(shared_cache.lock().unwrap().len(), 1); // embed_tokens verified eagerly
        deferred.verify(4).unwrap();
        assert_eq!(shared_cache.lock().unwrap().len(), 7);
        assert!(host.get("embed_tokens.weight").is_some());

        // 2. Subsequent open hits shared cache for all 7 tensors -> deferred is None.
        let (_, deferred_cached) = HostTensors::open_with_device_deferred_ple_shared_cache(
            &descriptors,
            &[],
            &directory,
            Some(Arc::clone(&shared_cache)),
            Some(4),
        )
        .unwrap();
        assert!(deferred_cached.is_none());
        assert_eq!(shared_cache.lock().unwrap().hits(), 7);

        // 3. Flip a single byte in shard_2 and shard_5; deferred verify MUST catch and reject
        //    with deterministic lowest-lexicographic HashMismatch (`shard_2`).
        let fresh_cache = Arc::new(Mutex::new(VerifiedHostCache::new()));
        let mut corrupt_file2 = std::fs::read(directory.join("ple_shard_2.safetensors")).unwrap();
        corrupt_file2[1234] ^= 0x01;
        std::fs::write(directory.join("ple_shard_2.safetensors"), &corrupt_file2).unwrap();
        let mut corrupt_file1 = std::fs::read(directory.join("ple_shard_1.safetensors")).unwrap();
        let last = corrupt_file1.len() - 1;
        corrupt_file1[last] ^= 0x80; // inside shard_5 (second shard in file 1)
        std::fs::write(directory.join("ple_shard_1.safetensors"), &corrupt_file1).unwrap();

        let (_, deferred_corrupt) = HostTensors::open_with_device_deferred_ple_shared_cache(
            &descriptors,
            &[],
            &directory,
            Some(fresh_cache),
            Some(4),
        )
        .unwrap();
        let err = deferred_corrupt.unwrap().verify(4).unwrap_err();
        assert!(
            matches!(
                err,
                HostTensorError::Package(PackageError::HashMismatch(ref name))
                    if name == "layers.0.ple.ple_embedding.ngram_embedding.shard_2.weight"
            ),
            "expected deterministic lowest-lexicographic HashMismatch for shard_2, got {err}"
        );

        std::fs::remove_dir_all(&directory).unwrap();
    }
}
