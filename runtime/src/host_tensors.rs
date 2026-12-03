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

    pub(crate) fn open_tracked(path: &Path) -> std::io::Result<(Self, OpenedFileIdentity)> {
        let (mapping, file) = Mapping::open(path)?;
        let identity = FileIdentity::from_open_file(path, &file)?;
        if mapping.length as u64 != identity.len {
            return Err(std::io::Error::other("package size changed while mapping"));
        }
        mapping.advise(MADV_SEQUENTIAL);
        Ok((
            Self(mapping),
            OpenedFileIdentity {
                path: path.to_owned(),
                file,
                identity,
            },
        ))
    }
}

pub(crate) struct OpenedFileIdentity {
    path: PathBuf,
    file: File,
    identity: FileIdentity,
}

impl OpenedFileIdentity {
    pub(crate) fn verify(&self) -> std::io::Result<()> {
        if self.identity.matches_open_path(&self.path, &self.file)? {
            Ok(())
        } else {
            Err(std::io::Error::other(format!(
                "{}: package file changed during startup",
                self.path.display()
            )))
        }
    }
}

pub struct DeviceRangeSource<'a> {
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
        let split_huge_solo =
            workers > 1 && target_len >= 256 * 1024 * 1024 && run_len > 1 && run_len <= workers;
        let split_tail = !split_huge_solo
            && workers > 1
            && target_len >= LARGE_RUN_TAIL_SPLIT_MIN_BYTES
            && run_len > HOST_HASH_MAX_BATCH
            && batches.len() + full_batches > workers
            && tail_workers >= tail_len;
        if split_huge_solo {
            for pos in run_start..run_end {
                batches.push(pos..pos + 1);
            }
        } else if split_tail {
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
        Ok(Self::from_metadata(path, file.metadata()?))
    }

    fn matches_open_path(&self, path: &Path, file: &File) -> std::io::Result<bool> {
        let open = Self::from_open_file(path, file)?;
        let named = Self::from_metadata(path, path.metadata()?);
        Ok(open == *self && named == *self)
    }

    fn from_metadata(path: &Path, metadata: std::fs::Metadata) -> Self {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        Self {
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
        }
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
    let mut hasher = crate::fast_sha256::FastSha256::new();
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
    Ok(Sha256::from_bytes(hasher.finalize()))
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

/// Pending SHA-256 verification for host-only PLE shard tables that are not
/// uploaded to GPU or read during executor construction (`--fast-startup-parallel`).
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
        let cap = self.items.len().clamp(1, max_workers.clamp(1, 16));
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

    /// Number of pending deferred host tensors whose byte length is at least `min_bytes`.
    pub fn count_at_least(&self, min_bytes: usize) -> usize {
        self.items
            .iter()
            .filter(|item| item.end.saturating_sub(item.start) >= min_bytes)
            .count()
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
    startup_identities: Option<Vec<FileIdentity>>,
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
        cache: Option<&mut VerifiedHostCache>,
    ) -> Result<Self, HostTensorError> {
        Self::open_with_device_inner(descriptors, device_descriptors, directory, cache, false)
    }

    pub(crate) fn open_with_startup_identities(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
    ) -> Result<Self, HostTensorError> {
        Self::open_with_device_inner(descriptors, device_descriptors, directory, None, true)
    }

    fn open_with_device_inner(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        mut cache: Option<&mut VerifiedHostCache>,
        track_startup: bool,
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
        let identities = if cache.is_some() || track_startup {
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
            let key = identities.as_ref().filter(|_| cache.is_some()).map(|ids| {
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
        let host = Self {
            mappings,
            files: sources,
            paths,
            host_file_flags,
            tensors,
            device_tensors,
            startup_identities: identities.filter(|_| track_startup),
        };
        host.verify_startup_identities()?;
        Ok(host)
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
        Self::open_with_device_split_shared_cache(
            descriptors,
            device_descriptors,
            directory,
            None,
            cache,
            true,
            false,
            false,
            eager_max_workers,
        )
    }

    /// Opens host/device checkpoint files with startup identity tracking and defers ALL
    /// host-tensor SHA-256 verification into [`DeferredHostHash`] so Rank 0 and Rank 1
    /// Engram/embedding hashes can overlap with GPU weight uploads before readiness.
    pub(crate) fn open_deferred_all_with_startup_identities(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
    ) -> Result<(Arc<Self>, Option<DeferredHostHash>), HostTensorError> {
        Self::open_with_device_split_shared_cache(
            descriptors,
            device_descriptors,
            directory,
            None,
            None,
            false,
            true,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_with_device_split_shared_cache(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        borrowed_cache: Option<&Mutex<VerifiedHostCache>>,
        owned_cache: Option<Arc<Mutex<VerifiedHostCache>>>,
        defer_ple_shards: bool,
        defer_all_host: bool,
        track_startup: bool,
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
        let identities = if cache_ref.is_some() || track_startup {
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
                let key = identities.as_ref().filter(|_| cache_ref.is_some()).map(|ids| {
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
                if defer_all_host || (defer_ple_shards && is_deferred_ple_shard_name(&descriptor.name)) {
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
            startup_identities: identities.filter(|_| track_startup),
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

    pub(crate) fn verify_startup_identities(&self) -> Result<(), HostTensorError> {
        if let Some(ids) = &self.startup_identities {
            for ((file, path), expected) in self.files.iter().zip(&self.paths).zip(ids) {
                let io = |source| HostTensorError::Io {
                    path: path.clone(),
                    source,
                };
                if !expected.matches_open_path(path, file).map_err(io)? {
                    return Err(io(std::io::Error::other(
                        "checkpoint file changed during startup",
                    )));
                }
            }
        }
        Ok(())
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
        self.preverify_device_ranges_inner(verified, |_| true, || {})
    }

    pub(crate) fn preverify_selected_device_ranges(
        &self,
        include: impl Fn(&DeviceTensorDescriptor) -> bool,
    ) -> Result<VerifiedDeviceRanges, HostTensorError> {
        let mut verified = VerifiedDeviceRanges::default();
        self.preverify_device_ranges_inner(&mut verified, include, || {})?;
        Ok(verified)
    }

    fn preverify_device_ranges_inner(
        &self,
        verified: &mut VerifiedDeviceRanges,
        include: impl Fn(&DeviceTensorDescriptor) -> bool,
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
            if !include(descriptor) {
                continue;
            }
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
    use crate::execution_package::{DType, Layout, sha256};
    use std::num::NonZeroU64;

    #[test]
    fn startup_identity_rejects_in_place_write_and_path_replacement() {
        let dir = std::env::temp_dir().join(format!("sm80-startup-identity-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("weights");
        let original = b"verified checkpoint bytes";
        std::fs::write(&path, original).unwrap();
        let ranges = [descriptor("weight", "weights", 0, original)];
        let open = || HostTensors::open_with_startup_identities(&ranges, &[], &dir).unwrap();
        let host = open();
        let before = path.metadata().unwrap().modified().unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all_at(b"changed!", 0).unwrap();
        file.write_all_at(original, 0).unwrap();
        file.set_modified(before).unwrap();
        assert!(host.verify_startup_identities().is_err());
        let host = open();
        std::fs::rename(&path, dir.join("old")).unwrap();
        std::fs::write(&path, original).unwrap();
        assert!(host.verify_startup_identities().is_err());
        open().verify_startup_identities().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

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
    fn verified_host_cache_checks_expected_digests_and_file_identity() {
        let dir = std::env::temp_dir().join(format!("sm80-host-verify-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes: Vec<_> = (0..=255).cycle().take(4096).collect();
        let descriptors = [
            descriptor("a", "tensor.bin", 3, &bytes[3..259]),
            descriptor("z", "tensor.bin", 1024, &bytes[1024..]),
        ];
        let path = dir.join("tensor.bin");
        std::fs::write(&path, &bytes).unwrap();
        let mut cache = VerifiedHostCache::new();
        let mut open = |ranges: &[HostTensorDescriptor]| {
            HostTensors::open_with_device_cached(ranges, &[], &dir, Some(&mut cache))
        };
        for _ in 0..2 {
            let tensors = open(&descriptors).unwrap();
            assert_eq!(tensors.get("a").unwrap().1, &bytes[3..259]);
            assert_eq!(tensors.get("z").unwrap().1, &bytes[1024..]);
        }
        for replace_file in [false, true] {
            let mut specs = descriptors.clone();
            if replace_file {
                let replacement = dir.join("replacement.bin");
                std::fs::write(&replacement, vec![0; bytes.len()]).unwrap();
                std::fs::rename(replacement, &path).unwrap();
            } else {
                for spec in &mut specs {
                    spec.sha256 = Sha256::from_bytes([0; 32]);
                }
            }
            assert!(
                matches!(open(&specs), Err(HostTensorError::Package(PackageError::HashMismatch(name))) if name == "a")
            );
        }
        assert!(cache.hits() >= 2);
        assert!(cache.misses() >= 4);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn deferred_ple_and_device_preverification_use_disk_digests() {
        use crate::execution_package::DeviceRangeDescriptor;
        let dir = std::env::temp_dir().join(format!("sm80-host-deferred-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = vec![0x39; 256];
        let name = "layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let host = descriptor(name, "data.bin", 0, &bytes);
        let device = DeviceTensorDescriptor {
            name: "projection".into(),
            dtype: DType::U8,
            shape: host.shape.clone(),
            layout: Layout::RowMajor,
            range_count: 1,
            zero_tail_bytes: 0,
            ranges: vec![DeviceRangeDescriptor {
                file: host.file.clone(),
                offset: 0,
                byte_length: host.byte_length,
                sha256: host.sha256,
            }],
        };
        for corrupt in [false, true] {
            let mut disk = bytes.clone();
            disk[7] ^= u8::from(corrupt);
            std::fs::write(dir.join(&host.file), &disk).unwrap();
            let (tensors, deferred) = HostTensors::open_with_device_deferred_ple_shared_cache(
                std::slice::from_ref(&host),
                std::slice::from_ref(&device),
                &dir,
                None,
                Some(2),
            )
            .unwrap();
            let verified = deferred.unwrap().verify(2);
            if corrupt {
                assert!(
                    matches!(verified, Err(HostTensorError::Package(PackageError::HashMismatch(which))) if which == name)
                );
            } else {
                verified.unwrap();
            }
            let mut cached = VerifiedDeviceRanges::new();
            assert_eq!(
                tensors.preverify_device_ranges_into(&mut cached).unwrap(),
                1
            );
            assert_eq!(
                tensors.preverify_device_ranges_into(&mut cached).unwrap(),
                0
            );
            let (_, sources) = tensors.device(&device.name).unwrap();
            assert_eq!(cached.get_for_source(&sources[0]), Some(sha256(&disk)));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn deferred_host_count_at_least_filters_by_byte_threshold() {
        let dir = std::env::temp_dir().join(format!(
            "sm80-host-deferred-threshold-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = vec![0x5a; 4096];
        std::fs::write(dir.join("tables.bin"), &bytes).unwrap();
        let descriptors = [
            descriptor("small", "tables.bin", 0, &bytes[..128]),
            descriptor("big_a", "tables.bin", 128, &bytes[128..1152]),
            descriptor("big_b", "tables.bin", 1152, &bytes[1152..3200]),
        ];
        let (_host, deferred) =
            HostTensors::open_deferred_all_with_startup_identities(&descriptors, &[], &dir)
                .unwrap();
        let deferred = deferred.unwrap();
        assert_eq!(deferred.pending_tensors(), 3);
        assert_eq!(deferred.count_at_least(128), 3);
        assert_eq!(deferred.count_at_least(1024), 2);
        assert_eq!(deferred.count_at_least(2048), 1);
        assert_eq!(deferred.count_at_least(4096), 0);
        deferred.verify(2).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
