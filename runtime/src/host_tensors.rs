//! Checkpoint-backed package tensors, hash-checked before use. PLE and embeddings use read-only
//! mappings; unchanged device weights use checked `pread` from the same validated files instead
//! of being duplicated in the package or accessed through truncation-unsafe device-range mappings.

use std::collections::HashMap;
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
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
struct FileIdentity {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

impl FileIdentity {
    fn from_open_file(path: &Path, file: &File) -> std::io::Result<Self> {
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
        })
    }
}

type CacheKey = (FileIdentity, u64, u64);

/// Process-local cache of SHA-256 digests already verified against immutable
/// checkpoint files during startup (e.g. `rank0` -> `rank1` -> `drafter`).
///
/// Keys capture canonical path, file length, modification time, and (on Unix)
/// `(dev, ino)` from the open file descriptor so replaced or modified files
/// miss and are re-hashed. Cached digests are still compared against each
/// package's expected `sha256`, preserving exact `HashMismatch` rejection.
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

pub struct HostTensors {
    mappings: Vec<Mapping>,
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
        let mut mappings = Vec::with_capacity(files.len());
        let mut sources = Vec::with_capacity(files.len());
        let mut paths = Vec::with_capacity(files.len());
        for file in &files {
            let path = directory.join(file);
            let (mapping, source) = Mapping::open(&path).map_err(|source| HostTensorError::Io {
                path: path.clone(),
                source,
            })?;
            mappings.push(mapping);
            sources.push(source);
            paths.push(path);
        }
        for (descriptor, index) in tensors.values() {
            let end = descriptor.offset.checked_add(descriptor.byte_length);
            if end.is_none_or(|end| end > mappings[*index].length as u64) {
                return Err(HostTensorError::Package(PackageError::TensorOutOfBounds(
                    descriptor.name.clone(),
                )));
            }
        }
        for (descriptor, indices) in device_tensors.values() {
            for (range, &index) in descriptor.ranges.iter().zip(indices) {
                let end = range.offset.checked_add(range.byte_length);
                if end.is_none_or(|end| end > mappings[index].length as u64) {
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
                &mappings[*index].bytes()[start..end],
                &descriptor.sha256,
                key,
            ));
        }
        for &index in &uncached_files {
            mappings[index].advise(MADV_SEQUENTIAL);
        }
        let (uncached_mismatch, verified_entries) = if work.is_empty() {
            (None, Vec::new())
        } else {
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
            let available_workers = std::thread::available_parallelism().map_or(4, usize::from);
            let lengths: Vec<usize> = work.iter().map(|(_, bytes, _, _)| bytes.len()).collect();
            let batches = plan_host_hash_batches(&lengths, available_workers);
            let next = AtomicUsize::new(0);
            let workers = available_workers.min(batches.len().max(1));
            let seed_mismatch = cached_mismatch.as_deref();
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        let next = &next;
                        let work = &work;
                        let batches = &batches;
                        scope.spawn(move || {
                            let mut bound: Option<&str> = seed_mismatch;
                            let mut found: Option<&str> = None;
                            let mut verified: Vec<(CacheKey, Sha256)> = Vec::new();
                            let mut active_indices: Vec<usize> = Vec::with_capacity(8);
                            let mut active_slices: Vec<&[u8]> = Vec::with_capacity(8);
                            while let Some(batch) =
                                batches.get(next.fetch_add(1, Ordering::Relaxed))
                            {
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
                    let (worker_mismatch, worker_verified) =
                        handle.join().expect("hash worker panicked");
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
        };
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
        // rows. Device-range files are read with `pread`, not through
        // these mappings, so their advice only matters during the hash.
        let host_files: std::collections::HashSet<usize> =
            tensors.values().map(|(_, index)| *index).collect();
        let host_file_flags: Vec<bool> = (0..mappings.len())
            .map(|index| host_files.contains(&index))
            .collect();
        for (index, mapping) in mappings.iter().enumerate() {
            mapping.advise(if host_file_flags[index] || device_descriptors.is_empty() {
                MADV_RANDOM
            } else {
                MADV_SEQUENTIAL
            });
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

    pub fn get(&self, name: &str) -> Option<(&HostTensorDescriptor, &[u8])> {
        self.tensors.get(name).map(|(descriptor, index)| {
            let start = descriptor.offset as usize;
            let end = start + descriptor.byte_length as usize;
            (descriptor, &self.mappings[*index].bytes()[start..end])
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
        &self.mappings[tensor.mapping].bytes()[tensor.start..tensor.end]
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
}
