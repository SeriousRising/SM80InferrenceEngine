//! Checkpoint-backed package tensors, hash-checked before use. PLE and embeddings use read-only
//! mappings; unchanged device weights use checked `pread` from the same validated files instead
//! of being duplicated in the package or accessed through truncation-unsafe device-range mappings.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::execution_package::{DeviceTensorDescriptor, HostTensorDescriptor, PackageError};
use crate::sha256_mb::first_hash_mismatch;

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

impl HostTensorRef {
    fn new((descriptor, mapping): &(HostTensorDescriptor, usize)) -> Self {
        let start = descriptor.offset as usize;
        Self {
            mapping: *mapping,
            start,
            end: start + descriptor.byte_length as usize,
        }
    }
}

fn is_deferred_ple_shard_name(name: &str) -> bool {
    name.contains(".ple_embedding.ngram_embedding.shard_")
}

/// Pending SHA-256 verification for host-only PLE shard tables that are not
/// uploaded to GPU or read during executor construction (`--fast-startup-parallel`).
///
/// Callers MUST invoke [`Self::verify`] and check its `Result` before returning
/// an executor built against the associated [`HostTensors`], so every byte of
/// every host shard is cryptographically verified before serving.
pub struct DeferredHostHash {
    host: Arc<HostTensors>,
    /// Indices of the files that hold the tables.
    files: HashSet<usize>,
}

impl DeferredHostHash {
    /// Verifies all deferred PLE shard tables across `min(tables, max_workers.clamp(1, 16))`
    /// worker threads using 8-wide AVX2 multi-buffer SHA-256, preserving deterministic
    /// lowest-lexicographic `PackageError::HashMismatch` reporting.
    pub fn verify(self, max_workers: usize) -> Result<(), HostTensorError> {
        let tables: Vec<_> = self
            .host
            .tensors
            .values()
            .filter(|(descriptor, _)| is_deferred_ple_shard_name(&descriptor.name))
            .collect();
        let cap = tables.len().clamp(1, max_workers.clamp(1, 16));
        let verified = self.host.check_hashes(tables, cap);
        for index in self.files {
            if let Some(mapping) = self.host.mappings[index].as_ref() {
                mapping.advise(MADV_RANDOM);
            }
        }
        verified
    }
}

pub struct HostTensors {
    mappings: Vec<Option<Mapping>>,
    files: Vec<File>,
    paths: Vec<PathBuf>,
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
    /// Maps each referenced file once, checks bounds, validates host tensors in parallel,
    /// and retains ordered ranges for hash-checked device upload. Validation is not optional.
    pub fn open_with_device(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
    ) -> Result<Self, HostTensorError> {
        let (host, _) =
            Self::open_checked(descriptors, device_descriptors, directory, false, None)?;
        Ok(host)
    }

    /// Opens and maps host/device checkpoint files immediately, verifies all
    /// non-PLE-shard host tensors synchronously (e.g. `embed_tokens.weight` and
    /// any GPU-uploaded host tensors), and returns an optional [`DeferredHostHash`]
    /// covering host-only PLE shard tables (`*.ple_embedding.ngram_embedding.shard_*`)
    /// so their parallel SHA-256 verification can overlap with GPU H2D weight upload.
    pub fn open_with_device_deferred_ple(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        max_workers: Option<usize>,
    ) -> Result<(Arc<Self>, Option<DeferredHostHash>), HostTensorError> {
        let (host, files) = Self::open_checked(
            descriptors,
            device_descriptors,
            directory,
            true,
            max_workers,
        )?;
        let host = Arc::new(host);
        let deferred = (!files.is_empty()).then(|| DeferredHostHash {
            host: Arc::clone(&host),
            files,
        });
        Ok((host, deferred))
    }

    /// With `defer_ple` the PLE shard tables stay unverified, and the indices of the
    /// files that hold them are returned.
    fn open_checked(
        descriptors: &[HostTensorDescriptor],
        device_descriptors: &[DeviceTensorDescriptor],
        directory: &Path,
        defer_ple: bool,
        max_workers: Option<usize>,
    ) -> Result<(Self, HashSet<usize>), HostTensorError> {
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
        let host = Self {
            mappings,
            files: sources,
            paths,
            tensors,
            device_tensors,
        };
        for mapping in host.mappings.iter().flatten() {
            mapping.advise(MADV_SEQUENTIAL);
        }
        let (deferred, eager): (Vec<_>, Vec<_>) = host
            .tensors
            .values()
            .partition(|(descriptor, _)| defer_ple && is_deferred_ple_shard_name(&descriptor.name));
        host.check_hashes(eager, max_workers.unwrap_or(usize::MAX))?;
        let deferred_files: HashSet<usize> = deferred.iter().map(|(_, index)| *index).collect();
        // After the sequential hash pass, files holding host tensors (the
        // PLE shards, the embedding shard) are read by scattered row
        // lookups: MADV_RANDOM stops readahead from amplifying each row
        // fault into a large speculative read that also evicts other
        // rows. Files with pending PLE hashes switch when
        // `DeferredHostHash::verify` completes.
        for (index, mapping) in host.mappings.iter().enumerate() {
            if let Some(mapping) = mapping
                && !deferred_files.contains(&index)
            {
                mapping.advise(MADV_RANDOM);
            }
        }
        Ok((host, deferred_files))
    }

    /// Hashes `tensors` in parallel and reports the lowest mismatching name.
    fn check_hashes(
        &self,
        mut tensors: Vec<&(HostTensorDescriptor, usize)>,
        max_workers: usize,
    ) -> Result<(), HostTensorError> {
        tensors.sort_by(|left, right| left.0.name.cmp(&right.0.name));
        let items: Vec<_> = tensors
            .iter()
            .map(|tensor| (self.bytes_at(HostTensorRef::new(tensor)), tensor.0.sha256))
            .collect();
        match first_hash_mismatch(&items, max_workers, plan_host_hash_batches) {
            Some(index) => Err(HostTensorError::Package(PackageError::HashMismatch(
                tensors[index].0.name.clone(),
            ))),
            None => Ok(()),
        }
    }

    pub fn get(&self, name: &str) -> Option<(&HostTensorDescriptor, &[u8])> {
        let tensor = self.tensors.get(name)?;
        Some((&tensor.0, self.bytes_at(HostTensorRef::new(tensor))))
    }

    pub fn tensor_ref(&self, name: &str) -> Option<HostTensorRef> {
        self.tensors.get(name).map(HostTensorRef::new)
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
                    is_device_only_file: self.mappings[index].is_none(),
                })
                .collect();
            (descriptor, ranges)
        })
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
    fn open_checks_expected_digests_against_the_file() {
        let dir = std::env::temp_dir().join(format!("sm80-host-verify-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes: Vec<_> = (0..=255).cycle().take(4096).collect();
        let descriptors = [
            descriptor("a", "tensor.bin", 3, &bytes[3..259]),
            descriptor("z", "tensor.bin", 1024, &bytes[1024..]),
        ];
        let path = dir.join("tensor.bin");
        std::fs::write(&path, &bytes).unwrap();
        let open =
            |ranges: &[HostTensorDescriptor]| HostTensors::open_with_device(ranges, &[], &dir);
        let tensors = open(&descriptors).unwrap();
        assert_eq!(tensors.get("a").unwrap().1, &bytes[3..259]);
        assert_eq!(tensors.get("z").unwrap().1, &bytes[1024..]);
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
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn deferred_ple_verification_uses_disk_digests() {
        let dir = std::env::temp_dir().join(format!("sm80-host-deferred-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = vec![0x39; 256];
        let name = "layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let host = descriptor(name, "data.bin", 0, &bytes);
        for corrupt in [false, true] {
            let mut disk = bytes.clone();
            disk[7] ^= u8::from(corrupt);
            std::fs::write(dir.join(&host.file), &disk).unwrap();
            let (_, deferred) = HostTensors::open_with_device_deferred_ple(
                std::slice::from_ref(&host),
                &[],
                &dir,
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
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
