//! Checkpoint-backed package tensors, hash-checked before use. PLE and embeddings use read-only
//! mappings; unchanged device weights use checked `pread` from the same validated files instead
//! of being duplicated in the package or accessed through truncation-unsafe device-range mappings.

use std::collections::HashMap;
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::execution_package::{
    DeviceTensorDescriptor, HostTensorDescriptor, PackageError, sha256,
};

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
}

#[derive(Clone, Copy, Debug)]
pub struct HostTensorRef {
    mapping: usize,
    start: usize,
    end: usize,
}

pub struct HostTensors {
    mappings: Vec<Mapping>,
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
        for mapping in &mappings {
            mapping.advise(MADV_SEQUENTIAL);
        }
        let mut work = Vec::new();
        for (descriptor, index) in tensors.values() {
            let start = descriptor.offset as usize;
            let end = start + descriptor.byte_length as usize;
            work.push((
                descriptor.name.as_str(),
                &mappings[*index].bytes()[start..end],
                &descriptor.sha256,
            ));
        }
        // Schedule largest host tensors first (LPT) so a large table such as
        // embed_tokens starts immediately instead of creating a straggler tail.
        work.sort_by(|left, right| {
            right
                .1
                .len()
                .cmp(&left.1.len())
                .then_with(|| left.0.cmp(right.0))
        });
        let next = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(work.len().max(1));
        let mismatch = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let next = &next;
                    let work = &work;
                    scope.spawn(move || {
                        let mut earliest: Option<&str> = None;
                        while let Some((name, bytes, expected)) =
                            work.get(next.fetch_add(1, Ordering::Relaxed))
                        {
                            if earliest.is_some_and(|prev| *name >= prev) {
                                continue;
                            }
                            if sha256(bytes) != **expected {
                                earliest = Some(*name);
                            }
                        }
                        earliest.map(str::to_owned)
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().expect("hash worker panicked"))
                .min()
        });
        if let Some(name) = mismatch {
            return Err(HostTensorError::Package(PackageError::HashMismatch(name)));
        }
        // After the sequential hash pass, files holding host tensors (the
        // PLE shards, the embedding shard) are read by scattered row
        // lookups: MADV_RANDOM stops readahead from amplifying each row
        // fault into a large speculative read that also evicts other
        // rows. Device-range files are read with `pread`, not through
        // these mappings, so their advice only matters during the hash.
        let host_files: std::collections::HashSet<usize> =
            tensors.values().map(|(_, index)| *index).collect();
        for (index, mapping) in mappings.iter().enumerate() {
            mapping.advise(
                if host_files.contains(&index) || device_descriptors.is_empty() {
                    MADV_RANDOM
                } else {
                    MADV_SEQUENTIAL
                },
            );
        }
        Ok(Self {
            mappings,
            files: sources,
            paths,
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
                })
                .collect();
            (descriptor, ranges)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::{DType, Layout, Sha256};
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
}
