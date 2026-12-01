use super::*;

struct OrderedRange<'a> {
    tensor: usize,
    ordinal: usize,
    dst: usize,
    len: usize,
    file: Option<(DeviceRangeSource<'a>, Sha256)>,
}

fn ordered_ranges<'a>(
    group: impl IntoIterator<Item = (DeviceTensorDescriptor, Vec<DeviceRangeSource<'a>>)>,
) -> (Vec<DeviceTensorDescriptor>, Vec<OrderedRange<'a>>) {
    let mut descriptors = Vec::new();
    let mut physical = Vec::new();
    let mut tails = Vec::new();
    for (tensor, (descriptor, sources)) in group.into_iter().enumerate() {
        let mut dst = 0;
        for (ordinal, (source, range)) in sources.into_iter().zip(&descriptor.ranges).enumerate() {
            let len = source.byte_length;
            physical.push(OrderedRange {
                tensor,
                ordinal,
                dst,
                len,
                file: Some((source, range.sha256)),
            });
            dst += len;
        }
        if descriptor.zero_tail_bytes > 0 {
            tails.push(OrderedRange {
                tensor,
                ordinal: descriptor.ranges.len(),
                dst,
                len: descriptor.zero_tail_bytes as usize,
                file: None,
            });
        }
        descriptors.push(descriptor);
    }
    physical.sort_by_key(|range| {
        let source = &range.file.as_ref().expect("physical range").0;
        (source.shard_file_index, source.offset)
    });
    physical.extend(tails);
    (descriptors, physical)
}

impl<'ctx> DeviceGroupUploader<'ctx> {
    pub(super) fn enqueue_ordered_ranges(
        &mut self,
        ctx: &'ctx Context,
        stream: &Stream<'ctx>,
        group: Vec<(DeviceTensorDescriptor, Vec<DeviceRangeSource<'_>>)>,
        tensors: &mut HashMap<String, TensorBuffer<'ctx>>,
    ) -> Result<(Duration, Duration, Duration), ExecutorError> {
        let start = Instant::now();
        let (descriptors, ranges) = ordered_ranges(group);
        let mut staged = start.elapsed();
        let mut hashed = Duration::ZERO;
        let mut uploaded = Duration::ZERO;
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(self.max_workers.unwrap_or(usize::MAX))
            .min(ranges.len())
            .max(1);
        let pool = PleGatherPool::with_threads(workers);
        let mut first_error = None;
        let mut left = &ranges[..];
        while !left.is_empty() {
            let mut bytes = 0;
            let count = left
                .iter()
                .take_while(|range| {
                    bytes += range.len;
                    bytes <= self.staging_bytes
                })
                .count();
            if count == 0 {
                return Err(ExecutorError::InvalidPackage(
                    "ordered range exceeds its pinned staging buffer".to_owned(),
                ));
            }
            let (batch, remaining) = left.split_at(count);
            left = remaining;

            let slot = self.slot_index;
            if let Some(previous) = self.slot_events[slot].take() {
                let start = Instant::now();
                previous.synchronize()?;
                uploaded += start.elapsed();
            }
            let staging = &mut self.staging_buffers[slot];
            let (read_time, hash_time) = fill_verified_ranges(
                staging.as_mut_bytes()?,
                batch,
                &descriptors,
                &pool,
                workers,
                &mut first_error,
            );
            staged += read_time;
            hashed += hash_time;
            // Preserve manifest-order errors even when an earlier physical group fails.
            if first_error.is_some() {
                continue;
            }

            let start = Instant::now();
            let mut src = 0;
            let mut next = 0;
            while next < batch.len() {
                let range = &batch[next];
                let descriptor = &descriptors[range.tensor];
                let mut len = range.len;
                next += 1;
                while let Some(following) = batch.get(next) {
                    if following.tensor != range.tensor || following.dst != range.dst + len {
                        break;
                    }
                    len += following.len;
                    next += 1;
                }
                let target = match tensors.entry(descriptor.name.clone()) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(allocate_ordered_tensor(ctx, descriptor)?)
                    }
                };
                copy_ordered_range(stream, staging, src, target, range.dst, len)?;
                src += len;
            }
            self.slot_events[slot] = Some(stream.record_event()?);
            self.slot_index = (slot + 1) % self.staging_buffers.len();
            uploaded += start.elapsed();
        }
        if let Some((_, _, error)) = first_error {
            return Err(error);
        }
        Ok((staged, hashed, uploaded))
    }
}

type RangeError = (usize, usize, ExecutorError);

fn record_range_error(
    first: &mut Option<RangeError>,
    range: &OrderedRange<'_>,
    error: ExecutorError,
) {
    let index = (range.tensor, range.ordinal);
    if first
        .as_ref()
        .is_none_or(|(tensor, ordinal, _)| index < (*tensor, *ordinal))
    {
        *first = Some((index.0, index.1, error));
    }
}

fn fill_verified_ranges(
    mut staging: &mut [u8],
    ranges: &[OrderedRange<'_>],
    descriptors: &[DeviceTensorDescriptor],
    pool: &PleGatherPool,
    workers: usize,
    first_error: &mut Option<RangeError>,
) -> (Duration, Duration) {
    let start = Instant::now();
    let mut loaded = Vec::with_capacity(ranges.len());
    // Submit preads in physical order. Persistent workers hash the disjoint
    // pinned spans, and the previous group's H2D can run during both phases.
    for range in ranges {
        let (dst, remaining) = staging.split_at_mut(range.len);
        staging = remaining;
        if let Some((source, digest)) = &range.file {
            match source.file.read_exact_at(dst, source.offset) {
                Ok(()) => loaded.push((range, &*dst, digest)),
                Err(error) => record_range_error(
                    first_error,
                    range,
                    ExecutorError::Io {
                        path: source.path.to_owned(),
                        source: error,
                    },
                ),
            }
        } else {
            dst.fill(0);
        }
    }
    let read = start.elapsed();

    let start = Instant::now();
    // Preserve AVX2 equal-length batches without reordering disk reads.
    loaded.sort_unstable_by_key(|(_, bytes, _)| Reverse(bytes.len()));
    let mut batches = Vec::new();
    let mut start_at = 0;
    while let Some((_, first, _)) = loaded.get(start_at) {
        let len = loaded[start_at..]
            .iter()
            .take(8)
            .take_while(|(_, bytes, _)| bytes.len() == first.len())
            .count();
        batches.push(&loaded[start_at..start_at + len]);
        start_at += len;
    }
    let queue = AtomicUsize::new(0);
    let error = Mutex::new(first_error.take());
    pool.run_parallel(workers.min(batches.len()), |_, _| {
        while let Some(batch) = batches.get(queue.fetch_add(1, Ordering::Relaxed)) {
            let mut slices = [&[][..]; 8];
            for (slot, (_, bytes, _)) in slices.iter_mut().zip(*batch) {
                *slot = bytes;
            }
            for ((range, _, expected), actual) in
                batch.iter().zip(sha256_equal_batch(&slices[..batch.len()]))
            {
                if &actual != *expected {
                    record_range_error(
                        &mut error.lock().unwrap(),
                        range,
                        PackageError::HashMismatch(descriptors[range.tensor].name.clone()).into(),
                    );
                } else if let Some((source, _)) = &range.file {
                    drop_device_range_page_cache(source);
                }
            }
        }
    });
    *first_error = error.into_inner().unwrap();
    (read, start.elapsed())
}

fn allocate_ordered_tensor<'ctx>(
    ctx: &'ctx Context,
    descriptor: &DeviceTensorDescriptor,
) -> Result<TensorBuffer<'ctx>, ExecutorError> {
    let bytes = descriptor.zero_tail_bytes
        + descriptor
            .ranges
            .iter()
            .map(|range| range.byte_length)
            .sum::<u64>();
    let elements = bytes as usize / descriptor.dtype.byte_width() as usize;
    Ok(match descriptor.dtype {
        DType::U8 | DType::Fp8E4m3 => TensorBuffer::U8(ctx.allocate(elements)?),
        DType::I8 => TensorBuffer::I8(ctx.allocate(elements)?),
        DType::I32 => TensorBuffer::I32(ctx.allocate(elements)?),
        DType::I64 => TensorBuffer::I64(ctx.allocate(elements)?),
        DType::Bf16 | DType::F16 => TensorBuffer::Bf16(ctx.allocate(elements)?),
        DType::F32 => TensorBuffer::F32(ctx.allocate(elements)?),
    })
}

fn copy_ordered_range<'ctx>(
    stream: &Stream<'ctx>,
    staging: &PinnedBuffer<'ctx, u8>,
    src: usize,
    tensor: &TensorBuffer<'ctx>,
    dst: usize,
    len: usize,
) -> Result<(), ExecutorError> {
    macro_rules! copy {
        ($buf:expr) => {
            stream.copy_from_host_byte_subrange_async(staging, src, $buf, dst, len)?
        };
    }
    match tensor {
        TensorBuffer::U8(buf) => copy!(buf),
        TensorBuffer::I8(buf) => copy!(buf),
        TensorBuffer::I32(buf) => copy!(buf),
        TensorBuffer::I64(buf) => copy!(buf),
        TensorBuffer::Bf16(buf) => copy!(buf),
        TensorBuffer::F32(buf) => copy!(buf),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;
    use crate::execution_package::{DeviceRangeDescriptor, sha256};
    use std::{fs::File, num::NonZeroU64};

    #[test]
    fn w2_ordered_startup_scatter_matches_legacy_and_rejects_all_corruption() {
        use crate::executor::tests::Directory;
        mock::reset();
        let dir = Directory::new();
        let payloads = [
            [11, 12, 13, 14, 15, 16, 17, 18],
            [21, 22, 23, 24, 25, 26, 27, 28],
        ];
        let paths = [dir.0.join("shard-0"), dir.0.join("shard-1")];
        for (path, payload) in paths.iter().zip(payloads) {
            std::fs::write(path, payload).unwrap();
        }
        let files = paths.each_ref().map(|path| File::open(path).unwrap());
        let make_group = |bad_digest| {
            [("first", [(1, 4), (0, 0)]), ("second", [(0, 4), (1, 0)])]
                .into_iter()
                .map(|(name, pieces)| {
                    let sources = pieces
                        .into_iter()
                        .map(|(file, offset)| DeviceRangeSource {
                            shard_file_index: file,
                            file: &files[file],
                            path: &paths[file],
                            offset: offset as u64,
                            byte_length: 4,
                            is_device_only_file: true,
                        })
                        .collect();
                    let ranges = pieces
                        .into_iter()
                        .map(|(file, offset)| {
                            let expected = if bad_digest && name == "first" && file == 1 {
                                Sha256::from_bytes([0; 32])
                            } else {
                                sha256(&payloads[file][offset..offset + 4])
                            };
                            DeviceRangeDescriptor {
                                file: paths[file].to_string_lossy().into_owned(),
                                offset: offset as u64,
                                byte_length: 4,
                                sha256: expected,
                            }
                        })
                        .collect();
                    (
                        DeviceTensorDescriptor {
                            name: name.to_owned(),
                            dtype: DType::I32,
                            shape: vec![NonZeroU64::new(3).unwrap()],
                            layout: Layout::RowMajor,
                            range_count: 2,
                            zero_tail_bytes: 4,
                            ranges,
                        },
                        sources,
                    )
                })
                .collect::<Vec<_>>()
        };

        let ctx = Context::with_driver(mock::driver(), 0).unwrap();
        let stream = ctx.stream().unwrap();
        let load = |ordered, bad_digest| {
            let mut tensors = HashMap::new();
            let mut uploader = DeviceGroupUploader::new(&ctx, 24, 12, 12).unwrap();
            assert_eq!(uploader.slot_count(), 2);
            mock::clear_uploads();
            mock::enable_upload_contents();
            let group = make_group(bad_digest);
            let result = if ordered {
                uploader.enqueue_ordered_ranges(&ctx, &stream, group, &mut tensors)
            } else {
                group
                    .into_iter()
                    .try_for_each(|item| {
                        uploader
                            .enqueue_group(&ctx, &stream, vec![item], &mut tensors)
                            .map(|_| ())
                    })
                    .map(|()| (Duration::ZERO, Duration::ZERO, Duration::ZERO))
            };
            uploader.finish(&stream).unwrap();
            result?;
            let uploads = mock::uploads();
            let contents = mock::upload_contents();
            if ordered {
                assert_eq!(
                    contents.iter().flatten().copied().collect::<Vec<_>>(),
                    payloads
                        .into_iter()
                        .flatten()
                        .chain([0; 8])
                        .collect::<Vec<_>>(),
                );
            }
            let assembled = ["first", "second"].map(|name| {
                let TensorBuffer::I32(buffer) = &tensors[name] else {
                    panic!("I32 expected")
                };
                let base = buffer.address();
                let mut result = [0xff; 12];
                for (upload, bytes) in uploads.iter().zip(&contents) {
                    if (base..base + 12).contains(&upload.destination) {
                        let offset = (upload.destination - base) as usize;
                        result[offset..offset + bytes.len()].copy_from_slice(bytes);
                    }
                }
                result
            });
            Ok::<_, ExecutorError>(assembled)
        };
        let legacy = load(false, false).unwrap();
        assert_eq!(
            legacy,
            [
                [25, 26, 27, 28, 11, 12, 13, 14, 0, 0, 0, 0],
                [15, 16, 17, 18, 21, 22, 23, 24, 0, 0, 0, 0],
            ]
        );
        assert_eq!(load(true, false).unwrap(), legacy);

        for bad_bytes in [false, true] {
            if bad_bytes {
                // Corrupt both tensors, including the range read first by the ordered path.
                std::fs::write(&paths[0], [111, 12, 13, 14, 115, 16, 17, 18]).unwrap();
            }
            for ordered in [false, true] {
                assert!(matches!(load(ordered, !bad_bytes),
                    Err(ExecutorError::Package(PackageError::HashMismatch(name))) if name == "first"));
            }
        }
    }
}
