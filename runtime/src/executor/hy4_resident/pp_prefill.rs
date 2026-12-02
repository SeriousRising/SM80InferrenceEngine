use super::{HIDDEN, STREAMS, Transfer, coarse, err};
use crate::cuda::{Context, DeviceBuffer, Function, LaunchConfig, PinnedBuffer, Stream};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

const IMAGE_SHA256: &str = "99e9d1440c14f65b9f3b31e46e40ca6702656e72ffa4c8fda907df5f635ec9f3";
const WIDTHS: [usize; 4] = [32, 45, 64, 512];
const UUIDS: [[u8; 16]; 2] = [
    0xa8100439634227fcdd1af8dddf7e07c2u128.to_be_bytes(),
    0xf03b4a7910cd4acf47debe6a4d056cd8u128.to_be_bytes(),
];
const TILE_WORDS: usize = 128;
const PACKED_TILE_BYTES: usize = 200;
const TILES_PER_ROW: usize = HIDDEN * STREAMS / TILE_WORDS;
const PACKED_ROW_WORDS: usize = TILES_PER_ROW * PACKED_TILE_BYTES / 2;
const CONTROL_BYTES: usize = size_of::<u32>();
const _: () = assert!(HIDDEN == 3072 && STREAMS == 4 && PACKED_ROW_WORDS == 9600);

#[derive(Clone, Copy)]
pub(super) struct Allocation {
    words: usize,
}

impl Allocation {
    pub(super) fn for_capacity(rows: usize) -> Option<Self> {
        let capacity = WIDTHS.into_iter().rev().find(|width| *width <= rows)?;
        Some(Self {
            words: capacity * PACKED_ROW_WORDS,
        })
    }

    pub(super) fn device_bytes(self) -> [u64; 2] {
        let payload = (self.words * size_of::<u16>()) as u64;
        [payload + CONTROL_BYTES as u64, payload]
    }

    pub(super) fn host_bytes(self) -> [u64; 2] {
        [CONTROL_BYTES as u64, 0]
    }
}

pub(crate) struct PpPrefillSource {
    image: Vec<u8>,
}

impl PpPrefillSource {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let image =
            std::fs::read(path).map_err(|e| format!("Hy4 PP prefill {}: {e}", path.display()))?;
        let actual: String = Sha256::digest(&image)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if actual != IMAGE_SHA256 {
            return Err(format!(
                "Hy4 PP prefill cubin SHA-256 {actual}, expected {IMAGE_SHA256}"
            ));
        }
        Ok(Self { image })
    }

    pub(crate) fn identity(&self, rows: usize) -> Value {
        let allocation = Allocation::for_capacity(rows);
        json!({
            "abi": "hy4-pp-prefill-lossless/v1",
            "cubin_sha256": IMAGE_SHA256,
            "entries_by_rank": ["hy4_pp_pack", "hy4_pp_unpack"],
            "qualified_widths": WIDTHS,
            "qualified_splits": [21, 22, 23],
            "gpu_uuids_by_rank": [
                "GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2",
                "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8",
            ],
            "device_bytes_by_rank": allocation.map_or([0; 2], Allocation::device_bytes),
            "pinned_bytes_by_rank": allocation.map_or([0; 2], Allocation::host_bytes),
        })
    }

    pub(super) fn eligible(&self, ctx: [&Context; 2]) -> bool {
        ctx.into_iter().zip(UUIDS).all(|(device, uuid)| {
            device.device_uuid().is_ok_and(|actual| actual == uuid)
                && device.multi_processor_count().is_ok_and(|sms| sms == 74)
        })
    }

    pub(super) fn load<'c>(
        &self,
        [left, right]: [&'c Context; 2],
        allocation: Allocation,
    ) -> Result<Codec<'c>, String> {
        let get = |ctx: &'c Context, name, registers| {
            let function = ctx
                .load_module(&self.image)
                .map_err(err)?
                .get_function(name)
                .map_err(err)?;
            let (sm, threads, shared, local, regs) = function.launch_attributes().map_err(err)?;
            if (sm, threads, shared, local, regs) != (80, 128, 0, 0, registers) {
                return Err(format!("Hy4 PP prefill attributes differ for {name}"));
            }
            Ok(function)
        };
        Ok(Codec {
            pack: get(left, "hy4_pp_pack", 26)?,
            unpack: get(right, "hy4_pp_unpack", 22)?,
            send: left.allocate(allocation.words).map_err(err)?,
            receive: right.allocate(allocation.words).map_err(err)?,
            flag: left.allocate(1).map_err(err)?,
            decision: left.allocate_pinned(1).map_err(err)?,
        })
    }
}

#[derive(Default)]
pub(super) enum PrefillCodec<'c> {
    #[default]
    Off,
    Unsupported,
    NoQualifiedWidth,
    Ready(Codec<'c>),
}

pub(super) struct Codec<'c> {
    pack: Function<'c>,
    unpack: Function<'c>,
    send: DeviceBuffer<'c, u16>,
    receive: DeviceBuffer<'c, u16>,
    flag: DeviceBuffer<'c, u32>,
    decision: PinnedBuffer<'c, u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Handoff {
    pub source: &'static str,
    pub raw_bytes: usize,
    pub payload_bytes: usize,
    pub rank0_control_d2h_bytes: usize,
    pub peer_bytes: usize,
    pub rank0_payload_d2h_bytes: usize,
    pub host_memcpy_bytes: usize,
    pub rank1_payload_h2d_bytes: usize,
}

impl Handoff {
    fn new(
        transfer: &Transfer<'_>,
        source: &'static str,
        raw: usize,
        payload: usize,
        control: usize,
    ) -> Self {
        let peer = matches!(transfer, Transfer::Peer);
        let host_bytes = if peer { 0 } else { payload };
        Self {
            source,
            raw_bytes: raw,
            payload_bytes: payload,
            rank0_control_d2h_bytes: control,
            peer_bytes: if peer { payload } else { 0 },
            rank0_payload_d2h_bytes: host_bytes,
            host_memcpy_bytes: host_bytes,
            rank1_payload_h2d_bytes: host_bytes,
        }
    }
}

impl<'c> PrefillCodec<'c> {
    pub(super) fn deliver(
        &self,
        transfer: &mut Transfer<'c>,
        source_ctx: &'c Context,
        source_stream: &Stream<'c>,
        source: &DeviceBuffer<'c, u16>,
        dest_stream: &Stream<'c>,
        dest: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<Handoff, String> {
        let elements = super::handoff_elements(source, dest, rows)?;
        let raw = elements * size_of::<u16>();
        let reason = match self {
            Self::Off => "raw_disabled",
            Self::Unsupported => "raw_unqualified_devices",
            Self::Ready(codec) if WIDTHS.contains(&rows) => {
                return codec.deliver(
                    transfer,
                    source_ctx,
                    source_stream,
                    source,
                    dest_stream,
                    dest,
                    rows,
                    elements,
                );
            }
            Self::NoQualifiedWidth | Self::Ready(_) => "raw_unqualified_width",
        };
        transfer.deliver(source_ctx, source_stream, source, dest_stream, dest, rows)?;
        Ok(Handoff::new(transfer, reason, raw, raw, 0))
    }
}

impl<'c> Codec<'c> {
    fn deliver(
        &self,
        transfer: &mut Transfer<'c>,
        source_ctx: &'c Context,
        source_stream: &Stream<'c>,
        source: &DeviceBuffer<'c, u16>,
        dest_stream: &Stream<'c>,
        dest: &DeviceBuffer<'c, u16>,
        rows: usize,
        elements: usize,
    ) -> Result<Handoff, String> {
        let words = rows * PACKED_ROW_WORDS;
        if words > self.send.len()
            || words > self.receive.len()
            || !source.raw_address().is_multiple_of(8)
            || !dest.raw_address().is_multiple_of(8)
        {
            return Err("invalid Hy4 PP prefill codec scratch extent or alignment".into());
        }
        let tiles = u32::try_from(rows * TILES_PER_ROW).map_err(err)?;
        let launch = LaunchConfig::one_dimensional(tiles.div_ceil(4), 128);
        source_stream.memset_zero(&self.flag).map_err(err)?;
        source_stream
            .launch(
                &self.pack,
                launch,
                &[
                    source.as_arg(),
                    self.send.as_arg(),
                    tiles.into(),
                    self.flag.as_arg(),
                ],
            )
            .map_err(err)?;
        {
            let phase = if matches!(transfer, Transfer::Peer) {
                "handoff_source_fence"
            } else {
                "handoff_pack_decision"
            };
            let _fence = coarse::host(phase);
            source_stream
                .copy_to_host_range(&self.flag, 0, &self.decision)
                .map_err(err)?;
        }
        let packed = match self.decision.as_slice().map_err(err)?[0] {
            0 => true,
            1 => false,
            _ => return Err("invalid Hy4 PP prefill codec decision word".into()),
        };
        let (name, tx, rx, count) = if packed {
            ("packed", &self.send, &self.receive, words)
        } else {
            ("raw_tile_overflow", source, dest, elements)
        };
        // The decision readback fenced the raw rows and the packed frame on rank zero.
        transfer.copy_payload(source_ctx, source_stream, tx, dest_stream, rx, count, true)?;
        if packed {
            dest_stream
                .launch(
                    &self.unpack,
                    launch,
                    &[self.receive.as_arg(), dest.as_arg(), tiles.into()],
                )
                .map_err(err)?;
        }
        {
            let _fence = coarse::host("handoff_destination_fence");
            dest_stream.synchronize().map_err(err)?;
        }
        Ok(Handoff::new(
            transfer,
            name,
            elements * 2,
            count * 2,
            CONTROL_BYTES,
        ))
    }
}

#[cfg(test)]
impl PrefillCodec<'_> {
    pub(super) fn mock_decision(&self, decision: u32) {
        let Self::Ready(codec) = self else {
            panic!("mock decision requires a loaded codec")
        };
        crate::cuda::ffi::mock::queue_download_contents(
            codec.flag.raw_address(),
            decision.to_ne_bytes().to_vec(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ffi::mock;

    #[test]
    fn exact_geometry_and_scratch_bounds() -> Result<(), String> {
        assert!(Allocation::for_capacity(31).is_none());
        for (stage, width) in [
            (32, 32),
            (44, 32),
            (45, 45),
            (63, 45),
            (64, 64),
            (511, 64),
            (512, 512),
            (513, 512),
        ] {
            let allocation = Allocation::for_capacity(stage).unwrap();
            assert_eq!(
                allocation.device_bytes(),
                [width * 19_200 + 4, width * 19_200]
            );
            assert_eq!(allocation.host_bytes(), [4, 0]);
        }
        mock::reset();
        let left = Context::with_driver(mock::driver(), 0).map_err(err)?;
        let right = Context::with_driver(mock::driver(), 1).map_err(err)?;
        let left_stream = left.stream().map_err(err)?;
        let right_stream = right.stream().map_err(err)?;
        let source = left.allocate(513 * HIDDEN * STREAMS).map_err(err)?;
        let dest = right.allocate(513 * HIDDEN * STREAMS).map_err(err)?;
        let mut route = Transfer::Peer;
        let loader = PpPrefillSource { image: vec![0] };
        let codec = PrefillCodec::Ready(
            loader.load([&left, &right], Allocation::for_capacity(512).unwrap())?,
        );
        for rows in [0, 514, usize::MAX] {
            assert!(
                codec
                    .deliver(
                        &mut route,
                        &left,
                        &left_stream,
                        &source,
                        &right_stream,
                        &dest,
                        rows
                    )
                    .is_err()
            );
        }
        for rows in [1, 31, 36, 46, 65, 511, 513] {
            let raw = codec.deliver(
                &mut route,
                &left,
                &left_stream,
                &source,
                &right_stream,
                &dest,
                rows,
            )?;
            assert_eq!(raw.source, "raw_unqualified_width");
            assert_eq!(raw.rank0_control_d2h_bytes, 0);
            assert_eq!(raw.payload_bytes, rows * 24_576);
        }
        assert!(mock::launches().is_empty());
        let packed = codec.deliver(
            &mut route,
            &left,
            &left_stream,
            &source,
            &right_stream,
            &dest,
            512,
        )?;
        assert_eq!(packed.peer_bytes, 9_830_400);
        assert_eq!(
            mock::launches()
                .iter()
                .map(|l| l.grid[0])
                .collect::<Vec<_>>(),
            [12_288; 2]
        );
        let short = PrefillCodec::Ready(
            loader.load([&left, &right], Allocation::for_capacity(32).unwrap())?,
        );
        assert!(
            short
                .deliver(
                    &mut route,
                    &left,
                    &left_stream,
                    &source,
                    &right_stream,
                    &dest,
                    45
                )
                .is_err()
        );
        let shifted = source.view(1, 512 * HIDDEN * STREAMS).map_err(err)?;
        assert!(
            codec
                .deliver(
                    &mut route,
                    &left,
                    &left_stream,
                    &shifted,
                    &right_stream,
                    &dest,
                    32
                )
                .is_err()
        );
        Ok(())
    }
}
