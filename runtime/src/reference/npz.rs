use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl NpyArray {
    pub fn f32(&self) -> Result<&[f32], NpzError> {
        match &self.data {
            NpyData::F32(values) => Ok(values),
            _ => Err(NpzError("expected a float32 array".to_owned())),
        }
    }

    pub fn i32(&self) -> Result<&[i32], NpzError> {
        match &self.data {
            NpyData::I32(values) => Ok(values),
            _ => Err(NpzError("expected an int32 array".to_owned())),
        }
    }

    pub fn i64(&self) -> Result<&[i64], NpzError> {
        match &self.data {
            NpyData::I64(values) => Ok(values),
            _ => Err(NpzError("expected an int64 array".to_owned())),
        }
    }
}

#[derive(Debug)]
pub struct NpzError(pub String);

impl fmt::Display for NpzError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for NpzError {}

pub struct Npz {
    arrays: HashMap<String, NpyArray>,
}

impl Npz {
    pub fn read(path: impl AsRef<Path>) -> Result<Self, NpzError> {
        let bytes = fs::read(path).map_err(|error| NpzError(error.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NpzError> {
        let mut arrays = HashMap::new();
        let mut offset = 0_usize;
        while offset + 4 <= bytes.len() {
            if matches!(read_u32(bytes, offset)?, 0x0605_4b50 | 0x0201_4b50) {
                break;
            }
            if read_u32(bytes, offset)? != 0x0403_4b50 {
                return Err(NpzError(format!("invalid ZIP local header at {offset}")));
            }
            let flags = read_u16(bytes, offset + 6)?;
            let method = read_u16(bytes, offset + 8)?;
            let expected_crc = read_u32(bytes, offset + 14)?;
            let compressed_field = read_u32(bytes, offset + 18)?;
            let uncompressed_field = read_u32(bytes, offset + 22)?;
            let name_length = usize::from(read_u16(bytes, offset + 26)?);
            let extra_length = usize::from(read_u16(bytes, offset + 28)?);
            if flags & 0x0009 != 0 {
                return Err(NpzError(
                    "encrypted or descriptor-based ZIP entries are unsupported".to_owned(),
                ));
            }
            let name_start = offset
                .checked_add(30)
                .ok_or_else(|| NpzError("ZIP entry overflow".to_owned()))?;
            let extra_start = name_start
                .checked_add(name_length)
                .ok_or_else(|| NpzError("ZIP entry overflow".to_owned()))?;
            let extra_end = extra_start
                .checked_add(extra_length)
                .ok_or_else(|| NpzError("ZIP entry overflow".to_owned()))?;
            let extra = bytes
                .get(extra_start..extra_end)
                .ok_or_else(|| NpzError("truncated ZIP extra field".to_owned()))?;
            let mut compressed_size = u64::from(compressed_field);
            let mut uncompressed_size = u64::from(uncompressed_field);
            let mut extra_offset = 0_usize;
            while extra_offset + 4 <= extra.len() {
                let kind = read_u16(extra, extra_offset)?;
                let length = usize::from(read_u16(extra, extra_offset + 2)?);
                let rec_start = extra_offset
                    .checked_add(4)
                    .ok_or_else(|| NpzError("ZIP extra overflow".to_owned()))?;
                let rec_end = rec_start
                    .checked_add(length)
                    .ok_or_else(|| NpzError("ZIP extra overflow".to_owned()))?;
                let data = extra
                    .get(rec_start..rec_end)
                    .ok_or_else(|| NpzError("truncated ZIP extra record".to_owned()))?;
                if kind == 0x0001 {
                    let mut position = 0_usize;
                    if uncompressed_field == u32::MAX {
                        let slice = data.get(position..position + 8).ok_or_else(|| {
                            NpzError("truncated ZIP64 uncompressed size".to_owned())
                        })?;
                        uncompressed_size = u64::from_le_bytes(slice.try_into().unwrap());
                        position += 8;
                    }
                    if compressed_field == u32::MAX {
                        let slice = data.get(position..position + 8).ok_or_else(|| {
                            NpzError("truncated ZIP64 compressed size".to_owned())
                        })?;
                        compressed_size = u64::from_le_bytes(slice.try_into().unwrap());
                    }
                }
                extra_offset = rec_end;
            }
            let compressed_size = usize::try_from(compressed_size)
                .map_err(|_| NpzError("ZIP entry is too large".to_owned()))?;
            let uncompressed_size = usize::try_from(uncompressed_size)
                .map_err(|_| NpzError("ZIP entry is too large".to_owned()))?;
            let data_start = extra_end;
            let data_end = data_start
                .checked_add(compressed_size)
                .ok_or_else(|| NpzError("ZIP entry overflow".to_owned()))?;
            if data_end > bytes.len() {
                return Err(NpzError("truncated ZIP entry".to_owned()));
            }
            let name = std::str::from_utf8(
                bytes
                    .get(name_start..extra_start)
                    .ok_or_else(|| NpzError("truncated ZIP entry name".to_owned()))?,
            )
            .map_err(|_| NpzError("non-UTF-8 ZIP entry name".to_owned()))?;
            let compressed = &bytes[data_start..data_end];
            let decoded = match method {
                0 => compressed.to_vec(),
                8 => inflate(compressed, uncompressed_size)?,
                _ => {
                    return Err(NpzError(format!(
                        "unsupported ZIP compression method {method}"
                    )));
                }
            };
            if decoded.len() != uncompressed_size {
                return Err(NpzError(format!("size mismatch for ZIP entry {name}")));
            }
            if expected_crc != 0 && crc32_ieee(&decoded) != expected_crc {
                return Err(NpzError(format!("CRC-32 mismatch for ZIP entry {name}")));
            }
            let key = name.strip_suffix(".npy").unwrap_or(name).to_owned();
            if arrays.insert(key.clone(), parse_npy(&decoded)?).is_some() {
                return Err(NpzError(format!("duplicate NPZ array {key}")));
            }
            offset = data_end;
        }
        if arrays.is_empty() {
            return Err(NpzError("NPZ contains no arrays".to_owned()));
        }
        Ok(Self { arrays })
    }

    pub fn get(&self, name: &str) -> Result<&NpyArray, NpzError> {
        self.arrays
            .get(name)
            .ok_or_else(|| NpzError(format!("missing NPZ array {name}")))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray, NpzError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(NpzError("invalid NPY header".to_owned()));
    }
    let major = bytes[6];
    let (header_length, header_start): (usize, usize) = match major {
        1 => (usize::from(read_u16(bytes, 8)?), 10),
        2 | 3 => (
            usize::try_from(read_u32(bytes, 8)?)
                .map_err(|_| NpzError("NPY header is too large".to_owned()))?,
            12,
        ),
        _ => return Err(NpzError(format!("unsupported NPY version {major}"))),
    };
    let data_start = header_start
        .checked_add(header_length)
        .ok_or_else(|| NpzError("NPY header length overflow".to_owned()))?;
    let header = std::str::from_utf8(
        bytes
            .get(header_start..data_start)
            .ok_or_else(|| NpzError("truncated NPY header".to_owned()))?,
    )
    .map_err(|_| NpzError("non-UTF-8 NPY header".to_owned()))?;
    let descriptor = field(header, "descr")?;
    let descriptor = descriptor
        .split('\'')
        .nth(1)
        .ok_or_else(|| NpzError("invalid NPY descriptor".to_owned()))?;
    let fortran = field(header, "fortran_order")?;
    if !fortran.contains("False") {
        return Err(NpzError(
            "Fortran-order NPY arrays are unsupported".to_owned(),
        ));
    }
    let shape_text = field(header, "shape")?;
    let tuple = shape_text
        .split_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(shape, _)| shape)
        .ok_or_else(|| NpzError("invalid NPY shape".to_owned()))?;
    let shape: Result<Vec<_>, _> = tuple
        .split(',')
        .filter_map(|part| {
            let part = part.trim();
            if part.is_empty() {
                None
            } else {
                Some(part.parse::<usize>())
            }
        })
        .collect();
    let shape = shape.map_err(|_| NpzError("invalid NPY dimension".to_owned()))?;
    let elements = shape
        .iter()
        .try_fold(1_usize, |product, &dimension| {
            product.checked_mul(dimension)
        })
        .ok_or_else(|| NpzError("NPY shape overflows".to_owned()))?;
    let payload = bytes
        .get(data_start..)
        .ok_or_else(|| NpzError("truncated NPY payload".to_owned()))?;
    let data = match descriptor {
        "<f4" | "=f4" => NpyData::F32(parse_numbers(payload, elements, 4, |chunk| {
            f32::from_le_bytes(chunk.try_into().unwrap())
        })?),
        "<i4" | "=i4" => NpyData::I32(parse_numbers(payload, elements, 4, |chunk| {
            i32::from_le_bytes(chunk.try_into().unwrap())
        })?),
        "<i8" | "=i8" => NpyData::I64(parse_numbers(payload, elements, 8, |chunk| {
            i64::from_le_bytes(chunk.try_into().unwrap())
        })?),
        _ => return Err(NpzError(format!("unsupported NPY dtype {descriptor}"))),
    };
    Ok(NpyArray { shape, data })
}

fn field<'a>(header: &'a str, name: &str) -> Result<&'a str, NpzError> {
    let needle = format!("'{name}'");
    let start = header
        .find(&needle)
        .ok_or_else(|| NpzError(format!("NPY header lacks {name}")))?;
    Ok(&header[start + needle.len()..])
}

fn parse_numbers<T>(
    bytes: &[u8],
    elements: usize,
    width: usize,
    mut decode: impl FnMut(&[u8]) -> T,
) -> Result<Vec<T>, NpzError> {
    let expected = elements
        .checked_mul(width)
        .ok_or_else(|| NpzError("NPY payload overflows".to_owned()))?;
    if bytes.len() != expected {
        return Err(NpzError(format!(
            "NPY payload has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    Ok(bytes.chunks_exact(width).map(&mut decode).collect())
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320_u32
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn inflate(bytes: &[u8], expected_size: usize) -> Result<Vec<u8>, NpzError> {
    let mut reader = BitReader::new(bytes);
    let mut output = Vec::with_capacity(expected_size.min(64 * 1024 * 1024));
    loop {
        let final_block = reader.read_bits(1)? != 0;
        match reader.read_bits(2)? {
            0 => {
                reader.align_byte();
                let length = reader.read_aligned_u16()?;
                let complement = reader.read_aligned_u16()?;
                if length != !complement {
                    return Err(NpzError("invalid stored DEFLATE block length".to_owned()));
                }
                if output
                    .len()
                    .checked_add(usize::from(length))
                    .is_none_or(|n| n > expected_size)
                {
                    return Err(NpzError(
                        "DEFLATE output exceeds its declared size".to_owned(),
                    ));
                }
                for _ in 0..length {
                    output.push(reader.read_aligned_byte()?);
                }
            }
            1 => {
                let mut literal_lengths = vec![0_u8; 288];
                literal_lengths[..144].fill(8);
                literal_lengths[144..256].fill(9);
                literal_lengths[256..280].fill(7);
                literal_lengths[280..].fill(8);
                let literals = Huffman::new(&literal_lengths)?;
                let distances = Huffman::new(&[5_u8; 32])?;
                inflate_compressed(
                    &mut reader,
                    &literals,
                    &distances,
                    &mut output,
                    expected_size,
                )?;
            }
            2 => {
                let (literals, distances) = dynamic_trees(&mut reader)?;
                inflate_compressed(
                    &mut reader,
                    &literals,
                    &distances,
                    &mut output,
                    expected_size,
                )?;
            }
            _ => return Err(NpzError("reserved DEFLATE block type".to_owned())),
        }
        if output.len() > expected_size {
            return Err(NpzError(
                "DEFLATE output exceeds its declared size".to_owned(),
            ));
        }
        if final_block {
            break;
        }
    }
    Ok(output)
}

fn dynamic_trees(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), NpzError> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let literal_count = usize::try_from(reader.read_bits(5)?).unwrap() + 257;
    let distance_count = usize::try_from(reader.read_bits(5)?).unwrap() + 1;
    let code_count = usize::try_from(reader.read_bits(4)?).unwrap() + 4;
    let mut code_lengths = [0_u8; 19];
    for &index in &ORDER[..code_count] {
        code_lengths[index] = u8::try_from(reader.read_bits(3)?).unwrap();
    }
    let code_tree = Huffman::new(&code_lengths)?;
    let mut lengths = Vec::with_capacity(literal_count + distance_count);
    while lengths.len() < literal_count + distance_count {
        match code_tree.decode(reader)? {
            value @ 0..=15 => lengths.push(value as u8),
            16 => {
                let previous = *lengths
                    .last()
                    .ok_or_else(|| NpzError("invalid DEFLATE code-length repeat".to_owned()))?;
                let count = usize::try_from(reader.read_bits(2)?).unwrap() + 3;
                lengths.extend(std::iter::repeat_n(previous, count));
            }
            17 => {
                let count = usize::try_from(reader.read_bits(3)?).unwrap() + 3;
                lengths.extend(std::iter::repeat_n(0, count));
            }
            18 => {
                let count = usize::try_from(reader.read_bits(7)?).unwrap() + 11;
                lengths.extend(std::iter::repeat_n(0, count));
            }
            _ => return Err(NpzError("invalid DEFLATE code-length symbol".to_owned())),
        }
        if lengths.len() > literal_count + distance_count {
            return Err(NpzError("DEFLATE code-length repeat overflows".to_owned()));
        }
    }
    Ok((
        Huffman::new(&lengths[..literal_count])?,
        Huffman::new(&lengths[literal_count..])?,
    ))
}

fn inflate_compressed(
    reader: &mut BitReader<'_>,
    literals: &Huffman,
    distances: &Huffman,
    output: &mut Vec<u8>,
    expected_size: usize,
) -> Result<(), NpzError> {
    const LENGTH_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LENGTH_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DISTANCE_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DISTANCE_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    loop {
        let symbol = literals.decode(reader)?;
        match symbol {
            0..=255 => {
                if output.len() >= expected_size {
                    return Err(NpzError(
                        "DEFLATE output exceeds its declared size".to_owned(),
                    ));
                }
                output.push(symbol as u8);
            }
            256 => return Ok(()),
            257..=285 => {
                let index = symbol - 257;
                let length = LENGTH_BASE[index]
                    + usize::try_from(reader.read_bits(LENGTH_EXTRA[index])?).unwrap();
                let distance_symbol = distances.decode(reader)?;
                if distance_symbol >= 30 {
                    return Err(NpzError("invalid DEFLATE distance symbol".to_owned()));
                }
                let distance = DISTANCE_BASE[distance_symbol]
                    + usize::try_from(reader.read_bits(DISTANCE_EXTRA[distance_symbol])?).unwrap();
                if distance == 0 || distance > output.len() {
                    return Err(NpzError(
                        "DEFLATE back-reference is out of bounds".to_owned(),
                    ));
                }
                if output
                    .len()
                    .checked_add(length)
                    .is_none_or(|n| n > expected_size)
                {
                    return Err(NpzError(
                        "DEFLATE output exceeds its declared size".to_owned(),
                    ));
                }
                for _ in 0..length {
                    let byte = output[output.len() - distance];
                    output.push(byte);
                }
            }
            _ => return Err(NpzError("invalid DEFLATE literal/length symbol".to_owned())),
        }
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    position: usize,
    buffer: u64,
    available: u32,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            position: 0,
            buffer: 0,
            available: 0,
        }
    }

    fn read_bits(&mut self, count: u32) -> Result<u32, NpzError> {
        while self.available < count {
            let byte = *self
                .bytes
                .get(self.position)
                .ok_or_else(|| NpzError("truncated DEFLATE bitstream".to_owned()))?;
            self.position += 1;
            self.buffer |= u64::from(byte) << self.available;
            self.available += 8;
        }
        let mask = if count == 0 { 0 } else { (1_u64 << count) - 1 };
        let value = (self.buffer & mask) as u32;
        self.buffer >>= count;
        self.available -= count;
        Ok(value)
    }

    fn align_byte(&mut self) {
        let discarded = self.available % 8;
        self.buffer >>= discarded;
        self.available -= discarded;
    }

    fn read_aligned_byte(&mut self) -> Result<u8, NpzError> {
        if self.available > 0 {
            Ok(self.read_bits(8)? as u8)
        } else {
            let byte = *self
                .bytes
                .get(self.position)
                .ok_or_else(|| NpzError("truncated stored DEFLATE block".to_owned()))?;
            self.position += 1;
            Ok(byte)
        }
    }

    fn read_aligned_u16(&mut self) -> Result<u16, NpzError> {
        let low = self.read_aligned_byte()?;
        let high = self.read_aligned_byte()?;
        Ok(u16::from_le_bytes([low, high]))
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, NpzError> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            if length > 15 {
                return Err(NpzError("invalid DEFLATE Huffman code length".to_owned()));
            }
            counts[usize::from(length)] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0_u16; 16];
        for length in 1..15 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0_u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                symbols[usize::from(offsets[usize::from(length)])] = symbol as u16;
                offsets[usize::from(length)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<usize, NpzError> {
        let mut code = 0_u32;
        let mut first = 0_u32;
        let mut index = 0_u32;
        for length in 1..=15 {
            code |= reader.read_bits(1)?;
            let count = u32::from(self.counts[length]);
            if code >= first && code - first < count {
                return self
                    .symbols
                    .get((index + code - first) as usize)
                    .copied()
                    .map(usize::from)
                    .ok_or_else(|| NpzError("invalid DEFLATE Huffman symbol".to_owned()));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(NpzError("invalid DEFLATE Huffman code".to_owned()))
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, NpzError> {
    let data = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| NpzError("truncated integer".to_owned()))?;
    Ok(u16::from_le_bytes(data.try_into().unwrap()))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, NpzError> {
    let data = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| NpzError("truncated integer".to_owned()))?;
    Ok(u32::from_le_bytes(data.try_into().unwrap()))
}
