use std::collections::BTreeMap;
use std::path::Path;

use super::ExecutorError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NpyDType {
    F32,
    F64,
    I32,
    I64,
    U16,
    Bool,
}

#[derive(Clone, Debug)]
pub struct NpyArray {
    pub dtype: NpyDType,
    pub shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl NpyArray {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn f32(&self) -> Result<Vec<f32>, ExecutorError> {
        self.values(NpyDType::F32, 4, |bytes| {
            f32::from_bits(u32::from_le_bytes(bytes))
        })
    }

    pub fn f64(&self) -> Result<Vec<f64>, ExecutorError> {
        self.values(NpyDType::F64, 8, |bytes| {
            f64::from_bits(u64::from_le_bytes(bytes))
        })
    }

    pub fn i32(&self) -> Result<Vec<i32>, ExecutorError> {
        self.values(NpyDType::I32, 4, i32::from_le_bytes)
    }

    pub fn i64(&self) -> Result<Vec<i64>, ExecutorError> {
        self.values(NpyDType::I64, 8, i64::from_le_bytes)
    }

    /// int32 or int64 values, widened (vLLM records token ids as int32, NumPy writes int64).
    pub fn integers(&self) -> Result<Vec<i64>, ExecutorError> {
        match self.i64() {
            Ok(values) => Ok(values),
            Err(_) => Ok(self.i32()?.into_iter().map(i64::from).collect()),
        }
    }

    pub fn u16(&self) -> Result<Vec<u16>, ExecutorError> {
        self.values(NpyDType::U16, 2, u16::from_le_bytes)
    }

    pub fn bool(&self) -> Result<Vec<bool>, ExecutorError> {
        self.values(NpyDType::Bool, 1, |bytes: [u8; 1]| bytes[0] != 0)
    }

    fn values<T, const N: usize>(
        &self,
        dtype: NpyDType,
        width: usize,
        convert: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<T>, ExecutorError> {
        if self.dtype != dtype || self.bytes.len() != self.len() * width {
            return Err(ExecutorError::Npz(format!(
                "array dtype/shape does not match {dtype:?}"
            )));
        }
        Ok(self
            .bytes
            .chunks_exact(width)
            .map(|bytes| convert(bytes.try_into().expect("exact chunk")))
            .collect())
    }
}

#[derive(Clone, Debug)]
pub struct NpzFile {
    pub arrays: BTreeMap<String, NpyArray>,
}

impl NpzFile {
    pub fn read(path: impl AsRef<Path>) -> Result<Self, ExecutorError> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| ExecutorError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, ExecutorError> {
        let entries = zip_entries(bytes)?;
        let mut arrays = BTreeMap::new();
        for entry in entries {
            if !entry.name.ends_with(".npy") {
                continue;
            }
            let name = entry.name.trim_end_matches(".npy").to_owned();
            let array = parse_npy(&entry.data)?;
            if arrays.insert(name.clone(), array).is_some() {
                return Err(ExecutorError::Npz(format!("duplicate array {name}")));
            }
        }
        if arrays.is_empty() {
            return Err(ExecutorError::Npz("archive has no NPY arrays".to_owned()));
        }
        Ok(Self { arrays })
    }

    pub fn get(&self, name: &str) -> Result<&NpyArray, ExecutorError> {
        self.arrays
            .get(name)
            .ok_or_else(|| ExecutorError::Npz(format!("missing array {name}")))
    }
}

struct ZipEntry {
    name: String,
    data: Vec<u8>,
}

fn zip_entries(bytes: &[u8]) -> Result<Vec<ZipEntry>, ExecutorError> {
    let search_start = bytes.len().saturating_sub(65_557);
    let eocd = (search_start..bytes.len().saturating_sub(21))
        .rev()
        .find(|offset| bytes.get(*offset..*offset + 4) == Some(b"PK\x05\x06"))
        .ok_or_else(|| ExecutorError::Npz("ZIP end record not found".to_owned()))?;
    let count32 = le_u16(bytes, eocd + 10)?;
    let central32 = le_u32(bytes, eocd + 16)?;
    let (count, mut central) = if count32 == u16::MAX || central32 == u32::MAX {
        let locator = eocd
            .checked_sub(20)
            .ok_or_else(|| ExecutorError::Npz("missing ZIP64 locator".to_owned()))?;
        if bytes.get(locator..locator + 4) != Some(b"PK\x06\x07") {
            return Err(ExecutorError::Npz("ZIP64 locator not found".to_owned()));
        }
        let zip64 = usize::try_from(le_u64(bytes, locator + 8)?)
            .map_err(|_| ExecutorError::Npz("ZIP64 offset does not fit in memory".to_owned()))?;
        if bytes.get(zip64..zip64 + 4) != Some(b"PK\x06\x06") {
            return Err(ExecutorError::Npz("ZIP64 end record not found".to_owned()));
        }
        (
            usize::try_from(le_u64(bytes, zip64 + 32)?)
                .map_err(|_| ExecutorError::Npz("ZIP64 entry count is too large".to_owned()))?,
            usize::try_from(le_u64(bytes, zip64 + 48)?).map_err(|_| {
                ExecutorError::Npz("ZIP64 offset does not fit in memory".to_owned())
            })?,
        )
    } else {
        (count32 as usize, central32 as usize)
    };
    let mut entries = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        if bytes.get(central..central + 4) != Some(b"PK\x01\x02") {
            return Err(ExecutorError::Npz("invalid ZIP central entry".to_owned()));
        }
        let flags = le_u16(bytes, central + 8)?;
        let method = le_u16(bytes, central + 10)?;
        let expected_crc = le_u32(bytes, central + 16)?;
        let mut compressed_size = le_u32(bytes, central + 20)? as u64;
        let mut uncompressed_size = le_u32(bytes, central + 24)? as u64;
        let name_len = le_u16(bytes, central + 28)? as usize;
        let extra_len = le_u16(bytes, central + 30)? as usize;
        let comment_len = le_u16(bytes, central + 32)? as usize;
        let mut local = le_u32(bytes, central + 42)? as u64;
        // ZIP64: saturated fields live in the 0x0001 extra field, in this order (APPNOTE 4.5.3).
        // numpy (Python zipfile) writes it for entries past 2 GiB of the archive.
        let name_start = central
            .checked_add(46)
            .ok_or_else(|| ExecutorError::Npz("ZIP central offset overflow".to_owned()))?;
        let mut extra = name_start
            .checked_add(name_len)
            .ok_or_else(|| ExecutorError::Npz("ZIP central offset overflow".to_owned()))?;
        let extra_end = extra
            .checked_add(extra_len)
            .ok_or_else(|| ExecutorError::Npz("ZIP extra offset overflow".to_owned()))?;
        if extra_end > bytes.len() {
            return Err(ExecutorError::Npz("truncated ZIP extra field".to_owned()));
        }
        while extra + 4 <= extra_end {
            let (id, size) = (le_u16(bytes, extra)?, le_u16(bytes, extra + 2)? as usize);
            let rec_start = extra
                .checked_add(4)
                .ok_or_else(|| ExecutorError::Npz("ZIP extra record overflow".to_owned()))?;
            let rec_end = rec_start
                .checked_add(size)
                .ok_or_else(|| ExecutorError::Npz("ZIP extra record overflow".to_owned()))?;
            if rec_end > extra_end {
                return Err(ExecutorError::Npz("truncated ZIP extra record".to_owned()));
            }
            if id == 1 {
                let mut field = rec_start;
                for value in [&mut uncompressed_size, &mut compressed_size, &mut local] {
                    if *value == u64::from(u32::MAX) {
                        if field.checked_add(8).is_none_or(|end| end > rec_end) {
                            return Err(ExecutorError::Npz(
                                "truncated ZIP64 extra field".to_owned(),
                            ));
                        }
                        *value = le_u64(bytes, field)?;
                        field += 8;
                    }
                }
            }
            extra = rec_end;
        }
        let compressed_size = usize::try_from(compressed_size)
            .map_err(|_| ExecutorError::Npz("ZIP compressed size overflows".to_owned()))?;
        let uncompressed_size = usize::try_from(uncompressed_size)
            .map_err(|_| ExecutorError::Npz("ZIP uncompressed size overflows".to_owned()))?;
        let local = usize::try_from(local)
            .map_err(|_| ExecutorError::Npz("ZIP local offset overflows".to_owned()))?;
        let name = bytes
            .get(name_start..name_start + name_len)
            .ok_or_else(|| ExecutorError::Npz("truncated ZIP name".to_owned()))?;
        let name = std::str::from_utf8(name)
            .map_err(|_| ExecutorError::Npz("ZIP name is not UTF-8".to_owned()))?
            .to_owned();
        if flags & 1 != 0 || name.contains(['/', '\\', '\0']) {
            return Err(ExecutorError::Npz("unsupported ZIP entry".to_owned()));
        }
        if bytes.get(local..local + 4) != Some(b"PK\x03\x04") {
            return Err(ExecutorError::Npz("invalid ZIP local entry".to_owned()));
        }
        let local_name = le_u16(bytes, local + 26)? as usize;
        let local_extra = le_u16(bytes, local + 28)? as usize;
        let start = local
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name))
            .and_then(|v| v.checked_add(local_extra))
            .ok_or_else(|| ExecutorError::Npz("ZIP offset overflow".to_owned()))?;
        let payload_end = start
            .checked_add(compressed_size)
            .ok_or_else(|| ExecutorError::Npz("ZIP payload overflow".to_owned()))?;
        let compressed = bytes
            .get(start..payload_end)
            .ok_or_else(|| ExecutorError::Npz("truncated ZIP payload".to_owned()))?;
        let data = match method {
            0 => compressed.to_vec(),
            8 => inflate(compressed, uncompressed_size)?,
            _ => return Err(ExecutorError::Npz("unsupported ZIP compression".to_owned())),
        };
        if data.len() != uncompressed_size {
            return Err(ExecutorError::Npz("ZIP size mismatch".to_owned()));
        }
        if expected_crc != 0 && crc32_ieee(&data) != expected_crc {
            return Err(ExecutorError::Npz(format!(
                "ZIP CRC-32 mismatch for {name}"
            )));
        }
        entries.push(ZipEntry { name, data });
        central = extra_end
            .checked_add(comment_len)
            .ok_or_else(|| ExecutorError::Npz("ZIP central offset overflow".to_owned()))?;
    }
    Ok(entries)
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray, ExecutorError> {
    if bytes.get(..6) != Some(b"\x93NUMPY") {
        return Err(ExecutorError::Npz("invalid NPY magic".to_owned()));
    }
    let (header_len, header_start): (usize, usize) = match bytes.get(6) {
        Some(1) => (le_u16(bytes, 8)? as usize, 10),
        Some(2 | 3) => (le_u32(bytes, 8)? as usize, 12),
        _ => return Err(ExecutorError::Npz("unsupported NPY version".to_owned())),
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| ExecutorError::Npz("NPY header length overflow".to_owned()))?;
    let header = bytes
        .get(header_start..header_end)
        .ok_or_else(|| ExecutorError::Npz("truncated NPY header".to_owned()))?;
    let header = std::str::from_utf8(header)
        .map_err(|_| ExecutorError::Npz("NPY header is not UTF-8".to_owned()))?;
    let descr = header_field(header, "descr")?;
    let dtype = match descr.as_str() {
        "<f4" | "=f4" => NpyDType::F32,
        "<f8" | "=f8" => NpyDType::F64,
        "<i4" | "=i4" => NpyDType::I32,
        "<i8" | "=i8" => NpyDType::I64,
        "<u2" | "=u2" => NpyDType::U16,
        "|b1" => NpyDType::Bool,
        _ => return Err(ExecutorError::Npz(format!("unsupported NPY dtype {descr}"))),
    };
    if header_field(header, "fortran_order")? != "False" {
        return Err(ExecutorError::Npz(
            "Fortran-order NPY is unsupported".to_owned(),
        ));
    }
    let shape_text = header_field(header, "shape")?;
    let shape = shape_text
        .split(',')
        .filter_map(|part| {
            let part = part.trim();
            (!part.is_empty()).then_some(part)
        })
        .map(|part| {
            part.parse::<usize>()
                .map_err(|_| ExecutorError::Npz("invalid NPY shape".to_owned()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Scalars (shape ()) hold one element; Unit R captures record metadata counts that way.
    let width = match dtype {
        NpyDType::F32 | NpyDType::I32 => 4,
        NpyDType::F64 | NpyDType::I64 => 8,
        NpyDType::U16 => 2,
        NpyDType::Bool => 1,
    };
    let elements = shape.iter().try_fold(1_usize, |product, dimension| {
        product.checked_mul(*dimension)
    });
    let byte_len = elements
        .and_then(|elements| elements.checked_mul(width))
        .ok_or_else(|| ExecutorError::Npz("NPY shape overflow".to_owned()))?;
    let data = bytes
        .get(header_start + header_len..header_start + header_len + byte_len)
        .ok_or_else(|| ExecutorError::Npz("truncated NPY payload".to_owned()))?
        .to_vec();
    Ok(NpyArray {
        dtype,
        shape,
        bytes: data,
    })
}

fn header_field(header: &str, key: &str) -> Result<String, ExecutorError> {
    let quoted = format!("'{key}'");
    let start = header
        .find(&quoted)
        .or_else(|| header.find(&format!("\"{key}\"")))
        .ok_or_else(|| ExecutorError::Npz(format!("missing NPY {key}")))?;
    let tail = &header[start + quoted.len()..];
    let colon = tail
        .find(':')
        .ok_or_else(|| ExecutorError::Npz("invalid NPY header".to_owned()))?;
    let value = tail[colon + 1..].trim_start();
    match key {
        "descr" => {
            let quote = value
                .chars()
                .next()
                .filter(|character| *character == '\'' || *character == '"')
                .ok_or_else(|| ExecutorError::Npz("invalid NPY descr".to_owned()))?;
            let end = value[1..]
                .find(quote)
                .ok_or_else(|| ExecutorError::Npz("invalid NPY descr".to_owned()))?;
            Ok(value[1..1 + end].to_owned())
        }
        "fortran_order" => Ok(value
            .split([',', '}'])
            .next()
            .unwrap_or(value)
            .trim()
            .to_owned()),
        "shape" => {
            let open = value
                .find('(')
                .ok_or_else(|| ExecutorError::Npz("invalid NPY shape".to_owned()))?;
            let close = value[open + 1..]
                .find(')')
                .ok_or_else(|| ExecutorError::Npz("invalid NPY shape".to_owned()))?;
            Ok(value[open + 1..open + 1 + close].to_owned())
        }
        _ => Err(ExecutorError::Npz("unknown NPY field".to_owned())),
    }
}

fn le_u16(bytes: &[u8], offset: usize) -> Result<u16, ExecutorError> {
    let bytes = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| ExecutorError::Npz("truncated integer".to_owned()))?;
    Ok(u16::from_le_bytes(bytes.try_into().unwrap()))
}

fn le_u64(bytes: &[u8], offset: usize) -> Result<u64, ExecutorError> {
    let bytes = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| ExecutorError::Npz("truncated integer".to_owned()))?;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}

fn le_u32(bytes: &[u8], offset: usize) -> Result<u32, ExecutorError> {
    let bytes = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| ExecutorError::Npz("truncated integer".to_owned()))?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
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

fn inflate(compressed: &[u8], expected: usize) -> Result<Vec<u8>, ExecutorError> {
    let mut reader = BitReader {
        bytes: compressed,
        position: 0,
    };
    let mut output = Vec::with_capacity(expected.min(64 * 1024 * 1024));
    loop {
        let final_block = reader.bits(1)? != 0;
        match reader.bits(2)? {
            0 => {
                reader.align();
                let len = reader.bits(16)? as usize;
                let complement = reader.bits(16)? as u16;
                if (len as u16) != !complement {
                    return Err(ExecutorError::Npz(
                        "invalid stored deflate block".to_owned(),
                    ));
                }
                if output.len().checked_add(len).is_none_or(|n| n > expected) {
                    return Err(ExecutorError::Npz(
                        "deflate output exceeds declared size".to_owned(),
                    ));
                }
                for _ in 0..len {
                    output.push(reader.bits(8)? as u8);
                }
            }
            1 => {
                let (literal, distance) = fixed_tables()?;
                inflate_huffman(&mut reader, &literal, &distance, &mut output, expected)?;
            }
            2 => {
                let (literal, distance) = dynamic_tables(&mut reader)?;
                inflate_huffman(&mut reader, &literal, &distance, &mut output, expected)?;
            }
            _ => return Err(ExecutorError::Npz("reserved deflate block type".to_owned())),
        }
        if output.len() > expected {
            return Err(ExecutorError::Npz(
                "deflate output exceeds declared size".to_owned(),
            ));
        }
        if final_block {
            break;
        }
    }
    if output.len() != expected {
        return Err(ExecutorError::Npz("short deflate output".to_owned()));
    }
    Ok(output)
}

fn fixed_tables() -> Result<(Huffman, Huffman), ExecutorError> {
    let mut lengths = vec![0; 288];
    lengths[..144].fill(8);
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    lengths[280..].fill(8);
    Ok((Huffman::new(&lengths)?, Huffman::new(&[5; 32])?))
}

fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), ExecutorError> {
    let literal_count = reader.bits(5)? as usize + 257;
    let distance_count = reader.bits(5)? as usize + 1;
    let code_count = reader.bits(4)? as usize + 4;
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut code_lengths = [0; 19];
    for index in 0..code_count {
        code_lengths[ORDER[index]] = reader.bits(3)? as u8;
    }
    let code_table = Huffman::new(&code_lengths)?;
    let total = literal_count + distance_count;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        match code_table.decode(reader)? {
            value @ 0..=15 => lengths.push(value as u8),
            16 => {
                let previous = *lengths.last().ok_or_else(|| {
                    ExecutorError::Npz("deflate repeat has no previous length".to_owned())
                })?;
                let repeat = reader.bits(2)? as usize + 3;
                lengths.extend(std::iter::repeat_n(previous, repeat));
            }
            17 => {
                let repeat = reader.bits(3)? as usize + 3;
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            18 => {
                let repeat = reader.bits(7)? as usize + 11;
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            _ => return Err(ExecutorError::Npz("invalid deflate code length".to_owned())),
        }
        if lengths.len() > total {
            return Err(ExecutorError::Npz(
                "too many deflate code lengths".to_owned(),
            ));
        }
    }
    Ok((
        Huffman::new(&lengths[..literal_count])?,
        Huffman::new(&lengths[literal_count..])?,
    ))
}

fn inflate_huffman(
    reader: &mut BitReader<'_>,
    literal: &Huffman,
    distance: &Huffman,
    output: &mut Vec<u8>,
    expected: usize,
) -> Result<(), ExecutorError> {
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
        match literal.decode(reader)? {
            value @ 0..=255 => {
                if output.len() >= expected {
                    return Err(ExecutorError::Npz(
                        "deflate output exceeds declared size".to_owned(),
                    ));
                }
                output.push(value as u8);
            }
            256 => return Ok(()),
            value @ 257..=285 => {
                let index = value - 257;
                let length = LENGTH_BASE[index] + reader.bits(LENGTH_EXTRA[index])? as usize;
                let code = distance.decode(reader)?;
                if code >= 30 {
                    return Err(ExecutorError::Npz("invalid deflate distance".to_owned()));
                }
                let distance = DISTANCE_BASE[code] + reader.bits(DISTANCE_EXTRA[code])? as usize;
                if distance == 0 || distance > output.len() {
                    return Err(ExecutorError::Npz(
                        "deflate distance exceeds output".to_owned(),
                    ));
                }
                if output
                    .len()
                    .checked_add(length)
                    .is_none_or(|n| n > expected)
                {
                    return Err(ExecutorError::Npz(
                        "deflate output exceeds declared size".to_owned(),
                    ));
                }
                for _ in 0..length {
                    let byte = output[output.len() - distance];
                    output.push(byte);
                }
            }
            _ => return Err(ExecutorError::Npz("invalid deflate literal".to_owned())),
        }
    }
}

struct Huffman {
    entries: Vec<(u32, u8, usize)>,
    maximum: u8,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, ExecutorError> {
        let maximum = lengths.iter().copied().max().unwrap_or(0);
        if maximum > 15 {
            return Err(ExecutorError::Npz("deflate code is too long".to_owned()));
        }
        let mut counts = [0_u32; 16];
        for length in lengths {
            if *length > 0 {
                counts[*length as usize] += 1;
            }
        }
        let mut next = [0_u32; 16];
        let mut code = 0;
        for bits in 1..=15 {
            code = (code + counts[bits - 1]) << 1;
            next[bits] = code;
        }
        let mut entries = Vec::new();
        for (symbol, length) in lengths.iter().copied().enumerate() {
            if length == 0 {
                continue;
            }
            let code = next[length as usize];
            next[length as usize] += 1;
            entries.push((reverse(code, length), length, symbol));
        }
        if entries.is_empty() {
            return Err(ExecutorError::Npz("empty deflate Huffman table".to_owned()));
        }
        Ok(Self { entries, maximum })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<usize, ExecutorError> {
        let mut code = 0;
        for length in 1..=self.maximum {
            code |= reader.bits(1)? << (length - 1);
            if let Some((_, _, symbol)) = self
                .entries
                .iter()
                .find(|(candidate, bits, _)| *bits == length && *candidate == code)
            {
                return Ok(*symbol);
            }
        }
        Err(ExecutorError::Npz(
            "unknown deflate Huffman code".to_owned(),
        ))
    }
}

fn reverse(mut code: u32, length: u8) -> u32 {
    let mut reversed = 0;
    for _ in 0..length {
        reversed = (reversed << 1) | (code & 1);
        code >>= 1;
    }
    reversed
}

struct BitReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl BitReader<'_> {
    fn bits(&mut self, count: u32) -> Result<u32, ExecutorError> {
        let mut value = 0;
        for bit in 0..count {
            let byte = self.position / 8;
            let offset = self.position % 8;
            let source = self
                .bytes
                .get(byte)
                .ok_or_else(|| ExecutorError::Npz("truncated deflate stream".to_owned()))?;
            value |= u32::from((source >> offset) & 1) << bit;
            self.position += 1;
        }
        Ok(value)
    }

    fn align(&mut self) {
        self.position = self.position.div_ceil(8) * 8;
    }
}

#[cfg(test)]
mod tests {
    use super::NpzFile;

    #[test]
    fn reads_python_compressed_npz() {
        let bytes = include_bytes!("fixtures/reference-tiny.npz");
        let npz = NpzFile::parse(bytes).unwrap();
        let array = npz.get("values").unwrap();
        assert_eq!(array.shape, [2, 3]);
        assert_eq!(array.f32().unwrap(), [1.0, -2.5, 3.25, 4.0, 5.5, -6.0]);
    }

    #[test]
    fn reads_zip64_local_offsets() {
        // The fixture with its one central entry rewritten as Python writes entries past 2 GiB:
        // local offset 0xFFFFFFFF and the real offset in a ZIP64 extra field.
        let mut bytes = include_bytes!("fixtures/reference-tiny.npz").to_vec();
        let central = bytes
            .windows(4)
            .position(|window| window == b"PK\x01\x02")
            .unwrap();
        let name_len = u16::from_le_bytes([bytes[central + 28], bytes[central + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[central + 30], bytes[central + 31]]);
        let local = bytes[central + 42..central + 46].to_vec();
        bytes[central + 42..central + 46].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[central + 30..central + 32].copy_from_slice(&(extra_len + 12).to_le_bytes());
        let mut field = vec![1, 0, 8, 0];
        field.extend(u64::from(u32::from_le_bytes(local.try_into().unwrap())).to_le_bytes());
        let at = central + 46 + name_len;
        bytes.splice(at..at, field);
        let npz = NpzFile::parse(&bytes).unwrap();
        assert_eq!(npz.get("values").unwrap().shape, [2, 3]);
    }

    #[test]
    fn reads_zip64_end_record_and_locator() {
        let mut bytes = include_bytes!("fixtures/reference-tiny.npz").to_vec();
        let eocd = bytes
            .windows(4)
            .rposition(|window| window == b"PK\x05\x06")
            .unwrap();
        let central = u32::from_le_bytes(bytes[eocd + 16..eocd + 20].try_into().unwrap());
        let mut records = vec![0; 76];
        records[0..4].copy_from_slice(b"PK\x06\x06");
        records[4..12].copy_from_slice(&44_u64.to_le_bytes());
        records[32..40].copy_from_slice(&1_u64.to_le_bytes());
        records[48..56].copy_from_slice(&u64::from(central).to_le_bytes());
        records[56..60].copy_from_slice(b"PK\x06\x07");
        records[64..72].copy_from_slice(&(eocd as u64).to_le_bytes());
        records[72..76].copy_from_slice(&1_u32.to_le_bytes());
        bytes.splice(eocd..eocd, records);
        let eocd = eocd + 76;
        bytes[eocd + 10..eocd + 12].copy_from_slice(&u16::MAX.to_le_bytes());
        bytes[eocd + 16..eocd + 20].copy_from_slice(&u32::MAX.to_le_bytes());
        let npz = NpzFile::parse(&bytes).unwrap();
        assert_eq!(npz.get("values").unwrap().shape, [2, 3]);
    }

    #[test]
    #[ignore = "set SM80_NPZ to a real .npz (e.g. a ZIP64 E1 reference past 2 GiB)"]
    fn reads_a_real_npz() {
        let npz = NpzFile::read(std::env::var_os("SM80_NPZ").unwrap()).unwrap();
        println!("arrays={}", npz.arrays.len());
    }

    #[test]
    fn reads_dynamic_deflate_npz() {
        let bytes = include_bytes!("fixtures/reference-dynamic.npz");
        let npz = NpzFile::parse(bytes).unwrap();
        let array = npz.get("values").unwrap();
        assert_eq!(array.shape, [64, 64]);
        let values = array.f32().unwrap();
        assert_eq!(values.len(), 4096);
        for (index, value) in values.into_iter().enumerate() {
            assert_eq!(value, (index % 127) as f32 / 8.0);
        }
    }

    #[test]
    fn rejects_corrupt_crc32_and_truncated_zip64_extra() {
        // Flip a CRC-32 byte in the central directory -> must return Err instead of silently passing.
        let mut corrupt_crc = include_bytes!("fixtures/reference-tiny.npz").to_vec();
        let central = corrupt_crc
            .windows(4)
            .position(|window| window == b"PK\x01\x02")
            .unwrap();
        corrupt_crc[central + 16] ^= 0xFF;
        assert!(NpzFile::parse(&corrupt_crc).is_err());

        // Truncated ZIP64 extra field (declares size 4 instead of 8 for saturated local offset)
        // must return Err cleanly without panicking.
        let mut trunc_z64 = include_bytes!("fixtures/reference-tiny.npz").to_vec();
        let central = trunc_z64
            .windows(4)
            .position(|window| window == b"PK\x01\x02")
            .unwrap();
        let name_len =
            u16::from_le_bytes([trunc_z64[central + 28], trunc_z64[central + 29]]) as usize;
        let extra_len = u16::from_le_bytes([trunc_z64[central + 30], trunc_z64[central + 31]]);
        trunc_z64[central + 42..central + 46].copy_from_slice(&u32::MAX.to_le_bytes());
        trunc_z64[central + 30..central + 32].copy_from_slice(&(extra_len + 8).to_le_bytes());
        let field = vec![1, 0, 4, 0, 0, 0, 0, 0];
        let at = central + 46 + name_len;
        trunc_z64.splice(at..at, field);
        assert!(NpzFile::parse(&trunc_z64).is_err());
    }
}
