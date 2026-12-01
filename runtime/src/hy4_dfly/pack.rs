//! Authenticate one immutable SM80 image, then check the callable ABI in its ELF.
//! CUDA stores scalar widths/offsets in KPARAM_INFO. The detached image hash binds
//! the pointee types and other source-level semantics that ELF does not distinguish.
use crate::executor::grid::Grid;
use crate::executor::manifest::{KernelManifest, credit_uncached_cubin, cubin_image};
use std::path::Path;
use std::sync::Arc;

fn declarations() -> impl Iterator<Item = (&'static str, &'static str)> {
    include_str!("abi.txt")
        .lines()
        .map(|line| line.split_once(' ').unwrap())
}

fn arguments(fields: &str) -> impl Iterator<Item = (&str, &str)> {
    fields
        .split_ascii_whitespace()
        .map(|field| field.split_once(':').unwrap())
}

#[derive(Clone, Debug)]
pub struct DflyKernelPack {
    pub(super) image: Arc<[u8]>,
    sha256: String,
}

impl DflyKernelPack {
    /// `expected_image_sha256` is the detached digest supplied by the operator.
    /// The sibling manifest and actual kernel metadata must also agree with this runtime.
    pub fn open(cubin: &Path, expected_image_sha256: &str) -> Result<Self, String> {
        let filename = cubin
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("invalid DFly cubin name")?;
        let manifest =
            KernelManifest::read_native(cubin.parent().unwrap_or(Path::new(".")), "DFly2")
                .map_err(|e| e.to_string())?;
        let (image, digest) = cubin_image(cubin).map_err(|e| e.to_string())?;
        let pack = Self::validate(filename, image, digest, expected_image_sha256, &manifest)?;
        credit_uncached_cubin(cubin, pack.image.len());
        Ok(pack)
    }

    fn validate(
        filename: &str,
        image: Arc<[u8]>,
        digest: [u8; 32],
        expected: &str,
        manifest: &KernelManifest,
    ) -> Result<Self, String> {
        let sha256: String = digest.iter().map(|v| format!("{v:02x}")).collect();
        if expected != sha256 {
            return Err(format!(
                "DFly cubin differs from detached SHA-256 (actual {sha256})"
            ));
        }
        if !manifest.is_native_cuda() || manifest.kernels.len() != declarations().count() {
            return Err("DFly requires the complete native CUDA kernel manifest".into());
        }
        let elf = Elf::parse(&image)?;
        let grid = Grid::parse("(M, B, 1)").map_err(|e| e.to_string())?;
        for (name, fields) in declarations() {
            let spec = manifest
                .kernels
                .iter()
                .find(|k| k.name == name)
                .ok_or_else(|| format!("DFly manifest is missing {name}"))?;
            let actual = spec
                .arguments
                .iter()
                .map(|a| (a.name.as_str(), a.argument_type.as_str()));
            if spec.entry_symbol != name
                || spec.cubin != filename
                || spec.sha256 != digest
                || spec.num_warps != 4
                || spec.shared_memory_bytes != 0
                || spec.grid != grid
                || !spec.variants.is_empty()
                || !spec.constexprs.is_empty()
                || !actual.eq(arguments(fields))
            {
                return Err(format!("DFly manifest image or ABI differs for {name}"));
            }
            elf.check_entry(name, fields)
                .map_err(|e| format!("{name}: {e}"))?;
        }
        Ok(Self { image, sha256 })
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }
    pub fn entry_count(&self) -> usize {
        declarations().count()
    }
    pub(super) fn entries(&self) -> impl Iterator<Item = (&'static str, usize)> {
        declarations().map(|(name, fields)| (name, arguments(fields).count()))
    }
}

type Check<T> = Result<T, &'static str>;

fn extent(bytes: &[u8], start: usize, len: usize) -> Check<&[u8]> {
    bytes
        .get(start..)
        .and_then(|b| b.get(..len))
        .ok_or("truncated ELF extent")
}
fn half(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn wide(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn usize_at(b: &[u8], at: usize) -> Check<usize> {
    usize::try_from(wide(b, at)).map_err(|_| "ELF size exceeds address space")
}
fn name_at(strings: &[u8], at: u32) -> Check<&str> {
    let s = strings
        .get(at as usize..)
        .ok_or("invalid ELF name offset")?;
    let end = s
        .iter()
        .position(|&b| b == 0)
        .ok_or("unterminated ELF name")?;
    std::str::from_utf8(&s[..end]).map_err(|_| "invalid ELF name")
}

struct Elf<'a> {
    bytes: &'a [u8],
    headers: &'a [u8],
    names: &'a [u8],
    symbols: &'a [u8],
    symbol_names: &'a [u8],
    symtab_index: usize,
}

impl<'a> Elf<'a> {
    fn parse(bytes: &'a [u8]) -> Check<Self> {
        let h = extent(bytes, 0, 64)?;
        if !h.starts_with(b"\x7fELF\x02\x01\x01\x33")
            || half(h, 16) != 2
            || half(h, 18) != 190
            || h[48] != 80
            || half(h, 52) != 64
            || half(h, 58) != 64
        {
            return Err("expected an executable SM80 CUDA ELF64 image");
        }
        let headers = extent(bytes, usize_at(h, 40)?, usize::from(half(h, 60)) * 64)?;
        let header = |idx: usize| {
            extent(
                headers,
                idx.checked_mul(64).ok_or("ELF section overflow")?,
                64,
            )
        };
        let data = |s: &[u8]| extent(bytes, usize_at(s, 24)?, usize_at(s, 32)?);
        let shstr = header(usize::from(half(h, 62)))?;
        if word(shstr, 4) != 3 {
            return Err("missing ELF section name table");
        }
        let names = data(shstr)?;
        let mut symtabs = headers
            .as_chunks::<64>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, s)| word(*s, 4) == 2);
        let (symtab_index, symtab) = symtabs.next().ok_or("missing CUDA symbol table")?;
        if symtabs.next().is_some()
            || wide(symtab, 56) != 24
            || !wide(symtab, 32).is_multiple_of(24)
        {
            return Err("invalid CUDA symbol table");
        }
        let strings = header(word(symtab, 40) as usize)?;
        if word(strings, 4) != 3 {
            return Err("missing ELF symbol names");
        }
        Ok(Self {
            bytes,
            headers,
            names,
            symbols: data(symtab)?,
            symbol_names: data(strings)?,
            symtab_index,
        })
    }

    fn section(&self, name: &str) -> Check<(usize, &'a [u8])> {
        let mut found = None;
        for (index, s) in self.headers.as_chunks::<64>().0.iter().enumerate() {
            if name_at(self.names, word(s, 0))? == name
                && found.replace((index, s.as_slice())).is_some()
            {
                return Err("duplicate ELF section");
            }
        }
        found.ok_or("missing CUDA entry section")
    }

    fn check_entry(&self, name: &str, fields: &str) -> Check<()> {
        let (text_index, code) = self.section(&format!(".text.{name}"))?;
        if word(code, 4) != 1 || wide(code, 8) & 4 == 0 {
            return Err("missing executable code section");
        }
        let code = extent(self.bytes, usize_at(code, 24)?, usize_at(code, 32)?)?;
        let mut found = false;
        for s in self.symbols.as_chunks::<24>().0.iter() {
            if name_at(self.symbol_names, word(s, 0))? != name {
                continue;
            }
            // STB_GLOBAL | STT_FUNC, CUDA_ENTRY, symbol in its own executable section.
            if found
                || s[4] != 0x12
                || s[5] & 0x10 == 0
                || usize::from(half(s, 6)) != text_index
                || extent(code, usize_at(s, 8)?, usize_at(s, 16)?)?.is_empty()
            {
                return Err("invalid global CUDA entry symbol");
            }
            found = true;
        }
        if !found {
            return Err("missing global CUDA entry symbol");
        }
        let (_, info) = self.section(&format!(".nv.info.{name}"))?;
        if word(info, 4) != 0x70000000
            || word(info, 40) as usize != self.symtab_index
            || word(info, 44) as usize != text_index
        {
            return Err("incorrect CUDA entry metadata linkage");
        }
        let data = extent(self.bytes, usize_at(info, 24)?, usize_at(info, 32)?)?;
        check_params(data, fields)
    }
}

/// SM80 KPARAM_INFO records specify the ordinal, byte offset and width of each
/// launch parameter. EIATTR_CBANK_PARAM_SIZE covers the entire packed frame.
fn check_params(mut data: &[u8], fields: &str) -> Check<()> {
    let mut total = 0usize;
    let mut params = Vec::new();
    for (_, ty) in arguments(fields) {
        let width = match ty {
            "u64" | "*bf16" | "*fp64" | "*fp32" | "*i32" | "*u32" | "*u64" | "*u8" => 8,
            "i32" | "fp32" => 4,
            _ => return Err("unsupported DFly ABI type"),
        };
        total = total.next_multiple_of(width);
        params.push((total, width, false));
        total += width;
    }
    let mut frame = None;
    while !data.is_empty() {
        let h = extent(data, 0, 4)?;
        let (kind, attr, value) = (h[0], h[1], usize::from(half(h, 2)));
        let size = match kind {
            1..=3 => 0,
            4 => value,
            _ => return Err("invalid CUDA attribute format"),
        };
        let payload = extent(data, 4, size)?;
        match attr {
            0x19 => {
                if kind != 3 || frame.replace(value).is_some() {
                    return Err("invalid CUDA parameter frame");
                }
            }
            0x17 => {
                if kind != 4 || size != 12 {
                    return Err("invalid KPARAM_INFO record");
                }
                let ordinal = usize::from(half(payload, 4));
                let Some((offset, width, seen)) = params.get_mut(ordinal) else {
                    return Err("unexpected CUDA parameter ordinal");
                };
                if *seen
                    || usize::from(half(payload, 6)) != *offset
                    || (word(payload, 8) >> 18) as usize != *width
                {
                    return Err("CUDA parameter offset or width differs from DFly ABI");
                }
                *seen = true;
            }
            _ => (),
        }
        data = &data[4 + size..];
    }
    if frame != Some(total) || params.iter().any(|p| !p.2) {
        return Err("CUDA parameter count or frame size differs from DFly ABI");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_package::sha256;

    // A CUDA parameter record from .nv.info, as emitted by nvcc 12.9. Each
    // record is 16 bytes, including the 4-byte SVAL header.
    fn attention_info(count: u16, frame_bytes: u16) -> Vec<u8> {
        let mut info = vec![3, 0x19];
        info.extend(frame_bytes.to_le_bytes());
        for ordinal in (0..count).rev() {
            let (offset, width) = if ordinal < 7 {
                (ordinal * 8, 8u32)
            } else {
                (56 + (ordinal - 7) * 4, 4)
            };
            info.extend([4, 0x17, 12, 0, 0, 0, 0, 0]);
            info.extend(ordinal.to_le_bytes());
            info.extend(offset.to_le_bytes());
            info.extend(((width << 18) | 0x1f000).to_le_bytes());
        }
        info
    }

    #[test]
    fn rejects_stale_attention_frame_and_wrong_argument_layout() {
        let fields = declarations().find(|e| e.0 == "dfly_attention").unwrap().1;
        let correct = attention_info(9, 64);
        check_params(&correct, fields).unwrap();
        assert!(check_params(&attention_info(8, 60), fields).is_err());
        assert!(check_params(&attention_info(8, 64), fields).is_err());
        assert!(check_params(&attention_info(9, 60), fields).is_err());
        for at in [2, 4, 6, 12, 14, 19] {
            let mut changed = correct.clone();
            changed[at] ^= 1;
            assert!(check_params(&changed, fields).is_err(), "byte {at}");
        }
        for n in 1..correct.len() {
            assert!(check_params(&correct[..n], fields).is_err());
        }
    }

    #[test]
    fn detached_digest_is_independent_of_the_manifest() {
        use serde_json::json;
        let manifest = KernelManifest::parse_any(&json!({
            "format":"sm80-cuda-kernels/v1", "target":{"backend":"cuda","architecture":80,"warp_size":32},
            "kernels": []
        }).to_string()).unwrap();
        let image: Arc<[u8]> = Arc::from(&b"changed image"[..]);
        let digest = *sha256(&image).as_bytes();
        let trusted = sha256(b"admitted image").hex();
        assert!(
            DflyKernelPack::validate("dfly.cubin", image, digest, &trusted, &manifest)
                .unwrap_err()
                .contains("detached SHA-256")
        );
    }

    #[test]
    #[ignore = "requires the authenticated nvcc-built SM80 pack; optional old image exercises the eight-argument ABI"]
    fn offline_pack() {
        let image =
            std::env::var_os("HY4_DFLY_RESIDENT_CUBIN").expect("set HY4_DFLY_RESIDENT_CUBIN");
        let image = Path::new(&image);
        let trusted = std::env::var("HY4_DFLY_CUBIN_SHA256").expect("set HY4_DFLY_CUBIN_SHA256");
        let pack = DflyKernelPack::open(image, &trusted).unwrap();
        assert_eq!(pack.entry_count(), 25);
        assert_eq!(pack.sha256(), trusted);
        let digest = *sha256(&pack.image).as_bytes();
        let filename = image.file_name().unwrap().to_str().unwrap();
        let manifest = KernelManifest::read_native(image.parent().unwrap(), "DFly2").unwrap();
        let mut changed = manifest.clone();
        let a = changed
            .kernels
            .iter_mut()
            .find(|k| k.name == "dfly_attention")
            .unwrap();
        a.arguments.swap(3, 4); // Equal-width pointers still have distinct semantics.
        assert!(
            DflyKernelPack::validate(filename, pack.image.clone(), digest, &trusted, &changed)
                .unwrap_err()
                .contains("dfly_attention")
        );
        let mut changed = pack.image.to_vec();
        let elf = Elf::parse(&changed).unwrap();
        let (_, info) = elf.section(".nv.info.dfly_attention").unwrap();
        let info_type_at = info.as_ptr() as usize - changed.as_ptr() as usize + 4;
        changed[info_type_at] ^= 1;
        let altered = sha256(&changed);
        let changed: Arc<[u8]> = changed.into();
        assert!(
            DflyKernelPack::validate(
                filename,
                changed.clone(),
                *altered.as_bytes(),
                &trusted,
                &manifest
            )
            .unwrap_err()
            .contains("detached SHA-256")
        );
        let mut forged = manifest.clone();
        for spec in &mut forged.kernels {
            spec.sha256 = *altered.as_bytes();
        }
        assert!(
            DflyKernelPack::validate(
                filename,
                changed,
                *altered.as_bytes(),
                &altered.hex(),
                &forged
            )
            .unwrap_err()
            .contains("dfly_attention: incorrect CUDA entry metadata linkage")
        );
        if let Some(old) = std::env::var_os("HY4_DFLY_STALE_CUBIN") {
            let sha = std::env::var("HY4_DFLY_STALE_SHA256").expect("set HY4_DFLY_STALE_SHA256");
            let error = DflyKernelPack::open(Path::new(&old), &sha).unwrap_err();
            eprintln!("stale image rejected: {error}");
            assert!(error.contains("dfly_attention: CUDA parameter count or frame size"));
        }
    }
}
