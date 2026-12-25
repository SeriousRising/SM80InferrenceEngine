//! Pure-Rust AVX2 8-way multi-buffer SHA-256 for equal-length weight/range batches.
//!
//! Activates at runtime only on `x86_64` CPUs that have `avx2` and lack hardware
//! `sha` (SHA-NI), such as Broadwell/Haswell/Skylake-SP servers. CPUs with SHA-NI
//! keep the hardware-accelerated single-buffer `sha2` crate path.

use std::cmp::Reverse;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::execution_package::{Sha256, sha256};

/// Returns `true` when the current CPU benefits from AVX2 8-way multi-buffer SHA-256
/// (AVX2 available, hardware SHA-NI absent).
#[inline]
pub(crate) fn use_avx2_mb() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && !std::arch::is_x86_feature_detected!("sha")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Hashes every `(bytes, expected)` item in parallel and returns the lowest index whose
/// digest differs, whatever the number of workers. The largest items start first (LPT), so
/// a large table such as embed_tokens does not become a straggler. `plan_batches` cuts the
/// sorted lengths, given the number of workers, into batches of up to 8 equal ones.
pub(crate) fn first_hash_mismatch(
    items: &[(&[u8], Sha256)],
    max_workers: usize,
    plan_batches: impl Fn(&[usize], usize) -> Vec<Range<usize>>,
) -> Option<usize> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&index| (Reverse(items[index].0.len()), index));
    let lengths: Vec<usize> = order.iter().map(|&index| items[index].0.len()).collect();
    let max_workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(max_workers.max(1));
    let batches = plan_batches(&lengths, max_workers);
    let next = AtomicUsize::new(0);
    let lowest = AtomicUsize::new(usize::MAX);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..max_workers.min(batches.len()))
            .map(|_| {
                scope.spawn(|| {
                    while let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                        // Indices rise within a batch: skip those past a known mismatch.
                        let bound = lowest.load(Ordering::Acquire);
                        let batch = &order[batch.clone()];
                        let batch = &batch[..batch.partition_point(|&index| index < bound)];
                        let bytes: Vec<&[u8]> = batch.iter().map(|&index| items[index].0).collect();
                        let mut digests = batch.iter().zip(sha256_equal_batch(&bytes));
                        if let Some((&index, _)) =
                            digests.find(|&(&index, digest)| digest != items[index].1)
                        {
                            lowest.fetch_min(index, Ordering::AcqRel);
                        }
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("hash worker panicked");
        }
    });
    Some(lowest.into_inner()).filter(|&index| index != usize::MAX)
}

/// Cuts each run of equal lengths into batches of up to 8.
pub(crate) fn equal_length_batches(lengths: &[usize]) -> Vec<Range<usize>> {
    let mut start = 0;
    lengths
        .chunk_by(|left, right| left == right)
        .flat_map(|run| run.chunks(8))
        .map(|batch| {
            start += batch.len();
            start - batch.len()..start
        })
        .collect()
}

/// Computes SHA-256 digests for a slice of equal-length byte slices.
///
/// Precondition: every slice in `inputs` has the same byte length. If a caller
/// passes mismatched lengths in a release build, falls back cleanly to scalar
/// `sha256` per item.
pub(crate) fn sha256_equal_batch(inputs: &[&[u8]]) -> Vec<Sha256> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let expected_len = inputs[0].len();
    let all_equal = inputs.iter().all(|slice| slice.len() == expected_len);
    debug_assert!(
        all_equal,
        "sha256_equal_batch requires all input slices to have equal length"
    );
    if !all_equal || inputs.len() < 2 || !use_avx2_mb() {
        return inputs.iter().map(|slice| sha256(slice)).collect();
    }

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `use_avx2_mb()` verified `avx2` is supported on this CPU,
        // and `all_equal` verified every slice has the same length.
        unsafe { sha256_equal_batch_avx2(inputs) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        inputs.iter().map(|slice| sha256(slice)).collect()
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256,
        _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
        _mm256_xor_si256,
    };

    use crate::execution_package::{Sha256, sha256};

    /// FIPS 180-4 SHA-256 initial hash values H0..H7.
    const INIT_STATE: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    /// FIPS 180-4 SHA-256 round constants K[0..64].
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    macro_rules! rotr32 {
        ($x:expr, $r:expr) => {
            _mm256_or_si256(
                _mm256_srli_epi32::<{ $r }>($x),
                _mm256_slli_epi32::<{ 32 - $r }>($x),
            )
        };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn bswap_mask() -> __m256i {
        _mm256_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10,
            9, 8, 15, 14, 13, 12,
        )
    }

    /// Transposes an 8x8 matrix of 32-bit words held in 8 AVX2 registers.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn transpose_8x8_u32(rows: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(rows[0], rows[1]);
        let t1 = _mm256_unpackhi_epi32(rows[0], rows[1]);
        let t2 = _mm256_unpacklo_epi32(rows[2], rows[3]);
        let t3 = _mm256_unpackhi_epi32(rows[2], rows[3]);
        let t4 = _mm256_unpacklo_epi32(rows[4], rows[5]);
        let t5 = _mm256_unpackhi_epi32(rows[4], rows[5]);
        let t6 = _mm256_unpacklo_epi32(rows[6], rows[7]);
        let t7 = _mm256_unpackhi_epi32(rows[6], rows[7]);

        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);

        [
            _mm256_permute2x128_si256::<0x20>(u0, u4),
            _mm256_permute2x128_si256::<0x20>(u1, u5),
            _mm256_permute2x128_si256::<0x20>(u2, u6),
            _mm256_permute2x128_si256::<0x20>(u3, u7),
            _mm256_permute2x128_si256::<0x31>(u0, u4),
            _mm256_permute2x128_si256::<0x31>(u1, u5),
            _mm256_permute2x128_si256::<0x31>(u2, u6),
            _mm256_permute2x128_si256::<0x31>(u3, u7),
        ]
    }

    /// Loads one 64-byte block from each of 8 pointers (no alignment required),
    /// converts big-endian 32-bit words to host little-endian, and transposes into
    /// 16 message-schedule vectors `W[0..16]`.
    ///
    /// # Safety
    /// Each pointer in `ptrs` must be valid for reading 64 bytes.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_block_words(ptrs: [*const u8; 8], bswap: __m256i) -> [__m256i; 16] {
        // SAFETY: caller guarantees each pointer is valid for 64 bytes; `_mm256_loadu_si256`
        // supports arbitrary byte alignment.
        let lo_rows = unsafe {
            [
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[0].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[1].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[2].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[3].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[4].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[5].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[6].cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[7].cast::<__m256i>()), bswap),
            ]
        };
        let hi_rows = unsafe {
            [
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[0].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[1].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[2].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[3].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[4].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[5].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[6].add(32).cast::<__m256i>()), bswap),
                _mm256_shuffle_epi8(_mm256_loadu_si256(ptrs[7].add(32).cast::<__m256i>()), bswap),
            ]
        };
        let lo = transpose_8x8_u32(lo_rows);
        let hi = transpose_8x8_u32(hi_rows);
        [
            lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3],
            hi[4], hi[5], hi[6], hi[7],
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn compress_block(state: &mut [__m256i; 8], w: &mut [__m256i; 16]) {
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        macro_rules! sha256_round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w_val:expr) => {{
                let s1 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($e, 6), rotr32!($e, 11)),
                    rotr32!($e, 25),
                );
                let ch = _mm256_xor_si256(_mm256_and_si256($e, $f), _mm256_andnot_si256($e, $g));
                let kw = _mm256_add_epi32(_mm256_set1_epi32($k as i32), $w_val);
                let t1 = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32($h, s1), ch), kw);

                let s0 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!($a, 2), rotr32!($a, 13)),
                    rotr32!($a, 22),
                );
                let maj = _mm256_or_si256(
                    _mm256_and_si256($a, _mm256_or_si256($b, $c)),
                    _mm256_and_si256($b, $c),
                );
                let t2 = _mm256_add_epi32(s0, maj);

                $d = _mm256_add_epi32($d, t1);
                $h = _mm256_add_epi32(t1, t2);
            }};
        }

        macro_rules! expand_w {
            ($i:expr) => {{
                let w15 = w[($i + 1) & 15];
                let w2 = w[($i + 14) & 15];
                let s0 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!(w15, 7), rotr32!(w15, 18)),
                    _mm256_srli_epi32::<3>(w15),
                );
                let s1 = _mm256_xor_si256(
                    _mm256_xor_si256(rotr32!(w2, 17), rotr32!(w2, 19)),
                    _mm256_srli_epi32::<10>(w2),
                );
                w[$i] = _mm256_add_epi32(
                    _mm256_add_epi32(w[$i], s0),
                    _mm256_add_epi32(w[($i + 9) & 15], s1),
                );
                w[$i]
            }};
        }

        // Rounds 0..16: directly consume initial message schedule words.
        sha256_round!(a, b, c, d, e, f, g, h, K[0], w[0]);
        sha256_round!(h, a, b, c, d, e, f, g, K[1], w[1]);
        sha256_round!(g, h, a, b, c, d, e, f, K[2], w[2]);
        sha256_round!(f, g, h, a, b, c, d, e, K[3], w[3]);
        sha256_round!(e, f, g, h, a, b, c, d, K[4], w[4]);
        sha256_round!(d, e, f, g, h, a, b, c, K[5], w[5]);
        sha256_round!(c, d, e, f, g, h, a, b, K[6], w[6]);
        sha256_round!(b, c, d, e, f, g, h, a, K[7], w[7]);
        sha256_round!(a, b, c, d, e, f, g, h, K[8], w[8]);
        sha256_round!(h, a, b, c, d, e, f, g, K[9], w[9]);
        sha256_round!(g, h, a, b, c, d, e, f, K[10], w[10]);
        sha256_round!(f, g, h, a, b, c, d, e, K[11], w[11]);
        sha256_round!(e, f, g, h, a, b, c, d, K[12], w[12]);
        sha256_round!(d, e, f, g, h, a, b, c, K[13], w[13]);
        sha256_round!(c, d, e, f, g, h, a, b, K[14], w[14]);
        sha256_round!(b, c, d, e, f, g, h, a, K[15], w[15]);

        // Rounds 16..64: rolling 16-word message schedule expansion in 3 groups of 16 rounds.
        let mut base = 16usize;
        while base < 64 {
            let w0 = expand_w!(0);
            sha256_round!(a, b, c, d, e, f, g, h, K[base], w0);
            let w1 = expand_w!(1);
            sha256_round!(h, a, b, c, d, e, f, g, K[base + 1], w1);
            let w2 = expand_w!(2);
            sha256_round!(g, h, a, b, c, d, e, f, K[base + 2], w2);
            let w3 = expand_w!(3);
            sha256_round!(f, g, h, a, b, c, d, e, K[base + 3], w3);
            let w4 = expand_w!(4);
            sha256_round!(e, f, g, h, a, b, c, d, K[base + 4], w4);
            let w5 = expand_w!(5);
            sha256_round!(d, e, f, g, h, a, b, c, K[base + 5], w5);
            let w6 = expand_w!(6);
            sha256_round!(c, d, e, f, g, h, a, b, K[base + 6], w6);
            let w7 = expand_w!(7);
            sha256_round!(b, c, d, e, f, g, h, a, K[base + 7], w7);
            let w8 = expand_w!(8);
            sha256_round!(a, b, c, d, e, f, g, h, K[base + 8], w8);
            let w9 = expand_w!(9);
            sha256_round!(h, a, b, c, d, e, f, g, K[base + 9], w9);
            let w10 = expand_w!(10);
            sha256_round!(g, h, a, b, c, d, e, f, K[base + 10], w10);
            let w11 = expand_w!(11);
            sha256_round!(f, g, h, a, b, c, d, e, K[base + 11], w11);
            let w12 = expand_w!(12);
            sha256_round!(e, f, g, h, a, b, c, d, K[base + 12], w12);
            let w13 = expand_w!(13);
            sha256_round!(d, e, f, g, h, a, b, c, K[base + 13], w13);
            let w14 = expand_w!(14);
            sha256_round!(c, d, e, f, g, h, a, b, K[base + 14], w14);
            let w15 = expand_w!(15);
            sha256_round!(b, c, d, e, f, g, h, a, K[base + 15], w15);
            base += 16;
        }

        state[0] = _mm256_add_epi32(state[0], a);
        state[1] = _mm256_add_epi32(state[1], b);
        state[2] = _mm256_add_epi32(state[2], c);
        state[3] = _mm256_add_epi32(state[3], d);
        state[4] = _mm256_add_epi32(state[4], e);
        state[5] = _mm256_add_epi32(state[5], f);
        state[6] = _mm256_add_epi32(state[6], g);
        state[7] = _mm256_add_epi32(state[7], h);
    }

    /// Computes 8 SHA-256 digests in parallel using 256-bit AVX2 lanes.
    ///
    /// # Panics
    /// Panics if the 8 input slices do not all have the same byte length.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `avx2`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sha256_x8_avx2_equal(inputs: [&[u8]; 8]) -> [Sha256; 8] {
        let len = inputs[0].len();
        for slice in &inputs[1..] {
            assert_eq!(
                slice.len(),
                len,
                "sha256_x8_avx2_equal requires all 8 slices to have equal length"
            );
        }

        let bswap = bswap_mask();
        let mut state = [
            _mm256_set1_epi32(INIT_STATE[0] as i32),
            _mm256_set1_epi32(INIT_STATE[1] as i32),
            _mm256_set1_epi32(INIT_STATE[2] as i32),
            _mm256_set1_epi32(INIT_STATE[3] as i32),
            _mm256_set1_epi32(INIT_STATE[4] as i32),
            _mm256_set1_epi32(INIT_STATE[5] as i32),
            _mm256_set1_epi32(INIT_STATE[6] as i32),
            _mm256_set1_epi32(INIT_STATE[7] as i32),
        ];

        let full_bytes = len & !63usize;
        let mut offset = 0usize;
        while offset < full_bytes {
            // SAFETY: `offset + 64 <= full_bytes <= len == inputs[l].len()` for every lane `l`.
            let ptrs = unsafe {
                [
                    inputs[0].as_ptr().add(offset),
                    inputs[1].as_ptr().add(offset),
                    inputs[2].as_ptr().add(offset),
                    inputs[3].as_ptr().add(offset),
                    inputs[4].as_ptr().add(offset),
                    inputs[5].as_ptr().add(offset),
                    inputs[6].as_ptr().add(offset),
                    inputs[7].as_ptr().add(offset),
                ]
            };
            let mut w = unsafe { load_block_words(ptrs, bswap) };
            compress_block(&mut state, &mut w);
            offset += 64;
        }

        // FIPS 180-4 final padding (1 block if rem < 56, 2 blocks if rem >= 56).
        let rem = len - full_bytes;
        let bit_len_be = (len as u64).wrapping_mul(8).to_be_bytes();
        let mut pad1 = [[0u8; 64]; 8];
        for lane in 0..8 {
            pad1[lane][..rem].copy_from_slice(&inputs[lane][full_bytes..]);
            pad1[lane][rem] = 0x80;
            if rem < 56 {
                pad1[lane][56..64].copy_from_slice(&bit_len_be);
            }
        }
        let pad1_ptrs = [
            pad1[0].as_ptr(),
            pad1[1].as_ptr(),
            pad1[2].as_ptr(),
            pad1[3].as_ptr(),
            pad1[4].as_ptr(),
            pad1[5].as_ptr(),
            pad1[6].as_ptr(),
            pad1[7].as_ptr(),
        ];
        // SAFETY: each `pad1[lane]` is a 64-byte stack array.
        let mut w_pad1 = unsafe { load_block_words(pad1_ptrs, bswap) };
        compress_block(&mut state, &mut w_pad1);

        if rem >= 56 {
            let mut pad2 = [[0u8; 64]; 8];
            for lane in &mut pad2 {
                lane[56..64].copy_from_slice(&bit_len_be);
            }
            let pad2_ptrs = [
                pad2[0].as_ptr(),
                pad2[1].as_ptr(),
                pad2[2].as_ptr(),
                pad2[3].as_ptr(),
                pad2[4].as_ptr(),
                pad2[5].as_ptr(),
                pad2[6].as_ptr(),
                pad2[7].as_ptr(),
            ];
            // SAFETY: each `pad2[lane]` is a 64-byte stack array.
            let mut w_pad2 = unsafe { load_block_words(pad2_ptrs, bswap) };
            compress_block(&mut state, &mut w_pad2);
        }

        // Transpose state from [word][lane] back to [lane][word] and convert to big-endian bytes.
        let transposed = transpose_8x8_u32(state);
        let mut raw = [[0u8; 32]; 8];
        for lane in 0..8 {
            let digest_be = _mm256_shuffle_epi8(transposed[lane], bswap);
            // SAFETY: `raw[lane]` is 32 bytes; `_mm256_storeu_si256` supports arbitrary alignment.
            unsafe {
                _mm256_storeu_si256(raw[lane].as_mut_ptr().cast::<__m256i>(), digest_be);
            }
        }
        [
            Sha256::from_bytes(raw[0]),
            Sha256::from_bytes(raw[1]),
            Sha256::from_bytes(raw[2]),
            Sha256::from_bytes(raw[3]),
            Sha256::from_bytes(raw[4]),
            Sha256::from_bytes(raw[5]),
            Sha256::from_bytes(raw[6]),
            Sha256::from_bytes(raw[7]),
        ]
    }

    /// Processes an arbitrary-length slice of equal-length inputs in 8-way AVX2 chunks.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is supported and all slices in `inputs` have equal length.
    pub(super) unsafe fn sha256_equal_batch_avx2(inputs: &[&[u8]]) -> Vec<Sha256> {
        let mut out = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(8) {
            match chunk.len() {
                0 => {}
                1 => out.push(sha256(chunk[0])),
                8 => {
                    let lanes = [
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ];
                    // SAFETY: caller guarantees `avx2` and equal lengths.
                    let digests = unsafe { sha256_x8_avx2_equal(lanes) };
                    out.extend_from_slice(&digests);
                }
                count => {
                    let mut lanes = [chunk[0]; 8];
                    lanes[..count].copy_from_slice(chunk);
                    // SAFETY: caller guarantees `avx2` and equal lengths.
                    let digests = unsafe { sha256_x8_avx2_equal(lanes) };
                    out.extend_from_slice(&digests[..count]);
                }
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
use avx2::sha256_equal_batch_avx2;

/// Test helper that force-invokes the AVX2 8-way kernel directly whenever the host CPU
/// supports `avx2` (even when the host also has hardware `sha`/SHA-NI).
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn force_sha256_x8_avx2_equal(inputs: [&[u8]; 8]) -> Option<[Sha256; 8]> {
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` feature was just checked.
        Some(unsafe { avx2::sha256_x8_avx2_equal(inputs) })
    } else {
        None
    }
}

/// Test helper that force-invokes the AVX2 equal-length batch path directly whenever
/// the host CPU supports `avx2` (even when `use_avx2_mb()` is `false` due to SHA-NI).
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn force_sha256_equal_batch_avx2(inputs: &[&[u8]]) -> Option<Vec<Sha256>> {
    if std::arch::is_x86_feature_detected!("avx2") {
        if inputs.is_empty() {
            return Some(Vec::new());
        }
        let expected_len = inputs[0].len();
        assert!(
            inputs.iter().all(|s| s.len() == expected_len),
            "force_sha256_equal_batch_avx2 requires equal-length slices"
        );
        // SAFETY: `avx2` feature was checked and all slices have equal length.
        Some(unsafe { sha256_equal_batch_avx2(inputs) })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0xbf58_476d_1ce4_e5b9);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let mixed = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            out.push((mixed >> 56) as u8);
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_x8_matches_sha2_across_all_fips_boundaries_and_unaligned_offsets() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const LENGTHS: &[usize] = &[
            0, 1, 3, 4, 31, 32, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 255, 256,
            1024, 4096, 65536, 100003,
        ];
        // Distinct unaligned offsets into backing buffers to exercise unaligned `_mm256_loadu_si256`
        // and verify zero cross-lane bleeding.
        const OFFSETS: [usize; 8] = [1, 2, 3, 7, 13, 17, 29, 31];

        for &len in LENGTHS {
            let buffers: Vec<Vec<u8>> = (0..8usize)
                .map(|lane| {
                    let prefix = OFFSETS[lane];
                    let suffix = 37usize;
                    let mut buf = deterministic_bytes(
                        (len as u64).wrapping_mul(97) ^ ((lane as u64) + 1),
                        prefix + len + suffix,
                    );
                    // Put distinct guard bytes immediately around each slice so any over-read fails.
                    if prefix > 0 {
                        buf[prefix - 1] = 0xa0u8.wrapping_add(lane as u8);
                    }
                    buf[prefix + len] = 0x50u8.wrapping_add(lane as u8);
                    buf
                })
                .collect();

            let slices: [&[u8]; 8] = std::array::from_fn(|lane| {
                let start = OFFSETS[lane];
                &buffers[lane][start..start + len]
            });

            let actual = force_sha256_x8_avx2_equal(slices).expect("avx2 available");
            for lane in 0..8 {
                let expected = sha256(slices[lane]);
                assert_eq!(
                    actual[lane], expected,
                    "AVX2 8-way mismatch at len={len}, lane={lane}, offset={}",
                    OFFSETS[lane]
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_x8_matches_nist_standard_vectors() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cases: &[(&[u8], &str)] = &[
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ];

        for &(msg, expected_hex) in cases {
            // Mix the NIST vector with 7 distinct equal-length buffers so cross-lane corruption
            // would immediately alter the NIST digest.
            let decoys: Vec<Vec<u8>> = (1..8usize)
                .map(|lane| deterministic_bytes(0xfeed_0000 + lane as u64, msg.len()))
                .collect();
            for target_lane in 0..8 {
                let mut lanes = [msg; 8];
                let mut decoy_idx = 0usize;
                for (lane_idx, slot) in lanes.iter_mut().enumerate() {
                    if lane_idx != target_lane {
                        *slot = &decoys[decoy_idx];
                        decoy_idx += 1;
                    }
                }
                let digests = force_sha256_x8_avx2_equal(lanes).expect("avx2 available");
                assert_eq!(
                    digests[target_lane].hex(),
                    expected_hex,
                    "NIST mismatch for len={} in lane={target_lane}",
                    msg.len()
                );
                for lane_idx in 0..8 {
                    assert_eq!(digests[lane_idx], sha256(lanes[lane_idx]));
                }
            }
        }
    }

    #[test]
    fn equal_batch_handles_empty_partial_and_multi_chunk_counts() {
        assert!(sha256_equal_batch(&[]).is_empty());

        const COUNTS: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24];
        const LENGTHS: &[usize] = &[0, 4, 55, 56, 64, 129, 1024];

        for &len in LENGTHS {
            for &count in COUNTS {
                let owned: Vec<Vec<u8>> = (0..count)
                    .map(|idx| {
                        let offset = (idx * 7) % 31;
                        deterministic_bytes(((len as u64) << 16) ^ (idx as u64 + 1), offset + len)
                    })
                    .collect();
                let slices: Vec<&[u8]> = owned
                    .iter()
                    .enumerate()
                    .map(|(idx, buf)| {
                        let offset = (idx * 7) % 31;
                        &buf[offset..offset + len]
                    })
                    .collect();
                let expected: Vec<Sha256> = slices.iter().map(|s| sha256(s)).collect();

                let runtime_out = sha256_equal_batch(&slices);
                assert_eq!(
                    runtime_out, expected,
                    "sha256_equal_batch mismatch for count={count}, len={len}"
                );

                #[cfg(target_arch = "x86_64")]
                if let Some(avx2_out) = force_sha256_equal_batch_avx2(&slices) {
                    assert_eq!(
                        avx2_out, expected,
                        "forced AVX2 batch mismatch for count={count}, len={len}"
                    );
                }
            }
        }
    }
}
