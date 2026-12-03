//! Dynamic FIPS 180-4 SHA-256 accelerator using system OpenSSL `libcrypto`
//! (AVX2/RORX assembly on x86_64 CPUs without SHA-NI, ~2.6x faster per core
//! than generic scalar Rust `sha2`), with mandatory startup self-test and
//! automatic bit-exact fallback to `sha2::Sha256`.

use sha2::Digest as _;
use std::ffi::{CStr, c_int, c_void};
use std::sync::OnceLock;

#[repr(C, align(8))]
struct OpenSslCtx([u64; 32]); // OpenSSL SHA256_CTX is 112 bytes; 256 B gives ample headroom.

type InitFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type UpdateFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int;
type FinalFn = unsafe extern "C" fn(*mut u8, *mut c_void) -> c_int;

#[derive(Clone, Copy)]
struct LibCryptoApi {
    init: InitFn,
    update: UpdateFn,
    finish: FinalFn,
}

static LIBCRYPTO: OnceLock<Option<LibCryptoApi>> = OnceLock::new();

#[cfg(target_os = "linux")]
fn probe_libcrypto() -> Option<LibCryptoApi> {
    const NAMES: [&CStr; 3] = [
        c"libcrypto.so.3",
        c"libcrypto.so.1.1",
        c"libcrypto.so",
    ];
    for name in NAMES {
        // SAFETY: `name` is a valid NUL-terminated C string. We intentionally keep
        // the handle loaded for process lifetime so function pointers remain valid.
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        // SAFETY: `handle` is a valid dlopen handle and symbol names are NUL-terminated.
        let init = unsafe { libc::dlsym(handle, c"SHA256_Init".as_ptr()) };
        let update = unsafe { libc::dlsym(handle, c"SHA256_Update".as_ptr()) };
        let finish = unsafe { libc::dlsym(handle, c"SHA256_Final".as_ptr()) };
        if init.is_null() || update.is_null() || finish.is_null() {
            unsafe { libc::dlclose(handle) };
            continue;
        }
        // SAFETY: OpenSSL `SHA256_Init`, `SHA256_Update`, `SHA256_Final` C ABI signatures.
        let api = unsafe {
            LibCryptoApi {
                init: std::mem::transmute::<*mut c_void, InitFn>(init),
                update: std::mem::transmute::<*mut c_void, UpdateFn>(update),
                finish: std::mem::transmute::<*mut c_void, FinalFn>(finish),
            }
        };
        if self_test(api) {
            return Some(api);
        }
        unsafe { libc::dlclose(handle) };
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn probe_libcrypto() -> Option<LibCryptoApi> {
    None
}

fn self_test(api: LibCryptoApi) -> bool {
    let mut big = vec![0u8; 4097];
    for (i, b) in big.iter_mut().enumerate() {
        *b = ((i * 131 + 17) & 0xff) as u8;
    }
    for sample in [&b""[..], &b"abc"[..], &big[..]] {
        let expected: [u8; 32] = sha2::Sha256::digest(sample).into();
        let mut ctx = OpenSslCtx([0u64; 32]);
        let mut out = [0u8; 32];
        // SAFETY: `ctx` is aligned and > sizeof(SHA256_CTX); `out` is 32 bytes.
        let ok = unsafe {
            (api.init)((&mut ctx as *mut OpenSslCtx).cast()) == 1
                && (api.update)(
                    (&mut ctx as *mut OpenSslCtx).cast(),
                    sample.as_ptr().cast(),
                    sample.len(),
                ) == 1
                && (api.finish)(out.as_mut_ptr(), (&mut ctx as *mut OpenSslCtx).cast()) == 1
        };
        if !ok || out != expected {
            return false;
        }
    }
    true
}

#[inline]
fn libcrypto() -> Option<LibCryptoApi> {
    *LIBCRYPTO.get_or_init(probe_libcrypto)
}

enum FastSha256Inner {
    OpenSsl { api: LibCryptoApi, ctx: OpenSslCtx },
    Rust(sha2::Sha256),
}

pub(crate) struct FastSha256(FastSha256Inner);

impl FastSha256 {
    #[inline]
    pub(crate) fn new() -> Self {
        if let Some(api) = libcrypto() {
            let mut ctx = OpenSslCtx([0u64; 32]);
            // SAFETY: `api` passed startup self-test; `ctx` is valid storage.
            let ok = unsafe { (api.init)((&mut ctx as *mut OpenSslCtx).cast()) == 1 };
            if ok {
                return Self(FastSha256Inner::OpenSsl { api, ctx });
            }
        }
        Self(FastSha256Inner::Rust(sha2::Sha256::new()))
    }

    #[inline]
    pub(crate) fn update(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        match &mut self.0 {
            FastSha256Inner::OpenSsl { api, ctx } => {
                // SAFETY: `ctx` was initialized by `SHA256_Init`; `data` is readable.
                let ok = unsafe {
                    (api.update)(
                        (ctx as *mut OpenSslCtx).cast(),
                        data.as_ptr().cast(),
                        data.len(),
                    )
                };
                assert_eq!(ok, 1, "OpenSSL SHA256_Update failed");
            }
            FastSha256Inner::Rust(h) => h.update(data),
        }
    }

    #[inline]
    pub(crate) fn finalize(self) -> [u8; 32] {
        match self.0 {
            FastSha256Inner::OpenSsl { api, mut ctx } => {
                let mut out = [0u8; 32];
                // SAFETY: `ctx` was initialized by `SHA256_Init`; `out` is 32 bytes.
                let ok = unsafe {
                    (api.finish)(out.as_mut_ptr(), (&mut ctx as *mut OpenSslCtx).cast())
                };
                assert_eq!(ok, 1, "OpenSSL SHA256_Final failed");
                out
            }
            FastSha256Inner::Rust(h) => h.finalize().into(),
        }
    }
}

#[inline]
pub(crate) fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut h = FastSha256::new();
    h.update(bytes);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_sha256_matches_rust_sha2_across_chunk_boundaries() {
        for len in [0usize, 1, 55, 56, 63, 64, 65, 127, 128, 1024, 65537] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let expected: [u8; 32] = sha2::Sha256::digest(&data).into();
            assert_eq!(digest(&data), expected, "oneshot mismatch at len={len}");

            let mut streamed = FastSha256::new();
            for chunk in data.chunks(13) {
                streamed.update(chunk);
            }
            assert_eq!(streamed.finalize(), expected, "stream mismatch at len={len}");
        }
    }
}
