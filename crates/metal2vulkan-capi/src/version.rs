//! Which library is loaded.

use std::ffi::{c_char, CStr};

use translator::cache;

/// This crate's version as C reads it, which names the package's too.
const VERSION: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(version) => version,
        Err(_) => panic!("a version holds no NUL"),
    };

/// One number of a version, `text` from `at` to the next dot.
const fn part(text: &str) -> u32 {
    let (bytes, mut at, mut value) = (text.as_bytes(), 0, 0);
    while at < bytes.len() {
        value = value * 10 + (bytes[at] - b'0') as u32;
        at += 1;
    }
    value
}

/// The version of the library that is loaded, `(major << 22) | (minor << 12) | patch`, as Vulkan
/// packs one. Compare it with `M2V_VERSION`, the header's: the library serves a program built with
/// the same major and minor number whose patch is not above its own.
#[no_mangle]
pub extern "C" fn m2v_version() -> u32 {
    (part(env!("CARGO_PKG_VERSION_MAJOR")) << 22)
        | (part(env!("CARGO_PKG_VERSION_MINOR")) << 12)
        | part(env!("CARGO_PKG_VERSION_PATCH"))
}

/// [`m2v_version`] in words, NUL-terminated, for as long as the library is loaded.
#[no_mangle]
pub extern "C" fn m2v_version_string() -> *const c_char {
    VERSION.as_ptr()
}

/// The version of what the translator writes: a pipeline translated again under another number may
/// differ. Every key of an artifact holds it.
///
/// Rust: `cache::SEMANTICS_VERSION`
#[no_mangle]
pub extern "C" fn m2v_semantics_version() -> u32 {
    cache::SEMANTICS_VERSION
}

/// The version of an artifact's bytes. One of another version is refused, and compiled again.
///
/// Rust: `cache::ARTIFACT_FORMAT_VERSION`
#[no_mangle]
pub extern "C" fn m2v_artifact_format_version() -> u32 {
    cache::ARTIFACT_FORMAT_VERSION
}
