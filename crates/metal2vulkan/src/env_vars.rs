//! The operational `METAL2VULKAN_*` variables: a typed accessor of each, and the text the
//! `metal2vulkan` binary's `--help` lists them by ([`HELP`]). Paths retain their raw `OsString`.
//! Accessors read the environment when called. No variable here changes what the library compiles.
//!
//! The test suites read variables of their own, `METAL2VULKAN_TEST_*`, which change nothing the
//! library or the binary does and are not in [`HELP`]. One sets a mode a reader of a run's
//! output must see: `METAL2VULKAN_TEST_UNVALIDATED=1` runs `metal2vulkan-runtime`'s device tests
//! without the Khronos validation layer, on a machine that has none, and each test process says so
//! on its standard error (docs/VALIDATION.md).

use std::ffi::OsString;

/// The variables, as `--help` lists them.
pub const HELP: &str = "\
environment variables:\n\
\x20 METAL2VULKAN_REPRO_DIR           base directory for FALLBACK repro bundles: the input, the \
device file, the request's options and descriptor files, repro.sh and failure.txt, in a \
directory named by its content, which replays the failure with this binary; the binary writes \
one for each failure after it read its inputs [default: $TMPDIR/metal2vulkan-repros]\n\
\x20 METAL2VULKAN_<TOOL>              absolute per-tool override (for example \
METAL2VULKAN_LLVM_AS or METAL2VULKAN_SPIRV_VAL) [default: PATH search]\n";

/// The base directory for the binary's FALLBACK repro bundles, as set; the binary writes
/// under `$TMPDIR/metal2vulkan-repros` where unset. It writes files, and changes no translation
/// and no answer.
pub fn repro_dir() -> Option<OsString> {
    std::env::var_os("METAL2VULKAN_REPRO_DIR")
}

/// Optional path override for an external tool `cmd` (`llvm-as`, `spirv-val`, …), read from
/// `METAL2VULKAN_<CMD>` (uppercased, `-`→`_`). A dynamic family — one var per tool the binary or
/// the crate's test support runs — documented in [`HELP`] as a single `METAL2VULKAN_<TOOL>`
/// row rather than one for each tool. Absent → the binary searches `PATH`, and the test
/// support searches the known LLVM install directories, then `PATH`.
pub fn tool_path_override(cmd: &str) -> Option<OsString> {
    std::env::var_os(format!(
        "METAL2VULKAN_{}",
        cmd.replace('-', "_").to_ascii_uppercase()
    ))
}
