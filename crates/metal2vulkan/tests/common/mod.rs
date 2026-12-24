//! Support shared by the integration tests, which reach the crate only through its public paths:
//! they take `llvm-as` from the dev-tools crate (`devtools/`).

use metal2vulkan_devtools::llvm_assemble_text;

/// The bitcode `llvm-as` assembles from `text`. The text goes in on standard input, so the bitcode
/// does not depend on where a text lies, and the tool resolves as the crate's own test helpers
/// resolve it: `METAL2VULKAN_LLVM_AS`, then the Homebrew LLVM prefixes, then `PATH`. A rejection
/// fails the test, naming `what`.
pub fn llvm_as(text: &str) -> Vec<u8> {
    llvm_assemble_text(text)
}
