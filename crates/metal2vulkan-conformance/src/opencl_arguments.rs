//! A dispatch of a pipeline of OpenCL mode (`openCLModeEnabled`, Apple SPI), its arguments stated
//! by the kernel's own list: a side binds each as its own reflection says.
//!
//! Metal's reflection and the runtime's part here, which is an accepted difference
//! (`docs/API.md` section 10): of a kernel of 26 or more buffer-indexed arguments Metal's pipeline
//! takes one argument buffer of every pointer and one structure of every value, where the
//! runtime's takes each at its own index. No program can tell but by the reflection, so what a case
//! compares is what the kernel read and wrote, never where a side bound it.

/// One buffer-indexed argument of the kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenClArgument {
    /// A `__global` pointer, to a buffer of these bytes.
    Pointer(Vec<u8>),
    /// An argument passed by value, of these bytes.
    Value(Vec<u8>),
}

/// The buffer indices OpenCL mode's own three arguments take, ahead of the kernel's: the dispatch's
/// offset and dimensions, `printf`'s buffer and the images' formats.
pub const HIDDEN_BUFFERS: u32 = 3;

/// The words of the first hidden buffer for a dispatch of one dimension at offset 0:
/// `get_global_offset(0..3)`, then `get_work_dim()`.
pub const OFFSET_AND_DIMENSIONS: [u32; 4] = [0, 0, 0, 1];

/// One dispatch of `threads` threads in one threadgroup.
#[derive(Clone, Copy, Debug)]
pub struct OpenClDispatch<'a> {
    /// The kernel's entry function, `__entry_<name>`.
    pub entry: &'a str,
    /// Its buffer-indexed arguments, in the kernel's order.
    pub arguments: &'a [OpenClArgument],
    pub threads: u32,
}

/// The words of `bytes`, little-endian.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}
