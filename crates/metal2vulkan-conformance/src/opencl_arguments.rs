//! A dispatch of a pipeline of OpenCL mode (`openCLModeEnabled`, Apple SPI), its arguments stated
//! by the kernel's own list: a side binds each as its own reflection says.
//!
//! Metal's reflection and the runtime's part here, which is an accepted difference
//! (`docs/ACCEPTED-DIFFERENCES.md`): of a kernel of 26 or more buffer-indexed arguments Metal's
//! pipeline takes one argument buffer of every pointer and one structure of every value, where the
//! runtime's takes each at its own index. No program can tell but by the reflection, so what a case
//! compares is what the kernel read and wrote, never where a side bound it. A kernel of fewer is
//! reflected alike.

use crate::case::{Answer, Failure, Handle};

/// One argument of the kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenClArgument {
    /// A `__global` pointer, to a buffer of these bytes.
    Pointer(Vec<u8>),
    /// An argument passed by value, of these bytes.
    Value(Vec<u8>),
    /// A `__local` pointer, to this many bytes of threadgroup memory.
    Local(u32),
    /// An image: a texture the case made.
    Image(Handle),
    /// A `sampler_t`: a sampler state the case made.
    Sampler(Handle),
}

/// What a kernel's argument is bound as. Each kind has indices of its own, in the kernel's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenClSlot {
    Buffer,
    Threadgroup,
    Texture,
    Sampler,
}

impl OpenClArgument {
    /// What the argument is bound as.
    pub const fn slot(&self) -> OpenClSlot {
        match self {
            Self::Pointer(_) | Self::Value(_) => OpenClSlot::Buffer,
            Self::Local(_) => OpenClSlot::Threadgroup,
            Self::Image(_) => OpenClSlot::Texture,
            Self::Sampler(_) => OpenClSlot::Sampler,
        }
    }

    /// What the argument fingerprints as: its kind, and everything it states but a handle.
    pub fn words(&self) -> Vec<u8> {
        let (kind, bytes) = match self {
            Self::Pointer(bytes) => (0, bytes.clone()),
            Self::Value(bytes) => (1, bytes.clone()),
            Self::Local(length) => (2, length.to_le_bytes().to_vec()),
            Self::Image(_) => (3, Vec::new()),
            Self::Sampler(_) => (4, Vec::new()),
        };
        let mut words = vec![kind];
        words.extend((bytes.len() as u32).to_le_bytes());
        words.extend(bytes);
        words
    }
}

/// The buffer indices OpenCL mode's own three arguments take, ahead of the kernel's: the dispatch's
/// offset and dimensions, `printf`'s buffer and the images' formats.
pub const HIDDEN_BUFFERS: u32 = 3;

/// The index each of `arguments` is bound at, `bindings` the slots a reflection names past the
/// hidden buffers: those of one kind go to its arguments in turn. Every argument has one, or it is a
/// failure.
pub fn placed(
    arguments: &[OpenClArgument],
    bindings: impl Iterator<Item = (OpenClSlot, u32)>,
) -> Answer<Vec<u32>> {
    let mut found: Vec<(OpenClSlot, u32)> = bindings.collect();
    found.sort_by_key(|&(_, index)| index);
    let mut places = Vec::new();
    for argument in arguments {
        match found.iter().position(|&(slot, _)| slot == argument.slot()) {
            Some(at) => places.push(found.remove(at).1),
            None => break,
        }
    }
    match places.len() == arguments.len() && found.is_empty() {
        true => Ok(places),
        false => Err(Failure::named(
            "UnplacedArguments",
            format!("{} of {}", places.len(), arguments.len()),
        )),
    }
}

/// An `NDRange`: its work-items, the work-group's, the offset `get_global_offset` answers and the
/// dimensions `get_work_dim` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenClRange {
    pub threads: [u32; 3],
    pub group: [u32; 3],
    pub offset: [u32; 3],
    pub dimensions: u32,
}

impl OpenClRange {
    /// `threads` work-items of one dimension in one work-group.
    pub const fn line(threads: u32) -> Self {
        Self::new([threads, 1, 1], [threads, 1, 1], 1)
    }

    /// `threads` work-items of `dimensions` dimensions in work-groups of `group`, at offset 0.
    pub const fn new(threads: [u32; 3], group: [u32; 3], dimensions: u32) -> Self {
        Self {
            threads,
            group,
            offset: [0; 3],
            dimensions,
        }
    }

    /// The same range from `offset`.
    #[must_use]
    pub const fn at(mut self, offset: [u32; 3]) -> Self {
        self.offset = offset;
        self
    }

    /// The first hidden buffer's words: `get_global_offset(0..3)`, then `get_work_dim()`.
    pub const fn offset_and_dimensions(&self) -> [u32; 4] {
        let [x, y, z] = self.offset;
        [x, y, z, self.dimensions]
    }

    /// The words the range fingerprints as.
    pub fn words(&self) -> Vec<u8> {
        (self.threads.iter().chain(&self.group))
            .chain(&self.offset_and_dimensions())
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }
}

/// One dispatch.
#[derive(Clone, Copy, Debug)]
pub struct OpenClDispatch<'a> {
    /// The kernel's entry function, `__entry_<name>`.
    pub entry: &'a str,
    /// Its arguments, in the kernel's order.
    pub arguments: &'a [OpenClArgument],
    pub range: OpenClRange,
    /// The third hidden buffer's words: the channel data type and the channel order of the image
    /// at texture index 0, then of the next.
    pub formats: &'a [u32],
}

/// The words of `bytes`, little-endian.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}
