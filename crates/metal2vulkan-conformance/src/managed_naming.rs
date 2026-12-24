//! Which commit takes a Managed buffer's named range to the GPU, on a device that keeps two copies
//! of it, and what a reader that names the buffer to no encoder sees on one that keeps one.
//!
//! `MTLBuffer.h` has a write into a Managed buffer's `contents` make the range "undefined for any
//! accesses by the GPU" until a `didModifyRange:` "followed by a commit of the MTLCommandBuffer that
//! will access the buffer". What a discrete Mac GPU answers beyond that is measured: one sequence
//! a row, each the same up to its reader.
//!
//! 1. A Managed buffer of [`LENGTH`] bytes, [`Content::Synced`] written, named and taken by a
//!    committed blit that copies it, waited for.
//! 2. [`Content::Named`] written and named; a command buffer whose one blit fills another buffer
//!    is committed and waited for.
//! 3. The row's reader ([`Way`]) is encoded into a command buffer, [`Content::Later`] is written
//!    with no second name, and that command buffer is committed and waited for.
//!
//! The reader answers what it read ([`Way::reads`]), so the row's site is which of the three
//! contents it saw ([`Read`]). On an AMD Radeon Pro 5300M under macOS 26.7.1, 8 rounds each, the
//! readers that name the buffer (a compute slot, `useResource:`, a vertex slot with a draw, a blit
//! copy's source) read [`Content::Later`]: the range is taken at the first commit whose encoders
//! name the buffer, with its bytes as of that commit, and the commit of step 2 took nothing. A
//! reader that reaches the buffer through its address alone reads [`Content::Synced`], the bytes
//! the GPU's copy last took. An Intel UHD Graphics 630, which keeps one copy, read
//! [`Content::Later`] everywhere.

/// The bytes of the Managed buffer: 16 `float4` colours.
pub const LENGTH: usize = 256;

/// The `float4` elements the buffer holds.
pub const ELEMENTS: usize = LENGTH / 16;

/// The side of the render row's target, in texels.
pub const TARGET_SIDE: u32 = 4;

/// The three contents the sequence writes, each [`LENGTH`] bytes of one colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// Written, named and taken first: opaque red.
    Synced,
    /// Written and named after it, before a commit that does not name the buffer: opaque green.
    Named,
    /// Written after the reader is encoded, with no second name: opaque blue.
    Later,
}

impl Content {
    /// The contents in the order the sequence writes them.
    pub const ALL: [Content; 3] = [Content::Synced, Content::Named, Content::Later];

    /// The colour every element holds.
    pub const fn color(self) -> [f32; 4] {
        match self {
            Content::Synced => [1.0, 0.0, 0.0, 1.0],
            Content::Named => [0.0, 1.0, 0.0, 1.0],
            Content::Later => [0.0, 0.0, 1.0, 1.0],
        }
    }

    /// The buffer's bytes.
    pub fn bytes(self) -> Vec<u8> {
        let element: Vec<u8> = self.color().iter().flat_map(|c| c.to_le_bytes()).collect();
        element.repeat(ELEMENTS)
    }

    /// The word the row's site holds where the reader read this content.
    pub const fn word(self) -> &'static str {
        match self {
            Content::Synced => "the bytes the GPU's copy last took",
            Content::Named => "the bytes as the range was named",
            Content::Later => "the bytes as of the reader's commit",
        }
    }
}

/// The reader of a row: how its command buffer reaches the Managed buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// `scale_and_offset` (`examples/runtime_examples`) with the buffer at its slot 0, scale 1:
    /// its output is each element's word plus its index.
    ComputeSlot,
    /// `ab_address` (`ab_pointers`), the buffer's `gpuAddress` in a constant buffer at slot 0, the
    /// buffer declared by `useResource:usage:` read: its output is the buffer's words.
    Declared,
    /// `ab_address` as [`Way::Declared`], the buffer named to no encoder, on a device that keeps
    /// two copies of the buffer.
    Address,
    /// [`Way::Address`]'s reader on a device that keeps one copy of the buffer.
    AddressOneCopy,
    /// `colored_vertex` and `colored_fragment` (`examples/runtime_examples`) with the buffer as
    /// the colours at vertex slot 1, a triangle over the whole [`TARGET_SIDE`] square target
    /// drawn: its target's texels, copied out by a blit.
    VertexSlot,
    /// A blit copy of the buffer's [`LENGTH`] bytes into a Shared buffer.
    BlitSource,
}

impl Way {
    /// The word a row's name and inputs carry.
    pub const fn name(self) -> &'static str {
        match self {
            Way::ComputeSlot => "compute-slot",
            Way::Declared => "declared",
            Way::Address => "address",
            Way::AddressOneCopy => "address-one-copy",
            Way::VertexSlot => "vertex-slot",
            Way::BlitSource => "blit-source",
        }
    }

    /// What the reader answers where the buffer holds `content`.
    pub fn reads(self, content: Content) -> Vec<u8> {
        match self {
            Way::ComputeSlot => {
                let bytes = content.bytes();
                let (words, _) = bytes.as_chunks::<4>();
                let floats = (words.iter().enumerate())
                    .map(|(index, word)| f32::from_le_bytes(*word) + index as f32);
                floats.flat_map(f32::to_le_bytes).collect()
            }
            Way::Declared | Way::Address | Way::AddressOneCopy | Way::BlitSource => content.bytes(),
            Way::VertexSlot => {
                let texel = content.color().map(|c| (c * 255.0) as u8);
                texel.repeat((TARGET_SIDE * TARGET_SIDE) as usize)
            }
        }
    }

    /// Which content `read` is, where it is one.
    pub fn read(self, read: &[u8]) -> Read {
        match Content::ALL.into_iter().find(|&c| self.reads(c) == read) {
            Some(content) => Read::Content(content),
            None => Read::Other,
        }
    }
}

/// What a row's reader read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// One of the three contents.
    Content(Content),
    /// None of them.
    Other,
}

impl Read {
    /// The word the row's site holds.
    pub const fn word(self) -> &'static str {
        match self {
            Read::Content(content) => content.word(),
            Read::Other => "none of the three contents",
        }
    }
}

/// The libraries a row's reader is made of, as the side made them.
#[derive(Clone, Copy, Debug)]
pub struct Libraries {
    /// `examples/runtime_examples`: `scale_and_offset`, `colored_vertex`, `colored_fragment`.
    pub examples: crate::case::Handle,
    /// `ab_pointers`: `ab_address`.
    pub pointers: crate::case::Handle,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every reader tells the three contents apart.
    #[test]
    fn every_reader_tells_the_contents_apart() {
        for way in [
            Way::ComputeSlot,
            Way::Declared,
            Way::Address,
            Way::AddressOneCopy,
            Way::VertexSlot,
            Way::BlitSource,
        ] {
            for content in Content::ALL {
                assert_eq!(way.read(&way.reads(content)), Read::Content(content));
            }
            assert_eq!(way.read(&[]), Read::Other, "{way:?}");
        }
    }
}
