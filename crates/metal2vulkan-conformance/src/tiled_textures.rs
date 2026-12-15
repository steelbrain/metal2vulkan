//! Textures of a buffer's tiled form (`newTiledTextureWithDescriptor:offset:bytesPerRow:`, a method
//! of `MTLBuffer` not in Metal's public headers): when the texture takes the buffer's bytes, what
//! reaches it after, and over which buffers it is made. One sequence a row ([`Row`]).
//!
//! Every row's buffer is [`LENGTH`] bytes, written whole with [`Content::A`] before the make, and
//! its texture a [`WIDTH`] by [`HEIGHT`] `BGRA8Unorm` texture of one level, shader-read, whose rows
//! lie [`ROW`] bytes apart from the buffer's start, made with a Managed descriptor (the mode
//! Metal's validation layer asks of the form). A row that writes the texture by a kernel adds
//! shader-write usage, and one that renders into it render-target usage. A row of more levels
//! ([`Row::levels`]) makes them over a buffer of [`LEVELS_LENGTH`] bytes.
//!
//! - A **use** is a blit of the whole texture into a Shared buffer, in a command buffer of its
//!   own, committed and waited for, unless the row says otherwise; it answers which content the
//!   texture holds ([`Seen`]). The first use is the texture's first use by the GPU.
//! - A **write** of a content is the CPU's write over the whole buffer through its contents, with
//!   no call; the row names a call where it makes one (`didModifyData`, a method of Metal's
//!   texture that is not in its public headers either).
//! - **The buffer** is its bytes as the CPU reads them; **getBytes** the texture's `getBytes:` of
//!   the whole level.
//!
//! A row of more levels reads every level at each use, the blits of the levels in one command
//! buffer, and getBytes of every level ([`Stage`]); a level holds a content where every texel is
//! that content's texel.
//!
//! The rows are the probe `linear_texture_pitches.m`'s, in the conformance crate's `probes/`,
//! groups `tiledmake`, `tiledx`, `tiledtake`, `tiledorder`, `tiledmanaged` and `tiledlevels`,
//! whose header says what an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 answered under
//! macOS 26.7.1: every row but [`Row::OverManagedTwoCopies`] and [`Row::OverManagedOneCopy`] the
//! same on both, in two shapes (a `BGRA8Unorm` texture at the aligned row and an `A8Unorm` one at a
//! row of 96 bytes), read by a kernel's `sample()` and by a blit alike (the rows of more levels by
//! a blit).

/// The texture's width and height, in texels.
pub const WIDTH: u32 = 24;
pub const HEIGHT: u32 = 8;

/// The bytes between the starts of two of the texture's rows in the buffer: 256, the two devices'
/// `minimumLinearTextureAlignmentForPixelFormat:` for `BGRA8Unorm` (the probe's `align`).
pub const ROW: u64 = 256;

/// The buffer's bytes: the texture's rows.
pub const LENGTH: u64 = ROW * HEIGHT as u64;

/// The buffer's bytes in a row of more levels ([`Row::levels`]): the probe's, 16 KiB, as Metal's
/// getBytes of a level past the first reads the buffer at a place the probe does not measure.
pub const LEVELS_LENGTH: u64 = 16384;

/// The bytes of the texture's texels, packed, as a use reads them.
pub const TEXELS: usize = (WIDTH * HEIGHT * 4) as usize;

/// The most levels a row's texture has.
pub const MAX_LEVELS: u32 = 3;

/// Where a row of more levels sees every level, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The first use, after B written with no call before any use.
    FirstUse,
    /// A use after C written with no call.
    AfterAWrite,
    /// A use after `didModifyData`.
    AfterDidModifyData,
    /// getBytes, after A written with no call.
    GetBytes,
}

impl Stage {
    /// Every stage, in the order the row reaches them.
    pub const ALL: [Stage; 4] = [
        Stage::FirstUse,
        Stage::AfterAWrite,
        Stage::AfterDidModifyData,
        Stage::GetBytes,
    ];

    /// The site of `level` at this stage.
    pub const fn site(self, level: u32) -> &'static str {
        const SITES: [[&str; MAX_LEVELS as usize]; 4] = [
            [
                "first-use-level-0",
                "first-use-level-1",
                "first-use-level-2",
            ],
            [
                "after-a-write-level-0",
                "after-a-write-level-1",
                "after-a-write-level-2",
            ],
            [
                "after-did-modify-data-level-0",
                "after-did-modify-data-level-1",
                "after-did-modify-data-level-2",
            ],
            [
                "get-bytes-level-0",
                "get-bytes-level-1",
                "get-bytes-level-2",
            ],
        ];
        SITES[self as usize][level as usize]
    }
}

/// What the buffer or the texture holds: one `BGRA8Unorm` texel over every byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// In the buffer before the make.
    A,
    /// Written after it, by the CPU or by a blit into the buffer.
    B,
    /// Written later still.
    C,
    /// A blit's write into the texture, from a buffer holding it.
    G,
    /// A kernel's write into the texture: `invert_texels` of a texture holding
    /// [`Content::K_SOURCE`].
    K,
    /// A render pass's write into the texture: its clear colour, [`Content::R_CLEAR`].
    R,
}

impl Content {
    /// Every content, in the order a word is looked for.
    pub const ALL: [Content; 6] = [
        Content::A,
        Content::B,
        Content::C,
        Content::G,
        Content::K,
        Content::R,
    ];

    /// The texel `invert_texels` inverts into [`Content::K`]: each colour channel 0 or 1, so the
    /// inversion is exact on every device.
    pub const K_SOURCE: [u8; 4] = [0x00, 0xff, 0x00, 0xff];

    /// The clear colour of the render pass that writes [`Content::R`], red, green, blue and alpha:
    /// each 0 or 1, so the conversion to the texel is exact on every device.
    pub const R_CLEAR: [f64; 4] = [0.0, 1.0, 0.0, 1.0];

    /// Its texel's bytes, blue, green, red and alpha.
    pub const fn texel(self) -> [u8; 4] {
        match self {
            Content::A => [0x11, 0x22, 0x33, 0xff],
            Content::B => [0x44, 0x55, 0x66, 0xff],
            Content::C => [0x77, 0x88, 0x99, 0xff],
            Content::G => [0xaa, 0xbb, 0xcc, 0xff],
            Content::K => [0xff, 0x00, 0xff, 0xff],
            Content::R => [0x00, 0xff, 0x00, 0xff],
        }
    }

    /// `length` bytes of its texel.
    pub fn bytes(self, length: usize) -> Vec<u8> {
        self.texel().repeat(length / 4)
    }

    /// The word a site holds where it is seen.
    pub const fn word(self) -> &'static str {
        match self {
            Content::A => "A",
            Content::B => "B",
            Content::C => "C",
            Content::G => "G",
            Content::K => "K",
            Content::R => "R",
        }
    }

    /// Which content `bytes` hold whole, where they hold one.
    pub fn of(bytes: &[u8]) -> Option<Content> {
        let whole = |content: Content| {
            let (texels, rest) = bytes.as_chunks::<4>();
            !texels.is_empty() && rest.is_empty() && texels.iter().all(|t| *t == content.texel())
        };
        Content::ALL.into_iter().find(|&content| whole(content))
    }
}

/// What a site of a row holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seen {
    /// The texture, the buffer or getBytes holds one content whole.
    Holds(Content),
    /// None of the contents whole.
    Other,
    /// The make answered a texture of this storage mode, Metal's name for it.
    Made(&'static str),
    /// The make answered nil.
    Nil,
}

impl Seen {
    /// What `bytes` hold.
    pub fn of(bytes: &[u8]) -> Seen {
        Content::of(bytes).map_or(Seen::Other, Seen::Holds)
    }

    /// The word the site holds.
    pub fn word(&self) -> String {
        match self {
            Seen::Holds(content) => content.word().to_owned(),
            Seen::Other => "none of the contents".to_owned(),
            Seen::Made(mode) => format!("made, storage mode {mode}"),
            Seen::Nil => "nil".to_owned(),
        }
    }
}

/// One sequence of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    /// `tiledmake` and `tiled`: B written after the make, before any use; the first use; C
    /// written; a use; `didModifyData`; a use.
    Take,
    /// `o_a_same`: one command buffer, a blit of B from a Shared buffer into the buffer and then
    /// the first use; the buffer; a later use.
    BlitInTheFirstUse,
    /// `o_a_apart`: the blit of B in a command buffer of its own committed before the first
    /// use's; a later use.
    BlitBeforeTheFirstUse,
    /// `o_b_encfirst`: the first use; a use encoded, then C written and `didModifyData`, then its
    /// commit; a later use.
    EncodedBeforeTheCall,
    /// `o_b_callfirst`: the first use; C written and `didModifyData`, then a use encoded and
    /// committed; a later use.
    CallBeforeTheEncoding,
    /// `o_c_midwait`: one command buffer, a blit of B into the buffer, a wait on a shared event
    /// and the first use, committed; 200 ms later the buffer, then C written and the event
    /// signalled; the use; a later use.
    WaitAfterABlit,
    /// `o_c_waitfirst`: as [`Row::WaitAfterABlit`] with the wait first, then the blit of B and the
    /// first use; the buffer after the use too.
    WaitBeforeABlit,
    /// `p4blit`: the first use; G written into the texture by a blit from a Shared buffer, waited
    /// for; the buffer; a use; `didModifyData`; a use; the buffer.
    BlitWrite,
    /// `p4kernel`: as [`Row::BlitWrite`] with K written by a kernel, usage shader-write added.
    KernelWrite,
    /// `p8rt` and `q2rtfirst`: as [`Row::BlitWrite`] with R written by a render pass that clears
    /// the texture, usage render-target added.
    RenderWrite,
    /// `p5before`: getBytes before any use.
    GetBytesBeforeTheFirstUse,
    /// `p5after`: the first use; B written; getBytes; a use.
    GetBytesAfterTheFirstUse,
    /// `tiledmanaged` and `q1priv`: the make over a Shared buffer with a Managed, a Shared and a
    /// Private descriptor.
    OverShared,
    /// `tiledpriv`: the make over a Private buffer with a Managed and a Private descriptor.
    OverPrivate,
    /// `tiledmanaged` on the 5300M, which keeps two copies of a Managed buffer: the make over a
    /// Managed buffer with a Managed and a Shared descriptor.
    OverManagedTwoCopies,
    /// `tiledmanaged` on the UHD 630, which keeps one: as [`Row::OverManagedTwoCopies`].
    OverManagedOneCopy,
    /// `tiledlevels` `v2solid`: a texture of two levels; B written before any use; the first use;
    /// C written; a use; `didModifyData`; a use; A written; getBytes, each of every level
    /// ([`Stage`]).
    TwoLevels,
    /// `tiledlevels` `v3solid`: as [`Row::TwoLevels`] with three levels.
    ThreeLevels,
}

impl Row {
    /// Every row, in the order the family's cases are listed.
    pub const ALL: [Row; 18] = [
        Row::Take,
        Row::BlitInTheFirstUse,
        Row::BlitBeforeTheFirstUse,
        Row::EncodedBeforeTheCall,
        Row::CallBeforeTheEncoding,
        Row::WaitAfterABlit,
        Row::WaitBeforeABlit,
        Row::BlitWrite,
        Row::KernelWrite,
        Row::RenderWrite,
        Row::GetBytesBeforeTheFirstUse,
        Row::GetBytesAfterTheFirstUse,
        Row::OverShared,
        Row::OverPrivate,
        Row::OverManagedTwoCopies,
        Row::OverManagedOneCopy,
        Row::TwoLevels,
        Row::ThreeLevels,
    ];

    /// Whether the row writes the texture by a kernel, `invert_texels` of the examples fixture.
    pub const fn kernel(self) -> bool {
        matches!(self, Row::KernelWrite)
    }

    /// The levels of the row's texture.
    pub const fn levels(self) -> u32 {
        match self {
            Row::TwoLevels => 2,
            Row::ThreeLevels => MAX_LEVELS,
            _ => 1,
        }
    }

    /// Each site the row emits after its sequence, and what both Intel devices' Metal answered
    /// there (the probe's header): its whole answer, in order.
    pub fn metal(self) -> Vec<(&'static str, Seen)> {
        use Content::{A, B, C, G, K, R};
        let holds = Seen::Holds;
        match self {
            Row::Take => vec![
                ("first-use", holds(B)),
                ("after-a-write", holds(B)),
                ("after-did-modify-data", holds(C)),
            ],
            Row::BlitInTheFirstUse => vec![
                ("first-use", holds(A)),
                ("buffer", holds(B)),
                ("later-use", holds(A)),
            ],
            Row::BlitBeforeTheFirstUse => vec![("first-use", holds(B)), ("later-use", holds(B))],
            Row::EncodedBeforeTheCall | Row::CallBeforeTheEncoding => vec![
                ("first-use", holds(A)),
                ("use", holds(C)),
                ("later-use", holds(C)),
            ],
            Row::WaitAfterABlit => vec![
                ("buffer-while-waiting", holds(B)),
                ("first-use", holds(C)),
                ("later-use", holds(C)),
            ],
            Row::WaitBeforeABlit => vec![
                ("buffer-while-waiting", holds(A)),
                ("first-use", holds(C)),
                ("buffer", holds(B)),
                ("later-use", holds(C)),
            ],
            Row::BlitWrite | Row::KernelWrite | Row::RenderWrite => {
                let written = match self {
                    Row::BlitWrite => G,
                    Row::KernelWrite => K,
                    _ => R,
                };
                vec![
                    ("first-use", holds(A)),
                    ("buffer-after-the-write", holds(A)),
                    ("use-after-the-write", holds(written)),
                    ("use-after-did-modify-data", holds(A)),
                    ("buffer", holds(A)),
                ]
            }
            Row::GetBytesBeforeTheFirstUse => vec![("get-bytes", holds(A))],
            Row::GetBytesAfterTheFirstUse => vec![
                ("first-use", holds(A)),
                ("get-bytes", holds(B)),
                ("use", holds(A)),
            ],
            Row::OverShared => vec![
                ("managed-descriptor", Seen::Made("Shared")),
                ("shared-descriptor", Seen::Made("Shared")),
                ("private-descriptor", Seen::Made("Shared")),
            ],
            Row::OverPrivate => vec![
                ("managed-descriptor", Seen::Nil),
                ("private-descriptor", Seen::Nil),
            ],
            Row::OverManagedTwoCopies => vec![
                ("managed-descriptor", Seen::Nil),
                ("shared-descriptor", Seen::Nil),
            ],
            Row::OverManagedOneCopy => vec![
                ("managed-descriptor", Seen::Made("Managed")),
                ("shared-descriptor", Seen::Made("Managed")),
            ],
            Row::TwoLevels | Row::ThreeLevels => {
                let mut seen = Vec::new();
                for stage in Stage::ALL {
                    for level in 0..self.levels() {
                        let content = match (stage, level) {
                            (Stage::FirstUse | Stage::AfterAWrite, _) => B,
                            (Stage::AfterDidModifyData, _) => C,
                            (Stage::GetBytes, _) => A,
                        };
                        seen.push((stage.site(level), holds(content)));
                    }
                }
                seen
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every content's texel is told apart from every other's, and a buffer of one is read as it.
    #[test]
    fn every_content_is_read_as_itself() {
        for content in Content::ALL {
            assert_eq!(Content::of(&content.bytes(TEXELS)), Some(content));
        }
        let mut mixed = Content::A.bytes(TEXELS);
        mixed[..4].copy_from_slice(&Content::B.texel());
        assert_eq!(Seen::of(&mixed), Seen::Other);
        assert_eq!(Seen::of(&[]), Seen::Other);
    }

    /// Every row states a site at most once.
    #[test]
    fn every_row_states_each_site_once() {
        for row in Row::ALL {
            let mut sites: Vec<&str> = row.metal().iter().map(|(site, _)| *site).collect();
            let all = sites.len();
            sites.sort_unstable();
            sites.dedup();
            assert_eq!(sites.len(), all, "{row:?}");
        }
    }
}
