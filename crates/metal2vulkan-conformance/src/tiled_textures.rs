//! Textures of a buffer's tiled form (`newTiledTextureWithDescriptor:offset:bytesPerRow:`, a method
//! of `MTLBuffer` not in Metal's public headers): when the texture takes the buffer's bytes, what
//! reaches it after, and over which buffers it is made. One sequence a row ([`Row`]).
//!
//! Every row's buffer is [`LENGTH`] bytes, written whole with [`Content::A`] before the make, and
//! its texture a [`WIDTH`] by [`HEIGHT`] `BGRA8Unorm` texture of one level, shader-read, whose rows
//! lie [`ROW`] bytes apart from the buffer's start, made with a Managed descriptor (the mode
//! Metal's validation layer asks of the form). A row that writes the texture by a kernel adds
//! shader-write usage, and one that renders into it render-target usage. A row of more levels
//! ([`Row::levels`]) makes them over a buffer of [`LEVELS_LENGTH`] bytes, and a row of the
//! levels Metal leaves to the GPU ([`Row::patterned`]) in its own format
//! ([`Row::pixel_format`]), its contents patterns ([`Content::pattern`]).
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
//! that content's texel. A patterned row's level 0 holds a content where it is that content's
//! pattern laid at the row, and a level past the first is named by how it is made from the level
//! above it ([`Row::seen`]).
//!
//! The rows are the probe `linear_texture_pitches.m`'s, in the conformance crate's `probes/`,
//! groups `tiledmake`, `tiledx`, `tiledtake`, `tiledorder`, `tiledmanaged`, `tiledlevels` and
//! `tiledint`,
//! whose header says what an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 answered under
//! macOS 26.7.1: every row but [`Row::OverManagedTwoCopies`] and [`Row::OverManagedOneCopy`] the
//! same on both, in two shapes (a `BGRA8Unorm` texture at the aligned row and an `A8Unorm` one at a
//! row of 96 bytes), read by a kernel's `sample()` and by a blit alike (the rows of more levels by
//! a blit). The patterned rows are `tiledint`'s, one format each, at three levels: the integer
//! rows' answer is one device's each, as the two devices' differ, and the shared-exponent row's
//! the 5300M's ([`Row::SharedExponentLevels`]).

use metal2vulkan::metal::PixelFormat;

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

/// The bytes of a texel in every row's format.
pub const TEXEL: usize = 4;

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

    /// The probe's tag of the content, which its pattern's every byte holds in its top three
    /// bits.
    const fn tag(self) -> u32 {
        match self {
            Content::A => 1,
            Content::B => 2,
            Content::C => 3,
            Content::G => 5,
            Content::K => 6,
            Content::R => 7,
        }
    }

    /// The byte at buffer offset `offset` of its pattern in `format`: the probe's `int_byte`, the
    /// tag in the top three bits over five bits of a hash of the offset, and in `RGB9E5Float` each
    /// word's top byte a shared exponent of 12 to 19 over those three bits, so every word is an
    /// ordinary value (a mantissa times 2^-12 to 2^-5).
    pub fn pattern_byte(self, format: PixelFormat, offset: u32) -> u8 {
        let byte = ((self.tag() << 5) | (mix(offset) & 0x1f)) as u8;
        if format == PixelFormat::RGB9E5Float && offset % 4 == 3 {
            let exponent = 12 + ((mix(offset + self.tag() * 0x10_0000) >> 8) & 7);
            return ((exponent << 3) as u8) | (byte & 7);
        }
        byte
    }

    /// `length` bytes of its pattern in `format`, from the buffer's start.
    pub fn pattern(self, format: PixelFormat, length: usize) -> Vec<u8> {
        (0..length as u32)
            .map(|offset| self.pattern_byte(format, offset))
            .collect()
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

/// The probe's hash of a buffer offset, which its patterns take their low bits from.
const fn mix(mut i: u32) -> u32 {
    i ^= i >> 16;
    i = i.wrapping_mul(0x7feb_352d);
    i ^= i >> 15;
    i = i.wrapping_mul(0x846c_a68b);
    i ^= i >> 16;
    i
}

/// A texel of the 2x2 of the level above a texel of a level past the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    /// Every corner, in the order a level is looked for.
    pub const ALL: [Corner; 4] = [
        Corner::TopLeft,
        Corner::TopRight,
        Corner::BottomLeft,
        Corner::BottomRight,
    ];

    /// Its column and row in the 2x2.
    const fn at(self) -> (usize, usize) {
        match self {
            Corner::TopLeft => (0, 0),
            Corner::TopRight => (1, 0),
            Corner::BottomLeft => (0, 1),
            Corner::BottomRight => (1, 1),
        }
    }

    /// Its name.
    pub const fn word(self) -> &'static str {
        match self {
            Corner::TopLeft => "top-left",
            Corner::TopRight => "top-right",
            Corner::BottomLeft => "bottom-left",
            Corner::BottomRight => "bottom-right",
        }
    }
}

/// What a site of a row holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seen {
    /// The texture, the buffer or getBytes holds one content whole: in a patterned row, that
    /// content's pattern laid at the row.
    Holds(Content),
    /// A level past the first of a patterned row: each texel the one at `Corner` of the 2x2 of
    /// the level above it, down from the content at level 0.
    Picked(Content, Corner),
    /// A level past the first of a patterned `RGBA8Uint` row: each component the mean of the 2x2
    /// of the level above it, rounded half up, down from the content at level 0.
    Means(Content),
    /// A level past the first of a patterned row, no form above: each texel one of the four of
    /// the 2x2 of the level above it as read, and how many are each corner's, in
    /// [`Corner::ALL`]'s order (a texel two corners hold counted at the first).
    Picks([usize; 4]),
    /// Every byte zero.
    Zero,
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
            Seen::Picked(content, corner) => format!(
                "{}, each texel the {} one of the 2x2 of the level above",
                content.word(),
                corner.word()
            ),
            Seen::Means(content) => format!(
                "{}, each component the mean of the 2x2 of the level above, rounded half up",
                content.word()
            ),
            Seen::Picks(counts) => {
                let corners = (Corner::ALL.iter().zip(counts))
                    .map(|(corner, count)| format!("{} {count}", corner.word()))
                    .collect::<Vec<_>>();
                format!(
                    "each texel one of the four of the 2x2 of the level above as read: {}",
                    corners.join(", ")
                )
            }
            Seen::Zero => "zero".to_owned(),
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
    /// `tiledint` `l3` in `RGBA8Uint` on the 5300M: a texture of three levels; B written before
    /// any use; the first use; C written and `didModifyData`; a use, each of every level
    /// ([`Stage::FirstUse`], [`Stage::AfterDidModifyData`]).
    PickedIntegerLevels,
    /// The same on the UHD 630.
    MeanIntegerLevels,
    /// The same in `RGB9E5Float` on the 5300M. The UHD 630's levels past the first hold none of
    /// the probe's classes (within a colour's last mantissa place of the 2x2 mean, its
    /// deviation up to 2954), so no word states them and no row carries them.
    SharedExponentLevels,
}

impl Row {
    /// Every row, in the order the family's cases are listed.
    pub const ALL: [Row; 21] = [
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
        Row::PickedIntegerLevels,
        Row::MeanIntegerLevels,
        Row::SharedExponentLevels,
    ];

    /// Whether the row writes the texture by a kernel, `invert_texels` of the examples fixture.
    pub const fn kernel(self) -> bool {
        matches!(self, Row::KernelWrite)
    }

    /// The levels of the row's texture.
    pub const fn levels(self) -> u32 {
        match self {
            Row::TwoLevels => 2,
            Row::ThreeLevels
            | Row::PickedIntegerLevels
            | Row::MeanIntegerLevels
            | Row::SharedExponentLevels => MAX_LEVELS,
            _ => 1,
        }
    }

    /// Whether the row's contents are patterns ([`Content::pattern`]): the rows of the levels
    /// Metal leaves to the GPU, `tiledint`'s.
    pub const fn patterned(self) -> bool {
        matches!(
            self,
            Row::PickedIntegerLevels | Row::MeanIntegerLevels | Row::SharedExponentLevels
        )
    }

    /// The format of the row's texture.
    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            Row::PickedIntegerLevels | Row::MeanIntegerLevels => PixelFormat::RGBA8Uint,
            Row::SharedExponentLevels => PixelFormat::RGB9E5Float,
            _ => PixelFormat::BGRA8Unorm,
        }
    }

    /// The stages the row sees every level at, in order.
    pub fn stages(self) -> &'static [Stage] {
        match self.patterned() {
            true => &[Stage::FirstUse, Stage::AfterDidModifyData],
            false => &Stage::ALL,
        }
    }

    /// `length` bytes of `content` as the row writes it from the buffer's start.
    pub fn bytes(self, content: Content, length: usize) -> Vec<u8> {
        match self.patterned() {
            true => content.pattern(self.pixel_format(), length),
            false => content.bytes(length),
        }
    }

    /// What each of `levels`, the row's texture's levels from the first, read with their rows
    /// packed, holds: a content whole ([`Seen::of`]), or in a patterned row zero, a content's
    /// pattern at level 0 laid at the row, and past it the level made from each content's in one
    /// of the forms [`Seen`] names, else picks of the level above as read.
    pub fn seen(self, levels: &[Vec<u8>]) -> Vec<Seen> {
        (0..)
            .zip(levels)
            .map(|(level, bytes)| match level {
                0 => self.seen_level(0, bytes, None),
                _ => self.seen_level(level, bytes, Some(&levels[level as usize - 1])),
            })
            .collect()
    }

    /// What `bytes`, `level` of the texture, hold, the level above as read being `above`.
    fn seen_level(self, level: u32, bytes: &[u8], above: Option<&[u8]>) -> Seen {
        if !self.patterned() {
            return Seen::of(bytes);
        }
        if !bytes.is_empty() && bytes.iter().all(|&byte| byte == 0) {
            return Seen::Zero;
        }
        for content in [Content::A, Content::B, Content::C] {
            let top = self.level_zero(content);
            if level == 0 {
                if bytes == top {
                    return Seen::Holds(content);
                }
                continue;
            }
            for corner in Corner::ALL {
                let (x, y) = corner.at();
                if bytes == down(&top, level, |quad| *quad[y][x]) {
                    return Seen::Picked(content, corner);
                }
            }
            if self.pixel_format() == PixelFormat::RGBA8Uint && bytes == down(&top, level, mean) {
                return Seen::Means(content);
            }
        }
        let width = (WIDTH >> (level.max(1) - 1)) as usize;
        (above.and_then(|above| picks(above, width, bytes))).map_or(Seen::Other, Seen::Picks)
    }

    /// Level 0 of `content`'s pattern in the row's format laid at the row, its rows packed.
    fn level_zero(self, content: Content) -> Vec<u8> {
        let packed = WIDTH as usize * TEXEL;
        let laid = self.bytes(content, (ROW * u64::from(HEIGHT)) as usize);
        (laid.chunks(ROW as usize))
            .flat_map(|row| &row[..packed])
            .copied()
            .collect()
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
            Row::PickedIntegerLevels | Row::MeanIntegerLevels | Row::SharedExponentLevels => {
                let mut seen = Vec::new();
                for &stage in self.stages() {
                    let content = match stage {
                        Stage::FirstUse => B,
                        _ => C,
                    };
                    for level in 0..self.levels() {
                        let held = match (self, level) {
                            (_, 0) => holds(content),
                            (Row::PickedIntegerLevels, _) => {
                                Seen::Picked(content, Corner::BottomRight)
                            }
                            (Row::MeanIntegerLevels, _) => Seen::Means(content),
                            _ => Seen::Zero,
                        };
                        seen.push((stage.site(level), held));
                    }
                }
                seen
            }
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

/// Level `level` made down from `top`, a level 0 of [`WIDTH`] by [`HEIGHT`] texels with its rows
/// packed: each level's texel `texel` of the 2x2 of the level above under it, the 2x2 as rows of
/// texels.
fn down(top: &[u8], level: u32, texel: impl Fn([[&[u8; TEXEL]; 2]; 2]) -> [u8; TEXEL]) -> Vec<u8> {
    let mut above = top.to_vec();
    let mut width = WIDTH as usize;
    for _ in 0..level {
        let texels = above.as_chunks::<TEXEL>().0;
        let (half, rows) = (width / 2, texels.len() / width / 2);
        let at = |x: usize, y: usize| &texels[y * width + x];
        above = (0..rows)
            .flat_map(|y| (0..half).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                let quad = [
                    [at(2 * x, 2 * y), at(2 * x + 1, 2 * y)],
                    [at(2 * x, 2 * y + 1), at(2 * x + 1, 2 * y + 1)],
                ];
                texel(quad)
            })
            .collect();
        width = half;
    }
    above
}

/// How many texels of `below`, a level with its rows packed, are each corner's texel of the 2x2
/// of `above`, the level above it, in [`Corner::ALL`]'s order; `None` where a texel is none of
/// its four, or the two are not a level and the one below it.
fn picks(above: &[u8], width: usize, below: &[u8]) -> Option<[usize; 4]> {
    let (above, below) = (above.as_chunks::<TEXEL>().0, below.as_chunks::<TEXEL>().0);
    let half = width / 2;
    if half == 0 || above.len() != 4 * below.len() || below.len() % half != 0 {
        return None;
    }
    let mut counts = [0; 4];
    for (i, texel) in below.iter().enumerate() {
        let (x, y) = (i % half, i / half);
        let corner = Corner::ALL.iter().position(|corner| {
            let (dx, dy) = corner.at();
            above[(2 * y + dy) * width + 2 * x + dx] == *texel
        })?;
        counts[corner] += 1;
    }
    Some(counts)
}

/// Each byte of a 2x2 of `RGBA8Uint` texels, a component, the four's mean rounded half up.
fn mean(quad: [[&[u8; TEXEL]; 2]; 2]) -> [u8; TEXEL] {
    std::array::from_fn(|c| {
        let sum: u32 = quad.iter().flatten().map(|texel| u32::from(texel[c])).sum();
        ((sum + 2) / 4) as u8
    })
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

    /// A patterned row's every form is read as itself from the bytes it names: level 0 the
    /// pattern laid at the row, a level past it each corner's picks, the means and zero, and a
    /// level of one content's form never as another content's.
    #[test]
    fn every_form_of_a_patterned_level_is_read_as_itself() {
        let row = Row::PickedIntegerLevels;
        for content in [Content::B, Content::C] {
            let top = row.level_zero(content);
            assert_eq!(top.len(), (WIDTH * HEIGHT) as usize * TEXEL);
            let level = |level, bytes: &[u8], above| row.seen_level(level, bytes, above);
            assert_eq!(level(0, &top, None), Seen::Holds(content));
            for at in 1..MAX_LEVELS {
                for corner in Corner::ALL {
                    let (x, y) = corner.at();
                    let picked = down(&top, at, |quad| *quad[y][x]);
                    assert_eq!(level(at, &picked, None), Seen::Picked(content, corner));
                }
                let means = down(&top, at, mean);
                assert_eq!(level(at, &means, None), Seen::Means(content));
                let shared = Row::SharedExponentLevels.seen_level(at, &means, None);
                assert_eq!(shared, Seen::Other);
                assert_eq!(level(at, &vec![0; means.len()], None), Seen::Zero);
            }
            // Picks of mixed corners: the bottom row's at even columns, the top row's at odd ones,
            // read against the level above as read.
            let above = down(&top, 1, |quad| *quad[1][1]);
            let mut mixed = down(&above, 1, |quad| *quad[0][0]);
            let half = (WIDTH / 4) as usize;
            for (i, texel) in mixed.as_chunks_mut::<TEXEL>().0.iter_mut().enumerate() {
                let (x, y) = (i % half, i / half);
                let corner = (x % 2, 1 - x % 2);
                let width = (WIDTH / 2) as usize;
                let at = (2 * y + corner.1) * width + 2 * x + corner.0;
                *texel = above.as_chunks::<TEXEL>().0[at];
            }
            let seen = row.seen(&[top.clone(), above.clone(), mixed]);
            assert_eq!(seen[1], Seen::Picked(content, Corner::BottomRight));
            assert_eq!(seen[2], Seen::Picks([0, 6, 6, 0]), "{}", seen[2].word());
        }
        // The probe's pattern: the tag over the low bits of the offset's hash, and RGB9E5Float's
        // top byte an exponent of 12 to 19.
        assert_eq!(Content::B.pattern_byte(PixelFormat::RGBA8Uint, 0) >> 5, 2);
        for offset in (3..LEVELS_LENGTH as u32).step_by(4) {
            let top = Content::C.pattern_byte(PixelFormat::RGB9E5Float, offset);
            assert!((12..=19).contains(&(top >> 3)), "{offset}: {top:#x}");
        }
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
