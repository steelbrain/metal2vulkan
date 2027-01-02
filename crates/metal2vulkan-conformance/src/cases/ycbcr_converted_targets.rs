//! Render passes into a texture of a converted two-plane YCbCr format, `YCBCR8_420_2P`,
//! `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P` or `YCBCR10_444_2P` or an
//! `_sRGB` twin of a 4:2:0 or 4:4:4 one, over a surface's two planes, made with render-target
//! usage, and every byte of both planes after the pass: what Metal stores when it converts a pass's
//! RGB into luma and chroma codes. A surface's OSType names its range (`420v`, `422v`, `444v`,
//! `x420`, `x422` and `x444` video, `420f`, `444f`, `xf20`, `xf22` and `xf44` full); the matrix is
//! the surface's `IOSurfaceYCbCrMatrix` attachment, none for BT.601.
//!
//! | case | what it asks |
//! |---|---|
//! | `ycbcr-converted-targets-<surface>-<matrix>` | the sweep: a 128 x 196 texture cleared, then every texel drawn from the sweep's colours (`sweep_colours`), over `420v` and `420f` under BT.601, BT.709 and BT.2020, `444v` under BT.601, `444f` under BT.709, `x420` under BT.601 and `xf20` under BT.2020 |
//! | `ycbcr-converted-targets-<surface>-601-float` | a 128 x 64 texture over `420f` or `444f` cleared, then every texel drawn as a `float4` from ramps finer than a `half` holds (`float_colours`) |
//! | `ycbcr-converted-targets-420v-601-load` | a 64 x 64 texture over random codes loaded and stored, with no draw |
//! | `ycbcr-converted-targets-<surface>-<matrix>-load-draw` | the same loaded, then its first 33 columns drawn with random colours, so the 2 x 2 groups at columns 32 and 33 mix drawn and loaded texels: over `420f` under BT.709, `444f` under BT.601 and `x420` under BT.601 |
//! | `ycbcr-converted-targets-420v-709-clear` | a 64 x 16 texture cleared to `(0.3, 0.6, 0.9, 1.0)`, which no `half` holds, with no draw |
//! | `ycbcr-converted-targets-420f-601-blend` | a 64 x 32 texture cleared and drawn with random colours, then one triangle of a solid colour blended source-over across half of it, its edge through 2 x 2 groups |
//! | `ycbcr-converted-targets-420v-709-read-back` | a 64 x 32 texture cleared and drawn with random colours, then read by a second pass of the same command buffer into an `RGBA32Float` target, read back whole |
//! | `ycbcr-converted-targets-x420-709`, `ycbcr-converted-targets-xf20-601`, `ycbcr-converted-targets-x420-2020`, `ycbcr-converted-targets-xf20-709` | the sweep over `x420` under BT.709 and BT.2020 and `xf20` under BT.601 and BT.709 |
//! | `ycbcr-converted-targets-444v-709`, `ycbcr-converted-targets-444v-2020`, `ycbcr-converted-targets-444f-2020`, `ycbcr-converted-targets-444f-601` | the sweep over `444v` under BT.709 and BT.2020 and `444f` under BT.2020 and BT.601 |
//! | `ycbcr-converted-targets-<surface>-<matrix>-srgb` | the sweep into the `_sRGB` twin of the surface's format, which stores the codes of the sRGB-encoded colour: `444v` under BT.601, `420f` under BT.709 and `x420` under BT.601 |
//! | `ycbcr-converted-targets-x420-601-srgb-halves` | a 128 x 96 texture of the `_sRGB` twin cleared, then every texel drawn a gray of its own, each `half` from 0 up to 1/8 in turn, whose steps the sweep's grid skips |
//! | `ycbcr-converted-targets-<surface>-<matrix>-srgb-<kind>` | the float (`444f` under BT.601), load (`420v` under BT.601), load-draw (`420f` under BT.709, `444f` under BT.601, `x420` under BT.601), clear (`420v` under BT.709) and blend (`420f` under BT.601) cases above into the `_sRGB` twin: what a load decodes, and that a blend takes linear values |
//! | `ycbcr-converted-targets-<surface>-<matrix>-pin` | a 64 x 32 texture cleared, then every 2 x 2 group drawn whole with a colour at which the open tables of one conversion row store different codes (`pin_colours`): `420f` under BT.601 and BT.2020 (luma), `420v` under BT.2020 (Cr) and BT.709 (Cb) |
//! | `ycbcr-converted-targets-<surface>-<matrix>-written`, and `-srgb-written` into the `_sRGB` twin | the sweep's colours written by a kernel in place of a pass, each texel's `float4` through `write()`, into a texture of shader-read and shader-write usage: `444v` under BT.709 and `444f` under BT.601, and the twin over `444v` under BT.601 |
//! | `ycbcr-converted-targets-444f-601-written-float` | the float case's colours written so |
//! | `ycbcr-converted-targets-<surface>-601-partial` | a 128 x 128 texture over random codes loaded, then drawn with random colours through the 4 x 4 scissor at `(40, 40)` alone, so the planes say which texels outside the draw the store rewrites: over `x420`, whose rewritten words lose their low bits, and `420v` |
//! | `ycbcr-converted-targets-x444-601`, `-xf44-709`, `-x444-601-srgb` | the sweep into `YCBCR10_444_2P`, and into its `_sRGB` twin |
//! | `ycbcr-converted-targets-x444-601-load-draw`, `-x444-601-blend` | the load-draw and the blend cases above into `YCBCR10_444_2P` |
//! | `ycbcr-converted-targets-xf44-601-float`, `-xf20-601-float`, `-xf22-601-float` | the float case into the 10-bit formats, whose tile takes a `float` to its `half` toward zero where an 8-bit one's takes it to the nearest |
//! | `ycbcr-converted-targets-x420-601-srgb-float`, `-x444-601-srgb-float` | the float case into the 10-bit `_sRGB` twins: which of the two theirs takes |
//! | `ycbcr-converted-targets-422v-601`, `-x422-601`, `-xf22-709`, `-x422-601-load-draw` | the sweep and the load-draw case into the 4:2:2 formats, whose chroma pair is two texels' |
//!
//! Each draw but the blend's is `rt6_samples`' full-screen fill, which writes each texel's own
//! value from a buffer: a `half4` (`FILL_HALF`), or a `float4` in the float cases
//! (`FILL_FLOAT`); a written case's kernel is `xr_two_planes`' `xr2p_write_float`. The blend's triangle and the read-back's pass are `psb_reads`' rectangle,
//! through its solid colour and its read of texture 0 (`(b, r, g, 1)` of the texel).
//!
//! The case reads every byte of the surface after the work (`Side::read_plane`), the luma plane
//! and the chroma plane each a site of its own (`target-planes/luma`, `target-planes/chroma`), a
//! byte a code for the 8-bit formats and a little-endian 16-bit word a code for the 10-bit ones.
//! The rows are exactly as long as their codes, so no byte lies between them. A surface the work
//! does not load holds `PAD` in every byte before it; a loaded one holds random codes
//! (`Surface::bytes`), a 10-bit code's low six bits `100101`. A loaded case that draws part of
//! the target lets the codes of the 32 x 32 tiles its draw touches outside the box its scissor
//! covers, which Metal rewrites and the runtime keeps, be the loaded ones
//! (`docs/ACCEPTED-DIFFERENCES.md`'s entry `LOADED_BOX`); every other code compares exactly.
//!
//! **The sweep's colours.** A sweep texture is 64 x 98 groups of 2 x 2 texels, filled in order:
//! four ramps, each value `k / 1024` for `k` from 0 to 1024, of red alone, green alone, blue alone
//! and gray, each value over a whole group; 52 groups of special values over whole groups (each of
//! `SPECIALS` as gray, seven values past `[0, 1]` in one channel with the others 0.5, and the
//! primaries and secondaries at 0.5 and 1); and random groups, each texel's channels random
//! multiples of `1 / 2048` in `[0, 1]`, the last 64 groups' multiples of `1 / 1024` in
//! `[-0.5, 1.5]`. Alpha is 1. Every value is a `half`'s exactly. A whole group's chroma is its one
//! colour's under any rule a 4:2:0 store might follow for a group's mean, so the ramps pin each
//! texel's conversion, and the random groups ask the rule for the mean.
//!
//! **The float cases' colours.** Texel `i` of the first 4096, row by row, is gray `0.25 + i /
//! 16384`; texel `4096 + i` green alone of the same value: values a `float` holds and a `half`
//! does not, so the codes stored say whether the conversion took the `float` or a `half` of it.
//!
//! **The pin cases' colours.** A conversion row is one output's code, `((offset << shift) + N_r
//! n_r + N_g n_g + N_b n_b + (1 << (shift - 1))) >> shift` clamped to the codes, of each channel's
//! `n`, its value times 2048. An open row (`Open`) lists every table `(N_r, N_g, N_b)` at its
//! shift that stores the code Metal stored at every site of the cases above: the sites leave it
//! open among them. A pin case's groups each take the first random colour of multiples of `1 /
//! 2048` in `[0, 1]` at which two of its row's tables store different codes, whole, so the code
//! Metal stores there rules out every table that stores another.
//!
//! One pass a case (two in the read-back case, and one dispatch of a thread a texel in place of it
//! in the written ones), no loop: nothing here can fault a GPU.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    call, made, Abort, Bindings, Case, Failure, Input, MetalSource, PlaneTexture, Side,
};
use crate::case::{Handle, TargetUsage};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::format::{ycbcr_format, YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType, TextureUsage};

use super::extended_range_targets::{
    fixture, fixture_inputs, half_bits, program, shader_refs, shape, FILLS, FILL_FLOAT, FILL_HALF,
    PLANES, VERTEX,
};

/// `xr_two_planes`' kernel that writes a `float4` to each texel.
const WRITE_FLOAT: &str = "xr2p_write_float";

/// The owned fixture of the rectangle, the solid colour and the read.
const RECTS: &str = "psb_reads";

/// `psb_rect`: a rectangle from a buffer's two clip-space corners, two triangles of six vertices.
const RECT: &str = "psb_rect";

/// `psb_solid`: the colour at fragment buffer 0.
const SOLID: &str = "psb_solid";

/// `psb_read`: texture 0's texel under the pixel as `(b, r, g, 1)`.
const READ: &str = "psb_read";

/// The rectangle's corners: the whole target. Its first triangle, vertices 0 to 2, is the half
/// below the diagonal from the top left corner to the bottom right one.
const CORNERS: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// Every byte of a surface the work does not load.
const PAD: u8 = 0xee;

/// A 10-bit code's low six bits in a loaded surface's words.
const LOW_BITS: u16 = 0b10_0101;

/// The sweep's ramps: `k / RAMP` for `k` from 0 to `RAMP`.
const RAMP: u32 = 1024;

/// The special values of the sweep, each over a whole group as gray.
const SPECIALS: [f32; 19] = [
    f32::NEG_INFINITY,
    -2.0,
    -1.0,
    -0.5,
    -5.960_464_5e-8,
    -0.0,
    0.0,
    5.960_464_5e-8,
    6.103_515_6e-5,
    0.25,
    0.5,
    0.999_511_7,
    1.0,
    1.000_976_6,
    1.5,
    2.0,
    65504.0,
    f32::INFINITY,
    f32::NAN,
];

/// The values past `[0, 1]` the sweep puts in one channel, the others 0.5.
const PAST: [f32; 7] = [
    -1.0,
    -5.960_464_5e-8,
    1.000_976_6,
    2.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// The random groups at the sweep's end whose values lie in `[-0.5, 1.5]`.
const WIDE_GROUPS: usize = 64;

/// The extent of each kind of case, in texels.
const SWEEP_SIZE: [u32; 2] = [128, 196];
const FLOAT_SIZE: [u32; 2] = [128, 64];
const LOAD_SIZE: [u32; 2] = [64, 64];
const CLEAR_SIZE: [u32; 2] = [64, 16];
const PAIR_SIZE: [u32; 2] = [64, 32];
const PIN_SIZE: [u32; 2] = [64, 32];
const PARTIAL_SIZE: [u32; 2] = [128, 128];

/// The extent of the halves case: a texel for each `half` from 0 up to `1 / 8`, whose bits are
/// `0x3000`.
const HALVES_SIZE: [u32; 2] = [128, 96];

/// The partial cases' scissor: `x`, `y`, width and height.
const PARTIAL_SCISSOR: [u64; 4] = [40, 40, 4, 4];

/// The columns a load-draw case draws: 0 to 32, so the groups at columns 32 and 33 mix.
const DRAWN_COLUMNS: u64 = 33;

/// The side of the tiles a loaded pass of Metal's stores: every texel of each tile its draws
/// touch (an Apple M3 Max, macOS 27.0.1: the partial cases).
const TILE: u64 = 32;

/// `docs/ACCEPTED-DIFFERENCES.md`'s entry of a loaded pass's store: the runtime stores the box its
/// draws cover, Metal the tiles they touch.
const LOADED_BOX: &str =
    "a-loaded-pass-into-a-converted-two-plane-ycbcr-texture-stores-the-box-its-draws-cover";

/// The clear of the clear case, which no `half` holds; the other cases' clear, under a full draw.
const CLEAR_ONLY: [f64; 4] = [0.3, 0.6, 0.9, 1.0];
const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// The blend case's solid colour, blended source-over: its alpha 0.3, which no `half` holds.
const BLENDED: [f32; 4] = [0.7, 0.2, 0.45, 0.3];

/// The format the read-back case's second pass renders into.
const READ_BACK_FORMAT: PixelFormat = PixelFormat::RGBA32Float;

/// A surface: its OSType, the format of the texture over it, its range (the OSType's) and its
/// matrix.
#[derive(Clone, Copy, Debug)]
struct Surface {
    ostype: [u8; 4],
    format: PixelFormat,
    range: YCbCrRange,
    matrix: YCbCrMatrix,
}

/// The surface of OSType `ostype` (its range: full where the OSType says `f`, `420f`, `444f`,
/// `xf20`, `xf22` and `xf44`, video elsewhere), under `format` and `matrix`.
const fn surface(ostype: &[u8; 4], format: PixelFormat, matrix: YCbCrMatrix) -> Surface {
    let range = match ostype[3] == b'f' || ostype[1] == b'f' {
        true => YCbCrRange::Full,
        false => YCbCrRange::Video,
    };
    Surface {
        ostype: *ostype,
        format,
        range,
        matrix,
    }
}

/// A conversion row the sites of the sweeps, float, load, clear, blend and read-back cases leave
/// open ([module docs](self)): every table at `shift` that stores Metal's code at each of them.
#[derive(Debug, PartialEq, Eq)]
struct Open {
    /// The output: 0 luma, 1 Cb, 2 Cr.
    output: usize,
    /// The output's offset, in codes.
    offset: i64,
    /// The bits below a code's unit in the sum.
    shift: u32,
    /// Each table's `(N_r, N_g, N_b)`.
    tables: &'static [[i64; 3]],
}

impl Open {
    /// The 8-bit code table `table` stores for the channels' values times 2048, `n`.
    fn code(&self, table: &[i64; 3], n: [i64; 3]) -> i64 {
        let sum = (self.offset << self.shift)
            + table.iter().zip(n).map(|(k, n)| k * n).sum::<i64>()
            + (1 << (self.shift - 1));
        (sum >> self.shift).clamp(0, 255)
    }

    /// Whether two of the tables store different codes for `n`.
    fn splits(&self, n: [i64; 3]) -> bool {
        let first = self.code(&self.tables[0], n);
        self.tables[1..].iter().any(|t| self.code(t, n) != first)
    }
}

/// `420f` under BT.601: luma.
const FULL_601_LUMA: Open = Open {
    output: 0,
    offset: 0,
    shift: 24,
    tables: &[
        [624557, 1226233, 238170],
        [624558, 1226232, 238170],
        [624558, 1226232, 238171],
        [624559, 1226231, 238170],
        [624559, 1226231, 238171],
        [624559, 1226232, 238170],
        [624559, 1226232, 238171],
        [624560, 1226230, 238170],
        [624560, 1226230, 238171],
        [624560, 1226231, 238170],
        [624560, 1226231, 238171],
        [624560, 1226232, 238169],
        [624560, 1226232, 238170],
        [624560, 1226232, 238171],
        [624561, 1226229, 238170],
        [624561, 1226229, 238171],
        [624561, 1226230, 238170],
        [624561, 1226230, 238171],
        [624561, 1226231, 238170],
        [624561, 1226231, 238171],
        [624561, 1226232, 238169],
    ],
};

/// `420f` under BT.2020: luma.
const FULL_2020_LUMA: Open = Open {
    output: 0,
    offset: 0,
    shift: 23,
    tables: &[
        [274379, 708165, 61936],
        [274379, 708166, 61935],
        [274379, 708167, 61934],
        [274379, 708168, 61933],
        [274380, 708165, 61935],
        [274380, 708165, 61936],
        [274380, 708166, 61934],
        [274380, 708166, 61935],
        [274380, 708167, 61933],
        [274380, 708167, 61934],
        [274380, 708168, 61933],
        [274381, 708165, 61934],
        [274381, 708165, 61935],
        [274381, 708165, 61936],
        [274381, 708166, 61933],
        [274381, 708166, 61934],
        [274381, 708166, 61935],
        [274381, 708167, 61933],
        [274381, 708167, 61934],
        [274382, 708165, 61933],
        [274382, 708165, 61934],
        [274382, 708165, 61935],
        [274382, 708166, 61933],
        [274382, 708166, 61934],
        [274382, 708167, 61933],
    ],
};

/// `420v` under BT.2020: Cr.
const VIDEO_2020_CR: Open = Open {
    output: 2,
    offset: 128,
    shift: 21,
    tables: &[
        [114688, -105464, -9225],
        [114688, -105464, -9224],
        [114689, -105464, -9226],
        [114689, -105464, -9225],
        [114690, -105464, -9226],
    ],
};

/// `420v` under BT.709: Cb.
const VIDEO_709_CB: Open = Open {
    output: 1,
    offset: 128,
    shift: 21,
    tables: &[
        [-26289, -88400, 114689],
        [-26289, -88400, 114690],
        [-26289, -88399, 114689],
        [-26289, -88399, 114690],
        [-26289, -88398, 114688],
        [-26289, -88398, 114689],
        [-26288, -88400, 114688],
        [-26288, -88400, 114689],
        [-26288, -88400, 114690],
        [-26288, -88399, 114688],
        [-26288, -88399, 114689],
        [-26288, -88398, 114688],
        [-26287, -88400, 114688],
        [-26287, -88400, 114689],
        [-26287, -88400, 114690],
        [-26287, -88399, 114688],
        [-26286, -88400, 114688],
    ],
};

/// What a case's work is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Cleared, then every texel drawn from [`sweep_colours`] as `half4`s.
    Sweep,
    /// Cleared, then every texel drawn from [`float_colours`] as `float4`s.
    Float,
    /// Loaded over random codes and stored, with no draw.
    Load,
    /// Loaded over random codes, then its first [`DRAWN_COLUMNS`] columns drawn with random
    /// colours.
    LoadDraw,
    /// Cleared to [`CLEAR_ONLY`], with no draw.
    Clear,
    /// Cleared and drawn with random colours, then [`BLENDED`] blended source-over through the
    /// rectangle's first triangle.
    Blend,
    /// Cleared and drawn with random colours, then read by a second pass into an
    /// [`READ_BACK_FORMAT`] target, read back whole.
    ReadBack,
    /// Cleared, then every 2 x 2 group drawn whole from [`pin_colours`] of the open row.
    Pin(&'static Open),
    /// Loaded over random codes, then drawn with random colours through [`PARTIAL_SCISSOR`].
    Partial,
    /// Cleared, then every texel drawn a gray, the texel's index the `half`'s bits
    /// ([`HALVES_SIZE`]).
    Halves,
    /// No pass: every texel written by a kernel's `write()` of a `float4`, from [`sweep_colours`],
    /// or from [`float_colours`] where `floats`.
    Written { floats: bool },
}

impl Kind {
    fn size(self) -> [u32; 2] {
        match self {
            Kind::Sweep | Kind::Written { floats: false } => SWEEP_SIZE,
            Kind::Float | Kind::Written { floats: true } => FLOAT_SIZE,
            Kind::Load | Kind::LoadDraw => LOAD_SIZE,
            Kind::Clear => CLEAR_SIZE,
            Kind::Blend | Kind::ReadBack => PAIR_SIZE,
            Kind::Pin(_) => PIN_SIZE,
            Kind::Partial => PARTIAL_SIZE,
            Kind::Halves => HALVES_SIZE,
        }
    }

    /// Whether the pass loads the surface's codes.
    fn loads(self) -> bool {
        matches!(self, Kind::Load | Kind::LoadDraw | Kind::Partial)
    }

    /// Whether the pass draws the fill.
    fn fills(self) -> bool {
        !matches!(self, Kind::Load | Kind::Clear | Kind::Written { .. })
    }

    /// Whether a kernel writes the texels in place of a pass.
    fn written(self) -> bool {
        matches!(self, Kind::Written { .. })
    }

    /// The fill's fragment function.
    fn fill(self) -> &'static str {
        match self {
            Kind::Float => FILL_FLOAT,
            _ => FILL_HALF,
        }
    }
}

/// One case: a pass of `kind` into a texture over `surface`.
pub struct YCbCrConvertedTarget {
    name: &'static str,
    surface: Surface,
    kind: Kind,
}

/// Every case of the family: its name, surface and kind.
const CASES: [(&str, Surface, Kind); 62] = {
    use PixelFormat::{
        YCBCR104202P as TEN, YCBCR104202PSRGB as TEN_SRGB, YCBCR104222P as TEN422,
        YCBCR104442P as TEN444, YCBCR104442PSRGB as TEN444_SRGB, YCBCR84202P as F420,
        YCBCR84202PSRGB as F420_SRGB, YCBCR84222P as F422, YCBCR84442P as F444,
        YCBCR84442PSRGB as F444_SRGB,
    };
    use YCbCrMatrix::{Bt2020, Bt601, Bt709};
    const fn case(
        name: &'static str,
        surface: Surface,
        kind: Kind,
    ) -> (&'static str, Surface, Kind) {
        (name, surface, kind)
    }
    [
        case(
            "ycbcr-converted-targets-420v-601",
            surface(b"420v", F420, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420v-709",
            surface(b"420v", F420, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420v-2020",
            surface(b"420v", F420, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-601",
            surface(b"420f", F420, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-709",
            surface(b"420f", F420, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-2020",
            surface(b"420f", F420, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444v-601",
            surface(b"444v", F444, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444f-709",
            surface(b"444f", F444, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x420-601",
            surface(b"x420", TEN, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf20-2020",
            surface(b"xf20", TEN, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-601-float",
            surface(b"420f", F420, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-444f-601-float",
            surface(b"444f", F444, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-420v-601-load",
            surface(b"420v", F420, Bt601),
            Kind::Load,
        ),
        case(
            "ycbcr-converted-targets-420f-709-load-draw",
            surface(b"420f", F420, Bt709),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-444f-601-load-draw",
            surface(b"444f", F444, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-x420-601-load-draw",
            surface(b"x420", TEN, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-420v-709-clear",
            surface(b"420v", F420, Bt709),
            Kind::Clear,
        ),
        case(
            "ycbcr-converted-targets-420f-601-blend",
            surface(b"420f", F420, Bt601),
            Kind::Blend,
        ),
        case(
            "ycbcr-converted-targets-420v-709-read-back",
            surface(b"420v", F420, Bt709),
            Kind::ReadBack,
        ),
        case(
            "ycbcr-converted-targets-x420-709",
            surface(b"x420", TEN, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf20-601",
            surface(b"xf20", TEN, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x420-2020",
            surface(b"x420", TEN, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf20-709",
            surface(b"xf20", TEN, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444v-709",
            surface(b"444v", F444, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444v-2020",
            surface(b"444v", F444, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444f-2020",
            surface(b"444f", F444, Bt2020),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-444f-601",
            surface(b"444f", F444, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-601-pin",
            surface(b"420f", F420, Bt601),
            Kind::Pin(&FULL_601_LUMA),
        ),
        case(
            "ycbcr-converted-targets-420f-2020-pin",
            surface(b"420f", F420, Bt2020),
            Kind::Pin(&FULL_2020_LUMA),
        ),
        case(
            "ycbcr-converted-targets-420v-2020-pin",
            surface(b"420v", F420, Bt2020),
            Kind::Pin(&VIDEO_2020_CR),
        ),
        case(
            "ycbcr-converted-targets-420v-709-pin",
            surface(b"420v", F420, Bt709),
            Kind::Pin(&VIDEO_709_CB),
        ),
        case(
            "ycbcr-converted-targets-x420-601-partial",
            surface(b"x420", TEN, Bt601),
            Kind::Partial,
        ),
        case(
            "ycbcr-converted-targets-420v-601-partial",
            surface(b"420v", F420, Bt601),
            Kind::Partial,
        ),
        case(
            "ycbcr-converted-targets-444v-601-srgb",
            surface(b"444v", F444_SRGB, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-709-srgb",
            surface(b"420f", F420_SRGB, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x420-601-srgb",
            surface(b"x420", TEN_SRGB, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-420f-709-srgb-load-draw",
            surface(b"420f", F420_SRGB, Bt709),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-444f-601-srgb-load-draw",
            surface(b"444f", F444_SRGB, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-x420-601-srgb-load-draw",
            surface(b"x420", TEN_SRGB, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-420v-601-srgb-load",
            surface(b"420v", F420_SRGB, Bt601),
            Kind::Load,
        ),
        case(
            "ycbcr-converted-targets-420f-601-srgb-blend",
            surface(b"420f", F420_SRGB, Bt601),
            Kind::Blend,
        ),
        case(
            "ycbcr-converted-targets-x420-601-srgb-halves",
            surface(b"x420", TEN_SRGB, Bt601),
            Kind::Halves,
        ),
        case(
            "ycbcr-converted-targets-444f-601-srgb-float",
            surface(b"444f", F444_SRGB, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-420v-709-srgb-clear",
            surface(b"420v", F420_SRGB, Bt709),
            Kind::Clear,
        ),
        case(
            "ycbcr-converted-targets-444v-709-written",
            surface(b"444v", F444, Bt709),
            Kind::Written { floats: false },
        ),
        case(
            "ycbcr-converted-targets-444f-601-written",
            surface(b"444f", F444, Bt601),
            Kind::Written { floats: false },
        ),
        case(
            "ycbcr-converted-targets-444f-601-written-float",
            surface(b"444f", F444, Bt601),
            Kind::Written { floats: true },
        ),
        case(
            "ycbcr-converted-targets-444v-601-srgb-written",
            surface(b"444v", F444_SRGB, Bt601),
            Kind::Written { floats: false },
        ),
        case(
            "ycbcr-converted-targets-x444-601",
            surface(b"x444", TEN444, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf44-709",
            surface(b"xf44", TEN444, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x444-601-load-draw",
            surface(b"x444", TEN444, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-x444-601-blend",
            surface(b"x444", TEN444, Bt601),
            Kind::Blend,
        ),
        case(
            "ycbcr-converted-targets-x444-601-srgb",
            surface(b"x444", TEN444_SRGB, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf44-601-float",
            surface(b"xf44", TEN444, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-xf20-601-float",
            surface(b"xf20", TEN, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-x420-601-srgb-float",
            surface(b"x420", TEN_SRGB, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-x444-601-srgb-float",
            surface(b"x444", TEN444_SRGB, Bt601),
            Kind::Float,
        ),
        case(
            "ycbcr-converted-targets-422v-601",
            surface(b"422v", F422, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x422-601",
            surface(b"x422", TEN422, Bt601),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-xf22-709",
            surface(b"xf22", TEN422, Bt709),
            Kind::Sweep,
        ),
        case(
            "ycbcr-converted-targets-x422-601-load-draw",
            surface(b"x422", TEN422, Bt601),
            Kind::LoadDraw,
        ),
        case(
            "ycbcr-converted-targets-xf22-601-float",
            surface(b"xf22", TEN422, Bt601),
            Kind::Float,
        ),
    ]
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    CASES
        .iter()
        .map(|&(name, surface, kind)| {
            Box::new(YCbCrConvertedTarget {
                name,
                surface,
                kind,
            }) as Box<dyn Case>
        })
        .collect()
}

/// A seeded generator of the cases' random values (SplitMix64), so every value is the same on
/// every side and in every run.
struct Random(u64);

impl Random {
    /// The generator of `name`'s values: its seed the name's FNV-1a hash.
    fn of(name: &str) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in name.bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        Random(hash)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value from 0 to `n - 1`.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A random multiple of `1 / 2048` in `[0, 1]`.
    fn unit(&mut self) -> f32 {
        self.below(2049) as f32 / 2048.0
    }

    /// A random multiple of `1 / 1024` in `[-0.5, 1.5]`.
    fn wide(&mut self) -> f32 {
        (self.below(2049) as f32 - 512.0) / 1024.0
    }
}

/// An opaque colour of red, green and blue.
const fn opaque([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 1.0]
}

/// The sweep's groups' colours ([module docs](self)): `groups` groups, each four colours, of its
/// texels `(2x, 2y)`, `(2x + 1, 2y)`, `(2x, 2y + 1)` and `(2x + 1, 2y + 1)`.
fn sweep_groups(groups: usize, random: &mut Random) -> Vec<[[f32; 4]; 4]> {
    let mut whole = Vec::new();
    for channel in 0..4 {
        for k in 0..=RAMP {
            let v = k as f32 / RAMP as f32;
            let mut rgb = [0.0; 3];
            match channel {
                3 => rgb = [v; 3],
                c => rgb[c] = v,
            }
            whole.push(opaque(rgb));
        }
    }
    for v in SPECIALS {
        whole.push(opaque([v; 3]));
    }
    for v in PAST {
        for channel in 0..3 {
            let mut rgb = [0.5; 3];
            rgb[channel] = v;
            whole.push(opaque(rgb));
        }
    }
    for level in [0.5, 1.0] {
        for rgb in [
            [level, 0.0, 0.0],
            [0.0, level, 0.0],
            [0.0, 0.0, level],
            [0.0, level, level],
            [level, 0.0, level],
            [level, level, 0.0],
        ] {
            whole.push(opaque(rgb));
        }
    }
    let mut out: Vec<[[f32; 4]; 4]> = whole.iter().map(|&c| [c; 4]).collect();
    let mixed = groups - out.len();
    for at in 0..mixed {
        let wide = at >= mixed - WIDE_GROUPS;
        out.push([0; 4].map(|_| {
            opaque([0; 3].map(|_| match wide {
                true => random.wide(),
                false => random.unit(),
            }))
        }));
    }
    out
}

/// The sweep's colours of a texture of `size`, texel by texel, row by row.
fn sweep_colours(size: [u32; 2], random: &mut Random) -> Vec<[f32; 4]> {
    let [width, height] = size.map(|n| n as usize);
    let columns = width / 2;
    let groups = sweep_groups(columns * (height / 2), random);
    let mut colours = vec![[0.0; 4]; width * height];
    for (at, group) in groups.iter().enumerate() {
        let (gx, gy) = (at % columns, at / columns);
        for (texel, colour) in group.iter().enumerate() {
            let (x, y) = (2 * gx + texel % 2, 2 * gy + texel / 2);
            colours[y * width + x] = *colour;
        }
    }
    colours
}

/// A pin case's colours ([module docs](self)) of a texture of `size`, texel by texel: each 2 x 2
/// group whole, the first random colour at which two of `open`'s tables store different codes.
fn pin_colours(open: &Open, size: [u32; 2], random: &mut Random) -> Vec<[f32; 4]> {
    let [width, height] = size.map(|n| n as usize);
    let mut colours = vec![[0.0; 4]; width * height];
    for at in 0..(width / 2) * (height / 2) {
        let n = loop {
            let n = [0; 3].map(|_| random.below(2049) as i64);
            if open.splits(n) {
                break n;
            }
        };
        let colour = opaque(n.map(|n| n as f32 / 2048.0));
        let (gx, gy) = (at % (width / 2), at / (width / 2));
        for texel in 0..4 {
            colours[(2 * gy + texel / 2) * width + 2 * gx + texel % 2] = colour;
        }
    }
    colours
}

/// The value of the `half` of bits `bits`, below 1 and not negative.
fn half_value(bits: u16) -> f32 {
    let mantissa = f32::from(bits & 0x3ff);
    match bits >> 10 {
        0 => mantissa * 2f32.powi(-24),
        e => (1024.0 + mantissa) * 2f32.powi(i32::from(e) - 25),
    }
}

/// The float cases' colours ([module docs](self)) of a texture of `size`, texel by texel.
fn float_colours(size: [u32; 2]) -> Vec<[f32; 4]> {
    let count = (size[0] * size[1]) as usize;
    (0..count)
        .map(|i| {
            let v = 0.25 + (i % 4096) as f32 / 16384.0;
            match i < 4096 {
                true => opaque([v; 3]),
                false => opaque([0.0, v, 0.0]),
            }
        })
        .collect()
}

impl YCbCrConvertedTarget {
    fn size(&self) -> [u32; 2] {
        self.kind.size()
    }

    /// The bytes of one code: 1 for 8-bit codes, 2 for 10-bit codes in 16-bit words.
    fn code_bytes(&self) -> u32 {
        match ycbcr_format(self.surface.format).map(|f| f.bits) {
            Some(8) => 1,
            _ => 2,
        }
    }

    /// The chroma plane's extent in pairs.
    fn pairs(&self) -> [u32; 2] {
        let halved = ycbcr_format(self.surface.format)
            .map(|f| f.subsampling.halved())
            .unwrap_or([false; 2]);
        let size = self.size();
        [0, 1].map(|axis| match halved[axis] {
            true => size[axis].div_ceil(2),
            false => size[axis],
        })
    }

    /// The bytes of a luma row and of a chroma row: exactly their codes.
    fn rows(&self) -> [u64; 2] {
        let code = u64::from(self.code_bytes());
        [
            u64::from(self.size()[0]) * code,
            u64::from(self.pairs()[0]) * 2 * code,
        ]
    }

    /// The chroma plane's first byte, right after the luma plane's last row.
    fn chroma_at(&self) -> u64 {
        self.rows()[0] * u64::from(self.size()[1])
    }

    /// The surface's bytes.
    fn len(&self) -> u64 {
        self.chroma_at() + self.rows()[1] * u64::from(self.pairs()[1])
    }

    /// The surface's bytes before the work: [`PAD`], or random codes where the pass loads them.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![PAD; self.len() as usize];
        if !self.kind.loads() {
            return bytes;
        }
        let mut random = Random::of(&format!("{}:surface", self.name));
        let ten = self.code_bytes() == 2;
        for code in bytes.chunks_exact_mut(self.code_bytes() as usize) {
            match ten {
                true => {
                    let word = ((random.below(1024) as u16) << 6) | LOW_BITS;
                    code.copy_from_slice(&word.to_le_bytes());
                }
                false => code[0] = random.below(256) as u8,
            }
        }
        bytes
    }

    /// The colours the fill draws or the kernel writes, texel by texel; none where the pass does
    /// not draw it.
    fn colours(&self) -> Vec<[f32; 4]> {
        let size = self.size();
        let mut random = Random::of(self.name);
        let count = (size[0] * size[1]) as usize;
        match self.kind {
            Kind::Sweep | Kind::Written { floats: false } => sweep_colours(size, &mut random),
            Kind::Float | Kind::Written { floats: true } => float_colours(size),
            Kind::Pin(open) => pin_colours(open, size, &mut random),
            Kind::LoadDraw | Kind::Blend | Kind::ReadBack | Kind::Partial => (0..count)
                .map(|_| opaque([0; 3].map(|_| random.unit())))
                .collect(),
            Kind::Halves => (0..count as u16)
                .map(|bits| opaque([half_value(bits); 3]))
                .collect(),
            Kind::Load | Kind::Clear => Vec::new(),
        }
    }

    /// The fill's buffer, or the kernel's: each colour as a `half4`, or as a `float4` in a float
    /// case and a written one.
    fn values(&self) -> Vec<u8> {
        let colours = self.colours();
        match self.kind {
            Kind::Float | Kind::Written { .. } => colours
                .iter()
                .flat_map(|c| c.iter().flat_map(|v| v.to_le_bytes()))
                .collect(),
            _ => colours
                .iter()
                .flat_map(|c| c.map(half_bits))
                .flat_map(u16::to_le_bytes)
                .collect(),
        }
    }

    /// The texture the case makes over the surface's buffer.
    fn texture(&self) -> PlaneTexture {
        let [luma, chroma] = self.rows();
        PlaneTexture {
            ostype: Some(self.surface.ostype),
            format: self.surface.format.as_raw(),
            size: self.size(),
            plane: 0,
            planes: [(0, luma), (self.chroma_at(), chroma)],
            conversion: Some((self.surface.range, self.surface.matrix)),
        }
    }

    /// The words the input fingerprint covers beside the bytes: the OSType, format, matrix,
    /// extent and rows.
    fn words(&self) -> Vec<u8> {
        let s = &self.surface;
        let mut words = s.ostype.to_vec();
        words.extend(s.format.as_raw().to_le_bytes());
        words.push(match s.matrix {
            YCbCrMatrix::Bt601 => 0,
            YCbCrMatrix::Bt709 => 1,
            _ => 2,
        });
        words.extend(self.size().iter().flat_map(|n| n.to_le_bytes()));
        words.extend(self.rows().iter().flat_map(|n| n.to_le_bytes()));
        words
    }

    /// The target's attachment.
    fn attachment(&self, texture: Handle) -> PassColor {
        match self.kind {
            Kind::Load | Kind::LoadDraw | Kind::Partial => PassColor::loaded(texture),
            Kind::Clear => PassColor::cleared(texture, CLEAR_ONLY),
            _ => PassColor::cleared(texture, CLEAR),
        }
    }

    /// The fill's scissor as `x`, `y`, width and height, where it draws part of the target.
    fn scissor_rect(&self) -> Option<[u64; 4]> {
        match self.kind {
            Kind::LoadDraw => Some([0, 0, DRAWN_COLUMNS, u64::from(self.size()[1])]),
            Kind::Partial => Some(PARTIAL_SCISSOR),
            _ => None,
        }
    }

    /// The fill's scissor, where it draws part of the target.
    fn scissor(&self) -> Option<ScissorBox> {
        let [x, y, width, height] = self.scissor_rect()?;
        Some(ScissorBox::new(x, y, width, height))
    }

    /// A loaded pass's declarations of the codes of the tiles its draw touches outside the box
    /// its scissor covers, one an element of `target-planes`: each may be the code the surface held
    /// before the pass and no other in place of Metal's ([`LOADED_BOX`]); none
    /// where the pass draws the whole target. The chroma plane's are its pairs in those tiles
    /// outside the box at the plane's size, a halved axis's box rounded out to even. Every other
    /// code compares exactly: the box's, and those of the tiles the draw does not touch.
    fn outside_box(&self) -> Vec<Allowance> {
        let Some([x, y, width, height]) = self.scissor_rect() else {
            return Vec::new();
        };
        let size = self.size().map(u64::from);
        let drawn = [[x, x + width], [y, y + height]];
        let tiles: [[u64; 2]; 2] = std::array::from_fn(|axis| {
            let [first, end] = drawn[axis];
            [
                first / TILE * TILE,
                end.next_multiple_of(TILE).min(size[axis]),
            ]
        });
        let halved = ycbcr_format(self.surface.format)
            .map(|f| f.subsampling.halved())
            .unwrap_or([false; 2]);
        let pairs = |area: [[u64; 2]; 2]| -> [[u64; 2]; 2] {
            std::array::from_fn(|axis| match halved[axis] {
                true => [area[axis][0] / 2, area[axis][1].div_ceil(2)],
                false => area[axis],
            })
        };
        let outside = |area: [[u64; 2]; 2], [px, py]: [u64; 2]| {
            !(area[0][0] <= px && px < area[0][1] && area[1][0] <= py && py < area[1][1])
        };
        let code = u64::from(self.code_bytes());
        let [luma_row, chroma_row] = self.rows();
        let surface = self.bytes();
        let kept = |plane: &str, start: u64, offset: u64| {
            let first = (start + offset) as usize;
            let held = &surface[first..first + code as usize];
            let held = (held.iter().rev()).fold(0, |word, byte| word << 8 | u64::from(*byte));
            Allowance::new(
                format!("case/target-planes/{plane}/{offset}"),
                Loosening::AnyOf(vec![Value::Uint(held)]),
                Justification::accepted(LOADED_BOX),
            )
        };
        let mut allowances = Vec::new();
        for py in tiles[1][0]..tiles[1][1] {
            for px in tiles[0][0]..tiles[0][1] {
                if outside(drawn, [px, py]) {
                    allowances.push(kept("luma", 0, py * luma_row + px * code));
                }
            }
        }
        let [chroma_tiles, chroma_drawn] = [pairs(tiles), pairs(drawn)];
        for py in chroma_tiles[1][0]..chroma_tiles[1][1] {
            for px in chroma_tiles[0][0]..chroma_tiles[0][1] {
                if outside(chroma_drawn, [px, py]) {
                    for c in 0..2 {
                        let offset = py * chroma_row + (2 * px + c) * code;
                        allowances.push(kept("chroma", self.chroma_at(), offset));
                    }
                }
            }
        }
        allowances
    }

    /// A written case's work: the kernel over every texel of a texture of shader-read and
    /// shader-write usage, then the planes' bytes.
    fn write(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let buffer = made(sites, "buffer/target", side.buffer(&self.bytes()))?;
        let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let target = made(
            sites,
            "target",
            side.plane_texture_of_usage(buffer, &self.texture(), usage),
        )?;
        let library = fixture(PLANES, WRITE_FLOAT).library(side, sites, "library/planes")?;
        let writer = made(
            sites,
            "pipeline/write",
            side.compute_pipeline(library, WRITE_FLOAT),
        )?;
        let values = made(sites, "buffer/values", side.buffer(&self.values()))?;
        let [width, height] = self.size();
        let extent = made(sites, "buffer/shape", side.buffer(&shape(width, 1)))?;
        let grid = [width, height, 1];
        let written = side.dispatch_threads(
            writer,
            &Bindings::new(&[target], &[values, extent]),
            &[],
            grid,
            [8, 4, 1],
        );
        let command_buffer = call(sites, "write", written, |_| Value::Absent)?;
        call(
            sites,
            "write/status",
            side.wait(command_buffer),
            Clone::clone,
        )?;
        let bytes = call(sites, "read/target", side.read_plane(target), |_| {
            Value::Absent
        })?;
        sites.push(self.planes("target-planes", &bytes)?);
        Ok(())
    }

    /// The pipeline of the fill.
    fn fill_colors(&self) -> [Option<ColorState>; 1] {
        [Some(ColorState::new(self.surface.format))]
    }

    /// The pipeline of the blend's triangle.
    fn blend_colors(&self) -> [Option<ColorState>; 1] {
        let mut color = ColorState::new(self.surface.format);
        color.blend = Some(Blend::added(
            BlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha,
        ));
        [Some(color)]
    }

    /// The read-back pass's attachments.
    const READ_BACK_COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(READ_BACK_FORMAT))];

    /// The bytes the read-back takes: four `float`s a texel.
    fn read_back_len(&self) -> usize {
        let [width, height] = self.size();
        (width * height * 16) as usize
    }

    /// The read-back's layout: the second pass's target, row by row.
    fn read_back_layout(&self) -> ByteLayout {
        let [width, height] = self.size();
        ByteLayout::image(
            Aspect::Color,
            [width, height],
            Element::F32,
            4 * width,
            16 * width,
            Gaps::Compared,
        )
    }

    /// The corners' bytes, as `psb_rect` reads them.
    fn corners() -> Vec<u8> {
        CORNERS.iter().flat_map(|c| c.to_le_bytes()).collect()
    }

    /// The blend's colour's bytes, as `psb_solid` reads them.
    fn blended() -> Vec<u8> {
        BLENDED.iter().flat_map(|c| c.to_le_bytes()).collect()
    }

    /// Whether the case draws `psb_reads`' rectangle.
    fn rects(&self) -> bool {
        matches!(self.kind, Kind::Blend | Kind::ReadBack)
    }

    /// Each plane's bytes of `surface`, as the sites `<at>/luma` and `<at>/chroma`, every row
    /// whole.
    fn planes(&self, at: &str, surface: &[u8]) -> Result<Node, Abort> {
        let [width, height] = self.size();
        let [columns, rows] = self.pairs();
        let element = match self.code_bytes() {
            1 => Element::U8,
            _ => Element::U16,
        };
        let [luma_row, chroma_row] = self.rows();
        let mut node = Node::branch(at, Vec::new());
        for (name, offset, elements, rows, row) in [
            ("luma", 0, width, height, luma_row),
            ("chroma", self.chroma_at(), 2 * columns, rows, chroma_row),
        ] {
            let length = u64::from(rows) * row;
            let held = surface
                .get(offset as usize..(offset + length) as usize)
                .ok_or_else(|| Abort {
                    at: format!("{at}/{name}"),
                    failure: Failure::named(
                        "SurfaceTooShort",
                        format!(
                            "{} bytes for a plane of {length} at {offset}",
                            surface.len()
                        ),
                    ),
                })?;
            let layout = ByteLayout {
                region: Region::Buffer { offset, length },
                element,
                row_offset: 0,
                row_elements: elements,
                row_pitch: row as u32,
                rows,
                image_pitch: (row as u32) * rows,
                images: 1,
                gaps: Gaps::Compared,
            };
            node = node.with(Node::leaf(name, Observed::bytes(held.to_vec(), layout)));
        }
        Ok(node)
    }
}

impl Case for YCbCrConvertedTarget {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Metal announces nothing. A texture held as its planes states `plane-sample-conversion`,
        // which the rt side announces for every such texture it makes, and `rt6_samples` is a
        // fast-math module whose `half4` fill into a colour attachment announces that its output's
        // rounding may not be Metal's: declarations at the notices site alone, every byte still
        // compared exactly.
        // A loaded pass's codes outside its draw's box in the tiles it touches are Metal's
        // rewrite there and the runtime's own codes ([`LOADED_BOX`]).
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )];
        if self.kind.fills() && self.kind.fill() == FILL_HALF {
            allowances.push(crate::replay::notice_allowance(
                Degradation::HalfOutputFastMathBlend.code(),
            ));
        }
        allowances.extend(self.outside_box());
        allowances
    }

    fn asserted_notices(&self) -> Vec<Degradation> {
        // Every case's pass stores the target, which announces the device's conversion
        // (`RenderPassDescriptor::precision_notes`), as a written case's kernel does: each writes
        // each code as its plane's normalized value, which the device rounds to the code. The
        // suite declares the notice
        // (`replay::NATIVE_NOTES`), and the blend case's rows rest on it.
        vec![Degradation::DeviceColorConversion]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        if self.kind.fills() {
            shaders.extend(shader_refs(FILLS, &[VERTEX, self.kind.fill()])?);
        }
        if self.kind.written() {
            shaders.extend(shader_refs(PLANES, &[WRITE_FLOAT])?);
        }
        if self.rects() {
            let rects = Fixture::new(RECTS);
            let entry = match self.kind {
                Kind::Blend => SOLID,
                _ => READ,
            };
            shaders.extend(rects.shaders(&[&format!("{RECT}+{entry}")])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        if self.kind.fills() {
            inputs.extend(fixture_inputs("fills", FILLS)?);
            let colors = self.fill_colors();
            let pipeline = RenderPipelineSpec::new(VERTEX, self.kind.fill(), &colors);
            inputs.push(Input::bytes("pipeline/fill", &pipeline.words()));
            inputs.push(Input::bytes("buffer:values", &self.values()));
            inputs.push(Input::bytes("buffer:shape", &shape(self.size()[0], 1)));
        }
        if let Some(scissor) = self.scissor() {
            inputs.push(Input::bytes("scissor", &scissor.words()));
        }
        if self.rects() {
            let rects = Fixture::new(RECTS);
            inputs.push(Input {
                name: "rects:air".to_owned(),
                digest: crate::transcript::Digest::sha256(rects.text(RUNTIME_TEXT)?.as_bytes()),
            });
            inputs.push(Input {
                name: "rects:air-typed".to_owned(),
                digest: crate::transcript::Digest::sha256(rects.text(METAL_TEXT)?.as_bytes()),
            });
            inputs.push(Input::bytes("corners", &Self::corners()));
        }
        match self.kind {
            Kind::Blend => {
                let colors = self.blend_colors();
                let pipeline = RenderPipelineSpec::new(RECT, SOLID, &colors);
                inputs.push(Input::bytes("pipeline/blend", &pipeline.words()));
                inputs.push(Input::bytes("blended", &Self::blended()));
            }
            Kind::ReadBack => {
                let pipeline = RenderPipelineSpec::new(RECT, READ, &Self::READ_BACK_COLORS);
                inputs.push(Input::bytes("pipeline/read", &pipeline.words()));
                let spec = TargetSpec::plain(READ_BACK_FORMAT, self.size());
                inputs.push(Input::bytes("read-back", &spec.words()));
            }
            _ => {}
        }
        inputs.push(Input::bytes("target", &self.words()));
        inputs.push(Input::bytes("target:surface", &self.bytes()));
        if self.kind.written() {
            inputs.extend(fixture_inputs("planes", PLANES)?);
            inputs.push(Input::bytes("buffer:values", &self.values()));
            inputs.push(Input::bytes("buffer:shape", &shape(self.size()[0], 1)));
            return Ok(inputs);
        }
        inputs.push(Input::bytes(
            "target:attachment",
            &self.attachment(Handle(0)).words(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        if self.kind.written() {
            return self.write(side, sites);
        }
        let buffer = made(sites, "buffer/target", side.buffer(&self.bytes()))?;
        let target = made(
            sites,
            "target",
            side.plane_target(buffer, &self.texture(), TargetUsage::RenderTarget),
        )?;
        let mut steps = Vec::new();
        if self.kind.fills() {
            let library = fixture(FILLS, VERTEX).library(side, sites, "library/fills")?;
            let colors = self.fill_colors();
            let pipeline = made(
                sites,
                "pipeline/fill",
                side.render_pipeline(
                    library,
                    &RenderPipelineSpec::new(VERTEX, self.kind.fill(), &colors),
                ),
            )?;
            let values = made(sites, "buffer/values", side.buffer(&self.values()))?;
            let extent = made(
                sites,
                "buffer/shape",
                side.buffer(&shape(self.size()[0], 1)),
            )?;
            steps.push(RenderStep::Pipeline(pipeline));
            steps.push(RenderStep::FragmentBuffer {
                buffer: values,
                offset: 0,
                index: 0,
            });
            steps.push(RenderStep::FragmentBuffer {
                buffer: extent,
                offset: 0,
                index: 1,
            });
            if let Some(scissor) = self.scissor() {
                steps.push(RenderStep::Scissor(scissor));
            }
            steps.push(RenderStep::triangle());
        }
        let rects = match self.rects() {
            true => Some(Fixture::new(RECTS).library(side, sites, "library/rects")?),
            false => None,
        };
        if let (Kind::Blend, Some(library)) = (self.kind, rects) {
            let colors = self.blend_colors();
            let pipeline = made(
                sites,
                "pipeline/blend",
                side.render_pipeline(library, &RenderPipelineSpec::new(RECT, SOLID, &colors)),
            )?;
            steps.push(RenderStep::Pipeline(pipeline));
            steps.push(RenderStep::VertexBytes {
                bytes: Self::corners(),
                index: 0,
            });
            steps.push(RenderStep::FragmentBytes {
                bytes: Self::blended(),
                index: 0,
            });
            // The rectangle's first triangle alone: half the target.
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            });
        }
        let mut work = vec![RenderWork::Pass(
            RenderPass::clearing(vec![self.attachment(target)]).drawing(steps),
        )];
        let mut read_back = None;
        if let (Kind::ReadBack, Some(library)) = (self.kind, rects) {
            let pipeline = made(
                sites,
                "pipeline/read",
                side.render_pipeline(
                    library,
                    &RenderPipelineSpec::new(RECT, READ, &Self::READ_BACK_COLORS),
                ),
            )?;
            let size = self.size();
            let into = made(
                sites,
                "read-back-target",
                side.target(&TargetSpec::plain(READ_BACK_FORMAT, size)),
            )?;
            let out = made(
                sites,
                "buffer/read-back",
                side.zeroed_buffer(self.read_back_len()),
            )?;
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(into, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::VertexBytes {
                        bytes: Self::corners(),
                        index: 0,
                    },
                    RenderStep::FragmentTexture {
                        texture: target,
                        index: 0,
                    },
                    RenderStep::Draw {
                        primitive: PrimitiveType::Triangle,
                        first: 0,
                        count: 6,
                        instances: 1,
                    },
                ]),
            ));
            work.push(RenderWork::ReadTexture {
                texture: into,
                into: out,
                offset: 0,
                row_pitch: 16 * size[0],
                size,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            read_back = Some(out);
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        program(sites, "program", &outcome, &work);
        // A refused piece stops the case at the site `program` recorded its refusal at.
        let refused = (work.iter().zip(&outcome.refused))
            .find_map(|(piece, refused)| Some((piece, refused.as_ref()?)));
        if let Some((piece, failure)) = refused {
            return Err(Abort {
                at: format!("program/{}", piece.call()),
                failure: failure.clone(),
            });
        }
        let bytes = call(sites, "read/target", side.read_plane(target), |_| {
            Value::Absent
        })?;
        sites.push(self.planes("target-planes", &bytes)?);
        if let Some(out) = read_back {
            let bytes = call(
                sites,
                "read/read-back",
                side.read_buffer(out, 0, self.read_back_len()),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                "read-back",
                Observed::bytes(bytes, self.read_back_layout()),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The family's cases, as `all` makes them.
    fn cases() -> Vec<YCbCrConvertedTarget> {
        CASES
            .iter()
            .map(|&(name, surface, kind)| YCbCrConvertedTarget {
                name,
                surface,
                kind,
            })
            .collect()
    }

    /// A `half`'s value.
    fn half_value(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 if mantissa == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            e => (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
        }
    }

    /// Each case has a name of its own, and the name says its surface, matrix and kind.
    #[test]
    fn every_case_is_named_once_by_its_surface_matrix_and_kind() {
        let names: BTreeSet<_> = all().iter().map(|case| case.name()).collect();
        assert_eq!(names.len(), all().len());
        assert_eq!(names.len(), CASES.len());
        for case in cases() {
            let s = case.surface;
            let ostype = std::str::from_utf8(&s.ostype).expect("ASCII");
            let matrix = match s.matrix {
                YCbCrMatrix::Bt601 => "601",
                YCbCrMatrix::Bt709 => "709",
                _ => "2020",
            };
            let kind = match case.kind {
                Kind::Sweep => "",
                Kind::Float => "-float",
                Kind::Load => "-load",
                Kind::LoadDraw => "-load-draw",
                Kind::Clear => "-clear",
                Kind::Blend => "-blend",
                Kind::ReadBack => "-read-back",
                Kind::Pin(_) => "-pin",
                Kind::Partial => "-partial",
                Kind::Halves => "-halves",
                Kind::Written { floats: false } => "-written",
                Kind::Written { floats: true } => "-written-float",
            };
            let twin = match s.format {
                PixelFormat::YCBCR84202PSRGB
                | PixelFormat::YCBCR84442PSRGB
                | PixelFormat::YCBCR104202PSRGB
                | PixelFormat::YCBCR104442PSRGB => "-srgb",
                _ => "",
            };
            let expected = format!("ycbcr-converted-targets-{ostype}-{matrix}{twin}{kind}");
            assert_eq!(case.name, expected);
        }
    }

    /// The range is the OSType's: `420v`, `422v`, `444v`, `x420`, `x422` and `x444` video, `420f`,
    /// `444f`, `xf20`, `xf22` and `xf44` full.
    #[test]
    fn each_surface_s_range_is_its_ostype_s() {
        for case in cases() {
            let s = case.surface;
            let video = matches!(
                &s.ostype,
                b"420v" | b"422v" | b"444v" | b"x420" | b"x422" | b"x444"
            );
            let full = matches!(&s.ostype, b"420f" | b"444f" | b"xf20" | b"xf22" | b"xf44");
            assert!(video != full, "{}", case.name);
            assert_eq!(s.range == YCbCrRange::Video, video, "{}", case.name);
        }
    }

    /// Every surface's planes are its rows exactly, a whole number of 64 bytes, and the chroma
    /// plane holds a pair for each 2 x 2 texels of a 4:2:0 format, each 2 x 1 of a 4:2:2 one and
    /// each texel of a 4:4:4 one.
    #[test]
    fn every_surface_s_planes_are_its_rows() {
        for case in cases() {
            let [width, height] = case.size();
            let [luma, chroma] = case.rows();
            assert_eq!(luma % 64, 0, "{}", case.name);
            assert_eq!(chroma % 64, 0, "{}", case.name);
            let f = ycbcr_format(case.surface.format).expect("a two-plane format");
            let pairs = match f.subsampling.halved() {
                [true, true] => [width / 2, height / 2],
                [true, false] => [width / 2, height],
                _ => [width, height],
            };
            assert_eq!(case.pairs(), pairs, "{}", case.name);
            assert_eq!(case.bytes().len() as u64, case.len(), "{}", case.name);
        }
    }

    /// The fill draws one colour a texel, each a `half`'s exactly where the fill is the `half4`
    /// one, and the float cases' colours are off the `half` grid at three of every four texels.
    #[test]
    fn every_drawn_texel_has_its_colour() {
        for case in cases() {
            let [width, height] = case.size();
            let colours = case.colours();
            match case.kind.fills() || case.kind.written() {
                true => assert_eq!(colours.len(), (width * height) as usize, "{}", case.name),
                false => assert!(colours.is_empty(), "{}", case.name),
            }
            let half = |v: f32| {
                let back = half_value(half_bits(v));
                v.is_nan() && back.is_nan() || back == v
            };
            let off = colours
                .iter()
                .filter(|c| !c.iter().all(|&v| half(v)))
                .count();
            match case.kind {
                Kind::Float | Kind::Written { floats: true } => {
                    assert_eq!(off, 3 * colours.len() / 4, "{}", case.name)
                }
                _ => assert_eq!(off, 0, "{}", case.name),
            }
        }
    }

    /// The sweep's groups: the four ramps whole, then the specials, then the random groups, the
    /// last 64 in `[-0.5, 1.5]` and the others in `[0, 1]`.
    #[test]
    fn the_sweep_s_groups_are_its_ramps_specials_and_random_groups() {
        let [width, height] = SWEEP_SIZE.map(|n| n as usize);
        let groups = (width / 2) * (height / 2);
        let swept = sweep_groups(groups, &mut Random::of("test"));
        assert_eq!(swept.len(), groups);
        let ramps = 4 * (RAMP as usize + 1);
        let specials = SPECIALS.len() + 3 * PAST.len() + 12;
        for (at, group) in swept.iter().enumerate() {
            let whole = group
                .iter()
                .all(|c| c.map(f32::to_bits) == group[0].map(f32::to_bits));
            if at < ramps + specials {
                assert!(whole, "group {at}");
            }
            if at < ramps {
                let (channel, k) = (at / (RAMP as usize + 1), at % (RAMP as usize + 1));
                let v = k as f32 / RAMP as f32;
                let rgb = match channel {
                    3 => [v; 3],
                    c => {
                        let mut rgb = [0.0; 3];
                        rgb[c] = v;
                        rgb
                    }
                };
                assert_eq!(group[0], opaque(rgb), "ramp group {at}");
            } else if at >= ramps + specials {
                let wide = at >= groups - WIDE_GROUPS;
                let (low, high) = match wide {
                    true => (-0.5, 1.5),
                    false => (0.0, 1.0),
                };
                for c in group {
                    assert!(
                        c[..3].iter().all(|&v| (low..=high).contains(&v)),
                        "group {at}"
                    );
                    assert_eq!(c[3], 1.0);
                }
            }
        }
        assert!(groups - ramps - specials > 2000);
    }

    /// Each pin case's group is one colour of multiples of `1 / 2048` in `[0, 1]`, at which its
    /// open row's tables store at least two codes; each open row lists two tables or more, each
    /// storing every channel's own direction (luma's coefficients positive, the chroma row's
    /// largest its own channel's).
    #[test]
    fn every_pin_group_splits_its_row_s_tables() {
        for case in cases() {
            let Kind::Pin(open) = case.kind else {
                continue;
            };
            assert!(open.tables.len() >= 2, "{}", case.name);
            for t in open.tables {
                match open.output {
                    0 => assert!(t.iter().all(|&k| k > 0), "{}", case.name),
                    o => {
                        let own = [2, 0][o - 1];
                        assert!(t.iter().all(|&k| k <= t[own]), "{}", case.name);
                    }
                }
            }
            let [width, height] = case.size().map(|n| n as usize);
            let colours = case.colours();
            for gy in 0..height / 2 {
                for gx in 0..width / 2 {
                    let at = |t: usize| colours[(2 * gy + t / 2) * width + 2 * gx + t % 2];
                    let c = at(0);
                    assert!((1..4).all(|t| at(t) == c), "{}", case.name);
                    let n = [0, 1, 2].map(|i| {
                        let n = c[i] * 2048.0;
                        assert!(n.fract() == 0.0 && (0.0..=2048.0).contains(&n));
                        n as i64
                    });
                    assert!(open.splits(n), "{} group ({gx}, {gy})", case.name);
                }
            }
        }
    }

    /// The sweep lays group `g` at its 2 x 2 texels, row of groups by row of groups.
    #[test]
    fn the_sweep_lays_each_group_on_its_texels() {
        let [width, height] = SWEEP_SIZE.map(|n| n as usize);
        let groups = sweep_groups((width / 2) * (height / 2), &mut Random::of("lay"));
        let colours = sweep_colours(SWEEP_SIZE, &mut Random::of("lay"));
        for (at, group) in groups.iter().enumerate() {
            let (gx, gy) = (at % (width / 2), at / (width / 2));
            for (texel, colour) in group.iter().enumerate() {
                let (x, y) = (2 * gx + texel % 2, 2 * gy + texel / 2);
                assert_eq!(
                    colours[y * width + x].map(f32::to_bits),
                    colour.map(f32::to_bits),
                );
            }
        }
    }

    /// A loaded surface holds codes in every byte, a 10-bit one's words their low bits
    /// [`LOW_BITS`]; any other holds [`PAD`] alone.
    #[test]
    fn a_surface_holds_codes_where_it_is_loaded() {
        for case in cases() {
            let bytes = case.bytes();
            match (case.kind.loads(), case.code_bytes()) {
                (false, _) => assert!(bytes.iter().all(|&b| b == PAD), "{}", case.name),
                (true, 2) => assert!(
                    (bytes.as_chunks::<2>().0.iter())
                        .all(|&w| u16::from_le_bytes(w) & 0x3f == LOW_BITS),
                    "{}",
                    case.name
                ),
                (true, _) => assert!(bytes.iter().any(|&b| b != PAD), "{}", case.name),
            }
        }
    }
}
