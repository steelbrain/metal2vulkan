//! The two-plane YCbCr formats the runtime holds as their planes, over byte surfaces: what a
//! kernel's `read()` of each texel and its `sample()` through a sampler state answer.
//!
//! The formats are the three a consumer's guest met over full-range surfaces: `RGB8_420_2P` over a
//! `420f` surface, and `RGB8_444_2P` and `YCBCR8_444_2P` over `444f` ones. The runtime holds each
//! as an `R8Unorm` luma plane and an `RG8Unorm` chroma plane (`metal::format::plane_formats`), and
//! a function lowered for such a texture reads Metal's texel at a `read()` and converts the two
//! planes' samples at a `sample()` (`PrecisionNote::PlaneSampleConversion`). This family is
//! Metal's answer to both, recorded on the oracle, which the note's bound is taken from. The
//! `*-xf20` cases ask the same of `YCBCR10_420_2P` over a full-range `xf20` surface of their own
//! (`TEN_BIT`), each code in the high ten bits of a 16-bit word, which the runtime holds as an
//! `R16Unorm` luma plane and an `RG16Unorm` chroma plane; the byte surfaces' cases do not take it.
//! The `*-x420` cases ask the same of it over a video-range `x420` surface of BT.2020 (`X420`),
//! as a decoder's surface of a BT.2020 picture is: video range moves luma code 64 to black and 940
//! to white (chroma 512 plus or minus 448), and BT.2020's coefficients change which converted
//! texels clamp, so the full-range BT.601 surface's bound says nothing of it.
//! The `*-420v` and `*-420f` cases ask the same of `YCBCR8_420_2P`, the 4:2:0 byte format whose
//! texels Metal converts, over a video-range `420v` surface (`V420`) and a full-range `420f` one
//! (`F420`), each with no matrix attachment, which Metal reads as BT.601. The runtime holds it as
//! an `R8Unorm` luma plane and an `RG8Unorm` chroma plane, as it holds `RGB8_420_2P`.
//! The `*-x420-codes` and `*-xf20-codes` cases ask it of `RGB10_420_2P` over an `x420` and an
//! `xf20` surface (`CODES`), whose texels are the codes, which the runtime holds as it holds
//! `YCBCR10_420_2P`: its nearest samples under every address mode, and its linear samples where a
//! clamp to the edge is told from the mode's own answer.
//! The `*-srgb*` cases ask it of the `_sRGB` twins (`SRGB`), `YCBCR8_420_2P_sRGB` over a `420f`
//! surface, `YCBCR8_444_2P_sRGB` over a `444f` one and `YCBCR10_420_2P_sRGB` over an `xf20` one,
//! whose texels Metal reads through the sRGB curve and filters after it, by fractions of a texel to
//! 256ths; the runtime mixes four of those texels in the shader's floats, by the fractions themselves.
//!
//! Each surface is 12 by 6 texels of noise codes, or for [`GRADIENT`] of a smooth gradient, each
//! plane's rows 64 bytes apart. The
//! runtime takes a buffer standing for the surface and the range and matrix a consumer states
//! beside it (`PlaneTexture::conversion`, each case's own: full range and BT.601, which a `420f`,
//! `444f` or `xf20` surface with no matrix attachment carries, for the `*-x420` cases video range
//! and BT.2020, and for the `*-420v` cases video range and BT.601); the Metal side lays a real
//! IOSurface out as the buffer is, and attaches BT.2020 to the `x420` one as its
//! `IOSurfaceYCbCrMatrix` (`metal_surface.rs`).
//!
//! - [`READS`] reads every texel through `fpv_swz_read`. Metal's texel is a code or a step of
//!   `1 / 2048`, which the runtime answers exactly, so the reads compare bit for bit.
//! - The sample cases sample through `fpv_swz_sample` at positions a third of a texel apart, from
//!   a texel before the texture to a texel past it (the texel centres among them), under one
//!   sampler state each: nearest and linear, clamped to the edge, and linear under clamp to zero,
//!   each opaque border colour and repeat.
//! - The mirror cases (`MIRROR_NAMES`) sample linearly, and nearest, under mirrored repeat and
//!   under mirror clamp to edge, over every surface set, at positions a third of a texel apart
//!   from three texels before the texture to three texels past it (`MIRROR_MARGIN`): far enough
//!   that a 4:2:0 texture's chroma taps, on a plane of half the luma's texels, reach past its edge
//!   too, so a mirrored tap and a clamped one read different texels on both planes, and that a
//!   nearest sample two texels past an edge reads a texel a mirror and a clamp tell apart. Metal's
//!   answer (Apple M3 Max, macOS 27.0.1, record jobs 99681 linear and 99704
//!   nearest): every 4:2:0 texture, `RGB8_420_2P`, `YCBCR8_420_2P` and `YCBCR10_420_2P` over each
//!   of their surfaces, under both mirror modes and both filters, answers at every position past
//!   an edge texel's centre, on either axis, exactly the sample at that edge texel's centre: it
//!   clamps. The 4:4:4 textures mirror.
//! - [`GRADIENT`] samples as the linear edge case does, over surfaces whose codes ramp a few codes
//!   a texel along each axis, as a picture's do: the typical difference beside the noise codes'
//!   worst.
//! - The gather cases gather one component through `fpv_swz_gather_*` at the same positions: each
//!   of `x` to `w` clamped to the edge, and `x` under clamp to zero, the opaque-white border and
//!   repeat. Metal's gather is the four texels of the footprint, each Metal's texel.
//! - [`HANDLE_GATHER`] gathers an ordinary texture through an argument buffer while a two-plane
//!   texture lives ([`PlaneHandleGather`]).
//!
//! # Why it cannot fault a GPU
//!
//! Three surfaces of at most 768 bytes, one sampler state and at most three dispatches of 1,944
//! threads each, with no loop.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    made, Abort, ArgumentSlot, Bindings, Case, Failure, Input, MetalSource, PlaneTexture,
    SamplerSpec, Side, TextureRole, TextureSpec,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{ycbcr_format, ChromaSubsampling, YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{
    PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
};

/// The reads case's name.
pub const READS: &str = "ycbcr-plane-reads";

/// The gradient case's name.
pub const GRADIENT: &str = "ycbcr-plane-samples-gradient";

/// The fixture whose kernels read and sample, and their entries.
pub(super) const FIXTURE: &str = "fpv_swizzled_reads";
pub(super) const READ_ENTRY: &str = "fpv_swz_read";
pub(super) const SAMPLE_ENTRY: &str = "fpv_swz_sample";
/// The gathering kernels, of components `x` to `w`.
pub(super) const GATHER_ENTRIES: [&str; 4] = [
    "fpv_swz_gather_x",
    "fpv_swz_gather_y",
    "fpv_swz_gather_z",
    "fpv_swz_gather_w",
];

/// The texture's extent in texels: even, so a 4:2:0 chroma plane's rows hold whole pairs.
pub(super) const W: u64 = 12;
pub(super) const H: u64 = 6;
/// The bytes between rows of either plane.
const ROW: u64 = 64;
/// The chroma plane's first byte.
const CHROMA_AT: u64 = ROW * H;

/// A surface: its OSType, its format, and the seed of its codes.
type Surface = ([u8; 4], PixelFormat, u64);

/// The byte surfaces.
const SURFACES: [Surface; 3] = [
    (*b"420f", PixelFormat::RGB84202P, 6),
    (*b"444f", PixelFormat::RGB84442P, 7),
    (*b"444f", PixelFormat::YCBCR84442P, 8),
];

/// The 10-bit surface the `*-xf20` cases read alone.
const TEN_BIT: [Surface; 1] = [(*b"xf20", PixelFormat::YCBCR104202P, 10)];

/// The video-range 10-bit surface the `*-x420` cases read alone.
const X420: [Surface; 1] = [(*b"x420", PixelFormat::YCBCR104202P, 11)];

/// The video-range 8-bit 4:2:0 surface of the converted format the `*-420v` cases read alone.
const V420: [Surface; 1] = [(*b"420v", PixelFormat::YCBCR84202P, 12)];

/// The full-range 8-bit 4:2:0 surface of the converted format the `*-420f` cases read alone.
const F420: [Surface; 1] = [(*b"420f", PixelFormat::YCBCR84202P, 13)];

/// The video-range and the full-range 10-bit surface whose codes `RGB10_420_2P` reads.
const CODES_X420: [Surface; 1] = [(*b"x420", PixelFormat::RGB104202P, 14)];
const CODES_XF20: [Surface; 1] = [(*b"xf20", PixelFormat::RGB104202P, 15)];

/// The `_sRGB` twins, over a full-range surface each, which the `*-srgb*` cases read.
const SRGB: [Surface; 3] = [
    (*b"420f", PixelFormat::YCBCR84202PSRGB, 16),
    (*b"444f", PixelFormat::YCBCR84442PSRGB, 17),
    (*b"xf20", PixelFormat::YCBCR104202PSRGB, 18),
];

/// The most a channel of a linear sample of an `_sRGB` twin may be off Metal's, as the
/// `plane-sample-conversion` catalogue entry states it (docs/PRECISION-NOTES.md): the runtime mixes
/// the four texels Metal mixes by the coordinate's fractions, and Metal by those fractions to
/// 256ths.
///
/// The texels lie in `[0, 1]` after the curve, so the mix moves by at most what each fraction does:
/// `1 / 512` for the nearest 256th, on each of two axes, and `1 / 16384` for Metal's rounding of the
/// mix to `1 / 8192`. The positions, a third of a texel apart, have fractions `1 / 768` from a 256th,
/// where the four texels' slopes along the two axes add up to little more than 4 / 3: at most 0.0018 here.
const TWIN_MIX_BOUND: f64 = 1.0 / 256.0 + 1.0 / 16384.0;

/// The cases over [`CODES_X420`] and [`CODES_XF20`]: each one's name, its filter and address mode
/// (none for the reads), the component it gathers where it gathers, and its surfaces. The border
/// colour is opaque white, which no clamped texel of these surfaces holds in
/// every channel.
type AloneCase = (
    &'static str,
    Option<(SamplerMinMagFilter, SamplerAddressMode)>,
    Option<usize>,
    Set,
);
const CODES: [AloneCase; 18] = {
    use SamplerAddressMode as M;
    use SamplerMinMagFilter::{Linear, Nearest};
    const X420: Set = (&CODES_X420, (YCbCrRange::Video, YCbCrMatrix::Bt2020));
    const XF20: Set = (&CODES_XF20, FULL_BT601);
    let border = M::ClampToBorderColor;
    [
        ("ycbcr-plane-reads-x420-codes", None, None, X420),
        ("ycbcr-plane-reads-xf20-codes", None, None, XF20),
        (
            "ycbcr-plane-samples-x420-codes-nearest",
            Some((Nearest, M::ClampToEdge)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-xf20-codes-nearest",
            Some((Nearest, M::ClampToEdge)),
            None,
            XF20,
        ),
        (
            "ycbcr-plane-samples-x420-codes-nearest-zero",
            Some((Nearest, M::ClampToZero)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-nearest-white",
            Some((Nearest, border)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-nearest-repeat",
            Some((Nearest, M::Repeat)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-nearest-mirror",
            Some((Nearest, M::MirrorRepeat)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-nearest-mirror-edge",
            Some((Nearest, M::MirrorClampToEdge)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-edge",
            Some((Linear, M::ClampToEdge)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-white",
            Some((Linear, border)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-mirror",
            Some((Linear, M::MirrorRepeat)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-samples-x420-codes-mirror-edge",
            Some((Linear, M::MirrorClampToEdge)),
            None,
            X420,
        ),
        (
            "ycbcr-plane-gathers-x420-codes-x",
            Some((Linear, M::ClampToEdge)),
            Some(0),
            X420,
        ),
        (
            "ycbcr-plane-gathers-x420-codes-y",
            Some((Linear, M::ClampToEdge)),
            Some(1),
            X420,
        ),
        (
            "ycbcr-plane-gathers-x420-codes-z",
            Some((Linear, M::ClampToEdge)),
            Some(2),
            X420,
        ),
        (
            "ycbcr-plane-gathers-x420-codes-x-white",
            Some((Linear, border)),
            Some(0),
            X420,
        ),
        (
            "ycbcr-plane-gathers-x420-codes-x-mirror",
            Some((Linear, M::MirrorRepeat)),
            Some(0),
            X420,
        ),
    ]
};

/// The cases over [`SRGB`], as [`CODES`] are: Metal reads a twin's texels through the sRGB curve
/// and filters what it read.
const ENCODED: [AloneCase; 13] = {
    use SamplerAddressMode as M;
    use SamplerMinMagFilter::{Linear, Nearest};
    const SET: Set = (&SRGB, FULL_BT601);
    let border = M::ClampToBorderColor;
    [
        ("ycbcr-plane-reads-srgb", None, None, SET),
        (
            "ycbcr-plane-samples-srgb-nearest",
            Some((Nearest, M::ClampToEdge)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-nearest-white",
            Some((Nearest, border)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-nearest-mirror",
            Some((Nearest, M::MirrorRepeat)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-nearest-mirror-edge",
            Some((Nearest, M::MirrorClampToEdge)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-edge",
            Some((Linear, M::ClampToEdge)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-zero",
            Some((Linear, M::ClampToZero)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-white",
            Some((Linear, border)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-repeat",
            Some((Linear, M::Repeat)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-mirror",
            Some((Linear, M::MirrorRepeat)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-samples-srgb-mirror-edge",
            Some((Linear, M::MirrorClampToEdge)),
            None,
            SET,
        ),
        (
            "ycbcr-plane-gathers-srgb-x",
            Some((Linear, M::ClampToEdge)),
            Some(0),
            SET,
        ),
        (
            "ycbcr-plane-gathers-srgb-x-white",
            Some((Linear, border)),
            Some(0),
            SET,
        ),
    ]
};

/// The surfaces a case reads and the conversion stated beside each.
type Set = (&'static [Surface], Conversion);

/// A range and matrix a consumer states beside a surface.
type Conversion = (YCbCrRange, YCbCrMatrix);

/// A full-range OSType's, with no matrix attachment, which Metal reads as BT.601: the byte
/// surfaces', the `xf20` and `420f` surfaces' and the handle case's.
const FULL_BT601: Conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);

/// A video-range OSType's with no matrix attachment: the `420v` surface's.
const VIDEO_BT601: Conversion = (YCbCrRange::Video, YCbCrMatrix::Bt601);

/// The texels past each edge the mirror cases' positions reach, where every other case's reach
/// one.
const MIRROR_MARGIN: u64 = 3;

/// The mirror cases' names of each surface set in turn (the byte surfaces, `xf20`, `x420`, `420v`
/// and `420f`), in [`MIRROR_STATES`]' order: linear under mirrored repeat and under mirror clamp
/// to edge, then nearest under each.
const MIRROR_NAMES: [[&str; 4]; 5] = [
    [
        "ycbcr-plane-samples-mirror",
        "ycbcr-plane-samples-mirror-edge",
        "ycbcr-plane-samples-mirror-nearest",
        "ycbcr-plane-samples-mirror-edge-nearest",
    ],
    [
        "ycbcr-plane-samples-xf20-mirror",
        "ycbcr-plane-samples-xf20-mirror-edge",
        "ycbcr-plane-samples-xf20-mirror-nearest",
        "ycbcr-plane-samples-xf20-mirror-edge-nearest",
    ],
    [
        "ycbcr-plane-samples-x420-mirror",
        "ycbcr-plane-samples-x420-mirror-edge",
        "ycbcr-plane-samples-x420-mirror-nearest",
        "ycbcr-plane-samples-x420-mirror-edge-nearest",
    ],
    [
        "ycbcr-plane-samples-420v-mirror",
        "ycbcr-plane-samples-420v-mirror-edge",
        "ycbcr-plane-samples-420v-mirror-nearest",
        "ycbcr-plane-samples-420v-mirror-edge-nearest",
    ],
    [
        "ycbcr-plane-samples-420f-mirror",
        "ycbcr-plane-samples-420f-mirror-edge",
        "ycbcr-plane-samples-420f-mirror-nearest",
        "ycbcr-plane-samples-420f-mirror-edge-nearest",
    ],
];

/// The mirror cases' filters and address modes, in [`MIRROR_NAMES`]' order.
const MIRROR_STATES: [(SamplerMinMagFilter, SamplerAddressMode); 4] = [
    (
        SamplerMinMagFilter::Linear,
        SamplerAddressMode::MirrorRepeat,
    ),
    (
        SamplerMinMagFilter::Linear,
        SamplerAddressMode::MirrorClampToEdge,
    ),
    (
        SamplerMinMagFilter::Nearest,
        SamplerAddressMode::MirrorRepeat,
    ),
    (
        SamplerMinMagFilter::Nearest,
        SamplerAddressMode::MirrorClampToEdge,
    ),
];

/// Positions a third of a texel apart on each axis, from a texel before the texture to a texel
/// past it.
pub(super) const COLUMNS: u64 = columns(1);
pub(super) const ROWS: u64 = rows(1);
const POSITIONS: u64 = COLUMNS * ROWS;

/// The positions a third of a texel apart along a row, from `margin` texels before the texture to
/// `margin` texels past it.
const fn columns(margin: u64) -> u64 {
    3 * (W + 2 * margin)
}

/// The same down a column.
const fn rows(margin: u64) -> u64 {
    3 * (H + 2 * margin)
}

/// The texels the texture holds, each read once.
const TEXELS: u64 = W * H;

/// The threads in a threadgroup of each dispatch.
pub(super) const GROUP: u32 = 64;

/// The byte the read-back buffers hold before the dispatches.
pub(super) const BLANK: u8 = 0xab;

/// What a surface's codes are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Content {
    /// Noise, from the surface's seed.
    Noise,
    /// A smooth gradient ([`gradient_codes`]).
    Gradient,
}

/// One case: the reads, or the samples or a component's gathers (`gather`, its index from `x`)
/// through one sampler state, over surfaces of one content, each of the case's range and matrix,
/// at positions from `margin` texels before the texture to `margin` texels past it.
pub struct YCbCrPlaneSamples {
    name: &'static str,
    sampler: Option<SamplerSpec>,
    content: Content,
    gather: Option<usize>,
    surfaces: &'static [Surface],
    conversion: Conversion,
    margin: u64,
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let linear = SamplerSpec::filtered(SamplerMinMagFilter::Linear);
    let border = linear.addressed(SamplerAddressMode::ClampToBorderColor);
    let noise = [
        (READS, None),
        (
            "ycbcr-plane-samples-nearest",
            Some(
                SamplerSpec::filtered(SamplerMinMagFilter::Nearest)
                    .addressed(SamplerAddressMode::ClampToEdge),
            ),
        ),
        (
            "ycbcr-plane-samples-edge",
            Some(linear.addressed(SamplerAddressMode::ClampToEdge)),
        ),
        (
            "ycbcr-plane-samples-zero",
            Some(linear.addressed(SamplerAddressMode::ClampToZero)),
        ),
        (
            "ycbcr-plane-samples-black",
            Some(border.bordered(SamplerBorderColor::OpaqueBlack)),
        ),
        (
            "ycbcr-plane-samples-white",
            Some(border.bordered(SamplerBorderColor::OpaqueWhite)),
        ),
        (
            "ycbcr-plane-samples-repeat",
            Some(linear.addressed(SamplerAddressMode::Repeat)),
        ),
    ]
    .map(|(name, sampler)| (name, sampler, Content::Noise));
    let gradient = (
        GRADIENT,
        Some(linear.addressed(SamplerAddressMode::ClampToEdge)),
        Content::Gradient,
    );
    let edge = linear.addressed(SamplerAddressMode::ClampToEdge);
    let gathers = [
        ("ycbcr-plane-gathers-x", edge, 0),
        ("ycbcr-plane-gathers-y", edge, 1),
        ("ycbcr-plane-gathers-z", edge, 2),
        ("ycbcr-plane-gathers-w", edge, 3),
        (
            "ycbcr-plane-gathers-x-zero",
            linear.addressed(SamplerAddressMode::ClampToZero),
            0,
        ),
        (
            "ycbcr-plane-gathers-x-white",
            border.bordered(SamplerBorderColor::OpaqueWhite),
            0,
        ),
        (
            "ycbcr-plane-gathers-x-repeat",
            linear.addressed(SamplerAddressMode::Repeat),
            0,
        ),
    ]
    .map(|(name, sampler, component)| {
        Box::new(YCbCrPlaneSamples {
            name,
            sampler: Some(sampler),
            content: Content::Noise,
            gather: Some(component),
            surfaces: &SURFACES,
            conversion: FULL_BT601,
            margin: 1,
        }) as Box<dyn Case>
    });
    // The reads and samples of a surface set read alone, under the byte surfaces' states, by names
    // of their own, in `noise`'s order and then the gradient's.
    let alone = |names: [&'static str; 8], surfaces: &'static [Surface], conversion| {
        (noise.into_iter().chain([gradient])).zip(names).map(
            move |((_, sampler, content), name)| {
                Box::new(YCbCrPlaneSamples {
                    name,
                    sampler,
                    content,
                    gather: None,
                    surfaces,
                    conversion,
                    margin: 1,
                }) as Box<dyn Case>
            },
        )
    };
    // The 10-bit surface's.
    let ten_bit = alone(
        [
            "ycbcr-plane-reads-xf20",
            "ycbcr-plane-samples-xf20-nearest",
            "ycbcr-plane-samples-xf20-edge",
            "ycbcr-plane-samples-xf20-zero",
            "ycbcr-plane-samples-xf20-black",
            "ycbcr-plane-samples-xf20-white",
            "ycbcr-plane-samples-xf20-repeat",
            "ycbcr-plane-samples-xf20-gradient",
        ],
        &TEN_BIT,
        FULL_BT601,
    );
    // The same over the video-range BT.2020 surface.
    let x420 = alone(
        [
            "ycbcr-plane-reads-x420",
            "ycbcr-plane-samples-x420-nearest",
            "ycbcr-plane-samples-x420-edge",
            "ycbcr-plane-samples-x420-zero",
            "ycbcr-plane-samples-x420-black",
            "ycbcr-plane-samples-x420-white",
            "ycbcr-plane-samples-x420-repeat",
            "ycbcr-plane-samples-x420-gradient",
        ],
        &X420,
        (YCbCrRange::Video, YCbCrMatrix::Bt2020),
    );
    // `YCBCR8_420_2P` over the video-range `420v` surface, and over the full-range `420f` one.
    let v420 = alone(
        [
            "ycbcr-plane-reads-420v",
            "ycbcr-plane-samples-420v-nearest",
            "ycbcr-plane-samples-420v-edge",
            "ycbcr-plane-samples-420v-zero",
            "ycbcr-plane-samples-420v-black",
            "ycbcr-plane-samples-420v-white",
            "ycbcr-plane-samples-420v-repeat",
            "ycbcr-plane-samples-420v-gradient",
        ],
        &V420,
        VIDEO_BT601,
    );
    let f420 = alone(
        [
            "ycbcr-plane-reads-420f",
            "ycbcr-plane-samples-420f-nearest",
            "ycbcr-plane-samples-420f-edge",
            "ycbcr-plane-samples-420f-zero",
            "ycbcr-plane-samples-420f-black",
            "ycbcr-plane-samples-420f-white",
            "ycbcr-plane-samples-420f-repeat",
            "ycbcr-plane-samples-420f-gradient",
        ],
        &F420,
        FULL_BT601,
    );
    // The mirror modes, linear and nearest, over each surface set in `MIRROR_NAMES`' order.
    let sets: [(&'static [Surface], Conversion); 5] = [
        (&SURFACES, FULL_BT601),
        (&TEN_BIT, FULL_BT601),
        (&X420, (YCbCrRange::Video, YCbCrMatrix::Bt2020)),
        (&V420, VIDEO_BT601),
        (&F420, FULL_BT601),
    ];
    let mirrors =
        sets.into_iter()
            .zip(MIRROR_NAMES)
            .flat_map(move |((surfaces, conversion), names)| {
                MIRROR_STATES
                    .into_iter()
                    .zip(names)
                    .map(move |((filter, mode), name)| {
                        Box::new(YCbCrPlaneSamples {
                            name,
                            sampler: Some(SamplerSpec::filtered(filter).addressed(mode)),
                            content: Content::Noise,
                            gather: None,
                            surfaces,
                            conversion,
                            margin: MIRROR_MARGIN,
                        }) as Box<dyn Case>
                    })
            });
    let codes = CODES.into_iter().chain(ENCODED);
    let codes = codes.map(|(name, state, gather, (surfaces, conversion))| {
        let sampler = state.map(|(filter, mode)| {
            let sampler = SamplerSpec::filtered(filter).addressed(mode);
            match mode {
                SamplerAddressMode::ClampToBorderColor => {
                    sampler.bordered(SamplerBorderColor::OpaqueWhite)
                }
                _ => sampler,
            }
        });
        Box::new(YCbCrPlaneSamples {
            name,
            sampler,
            content: Content::Noise,
            gather,
            surfaces,
            conversion,
            margin: MIRROR_MARGIN,
        }) as Box<dyn Case>
    });
    noise
        .into_iter()
        .chain([gradient])
        .map(|(name, sampler, content)| {
            Box::new(YCbCrPlaneSamples {
                name,
                sampler,
                content,
                gather: None,
                surfaces: &SURFACES,
                conversion: FULL_BT601,
                margin: 1,
            }) as Box<dyn Case>
        })
        .chain(gathers)
        .chain([Box::new(PlaneHandleGather) as Box<dyn Case>])
        .chain(ten_bit)
        .chain(x420)
        .chain(v420)
        .chain(f420)
        .chain(mirrors)
        .chain(codes)
        .collect()
}

/// The codes of a smooth gradient at luma texel `(x, y)` (a chroma texel's luma position on a
/// subsampled plane): luma `32 + 14 x + 9 y`, Cb `96 + 5 x + 3 y`, Cr `160 - 4 x + 5 y`, each
/// within a byte over the texture.
fn gradient_codes(x: u64, y: u64) -> [u8; 3] {
    let code = |v: u64| u8::try_from(v).unwrap_or(u8::MAX);
    [
        code(32 + 14 * x + 9 * y),
        code(96 + 5 * x + 3 * y),
        code(160 + 5 * y - 4 * x),
    ]
}

/// A 64-bit LCG, the generator of the surfaces' codes.
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u8
    }
}

/// The rows and the pairs a row of `format`'s chroma plane holds: half the texture's of each on a
/// 4:2:0 surface, the texture's own on a 4:4:4 one.
fn chroma_extent(format: PixelFormat) -> (u64, u64) {
    match ycbcr_format(format).map(|f| f.subsampling) {
        Some(ChromaSubsampling::Chroma420) => (H / 2, W / 2),
        _ => (H, W),
    }
}

/// The surface buffer's length: the chroma plane's rows end it.
fn length(format: PixelFormat) -> usize {
    (CHROMA_AT + ROW * chroma_extent(format).0) as usize
}

/// The bytes a code of `format` takes: one for an 8-bit format, a 16-bit word for a 10-bit one.
fn code_bytes(format: PixelFormat) -> u64 {
    match ycbcr_format(format).map(|f| f.bits) {
        Some(10) => 2,
        _ => 1,
    }
}

/// The bytes of a surface of `format` of `content`: every luma code and every chroma pair's Cb and
/// Cr codes noise from generator `seed`, or the gradient's ([`gradient_codes`]), every byte past a
/// plane's codes `0xa5`. A 10-bit code is a little-endian 16-bit word with the code in its high
/// ten bits, as CoreVideo's 10-bit biplanar formats hold it: noise from two of the generator's
/// bytes, the high one's eight bits and the low one's top two, and the gradient's code four
/// times its byte's.
fn surface_bytes(format: PixelFormat, seed: u64, content: Content) -> Vec<u8> {
    let mut random = Random(seed);
    let mut bytes = vec![0xa5; length(format)];
    let width = code_bytes(format);
    let mut put = |bytes: &mut Vec<u8>, at: u64, gradient: u8| {
        let at = at as usize;
        match (width, content) {
            (1, Content::Noise) => bytes[at] = random.next(),
            (1, Content::Gradient) => bytes[at] = gradient,
            (_, Content::Noise) => {
                let code = u16::from(random.next()) << 2 | u16::from(random.next() >> 6);
                bytes[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes());
            }
            (_, Content::Gradient) => {
                let code = u16::from(gradient) << 2;
                bytes[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes());
            }
        }
    };
    for y in 0..H {
        for x in 0..W {
            put(&mut bytes, y * ROW + x * width, gradient_codes(x, y)[0]);
        }
    }
    let (rows, pairs) = chroma_extent(format);
    let (across, down) = (W / pairs, H / rows);
    for y in 0..rows {
        for x in 0..2 * pairs {
            let [_, cb, cr] = gradient_codes(x / 2 * across, y * down);
            let gradient = if x % 2 == 0 { cb } else { cr };
            put(&mut bytes, CHROMA_AT + y * ROW + x * width, gradient);
        }
    }
    bytes
}

/// The words the input fingerprint takes of a case's `conversion`.
fn conversion_words(conversion: Conversion) -> [u8; 2] {
    let range = match conversion.0 {
        YCbCrRange::Video => 0,
        _ => 1,
    };
    let matrix = match conversion.1 {
        YCbCrMatrix::Bt601 => 0,
        YCbCrMatrix::Bt709 => 1,
        _ => 2,
    };
    [range, matrix]
}

/// The texels the reads case reads, row by row, as the `uint2`s its kernel reads.
pub(super) fn texels() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(TEXELS as usize * 8);
    for y in 0..H as u32 {
        for x in 0..W as u32 {
            bytes.extend(x.to_le_bytes());
            bytes.extend(y.to_le_bytes());
        }
    }
    bytes
}

/// The positions, row by row, as the `float2`s the sampling kernel reads: normalized, at texel
/// coordinates `-1 + (k + 1/2) / 3` on each axis.
pub(super) fn positions() -> Vec<u8> {
    positions_within(1)
}

/// The positions from `margin` texels before the texture to `margin` texels past it, row by row:
/// normalized, at texel coordinates `-margin + (k + 1/2) / 3` on each axis.
fn positions_within(margin: u64) -> Vec<u8> {
    let at = |k: u64, n: u64| ((-(margin as f64) + (k as f64 + 0.5) / 3.0) / n as f64) as f32;
    let (columns, rows) = (columns(margin), rows(margin));
    let mut bytes = Vec::with_capacity((columns * rows) as usize * 8);
    for j in 0..rows {
        for i in 0..columns {
            bytes.extend(at(i, W).to_le_bytes());
            bytes.extend(at(j, H).to_le_bytes());
        }
    }
    bytes
}

/// The layout a kernel's `float4`s are read under: `rows` rows of `columns` texels or positions,
/// so a diff names the texel or the position and the channel.
pub(super) fn layout(columns: u64, rows: u64) -> ByteLayout {
    let row_pitch = (columns * 16) as u32;
    // A row's `float4`s fill it, so there is nothing between them.
    ByteLayout::rows(
        rows as u32,
        Element::F32,
        (columns * 4) as u32,
        row_pitch,
        Gaps::Ignored,
    )
}

impl YCbCrPlaneSamples {
    /// The kernel the case runs, and the threads, columns and rows of its dispatch's results.
    fn dispatch(&self) -> (&'static str, u64, u64) {
        let gather = self.gather.and_then(|c| GATHER_ENTRIES.get(c));
        let (columns, rows) = (columns(self.margin), rows(self.margin));
        match (self.sampler, gather) {
            (None, _) => (READ_ENTRY, W, H),
            (Some(_), None) => (SAMPLE_ENTRY, columns, rows),
            (Some(_), Some(&entry)) => (entry, columns, rows),
        }
    }
}

impl Case for YCbCrPlaneSamples {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Metal announces nothing. A texture held as its planes states `plane-sample-conversion`
        // (`Texture::precision_note`), which the rt side announces for every texture it makes; a
        // sample through the fixture's runtime sampler slot `pixel-sampler-scaling`
        // (`crate::replay::pixel_sampler_scaling_notice` holds why); and an opaque-black border is
        // the sampler state's own note (`SamplerState::precision_note`). Each is a declaration at
        // the notices site alone: every value still compares exactly, but a linear sample's of an
        // `_sRGB` twin (below).
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )];
        let Some(sampler) = self.sampler else {
            return allowances;
        };
        allowances.push(crate::replay::pixel_sampler_scaling_notice());
        if sampler.border_color == SamplerBorderColor::OpaqueBlack {
            allowances.push(crate::replay::notice_allowance(
                Degradation::SwizzledOpaqueBlackBorder.code(),
            ));
        }
        // The shader mixes a twin's four texels in `f32`, and the note's entry bounds the mix.
        if sampler.mag_filter == SamplerMinMagFilter::Linear && self.gather.is_none() {
            let twins = (self.surfaces.iter()).filter(|surface| SRGB.contains(surface));
            allowances.extend(twins.map(|(_, format, _)| {
                Allowance::new(
                    format!("case/texels/{format:?}"),
                    Loosening::Absolute(TWIN_MIX_BOUND),
                    Justification::notice(Degradation::PlaneSampleConversion),
                )
            }));
        }
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let (entry, _, _) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        fixture.shaders(&[entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let (entry, _, _) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        let mut inputs = vec![
            Input {
                name: "air:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("conversion", &conversion_words(self.conversion)),
        ];
        for &(ostype, format, seed) in self.surfaces {
            let name = format!("{format:?}");
            inputs.push(Input::bytes(format!("ostype:{name}"), &ostype));
            inputs.push(Input::bytes(
                format!("format:{name}"),
                &format.as_raw().to_le_bytes(),
            ));
            inputs.push(Input::bytes(
                format!("surface:{name}"),
                &surface_bytes(format, seed, self.content),
            ));
        }
        match self.sampler {
            None => inputs.push(Input::bytes("texels", &texels())),
            Some(sampler) => {
                inputs.push(Input::bytes("sampler", &sampler.words()));
                inputs.push(Input::bytes("positions", &positions_within(self.margin)));
            }
        }
        if let Some(component) = self.gather {
            inputs.push(Input::bytes("gather", &[component as u8]));
        }
        inputs.push(Input::bytes("buffer:blank", &[BLANK]));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let (entry, columns, rows) = self.dispatch();
        let fixture = Fixture {
            name: FIXTURE,
            entry,
        };
        let library = fixture.library(side, sites, "library")?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, entry))?;
        let sampler = match &self.sampler {
            None => None,
            Some(spec) => Some(made(sites, "sampler", side.sampler(spec))?),
        };
        let at = match self.sampler {
            None => texels(),
            Some(_) => positions_within(self.margin),
        };
        let at = made(sites, "positions", side.buffer(&at))?;
        let threads = columns * rows;
        let length = threads as usize * 16;
        for &(ostype, format, seed) in self.surfaces {
            let name = format!("{format:?}");
            let surface = made(
                sites,
                &format!("surface/{name}"),
                side.buffer(&surface_bytes(format, seed, self.content)),
            )?;
            let texture = made(
                sites,
                &format!("texture/{name}"),
                side.plane_texture(
                    surface,
                    &PlaneTexture {
                        ostype: Some(ostype),
                        format: format.as_raw(),
                        size: [W as u32, H as u32],
                        plane: 0,
                        planes: [(0, ROW), (CHROMA_AT, ROW)],
                        conversion: Some(self.conversion),
                    },
                ),
            )?;
            let output = made(
                sites,
                &format!("output/{name}"),
                side.buffer(&vec![BLANK; length]),
            )?;
            let textures = [texture];
            let buffers = [output, at];
            let samplers: Vec<_> = sampler.into_iter().collect();
            let command_buffer = made(
                sites,
                &format!("dispatch/{name}"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&textures, &buffers).sampled(&samplers),
                    &[],
                    [threads as u32, 1, 1],
                    [GROUP, 1, 1],
                ),
            )?;
            let status = made(sites, &format!("status/{name}"), side.wait(command_buffer))?;
            if status != Value::unit_variant("Completed") {
                return Err(Abort {
                    at: format!("status/{name}"),
                    failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                });
            }
            let bytes = made(
                sites,
                &format!("read-back/{name}"),
                side.read_buffer(output, 0, length),
            )?;
            // The values whole, with no digest beside them: a difference is then counted and
            // measured element by element, which is what the note's bound is read from.
            sites.push(Node::leaf(
                format!("texels/{name}"),
                Observed::bytes(bytes, layout(columns, rows)),
            ));
        }
        Ok(())
    }
}

/// The handle case's name.
pub const HANDLE_GATHER: &str = "ycbcr-plane-handle-gather";

/// The fixture whose kernel gathers the texture an argument buffer holds, and its entry.
const HANDLE_FIXTURE: &str = "px_edges";
const HANDLE_ENTRY: &str = "pe_argument_gather";

/// The seed of the `RGBA8Unorm` texture's bytes.
const RGBA_SEED: u64 = 9;

/// [`HANDLE_GATHER`]: a kernel gathers red of an `RGBA8Unorm` texture of 12 by 6 texels of noise
/// bytes that an argument buffer holds beside a sampler state (linear, clamped to the edge), at the
/// sample cases' positions, while an `RGB8_420_2P` texture over a `420f` surface lives. Nothing
/// reads the two-plane texture; a runtime that reaches textures through handles while one lives
/// lowers the kernel for it, and the gather of the ordinary texture is Metal's either way.
pub struct PlaneHandleGather;

impl PlaneHandleGather {
    /// The `RGBA8Unorm` texture's bytes, row by row.
    fn rgba() -> Vec<u8> {
        let mut random = Random(RGBA_SEED);
        (0..W * H * 4).map(|_| random.next()).collect()
    }

    /// The sampler state the argument buffer holds.
    fn sampler() -> SamplerSpec {
        SamplerSpec::filtered(SamplerMinMagFilter::Linear)
            .addressed(SamplerAddressMode::ClampToEdge)
            .for_argument_buffer()
    }

    fn fixture() -> Fixture {
        Fixture {
            name: HANDLE_FIXTURE,
            entry: HANDLE_ENTRY,
        }
    }
}

impl Case for PlaneHandleGather {
    fn name(&self) -> &'static str {
        HANDLE_GATHER
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The two-plane texture's note, which the rt side announces for the texture it keeps, and
        // `argument-pixel-sampler-scaling`, which a function announces for a sampler it reads from
        // an argument buffer, whose state it does not know where it is made (measured on the RX
        // 7900 XTX, RADV): declarations at the notices site alone, every gathered value still
        // compared exactly.
        vec![
            crate::replay::notice_allowance(Degradation::PlaneSampleConversion.code()),
            crate::replay::notice_allowance(Degradation::ArgumentPixelSamplerScaling.code()),
        ]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Self::fixture();
        fixture.shaders(&[HANDLE_ENTRY])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Self::fixture();
        let (ostype, format, seed) = SURFACES[0];
        let name = format!("{format:?}");
        Ok(vec![
            Input {
                name: "air:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("conversion", &conversion_words(FULL_BT601)),
            Input::bytes(format!("ostype:{name}"), &ostype),
            Input::bytes(format!("format:{name}"), &format.as_raw().to_le_bytes()),
            Input::bytes(
                format!("surface:{name}"),
                &surface_bytes(format, seed, Content::Noise),
            ),
            Input::bytes("rgba", &Self::rgba()),
            Input::bytes("sampler", &Self::sampler().words()),
            Input::bytes("positions", &positions()),
            Input::bytes("buffer:blank", &[BLANK]),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Self::fixture().library(side, sites, "library")?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, HANDLE_ENTRY),
        )?;
        let (ostype, format, seed) = SURFACES[0];
        let name = format!("{format:?}");
        let surface = made(
            sites,
            &format!("surface/{name}"),
            side.buffer(&surface_bytes(format, seed, Content::Noise)),
        )?;
        // Kept alive through the dispatch, and read by nothing.
        made(
            sites,
            &format!("texture/{name}"),
            side.plane_texture(
                surface,
                &PlaneTexture {
                    ostype: Some(ostype),
                    format: format.as_raw(),
                    size: [W as u32, H as u32],
                    plane: 0,
                    planes: [(0, ROW), (CHROMA_AT, ROW)],
                    conversion: Some(FULL_BT601),
                },
            ),
        )?;
        let texture = made(
            sites,
            "texture/RGBA8Unorm",
            side.texture_2d_in_role(
                &TextureSpec::new(
                    PixelFormat::RGBA8Unorm,
                    [W as u32, H as u32],
                    4 * W as u32,
                    TextureRole::Read,
                ),
                &Self::rgba(),
            ),
        )?;
        let sampler = made(sites, "sampler", side.sampler(&Self::sampler()))?;
        let arguments = made(
            sites,
            "argument-buffer",
            side.argument_buffer(&[
                ArgumentSlot::Texture(texture),
                ArgumentSlot::Sampler(sampler),
            ]),
        )?;
        let at = made(sites, "positions", side.buffer(&positions()))?;
        let length = POSITIONS as usize * 16;
        let output = made(sites, "output", side.buffer(&vec![BLANK; length]))?;
        // The kernel takes the positions at 0, its output at 1 and the argument buffer at 3; the
        // positions stand at 2, which it does not read.
        let buffers = [at, output, at, arguments];
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::new(&[], &buffers),
                &[],
                [POSITIONS as u32, 1, 1],
                [GROUP, 1, 1],
            ),
        )?;
        let status = made(sites, "status", side.wait(command_buffer))?;
        if status != Value::unit_variant("Completed") {
            return Err(Abort {
                at: "status".to_owned(),
                failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
            });
        }
        let bytes = made(sites, "read-back", side.read_buffer(output, 0, length))?;
        sites.push(Node::leaf(
            "texels/RGBA8Unorm",
            Observed::bytes(bytes, layout(COLUMNS, ROWS)),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The family is the reads, six sampler states' samples over noise codes, the linear edge
    /// state's over a gradient, gathers of each component under the edge state and of `x` under
    /// clamp to zero, the white border and repeat, and the gather through a handle, each a distinct
    /// input, over surfaces of the three formats the runtime holds as byte planes, whose rows hold
    /// their codes; the reads and the eight samples' cases again over each 10-bit surface alone,
    /// full range and video range, whose rows hold its 16-bit words, and over each `YCBCR8_420_2P`
    /// surface alone, video range and full range; the two mirror modes' linear and nearest
    /// samples over each of those five surface sets; the cases of `CODES`; and the thirteen of the
    /// `_sRGB` twins. The byte surfaces' bytes are as they were.
    #[test]
    fn the_cases_ask_each_state_over_each_surface_set() {
        let cases = all();
        assert_eq!(cases.len(), 68 + CODES.len() + 13);
        for (stem, count) in [
            ("-xf20", 14),
            ("-x420", 28),
            ("-420v", 12),
            ("-420f", 12),
            ("-codes", 18),
            ("-srgb", 13),
        ] {
            let named = cases.iter().filter(|c| c.name().contains(stem)).count();
            assert_eq!(named, count, "{stem}");
        }
        let mirrors = cases
            .iter()
            .filter(|c| c.name().contains("-mirror"))
            .filter(|c| !c.name().contains("-codes") && !c.name().contains("-srgb"))
            .count();
        assert_eq!(mirrors, 20);
        let mut samplers = std::collections::BTreeSet::new();
        let mut inputs = std::collections::BTreeSet::new();
        for case in &cases {
            let ins = case.inputs().expect("inputs");
            assert!(inputs.insert(format!("{ins:?}")), "{}", case.name());
            if let Some(sampler) = ins.iter().find(|i| i.name == "sampler") {
                samplers.insert(format!("{:?}", sampler.digest));
            }
        }
        assert_eq!(samplers.len(), 14);
        // The `*-x420` cases state video range and BT.2020, the `*-420v` cases video range and
        // BT.601, every other case full range and BT.601, as the words it always stated.
        let stated = |words: [u8; 2]| Input::bytes("conversion", &words).digest;
        for case in &cases {
            let ins = case.inputs().expect("inputs");
            let conversion = ins.iter().find(|i| i.name == "conversion");
            let name = case.name();
            let words = match (name.contains("-x420"), name.contains("-420v")) {
                (true, _) => [0, 2],
                (_, true) => [0, 0],
                _ => [1, 0],
            };
            assert_eq!(
                conversion.map(|i| &i.digest),
                Some(&stated(words)),
                "{}",
                case.name()
            );
        }
        for (_, format, seed) in SURFACES.into_iter().chain(V420).chain(F420) {
            let planes = metal2vulkan::metal::format::plane_formats(format);
            assert_eq!(
                planes,
                Some([PixelFormat::R8Unorm, PixelFormat::RG8Unorm]),
                "{format:?}"
            );
            let (_, pairs) = chroma_extent(format);
            assert!(W <= ROW && 2 * pairs <= ROW, "{format:?}: a row's codes");
            for content in [Content::Noise, Content::Gradient] {
                assert_eq!(surface_bytes(format, seed, content).len(), length(format));
            }
        }
        for (_, format, seed) in (TEN_BIT.into_iter().chain(X420))
            .chain(CODES_X420)
            .chain(CODES_XF20)
        {
            let planes = metal2vulkan::metal::format::plane_formats(format);
            assert_eq!(
                planes,
                Some([PixelFormat::R16Unorm, PixelFormat::RG16Unorm]),
                "{format:?}"
            );
            let (_, pairs) = chroma_extent(format);
            assert!(
                2 * W <= ROW && 4 * pairs <= ROW,
                "{format:?}: a row's words"
            );
            for content in [Content::Noise, Content::Gradient] {
                let bytes = surface_bytes(format, seed, content);
                assert_eq!(bytes.len(), length(format));
                // Every code sits in a word's high ten bits.
                let word =
                    |at: u64| u16::from_le_bytes([bytes[at as usize], bytes[at as usize + 1]]);
                for y in 0..H {
                    for x in 0..W {
                        assert_eq!(word(y * ROW + 2 * x) & 0x3f, 0, "{format:?} ({x}, {y})");
                    }
                }
            }
        }
    }

    /// The positions start a texel before the texture and end a texel past it, and every third
    /// one on each axis is a texel's centre.
    #[test]
    fn the_positions_cross_the_edges_and_the_centres() {
        let bytes = positions();
        assert_eq!(bytes.len() as u64, POSITIONS * 8);
        let x = |i: usize| f32::from_le_bytes(bytes[8 * i..8 * i + 4].try_into().unwrap());
        let texel = |i: usize| f64::from(x(i)) * W as f64;
        assert!(texel(0) < 0.0, "{}", texel(0));
        assert!(
            texel(COLUMNS as usize - 1) > W as f64,
            "{}",
            texel(COLUMNS as usize - 1)
        );
        let centre = texel(1) - 0.5;
        assert!((centre - centre.round()).abs() < 1e-5, "{centre}");
    }

    /// The mirror cases' positions start three texels before the texture and end three past it,
    /// every third one a texel's centre: a linear footprint there takes a 4:2:0 chroma plane's
    /// texel past its edge too, which a mirror reads at a texel inside it and a clamp at the edge,
    /// and the first nearest sample reads the luma plane's texel -3, which a mirror reads at texel
    /// 2 and a clamp at texel 0. Every two-plane 4:2:0 format the runtime holds as its planes is
    /// sampled linearly and nearest under each mirror mode.
    #[test]
    fn the_mirror_cases_reach_past_both_planes_edges_of_every_held_four_two_zero_format() {
        let bytes = positions_within(MIRROR_MARGIN);
        let (columns, rows) = (columns(MIRROR_MARGIN), rows(MIRROR_MARGIN));
        assert_eq!(bytes.len() as u64, columns * rows * 8);
        let x = |i: usize| f32::from_le_bytes(bytes[8 * i..8 * i + 4].try_into().unwrap());
        let texel = |i: usize| f64::from(x(i)) * W as f64;
        // The first linear footprint's left tap lies past the edge on both planes: the luma
        // plane's at its texel -4, and a half-width chroma plane's at its texel -2, which a mirror
        // reads at texel 1 and a clamp at texel 0.
        assert_eq!((texel(0) - 0.5).floor(), -4.0, "{}", texel(0));
        assert_eq!((texel(0) / 2.0 - 0.5).floor(), -2.0, "{}", texel(0));
        assert_eq!(texel(0).floor(), -3.0, "{}", texel(0));
        assert!(texel(columns as usize - 1) > W as f64 + 2.0);
        let centre = texel(1) - 0.5;
        assert!((centre - centre.round()).abs() < 1e-5, "{centre}");
        let held: Vec<PixelFormat> = PixelFormat::ALL
            .iter()
            .copied()
            .filter(|&f| metal2vulkan::metal::format::plane_formats(f).is_some())
            .filter(|&f| {
                ycbcr_format(f).map(|y| y.subsampling) == Some(ChromaSubsampling::Chroma420)
            })
            .collect();
        assert!(held.contains(&PixelFormat::YCBCR84202P), "{held:?}");
        let cases = all();
        for (filter, mode) in MIRROR_STATES {
            let sampler = Input::bytes(
                "sampler",
                &SamplerSpec::filtered(filter).addressed(mode).words(),
            );
            for &format in &held {
                let format_input =
                    Input::bytes(format!("format:{format:?}"), &format.as_raw().to_le_bytes());
                let sampled = cases.iter().any(|case| {
                    let ins = case.inputs().expect("inputs");
                    ins.contains(&sampler) && ins.contains(&format_input)
                });
                assert!(sampled, "{format:?} under {filter:?} {mode:?}");
            }
        }
    }
}
