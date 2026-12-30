//! The two-plane formats held as their planes (`metal::format::plane_formats`: `YCBCR8_420_2P`,
//! `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P`, their
//! `_sRGB` twins, `RGB8_420_2P`, `RGB8_444_2P` and `RGB10_420_2P`): a function's reads, samples and
//! gathers of the texture read its texels from both planes as Metal does. And `RGB10A8_2P_XR10`,
//! whose own image is its color plane and whose second plane (`metal::format::second_plane`, an
//! `R8Unorm` image read with its byte in every lane) its alpha: at the same sites a texel's alpha
//! is that plane's read, sample, gather or fetch with the site's own operands, beside the device's
//! access at a sample of the fragment's implicit level ([`with_alpha`]) and elsewhere in a branch
//! taken only for that format ([`alpha_branched`]), its red, green and blue the color plane's,
//! which `extended_unorm` decodes as `BGR10_XR`'s.
//!
//! **Held.** The texture is two images over its surface's bytes: its luma plane at the texture's
//! size, the element of the sampled-image array at its index, and its chroma plane (a Cb and then
//! a Cr code a texel) at half the size rounded up for a 4:2:0 format, at half the width rounded up
//! for a 4:2:2 one and at the texture's size for a 4:4:4 one, the element of the second-plane array
//! at the same index ([`declare`]): `R16Unorm` and `RG16Unorm` for the 10-bit formats, each code
//! the high 10 bits of its 16-bit word, and `R8Unorm` and `RG8Unorm` for the 8-bit formats, a byte
//! a code. The texture's resource ID's word carries the surface's range and matrix
//! (`TextureWord::YCBCR_FULL_RANGE`, `TextureWord::YCBCR_MATRIX`), which a converted format reads.
//!
//! **Metal's texel** (`bind::ycbcr_convert`, measured): luma code `Y` of the texel; chroma the
//! `9 / 3 / 3 / 1` filter of the four nearest chroma texels, the nearer column and row weighted 3,
//! each clamped to the plane, `C = (S + 8) >> 4` (on an axis the plane does not halve, the texel's
//! own pair). A `YCBCR*` format then converts in integers by the range and matrix, the codes
//! counted as 10-bit, each channel `v / 2048`, alpha 1; an `RGB*_2P` format reads the codes
//! themselves, red `Cr`, green `Y` and blue `Cb`, each `code / 255` or `code / 1023` for 8 or
//! 10 bits, alpha 1, whatever the range and matrix.
//!
//! **A read** ([`read`]) and a pixel fetch compute it exactly: the luma fetch the access makes,
//! four chroma fetches, the codes of the device's values (a byte's `floor(255 v + 1/2)`, a 16-bit
//! word's `floor(65535 v + 1/2) >> 6`, each within far less than half a step of `k / 255` or `k /
//! 65535` on every device), and the conversion in integers or each code's value correctly rounded.
//!
//! **A sample** ([`sampled`]) through a sampler whose filters are both nearest reads Metal's texel
//! at the texel the coordinate selects, exactly, as a read does. Any other sample takes the
//! device's sample of each plane by the program's sampler, a texel offset moving both planes'
//! coordinate by as many luma texels, and converts the sampled codes in floats with nothing
//! rounded, or takes the sampled codes' values as they are ([`sampled_texel`]):
//! `PrecisionNote::PlaneSampleConversion` (it filters each plane, where Metal filters its own
//! texels, each converted). A texel of the chroma plane covers two luma texels of a halved axis, so
//! over an odd size the plane reaches one luma texel past the texture, and its coordinate is the
//! texture's scaled by the texels the texture has over those the plane covers, 1 of an even size.
//!
//! **A gather** ([`gathered`]) without a comparison reads Metal's texel at each of the four texels
//! of its footprint, `floor(u w - 1/2)` and the texel after it on each axis moved by any texel
//! offset, each addressed as a nearest sample's texel is, and hands back the gathered component of
//! each, exactly.
//!
//! **Addressing** (measured, the conformance cases `ycbcr-plane-samples-*`): a texture of codes
//! clamps to the edge under a border mode, and a texture whose chroma plane is subsampled under
//! every other mode; a sample of either takes each plane's coordinate within its
//! edge texels' centres, and a nearest one the edge texel. A converted texture honours both border
//! modes (which read the sampler's border colour), its texels past a border edge the border colour
//! itself, alpha 1: a nearest sample there reads that colour, and a linear one weighs its taps
//! within the texture by their own converted values and the rest by the colour, a subsampled
//! texture's chroma taps by their weight on the chroma plane's grid scaled to the luma taps'
//! ([`converted_bordered`]). A 4:2:2 texture is addressed as a 4:2:0 one on both axes, the rows
//! its chroma plane does not halve among them (an Apple M4 and an Apple M3 Max alike, a probe of
//! our own: nearest and linear samples at texel centres half the texture's size past each edge,
//! over `422v` and `x422` surfaces, under each mode; of their `_sRGB` twins a packed one alone,
//! over `pf22`). A 4:4:4 converted
//! texture honours every other mode too, and a 4:4:4 texture's mirror modes mirror, where a
//! subsampled one clamps to its edge under both. An implicit-level sample's level comes from the
//! derivatives of the coordinate it takes.
//!
//! **Where a function converts.** The function is lowered for its bindings
//! (`LoweringInputs::two_plane_slots` at a slot, `LoweringInputs::two_plane_handles` through a
//! handle), which name the textures of every two-plane format; a function lowered without them
//! holds none of this. At such a slot the slot's word's format decides, uniform over the call:
//! whether the texture is held as its planes, and by which format's rules it reads. Under
//! `two_plane_handles` each heap handle the function loads carries whether its texture is held as
//! its planes, its format's shape ([`shape_bits`]: bytes, chroma rows and columns whole, codes
//! read) and the surface's range and matrix ([`marked`]). A property every format held as its
//! planes shares is known at compile time; one they differ in is read. A sample at the fragment's
//! implicit level there computes Metal's value and the device's own and selects one ([`chosen`]),
//! so the derivatives it takes stay in uniform control flow. Every other `float` 2D access, which
//! takes no implicit derivative (a read, a pixel fetch, a gather, a sample at an explicit level or
//! by gradients, as every sample outside a fragment function is), computes Metal's value only in a
//! branch taken where the texture is held as its planes ([`branched`]): a texture not held so runs
//! the device's access alone. An `RGB10A8_2P_XR10` texture's alpha plane is read the same way:
//! beside the device's sample at the fragment's implicit level ([`with_alpha`]), and at every other
//! access in a branch taken only for that format ([`alpha_branched`]).

use crate::bind::ycbcr_convert::{coefficients, srgb_knots};
use crate::lower::emit::EmitCx;
use crate::metal::format::{
    plane_formats, ycbcr_format, YCbCrFormat, YCbCrMatrix, YCbCrRange, YCbCrReads,
};
use crate::metal::resource_word::TextureWord;
use crate::metal::{PixelFormat, SamplerAddressMode};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, ResourceSlot, SampledType,
    Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, GlslOp, ImageOperands, ImageQuery, MemAccess, StorageClass,
    Type as SType, UnOp,
};

use super::chroma::{Bound, HANDLE_CHROMA};
use super::{HANDLE_WORD, HANDLE_WORD_SHIFT};

/// The mark of an identity heap handle whose texture is held as its planes, set at the handle's
/// load under `LoweringInputs::two_plane_handles`: [`HANDLE_CHROMA`], the second-plane marker a 4:2:2
/// texture's handle shares, with [`HANDLE_PLANES_YCBCR`].
pub(crate) const HANDLE_PLANES: u32 = HANDLE_CHROMA;

/// With [`HANDLE_PLANES`]: the texture is of a two-plane format held as its planes, not of a 4:2:2
/// one. The place of the word's `TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`, which a 4:2:2 texture's
/// marks clear. A site tests it with [`HANDLE_PLANES`] and the extended-range mark together
/// ([`HANDLE_KIND`]), never alone: a handle of another kind may carry the word's bit there.
pub(crate) const HANDLE_PLANES_YCBCR: u32 =
    TextureWord::OUT_OF_BOUNDS_ALPHA_ONE << HANDLE_WORD_SHIFT;

/// With [`HANDLE_PLANES`] and [`HANDLE_PLANES_YCBCR`]: the surface's range is full. The place of the
/// word's lowest bit; the handle's border texels are not carried.
pub(crate) const HANDLE_FULL_RANGE: u32 = 1 << HANDLE_WORD_SHIFT;

/// With [`HANDLE_PLANES`] and [`HANDLE_PLANES_YCBCR`]: the lowest of the two bits of the surface's matrix
/// (`TextureWord::YCBCR_MATRIX`'s value), the places of the word's bits 1 and 2.
pub(crate) const HANDLE_MATRIX_SHIFT: u32 = HANDLE_WORD_SHIFT + 1;

/// The bits that tell a handle's texture's kind apart: [`HANDLE_PLANES`], [`HANDLE_PLANES_YCBCR`] and
/// the extended-range mark (`extended_unorm::HANDLE_EXTENDED`), which a texture held as its planes
/// clears.
pub(crate) const HANDLE_KIND: u32 =
    HANDLE_PLANES | HANDLE_PLANES_YCBCR | super::extended_unorm::HANDLE_EXTENDED;

/// With [`HANDLE_PLANES`] and [`HANDLE_PLANES_YCBCR`], a shape bit ([`shape_bits`]): the format's
/// codes are bytes, else the high 10 bits of 16-bit words. The place of the word's bit 3, a border
/// texel's, which such a handle does not carry, as are the other shape bits'.
pub(crate) const HANDLE_EIGHT: u32 = 1 << (HANDLE_WORD_SHIFT + 3);

/// A shape bit: the chroma plane holds a pair for each luma row (4:2:2, 4:4:4), not for each two.
/// The place of the word's bit 4.
pub(crate) const HANDLE_ROWS_WHOLE: u32 = 1 << (HANDLE_WORD_SHIFT + 4);

/// A shape bit: the chroma plane holds a pair for each luma column (4:4:4), not for each two. The
/// place of the word's bit 5.
pub(crate) const HANDLE_COLUMNS_WHOLE: u32 = 1 << (HANDLE_WORD_SHIFT + 5);

/// A shape bit: the texels read the codes themselves (`RGB*_2P`), not converted. The place of
/// the word's bit 6.
pub(crate) const HANDLE_CODES: u32 = 1 << (HANDLE_WORD_SHIFT + 6);

/// A shape bit: the texels go through the sRGB curve (the `_sRGB` twins), in a function lowered
/// under `LoweringInputs::two_plane_srgb`. The place of the word's bit 7.
pub(crate) const HANDLE_ENCODED: u32 = 1 << (HANDLE_WORD_SHIFT + 7);

/// The marks of an `RGB10A8_2P_XR10` texture's handle: [`HANDLE_PLANES`] with the extended-range
/// mark, which `extended_unorm::handle_marks` sets where the function maps extended-range codes;
/// the handle keeps its word's bits 0-12. Its reader is [`alpha_reader`].
pub(crate) const ALPHA_MARKS: u32 = HANDLE_PLANES | super::extended_unorm::HANDLE_EXTENDED;

/// The value `(mask, marks)` of an `RGB10A8_2P_XR10` texture's handle: the handle is of it where
/// `h & mask == marks`. The two marks alone, which no other handle carries together; in a function
/// lowered under `LoweringInputs::xr_srgb_handles` (`srgb`), where `BGR10_XR_sRGB`'s carries both
/// (`extended_unorm::HANDLE_SRGB`), with [`HANDLE_PLANES_YCBCR`] clear: the format has alpha.
pub(crate) const fn alpha_reader(srgb: bool) -> (u32, u32) {
    match srgb {
        true => (HANDLE_KIND, ALPHA_MARKS),
        false => (ALPHA_MARKS, ALPHA_MARKS),
    }
}

/// The shape bits, which with [`HANDLE_KIND`] tell the formats held as their planes apart: these
/// and, in a function lowered under `LoweringInputs::two_plane_srgb`, [`HANDLE_ENCODED`].
pub(crate) const HANDLE_SHAPE: u32 =
    HANDLE_EIGHT | HANDLE_ROWS_WHOLE | HANDLE_COLUMNS_WHOLE | HANDLE_CODES;

const _: () = assert!(
    HANDLE_SHAPE & (HANDLE_WORD << HANDLE_WORD_SHIFT) == HANDLE_SHAPE
        && HANDLE_SHAPE & (HANDLE_KIND | HANDLE_FULL_RANGE | 0b11 << HANDLE_MATRIX_SHIFT) == 0
        && HANDLE_SHAPE.count_ones() == 4
        && HANDLE_ENCODED & (HANDLE_WORD << HANDLE_WORD_SHIFT) == HANDLE_ENCODED
        && HANDLE_ENCODED
            & (HANDLE_SHAPE | HANDLE_KIND | HANDLE_FULL_RANGE | 0b11 << HANDLE_MATRIX_SHIFT)
            == 0
);

const _: () = assert!(
    HANDLE_PLANES & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_PLANES_YCBCR & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_FULL_RANGE & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && (0b11 << HANDLE_MATRIX_SHIFT) & (HANDLE_WORD << HANDLE_WORD_SHIFT)
            == 0b11 << HANDLE_MATRIX_SHIFT
        && (HANDLE_FULL_RANGE | 0b11 << HANDLE_MATRIX_SHIFT) & HANDLE_KIND == 0
        && HANDLE_PLANES != HANDLE_PLANES_YCBCR
);

/// The class of the second-plane array's variable: a `float` 2D sampled image's.
pub(crate) const PLANE_CLASS: ImageHandleClass = ImageHandleClass {
    dim: ImageDim::D2,
    arrayed: false,
    multisampled: false,
    sampled_type: SampledType::Float,
    depth_compare: false,
    access: ImageAccess::Sampled,
    format: StorageFormatClass::NotStorage,
};

/// The second-plane array of stage `stage` (`HandleClass::SecondPlane`): each element the chroma
/// plane of the texture at that index held as its planes, which the link places. The one place the
/// lowering names the array.
pub(crate) fn declare(mb: &mut ModuleBuilder, stage: Stage) -> BResult<GlobalId> {
    let decl = crate::lower::fragment::texture_decl(PLANE_CLASS);
    let ty = decl.declare(mb)?;
    let array = mb.ty(SType::RuntimeArray {
        elem: ty,
        stride: None,
    })?;
    mb.resource(
        ResourceSlot {
            stage,
            kind: ResourceKind::Heap(HandleClass::SecondPlane(PLANE_CLASS)),
            index: 0,
        },
        StorageClass::UniformConstant,
        array,
    )
}

fn i32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })
}

/// A constant of `n` lanes (a scalar for 1) of type `elem`, each lane's bits `bits[lane]`.
fn lanes(
    fb: &mut FunctionBuilder<'_>,
    elem: crate::spirv::ids::TypeId,
    bits: &[u64],
) -> BResult<SValue> {
    let mut parts = Vec::with_capacity(bits.len());
    for &b in bits {
        parts.push(fb.module().scalar_const(elem, b)?);
    }
    let c = match parts[..] {
        [one] => one,
        _ => {
            let ty = fb.module().ty(SType::Vector {
                elem,
                len: bits.len() as u8,
            })?;
            fb.module().constant(Constant::Composite {
                ty,
                parts: parts.into(),
            })?
        }
    };
    fb.module().const_value(c)
}

/// `v` (a scalar) in each of `n` lanes.
fn splat(fb: &mut FunctionBuilder<'_>, v: SValue, n: u8) -> BResult<SValue> {
    let elem = fb.value_ty(v)?;
    let ty = fb.module().ty(SType::Vector { elem, len: n })?;
    fb.composite_construct(ty, &vec![v; usize::from(n)])
}

/// A property of the texture a site reads, among the formats held as their planes, or of the
/// sampler it samples by: known here, or read in the function (a `bool`).
#[derive(Clone, Copy)]
pub(crate) enum Flag {
    Known(bool),
    Read(SValue),
}

impl Flag {
    /// Both `self` and `other`.
    pub(crate) fn and(self, fb: &mut FunctionBuilder<'_>, other: Flag) -> BResult<Flag> {
        Ok(match (self, other) {
            (Flag::Known(false), _) | (_, Flag::Known(false)) => Flag::Known(false),
            (Flag::Known(true), x) | (x, Flag::Known(true)) => x,
            (Flag::Read(a), Flag::Read(b)) => Flag::Read(fb.binary(BinOp::LogicalAnd, a, b)?),
        })
    }

    /// Either of `self` and `other`.
    pub(crate) fn or(self, fb: &mut FunctionBuilder<'_>, other: Flag) -> BResult<Flag> {
        Ok(match (self, other) {
            (Flag::Known(true), _) | (_, Flag::Known(true)) => Flag::Known(true),
            (Flag::Known(false), x) | (x, Flag::Known(false)) => x,
            (Flag::Read(a), Flag::Read(b)) => Flag::Read(fb.binary(BinOp::LogicalOr, a, b)?),
        })
    }

    /// Not `self`.
    pub(crate) fn not(self, fb: &mut FunctionBuilder<'_>) -> BResult<Flag> {
        Ok(match self {
            Flag::Known(b) => Flag::Known(!b),
            Flag::Read(a) => Flag::Read(fb.unary(UnOp::LogicalNot, a)?),
        })
    }
}

/// One axis of the sampler a sample of a texture held as its planes reads
/// (`metal::sampler::SamplerWord`): its address mode (`MTLSamplerAddressMode`'s value, a `u32`),
/// and whether that is a border mode (clamp to zero, clamp to the border colour).
#[derive(Clone, Copy)]
pub(crate) struct Axis {
    pub(crate) mode: SValue,
    pub(crate) border: Flag,
}

/// What a sample of a texture held as its planes reads of its sampler: whether both its filters
/// are nearest, its `s` and `t` axes, and whether its border colour is opaque white (which both
/// border modes read, `metal::sampler`'s `border_used`).
#[derive(Clone, Copy)]
pub(crate) struct SamplerFlags {
    pub(crate) nearest: Flag,
    pub(crate) axes: [Axis; 2],
    pub(crate) white: Flag,
}

/// The images and the sampler a sample of a texture held as its planes reads: the luma plane's
/// image (the texture's own), the chroma plane's (the second-plane array's element), and the
/// program's sampler.
#[derive(Clone, Copy)]
pub(crate) struct Planes {
    pub(crate) luma: SValue,
    pub(crate) chroma: SValue,
    pub(crate) sampler: SValue,
}

/// How a site of a texture held as its planes reads it: where `test` (a `bool`) holds, by the
/// rules of the format whose test in `formats` holds (each format held as its planes, with the
/// `bool` that holds where the site's texture is of it), and for a converted format by the full
/// range where `full` (a `bool`) and matrix `matrix` (a `u32`, `TextureWord::YCBCR_MATRIX`'s
/// value). Where `alpha` (a `bool`) holds the texture is `RGB10A8_2P_XR10`, whose own image is its
/// color plane and whose second plane its alpha ([`with_alpha`]).
#[derive(Clone)]
pub(crate) struct Held {
    test: SValue,
    full: SValue,
    matrix: SValue,
    formats: Vec<(YCbCrFormat, SValue)>,
    alpha: SValue,
    /// Where a format may be an `_sRGB` twin, the sRGB curve's knots ([`knots`]).
    knots: Option<SValue>,
    /// The texel is what Metal's tile holds of it, each channel a `half`
    /// ([`encoded_codes`]).
    tile: bool,
}

/// The sRGB curve's knots (`ycbcr_convert::srgb_knots`), an array of `i32`s in private memory.
pub(crate) fn knots(mb: &mut ModuleBuilder) -> BResult<GlobalId> {
    let i32_ = mb.ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let u32_ = mb.uint_ty(32)?;
    let knots = srgb_knots();
    let mut parts = Vec::with_capacity(knots.len());
    for k in knots {
        parts.push(mb.scalar_const(i32_, u64::from(k as u32))?);
    }
    let len = mb.scalar_const(u32_, knots.len() as u64)?;
    let ty = mb.ty(SType::Array {
        elem: i32_,
        len,
        stride: None,
    })?;
    let init = mb.constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    mb.plain_global(StorageClass::Private, ty, Some(init))
}

impl Held {
    /// How a texture known to be of format `f`, held as its planes, of range `range` and matrix
    /// `matrix` is read: every site of it, by that format alone.
    pub(crate) fn known(
        fb: &mut FunctionBuilder<'_>,
        f: YCbCrFormat,
        (range, matrix): (YCbCrRange, YCbCrMatrix),
    ) -> BResult<Held> {
        let bool_ = fb.bool_ty(1)?;
        let yes = fb.scalar_value(bool_, 1)?;
        let no = fb.scalar_value(bool_, 0)?;
        let matrix = fb.u32_value(TextureWord::matrix_code(matrix))?;
        let knots = match f.reads {
            YCbCrReads::Srgb => {
                let knots = knots(fb.module())?;
                Some(fb.module().global_value(knots)?)
            }
            _ => None,
        };
        Ok(Held {
            test: yes,
            full: match range {
                YCbCrRange::Full => yes,
                YCbCrRange::Video => no,
            },
            matrix,
            formats: vec![(f, yes)],
            alpha: no,
            knots,
            tile: true,
        })
    }

    /// Whether `prop` holds of the site's format, in a branch that runs for the formats `among`
    /// alone: known where those formats agree, else read from their tests.
    fn flag(
        &self,
        fb: &mut FunctionBuilder<'_>,
        prop: impl Fn(&YCbCrFormat) -> bool,
        among: impl Fn(&YCbCrFormat) -> bool,
    ) -> BResult<Flag> {
        let formats: Vec<_> = self.formats.iter().filter(|(f, _)| among(f)).collect();
        let answers: Vec<bool> = formats.iter().map(|(f, _)| prop(f)).collect();
        if answers.iter().all(|&a| a) || answers.iter().all(|&a| !a) {
            return Ok(Flag::Known(answers.first().copied().unwrap_or(false)));
        }
        let mut read = None;
        for (_, is) in formats.into_iter().filter(|(f, _)| prop(f)) {
            read = Some(match read {
                None => *is,
                Some(r) => fb.binary(BinOp::LogicalOr, r, *is)?,
            });
        }
        Ok(read.map_or(Flag::Known(false), Flag::Read))
    }

    /// Whether a filter's taps clamp to the edge on an axis of a border mode (`border`), or of
    /// another mode than clamp to edge, in place of what the mode states (module docs,
    /// **Addressing**).
    pub(crate) fn clamps(&self, fb: &mut FunctionBuilder<'_>, border: bool) -> BResult<Flag> {
        let clamps = |f: &YCbCrFormat| match border {
            true => reads_codes(f),
            false => f.subsampling.halved() != [false; 2],
        };
        self.flag(fb, clamps, |_| true)
    }

    /// Whether the site's codes are bytes, in a branch for the formats `among`.
    fn eight(
        &self,
        fb: &mut FunctionBuilder<'_>,
        among: impl Fn(&YCbCrFormat) -> bool,
    ) -> BResult<Flag> {
        self.flag(fb, |f| f.bits == 8, among)
    }
}

/// Whether a two-plane format's texels read its codes themselves (`RGB*_2P`), not converted.
fn reads_codes(f: &YCbCrFormat) -> bool {
    f.reads == YCbCrReads::Codes
}

/// Whether a two-plane format's texels go through the sRGB curve (the `_sRGB` twins).
fn reads_srgb(f: &YCbCrFormat) -> bool {
    f.reads == YCbCrReads::Srgb
}

/// The formats held as their planes (`metal::format::plane_formats`) a function reads, each with
/// its layout: the `_sRGB` twins only where `srgb` (`LoweringInputs::two_plane_srgb`), so that no
/// other function's text carries their curve.
fn held_formats(srgb: bool) -> impl Iterator<Item = (PixelFormat, YCbCrFormat)> {
    PixelFormat::ALL.iter().filter_map(move |&pf| {
        plane_formats(pf)?;
        Some((pf, ycbcr_format(pf)?)).filter(|(_, f)| srgb || !reads_srgb(f))
    })
}

/// The shape bits of a handle whose texture is of format `f`, held as its planes
/// ([`HANDLE_EIGHT`], [`HANDLE_ROWS_WHOLE`], [`HANDLE_COLUMNS_WHOLE`], [`HANDLE_CODES`],
/// [`HANDLE_ENCODED`]).
pub(crate) fn shape_bits(f: &YCbCrFormat) -> u32 {
    let [columns, rows] = f.subsampling.halved();
    let mut bits = 0;
    if f.bits == 8 {
        bits |= HANDLE_EIGHT;
    }
    if !rows {
        bits |= HANDLE_ROWS_WHOLE;
    }
    if !columns {
        bits |= HANDLE_COLUMNS_WHOLE;
    }
    if reads_codes(f) {
        bits |= HANDLE_CODES;
    }
    if reads_srgb(f) {
        bits |= HANDLE_ENCODED;
    }
    bits
}

/// The value `(mask, marks)` of a handle whose texture is of format `f`, held as its planes, in a
/// function that tells the `_sRGB` twins where `srgb`: the handle is of it where
/// `h & mask == marks`.
pub(crate) fn handle_kind(f: &YCbCrFormat, srgb: bool) -> (u32, u32) {
    (
        HANDLE_KIND | HANDLE_SHAPE | if srgb { HANDLE_ENCODED } else { 0 },
        HANDLE_PLANES | HANDLE_PLANES_YCBCR | shape_bits(f),
    )
}

/// How a read or sample of a `float` 2D image whose texture is `bound` reads it (module docs): at
/// a slot `LoweringInputs::two_plane_slots` names, where its word names a format held as its
/// planes; through a handle under `LoweringInputs::two_plane_handles`, where its marks say so;
/// and nowhere (`None`, nothing emitted) else.
pub(crate) fn held(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
) -> BResult<Option<Held>> {
    let zero = fb.u32_value(0)?;
    let three = fb.u32_value(0b11)?;
    let srgb = match bound {
        Bound::Slot(_) => cx.plan.families.texture.srgb_planes,
        Bound::Handle(_) => cx.plan.families.access.heap_srgb_planes,
    };
    // Each format's test, from the slot's word's format or the handle's marks.
    let (bits, range, matrix_shift) = match bound {
        Bound::Slot(index) => {
            let Some(two_plane) = (cx.plan.families.texture.slots.get(&index)).map(|s| s.two_plane)
            else {
                return Err(cx.fail(format!("texture slot {index} is not planned")));
            };
            if !two_plane {
                return Ok(None);
            }
            // The slot holds a texture of any two-plane format: its word's format decides,
            // uniform over the call.
            let w = super::identity_word(cx, fb, index)?;
            (
                w,
                TextureWord::YCBCR_FULL_RANGE,
                TextureWord::YCBCR_MATRIX_SHIFT,
            )
        }
        Bound::Handle(handle) => {
            if !cx.plan.families.access.heap_two_plane {
                return Ok(None);
            }
            let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
            (h, HANDLE_FULL_RANGE, HANDLE_MATRIX_SHIFT)
        }
    };
    let format = match bound {
        Bound::Slot(_) => {
            let shift = fb.u32_value(TextureWord::PIXEL_FORMAT_SHIFT)?;
            Some(fb.binary(BinOp::ShiftRightLogical, bits, shift)?)
        }
        Bound::Handle(_) => None,
    };
    let mut formats = Vec::new();
    let mut test = None;
    for (pf, f) in held_formats(srgb) {
        let is = match format {
            Some(format) => {
                let named = fb.u32_value(pf.as_raw())?;
                fb.binary(BinOp::IEqual, format, named)?
            }
            None => {
                let (mask, marks) = handle_kind(&f, srgb);
                let mask = fb.u32_value(mask)?;
                let kind = fb.binary(BinOp::BitwiseAnd, bits, mask)?;
                let marks = fb.u32_value(marks)?;
                fb.binary(BinOp::IEqual, kind, marks)?
            }
        };
        test = Some(match test {
            None => is,
            Some(t) => fb.binary(BinOp::LogicalOr, t, is)?,
        });
        formats.push((f, is));
    }
    let Some(test) = test else {
        return Ok(None);
    };
    // `RGB10A8_2P_XR10`: its format, or both its marks (`extended_unorm::handle_marks`).
    let alpha = match format {
        Some(format) => {
            let named = fb.u32_value(PixelFormat::RGB10A82PXR10.as_raw())?;
            fb.binary(BinOp::IEqual, format, named)?
        }
        None => {
            let (mask, both) = alpha_reader(cx.plan.families.access.heap_xr_srgb);
            let mask = fb.u32_value(mask)?;
            let marks = fb.binary(BinOp::BitwiseAnd, bits, mask)?;
            let both = fb.u32_value(both)?;
            fb.binary(BinOp::IEqual, marks, both)?
        }
    };
    let range = fb.u32_value(range)?;
    let range = fb.binary(BinOp::BitwiseAnd, bits, range)?;
    let full = fb.binary(BinOp::INotEqual, range, zero)?;
    let shift = fb.u32_value(matrix_shift)?;
    let matrix = fb.binary(BinOp::ShiftRightLogical, bits, shift)?;
    let matrix = fb.binary(BinOp::BitwiseAnd, matrix, three)?;
    let knots = match (srgb, cx.decl.families.texture.knots) {
        (false, _) => None,
        (true, Some(knots)) => Some(fb.module().global_value(knots)?),
        (true, None) => return Err(cx.fail("the sRGB curve's knots are not declared")),
    };
    Ok(Some(Held {
        test,
        full,
        matrix,
        formats,
        alpha,
        knots,
        tile: false,
    }))
}

/// Heap handle `h` (a `u32`) of a texture whose resource ID's word is `word`: under
/// `LoweringInputs::two_plane_handles`, where the word names a format held as its planes, its
/// word bits replaced by [`HANDLE_PLANES`], [`HANDLE_PLANES_YCBCR`], the format's shape bits
/// ([`shape_bits`]), the range at [`HANDLE_FULL_RANGE`] and the matrix at
/// [`HANDLE_MATRIX_SHIFT`]; else `h` itself, nothing emitted.
pub(crate) fn marked(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    h: SValue,
) -> BResult<SValue> {
    if !cx.plan.families.access.heap_two_plane {
        return Ok(h);
    }
    let shift = fb.u32_value(TextureWord::PIXEL_FORMAT_SHIFT)?;
    let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let kept = fb.u32_value(!(HANDLE_WORD << HANDLE_WORD_SHIFT))?;
    let cleared = fb.binary(BinOp::BitwiseAnd, h, kept)?;
    // The word's range and matrix, bits 13 to 15, moved to the handle's bits 16 to 18.
    let conversion = fb.u32_value(TextureWord::YCBCR_FULL_RANGE | TextureWord::YCBCR_MATRIX)?;
    let conversion = fb.binary(BinOp::BitwiseAnd, word, conversion)?;
    let by = fb.u32_value(HANDLE_WORD_SHIFT - TextureWord::YCBCR_FULL_RANGE.trailing_zeros())?;
    let conversion = fb.binary(BinOp::ShiftLeftLogical, conversion, by)?;
    let cleared = fb.binary(BinOp::BitwiseOr, cleared, conversion)?;
    let mut out = h;
    let srgb = cx.plan.families.access.heap_srgb_planes;
    for (pf, f) in held_formats(srgb) {
        let named = fb.u32_value(pf.as_raw())?;
        let named = fb.binary(BinOp::IEqual, format, named)?;
        let (_, marks) = handle_kind(&f, srgb);
        let marks = fb.u32_value(marks)?;
        let marked = fb.binary(BinOp::BitwiseOr, cleared, marks)?;
        out = fb.select(named, marked, out)?;
    }
    Ok(out)
}

const _: () = assert!(
    TextureWord::YCBCR_FULL_RANGE << (HANDLE_WORD_SHIFT - 13) == HANDLE_FULL_RANGE
        && TextureWord::YCBCR_FULL_RANGE.trailing_zeros() == 13
        && TextureWord::YCBCR_MATRIX << (HANDLE_WORD_SHIFT - 13) == 0b11 << HANDLE_MATRIX_SHIFT
);

/// The chroma plane of the texture bound at `bound`: the second-plane array's element at the
/// index its luma plane's element is read at, a slot's resource ID's index or a handle's element.
pub(crate) fn chroma_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
) -> BResult<SValue> {
    let Some(planes) = cx.decl.families.texture.planes else {
        return Err(cx.fail("the second-plane array is not declared"));
    };
    let base = fb.module().global_value(planes)?;
    let p = match bound {
        Bound::Slot(index) => {
            let Some(slot) = cx.plan.families.texture.slots.get(&index).map(|s| s.slot) else {
                return Err(cx.fail(format!("texture slot {index} is not planned")));
            };
            let id = cx.push_field(fb, crate::pipeline::sym::PushField::SlotGuestBase(slot))?;
            let element = fb.composite_extract(id, &[0])?;
            fb.access_chain(base, &[element])?
        }
        Bound::Handle(handle) => {
            let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
            let element = super::emit::heap_element_index(cx, fb, h)?;
            fb.access_chain_non_uniform(base, element)?
        }
    };
    fb.load(p, MemAccess::default())
}

/// The coefficients of `range` and `matrix` (`coefficients`), green's negated where not `float`:
/// green's two coefficients are negative for every range and matrix, so the integer form selects
/// their magnitudes and [`converted_codes`] subtracts the green term from the luma term, on every
/// device. The floating-point filter keeps the signed coefficients and its order of operations.
fn selected_coefficients(range: YCbCrRange, matrix: YCbCrMatrix, float: bool) -> [(i32, i32); 3] {
    let mut c = coefficients(range, matrix);
    if !float {
        let (kb, kr) = c[1];
        c[1] = (-kb, -kr);
    }
    c
}

/// The `(kb, kr)` of red, green and blue as two three-lane vectors, of the range `full` selects
/// and the matrix `matrix` (`TextureWord::YCBCR_MATRIX`'s value: 0 BT.601, 1 BT.709, 2 BT.2020).
/// Only integer green uses magnitudes (see [`selected_coefficients`]).
fn weights(fb: &mut FunctionBuilder<'_>, held: &Held, float: bool) -> BResult<[SValue; 2]> {
    let elem = match float {
        true => fb.f32_ty()?,
        false => i32_ty(fb)?,
    };
    let bits = |v: i32| match float {
        true => u64::from((v as f32).to_bits()),
        false => u64::from(v as u32),
    };
    let one = fb.u32_value(1)?;
    let two = fb.u32_value(2)?;
    let is709 = fb.binary(BinOp::IEqual, held.matrix, one)?;
    let is2020 = fb.binary(BinOp::IEqual, held.matrix, two)?;
    let is709 = splat(fb, is709, 3)?;
    let is2020 = splat(fb, is2020, 3)?;
    let full = splat(fb, held.full, 3)?;
    // The weight of Cb (`blue`) or of Cr, of the range and matrix the texture's flags select.
    let mut weight = |blue: bool| -> BResult<SValue> {
        let mut of_range = |range| -> BResult<SValue> {
            let mut of = |matrix| -> BResult<SValue> {
                let c = selected_coefficients(range, matrix, float);
                let v = c.map(|(kb, kr)| bits(if blue { kb } else { kr }));
                lanes(fb, elem, &v)
            };
            let bt601 = of(YCbCrMatrix::Bt601)?;
            let bt709 = of(YCbCrMatrix::Bt709)?;
            let bt2020 = of(YCbCrMatrix::Bt2020)?;
            let v = fb.select(is2020, bt2020, bt601)?;
            fb.select(is709, bt709, v)
        };
        let video = of_range(YCbCrRange::Video)?;
        let full_range = of_range(YCbCrRange::Full)?;
        fb.select(full, full_range, video)
    };
    Ok([weight(true)?, weight(false)?])
}

/// `yes` where `flag` holds, else `no`, each a value of `n` lanes (a scalar for 1): only the one a
/// known flag names is emitted.
fn either(
    fb: &mut FunctionBuilder<'_>,
    flag: Flag,
    n: u8,
    yes: impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>,
    no: impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>,
) -> BResult<SValue> {
    match flag {
        Flag::Known(true) => yes(fb),
        Flag::Known(false) => no(fb),
        Flag::Read(c) => {
            let a = yes(fb)?;
            let b = no(fb)?;
            let c = match n {
                1 => c,
                _ => splat(fb, c, n)?,
            };
            fb.select(c, a, b)
        }
    }
}

/// The `u32` constant `a` where `flag` holds, else `b`.
fn pick(fb: &mut FunctionBuilder<'_>, flag: Flag, a: u32, b: u32) -> BResult<SValue> {
    either(fb, flag, 1, |fb| fb.u32_value(a), |fb| fb.u32_value(b))
}

/// The `f32` constant `a` where `flag` holds, else `b`.
fn pick_f(fb: &mut FunctionBuilder<'_>, flag: Flag, a: f32, b: f32) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    either(
        fb,
        flag,
        1,
        |fb| lanes(fb, f, &[u64::from(a.to_bits())]),
        |fb| lanes(fb, f, &[u64::from(b.to_bits())]),
    )
}

/// The 10-bit codes (`u32`s) of codes `c` of a format whose codes are bytes where `eight`: `c << 2`
/// there, `c` itself else.
fn as_ten(fb: &mut FunctionBuilder<'_>, eight: Flag, c: SValue) -> BResult<SValue> {
    match eight {
        Flag::Known(false) => Ok(c),
        _ => {
            let by = pick(fb, eight, 2, 0)?;
            fb.binary(BinOp::ShiftLeftLogical, c, by)
        }
    }
}

/// The converted sums (an `ivec3`) of luma code `y` and chroma codes `cb` and `cr`
/// (`u32`s, bytes where `eight`, else 10-bit): the codes counted as 10-bit, `(c << u)` with
/// `u = 10 - b`; the luma term of the range, `9576 ((Y << u) - 64)` or
/// `256 floor((32768 Y + floor(m / 2)) / m)` with `m = 2^b - 1`; the sums
/// `T = L + kb Cb' + kr Cr'` in integers, green's as `L - (|kb| Cb' + |kr| Cr')`
/// ([`selected_coefficients`]), `Cb' = (Cb << u) - 512` (`bind::ycbcr_convert`).
fn converted_sums(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    eight: Flag,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let i = i32_ty(fb)?;
    let iv3 = fb.module().ty(SType::Vector { elem: i, len: 3 })?;
    let ki = |fb: &mut FunctionBuilder<'_>, v: i32| lanes(fb, i, &[u64::from(v as u32)]);
    let y10 = as_ten(fb, eight, y)?;
    let yi = fb.convert(ConvOp::Bitcast, y10, i)?;
    let k64 = ki(fb, 64)?;
    let video = fb.binary(BinOp::ISub, yi, k64)?;
    let k9576 = ki(fb, 9576)?;
    let video = fb.binary(BinOp::IMul, video, k9576)?;
    let k32768 = fb.u32_value(32768)?;
    let half = pick(fb, eight, 127, 511)?;
    let top = pick(fb, eight, 255, 1023)?;
    let full = fb.binary(BinOp::IMul, y, k32768)?;
    let full = fb.binary(BinOp::IAdd, full, half)?;
    let full = fb.binary(BinOp::UDiv, full, top)?;
    let full = fb.convert(ConvOp::Bitcast, full, i)?;
    let k256 = ki(fb, 256)?;
    let full = fb.binary(BinOp::IMul, full, k256)?;
    let l = fb.select(held.full, full, video)?;
    let k512 = ki(fb, 512)?;
    let cb = as_ten(fb, eight, cb)?;
    let cbi = fb.convert(ConvOp::Bitcast, cb, i)?;
    let cbi = fb.binary(BinOp::ISub, cbi, k512)?;
    let cr = as_ten(fb, eight, cr)?;
    let cri = fb.convert(ConvOp::Bitcast, cr, i)?;
    let cri = fb.binary(BinOp::ISub, cri, k512)?;
    let [kb, kr] = weights(fb, held, false)?;
    let l = fb.composite_construct(iv3, &[l; 3])?;
    let cbi = fb.composite_construct(iv3, &[cbi; 3])?;
    let cri = fb.composite_construct(iv3, &[cri; 3])?;
    let b = fb.binary(BinOp::IMul, kb, cbi)?;
    let r = fb.binary(BinOp::IMul, kr, cri)?;
    // Green subtracts the sum of its magnitudes' products where red and blue add theirs: the
    // same sum, exact in `i32`. |Cb'| and |Cr'| are at most 512 and a lane's two coefficient
    // magnitudes sum to at most 17615 (green's to at most 9904), so a chroma sum is within
    // 17615 * 512 and the luma term within 9576 * 959, far inside `i32`.
    let chroma = fb.binary(BinOp::IAdd, b, r)?;
    let added = fb.binary(BinOp::IAdd, l, chroma)?;
    let subtracted = fb.binary(BinOp::ISub, l, chroma)?;
    fb.vector_shuffle(added, subtracted, &[0, 4, 2])
}

/// Metal's converted texel (a `vec4` of `f32`) of codes `ycbcr` ([`converted_sums`]): each channel
/// `clamp((T + 2048) >> 12, 0, 2048) / 2048`, alpha 1 (`bind::ycbcr_convert`).
fn converted_codes(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    eight: Flag,
    ycbcr: [SValue; 3],
) -> BResult<SValue> {
    let i = i32_ty(fb)?;
    let f = fb.f32_ty()?;
    let fv3 = fb.module().ty(SType::Vector { elem: f, len: 3 })?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let t = converted_sums(fb, held, eight, ycbcr)?;
    let half = lanes(fb, i, &[2048; 3])?;
    let t = fb.binary(BinOp::IAdd, t, half)?;
    let twelve = lanes(fb, i, &[12; 3])?;
    let v = fb.binary(BinOp::ShiftRightArithmetic, t, twelve)?;
    let lo = lanes(fb, i, &[0; 3])?;
    let v = fb.glsl(GlslOp::SClamp, &[v, lo, half])?;
    let v = fb.convert(ConvOp::ConvertSToF, v, fv3)?;
    let step = lanes(fb, f, &[u64::from((1.0f32 / 2048.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let red = fb.composite_extract(v, &[0])?;
    let green = fb.composite_extract(v, &[1])?;
    let blue = fb.composite_extract(v, &[2])?;
    fb.composite_construct(fv4, &[red, green, blue, one])
}

/// The texel (a `vec4` of `f32`) of codes `ycbcr` of an `_sRGB` twin: each channel's encoded step
/// `q = clamp((T + 512) >> 10, 0, 8192)` ([`converted_sums`]) decoded between the curve's `knots`
/// to a linear step of `1 / 8192`, `16 K[i] + (K[i + 1] - K[i]) f` over 16 rounded to nearest even
/// (`bind::ycbcr_convert`, **sRGB**); alpha 1. Where `held.tile`, as Metal's tile holds it where a
/// pass loads it: that step rounded to the nearest a `half` holds, a tie up, a multiple of 4 from
/// 4096 up and of 2 from 2048 (an Apple M3 Max, macOS 27.0.1: every code of the loaded texels of
/// the conformance cases `ycbcr-converted-targets-*-srgb-load-draw`).
fn encoded_codes(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    eight: Flag,
    (ycbcr, knots): ([SValue; 3], SValue),
) -> BResult<SValue> {
    let i = i32_ty(fb)?;
    let f = fb.f32_ty()?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let k = |fb: &mut FunctionBuilder<'_>, v: i32| lanes(fb, i, &[u64::from(v as u32)]);
    let zero = k(fb, 0)?;
    let one = k(fb, 1)?;
    let two = k(fb, 2)?;
    let four = k(fb, 4)?;
    let ten = k(fb, 10)?;
    let half = k(fb, 512)?;
    let top = k(fb, 8192)?;
    let unit = lanes(fb, f, &[u64::from((1.0f32 / 8192.0).to_bits())])?;
    let t = converted_sums(fb, held, eight, ycbcr)?;
    let mut channels = Vec::with_capacity(4);
    for lane in 0..3 {
        let t = fb.composite_extract(t, &[lane])?;
        let t = fb.binary(BinOp::IAdd, t, half)?;
        let q = fb.binary(BinOp::ShiftRightArithmetic, t, ten)?;
        let q = fb.glsl(GlslOp::SClamp, &[q, zero, top])?;
        let j = fb.binary(BinOp::ShiftRightArithmetic, q, four)?;
        let last = k(fb, 511)?;
        let j = fb.glsl(GlslOp::SMin, &[j, last])?;
        let next = fb.binary(BinOp::IAdd, j, one)?;
        let at = fb.access_chain(knots, &[j])?;
        let at = fb.load(at, MemAccess::default())?;
        let above = fb.access_chain(knots, &[next])?;
        let above = fb.load(above, MemAccess::default())?;
        let first = fb.binary(BinOp::ShiftLeftLogical, j, four)?;
        let past = fb.binary(BinOp::ISub, q, first)?;
        let d = fb.binary(BinOp::ISub, above, at)?;
        let past = fb.binary(BinOp::IMul, d, past)?;
        let at = fb.binary(BinOp::ShiftLeftLogical, at, four)?;
        let sum = fb.binary(BinOp::IAdd, at, past)?;
        // Sixteenths to nearest even: 7 more, or 8 where the whole part is odd.
        let whole = fb.binary(BinOp::ShiftRightArithmetic, sum, four)?;
        let odd = fb.binary(BinOp::BitwiseAnd, whole, one)?;
        let seven = k(fb, 7)?;
        let more = fb.binary(BinOp::IAdd, sum, seven)?;
        let more = fb.binary(BinOp::IAdd, more, odd)?;
        let x = fb.binary(BinOp::ShiftRightArithmetic, more, four)?;
        let x = match held.tile {
            false => x,
            // To the nearest a `half` holds: by 1 up and its low bit off from 2048, by 2 and two
            // bits from 4096.
            true => {
                let quarter = k(fb, 2048)?;
                let mid = k(fb, 4096)?;
                let finer = fb.binary(BinOp::SLessThan, x, quarter)?;
                let coarse = fb.binary(BinOp::SGreaterThanEqual, x, mid)?;
                let by = fb.select(coarse, two, one)?;
                let by = fb.select(finer, zero, by)?;
                let x = fb.binary(BinOp::IAdd, x, by)?;
                let x = fb.binary(BinOp::ShiftRightArithmetic, x, by)?;
                fb.binary(BinOp::ShiftLeftLogical, x, by)?
            }
        };
        let x = fb.convert(ConvOp::ConvertSToF, x, f)?;
        channels.push(fb.binary(BinOp::FMul, x, unit)?);
    }
    channels.push(lanes(fb, f, &[u64::from(1.0f32.to_bits())])?);
    fb.composite_construct(fv4, &channels)
}

/// Metal's texel (a `vec4` of `f32`) of a format that reads its codes (`RGB*_2P`), of luma code
/// `y` and chroma codes `cb` and `cr` (`u32`s, bytes where `eight`, else 10-bit): red `Cr`, green
/// `Y` and blue `Cb`, each `code / (2^b - 1)` correctly rounded (`words::unorm_values`), alpha 1.
fn codes_texel(
    fb: &mut FunctionBuilder<'_>,
    eight: Flag,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let uv4 = fb.module().ty(SType::Vector { elem: u, len: 4 })?;
    let of = |fb: &mut FunctionBuilder<'_>, bits: u32| -> BResult<SValue> {
        // The alpha lane's code is the top code, whose value is 1.
        let top = fb.u32_value((1 << bits) - 1)?;
        let c = fb.composite_construct(uv4, &[cr, y, cb, top])?;
        super::words::unorm_values(fb, c, [bits; 4])
    };
    match eight {
        Flag::Known(true) => of(fb, 8),
        Flag::Known(false) => of(fb, 10),
        Flag::Read(e) => {
            let a = of(fb, 8)?;
            let b = of(fb, 10)?;
            let e = splat(fb, e, 4)?;
            fb.select(e, a, b)
        }
    }
}

/// The texel (a `vec4` of `f32`) of a format that reads its codes (`RGB*_2P`), of the sampled
/// values `y`, `cb` and `cr` (`f32`s, the device's values of the planes' bytes where `eight`,
/// else of their 16-bit words): red, green and blue the values of `Cr`, `Y` and `Cb` as the
/// device filtered them, a 16-bit word's `65535 v / 64 / 1023`, at most 1, which a word whose low
/// six bits are set passes above code 1023, alpha 1.
fn codes_values(
    fb: &mut FunctionBuilder<'_>,
    eight: Flag,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let v = fb.composite_construct(fv4, &[cr, y, cb, one])?;
    match eight {
        Flag::Known(true) => Ok(v),
        _ => {
            let k = u64::from((65535.0f32 / 64.0 / 1023.0).to_bits());
            let unit = u64::from(1.0f32.to_bits());
            let scale = either(
                fb,
                eight,
                4,
                |fb| lanes(fb, f, &[unit; 4]),
                |fb| lanes(fb, f, &[k, k, k, unit]),
            )?;
            let v = fb.binary(BinOp::FMul, v, scale)?;
            let top = lanes(fb, f, &[unit; 4])?;
            fb.glsl(GlslOp::FMin, &[v, top])
        }
    }
}

/// The converted texel (a `vec4` of `f32`) of the sampled values `y`, `cb` and `cr` (`f32`s, the
/// device's values of the planes' bytes where `eight`, else of their 16-bit words): each the
/// 10-bit code `1020 v` of a byte or `65535 v / 64` of a word, the conversion of
/// [`converted_codes`] in floats with nothing rounded, `clamp((T + 2048) / 4096, 0, 2048) / 2048`
/// (module docs).
fn converted_values(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    eight: Flag,
    ycbcr: [SValue; 3],
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let v = converted_sum(fb, held, eight, ycbcr)?;
    let half = lanes(fb, f, &[u64::from(2048.0f32.to_bits()); 3])?;
    let lo = lanes(fb, f, &[0; 3])?;
    let v = fb.glsl(GlslOp::FClamp, &[v, lo, half])?;
    let step = lanes(fb, f, &[u64::from((1.0f32 / 2048.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let red = fb.composite_extract(v, &[0])?;
    let green = fb.composite_extract(v, &[1])?;
    let blue = fb.composite_extract(v, &[2])?;
    fb.composite_construct(fv4, &[red, green, blue, one])
}

/// The conversion of [`converted_values`] before its clamp (a `vec3` of `f32`): each channel's
/// `(T + 2048) / 4096`, on the grid's scale of 2048 to the unit, affine in `y`, `cb` and `cr`.
fn converted_sum(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    eight: Flag,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let fv3 = fb.module().ty(SType::Vector { elem: f, len: 3 })?;
    let kf = |fb: &mut FunctionBuilder<'_>, v: f32| lanes(fb, f, &[u64::from(v.to_bits())]);
    let code = pick_f(fb, eight, 1020.0, 65535.0 / 64.0)?;
    let y = fb.binary(BinOp::FMul, y, code)?;
    let cb = fb.binary(BinOp::FMul, cb, code)?;
    let cr = fb.binary(BinOp::FMul, cr, code)?;
    let k64 = kf(fb, 64.0)?;
    let video = fb.binary(BinOp::FSub, y, k64)?;
    let k9576 = kf(fb, 9576.0)?;
    let video = fb.binary(BinOp::FMul, video, k9576)?;
    // `256 · 32768 Y / m` of the code `Y` of `b` bits, from its 10-bit code `Y << u`.
    let scale = pick_f(
        fb,
        eight,
        256.0 * 32768.0 / 1020.0,
        256.0 * 32768.0 / 1023.0,
    )?;
    let full = fb.binary(BinOp::FMul, y, scale)?;
    let l = fb.select(held.full, full, video)?;
    let k512 = kf(fb, 512.0)?;
    let cb = fb.binary(BinOp::FSub, cb, k512)?;
    let cr = fb.binary(BinOp::FSub, cr, k512)?;
    let [kb, kr] = weights(fb, held, true)?;
    let l = fb.composite_construct(fv3, &[l; 3])?;
    let cb = fb.composite_construct(fv3, &[cb; 3])?;
    let cr = fb.composite_construct(fv3, &[cr; 3])?;
    let b = fb.binary(BinOp::FMul, kb, cb)?;
    let r = fb.binary(BinOp::FMul, kr, cr)?;
    let t = fb.binary(BinOp::FAdd, l, b)?;
    let t = fb.binary(BinOp::FAdd, t, r)?;
    let half = lanes(fb, f, &[u64::from(2048.0f32.to_bits()); 3])?;
    let t = fb.binary(BinOp::FAdd, t, half)?;
    let unit = lanes(fb, f, &[u64::from((1.0f32 / 4096.0).to_bits()); 3])?;
    fb.binary(BinOp::FMul, t, unit)
}

/// The texel (a `vec4` of `f32`) of the sampled values `y`, `cb` and `cr` (`f32`s, the device's
/// samples of the luma plane and of the chroma plane's two lanes) of the site's format: its codes'
/// values ([`codes_values`]) or converted ([`converted_values`]).
pub(crate) fn sampled_texel(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    ycbcr: [SValue; 3],
) -> BResult<SValue> {
    let codes = held.flag(fb, reads_codes, |_| true)?;
    either(
        fb,
        codes,
        4,
        |fb| {
            let eight = held.eight(fb, reads_codes)?;
            codes_values(fb, eight, ycbcr)
        },
        |fb| {
            let eight = held.eight(fb, |f| !reads_codes(f))?;
            converted_values(fb, held, eight, ycbcr)
        },
    )
}

/// The converted texel (a `vec4` of `f32`) of a linear sample whose luma taps within the texture
/// weigh `w` in all and whose chroma taps within it weigh `wc` on the chroma plane's grid (`f32`s),
/// and whose other taps are the border colour `k` (an `f32`, 0 or 1, the value of each plane's
/// border texel), of a texture whose chroma plane is subsampled where `subsampled`: the device's
/// sampled values `y`, `cb` and `cr` less the border's share, `(1 - w) k` of the luma and
/// `(1 - wc) k` of the chroma, a subsampled texture's chroma then scaled by `w / wc` to the luma
/// taps' weight (Metal filters its texels on the luma grid, each texel's chroma from the chroma
/// texels around it), the conversion's sum less its constant's share `(1 - w) g(0)`, which leaves
/// the taps' own converted values' weighted sum, clamped to `[0, w]` of the unit, and the border
/// colour's share added: Metal's border texel is the colour itself, alpha 1. Where every luma tap
/// lies past the edge so does every chroma tap, and `w / wc` is taken as 0.
fn converted_bordered(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    (eight, subsampled): (Flag, Flag),
    [y, cb, cr]: [SValue; 3],
    ((w, wc), k): ((SValue, SValue), SValue),
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let rest = fb.binary(BinOp::FSub, one, w)?;
    let share = fb.binary(BinOp::FMul, rest, k)?;
    let y = fb.binary(BinOp::FSub, y, share)?;
    let whole = [cb, cr];
    let mut chroma = [cb, cr];
    for c in &mut chroma {
        *c = fb.binary(BinOp::FSub, *c, share)?;
    }
    let chroma = match subsampled {
        Flag::Known(false) => chroma,
        subsampled => {
            let rest = fb.binary(BinOp::FSub, one, wc)?;
            let share = fb.binary(BinOp::FMul, rest, k)?;
            let least = lanes(fb, f, &[u64::from(f32::MIN_POSITIVE.to_bits())])?;
            let wc = fb.glsl(GlslOp::FMax, &[wc, least])?;
            let scale = fb.binary(BinOp::FDiv, w, wc)?;
            let mut scaled = whole;
            for c in &mut scaled {
                let v = fb.binary(BinOp::FSub, *c, share)?;
                *c = fb.binary(BinOp::FMul, v, scale)?;
            }
            match subsampled {
                Flag::Read(s) => [
                    fb.select(s, scaled[0], chroma[0])?,
                    fb.select(s, scaled[1], chroma[1])?,
                ],
                Flag::Known(_) => scaled,
            }
        }
    };
    let [cb, cr] = chroma;
    let g = converted_sum(fb, held, eight, [y, cb, cr])?;
    let none = lanes(fb, f, &[0])?;
    let g0 = converted_sum(fb, held, eight, [none; 3])?;
    let rest = splat(fb, rest, 3)?;
    let g0 = fb.binary(BinOp::FMul, g0, rest)?;
    let sum = fb.binary(BinOp::FSub, g, g0)?;
    let k2048 = lanes(fb, f, &[u64::from(2048.0f32.to_bits())])?;
    let top = fb.binary(BinOp::FMul, w, k2048)?;
    let top = splat(fb, top, 3)?;
    let lo = lanes(fb, f, &[0; 3])?;
    let v = fb.glsl(GlslOp::FClamp, &[sum, lo, top])?;
    let step = lanes(fb, f, &[u64::from((1.0f32 / 2048.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let share = splat(fb, share, 3)?;
    let v = fb.binary(BinOp::FAdd, v, share)?;
    let red = fb.composite_extract(v, &[0])?;
    let green = fb.composite_extract(v, &[1])?;
    let blue = fb.composite_extract(v, &[2])?;
    fb.composite_construct(fv4, &[red, green, blue, one])
}

/// How an axis of a texture held as its planes addresses a texel past its edge, by the format's
/// shape and the axis's mode (module docs, **Addressing**): whether it clamps to the edge
/// (`clamp`, a texture of codes under a border mode, a subsampled texture under every other
/// mode), and whether its texels past the edge are the border colour (`lone`, a border axis
/// that does not clamp).
#[derive(Clone, Copy)]
struct Class {
    clamp: Flag,
    lone: Flag,
}

/// The [`Class`] of axis `axis` of a texture whose chroma plane is subsampled where `subsampled`
/// and whose texels are its codes where `codes`.
fn class(
    fb: &mut FunctionBuilder<'_>,
    axis: Axis,
    (subsampled, codes): (Flag, Flag),
) -> BResult<Class> {
    let unbordered = axis.border.not(fb)?;
    let edge = subsampled.and(fb, unbordered)?;
    let codes_border = codes.and(fb, axis.border)?;
    let clamp = edge.or(fb, codes_border)?;
    let open = clamp.not(fb)?;
    let lone = axis.border.and(fb, open)?;
    Ok(Class { clamp, lone })
}

/// The texel (a `u32`) a texel index `i` (an `f32` holding an integer) reads on axis `axis` of
/// [`Class`] `class` and `n` texels (a `u32`, and `nf` as an `f32`), and whether it lies past a
/// border edge whose texels are the border colour: clamped to the edge (clamp to edge, a border
/// mode, and where the axis clamps), mirrored then clamped (mirror clamp to edge), wrapped
/// (repeat), or mirrored every other period (mirrored repeat), in integers. `i` is held within
/// 2^24 texels of the texture, so it converts, and the texel is within the texture whatever `i`.
fn texel_index(
    fb: &mut FunctionBuilder<'_>,
    (axis, class): (Axis, Class),
    i: SValue,
    (n, nf): (SValue, SValue),
) -> BResult<(SValue, Flag)> {
    let f = fb.f32_ty()?;
    let kf = |fb: &mut FunctionBuilder<'_>, v: f32| lanes(fb, f, &[u64::from(v.to_bits())]);
    let zero = kf(fb, 0.0)?;
    let one = kf(fb, 1.0)?;
    let last = fb.binary(BinOp::FSub, nf, one)?;
    let below = fb.binary(BinOp::FOrdLessThan, i, zero)?;
    let far = kf(fb, 16_777_216.0)?;
    let near = kf(fb, -16_777_216.0)?;
    let within_far = fb.glsl(GlslOp::FClamp, &[i, near, far])?;
    let i32_ = i32_ty(fb)?;
    let u32_ = fb.uint_ty(32)?;
    let k = fb.convert(ConvOp::ConvertFToS, within_far, i32_)?;
    let bits = fb.convert(ConvOp::Bitcast, k, u32_)?;
    // `-1 - k` where `k` is negative.
    let flipped = fb.unary(UnOp::Not, bits)?;
    let none = lanes(fb, i32_, &[0])?;
    let negative = fb.binary(BinOp::SLessThan, k, none)?;
    let unit = fb.u32_value(1)?;
    let top = fb.binary(BinOp::ISub, n, unit)?;
    // `k mod m`, at least 0, of a period of `m` texels.
    let wrap = |fb: &mut FunctionBuilder<'_>, m: SValue| -> BResult<SValue> {
        let up = fb.binary(BinOp::UMod, bits, m)?;
        let down = fb.binary(BinOp::UMod, flipped, m)?;
        let end = fb.binary(BinOp::ISub, m, unit)?;
        let down = fb.binary(BinOp::ISub, end, down)?;
        fb.select(negative, down, up)
    };
    let top_i = fb.convert(ConvOp::Bitcast, top, i32_)?;
    let edged = fb.glsl(GlslOp::SClamp, &[k, none, top_i])?;
    let edged = fb.convert(ConvOp::Bitcast, edged, u32_)?;
    if let Flag::Known(true) = class.clamp {
        return Ok((edged, Flag::Known(false)));
    }
    let mirrored = fb.select(negative, flipped, bits)?;
    let mirrored = fb.glsl(GlslOp::UMin, &[mirrored, top])?;
    let wrapped = wrap(fb, n)?;
    let twice = fb.binary(BinOp::IAdd, n, n)?;
    let j = wrap(fb, twice)?;
    let first = fb.binary(BinOp::ULessThan, j, n)?;
    let end = fb.binary(BinOp::ISub, twice, unit)?;
    let back = fb.binary(BinOp::ISub, end, j)?;
    let swung = fb.select(first, j, back)?;
    let is = |fb: &mut FunctionBuilder<'_>, mode: SamplerAddressMode| -> BResult<SValue> {
        let m = fb.u32_value(mode.as_raw())?;
        fb.binary(BinOp::IEqual, axis.mode, m)
    };
    let mirror_clamp = is(fb, SamplerAddressMode::MirrorClampToEdge)?;
    let at = fb.select(mirror_clamp, mirrored, edged)?;
    let repeat = is(fb, SamplerAddressMode::Repeat)?;
    let at = fb.select(repeat, wrapped, at)?;
    let mirror_repeat = is(fb, SamplerAddressMode::MirrorRepeat)?;
    let at = fb.select(mirror_repeat, swung, at)?;
    let at = either(fb, class.clamp, 1, |_| Ok(edged), |_| Ok(at))?;
    let outside = match class.lone {
        Flag::Known(false) => Flag::Known(false),
        lone => {
            let past = fb.binary(BinOp::FOrdGreaterThan, i, last)?;
            let o = fb.binary(BinOp::LogicalOr, below, past)?;
            lone.and(fb, Flag::Read(o))?
        }
    };
    Ok((at, outside))
}

/// One axis of a sample of a texture held as its planes (module docs, **Addressing**): whether
/// it clamps to the edge, the coordinate each plane is sampled at (its own), the texel a nearest
/// sample reads, whether that texel is past the edge where the texture's texels there are the
/// border colour, and the weight of a linear sample's taps within the texture where they may not
/// all be, on the luma plane's grid and on the chroma plane's.
struct Addressed {
    clamp: Flag,
    luma: SValue,
    chroma: SValue,
    at: SValue,
    outside: Flag,
    weight: Option<(SValue, SValue)>,
}

/// [`Addressed`] of the coordinate `u` (an `f32`, normalized, any texel offset moved into it) on
/// an axis `axis` of `n` luma texels (a `u32`, and `nf` as an `f32`) and `nc` chroma texels (an
/// `f32`), each of two luma texels where `halved`, of a texture whose chroma plane is subsampled
/// where `subsampled` and whose texels are its codes where `codes`.
fn addressed(
    fb: &mut FunctionBuilder<'_>,
    axis: Axis,
    (subsampled, codes): (Flag, Flag),
    u: SValue,
    (n, nf): (SValue, SValue),
    (nc, halved): (SValue, Flag),
) -> BResult<Addressed> {
    let f = fb.f32_ty()?;
    let kf = |fb: &mut FunctionBuilder<'_>, v: f32| lanes(fb, f, &[u64::from(v.to_bits())]);
    let class = class(fb, axis, (subsampled, codes))?;
    let half = kf(fb, 0.5)?;
    let one = kf(fb, 1.0)?;
    // The coordinate `u` of a plane of `m` texels within its edge texels' centres.
    let within = |fb: &mut FunctionBuilder<'_>, u: SValue, m: SValue| -> BResult<SValue> {
        let lo = fb.binary(BinOp::FDiv, half, m)?;
        let hi = fb.binary(BinOp::FSub, one, lo)?;
        fb.glsl(GlslOp::FClamp, &[u, lo, hi])
    };
    // The chroma plane's coordinate at the texture's: the same, or where the plane halves the axis
    // that times `n / 2 nc`, written `1 - (n & 1) / 2 nc`: exactly 1 of an even `n`, however the
    // device divides.
    let scale = match halved {
        Flag::Known(false) => None,
        halved => {
            let unit = fb.u32_value(1)?;
            let past = fb.binary(BinOp::BitwiseAnd, n, unit)?;
            let past = fb.convert(ConvOp::ConvertUToF, past, f)?;
            let covered = fb.binary(BinOp::FAdd, nc, nc)?;
            let past = fb.binary(BinOp::FDiv, past, covered)?;
            let scale = fb.binary(BinOp::FSub, one, past)?;
            Some(either(fb, halved, 1, |_| Ok(scale), |_| Ok(one))?)
        }
    };
    let on_chroma = |fb: &mut FunctionBuilder<'_>, u: SValue| match scale {
        None => Ok(u),
        Some(scale) => fb.binary(BinOp::FMul, u, scale),
    };
    let own = on_chroma(fb, u)?;
    let (luma, chroma) = match class.clamp {
        Flag::Known(false) => (u, own),
        clamp => {
            // Metal clamps to the edge texel, whose chroma is its own: the texture's clamped
            // coordinate on the plane, within the plane's edge texels' centres.
            let c = within(fb, u, nf)?;
            let on = on_chroma(fb, c)?;
            let on = within(fb, on, nc)?;
            (
                either(fb, clamp, 1, |_| Ok(c), |_| Ok(u))?,
                either(fb, clamp, 1, |_| Ok(on), |_| Ok(own))?,
            )
        }
    };
    // The nearest texel `floor(u n)`.
    let t = fb.binary(BinOp::FMul, u, nf)?;
    let i = fb.glsl(GlslOp::Floor, &[t])?;
    let (at, outside) = texel_index(fb, (axis, class), i, (n, nf))?;
    // The weight within a plane of `m` texels of a linear sample's two taps at its coordinate `u`,
    // `floor(u m - 1/2)` and the one after, weighted `1 - f` and `f`.
    let inside = |fb: &mut FunctionBuilder<'_>, u: SValue, m: SValue| -> BResult<SValue> {
        let t = fb.binary(BinOp::FMul, u, m)?;
        let t = fb.binary(BinOp::FSub, t, half)?;
        let i0 = fb.glsl(GlslOp::Floor, &[t])?;
        let fraction = fb.binary(BinOp::FSub, t, i0)?;
        let rest = fb.binary(BinOp::FSub, one, fraction)?;
        let zero = kf(fb, 0.0)?;
        let minus = kf(fb, -1.0)?;
        let last = fb.binary(BinOp::FSub, m, one)?;
        let from = fb.binary(BinOp::FOrdGreaterThanEqual, i0, zero)?;
        let to = fb.binary(BinOp::FOrdLessThan, i0, m)?;
        let first = fb.binary(BinOp::LogicalAnd, from, to)?;
        let from = fb.binary(BinOp::FOrdGreaterThanEqual, i0, minus)?;
        let to = fb.binary(BinOp::FOrdLessThan, i0, last)?;
        let second = fb.binary(BinOp::LogicalAnd, from, to)?;
        let a = fb.select(first, rest, zero)?;
        let c = fb.select(second, fraction, zero)?;
        fb.binary(BinOp::FAdd, a, c)
    };
    let weight = match class.lone {
        Flag::Known(false) => None,
        lone => {
            let w = inside(fb, u, nf)?;
            let w = either(fb, lone, 1, |_| Ok(w), |_| Ok(one))?;
            // A 4:4:4 texture's chroma taps are its luma taps.
            let wc = match subsampled {
                Flag::Known(false) => w,
                _ => {
                    let wc = inside(fb, own, nc)?;
                    either(fb, lone, 1, |_| Ok(wc), |_| Ok(one))?
                }
            };
            Some((w, wc))
        }
    };
    Ok(Addressed {
        clamp: class.clamp,
        luma,
        chroma,
        at,
        outside,
        weight,
    })
}

/// The texel offset of operands `ops` as a `vec2` of `f32`, where they have one.
fn offset_of(fb: &mut FunctionBuilder<'_>, ops: &ImageOperands) -> BResult<Option<SValue>> {
    match ops.const_offset.or(ops.offset) {
        None => Ok(None),
        Some(offset) => {
            let f = fb.f32_ty()?;
            let fv2 = fb.module().ty(SType::Vector { elem: f, len: 2 })?;
            Ok(Some(fb.convert(ConvOp::ConvertSToF, offset, fv2)?))
        }
    }
}

/// Metal's texel (a `vec4` of `f32`) at `at` (a `uvec2`) of the texture held as its planes
/// `planes`, or the border colour `k` (an `f32`, 0 or 1) with alpha 1 where `outside`.
fn texel_or_border(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    planes: Planes,
    (at, outside): (SValue, Flag),
    k: SValue,
) -> BResult<SValue> {
    let zero = fb.u32_value(0)?;
    let level = ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    };
    let luma = fb.fetch(planes.luma, at, &level)?;
    let exact = texel(fb, held, (luma, planes.chroma), at)?;
    match outside {
        Flag::Known(false) => Ok(exact),
        _ => {
            let f = fb.f32_ty()?;
            let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
            let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
            let colour = fb.composite_construct(fv4, &[k, k, k, one])?;
            either(fb, outside, 4, |_| Ok(colour), |_| Ok(exact))
        }
    }
}

/// A gather (a `vec4` of `f32`) of component `component` of the texture held as its planes
/// `planes` at the normalized coordinate `coord` (a `vec2` of `f32`) with operands `ops`, by a
/// sampler of `flags` (module docs, **A gather**): the component of Metal's texel ([`texel`]) at
/// each of the footprint's four texels, `(i, j + 1)`, `(i + 1, j + 1)`, `(i + 1, j)` and `(i, j)`
/// from `i = floor(u w - 1/2)` and the texel offset, each addressed as a nearest sample's texel
/// is, or the border colour's past a border edge.
pub(crate) fn gathered(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    planes: Planes,
    (coord, ops): (SValue, ImageOperands),
    component: u32,
    flags: SamplerFlags,
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let u = fb.uint_ty(32)?;
    let fv2 = fb.module().ty(SType::Vector { elem: f, len: 2 })?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let zero = fb.u32_value(0)?;
    let size = fb.query(ImageQuery::SizeLod(zero), planes.luma)?;
    let luma_size = fb.convert(ConvOp::ConvertUToF, size, fv2)?;
    let offset = offset_of(fb, &ops)?;
    let subsampled = held.flag(fb, |f| f.subsampling.halved() != [false, false], |_| true)?;
    let codes_read = held.flag(fb, reads_codes, |_| true)?;
    let half = lanes(fb, f, &[u64::from(0.5f32.to_bits())])?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    // Each axis's two texels, `floor(u n - 1/2)` and the one after, with the offset.
    let [s_axis, t_axis] = flags.axes;
    let along =
        |fb: &mut FunctionBuilder<'_>, axis: Axis, lane: u32| -> BResult<[(SValue, Flag); 2]> {
            let c = fb.composite_extract(coord, &[lane])?;
            let n = fb.composite_extract(size, &[lane])?;
            let nf = fb.composite_extract(luma_size, &[lane])?;
            let class = class(fb, axis, (subsampled, codes_read))?;
            let t = fb.binary(BinOp::FMul, c, nf)?;
            let t = fb.binary(BinOp::FSub, t, half)?;
            let i0 = fb.glsl(GlslOp::Floor, &[t])?;
            let i0 = match offset {
                None => i0,
                Some(offset) => {
                    let o = fb.composite_extract(offset, &[lane])?;
                    fb.binary(BinOp::FAdd, i0, o)?
                }
            };
            let i1 = fb.binary(BinOp::FAdd, i0, one)?;
            Ok([
                texel_index(fb, (axis, class), i0, (n, nf))?,
                texel_index(fb, (axis, class), i1, (n, nf))?,
            ])
        };
    let [s0, s1] = along(fb, s_axis, 0)?;
    let [t0, t1] = along(fb, t_axis, 1)?;
    let k = pick_f(fb, flags.white, 1.0, 0.0)?;
    let mut lanes_out = Vec::with_capacity(4);
    for ((x, x_out), (y, y_out)) in [(s0, t1), (s1, t1), (s1, t0), (s0, t0)] {
        let at = fb.composite_construct(uv2, &[x, y])?;
        let outside = x_out.or(fb, y_out)?;
        let v = texel_or_border(fb, held, planes, (at, outside), k)?;
        lanes_out.push(fb.composite_extract(v, &[component])?);
    }
    fb.composite_construct(fv4, &lanes_out)
}

/// A sample (a `vec4` of `f32`) of the texture held as its planes `planes` at the normalized
/// coordinate `coord` (a `vec2` of `f32`) with operands `ops`, by a sampler of `flags`, whose
/// device sample of the luma plane there is `native` (module docs, **A sample** and
/// **Addressing**): a nearest sample's Metal texel ([`texel`]) at the texel the coordinate selects,
/// or the border colour past a border edge; a linear sample's planes' samples at each axis's
/// coordinate, converted ([`sampled_texel`]), with the border's share where the taps reach past
/// a border edge.
pub(crate) fn sampled(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    planes: Planes,
    (coord, ops): (SValue, ImageOperands),
    flags: SamplerFlags,
    native: SValue,
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let u = fb.uint_ty(32)?;
    let fv2 = fb.module().ty(SType::Vector { elem: f, len: 2 })?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let zero = fb.u32_value(0)?;
    let size = fb.query(ImageQuery::SizeLod(zero), planes.luma)?;
    let luma_size = fb.convert(ConvOp::ConvertUToF, size, fv2)?;
    let chroma_size = fb.query(ImageQuery::SizeLod(zero), planes.chroma)?;
    let chroma_size = fb.convert(ConvOp::ConvertUToF, chroma_size, fv2)?;
    // A texel offset is the luma plane's texels, `offset / size` of the normalized coordinate.
    let moved = match offset_of(fb, &ops)? {
        None => coord,
        Some(offset) => {
            let moved = fb.binary(BinOp::FDiv, offset, luma_size)?;
            fb.binary(BinOp::FAdd, coord, moved)?
        }
    };
    let ops = ImageOperands {
        const_offset: None,
        offset: None,
        ..ops
    };
    let subsampled = held.flag(fb, |f| f.subsampling.halved() != [false, false], |_| true)?;
    let codes_read = held.flag(fb, reads_codes, |_| true)?;
    let [s_half, t_half] = [
        held.flag(fb, |f| f.subsampling.halved()[0], |_| true)?,
        held.flag(fb, |f| f.subsampling.halved()[1], |_| true)?,
    ];
    let [s_axis, t_axis] = flags.axes;
    let along = |fb: &mut FunctionBuilder<'_>, axis: Axis, lane: u32, half| -> BResult<Addressed> {
        let c = fb.composite_extract(moved, &[lane])?;
        let n = fb.composite_extract(size, &[lane])?;
        let nf = fb.composite_extract(luma_size, &[lane])?;
        let nc = fb.composite_extract(chroma_size, &[lane])?;
        let chroma = (nc, half);
        addressed(fb, axis, (subsampled, codes_read), c, (n, nf), chroma)
    };
    let s = along(fb, s_axis, 0, s_half)?;
    let t = along(fb, t_axis, 1, t_half)?;
    let k = pick_f(fb, flags.white, 1.0, 0.0)?;
    let nearest = |fb: &mut FunctionBuilder<'_>| -> BResult<SValue> {
        let at = fb.composite_construct(uv2, &[s.at, t.at])?;
        let outside = s.outside.or(fb, t.outside)?;
        texel_or_border(fb, held, planes, (at, outside), k)
    };
    let linear = |fb: &mut FunctionBuilder<'_>| -> BResult<SValue> {
        // Where neither axis clamps, the luma plane's sample is the device's own.
        let y = match (s.clamp, t.clamp) {
            (Flag::Known(false), Flag::Known(false)) => fb.composite_extract(native, &[0])?,
            _ => {
                let at = fb.composite_construct(fv2, &[s.luma, t.luma])?;
                let si = fb.sampled_image(planes.luma, planes.sampler)?;
                let x = fb.sample(si, at, None, false, &ops)?;
                fb.composite_extract(x, &[0])?
            }
        };
        let at = fb.composite_construct(fv2, &[s.chroma, t.chroma])?;
        let si = fb.sampled_image(planes.chroma, planes.sampler)?;
        let c = fb.sample(si, at, None, false, &ops)?;
        let cb = fb.composite_extract(c, &[0])?;
        let cr = fb.composite_extract(c, &[1])?;
        let weights = match (s.weight, t.weight) {
            (None, None) => return sampled_texel(fb, held, [y, cb, cr]),
            (Some(w), None) | (None, Some(w)) => w,
            (Some((a, ac)), Some((b, bc))) => (
                fb.binary(BinOp::FMul, a, b)?,
                fb.binary(BinOp::FMul, ac, bc)?,
            ),
        };
        either(
            fb,
            codes_read,
            4,
            |fb| {
                let eight = held.eight(fb, reads_codes)?;
                codes_values(fb, eight, [y, cb, cr])
            },
            |fb| {
                let eight = held.eight(fb, |f| !reads_codes(f))?;
                converted_bordered(fb, held, (eight, subsampled), [y, cb, cr], (weights, k))
            },
        )
    };
    // An `_sRGB` twin's linear sample mixes four of Metal's texels, as its curve does not commute
    // with the planes' filters.
    let srgb = held.flag(fb, reads_srgb, |_| true)?;
    let mixed = |fb: &mut FunctionBuilder<'_>| filtered(fb, held, planes, (moved, size), flags, k);
    let any = |fb: &mut FunctionBuilder<'_>| either(fb, srgb, 4, mixed, linear);
    either(fb, flags.nearest, 4, nearest, any)
}

/// A linear sample (a `vec4` of `f32`) of the texture held as its planes `planes`, of `size` (a
/// `uvec2`) luma texels, at the normalized coordinate `coord` (a `vec2` of `f32`), by a sampler of
/// `flags` and border colour `k` (an `f32`, 0 or 1): Metal's texel ([`texel`]) at each of the four
/// texels `floor(u n - 1/2)` and the one after it on each axis, addressed as a nearest sample's
/// texel is, or the border colour past a border edge, mixed by the coordinate's fractions in `f32`
/// (`PrecisionNote::PlaneSampleConversion`: an Apple M3 Max, macOS 27.0.1, mixes by fractions to
/// 256ths and rounds to `1 / 8192`).
fn filtered(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    planes: Planes,
    (coord, size): (SValue, SValue),
    flags: SamplerFlags,
    k: SValue,
) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let u = fb.uint_ty(32)?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let [s_axis, t_axis] = flags.axes;
    let [along_s, along_t] = [(0, s_axis), (1, t_axis)].map(|(lane, axis)| -> BResult<_> {
        let n = fb.composite_extract(size, &[lane])?;
        let nf = fb.convert(ConvOp::ConvertUToF, n, f)?;
        let c = fb.composite_extract(coord, &[lane])?;
        taps(fb, held, axis, c, (n, nf))
    });
    let ((s0, s1, fs), (t0, t1, ft)) = (along_s?, along_t?);
    let fs = splat(fb, fs, 4)?;
    let ft = splat(fb, ft, 4)?;
    let row = |fb: &mut FunctionBuilder<'_>, (y, y_out): (SValue, Flag)| -> BResult<SValue> {
        let mut texels = [k; 2];
        for (texel, (x, x_out)) in texels.iter_mut().zip([s0, s1]) {
            let at = fb.composite_construct(uv2, &[x, y])?;
            let outside = x_out.or(fb, y_out)?;
            *texel = texel_or_border(fb, held, planes, (at, outside), k)?;
        }
        fb.glsl(GlslOp::FMix, &[texels[0], texels[1], fs])
    };
    let first = row(fb, t0)?;
    let second = row(fb, t1)?;
    fb.glsl(GlslOp::FMix, &[first, second, ft])
}

/// One axis's two taps of a linear sample at the normalized coordinate `u` (an `f32`) of `n`
/// texels (a `u32`, and `nf` as an `f32`): the texel `floor(u n - 1/2)` and the one after it, each
/// addressed ([`texel_index`]), and the weight of the second.
fn taps(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    axis: Axis,
    u: SValue,
    (n, nf): (SValue, SValue),
) -> BResult<((SValue, Flag), (SValue, Flag), SValue)> {
    let f = fb.f32_ty()?;
    let half = lanes(fb, f, &[u64::from(0.5f32.to_bits())])?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let subsampled = held.flag(fb, |f| f.subsampling.halved() != [false, false], |_| true)?;
    let codes_read = held.flag(fb, reads_codes, |_| true)?;
    let class = class(fb, axis, (subsampled, codes_read))?;
    let t = fb.binary(BinOp::FMul, u, nf)?;
    let t = fb.binary(BinOp::FSub, t, half)?;
    let i0 = fb.glsl(GlslOp::Floor, &[t])?;
    let i1 = fb.binary(BinOp::FAdd, i0, one)?;
    let weight = fb.binary(BinOp::FSub, t, i0)?;
    let first = texel_index(fb, (axis, class), i0, (n, nf))?;
    let second = texel_index(fb, (axis, class), i1, (n, nf))?;
    Ok((first, second, weight))
}

/// The codes (`u32`s, or a `uvecN` of `n` lanes) of the device's values `v` (`f32`s or a `vecN`):
/// a byte's `floor(255 v + 1/2)` where `eight`, else a 16-bit word's top 10 bits,
/// `floor(65535 v + 1/2) >> 6`.
fn codes(fb: &mut FunctionBuilder<'_>, v: SValue, n: u8, eight: Flag) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let u = fb.uint_ty(32)?;
    let uty = match n {
        1 => u,
        _ => fb.module().ty(SType::Vector { elem: u, len: n })?,
    };
    let each = |fb: &mut FunctionBuilder<'_>, elem, bits: u64| {
        lanes(fb, elem, &vec![bits; usize::from(n)])
    };
    let words = either(
        fb,
        eight,
        n,
        |fb| each(fb, f, u64::from(255.0f32.to_bits())),
        |fb| each(fb, f, u64::from(65535.0f32.to_bits())),
    )?;
    let half = each(fb, f, u64::from(0.5f32.to_bits()))?;
    let scaled = fb.binary(BinOp::FMul, v, words)?;
    let nudged = fb.binary(BinOp::FAdd, scaled, half)?;
    let word = fb.convert(ConvOp::ConvertFToU, nudged, uty)?;
    match eight {
        Flag::Known(true) => Ok(word),
        _ => {
            let six = either(fb, eight, n, |fb| each(fb, u, 0), |fb| each(fb, u, 6))?;
            fb.binary(BinOp::ShiftRightLogical, word, six)
        }
    }
}

/// The chroma plane's columns (or rows) texel `t` (a `u32`) reads on an axis of `n` chroma
/// texels: where the plane halves the axis (`halved`), `t / 2`, and the one after it for an odd
/// `t`, before it for an even `t`, clamped; else `t` twice, the pair at its own column (or row).
fn chroma_axis(
    fb: &mut FunctionBuilder<'_>,
    t: SValue,
    n: SValue,
    halved: Flag,
) -> BResult<[SValue; 2]> {
    let halves = |fb: &mut FunctionBuilder<'_>| -> BResult<[SValue; 2]> {
        let one = fb.u32_value(1)?;
        let zero = fb.u32_value(0)?;
        let c = fb.binary(BinOp::ShiftRightLogical, t, one)?;
        let parity = fb.binary(BinOp::BitwiseAnd, t, one)?;
        let odd = fb.binary(BinOp::INotEqual, parity, zero)?;
        let last = fb.binary(BinOp::ISub, n, one)?;
        let up = fb.binary(BinOp::IAdd, c, one)?;
        let next = fb.glsl(GlslOp::UMin, &[up, last])?;
        let floor = fb.glsl(GlslOp::UMax, &[c, one])?;
        let prev = fb.binary(BinOp::ISub, floor, one)?;
        Ok([c, fb.select(odd, next, prev)?])
    };
    match halved {
        Flag::Known(true) => halves(fb),
        Flag::Known(false) => Ok([t, t]),
        Flag::Read(h) => {
            let [c, d] = halves(fb)?;
            Ok([fb.select(h, c, t)?, fb.select(h, d, t)?])
        }
    }
}

/// Metal's texel at `at` (a `uvec2` within the texture) of the texture whose luma plane's value
/// there is `luma` (the device's fetch, a `vec4` of `f32`) and whose chroma plane is `chroma` (module
/// docs): four chroma fetches at the base level, the codes, the `9 / 3 / 3 / 1` filter (on an axis
/// the plane does not halve, both taps the texel's own), and the conversion or the codes' values.
/// Of a texture known to be of a 4:4:4 format, one chroma fetch, whose codes the filter keeps.
pub(crate) fn texel(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    (luma, chroma): (SValue, SValue),
    at: SValue,
) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let eight = held.eight(fb, |_| true)?;
    let y = fb.composite_extract(luma, &[0])?;
    let y = codes(fb, y, 1, eight)?;
    let zero = fb.u32_value(0)?;
    let ops = ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    };
    // The chroma pair's codes at `site` of its plane.
    let pair = |fb: &mut FunctionBuilder<'_>, site: SValue| -> BResult<SValue> {
        let t = fb.fetch(chroma, site, &ops)?;
        let pair = fb.vector_shuffle(t, t, &[0, 1])?;
        codes(fb, pair, 2, eight)
    };
    let whole = (held.formats.iter()).all(|(f, _)| f.subsampling.halved() == [false; 2]);
    let c = match whole {
        true => pair(fb, at)?,
        false => {
            let size = fb.query(ImageQuery::SizeLod(zero), chroma)?;
            let x = fb.composite_extract(at, &[0])?;
            let row = fb.composite_extract(at, &[1])?;
            let w = fb.composite_extract(size, &[0])?;
            let h = fb.composite_extract(size, &[1])?;
            let columns = held.flag(
                fb,
                |f| matches!(f.subsampling.halved(), [true, _]),
                |_| true,
            )?;
            let rows = held.flag(
                fb,
                |f| matches!(f.subsampling.halved(), [_, true]),
                |_| true,
            )?;
            let [x0, x1] = chroma_axis(fb, x, w, columns)?;
            let [y0, y1] = chroma_axis(fb, row, h, rows)?;
            // The nearer texel weighted 9, the two beside it 3, the farther 1; the sum from 8, which
            // rounds it.
            let mut sum = lanes(fb, u, &[8; 2])?;
            for (column, line, weight) in [(x0, y0, 9), (x1, y0, 3), (x0, y1, 3), (x1, y1, 1)] {
                let site = fb.composite_construct(uv2, &[column, line])?;
                let c = pair(fb, site)?;
                let k = lanes(fb, u, &[weight; 2])?;
                let c = fb.binary(BinOp::IMul, c, k)?;
                sum = fb.binary(BinOp::IAdd, sum, c)?;
            }
            let four = lanes(fb, u, &[4; 2])?;
            fb.binary(BinOp::ShiftRightLogical, sum, four)?
        }
    };
    let cb = fb.composite_extract(c, &[0])?;
    let cr = fb.composite_extract(c, &[1])?;
    let codes_read = held.flag(fb, reads_codes, |_| true)?;
    either(
        fb,
        codes_read,
        4,
        |fb| {
            let eight = held.eight(fb, reads_codes)?;
            codes_texel(fb, eight, [y, cb, cr])
        },
        |fb| {
            let eight = held.eight(fb, |f| !reads_codes(f))?;
            let srgb = held.flag(fb, reads_srgb, |f| !reads_codes(f))?;
            match (srgb, held.knots) {
                (Flag::Known(false), _) | (_, None) => {
                    converted_codes(fb, held, eight, [y, cb, cr])
                }
                (srgb, Some(knots)) => either(
                    fb,
                    srgb,
                    4,
                    |fb| encoded_codes(fb, held, eight, ([y, cb, cr], knots)),
                    |fb| converted_codes(fb, held, eight, [y, cb, cr]),
                ),
            }
        },
    )
}

/// Metal's value where `held`'s test holds, which `metal` computes in a branch taken only there,
/// else `native` (a `vec4`): for an access that takes no implicit derivative (module docs, **Where
/// a function converts**), so a texture not held as its planes runs the device's access alone.
pub(crate) fn branched<'a, 'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    held: Held,
    native: SValue,
    metal: impl FnOnce(&mut EmitCx<'c>, &mut FunctionBuilder<'_>, &Held) -> BResult<SValue> + 'a,
) -> BResult<SValue> {
    let test = held.test;
    let planes: ArmFn<'a, EmitCx<'c>> = Box::new(move |fb, cx| {
        let v = metal(cx, fb, &held)?;
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let device: ArmFn<'a, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![native])));
    let Merged(merged) = fb.if_(cx, test, planes, Some(device))?;
    match merged[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a plane access without its merged value")),
    }
}

/// `converted` (a `vec4`) where `held`'s test holds, else `native`: for a sample at the
/// fragment's implicit level, whose derivatives need both computed in uniform control flow.
pub(crate) fn chosen(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    converted: SValue,
    native: SValue,
) -> BResult<SValue> {
    let test = splat(fb, held.test, 4)?;
    fb.select(test, converted, native)
}

/// `v` (a `vec4` of `f32`) with its alpha the second plane's `plane` (the plane's `vec4`, its
/// byte's value in every lane) where `held`'s texture is `RGB10A8_2P_XR10`, else `v`: Metal reads
/// that format's alpha from its alpha plane, a byte over 255, and its red, green and blue from
/// its color plane, which `extended_unorm` decodes and whose alpha lane it leaves for this. For a
/// sample at the fragment's implicit level, whose alpha plane's sample is taken in uniform control
/// flow ([`chosen`]); an access that takes no implicit derivative reads the plane in a branch
/// ([`alpha_branched`]).
pub(crate) fn with_alpha(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    plane: SValue,
    v: SValue,
) -> BResult<SValue> {
    let alpha = fb.vector_shuffle(v, plane, &[0, 1, 2, 4])?;
    let test = splat(fb, held.alpha, 4)?;
    fb.select(test, alpha, v)
}

/// `v` (a `vec4` of `f32`) where `held`'s texture is not `RGB10A8_2P_XR10`; where it is, in a
/// branch taken only there, `v` with its alpha its alpha plane's read that `plane` makes (the
/// plane's `vec4`, its byte's value in every lane), or, for a gather of its alpha (`gather`),
/// that plane's gather itself ([`with_alpha`]). For an access that takes no implicit derivative,
/// so a texture of another format runs no read of a second plane.
pub(crate) fn alpha_branched<'a, 'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    v: SValue,
    (plane, gather): (
        impl FnOnce(&mut EmitCx<'c>, &mut FunctionBuilder<'_>) -> BResult<SValue> + 'a,
        bool,
    ),
) -> BResult<SValue> {
    let alpha: ArmFn<'a, EmitCx<'c>> = Box::new(move |fb, cx| {
        let p = plane(cx, fb)?;
        let v = if gather {
            p
        } else {
            fb.vector_shuffle(v, p, &[0, 1, 2, 4])?
        };
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let other: ArmFn<'a, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![v])));
    let Merged(merged) = fb.if_(cx, held.alpha, alpha, Some(other))?;
    match merged[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("an alpha plane read without its merged value")),
    }
}

/// A sampled read's texel `native` (the device's fetch, a `vec4` of `f32`, with operands `ops`)
/// at `at` (a `uvec2`) of image `img`'s texture, bound at `bound`: Metal's texel where the
/// function converts there ([`held`]), computed in a branch taken only where the texture is held
/// as its planes ([`branched`]) and its zero texel outside (`super::chroma::inside`), else
/// `native`; an `RGB10A8_2P_XR10` texel's alpha its second
/// plane's fetch with the same operands, in a branch taken only for that format
/// ([`alpha_branched`]).
pub(crate) fn read(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
    (at, ops): (SValue, &ImageOperands),
    native: SValue,
    in_range: Option<impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>>,
) -> BResult<SValue> {
    let Some(held) = held(cx, fb, bound)? else {
        return Ok(native);
    };
    let alpha = held.clone();
    let v = branched(cx, fb, held, native, move |cx, fb, held| {
        let chroma = chroma_image(cx, fb, bound)?;
        let v = texel(fb, held, (native, chroma), at)?;
        super::chroma::inside(fb, in_range, v)
    })?;
    let ops = *ops;
    let plane = move |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
        let chroma = chroma_image(cx, fb, bound)?;
        fb.fetch(chroma, at, &ops)
    };
    alpha_branched(cx, fb, &alpha, v, (plane, false))
}

#[cfg(test)]
mod tests {
    use super::{
        alpha_reader, handle_kind, held_formats, reads_srgb, shape_bits, HANDLE_FULL_RANGE,
        HANDLE_KIND, HANDLE_MATRIX_SHIFT, HANDLE_PLANES, HANDLE_PLANES_YCBCR,
    };
    use crate::lower::texture::chroma::{self, HANDLE_CHROMA, HANDLE_CHROMA_BGRG};
    use crate::lower::texture::extended_unorm::{HANDLE_EXTENDED, HANDLE_SRGB};
    use crate::lower::texture::HANDLE_WORD_SHIFT;
    use crate::metal::format::ycbcr_format;
    use crate::metal::PixelFormat;

    #[test]
    fn only_integer_green_subtracts_the_magnitudes_of_its_weights() {
        use super::{coefficients, selected_coefficients, YCbCrMatrix, YCbCrRange};
        for range in [YCbCrRange::Full, YCbCrRange::Video] {
            for matrix in [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020] {
                let signed = coefficients(range, matrix);
                assert_eq!(selected_coefficients(range, matrix, true), signed);
                let integer = selected_coefficients(range, matrix, false);
                assert_eq!(integer[0], signed[0]);
                assert_eq!(integer[2], signed[2]);
                let (b, r) = integer[1];
                let (kb, kr) = signed[1];
                assert!(b > 0 && r > 0 && b + r <= 9904);
                for cb in [-512, 0, 511] {
                    for cr in [-512, 0, 511] {
                        assert_eq!(-(b * cb + r * cr), kb * cb + kr * cr);
                    }
                }
            }
        }
    }

    /// The two-plane formats whose handles carry shape bits, those held as their planes: the ones
    /// every function lowered under `LoweringInputs::two_plane_handles` tells apart, then the
    /// `_sRGB` twins, which one lowered under `LoweringInputs::two_plane_srgb` tells too.
    const SHAPED: [(PixelFormat, u32); 15] = [
        (PixelFormat::YCBCR104202P, 0),
        (PixelFormat::RGB104202P, 1 << 22),
        (PixelFormat::YCBCR84202P, 1 << 19),
        (PixelFormat::RGB84202P, 1 << 19 | 1 << 22),
        (
            PixelFormat::RGB84442P,
            1 << 19 | 1 << 20 | 1 << 21 | 1 << 22,
        ),
        (PixelFormat::YCBCR84442P, 1 << 19 | 1 << 20 | 1 << 21),
        (PixelFormat::YCBCR84222P, 1 << 19 | 1 << 20),
        (PixelFormat::YCBCR104222P, 1 << 20),
        (PixelFormat::YCBCR104442P, 1 << 20 | 1 << 21),
        (PixelFormat::YCBCR84222PSRGB, 1 << 19 | 1 << 20 | 1 << 23),
        (PixelFormat::YCBCR104222PSRGB, 1 << 20 | 1 << 23),
        (PixelFormat::YCBCR104442PSRGB, 1 << 20 | 1 << 21 | 1 << 23),
        (PixelFormat::YCBCR104202PSRGB, 1 << 23),
        (PixelFormat::YCBCR84202PSRGB, 1 << 19 | 1 << 23),
        (
            PixelFormat::YCBCR84442PSRGB,
            1 << 19 | 1 << 20 | 1 << 21 | 1 << 23,
        ),
    ];

    /// The formats of [`SHAPED`] a function tells apart, the twins only where `encoded`.
    fn shaped(encoded: bool) -> Vec<PixelFormat> {
        let twin = |pf| reads_srgb(&ycbcr_format(pf).expect("a two-plane format"));
        let mut shaped: Vec<_> = SHAPED.iter().map(|&(pf, _)| pf).collect();
        shaped.retain(|&pf| encoded || !twin(pf));
        shaped
    }

    /// A function tells the twins apart only where its input names them, and every other format
    /// held as its planes always.
    #[test]
    fn only_a_function_lowered_for_the_twins_tells_them() {
        for (encoded, count) in [(false, 9), (true, 15)] {
            let mut held: Vec<_> = held_formats(encoded).map(|(pf, _)| pf.as_raw()).collect();
            let mut want: Vec<_> = shaped(encoded).iter().map(|pf| pf.as_raw()).collect();
            held.sort_unstable();
            want.sort_unstable();
            assert_eq!(held, want);
            assert_eq!(held.len(), count);
        }
    }

    /// The shape bits of each format are the ruled ones: bit 19 for byte codes, 20 for chroma rows
    /// not halved, 21 for chroma columns not halved, 22 for codes read unconverted, 23 for texels
    /// through the sRGB curve; and the
    /// documented vectors (`docs/RESOURCE-ID.md`) are each format's handle of element 5 over a
    /// full-range BT.601 surface.
    #[test]
    fn each_two_plane_format_s_handle_carries_its_shape() {
        for (pf, bits) in SHAPED {
            let f = ycbcr_format(pf).expect("a two-plane format");
            assert_eq!(shape_bits(&f), bits, "{pf:?}");
        }
        let vector = |pf| {
            let f = ycbcr_format(pf).expect("a two-plane format");
            handle_kind(&f, true).1 | HANDLE_FULL_RANGE | 5
        };
        assert_eq!(vector(PixelFormat::YCBCR104202P), 0x3001_0005);
        assert_eq!(vector(PixelFormat::RGB104202P), 0x3041_0005);
        assert_eq!(vector(PixelFormat::YCBCR84202P), 0x3009_0005);
        assert_eq!(vector(PixelFormat::RGB84202P), 0x3049_0005);
        assert_eq!(vector(PixelFormat::RGB84442P), 0x3079_0005);
        assert_eq!(vector(PixelFormat::YCBCR84442P), 0x3039_0005);
        assert_eq!(vector(PixelFormat::YCBCR104202PSRGB), 0x3081_0005);
        assert_eq!(vector(PixelFormat::YCBCR84202PSRGB), 0x3089_0005);
        assert_eq!(vector(PixelFormat::YCBCR84442PSRGB), 0x30b9_0005);
        assert_eq!(vector(PixelFormat::YCBCR84222P), 0x3019_0005);
        assert_eq!(vector(PixelFormat::YCBCR104222P), 0x3011_0005);
        assert_eq!(vector(PixelFormat::YCBCR104442P), 0x3031_0005);
        assert_eq!(vector(PixelFormat::YCBCR84222PSRGB), 0x3099_0005);
        assert_eq!(vector(PixelFormat::YCBCR104222PSRGB), 0x3091_0005);
        assert_eq!(vector(PixelFormat::YCBCR104442PSRGB), 0x30b1_0005);
    }

    /// What a function is lowered under of the inputs that name the textures it reaches through
    /// handles.
    #[derive(Clone, Copy, Debug)]
    struct Under {
        /// `LoweringInputs::chroma_handles`.
        chroma: bool,
        /// `LoweringInputs::two_plane_handles`.
        planes: bool,
        /// `LoweringInputs::xr_srgb_handles`.
        srgb: bool,
        /// `LoweringInputs::two_plane_srgb`, read with `planes` alone.
        encoded: bool,
    }

    /// One kind of texture handle a function may load, and the test its reader makes.
    struct Kind {
        what: String,
        /// Every handle of the kind the test tries.
        handles: Vec<u32>,
        /// The reader's test: the handle is of the kind where `h & mask == marks`.
        reader: (u32, u32),
    }

    /// Each kind of handle a heap texture may carry in a function lowered under `under`: its element
    /// index in bits 0-15, with and without bit 31 (the flagged lookup's alpha-one), and its marks.
    /// `RGB10A8_2P_XR10`'s every function that maps extended-range codes marks.
    fn kinds(under: Under) -> Vec<Kind> {
        let around = |marks: u32| -> Vec<u32> {
            [0u32, 1, 0xffff]
                .into_iter()
                .flat_map(|e| [e, e | 1 << 31])
                .map(|e| e | marks)
                .collect()
        };
        let mut kinds = Vec::new();
        if under.chroma {
            kinds.push(Kind {
                what: "4:2:2".into(),
                handles: [HANDLE_CHROMA, HANDLE_CHROMA | HANDLE_CHROMA_BGRG]
                    .into_iter()
                    .flat_map(around)
                    .collect(),
                reader: chroma::reader(under.planes, under.srgb),
            });
        }
        // The extended formats carry any of the word's border bits, 0-11, in bits 16-27, and bit 28
        // clear for `RGB10A8_2P_XR10`, set for `BGR10_XR_sRGB` and `BGRA10_XR_sRGB`, which bit 31
        // tells apart.
        let bordered = |marks: u32| -> Vec<u32> {
            (0..1u32 << 12)
                .map(|w| marks | w << HANDLE_WORD_SHIFT)
                .flat_map(around)
                .collect()
        };
        kinds.push(Kind {
            what: "550".into(),
            handles: bordered(HANDLE_EXTENDED | HANDLE_PLANES),
            reader: alpha_reader(under.srgb),
        });
        if under.srgb {
            kinds.push(Kind {
                what: "555 and 553".into(),
                handles: bordered(HANDLE_SRGB),
                reader: (HANDLE_KIND, HANDLE_SRGB),
            });
        }
        let formats = under.planes.then(|| shaped(under.encoded));
        for pf in formats.into_iter().flatten() {
            let f = ycbcr_format(pf).expect("a two-plane format");
            let (mask, marks) = handle_kind(&f, under.encoded);
            let conversions = (0..2u32).flat_map(|r| {
                (0..3u32).map(move |m| (r * HANDLE_FULL_RANGE) | (m << HANDLE_MATRIX_SHIFT))
            });
            kinds.push(Kind {
                what: format!("{pf:?}"),
                handles: conversions.flat_map(|c| around(marks | c)).collect(),
                reader: (mask, marks),
            });
        }
        kinds
    }

    /// Each kind's reader takes every handle of its own kind and none of any other, in a function
    /// lowered under every combination of the inputs that name textures reached through handles
    /// ([`Under`]) but one: the 4:2:2, `RGB10A8_2P_XR10`, `BGR10_XR_sRGB` and every two-plane format's
    /// handles, each read by every other reader, fall through. The one is
    /// `LoweringInputs::chroma_handles` alone, whose 4:2:2 reader tests its one mark:
    /// `RGB10A8_2P_XR10`'s handle carries that too, and a texture of it brings
    /// `LoweringInputs::two_plane_handles`. A two-plane reader tests the planes marks with the
    /// extended-range mark, never bit 28 alone, which a handle of a format without alpha carries.
    #[test]
    fn every_handle_kind_falls_through_every_other_reader() {
        let mut read_with_555 = 0;
        for bits in 0..16u32 {
            let under = Under {
                chroma: bits & 1 != 0,
                planes: bits & 2 != 0,
                srgb: bits & 4 != 0,
                encoded: bits & 8 != 0,
            };
            let mut kinds = kinds(under);
            if under.chroma && !under.planes && !under.srgb {
                assert_eq!(chroma::reader(false, false), (HANDLE_CHROMA, HANDLE_CHROMA));
                kinds.retain(|k| k.what != "550");
            }
            for reader in &kinds {
                let (mask, marks) = reader.reader;
                if !matches!(reader.what.as_str(), "4:2:2" | "550" | "555 and 553") {
                    assert_eq!(mask & HANDLE_KIND, HANDLE_KIND, "{}", reader.what);
                    assert_eq!(marks & HANDLE_KIND, HANDLE_PLANES | HANDLE_PLANES_YCBCR);
                }
                for kind in &kinds {
                    read_with_555 +=
                        usize::from(kind.what == "555 and 553" && reader.what != "555 and 553");
                    for &h in &kind.handles {
                        assert_eq!(
                            h & mask == marks,
                            std::ptr::eq(reader, kind),
                            "{under:?}: {} read by {}'s reader: {h:#010x}",
                            kind.what,
                            reader.what
                        );
                    }
                }
            }
        }
        // 555's handles met the 550 reader under each of the eight combinations with it, the 4:2:2
        // one under four, and each two-plane reader under two with the twins' input and, but a
        // twin's, two without it.
        let readers = shaped(false).len() + shaped(true).len();
        assert_eq!(read_with_555, 8 + 4 + 2 * readers);
    }

    /// The narrower readers of a function lowered without `LoweringInputs::xr_srgb_handles` would
    /// take a `BGR10_XR_sRGB` texture's handle for their own, so the function that may load one tests
    /// all of [`HANDLE_KIND`].
    #[test]
    fn the_readers_without_the_srgb_format_would_take_its_handle() {
        for (mask, marks) in [alpha_reader(false), chroma::reader(false, false)] {
            assert_eq!(HANDLE_SRGB & mask, marks);
        }
        for (mask, marks) in [alpha_reader(true), chroma::reader(false, true)] {
            assert_eq!(mask, HANDLE_KIND);
            assert_ne!(HANDLE_SRGB & mask, marks);
        }
    }

    /// The addressing of each format under every mode. On an M4 Pro, nearest and linear
    /// samples two texels past either edge of an 8 x 4 4:2:0 surface still read the edge
    /// under both mirror modes, as under repeat. A converted format alone takes the border
    /// colour under the two border modes. The rows of the 4:2:2 formats are the 4:2:0 ones' under
    /// every mode, and `YCBCR10_444_2P`'s and its twin's `YCBCR8_444_2P`'s, as an M4 and an M3 Max
    /// answered over `422v`, `x422` and `x444` surfaces (module docs, **Addressing**).
    #[test]
    fn each_two_plane_format_addresses_an_axis_past_its_edge_as_metal_does() {
        use super::{class, reads_codes, Axis, Flag};
        use crate::metal::SamplerAddressMode as M;
        use crate::spirv::builder::ModuleBuilder;
        use crate::spirv::ir::Type as SType;
        const BORDER: [M; 2] = [M::ClampToZero, M::ClampToBorderColor];
        const MODES: [M; 6] = [
            M::ClampToEdge,
            M::MirrorClampToEdge,
            M::Repeat,
            M::MirrorRepeat,
            M::ClampToZero,
            M::ClampToBorderColor,
        ];
        let among = |modes: &[M], mode: M| modes.iter().any(|m| m.as_raw() == mode.as_raw());
        // Each format, the modes under which an axis clamps, and those whose texels past the edge
        // are the border colour.
        let non_border = &[
            M::ClampToEdge,
            M::MirrorClampToEdge,
            M::Repeat,
            M::MirrorRepeat,
        ];
        let rows: [(PixelFormat, &[M], &[M]); 15] = [
            (PixelFormat::RGB84202P, &MODES, &[]),
            (PixelFormat::RGB104202P, &MODES, &[]),
            (PixelFormat::RGB84442P, &BORDER, &[]),
            (PixelFormat::YCBCR84442P, &[], &BORDER),
            (PixelFormat::YCBCR84202P, non_border, &BORDER),
            (PixelFormat::YCBCR104202P, non_border, &BORDER),
            (PixelFormat::YCBCR84442PSRGB, &[], &BORDER),
            (PixelFormat::YCBCR84202PSRGB, non_border, &BORDER),
            (PixelFormat::YCBCR104202PSRGB, non_border, &BORDER),
            (PixelFormat::YCBCR84222P, non_border, &BORDER),
            (PixelFormat::YCBCR104222P, non_border, &BORDER),
            (PixelFormat::YCBCR104442P, &[], &BORDER),
            (PixelFormat::YCBCR84222PSRGB, non_border, &BORDER),
            (PixelFormat::YCBCR104222PSRGB, non_border, &BORDER),
            (PixelFormat::YCBCR104442PSRGB, &[], &BORDER),
        ];
        let mut b = ModuleBuilder::new();
        let void = b.ty(SType::Void).expect("void");
        let mut fb = b.function(void).expect("a function");
        for (pf, clamps, lone) in rows {
            let f = ycbcr_format(pf).expect("a two-plane format");
            let subsampled = f.subsampling.halved() != [false, false];
            let shape = (Flag::Known(subsampled), Flag::Known(reads_codes(&f)));
            for mode in MODES {
                let axis = Axis {
                    mode: fb.u32_value(mode.as_raw()).expect("the mode"),
                    border: Flag::Known(among(&BORDER, mode)),
                };
                let got = class(&mut fb, axis, shape).expect("the class");
                let known = |flag: Flag, what: &str| match flag {
                    Flag::Known(b) => b,
                    Flag::Read(_) => panic!("{pf:?} {}: {what} read", mode.as_raw()),
                };
                assert_eq!(
                    known(got.clamp, "clamp"),
                    among(clamps, mode),
                    "{pf:?} under mode {}: clamps to the edge",
                    mode.as_raw()
                );
                assert_eq!(
                    known(got.lone, "lone"),
                    among(lone, mode),
                    "{pf:?} under mode {}: its texels past the edge are the border colour",
                    mode.as_raw()
                );
            }
        }
    }
}
