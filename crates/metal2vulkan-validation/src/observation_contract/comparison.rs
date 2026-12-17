//! Comparison classes of authored observations.
//!
//! A candidate observation is compared with its Metal observation word by word
//! ([`super::words::judge`]): an equal word matches, and a differing word is excused only by a note
//! that reaches it and allows its difference. Each note's row of the derivation table
//! ([`allowance`]) says what it allows: a bound on a word of a structurally known float lane, within
//! which the word matches; no bound, under which the word is a noted difference, recorded with the
//! notes that can explain it and counted apart (unless an answer gap holds its case open); or
//! nothing, the note being only recorded. A word no reaching note excuses is a mismatch
//! (`crate::observation::CandidateStatus`).
//!
//! The [`ComparisonClass`] summarizes the notes of an observation, derived mechanically from what
//! the executed modules record: their `precision_notes` and `StrategyCensus`
//! ([`ComparisonClass::derive`]). Nothing authors or chooses a class. A bound says nothing about
//! values computed further from the noted result: the bound is checked at the word, whatever
//! operations lie between the noted one and the store.

use crate::case::{AuthoredCase, OutputSelection, TextureFormat};
use metal2vulkan::pipeline::{PrecisionNote, StrategyCensus};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[cfg(test)]
mod tests;

/// How a candidate observation compares with its Metal observation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonClass {
    /// Byte for byte: no executed module records a precision note.
    Exact,
    /// Float lanes may differ as the table states; every other byte is exact.
    UlpBounded(UlpTable),
    /// A float reduction or prefix sum runs in the device's association order
    /// (`PrecisionNote::ReductionOrder`): lanes of each float format may differ by the
    /// reassociation bound of the widest sum of that format the census records
    /// ([`reduction_table`]), together with the table of the other notes.
    ReductionOrderTolerant(UlpTable),
    /// These notes record a difference from Metal that no table bounds on the stored value: only
    /// byte equality is a match.
    Unbounded(BTreeSet<PrecisionNote>),
}

/// Per float format, how far a candidate lane may be from the Metal lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UlpTable {
    pub half: LaneTolerance,
    pub float: LaneTolerance,
}

/// The tolerance of one float lane format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaneTolerance {
    /// The largest distance, in representable values, between two finite lanes of the same sign.
    pub ulps: u32,
}

/// What one precision note allows on a word it reaches: one row of the class derivation table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allowance {
    /// Lanes may differ as the table states.
    Lanes(UlpTable),
    /// A float reduction reassociates; the bound follows from the census ([`reduction_table`]).
    Reduction,
    /// A float lane may differ where Metal's lane and the device's are both a zero, a denormal or
    /// the smallest normal of the lane's format (a magnitude of at most `2^-126` for `float`,
    /// `2^-14` for `half`), of one sign unless one of them is a zero
    /// ([`super::words::both_tiny`]). Nothing above that boundary is excused.
    DenormalBoundary,
    /// A float lane may differ where Metal's lane and the device's are both NaNs of the lane's
    /// format: only the encoding differs.
    BothNan,
    /// A `half` lane may differ by one unit in its last place, or be the largest finite `half`
    /// where the other is the infinity of its sign.
    HalfTexel,
    /// No bound on the stored value follows from the note: a word it reaches that differs is a
    /// noted difference, unless a note that holds a word for review ([`Allowance::Recorded`] with
    /// `holds`) reaches the word too, which keeps it a mismatch.
    Unbounded,
    /// The note records a device behavior a word comparison does not excuse: it neither widens a
    /// lane nor explains a difference, and the class is derived as if it were absent.
    Recorded {
        /// The note's own answer to whether a word it reaches stays a mismatch for review: `true`
        /// where its documentation keeps a difference a mismatch, which holds the word unexcused
        /// though a note with no bound reaches it too; `false` where it does not, so the note
        /// neither excuses a word nor holds one.
        holds: bool,
    },
}

impl Allowance {
    /// Whether the note bounds the words it excuses (a match within the bound), as opposed to
    /// explaining them without a bound or not at all.
    pub fn is_bounded(self) -> bool {
        matches!(
            self,
            Allowance::Lanes(_)
                | Allowance::Reduction
                | Allowance::DenormalBoundary
                | Allowance::BothNan
                | Allowance::HalfTexel
        )
    }
}

/// A little-endian IEEE lane format an observation can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatLane {
    Half,
    Float,
}

/// How an observation's bytes split into lanes, as far as the case states it structurally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationLanes {
    /// Bytes of no declared element type (buffer ranges, imageblock planes, the empty output):
    /// only byte equality compares them.
    Untyped,
    /// Integer or normalized texels, and stencil bytes: only byte equality compares them.
    Integer,
    /// Tightly packed little-endian lanes of one float format.
    Float(FloatLane),
}

impl LaneTolerance {
    /// Nothing but equal bits.
    pub const EXACT: LaneTolerance = LaneTolerance { ulps: 0 };

    /// The looser of `self` and `other`.
    fn widen(self, other: LaneTolerance) -> LaneTolerance {
        LaneTolerance {
            ulps: self.ulps.max(other.ulps),
        }
    }
}

impl UlpTable {
    /// Equal bits in every format.
    pub const EXACT: UlpTable = UlpTable {
        half: LaneTolerance::EXACT,
        float: LaneTolerance::EXACT,
    };

    fn half(tolerance: LaneTolerance) -> UlpTable {
        UlpTable {
            half: tolerance,
            float: LaneTolerance::EXACT,
        }
    }

    fn widen(self, other: UlpTable) -> UlpTable {
        UlpTable {
            half: self.half.widen(other.half),
            float: self.float.widen(other.float),
        }
    }

    /// The tolerance of lanes of `format`.
    pub fn lane(&self, format: FloatLane) -> LaneTolerance {
        match format {
            FloatLane::Half => self.half,
            FloatLane::Float => self.float,
        }
    }
}

/// The class derivation table: what each precision note allows.
///
/// A note only recorded ([`Allowance::Recorded`]) answers for itself whether it holds a word for
/// review: each one below holds a word it reaches, as its documentation keeps a difference a
/// mismatch, except `DeviceNanEncoding`, whose entry says it holds none.
///
/// - `F16FmaDoubleRounding`: rounding the exact result to `f32` and then to `half` lands on one of
///   the two `half` values around it, as correct rounding does, so the two differ by at most one
///   `half` ulp.
/// - `ReductionOrder`: [`Allowance::Reduction`].
/// - `DeviceRayIntersection`: unbounded until Metal readings bound the device-computed hit
///   distance and barycentrics and settle the translation's conventions; a miss, a culled ray, or a
///   facing convention that differs changes whole fields, not lanes.
/// - `FastMathRewrites`: unbounded. The AIR lets a compiler regroup or fuse the arithmetic
///   (LLVM `reassoc`, `contract`, `llvm.fmuladd`), and two groupings of a sum of mixed signs, or
///   a fused and an unfused multiply-add, can differ by any amount relative to the result.
/// - `TessellationWinding`, `TessellationFactorEdgeCases`, `TessellationFactorScale`,
///   `TessellationFactorInstance`: unbounded until Metal readings settle a tessellation
///   pipeline's winding and factor rules: another vertex order, level, or culled patch changes
///   whole primitives, not lanes.
/// - `TessellationTriangleOrder`: unbounded: the device's tessellator's triangle order, first
///   corners and ring triangulation change flat varyings, interpolated values and blend order by
///   whole primitives, not lanes.
/// - `UnmeasuredGroupSpeculation`: unbounded: a quad or simdgroup operation answering over other
///   lanes reads another lane's value, which differs from Metal's by any amount.
/// - `DeviceSampleLevel`: unbounded: another level or filter near a boundary reads other texels,
///   which differ from Metal's by up to the texture's range, and an LOD query answers the device's
///   level.
/// - `Fp8Value`: unbounded until a Metal device that implements 8-bit float conversions reads
///   them: Metal on Apple M3 returns the carrier byte's integer extension, which differs from the
///   format's value by any amount.
/// - `MultisamplePosition`: unbounded: a value interpolated at another position in the pixel
///   differs by the attribute's slope over that distance, which the note does not bound.
/// - `RasterizationRateMap`: unbounded: a rate-mapped pass drawn by regions over a map that is not
///   the identity records it: the regions draw each tile's exact line where Apple's decoder reads
///   its fixed-point one, a fragment's screen point differs from Metal's by up to about 0.025
///   pixels where the device keeps the viewport's fractions, and an axis's last physical line may
///   be shaded where Metal leaves it, so a coordinate the function rounds or compares can land on
///   another pixel, and what it reads there differs by any amount. A shader's decoder records
///   nothing: it is Apple's GPU decoder over Metal's own parameter data.
/// - `BicubicFilterArithmetic`: unbounded in ulps. An emulated filter sums its taps in the
///   device's arithmetic under the Catmull-Rom weights computed from the fraction, where Metal sums
///   its fixed-point weights exactly onto the format's grid: a lane may differ by a few grid steps
///   and by the weights' distance times the taps, which cancellation makes any multiple of the
///   result's ulp. The comparator cannot see a lane's footprint, so it cannot check the
///   near-tie conditions; it hands back the narrowest bound it can check.
/// - `PlaneSampleConversion`: unbounded: a sample of a texture held as its planes filters each plane
///   and converts in floats, where Metal filters its chroma `9 / 3 / 3 / 1` and converts in
///   integers; Metal's sample is not measured.
/// - `RestrictedDepthRange`: unbounded: without `VK_EXT_depth_range_unrestricted` a depth image
///   takes no texel outside `[0, 1]`, so a comparison of one Metal holds there can answer
///   otherwise.
/// - `RestrictedDepthUpload`: [`Allowance::Recorded`]. A depth uploaded outside `[0, 1]` is the
///   device's, which Vulkan does not define without `VK_EXT_depth_range_unrestricted`, where Metal
///   keeps every `float`: a difference is a mismatch for review.
/// - `StencilOutputOverlap`: [`Allowance::Recorded`]. A sample two fragments of one draw reach
///   stores the OR of their stencil outputs where Metal stores the later one, which moves any of
///   its 8 bits: a difference is a mismatch for review.
/// - `DeviceHalfDenormals`: unbounded: a half denormal the device flushes is a zero where Metal
///   keeps it, which a later operation can carry to any value (a quotient, a reciprocal's sign).
/// - `RoundedSampleDepthCopy`: unbounded: a code a device rounded up is one above Metal's, which a
///   later depth test can turn into any answer.
/// - `CubeGradientFootprint`: unbounded: Apple's approximate length and truncated level against the
///   device's can select another level or filter near a boundary, which changes whole texels, not
///   lanes.
/// - `HalfTexelConversion`: [`Allowance::HalfTexel`]: the note's recorded bound, the device's
///   `f32` texel rounded to nearest even within one `half` ulp of Metal's `half` result, and a
///   32-bit float texel past `±65504`, which one side takes to the infinity of its sign and the
///   other keeps at `±65504`.
/// - `SrgbTexelDecode`: unbounded: an 8-bit sRGB texel the device decodes where Metal decodes its
///   raw code through a twelve-bit table; Vulkan bounds the device's decode only by its precision
///   rules, and Metal's `float` gathers of sRGB texels are not measured.
/// - `QuadsCountedBeforeDiscard`: unbounded: a non-quad simdgroup operation before a discard, in a
///   shape whose placement by Metal's compiler is not known, takes, among its lanes, the quads the
///   discard drops, which moves a count, a ballot, or a reduction by whole lanes.
/// - `DeviceInterpolation`: [`Allowance::Recorded`]. The device's interpolation of a varying is
///   measured up to about `3e-4` off Metal's on the probes (more where the varying's range is
///   wider), and the interpolated value is ordinary data later words use: a difference is a
///   mismatch for review, never accepted or explained by the note.
/// - `ExtrapolatedInterpolation`: [`Allowance::Recorded`]. The device's read of a perspective input
///   at a sample or an offset is first-order, off by the input's curvature across the distance (up
///   to about 1.0 on the pull-model lane's geometry), and the value is ordinary data later words
///   use: a difference is a mismatch for review.
/// - `QuadsSplitByClipping`: [`Allowance::Recorded`]. A quad a clipping seam crosses runs once per
///   piece, which moves a count, a ballot, or a reduction by whole lanes: a difference is a
///   mismatch for review, which validation names as the answer gap of a case that meets it.
/// - `FragmentSimdgroupGrouping`: [`Allowance::Recorded`]. A fragment function's simdgroup holds
///   the pixels the device's rasterizer packs together, not Apple's, which moves a sum, a ballot,
///   or a shuffle by whole pixels; and a quad of a function that discards holds every covered pixel
///   where Apple's GPU may run some as helpers, which moves a ballot of a helper query by whole
///   lanes: a difference is a mismatch for review, deferred until an exact path exists.
/// - `VertexSimdgroupGrouping`: unbounded: a vertex function's simdgroup or quad holds the vertices
///   the device packs into a subgroup, not Apple's, which moves a sum, a vote, or a shuffle by
///   whole vertices.
/// - `BlendedWriteRounding`: [`Allowance::Recorded`]. A blended half-float channel under
///   `textureWriteRoundingMode` 2 stores the device's rounding of the blend's result, which no
///   Vulkan blend states, where Metal rounds it to nearest even: a difference is a mismatch for
///   review, deferred until an exact path exists.
/// - `CoverageReadsRoundedAlpha`: [`Allowance::Recorded`]. A fragment whose alpha lies near a
///   coverage threshold may cover one sample more or fewer than Metal's, which moves every channel
///   a resolve or a later blend reads there: a difference is a mismatch for review, deferred until
///   an exact path exists.
/// - `DeviceAlphaCoverage`: [`Allowance::Recorded`]. The device's alpha to coverage may cover
///   other samples than Metal's, a whole fragment stored or dropped at one sample, which moves
///   every channel a resolve or a later blend reads there: a difference is a mismatch for review.
/// - `RotatedBlendRounding`: [`Allowance::Recorded`]. An `ARGB8Unorm` attachment whose blend is
///   not exact by construction may store a channel one code apart from Metal's, which moves every
///   later word that reads it: a difference is a mismatch for review, deferred until an exact path
///   exists.
/// - `ExtendedRangeBlend` and `ExtendedRangeBlendWindow`: [`Allowance::Recorded`]. A blended
///   `BGR10_XR` or `BGRA10_XR` channel rounds to the field at each draw, a code from Metal's value
///   where its source term lies in the code range and up to 384 codes outside it: a difference is
///   a mismatch for review.
/// - `ExtendedRangeDocumentedPadding`: [`Allowance::Recorded`]. A blended `BGR10_XR` word's two
///   top bits, which no read sees, hold zeros, the padding Apple's documentation gives, where
///   Metal's measured store writes ones: a difference is a mismatch for review.
/// - `ExtendedRangeFetch`: [`Allowance::Recorded`]. A `[[color(n)]]` read of a `BGR10_XR`,
///   `BGRA10_XR` or `RGB10A8_2P_XR10` attachment reads the stored code's value where Metal's tile
///   holds the draw's `half`, within half a code but at a NaN: a difference is a mismatch for
///   review.
/// - `HalfOutputPrecision`, `DevicePointSize`, `LoopedSampleOutputs`, `NativeLogicOperation`,
///   `UnorderedFetchWithinDraw` and `UndefinedFetchInHelpers`: [`Allowance::Recorded`]. Each
///   note's documentation keeps a difference a mismatch for review.
/// - `SwizzledOpaqueBlackBorder` and `DeviceOcclusionCount`: [`Allowance::Recorded`]. Metal states
///   the answer (a border colour in the format's channels and then the swizzle; the number of
///   samples that passed), and the device's departs from it: a difference is a mismatch for
///   review.
/// - `DeviceDenormals`: [`Allowance::DenormalBoundary`]. The device's own arithmetic at the
///   denormal boundary: Metal flushes before rounding on some operations (a product, a fused
///   multiply-add, `dot` and `mix` whose exact result lies just below `2^-126` answer a zero,
///   where a device that rounds first answers `2^-126`) and keeps a denormal on
///   others (`sin`, `tan`, `asin`, `sinh`, `asinh`, `atanh`), and the device may answer either. A
///   word where both answers lie at or below the smallest normal is excused; nothing above it is,
///   though a flushed operand can carry its difference to any later value. [`value_difference`]
///   tells which differing values it causes.
/// - `NativeNanEncoding`: [`Allowance::BothNan`]. A NaN's sign and payload are the device's, in a
///   result and in a payload moved through loads, stores and selects: a word where both answers
///   are NaNs is excused, and no other.
/// - `DeviceNanEncoding`: [`Allowance::Recorded`], holding no word. Metal canonicalizes NaNs, a
///   device need not, and every `float` operation the device performs is exposed to it; a `half`
///   texel's NaN is the device's decode where Metal hands back the texel's own. The note's
///   documentation says validation derives no tolerance and no explanation from it, as for
///   `DeviceDenormals`, and keeps no difference a mismatch: it neither excuses a word nor holds
///   one beside a note with no bound. C3 tells which differing values it causes
///   ([`value_difference`]).
/// - `FunctionStorageAssumed`: [`Allowance::Recorded`]. A vertex or fragment function's private
///   memory passes the floor of a device not measured, resting on no measurement; a difference is
///   a mismatch for review, never accepted or explained by the note.
/// - `ViewBaseTexelOffset`: [`Allowance::Recorded`]. Only a view whose first level lies above its
///   parent's base level reads otherwise than Metal, which no authored case binds: a difference is
///   a mismatch for review.
/// - `DeviceColorConversion`: [`Allowance::Recorded`]. A color channel left to the device's
///   conversion may store the neighbouring code near a tie, and a blend further (RADV's into
///   `RGB9E5Float`, of a source taken as halves, up to 33 units of a mantissa's last bit); a
///   difference is a mismatch for review, never accepted or explained by the note.
/// - `LinkedSamplerNumbering`: [`Allowance::Recorded`]. Only sampler resource IDs may differ, no
///   shader value; a difference is a mismatch for review.
/// - `DeviceInterpolationOffset`: [`Allowance::Recorded`]. Recorded at every read at an offset,
///   where only an offset past the device's range or off its grid reads otherwise than Metal; a
///   difference is a mismatch for review, never accepted or explained by the note.
/// - `NativeFma`, `NativeDot`, `NativeMix`, `NativeDivision`: unbounded at the word. Each states
///   a bound over its operands (half an ulp of the product `a * b` beside half an ulp of the
///   result, `sum |a_i * b_i|`, `|x * (1 - t)| + |y * t|`, a divisor in `[2^-126, 2^126]`), which a
///   word does not carry: with cancellation the result's own ulps say nothing of it. The fixture
///   knows its inputs, so a per-case bound from the operands is a later form.
/// - `NativeHalfConversion`: unbounded at the word. A driver may fold the conversion pair, fuse
///   the `float` operation into the narrowing, or compute the 16-bit arithmetic between the
///   conversions in `float` and leave it unrounded, so a chain of `half` operations is the `float`
///   chain rounded once at its store. With cancellation the two answers differ by more than the
///   stored value's ulps say (40 codes of a `half` measured on a UHD Graphics 630), and how far
///   rests on the chain's operands, which a word does not carry.
/// - Every other note bounds nothing on the stored value: Vulkan's transcendental and
///   arithmetic precision is stated per operation and input range (absolute error for
///   `sin`/`cos`, inherited bounds for `pow`), a device may drop signed zeros, infinities, and
///   NaNs on inputs, and the sampling, footprint, and ordering notes have no numeric bound at all.
///
/// A note reaches only the words its operations feed (`super::words::reach`): an unbounded note
/// explains nothing else.
pub fn allowance(note: PrecisionNote) -> Allowance {
    use PrecisionNote as N;
    match note {
        N::F16FmaDoubleRounding => Allowance::Lanes(UlpTable::half(LaneTolerance { ulps: 1 })),
        N::ReductionOrder => Allowance::Reduction,
        N::DeviceDenormals => Allowance::DenormalBoundary,
        N::NativeNanEncoding => Allowance::BothNan,
        N::HalfTexelConversion => Allowance::HalfTexel,
        // The note's documentation keeps no difference a mismatch.
        N::DeviceNanEncoding => Allowance::Recorded { holds: false },
        // Each note's documentation keeps a difference a mismatch.
        N::FunctionStorageAssumed
        | N::ViewBaseTexelOffset
        | N::DeviceColorConversion
        | N::LinkedSamplerNumbering
        | N::DeviceInterpolationOffset
        | N::DeviceInterpolation
        | N::QuadsSplitByClipping
        | N::ExtrapolatedInterpolation
        | N::FragmentSimdgroupGrouping
        | N::BlendedWriteRounding
        | N::CoverageReadsRoundedAlpha
        | N::DeviceAlphaCoverage
        | N::RotatedBlendRounding
        | N::ExtendedRangeBlend
        | N::ExtendedRangeBlendWindow
        | N::ExtendedRangeDocumentedPadding
        | N::ExtendedRangeFetch
        | N::HalfOutputPrecision
        | N::DevicePointSize
        | N::LoopedSampleOutputs
        | N::UnorderedFetchWithinDraw
        | N::UndefinedFetchInHelpers
        | N::NativeLogicOperation
        | N::SwizzledOpaqueBlackBorder
        | N::DeviceOcclusionCount
        | N::RestrictedDepthUpload
        | N::StencilOutputOverlap => Allowance::Recorded { holds: true },
        N::GradFromBias
        | N::DeviceTranscendentals
        | N::PixelSamplerScaling
        | N::ArgumentPixelSamplerScaling
        | N::DeviceArithmetic
        | N::DeviceSignedZeroInfNan
        | N::DeviceRayIntersection
        | N::FastMathRewrites
        | N::TessellationWinding
        | N::TessellationFactorEdgeCases
        | N::TessellationFactorScale
        | N::TessellationFactorInstance
        | N::TessellationFractionalSpacing
        | N::TessellationTriangleOrder
        | N::UnmeasuredGroupSpeculation
        | N::DeviceSampleLevel
        | N::Fp8Value
        | N::MultisamplePosition
        | N::BicubicFilterArithmetic
        | N::PlaneSampleConversion
        | N::RestrictedDepthRange
        | N::CubeGradientFootprint
        | N::SrgbTexelDecode
        | N::QuadsCountedBeforeDiscard
        | N::ClippedCoverageSplit
        | N::HalfOutputFastMathBlend
        | N::DeviceSampling
        | N::NativeTranscendentals
        | N::NativeDivision
        | N::NativeFma
        | N::DeviceTexelConversion
        | N::DeviceVertexConversion
        | N::NativeHalfConversion
        | N::NativeHalfQuantize
        | N::NativeMinMax
        | N::NativeDot
        | N::NativeMix
        | N::DevicePackConversion
        | N::CappedLodBias
        | N::DeviceReconvergence
        | N::SimdgroupAccessOrder
        | N::SnormMinimumKept
        | N::DeviceDepthBias
        | N::DepthDenormals
        | N::DeviceFilteredMipmaps
        | N::GpuDefinedTiledLevels
        | N::DeviceRoundedResolve
        | N::CompressedTexelDecode
        | N::SharedExponentKept
        | N::DeviceLineRasterization
        | N::DeviceFragmentRuns
        | N::VertexSimdgroupGrouping
        | N::DeviceHalfDenormals
        | N::RoundedSampleDepthCopy => Allowance::Unbounded,
    }
}

/// How one differing value shows a precision note's difference from Metal, for the notes whose
/// difference can be told value by value. C3 judges each value a reading differs in against these
/// beside Apple's bound (`c3::bound`): a value that shows the difference of a note its row records
/// is a near-equivalent of Metal's answer, open until an exact path exists (the user's decision of
/// 2026-10-03). The comparison class does not read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueDifference {
    /// Both answers are NaNs, so only their encodings differ: Metal answers `0x7fc00000`, a
    /// device need not.
    NanEncoding,
    /// A subnormal of the value's format is an operand, an operation's exact value, or an
    /// answer: Metal flushes `float` denormals, a device need not.
    Denormal,
}

/// The [`ValueDifference`] of `note`: `DeviceNanEncoding` and `DeviceDenormals` each have one.
/// Every other note has none: C3 judges it for the whole row
/// ([`crate::c3::DEFERRED_NEAR_EQUIVALENTS`]), per operation (`DeviceArithmetic`,
/// [`crate::c3::bound::near_equivalent`]), against Apple's bound alone, or not at all.
pub fn value_difference(note: PrecisionNote) -> Option<ValueDifference> {
    match note {
        PrecisionNote::DeviceNanEncoding => Some(ValueDifference::NanEncoding),
        PrecisionNote::DeviceDenormals => Some(ValueDifference::Denormal),
        _ => None,
    }
}

/// The float format a census reduction sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumFormat {
    Half,
    BFloat,
    Float,
    Double,
}

/// The census strategies that sum or multiply float lanes in the device's association order
/// (`PrecisionNote::ReductionOrder`), the format each combines, and the number of terms its widest
/// sum or product combines: a simdgroup is 32 lanes. A simdgroup float sum or product but a `half`
/// one, and a simdgroup float prefix sum or product (whose last lane combines every lane), are the
/// strategies that record the note alone, and the census names each by its format; a `half`
/// simdgroup sum or product (Metal's tree of rounded `half` operations on every route) and a quad's
/// sums, products and prefix scans take Metal's order and record none. The matrix and AGX
/// multiply-adds that also record it record `DeviceArithmetic` with it.
pub const REDUCTIONS: &[(&str, SumFormat, u32)] = &[
    ("simd.reduce.fadd.bfloat", SumFormat::BFloat, 32),
    ("simd.reduce.fadd.float", SumFormat::Float, 32),
    ("simd.reduce.fadd.double", SumFormat::Double, 32),
    ("simd.scan.fadd.half", SumFormat::Half, 32),
    ("simd.scan.fadd.bfloat", SumFormat::BFloat, 32),
    ("simd.scan.fadd.float", SumFormat::Float, 32),
    ("simd.scan.fadd.double", SumFormat::Double, 32),
    ("simd.reduce.fmul.bfloat", SumFormat::BFloat, 32),
    ("simd.reduce.fmul.float", SumFormat::Float, 32),
    ("simd.reduce.fmul.double", SumFormat::Double, 32),
    ("simd.scan.fmul.half", SumFormat::Half, 32),
    ("simd.scan.fmul.bfloat", SumFormat::BFloat, 32),
    ("simd.scan.fmul.float", SumFormat::Float, 32),
    ("simd.scan.fmul.double", SumFormat::Double, 32),
];

/// The reassociation table of the float sums among `strategies` (census names): per lane
/// format, the bound of the widest sum of that format ([`reorder_ulps`]), and equal bits in a
/// format no sum produces. `None` when no strategy is a sum [`REDUCTIONS`] lists, or when one
/// sums `bfloat` or `double`, which no observation holds as lanes: the note then bounds nothing.
pub fn reduction_table<'a>(strategies: impl IntoIterator<Item = &'a str>) -> Option<UlpTable> {
    let mut half = 0;
    let mut float = 0;
    let mut any = false;
    for name in strategies {
        let Some(&(_, format, terms)) = REDUCTIONS.iter().find(|(known, ..)| *known == name) else {
            continue;
        };
        any = true;
        match format {
            SumFormat::Half => half = half.max(terms),
            SumFormat::Float => float = float.max(terms),
            SumFormat::BFloat | SumFormat::Double => return None,
        }
    }
    let lane = |terms, format| LaneTolerance {
        ulps: reorder_ulps(terms, format),
    };
    any.then(|| UlpTable {
        half: lane(half, FloatLane::Half),
        float: lane(float, FloatLane::Float),
    })
}

/// How many representable values of `format` two association orders of a `terms`-term float
/// sum of same-sign values, or of a `terms`-term float product of any signs, may lie apart.
///
/// Each order is within `γ(n−1)·|S|` of the exact sum or product `S` (Higham, *Accuracy and
/// Stability of Numerical Algorithms*, §4.2 and §3.1: a product of `n` terms rounds `n − 1`
/// times, each within `u` relatively), `γ(k) = k·u / (1 − k·u)` with unit roundoff `u`
/// (`2⁻²⁴` for `float`, `2⁻¹¹` for `half`), so the two are within `2·γ·|S|` of each other, and
/// neither is smaller in magnitude than `(1 − γ)·|S|`. Adjacent values of magnitude at least `m`
/// are at least `u·m` apart, so at most `⌊2·γ / (u·(1 − γ))⌋` steps separate the two. Sums of
/// mixed signs can cancel and are not bounded: the class then reports a difference beyond this as
/// a mismatch. A product does not cancel.
///
/// The bound assumes both devices round every addition and multiplication to nearest (ties to
/// even) and keep subnormal results. Vulkan fixes neither without the `RoundingModeRTE` and
/// `DenormPreserve` execution modes, which the product does not declare: a device that rounds
/// toward zero or flushes subnormal sums or products can differ by more, and that difference is
/// reported as a mismatch, never absorbed.
pub fn reorder_ulps(terms: u32, format: FloatLane) -> u32 {
    if terms <= 1 {
        return 0;
    }
    let u = match format {
        FloatLane::Half => 2f64.powi(-11),
        FloatLane::Float => 2f64.powi(-24),
    };
    let k = f64::from(terms - 1);
    let gamma = k * u / (1.0 - k * u);
    (2.0 * gamma / (u * (1.0 - gamma))).floor() as u32
}

impl ComparisonClass {
    /// The class of observations of modules that record `notes` and `strategies` (census
    /// names): the union over every executed stage. `Exact` where no note excuses anything;
    /// `Unbounded` naming every note that explains a difference without a bound; otherwise the
    /// lane table of the bounded notes (equal bits for a note whose bound is structural, the
    /// denormal boundary, a NaN's encoding or a `half` texel's conversion). The class summarizes:
    /// a word is judged by the notes that reach it ([`super::words::judge`]).
    pub fn derive<'a>(
        notes: impl IntoIterator<Item = PrecisionNote>,
        strategies: impl IntoIterator<Item = &'a str>,
    ) -> ComparisonClass {
        let notes = notes
            .into_iter()
            .filter(|note| !matches!(allowance(*note), Allowance::Recorded { .. }))
            .collect::<BTreeSet<_>>();
        let mut table = UlpTable::EXACT;
        let mut unbounded = BTreeSet::new();
        let mut reduction = false;
        for &note in &notes {
            match allowance(note) {
                Allowance::Lanes(lanes) => table = table.widen(lanes),
                Allowance::Reduction => reduction = true,
                Allowance::Unbounded => {
                    unbounded.insert(note);
                }
                Allowance::DenormalBoundary
                | Allowance::BothNan
                | Allowance::HalfTexel
                | Allowance::Recorded { .. } => {}
            }
        }
        if reduction {
            match reduction_table(strategies) {
                Some(reordered) => table = table.widen(reordered),
                // The note names no sum this table bounds: nothing bounds it.
                None => {
                    unbounded.insert(PrecisionNote::ReductionOrder);
                }
            }
        }
        if !unbounded.is_empty() {
            ComparisonClass::Unbounded(unbounded)
        } else if notes.is_empty() {
            ComparisonClass::Exact
        } else if reduction {
            ComparisonClass::ReductionOrderTolerant(table)
        } else {
            ComparisonClass::UlpBounded(table)
        }
    }
}

/// The names of a census's strategies.
pub fn census_names(census: &StrategyCensus) -> impl Iterator<Item = &str> {
    census.entries.keys().map(String::as_str)
}

/// Whether candidate lane `c` is within `tolerance` of Metal lane `g`, both raw bits of
/// `format`. Infinities and NaNs match only bit for bit, and a zero differs from the other signed
/// zero.
pub fn lane_within(format: FloatLane, tolerance: LaneTolerance, g: u32, c: u32) -> bool {
    if g == c {
        return true;
    }
    let (sign, exponent, magnitude) = match format {
        FloatLane::Half => (0x8000, 0x7c00, 0x7fff),
        FloatLane::Float => (0x8000_0000, 0x7f80_0000, 0x7fff_ffff),
    };
    let finite = |x: u32| x & exponent != exponent;
    if !finite(g) || !finite(c) {
        return false;
    }
    g & sign == c & sign && (g & magnitude).abs_diff(c & magnitude) <= tolerance.ulps
}

impl ObservationLanes {
    /// The lanes of `case`'s selected output: the format of the texture, render target, or depth
    /// attachment it reads, or [`ObservationLanes::Untyped`] for every output whose bytes carry
    /// no declared element type.
    pub fn of(case: &AuthoredCase) -> ObservationLanes {
        let format = match &case.output {
            OutputSelection::Texture { binding, .. } => case
                .textures
                .iter()
                .find(|texture| texture.binding == *binding)
                .map(|texture| texture.format),
            OutputSelection::TextureArrayElement { binding, .. } => case
                .texture_arrays
                .iter()
                .find(|array| array.binding == *binding)
                .map(|array| array.format),
            OutputSelection::ArgumentBufferTexture {
                buffer_binding,
                field_offset,
                ..
            } => case
                .argument_buffer_textures
                .iter()
                .find(|texture| {
                    texture.buffer_binding == *buffer_binding
                        && texture.field_offset == *field_offset
                })
                .map(|texture| texture.format),
            OutputSelection::RenderTarget { index, .. } => case
                .render_targets
                .iter()
                .find(|target| target.index == *index)
                .map(|target| target.format),
            // Depth is read back as tightly packed little-endian `f32` values.
            OutputSelection::Depth { .. } => Some(TextureFormat::Depth32Float),
            OutputSelection::Stencil { .. } => return ObservationLanes::Integer,
            OutputSelection::None
            | OutputSelection::Buffer { .. }
            | OutputSelection::ArgumentBufferBuffer { .. }
            | OutputSelection::DeviceBufferArrayElement { .. }
            | OutputSelection::FragmentImageblock { .. } => None,
        };
        format.map_or(ObservationLanes::Untyped, ObservationLanes::of_format)
    }

    /// The lanes of texels of `format`.
    pub fn of_format(format: TextureFormat) -> ObservationLanes {
        use TextureFormat as F;
        match format {
            F::R16Float | F::Rg16Float | F::Rgba16Float => ObservationLanes::Float(FloatLane::Half),
            F::R32Float | F::Rg32Float | F::Rgba32Float | F::Depth32Float => {
                ObservationLanes::Float(FloatLane::Float)
            }
            F::R8Unorm
            | F::Rgba8Unorm
            | F::Rgba8Uint
            | F::Rgba8Sint
            | F::R16Uint
            | F::Rgba16Uint
            | F::Rgba16Sint
            | F::R32Uint
            | F::R32Sint
            | F::Rgba32Uint
            | F::Rgba32Sint
            // A `ulong` texel is its two 32-bit words.
            | F::Rg32Uint
            // Normalized and sRGB texels are stored as integer codes.
            | F::R8Snorm
            | F::Rgba8Snorm
            | F::R16Unorm
            | F::Rgba16Unorm
            | F::R16Snorm
            | F::Rg16Snorm
            | F::Rgba16Snorm
            | F::Rgba8UnormSrgb
            | F::Bgra8Unorm
            | F::Bgra8UnormSrgb
            | F::R8UnormSrgb
            | F::Rg8Unorm
            | F::Rg8UnormSrgb
            | F::Rg8Snorm
            | F::Rg16Unorm
            | F::A8Unorm
            | F::B5g6r5Unorm
            | F::A1bgr5Unorm
            | F::Abgr4Unorm
            | F::Bgr5a1Unorm
            | F::Rgb10a2Unorm
            | F::Bgr10a2Unorm
            | F::Rg11b10Float
            | F::Rgb9e5Float => ObservationLanes::Integer,
        }
    }
}
