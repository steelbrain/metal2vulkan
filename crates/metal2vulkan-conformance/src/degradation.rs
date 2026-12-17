//! The degrade-notice codes the suite's cases name: `metal2vulkan-degrade-<kind>`, one per kind,
//! each its precision note's code as the translator states it (`PrecisionNote::code`), and the
//! kind each of the runtime's precision notes announces as.
//!
//! A case loosens a field by naming a code ([`crate::allowance`]), and the comparison holds it
//! there only where the run announced that code. The runtime's side announces the codes of
//! the precision notes its states, textures and sampler states carry
//! ([`Degradation::from_precision_note`]), and every kind here is one of those notes'.

use metal2vulkan::pipeline::PrecisionNote;

/// A kind of degrade notice, by its code ([`Degradation::code`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Degradation {
    /// [`PrecisionNote::DeviceRoundedResolve`].
    DeviceRoundedResolve,
    /// [`PrecisionNote::DeviceReconvergence`].
    DeviceReconvergence,
    /// [`PrecisionNote::SimdgroupAccessOrder`].
    SimdgroupAccessOrder,
    /// [`PrecisionNote::DeviceFilteredMipmaps`].
    DeviceFilteredMipmaps,
    /// [`PrecisionNote::CappedLodBias`].
    CappedLodBias,
    /// [`PrecisionNote::SnormMinimumKept`].
    SnormMinimumKept,
    /// [`PrecisionNote::SharedExponentKept`].
    SharedExponentKept,
    /// [`PrecisionNote::CompressedTexelDecode`].
    CompressedTexelDecode,
    /// [`PrecisionNote::DepthDenormals`].
    DepthDenormals,
    /// [`PrecisionNote::F16FmaDoubleRounding`].
    F16FmaDoubleRounding,
    /// [`PrecisionNote::GradFromBias`].
    GradFromBias,
    /// [`PrecisionNote::DeviceTranscendentals`].
    DeviceTranscendentals,
    /// [`PrecisionNote::ReductionOrder`].
    ReductionOrder,
    /// [`PrecisionNote::DeviceDenormals`].
    DeviceDenormals,
    /// [`PrecisionNote::PixelSamplerScaling`].
    PixelSamplerScaling,
    /// [`PrecisionNote::DeviceArithmetic`].
    DeviceArithmetic,
    /// [`PrecisionNote::DeviceSignedZeroInfNan`].
    DeviceSignedZeroInfNan,
    /// [`PrecisionNote::DeviceRayIntersection`].
    DeviceRayIntersection,
    /// [`PrecisionNote::FastMathRewrites`].
    FastMathRewrites,
    /// [`PrecisionNote::TessellationWinding`].
    TessellationWinding,
    /// [`PrecisionNote::TessellationFractionalSpacing`].
    TessellationFractionalSpacing,
    /// [`PrecisionNote::TessellationFactorEdgeCases`].
    TessellationFactorEdgeCases,
    /// [`PrecisionNote::TessellationFactorScale`].
    TessellationFactorScale,
    /// [`PrecisionNote::TessellationFactorInstance`].
    TessellationFactorInstance,
    /// [`PrecisionNote::Fp8Value`].
    Fp8Value,
    /// [`PrecisionNote::MultisamplePosition`].
    MultisamplePosition,
    /// [`PrecisionNote::BicubicFilterArithmetic`].
    BicubicFilterArithmetic,
    /// [`PrecisionNote::DeviceNanEncoding`].
    DeviceNanEncoding,
    /// [`PrecisionNote::RestrictedDepthRange`].
    RestrictedDepthRange,
    /// [`PrecisionNote::CubeGradientFootprint`].
    CubeGradientFootprint,
    /// [`PrecisionNote::HalfTexelConversion`].
    HalfTexelConversion,
    /// [`PrecisionNote::SrgbTexelDecode`].
    SrgbTexelDecode,
    /// [`PrecisionNote::FunctionStorageAssumed`].
    FunctionStorageAssumed,
    /// [`PrecisionNote::QuadsCountedBeforeDiscard`].
    QuadsCountedBeforeDiscard,
    /// [`PrecisionNote::ViewBaseTexelOffset`].
    ViewBaseTexelOffset,
    /// [`PrecisionNote::DeviceColorConversion`].
    DeviceColorConversion,
    /// [`PrecisionNote::DeviceInterpolation`].
    DeviceInterpolation,
    /// [`PrecisionNote::DeviceInterpolationOffset`].
    DeviceInterpolationOffset,
    /// [`PrecisionNote::ExtrapolatedInterpolation`].
    ExtrapolatedInterpolation,
    /// [`PrecisionNote::QuadsSplitByClipping`].
    QuadsSplitByClipping,
    /// [`PrecisionNote::FragmentSimdgroupGrouping`].
    FragmentSimdgroupGrouping,
    /// [`PrecisionNote::BlendedWriteRounding`].
    BlendedWriteRounding,
    /// [`PrecisionNote::RotatedBlendRounding`].
    RotatedBlendRounding,
    /// [`PrecisionNote::LinkedSamplerNumbering`].
    LinkedSamplerNumbering,
    /// [`PrecisionNote::ArgumentPixelSamplerScaling`].
    ArgumentPixelSamplerScaling,
    /// [`PrecisionNote::HalfOutputPrecision`].
    HalfOutputPrecision,
    /// [`PrecisionNote::DevicePointSize`].
    DevicePointSize,
    /// [`PrecisionNote::ClippedCoverageSplit`].
    ClippedCoverageSplit,
    /// [`PrecisionNote::LoopedSampleOutputs`].
    LoopedSampleOutputs,
    /// [`PrecisionNote::HalfOutputFastMathBlend`].
    HalfOutputFastMathBlend,
    /// [`PrecisionNote::DeviceSampling`].
    DeviceSampling,
    /// [`PrecisionNote::NativeTranscendentals`].
    NativeTranscendentals,
    /// [`PrecisionNote::NativeDivision`].
    NativeDivision,
    /// [`PrecisionNote::NativeFma`].
    NativeFma,
    /// [`PrecisionNote::DeviceTexelConversion`].
    DeviceTexelConversion,
    /// [`PrecisionNote::DeviceVertexConversion`].
    DeviceVertexConversion,
    /// [`PrecisionNote::NativeHalfConversion`].
    NativeHalfConversion,
    /// [`PrecisionNote::NativeHalfQuantize`].
    NativeHalfQuantize,
    /// [`PrecisionNote::NativeNanEncoding`].
    NativeNanEncoding,
    /// [`PrecisionNote::NativeMinMax`].
    NativeMinMax,
    /// [`PrecisionNote::NativeDot`].
    NativeDot,
    /// [`PrecisionNote::NativeMix`].
    NativeMix,
    /// [`PrecisionNote::DevicePackConversion`].
    DevicePackConversion,
    /// [`PrecisionNote::TessellationTriangleOrder`].
    TessellationTriangleOrder,
    /// [`PrecisionNote::UnmeasuredGroupSpeculation`].
    UnmeasuredGroupSpeculation,
    /// [`PrecisionNote::DeviceSampleLevel`].
    DeviceSampleLevel,
    /// [`PrecisionNote::CoverageReadsRoundedAlpha`].
    CoverageReadsRoundedAlpha,
    /// [`PrecisionNote::DeviceAlphaCoverage`].
    DeviceAlphaCoverage,
    /// [`PrecisionNote::UnorderedFetchWithinDraw`].
    UnorderedFetchWithinDraw,
    /// [`PrecisionNote::NativeLogicOperation`].
    NativeLogicOperation,
    /// [`PrecisionNote::DeviceDepthBias`].
    DeviceDepthBias,
    /// [`PrecisionNote::SwizzledOpaqueBlackBorder`].
    SwizzledOpaqueBlackBorder,
    /// [`PrecisionNote::DeviceLineRasterization`].
    DeviceLineRasterization,
    /// [`PrecisionNote::DeviceFragmentRuns`].
    DeviceFragmentRuns,
    /// [`PrecisionNote::DeviceOcclusionCount`].
    DeviceOcclusionCount,
    /// [`PrecisionNote::VertexSimdgroupGrouping`].
    VertexSimdgroupGrouping,
    /// [`PrecisionNote::RestrictedDepthUpload`].
    RestrictedDepthUpload,
    /// [`PrecisionNote::StencilOutputOverlap`].
    StencilOutputOverlap,
    /// [`PrecisionNote::DeviceHalfDenormals`].
    DeviceHalfDenormals,
    /// [`PrecisionNote::RoundedSampleDepthCopy`].
    RoundedSampleDepthCopy,
    /// [`PrecisionNote::ExtendedRangeBlend`].
    ExtendedRangeBlend,
    /// [`PrecisionNote::ExtendedRangeBlendWindow`].
    ExtendedRangeBlendWindow,
    /// [`PrecisionNote::PlaneSampleConversion`].
    PlaneSampleConversion,
    /// [`PrecisionNote::ExtendedRangeFetch`].
    ExtendedRangeFetch,
    /// [`PrecisionNote::UndefinedFetchInHelpers`].
    UndefinedFetchInHelpers,
    /// [`PrecisionNote::GpuDefinedTiledLevels`].
    GpuDefinedTiledLevels,
    /// [`PrecisionNote::ExtendedRangeDocumentedPadding`].
    ExtendedRangeDocumentedPadding,
}

impl Degradation {
    /// Every kind, in declaration order.
    pub const ALL: &'static [Degradation] = &[
        Degradation::DeviceRoundedResolve,
        Degradation::DeviceReconvergence,
        Degradation::SimdgroupAccessOrder,
        Degradation::DeviceFilteredMipmaps,
        Degradation::CappedLodBias,
        Degradation::SnormMinimumKept,
        Degradation::SharedExponentKept,
        Degradation::CompressedTexelDecode,
        Degradation::DepthDenormals,
        Degradation::F16FmaDoubleRounding,
        Degradation::GradFromBias,
        Degradation::DeviceTranscendentals,
        Degradation::ReductionOrder,
        Degradation::DeviceDenormals,
        Degradation::PixelSamplerScaling,
        Degradation::DeviceArithmetic,
        Degradation::DeviceSignedZeroInfNan,
        Degradation::DeviceRayIntersection,
        Degradation::FastMathRewrites,
        Degradation::TessellationWinding,
        Degradation::TessellationFractionalSpacing,
        Degradation::TessellationFactorEdgeCases,
        Degradation::TessellationFactorScale,
        Degradation::TessellationFactorInstance,
        Degradation::Fp8Value,
        Degradation::MultisamplePosition,
        Degradation::BicubicFilterArithmetic,
        Degradation::DeviceNanEncoding,
        Degradation::RestrictedDepthRange,
        Degradation::CubeGradientFootprint,
        Degradation::HalfTexelConversion,
        Degradation::SrgbTexelDecode,
        Degradation::FunctionStorageAssumed,
        Degradation::QuadsCountedBeforeDiscard,
        Degradation::ViewBaseTexelOffset,
        Degradation::DeviceColorConversion,
        Degradation::DeviceInterpolation,
        Degradation::DeviceInterpolationOffset,
        Degradation::ExtrapolatedInterpolation,
        Degradation::QuadsSplitByClipping,
        Degradation::FragmentSimdgroupGrouping,
        Degradation::BlendedWriteRounding,
        Degradation::RotatedBlendRounding,
        Degradation::LinkedSamplerNumbering,
        Degradation::ArgumentPixelSamplerScaling,
        Degradation::HalfOutputPrecision,
        Degradation::DevicePointSize,
        Degradation::ClippedCoverageSplit,
        Degradation::LoopedSampleOutputs,
        Degradation::HalfOutputFastMathBlend,
        Degradation::DeviceSampling,
        Degradation::NativeTranscendentals,
        Degradation::NativeDivision,
        Degradation::NativeFma,
        Degradation::DeviceTexelConversion,
        Degradation::DeviceVertexConversion,
        Degradation::NativeHalfConversion,
        Degradation::NativeHalfQuantize,
        Degradation::NativeNanEncoding,
        Degradation::NativeMinMax,
        Degradation::NativeDot,
        Degradation::NativeMix,
        Degradation::DevicePackConversion,
        Degradation::TessellationTriangleOrder,
        Degradation::UnmeasuredGroupSpeculation,
        Degradation::DeviceSampleLevel,
        Degradation::CoverageReadsRoundedAlpha,
        Degradation::DeviceAlphaCoverage,
        Degradation::UnorderedFetchWithinDraw,
        Degradation::NativeLogicOperation,
        Degradation::DeviceDepthBias,
        Degradation::SwizzledOpaqueBlackBorder,
        Degradation::DeviceLineRasterization,
        Degradation::DeviceFragmentRuns,
        Degradation::DeviceOcclusionCount,
        Degradation::VertexSimdgroupGrouping,
        Degradation::RestrictedDepthUpload,
        Degradation::StencilOutputOverlap,
        Degradation::DeviceHalfDenormals,
        Degradation::RoundedSampleDepthCopy,
        Degradation::ExtendedRangeBlend,
        Degradation::ExtendedRangeBlendWindow,
        Degradation::PlaneSampleConversion,
        Degradation::ExtendedRangeFetch,
        Degradation::UndefinedFetchInHelpers,
        Degradation::GpuDefinedTiledLevels,
        Degradation::ExtendedRangeDocumentedPadding,
    ];

    /// The kind's code, `metal2vulkan-degrade-<kind>`: its precision note's, which the translator
    /// states ([`PrecisionNote::code`]).
    pub const fn code(self) -> &'static str {
        self.note().code()
    }

    /// The precision note the kind is: [`Degradation::from_precision_note`] taken back.
    pub const fn note(self) -> PrecisionNote {
        match self {
            Degradation::DeviceRoundedResolve => PrecisionNote::DeviceRoundedResolve,
            Degradation::DeviceReconvergence => PrecisionNote::DeviceReconvergence,
            Degradation::SimdgroupAccessOrder => PrecisionNote::SimdgroupAccessOrder,
            Degradation::DeviceFilteredMipmaps => PrecisionNote::DeviceFilteredMipmaps,
            Degradation::CappedLodBias => PrecisionNote::CappedLodBias,
            Degradation::SnormMinimumKept => PrecisionNote::SnormMinimumKept,
            Degradation::SharedExponentKept => PrecisionNote::SharedExponentKept,
            Degradation::CompressedTexelDecode => PrecisionNote::CompressedTexelDecode,
            Degradation::DepthDenormals => PrecisionNote::DepthDenormals,
            Degradation::F16FmaDoubleRounding => PrecisionNote::F16FmaDoubleRounding,
            Degradation::GradFromBias => PrecisionNote::GradFromBias,
            Degradation::DeviceTranscendentals => PrecisionNote::DeviceTranscendentals,
            Degradation::ReductionOrder => PrecisionNote::ReductionOrder,
            Degradation::DeviceDenormals => PrecisionNote::DeviceDenormals,
            Degradation::PixelSamplerScaling => PrecisionNote::PixelSamplerScaling,
            Degradation::DeviceArithmetic => PrecisionNote::DeviceArithmetic,
            Degradation::DeviceSignedZeroInfNan => PrecisionNote::DeviceSignedZeroInfNan,
            Degradation::DeviceRayIntersection => PrecisionNote::DeviceRayIntersection,
            Degradation::FastMathRewrites => PrecisionNote::FastMathRewrites,
            Degradation::TessellationWinding => PrecisionNote::TessellationWinding,
            Degradation::TessellationFractionalSpacing => {
                PrecisionNote::TessellationFractionalSpacing
            }
            Degradation::TessellationFactorEdgeCases => PrecisionNote::TessellationFactorEdgeCases,
            Degradation::TessellationFactorScale => PrecisionNote::TessellationFactorScale,
            Degradation::TessellationFactorInstance => PrecisionNote::TessellationFactorInstance,
            Degradation::Fp8Value => PrecisionNote::Fp8Value,
            Degradation::MultisamplePosition => PrecisionNote::MultisamplePosition,
            Degradation::BicubicFilterArithmetic => PrecisionNote::BicubicFilterArithmetic,
            Degradation::DeviceNanEncoding => PrecisionNote::DeviceNanEncoding,
            Degradation::RestrictedDepthRange => PrecisionNote::RestrictedDepthRange,
            Degradation::CubeGradientFootprint => PrecisionNote::CubeGradientFootprint,
            Degradation::HalfTexelConversion => PrecisionNote::HalfTexelConversion,
            Degradation::SrgbTexelDecode => PrecisionNote::SrgbTexelDecode,
            Degradation::FunctionStorageAssumed => PrecisionNote::FunctionStorageAssumed,
            Degradation::QuadsCountedBeforeDiscard => PrecisionNote::QuadsCountedBeforeDiscard,
            Degradation::ViewBaseTexelOffset => PrecisionNote::ViewBaseTexelOffset,
            Degradation::DeviceColorConversion => PrecisionNote::DeviceColorConversion,
            Degradation::DeviceInterpolation => PrecisionNote::DeviceInterpolation,
            Degradation::DeviceInterpolationOffset => PrecisionNote::DeviceInterpolationOffset,
            Degradation::ExtrapolatedInterpolation => PrecisionNote::ExtrapolatedInterpolation,
            Degradation::QuadsSplitByClipping => PrecisionNote::QuadsSplitByClipping,
            Degradation::FragmentSimdgroupGrouping => PrecisionNote::FragmentSimdgroupGrouping,
            Degradation::BlendedWriteRounding => PrecisionNote::BlendedWriteRounding,
            Degradation::RotatedBlendRounding => PrecisionNote::RotatedBlendRounding,
            Degradation::LinkedSamplerNumbering => PrecisionNote::LinkedSamplerNumbering,
            Degradation::ArgumentPixelSamplerScaling => PrecisionNote::ArgumentPixelSamplerScaling,
            Degradation::HalfOutputPrecision => PrecisionNote::HalfOutputPrecision,
            Degradation::DevicePointSize => PrecisionNote::DevicePointSize,
            Degradation::ClippedCoverageSplit => PrecisionNote::ClippedCoverageSplit,
            Degradation::LoopedSampleOutputs => PrecisionNote::LoopedSampleOutputs,
            Degradation::HalfOutputFastMathBlend => PrecisionNote::HalfOutputFastMathBlend,
            Degradation::DeviceSampling => PrecisionNote::DeviceSampling,
            Degradation::NativeTranscendentals => PrecisionNote::NativeTranscendentals,
            Degradation::NativeDivision => PrecisionNote::NativeDivision,
            Degradation::NativeFma => PrecisionNote::NativeFma,
            Degradation::DeviceTexelConversion => PrecisionNote::DeviceTexelConversion,
            Degradation::DeviceVertexConversion => PrecisionNote::DeviceVertexConversion,
            Degradation::NativeHalfConversion => PrecisionNote::NativeHalfConversion,
            Degradation::NativeHalfQuantize => PrecisionNote::NativeHalfQuantize,
            Degradation::NativeNanEncoding => PrecisionNote::NativeNanEncoding,
            Degradation::NativeMinMax => PrecisionNote::NativeMinMax,
            Degradation::NativeDot => PrecisionNote::NativeDot,
            Degradation::NativeMix => PrecisionNote::NativeMix,
            Degradation::DevicePackConversion => PrecisionNote::DevicePackConversion,
            Degradation::TessellationTriangleOrder => PrecisionNote::TessellationTriangleOrder,
            Degradation::UnmeasuredGroupSpeculation => PrecisionNote::UnmeasuredGroupSpeculation,
            Degradation::DeviceSampleLevel => PrecisionNote::DeviceSampleLevel,
            Degradation::CoverageReadsRoundedAlpha => PrecisionNote::CoverageReadsRoundedAlpha,
            Degradation::DeviceAlphaCoverage => PrecisionNote::DeviceAlphaCoverage,
            Degradation::UnorderedFetchWithinDraw => PrecisionNote::UnorderedFetchWithinDraw,
            Degradation::NativeLogicOperation => PrecisionNote::NativeLogicOperation,
            Degradation::DeviceDepthBias => PrecisionNote::DeviceDepthBias,
            Degradation::SwizzledOpaqueBlackBorder => PrecisionNote::SwizzledOpaqueBlackBorder,
            Degradation::DeviceLineRasterization => PrecisionNote::DeviceLineRasterization,
            Degradation::DeviceFragmentRuns => PrecisionNote::DeviceFragmentRuns,
            Degradation::DeviceOcclusionCount => PrecisionNote::DeviceOcclusionCount,
            Degradation::VertexSimdgroupGrouping => PrecisionNote::VertexSimdgroupGrouping,
            Degradation::RestrictedDepthUpload => PrecisionNote::RestrictedDepthUpload,
            Degradation::StencilOutputOverlap => PrecisionNote::StencilOutputOverlap,
            Degradation::DeviceHalfDenormals => PrecisionNote::DeviceHalfDenormals,
            Degradation::RoundedSampleDepthCopy => PrecisionNote::RoundedSampleDepthCopy,
            Degradation::ExtendedRangeBlend => PrecisionNote::ExtendedRangeBlend,
            Degradation::ExtendedRangeBlendWindow => PrecisionNote::ExtendedRangeBlendWindow,
            Degradation::PlaneSampleConversion => PrecisionNote::PlaneSampleConversion,
            Degradation::ExtendedRangeFetch => PrecisionNote::ExtendedRangeFetch,
            Degradation::UndefinedFetchInHelpers => PrecisionNote::UndefinedFetchInHelpers,
            Degradation::GpuDefinedTiledLevels => PrecisionNote::GpuDefinedTiledLevels,
            Degradation::ExtendedRangeDocumentedPadding => {
                PrecisionNote::ExtendedRangeDocumentedPadding
            }
        }
    }

    /// The kind a precision note announces as.
    pub const fn from_precision_note(note: PrecisionNote) -> Degradation {
        match note {
            PrecisionNote::F16FmaDoubleRounding => Degradation::F16FmaDoubleRounding,
            PrecisionNote::GradFromBias => Degradation::GradFromBias,
            PrecisionNote::DeviceTranscendentals => Degradation::DeviceTranscendentals,
            PrecisionNote::ReductionOrder => Degradation::ReductionOrder,
            PrecisionNote::DeviceDenormals => Degradation::DeviceDenormals,
            PrecisionNote::PixelSamplerScaling => Degradation::PixelSamplerScaling,
            PrecisionNote::DeviceArithmetic => Degradation::DeviceArithmetic,
            PrecisionNote::DeviceSignedZeroInfNan => Degradation::DeviceSignedZeroInfNan,
            PrecisionNote::DeviceRayIntersection => Degradation::DeviceRayIntersection,
            PrecisionNote::FastMathRewrites => Degradation::FastMathRewrites,
            PrecisionNote::TessellationWinding => Degradation::TessellationWinding,
            PrecisionNote::TessellationFractionalSpacing => {
                Degradation::TessellationFractionalSpacing
            }
            PrecisionNote::TessellationFactorEdgeCases => Degradation::TessellationFactorEdgeCases,
            PrecisionNote::TessellationFactorScale => Degradation::TessellationFactorScale,
            PrecisionNote::TessellationFactorInstance => Degradation::TessellationFactorInstance,
            PrecisionNote::Fp8Value => Degradation::Fp8Value,
            PrecisionNote::MultisamplePosition => Degradation::MultisamplePosition,
            PrecisionNote::BicubicFilterArithmetic => Degradation::BicubicFilterArithmetic,
            PrecisionNote::DeviceNanEncoding => Degradation::DeviceNanEncoding,
            PrecisionNote::RestrictedDepthRange => Degradation::RestrictedDepthRange,
            PrecisionNote::CubeGradientFootprint => Degradation::CubeGradientFootprint,
            PrecisionNote::HalfTexelConversion => Degradation::HalfTexelConversion,
            PrecisionNote::SrgbTexelDecode => Degradation::SrgbTexelDecode,
            PrecisionNote::FunctionStorageAssumed => Degradation::FunctionStorageAssumed,
            PrecisionNote::QuadsCountedBeforeDiscard => Degradation::QuadsCountedBeforeDiscard,
            PrecisionNote::ViewBaseTexelOffset => Degradation::ViewBaseTexelOffset,
            PrecisionNote::DeviceColorConversion => Degradation::DeviceColorConversion,
            PrecisionNote::DeviceInterpolation => Degradation::DeviceInterpolation,
            PrecisionNote::DeviceInterpolationOffset => Degradation::DeviceInterpolationOffset,
            PrecisionNote::ExtrapolatedInterpolation => Degradation::ExtrapolatedInterpolation,
            PrecisionNote::QuadsSplitByClipping => Degradation::QuadsSplitByClipping,
            PrecisionNote::FragmentSimdgroupGrouping => Degradation::FragmentSimdgroupGrouping,
            PrecisionNote::BlendedWriteRounding => Degradation::BlendedWriteRounding,
            PrecisionNote::RotatedBlendRounding => Degradation::RotatedBlendRounding,
            PrecisionNote::LinkedSamplerNumbering => Degradation::LinkedSamplerNumbering,
            PrecisionNote::ArgumentPixelSamplerScaling => Degradation::ArgumentPixelSamplerScaling,
            PrecisionNote::HalfOutputPrecision => Degradation::HalfOutputPrecision,
            PrecisionNote::DevicePointSize => Degradation::DevicePointSize,
            PrecisionNote::ClippedCoverageSplit => Degradation::ClippedCoverageSplit,
            PrecisionNote::LoopedSampleOutputs => Degradation::LoopedSampleOutputs,
            PrecisionNote::HalfOutputFastMathBlend => Degradation::HalfOutputFastMathBlend,
            PrecisionNote::DeviceSampling => Degradation::DeviceSampling,
            PrecisionNote::NativeTranscendentals => Degradation::NativeTranscendentals,
            PrecisionNote::NativeDivision => Degradation::NativeDivision,
            PrecisionNote::NativeFma => Degradation::NativeFma,
            PrecisionNote::DeviceTexelConversion => Degradation::DeviceTexelConversion,
            PrecisionNote::DeviceVertexConversion => Degradation::DeviceVertexConversion,
            PrecisionNote::NativeHalfConversion => Degradation::NativeHalfConversion,
            PrecisionNote::NativeHalfQuantize => Degradation::NativeHalfQuantize,
            PrecisionNote::NativeNanEncoding => Degradation::NativeNanEncoding,
            PrecisionNote::NativeMinMax => Degradation::NativeMinMax,
            PrecisionNote::NativeDot => Degradation::NativeDot,
            PrecisionNote::NativeMix => Degradation::NativeMix,
            PrecisionNote::DevicePackConversion => Degradation::DevicePackConversion,
            PrecisionNote::TessellationTriangleOrder => Degradation::TessellationTriangleOrder,
            PrecisionNote::UnmeasuredGroupSpeculation => Degradation::UnmeasuredGroupSpeculation,
            PrecisionNote::DeviceSampleLevel => Degradation::DeviceSampleLevel,
            PrecisionNote::CoverageReadsRoundedAlpha => Degradation::CoverageReadsRoundedAlpha,
            PrecisionNote::DeviceAlphaCoverage => Degradation::DeviceAlphaCoverage,
            PrecisionNote::UnorderedFetchWithinDraw => Degradation::UnorderedFetchWithinDraw,
            PrecisionNote::NativeLogicOperation => Degradation::NativeLogicOperation,
            PrecisionNote::DeviceDepthBias => Degradation::DeviceDepthBias,
            PrecisionNote::SwizzledOpaqueBlackBorder => Degradation::SwizzledOpaqueBlackBorder,
            PrecisionNote::CappedLodBias => Degradation::CappedLodBias,
            PrecisionNote::SnormMinimumKept => Degradation::SnormMinimumKept,
            PrecisionNote::DepthDenormals => Degradation::DepthDenormals,
            PrecisionNote::DeviceFilteredMipmaps => Degradation::DeviceFilteredMipmaps,
            PrecisionNote::DeviceRoundedResolve => Degradation::DeviceRoundedResolve,
            PrecisionNote::CompressedTexelDecode => Degradation::CompressedTexelDecode,
            PrecisionNote::SharedExponentKept => Degradation::SharedExponentKept,
            PrecisionNote::DeviceReconvergence => Degradation::DeviceReconvergence,
            PrecisionNote::SimdgroupAccessOrder => Degradation::SimdgroupAccessOrder,
            PrecisionNote::DeviceLineRasterization => Degradation::DeviceLineRasterization,
            PrecisionNote::DeviceFragmentRuns => Degradation::DeviceFragmentRuns,
            PrecisionNote::DeviceOcclusionCount => Degradation::DeviceOcclusionCount,
            PrecisionNote::VertexSimdgroupGrouping => Degradation::VertexSimdgroupGrouping,
            PrecisionNote::RestrictedDepthUpload => Degradation::RestrictedDepthUpload,
            PrecisionNote::StencilOutputOverlap => Degradation::StencilOutputOverlap,
            PrecisionNote::DeviceHalfDenormals => Degradation::DeviceHalfDenormals,
            PrecisionNote::RoundedSampleDepthCopy => Degradation::RoundedSampleDepthCopy,
            PrecisionNote::ExtendedRangeBlend => Degradation::ExtendedRangeBlend,
            PrecisionNote::ExtendedRangeBlendWindow => Degradation::ExtendedRangeBlendWindow,
            PrecisionNote::PlaneSampleConversion => Degradation::PlaneSampleConversion,
            PrecisionNote::ExtendedRangeFetch => Degradation::ExtendedRangeFetch,
            PrecisionNote::UndefinedFetchInHelpers => Degradation::UndefinedFetchInHelpers,
            PrecisionNote::GpuDefinedTiledLevels => Degradation::GpuDefinedTiledLevels,
            PrecisionNote::ExtendedRangeDocumentedPadding => {
                Degradation::ExtendedRangeDocumentedPadding
            }
        }
    }
}
