//! The class derivation table and the lane comparator.

use super::*;
use PrecisionNote as N;

const HALF_ONE_ULP: LaneTolerance = LaneTolerance { ulps: 1 };

fn half_table(half: LaneTolerance) -> UlpTable {
    UlpTable {
        half,
        float: LaneTolerance::EXACT,
    }
}

fn class(notes: &[PrecisionNote], strategies: &[&str]) -> ComparisonClass {
    ComparisonClass::derive(notes.iter().copied(), strategies.iter().copied())
}

/// Every note the product records today, with its row of the derivation table. A note added to
/// the product without a row here derives `Unbounded` (the wildcard arm), never a tolerance.
#[test]
fn every_precision_note_has_its_table_row() {
    let rows = [
        (
            N::F16FmaDoubleRounding,
            Allowance::Lanes(half_table(HALF_ONE_ULP)),
        ),
        (N::ReductionOrder, Allowance::Reduction),
        (N::GradFromBias, Allowance::Unbounded),
        (N::DeviceTranscendentals, Allowance::Unbounded),
        (N::DeviceDenormals, Allowance::DenormalBoundary),
        (N::NativeNanEncoding, Allowance::BothNan),
        (N::NativeFma, Allowance::Unbounded),
        (N::NativeDot, Allowance::Unbounded),
        (N::NativeMix, Allowance::Unbounded),
        (N::NativeDivision, Allowance::Unbounded),
        (N::PixelSamplerScaling, Allowance::Unbounded),
        (N::ArgumentPixelSamplerScaling, Allowance::Unbounded),
        (N::DeviceArithmetic, Allowance::Unbounded),
        (N::DeviceSignedZeroInfNan, Allowance::Unbounded),
        (N::DeviceRayIntersection, Allowance::Unbounded),
        (N::FastMathRewrites, Allowance::Unbounded),
        (N::TessellationWinding, Allowance::Unbounded),
        (N::TessellationFactorEdgeCases, Allowance::Unbounded),
        (N::TessellationFactorScale, Allowance::Unbounded),
        (N::TessellationFactorInstance, Allowance::Unbounded),
        (N::TessellationFractionalSpacing, Allowance::Unbounded),
        (N::Fp8Value, Allowance::Unbounded),
        (N::MultisamplePosition, Allowance::Unbounded),
        (N::BicubicFilterArithmetic, Allowance::Unbounded),
        (N::PlaneSampleConversion, Allowance::Unbounded),
        (N::DeviceNanEncoding, Allowance::Recorded { holds: false }),
        (N::RestrictedDepthRange, Allowance::Unbounded),
        (N::CubeGradientFootprint, Allowance::Unbounded),
        (N::HalfTexelConversion, Allowance::HalfTexel),
        (N::SrgbTexelDecode, Allowance::Unbounded),
        (
            N::FunctionStorageAssumed,
            Allowance::Recorded { holds: true },
        ),
        (N::ViewBaseTexelOffset, Allowance::Recorded { holds: true }),
        (
            N::DeviceColorConversion,
            Allowance::Recorded { holds: true },
        ),
        (N::DeviceInterpolation, Allowance::Recorded { holds: true }),
        (
            N::ExtrapolatedInterpolation,
            Allowance::Recorded { holds: true },
        ),
        (N::QuadsSplitByClipping, Allowance::Recorded { holds: true }),
        (
            N::FragmentSimdgroupGrouping,
            Allowance::Recorded { holds: true },
        ),
        (N::BlendedWriteRounding, Allowance::Recorded { holds: true }),
        (
            N::CoverageReadsRoundedAlpha,
            Allowance::Recorded { holds: true },
        ),
        (N::DeviceAlphaCoverage, Allowance::Recorded { holds: true }),
        (N::RotatedBlendRounding, Allowance::Recorded { holds: true }),
        (N::ExtendedRangeBlend, Allowance::Recorded { holds: true }),
        (
            N::ExtendedRangeBlendWindow,
            Allowance::Recorded { holds: true },
        ),
        (
            N::ExtendedRangeDocumentedPadding,
            Allowance::Recorded { holds: true },
        ),
        (N::ExtendedRangeFetch, Allowance::Recorded { holds: true }),
        (
            N::UnorderedFetchWithinDraw,
            Allowance::Recorded { holds: true },
        ),
        (
            N::UndefinedFetchInHelpers,
            Allowance::Recorded { holds: true },
        ),
        (N::NativeLogicOperation, Allowance::Recorded { holds: true }),
        (N::CappedLodBias, Allowance::Unbounded),
        (N::DeviceReconvergence, Allowance::Unbounded),
        (N::SnormMinimumKept, Allowance::Unbounded),
        (N::DeviceDepthBias, Allowance::Unbounded),
        (N::DepthDenormals, Allowance::Unbounded),
        (N::DeviceFilteredMipmaps, Allowance::Unbounded),
        (N::GpuDefinedTiledLevels, Allowance::Unbounded),
        (N::DeviceRoundedResolve, Allowance::Unbounded),
        (N::CompressedTexelDecode, Allowance::Unbounded),
        (N::SharedExponentKept, Allowance::Unbounded),
        (
            N::SwizzledOpaqueBlackBorder,
            Allowance::Recorded { holds: true },
        ),
        (N::SimdgroupAccessOrder, Allowance::Unbounded),
        (N::DeviceLineRasterization, Allowance::Unbounded),
        (N::DeviceFragmentRuns, Allowance::Unbounded),
        (N::DeviceOcclusionCount, Allowance::Recorded { holds: true }),
        (N::VertexSimdgroupGrouping, Allowance::Unbounded),
        (
            N::RestrictedDepthUpload,
            Allowance::Recorded { holds: true },
        ),
        (N::StencilOutputOverlap, Allowance::Recorded { holds: true }),
        (N::DeviceHalfDenormals, Allowance::Unbounded),
        (N::RoundedSampleDepthCopy, Allowance::Unbounded),
        (N::HalfOutputPrecision, Allowance::Recorded { holds: true }),
        (N::DevicePointSize, Allowance::Recorded { holds: true }),
        (N::LoopedSampleOutputs, Allowance::Recorded { holds: true }),
    ];
    for (note, expected) in rows {
        assert_eq!(allowance(note), expected, "{note:?}");
    }
}

/// Every note only recorded answers for itself whether it holds a word for review: each whose
/// documentation keeps a difference a mismatch holds one, and `DeviceNanEncoding`, whose
/// documentation keeps none, holds none. The notes are read from the enum's source, each made from
/// its name through serde, so a note added as only recorded fails here until this table names its
/// answer.
#[test]
fn every_recorded_note_answers_whether_it_holds_a_word() {
    let expected = std::collections::BTreeMap::from([
        (N::DeviceNanEncoding, false),
        (N::FunctionStorageAssumed, true),
        (N::ViewBaseTexelOffset, true),
        (N::DeviceColorConversion, true),
        (N::LinkedSamplerNumbering, true),
        (N::DeviceInterpolationOffset, true),
        (N::DeviceInterpolation, true),
        (N::QuadsSplitByClipping, true),
        (N::ExtrapolatedInterpolation, true),
        (N::FragmentSimdgroupGrouping, true),
        (N::BlendedWriteRounding, true),
        (N::CoverageReadsRoundedAlpha, true),
        (N::DeviceAlphaCoverage, true),
        (N::RotatedBlendRounding, true),
        (N::ExtendedRangeBlend, true),
        (N::ExtendedRangeBlendWindow, true),
        (N::ExtendedRangeDocumentedPadding, true),
        (N::ExtendedRangeFetch, true),
        (N::HalfOutputPrecision, true),
        (N::DevicePointSize, true),
        (N::LoopedSampleOutputs, true),
        (N::UnorderedFetchWithinDraw, true),
        (N::UndefinedFetchInHelpers, true),
        (N::NativeLogicOperation, true),
        (N::SwizzledOpaqueBlackBorder, true),
        (N::DeviceOcclusionCount, true),
        (N::RestrictedDepthUpload, true),
        (N::StencilOutputOverlap, true),
    ]);
    let source = include_str!("../../../../metal2vulkan/src/pipeline/artifact.rs");
    let start = source.find("pub enum PrecisionNote {").expect("the enum");
    let body = &source[start..];
    let body = &body[..body.find("\n}\n").expect("the enum's end")];
    let mut notes = 0;
    let mut recorded = std::collections::BTreeMap::new();
    for line in body.lines().skip(1) {
        let Some(name) = line.strip_prefix("    ").and_then(|l| l.strip_suffix(',')) else {
            continue;
        };
        if !name.starts_with(|c: char| c.is_ascii_uppercase())
            || !name.chars().all(|c| c.is_ascii_alphanumeric())
        {
            continue;
        }
        let note: PrecisionNote =
            serde_json::from_str(&format!("\"{name}\"")).expect("a variant's name");
        notes += 1;
        if let Allowance::Recorded { holds } = allowance(note) {
            recorded.insert(note, holds);
        }
    }
    assert!(
        notes > expected.len(),
        "{notes} notes read from the enum's source"
    );
    assert_eq!(recorded, expected);
}

/// Two notes' differences can be told value by value; no other note's is judged so.
#[test]
fn only_the_environment_notes_are_told_value_by_value() {
    let per_value = [
        (N::DeviceNanEncoding, ValueDifference::NanEncoding),
        (N::DeviceDenormals, ValueDifference::Denormal),
    ];
    for (note, kind) in per_value {
        assert_eq!(value_difference(note), Some(kind), "{note:?}");
    }
    for note in [
        N::F16FmaDoubleRounding,
        N::ReductionOrder,
        N::GradFromBias,
        N::DeviceTranscendentals,
        N::PixelSamplerScaling,
        N::DeviceArithmetic,
        N::DeviceSignedZeroInfNan,
        N::DeviceRayIntersection,
        N::FastMathRewrites,
        N::TessellationWinding,
        N::TessellationFactorEdgeCases,
        N::TessellationFactorScale,
        N::TessellationFactorInstance,
        N::TessellationFractionalSpacing,
        N::Fp8Value,
        N::MultisamplePosition,
        N::BicubicFilterArithmetic,
        N::PlaneSampleConversion,
        N::ViewBaseTexelOffset,
        N::DeviceColorConversion,
    ] {
        assert_eq!(value_difference(note), None, "{note:?}");
    }
}

#[test]
fn the_class_is_derived_from_the_notes_and_the_census() {
    // No note: byte for byte, whatever the census holds.
    assert_eq!(
        class(&[], &["simd.reduce", "arith.float"]),
        ComparisonClass::Exact
    );
    // Lane allowances widen one table.
    assert_eq!(
        class(&[N::F16FmaDoubleRounding], &[]),
        ComparisonClass::UlpBounded(half_table(HALF_ONE_ULP))
    );
    // A float sum bounds the lanes of its own format by the widest sum of that format the
    // census records; the other format stays exact.
    let reordered = |half, float| {
        let lane = |ulps| LaneTolerance { ulps };
        ComparisonClass::ReductionOrderTolerant(UlpTable {
            half: lane(half),
            float: lane(float),
        })
    };
    assert_eq!(
        class(&[N::ReductionOrder], &["simd.reduce.fadd.float"]),
        reordered(0, 62)
    );
    assert_eq!(
        class(
            &[N::ReductionOrder],
            &["simd.reduce.fmul.float", "simd.scan.fadd.float"]
        ),
        reordered(0, 62)
    );
    assert_eq!(
        class(&[N::ReductionOrder], &["simd.scan.fadd.half"]),
        reordered(63, 0)
    );
    assert_eq!(
        class(
            &[N::ReductionOrder],
            &["simd.reduce.fadd.float", "simd.scan.fmul.half"]
        ),
        reordered(63, 62)
    );
    // A float sum's table widens with the lane allowances of the other notes.
    assert_eq!(
        class(
            &[N::ReductionOrder, N::F16FmaDoubleRounding],
            &["simd.reduce.fadd.float"]
        ),
        reordered(1, 62)
    );
    // Integer and bitwise group reductions sum no float lanes: they bound nothing.
    assert_eq!(
        class(
            &[N::ReductionOrder],
            &["simd.reduce", "simd.scan", "quad.reduce"]
        ),
        ComparisonClass::Unbounded([N::ReductionOrder].into())
    );
    // Nor does a float sum of a format no observation holds as lanes, beside any other.
    assert_eq!(
        class(
            &[N::ReductionOrder],
            &["simd.reduce.fadd.float", "simd.reduce.fadd.double"]
        ),
        ComparisonClass::Unbounded([N::ReductionOrder].into())
    );
    assert_eq!(
        class(&[N::ReductionOrder], &["simd.scan.fadd.bfloat"]),
        ComparisonClass::Unbounded([N::ReductionOrder].into())
    );
    // A reduction note no known reduction accounts for bounds nothing.
    assert_eq!(
        class(&[N::ReductionOrder], &["simd.matrix_multiply_accumulate"]),
        ComparisonClass::Unbounded([N::ReductionOrder].into())
    );
    // Any unbounded note makes the class unbounded, and the class names every such note.
    assert_eq!(
        class(
            &[
                N::F16FmaDoubleRounding,
                N::DeviceArithmetic,
                N::ReductionOrder,
                N::DeviceTranscendentals,
            ],
            &["simd.matrix_multiply_accumulate"],
        ),
        ComparisonClass::Unbounded(
            [
                N::DeviceArithmetic,
                N::ReductionOrder,
                N::DeviceTranscendentals
            ]
            .into()
        )
    );
    // Repeated notes from several stages are one set.
    assert_eq!(
        class(&[N::F16FmaDoubleRounding, N::F16FmaDoubleRounding], &[]),
        class(&[N::F16FmaDoubleRounding], &[])
    );
}

#[test]
fn reassociation_bounds_follow_the_unit_roundoff() {
    assert_eq!(reorder_ulps(1, FloatLane::Float), 0);
    assert_eq!(reorder_ulps(32, FloatLane::Float), 62);
    assert_eq!(reorder_ulps(32, FloatLane::Half), 63);
    assert_eq!(reorder_ulps(4, FloatLane::Float), 6);
    assert_eq!(reorder_ulps(4, FloatLane::Half), 6);
    assert_eq!(reduction_table(["arith.float", "access.load"]), None);
}

#[test]
fn lanes_compare_by_distance_within_one_sign() {
    let two = LaneTolerance { ulps: 2 };
    let f = FloatLane::Float;
    // Within the distance, across a binade.
    assert!(lane_within(f, two, 0x3f80_0000, 0x3f7f_ffff));
    assert!(lane_within(f, two, 0x3f80_0000, 0x3f7f_fffe));
    assert!(!lane_within(f, two, 0x3f80_0000, 0x3f7f_fffd));
    assert!(lane_within(f, two, 0xbf80_0000, 0xbf80_0002));
    // Never across signs, not even between zeros.
    assert!(!lane_within(f, two, 0x0000_0000, 0x8000_0000));
    assert!(!lane_within(f, two, 0x0000_0001, 0x8000_0001));
    // Infinities and NaNs only bit for bit: the largest finite value is not near infinity.
    assert!(!lane_within(f, two, 0x7f80_0000, 0x7f7f_ffff));
    assert!(lane_within(f, two, 0x7fc0_0000, 0x7fc0_0000));
    assert!(!lane_within(f, two, 0x7fc0_0000, 0x7fc0_0001));
}

#[test]
fn observation_lanes_follow_the_selected_output_format() {
    use TextureFormat as F;
    assert_eq!(
        ObservationLanes::of_format(F::Rgba16Float),
        ObservationLanes::Float(FloatLane::Half)
    );
    assert_eq!(
        ObservationLanes::of_format(F::Depth32Float),
        ObservationLanes::Float(FloatLane::Float)
    );
    assert_eq!(
        ObservationLanes::of_format(F::Rgba8Unorm),
        ObservationLanes::Integer
    );

    let mut case = crate::case::attachmentless_fragment_test_case("11".repeat(32), "main".into());
    assert_eq!(ObservationLanes::of(&case), ObservationLanes::Untyped);
    case.output = OutputSelection::Buffer {
        binding: 0,
        offset: 0,
        length: 4,
    };
    assert_eq!(ObservationLanes::of(&case), ObservationLanes::Untyped);
    case.render_targets = vec![crate::case::RenderTargetResource {
        index: 1,
        format: F::Rgba32Float,
        dimensions: [1, 1],
        initial_bytes_b64: String::new(),
    }];
    case.output = OutputSelection::RenderTarget {
        index: 1,
        origin: [0, 0],
        dimensions: [1, 1],
    };
    assert_eq!(
        ObservationLanes::of(&case),
        ObservationLanes::Float(FloatLane::Float)
    );
    // An output naming no declared resource has no declared type.
    case.output = OutputSelection::RenderTarget {
        index: 0,
        origin: [0, 0],
        dimensions: [1, 1],
    };
    assert_eq!(ObservationLanes::of(&case), ObservationLanes::Untyped);
    case.output = OutputSelection::Stencil {
        origin: [0, 0],
        dimensions: [1, 1],
    };
    assert_eq!(ObservationLanes::of(&case), ObservationLanes::Integer);
}

/// Stored observations spell `Exact` as `"exact"`; every class round-trips.
#[test]
fn classes_serialize_compatibly_with_stored_observations() {
    assert_eq!(
        serde_json::to_value(ComparisonClass::Exact).unwrap(),
        serde_json::json!("exact")
    );
    for class in [
        ComparisonClass::Exact,
        class(&[N::F16FmaDoubleRounding], &[]),
        class(&[N::ReductionOrder], &["simd.reduce.fadd.float"]),
        class(&[N::DeviceArithmetic, N::GradFromBias], &[]),
    ] {
        let json = serde_json::to_string(&class).unwrap();
        assert_eq!(
            serde_json::from_str::<ComparisonClass>(&json).unwrap(),
            class,
            "{json}"
        );
    }
}

/// `DeviceNanEncoding` is only recorded: a module that records it derives the class it derives
/// without it. `DeviceDenormals` bounds a word by its structure alone: it widens no lane, so beside
/// another note the class is that note's, and alone it is `UlpBounded` with every lane exact.
#[test]
fn recorded_notes_leave_the_class_as_it_is() {
    let strategies = ["simd.reduce.fadd.float"];
    for others in [
        vec![],
        vec![N::F16FmaDoubleRounding],
        vec![N::ReductionOrder],
        vec![N::DeviceArithmetic],
    ] {
        let without = ComparisonClass::derive(others.iter().copied(), strategies);
        let recorded = others.iter().copied().chain([N::DeviceNanEncoding]);
        assert_eq!(
            ComparisonClass::derive(recorded, strategies),
            without,
            "{others:?}"
        );
        if !others.is_empty() {
            let bounded = others.iter().copied().chain([N::DeviceDenormals]);
            assert_eq!(
                ComparisonClass::derive(bounded, strategies),
                without,
                "{others:?}"
            );
        }
    }
    assert_eq!(
        ComparisonClass::derive([N::DeviceNanEncoding], std::iter::empty()),
        ComparisonClass::Exact
    );
    assert_eq!(
        ComparisonClass::derive([N::DeviceDenormals], std::iter::empty()),
        ComparisonClass::UlpBounded(UlpTable::default())
    );
}
