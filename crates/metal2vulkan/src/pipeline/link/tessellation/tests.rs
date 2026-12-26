//! The control plan's checks: the descriptor's factor maximum, the device's generation level,
//! multiview; the control-point index type's bindings; the fragment stage's primitive id; and the
//! control stage's push range placement.

use super::*;
use crate::device::{Device, DeviceDescription};
use crate::error::Needs;
use crate::pipeline::interface::PatchDomain;
use crate::pipeline::testing::profile;

/// Committed profile `stem` with `maxTessellationGenerationLevel` edited to `level`.
fn profile_with_level(stem: &str, level: u32) -> DeviceProfile {
    let path = metal2vulkan_devtools::profiles_dir().join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile text");
    let edited = text.replace(
        "\"maxTessellationGenerationLevel\": 64",
        &format!("\"maxTessellationGenerationLevel\": {level}"),
    );
    assert_ne!(edited, text, "{stem} states the level");
    let desc = DeviceDescription::from_khronos_json(&edited, None).expect("description");
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

fn stage() -> TessellationStage {
    TessellationStage::new(PatchDomain::Triangle, 3)
}

fn descriptor(max: u32, partition: Partition) -> TessellationDescriptor {
    TessellationDescriptor {
        max_tessellation_factor: max,
        partition_mode: partition,
        ..TessellationDescriptor::default()
    }
}

/// Metal's rules for `maxTessellationFactor`: 1 to 64, a power of two for `pow2`, even for the
/// fractional partitions.
#[test]
fn the_factor_maximum_follows_metals_rules() {
    let p = profile("moltenvk-m3").expect("profile");
    let valid = |max, partition| {
        control_plan(
            Some(&descriptor(max, partition)),
            (stage(), false, false),
            1,
            &p,
        )
    };
    for (max, partition, ok) in [
        (16, Partition::Pow2, true),
        (64, Partition::Pow2, true),
        (1, Partition::Pow2, true),
        (12, Partition::Pow2, false),
        (0, Partition::Integer, false),
        (65, Partition::Integer, false),
        (13, Partition::Integer, true),
        (13, Partition::FractionalOdd, false),
        (14, Partition::FractionalOdd, true),
        (15, Partition::FractionalEven, false),
        (64, Partition::FractionalEven, true),
    ] {
        match valid(max, partition) {
            Ok(_) => assert!(ok, "{max} {partition:?}"),
            Err(Error::InvalidDescriptor(DescriptorError::MaxTessellationFactor {
                factor,
                partition_mode,
            })) => {
                assert!(!ok, "{max} {partition:?}");
                assert_eq!((factor, partition_mode), (max, partition));
            }
            Err(e) => panic!("{max} {partition:?}: {e}"),
        }
    }
    // `None` is Metal's defaults.
    let defaults = TessellationDescriptor::default();
    assert_eq!(
        control_plan(None, (stage(), false, false), 1, &p).expect("defaults"),
        control_plan(Some(&defaults), (stage(), false, false), 1, &p).expect("the defaults stated")
    );
}

/// A control-point index type goes to the control stage, which reads the indices at their pushed
/// address, and to its state.
#[test]
fn a_control_point_index_type_reaches_the_control_stage_and_its_state() {
    use crate::metal::TessellationControlPointIndexType;
    let p = profile("moltenvk-m3").expect("profile");
    let mut d = TessellationDescriptor::default();
    for ty in [
        TessellationControlPointIndexType::UInt16,
        TessellationControlPointIndexType::UInt32,
    ] {
        d.control_point_index_type = ty;
        let c = control_plan(Some(&d), (stage(), false, false), 1, &p).expect("indexed");
        assert_eq!((c.control_points, c.index_type), (3, ty));
        assert_eq!(c.state().control_point_index_type, ty);
    }
}

/// On each committed profile a control-point index type is planned beside a per-instance factor
/// step, a factor scale and both, whose words lie past the three addresses; link places the longer
/// range at 0 beside functions that push nothing, and behind one that pushes from the window's
/// start on.
#[test]
fn indexed_patches_take_instanced_and_scaled_factors() {
    use crate::lower::push::TESSELLATION_BASE;
    use crate::metal::{TessellationControlPointIndexType, TessellationFactorStepFunction as Step};
    let mut tried = 0;
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("committed profiles") {
        let p = &p;
        for (step, scale, bytes) in [
            (Step::PerPatch, false, 24),
            (Step::PerInstance, false, 28),
            (Step::PerPatchAndPerInstance, false, 28),
            (Step::PerPatch, true, 28),
            (Step::PerInstance, true, 32),
        ] {
            let what = format!("{stem}: {step:?}, scale {scale}");
            let d = TessellationDescriptor {
                factor_step_function: step,
                factor_scale_enabled: scale,
                control_point_index_type: TessellationControlPointIndexType::UInt32,
                ..TessellationDescriptor::default()
            };
            let c = control_plan(Some(&d), (stage(), false, false), 1, p)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(c.push_bytes(), (bytes, 8), "{what}");
            let at = |ranges: &[PushConstantRange]| {
                push_offset(ranges, c.push_bytes(), Feature::Tessellation, p)
            };
            assert_eq!(at(&[]).ok(), Some(0), "{what}");
            let function = PushConstantRange {
                stages: vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                offset: TESSELLATION_BASE,
                size: 20,
            };
            let behind = match bytes > TESSELLATION_BASE {
                true => (TESSELLATION_BASE + 20).next_multiple_of(8),
                false => 0,
            };
            assert_eq!(at(&[function]).ok(), Some(behind), "{what}");
        }
        tried += 1;
    }
    assert!(tried > 0, "no committed profile");
}

/// A factor maximum above the device's generation level needs the level.
#[test]
fn the_generation_level_is_refused_typed() {
    let low = profile_with_level("moltenvk-m3", 32);
    let d = descriptor(64, Partition::Pow2);
    match control_plan(Some(&d), (stage(), false, false), 1, &low) {
        Err(Error::Unsupported(u)) => assert_eq!(
            u.needs,
            Needs::AnyOf(vec![vec![Capability::Limit {
                limit: VkLimit::MaxTessellationGenerationLevel,
                required: 64,
                available: 32,
            }]])
        ),
        other => panic!("{other:?}"),
    }
    control_plan(
        Some(&descriptor(32, Partition::Pow2)),
        (stage(), false, false),
        1,
        &low,
    )
    .expect("32 fits");
}

/// A multiview pipeline with tessellation stages needs `multiviewTessellationShader`, which
/// MoltenVK's profile lacks and RADV's has.
#[test]
fn multiview_tessellation_needs_its_feature() {
    let m3 = profile("moltenvk-m3").expect("profile");
    match control_plan(None, (stage(), false, false), 2, &m3) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::VertexAmplification);
            assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::MultiviewTessellationShader
                )]])
            );
        }
        other => panic!("{other:?}"),
    }
    control_plan(None, (stage(), false, false), 1, &m3).expect("one view");
    control_plan(
        None,
        (stage(), false, false),
        2,
        &profile("amd-780m-radv").expect("profile"),
    )
    .expect("radv");
}

/// A fragment stage behind an evaluation stage reads `[[primitive_id]]` from the varying the
/// evaluation stage writes: one compiled to read Vulkan's `PrimitiveId` needs that input.
#[test]
fn a_fragment_primitive_id_builtin_needs_the_varying() {
    let mut fs = crate::pipeline::link::tests::iface(
        crate::pipeline::sym::Stage::Fragment,
        Vec::new(),
        Vec::new(),
    );
    check_fragment(Some(&fs)).expect("no primitive id");
    check_fragment(None).expect("no fragment stage");
    fs.io.builtins.push(StageBuiltin::PrimitiveId);
    assert_eq!(
        check_fragment(Some(&fs)),
        Err(Error::NeedsInput(crate::error::RuntimeInput::PrimitiveId))
    );
}

/// The control stage's push range takes the first 4-aligned gap of its size no stage's range
/// covers, within `maxPushConstantsSize`: on a device of 256 bytes (`lavapipe`) and on one of 128
/// (`runtime-floor`), Vulkan's least.
#[test]
fn the_control_push_range_takes_the_first_free_gap() {
    let range = |offset, size| PushConstantRange {
        stages: vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        offset,
        size,
    };
    for (stem, bytes) in [("lavapipe", 256), ("runtime-floor", 128)] {
        let p = profile(stem).expect("profile");
        assert_eq!(p.limits().max_push_constants_size, bytes, "{stem}");
        let control_offset = |ranges: &[PushConstantRange]| {
            push_offset(ranges, (control::PUSH_BYTES, 4), Feature::Tessellation, &p)
        };
        assert_eq!(control_offset(&[]).expect("empty"), 0);
        assert_eq!(control_offset(&[range(0, 16)]).expect("after"), 16);
        assert_eq!(
            control_offset(&[range(0, 56), range(64, 8)]).expect("after fragment"),
            72
        );
        assert_eq!(
            control_offset(&[range(0, 40), range(64, 8)]).expect("gap"),
            40
        );
        assert_eq!(
            control_offset(&[range(0, 48), range(64, 8)]).expect("too small a gap"),
            72
        );
        // A vertex window of 64 and a fragment range to `bytes - 8` leave no 24-byte gap.
        match control_offset(&[range(0, 64), range(64, bytes - 72)]) {
            Err(Error::Unsupported(u)) => assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxPushConstantsSize,
                    required: u64::from(bytes) + 16,
                    available: u64::from(bytes),
                }]]),
                "{stem}"
            ),
            other => panic!("{stem}: {other:?}"),
        }
    }
}
