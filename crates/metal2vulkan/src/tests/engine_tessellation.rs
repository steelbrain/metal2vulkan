//! Post-tessellation vertex functions as Vulkan tessellation evaluation shaders.
//!
//! The owned fixture `engine/tessellation` has a quad patch that reads its control points from
//! a buffer by `[[patch_id]]`, a triangle patch that reads `patch_control_point` fields, a
//! per-patch attribute, and `[[instance_id]]`, a control point at a computed index, and a
//! `[[point_size]]` output. Each compiles to a `TessellationEvaluation` entry with its patch domain
//! and passes L3 (`spirv-val` and requirements within the profile) on every committed profile
//! with `tessellationShader`; the artifact states the evaluation interface the pipeline's control
//! stage must meet, and every attribute it reads is pulled from its source buffer. No GPU is used.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::budget::{Budget, SPIRV_WORDS};
use crate::device::requirements::{VkFeature, VkProperty};
use crate::device::{Device, DeviceProfile};
use crate::error::{
    Capability, Cause, DescriptorError, Error, Feature, Needs, RuntimeInput, TessellationCause,
};
use crate::library::{FunctionArtifact, FunctionConstantValues, Library};
use crate::lower::stage_io::fetch::AttributeClass;
use crate::metal::{
    TessellationControlPointIndexType, TessellationFactorStepFunction, TessellationPartitionMode,
    VertexFormat, VertexStepFunction, Winding,
};
use crate::pipeline::artifact::{PrecisionNote, StageModule};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::descriptor::{
    FunctionDescriptor, RenderPipelineDescriptor, StageSource, TessellationDescriptor,
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::interface::{PatchDomain, TessellationStage};
use crate::pipeline::link::tessellation::patch_fetch_projection;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::lower_inputs::{LoweringInputs, VertexFetch, VertexFetchProjection};
use crate::pipeline::sym::{PushField, Stage};
use crate::pipeline::testing::{
    description, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text, meter, profile,
    spirv_insts,
};
use crate::spirv::testing::{check_words_valid, committed_profiles};
use crate::vk;

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("tessellation.ll"))
}

fn compile(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    proj: Option<VertexFetchProjection>,
) -> Result<Arc<FunctionArtifact>, Error> {
    let mut inputs = LoweringInputs::new();
    inputs.vertex_fetch = proj;
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        &inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// The fixture's vertex descriptor: the control points' position, uv, and color from buffer 0
/// (24-byte elements, per control point) and the tint from buffer 1 (per patch).
fn descriptor() -> VertexDescriptor {
    let mut d = VertexDescriptor::new();
    for (a, format, offset, buffer) in [
        (0, VertexFormat::Float4, 0, 0),
        (1, VertexFormat::Half2, 16, 0),
        (2, VertexFormat::UChar4, 20, 0),
        (5, VertexFormat::Float4, 0, 1),
    ] {
        d.attributes
            .insert(a, VertexAttributeDescriptor::new(format, offset, buffer));
    }
    let mut points = VertexBufferLayoutDescriptor::new(Some(24));
    points.step_function = VertexStepFunction::PerPatchControlPoint;
    let mut patches = VertexBufferLayoutDescriptor::new(Some(16));
    patches.step_function = VertexStepFunction::PerPatch;
    d.layouts.insert(0, points);
    d.layouts.insert(1, patches);
    d
}

/// The projection of every attribute of [`descriptor`].
fn projection() -> VertexFetchProjection {
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    patch_fetch_projection(Some(&descriptor()), &classes).expect("projection")
}

/// Committed profiles by stem.
type Profiles = Vec<(String, DeviceProfile)>;

/// The committed profiles with and without `tessellationShader`, and among the second
/// [`NO_TESSELLATION`]: the runtime's floor requires the feature.
fn profiles() -> (Profiles, Profiles) {
    let (with, mut without): (Profiles, Profiles) = committed_profiles()
        .expect("committed profiles")
        .into_iter()
        .partition(|(_, p)| p.fields().fragment.tessellation_shader);
    let below = device(NO_TESSELLATION).profile().clone();
    without.push((NO_TESSELLATION.to_string(), below));
    (with, without)
}

/// The runtime's floor without `tessellationShader` (and the features that need it), a device
/// below that floor, by the name [`device`] knows it by.
const NO_TESSELLATION: &str = "runtime-floor without tessellationShader";

/// The operands of every instruction of opcode `op` in `words` (after the header).
fn instructions(words: &[u32], op: crate::spv::Op) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for inst in spirv_insts(words) {
        if inst[0] & 0xffff == op as u32 {
            out.push(inst[1..].to_vec());
        }
    }
    out
}

/// The module is a `TessellationEvaluation` entry of `mode`'s domain, and each of `patch`'s
/// locations is a `Patch` input.
pub(super) fn assert_evaluation(words: &[u32], mode: crate::spv::ExecutionMode, patch: &[u32]) {
    let entries = instructions(words, crate::spv::Op::EntryPoint);
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0][0],
        crate::spv::ExecutionModel::TessellationEvaluation as u32
    );
    let modes: Vec<u32> = instructions(words, crate::spv::Op::ExecutionMode)
        .iter()
        .map(|m| m[1])
        .collect();
    assert!(modes.contains(&(mode as u32)), "{modes:?}");
    let decorations = instructions(words, crate::spv::Op::Decorate);
    for location in patch {
        let at_location = |var: u32| {
            decorations.iter().any(|d| {
                d[0] == var && d[1] == crate::spv::Decoration::Location as u32 && d[2] == *location
            })
        };
        assert!(
            decorations
                .iter()
                .any(|d| d[1] == crate::spv::Decoration::Patch as u32 && at_location(d[0])),
            "no patch input at location {location}"
        );
    }
}

/// `[[position_in_patch]]` is `TessCoord`, `[[patch_id]]` the patch input at location 0, and the
/// module needs `tessellationShader`; on a profile without it the function is refused, naming it.
#[test]
fn a_quad_patch_is_an_evaluation_shader_on_every_profile_with_tessellation() {
    let bc = fixture();
    let (with, without) = profiles();
    assert!(!with.is_empty() && !without.is_empty());
    for (stem, p) in &with {
        let a = compile(&bc, "tess_quad_buffer", p, None).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            a.interface.tessellation,
            Some(TessellationStage::new(PatchDomain::Quad, 4)),
            "{stem}"
        );
        assert_eq!(a.interface.stage, Stage::Vertex);
        assert_eq!(
            a.interface.vk_stage(),
            vk::ShaderStage::TESSELLATION_EVALUATION
        );
        assert!(a
            .requirements
            .features
            .contains(&VkFeature::TessellationShader));
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_evaluation(
            &words,
            crate::spv::ExecutionMode::Quads,
            &[TessellationStage::PATCH_INDEX_LOCATION],
        );
    }
    // Without it the device has no stage to run the function in.
    let needs = Needs::AnyOf(vec![vec![Capability::Feature(
        VkFeature::TessellationShader,
    )]]);
    for (stem, p) in &without {
        match compile(&bc, "tess_quad_buffer", p, None) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(
                    (u.feature, &u.needs),
                    (Feature::Tessellation, &needs),
                    "{stem}"
                )
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}

/// An evaluation shader has no fixed-function input, so a function that reads a patch or
/// control-point attribute needs the vertex descriptor.
#[test]
fn patch_attributes_need_the_vertex_descriptor() {
    let bc = fixture();
    let p = profile("moltenvk-m3").expect("profile");
    for entry in ["tess_triangle_points", "tess_dynamic_point"] {
        match compile(&bc, entry, &p, None) {
            Err(Error::NeedsInput(RuntimeInput::VertexDescriptor { attribute: 5 }))
                if entry == "tess_triangle_points" => {}
            Err(Error::NeedsInput(RuntimeInput::VertexDescriptor { attribute: 0 }))
                if entry == "tess_dynamic_point" => {}
            other => panic!("{entry}: {other:?}"),
        }
    }
    // An attribute the projection names fixed-function is not the evaluation shader's.
    let mut proj = projection();
    proj.attributes.insert(5, VertexFetch::FixedFunction);
    assert_eq!(
        compile(&bc, "tess_triangle_points", &p, Some(proj)).map(|_| ()),
        Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute: 5
        }))
    );
}

/// Control-point fields at `patch · N + k` of their per-control-point layout, a per-patch attribute
/// at the patch index, and `[[instance_id]]` from its patch input; a field no instruction reads
/// (`color`) is not fetched.
#[test]
fn control_points_and_patch_inputs_are_pulled() {
    let bc = fixture();
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, "tess_triangle_points", p, Some(projection()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            a.interface.tessellation,
            Some(TessellationStage::new(PatchDomain::Triangle, 3))
        );
        let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
        assert_eq!(pulled, [0, 1, 5], "{stem}");
        for buffer in [0, 1] {
            assert!(
                a.interface
                    .push
                    .fields
                    .iter()
                    .any(|f| f.field == PushField::VertexBufferStride(buffer)),
                "{stem}: the stride of buffer {buffer}"
            );
        }
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_evaluation(
            &words,
            crate::spv::ExecutionMode::Triangles,
            &[
                TessellationStage::PATCH_INDEX_LOCATION,
                TessellationStage::INSTANCE_LOCATION,
            ],
        );
        // A control point at a computed index.
        let a = compile(&bc, "tess_dynamic_point", p, Some(projection()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
        assert_eq!(pulled, [0, 2], "{stem}");
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
    }
}

/// A function that states no count of control points (the owned fixture
/// `engine/patch_control_point_open`, `[[patch(quad)]]`) has the draw's: its interface states none,
/// it reads the count and the elements the control stage hands, and its own push fields start past
/// that stage's. Made for indirect command buffers it has its command's, and the same interface.
#[test]
fn a_patch_without_a_count_has_the_draw_s() {
    const ENTRY: &str = "patch_control_point_open";
    let bc = llvm_assemble(&engine_dir().join(format!("{ENTRY}.ll")));
    let mut d = descriptor();
    d.attributes.insert(
        0,
        VertexAttributeDescriptor::new(VertexFormat::Float2, 0, 0),
    );
    d.attributes.insert(
        1,
        VertexAttributeDescriptor::new(VertexFormat::Float4, 8, 0),
    );
    let classes = BTreeMap::from([(0, AttributeClass::Float), (1, AttributeClass::Float)]);
    let projection = patch_fetch_projection(Some(&d), &classes).expect("projection");
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, ENTRY, p, Some(projection.clone()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            a.interface.tessellation,
            Some(TessellationStage::new(PatchDomain::Quad, 0)),
            "{stem}"
        );
        let (start, _) = a.interface.push.push_range.expect("pushed fields");
        let base = crate::lower::push::COMMAND_TESSELLATION_BASE;
        assert!(start >= base, "{stem}: {start}");
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_evaluation(
            &words,
            crate::spv::ExecutionMode::Quads,
            &[
                TessellationStage::CONTROL_POINT_LOCATION,
                TessellationStage::CONTROL_POINT_COUNT_LOCATION,
            ],
        );
        let mut inputs = LoweringInputs::new();
        inputs.vertex_fetch = Some(projection.clone());
        inputs.indirect_range = true;
        let commands = compile_bitcode(
            &bc,
            EntryRef::Name(ENTRY),
            &FunctionConstantValues::defaults(),
            p,
            &inputs,
            &mut meter(),
            SPIRV_WORDS,
        );
        let commands = commands.unwrap_or_else(|e| panic!("{stem}: for commands: {e}"));
        assert_eq!(
            commands.interface.tessellation, a.interface.tessellation,
            "{stem}: for commands"
        );
    }
}

/// A function that declares control points and fetches none (the owned fixture
/// `shader_programs/patch_points_unread`) pulls the patch's attributes alone: Metal's compiler writes
/// no control-point function for it.
#[test]
fn a_patch_that_fetches_no_control_point_pulls_none() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/patch_points_unread.ll"));
    let (with, _) = profiles();
    for (stem, p) in &with {
        for (entry, expected) in [
            ("patch_attribute_alone", vec![5]),
            ("patch_size_alone", vec![]),
            ("patch_input_unread", vec![]),
        ] {
            let a = compile(&bc, entry, p, Some(projection()))
                .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
            assert_eq!(pulled, expected, "{stem}: {entry}");
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// An unnormalized 8- or 16-bit integer format is converted into a control point's or a patch
/// input's `float` attribute, as into a plain vertex function's (an Apple M3 Max answers `UChar4`
/// 129, 130, 3, 132 as those four floats for each of the three): `tess_triangle_points` with its
/// `float4` position and its `float4` tint of `UChar4` and `Short2` compiles, converts and passes
/// L3 on every profile with `tessellationShader`. So does a 32-bit integer format, by its value.
#[test]
fn a_patch_input_of_a_narrow_integer_format_converts_into_a_float() {
    use crate::spv::Op;
    let bc = fixture();
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (5, AttributeClass::Float),
    ]);
    let of = |attribute: u32, format| {
        let mut d = descriptor();
        let was = d.attributes[&attribute];
        d.attributes.insert(
            attribute,
            VertexAttributeDescriptor::new(format, was.offset, was.buffer_index),
        );
        patch_fetch_projection(Some(&d), &classes)
    };
    let (with, _) = profiles();
    for attribute in [0, 5] {
        for (format, op) in [
            (VertexFormat::UChar4, Op::ConvertUToF),
            (VertexFormat::Short2, Op::ConvertSToF),
            (VertexFormat::UInt, Op::ConvertUToF),
            (VertexFormat::Int4, Op::ConvertSToF),
        ] {
            let what = format!("attribute {attribute} of {format:?}");
            let projection = of(attribute, format).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (stem, p) in &with {
                let a = compile(&bc, "tess_triangle_points", p, Some(projection.clone()))
                    .unwrap_or_else(|e| panic!("{stem}: {what}: {e}"));
                let (_, words) =
                    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {what}: {e}"));
                assert!(!instructions(&words, op).is_empty(), "{stem}: {what}");
            }
        }
    }
    // Through a linked pipeline, whose vertex input state projects the descriptor again.
    let fragments = llvm_assemble_text(FRAGMENTS);
    let mut d = tessellation_pipeline(
        &bc,
        &fragments,
        "tess_triangle_points",
        Some("tess_fragment"),
        Some(TessellationDescriptor::default()),
    );
    let narrow = [(0, VertexFormat::UChar4), (5, VertexFormat::Short2)];
    for (attribute, format) in narrow {
        let attributes = &mut d.vertex_descriptor.as_mut().expect("descriptor").attributes;
        attributes.get_mut(&attribute).expect("attribute").format = format;
    }
    for (stem, _) in &with {
        let p = (device(stem).compile_render_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let pulled = &p.vertex_input.pulled;
        for (attribute, format) in narrow {
            assert!(
                pulled
                    .iter()
                    .any(|a| (a.attribute, a.format) == (attribute, format)),
                "{stem}: attribute {attribute}"
            );
        }
        let evaluation = &p.stages[2].spirv;
        for op in [Op::ConvertUToF, Op::ConvertSToF] {
            assert!(!instructions(evaluation, op).is_empty(), "{stem}: {op:?}");
        }
    }
}

/// A control point's attribute on a layout of the `Constant` step function (rate 0) reads the
/// layout's one element, at the attribute's offset, for every control point of every patch, as
/// Metal reads it (an Apple M3 Max reads element 0 for each control point): `tess_triangle_points`
/// with the control points' `half2 uv` from buffer 2 at offset 4 compiles, pulls it with no stride
/// of buffer 2 (none is pushed or depended on), and passes L3.
#[test]
fn a_control_point_attribute_on_a_constant_layout_reads_its_one_element() {
    let bc = fixture();
    let mut d = descriptor();
    d.attributes
        .insert(1, VertexAttributeDescriptor::new(VertexFormat::Half2, 4, 2));
    let mut constant = VertexBufferLayoutDescriptor::new(Some(8));
    constant.step_function = VertexStepFunction::Constant;
    constant.step_rate = 0;
    d.layouts.insert(2, constant);
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, "tess_triangle_points", p, Some(proj.clone()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
        assert_eq!(pulled, [0, 1, 5], "{stem}");
        let strides = |buffer| {
            (a.interface.push.fields.iter())
                .any(|f| f.field == PushField::VertexBufferStride(buffer))
        };
        assert!(strides(0), "{stem}: buffer 0");
        assert!(!strides(2), "{stem}: buffer 2");
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
    }
}

/// A post-tessellation attribute whose step its input has no element for is refused by that
/// structure: `tess_triangle_points` with its control points' layout or its patch's `tint` layout
/// stepping per vertex is `AttributeStep`.
#[test]
fn a_patch_attribute_s_step_its_input_does_not_take_names_its_cause() {
    let bc = fixture();
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    let (with, _) = profiles();
    for (layout, step, rate, cause) in [
        (
            0,
            VertexStepFunction::PerVertex,
            1,
            TessellationCause::AttributeStep,
        ),
        (
            1,
            VertexStepFunction::PerVertex,
            1,
            TessellationCause::AttributeStep,
        ),
    ] {
        let mut d = descriptor();
        let l = d.layouts.get_mut(&layout).expect("layout");
        l.step_function = step;
        l.step_rate = rate;
        let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
        for (stem, p) in &with {
            match compile(&bc, "tess_triangle_points", p, Some(proj.clone())) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, u.needs, u.cause),
                    (
                        Feature::Tessellation,
                        Needs::NotImplemented,
                        Some(Cause::Tessellation(cause))
                    ),
                    "{stem}: layout {layout} {step:?} at {rate}"
                ),
                other => panic!("{stem}: layout {layout} {step:?}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// A patch attribute whose layout steps per instance reads element `base + (instance - base) /
/// rate`: `tess_triangle_points` with its patch's `tint` layout so stepping at a rate of 3 divides
/// by it and reads the base instance the control stage hands on, at a rate of 1 does neither, and
/// passes L3 at both.
#[test]
fn a_patch_attribute_steps_by_instance_at_any_rate() {
    let bc = fixture();
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    let (with, _) = profiles();
    for (stem, p) in &with {
        let divisions = [1, 3].map(|rate| {
            let mut d = descriptor();
            let l = d.layouts.get_mut(&1).expect("layout");
            l.step_function = VertexStepFunction::PerInstance;
            l.step_rate = rate;
            let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
            let a = compile(&bc, "tess_triangle_points", p, Some(proj))
                .unwrap_or_else(|e| panic!("{stem}: rate {rate}: {e}"));
            let (_, words) =
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: rate {rate}: {e}"));
            instructions(&words, crate::spv::Op::UDiv).len()
        });
        assert_eq!(divisions[1], divisions[0] + 1, "{stem}");
    }
}

/// A control point's attribute whose layout steps per patch or per instance reads the element its
/// patch's own attribute would: `tess_triangle_points` with its control points' layout so stepping
/// divides at a rate above 1 alone, and passes L3.
#[test]
fn a_control_point_attribute_steps_by_patch_and_by_instance() {
    let bc = fixture();
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    let (with, _) = profiles();
    for (stem, p) in &with {
        let divisions = [
            (VertexStepFunction::PerPatch, 1),
            (VertexStepFunction::PerInstance, 1),
            (VertexStepFunction::PerInstance, 3),
        ]
        .map(|(step, rate)| {
            let mut d = descriptor();
            let l = d.layouts.get_mut(&0).expect("layout");
            l.step_function = step;
            l.step_rate = rate;
            let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
            let a = compile(&bc, "tess_triangle_points", p, Some(proj))
                .unwrap_or_else(|e| panic!("{stem}: {step:?} at {rate}: {e}"));
            let (_, words) = link_and_validate(&a, p)
                .unwrap_or_else(|e| panic!("{stem}: {step:?} at {rate}: {e}"));
            instructions(&words, crate::spv::Op::UDiv).len()
        });
        assert_eq!(divisions[0], divisions[1], "{stem}");
        assert!(divisions[2] > divisions[1], "{stem}: {divisions:?}");
    }
}

/// A post-tessellation function's pulled decode records the notes a vertex function's and a
/// kernel's stage-in decode record, under the same rule (`fetch::decode_notes`): the per-patch
/// `float4 tint` given a `Half4` format records `PrecisionNote::DeviceNanEncoding` (Metal widens
/// a NaN to `0x7fc00000`, the device's widening need not), given `UShort4Normalized`
/// `PrecisionNote::DeviceVertexConversion` (the device's reciprocal product), and given
/// `UChar4Normalized`, whose decode is Metal's quotient, or the fixture's own `Float4` neither; the
/// control points' `half2 uv`, read as `half`, records neither.
#[test]
fn a_patch_attribute_s_decode_records_the_vertex_fetch_s_notes() {
    let bc = fixture();
    let (with, _) = profiles();
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (2, AttributeClass::Int),
        (5, AttributeClass::Float),
    ]);
    let notes = [
        PrecisionNote::DeviceNanEncoding,
        PrecisionNote::DeviceVertexConversion,
    ];
    assert!(
        !with.is_empty(),
        "a committed profile with tessellationShader"
    );
    for (stem, p) in &with {
        for (tint, want) in [
            (VertexFormat::Float4, vec![]),
            (VertexFormat::Half4, vec![PrecisionNote::DeviceNanEncoding]),
            (VertexFormat::UChar4Normalized, vec![]),
            (
                VertexFormat::UShort4Normalized,
                vec![PrecisionNote::DeviceVertexConversion],
            ),
        ] {
            let mut d = descriptor();
            d.attributes
                .insert(5, VertexAttributeDescriptor::new(tint, 0, 1));
            let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
            let a = compile(&bc, "tess_triangle_points", p, Some(proj))
                .unwrap_or_else(|e| panic!("{stem} {tint:?}: {e}"));
            let got: Vec<PrecisionNote> = notes
                .into_iter()
                .filter(|n| a.precision.contains(n))
                .collect();
            assert_eq!(got, want, "{stem}: tint of {tint:?}");
        }
    }
}

/// A control-point read is named by what its source buffers' slots are: a post-tessellation vertex
/// function reaches every buffer at its device address, so the read is
/// `tessellation.control_point.psb`, checked in the shader.
#[test]
fn a_control_point_read_is_named_by_the_memory_it_reaches() {
    let bc = fixture();
    let (with, _) = profiles();
    let mut checked = 0;
    for (stem, p) in &with {
        let reads = || {
            let mut inputs = LoweringInputs::new();
            inputs.vertex_fetch = Some(projection());
            let a = compile_bitcode(
                &bc,
                EntryRef::Name("tess_triangle_points"),
                &FunctionConstantValues::defaults(),
                p,
                &inputs,
                &mut meter(),
                SPIRV_WORDS,
            )
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
            a.strategies
                .entries
                .iter()
                .filter(|(name, _)| name.starts_with("tessellation.control_point"))
                .map(|(name, used)| (name.clone(), used.uses))
                .collect::<Vec<_>>()
        };
        match reads().as_slice() {
            [(name, uses)] if name == "tessellation.control_point.psb" && *uses > 0 => {}
            other => panic!("{stem}: {other:?}"),
        }
        checked += 1;
    }
    assert!(checked > 0);
}

/// Control points used whole (merged in a phi) fetch every field Metal does not mark unused.
/// `tess_whole_point` reads no color, but Metal marks the field used, as the struct is; its
/// attribute is fetched.
#[test]
fn a_control_point_used_whole_fetches_its_used_fields() {
    let bc = fixture();
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, "tess_whole_point", p, Some(projection()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
        assert_eq!(pulled, [0, 1, 2], "{stem}");
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
    }
}

/// A call of the entry's control-point function reads the control point's attributes from its
/// stage-in buffers, bound vertex-buffer slots, and nothing else: it reads, writes and reaches no
/// resource past the function's bound slots. The three control-point functions of
/// `engine/tessellation` (constant indices, a computed index, and calls merged in a phi) and
/// `ob3_control_point` (control points and a patch attribute from two buffers, stores to a bound
/// buffer) state no unbound read, write, storage texture or reach, as a function and as the
/// pipeline link makes of it.
#[test]
fn a_control_point_fetch_reaches_only_its_stage_in_buffers() {
    let tessellation = fixture();
    let ob3 = llvm_assemble(&engine_dir().join("ob3_control_point.ll"));
    let p = profile("lavapipe").expect("profile");
    for (bc, entry, proj) in [
        (&tessellation, "tess_triangle_points", projection()),
        (&tessellation, "tess_dynamic_point", projection()),
        (&tessellation, "tess_whole_point", projection()),
        (&ob3, "ob3_control_point", ob3_projection()),
    ] {
        let none = (false, false, false, false);
        assert_eq!(unbound_facts(bc, entry, &p, proj), none, "{entry}");
    }
}

/// `ob3_control_point`'s projection: its control-point word from buffer 0 and its patch word from
/// buffer 1.
fn ob3_projection() -> VertexFetchProjection {
    let mut d = VertexDescriptor::new();
    for (a, buffer, step) in [
        (0, 0, VertexStepFunction::PerPatchControlPoint),
        (1, 1, VertexStepFunction::PerPatch),
    ] {
        d.attributes.insert(
            a,
            VertexAttributeDescriptor::new(VertexFormat::UInt, 0, buffer),
        );
        let mut layout = VertexBufferLayoutDescriptor::new(Some(4));
        layout.step_function = step;
        d.layouts.insert(buffer, layout);
    }
    let classes = BTreeMap::from([(0, AttributeClass::Int), (1, AttributeClass::Int)]);
    patch_fetch_projection(Some(&d), &classes).expect("projection")
}

/// Entry `entry` of `bc`'s reads, writes, storage textures and any reach past its bound slots
/// (`StageInterface`), compiled on `p` under `proj`; the same facts of the pipeline link makes of
/// it are asserted equal.
fn unbound_facts(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    proj: VertexFetchProjection,
) -> (bool, bool, bool, bool) {
    let a = compile(bc, entry, p, Some(proj)).unwrap_or_else(|e| panic!("{entry}: {e}"));
    let i = &a.interface;
    let facts = (
        i.reads_unbound_resources,
        i.writes_unbound_resources,
        i.unbound_storage_textures,
        i.reaches_unbound_handles,
    );
    let linked =
        link(&[&a], &LinkInputs::standalone(), p).unwrap_or_else(|e| panic!("{entry}: {e}"));
    let i = &linked.interface;
    let pipeline = (
        i.reads_unbound_resources,
        i.writes_unbound_resources,
        i.unbound_storage_textures,
        i.reaches_unbound_handles,
    );
    assert_eq!(pipeline, facts, "{entry}: the pipeline's");
    facts
}

/// A control-point fetch adds no reach, and takes none away: `ob3_control_point` with an address
/// it loads from its bound `out` buffer (shapes derived here from the fixture's text) reaches past
/// its bound slots, as any function that takes a loaded address does, and reads or writes past
/// them as it uses that address. Its first store made through the address writes past them and
/// reads nothing past them (its load is through `out`); a load through the address added to the
/// value of its first store reads past them and writes nothing past them (each store is through
/// `out`).
#[test]
fn a_control_point_fetch_beside_a_loaded_address_stays_wide() {
    let text = std::fs::read_to_string(engine_dir().join("ob3_control_point.ll")).expect("fixture");
    let store = "  store i32 %7, ptr addrspace(1) %10, align 4, !tbaa !26, !alias.scope !30\n";
    let param = "ptr addrspace(1) noundef writeonly captures(none)";
    assert_eq!(
        (text.matches(store).count(), text.matches(param).count()),
        (1, 1),
        "the fixture changed"
    );
    let address = "  %loaded = load ptr addrspace(1), ptr addrspace(1) %4, align 8\n";
    let stored = format!("{address}  store i32 %7, ptr addrspace(1) %loaded, align 4\n");
    let read = format!(
        "{address}  %read = load i32, ptr addrspace(1) %loaded, align 4\n  \
         %sum = add i32 %7, %read\n  \
         store i32 %sum, ptr addrspace(1) %10, align 4\n"
    );
    let p = profile("lavapipe").expect("profile");
    for (name, shape, want) in [
        ("stored", stored, (false, true, false, true)),
        ("read", read, (true, false, false, true)),
    ] {
        let text =
            (text.replace(store, &shape)).replace(param, "ptr addrspace(1) noundef captures(none)");
        let bc = llvm_assemble_text(&text);
        let facts = unbound_facts(&bc, "ob3_control_point", &p, ob3_projection());
        assert_eq!(facts, want, "{name}");
    }
}

/// A field Metal marks unused (`air.arg_unused`) is zero and unfetched also when its struct is used
/// whole, so a descriptor may omit its attribute. `tess_triangle_points` with its third control
/// point's uv read through a `select` of two control points (a shape Metal's compiler does not emit
/// with the mark, derived here from the fixture's text) fetches no color.
#[test]
fn an_unused_field_of_a_control_point_used_whole_is_unfetched() {
    let text = std::fs::read_to_string(engine_dir().join("tessellation.ll")).expect("fixture");
    let ty = "{ <4 x float>, <2 x half>, <4 x i8> }";
    let read = format!("  %19 = extractvalue {ty} %14, 1\n");
    assert_eq!(text.matches(&read).count(), 1, "the fixture changed");
    let whole = format!(
        "  %cnd = icmp eq i32 %3, 7\n  %sel = select i1 %cnd, {ty} %9, {ty} %14\n  \
         %19 = extractvalue {ty} %sel, 1\n"
    );
    let bc = llvm_assemble_text(&text.replace(&read, &whole));
    let mut d = descriptor();
    d.attributes.remove(&2);
    let classes = BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (5, AttributeClass::Float),
    ]);
    let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, "tess_triangle_points", p, Some(proj.clone()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
        assert_eq!(pulled, [0, 1, 5], "{stem}");
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
    }
}

/// A control-point field its function-constant predicate removes is not declared (MSL 5.8.1.3), so
/// Metal fetches nothing for it and defines no value for its read: the read is zero and unfetched,
/// and a descriptor may omit its attribute. `tess_triangle_points` reads its third control point's
/// `uv`; the fixture's text gates that field by a predicate global holding 0 or 1. Gated off, no
/// `uv` attribute is pulled; gated on, it is pulled as without the gate.
#[test]
fn a_gated_off_control_point_field_reads_zero_unfetched() {
    let text = std::fs::read_to_string(engine_dir().join("tessellation.ll")).expect("fixture");
    let node = "!20 = !{i32 0, !\"air.patch_control_point_input\", !21, !22, !23, !24}\n";
    assert_eq!(text.matches(node).count(), 1, "the fixture changed");
    let gated = "!20 = !{i32 0, !\"air.patch_control_point_input\", !21, !22, !90, !24}\n\
                 !90 = !{!\"air.function_constant\", !91, !\"air.location_index\", i32 1, i32 1, \
                 !\"air.arg_type_name\", !\"half2\", !\"air.arg_name\", !\"uv\"}\n\
                 !91 = !{ptr addrspace(2) @has_uv, !\"bool\", !\"has_uv\"}\n";
    let first = "; Function Attrs:";
    assert!(text.contains(first), "the fixture changed");
    let (with, _) = profiles();
    for (gate, pulled) in [(0, vec![0, 5]), (1, vec![0, 1, 5])] {
        let global =
            format!("@has_uv = internal addrspace(2) global i8 {gate}, align 1\n\n{first}");
        let edited = text.replacen(first, &global, 1).replace(node, gated);
        let bc = llvm_assemble_text(&edited);
        let mut d = descriptor();
        let mut classes = BTreeMap::from([
            (0, AttributeClass::Float),
            (1, AttributeClass::Float),
            (2, AttributeClass::Int),
            (5, AttributeClass::Float),
        ]);
        if gate == 0 {
            d.attributes.remove(&1);
            classes.remove(&1);
        }
        let proj = patch_fetch_projection(Some(&d), &classes).expect("projection");
        for (stem, p) in &with {
            let a = compile(&bc, "tess_triangle_points", p, Some(proj.clone()))
                .unwrap_or_else(|e| panic!("{stem}, gate {gate}: {e}"));
            let got: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
            assert_eq!(got, pulled, "{stem}, gate {gate}");
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}, gate {gate}: {e}"));
        }
    }
}

/// A `ushort` `[[patch_id]]` or `[[instance_id]]` holds the low 16 bits of its 32-bit patch input
/// zero-extended: each load of the input is cleared past them, by `OpBitwiseAnd` with `0xffff`.
#[test]
fn ushort_patch_and_instance_indices_are_masked() {
    let bc = fixture();
    let (with, _) = profiles();
    for (stem, p) in &with {
        let a = compile(&bc, "tess_short_ids", p, None).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let decorations = instructions(&words, crate::spv::Op::Decorate);
        let constants = |value: u32| -> Vec<u32> {
            instructions(&words, crate::spv::Op::Constant)
                .iter()
                .filter(|c| c.get(2) == Some(&value))
                .map(|c| c[1])
                .collect()
        };
        let masks = constants(0xffff);
        let ands = instructions(&words, crate::spv::Op::BitwiseAnd);
        let loads = instructions(&words, crate::spv::Op::Load);
        for location in [
            TessellationStage::PATCH_INDEX_LOCATION,
            TessellationStage::INSTANCE_LOCATION,
        ] {
            let decorated = |var: u32, d: crate::spv::Decoration, value: Option<u32>| {
                decorations.iter().any(|x| {
                    x[0] == var && x[1] == d as u32 && value.is_none_or(|v| x.get(2) == Some(&v))
                })
            };
            let var = decorations
                .iter()
                .map(|d| d[0])
                .find(|&v| {
                    decorated(v, crate::spv::Decoration::Patch, None)
                        && decorated(v, crate::spv::Decoration::Location, Some(location))
                })
                .unwrap_or_else(|| panic!("{stem}: no patch input at location {location}"));
            let loaded: Vec<u32> = loads.iter().filter(|l| l[2] == var).map(|l| l[1]).collect();
            assert!(
                !loaded.is_empty(),
                "{stem}: location {location} is never loaded"
            );
            for x in loaded {
                assert!(
                    ands.iter().any(|a| {
                        (a[2] == x && masks.contains(&a[3])) || (a[3] == x && masks.contains(&a[2]))
                    }),
                    "{stem}: a load of location {location} is not cleared past 16 bits"
                );
            }
        }
    }
}

/// Link gives an evaluation stage's descriptor bindings and push constant range the evaluation
/// stage, the Vulkan stage its module is, not the vertex stage of its Metal argument tables.
#[test]
fn an_evaluation_stage_layout_names_the_evaluation_stage() {
    let bc = fixture();
    let (with, _) = profiles();
    let evaluation = vk::ShaderStage::TESSELLATION_EVALUATION.flags();
    for (stem, p) in &with {
        for (entry, proj) in [
            ("tess_quad_buffer", None),
            ("tess_triangle_points", Some(projection())),
        ] {
            let a = compile(&bc, entry, p, proj).unwrap_or_else(|e| panic!("{stem}: {e}"));
            let layout = link(&[&a], &LinkInputs::standalone(), p)
                .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"))
                .layout;
            let bindings: Vec<_> = layout.sets.iter().flat_map(|s| &s.bindings).collect();
            assert!(
                !bindings.is_empty() || !layout.push_constants.is_empty(),
                "{stem} {entry}: an empty layout"
            );
            for b in bindings {
                assert_eq!(
                    b.stages, evaluation,
                    "{stem} {entry}: binding {}",
                    b.binding
                );
            }
            for r in &layout.push_constants {
                assert_eq!(r.stages, evaluation, "{stem} {entry}: push range");
            }
        }
    }
}

/// The tessellator emits only triangles, which no point size sizes, so a `[[point_size]]` output is
/// dropped exactly: no `PointSize` builtin (which an evaluation shader writes only with
/// `shaderTessellationAndGeometryPointSize`), and a valid evaluation shader on every profile with
/// tessellation, its position still written.
#[test]
fn a_point_size_output_is_dropped() {
    let bc = fixture();
    let (with, _) = profiles();
    assert!(!with.is_empty());
    for (stem, p) in &with {
        let a = compile(&bc, "tess_point_size", p, None).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(
            a.interface.tessellation,
            Some(TessellationStage::new(PatchDomain::Quad, 4)),
            "{stem}"
        );
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_evaluation(&words, crate::spv::ExecutionMode::Quads, &[]);
        let builtins: Vec<u32> = instructions(&words, crate::spv::Op::Decorate)
            .iter()
            .filter(|d| d[1] == crate::spv::Decoration::BuiltIn as u32)
            .map(|d| d[2])
            .collect();
        assert!(
            !builtins.contains(&(crate::spv::BuiltIn::PointSize as u32)),
            "{stem}: {builtins:?}"
        );
        assert!(
            builtins.contains(&(crate::spv::BuiltIn::Position as u32)),
            "{stem}: {builtins:?}"
        );
    }
}

/// The projection pulls every attribute as its descriptor entry states it, and refuses a class
/// mismatch and a missing entry as a vertex function's projection does.
#[test]
fn the_patch_projection_pulls_every_attribute() {
    let d = descriptor();
    let proj = projection();
    for (a, attr) in &d.attributes {
        let layout = d.layouts.get(&attr.buffer_index).expect("layout");
        assert_eq!(
            proj.attributes.get(a),
            Some(&VertexFetch::pulled(attr, layout))
        );
    }
    let float_as_uint = BTreeMap::from([(0, AttributeClass::Int)]);
    assert_eq!(
        patch_fetch_projection(Some(&d), &float_as_uint),
        Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute: 0
        }))
    );
    let missing = BTreeMap::from([(9, AttributeClass::Float)]);
    assert_eq!(
        patch_fetch_projection(Some(&d), &missing),
        Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute: 9
        }))
    );
}

/// Our own fragment functions: one reading the evaluation stage's `color` varying, and one
/// reading `[[primitive_id]]` beside it.
const FRAGMENTS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @tess_fragment(<4 x float> %0) local_unnamed_addr #0 {
  ret <4 x float> %0
}

define <4 x float> @tess_fragment_primitive(<4 x float> %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = tail call fast float @air.convert.f.f32.u.i32(i32 %1)
  %4 = insertelement <4 x float> %0, float %3, i64 3
  ret <4 x float> %4
}

declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.fragment = !{!9, !14}
!air.compile_options = !{!17, !18}
!air.version = !{!19}
!air.language_version = !{!20}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @tess_fragment, !10, !12}
!10 = !{!11}
!11 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!13}
!13 = !{i32 0, !"air.fragment_input", !"user(locn0)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!14 = !{ptr @tess_fragment_primitive, !10, !15}
!15 = !{!13, !16}
!16 = !{i32 1, !"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"prim"}
!17 = !{!"air.compile.denorms_disable"}
!18 = !{!"air.compile.fast_math_enable"}
!19 = !{i32 2, i32 8, i32 0}
!20 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Committed profile `stem` as a device, or [`NO_TESSELLATION`]'s.
fn device(stem: &str) -> Device {
    let below = stem == NO_TESSELLATION;
    let file = if below { "runtime-floor" } else { stem };
    let mut desc = description(file).expect("description");
    if below {
        for f in [
            VkFeature::TessellationShader,
            VkFeature::ShaderTessellationAndGeometryPointSize,
            VkFeature::MultiviewTessellationShader,
        ] {
            desc.features.remove(&f);
        }
    }
    Device::from_queries(desc).expect("device")
}

/// A render pipeline of post-tessellation function `vertex` of the fixture, with fragment
/// function `fragment` of [`FRAGMENTS`], the fixture's vertex descriptor, and `tessellation`.
fn tessellation_pipeline(
    bc: &[u8],
    fragments: &[u8],
    vertex: &str,
    fragment: Option<&str>,
    tessellation: Option<TessellationDescriptor>,
) -> RenderPipelineDescriptor {
    let lib = Library::from_air(bc).expect("library");
    let frag = Library::from_air(fragments).expect("fragment library");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        lib.function(vertex).expect("vertex"),
    )));
    d.fragment = fragment.map(|f| {
        StageSource::Function(FunctionDescriptor::new(frag.function(f).expect("fragment")))
    });
    d.vertex_descriptor = Some(descriptor());
    d.tessellation = tessellation;
    d
}

/// The execution modes of the module `words`' entry.
fn modes(words: &[u32]) -> Vec<Vec<u32>> {
    instructions(words, crate::spv::Op::ExecutionMode)
        .into_iter()
        .map(|m| m[1..].to_vec())
        .collect()
}

/// A render pipeline of a post-tessellation vertex function links four stages (the synthesized
/// vertex and control stages, the evaluation stage, the fragment stage) into one `PATCH_LIST`
/// pipeline of one control point per patch: the control stage owns its push range, declares the
/// descriptor's modes, and every module passes L3 on every committed profile with
/// `tessellationShader`. Without it the pipeline is refused (`Unsupported{Tessellation}`).
#[test]
fn a_tessellation_pipeline_links_four_stages_on_every_profile_with_tessellation() {
    let bc = fixture();
    let fragments = llvm_assemble_text(FRAGMENTS);
    let (with, without) = profiles();
    let quad = TessellationDescriptor::default();
    let triangle = TessellationDescriptor {
        partition_mode: TessellationPartitionMode::FractionalEven,
        max_tessellation_factor: 32,
        factor_step_function: TessellationFactorStepFunction::PerPatchAndPerInstance,
        output_winding_order: Winding::CounterClockwise,
        factor_scale_enabled: true,
        ..Default::default()
    };
    let cases = [
        (
            "tess_quad_buffer",
            quad,
            PatchDomain::Quad,
            4,
            [
                crate::spv::ExecutionMode::Quads,
                crate::spv::ExecutionMode::SpacingEqual,
                crate::spv::ExecutionMode::VertexOrderCcw,
            ],
        ),
        (
            "tess_triangle_points",
            triangle,
            PatchDomain::Triangle,
            3,
            [
                crate::spv::ExecutionMode::Triangles,
                crate::spv::ExecutionMode::SpacingFractionalEven,
                crate::spv::ExecutionMode::VertexOrderCw,
            ],
        ),
    ];
    for (stem, _) in &with {
        let dev = device(stem);
        for (entry, t, domain, points, expected) in &cases {
            let d = tessellation_pipeline(&bc, &fragments, entry, Some("tess_fragment"), Some(*t));
            let p = dev
                .compile_render_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            let stages: Vec<vk::ShaderStage> = p.stages.iter().map(|m| m.stage).collect();
            assert_eq!(
                stages,
                [
                    vk::ShaderStage::VERTEX,
                    vk::ShaderStage::TESSELLATION_CONTROL,
                    vk::ShaderStage::TESSELLATION_EVALUATION,
                    vk::ShaderStage::FRAGMENT
                ],
                "{stem} {entry}"
            );
            assert_eq!(p.graphics.topology, vk::PrimitiveTopology::PATCH_LIST);
            assert!(!p
                .graphics
                .dynamic_states
                .contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
            let ts = p.graphics.tessellation.expect("tessellation state");
            assert_eq!(ts.patch_control_points, 1);
            assert_eq!((ts.domain, ts.control_points), (*domain, *points));
            assert_eq!(ts.factor_step_function, t.factor_step_function);
            assert_eq!(ts.control_point_index_type, t.control_point_index_type);
            let control = vk::ShaderStage::TESSELLATION_CONTROL.flags();
            let ranges: Vec<_> = p
                .layout
                .push_constants
                .iter()
                .filter(|r| r.stages == control)
                .map(|r| (r.offset, r.size))
                .collect();
            assert_eq!(ranges, [(ts.push_offset, 24)], "{stem} {entry}");
            for r in &p.layout.push_constants {
                assert!(
                    r.stages == control
                        || r.offset + r.size <= ts.push_offset
                        || r.offset >= ts.push_offset + 24,
                    "{stem} {entry}: {r:?} overlaps the control range"
                );
            }
            let control_modes = modes(&p.stages[1].spirv);
            for mode in expected {
                assert!(
                    control_modes.contains(&vec![*mode as u32]),
                    "{stem} {entry}: {mode:?} in {control_modes:?}"
                );
            }
            assert!(
                control_modes.contains(&vec![crate::spv::ExecutionMode::OutputVertices as u32, 1])
            );
            // The readings no Metal observation settles are noted on the evaluation stage alone:
            // the winding and the factors' edge cases always, the scale and the per-instance step
            // where the descriptor asks for them, and the device's triangle order where its
            // tessellator is not Apple's.
            let tessellation_notes = |m: &StageModule| -> Vec<PrecisionNote> {
                let ours = [
                    PrecisionNote::TessellationWinding,
                    PrecisionNote::TessellationFactorEdgeCases,
                    PrecisionNote::TessellationFactorScale,
                    PrecisionNote::TessellationFactorInstance,
                    PrecisionNote::TessellationFractionalSpacing,
                    PrecisionNote::TessellationTriangleOrder,
                ];
                m.precision_notes
                    .iter()
                    .filter(|n| ours.contains(n))
                    .copied()
                    .collect()
            };
            let mut notes = vec![
                PrecisionNote::TessellationWinding,
                PrecisionNote::TessellationFactorEdgeCases,
            ];
            if t.factor_scale_enabled {
                notes.push(PrecisionNote::TessellationFactorScale);
            }
            if matches!(
                t.factor_step_function,
                TessellationFactorStepFunction::PerInstance
                    | TessellationFactorStepFunction::PerPatchAndPerInstance
            ) {
                notes.push(PrecisionNote::TessellationFactorInstance);
            }
            if matches!(
                t.partition_mode,
                TessellationPartitionMode::FractionalOdd
                    | TessellationPartitionMode::FractionalEven
            ) {
                notes.push(PrecisionNote::TessellationFractionalSpacing);
            }
            notes.push(PrecisionNote::TessellationTriangleOrder);
            notes.sort_unstable();
            assert_eq!(tessellation_notes(&p.stages[2]), notes, "{stem} {entry}");
            for i in [0, 1, 3] {
                assert_eq!(tessellation_notes(&p.stages[i]), [], "{stem} {entry} {i}");
            }
            for m in &p.stages {
                check_words_valid(&m.spirv, &p.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{stem} {entry} {:?}: L3: {e}", m.stage));
            }
        }
    }
    // Without it the pipeline is refused.
    for (stem, _) in &without {
        let dev = device(stem);
        for (entry, t, ..) in &cases {
            let d = tessellation_pipeline(&bc, &fragments, entry, Some("tess_fragment"), Some(*t));
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::Tessellation, "{stem} {entry}")
                }
                other => panic!("{stem} {entry}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// What the control stage does not implement or the device lacks is a typed refusal: a factor
/// maximum Metal rejects, and multiview tessellation without `multiviewTessellationShader`
/// (MoltenVK's profile; RADV's has it and the pipeline requires it).
#[test]
fn what_the_control_stage_cannot_do_is_refused_typed() {
    let bc = fixture();
    let fragments = llvm_assemble_text(FRAGMENTS);
    let dev = device("moltenvk-m3");
    let budget = Budget::standard();
    let compile = |d: &RenderPipelineDescriptor| dev.compile_render_pipeline(d, &budget);
    let t = TessellationDescriptor {
        max_tessellation_factor: 24,
        ..Default::default()
    };
    match compile(&tessellation_pipeline(
        &bc,
        &fragments,
        "tess_quad_buffer",
        None,
        Some(t),
    )) {
        Err(Error::InvalidDescriptor(DescriptorError::MaxTessellationFactor {
            factor: 24,
            partition_mode: TessellationPartitionMode::Pow2,
        })) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    let mut d = tessellation_pipeline(&bc, &fragments, "tess_quad_buffer", None, None);
    d.max_vertex_amplification_count = 2;
    match compile(&d) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::VertexAmplification);
            assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::MultiviewTessellationShader
                )]])
            );
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    let radv = device("amd-780m-radv");
    let p = radv
        .compile_render_pipeline(&d, &budget)
        .expect("radv has multiview tessellation");
    assert!(p
        .requirements
        .features
        .contains(&VkFeature::MultiviewTessellationShader));
    for m in &p.stages {
        check_words_valid(&m.spirv, &p.requirements, radv.profile())
            .unwrap_or_else(|e| panic!("{:?}: L3: {e}", m.stage));
    }
}

/// A fragment function's `[[primitive_id]]` behind a post-tessellation function is the flat
/// varying the evaluation stage writes from its patch-position input, the patch's position, which
/// Metal's is with or without a patch index buffer, on MoltenVK's profile and RADV's, which both
/// declare a fragment `PrimitiveId`: the evaluation stage reads the patch input at
/// `TessellationStage::PATCH_POSITION_LOCATION`, the fragment stage reads one flat input and no
/// `PrimitiveId`, and every module passes L3.
#[test]
fn a_fragment_primitive_id_behind_tessellation_is_the_patch_position_varying() {
    let bc = fixture();
    let fragments = llvm_assemble_text(FRAGMENTS);
    let budget = Budget::standard();
    let d = tessellation_pipeline(
        &bc,
        &fragments,
        "tess_quad_buffer",
        Some("tess_fragment_primitive"),
        None,
    );
    for stem in ["moltenvk-m3", "amd-780m-radv"] {
        let dev = device(stem);
        let p =
            (dev.compile_render_pipeline(&d, &budget)).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let module = |stage: vk::ShaderStage| {
            let m = p.stages.iter().find(|m| m.stage == stage);
            m.unwrap_or_else(|| panic!("{stem}: no {stage:?} stage"))
        };
        for m in &p.stages {
            check_words_valid(&m.spirv, &p.requirements, dev.profile())
                .unwrap_or_else(|e| panic!("{stem} {:?}: L3: {e}", m.stage));
        }
        let flat = |words: &[u32]| {
            instructions(words, crate::spv::Op::Decorate)
                .iter()
                .filter(|d| d[1] == crate::spv::Decoration::Flat as u32)
                .count()
        };
        let builtin = |words: &[u32], b: crate::spv::BuiltIn| {
            instructions(words, crate::spv::Op::Decorate)
                .iter()
                .any(|d| {
                    d[1] == crate::spv::Decoration::BuiltIn as u32 && d.get(2) == Some(&(b as u32))
                })
        };
        let evaluation = &module(vk::ShaderStage::TESSELLATION_EVALUATION).spirv;
        assert_evaluation(
            evaluation,
            crate::spv::ExecutionMode::Quads,
            &[TessellationStage::PATCH_POSITION_LOCATION],
        );
        let fragment = &module(vk::ShaderStage::FRAGMENT).spirv;
        assert_eq!(
            flat(fragment),
            1,
            "{stem}: the fragment stage's flat inputs"
        );
        assert!(
            !builtin(fragment, crate::spv::BuiltIn::PrimitiveId),
            "{stem}: the fragment stage reads Vulkan's PrimitiveId"
        );
    }
}

/// A post-tessellation vertex function's compile key and lowering inputs are the same for every
/// tessellation state: the state is its pipeline's control stage's, not the function's.
#[test]
fn the_tessellation_state_keys_no_vertex_function() {
    let bc = fixture();
    let fragments = llvm_assemble_text(FRAGMENTS);
    let other = TessellationDescriptor {
        partition_mode: TessellationPartitionMode::FractionalOdd,
        max_tessellation_factor: 32,
        output_winding_order: Winding::CounterClockwise,
        ..Default::default()
    };
    let budget = Budget::standard();
    let (with, _) = profiles();
    let keys = |dev: &Device, t: Option<TessellationDescriptor>| {
        let d = tessellation_pipeline(&bc, &fragments, "tess_quad_buffer", None, t);
        let k = dev.render_pipeline_key(&d, &budget).expect("keys");
        (k.vertex, k.vertex_inputs.expect("inputs"))
    };
    for (stem, _) in &with {
        let dev = device(stem);
        let none = keys(&dev, None);
        for t in [TessellationDescriptor::default(), other] {
            assert_eq!(keys(&dev, Some(t)), none, "{stem}");
        }
    }
}

/// Under the identity domains (`Device::from_queries`' profile), a tessellation pipeline's control
/// stage reads the factors and the indices through their addresses: the layout binds nothing, the
/// interface states `PushField::TessellationFactorAddress`, `PushField::PatchIndexAddress` 16
/// bytes past it and, under a control-point index type, `PushField::ControlPointIndexAddress` 8
/// bytes past it, as a vertex-stage placement at the tessellation state's push offset (0, below
/// the post-tessellation function's window, which starts at `push::TESSELLATION_BASE`), the
/// evaluation stage reaches its pulled buffers through their pushed addresses with their strides,
/// and every module passes L3, on each committed profile with `tessellationShader`,
/// `bufferDeviceAddress` and `shaderInt64`. The stream's state (`fractionalOdd`, maximum 64, per
/// patch, counter-clockwise), Metal's defaults and the stream's state under a `UInt16` or a
/// `UInt32` control-point index type compile. Beside a per-instance factor step or an enabled
/// factor scale the index type's control stage pushes 28 bytes, behind the functions' own, whose
/// windows are as they were.
#[test]
fn under_the_identity_domains_the_control_stage_reads_the_factors_by_address() {
    use crate::pipeline::interface::PushLoc;
    use crate::pipeline::sym::{SlotClass, SlotRef};
    let bc = fixture();
    let fragments = llvm_assemble_text(FRAGMENTS);
    let streamed = TessellationDescriptor {
        partition_mode: TessellationPartitionMode::FractionalOdd,
        max_tessellation_factor: 64,
        factor_step_function: TessellationFactorStepFunction::PerPatch,
        output_winding_order: Winding::CounterClockwise,
        ..Default::default()
    };
    let indexed = TessellationDescriptor {
        control_point_index_type: TessellationControlPointIndexType::UInt16,
        ..streamed
    };
    let wide = TessellationDescriptor {
        control_point_index_type: TessellationControlPointIndexType::UInt32,
        ..streamed
    };
    let mut tried = 0;
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let enabled = &p.fields().enabled.features;
        if !p.fields().fragment.tessellation_shader
            || !enabled.contains(&VkFeature::BufferDeviceAddress)
            || !enabled.contains(&VkFeature::ShaderInt64)
        {
            continue;
        }
        let desc = description(&stem).unwrap_or_else(|e| panic!("{e}"));
        let dev = Device::from_queries(desc).unwrap_or_else(|e| panic!("{stem}: {e}"));
        tried += 1;
        for t in [streamed, TessellationDescriptor::default(), indexed, wide] {
            let d = tessellation_pipeline(
                &bc,
                &fragments,
                "tess_triangle_points",
                Some("tess_fragment"),
                Some(t),
            );
            let p = (dev.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem} {t:?}: {e}"));
            assert!(
                p.layout.sets.iter().all(|s| s.bindings.is_empty()),
                "{stem}: no descriptor"
            );
            let ts = p.graphics.tessellation.expect("tessellation state");
            assert_eq!(ts.push_offset % 8, 0, "{stem}");
            let control: Vec<_> = (p.interface.push.iter())
                .filter(|pl| {
                    (pl.fields.iter()).any(|f| f.field == PushField::TessellationFactorAddress)
                })
                .collect();
            let [control] = control.as_slice() else {
                panic!("{stem}: one placement of the factors' address: {control:?}");
            };
            assert_eq!(control.stage, Stage::Vertex, "{stem}");
            assert_eq!(control.push_range, Some((ts.push_offset, 24)), "{stem}");
            let fields: Vec<_> = control.fields.iter().map(|f| (f.field, f.loc)).collect();
            let at = |offset| PushLoc::Push {
                offset: ts.push_offset + offset,
            };
            let mut want = vec![(PushField::TessellationFactorAddress, at(0))];
            if t.control_point_index_type != TessellationControlPointIndexType::None {
                want.push((PushField::ControlPointIndexAddress, at(8)));
            }
            want.push((PushField::PatchIndexAddress, at(16)));
            assert_eq!(fields, want, "{stem} {t:?}");
            let vertex = &p.interface.push[0];
            assert_eq!(ts.push_offset, 0, "{stem}: below the functions' fields");
            let base = crate::lower::push::TESSELLATION_BASE;
            assert!(
                (vertex.push_range).is_none_or(|(offset, _)| offset >= base),
                "{stem}: the vertex function's fields from {base}: {:?}",
                vertex.push_range
            );
            let slot = |index| SlotRef {
                stage: Stage::Vertex,
                class: SlotClass::Buffer,
                index,
            };
            let pushed: Vec<PushField> = vertex.fields.iter().map(|f| f.field).collect();
            for field in [
                PushField::SlotGuestBase(slot(0)),
                PushField::SlotGuestBase(slot(1)),
                PushField::VertexBufferStride(0),
                PushField::VertexBufferStride(1),
            ] {
                assert!(pushed.contains(&field), "{stem}: {field:?} in {pushed:?}");
            }
            assert!(
                !(pushed.iter()).any(|f| matches!(f, PushField::SlotBindOffset(_))),
                "{stem}: {pushed:?}"
            );
            for m in &p.stages {
                check_words_valid(&m.spirv, &p.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{stem} {:?}: L3: {e}", m.stage));
            }
        }
        let stepped = TessellationDescriptor {
            factor_step_function: TessellationFactorStepFunction::PerInstance,
            ..wide
        };
        let scaled = TessellationDescriptor {
            factor_scale_enabled: true,
            ..wide
        };
        for (t, field) in [
            (stepped, PushField::TessellationFactorInstanceStride),
            (scaled, PushField::TessellationFactorScale),
        ] {
            let d = tessellation_pipeline(
                &bc,
                &fragments,
                "tess_triangle_points",
                Some("tess_fragment"),
                Some(t),
            );
            let p = (dev.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem} {t:?}: {e}"));
            let ts = p.graphics.tessellation.expect("tessellation state");
            let functions: Vec<_> = (p.interface.push.iter())
                .filter(|pl| !pl.fields.iter().any(|f| f.field == field))
                .filter_map(|pl| pl.push_range)
                .collect();
            let end = functions.iter().map(|(at, size)| at + size).max();
            let end = end.expect("the vertex function pushes its buffers");
            assert_eq!(ts.push_offset, end.next_multiple_of(8), "{stem} {t:?}");
            let control = (p.interface.push.iter())
                .find(|pl| pl.fields.iter().any(|f| f.field == field))
                .unwrap_or_else(|| panic!("{stem} {t:?}: no {field:?}"));
            assert_eq!(control.push_range, Some((ts.push_offset, 28)), "{stem}");
            for m in &p.stages {
                check_words_valid(&m.spirv, &p.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{stem} {:?}: L3: {e}", m.stage));
            }
        }
    }
    assert!(
        tried > 0,
        "a committed profile has the identity domains' features"
    );
}

/// A post-tessellation vertex function runs a SIMD-group function (`simd_sum`) and a quad-group one
/// (`quad_shuffle`) in the subgroups of the tessellation evaluation stage, under the vertex
/// function's note, and is refused where `subgroupSupportedStages` does not list that stage,
/// naming it: what the device lists for the vertex stage decides nothing. The two profiles are the
/// Iris Xe (RPL-P) description with subgroups in every stage it lists but the tessellation
/// evaluation stage, and in every one but the vertex stage. On both, the same body without the call
/// compiles; the vertex function of `rvc_simd_vertex` compiles on the first and is refused on the
/// second, naming the vertex stage, so the two vertex stages differ.
#[test]
fn post_tessellation_simdgroup_functions_run_in_the_evaluation_stages_subgroups() {
    let patches = llvm_assemble_text(SIMD_PATCHES);
    let vertex = llvm_assemble(&engine_dir().join("rvc_simd_vertex.ll"));
    let vertex_subgroups = without_subgroups_in(vk::ShaderStageFlags::TESSELLATION_EVALUATION);
    let evaluation_subgroups = without_subgroups_in(vk::ShaderStageFlags::VERTEX);
    let simd = "simd_functions_in_a_vertex_function";
    let lacks = |entry: &str, answer: Result<Arc<FunctionArtifact>, Error>, stage| match answer {
        Err(Error::Unsupported(u)) => {
            let needs = Needs::AnyOf(vec![vec![Capability::Property(stage)]]);
            assert_eq!((u.needs, u.cause), (needs, None), "{entry}");
        }
        other => panic!("{entry}: {:?}", other.map(|_| ())),
    };
    compile(&vertex, simd, &vertex_subgroups, None).expect("vertex subgroups");
    let refused = compile(&vertex, simd, &evaluation_subgroups, None);
    lacks(simd, refused, VkProperty::SubgroupStage(Stage::Vertex));
    for p in [&vertex_subgroups, &evaluation_subgroups] {
        compile(&patches, "patch_plain", p, None).expect("patch_plain");
    }
    for entry in ["patch_simd_sum", "patch_quad_shuffle"] {
        let refused = compile(&patches, entry, &vertex_subgroups, None);
        lacks(entry, refused, VkProperty::SubgroupEvaluationStage);
        let a = compile(&patches, entry, &evaluation_subgroups, None)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let note = PrecisionNote::VertexSimdgroupGrouping;
        assert!(a.precision.contains(&note), "{entry}: the note");
        let needs = &a.requirements.properties;
        assert!(
            needs.contains(&VkProperty::SubgroupEvaluationStage)
                && !needs.contains(&VkProperty::SubgroupStage(Stage::Vertex)),
            "{entry}: {needs:?}"
        );
        link_and_validate(&a, &evaluation_subgroups).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
    }
}

/// The Iris Xe (RPL-P) description, whose subgroups are in every graphics and compute stage, with
/// `stage` taken out of `subgroupSupportedStages`.
fn without_subgroups_in(stage: vk::ShaderStageFlags) -> DeviceProfile {
    let mut desc = description("intel-irisxe-rplp-anv").expect("description");
    let all = desc.subgroup.supported_stages;
    assert!(
        all.contains(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::TESSELLATION_EVALUATION)
    );
    desc.subgroup.supported_stages = all.difference(stage);
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// Our own post-tessellation vertex functions over a quad patch, each storing one value of its
/// `[[position_in_patch]]`'s u: `simd_sum(u)`, `quad_shuffle(u, 1)`, and u itself.
const SIMD_PATCHES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @patch_simd_sum(<2 x float> noundef %0, ptr addrspace(1) noundef "air-buffer-no-alias" %1) local_unnamed_addr #0 {
  %3 = extractelement <2 x float> %0, i64 0
  %4 = tail call float @air.simd_sum.f32(float %3) #2
  store float %4, ptr addrspace(1) %1, align 4
  ret void
}

define void @patch_quad_shuffle(<2 x float> noundef %0, ptr addrspace(1) noundef "air-buffer-no-alias" %1) local_unnamed_addr #0 {
  %3 = extractelement <2 x float> %0, i64 0
  %4 = tail call float @air.quad_shuffle.f32(float %3, i16 1) #2
  store float %4, ptr addrspace(1) %1, align 4
  ret void
}

define void @patch_plain(<2 x float> noundef %0, ptr addrspace(1) noundef "air-buffer-no-alias" %1) local_unnamed_addr #0 {
  %3 = extractelement <2 x float> %0, i64 0
  store float %3, ptr addrspace(1) %1, align 4
  ret void
}

declare float @air.simd_sum.f32(float) local_unnamed_addr #1

declare float @air.quad_shuffle.f32(float, i16) local_unnamed_addr #1

attributes #0 = { convergent mustprogress nounwind willreturn }
attributes #1 = { convergent mustprogress nounwind willreturn }
attributes #2 = { convergent nounwind willreturn }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.vertex = !{!9, !15, !16}
!air.compile_options = !{!17, !18}
!air.version = !{!19}
!air.language_version = !{!20}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @patch_simd_sum, !10, !11, !14}
!10 = !{}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.position_in_patch", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!14 = !{!"air.patch", !"quad", !"air.patch_control_point", i32 4}
!15 = !{ptr @patch_quad_shuffle, !10, !11, !14}
!16 = !{ptr @patch_plain, !10, !11, !14}
!17 = !{!"air.compile.denorms_disable"}
!18 = !{!"air.compile.fast_math_enable"}
!19 = !{i32 2, i32 8, i32 0}
!20 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
