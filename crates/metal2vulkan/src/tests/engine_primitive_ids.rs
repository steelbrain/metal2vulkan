//! `[[primitive_id]]` on a device that cannot declare a fragment `PrimitiveId` (neither
//! `geometryShader` nor `tessellationShader`): the fragment function reads a flat varying
//! (`IoRole::PrimitiveId`) that its pipeline's vertex function writes from its vertex index, base
//! vertex and `PushField::VerticesPerPrimitive` (`LoweringInputs::primitive_id_varying`). The
//! owned fixture `engine/primitive_ids` on `lavapipe` with both features withheld, on
//! `runtime-floor` without `tessellationShader` (below the runtime's floor), and on `lavapipe` as
//! it is, where the fragment stage declares the builtin.
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::budget::Budget;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::error::{Error, RuntimeInput};
use crate::library::{CompiledFunction, Library};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::stage_io::{IoRole, StageBuiltin, StageIo};
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{description, engine_dir, llvm_assemble, AssembleError};
use crate::pipeline::{LoweringInputs, RenderPipeline};

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("primitive_ids.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected primitive_ids.ll: {why}"),
    }
}

/// `lavapipe` without `geometryShader` and `tessellationShader` (and the features that need
/// either), drawing `colors` color attachments at once.
fn withheld(colors: u32) -> Device {
    withholding(colors, &[])
}

/// `withheld(colors)` without `more` either.
fn withholding(colors: u32, more: &[VkFeature]) -> Device {
    let mut desc = description("lavapipe").expect("lavapipe");
    for f in [
        VkFeature::GeometryShader,
        VkFeature::TessellationShader,
        VkFeature::ShaderTessellationAndGeometryPointSize,
        VkFeature::MultiviewGeometryShader,
        VkFeature::MultiviewTessellationShader,
    ]
    .iter()
    .chain(more)
    {
        desc.features.remove(f);
    }
    desc.limits.max_color_attachments = colors;
    desc.limits.max_fragment_output_attachments = colors;
    Device::from_queries(desc).expect("device")
}

fn device(stem: &str) -> Device {
    Device::from_queries(description(stem).expect("profile")).expect("device")
}

fn function(bc: &[u8], name: &str) -> FunctionDescriptor {
    FunctionDescriptor::new(
        Library::from_air(bc)
            .expect("library")
            .function(name)
            .expect("function"),
    )
}

/// The pipeline of vertex function `vertex` and fragment function `fragment` (none for `None`),
/// with `colors` `RGBA32Uint` attachments.
fn pipeline(
    bc: &[u8],
    vertex: &str,
    fragment: Option<&str>,
    colors: usize,
) -> RenderPipelineDescriptor {
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(function(bc, vertex)));
    d.fragment = fragment.map(|f| StageSource::Function(function(bc, f)));
    for slot in d.color_attachments.iter_mut().take(colors) {
        *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    }
    d
}

fn compile(dev: &Device, d: &RenderPipelineDescriptor) -> Result<RenderPipeline, Error> {
    dev.compile_render_pipeline(d, &Budget::standard())
}

fn reads_varying(io: &StageIo) -> bool {
    io.inputs.iter().any(|v| v.role == IoRole::PrimitiveId)
}

/// Whether the pipeline reads push field `field`.
fn reads_field(p: &RenderPipeline, field: PushField) -> bool {
    p.interface
        .push
        .iter()
        .flat_map(|pl| &pl.fields)
        .any(|f| f.field == field)
}

/// Whether the pipeline's vertex stage reads `PushField::VerticesPerPrimitive`.
fn reads_layout(p: &RenderPipeline) -> bool {
    reads_field(p, PushField::VerticesPerPrimitive)
}

fn standalone(dev: &Device, bc: &[u8], name: &str) -> CompiledFunction {
    dev.compile_function(
        &function(bc, name),
        &LoweringInputs::new(),
        &Budget::standard(),
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// A fragment function compiled on its own for a device with neither feature reads
/// `[[primitive_id]]` from a flat `uint` varying, declaring no `PrimitiveId`; with them it reads
/// the builtin. `runtime-floor` without `tessellationShader` has neither: the function no longer
/// needs either feature.
#[test]
fn without_either_feature_the_id_is_a_flat_varying() {
    let Some(bc) = fixture() else { return };
    let mut floor = description("runtime-floor").expect("runtime-floor");
    for f in [
        VkFeature::TessellationShader,
        VkFeature::ShaderTessellationAndGeometryPointSize,
        VkFeature::MultiviewTessellationShader,
    ] {
        floor.features.remove(&f);
    }
    let floor = Device::from_queries(floor).expect("device");
    for dev in [withheld(8), floor] {
        let f = standalone(&dev, &bc, "pi_ids");
        let io = &f.artifact().interface.io;
        let input = io
            .inputs
            .iter()
            .find(|v| v.role == IoRole::PrimitiveId)
            .expect("the varying");
        assert_eq!(input.ty.components, 1);
        assert!(!io.builtins.contains(&StageBuiltin::PrimitiveId));
        let r = &f.artifact().requirements;
        assert!(!r.features.contains(&VkFeature::GeometryShader), "{r:?}");
        assert!(
            !r.features.contains(&VkFeature::TessellationShader),
            "{r:?}"
        );
    }
    let f = standalone(&device("lavapipe"), &bc, "pi_ids");
    let io = &f.artifact().interface.io;
    assert!(io.builtins.contains(&StageBuiltin::PrimitiveId));
    assert!(!reads_varying(io));
}

/// A pipeline whose fragment function reads no primitive ID, or that has none, pays nothing: its
/// vertex function writes no varying and reads no layout.
#[test]
fn a_pipeline_that_reads_no_id_writes_none() {
    let Some(bc) = fixture() else { return };
    let dev = withheld(8);
    let p = compile(&dev, &pipeline(&bc, "pi_place", None, 0)).expect("no fragment");
    assert!(!reads_layout(&p));
    let keys = dev
        .render_pipeline_key(&pipeline(&bc, "pi_place", None, 0), &Budget::standard())
        .expect("keys");
    assert!(!keys.vertex_inputs.expect("inputs").primitive_id_varying);
}

/// Link refuses a vertex function compiled without the input behind a fragment function that
/// reads the varying: it writes none (`NeedsInput(PrimitiveId)`), and the fragment function is
/// flat at a location no stage writes otherwise.
#[test]
fn a_vertex_function_compiled_without_the_input_needs_it() {
    let Some(bc) = fixture() else { return };
    let dev = withheld(8);
    let mut d = pipeline(&bc, "pi_place", Some("pi_ids"), 1);
    d.vertex = StageSource::Compiled(standalone(&dev, &bc, "pi_place"));
    match compile(&dev, &d) {
        Err(Error::NeedsInput(RuntimeInput::PrimitiveId)) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
}

// ---- Indexed draws: the de-indexed form (VariantKey::primitive_id_indices) -------------------

/// The de-indexed form runs its vertex function once an index, so it refuses one that writes memory
/// (`NotImplemented(PrimitiveId)`), whatever it writes through: a buffer slot, a texture, or a
/// `device` pointer loaded from an argument buffer. Each compiles without the form.
#[test]
fn the_de_indexed_form_refuses_every_vertex_function_that_writes_memory() {
    use crate::error::{Feature, Unsupported};
    use crate::pipeline::testing::{compile_with, llvm_assemble_text};
    let module = |body: &str, argument: &str| {
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%Counter = type {{ ptr addrspace(1) }}

define <4 x float> @writes(i32 %vid, {body}  %x = uitofp i32 %vid to float
  %p = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i64 0
  ret <4 x float> %p
}}
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
!air.vertex = !{{!0}}
!air.version = !{{!5}}
!air.language_version = !{{!6}}
!0 = !{{ptr @writes, !1, !2}}
!1 = !{{!3}}
!2 = !{{!4, !7}}
!3 = !{{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!4 = !{{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}}
!5 = !{{i32 2, i32 8, i32 0}}
!6 = !{{!"Metal", i32 4, i32 0, i32 0}}
!7 = !{{i32 1, {argument}}}
!8 = !{{i32 0, i32 8, i32 0, !"uint", !"counter", !"air.indirect_argument", !9}}
!9 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"counter"}}
"#
        )
    };
    let shapes = [
        (
            "a buffer slot",
            module(
                "ptr addrspace(1) %b) {\n  %n = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %b, i32 1, i32 0, i32 2, i1 true)\n",
                r#"!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b""#,
            ),
        ),
        (
            "a texture",
            module(
                "ptr addrspace(1) %t) {\n  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> zeroinitializer, <4 x float> zeroinitializer, i32 0, i32 2)\n",
                r#"!"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"t""#,
            ),
        ),
        (
            "a loaded pointer",
            module(
                "ptr addrspace(2) %args) {\n  %at = getelementptr inbounds %Counter, ptr addrspace(2) %args, i64 0, i32 0\n  %b = load ptr addrspace(1), ptr addrspace(2) %at, align 8\n  %n = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %b, i32 1, i32 0, i32 2, i1 true)\n",
                r#"!"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !8, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Counter", !"air.arg_name", !"args""#,
            ),
        ),
    ];
    let dev = withheld(8);
    let p = dev.profile();
    let mut accepted = Vec::new();
    for (what, text) in shapes {
        let bc = match llvm_assemble_text(&text) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {what}: {why}"),
        };
        let mut inputs = LoweringInputs::new();
        compile_with(&bc, "writes", p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
        inputs.primitive_id_varying = true;
        inputs.primitive_id_indices = Some(crate::metal::IndexType::UInt16);
        match compile_with(&bc, "writes", p, &inputs) {
            Err(e) => assert_eq!(
                e,
                Unsupported::not_implemented(Feature::PrimitiveId).into(),
                "{what}"
            ),
            Ok(_) => accepted.push(what),
        }
    }
    assert!(
        accepted.is_empty(),
        "the form took a write through {accepted:?}"
    );
}
