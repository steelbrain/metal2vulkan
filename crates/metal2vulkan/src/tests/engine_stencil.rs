//! A fragment function's `[[stencil]]` output end to end: the direct `FragStencilRefEXT` where the
//! device has stencil export, and elsewhere a value at a color location that is none of Metal's
//! (`RuntimeFact::StencilValues`): no stencil reference, each face's word
//! (`PushField::StencilFaces`), the location each pipeline gives it, and, of a function that writes
//! nothing else, the static note `PrecisionNote::StencilOutputOverlap`; and the refusals naming the
//! extension: a pipeline made for indirect command buffers, and one whose colors leave no location.
//! The public fixture `fragment_depth_stencil` returns a depth and a stencil; the engine fixture
//! `stx_stencil` and `stx_stencil_ms` hold a stencil alone, one beside memory writes, and one beside
//! a color. No GPU is used.

use crate::budget::Budget;
use crate::device::requirements::VkExtension;
use crate::device::Device;
use crate::error::{Capability, Error, Feature, Needs};
use crate::library::{FunctionArtifact, Library};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::{CoverageLoop, IoNumeric, IoRole, StageBuiltin};
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, compile_with, description, engine_dir, fixtures_dir, link_and_validate, llvm_assemble,
    llvm_assemble_text,
};
use crate::pipeline::{PrecisionNote, RuntimeDependency};
use crate::spirv::testing::committed_profiles;

const ENTRY: &str = "fragment_depth_stencil";

fn stencil_fixture() -> Vec<u8> {
    llvm_assemble(&fixtures_dir().join("fragment_depth_stencil.ll"))
}

/// The refusal of a stencil output on a device without stencil export.
fn needs_export() -> (Feature, Needs) {
    (
        Feature::StencilExport,
        Needs::AnyOf(vec![vec![Capability::Extension(
            VkExtension::ExtShaderStencilExport,
        )]]),
    )
}

/// Whether `result` is the refusal naming the extension.
fn refused<T>(result: Result<T, Error>, what: &str) {
    match result {
        Err(Error::Unsupported(u)) => assert_eq!((u.feature, u.needs), needs_export(), "{what}"),
        Err(other) => panic!("{what}: {other}"),
        Ok(_) => panic!("{what}: not refused"),
    }
}

/// The stencil output at color location `color`: no stencil reference stored, the fact stated, four
/// `float`s there of the value's own role, each face's word pushed and the face read; and the note
/// of a draw that may be drawn again where the function writes nothing else (`alone`).
fn assert_at(a: &FunctionArtifact, (color, alone): (u32, bool), what: &str) {
    let io = &a.interface.io;
    assert!(
        !io.builtins.contains(&StageBuiltin::StencilRef),
        "{what}: {:?}",
        io.builtins
    );
    assert!(
        a.facts.contains(&RuntimeFact::StencilValues { color }),
        "{what}: {:?}",
        a.facts
    );
    assert_eq!(io.stencil_color(), Some(color), "{what}");
    let value = (io.outputs.iter())
        .find(|o| o.role == IoRole::StencilValue { attachment: color })
        .expect("the value's output");
    assert_eq!(
        (value.ty.numeric, value.ty.components),
        (IoNumeric::Float, 4),
        "{what}"
    );
    assert!(io.builtins.contains(&StageBuiltin::FrontFacing), "{what}");
    let pushed = (a.interface.push.fields.iter()).any(|f| f.field == PushField::StencilFaces);
    assert!(pushed, "{what}: {:?}", a.interface.push);
    assert_eq!(
        a.precision.contains(&PrecisionNote::StencilOutputOverlap),
        alone,
        "{what}: {:?}",
        a.precision
    );
}

/// On every committed profile the output is the direct `FragStencilRefEXT` where the device has
/// stencil export, and a value at a color location elsewhere, the module passing L3 in both forms.
#[test]
fn the_stencil_output_takes_the_extension_or_a_color_location() {
    let bc = stencil_fixture();
    // [exported, at a color location]
    let mut forms = [0usize; 2];
    for (stem, p) in committed_profiles().expect("profiles") {
        let a = compile(&bc, ENTRY, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        if p.fields().fragment.stencil_export {
            forms[0] += 1;
            assert!(
                a.interface.io.builtins.contains(&StageBuiltin::StencilRef),
                "{stem}: {:?}",
                a.interface.io.builtins
            );
            assert_eq!(a.interface.io.stencil_color(), None, "{stem}");
            assert!(
                !a.precision.contains(&PrecisionNote::StencilOutputOverlap),
                "{stem}"
            );
        } else {
            forms[1] += 1;
            assert_at(&a, (1, true), &stem);
        }
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
    }
    // The committed profiles cover each kind of device.
    assert!(forms.iter().all(|&n| n > 0), "{forms:?}");
}

/// The device of committed profile `stem` under `policy`.
fn device(stem: &str) -> Device {
    let desc = description(stem).expect("description");
    Device::from_queries(desc).expect("device")
}

fn function(bc: &[u8], name: &str) -> StageSource {
    StageSource::Function(FunctionDescriptor::new(
        Library::from_air(bc)
            .expect("library")
            .function(name)
            .expect("function"),
    ))
}

/// A render pipeline of `stage_io_vertex_position` and the fixture's fragment, on a device without
/// stencil export (`nvidia-rtx50-linux`), under the runtime's identity domains and the resident
/// tables, with a combined depth/stencil attachment and without one, at one sample and at four:
/// made, its fragment stage depending on `StencilValues` at the first color location past 0 and
/// noting the overlap; and refused naming the extension where it is made for indirect command
/// buffers.
#[test]
fn a_render_pipeline_without_stencil_export_takes_the_output_at_a_color() {
    let (io, stencil) = (
        llvm_assemble(&engine_dir().join("stage_io.ll")),
        stencil_fixture(),
    );
    {
        let dev = device("nvidia-rtx50-linux");
        assert!(!dev.profile().fields().fragment.stencil_export);
        for attached in [true, false] {
            for samples in [1, 4] {
                let mut d =
                    RenderPipelineDescriptor::new(function(&io, "stage_io_vertex_position"));
                d.fragment = Some(function(&stencil, ENTRY));
                if attached {
                    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
                    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
                }
                d.raster_sample_count = samples;
                let what = format!("attached {attached}, {samples} samples");
                let pipeline = dev
                    .compile_render_pipeline(&d, &Budget::standard())
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let fact = RuntimeDependency::new(RuntimeFact::StencilValues { color: 1 });
                assert!(pipeline.dependencies.contains(&fact), "{what}");
                let notes = &pipeline.stages[1].precision_notes;
                assert!(
                    notes.contains(&PrecisionNote::StencilOutputOverlap),
                    "{what}"
                );
                d.support_indirect_command_buffers = true;
                refused(
                    dev.compile_render_pipeline(&d, &Budget::standard()),
                    &format!("{what}, made for indirect command buffers"),
                );
            }
        }
    }
}

/// A render pipeline of `stage_io_vertex_position` and `stx_stencil_ms_color`, which writes a color
/// beside its stencil, on the same device, at one sample and at four: made, with an `R8_UNORM`
/// attachment at the location its fragment stage names: the first past its colors, 1 at the least,
/// and in the first gap past 0 where they reach the eighth. Refused naming the extension with eight
/// colors, and where it is made for indirect command buffers.
#[test]
fn a_function_that_writes_a_color_gives_its_stencil_a_color_location() {
    let (io, ms) = (
        llvm_assemble(&engine_dir().join("stage_io.ll")),
        llvm_assemble(&engine_dir().join("stx_stencil_ms.ll")),
    );
    let dev = device("nvidia-rtx50-linux");
    let described = |samples: u32, at: &[usize]| {
        let mut d = RenderPipelineDescriptor::new(function(&io, "stage_io_vertex_position"));
        d.fragment = Some(function(&ms, "stx_stencil_ms_color"));
        d.stencil_format = Some(PixelFormat::Stencil8);
        d.raster_sample_count = samples;
        for &index in at {
            let format = PixelFormat::R32Uint;
            d.color_attachments[index] = Some(ColorAttachmentDescriptor::new(format));
        }
        d
    };
    let made = |d: &RenderPipelineDescriptor| dev.compile_render_pipeline(d, &Budget::standard());
    let places: [(&[usize], u32); 4] = [
        (&[0], 1),
        (&[0, 2], 3),
        (&[0, 1, 2, 3, 4, 5, 6], 7),
        (&[0, 1, 2, 4, 5, 6, 7], 3),
    ];
    for samples in [1, 4] {
        for (at, color) in places {
            let mut d = described(samples, at);
            let what = format!("{samples} samples, colors {at:?}");
            let pipeline = made(&d).unwrap_or_else(|e| panic!("{what}: {e}"));
            let fact = RuntimeDependency::new(RuntimeFact::StencilValues { color });
            assert!(pipeline.dependencies.contains(&fact), "{what}");
            let states = &pipeline.graphics.color_attachments;
            let state = states[color as usize].expect("the values' attachment");
            assert_eq!(state.format, crate::vk::Format::R8_UNORM, "{what}");
            assert_eq!(
                state.write_mask,
                crate::vk::ColorComponentFlags::R,
                "{what}"
            );
            let blend = state.blend.expect("a blend by the output's alpha");
            assert_eq!(
                (blend.src_color, blend.dst_color, blend.color_op),
                (
                    crate::vk::BlendFactor::SRC_ALPHA,
                    crate::vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                    crate::vk::BlendOp::ADD
                ),
                "{what}"
            );
            let present = states.iter().flatten().count();
            assert_eq!(present, at.len() + 1, "{what}");
            d.support_indirect_command_buffers = true;
            refused(
                made(&d),
                &format!("{what}, made for indirect command buffers"),
            );
        }
    }
    let full = described(1, &[0, 1, 2, 3, 4, 5, 6, 7]);
    refused(made(&full), "eight colors");
}

/// Beside eight color attachments, a function that writes its stencil alone takes the last one's
/// place: the other seven keep their formats, written by nothing and blending nothing, and every
/// fewer leaves it a location of its own.
#[test]
fn a_stencil_alone_takes_the_eighth_colors_place() {
    let stx = llvm_assemble(&engine_dir().join("stx_stencil.ll"));
    let io = llvm_assemble(&engine_dir().join("stage_io.ll"));
    let dev = device("nvidia-rtx50-linux");
    let mut d = RenderPipelineDescriptor::new(function(&io, "stage_io_vertex_position"));
    d.fragment = Some(function(&stx, "stx_stencil_by_pixel"));
    d.stencil_format = Some(PixelFormat::Stencil8);
    for at in 0..8 {
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.blending_enabled = true;
        d.color_attachments[at] = Some(color);
        let pipeline = (dev.compile_render_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{} colors: {e}", at + 1));
        let taken = (at + 1).min(7);
        let fact = RuntimeFact::StencilValues {
            color: taken as u32,
        };
        let fact = RuntimeDependency::new(fact);
        assert!(pipeline.dependencies.contains(&fact), "{} colors", at + 1);
        let states = &pipeline.graphics.color_attachments;
        assert_eq!(states.len(), taken + 1, "{} colors", at + 1);
        for (index, state) in states.iter().enumerate() {
            let state = state.expect("an attachment");
            let own = index != taken;
            let format = match own {
                true => crate::vk::Format::R8G8B8A8_UNORM,
                false => crate::vk::Format::R8_UNORM,
            };
            assert_eq!(state.format, format, "{index} of {}", at + 1);
            assert_eq!(state.write_mask.is_empty(), own, "{index} of {}", at + 1);
            assert_eq!(state.blend.is_none(), own, "{index} of {}", at + 1);
        }
    }
}

/// A function that adds one to a word of buffer 0 and returns the sum as its stencil.
const COUNTED: &str = r#"target triple = "air64-apple-macosx14.0.0"

define <{ i32 }> @counted(ptr addrspace(1) %count) {
  %before = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %count, i32 1, i32 0, i32 2, i1 true)
  %r = insertvalue <{ i32 }> undef, i32 %before, 0
  ret <{ i32 }> %r
}
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
!air.fragment = !{!0}
!air.language_version = !{!5}
!0 = !{ptr @counted, !1, !3}
!1 = !{!2}
!2 = !{!"air.stencil", !"air.arg_type_name", !"uint", !"air.arg_name", !"stencil"}
!3 = !{!4}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"atomic_uint", !"air.arg_name", !"count"}
!5 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Without stencil export every function writes its stencil to a color location. A draw may be
/// drawn again, which the note says, of one that writes its stencil alone (`stx_stencil_by_pixel`),
/// beside its depth (`stx_stencil_with_depth`) or discards (`stx_stencil_discard`); none of one
/// that writes a color too (`stx_stencil_ms_color`), memory ([`COUNTED`]) or, where the device has
/// the interlock its raster order group needs, memory in order (`stx_stencil_in_order`).
#[test]
fn without_stencil_export_a_function_that_writes_a_color_or_memory_runs_once() {
    let (stx, ms, counted) = (
        llvm_assemble(&engine_dir().join("stx_stencil.ll")),
        llvm_assemble(&engine_dir().join("stx_stencil_ms.ll")),
        llvm_assemble_text(COUNTED),
    );
    // [profiles without the extension, those of them with the interlock]
    let mut seen = [0usize; 2];
    for (stem, p) in committed_profiles().expect("profiles") {
        if p.fields().fragment.stencil_export {
            continue;
        }
        seen[0] += 1;
        let mut writers = vec![
            (&ms, "stx_stencil_ms_color", false),
            (&counted, "counted", true),
        ];
        if p.fields().fragment.pixel_interlock {
            seen[1] += 1;
            writers.push((&stx, "stx_stencil_in_order", true));
        } else {
            // The function's raster order group is refused, without the interlock.
            match compile(&stx, "stx_stencil_in_order", &p) {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::RasterOrderGroups, "{stem}: memory")
                }
                Err(other) => panic!("{stem}: memory: {other}"),
                Ok(_) => panic!("{stem}: memory: not refused"),
            }
        }
        for (bc, entry, memory) in writers {
            let what = format!("{stem}: {entry}");
            let a = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_at(&a, (1, false), &what);
            assert_eq!(a.interface.writes_memory, memory, "{what}");
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
        for entry in [
            "stx_stencil_by_pixel",
            "stx_stencil_with_depth",
            "stx_stencil_discard",
        ] {
            let what = format!("{stem}: {entry}");
            let a = compile(&stx, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_at(&a, (1, true), &what);
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
    assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
}

/// `stx_stencil_by_pixel` with a sequentially consistent device fence before it returns: the
/// fence's add to the device's fence word is the module's one atomic, and no write of the
/// function's, so on a device without stencil export a draw may be drawn again as without the
/// fence.
#[test]
fn a_seq_cst_fence_beside_a_stencil_output_is_no_write_of_the_functions() {
    let text = std::fs::read_to_string(engine_dir().join("stx_stencil.ll")).expect("fixture");
    let ret = "  ret <{ i32 }> %14\n";
    assert_eq!(text.matches(ret).count(), 1, "one function returns %14");
    let fence = "  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)\n";
    let text = text.replacen(ret, &format!("{fence}{ret}"), 1)
        + "\ndeclare void @air.atomic.fence(i32, i32, i32)\n";
    let bc = llvm_assemble_text(&text);
    let mut seen = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if p.fields().fragment.stencil_export {
            continue;
        }
        seen += 1;
        let a = compile(&bc, "stx_stencil_by_pixel", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_at(&a, (1, true), &stem);
        assert!(
            !a.interface.writes_memory,
            "{stem}: the fence's add counted"
        );
        let adds = crate::spirv::testing::spirv_dis(&a.module.words)
            .matches("OpAtomicIAdd")
            .count();
        assert_eq!(adds, 1, "{stem}: the fence's add");
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
    }
    assert!(seen > 0, "no committed profile lacks stencil export");
}

/// A function that reads `[[sample_mask]]` and `[[sample_id]]`, so runs its body once for each
/// covered sample from a loop over them, and returns a stencil that differs between its samples,
/// past a discard where `discards`.
fn looped_stencil(discards: bool) -> String {
    let discard = "  %odd = trunc i32 %sample to i1
  br i1 %odd, label %drop, label %keep
drop:
  tail call void @air.discard_fragment()
  br label %keep
keep:
";
    format!(
        r#"target triple = "air64-apple-macosx14.0.0"

define <{{ i32 }}> @looped(i32 %mask, i32 %sample) {{
  %both = or i32 %mask, %sample
{}  %r = insertvalue <{{ i32 }}> undef, i32 %both, 0
  ret <{{ i32 }}> %r
}}
declare void @air.discard_fragment()
!air.fragment = !{{!0}}
!air.language_version = !{{!6}}
!0 = !{{ptr @looped, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.stencil", !"air.arg_type_name", !"uint", !"air.arg_name", !"stencil"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.sample_mask_in", !"air.arg_type_name", !"uint", !"air.arg_name", !"mask"}}
!5 = !{{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}}
!6 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#,
        if discards { discard } else { "" }
    )
}

/// A function that loops over its covered samples has one stencil for a pixel's samples, as it has
/// one color: its last pass's that did not discard, where Metal gives each sample its own run's.
/// Every device takes it so and notes it (`PrecisionNote::LoopedSampleOutputs`), one with stencil
/// export as `FragStencilRefEXT`, one without at the color location.
#[test]
fn a_loop_over_the_samples_notes_its_one_stencil_in_both_forms() {
    let mut inputs = LoweringInputs::new();
    inputs.multisampled = true;
    for discards in [false, true] {
        let bc = llvm_assemble_text(&looped_stencil(discards));
        // [exported, at a color location]
        let mut forms = [0usize; 2];
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{stem}, discards {discards}");
            let a =
                compile_with(&bc, "looped", &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(a.interface.io.coverage_loop, CoverageLoop::Looped, "{what}");
            assert!(
                a.precision.contains(&PrecisionNote::LoopedSampleOutputs),
                "{what}: {:?}",
                a.precision
            );
            let exported = p.fields().fragment.stencil_export;
            forms[usize::from(!exported)] += 1;
            match exported {
                true => assert_eq!(a.interface.io.stencil_color(), None, "{what}"),
                false => assert_at(&a, (1, true), &what),
            }
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
        assert!(forms.iter().all(|&n| n > 0), "{forms:?}");
    }
}
