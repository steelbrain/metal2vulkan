//! A texture slot a function declares and its code never reaches is not in the pipeline's
//! interface, in every stage.
//!
//! The runtime binds, orders and checks only the texture slots a function's interface lists (its
//! `Draws::textures` and a kernel's `textures`, "each texture slot a function uses"): a draw
//! whose object or mesh function lists the slot of a texture its pass renders is refused
//! (`AttachmentReadCause::ObjectRead`, `AttachmentReadCause::MeshRead`), and one whose vertex or
//! fragment function lists it moves the image or copies it into a shadow, so a slot listed for a
//! declaration alone would refuse or slow a draw Metal runs. A slot enters the interface once an
//! operation of the function's code uses it (`lower::texture::slot::SlotPlan::interface`),
//! decided from the IR, never from a name.
//!
//! Each function below declares four `texture2d<float>` arguments: one it reads at slot 0, one at
//! slot 4 that Metal's compiler marks `air.arg_unused`, one at slot 5 that its code never
//! references and that carries no such mark, and one at slot 6 whose width alone it asks. A
//! vertex and a fragment function link into one render pipeline, and a kernel compiles alone. In
//! each stage the interface lists slots 0 and 6 and neither 4 nor 5: slot 0 read, slot 6 with no
//! access at all, as a size query reads no texel.
//!
//! `llvm-as` assembles the template; without it the tests skip visibly.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::device::{Device, DeviceDescription};
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::interface::{SlotInterface, TextureAccess};
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{llvm_assemble, AssembleError};
use crate::pipeline::{FunctionDescriptor, LoweringInputs, RenderPipelineDescriptor, StageSource};
use crate::Budget;

const HEADER: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
"#;

const TRAILER: &str = r#"!air.version = !{!93}
!air.language_version = !{!94}
!93 = !{i32 2, i32 8, i32 0}
!94 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// `vert`, `frag` and `kern`, each with the arguments `read` (slot 0, read), `unused` (slot 4,
/// `air.arg_unused`), `unreferenced` (slot 5, never referenced, unmarked) and `queried` (slot 6,
/// its width asked).
const SHADERS: &str = r#"declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)

define <{ <4 x float>, <4 x float> }> @vert(ptr addrspace(1) %read, ptr addrspace(1) %unused, ptr addrspace(1) %unreferenced, ptr addrspace(1) %queried, i32 noundef %vid) {
entry:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %t = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %read, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %t, 0
  %w = tail call i32 @air.get_width_texture_2d(ptr addrspace(1) %queried, i32 0)
  %wf = uitofp i32 %w to float
  %vf = uitofp i32 %vid to float
  %x = fadd float %wf, %vf
  %p = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %x, i32 0
  %r0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %p, 0
  %r1 = insertvalue <{ <4 x float>, <4 x float> }> %r0, <4 x float> %c, 1
  ret <{ <4 x float>, <4 x float> }> %r1
}

define <4 x float> @frag(<4 x float> %pos, <4 x float> %color, ptr addrspace(1) %read, ptr addrspace(1) %unused, ptr addrspace(1) %unreferenced, ptr addrspace(1) %queried) {
entry:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %t = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %read, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %t, 0
  %w = tail call i32 @air.get_width_texture_2d(ptr addrspace(1) %queried, i32 0)
  %wf = uitofp i32 %w to float
  %r = insertelement <4 x float> %c, float %wf, i32 3
  ret <4 x float> %r
}

define void @kern(ptr addrspace(1) %read, ptr addrspace(1) %unused, ptr addrspace(1) %unreferenced, ptr addrspace(1) %queried, ptr addrspace(1) noundef %out) {
entry:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %t = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %read, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %t, 0
  %w = tail call i32 @air.get_width_texture_2d(ptr addrspace(1) %queried, i32 0)
  %wf = uitofp i32 %w to float
  %r = insertelement <4 x float> %c, float %wf, i32 3
  store <4 x float> %r, ptr addrspace(1) %out, align 16
  ret void
}

!air.vertex = !{!0}
!air.fragment = !{!10}
!air.kernel = !{!20}
!0 = !{ptr @vert, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!4 = !{!5, !6, !7, !8, !9}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"read"}
!6 = !{i32 1, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unused", !"air.arg_unused"}
!7 = !{i32 2, !"air.texture", !"air.location_index", i32 5, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unreferenced"}
!8 = !{i32 3, !"air.texture", !"air.location_index", i32 6, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"queried"}
!9 = !{i32 4, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!10 = !{ptr @frag, !11, !13}
!11 = !{!12}
!12 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!13 = !{!14, !15, !16, !17, !18, !19}
!14 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!15 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"color", !"air.arg_unused"}
!16 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"read"}
!17 = !{i32 3, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unused", !"air.arg_unused"}
!18 = !{i32 4, !"air.texture", !"air.location_index", i32 5, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unreferenced"}
!19 = !{i32 5, !"air.texture", !"air.location_index", i32 6, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"queried"}
!20 = !{ptr @kern, !21, !22}
!21 = !{}
!22 = !{!23, !24, !25, !26, !27}
!23 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"read"}
!24 = !{i32 1, !"air.texture", !"air.location_index", i32 4, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unused", !"air.arg_unused"}
!25 = !{i32 2, !"air.texture", !"air.location_index", i32 5, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"unreferenced"}
!26 = !{i32 3, !"air.texture", !"air.location_index", i32 6, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"queried"}
!27 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
"#;

/// `llvm-as` of `text`, through a scratch file that is removed at once. `None` when `llvm-as` is
/// not installed (the reason is printed).
fn assemble(text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "m2v-unreached-texture-slots-{}-{}.ll",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let assembled = llvm_assemble(&path);
    std::fs::remove_file(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    match assembled {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejects an input:\n{why}\n{text}"),
    }
}

fn device(stem: &str) -> Device {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let description = DeviceDescription::from_khronos_json(&text, None).expect(stem);
    Device::from_queries(description).expect(stem)
}

/// Profiles with and without device addresses, and the floor.
const PROFILES: [&str; 3] = ["nvidia-rtx5080-laptop", "moltenvk-m3", "runtime-floor"];

/// The texture slots an interface's `slots` list for `stage`, each with its access.
fn texture_slots(
    slots: &BTreeMap<SlotRef, SlotInterface>,
    stage: Stage,
) -> Vec<(u32, TextureAccess)> {
    (slots.iter())
        .filter(|(slot, _)| slot.stage == stage && slot.class == SlotClass::Texture)
        .map(|(slot, used)| match used {
            SlotInterface::Texture(texture) => (slot.index, texture.access),
            other => panic!("texture slot {} holds {other:?}", slot.index),
        })
        .collect()
}

/// What every stage's interface lists: slot 0 read, slot 6 with no access, as its width alone is
/// asked; neither the `air.arg_unused` slot 4 nor the unreferenced slot 5.
fn listed() -> Vec<(u32, TextureAccess)> {
    vec![
        (0, TextureAccess::new(false, true, false)),
        (6, TextureAccess::new(false, false, false)),
    ]
}

#[test]
fn a_vertex_and_a_fragment_function_list_only_the_texture_slots_their_code_reaches() {
    let Some(bitcode) = assemble(&format!("{HEADER}\n{SHADERS}\n{TRAILER}")) else {
        return;
    };
    let library = Library::from_air(&bitcode).expect("the shaders decode");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut descriptor = RenderPipelineDescriptor::new(function("vert"));
    descriptor.fragment = Some(function("frag"));
    descriptor.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    for stem in PROFILES {
        let pipeline = device(stem)
            .compile_render_pipeline(&descriptor, &Budget::default())
            .unwrap_or_else(|e| panic!("{stem}: the pipeline links: {e:?}"));
        for stage in [Stage::Vertex, Stage::Fragment] {
            assert_eq!(
                texture_slots(&pipeline.interface.slots, stage),
                listed(),
                "{stem}: the {stage:?} function's texture slots"
            );
        }
    }
}

#[test]
fn a_kernel_lists_only_the_texture_slots_its_code_reaches() {
    let Some(bitcode) = assemble(&format!("{HEADER}\n{SHADERS}\n{TRAILER}")) else {
        return;
    };
    let library = Library::from_air(&bitcode).expect("the shaders decode");
    let descriptor = FunctionDescriptor::new(library.function("kern").expect("the kernel"));
    for stem in PROFILES {
        let compiled = device(stem)
            .compile_function(&descriptor, &LoweringInputs::new(), &Budget::default())
            .unwrap_or_else(|e| panic!("{stem}: the kernel compiles: {e:?}"));
        assert_eq!(
            texture_slots(&compiled.artifact().interface.slots, Stage::Kernel),
            listed(),
            "{stem}: the kernel's texture slots"
        );
    }
}
