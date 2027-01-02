//! Pulled vertex fetch end to end.
//!
//! The owned fixture `engine/stage_io`'s `stage_io_vertex` reads four attributes (`float3`,
//! `half2`, `ushort2`, `uchar4`). Compiled under projections that pull them from source buffers
//! with each step (per vertex, per instance at rates 1 and 3, constant), the module passes L3
//! (`spirv-val` and requirements within the profile) on every committed profile it compiles on,
//! and the artifact states what the consumer must supply: each source buffer's address and bounds,
//! the strides each bind sets, the base instance by builtin or push field by the profile's
//! `shaderDrawParameters`, and the runtime facts. A source buffer that is also the
//! function's `scale` argument shares the argument's slot, widened to `Whole`; a source buffer is
//! reached at its device address, as every slot of a render stage is. The fetch itself is checked
//! on the CPU interpreter in `lower::stage_io::fetch`'s unit tests; whole vertex functions run on
//! it here to show the fetch precedes the body's writes, which may then reach a shared slot. No GPU
//! is used.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::budget::SPIRV_WORDS;
use crate::device::{Device, DeviceDescription, DeviceProfile};
use crate::error::{Error, Feature, LowerFamily, Needs};
use crate::library::{FunctionArtifact, FunctionConstantValues};
use crate::lower::select::Plan;
use crate::lower::stage_io::fetch::AttributeClass;
use crate::metal::{VertexFormat, VertexStepFunction};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::descriptor::{
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::interface::{
    AccessSet, BufferForm, BufferSlot, PushLoc, SlotInterface, Window,
};
use crate::pipeline::link::vertex::{vertex_fetch_projection, vertex_fetch_projection_for};
use crate::pipeline::lower_inputs::{LoweringInputs, VertexFetch, VertexFetchProjection};
use crate::pipeline::stage_io::{PulledInput, StageBuiltin};
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    check_alone, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text, meter, profile,
    typed_module_with,
};
use crate::spirv::interp::{Buffer, Config, Resources};
use crate::spirv::testing::check_words_valid;
use crate::vk;

const PROFILES: [&str; 2] = ["moltenvk-m3", "runtime-floor"];
const ENTRY: &str = "stage_io_vertex";

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("stage_io.ll"))
}

fn inputs(proj: VertexFetchProjection) -> LoweringInputs {
    let mut i = LoweringInputs::new();
    i.vertex_fetch = Some(proj);
    i
}

fn compile_with(
    bc: &[u8],
    p: &DeviceProfile,
    proj: VertexFetchProjection,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_inputs(bc, p, &inputs(proj))
}

fn compile_inputs(
    bc: &[u8],
    p: &DeviceProfile,
    inputs: &LoweringInputs,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(ENTRY),
        &FunctionConstantValues::defaults(),
        p,
        inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
}

fn layout(step: VertexStepFunction, rate: u32) -> VertexBufferLayoutDescriptor {
    let mut l = VertexBufferLayoutDescriptor::new(Some(STRIDE));
    l.step_function = step;
    l.step_rate = rate;
    l
}

fn pulled(
    format: VertexFormat,
    offset: u32,
    buffer: u32,
    step: VertexStepFunction,
    rate: u32,
) -> VertexFetch {
    VertexFetch::pulled(
        &VertexAttributeDescriptor::new(format, offset, buffer),
        &layout(step, rate),
    )
}

/// Every attribute of the fixture pulled: the position and uv per vertex from buffer 0, the ids
/// per instance at `rate` from buffer 2, the tint constant from buffer 3 (buffer 1 is the
/// function's `scale` argument).
fn all_pulled(rate: u32) -> VertexFetchProjection {
    use VertexStepFunction as S;
    let mut proj = VertexFetchProjection::new();
    proj.attributes
        .insert(0, pulled(VertexFormat::Float3, 0, 0, S::PerVertex, 1));
    proj.attributes
        .insert(1, pulled(VertexFormat::Half2, 12, 0, S::PerVertex, 1));
    proj.attributes
        .insert(4, pulled(VertexFormat::UShort2, 2, 2, S::PerInstance, rate));
    proj.attributes
        .insert(7, pulled(VertexFormat::UChar4, 0, 3, S::Constant, 0));
    proj
}

/// [`all_pulled`] with the position and uv read from buffer 1, the function's `scale` argument
/// (the ids from buffer 2, the tint from buffer 3).
fn shared_pulled(rate: u32) -> VertexFetchProjection {
    use VertexStepFunction as S;
    let mut proj = all_pulled(rate);
    proj.attributes
        .insert(0, pulled(VertexFormat::Float3, 0, 1, S::PerVertex, 1));
    proj.attributes
        .insert(1, pulled(VertexFormat::Half2, 12, 1, S::PerVertex, 1));
    proj
}

/// `proj` with the stride of every layout set per bind (`MTLBufferLayoutStrideDynamic`).
fn per_bind(mut proj: VertexFetchProjection) -> VertexFetchProjection {
    for fetch in proj.attributes.values_mut() {
        if let VertexFetch::Pulled {
            step_function,
            stride,
            ..
        } = fetch
        {
            if *step_function != VertexStepFunction::Constant {
                *stride = None;
            }
        }
    }
    proj
}

fn buffer(index: u32) -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Vertex,
        kind: ResourceKind::Buffer,
        index,
    }
}

fn slot(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Vertex,
        class: SlotClass::Buffer,
        index,
    }
}

/// The class the fixture declares each attribute it reads as (`float3`, `half2`, `ushort2`,
/// `uchar4`; integers are held as `uint`).
fn classes() -> BTreeMap<u32, AttributeClass> {
    BTreeMap::from([
        (0, AttributeClass::Float),
        (1, AttributeClass::Float),
        (4, AttributeClass::Int),
        (7, AttributeClass::Int),
    ])
}

/// The attribute indices of pulled inputs, in order.
fn indices(pulled: &[PulledInput]) -> Vec<u32> {
    pulled.iter().map(|x| x.index).collect()
}

fn placed(a: &FunctionArtifact, f: PushField) -> bool {
    a.interface.push.fields.iter().any(|x| x.field == f)
}

/// The buffer slot the artifact states for Metal index `b`.
fn buffer_slot(a: &FunctionArtifact, b: u32) -> Option<BufferSlot> {
    match a.interface.slots.get(&slot(b)) {
        Some(SlotInterface::Buffer(s)) => Some(*s),
        _ => None,
    }
}

/// The descriptor bindings the module declares for Metal buffer `b`.
fn bindings_of(a: &FunctionArtifact, b: u32) -> Vec<vk::DescriptorType> {
    a.interface
        .descriptors
        .iter()
        .filter(|d| d.slot == buffer(b))
        .map(|d| d.ty)
        .collect()
}

/// Every step compiles and validates on every profile, and the artifact carries the slots, push
/// fields and builtins the fetch reads: each source buffer read whole at its device address, for
/// the attributes alone.
#[test]
fn pulled_attributes_compile_and_state_their_inputs() {
    let bc = fixture();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for rate in [1u32, 3] {
            let what = format!("{stem} rate {rate}");
            let a =
                compile_with(&bc, &p, all_pulled(rate)).unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&a, &p);
            let io = &a.interface.io;
            assert_eq!(indices(&io.pulled), [0, 1, 4, 7], "{what}");
            assert!(
                io.inputs.is_empty(),
                "{what}: a pulled attribute has no Location"
            );
            for b in [0, 2, 3] {
                assert!(
                    matches!(
                        a.interface.slots.get(&slot(b)),
                        Some(SlotInterface::Buffer(s)) if s.access == AccessSet::READ
                            && s.window == Window::Whole
                            && s.form == BufferForm::Psb
                            && s.attributes_alone
                    ),
                    "{what} {b}: {:?}",
                    a.interface.slots.get(&slot(b))
                );
                assert_eq!(bindings_of(&a, b), [], "{what} {b}");
                assert!(placed(&a, PushField::SlotGuestBase(slot(b))), "{what} {b}");
            }
            // The module holds a stride the descriptor fixes, and reads one each bind sets from its
            // push field. The constant step (buffer 3) reads none.
            let dynamic = compile_with(&bc, &p, per_bind(all_pulled(rate)))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&dynamic, &p);
            for b in [0, 2, 3] {
                let stride = PushField::VertexBufferStride(b);
                assert!(!placed(&a, stride), "{what} {b}");
                assert_eq!(placed(&dynamic, stride), b != 3, "{what} {b}");
            }
            let divided = rate > 1;
            assert_eq!(
                io.builtins.contains(&StageBuiltin::BaseInstance),
                divided,
                "{what}"
            );
            assert!(io.builtins.contains(&StageBuiltin::VertexIndex), "{what}");
            assert!(io.builtins.contains(&StageBuiltin::InstanceIndex), "{what}");
        }
    }
}

/// A float format read into an integer attribute is an invalid descriptor naming the attribute, as
/// Metal refuses its pipeline, by the one projection and again by the pulled fetch for a hand-built
/// projection; a tessellation step is refused too. A 32-bit integer format read into a float
/// attribute is pulled, converted in the shader and passes L3.
#[test]
fn a_float_format_into_an_integer_attribute_is_refused_and_a_wide_integer_one_converts() {
    let p = profile("moltenvk-m3").expect("profile");
    use VertexStepFunction as S;
    let invalid = |attribute| {
        Error::InvalidDescriptor(crate::error::DescriptorError::VertexAttribute { attribute })
    };
    let bc = fixture();
    for (attr, format) in [
        (4, VertexFormat::Half2),
        (0, VertexFormat::UInt3),
        (1, VertexFormat::Int2),
    ] {
        let mut desc = VertexDescriptor::new();
        desc.layouts.insert(0, layout(S::PerVertex, 1));
        desc.attributes
            .insert(attr, VertexAttributeDescriptor::new(format, 0, 0));
        let classes = BTreeMap::from([(attr, classes()[&attr])]);
        let got = vertex_fetch_projection(Some(&desc), &classes, &p);
        if format == VertexFormat::Half2 {
            assert_eq!(got, Err(invalid(attr)), "{format:?}");
            continue;
        }
        let fetch = pulled(format, 0, 0, S::PerVertex, 1);
        let mut want = VertexFetchProjection::new();
        want.attributes.insert(attr, fetch);
        assert_eq!(got, Ok(want), "{format:?}");
        let mut every = all_pulled(1);
        every.attributes.insert(attr, fetch);
        let a = compile_with(&bc, &p, every).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        check_alone(&a, &p);
    }
    for (attr, fetch, want) in [
        (
            4,
            pulled(VertexFormat::Half2, 0, 0, S::PerVertex, 1),
            invalid(4),
        ),
        (
            0,
            pulled(VertexFormat::Float3, 0, 0, S::PerPatch, 1),
            crate::error::Unsupported::tessellation(crate::error::TessellationCause::PatchStep)
                .into(),
        ),
    ] {
        let mut proj = VertexFetchProjection::new();
        proj.attributes.insert(attr, fetch);
        // The compile locates a refusal at its parameter; the error is the projection's.
        let got = match compile_with(&bc, &p, proj) {
            Err(Error::Unsupported(u)) => Err(Error::Unsupported(crate::error::Unsupported {
                location: None,
                ..u
            })),
            other => other.map(|_| ()),
        };
        assert_eq!(got, Err(want), "{fetch:?}");
    }
}

/// An unnormalized 8- or 16-bit integer format read into the fixture's `float3` and `half2`
/// attributes is fetched in its scaled form where the profile takes it. The shader converts
/// each attribute missing that form and every attribute under a projection that pulls them all.
/// Both projections compile and pass L3.
#[test]
fn integer_formats_feed_float_attributes() {
    let bc = fixture();
    use VertexStepFunction as S;
    let mut desc = VertexDescriptor::new();
    desc.layouts.insert(0, layout(S::PerVertex, 1));
    for (attr, format, offset) in [
        (0, VertexFormat::UShort3, 0),
        (1, VertexFormat::Char2, 8),
        (4, VertexFormat::UShort2, 12),
        (7, VertexFormat::UChar4, 16),
    ] {
        desc.attributes
            .insert(attr, VertexAttributeDescriptor::new(format, offset, 0));
    }
    use crate::device::requirements::FormatUsage;
    let scaled = [
        (0, vk::Format::R16G16B16_USCALED),
        (1, vk::Format::R8G8_SSCALED),
    ];
    // Under a form that pulls every attribute each converts in the shader.
    let mut pulled_all = VertexFetchProjection::new();
    for (attr, d) in &desc.attributes {
        pulled_all.attributes.insert(
            *attr,
            VertexFetch::pulled(d, &desc.layouts[&d.buffer_index]),
        );
    }
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let missing: Vec<_> = scaled
            .into_iter()
            .filter(|&(_, f)| !p.supports_format(f, FormatUsage::VertexBuffer))
            .map(|(attr, _)| attr)
            .collect();
        if stem == "runtime-floor" {
            assert!(missing.contains(&0));
        }
        for pull_every in [true, false] {
            let what = format!("{stem} pull_every {pull_every}");
            let proj = vertex_fetch_projection_for(Some(&desc), &classes(), &p, pull_every)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let pulled: &[u32] = if pull_every { &[0, 1, 4, 7] } else { &missing };
            for (&attr, &fetch) in &pulled_all.attributes {
                let want = if pulled.contains(&attr) {
                    fetch
                } else {
                    VertexFetch::FixedFunction
                };
                assert_eq!(proj.attributes[&attr], want, "{what} attribute {attr}");
            }
            let a = compile_with(&bc, &p, proj).unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&a, &p);
            assert_eq!(indices(&a.interface.io.pulled), pulled, "{what}");
        }
    }
}

/// A source buffer whose Metal index is also the function's `scale` argument reads through the
/// argument's slot. The slot is one, read `Whole` at its device address (alone, `scale` is a
/// `Bounded` window), read-only, with the address the fetch reads, and it states that it is not the
/// attributes' alone.
#[test]
fn a_source_buffer_shares_its_arguments_slot() {
    let bc = fixture();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let alone = compile_with(&bc, &p, all_pulled(1)).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let scale = buffer_slot(&alone, 1).expect("scale's slot");
        assert!(
            matches!(scale.window, Window::Bounded { start: 0, .. }) && !scale.attributes_alone,
            "{stem}: {scale:?}"
        );
        for rate in [1, 3] {
            let what = format!("{stem} rate {rate}");
            let a = compile_with(&bc, &p, shared_pulled(rate))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&a, &p);
            let s = buffer_slot(&a, 1);
            assert!(
                s.is_some_and(|s| s.access == AccessSet::READ
                    && s.window == Window::Whole
                    && s.form == BufferForm::Psb
                    && !s.attributes_alone),
                "{what}: {s:?}"
            );
            assert_eq!(buffer_slot(&a, 0), None, "{what}: buffer 0 is not read");
            assert!(placed(&a, PushField::SlotGuestBase(slot(1))), "{what}");
            assert_eq!(indices(&a.interface.io.pulled), [0, 1, 4, 7], "{what}");
        }
    }
}

// ---- Shared slots the body writes, and far ones --------------------------------

/// A vertex function `probe(float4 position [[attribute(0)]], <arg> buf [[buffer(1)]])` whose
/// body is `body` (`%0` the attribute, `%1` the buffer, returning the position `%out`), with the
/// buffer's pointer attributes `ptr_attrs` and AIR access `access` (`air.read` or
/// `air.read_write`), and the module-level declarations `decls`.
fn probe_with(ptr_attrs: &str, access: &str, body: &str, decls: &str) -> String {
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{{ <4 x float> }}> @probe(<4 x float> %0, ptr addrspace(1) noundef {ptr_attrs} "air-buffer-no-alias" %1) local_unnamed_addr #0 {{
{body}
  %r = insertvalue <{{ <4 x float> }}> undef, <4 x float> %out, 0
  ret <{{ <4 x float> }}> %r
}}

{decls}

attributes #0 = {{ nounwind }}

!air.vertex = !{{!9}}
!llvm.module.flags = !{{!3, !4, !5, !6, !7, !8}}
!air.version = !{{!73}}
!air.language_version = !{{!74}}
!3 = !{{i32 7, !"air.max_device_buffers", i32 31}}
!4 = !{{i32 7, !"air.max_constant_buffers", i32 31}}
!5 = !{{i32 7, !"air.max_threadgroup_buffers", i32 31}}
!6 = !{{i32 7, !"air.max_textures", i32 128}}
!7 = !{{i32 7, !"air.max_read_write_textures", i32 8}}
!8 = !{{i32 7, !"air.max_samplers", i32 16}}
!9 = !{{ptr @probe, !10, !16}}
!10 = !{{!11}}
!11 = !{{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!16 = !{{!17, !21}}
!17 = !{{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!21 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"{access}", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}}
!73 = !{{i32 2, i32 8, i32 0}}
!74 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// [`probe_with`] without declarations.
fn probe(ptr_attrs: &str, access: &str, body: &str) -> String {
    probe_with(ptr_attrs, access, body, "")
}

/// The projection pulling `probe`'s attribute 0 per vertex, a `float4` at offset 0, from buffer
/// `buffer`.
fn probe_projection(buffer: u32) -> VertexFetchProjection {
    let mut proj = VertexFetchProjection::new();
    proj.attributes.insert(
        0,
        pulled(
            VertexFormat::Float4,
            0,
            buffer,
            VertexStepFunction::PerVertex,
            1,
        ),
    );
    proj
}

/// `probe`'s lowering inputs: none, and attribute 0 pulled per vertex from buffer 1.
fn probe_inputs() -> Vec<(&'static str, LoweringInputs)> {
    vec![
        ("alone", LoweringInputs::new()),
        ("shared", inputs(probe_projection(1))),
    ]
}

/// `probe` compiled on `p` under each of [`probe_inputs`].
fn probe_compiles(
    bc: &[u8],
    p: &DeviceProfile,
) -> Vec<(&'static str, Result<Arc<FunctionArtifact>, Error>)> {
    probe_inputs()
        .into_iter()
        .map(|(how, i)| (how, compile_inputs_of(bc, "probe", p, &i)))
        .collect()
}

/// `buf[0] = 7.0` (an argument store to the attribute's first component when the source buffer
/// is `buf`'s memory), then `buf[8] = position.x`.
const OVERWRITE: &str = "  store float 7.0, ptr addrspace(1) %1, align 4
  %x = extractelement <4 x float> %0, i64 0
  %p = getelementptr inbounds float, ptr addrspace(1) %1, i64 8
  store float %x, ptr addrspace(1) %p, align 4
  %out = fadd <4 x float> %0, zeroinitializer";

/// An atomic `add` of 3 to `buf`'s word 0, then `buf[8] = position.x`.
const ATOMIC_ADD: &str = "  %o = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %1, i32 3, i32 0, i32 2, i1 true)
  %x = extractelement <4 x float> %0, i64 0
  %p = getelementptr inbounds float, ptr addrspace(1) %1, i64 8
  store float %x, ptr addrspace(1) %p, align 4
  %out = fadd <4 x float> %0, zeroinitializer";

/// `buf[0] = 7.0`, then a branch on `position.x < 5` whose taken arm stores `position.y` at float
/// 8 and whose other arm stores 9.0 there, and the position used again after the join: the
/// attribute is read in three blocks.
const BRANCHED: &str = "  store float 7.0, ptr addrspace(1) %1, align 4
  %x = extractelement <4 x float> %0, i64 0
  %c = fcmp olt float %x, 5.0
  %p = getelementptr inbounds float, ptr addrspace(1) %1, i64 8
  br i1 %c, label %small, label %large
small:
  %y = extractelement <4 x float> %0, i64 1
  store float %y, ptr addrspace(1) %p, align 4
  br label %done
large:
  store float 9.0, ptr addrspace(1) %p, align 4
  br label %done
done:
  %out = fadd <4 x float> %0, zeroinitializer";

const ATOMIC_DECL: &str =
    "declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)";

/// A slot the function writes, or reaches by an atomic, shares the fetch's source buffer: the fetch
/// runs once before the body, so the function's accesses never reach the attribute. The shared slot
/// is one `Whole`, read-write slot (not `NonWritable`) at its device address, and passes L3, on
/// every profile with
/// `vertexPipelineStoresAndAtomics` (the others refuse the store by name, as alone).
#[test]
fn a_written_or_atomic_argument_shares_its_slot() {
    let (write, atomic) = (
        llvm_assemble_text(&probe("", "air.read_write", OVERWRITE)),
        llvm_assemble_text(&probe_with("", "air.read_write", ATOMIC_ADD, ATOMIC_DECL)),
    );
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for (name, bc) in [("write", &write), ("atomic", &atomic)] {
            for (how, i) in probe_inputs() {
                let what = format!("{stem} {name} {how}");
                let r = compile_inputs_of(bc, "probe", &p, &i);
                if !p.fields().leaf.vertex_stores_and_atomics {
                    match r {
                        Err(Error::Unsupported(u)) => {
                            assert_eq!(u.feature, Feature::StageStoresAndAtomics, "{what}")
                        }
                        other => panic!("{what}: {:?}", other.map(|a| a.interface.slots.clone())),
                    }
                    continue;
                }
                let a = r.unwrap_or_else(|e| panic!("{what}: {e}"));
                check_alone(&a, &p);
                let s = buffer_slot(&a, 1).expect("buf's slot");
                assert!(s.access.write, "{what}: {s:?}");
                if how == "alone" {
                    assert!(
                        matches!(s.window, Window::Bounded { start: 0, .. }),
                        "{what}: {s:?}"
                    );
                    continue;
                }
                // The function's access plus the fetch's read.
                assert_eq!(s.access, AccessSet::READ_WRITE, "{what}");
                assert_eq!(s.window, Window::Whole, "{what}");
                assert_eq!(s.form, BufferForm::Psb, "{what}");
            }
        }
    }
}

/// A `Whole` window reaches only the first 2³² bytes above the bind offset, so an argument read at
/// a constant offset past them cannot share it: refused `Unsupported{Lowering(StageIo),
/// NotImplemented}`, never compiled to a changed value, while the function compiles alone; a read
/// ending exactly at 2³² bytes shares the slot, read-only.
#[test]
fn a_far_argument_is_not_shared() {
    let read_at = |offset: u64| {
        probe(
            "readonly",
            "air.read",
            &format!(
                "  %p = getelementptr inbounds i8, ptr addrspace(1) %1, i64 {offset}\n  %v = load float, ptr addrspace(1) %p, align 4\n  %out = insertelement <4 x float> %0, float %v, i64 3"
            ),
        )
    };
    let far = read_at((1 << 32) + 16);
    let near = read_at((1 << 32) - 4);
    let (far, near) = (llvm_assemble_text(&far), llvm_assemble_text(&near));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for (how, r) in probe_compiles(&far, &p) {
            let what = format!("{stem} far {how}");
            match (how, r) {
                ("alone", Ok(a)) => check_alone(&a, &p),
                (_, Err(Error::Unsupported(u))) if how != "alone" => {
                    assert_eq!(u.feature, Feature::Lowering(LowerFamily::StageIo), "{what}");
                    assert_eq!(u.needs, Needs::NotImplemented, "{what}");
                    assert_eq!(
                        u.cause,
                        Some(crate::error::Cause::StageIo(
                            crate::error::StageIoCause::PulledWindow
                        )),
                        "{what}"
                    );
                }
                (_, other) => panic!("{what}: {:?}", other.map(|a| a.interface.slots.clone())),
            }
        }
        for (how, r) in probe_compiles(&near, &p) {
            let what = format!("{stem} near {how}");
            let a = r.unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&a, &p);
            if how != "alone" {
                let s = buffer_slot(&a, 1);
                assert!(
                    s.is_some_and(|s| s.access == AccessSet::READ && s.window == Window::Whole),
                    "{what}: {s:?}"
                );
            }
        }
    }
}

// ---- The fetch precedes the body, on the CPU interpreter -------------------------------

/// The push bytes of `plan`: zero bind residuals and the stride.
fn push_bytes(plan: &Plan) -> Vec<u8> {
    super::identity_harness::push_block(plan, |field| match field {
        PushField::VertexBufferStride(_) => Some(STRIDE.to_le_bytes().to_vec()),
        _ => None,
    })
}

/// The device address of the interpreter's allocation the source buffer and `buf` are bound to.
const ALLOCATION: u64 = 0x0000_0020_0000_0000;
/// Bytes of the allocation (a multiple of 16).
const ALLOC: usize = 64;
/// The vertex layouts' stride, which the draw binds where it is set per bind.
const STRIDE: u32 = 16;

/// The allocation's bytes: the floats `1, 2, 3, ...`.
fn allocation() -> Vec<u8> {
    (0..ALLOC / 4)
        .flat_map(|i| (i as f32 + 1.0).to_bits().to_le_bytes())
        .collect()
}

/// `bc`'s entry `entry` compiled on `p` under `inputs`.
fn compile_inputs_of(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    inputs: &LoweringInputs,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// The owned `dsx_int_attributes` label pipeline, a text label's shape (eight attributes, a
/// `UShort2` among them read as `float2`; nine varyings of mixed interpolation beside the
/// position; a `BGRA8Unorm_sRGB` target blended source-over beside `Depth32Float_Stencil8`),
/// makes on every committed profile with the depth and stencil format, and passes L3 (a profile
/// without the format refuses it, typed). Its `UShort2` attribute is fixed function in
/// `R16G16_USCALED` on the shipped profiles, and wherever else fixed-function input takes it; a
/// profile without the scaled format pulls the attribute.
#[test]
fn a_label_pipeline_reads_its_integer_attribute_as_float() {
    use crate::budget::Budget;
    use crate::device::requirements::FormatUsage;
    use crate::library::Library;
    use crate::metal::{BlendFactor, PixelFormat};
    use crate::pipeline::{
        ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    };
    let bc = llvm_assemble(&engine_dir().join("dsx_int_attributes.ll"));
    let library = Library::from_air(&bc).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("label_vertex"));
    d.fragment = Some(function("label_fragment"));
    let mut vd = VertexDescriptor::new();
    vd.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(48)));
    use VertexFormat as V;
    for (a, format, offset) in [
        (0, V::Float2, 0),
        (1, V::UShort2Normalized, 8),
        (2, V::UShort2, 12),
        (3, V::UChar4Normalized, 16),
        (4, V::UChar4Normalized, 20),
        (5, V::UShort2Normalized, 24),
        (6, V::Float2, 32),
        (7, V::Float2, 40),
    ] {
        vd.attributes
            .insert(a, VertexAttributeDescriptor::new(format, offset, 0));
    }
    d.vertex_descriptor = Some(vd);
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::BGRA8UnormSRGB);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = BlendFactor::SourceAlpha;
    c.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    c.source_alpha_blend_factor = BlendFactor::One;
    c.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
    d.color_attachments[0] = Some(c);
    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
    let shipped = [
        "nvidia-rtx50-linux",
        "nvidia-rtx5080-laptop",
        "amd-780m-radv",
        "intel-irisxe-rplp-anv",
        "lavapipe",
    ];
    let dir = metal2vulkan_devtools::profiles_dir();
    let mut stems: Vec<String> = std::fs::read_dir(&dir)
        .expect("profiles")
        .filter_map(|e| {
            let path = e.ok()?.path();
            (path.extension()? == "json").then(|| path.file_stem()?.to_str().map(str::to_owned))?
        })
        .collect();
    stems.sort();
    let format = vk::Format::R16G16_USCALED;
    let mut fixed = Vec::new();
    // Exercise the missing scaled format on a profile that has the depth and stencil format.
    for (stem, hide) in stems
        .iter()
        .map(|s| (s.as_str(), false))
        .chain([("lavapipe", true)])
    {
        let text = std::fs::read_to_string(dir.join(format!("{stem}.json"))).expect("profile");
        let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
        if hide {
            desc.formats.formats.remove(&format);
        }
        let dev = Device::from_queries(desc).expect("device");
        let p = match dev.compile_render_pipeline(&d, &Budget::standard()) {
            Ok(p) => p,
            // A device without the depth and stencil format (`runtime-floor`).
            Err(Error::Unsupported(u)) if u.feature == Feature::Format => {
                assert!(
                    !dev.profile().supports_format(
                        vk::Format::D32_SFLOAT_S8_UINT,
                        FormatUsage::DepthStencilAttachment
                    ),
                    "{stem}: {u}"
                );
                assert!(!shipped.contains(&stem), "{stem}: {u}");
                eprintln!("{stem}: {u}");
                continue;
            }
            Err(e) => panic!("{stem}: {e}"),
        };
        for s in &p.stages {
            check_words_valid(&s.spirv, &p.requirements, dev.profile())
                .unwrap_or_else(|e| panic!("{stem} L3: {e}"));
        }
        let a = p.vertex_input.attributes.iter().find(|a| a.offset == 12);
        let pulled = p.vertex_input.pulled.iter().find(|a| a.attribute == 2);
        if dev
            .profile()
            .supports_format(format, FormatUsage::VertexBuffer)
        {
            assert_eq!(a.map(|a| a.format), Some(format), "{stem}");
            assert!(pulled.is_none(), "{stem}");
            assert!(!hide, "{stem}");
            fixed.push(stem);
        } else {
            assert!(a.is_none(), "{stem}");
            assert_eq!(
                pulled.map(|a| (a.format, a.offset)),
                Some((V::UShort2, 12)),
                "{stem}"
            );
        }
    }
    for stem in shipped {
        assert!(fixed.contains(&stem), "{stem} pulls it: {fixed:?}");
    }
}

/// The attribute is fetched before the body runs, so a write of the body to the source buffer's
/// memory before the attribute's uses never reaches it; the function reads the pre-write value, as
/// Metal's input does. `probe` stores 7.0 (or atomically adds 3 to the word) where vertex 0's `x`
/// lies, then stores `x` at float 8, or branches on `x` and stores `y` there: through the shared
/// slot (the source buffer is `buf`, index 1), and through another Metal index (the source buffer
/// 2 of its own) bound to `buf`'s memory, each slot at its device address, at the descriptor's
/// stride and at one each bind sets. Vertex 0 of one instance on the CPU interpreter, on every profile with `vertexPipelineStoresAndAtomics`.
#[test]
fn the_fetch_reads_the_attribute_before_the_body_writes() {
    use super::engine_word_phases::{bounds_word, slot_word, ZERO_UNMAPPED};
    use crate::spirv::interp::run;
    let (write, atomic, branched) = (
        llvm_assemble_text(&probe("", "air.read_write", OVERWRITE)),
        llvm_assemble_text(&probe_with("", "air.read_write", ATOMIC_ADD, ATOMIC_DECL)),
        llvm_assemble_text(&probe("", "air.read_write", BRANCHED)),
    );
    let one = 1.0f32.to_bits();
    let mut ran = 0;
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        if !p.fields().leaf.vertex_stores_and_atomics {
            continue;
        }
        // (probe, its module, word 0 after the body, word 8: the pre-write attribute's x or y)
        for (name, bc, first, eighth) in [
            ("write", &write, 7.0f32.to_bits(), one),
            ("atomic", &atomic, one + 3, one),
            ("branched", &branched, 7.0f32.to_bits(), 2.0f32.to_bits()),
        ] {
            let (shared, aliased) = (probe_projection(1), probe_projection(2));
            for (case, proj) in [
                ("shared", shared.clone()),
                ("shared, per bind", per_bind(shared)),
                ("aliased index", aliased.clone()),
                ("aliased index, per bind", per_bind(aliased)),
            ] {
                let what = format!("{stem} {name} {case}");
                let i = inputs(proj);
                let a = compile_inputs_of(bc, "probe", &p, &i)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                check_alone(&a, &p);
                let (plan, m) = typed_module_with(bc, "probe", &p, &i)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                // Every buffer slot is the allocation, bound at its start.
                let mut push = push_bytes(&plan);
                for f in &plan.push.fields {
                    let PushLoc::Push { offset } = f.loc else {
                        continue;
                    };
                    let at = offset as usize;
                    match f.field {
                        PushField::SlotGuestBase(s) if s.class == SlotClass::Buffer => {
                            push[at..at + 8].copy_from_slice(&slot_word(ALLOCATION).to_le_bytes())
                        }
                        PushField::SlotBounds(_) => {
                            push[at..at + 8].copy_from_slice(&bounds_word(ALLOC, 0))
                        }
                        PushField::ZeroAddress => {
                            push[at..at + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes())
                        }
                        _ => {}
                    }
                }
                let res = Resources {
                    buffers: vec![Buffer {
                        slot: Some(buffer(1)),
                        address: Some(ALLOCATION),
                        bytes: allocation(),
                    }],
                    push,
                    spec: Default::default(),
                };
                let out =
                    run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what}: {e}"));
                let words: Vec<u32> = out.buffers[0]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert_eq!(words[0], first, "{what}: the body's access");
                assert_eq!(
                    words[8], eighth,
                    "{what}: the attribute is the one Metal fetched before the body"
                );
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "no profile has vertexPipelineStoresAndAtomics");
}

/// An attribute of 32-bit components at a fixed stride is fetched as vertex input fetches it: in
/// one aligned load of its words, from its bind's offset rounded down to a multiple of 4, and zero
/// where its bytes lie past its buffer, an element whose `u32` displacement wraps back into the
/// buffer among them. At the strides each bind sets, the same elements of an aligned bind read the
/// same. `probe` stores the attribute to `buf`, run on the CPU interpreter, in which an aligned
/// load off its alignment traps.
#[test]
fn words_at_a_fixed_stride_are_fetched_in_one_aligned_load() {
    use super::engine_word_phases::{device_alignments, ZERO_UNMAPPED};
    use super::identity_harness::bind_plan_at;
    use crate::spirv::interp::run;
    const STORE: &str = "  store <4 x float> %0, ptr addrspace(1) %1, align 4
  %out = fadd <4 x float> %0, zeroinitializer";
    const OFFSET: u32 = 4;
    const PASS: &str = "  %out = fadd <4 x float> %0, zeroinitializer";
    let bc = llvm_assemble_text(&probe("", "air.read_write", STORE));
    let passing = llvm_assemble_text(&probe("readonly", "air.read", PASS));
    let source = allocation();
    let word = |at: u64| match source.get(at as usize..at as usize + 4) {
        Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        None => panic!("{at} is in the source"),
    };
    let mut ran = 0;
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        if !p.fields().leaf.vertex_stores_and_atomics {
            continue;
        }
        for (format, lanes) in [
            (VertexFormat::Float, 1),
            (VertexFormat::Float2, 2),
            (VertexFormat::Float3, 3),
            (VertexFormat::Float4, 4),
        ] {
            let mut fixed = VertexFetchProjection::new();
            let step = VertexStepFunction::PerVertex;
            (fixed.attributes).insert(0, pulled(format, OFFSET, 2, step, 1));
            for (how, proj, binds) in [
                ("fixed", fixed.clone(), &[0u32, 8, 5, 11][..]),
                ("per bind", per_bind(fixed), &[0, 8][..]),
            ] {
                let what = format!("{stem} {format:?} {how}");
                let i = inputs(proj);
                let a = compile_inputs_of(&bc, "probe", &p, &i)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                check_alone(&a, &p);
                if how == "fixed" {
                    let a = compile_inputs_of(&passing, "probe", &p, &i)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let (_, words) =
                        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(device_alignments(&words), [4], "{what}");
                }
                let (plan, m) = typed_module_with(&bc, "probe", &p, &i)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for &bind in binds {
                    for vertex in [0, 1, 2, 3, 4, 0x07FF_FFFF, 0x1000_0000, 0x1000_0001, !0] {
                        let res = Resources {
                            buffers: vec![
                                Buffer {
                                    slot: Some(buffer(1)),
                                    address: None,
                                    bytes: vec![0xFF; 16],
                                },
                                Buffer {
                                    slot: Some(buffer(2)),
                                    address: None,
                                    bytes: source.clone(),
                                },
                                Buffer {
                                    slot: None,
                                    address: Some(ZERO_UNMAPPED),
                                    bytes: vec![0; 16],
                                },
                            ],
                            push: push_bytes(&plan),
                            spec: Default::default(),
                        };
                        let res = bind_plan_at(&plan, res, &BTreeMap::new(), &[(2, bind)]);
                        let config = Config {
                            first: [vertex, 0],
                            ..Config::default()
                        };
                        let out = run(&m, &config, res)
                            .unwrap_or_else(|e| panic!("{what} bind {bind} vertex {vertex}: {e}"));
                        let got: Vec<u32> = (out.buffers[0].as_chunks::<4>().0.iter())
                            .map(|c| u32::from_le_bytes(*c))
                            .collect();
                        let from = u64::from(vertex) * u64::from(STRIDE) + u64::from(OFFSET);
                        let inside = u64::from(bind) + from + 4 * lanes <= source.len() as u64;
                        let want: Vec<u32> = (0..4)
                            .map(|lane| match lane {
                                _ if lane < lanes && inside => {
                                    word(u64::from(bind & !3) + from + 4 * lane)
                                }
                                3 if lanes < 4 => 1.0f32.to_bits(),
                                _ => 0,
                            })
                            .collect();
                        assert_eq!(got, want, "{what} bind {bind} vertex {vertex}");
                        ran += 1;
                    }
                }
            }
        }
    }
    assert!(ran > 0, "no profile has vertexPipelineStoresAndAtomics");
}

/// A fixed-function vertex attribute read as `float` keeps the words the device's input delivered,
/// whatever its format.
///
/// The owned `dsx_int_attributes` fixture's `int_attribute_to_float4` writes the one `float4`
/// attribute it reads to `out[vid]`, so the module's answer is read bit for bit. The interpreter
/// stands in for Vulkan's fixed-function vertex input: it holds the attribute's `Input` variable
/// at the words the device's own widening of a narrow-float field would deliver
/// (`VaryingKey::attribute(0)`), and the test reads what the shader stored.
///
/// Metal's answer, from `vertex-format-float4`'s recording of plain Metal on an M3 Max under
/// macOS 27.0.1: a `half` code and a `FloatRG11B10` field whose 5-bit exponent is all ones both
/// reach a `float` attribute as `0x7FC00000`, payload and sign dropped. A device's widening
/// carries the field's bits up into the payload instead (`0x7FC02000` for the `half` codes
/// `0x7E01` and `0xFE01`, `0x7FFE0000` for an all-ones `FloatRG11B10` field, measured on RADV),
/// which the module keeps. Every finite, zero, subnormal and
/// infinite word passes through, and a `Float4` attribute keeps every word, NaNs included, as
/// Metal's fetch of a 32-bit float does. The module is the same for every format and records
/// nothing of it: the render pipeline's link notes a narrow float's NaN on its vertex stage
/// (`link::vertex::fixed_function_notes`). The interpreter binds the output slot at its device
/// address.
#[test]
fn a_fixed_function_vertex_attribute_keeps_the_words_the_device_delivers() {
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::sym::VaryingKey;
    use crate::spirv::interp::run_with_inputs;
    let bc = llvm_assemble(&engine_dir().join("dsx_int_attributes.ll"));
    // The words a device's fixed-function input delivers: three NaN payloads of either sign, an
    // infinity, a subnormal, a zero and a finite value.
    let delivered = [
        0x7FC0_2000u32,
        0xFFC0_2000,
        0x7F80_2000,
        0x7FFE_0000,
        0x7F80_0000,
        0x0000_0001,
        0x8000_0000,
        0x3F80_0000,
    ];
    let mut ran: BTreeMap<VertexFormat, Vec<&str>> = BTreeMap::new();
    for stem in [
        "moltenvk-m3",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
        "lavapipe",
    ] {
        let p = profile(stem).expect("profile");
        if !p.fields().leaf.vertex_stores_and_atomics {
            continue;
        }
        let identity = profile(stem).expect("committed profile");
        for format in [
            VertexFormat::Half4,
            VertexFormat::FloatRG11B10,
            VertexFormat::Float4,
        ] {
            let mut d = VertexDescriptor::new();
            d.layouts
                .insert(0, VertexBufferLayoutDescriptor::new(Some(16)));
            d.attributes
                .insert(0, VertexAttributeDescriptor::new(format, 0, 0));
            let what = format!("{stem} {format:?}");
            let classes = BTreeMap::from([(0, AttributeClass::Float)]);
            let proj = match vertex_fetch_projection(Some(&d), &classes, &identity) {
                Ok(proj) => proj,
                // A format the device's vertex input cannot fetch is refused under the identity
                // domains, and pulled (the pulled fetch's own test) outside them.
                Err(Error::Unsupported(u)) if u.feature == Feature::Format => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            assert_eq!(proj.attributes[&0], VertexFetch::FixedFunction, "{what}");
            let i = inputs(proj);
            let a = compile_inputs_of(&bc, "int_attribute_to_float4", &p, &i)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            check_alone(&a, &p);
            assert!(
                !a.precision.contains(&PrecisionNote::DeviceNanEncoding),
                "{what}: the module records nothing of the format: {:?}",
                a.precision
            );
            let (plan, m) = typed_module_with(&bc, "int_attribute_to_float4", &p, &i)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            // One vertex per set of four words the attribute delivers.
            let vertices = (delivered.len() / 4) as u32;
            let mut got = Vec::new();
            for v in 0..vertices {
                let lanes = &delivered[4 * v as usize..4 * v as usize + 4];
                let res = Resources {
                    buffers: vec![Buffer {
                        slot: Some(buffer(0)),
                        address: None,
                        bytes: vec![0; 16],
                    }],
                    push: push_bytes(&plan),
                    spec: Default::default(),
                };
                let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
                let attribute = lanes.iter().flat_map(|w| w.to_le_bytes()).collect();
                let out = run_with_inputs(
                    &m,
                    &Config::default(),
                    res,
                    BTreeMap::from([(VaryingKey::attribute(0), attribute)]),
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                got.extend(
                    out.buffers[0]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
            assert_eq!(got, delivered, "{what}");
            ran.entry(format).or_default().push(stem);
        }
    }
    // Each of the three formats was fetched in fixed function somewhere, so each answer above is
    // a leg that ran and not a profile that pulled the attribute.
    for format in [
        VertexFormat::Half4,
        VertexFormat::FloatRG11B10,
        VertexFormat::Float4,
    ] {
        assert!(
            ran.get(&format).is_some_and(|p| !p.is_empty()),
            "no profile fetched {format:?} in fixed function: {ran:?}"
        );
    }
}
