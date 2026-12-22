//! Every cause of an argument-buffer handle refusal, reached.
//!
//! `Feature::ArgumentBufferTextures` covers several structures the handle domain does not lower
//! yet, and each refusal names the one it met (`Unsupported::cause`). One input per cause reaches
//! it, each compiled for moltenvk-m3 (for the device's lack, moltenvk-m3's device without one
//! storage feature at a time):
//!
//! - the owned fixture `engine/gmm_gated_members_merged`'s `gmm_textures` with `has_scene` true (a
//!   bound texture merged with an argument buffer's texture);
//! - kernels of our own in LLVM text below, over the argument buffer `R` of a sampled texture
//!   `t`, a written texture `w`, a sampler `s` and a read cube `c` (and, merged with it, `Q` of a
//!   sampler or `D` of plain data at the same offset), one kernel per structure (two for
//!   `MemberKind`: a sampler member and a plain-data member); the heap write of `w` meets the
//!   device's lack.
//!
//! `HandleDefinition` has no input: no IR is known to reach it through provenance and access
//! (`UNREACHED`). The heap groups still refuse what they cannot follow, and `memory::plan`'s tests
//! assert each of their arms that names it on hand-built bodies. A member-wise `phi` of two packs
//! that hold one heap texture compiles and lowers as the load it holds (`k_member_phi`).
//!
//! Each outcome is printed before any is judged, so one run names every cause. A buffer of no
//! layout read as a struct of handles at a constant offset, `engine/ubt_untyped_buffer_texture`'s
//! `ubt_cast`, compiles (`memory::handles::plain_keys`), and so does a bound texture sampled
//! through an argument buffer's sampler (`k_slot_heap_sampler`); a pointer loaded from such a buffer is
//! still `NotArgumentBuffer` (`k_not_argument_buffer`).
//!
//! `llvm-as` assembles the inputs; without it the test skips visibly. No GPU is used.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::SPIRV_WORDS;
use crate::device::profile::DeviceProfile;
use crate::device::{Device, DeviceDescription, VkFeature};
use crate::error::{ArgumentBufferCause, Error, Feature, Needs};
use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, meter, profile, AssembleError,
};

use super::engine_layoutless_handles::image_accesses;

const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

fn assemble_text(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let text = format!(
        "target datalayout = \"{DATALAYOUT}\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n{body}"
    );
    let dir = std::env::temp_dir().join(format!(
        "m2v-abcauses-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, &text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    assembled(name, r)
}

fn assemble_fixture(stem: &str) -> Option<Vec<u8>> {
    assembled(
        stem,
        llvm_assemble(&engine_dir().join(format!("{stem}.ll"))),
    )
}

fn assembled(name: &str, r: Result<Vec<u8>, AssembleError>) -> Option<Vec<u8>> {
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// A read of texture `%t` at `(gid, 0)` into `out[0]`, then `ret`.
const READ: &str = "  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %co = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %rv = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %co, <2 x i32> zeroinitializer, i32 0, i32 0)
  %rx = extractvalue { <4 x float>, i8 } %rv, 0
  store <4 x float> %rx, ptr addrspace(1) %out, align 16
  ret void
";

/// The kernels over `R`, each named for the structure its handle meets.
fn kernels() -> String {
    let read = READ;
    format!(
        r#"define void @k_heap_write(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %pw = getelementptr inbounds i8, ptr addrspace(2) %r, i64 8
  %w = load ptr addrspace(1), ptr addrspace(2) %pw, align 8
  %co = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %w, <2 x i32> %co, <4 x float> splat (float 1.000000e+00), i32 0, i32 2)
  ret void
}}

define void @k_mixed_access(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %t0 = load ptr addrspace(1), ptr addrspace(2) %r, align 8
  %pw = getelementptr inbounds i8, ptr addrspace(2) %r, i64 8
  %w = load ptr addrspace(1), ptr addrspace(2) %pw, align 8
  %odd = trunc i32 %gid to i1
  %h = select i1 %odd, ptr addrspace(1) %t0, ptr addrspace(1) %w
  %n = call i32 @air.get_width_texture_2d(ptr addrspace(1) %h, i32 0)
  %f = uitofp i32 %n to float
  %v = insertelement <4 x float> zeroinitializer, float %f, i64 0
  store <4 x float> %v, ptr addrspace(1) %out, align 16
  ret void
}}

define void @k_member_kind(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %q) {{
  %odd = trunc i32 %gid to i1
  %p = select i1 %odd, ptr addrspace(2) %r, ptr addrspace(2) %q
  %t = load ptr addrspace(1), ptr addrspace(2) %p, align 8
{read}}}

define void @k_member_kind_data(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %d) {{
  %odd = trunc i32 %gid to i1
  %p = select i1 %odd, ptr addrspace(2) %r, ptr addrspace(2) %d
  %t = load ptr addrspace(1), ptr addrspace(2) %p, align 8
{read}}}


define void @k_member_offset(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %i = zext i32 %gid to i64
  %pt = getelementptr inbounds {{ ptr addrspace(1) }}, ptr addrspace(2) %r, i64 %i, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
{read}}}

define void @k_memory_load_form(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %t = load atomic ptr addrspace(1), ptr addrspace(2) %r monotonic, align 8
{read}}}

define void @k_member_phi(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
entry:
  %t0 = load ptr addrspace(1), ptr addrspace(2) %r, align 8
  %odd = trunc i32 %gid to i1
  br i1 %odd, label %a, label %b
a:
  %a1 = insertvalue {{ ptr addrspace(1), i32 }} poison, ptr addrspace(1) %t0, 0
  %a2 = insertvalue {{ ptr addrspace(1), i32 }} %a1, i32 0, 1
  br label %j
b:
  %b1 = insertvalue {{ ptr addrspace(1), i32 }} poison, ptr addrspace(1) %t0, 0
  %b2 = insertvalue {{ ptr addrspace(1), i32 }} %b1, i32 1, 1
  br label %j
j:
  %ag = phi {{ ptr addrspace(1), i32 }} [ %a2, %a ], [ %b2, %b ]
  %t = extractvalue {{ ptr addrspace(1), i32 }} %ag, 0
{read}}}

define void @k_member_phi_direct(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
entry:
  %t0 = load ptr addrspace(1), ptr addrspace(2) %r, align 8
  %odd = trunc i32 %gid to i1
  br i1 %odd, label %a, label %b
a:
  %a1 = insertvalue {{ ptr addrspace(1), i32 }} poison, ptr addrspace(1) %t0, 0
  %a2 = insertvalue {{ ptr addrspace(1), i32 }} %a1, i32 0, 1
  br label %j
b:
  %b1 = insertvalue {{ ptr addrspace(1), i32 }} poison, ptr addrspace(1) %t0, 0
  %b2 = insertvalue {{ ptr addrspace(1), i32 }} %b1, i32 1, 1
  br label %j
j:
  %ag = phi {{ ptr addrspace(1), i32 }} [ %a2, %a ], [ %b2, %b ]
  %t = freeze ptr addrspace(1) %t0
{read}}}

define void @k_pointer_roots(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %p = load ptr addrspace(2), ptr addrspace(1) %out, align 8
  %odd = trunc i32 %gid to i1
  %q = select i1 %odd, ptr addrspace(2) %r, ptr addrspace(2) %p
  %t = load ptr addrspace(1), ptr addrspace(2) %q, align 8
{read}}}

define void @k_nested_address(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %p0 = load ptr addrspace(2), ptr addrspace(1) %out, align 8
  %o1 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 8
  %p1 = load ptr addrspace(2), ptr addrspace(1) %o1, align 8
  %odd = trunc i32 %gid to i1
  %q = select i1 %odd, ptr addrspace(2) %p0, ptr addrspace(2) %p1
  %t = load ptr addrspace(1), ptr addrspace(2) %q, align 8
{read}}}

define void @k_not_argument_buffer(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %p = load ptr addrspace(2), ptr addrspace(1) %out, align 8
  %t = load ptr addrspace(1), ptr addrspace(2) %p, align 8
{read}}}

define void @k_heap_cube(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %pc = getelementptr inbounds i8, ptr addrspace(2) %r, i64 24
  %c = load ptr addrspace(1), ptr addrspace(2) %pc, align 8
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %co = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %rv = call {{ <4 x float>, i8 }} @air.read_texture_cube.v4f32(ptr addrspace(1) %c, ptr addrspace(2) %rs, <2 x i32> %co, i32 0, i32 0, i32 1)
  %rx = extractvalue {{ <4 x float>, i8 }} %rv, 0
  store <4 x float> %rx, ptr addrspace(1) %out, align 16
  ret void
}}

define void @k_slot_heap_sampler(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(1) %plain) {{
  %ps = getelementptr inbounds i8, ptr addrspace(2) %r, i64 16
  %s = load ptr addrspace(2), ptr addrspace(2) %ps, align 8
  %sv = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %plain, ptr addrspace(2) %s, <2 x float> splat (float 5.000000e-01), i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %sx = extractvalue {{ <4 x float>, i8 }} %sv, 0
  store <4 x float> %sx, ptr addrspace(1) %out, align 16
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare {{ <4 x float>, i8 }} @air.read_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, i32, i32)
declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

!air.kernel = !{{!0, !11, !12, !13, !14, !15, !16, !17, !18, !19, !20, !25, !26}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!0 = !{{ptr @k_heap_write, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"texture2d<float, sample>", !"t", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"texture2d<float, write>", !"w", !"air.indirect_argument", !6, i32 16, i32 8, i32 0, !"sampler", !"s", !"air.indirect_argument", !21, i32 24, i32 8, i32 0, !"texturecube<float, read>", !"c", !"air.indirect_argument", !22}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!6 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"w"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
!11 = !{{ptr @k_mixed_access, !1, !2}}
!12 = !{{ptr @k_member_kind, !1, !28}}
!13 = !{{ptr @k_member_offset, !1, !2}}
!14 = !{{ptr @k_memory_load_form, !1, !2}}
!15 = !{{ptr @k_member_phi, !1, !2}}
!16 = !{{ptr @k_pointer_roots, !1, !2}}
!17 = !{{ptr @k_nested_address, !1, !2}}
!18 = !{{ptr @k_not_argument_buffer, !1, !2}}
!19 = !{{ptr @k_heap_cube, !1, !2}}
!20 = !{{ptr @k_slot_heap_sampler, !1, !23}}
!21 = !{{i32 2, !"air.sampler", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}}
!22 = !{{i32 3, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"c"}}
!23 = !{{!3, !7, !8, !24}}
!24 = !{{i32 3, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"plain"}}
!25 = !{{ptr @k_member_kind_data, !1, !31}}
!26 = !{{ptr @k_member_phi_direct, !1, !2}}
!28 = !{{!3, !7, !8, !29}}
!29 = !{{i32 3, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !32, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}}
!31 = !{{!3, !7, !8, !33}}
!32 = !{{i32 0, i32 8, i32 0, !"sampler", !"s0", !"air.indirect_argument", !34}}
!33 = !{{i32 3, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !35, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"D", !"air.arg_name", !"d"}}
!34 = !{{i32 0, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s0"}}
!35 = !{{i32 0, i32 16, i32 0, !"float4", !"v"}}
"#
    )
}

/// An argument buffer whose metadata gives it no layout (no `air.struct_type_info`), its first
/// eight bytes read as a texture.
fn no_layout() -> String {
    let read = READ;
    format!(
        r#"define void @k_no_layout(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %t = load ptr addrspace(1), ptr addrspace(2) %r, align 8
{read}}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{{!0}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!0 = !{{ptr @k_no_layout, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// moltenvk-m3's device without `feature`, or its refusal where that device is below the floor.
fn m3_without(feature: VkFeature) -> Result<DeviceProfile, Error> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/moltenvk-m3.json");
    let text = std::fs::read_to_string(path).expect("profile");
    let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    desc.features.remove(&feature);
    Ok(Device::from_queries(desc)?.profile().clone())
}

/// The cause `e` names, printed as a log line prints it: `None` for an error that is no
/// `ArgumentBufferTextures` refusal with a cause.
fn cause_of(e: &Error) -> Option<String> {
    match e {
        Error::Unsupported(u) if u.feature == Feature::ArgumentBufferTextures => {
            u.cause.as_ref().map(|c| c.to_string())
        }
        _ => None,
    }
}

/// The causes no IR is known to reach through provenance and access, each with why it has no input.
/// An input that reaches one belongs among the inputs below, and the cause leaves this list.
const UNREACHED: [(ArgumentBufferCause, &str); 1] = [(
    ArgumentBufferCause::HandleDefinition,
    "no IR known to reach it through provenance and access",
)];

/// Each structure's input reaches its cause, no input reaches a cause of [`UNREACHED`], and the
/// device's lack of a heap array's features is that cause on each device that lacks one (at least
/// one does).
#[test]
fn each_argument_buffer_refusal_names_its_cause() {
    let (Some(text), Some(no_layout), Some(gmm), Some(ubt)) = (
        assemble_text("abc_causes", &kernels()),
        assemble_text("abc_no_layout", &no_layout()),
        assemble_fixture("gmm_gated_members_merged"),
        assemble_fixture("ubt_untyped_buffer_texture"),
    ) else {
        return;
    };
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    let has_scene = FunctionConstantValues::defaults()
        .with_index(0, FunctionConstantValue::new(DataType::Bool, [1u8]));
    let gmm_textures = compile_bitcode(
        &gmm,
        EntryRef::Name("gmm_textures"),
        &has_scene,
        &m3,
        &LoweringInputs::new(),
        &mut meter(),
        SPIRV_WORDS,
    )
    .map(|_| ());
    let mut outcomes: Vec<(&str, &str, Result<(), Error>)> = vec![
        ("StaticAndHeap", "gmm_textures", gmm_textures),
        (
            "NoLayout",
            "k_no_layout",
            compile(&no_layout, "k_no_layout", &m3).map(|_| ()),
        ),
    ];
    for (cause, entry) in [
        ("MemberKind", "k_member_kind"),
        ("MemberKind", "k_member_kind_data"),
        ("MixedAccess", "k_mixed_access"),
        ("MemoryLoadForm", "k_memory_load_form"),
        ("MemberOffset", "k_member_offset"),
        ("PointerRoots", "k_pointer_roots"),
        ("NotArgumentBuffer", "k_not_argument_buffer"),
        ("NestedAddress", "k_nested_address"),
        ("HeapCube", "k_heap_cube"),
    ] {
        outcomes.push((cause, entry, compile(&text, entry, &m3).map(|_| ())));
    }
    if let Err(e) = compile(&ubt, "ubt_cast", &m3) {
        panic!("ubt_cast, a buffer of no layout read at a constant offset, is refused: {e}");
    }
    if let Err(e) = compile(&text, "k_slot_heap_sampler", &m3) {
        panic!("a bound texture through an argument buffer's sampler is refused: {e}");
    }
    let mut failed = Vec::new();
    for (cause, entry, outcome) in &outcomes {
        let line = match outcome {
            Ok(()) => format!("{cause}: {entry}: compiled"),
            Err(e) => format!("{cause}: {entry}: {e}"),
        };
        eprintln!("{line}");
        let named = outcome.as_ref().err().and_then(cause_of);
        if named.as_deref() != Some(*cause) {
            failed.push(line);
        }
    }
    for (cause, why) in UNREACHED {
        let cause = format!("{cause:?}");
        eprintln!("{cause}: {why}");
        for (_, entry, outcome) in &outcomes {
            if outcome.as_ref().err().and_then(cause_of).as_deref() == Some(cause.as_str()) {
                failed.push(format!("{cause}: reached by {entry}"));
            }
        }
    }
    // The heap arrays' features: the heap write of `w` on moltenvk-m3's device without each
    // storage feature its class needs (every committed profile has them all), where that device
    // is above the floor, is refused for the device's lack and names the cause; at least one is.
    let mut lacking = 0;
    for feature in [
        VkFeature::ShaderStorageImageWriteWithoutFormat,
        VkFeature::ShaderStorageImageArrayNonUniformIndexing,
        VkFeature::DescriptorBindingStorageImageUpdateAfterBind,
    ] {
        let p = match m3_without(feature) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("HeapFeatures: moltenvk-m3 without {feature:?}: no device: {e}");
                continue;
            }
        };
        let outcome = compile(&text, "k_heap_write", &p).map(|_| ());
        let line = match &outcome {
            Ok(()) => format!("HeapFeatures: moltenvk-m3 without {feature:?}: compiled"),
            Err(e) => format!("HeapFeatures: moltenvk-m3 without {feature:?}: {e}"),
        };
        eprintln!("{line}");
        match &outcome {
            Ok(()) => {}
            Err(e @ Error::Unsupported(u))
                if u.feature == Feature::ArgumentBufferTextures
                    && matches!(u.needs, Needs::AnyOf(_))
                    && cause_of(e).as_deref() == Some("HeapFeatures") =>
            {
                lacking += 1
            }
            Err(_) => failed.push(line),
        }
    }
    if lacking == 0 {
        failed
            .push("HeapFeatures: no device without a storage feature refused k_heap_write".into());
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A member-wise `phi` of two packs that each hold the texture one load reads from an argument
/// buffer (`k_member_phi`) compiles for moltenvk-m3, passes L3, and lowers every image access as
/// the same body does with the texture taken from the load itself (`k_member_phi_direct`): the heap
/// groups follow the member's path through the `phi` as provenance resolves it.
#[test]
fn a_member_phi_of_one_heap_handle_lowers_as_its_load() {
    let Some(text) = assemble_text("abc_member_phi", &kernels()) else {
        return;
    };
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    let accesses = |entry: &str| {
        let a = compile(&text, entry, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let (_, words) = link_and_validate(&a, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        image_accesses(&words)
    };
    let direct = accesses("k_member_phi_direct");
    assert!(!direct.is_empty(), "k_member_phi_direct: no image access");
    assert_eq!(accesses("k_member_phi"), direct);
}
