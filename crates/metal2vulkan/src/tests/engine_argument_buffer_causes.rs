//! Every cause of an argument-buffer handle refusal, reached.
//!
//! `Feature::ArgumentBufferTextures` covers several structures the handle domain does not lower
//! yet, and each refusal names the one it met (`Unsupported::cause`). One input per cause reaches
//! it, each compiled for moltenvk-m3 (for the device's lack, moltenvk-m3's device without one
//! storage feature at a time):
//!
//! - the owned fixture `engine/argument_buffer_or_bound`'s `aob_biased_sampler` (a sampler the
//!   source states with a level bias merged with an argument buffer's sampler);
//! - kernels of our own in LLVM text below, over the argument buffer `R` of a sampled texture
//!   `t`, a written texture `w`, a sampler `s` and a read cube `c` (and, merged with it, `Q` of a
//!   sampler or `D` of plain data at the same offset), one kernel per structure; the heap write of
//!   `w` meets the device's lack.
//!
//! `HandleDefinition` is met by a texture chosen between a bound one and one in a struct loaded whole
//! from a plain buffer in a block laid out after the choice (`k_handle_definition`), a load Metal's
//! compiler does not write; `memory::plan`'s tests assert each arm of the heap groups that names it on
//! hand-built bodies. A `phi` of two packs that hold one heap texture compiles and lowers as the load
//! it holds (`k_member_phi`).
//!
//! Each outcome is printed before any is judged, so one run names every cause. A buffer of no
//! layout read as a struct of handles at a constant offset, `engine/ubt_untyped_buffer_texture`'s
//! `ubt_cast`, compiles (`memory::handles::plain_keys`), and so does a bound texture sampled
//! through an argument buffer's sampler (`k_slot_heap_sampler`), and a texture read from a place no
//! metadata names: at an index past its member or in a buffer of no layout, through a pointer read
//! from memory, made from an integer or merged with one, or where one side of a merge holds a member
//! of another kind ([`LAYOUTLESS`]).
//!
//! No GPU is used.

use crate::device::profile::DeviceProfile;
use crate::device::{Device, VkFeature};
use crate::error::{Error, Feature, Needs};
use crate::pipeline::testing::{
    compile, description, engine_fixture, link_and_validate, llvm_assemble_text, profile,
    DATALAYOUT,
};

use super::engine_layoutless_handles::image_accesses;

fn assemble_text(body: &str) -> Vec<u8> {
    let text = format!(
        "target datalayout = \"{DATALAYOUT}\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n{body}"
    );
    llvm_assemble_text(&text)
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

define void @k_handle_definition(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(1) %plain) {{
entry:
  %odd = trunc i32 %gid to i1
  br i1 %odd, label %make, label %join
join:
  %t = phi ptr addrspace(1) [ %t1, %make ], [ %plain, %entry ]
{read}make:
  %pl = load {{ ptr addrspace(1), i32 }}, ptr addrspace(1) %out, align 8
  %t1 = extractvalue {{ ptr addrspace(1), i32 }} %pl, 0
  br label %join
}}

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
  %w = load i64, ptr addrspace(1) %out, align 8
  %g = zext i32 %gid to i64
  %x = xor i64 %w, %g
  %p = inttoptr i64 %x to ptr addrspace(2)
  %odd = trunc i32 %gid to i1
  %q = select i1 %odd, ptr addrspace(2) %r, ptr addrspace(2) %p
  %t = load ptr addrspace(1), ptr addrspace(2) %q, align 8
{read}}}

define void @k_nested_address(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %w = load i64, ptr addrspace(1) %out, align 8
  %g = zext i32 %gid to i64
  %x = xor i64 %w, %g
  %q = inttoptr i64 %x to ptr addrspace(2)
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

define void @k_plain_wide(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %o1 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 8
  %p = load ptr addrspace(1), ptr addrspace(1) %o1, align 8
  %o2 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 16
  %odd = trunc i32 %gid to i1
  %q = select i1 %odd, ptr addrspace(1) %o2, ptr addrspace(1) %p
  %v = load i32, ptr addrspace(1) %q, align 4
  %o3 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 32
  store i32 %v, ptr addrspace(1) %o3, align 4
  %o4 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 24
  %t = load ptr addrspace(1), ptr addrspace(1) %o4, align 8
{read}}}

define void @k_slot_heap_sampler(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(1) %plain) {{
  %ps = getelementptr inbounds i8, ptr addrspace(2) %r, i64 16
  %s = load ptr addrspace(2), ptr addrspace(2) %ps, align 8
  %sv = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %plain, ptr addrspace(2) %s, <2 x float> splat (float 5.000000e-01), i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %sx = extractvalue {{ <4 x float>, i8 }} %sv, 0
  store <4 x float> %sx, ptr addrspace(1) %out, align 16
  ret void
}}

define void @k_sampler_stored(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %bound) {{
  store ptr addrspace(2) %bound, ptr addrspace(1) %out, align 8
  ret void
}}

define void @k_heap_sampler_stored(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %ps = getelementptr inbounds i8, ptr addrspace(2) %r, i64 16
  %s = load ptr addrspace(2), ptr addrspace(2) %ps, align 8
  store ptr addrspace(2) %s, ptr addrspace(1) %out, align 8
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare {{ <4 x float>, i8 }} @air.read_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, i32, i32)
declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

!air.kernel = !{{!0, !11, !12, !13, !14, !15, !16, !17, !18, !19, !20, !25, !26, !27, !30, !36, !37}}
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
!27 = !{{ptr @k_plain_wide, !1, !2}}
!28 = !{{!3, !7, !8, !29}}
!29 = !{{i32 3, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !32, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}}
!30 = !{{ptr @k_handle_definition, !1, !23}}
!31 = !{{!3, !7, !8, !33}}
!32 = !{{i32 0, i32 8, i32 0, !"sampler", !"s0", !"air.indirect_argument", !34}}
!33 = !{{i32 3, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !35, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"D", !"air.arg_name", !"d"}}
!34 = !{{i32 0, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s0"}}
!35 = !{{i32 0, i32 16, i32 0, !"float4", !"v"}}
!36 = !{{ptr @k_sampler_stored, !1, !38}}
!37 = !{{ptr @k_heap_sampler_stored, !1, !2}}
!38 = !{{!3, !7, !8, !39}}
!39 = !{{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"bound"}}
"#
    )
}

/// An argument buffer whose metadata gives it no layout (no `air.struct_type_info`), its first
/// eight bytes read as a texture: read by an operation that states its access, and by one in the
/// form before AIR 2.0, which states none.
fn no_layout() -> String {
    let read = READ;
    format!(
        r#"define void @k_no_layout(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %t = load ptr addrspace(1), ptr addrspace(2) %r, align 8
{read}}}

define void @k_unstated_access(ptr addrspace(2) %r, ptr addrspace(1) %out, i32 %gid) {{
  %t = load ptr addrspace(1), ptr addrspace(2) %r, align 8
  %v = call <4 x float> @air.read_texture_2d_array.v4f32(ptr addrspace(1) %t, <2 x i32> zeroinitializer, i32 0, i32 0)
  store <4 x float> %v, ptr addrspace(1) %out, align 16
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare <4 x float> @air.read_texture_2d_array.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)

!air.kernel = !{{!0, !11}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!0 = !{{ptr @k_no_layout, !1, !2}}
!11 = !{{ptr @k_unstated_access, !1, !2}}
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
    let mut desc = description("moltenvk-m3").expect("description");
    desc.features.remove(&feature);
    Ok(Device::from_queries(desc)?.profile().clone())
}

/// The kernels that read a texture where no metadata names a member of its kind.
const LAYOUTLESS: [&str; 6] = [
    "k_member_kind",
    "k_member_kind_data",
    "k_member_offset",
    "k_pointer_roots",
    "k_not_argument_buffer",
    "k_nested_address",
];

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

/// Each structure's input reaches its cause, and the device's lack of a heap array's features is that
/// cause on each device that lacks one (at least one does).
#[test]
fn each_argument_buffer_refusal_names_its_cause() {
    let (text, no_layout, aob, ubt) = (
        assemble_text(&kernels()),
        assemble_text(&no_layout()),
        engine_fixture("argument_buffer_or_bound"),
        engine_fixture("ubt_untyped_buffer_texture"),
    );
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    let mut outcomes: Vec<(&str, &str, Result<(), Error>)> = vec![
        (
            "StaticAndHeap",
            "aob_biased_sampler",
            compile(&aob, "aob_biased_sampler", &m3).map(|_| ()),
        ),
        (
            "UnstatedAccess",
            "k_unstated_access",
            compile(&no_layout, "k_unstated_access", &m3).map(|_| ()),
        ),
    ];
    for (cause, entry) in [
        ("MixedAccess", "k_mixed_access"),
        ("MemoryLoadForm", "k_memory_load_form"),
        ("HandleDefinition", "k_handle_definition"),
    ] {
        outcomes.push((cause, entry, compile(&text, entry, &m3).map(|_| ())));
    }
    if let Err(e) = compile(&ubt, "ubt_cast", &m3) {
        panic!("ubt_cast, a buffer of no layout read at a constant offset, is refused: {e}");
    }
    if let Err(e) = compile(&text, "k_heap_cube", &m3) {
        panic!("an argument buffer's cube read by face is refused: {e}");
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

/// A texture read where no metadata names a member that holds one ([`LAYOUTLESS`], and an argument
/// buffer of no layout) is the 8 bytes there: each kernel compiles for moltenvk-m3, passes L3 and
/// accesses the image its one operation names.
#[test]
fn a_texture_no_metadata_names_is_the_bytes_read() {
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    let (text, no_layout) = (assemble_text(&kernels()), assemble_text(&no_layout()));
    let named = LAYOUTLESS.map(|entry| (&text, entry));
    for (lib, entry) in named.into_iter().chain([(&no_layout, "k_no_layout")]) {
        let a = compile(lib, entry, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let (_, words) = link_and_validate(&a, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert!(
            !image_accesses(&words).is_empty(),
            "{entry}: no image access"
        );
    }
}

/// A sampler goes into device memory straight from another argument buffer alone (Metal Shading
/// Language, 2.13.1): the store of an argument buffer's compiles, and the store of a bound one is
/// refused.
#[test]
fn a_bound_sampler_is_not_stored_into_device_memory() {
    let text = assemble_text(&kernels());
    let m3 = profile("moltenvk-m3").expect("profile");
    if let Err(e) = compile(&text, "k_heap_sampler_stored", &m3) {
        panic!("an argument buffer's sampler stored into device memory is refused: {e}");
    }
    let e = (compile(&text, "k_sampler_stored", &m3).map(|_| ()))
        .expect_err("a bound sampler stored into device memory compiles");
    assert!(format!("{e:?}").contains("HandleUse"), "{e}");
}

/// A member-wise `phi` of two packs that each hold the texture one load reads from an argument
/// buffer (`k_member_phi`) compiles for moltenvk-m3, passes L3, and lowers every image access as
/// the same body does with the texture taken from the load itself (`k_member_phi_direct`): the heap
/// groups follow the member's path through the `phi` as provenance resolves it.
#[test]
fn a_member_phi_of_one_heap_handle_lowers_as_its_load() {
    let text = assemble_text(&kernels());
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

/// A texture's member is known in a function that merges the address of the buffer it lies in with
/// an address loaded from memory, which makes every pointer into that buffer a device address: in
/// an argument buffer (`sps_arguments` of `engine/self_pointing_structs`, which reads a pointer
/// member or the same one of the struct it points to) and in a plain buffer (`k_plain_wide`). Both
/// compile for moltenvk-m3 and pass L3, with an image access each.
#[test]
fn a_texture_beside_a_merged_address_is_its_member() {
    let m3: DeviceProfile = profile("moltenvk-m3").expect("profile");
    for (lib, entry) in [
        (engine_fixture("self_pointing_structs"), "sps_arguments"),
        (assemble_text(&kernels()), "k_plain_wide"),
    ] {
        let a = compile(&lib, entry, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let (_, words) = link_and_validate(&a, &m3).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert!(
            !image_accesses(&words).is_empty(),
            "{entry}: no image access"
        );
    }
}
