//! An argument buffer's `read_write` texture updated by a texture atomic
//! (`atomic_fetch_min_explicit`, `atomic_fetch_max_explicit`).
//!
//! A texture atomic goes through the `R32ui` (or, for an `int` texture, `R32i`) class of its
//! group's shape, an element of the same set-1 storage array as the formatless class, because a
//! Vulkan image atomic needs the declared format (VUID-StandaloneSpirv-OpImageTexelPointer-04658)
//! and Metal's atomics take an `R32Uint` or `R32Sint` texture. The group's reads and writes stay
//! on its formatless class, as the descriptor holds the member's own view; a device without the
//! formatless storage features it needs refuses the group. No GPU is used; `llvm-as` assembles
//! the kernels, and without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_word_phases::identity_profiles;
use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::error::{Capability, Error, Feature, Needs};
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ResourceKind, SampledType, StorageFormatClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble, AssembleError};
use crate::spv::Op;
use crate::vk;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// A shape of heap texture a kernel updates: the kernel names' suffix, the Metal type of the
/// argument buffer's member, the AIR texture name, the class dimension and arrayedness it is, and
/// the arguments of its atomic call after the texture and its declaration's types (the texel of
/// the thread's `gid` is `(gid, 0)`, of layer 0 where the shape has layers).
struct Shape {
    suffix: &'static str,
    metal: &'static str,
    air: &'static str,
    dim: ImageDim,
    arrayed: bool,
    call: &'static str,
    types: &'static str,
}

const SHAPES: [Shape; 3] = [
    Shape {
        suffix: "",
        metal: "texture2d_array",
        air: "texture_2d_array",
        dim: ImageDim::D2,
        arrayed: true,
        call: "<2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3",
        types: "<2 x i32>, i32, <4 x i32>, i32, i32",
    },
    Shape {
        suffix: "_d2",
        metal: "texture2d",
        air: "texture_2d",
        dim: ImageDim::D2,
        arrayed: false,
        call: "<2 x i32> %c, <4 x i32> %v, i32 0, i32 3",
        types: "<2 x i32>, <4 x i32>, i32, i32",
    },
    Shape {
        suffix: "_buf",
        metal: "texture_buffer",
        air: "texture_buffer_1d",
        dim: ImageDim::Buffer,
        arrayed: false,
        call: "i32 %gid, <4 x i32> %v, i32 0, i32 3",
        types: "i32, <4 x i32>, i32, i32",
    },
];

/// The kernels over the `<shape>_<T, read_write>` argument buffer 0 holds, for `T` `uint`
/// (`sign` `u`) or `int` (`s`): `heap_atomic_min_<sign><suffix>` and
/// `heap_atomic_max_<sign><suffix>` take the minimum and the maximum of texel `gid` of the shape
/// and `gid`, and store the old texel at buffer 1's `gid`.
fn kernels_text(sign: char, shape: &Shape) -> String {
    let ty = match sign {
        'u' => "uint",
        _ => "int",
    };
    let Shape {
        suffix,
        metal,
        air,
        call,
        types,
        ..
    } = shape;
    let entry = |op: &str| {
        format!(
            r#"define void @heap_atomic_{op}_{sign}{suffix}(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %v = insertelement <4 x i32> zeroinitializer, i32 %gid, i64 0
  %o = call <4 x i32> @air.atomic_fetch_{op}_explicit_{air}.{sign}.v4i32(ptr addrspace(1) %t, {call})
  %old = extractelement <4 x i32> %o, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %old, ptr addrspace(1) %p, align 4
  ret void
}}
declare <4 x i32> @air.atomic_fetch_{op}_explicit_{air}.{sign}.v4i32(ptr addrspace(1), {types})
"#
        )
    };
    format!(
        r#"%struct.T = type {{ ptr addrspace(1) }}
{min}{max}!air.kernel = !{{!20, !21}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!20 = !{{ptr @heap_atomic_min_{sign}{suffix}, !1, !2}}
!21 = !{{ptr @heap_atomic_max_{sign}{suffix}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"{metal}<{ty}, read_write>", !"t", !"air.indirect_argument", !5}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"{metal}<{ty}, read_write>", !"air.arg_name", !"t"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"{ty}", !"air.arg_name", !"dst"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#,
        min = entry("min"),
        max = entry("max"),
    )
}

/// Kernels over the `texture2d_array<uint, read_write>` argument buffer 0 holds:
/// `heap_rw_atomic` reads texel `(gid, 0)` of layer 0, writes it plus one at `(gid, 1)`, and takes
/// the minimum of `(gid, 0)` and `gid`; `heap_rw` reads and writes as it does, with no atomic.
const READ_WRITE: &str = r#"%struct.T = type { ptr addrspace(1) }
define void @heap_rw_atomic(ptr addrspace(2) %r, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %d = insertelement <2 x i32> <i32 0, i32 1>, i32 %gid, i64 0
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %x = call { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, <2 x i32> %c, i32 0, <2 x i32> zeroinitializer, i32 0, i32 3)
  %xv = extractvalue { <4 x i32>, i8 } %x, 0
  %y = add <4 x i32> %xv, <i32 1, i32 1, i32 1, i32 1>
  call void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1) %t, <2 x i32> %d, i32 0, <4 x i32> %y, i32 0, i32 3)
  %v = insertelement <4 x i32> zeroinitializer, i32 %gid, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1) %t, <2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3)
  ret void
}
define void @heap_rw(ptr addrspace(2) %r, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %d = insertelement <2 x i32> <i32 0, i32 1>, i32 %gid, i64 0
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %x = call { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, <2 x i32> %c, i32 0, <2 x i32> zeroinitializer, i32 0, i32 3)
  %xv = extractvalue { <4 x i32>, i8 } %x, 0
  %y = add <4 x i32> %xv, <i32 1, i32 1, i32 1, i32 1>
  call void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1) %t, <2 x i32> %d, i32 0, <4 x i32> %y, i32 0, i32 3)
  ret void
}
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)
declare void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
declare <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
!air.kernel = !{!20, !21}
!air.version = !{!9}
!air.language_version = !{!10}
!20 = !{ptr @heap_rw_atomic, !1, !2}
!21 = !{ptr @heap_rw, !1, !2}
!1 = !{}
!2 = !{!3, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"t", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"t"}
!8 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// A kernel over the two `texture2d_array<uint, read_write>` members argument buffer 0 holds, two
/// heap groups of one shape and numeric type: `heap_two_groups` takes the minimum of texel
/// `(gid, 0)` of `a` and `gid`, and writes `gid` at texel `(gid, 0)` of `b`.
const TWO_GROUPS: &str = r#"%struct.T2 = type { ptr addrspace(1), ptr addrspace(1) }
define void @heap_two_groups(ptr addrspace(2) %r, i32 %gid) {
  %pa = getelementptr inbounds %struct.T2, ptr addrspace(2) %r, i64 0, i32 0
  %a = load ptr addrspace(1), ptr addrspace(2) %pa, align 8
  %pb = getelementptr inbounds %struct.T2, ptr addrspace(2) %r, i64 0, i32 1
  %b = load ptr addrspace(1), ptr addrspace(2) %pb, align 8
  %c = insertelement <2 x i32> zeroinitializer, i32 %gid, i64 0
  %v = insertelement <4 x i32> zeroinitializer, i32 %gid, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1) %a, <2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3)
  call void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1) %b, <2 x i32> %c, i32 0, <4 x i32> %v, i32 0, i32 3)
  ret void
}
declare void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
declare <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
!air.kernel = !{!20}
!air.version = !{!9}
!air.language_version = !{!10}
!20 = !{ptr @heap_two_groups, !1, !2}
!1 = !{}
!2 = !{!3, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T2", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"a", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"b", !"air.indirect_argument", !6}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"a"}
!6 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"b"}
!8 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// A function of `stage` (`kernel` or `fragment`) named `heap_views` over the
/// `texture_buffer<uint, read_write>` and the `texture_buffer<float, read_write>` argument buffer 0
/// holds, both used at texel `%i`: it reads the `uint` one, adds 1 to that texel where `atomic`,
/// fences, reads it again and stores or returns both reads, and writes the `float` one where
/// `write`.
fn views_text(stage: &str, atomic: bool, write: bool) -> String {
    let kernel = stage == "kernel";
    let (result, args, begin, end) = match kernel {
        true => (
            "void",
            "ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %i",
            "",
            "  store <2 x i32> %both, ptr addrspace(1) %dst, align 8\n  ret void\n",
        ),
        false => (
            "<4 x float>",
            "<4 x float> %position, ptr addrspace(2) %r",
            "  %x = extractelement <4 x float> %position, i64 0\n\
             \x20 %i = call i32 @air.convert.u.i32.f.f32(float %x)\n",
            "  %f = call <2 x float> @air.convert.f.v2f32.u.v2i32(<2 x i32> %both)\n\
             \x20 %c = shufflevector <2 x float> %f, <2 x float> zeroinitializer, \
             <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
             \x20 ret <4 x float> %c\n",
        ),
    };
    let add = match atomic {
        true => {
            "  %o = call <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32(\
             ptr addrspace(1) %t, i32 %i, <4 x i32> <i32 1, i32 1, i32 1, i32 1>, i32 0, i32 3)\n\
             \x20 call void @air.fence_texture_buffer_1d(ptr addrspace(1) %t)\n"
        }
        false => "",
    };
    let store = match write {
        true => {
            "  call void @air.write_texture_buffer_1d.v4f32(ptr addrspace(1) %w, i32 %i, \
             <4 x float> zeroinitializer, i32 3)\n"
        }
        false => "",
    };
    let (outputs, inputs) = match kernel {
        true => (
            "!1 = !{}\n",
            "!2 = !{!3, !7, !8}\n\
             !7 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, \
             !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, \
             !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"uint2\", \
             !\"air.arg_name\", !\"dst\"}\n\
             !8 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", \
             !\"air.arg_name\", !\"i\"}\n",
        ),
        false => (
            "!1 = !{!11}\n!11 = !{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", \
             !\"float4\"}\n",
            "!2 = !{!7, !3}\n\
             !7 = !{i32 0, !\"air.position\", !\"air.center\", !\"air.no_perspective\", \
             !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}\n",
        ),
    };
    let at = u32::from(!kernel);
    format!(
        r#"%struct.V = type {{ ptr addrspace(1), ptr addrspace(1) }}
define {result} @heap_views({args}) {{
{begin}  %pt = getelementptr inbounds %struct.V, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %pw = getelementptr inbounds %struct.V, ptr addrspace(2) %r, i64 0, i32 1
  %w = load ptr addrspace(1), ptr addrspace(2) %pw, align 8
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %ra = call {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, i32 %i, i32 3)
  %va = extractvalue {{ <4 x i32>, i8 }} %ra, 0
{add}  %rb = call {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, i32 %i, i32 3)
  %vb = extractvalue {{ <4 x i32>, i8 }} %rb, 0
{store}  %both = shufflevector <4 x i32> %va, <4 x i32> %vb, <2 x i32> <i32 0, i32 4>
{end}}}
declare ptr addrspace(2) @air.get_read_sampler()
declare i32 @air.convert.u.i32.f.f32(float)
declare <2 x float> @air.convert.f.v2f32.u.v2i32(<2 x i32>)
declare void @air.fence_texture_buffer_1d(ptr addrspace(1))
declare {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1), ptr addrspace(2), i32, i32)
declare void @air.write_texture_buffer_1d.v4f32(ptr addrspace(1), i32, <4 x float>, i32)
declare <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, <4 x i32>, i32, i32)
!air.{stage} = !{{!20}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!20 = !{{ptr @heap_views, !1, !2}}
{outputs}{inputs}!3 = !{{i32 {at}, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"V", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"texture_buffer<uint, read_write>", !"t", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"texture_buffer<float, read_write>", !"w", !"air.indirect_argument", !6}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture_buffer<uint, read_write>", !"air.arg_name", !"t"}}
!6 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.arg_type_name", !"texture_buffer<float, read_write>", !"air.arg_name", !"w"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// The kernels of `sign` over `shape`, assembled; `None` where `llvm-as` is missing.
fn kernels(sign: char, shape: &Shape) -> Option<Vec<u8>> {
    assemble(&kernels_text(sign, shape))
}

/// `text` after the header, assembled; `None` where `llvm-as` is missing.
fn assemble(text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-heap-atomics-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{text}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernels: {why}"),
    }
}

/// What `entry` of `bc` compiles to on profile `p` (named `stem`): the heap classes it declares,
/// each as its access, dimension, whether it is arrayed, numeric type and format class, and the
/// number of each of `ops` in its module; the compile passes L3.
fn compiled_on(
    bc: &[u8],
    entry: &str,
    ops: &[Op],
    (stem, p): (&str, &DeviceProfile),
) -> (Classes, Vec<usize>) {
    let (a, _, _) = compile_kept(bc, entry, p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    let (_, words) =
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
    let linked = link(&[&a], &LinkInputs::standalone(), p)
        .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    let mut got: Classes = linked
        .table
        .bindings
        .keys()
        .filter_map(|k| match k.kind {
            ResourceKind::Heap(HandleClass::Image(c)) => {
                Some((c.access, c.dim, c.arrayed, c.sampled_type, c.format))
            }
            _ => None,
        })
        .collect();
    got.sort();
    let mut counts = vec![0; ops.len()];
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        assert!(n > 0, "{stem}: a zero-length instruction");
        for (count, op) in counts.iter_mut().zip(ops) {
            if words[at] & 0xffff == *op as u32 {
                *count += 1;
            }
        }
        at += n;
    }
    (got, counts)
}

/// [`compiled_on`] on every profile the identity domains derive.
fn compiled(bc: &[u8], entry: &str, ops: &[Op]) -> Vec<(String, Classes, Vec<usize>)> {
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    (profiles.into_iter())
        .map(|(stem, p)| {
            let (got, counts) = compiled_on(bc, entry, ops, (&stem, &p));
            (stem, got, counts)
        })
        .collect()
}

type Classes = Vec<(ImageAccess, ImageDim, bool, SampledType, StorageFormatClass)>;

/// A texture atomic on a heap texture is an atomic of its texel type on the `R32ui` (`uint`) or
/// `R32i` (`int`) class of its shape (an array, a plain 2D texture, a texture buffer): on every
/// profile the identity domains derive, the min and max kernels of each declare that class and
/// not the shape's formatless one, and hold one `OpAtomic{U,S}{Min,Max}` of the matching
/// signedness and none of the other.
#[test]
fn a_heap_texture_atomic_is_the_r32_class_of_its_shape_and_its_signs_op() {
    for shape in &SHAPES {
        for (sign, texel, format, min, max, other_min, other_max) in [
            (
                'u',
                SampledType::Uint,
                vk::Format::R32_UINT,
                Op::AtomicUMin,
                Op::AtomicUMax,
                Op::AtomicSMin,
                Op::AtomicSMax,
            ),
            (
                's',
                SampledType::Sint,
                vk::Format::R32_SINT,
                Op::AtomicSMin,
                Op::AtomicSMax,
                Op::AtomicUMin,
                Op::AtomicUMax,
            ),
        ] {
            let Some(bc) = kernels(sign, shape) else {
                return;
            };
            let class = |format| {
                (
                    ImageAccess::Storage,
                    shape.dim,
                    shape.arrayed,
                    texel,
                    format,
                )
            };
            let (r32, formatless) = (
                class(StorageFormatClass::Format(format)),
                class(StorageFormatClass::Unknown),
            );
            for (entry, op, other) in [
                (
                    format!("heap_atomic_min_{sign}{}", shape.suffix),
                    min,
                    other_min,
                ),
                (
                    format!("heap_atomic_max_{sign}{}", shape.suffix),
                    max,
                    other_max,
                ),
            ] {
                for (stem, got, counts) in compiled(&bc, &entry, &[op, other]) {
                    assert!(got.contains(&r32), "{stem}: {entry}: {got:?}");
                    assert!(!got.contains(&formatless), "{stem}: {entry}: {got:?}");
                    assert_eq!(counts[0], 1, "{stem}: {entry}: {op:?}");
                    assert_eq!(counts[1], 0, "{stem}: {entry}: {other:?}");
                }
            }
        }
    }
}

/// The `uint` array classes of `got`, `R32ui` and formatless, that it holds.
fn uint_array_classes(got: &Classes) -> (bool, bool) {
    let class = |format| {
        (
            ImageAccess::Storage,
            ImageDim::D2,
            true,
            SampledType::Uint,
            format,
        )
    };
    (
        got.contains(&class(StorageFormatClass::Format(vk::Format::R32_UINT))),
        got.contains(&class(StorageFormatClass::Unknown)),
    )
}

/// A group that reads, writes and updates keeps its reads and writes on its formatless class and
/// its atomic on the `R32ui` class: on every profile the identity domains derive where `heap_rw`
/// (the same reads and writes, no atomic) compiles, `heap_rw_atomic` compiles, links and validates
/// with one `OpAtomicUMin` and declares both classes, and where `heap_rw` is refused so is
/// `heap_rw_atomic`, with the same `ArgumentBufferTextures` refusal (no fallback to the `R32`
/// class alone: the descriptor holds the member's own view). At least one profile takes each.
#[test]
fn a_heap_group_that_reads_writes_and_updates_reads_through_its_formatless_class() {
    let Some(bc) = assemble(READ_WRITE) else {
        return;
    };
    let (mut both, mut refused) = (0, 0);
    for (stem, p) in identity_profiles() {
        match compile_kept(&bc, "heap_rw", &p) {
            Ok(_) => {
                let (got, counts) =
                    compiled_on(&bc, "heap_rw_atomic", &[Op::AtomicUMin], (&stem, &p));
                assert_eq!(uint_array_classes(&got), (true, true), "{stem}: {got:?}");
                assert_eq!(counts[0], 1, "{stem}");
                both += 1;
            }
            Err(plain) => {
                let atomic = compile_kept(&bc, "heap_rw_atomic", &p).map(|_| ());
                assert_eq!(atomic, Err(plain), "{stem}: heap_rw_atomic");
                refused += 1;
            }
        }
    }
    assert!(both > 0, "no profile reads through the formatless class");
    assert!(refused > 0, "no profile refuses the formatless reads");
}

/// One function's atomic group and plain storage group of the same shape and numeric type: on
/// every profile the identity domains derive, `heap_two_groups` declares the `R32ui` class and the
/// formatless one, compiles, links and validates, with one `OpAtomicUMin`.
#[test]
fn an_atomic_heap_group_and_a_plain_one_of_its_shape_share_a_function() {
    let Some(bc) = assemble(TWO_GROUPS) else {
        return;
    };
    for (stem, got, counts) in compiled(&bc, "heap_two_groups", &[Op::AtomicUMin]) {
        assert_eq!(uint_array_classes(&got), (true, true), "{stem}: {got:?}");
        assert_eq!(counts[0], 1, "{stem}");
    }
}

/// Where the device has neither formatless storage feature, a group that reads, writes and updates
/// atomically is refused, as its reads and writes are without the atomic: on every committed
/// profile `Device::from_queries` derives as a Vulkan 1.2 context without
/// `VK_KHR_format_feature_flags2` and without `shaderStorageImageReadWithoutFormat` and
/// `shaderStorageImageWriteWithoutFormat` (so no route to a read or write without a format), both
/// `heap_rw_atomic` and `heap_rw` are `Unsupported{ArgumentBufferTextures}` naming both features,
/// and never an `R32` class read in another format than its member's.
#[test]
fn a_heap_group_that_reads_writes_and_updates_is_refused_without_formatless_storage() {
    let Some(bc) = assemble(READ_WRITE) else {
        return;
    };
    let stems = crate::spirv::testing::committed_profiles().expect("profiles");
    let mut refused = 0;
    for (stem, _) in &stems {
        let mut desc = crate::pipeline::testing::description_at_1_2(stem, false)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        desc.features
            .remove(&VkFeature::ShaderStorageImageReadWithoutFormat);
        desc.features
            .remove(&VkFeature::ShaderStorageImageWriteWithoutFormat);
        desc.features.remove(&VkFeature::PipelineRobustness);
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let p = device.profile();
        for entry in ["heap_rw_atomic", "heap_rw"] {
            let Err(Error::Unsupported(u)) = compile_kept(&bc, entry, p) else {
                panic!("{stem}: {entry}: not refused as unsupported");
            };
            assert_eq!(
                u.feature,
                Feature::ArgumentBufferTextures,
                "{stem}: {entry}"
            );
            let Needs::AnyOf(ways) = &u.needs else {
                panic!("{stem}: {entry}: {:?}", u.needs);
            };
            for feature in [
                VkFeature::ShaderStorageImageReadWithoutFormat,
                VkFeature::ShaderStorageImageWriteWithoutFormat,
            ] {
                let named = ways
                    .iter()
                    .any(|way| way.contains(&Capability::Feature(feature)));
                assert!(named, "{stem}: {entry}: {feature:?}: {ways:?}");
            }
        }
        refused += 1;
    }
    assert_eq!(refused, stems.len(), "every committed profile is refused");
    eprintln!("{refused} of {} profiles", stems.len());
}

/// A device that does not offer the `R32` format for the atomic usage of the shape (a storage
/// image's `StorageImageAtomic`, a texture buffer's `StorageTexelBufferAtomic`) refuses a heap
/// texture atomic naming the format and the usage: on every profile the identity domains derive,
/// with `R32_UINT` and `R32_SINT` stripped of both usages, each kernel of each shape and
/// signedness is `Unsupported{Format}` needing exactly that format and usage.
#[test]
fn a_heap_texture_atomic_is_refused_where_the_device_lacks_the_r32_atomic_usage() {
    use crate::device::requirements::FormatUsage;
    use vk::FormatFeatureFlags2 as F;
    let stems = crate::spirv::testing::committed_profiles().expect("profiles");
    let mut refused = 0;
    for (stem, _) in &stems {
        let mut desc = crate::pipeline::testing::description(stem).expect("description");
        desc.features.remove(&VkFeature::PipelineRobustness);
        for format in [vk::Format::R32_UINT, vk::Format::R32_SINT] {
            if let Some(f) = desc.formats.formats.get_mut(&format) {
                f.optimal_tiling = f.optimal_tiling.difference(F::STORAGE_IMAGE_ATOMIC);
                f.buffer = f.buffer.difference(F::STORAGE_TEXEL_BUFFER_ATOMIC);
            }
        }
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let p = device.profile();
        for shape in &SHAPES {
            for (sign, format) in [('u', vk::Format::R32_UINT), ('s', vk::Format::R32_SINT)] {
                let Some(bc) = kernels(sign, shape) else {
                    return;
                };
                let usage = match shape.dim {
                    ImageDim::Buffer => FormatUsage::StorageTexelBufferAtomic,
                    _ => FormatUsage::StorageImageAtomic,
                };
                let entry = format!("heap_atomic_min_{sign}{}", shape.suffix);
                let Err(Error::Unsupported(u)) = compile_kept(&bc, &entry, p) else {
                    panic!("{stem}: {entry}: not refused as unsupported");
                };
                assert_eq!(u.feature, Feature::Format, "{stem}: {entry}");
                assert_eq!(
                    u.needs,
                    Needs::AnyOf(vec![vec![Capability::Format { format, usage }]]),
                    "{stem}: {entry}"
                );
                refused += 1;
            }
        }
    }
    // Every committed profile, each of the 3 shapes and 2 signednesses.
    assert_eq!(refused, stems.len() * 6, "every kernel on every profile");
}

/// The variables of `words` at `(set, binding)`, and those of them decorated `decoration`.
fn at_binding(
    words: &[u32],
    (set, binding): (u32, u32),
    decoration: crate::spv::Decoration,
) -> (Vec<u32>, Vec<u32>) {
    use crate::spv::Decoration;
    let mut decorations = std::collections::BTreeSet::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        assert!(n > 0, "a zero-length instruction");
        if words[at] & 0xffff == Op::Decorate as u32 {
            let value = if n > 3 { words[at + 3] } else { 0 };
            decorations.insert((words[at + 1], words[at + 2], value));
        }
        at += n;
    }
    let has = |id: u32, d: Decoration, value: u32| decorations.contains(&(id, d as u32, value));
    let variables: Vec<u32> = (decorations.iter())
        .filter(|&&(id, d, value)| {
            d == Decoration::Binding as u32
                && value == binding
                && has(id, Decoration::DescriptorSet, set)
        })
        .map(|(id, _, _)| *id)
        .collect();
    let decorated = (variables.iter().copied())
        .filter(|id| has(*id, decoration, 0))
        .collect();
    (variables, decorated)
}

/// Two storage arrays of set 1's one storage texel-buffer binding that may hold the same texture
/// (the `R32ui` class of a texture atomic, and the formatless class its group is read through) are
/// both `Aliased` where the module writes one: without it a consumer may take the read after the
/// atomic for the read before it (SPIR-V 2.18.2). An array of another numeric type never meets them
/// at an element and stays undecorated, and so do both in a module without a texture atomic, whose
/// `R32ui` array the texture buffers held as words have to themselves. No array of a binding the module writes is
/// `NonWritable`, which a graphics stage's unwritten resources otherwise are. For a kernel and a fragment
/// function, on every profile the identity domains derive that takes them.
#[test]
fn the_arrays_of_one_written_storage_binding_say_they_alias() {
    use crate::spv::Decoration;
    /// Set 1's storage texel-buffer binding (`pipeline::link`).
    const TEXEL_BUFFERS: (u32, u32) = (1, 6);
    for stage in ["kernel", "fragment"] {
        for (atomic, write) in [(true, false), (false, true), (true, true)] {
            let Some(bc) = assemble(&views_text(stage, atomic, write)) else {
                return;
            };
            let mut taken = 0;
            for (stem, p) in identity_profiles() {
                let label = format!("{stem}: {stage}, atomic {atomic}, write {write}");
                let a = match compile_kept(&bc, "heap_views", &p) {
                    Ok((a, _, _)) => a,
                    // Without the formatless storage features or the stage's stores.
                    Err(Error::Unsupported(_)) => continue,
                    Err(e) => panic!("{label}: {e}"),
                };
                let (table, words) =
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{label}: L3: {e}"));
                let mut arrays = 0;
                let mut uint = 0;
                for (slot, at) in &table.bindings {
                    if let ResourceKind::Heap(HandleClass::Image(c)) = slot.kind {
                        if *at == TEXEL_BUFFERS {
                            arrays += 1;
                            uint += usize::from(c.sampled_type == SampledType::Uint);
                        }
                    }
                }
                let (variables, aliased) = at_binding(&words, TEXEL_BUFFERS, Decoration::Aliased);
                assert_eq!(variables.len(), arrays, "{label}");
                // The formatless array and the `R32ui` one: the atomic's, or that of the texture
                // buffers a device holds as words, which is an array of `uint` too. A texture is
                // held as words or it is not, so without an atomic no texture is in both.
                assert_eq!(uint, 2, "{label}: `uint` arrays");
                assert!(!write || arrays > uint, "{label}: no `float` array");
                let want = if atomic { uint } else { 0 };
                assert_eq!(aliased.len(), want, "{label}: `Aliased` of {arrays} arrays");
                let (_, unwritten) = at_binding(&words, TEXEL_BUFFERS, Decoration::NonWritable);
                assert!(unwritten.is_empty(), "{label}: `NonWritable` {unwritten:?}");
                taken += 1;
            }
            assert!(taken > 0, "{stage}: no profile takes it");
        }
    }
}
