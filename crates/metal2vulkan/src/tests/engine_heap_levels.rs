//! An argument buffer's `read_write` or `write` texture asked for its mip level count
//! (`get_num_mip_levels`).
//!
//! A query of a storage image needs a sampled one (VUID-StandaloneSpirv-OpImageQuerySizeLod-04659),
//! so the count is the level count of the sampled view the set-1 sampled array holds at the same
//! element (`HeapPlan::levels`): the group declares a sampled class beside its storage class. A
//! texture made for shader writes alone has such a view where it has more than one level, so a `write`
//! member's count is one at least where its storage view has a size. No GPU is used; the CPU
//! interpreter runs the kernels; `llvm-as` assembles them.
//!
//! And such a texture written and read at a level other than the constant 0, by the functions of the
//! owned fixture `shader_programs/handle_levels`: each looks the texture's run of level views up in
//! the table at `PushField::HandleLevels`. The conformance family `handle_levels` holds what they
//! write to Metal's. Level 0 is the element the texture's resource ID names, which its accesses at
//! the constant level 0 and its atomics take, and no element of the run.

use std::collections::BTreeMap;

use super::engine_handles::count;
use super::engine_heap_groups::{push, push_with_levels, ARGS, OUT, THREADS};
use super::engine_word_phases::identity_profiles;
use crate::error::{ArgumentBufferCause, Cause, Error, Needs};
use crate::metal::resource_word::{HandleLevels, TextureWord};
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, PushField, ResourceKind, SampledType, StorageFormatClass,
};
use crate::pipeline::testing::{
    compile, compile_kept, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text,
    profile, HEADER,
};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};

/// A kernel over the `texture2d_array<uint, read_write>` argument buffer 0 holds: `heap_levels`
/// stores its level count at buffer 1's `gid`.
const KERNELS: &str = r#"%struct.T = type { ptr addrspace(1) }
define void @heap_levels(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %n, ptr addrspace(1) %p, align 4
  ret void
}
declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))
!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @heap_levels, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"t", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"t"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!8 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// [`KERNELS`] over a `write` member.
const WRITE_KERNELS: &str = r#"%struct.T = type { ptr addrspace(1) }
define void @heap_levels_write(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %n, ptr addrspace(1) %p, align 4
  ret void
}
declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))
!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @heap_levels_write, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, write>", !"t", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d_array<uint, write>", !"air.arg_name", !"t"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!8 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// [`KERNELS`], assembled.
fn kernels() -> Vec<u8> {
    assemble(KERNELS)
}

/// [`WRITE_KERNELS`], assembled.
fn write_kernels() -> Vec<u8> {
    assemble(WRITE_KERNELS)
}

fn assemble(body: &str) -> Vec<u8> {
    llvm_assemble_text(&format!("{HEADER}{body}"))
}

/// The heap classes `entry` of `bc` declares on every profile the identity domains derive, each
/// as its access, dimension, whether it is arrayed, numeric type and format class; every such
/// compile passes L3. A profile that lacks what an array needs refuses the entry, naming it, and is
/// left out.
pub(super) fn classes(bc: &[u8], entry: &str) -> Vec<(String, Classes)> {
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let mut out = Vec::new();
    for (stem, p) in profiles {
        let a = match compile_kept(bc, entry, &p) {
            Ok((a, _, _)) => a,
            Err(Error::Unsupported(u))
                if matches!(u.needs, Needs::AnyOf(_))
                    && u.cause
                        == Some(Cause::ArgumentBuffer(ArgumentBufferCause::HeapFeatures)) =>
            {
                continue
            }
            Err(e) => panic!("{stem}: {entry}: {e}"),
        };
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
        let linked = link(&[&a], &LinkInputs::standalone(), &p)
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
        out.push((stem, got));
    }
    assert!(out.len() > 1, "{entry}: every profile lacks a feature");
    out
}

pub(super) type Classes = Vec<(ImageAccess, ImageDim, bool, SampledType, StorageFormatClass)>;

/// The level count of a storage group is the sampled view's: on every profile the identity domains
/// derive, the kernel declares the formatless storage class of its `uint` array texture, and the
/// sampled class of that shape beside it.
#[test]
fn a_heap_storage_textures_level_count_reads_its_sampled_view() {
    let bc = kernels();
    let want = |access, format| (access, ImageDim::D2, true, SampledType::Float, format);
    for (stem, got) in classes(&bc, "heap_levels") {
        assert!(
            got.contains(&want(ImageAccess::Storage, StorageFormatClass::Unknown)),
            "{stem}: {got:?}"
        );
        assert!(
            got.contains(&want(ImageAccess::Sampled, StorageFormatClass::NotStorage)),
            "{stem}: {got:?}"
        );
    }
}

/// The element of the arrays the argument buffer's resource ID names.
const ELEMENT: u32 = 3;

/// On the CPU interpreter, with the resource ID of an `R32Uint` texture at element 3, the kernel
/// stores the level count of the sampled view at element 3 (5) on every profile the identity
/// domains derive. The sampled elements beside it hold 7 levels and the storage element holds 1,
/// so a count read from another element or from the storage view is another number.
#[test]
fn a_read_write_heap_textures_level_count_is_the_sampled_views_at_its_element() {
    counts(&kernels(), "heap_levels", 5, 5);
}

/// The same of a `write` member, and with no sampled view at its element (a level count of 0): the
/// texture has one level then.
#[test]
fn a_write_heap_textures_level_count_is_one_without_a_sampled_view() {
    counts(&write_kernels(), "heap_levels_write", 5, 5);
    counts(&write_kernels(), "heap_levels_write", 0, 1);
}

/// `entry` stores `want` where the sampled view at its element has `held` levels.
fn counts(bc: &[u8], entry: &str, held: u32, want: u32) {
    let word = TextureWord::of(PixelFormat::R32Uint, TextureSwizzleChannels::DEFAULT)
        .expect("a word")
        .0;
    let args = (u64::from(ELEMENT) | u64::from(word) << 32)
        .to_le_bytes()
        .to_vec();
    let out = vec![0xA5; 4 * THREADS as usize + 4];
    for (stem, p) in identity_profiles() {
        let what = format!("{stem}: {entry}: {held} levels");
        let (a, plan, module) =
            compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let linked = link(&[&a], &LinkInputs::standalone(), &p).unwrap_or_else(|e| panic!("{e}"));
        let mut images = Vec::new();
        for key in linked.table.bindings.keys() {
            let ResourceKind::Heap(HandleClass::Image(c)) = key.kind else {
                continue;
            };
            // The element the kernel's handle names holds the real count; the others are decoys.
            let (levels, decoy) = match c.access {
                ImageAccess::Sampled => (held, 7),
                ImageAccess::Storage => (1, 1),
            };
            images.extend((0..=ELEMENT + 1).map(|e| {
                let levels = if e == ELEMENT { levels } else { decoy };
                Image::new(*key, [16, 16, 1], 2, levels, 1).at_element(e)
            }));
        }
        let res = Resources {
            buffers: [(ARGS, &args), (OUT, &out)]
                .map(|(address, bytes)| Buffer {
                    slot: None,
                    address: Some(address),
                    bytes: bytes.clone(),
                })
                .to_vec(),
            push: push(&plan, [(ARGS, args.len()), (OUT, out.len())]),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
        };
        let (got, _) = run_with_images(&module, &Config::default(), res, images)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut expect: Vec<u8> = (0..THREADS).flat_map(|_| want.to_le_bytes()).collect();
        expect.extend_from_slice(&[0xA5; 4]);
        assert_eq!(got.buffers[1], expect, "{what}");
    }
}

/// Whether `entry` of `bc` asks a storage image's size, as a level count does where a texture may be
/// made for shader writes alone, on every profile the identity domains derive.
fn asks_the_size(bc: &[u8], entry: &str) -> bool {
    let mut asks = Vec::new();
    for (stem, p) in identity_profiles() {
        let (a, _, _) =
            compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
        asks.push(count(&a, crate::spv::Op::ImageQuerySize as u16) > 0);
    }
    assert!(asks.windows(2).all(|two| two[0] == two[1]), "{entry}");
    *asks.first().expect("a profile the identity domains derive")
}

/// The kernel `heap_levels_run`: the two adjacent members of `first` and `second` access, loaded
/// through a `select` of their addresses (`merge` false) or each in its own branch and joined by a
/// `phi` (`merge` true), then `get_num_mip_levels`.
fn run_kernel(first: &str, second: &str, merge: bool) -> String {
    let pick = if merge {
        r#"  br i1 %c, label %x, label %y
x:
  %ta = load ptr addrspace(1), ptr addrspace(2) %pa, align 8
  br label %j
y:
  %tb = load ptr addrspace(1), ptr addrspace(2) %pb, align 8
  br label %j
j:
  %t = phi ptr addrspace(1) [ %ta, %x ], [ %tb, %y ]"#
    } else {
        r#"  %pt = select i1 %c, ptr addrspace(2) %pa, ptr addrspace(2) %pb
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8"#
    };
    format!(
        r#"%struct.R = type {{ ptr addrspace(1), ptr addrspace(1) }}
define void @heap_levels_run(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{
  %odd = and i32 %gid, 1
  %c = icmp eq i32 %odd, 0
  %pa = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0
  %pb = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 1
{pick}
  %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %n, ptr addrspace(1) %p, align 4
  ret void
}}
declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))
!air.kernel = !{{!0}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!0 = !{{ptr @heap_levels_run, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"texture2d_array<uint, {first}>", !"a", !"air.indirect_argument", !5, i32 8, i32 8, i32 0, !"texture2d_array<uint, {second}>", !"b", !"air.indirect_argument", !6}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{first}", !"air.arg_type_name", !"texture2d_array<uint, {first}>", !"air.arg_name", !"a"}}
!6 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.{second}", !"air.arg_type_name", !"texture2d_array<uint, {second}>", !"air.arg_name", !"b"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// A load through a `select` of two adjacent members' addresses, or a `phi` of two loads of them,
/// reads either: the count takes a texture made for shader writes alone when any of them is `write`,
/// in either order, and not when both are `read_write`.
#[test]
fn a_choice_of_members_with_a_write_one_counts_as_a_write_one() {
    for merge in [false, true] {
        for (first, second, written) in [
            ("read_write", "write", true),
            ("write", "read_write", true),
            ("read_write", "read_write", false),
        ] {
            let bc = assemble(&run_kernel(first, second, merge));
            let what = format!("{first}, {second}, phi {merge}");
            assert_eq!(asks_the_size(&bc, "heap_levels_run"), written, "{what}");
        }
    }
}

/// The kernel `heap_levels_nested` over `struct Inner { texture2d_array<uint, inner> t; }; struct
/// R { texture2d_array<uint, outer> a; Inner in; };`, as `xcrun metal` writes such a layout (the
/// nested struct a member of its own `air.struct_type_info`, its ids from 1): it loads `r.in.t`,
/// the nested struct's own member at byte 8, and stores its level count at `gid`.
fn nested_kernel(outer: &str, inner: &str) -> String {
    format!(
        r#"%struct.Inner = type {{ ptr addrspace(1) }}
%struct.R = type {{ ptr addrspace(1), %struct.Inner }}
define void @heap_levels_nested(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 1, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid
  store i32 %n, ptr addrspace(1) %p, align 4
  ret void
}}
declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))
!air.kernel = !{{!0}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!0 = !{{ptr @heap_levels_nested, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}}
!4 = !{{i32 0, i32 8, i32 0, !"texture2d_array<uint, {outer}>", !"a", !"air.indirect_argument", !5, !"air.struct_type_info", !6, i32 8, i32 8, i32 0, !"Inner", !"in", !"air.indirect_argument", i32 1}}
!5 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{outer}", !"air.arg_type_name", !"texture2d_array<uint, {outer}>", !"air.arg_name", !"a"}}
!6 = !{{i32 0, i32 8, i32 0, !"texture2d_array<uint, {inner}>", !"t", !"air.indirect_argument", !11}}
!11 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{inner}", !"air.arg_type_name", !"texture2d_array<uint, {inner}>", !"air.arg_name", !"t"}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// A texture member inside a struct nested in the argument buffer takes its access from the nested
/// struct's own layout, the one the load's offset resolves to (`memory::handles`, `loaded_member`):
/// its level count takes a texture made for shader writes alone where that member is `write`, and not
/// where it is `read_write`. The argument buffer's own first member, which the kernel never loads, is
/// of the other access each time, so an access read from the outer layout's member of the same index
/// answers the other way.
#[test]
fn a_nested_structs_member_access_decides_its_level_count() {
    for (outer, inner, written) in [
        ("read_write", "write", true),
        ("write", "read_write", false),
    ] {
        let bc = assemble(&nested_kernel(outer, inner));
        let what = format!("{inner} in {outer}");
        assert_eq!(asks_the_size(&bc, "heap_levels_nested"), written, "{what}");
        let want = |access, format| (access, ImageDim::D2, true, SampledType::Float, format);
        for (stem, got) in classes(&bc, "heap_levels_nested") {
            for class in [
                want(ImageAccess::Storage, StorageFormatClass::Unknown),
                want(ImageAccess::Sampled, StorageFormatClass::NotStorage),
            ] {
                assert!(got.contains(&class), "{what}: {stem}: {got:?}");
            }
        }
    }
}

/// The functions of `shader_programs/handle_levels` that reach an argument buffer's texture at a level.
const LEVELLED: [&str; 10] = [
    "hl_flat",
    "hl_flat_third",
    "hl_each",
    "hl_layers",
    "hl_volume",
    "hl_box",
    "hl_colours",
    "hl_halved",
    "hl_halved_seen",
    "hl_halved_drawn",
];

/// Each function that writes or reads an argument buffer's texture at a level, of the run's or a
/// constant one, compiles and passes L3 on a device of each of three vendors.
#[test]
fn a_handle_s_texture_is_written_and_read_at_a_level() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/handle_levels.ll"));
    for stem in ["amd-780m-radv", "intel-irisxe-anv", "nvidia-rtx50-linux"] {
        let p = profile(stem).expect("profile");
        for entry in LEVELLED {
            let what = format!("{stem}: {entry}");
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
}

/// Such a function has the level table's address pushed, once.
#[test]
fn a_level_of_a_handle_s_texture_is_looked_up_in_the_table() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/handle_levels.ll"));
    let p = profile("amd-780m-radv").expect("profile");
    for entry in LEVELLED {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let tables = (a.interface.push.fields.iter())
            .filter(|f| f.field == PushField::HandleLevels)
            .count();
        assert_eq!(tables, 1, "{entry}");
    }
}

/// On the CPU interpreter, `hl_halved` over a texture of two levels at element 3, whose run starts
/// at element 5: at step 1 it reads level 0, which it finds as it runs, and writes level 1. It reads
/// the texels of element 3 (7 each, so it writes 28) and none of element 5 (100 each), and writes
/// element 6 alone, on every profile the identity domains derive that reads storage images without a
/// format.
#[test]
fn level_0_of_a_handle_s_texture_is_its_own_element() {
    const TABLE: u64 = 0x3_0000_0000;
    const FIRST: u32 = ELEMENT + 2;
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/handle_levels.ll"));
    let word = (TextureWord::of(PixelFormat::R32Uint, TextureSwizzleChannels::DEFAULT))
        .expect("a word")
        .0;
    let id = u64::from(ELEMENT) | u64::from(word) << 32;
    let args = [id, 0].map(u64::to_le_bytes).concat();
    let step = 1u32.to_le_bytes().to_vec();
    let mut table = vec![0; 4 * (ELEMENT as usize + 1)];
    table[4 * ELEMENT as usize..].copy_from_slice(&HandleLevels::of(FIRST, 2).0.to_le_bytes());
    let mut run = 0;
    for (stem, p) in identity_profiles() {
        let (a, plan, module) = match compile_kept(&bc, "hl_halved", &p) {
            Ok(made) => made,
            Err(Error::Unsupported(_)) => continue,
            Err(e) => panic!("{stem}: {e}"),
        };
        run += 1;
        let linked = link(&[&a], &LinkInputs::standalone(), &p).unwrap_or_else(|e| panic!("{e}"));
        let mut images = Vec::new();
        for key in linked.table.bindings.keys() {
            let ResourceKind::Heap(HandleClass::Image(_)) = key.kind else {
                continue;
            };
            images.extend((0..=FIRST + 1).map(|element| {
                let (side, held) = match element {
                    ELEMENT => (16, 7),
                    FIRST => (16, 100),
                    _ => (8, 0),
                };
                let mut image = Image::new(*key, [side, side, 1], 1, 1, 1).at_element(element);
                image.texels.fill([held; 4]);
                image
            }));
        }
        let before = images.clone();
        let buffers = [(ARGS, &args), (OUT, &step), (TABLE, &table)];
        let res = Resources {
            buffers: buffers
                .map(|(address, bytes)| Buffer {
                    slot: None,
                    address: Some(address),
                    bytes: bytes.clone(),
                })
                .to_vec(),
            push: push_with_levels(&plan, [(ARGS, args.len()), (OUT, step.len())], TABLE),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
        };
        let (_, after) = run_with_images(&module, &Config::default(), res, images)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let written: Vec<_> = (before.iter().zip(&after))
            .filter(|(before, after)| before != after)
            .map(|(_, after)| after)
            .collect();
        let [level_1] = written[..] else {
            panic!("{stem}: {} elements written", written.len());
        };
        assert_eq!(level_1.element, FIRST + 1, "{stem}");
        let texels = (0..level_1.texels.len()).map(|at| match at < THREADS as usize {
            true => 28,
            false => 0,
        });
        assert!(
            level_1.texels.iter().map(|texel| texel[0]).eq(texels),
            "{stem}"
        );
    }
    assert!(run >= 3, "{run} profiles");
}
