//! An argument buffer's `read_write` texture asked for its mip level count
//! (`get_num_mip_levels`).
//!
//! A query of a storage image needs a sampled one (VUID-StandaloneSpirv-OpImageQuerySizeLod-04659),
//! so the count is the level count of the sampled view the set-1 sampled array holds at the same
//! element (`HeapPlan::levels`): the group declares a sampled class beside its storage class. A
//! `write` member's texture need not have such a view, so its count stays refused. No GPU is used;
//! the CPU interpreter runs the kernel; `llvm-as` assembles the kernels, and without it the tests
//! skip visibly.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_heap_groups::{push, ARGS, OUT, THREADS};
use super::engine_word_phases::identity_profiles;
use crate::metal::resource_word::TextureWord;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ResourceKind, SampledType, StorageFormatClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble, AssembleError};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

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

/// [`KERNELS`], assembled; `None` where `llvm-as` is missing.
fn kernels() -> Option<Vec<u8>> {
    assemble("levels", KERNELS)
}

/// [`WRITE_KERNELS`], assembled.
fn write_kernels() -> Option<Vec<u8>> {
    assemble("write", WRITE_KERNELS)
}

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-heap-levels-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// The heap classes `entry` of `bc` declares on every profile the identity domains derive, each
/// as its access, dimension, whether it is arrayed, numeric type and format class; every such
/// compile passes L3.
fn classes(bc: &[u8], entry: &str) -> Vec<(String, Classes)> {
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let mut out = Vec::new();
    for (stem, p) in profiles {
        let (a, _, _) =
            compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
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
    out
}

type Classes = Vec<(ImageAccess, ImageDim, bool, SampledType, StorageFormatClass)>;

/// The level count of a storage group is the sampled view's: on every profile the identity domains
/// derive, the kernel declares the formatless storage class of its `uint` array texture, and the
/// sampled class of that shape beside it.
#[test]
fn a_heap_storage_textures_level_count_reads_its_sampled_view() {
    let Some(bc) = kernels() else {
        return;
    };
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
    let Some(bc) = kernels() else {
        return;
    };
    let word = TextureWord::of(PixelFormat::R32Uint, TextureSwizzleChannels::DEFAULT)
        .expect("a word")
        .0;
    let args = (u64::from(ELEMENT) | u64::from(word) << 32)
        .to_le_bytes()
        .to_vec();
    let out = vec![0xA5; 4 * THREADS as usize + 4];
    for (stem, p) in identity_profiles() {
        let what = format!("{stem}: heap_levels");
        let (a, plan, module) =
            compile_kept(&bc, "heap_levels", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let linked = link(&[&a], &LinkInputs::standalone(), &p).unwrap_or_else(|e| panic!("{e}"));
        let mut images = Vec::new();
        for key in linked.table.bindings.keys() {
            let ResourceKind::Heap(HandleClass::Image(c)) = key.kind else {
                continue;
            };
            // The element the kernel's handle names holds the real count; the others are decoys.
            let (levels, decoy) = match c.access {
                ImageAccess::Sampled => (5, 7),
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
            push: push(&plan, &what, [(ARGS, args.len()), (OUT, out.len())]),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
        };
        let (got, _) = run_with_images(&module, &Config::default(), res, images)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut expect: Vec<u8> = (0..THREADS).flat_map(|_| 5u32.to_le_bytes()).collect();
        expect.extend_from_slice(&[0xA5; 4]);
        assert_eq!(got.buffers[1], expect, "{what}");
    }
}

/// A `write` member's texture need not have been made for shader reads, in which case the runtime
/// keeps no sampled view of it and the count would answer 0 where Metal answers the real one: it
/// is refused, on every profile the identity domains derive.
#[test]
fn a_write_heap_textures_level_count_stays_refused() {
    let Some(bc) = write_kernels() else {
        return;
    };
    for (stem, p) in identity_profiles() {
        let e = compile_kept(&bc, "heap_levels_write", &p)
            .map(|_| ())
            .expect_err(&stem);
        let text = format!("{e}");
        assert!(
            text.contains("Lowering(Texture)") && text.contains("NotImplemented"),
            "{stem}: {text}"
        );
    }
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
/// reads a run of members: the count is refused when any member of the run is `write`, in either
/// order, and compiles for two `read_write` members, on every profile the identity domains derive.
#[test]
fn a_run_of_members_with_a_write_one_stays_refused() {
    for merge in [false, true] {
        for (first, second, refused) in [
            ("read_write", "write", true),
            ("write", "read_write", true),
            ("read_write", "read_write", false),
        ] {
            let Some(bc) = assemble("run", &run_kernel(first, second, merge)) else {
                return;
            };
            for (stem, p) in identity_profiles() {
                let r = compile_kept(&bc, "heap_levels_run", &p).map(|_| ());
                let what = format!("{first}, {second}, phi {merge}: {stem}");
                match (refused, r) {
                    (true, Err(e)) => {
                        let text = format!("{e}");
                        assert!(
                            text.contains("Lowering(Texture)") && text.contains("NotImplemented"),
                            "{what}: {text}"
                        );
                    }
                    (false, Ok(())) => {}
                    (true, Ok(())) => panic!("{what}: compiled"),
                    (false, Err(e)) => panic!("{what}: {e}"),
                }
            }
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

/// A texture member inside a struct nested in the argument buffer takes its access from the
/// nested struct's own layout, the one the load's offset resolves to (`memory::handles`,
/// `loaded_member`): its level count is refused where that member is `write`, and compiles where
/// it is `read_write`, declaring the sampled class of its shape beside the storage class, on every
/// profile the identity domains derive. The argument buffer's own first member, which the kernel
/// never loads, is of the other access each time, so an access read from the outer layout's member
/// of the same index answers the other way.
#[test]
fn a_nested_structs_member_access_decides_its_level_count() {
    for (outer, inner, refused) in [
        ("read_write", "write", true),
        ("write", "read_write", false),
    ] {
        let Some(bc) = assemble("nested", &nested_kernel(outer, inner)) else {
            return;
        };
        let entry = "heap_levels_nested";
        if refused {
            for (stem, p) in identity_profiles() {
                let e = compile_kept(&bc, entry, &p)
                    .map(|_| ())
                    .expect_err(&format!("{inner} in {outer}: {stem}"));
                let text = format!("{e}");
                assert!(
                    text.contains("Lowering(Texture)") && text.contains("NotImplemented"),
                    "{inner} in {outer}: {stem}: {text}"
                );
            }
            continue;
        }
        let want = |access, format| (access, ImageDim::D2, true, SampledType::Float, format);
        for (stem, got) in classes(&bc, entry) {
            let what = format!("{inner} in {outer}: {stem}: {got:?}");
            assert!(
                got.contains(&want(ImageAccess::Storage, StorageFormatClass::Unknown)),
                "{what}"
            );
            assert!(
                got.contains(&want(ImageAccess::Sampled, StorageFormatClass::NotStorage)),
                "{what}"
            );
        }
    }
}
