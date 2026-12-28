//! Heap groups: the loads of one argument-buffer member share a heap group, so a read of the
//! member types its queries (never the MSL type name); a group only queried is declared `Float`.
//! Under the identity domains such a group, a 2D texture's or a cube array's alike, queries the
//! element its resource ID names, which the CPU interpreter answers with that element's size. No
//! device is opened.

use std::collections::BTreeMap;

use super::engine_word_phases::{bounds_word, identity_profiles, slot_word};
use crate::lower::dispatch::region_bytes;
use crate::lower::select::Plan;
use crate::metal::resource_word::TextureWord;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageHandleClass, PushField, ResourceKind, SampledType, SlotClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble_text, HEADER};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};

fn assemble(body: &str) -> Vec<u8> {
    llvm_assemble_text(&format!("{HEADER}{body}"))
}

/// Two kernels that only query an argument buffer's texture: `abq_2d` a `texture2d<float>`'s
/// width, `abq_cube_array` a `texturecube_array<float>`'s array size.
const QUERY_ONLY_KERNELS: &str = r#"%struct.Q = type { ptr addrspace(1) }
define void @abq_2d(ptr addrspace(2) %q, ptr addrspace(1) %out, i32 %gid) {
  %pt = getelementptr inbounds %struct.Q, ptr addrspace(2) %q, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %t, i32 0)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %w, ptr addrspace(1) %o, align 4
  ret void
}
define void @abq_cube_array(ptr addrspace(2) %q, ptr addrspace(1) %out, i32 %gid) {
  %pt = getelementptr inbounds %struct.Q, ptr addrspace(2) %q, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_array_size_texture_cube_array(ptr addrspace(1) %t)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %n, ptr addrspace(1) %o, align 4
  ret void
}
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare i32 @air.get_array_size_texture_cube_array(ptr addrspace(1))
!air.kernel = !{!0, !9}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @abq_2d, !1, !2}
!1 = !{}
!2 = !{!3, !5, !6}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d<float, sample>", !"t", !"air.indirect_argument", !12}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{ptr @abq_cube_array, !1, !10}
!10 = !{!11, !5, !6}
!11 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !13, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}
!12 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!13 = !{i32 0, i32 8, i32 0, !"texturecube_array<float, sample>", !"t", !"air.indirect_argument", !14}
!14 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube_array<float, sample>", !"air.arg_name", !"t"}
"#;

/// Where the interpreter holds the argument buffer and the output.
pub(super) const ARGS: u64 = 0x1_0000_0000;
pub(super) const OUT: u64 = 0x2_0000_0000;

/// The element of the sampled-image array the argument buffer's resource ID names.
const ELEMENT: u32 = 3;

/// Threads of the one threadgroup.
pub(super) const THREADS: u32 = 4;

/// Under the identity domains an argument buffer's texture that a kernel only queries is the
/// element its resource ID names, whatever that texture's numeric type, as a slot's is: its group
/// is declared `Float`, and each kernel of
/// [`QUERY_ONLY_KERNELS`] compiles and passes L3 on every profile the identity domains derive. On
/// the CPU interpreter, with the resource ID of an `R32Uint` texture at element 3 in the argument
/// buffer, `abq_2d` writes the width of the 2D image there (12) and `abq_cube_array` the cube
/// count of the cube array there (2), from each thread, and nothing past them.
#[test]
fn a_query_only_argument_buffer_texture_answers_its_elements_size() {
    let bc = assemble(QUERY_ONLY_KERNELS);
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    let word = TextureWord::of(PixelFormat::R32Uint, TextureSwizzleChannels::DEFAULT)
        .expect("a word")
        .0;
    let id = u64::from(ELEMENT) | u64::from(word) << 32;
    let args = id.to_le_bytes().to_vec();
    let out = vec![0xA5; 4 * THREADS as usize + 4];
    for (stem, p) in profiles {
        for (entry, image, want) in [
            ("abq_2d", ([12, 5, 1], 1, 3), 12u32),
            ("abq_cube_array", ([4, 4, 1], 12, 1), 2),
        ] {
            let what = format!("{stem}: {entry}");
            let (a, plan, module) =
                compile_kept(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let linked =
                link(&[&a], &LinkInputs::standalone(), &p).unwrap_or_else(|e| panic!("{e}"));
            let mut sampled = (linked.table.bindings.iter()).filter(|(_, b)| **b == (1, 0));
            let (&class, _) = sampled
                .next()
                .unwrap_or_else(|| panic!("{what}: no sampled class"));
            assert!(sampled.next().is_none(), "{what}: two sampled classes");
            assert!(
                matches!(
                    class.kind,
                    ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
                        sampled_type: SampledType::Float,
                        ..
                    }))
                ),
                "{what}: {class:?}"
            );
            let mut images: Vec<Image> = (0..ELEMENT)
                .map(|e| Image::new(class, [1, 1, 1], 1, 1, 1).at_element(e))
                .collect();
            let (extent, layers, levels) = image;
            images.push(Image::new(class, extent, layers, levels, 1).at_element(ELEMENT));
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
}

/// The push bytes of identity plan `plan`, buffer slot `i` bound at the start of `slots[i]`
/// (its address and length), over one threadgroup of [`THREADS`].
pub(super) fn push(plan: &Plan, slots: [(u64, usize); 2]) -> Vec<u8> {
    push_with_levels(plan, slots, 0)
}

/// [`push`], the textures' level table at `levels`.
pub(super) fn push_with_levels(plan: &Plan, slots: [(u64, usize); 2], levels: u64) -> Vec<u8> {
    super::identity_harness::push_block(plan, |field| match field {
        PushField::HandleLevels => Some(levels.to_le_bytes().to_vec()),
        PushField::SlotGuestBase(s) if s.class == SlotClass::Buffer => {
            let (at, _) = slots[s.index as usize];
            Some(slot_word(at).to_le_bytes().to_vec())
        }
        PushField::SlotBounds(s) => {
            let (_, len) = slots[s.index as usize];
            Some(bounds_word(len, 0).to_vec())
        }
        PushField::DispatchRegion => Some(
            region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1])
                .expect("packs")
                .to_vec(),
        ),
        _ => None,
    })
}
