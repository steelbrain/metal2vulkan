//! Heap groups: the loads of one argument-buffer member share a heap group, so a read of the
//! member types its queries (never the MSL type name); a group only queried is declared `Float`
//! with `RuntimeFact::HeapNumericType`. Under the identity domains such a group, a 2D texture's or
//! a cube array's alike, states no such fact: it queries the element its resource ID names, which
//! the CPU interpreter answers with that element's size. No device is opened.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use std::collections::BTreeMap;

use super::engine_word_phases::{bounds_word, identity_profiles, slot_word, ZERO_UNMAPPED};
use crate::lower::dispatch::region_bytes;
use crate::lower::select::Plan;
use crate::metal::resource_word::TextureWord;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::sym::{
    HandleClass, ImageHandleClass, PushField, ResourceKind, SampledType, SlotClass,
};
use crate::pipeline::testing::{compile_kept, link_and_validate, llvm_assemble, AssembleError};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Resources};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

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

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-heap-binder-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    assembled(name, r)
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
/// is declared `Float` with no `RuntimeFact::HeapNumericType`, and each kernel of
/// [`QUERY_ONLY_KERNELS`] compiles and passes L3 on every profile the identity domains derive. On
/// the CPU interpreter, with the resource ID of an `R32Uint` texture at element 3 in the argument
/// buffer, `abq_2d` writes the width of the 2D image there (12) and `abq_cube_array` the cube
/// count of the cube array there (2), from each thread, and nothing past them.
#[test]
fn a_query_only_argument_buffer_texture_answers_its_elements_size() {
    let Some(bc) = assemble("query_only", QUERY_ONLY_KERNELS) else {
        return;
    };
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
                push: push(&plan, &what, [(ARGS, args.len()), (OUT, out.len())]),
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
pub(super) fn push(plan: &Plan, what: &str, slots: [(u64, usize); 2]) -> Vec<u8> {
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{what}: {f:?} spilled");
        };
        let o = offset as usize;
        match f.field {
            PushField::SlotGuestBase(s) if s.class == SlotClass::Buffer => {
                let (at, _) = slots[s.index as usize];
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let (_, len) = slots[s.index as usize];
                push[o..o + 8].copy_from_slice(&bounds_word(len, 0));
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes()),
            PushField::DispatchRegion => {
                let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
                push[o..o + 32].copy_from_slice(&region);
            }
            other => panic!("{what}: unexpected push field {other:?}"),
        }
    }
    push
}
