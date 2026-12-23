//! A kernel's constant-space buffer arguments as uniform buffers of set 0
//! (`DeviceProfile::binds_constant_buffers`, `LoweringInputs::uniform_constant_buffers`), on every
//! committed profile `Device::from_queries` derives under the identity domains that binds them so,
//! with the constant-view fixture (`constant_views/constant_views`).
//!
//! - `cv_fields` reads its table only at constant offsets from the argument's address: the table is
//!   a uniform view whose descriptor starts at the bind address, so the module pushes no bind
//!   offset for it (no `PushField::SlotBindOffset`), and every access chain into a uniform view
//!   indexes it by constants alone.
//! - `cv_guarded` reads a `constant` reference only behind its bounds branch, at constant offsets:
//!   the translator makes those loads in the entry block, speculative, and still at their constant
//!   offsets, so the reference is a uniform view as the count it compares with is.
//! - A constant-space argument read at an offset that is not a constant, or at one before the
//!   argument's address, keeps its storage view and its pushed bind offset: `cv_taps`' weights,
//!   read at the loop's index beside its tap count, which is a uniform view; `cv_mixed`'s table,
//!   read at a constant index and at one made from the thread's; `cv_before`'s, read at the
//!   entry before its address, and `cv_before_pointer`'s, whose entry there holds the pointer it
//!   reads; `cv_select`'s, read at one of two constant indices the thread's
//!   index selects; and `cv_copy`'s struct, copied whole into threadgroup memory by a copy longer
//!   than the translator unrolls, so it loops.
//! - `cv_narrow` reads fields of 16 and 8 bits, `half` vectors and a word of one struct, and two
//!   entries of a `ushort` table: both are uniform views, read in words, so the module has no
//!   buffer of a type narrower than a word.
//! - A constant argument whose address a kernel writes into a render command is a uniform view too:
//!   the command takes the argument's address, which is no access of it. So is `frame` of
//!   `engine/icb_encodes_read_buffers`, which its kernel also reads at a constant offset, and so are
//!   `marks` and `frame` of `engine/icb_merged_draws`, which theirs does not read.
//!
//! Each module passes L3.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::engine_word_phases::bound_identity_profiles;
use crate::device::profile::DeviceProfile;
use crate::library::FunctionArtifact;
use crate::lower::select::LowerInputs;
use crate::pipeline::sym::{PushField, ResourceKind};
use crate::pipeline::testing::{
    buffer_ref, compile_with, fixtures_dir, link_and_validate, llvm_assemble,
};
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{Capability, Op, StorageClass};
use crate::vk;

/// The fixture, under the fixtures directory.
const FIXTURE: &str = "constant_views/constant_views.ll";

fn bitcode() -> Vec<u8> {
    assembled(FIXTURE)
}

fn assembled(fixture: &str) -> Vec<u8> {
    llvm_assemble(&fixtures_dir().join(fixture))
}

/// The committed identity profiles that bind a kernel's constant-space arguments as uniform
/// buffers, by stem.
fn uniform_profiles() -> Vec<(String, DeviceProfile)> {
    let uniform: Vec<_> = (bound_identity_profiles().into_iter())
        .filter(|(_, p)| p.binds_constant_buffers())
        .collect();
    for stem in ["amd-780m-radv", "intel-irisxe-anv", "nvidia-rtx50-linux"] {
        assert!(
            uniform.iter().any(|(s, _)| s == stem),
            "{stem} binds constant-space arguments as uniform buffers"
        );
    }
    uniform
}

/// The inputs of a runtime that binds them so.
fn uniform_inputs() -> LowerInputs {
    let mut inputs = LowerInputs::new();
    inputs.uniform_constant_buffers = true;
    inputs
}

/// Kernel `name` compiled for `p` under [`uniform_inputs`], with its linked words, which pass L3.
fn compiled(
    bc: &[u8],
    name: &str,
    stem: &str,
    p: &DeviceProfile,
) -> (Arc<FunctionArtifact>, Vec<u32>) {
    let what = format!("{name} on {stem}");
    let a = compile_with(bc, name, p, &uniform_inputs()).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    (a, words)
}

/// The descriptor type of each buffer slot of set 0, by slot index.
fn views(a: &FunctionArtifact) -> BTreeMap<u32, vk::DescriptorType> {
    (a.interface.descriptors.iter())
        .filter(|d| matches!(d.slot.kind, ResourceKind::Buffer))
        .map(|d| (d.slot.index, d.ty))
        .collect()
}

/// Whether `a` pushes slot `index`'s bind offset.
fn pushes_bind_offset(a: &FunctionArtifact, index: u32) -> bool {
    (a.interface.push.fields.iter())
        .any(|f| f.field == PushField::SlotBindOffset(buffer_ref(index)))
}

/// The loads through a uniform-class variable in `words`, and the access chains into one that
/// index it by something other than a constant.
fn uniform_loads(words: &[u32]) -> (usize, Vec<u32>) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let uniform = StorageClass::Uniform as u32;
    let constants: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::Constant)
        .filter_map(|i| i.result_id)
        .collect();
    // The uniform variables, then every access chain from one of them or from such a chain.
    let mut reached: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::Variable)
        .filter(|i| i.operands.first() == Some(&Operand::Word(uniform)))
        .filter_map(|i| i.result_id)
        .collect();
    assert!(!reached.is_empty(), "no uniform variable");
    let mut dynamic = Vec::new();
    let mut loads = 0;
    for i in &module.instructions {
        let base = match i.operands.first() {
            Some(Operand::IdRef(id)) if reached.contains(id) => *id,
            _ => continue,
        };
        match i.opcode {
            Op::AccessChain | Op::InBoundsAccessChain | Op::PtrAccessChain => {
                let indexed = (i.operands[1..].iter()).all(|o| match o {
                    Operand::IdRef(id) => constants.contains(id),
                    _ => false,
                });
                if !indexed {
                    dynamic.push(i.result_id.unwrap_or(base));
                }
                reached.extend(i.result_id);
            }
            Op::Load => loads += 1,
            _ => {}
        }
    }
    (loads, dynamic)
}

#[test]
fn a_constant_argument_read_at_constant_offsets_is_a_uniform_view_from_its_bind_address() {
    let bc = bitcode();
    for (stem, p) in &uniform_profiles() {
        let what = format!("cv_fields on {stem}");
        let (a, words) = compiled(&bc, "cv_fields", stem, p);
        assert_eq!(
            views(&a),
            BTreeMap::from([
                (0, vk::DescriptorType::UNIFORM_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ]),
            "{what}: the views"
        );
        assert!(
            !pushes_bind_offset(&a, 0),
            "{what}: the table's bind offset is pushed: {:?}",
            a.interface.push.fields
        );
        assert!(pushes_bind_offset(&a, 1), "{what}: the destination's");
        let (loads, dynamic) = uniform_loads(&words);
        assert!(loads >= 8, "{what}: {loads} uniform loads");
        assert!(
            dynamic.is_empty(),
            "{what}: access chains into the uniform view at offsets that are not constants: \
             {dynamic:?}"
        );
    }
}

#[test]
fn a_constant_argument_with_narrow_fields_is_a_uniform_view_of_words() {
    let bc = bitcode();
    for (stem, p) in &uniform_profiles() {
        let what = format!("cv_narrow on {stem}");
        let (a, words) = compiled(&bc, "cv_narrow", stem, p);
        assert_eq!(
            views(&a),
            BTreeMap::from([
                (0, vk::DescriptorType::UNIFORM_BUFFER),
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ]),
            "{what}: the views"
        );
        for index in [0, 1] {
            assert!(
                !pushes_bind_offset(&a, index),
                "{what}: slot {index}'s bind offset is pushed: {:?}",
                a.interface.push.fields
            );
        }
        let (loads, dynamic) = uniform_loads(&words);
        assert!(loads >= 8, "{what}: {loads} uniform loads");
        assert!(
            dynamic.is_empty(),
            "{what}: access chains into a uniform view at offsets that are not constants: \
             {dynamic:?}"
        );
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let module = parse_bytes(&bytes).expect("parse");
        for narrow in [
            Capability::StorageBuffer16BitAccess,
            Capability::UniformAndStorageBuffer16BitAccess,
            Capability::StorageBuffer8BitAccess,
            Capability::UniformAndStorageBuffer8BitAccess,
        ] {
            assert!(
                !(module.instructions.iter()).any(|i| i.opcode == Op::Capability
                    && i.operands.first() == Some(&Operand::Word(narrow as u32))),
                "{what}: declares {narrow:?}"
            );
        }
    }
}

#[test]
fn a_constant_argument_read_at_another_offset_keeps_its_storage_view() {
    let bc = bitcode();
    for (stem, p) in &uniform_profiles() {
        // The weights at the loop's index; the tap count at a constant offset.
        let what = format!("cv_taps on {stem}");
        let (a, _) = compiled(&bc, "cv_taps", stem, p);
        assert_eq!(
            views(&a),
            BTreeMap::from([
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
                (3, vk::DescriptorType::UNIFORM_BUFFER),
            ]),
            "{what}: the views"
        );
        assert!(
            pushes_bind_offset(&a, 2),
            "{what}: the weights' bind offset"
        );
        assert!(!pushes_bind_offset(&a, 3), "{what}: the tap count's");
        // One argument read at a constant index and at one made from the thread's, one read
        // before its address, one whose pointer is, one at a selected constant index, and one
        // copied by a loop.
        for name in [
            "cv_mixed",
            "cv_before",
            "cv_before_pointer",
            "cv_select",
            "cv_copy",
        ] {
            let what = format!("{name} on {stem}");
            let (a, _) = compiled(&bc, name, stem, p);
            assert_eq!(
                views(&a),
                BTreeMap::from([
                    (0, vk::DescriptorType::STORAGE_BUFFER),
                    (1, vk::DescriptorType::STORAGE_BUFFER),
                ]),
                "{what}: the views"
            );
            assert!(pushes_bind_offset(&a, 0), "{what}: the table's bind offset");
        }
    }
}

#[test]
fn a_constant_reference_read_behind_the_bounds_branch_is_a_uniform_view() {
    let bc = bitcode();
    for (stem, p) in &uniform_profiles() {
        let what = format!("cv_guarded on {stem}");
        let (a, words) = compiled(&bc, "cv_guarded", stem, p);
        assert_eq!(
            views(&a),
            BTreeMap::from([
                (0, vk::DescriptorType::UNIFORM_BUFFER),
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ]),
            "{what}: the views"
        );
        for index in [0, 1] {
            assert!(
                !pushes_bind_offset(&a, index),
                "{what}: slot {index}'s bind offset is pushed: {:?}",
                a.interface.push.fields
            );
        }
        let (loads, dynamic) = uniform_loads(&words);
        assert!(loads >= 3, "{what}: {loads} uniform loads");
        assert!(
            dynamic.is_empty(),
            "{what}: access chains into a uniform view at offsets that are not constants: \
             {dynamic:?}"
        );
    }
}

#[test]
fn a_constant_argument_a_command_names_is_a_uniform_view() {
    let (read, named) = (
        assembled("engine/icb_encodes_read_buffers.ll"),
        assembled("engine/icb_merged_draws.ll"),
    );
    let kernels: [(_, _, u32, &[u32]); 2] = [
        (&read, "icb_reads_drawn_buffers", 4, &[1]),
        (&named, "icb_merged_triangles", 5, &[2, 3]),
    ];
    for (stem, p) in &uniform_profiles() {
        for (bc, name, slots, constant) in kernels {
            let (a, _) = compiled(bc, name, stem, p);
            let expected = (0..slots)
                .map(|slot| match constant.contains(&slot) {
                    true => (slot, vk::DescriptorType::UNIFORM_BUFFER),
                    false => (slot, vk::DescriptorType::STORAGE_BUFFER),
                })
                .collect();
            assert_eq!(views(&a), expected, "{name} on {stem}: the views");
        }
    }
}
