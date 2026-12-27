//! Textures and samplers chosen among the members of one argument buffer at places the run decides,
//! kept beside bound ones in thread memory, and chosen again there, end to end.
//!
//! The kernels are those of the owned fixture `shader_programs/handles_among_members`, each built with
//! optimization and without: what the compiler leaves of one source differs, and so does what refused
//! it. The conformance cases `handles-among-members` and
//! `handles-among-members-without-optimization` hold their answers to Metal's.

use crate::pipeline::sym::{HandleClass, ImageAccess, ResourceKind};
use crate::pipeline::testing::{compile, engine_dir, link_and_validate, llvm_assemble, profile};

/// Kernels `kernels` of the fixture, built both ways, compile and pass L3 on a device of each of
/// three vendors.
fn compiled(kernels: &[&str]) {
    compiled_of("handles_among_members", kernels);
}

/// The same of `fixture`.
fn compiled_of(fixture: &str, kernels: &[&str]) {
    compiled_library(fixture, kernels);
    compiled_library(&format!("{fixture}_unoptimized"), kernels);
}

/// The same of `library` alone.
fn compiled_library(library: &str, kernels: &[&str]) {
    let profiles = ["amd-780m-radv", "intel-irisxe-anv", "nvidia-rtx50-linux"];
    let profiles = profiles.map(|stem| (stem, profile(stem).expect("profile")));
    let mut refused = Vec::new();
    let path = engine_dir().join(format!("../shader_programs/{library}.ll"));
    let bc = llvm_assemble(&path);
    for kernel in kernels {
        for (stem, p) in &profiles {
            let what = format!("{stem} {library} {kernel}");
            match compile(&bc, kernel, p) {
                Ok(a) => {
                    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
                Err(e) => refused.push(format!("{what}: {e}")),
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// A handle read where its ways have met, past a product and a sum. Without fast math those are one
/// call of an intrinsic, which writes no memory, so the read still finds what each way held.
#[test]
fn a_handle_chosen_before_a_fused_product_is_read_after_it() {
    compiled_library(
        "handles_of_two_objects_without_fast_math",
        &["an_element_of_either", "an_element_through_a_reference"],
    );
}

/// A choice between two members, each at an index the run decides: the memory plan joins the places
/// of both sides, and each side alone names its member. And an index the compiler scaled itself, or
/// folded an array's place in its structure into.
#[test]
fn a_choice_between_two_members_is_one_of_each() {
    compiled(&["one_member_or_another", "a_sampler_by_the_last_key"]);
}

/// The same of two members of an argument buffer that the bound one points to, whose addresses the
/// compiler makes one of two distances past its start.
#[test]
fn a_choice_between_two_members_of_a_nested_one_is_one_of_each() {
    compiled(&["a_mask_of_the_book_or_a_last"]);
}

/// Handles the compiler moves as 64-bit numbers, passes in structures by value, and reads through
/// choices of the addresses of thread memory, of tables and of further choices.
#[test]
fn handles_moved_as_numbers_and_through_choices_of_choices_are_handles() {
    compiled(&[
        "structures_never_read",
        "a_stack_turned_twice",
        "a_pair_changed_in_rounds",
        "members_of_two",
        "a_bound_one_or_a_copy_s",
        "a_choice_in_a_choice",
        "a_texture_kept",
        "a_texture_or_none",
        "a_choice_decided",
        "a_member_passed_and_kept",
        "a_sheet_of_the_book_or_not",
        "a_choice_left_with_one_side",
    ]);
}

/// Thread memory that holds argument buffers' handles beside bound ones, that is written and never
/// read, or that is copied whole beside a store of one member.
#[test]
fn thread_memory_holds_handles_of_both_kinds() {
    compiled(&[
        "an_array_of_both",
        "a_structure_made_again",
        "a_member_written_in_rounds",
        "an_array_never_read",
    ]);
}

/// Structures of textures read, written and of depths, whose places in thread memory the indices of
/// the run do not tell apart.
#[test]
fn structures_in_thread_memory_hold_textures_of_several_kinds() {
    compiled(&["textures_of_three_kinds"]);
}

/// The size of a texture a copied structure holds is asked of the image its member declares: a
/// texture a program may only write need not have a sampled view.
#[test]
fn the_size_of_a_copied_texture_is_asked_of_its_declared_image() {
    let p = profile("amd-780m-radv").expect("profile");
    for library in ["handles_among_members", "handles_among_members_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for entry in ["sizes_of_textures_copied", "a_kind_kept_or_another"] {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{library}: {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{library}: {entry}: L3: {e}"));
            let held: Vec<ImageAccess> = (a.interface.descriptors.iter())
                .filter_map(|d| match d.slot.kind {
                    ResourceKind::Heap(HandleClass::Image(class)) => Some(class.access),
                    _ => None,
                })
                .collect();
            for access in [ImageAccess::Sampled, ImageAccess::Storage] {
                assert!(
                    held.contains(&access),
                    "{library}: {entry}: {access:?} of {held:?}"
                );
            }
        }
    }
}

/// Every size of a texture of each type a kernel may write, at its first level and its second, of an
/// argument buffer's member and of a copy of it: a texture made for shader writes alone has only its
/// storage view, so a function whose textures are all `write` declares no sampled image.
#[test]
fn the_sizes_of_written_textures_need_no_sampled_view() {
    let p = profile("amd-780m-radv").expect("profile");
    for library in ["texture_sizes", "texture_sizes_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for of in ["members", "copies"] {
            for (access, sampled) in [("written", false), ("updated", true)] {
                let entry = format!("sizes_of_{of}_{access}");
                let a =
                    compile(&bc, &entry, &p).unwrap_or_else(|e| panic!("{library}: {entry}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{library}: {entry}: L3: {e}"));
                let held = (a.interface.descriptors.iter()).any(|d| {
                    matches!(d.slot.kind, ResourceKind::Heap(HandleClass::Image(class))
                        if class.access == ImageAccess::Sampled)
                });
                assert_eq!(held, sampled, "{library}: {entry}");
            }
        }
    }
}

/// The level counts of textures of each type an argument buffer holds for writes alone, of the
/// members and of copies.
#[test]
fn the_levels_of_written_textures_are_counted() {
    compiled_of(
        "texture_sizes",
        &["levels_of_members_written", "levels_of_copies_written"],
    );
}

/// A cube and a cube array of an argument buffer, written, read and written, and read by face.
#[test]
fn an_argument_buffers_cubes_are_written_and_read_by_face() {
    compiled_of(
        "cube_members",
        &["faces_written", "faces_changed", "faces_read"],
    );
}

/// Members that are arrays of `array<texture2d, N>` or of `array<sampler, N>`: each element of each is
/// a place of its own.
#[test]
fn an_array_of_texture_arrays_holds_each_of_their_textures() {
    compiled_of(
        "texture_grids",
        &[
            "a_texture_of_each",
            "a_sampler_of_each",
            "one_array_or_another",
            "arrays_copied",
            "an_array_returned",
            "arrays_written",
            "arrays_of_another",
        ],
    );
}

/// Handles moved as integers out of the argument buffer another one points to, whose address is one of
/// two loads of it, beside bound ones.
#[test]
fn handles_behind_a_chosen_address_are_kept_beside_bound_ones() {
    let p = profile("amd-780m-radv").expect("profile");
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/pages_kept.ll"));
    for entry in ["a_page_kept", "a_page_of_four"] {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
    }
}

/// An argument buffer's address read as an integer, as the compiler copies an array of one: the member
/// read through it is the one that a load of the address names.
#[test]
fn an_address_read_as_an_integer_names_its_argument_buffer() {
    let p = profile("amd-780m-radv").expect("profile");
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/layer_references.ll"));
    for entry in [
        "a_reference_copied",
        "a_reference_the_run_chooses",
        "one_reference_or_another",
    ] {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
    }
}

/// The addresses of argument buffers that thread memory keeps, in a copy of one that holds them, in
/// what the kernel stores beside it, or in an array: one read back at an index of the run names the
/// textures of each it may be.
#[test]
fn addresses_of_argument_buffers_are_read_back_from_thread_memory() {
    compiled_of(
        "copied_scenes",
        &[
            "a_layer_of_a_copied_scene",
            "a_scene_passed_by_value",
            "scenes_copied_in_rounds",
            "a_layer_copied_from_a_copy",
            "a_layer_put_into_a_copy",
            "a_copied_scene_of_device_memory",
            "a_scene_of_an_array",
        ],
    );
}

/// An element `k % 3` whose quotient the compiler folded into the index of the member in front, which
/// is as large: the member is the one it lies in. The member in front of two of them holds sampled
/// images, and those functions declare none.
#[test]
fn an_element_at_a_remainder_is_of_its_own_member() {
    let p = profile("amd-780m-radv").expect("profile");
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/folded_remainders.ll"));
    for (entry, access) in [
        ("a_texture_after_the_items", ImageAccess::Sampled),
        ("a_size_after_the_maps", ImageAccess::Storage),
        ("a_texture_written_after_the_maps", ImageAccess::Storage),
    ] {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{entry}: L3: {e}"));
        let held = (a.interface.descriptors.iter()).filter_map(|d| match d.slot.kind {
            ResourceKind::Heap(HandleClass::Image(class)) => Some(class.access),
            _ => None,
        });
        assert_eq!(held.collect::<Vec<_>>(), [access], "{entry}");
    }
}
