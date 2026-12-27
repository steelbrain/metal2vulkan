//! Textures and samplers read out of buffers whose metadata says nothing of them, at places the run
//! picks: the kernels of the owned fixture `shader_programs/descriptor_heaps`, optimized or not. Each
//! compiles on every committed identity profile and passes L3, and its operations say which of the
//! set-1 arrays its handles index; the conformance cases `handles-of-untyped-buffers` hold what they
//! read to Metal's. No GPU is used.

use super::engine_heap_levels::{classes, Classes};
use crate::pipeline::sym::{ImageAccess, ImageDim, SampledType, StorageFormatClass};
use crate::pipeline::testing::{engine_dir, llvm_assemble, llvm_assemble_text, HEADER};

/// The owned fixture `shader_programs/{name}`, assembled.
fn program(name: &str) -> Vec<u8> {
    llvm_assemble(&engine_dir().join(format!("../shader_programs/{name}.ll")))
}

/// The class of a sampled 2D `float` texture.
const COLOUR: (ImageAccess, ImageDim, bool, SampledType, StorageFormatClass) = (
    ImageAccess::Sampled,
    ImageDim::D2,
    false,
    SampledType::Float,
    StorageFormatClass::NotStorage,
);

/// That of a 2D storage texture of `texel`s, of two and more layers where `arrayed`.
fn stored(
    texel: SampledType,
    arrayed: bool,
) -> (ImageAccess, ImageDim, bool, SampledType, StorageFormatClass) {
    let format = StorageFormatClass::Unknown;
    (ImageAccess::Storage, ImageDim::D2, arrayed, texel, format)
}

/// Asserts that kernel `entry` of `bc` declares the image arrays `expected` on every profile.
fn declares(bc: &[u8], entry: &str, mut expected: Classes) {
    expected.sort();
    for (stem, got) in classes(bc, entry) {
        assert_eq!(got, expected, "{stem}: {entry}");
    }
}

/// Every kernel compiles; a texture of which a size alone is asked is an element of the sampled
/// array or of the storage one, so both are declared.
#[test]
fn a_handle_of_an_untyped_buffer_is_read_at_any_place() {
    for fixture in ["descriptor_heaps", "descriptor_heaps_unoptimized"] {
        let bc = program(fixture);
        for entry in [
            "a_texture_of_a_heap",
            "a_texture_of_a_constant_heap",
            "a_texture_and_a_sampler_of_two_heaps",
            "items_of_a_heap",
            "a_texture_among_bytes",
            "heaps_of_an_argument_buffer",
            "a_heap_of_heaps",
            "textures_kept_of_a_heap",
        ] {
            declares(&bc, entry, vec![COLOUR]);
        }
        let float = stored(SampledType::Float, false);
        declares(&bc, "texels_written_through_a_heap", vec![float]);
        let uint = stored(SampledType::Uint, false);
        declares(&bc, "texels_updated_through_a_heap", vec![uint]);
        declares(&bc, "sizes_of_a_heap", vec![COLOUR, float]);
        for entry in ["sizes_of_written_shapes", "sizes_of_updated_shapes"] {
            for (stem, got) in classes(&bc, entry) {
                let of = |access| got.iter().filter(|c| c.0 == access).count();
                let arrays = (of(ImageAccess::Sampled), of(ImageAccess::Storage));
                // A storage cube is an element of its faces' 2D arrays, and a storage texture
                // buffer one of either of two arrays: the storage ones are of 1D, 1D array, 2D, 2D
                // array, 3D and buffer textures and of buffers of 32-bit words; the sampled ones, of
                // cubes and cube arrays too.
                assert_eq!(arrays, (8, 7), "{stem}: {entry}: {got:?}");
            }
        }
    }
}

/// A place read as textures of several types is an element of an array of each: a colour texture's, a
/// depth texture's, an array's of integers and an integer texture's. A colour texture compared
/// through a reference to it as a depth texture, bound or held, is one image that takes both. So is a
/// member read as another kind of thing than it is declared. The size of a texture of a place whose
/// texture is written where its kind is another is asked of both arrays.
#[test]
fn a_texture_is_read_as_each_type_an_operation_names() {
    for fixture in ["texture_kinds", "texture_kinds_unoptimized"] {
        let bc = program(fixture);
        let (uint, uints) = (
            stored(SampledType::Uint, false),
            stored(SampledType::Uint, true),
        );
        let float = stored(SampledType::Float, false);
        let counted = (
            uint.0,
            uint.1,
            uint.2,
            uint.3,
            StorageFormatClass::Format(crate::vk::Format::R32_UINT),
        );
        // Optimized, the one load of the texture counted and of the one whose size is asked is the
        // counted one's; a query's texel type is the load's.
        let sized = if fixture == "texture_kinds" {
            uint
        } else {
            float
        };
        for (entry, expected) in [
            ("kinds_of_a_heap", vec![COLOUR, uint, uints]),
            ("kinds_of_fixed_places", vec![COLOUR, uint, uints]),
            ("an_address_read_after_a_texture", vec![COLOUR, uint]),
            ("a_texture_read_after_an_address", vec![COLOUR, uint]),
            ("sizes_beside_writes", vec![COLOUR, float]),
            ("sizes_beside_reads", vec![COLOUR, float]),
            ("sizes_beside_atomics", vec![COLOUR, sized, counted]),
        ] {
            let mut expected: Classes = expected;
            expected.sort();
            for (stem, mut got) in classes(&bc, entry) {
                got.dedup();
                assert_eq!(got, expected, "{stem}: {entry}");
            }
        }
        for (stem, got) in classes(&bc, "a_place_read_before_its_kind") {
            assert_eq!(got.len(), 2, "{stem}: {got:?}");
        }
        for entry in [
            "a_colour_argument_compared",
            "a_colour_member_compared",
            "a_colour_element_compared",
            "a_depth_argument_gathered_as_colour",
            "other_types_compared",
            "members_that_hold_another_kind",
        ] {
            for (stem, got) in classes(&bc, entry) {
                let sampled = |c: &(ImageAccess, _, _, _, _)| c.0 == ImageAccess::Sampled;
                assert!(got.iter().all(sampled), "{stem}: {entry}: {got:?}");
            }
        }
    }
}

/// A load whose bits a texture operation takes in one branch and an access goes through in another, as
/// a load of the pointer, as one of its integer, and with another place's chosen before the texture is
/// read: the texture is an element of the sampled array, and the access is of the address.
#[test]
fn a_load_is_a_texture_and_an_address() {
    let bc = llvm_assemble_text(&format!("{HEADER}{BOTH}"));
    for entry in ["as_a_pointer", "as_an_integer", "as_one_of_two"] {
        declares(&bc, entry, vec![COLOUR]);
    }
}

/// [`a_load_is_a_texture_and_an_address`]'s kernels, over a buffer of handles and addresses.
const BOTH: &str = r#"
define void @as_a_pointer(ptr addrspace(1) %heap, ptr addrspace(1) %out, i32 %gid) {
  %k = zext i32 %gid to i64
  %place = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %heap, i64 %k
  %bits = load ptr addrspace(1), ptr addrspace(1) %place, align 8
  %odd = trunc i32 %gid to i1
  br i1 %odd, label %texture, label %address
texture:
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %bits, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %colour = extractvalue { <4 x float>, i8 } %texel, 0
  %x = extractelement <4 x float> %colour, i64 0
  store float %x, ptr addrspace(1) %out, align 4
  br label %done
address:
  %word = load float, ptr addrspace(1) %bits, align 4
  store float %word, ptr addrspace(1) %out, align 4
  br label %done
done:
  ret void
}

define void @as_an_integer(ptr addrspace(1) %heap, ptr addrspace(1) %out, i32 %gid) {
  %k = zext i32 %gid to i64
  %place = getelementptr inbounds i64, ptr addrspace(1) %heap, i64 %k
  %bits = load i64, ptr addrspace(1) %place, align 8
  %map = inttoptr i64 %bits to ptr addrspace(1)
  %at = inttoptr i64 %bits to ptr addrspace(2)
  %odd = trunc i32 %gid to i1
  br i1 %odd, label %texture, label %address
texture:
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %map, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %colour = extractvalue { <4 x float>, i8 } %texel, 0
  %x = extractelement <4 x float> %colour, i64 0
  store float %x, ptr addrspace(1) %out, align 4
  br label %done
address:
  %word = load float, ptr addrspace(2) %at, align 4
  store float %word, ptr addrspace(1) %out, align 4
  br label %done
done:
  ret void
}

define void @as_one_of_two(ptr addrspace(1) %heap, ptr addrspace(1) %out, i32 %gid) {
  %k = zext i32 %gid to i64
  %place = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %heap, i64 %k
  %bits = load ptr addrspace(1), ptr addrspace(1) %place, align 8
  %next = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %place, i64 1
  %more = load ptr addrspace(1), ptr addrspace(1) %next, align 8
  %odd = trunc i32 %gid to i1
  %map = select i1 %odd, ptr addrspace(1) %bits, ptr addrspace(1) %more
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %map, ptr addrspace(2) %smp, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 0)
  %colour = extractvalue { <4 x float>, i8 } %texel, 0
  %x = extractelement <4 x float> %colour, i64 0
  store float %x, ptr addrspace(1) %out, align 4
  br i1 %odd, label %done, label %address
address:
  %word = load float, ptr addrspace(1) %bits, align 4
  store float %word, ptr addrspace(1) %out, align 4
  br label %done
done:
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !1, !7}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @as_a_pointer, !2, !3}
!1 = !{ptr @as_an_integer, !2, !3}
!7 = !{ptr @as_one_of_two, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"void", !"air.arg_name", !"heap"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!6 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
