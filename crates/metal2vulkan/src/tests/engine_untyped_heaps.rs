//! Textures and samplers read out of buffers whose metadata says nothing of them, at places the run
//! picks: the kernels of the owned fixture `shader_programs/descriptor_heaps`, optimized or not. Each
//! compiles on every committed identity profile and passes L3, and its operations say which of the
//! set-1 arrays its handles index; the conformance cases `handles-of-untyped-buffers` hold what they
//! read to Metal's. No GPU is used.

use super::engine_heap_levels::{classes, Classes};
use crate::pipeline::sym::{ImageAccess, ImageDim, SampledType, StorageFormatClass};
use crate::pipeline::testing::{engine_dir, llvm_assemble};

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
