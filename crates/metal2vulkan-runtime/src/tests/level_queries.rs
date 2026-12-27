//! The level of detail a kernel's `calculate_clamped_lod` and `calculate_unclamped_lod` answer
//! through a constexpr sampler that states its own clamp, on every device and for each shape of
//! texture the conformance suite's `fixture-forms-level-queries` leaves out.
//!
//! The levels come from the Metal Shading Language specification: a kernel's implicit level is 0,
//! and `lod_clamp(least, most)` gives "the minimum and maximum LOD". So the unclamped answer is 0
//! and the clamped one the sampler's least. The function (the owned fixture `forms/level_queries`)
//! asks the same of a sampler with a bias too, whose answer no line here reads: Metal's feature set
//! tables give "Sampler LOD bias" from the Apple10 family on.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{
    ComputePipelineDescriptor, FunctionDescriptor, IndexClass, Library, PixelFormat, StageSource,
    Texture, TextureDescriptor, TextureType, TextureUsage,
};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The first index of the test's textures and of its constexpr samplers.
const FIRST: u32 = 4096;
const SAMPLER: u32 = 1;

/// What the kernel's texture slots take, in their order, and the least level of the sampler each
/// is asked through.
const SHAPES: [(TextureType, PixelFormat, f32); 7] = [
    (TextureType::Type2D, PixelFormat::Depth32Float, 1.5),
    (TextureType::Type2DArray, PixelFormat::Depth32Float, 1.5),
    (TextureType::Cube, PixelFormat::Depth32Float, 1.5),
    (TextureType::CubeArray, PixelFormat::Depth32Float, 1.5),
    (TextureType::CubeArray, PixelFormat::RGBA8Unorm, 1.5),
    (TextureType::Type2D, PixelFormat::RGBA8Sint, 1.0),
    (TextureType::Type2DArray, PixelFormat::RGBA8Uint, 1.0),
];

#[test]
fn every_device_clamps_a_kernel_s_level_of_every_shape_to_the_sampler_s_least() {
    let library = Library::from_air(&llvm_assemble(
        &fixtures_dir().join("forms/level_queries.ll"),
    ))
    .expect("the library");
    each_device(|name, _, device| {
        let _grants = [
            (IndexClass::Texture, FIRST, SHAPES.len() as u32),
            (IndexClass::Sampler, SAMPLER, 8),
        ]
        .map(|(class, first, count)| {
            (device.grant_indices(class, first, count))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        });
        let function = library
            .function("levels_of_every_shape")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, |samplers| {
            Ok((SAMPLER..).take(samplers.len()).collect())
        }))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let textures: Vec<Texture> = (SHAPES.iter().zip(FIRST..))
            .map(|(&(texture_type, format, _), index)| {
                let mut d = TextureDescriptor::new(texture_type, format, 8, 8);
                d.mipmap_level_count = 4;
                d.array_length = match texture_type {
                    TextureType::Type2DArray | TextureType::CubeArray => 2,
                    _ => 1,
                };
                d.usage = TextureUsage::SHADER_READ;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {texture_type:?}: {error}"))
            })
            .collect();
        let out = words_buffer(&device, &[0xDDDD_DDDD; SHAPES.len() * 4]);
        dispatched(name, &device, &state, |encoder| {
            for (texture, slot) in textures.iter().zip(0..) {
                encoder.set_texture(Some(texture), slot)?;
            }
            encoder.set_buffer(Some(&out), 0, 0)?;
            encoder.dispatch_threads([1, 1, 1], [1, 1, 1])
        });
        for (read, (texture_type, format, least)) in words(&out).chunks(4).zip(SHAPES) {
            let [clamped, unclamped] = [read[0], read[1]].map(f32::from_bits);
            assert_eq!(
                (clamped, unclamped),
                (least, 0.0),
                "{name}: {texture_type:?} of {format:?}"
            );
        }
        println!("{name}: the levels of {} shapes", SHAPES.len());
    });
}
