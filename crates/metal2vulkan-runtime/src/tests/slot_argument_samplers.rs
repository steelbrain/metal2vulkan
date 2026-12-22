//! A bound texture sampled through a sampler an argument buffer holds, in a fragment function
//! whose level of detail comes from its coordinate's derivatives, on every device of the cfg's
//! kind.
//!
//! Three draws of a target's every pixel (engine `sas_slot_argument_sampler`) sample a 16-texel
//! texture of five levels at the square of the pixel's position, whose derivatives read levels 0 to
//! 3: `sas_fragment` through the sampler in an argument buffer, `sas_fragment_slot` through the same
//! state bound at sampler slot 0, and `sas_fragment_chosen` through the argument buffer's sampler,
//! the upper half of texture 0 and the lower half of texture 1. The first two are one sample, bit
//! for bit. The conformance case `slot-argument-samplers` holds the kernels' forms against Metal.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, run, state, target, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::{
        Device, Error, FunctionDescriptor, HostBytes, IndexClass, PixelFormat, PrimitiveType,
        Region, SamplerDescriptor, SamplerMinMagFilter, SamplerMipFilter, StageSource, StorageMode,
        Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The sampled textures' side, and their levels (16 texels down to 1).
    const TEXELS: u32 = 16;
    const LEVELS: u32 = 5;
    /// The red a level adds: red names the level, in 60 codes each.
    const RED: u32 = 60;

    /// Texture `n` (0 or 1), at index `n + 1`: red names the level, green varies over its texels, and
    /// blue names the texture.
    fn texture(name: &str, device: &Device, n: u32) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, TEXELS, TEXELS);
        d.mipmap_level_count = LEVELS;
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture(&d, Some(n + 1))).unwrap_or_else(|error| panic!("{name}: {error}"));
        for level in 0..LEVELS {
            let side = TEXELS >> level;
            let bytes: Vec<u8> = (0..side * side)
                .flat_map(|i| {
                    let green = (i % side * 37 + i / side * 91) % 256;
                    [(RED * level) as u8, green as u8, (255 * n) as u8, 255]
                })
                .collect();
            let whole = Region {
                origin: [0; 3],
                size: [side, side, 1],
            };
            let row = u64::from(side) * 4;
            (texture.replace_region(
                whole,
                level,
                0,
                HostBytes::from(&bytes[..]),
                row,
                row * u64::from(side),
            ))
            .unwrap_or_else(|error| panic!("{name}: level {level}: {error}"));
        }
        texture
    }

    #[test]
    fn every_device_samples_a_slots_texture_through_an_argument_buffers_sampler() {
        let (Some(examples), Some(functions)) = (
            examples(),
            library(&engine_dir().join("sas_slot_argument_sampler.ll")),
        ) else {
            return;
        };
        each_device(Label::SlotArgumentSamplers, |name, _, device| {
            let _grants =
                [(IndexClass::Texture, 1, 2), (IndexClass::Sampler, 1, 1)].map(|(class, at, n)| {
                    (device.grant_indices(class, at, n))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                });
            let textures = [0, 1].map(|n| texture(name, &device, n));
            let mut sd = SamplerDescriptor::new();
            sd.min_filter = SamplerMinMagFilter::Linear;
            sd.mag_filter = SamplerMinMagFilter::Linear;
            sd.mip_filter = SamplerMipFilter::Linear;
            let sampler = (device.new_sampler_state(&sd, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // `colored_vertex`'s attributes: a triangle that covers the target, and its colours.
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let argument = buffers.of(&device, &sampler.gpu_resource_id().to_bits().to_le_bytes());
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // The target drawn by `entry`.
            let drawn = |entry: &str| {
                let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
                d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                    functions.function(entry).expect("the function"),
                )));
                let state = state(name, &device, &d);
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_texture(Some(&textures[0]), 0));
                ok(encoder.set_fragment_texture(Some(&textures[1]), 1));
                match entry {
                    "sas_fragment_slot" => {
                        ok(encoder.set_fragment_sampler_state(Some(&sampler), 0));
                    }
                    _ => ok(encoder.set_fragment_buffer(Some(&argument), 0, 0)),
                }
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                read(&color, 4)
            };
            let slot = drawn("sas_fragment_slot");
            let through = drawn("sas_fragment");
            let reds: Vec<u8> = slot.as_chunks::<4>().0.iter().map(|t| t[0]).collect();
            let (least, most) = (reds.iter().min(), reds.iter().max());
            assert!(
                least < Some(&30) && most > Some(&120),
                "{name}: levels {least:?} to {most:?} of {RED} codes each: one level alone"
            );
            assert_eq!(through, slot, "{name}: one sampler state, two answers");
            // The chosen texture's sample takes the coordinate's gradients: its level within an
            // eighth of the implicit one's.
            let chosen = drawn("sas_fragment_chosen");
            for (at, (got, want)) in (chosen.as_chunks::<4>().0.iter())
                .zip(slot.as_chunks::<4>().0)
                .enumerate()
            {
                let lower = at as u32 / SIDE >= SIDE / 2;
                assert_eq!(
                    got[2],
                    if lower { 255 } else { 0 },
                    "{name}: pixel {at}: {got:?}"
                );
                assert!(
                    got[0].abs_diff(want[0]) <= (RED / 8) as u8,
                    "{name}: pixel {at}: {got:?}, where the slot's sampler reads {want:?}"
                );
            }
            println!(
                "slot_argument_samplers: {name}: {} pixels alike, red {least:?} to {most:?}",
                SIDE * SIDE
            );
        });
    }
}
