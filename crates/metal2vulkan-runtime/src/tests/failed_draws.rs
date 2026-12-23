//! A draw that fails out of device memory after its checks, under a device cfg on every device of
//! the cfg's kind, through the tests' stand-in for a parameter ring that takes no chunk
//! (`Ring::fail`): nothing of it is recorded, and the encoder draws on. The command buffer's first
//! draw, of a state whose fragment function's 24 buffers fill a parameter block past the push
//! window, answers `Error::Vulkan`; then a draw of the same state, and in another command buffer
//! one of a state that writes no block and reads a texture, each answers Ok and draws its colours,
//! its pipeline and set 1 bound by that draw, the first the command buffer records.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::FRAGMENT;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, read, readable, run, state, vertices, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::tests::patch::on_device::wide_fragment;
    use crate::{
        Error, FunctionDescriptor, HostBytes, IndexClass, Library, PixelFormat, PrimitiveType,
        Region, StageSource,
    };
    use ash::vk;
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::sync::atomic::Ordering::Relaxed;

    /// The buffers of the wide fragment function, whose addresses and bounds fill a block past
    /// the widest push window.
    const WIDTH: u32 = 24;

    #[test]
    fn every_device_draws_on_after_a_draw_that_failed_out_of_memory() {
        let Some(examples) = examples() else {
            return;
        };
        let own = descriptor(&examples, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        // The wide function's colour input under the name `colored_vertex` writes it.
        let wide = wide_fragment(WIDTH).replace("user(locn0)", "generated(5colorDv4_f)");
        let wide = llvm_assemble_text(&wide)
            .unwrap_or_else(|error| panic!("the wide fragment function: {error:?}"));
        let library = Library::from_air(&wide).expect("the wide fragment library");
        let mut spilled = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        spilled.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            library
                .function("tess_wide_fragment")
                .expect("the function"),
        )));
        each_device(Label::FailedDrawBinds, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (own, spilled) = (state(name, &device, &own), state(name, &device, &spilled));
            assert!(
                spilled.inner.compiled.draws.blocks[FRAGMENT].is_some(),
                "{name}: the wide function's fields fill a block"
            );
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let zeros = buffers.of(&device, &floats(&[0.0; 4]));
            let green = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4097);
            let texels = (SIDE * SIDE) as usize;
            let row = u64::from(SIDE) * 4;
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let bytes = [0u8, 255, 0, 255].repeat(texels);
            (green.replace_region(
                whole,
                0,
                0,
                HostBytes::from(&bytes[..]),
                row,
                row * u64::from(SIDE),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for (what, again, texel) in [
                ("the same state", &spilled, [0u8, 0, 255, 255]),
                ("a state with a texture", &own, [0, 255, 255, 255]),
            ] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                for slot in 0..WIDTH {
                    ok(encoder.set_fragment_buffer(Some(&zeros), 0, slot));
                }
                ok(encoder.set_fragment_texture(Some(&green), 0));
                ok(encoder.set_render_pipeline_state(&spilled));
                let ring = &device.core().ring;
                ring.fail.store(1, Relaxed);
                // Blue over the whole target.
                let failed = encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0);
                assert_eq!(ring.fail.load(Relaxed), 0, "{name}: the ring was asked");
                assert!(
                    matches!(
                        failed,
                        Err(Error::Vulkan {
                            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                            ..
                        })
                    ),
                    "{name}: the first draw: {failed:?}"
                );
                ok(encoder.set_render_pipeline_state(again));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                assert_eq!(
                    read(&color, 4),
                    texel.repeat(texels),
                    "{name}: a draw of {what} after one that failed"
                );
                println!("failed-draws: {name}: a draw of {what} after one that failed draws");
            }
        });
    }
}
