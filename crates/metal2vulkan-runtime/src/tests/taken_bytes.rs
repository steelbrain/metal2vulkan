//! A heap texture placed over the bytes of a heap buffer with a texture over it in an image of its
//! own (`crate::over`): the copy back that takes that image's texels to the buffer goes ahead of the
//! commands that take the bytes for the heap texture, however they write it, and the write that owes
//! the copy leaves the heap texture stale, whose next write moves it from the undefined layout
//! (`crate::alias`). Under a device cfg, on every device of the cfg's kind.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, private_heap};
    use crate::tests::copy_over::on_device::{
        blit, descriptor, image, pitch, plain, run, texels, LEN, TEXELS,
    };
    use crate::tests::draw::on_device as draw;
    use crate::tests::storage_element::on_device::{place_id, ARGUMENT_FRAGMENT, ARGUMENT_KERNELS};
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue, Device,
        DispatchType, Error, IndexClass, Library, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, Resource, ResourceUsage, StorageMode, Texture, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// A buffer at the start of a heap, a texture over it whose rows no linear image takes, and a
    /// heap texture at the same place, with the block they lie in.
    struct Place {
        over: Texture,
        taker: Texture,
        _buffer: Buffer,
        block: Block,
    }

    impl Place {
        /// The block, the resources in it released.
        fn released(self) -> Block {
            self.block
        }
    }

    fn placed(name: &str, device: &Device) -> Place {
        let (block, heap) = private_heap(name, device);
        let buffer =
            (device.new_heap_buffer(heap, 0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut d = descriptor();
        d.storage_mode = StorageMode::Private;
        let over = (buffer.new_texture(&d, Some(4097), 0, pitch(device)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            over.copied_over().is_some(),
            "{name}: over the buffer in an image of its own"
        );
        d.usage |= TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let taker = (device.new_heap_texture(&d, Some(4096), heap, 0))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        Place {
            over,
            taker,
            _buffer: buffer,
            block,
        }
    }

    /// A pass that clears `texture` to opaque `red`, or to opaque green.
    fn cleared(name: &str, cb: &CommandBuffer, texture: &Texture, red: bool) {
        let mut pass = draw::pass(texture, None);
        let [red, green] = [red, !red].map(|on| f64::from(u8::from(on)));
        pass.color_attachments[0].clear_color = ClearColor {
            red,
            green,
            blue: 0.0,
            alpha: 1.0,
        };
        (cb.render_command_encoder(&pass))
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .end_encoding();
    }

    /// How a command writes the heap texture over the other one's bytes: every texel's red to 255,
    /// but a draw's fragment function that of the first texel alone.
    #[derive(Clone, Copy, Debug)]
    enum Taken {
        Pass,
        Blit,
        Kernel,
        Draw,
    }

    /// In one command buffer: the heap texture is written, then the texture over the buffer, by a
    /// pass or a blit, then the heap texture again, in each of the four ways. It holds the last
    /// write, which the copy back of the texture over the buffer went ahead of.
    #[test]
    fn every_device_copies_a_texture_over_a_heap_buffer_back_before_a_heap_texture_takes_its_bytes()
    {
        let library = |text: &str| Library::from_air(&llvm_assemble_text(text)).expect("a library");
        let (kernels, fragment) = (library(ARGUMENT_KERNELS), library(ARGUMENT_FRAGMENT));
        let examples = draw::examples();
        let mut d = RenderPipelineDescriptor::new(draw::stage(&examples, "colored_vertex"));
        d.fragment = Some(draw::stage(&fragment, "argument_write_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kernel = draw::kernel_state(&device, &kernels, "argument_write");
            let drawn = draw::state(name, &device, &d);
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let queue: CommandQueue = device.new_command_queue(4).expect("a queue");
            let place = placed(name, &device);
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let handle = buffers.of(&device, &[0; 8]);
            place_id(&handle, &place.taker);
            let [reds, other, held] = [vec![255; TEXELS], texels(0x5A), texels(0)]
                .map(|bytes| plain(name, &device, &bytes));
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut wrong = Vec::new();
            for by_blit in [false, true] {
                for taken in [Taken::Pass, Taken::Blit, Taken::Kernel, Taken::Draw] {
                    let copies = || device.counters().metrics().over_copies;
                    let before = copies();
                    let written = (Resource::Texture(&place.taker), ResourceUsage::WRITE);
                    run(name, &queue, |cb| {
                        cleared(name, cb, &place.taker, false);
                        match by_blit {
                            true => blit(cb, &other, &place.over),
                            false => cleared(name, cb, &place.over, false),
                        }
                        match taken {
                            Taken::Pass => cleared(name, cb, &place.taker, true),
                            Taken::Blit => blit(cb, &reds, &place.taker),
                            Taken::Kernel => {
                                let mut encoder = (cb
                                    .compute_command_encoder(DispatchType::Serial))
                                .expect("an encoder");
                                ok(encoder.set_compute_pipeline_state(&kernel));
                                ok(encoder.set_buffer(Some(&handle), 0, 0));
                                ok(encoder.use_resource(written.0, written.1));
                                let d = place.taker.descriptor();
                                ok(encoder.dispatch_threads([d.width, d.height, 1], [8, 1, 1]));
                                encoder.end_encoding();
                            }
                            Taken::Draw => {
                                let mut encoder = (cb
                                    .render_command_encoder(&draw::pass(&color, None)))
                                .unwrap_or_else(|e| panic!("{name}: {e}"));
                                ok(encoder.use_resource(written.0, written.1));
                                ok(encoder.set_render_pipeline_state(&drawn));
                                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                                ok(encoder.set_fragment_buffer(Some(&handle), 0, 0));
                                ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                                encoder.end_encoding();
                            }
                        }
                    });
                    let copied = copies() - before;
                    run(name, &queue, |cb| blit(cb, &place.taker, &held));
                    let now = image(name, &held);
                    let texels = match taken {
                        Taken::Draw => 1,
                        _ => TEXELS / 4,
                    };
                    let kept = (0..texels).filter(|at| now[at * 4] == 255).count();
                    println!(
                        "taken bytes: {name}: {taken:?} after a blit {by_blit}: {kept} of {texels} \
                         texels, {copied} copies"
                    );
                    assert!(copied > 0, "{name}: {taken:?}: the image goes back");
                    if kept < texels {
                        wrong.push((by_blit, taken, kept));
                    }
                }
            }
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            drop((queue, reds, other, held, color, buffers, positions, colors));
            (device.release_block(place.released())).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// The heap texture is written; then the texture over the buffer is written, or read, or left
    /// alone, in a command buffer of its own; then the heap texture is written again, which moves it
    /// from undefined (`Metrics::heap_moves`) behind the write alone.
    #[test]
    fn every_device_moves_a_heap_texture_whose_bytes_a_texture_over_a_heap_buffer_wrote() {
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let place = placed(name, &device);
            let other = plain(name, &device, &texels(0x5A));
            let moves = || device.counters().metrics().heap_moves;
            let took: Vec<u64> = (0..3)
                .map(|between| {
                    run(name, &queue, |cb| cleared(name, cb, &place.taker, true));
                    run(name, &queue, |cb| match between {
                        0 => {}
                        1 => blit(cb, &place.over, &other),
                        _ => blit(cb, &other, &place.over),
                    });
                    let before = moves();
                    run(name, &queue, |cb| cleared(name, cb, &place.taker, true));
                    moves() - before
                })
                .collect();
            println!("taken bytes: {name}: the moves behind nothing, a read, a write: {took:?}");
            assert_eq!(took, [0, 0, 1], "{name}");
            drop((queue, other));
            (device.release_block(place.released())).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }
}
