//! Passes that draw into a texture over a buffer in an image of its own (`crate::over`) and read
//! as they draw. The target's bytes go back into the buffer inside the pass where a draw may read
//! them there, and what the pass draws from there on goes back too: a later command buffer finds
//! every draw's texels, through the target, and through another texture over the same bytes.
//!
//! Under a device cfg, on every device of the cfg's kind, in both forms of a Managed buffer: an
//! `RGBA8Unorm` target over host memory's import and over a Managed buffer, at a pitch no linear
//! image has. The import's texture is copied at each use on a device with memory of its own
//! whatever its pitch. Each pass clears the target and draws two triangles of a pixel each, or
//! one over the whole target:
//!
//! - `Named`: both draws read a position and a texture an argument buffer names, the pass's
//!   clear before them. None reads the target.
//! - `Own`: behind a memory barrier, the draw reads the target at its own pixel, and adds green.
//! - `Second`: as `Own`, through a second texture over the target's bytes.
//!
//! The reads, through the target and through a third texture over its bytes: by the pass's own command
//! buffer, behind the pass; by the next one of the queue, committed before the pass runs, so the two
//! may go in one submission; by one committed once the pass completed; and by one of another queue.
//!
//! And a pass over a Shared buffer, whose draws that rasterize nothing read it behind the target's
//! rows, with a draw into the target behind them; the same command buffer copies the rows out.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` adds its texture's texel at the fragment's own
//! pixel to the vertices' colour. `engine/resident_draws`' `rd_entry_vertex` places one small
//! triangle at the position its argument buffer points to, and `rd_entry_fragment` samples the
//! texture named there.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device_in_both_forms, finished, ran};
    use crate::tests::draw::on_device::{
        bytes_of, descriptor, examples, floats, library, pass_of, state, Buffers, GREEN,
    };
    use crate::tests::import::on_device::HostImport;
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandBuffer, Error,
        FunctionDescriptor, HostBytes, IndexClass, LoadAction, MemoryClass, PixelFormat,
        PrimitiveType, Region, RenderPipelineDescriptor, Resource, ResourceUsage,
        SamplerDescriptor, StageSource, StorageMode, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SIDE: u32 = 64;
    const ROW: u64 = SIDE as u64 * 4;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Shape {
        Named,
        Own,
        Second,
    }

    impl Shape {
        /// What the pass clears the target to, and the texel its draws leave: no two alike, so a
        /// read of what a shape before left there is no right one.
        const fn texels(self) -> ([f64; 4], [u8; 4]) {
            match self {
                Shape::Named => ([0.0, 0.0, 0.0, 1.0], [0, 255, 0, 255]),
                Shape::Own => ([0.0, 0.0, 1.0, 1.0], [0, 255, 255, 255]),
                Shape::Second => ([1.0, 0.0, 0.0, 1.0], [255, 255, 0, 255]),
            }
        }
    }

    /// The command buffer that reads what the pass left.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Reader {
        ItsOwn,
        CommittedBehind,
        AfterThePass,
        AnotherQueue,
    }

    /// The columns from the left, and the rows from the bottom, of the pixels `Named` draws.
    const DRAWN: [u32; 2] = [5, 40];

    /// The clip-space place, just below and left of its centre, of the pixel `at` columns and rows
    /// in: the triangle `rd_entry_vertex` places there covers that pixel's centre and no other.
    fn place(at: u32) -> f32 {
        (at as f32 + 0.5) * 2.0 / SIDE as f32 - 1.0 - 0.005
    }

    #[test]
    fn every_device_keeps_what_a_pass_drew_after_it_read() {
        let (examples, engine) = (examples(), library(&engine_dir().join("resident_draws.ll")));
        let own = descriptor(&examples, "own_pixel_fragment", FORMAT);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                engine.function(name).expect("the function"),
            ))
        };
        let mut named = RenderPipelineDescriptor::new(function("rd_entry_vertex"));
        named.fragment = Some(function("rd_entry_fragment"));
        named.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
        each_device_in_both_forms(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let align = (device.minimum_linear_texture_alignment(FORMAT))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(align) + align;
            let len = pitch * u64::from(SIDE);
            let Some(host) = HostImport::sized(name, &device, len) else {
                return;
            };
            let (own, named) = (state(name, &device, &own), state(name, &device, &named));
            let first = IndexClass::Texture.range().start;
            let samplers = IndexClass::Sampler.range().start;
            for (class, first, count) in [
                (IndexClass::Texture, first, 5),
                (IndexClass::Sampler, samplers, 1),
            ] {
                (device.grant_indices(class, first, count))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, 1, 1);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let green = (device.new_texture(&d, Some(first)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = Region {
                origin: [0; 3],
                size: [1; 3],
            };
            ok(green.replace_region(whole, 0, 0, HostBytes::from(&[0u8, 255, 0, 255][..]), 4, 4));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let entries = DRAWN.map(|at| {
                let position = buffers.of(&device, &floats(&[place(at), place(at), 0.0, 1.0]));
                let words = [
                    position.gpu_address(),
                    green.gpu_resource_id().to_bits(),
                    sampler.gpu_resource_id().to_bits(),
                ];
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                (position, buffers.of(&device, &bytes))
            });
            let covering = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let plus = buffers.of(&device, &floats(&[GREEN; 3].concat()));
            let outs = [(); 2].map(|()| buffers.of(&device, &vec![0; (ROW * 64) as usize]));
            let [drawing, other] = [(); 2].map(|()| device.new_command_queue(4).expect("a queue"));
            let event = device.new_shared_event().expect("a shared event");
            let under = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed =
                (crate::tests::managed::on_device::new_managed(&device, under.id, 0, len, len))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            settled(&device);
            let mut value = 0;
            let mut wrong = Vec::new();
            for (memory, buffer) in [
                ("host memory's import", &host.buffer),
                ("Managed", &managed),
            ] {
                let over = |usage, index| {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
                    d.usage = usage;
                    let texture = (buffer.new_texture(&d, Some(first + index), 0, pitch))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    assert!(texture.copied_over().is_some(), "{name}: its own image");
                    texture
                };
                let target = over(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET, 1);
                let second = over(TextureUsage::SHADER_READ, 2);
                let third = over(TextureUsage::SHADER_READ, 3);
                let read = |command_buffer: &CommandBuffer| {
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    for (texture, out) in [&target, &third].into_iter().zip(&outs) {
                        ok(encoder.copy_from_texture_to_buffer(
                            texture,
                            TexturePlace::default(),
                            [SIDE, SIDE, 1],
                            out,
                            BufferLayout {
                                offset: 0,
                                bytes_per_row: ROW,
                                bytes_per_image: 0,
                            },
                        ));
                    }
                    encoder.end_encoding();
                };
                let drawn = |command_buffer: &CommandBuffer, shape: Shape| {
                    let mut pass = pass_of(&target, LoadAction::Clear);
                    let ([r, g, b, a], _) = shape.texels();
                    pass.color_attachments[0].clear_color = ClearColor::new(r, g, b, a);
                    let mut encoder = (command_buffer.render_command_encoder(&pass))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    if shape == Shape::Named {
                        ok(encoder.set_render_pipeline_state(&named));
                        ok(encoder.use_resource(Resource::Texture(&green), ResourceUsage::READ));
                        for (position, entry) in &entries {
                            let position = Resource::Buffer(position);
                            ok(encoder.use_resource(position, ResourceUsage::READ));
                            ok(encoder.set_vertex_buffer(Some(entry), 0, 0));
                            ok(encoder.set_fragment_buffer(Some(entry), 0, 0));
                            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                        }
                    } else {
                        ok(encoder.memory_barrier());
                        ok(encoder.set_render_pipeline_state(&own));
                        ok(encoder.set_vertex_buffer(Some(&covering), 0, 0));
                        ok(encoder.set_vertex_buffer(Some(&plus), 0, 1));
                        let through = match shape {
                            Shape::Own => &target,
                            _ => &second,
                        };
                        ok(encoder.set_fragment_texture(Some(through), 0));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    encoder.end_encoding();
                };
                for shape in [Shape::Named, Shape::Own, Shape::Second] {
                    for reader in [
                        Reader::ItsOwn,
                        Reader::CommittedBehind,
                        Reader::AfterThePass,
                        Reader::AnotherQueue,
                    ] {
                        let before = device.counters().metrics().submissions;
                        let pass = drawing.command_buffer().expect("a command buffer");
                        value += 1;
                        ok(pass.encode_wait_for_event(event.as_event(), value));
                        drawn(&pass, shape);
                        if reader == Reader::ItsOwn {
                            read(&pass);
                        }
                        ok(pass.commit());
                        if matches!(reader, Reader::AfterThePass | Reader::AnotherQueue) {
                            event.set_signaled_value(value);
                            finished(name, &pass);
                        }
                        let queue = match reader {
                            Reader::ItsOwn => None,
                            Reader::AnotherQueue => Some(&other),
                            _ => Some(&drawing),
                        };
                        if let Some(queue) = queue {
                            let reading = queue.command_buffer().expect("a command buffer");
                            read(&reading);
                            ok(reading.commit());
                            event.set_signaled_value(value);
                            finished(name, &reading);
                            assert_eq!(reading.error(), None, "{name}");
                        }
                        event.set_signaled_value(value);
                        finished(name, &pass);
                        assert_eq!(pass.error(), None, "{name}");
                        let went = device.counters().metrics().submissions - before;
                        let (_, want) = shape.texels();
                        for (through, out) in ["the target", "a third texture"].iter().zip(&outs) {
                            let held = bytes_of(out);
                            let texel = |x: u32, y: u32| -> [u8; 4] {
                                let at = (u64::from(y) * ROW + u64::from(x) * 4) as usize;
                                std::array::from_fn(|i| held[at + i])
                            };
                            let got = match shape {
                                Shape::Named => DRAWN.map(|at| texel(at, SIDE - 1 - at)),
                                _ => [texel(0, 0), texel(33, 20)],
                            };
                            let what = format!(
                                "{memory}, {shape:?}, read in {reader:?} through {through}: \
                                 {got:?}, drew {want:?}, {went} submissions"
                            );
                            println!("reading passes: {name}: {what}");
                            wrong.extend((got != [want; 2]).then_some(what));
                        }
                    }
                }
            }
            assert!(wrong.is_empty(), "{name}: {wrong:#?}");
            drop((managed, under, event, drawing, other, outs));
            host.end(&device);
        });
    }

    /// Draws that rasterize nothing and read their vertices behind the target's rows, in the
    /// buffer it lies over, take the target's bytes back into it, as a buffer is read whole; the
    /// draw behind them draws into the target, and its texels are in the buffer after the pass.
    #[test]
    fn every_device_keeps_what_a_pass_drew_behind_draws_that_rasterize_nothing() {
        let library = examples();
        let drawing = descriptor(&library, "colored_fragment", FORMAT);
        let mut hidden = descriptor(&library, "colored_fragment", FORMAT);
        (hidden.fragment, hidden.rasterization_enabled) = (None, false);
        each_device_in_both_forms(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let align = (device.minimum_linear_texture_alignment(FORMAT))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(align) + align;
            let rows = pitch * u64::from(SIDE);
            let (drawing, hidden) = (
                state(name, &device, &drawing),
                state(name, &device, &hidden),
            );
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let under = (device.take_block(MemoryClass::Shared, rows + 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(under.id, 0, rows + 256, Some(rows + 256)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (buffer.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(target.copied_over().is_some(), "{name}: its own image");
            let mut buffers = Buffers::new(&device);
            let covering = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let green = buffers.of(&device, &floats(&[GREEN; 3].concat()));
            let out = buffers.of(&device, &vec![0; rows as usize]);
            let queue = device.new_command_queue(2).expect("a queue");
            for count in 1..4 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut pass = pass_of(&target, LoadAction::Clear);
                pass.color_attachments[0].clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&buffer), rows, 0));
                ok(encoder.set_vertex_buffer(Some(&green), 0, 1));
                ok(encoder.set_render_pipeline_state(&hidden));
                for _ in 0..count {
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                ok(encoder.set_render_pipeline_state(&drawing));
                ok(encoder.set_vertex_buffer(Some(&covering), 0, 0));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                ok(encoder.copy_from_buffer_to_buffer(&buffer, 0, &out, 0, rows));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let held = bytes_of(&out);
                let got = [[0, 0], [33, 20]].map(|[x, y]| {
                    let at = (y * pitch + x * 4) as usize;
                    <[u8; 4]>::try_from(&held[at..at + 4]).expect("a texel")
                });
                assert_eq!(
                    got,
                    [[0, 255, 0, 255]; 2],
                    "{name}: drawn behind {count} draws that rasterize nothing"
                );
            }
        });
    }
}
