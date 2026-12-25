//! An open render pass cut in two between two command buffers
//! (`RenderCommandEncoder::continue_in`), under a device cfg on every device of the cfg's kind:
//!
//! - A pass of six draws, its state set before the first and little of it changed after, cut before
//!   its first draw, once, three times, twice with no draw between and after its last draw, holds
//!   the texels it holds uncut, at one sample, its colour loaded, and resolved from four, its
//!   colour cleared. The state carried is the pipeline state, a buffer, inline bytes, a texture and
//!   a sampler, the cull mode and winding (each step draws a triangle they cull), the viewport, one
//!   of a negative width among them, the scissor, the depth-stencil state, its references, the
//!   blend colour and the depth bias; the last draw tests the depth and the stencil the earlier
//!   pieces stored, whose store action is `DontCare`. The first command buffer commits at once, and
//!   the second answers `EncoderOpen` until the encoder ends. A copy committed between two pieces
//!   copies.
//! - A depth range set before a cut holds after it, with a depth attachment: in OpenGL mode, whose
//!   clip volume reaches down to `-w`, one that Vulkan takes there, and in a plain pass one past
//!   `[0, 1]`. A draw behind the cut, with nothing set since, draws as the one ahead of it.
//! - A pass whose draw reads its attachment through a texture is cut before that draw and holds the
//!   uncut texels, with the attachment feedback loop and without it; after the draw it is kept
//!   whole, but where the draw reads its input attachment in place.
//! - A pass is kept whole for a memoryless attachment, a set visibility mode, a command buffer
//!   that failed, a two-plane attachment and another queue's command buffer, and refused for a
//!   committed, an encoding and another device's one: after each, the pass draws on to its uncut
//!   texels, and the other command buffer commits empty.
//! - A visibility offset taken before a cut stays taken after it, and each piece's modes write
//!   their results.
//! - A fence updated before a cut is waited for until the last piece ran, and a fence waited on
//!   before it orders the last piece too.
//! - Inline bytes bound before a cut, in a chunk of the ring and in a block of their own, are read
//!   after the first command buffer completed and dropped and every chunk of the ring was written
//!   again, and also where the first command buffer drops uncommitted; 200 cuts leave the ring no
//!   larger than 100 did. So are those of two passes that go on in one command buffer.
//! - `reads_unbound` and `writes_unbound` answer for each command buffer's own draws, and
//!   `wrote_block` for what was declared before the cut in both.
//! - A heap declared before a cut lives until the second piece retires.
//! - The user-space instructions of one cut stay within a bar.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{
        behind_busy, each_device, each_device_and_without, each_device_in_both_forms, finished,
        on_each_device, ran, within, Without,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, readable, stage, state, target, texels,
        vertices, Buffers, BLUE, GREEN, SIDE,
    };
    use crate::tests::managed::on_device::new_managed;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandBufferError,
        CommandBufferStatus, CommandQueue, CompareFunction, CullMode, DepthStencilDescriptor,
        DepthStencilState, Device, DeviceOptions, DispatchType, Error, FunctionDescriptor,
        HostBytes, IndexBuffer, IndexClass, IndexType, Instance, KeptWhole, LoadAction,
        MemoryClass, PassCut, PixelFormat, PrimitiveType, Refusal, Region, RenderCommandEncoder,
        RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState, Resource,
        ResourceUsage, SamplerDescriptor, SamplerState, ScissorRect, StageSource, StencilOperation,
        StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage, Viewport,
        VisibilityResultMode, Winding, YCbCrMatrix, YCbCrRange,
    };
    use metal2vulkan::metal::BlendFactor;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    const TRIANGLE: PrimitiveType = PrimitiveType::Triangle;

    /// The first vertex of each triangle of `vertices`: the top half in green, and the whole
    /// target in blue and in white.
    const TOP: u64 = 0;
    const WHOLE: u64 = 3;
    const WHITE: u64 = 6;

    fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    fn encoding(result: Result<(), Error>) -> bool {
        matches!(result, Err(Error::Refused(Refusal::EncoderOpen)))
    }

    /// Cuts `encoder`'s pass, `held` its command buffer: the first piece's, committed at once,
    /// `held` then the one the encoder goes on in, which is encoding.
    fn cut(
        name: &str,
        queue: &CommandQueue,
        encoder: &mut RenderCommandEncoder,
        held: &mut CommandBuffer,
    ) -> CommandBuffer {
        let first = held.clone();
        *held = queue.command_buffer().expect("a command buffer");
        assert_eq!(encoder.pass_kept_whole(), None, "{name}: a pass to cut");
        assert_eq!(ok(name, encoder.continue_in(held)), PassCut::Cut, "{name}");
        ok(name, first.commit());
        assert!(
            encoding(held.commit()) && encoding(held.blit_command_encoder().map(|_| ())),
            "{name}: the second command buffer has the encoder open"
        );
        first
    }

    /// What the six draws draw with.
    struct Scene {
        blended: RenderPipelineState,
        added: RenderPipelineState,
        positions: Buffer,
        colors: Vec<u8>,
        /// Each triangle's vertices the other way around.
        reversed: Buffer,
        marks: DepthStencilState,
        tests: DepthStencilState,
        tint: Texture,
        sampler: SamplerState,
        samples: u32,
    }

    /// The states' descriptors: blended by the blend colour, and one that adds a texture's texel.
    fn descriptors(library: &crate::Library, samples: u32) -> [RenderPipelineDescriptor; 2] {
        let depth = PixelFormat::Depth32FloatStencil8;
        ["colored_fragment", "own_pixel_fragment"].map(|fragment| {
            let mut d = descriptor(library, fragment, PixelFormat::RGBA8Unorm);
            let color = d.color_attachments[0].as_mut().expect("a colour");
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::BlendColor;
            color.destination_rgb_blend_factor = BlendFactor::OneMinusBlendColor;
            d.depth_format = Some(depth);
            d.stencil_format = Some(depth);
            d.raster_sample_count = samples;
            d
        })
    }

    impl Scene {
        fn new(name: &str, device: &Device, d: &[RenderPipelineDescriptor; 2]) -> Scene {
            let mut buffers = Buffers::new(device);
            let (positions, _) = vertices(device, &mut buffers);
            let colors: Vec<f32> = [GREEN, BLUE, [1.0; 4]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let reversed: Vec<u8> = [2u16, 1, 0, 5, 4, 3, 8, 7, 6]
                .iter()
                .flat_map(|index| index.to_le_bytes())
                .collect();
            let faces = |compare, pass| {
                let mut d = DepthStencilDescriptor::default();
                d.depth_write_enabled = true;
                d.depth_compare_function = CompareFunction::LessEqual;
                for face in [&mut d.front_face_stencil, &mut d.back_face_stencil] {
                    face.stencil_compare_function = compare;
                    face.depth_stencil_pass_operation = pass;
                }
                device.new_depth_stencil_state(&d)
            };
            let tint = readable(device, PixelFormat::RGBA8Unorm, 1, 4096);
            let red = texels(|x, _| [x as f32 / 255.0, 0.0, 0.0, 0.0]);
            let row = u64::from(SIDE * 4);
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let bytes = HostBytes::from(&red[..]);
            ok(
                name,
                tint.replace_region(whole, 0, 0, bytes, row, row * u64::from(SIDE)),
            );
            Scene {
                blended: state(name, device, &d[0]),
                added: state(name, device, &d[1]),
                positions,
                colors: floats(&colors),
                reversed: buffers.of(device, &reversed),
                marks: faces(CompareFunction::Always, StencilOperation::Replace),
                tests: faces(CompareFunction::Equal, StencilOperation::Keep),
                tint,
                sampler: ok(name, device.new_sampler_state(&SamplerDescriptor::new(), 1)),
                samples: d[0].raster_sample_count,
            }
        }

        /// Draws the triangle from vertex `first` as the encoder's state shows it, and the white
        /// one as it culls it.
        fn draw(&self, encoder: &mut RenderCommandEncoder, first: u64) -> Result<(), Error> {
            let indices = IndexBuffer {
                buffer: &self.reversed,
                offset: 2 * first,
                index_type: IndexType::UInt16,
            };
            encoder.draw_indexed_primitives(TRIANGLE, 3, indices, 1, 0, 0)?;
            encoder.draw_primitives(TRIANGLE, WHITE as u32, 3, 1, 0)
        }

        /// The pass's draw `at` of [`DRAWS`], and what it sets first.
        fn step(&self, at: usize, encoder: &mut RenderCommandEncoder) -> Result<(), Error> {
            let viewport = |znear| Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: f64::from(SIDE),
                znear,
                zfar: 1.0,
            };
            let scissor = |x, y, width, height| ScissorRect {
                x,
                y,
                width,
                height,
            };
            match at {
                0 => {
                    encoder.set_render_pipeline_state(&self.blended)?;
                    encoder.set_vertex_buffer(Some(&self.positions), 0, 0)?;
                    encoder.set_vertex_bytes(&self.colors, 1)?;
                    encoder.set_fragment_texture(Some(&self.tint), 0)?;
                    encoder.set_fragment_sampler_state(Some(&self.sampler), 2)?;
                    encoder.set_cull_mode(CullMode::Front);
                    encoder.set_front_facing_winding(Winding::CounterClockwise);
                    encoder.set_viewport(viewport(0.25))?;
                    encoder.set_scissor_rect(scissor(1, 1, 6, 6));
                    encoder.set_depth_stencil_state(Some(&self.marks))?;
                    encoder.set_stencil_reference_value(7);
                    encoder.set_blend_color(0.5, 0.25, 0.75, 1.0);
                    encoder.set_depth_bias(4096.0, 0.0, 0.0);
                    self.draw(encoder, TOP)
                }
                // With nothing set since the last.
                1 => self.draw(encoder, WHOLE),
                2 => {
                    encoder.set_scissor_rect(scissor(0, 2, 8, 3));
                    self.draw(encoder, WHOLE)
                }
                // Through a viewport of a negative width, which turns each triangle around.
                3 => {
                    let across = viewport(0.25);
                    encoder.set_viewport(Viewport {
                        origin_x: across.width,
                        width: -across.width,
                        ..across
                    })?;
                    encoder.set_front_facing_winding(Winding::Clockwise);
                    encoder.set_stencil_front_back_reference_value(9, 9);
                    self.draw(encoder, TOP)
                }
                4 => {
                    encoder.set_render_pipeline_state(&self.added)?;
                    self.draw(encoder, WHOLE)
                }
                // Where the stencil holds the last reference, nearer than what the depth holds.
                _ => {
                    encoder.set_render_pipeline_state(&self.blended)?;
                    encoder.set_depth_stencil_state(Some(&self.tests))?;
                    encoder.set_scissor_rect(scissor(0, 0, 8, 8));
                    encoder.set_viewport(viewport(0.0))?;
                    encoder.set_front_facing_winding(Winding::CounterClockwise);
                    self.draw(encoder, WHOLE)
                }
            }
        }
    }

    /// The draws of [`Scene::step`].
    const DRAWS: usize = 6;

    /// The texels of the pass of a scene's draws cut before each draw of `cuts`, [`DRAWS`] after
    /// the last.
    fn drawn(name: &str, device: &Device, scene: &Scene, cuts: &[usize]) -> Vec<u8> {
        let name = &format!("{name}, cut at {cuts:?}");
        let into = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
        let attachment = |format| {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            if scene.samples > 1 {
                d.texture_type = TextureType::Type2DMultisample;
            }
            d.sample_count = scene.samples;
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            ok(name, device.new_texture_for_views(&d))
        };
        let depth = attachment(PixelFormat::Depth32FloatStencil8);
        // At one sample the pass loads a colour an earlier pass cleared to; else it clears to it.
        let clear = |texture: &Texture| {
            let mut p = pass(texture, None);
            p.color_attachments[0].clear_color = ClearColor::new(0.25, 0.5, 0.125, 1.0);
            p
        };
        let queue = device.new_command_queue(8).expect("a queue");
        let mut p = match scene.samples {
            1 => {
                let earlier = queue.command_buffer().expect("a command buffer");
                ok(name, earlier.render_command_encoder(&clear(&into))).end_encoding();
                ran(name, &earlier);
                let mut p = pass(&into, None);
                p.color_attachments[0].load_action = LoadAction::Load;
                p
            }
            _ => {
                let mut p = clear(&attachment(PixelFormat::RGBA8Unorm));
                p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                p.color_attachments[0].resolve_texture = Some(into.clone());
                p
            }
        };
        p.depth_attachment.texture = Some(depth.clone());
        p.depth_attachment.load_action = LoadAction::Clear;
        p.depth_attachment.store_action = StoreAction::DontCare;
        p.stencil_attachment.texture = Some(depth);
        p.stencil_attachment.load_action = LoadAction::Clear;
        p.stencil_attachment.store_action = StoreAction::DontCare;
        let mut buffers = Buffers::new(device);
        let (source, copy) = (
            buffers.of(device, &[0x5a; 64]),
            buffers.of(device, &[0; 64]),
        );
        let mut held = queue.command_buffer().expect("a command buffer");
        let mut encoder = ok(name, held.render_command_encoder(&p));
        let mut before = Vec::new();
        for at in 0..=DRAWS {
            for _ in cuts.iter().filter(|&&cut| cut == at) {
                let bound = encoder.tables_for_test().0;
                before.push(cut(name, &queue, &mut encoder, &mut held));
                assert_eq!(
                    encoder.tables_for_test().0,
                    bound,
                    "{name}: the slots filled"
                );
                // Another's work, committed between the pieces.
                let between = queue.command_buffer().expect("a command buffer");
                let mut blit = ok(name, between.blit_command_encoder());
                ok(
                    name,
                    blit.copy_from_buffer_to_buffer(&source, 0, &copy, 0, 64),
                );
                blit.end_encoding();
                ok(name, between.commit());
                before.push(between);
            }
            if at < DRAWS {
                ok(name, scene.step(at, &mut encoder));
            }
        }
        encoder.end_encoding();
        ran(name, &held);
        for command_buffer in &before {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}: a piece");
        }
        if !cuts.is_empty() {
            let contents = copy.contents().expect("a Shared buffer");
            // SAFETY: the buffer is 64 bytes long, and the copies into it completed.
            let copied = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 64) };
            assert_eq!(copied, [0x5a; 64], "{name}: the copy between the pieces");
        }
        read(&into, 4)
    }

    /// The cut passes of a scene of `samples` samples against the uncut one.
    fn cuts_draw_the_same(name: &str, device: &Device, d: &[RenderPipelineDescriptor; 2]) {
        (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.grant_indices(IndexClass::Sampler, 1, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let scene = Scene::new(name, device, d);
        let whole = drawn(name, device, &scene, &[]);
        let distinct: std::collections::BTreeSet<_> = whole.chunks(4).collect();
        assert!(
            distinct.len() >= 6,
            "{name}: the draws show apart: {distinct:?}"
        );
        for cuts in [
            &[0][..],
            &[1],
            &[3],
            &[5],
            &[1, 2, 4],
            &[2, 2],
            &[0, 0, 5],
            &[DRAWS],
        ] {
            assert_eq!(
                drawn(name, device, &scene, cuts),
                whole,
                "{name}: the texels of the pass cut at {cuts:?}"
            );
        }
    }

    #[test]
    fn every_device_draws_a_cut_pass_as_the_uncut_one() {
        let library = examples();
        let d = descriptors(&library, 1);
        each_device(|name, _, device| {
            cuts_draw_the_same(name, &device, &d);
        });
    }

    #[test]
    fn every_device_resolves_a_cut_pass_as_the_uncut_one() {
        let library = examples();
        let d = descriptors(&library, 4);
        each_device(|name, _, device| {
            cuts_draw_the_same(name, &device, &d);
        });
    }

    /// A pass with a depth attachment, in OpenGL mode and not, whose viewport's depth range is set
    /// once: a draw of clip depth `z` into the left half, a cut, and the same into the right half.
    /// Each writes its `[[position]].z`, -9 where nothing drew: the range maps -1 to 1 in the
    /// mode, and 0 to 1 without it.
    #[test]
    fn every_device_draws_behind_a_cut_through_the_depth_range_set_before_it() {
        let library = library(&engine_dir().join("depth_past_range.ll"));
        each_device(|name, _, device| {
            // Clip depth -0.5 is outside a plain pass's volume, and depth 1.25 is not the range's
            // that Vulkan takes, 0 to 1.
            for (open_gl, [znear, zfar], z, drawn) in [
                (true, [0.5, 1.0], -0.5_f32, 0.25_f32),
                (false, [-0.5, 3.0], 0.5, 1.25),
            ] {
                let name = &format!("{name}, OpenGL mode {open_gl}");
                if open_gl && !device.supports_open_gl_depth_mode() {
                    println!("SKIPPED {name}: the device takes no pass in the mode");
                    continue;
                }
                let mut d = RenderPipelineDescriptor::new(stage(&library, "dpr_cover"));
                d.fragment = Some(stage(&library, "dpr_position"));
                d.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float));
                d.depth_format = Some(PixelFormat::Depth32Float);
                d.private.open_gl_mode_enabled = open_gl;
                let state = state(name, &device, &d);
                let usage = TextureUsage::RENDER_TARGET;
                let color = target(&device, PixelFormat::R32Float, usage);
                let mut p = pass(&color, None);
                p.color_attachments[0].clear_color = ClearColor::new(-9.0, 0.0, 0.0, 0.0);
                p.depth_attachment.texture =
                    Some(target(&device, PixelFormat::Depth32Float, usage));
                p.depth_attachment.load_action = LoadAction::Clear;
                p.open_gl_mode_enabled = open_gl;
                let queue = device.new_command_queue(4).expect("a queue");
                let mut held = queue.command_buffer().expect("a command buffer");
                let mut encoder = ok(name, held.render_command_encoder(&p));
                ok(name, encoder.set_render_pipeline_state(&state));
                let side = f64::from(SIDE);
                let viewport = Viewport {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: side,
                    height: side,
                    znear,
                    zfar,
                };
                ok(name, encoder.set_viewport(viewport));
                ok(name, encoder.set_vertex_bytes(&z.to_le_bytes(), 0));
                let half = u64::from(SIDE / 2);
                for x in [0, half] {
                    if x > 0 {
                        cut(name, &queue, &mut encoder, &mut held);
                    }
                    encoder.set_scissor_rect(ScissorRect {
                        x,
                        y: 0,
                        width: half,
                        height: SIDE.into(),
                    });
                    ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                }
                encoder.end_encoding();
                ran(name, &held);
                let row: Vec<f32> = (read(&color, 4)[..4 * SIDE as usize].as_chunks::<4>().0)
                    .iter()
                    .map(|texel| f32::from_le_bytes(*texel))
                    .collect();
                let expected = [drawn; SIDE as usize];
                assert_eq!(
                    row, expected,
                    "{name}: the depths ahead of the cut and behind it"
                );
            }
        });
    }

    #[test]
    fn every_device_cuts_a_pass_until_a_draw_reads_its_attachment() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let reading = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let without = Without::FeedbackLoop;
        each_device_and_without(without, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (plain, reading) = (state(name, &device, &plain), state(name, &device, &reading));
            let mut buffers = Buffers::new(&device);
            let (positions, _) = vertices(&device, &mut buffers);
            let colors: Vec<f32> = [GREEN, BLUE, [1.0, 0.0, 0.0, 0.0]]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let in_place = !device.core().capabilities.feedback_loop && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            let mut texels = Vec::new();
            for cuts in [false, true] {
                let mut held = queue.command_buffer().expect("a command buffer");
                let mut encoder = ok(name, held.render_command_encoder(&pass(&color, None)));
                ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(name, encoder.set_fragment_texture(Some(&color), 0));
                ok(name, encoder.set_render_pipeline_state(&plain));
                ok(
                    name,
                    encoder.draw_primitives(TRIANGLE, WHOLE as u32, 3, 1, 0),
                );
                ok(name, encoder.memory_barrier());
                if cuts {
                    cut(name, &queue, &mut encoder, &mut held);
                }
                ok(name, encoder.set_render_pipeline_state(&reading));
                ok(name, encoder.draw_primitives(TRIANGLE, TOP as u32, 3, 1, 0));
                if cuts && in_place {
                    cut(name, &queue, &mut encoder, &mut held);
                } else if cuts {
                    let next = queue.command_buffer().expect("a command buffer");
                    let whole = PassCut::Whole(KeptWhole::AttachmentRead);
                    assert_eq!(ok(name, encoder.continue_in(&next)), whole, "{name}");
                    ran(name, &next);
                }
                ok(name, encoder.memory_barrier());
                ok(
                    name,
                    encoder.draw_primitives(TRIANGLE, WHITE as u32, 3, 1, 0),
                );
                encoder.end_encoding();
                ran(name, &held);
                texels.push(read(&color, 4));
            }
            assert_eq!(texels[1], texels[0], "{name}: the texels of the cut pass");
        });
    }

    #[test]
    fn every_device_draws_on_in_a_pass_kept_whole() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut two = plain.clone();
        two.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, instance, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (plain, two) = (state(name, &device, &plain), state(name, &device, &two));
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let counts = buffers.of(&device, &[0xaa; 16]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Memoryless;
            let memoryless = ok(name, device.new_texture_for_views(&d));
            let queue = device.new_command_queue(4).expect("a queue");
            let other_queue = device.new_command_queue(4).expect("a queue");
            let (_, physical) = &devices_of_the_cfgs_kind(instance)[0];
            let other = ok(name, Device::new(physical, DeviceOptions::default()));
            let foreign_queue = other.new_command_queue(1).expect("a queue");
            // The pass `d` drawn through `state` in two draws, `between` between them.
            let encoded = |d: &RenderPassDescriptor,
                           state: &RenderPipelineState,
                           between: &dyn Fn(&mut RenderCommandEncoder)| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = ok(name, command_buffer.render_command_encoder(d));
                ok(name, encoder.set_render_pipeline_state(state));
                ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(
                    name,
                    encoder.draw_primitives(TRIANGLE, WHOLE as u32, 3, 1, 0),
                );
                between(&mut encoder);
                ok(name, encoder.draw_primitives(TRIANGLE, TOP as u32, 3, 1, 0));
                encoder.end_encoding();
                command_buffer
            };
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLUE,
            });
            let kept = |encoder: &mut RenderCommandEncoder, next: &CommandBuffer, why| {
                let bound = encoder.tables_for_test();
                let answer = ok(name, encoder.continue_in(next));
                assert_eq!(answer, PassCut::Whole(why), "{name}");
                assert_eq!(
                    encoder.tables_for_test(),
                    bound,
                    "{name}: {why:?}: the slots"
                );
            };
            // As above, and the other command buffer commits empty.
            let whole = |encoder: &mut RenderCommandEncoder, why| {
                let next = queue.command_buffer().expect("a command buffer");
                assert_eq!(encoder.pass_kept_whole(), Some(why), "{name}");
                kept(encoder, &next, why);
                ran(name, &next);
            };
            let refused = |encoder: &mut RenderCommandEncoder, next: &CommandBuffer, want: &str| {
                assert_eq!(encoder.pass_kept_whole(), None, "{name}: {want}");
                let answer = encoder.continue_in(next);
                let Err(Error::Refused(refusal)) = answer else {
                    panic!("{name}: {want}: {answer:?}");
                };
                assert_eq!(format!("{refusal:?}"), want, "{name}");
            };
            let single = pass(&color, None);

            let mut with = pass(&color, None);
            with.color_attachments[1].texture = Some(memoryless.clone());
            with.color_attachments[1].load_action = LoadAction::Clear;
            with.color_attachments[1].store_action = StoreAction::DontCare;
            let command_buffer = encoded(&with, &two, &|encoder| {
                whole(encoder, KeptWhole::Memoryless);
            });
            ran(name, &command_buffer);
            assert_eq!(
                read(&color, 4),
                want,
                "{name}: beside a memoryless attachment"
            );

            let mut with = pass(&color, None);
            with.visibility_result_buffer = Some(counts.clone());
            let command_buffer = encoded(&with, &plain, &|encoder| {
                ok(
                    name,
                    encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0),
                );
                whole(encoder, KeptWhole::Visibility);
                ok(
                    name,
                    encoder.draw_primitives(TRIANGLE, WHOLE as u32, 3, 1, 0),
                );
                whole(encoder, KeptWhole::Visibility);
            });
            ran(name, &command_buffer);
            assert_eq!(read(&color, 4), want, "{name}: with a mode set");
            assert_eq!(words(&counts)[0], 96, "{name}: the samples counted");

            for case in 0..4 {
                let command_buffer = encoded(&single, &plain, &|encoder| match case {
                    0 => {
                        let next = other_queue.command_buffer().expect("a command buffer");
                        assert_eq!(encoder.pass_kept_whole(), None, "{name}");
                        kept(encoder, &next, KeptWhole::OtherQueue);
                        ran(name, &next);
                    }
                    1 => {
                        let next = queue.command_buffer().expect("a command buffer");
                        ran(name, &next);
                        refused(encoder, &next, "Committed");
                    }
                    2 => {
                        let next = queue.command_buffer().expect("a command buffer");
                        let blit = ok(name, next.blit_command_encoder());
                        refused(encoder, &next, "EncoderOpen");
                        blit.end_encoding();
                        ran(name, &next);
                    }
                    _ => {
                        let next = foreign_queue.command_buffer().expect("a command buffer");
                        refused(encoder, &next, "OtherDevice");
                        ran(name, &next);
                    }
                });
                ran(name, &command_buffer);
                assert_eq!(read(&color, 4), want, "{name}: case {case}");
            }

            let command_buffer = encoded(&single, &plain, &|encoder| {
                let declared = Resource::Texture(&memoryless);
                ok(name, encoder.use_resource(declared, ResourceUsage::READ));
                whole(encoder, KeptWhole::Failing);
            });
            ok(name, command_buffer.commit());
            finished(name, &command_buffer);
            assert_eq!(
                command_buffer.error(),
                Some(CommandBufferError::InvalidResource),
                "{name}"
            );

            // A two-plane attachment, cleared alone.
            let len = 256 * u64::from(SIDE);
            let block = (device.take_block(MemoryClass::Shared, 2 * len)).expect("a block");
            let surface = ok(name, device.new_buffer(block.id, 0, 2 * len, Some(0)));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGB84202P, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt709);
            let planes = [(0, 256), (len, 256)];
            let made = surface.new_ycbcr_texture(&d, Some(4097), planes, conversion);
            let planes = ok(name, made);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = ok(
                name,
                command_buffer.render_command_encoder(&pass(&planes, None)),
            );
            whole(&mut encoder, KeptWhole::Planes);
            encoder.end_encoding();
            ran(name, &command_buffer);
            drop((planes, surface, block));
            drop((foreign_queue, other));
        });
    }

    /// The first two 64-bit words of `buffer`.
    fn words(buffer: &Buffer) -> [u64; 2] {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds 16 bytes, which the finished command buffers wrote.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 16) };
        [0, 8].map(|at| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes")))
    }

    #[test]
    fn every_device_keeps_a_visibility_offset_taken_across_a_cut() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let counts = buffers.of(&device, &[0xaa; 16]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let mut held = queue.command_buffer().expect("a command buffer");
            let mut p = pass(&color, None);
            p.visibility_result_buffer = Some(counts.clone());
            let mut encoder = ok(name, held.render_command_encoder(&p));
            let (counting, off) = (
                VisibilityResultMode::Counting,
                VisibilityResultMode::Disabled,
            );
            ok(name, encoder.set_render_pipeline_state(&state));
            ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(name, encoder.set_visibility_result_mode(counting, 0));
            ok(
                name,
                encoder.draw_primitives(TRIANGLE, WHOLE as u32, 3, 1, 0),
            );
            ok(name, encoder.set_visibility_result_mode(off, 0));
            let first = cut(name, &queue, &mut encoder, &mut held);
            let taken = encoder.set_visibility_result_mode(counting, 0);
            assert!(
                matches!(
                    taken,
                    Err(Error::Refused(Refusal::VisibilityResultOffsetTaken {
                        offset: 0
                    }))
                ),
                "{name}: {taken:?}"
            );
            ok(name, encoder.set_visibility_result_mode(counting, 8));
            ok(name, encoder.draw_primitives(TRIANGLE, TOP as u32, 3, 1, 0));
            ok(name, encoder.set_visibility_result_mode(off, 0));
            // A piece that sets no mode writes no result.
            cut(name, &queue, &mut encoder, &mut held);
            ok(name, encoder.draw_primitives(TRIANGLE, TOP as u32, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &held);
            finished(name, &first);
            assert_eq!(words(&counts), [64, 32], "{name}: each piece's samples");
        });
    }

    #[test]
    fn every_device_waits_on_a_cut_pass_s_fence_until_its_last_piece() {
        each_device(|name, _, device| {
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let (a, b) = (
                device.new_command_queue(16).expect("a queue"),
                device.new_command_queue(16).expect("a queue"),
            );
            let staged = |command_buffer: &CommandBuffer| {
                within(name, || {
                    command_buffer.status() != CommandBufferStatus::Committed
                });
            };
            // Updated before the cut: an empty wait on another queue completes after the last
            // piece, held in a group behind busy work, though the first has completed.
            let fence = device.new_fence();
            let mut held = a.command_buffer().expect("a command buffer");
            let mut encoder = ok(name, held.render_command_encoder(&pass(&color, None)));
            ok(name, encoder.update_fence(&fence));
            let first = cut(name, &a, &mut encoder, &mut held);
            encoder.end_encoding();
            finished(name, &first);
            behind_busy(name, &device, &a, |busy, _, _| {
                ok(name, held.commit());
                staged(&held);
                let waiter = b.command_buffer().expect("a command buffer");
                let mut compute = ok(name, waiter.compute_command_encoder(DispatchType::Serial));
                ok(name, compute.wait_for_fence(&fence));
                compute.end_encoding();
                ok(name, waiter.commit());
                thread::sleep(Duration::from_millis(50));
                assert_ne!(
                    waiter.status(),
                    CommandBufferStatus::Completed,
                    "{name}: the wait, before the last piece ran"
                );
                busy.open();
                finished(name, &waiter);
                assert_eq!(
                    held.status(),
                    CommandBufferStatus::Completed,
                    "{name}: the last piece, once the wait completed"
                );
            });
            // Waited on before the cut: the last piece, on a queue with nothing in flight, runs
            // after an update held in a group since.
            let fence = device.new_fence();
            let mut held = b.command_buffer().expect("a command buffer");
            let mut encoder = ok(name, held.render_command_encoder(&pass(&color, None)));
            ok(name, encoder.wait_for_fence(&fence));
            let first = cut(name, &b, &mut encoder, &mut held);
            encoder.end_encoding();
            finished(name, &first);
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &[0; 64]);
            behind_busy(name, &device, &a, |busy, _, _| {
                let updater = a.command_buffer().expect("a command buffer");
                let mut blit = ok(name, updater.blit_command_encoder());
                ok(name, blit.fill_buffer(&filled, 0..64, 0x5a));
                ok(name, blit.update_fence(&fence));
                blit.end_encoding();
                ok(name, updater.commit());
                staged(&updater);
                ok(name, held.commit());
                busy.open();
                finished(name, &held);
                assert_eq!(
                    updater.status(),
                    CommandBufferStatus::Completed,
                    "{name}: the update, once the last piece completed"
                );
            });
        });
    }

    /// Two passes of command buffers of their own go on in one third, one after the other, each
    /// drawing there with inline bytes bound before its cut. The two first ones run and drop, and
    /// every chunk of the ring is written again, before the third commits. 100 more of them leave
    /// the ring no larger than 100 did.
    #[test]
    fn every_device_reads_the_inline_bytes_of_two_passes_that_go_on_in_one_buffer() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let color = [(); 3].map(|()| {
                target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let whole = floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
            let queue = device.new_command_queue(4).expect("a queue");
            let two = |rewrites: bool| {
                let third = queue.command_buffer().expect("a command buffer");
                for (at, to) in [BLUE, GREEN].into_iter().enumerate() {
                    let first = queue.command_buffer().expect("a command buffer");
                    let mut encoder =
                        ok(name, first.render_command_encoder(&pass(&color[at], None)));
                    ok(name, encoder.set_render_pipeline_state(&state));
                    ok(name, encoder.set_vertex_bytes(&whole, 0));
                    ok(
                        name,
                        encoder.set_vertex_bytes(&floats(&[to; 3].concat()), 1),
                    );
                    assert_eq!(ok(name, encoder.continue_in(&third)), PassCut::Cut);
                    ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(name, &first);
                }
                if rewrites {
                    write_the_ring(name, &device, &color[2]);
                }
                ran(name, &third);
            };
            two(true);
            for (at, to) in [BLUE, GREEN].into_iter().enumerate() {
                assert_eq!(
                    read(&color[at], 4),
                    texels(|_, _| to),
                    "{name}: the pass {at} that went on"
                );
            }
            let mut held = 0;
            for turn in 0..200 {
                two(false);
                let blocks = device.counters().gauges().ring_blocks;
                match turn {
                    100 => held = blocks,
                    199 => assert!(blocks <= held, "{name}: {held} ring blocks, then {blocks}"),
                    _ => {}
                }
            }
        });
    }

    /// Writes every chunk the device's ring holds, in command buffers that complete, with bytes
    /// that draw nothing.
    fn write_the_ring(name: &str, device: &Device, color: &Texture) {
        let chunk = vec![0xff_u8; 64 << 10];
        let chunks = 32 * device.counters().gauges().ring_blocks;
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = ok(
            name,
            command_buffer.render_command_encoder(&pass(color, None)),
        );
        for _ in 0..chunks {
            ok(name, encoder.set_vertex_bytes(&chunk, 0));
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    #[test]
    fn every_device_reads_inline_bytes_after_the_first_piece_went() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let state = state(name, &device, &d);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let other = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let whole = floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]);
            let blue = floats(&[BLUE; 3].concat());
            let mut long = blue.clone();
            long.resize(100 << 10, 0);
            let queue = device.new_command_queue(4).expect("a queue");
            // Bytes in a chunk, and in a block of their own; the first piece committed, or dropped
            // uncommitted.
            for (what, colors) in [("a chunk", &blue), ("a block", &long)] {
                for commits in [true, false] {
                    for cuts in [1, 3] {
                        let name = &format!("{name}: {what}, {cuts} cuts, committed {commits}");
                        let first = queue.command_buffer().expect("a command buffer");
                        let mut encoder =
                            ok(name, first.render_command_encoder(&pass(&color, None)));
                        ok(name, encoder.set_render_pipeline_state(&state));
                        ok(name, encoder.set_vertex_bytes(&whole, 0));
                        ok(name, encoder.set_vertex_bytes(colors, 1));
                        let mut held = first;
                        for _ in 0..cuts {
                            let next = queue.command_buffer().expect("a command buffer");
                            assert_eq!(ok(name, encoder.continue_in(&next)), PassCut::Cut);
                            if commits {
                                ran(name, &held);
                            }
                            // The piece before is dropped here.
                            held = next;
                            write_the_ring(name, &device, &other);
                        }
                        ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                        encoder.end_encoding();
                        ran(name, &held);
                        assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}: the texels");
                    }
                }
            }
            // What the pieces shared goes back: the ring grows no more over the same work.
            let mut held = 0;
            for turn in 0..200 {
                let first = queue.command_buffer().expect("a command buffer");
                let next = queue.command_buffer().expect("a command buffer");
                let mut encoder = ok(name, first.render_command_encoder(&pass(&color, None)));
                ok(name, encoder.set_vertex_bytes(&whole, 0));
                assert_eq!(ok(name, encoder.continue_in(&next)), PassCut::Cut);
                encoder.end_encoding();
                ran(name, &first);
                ran(name, &next);
                let blocks = device.counters().gauges().ring_blocks;
                match turn {
                    100 => held = blocks,
                    199 => assert!(blocks <= held, "{name}: {held} ring blocks, then {blocks}"),
                    _ => {}
                }
            }
        });
    }

    #[test]
    fn every_device_takes_a_managed_range_at_each_piece_s_commit() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_in_both_forms(|name, _, device| {
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, _) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let block = (device.take_block(MemoryClass::Shared, 256)).expect("a block");
            let colors = ok(name, new_managed(&device, block.id, 0, 256, 0));
            let write = |color: [f32; 4]| {
                let bytes = floats(&[color; 6].concat());
                let contents = colors.contents().expect("the consumer's bytes");
                // SAFETY: the bytes lie in the buffer, and no GPU work reads it meanwhile.
                unsafe {
                    contents
                        .as_ptr()
                        .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
                };
                ok(name, colors.did_modify_range(0, bytes.len() as u64));
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let mut held = queue.command_buffer().expect("a command buffer");
            let mut encoder = ok(name, held.render_command_encoder(&pass(&color, None)));
            ok(name, encoder.set_render_pipeline_state(&state));
            ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(
                name,
                encoder.draw_primitives(TRIANGLE, WHOLE as u32, 3, 1, 0),
            );
            write(BLUE);
            let first = cut(name, &queue, &mut encoder, &mut held);
            finished(name, &first);
            // Named after the first piece's commit, with no bind behind the cut.
            write(GREEN);
            ok(name, encoder.draw_primitives(TRIANGLE, TOP as u32, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &held);
            let want = texels(|_, y| match y {
                0..4 => GREEN,
                _ => BLUE,
            });
            assert_eq!(read(&color, 4), want, "{name}: each piece's range");
            drop((colors, block));
        });
    }

    #[test]
    fn every_device_answers_each_piece_s_reach_past_its_slots() {
        let examples = examples();
        let heap = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let plain = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                heap.function(name).expect("the function"),
            ))
        };
        let mut reading = RenderPipelineDescriptor::new(function("cover_vertex"));
        reading.fragment = Some(function("read_argument_fragment"));
        reading.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let (plain, reading) = (state(name, &device, &plain), state(name, &device, &reading));
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let block = (device.take_block(MemoryClass::Shared, 256)).expect("a block");
            let written = ok(name, device.new_buffer(block.id, 0, 256, None));
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The reaching draw in the first piece, then in the second.
            for order in [[&reading, &plain], [&plain, &reading]] {
                let first = queue.command_buffer().expect("a command buffer");
                let next = queue.command_buffer().expect("a command buffer");
                let mut encoder = ok(name, first.render_command_encoder(&pass(&color, None)));
                ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                // The argument buffer's texture: a nil resource ID.
                ok(name, encoder.set_fragment_bytes(&[0; 8], 0));
                let declared = Resource::Buffer(&written);
                ok(name, encoder.use_resource(declared, ResourceUsage::WRITE));
                ok(name, encoder.set_render_pipeline_state(order[0]));
                ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                assert_eq!(ok(name, encoder.continue_in(&next)), PassCut::Cut);
                ok(name, encoder.set_render_pipeline_state(order[1]));
                ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                encoder.end_encoding();
                for (piece, state) in [&first, &next].into_iter().zip(order) {
                    let reaches = std::ptr::eq(state, &reading);
                    assert_eq!(
                        (piece.reads_unbound(), piece.writes_unbound()),
                        (reaches, false),
                        "{name}: a piece's own draw"
                    );
                    assert!(piece.wrote_block(block.id), "{name}: the write declared");
                }
                ran(name, &first);
                ran(name, &next);
            }
            // A heap declared before the cut lives until the second piece retires.
            let heap = (device.take_block(MemoryClass::Shared, 256)).expect("a block");
            let memory = Arc::downgrade(&device.block(heap.id).expect("the claimed block"));
            let first = queue.command_buffer().expect("a command buffer");
            let next = queue.command_buffer().expect("a command buffer");
            let mut encoder = ok(name, first.render_command_encoder(&pass(&color, None)));
            ok(name, encoder.use_heap(heap.id));
            assert_eq!(ok(name, encoder.continue_in(&next)), PassCut::Cut);
            encoder.end_encoding();
            ok(name, device.release_block(heap));
            assert_eq!(memory.strong_count(), 2, "{name}: each piece's");
            ran(name, &first);
            within(name, || memory.strong_count() == 1);
            ran(name, &next);
            within(name, || memory.strong_count() == 0);
            drop((written, block));
        });
    }

    /// The most user-space instructions a cut may retire on the encoding thread, with a pipeline
    /// state, two vertex buffers, a fragment buffer, a texture, a sampler state and 64 inline
    /// bytes bound: the end of the first piece and the start of the second, on a device opened
    /// without the validation layer, in an optimised build: lavapipe's 6 428 in the lavapipe image
    /// (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth, rounded up. No card
    /// measured it, so it holds where the device's type is a CPU's (lavapipe's) alone.
    const CUT_INSTRUCTIONS: u64 = 7_071;

    /// The cuts [`cut_child`] counts, after as many that warm every list and pool.
    const CUTS: usize = 64;
    /// How far above its process's least cut a cut may lie, in user-space instructions, before it
    /// is far out: in 48 processes of 64 cuts, on lavapipe on a Core Ultra 9 275HX, the furthest lay
    /// 771 above.
    const FAR_CUT: u64 = 1_000;
    /// The most far-out cuts ([`FAR_CUT`]) of [`CUTS`] in one process: fewer than a cost in every
    /// tenth cut makes, which the least cut alone would hide.
    const FAR_CUTS: usize = 3;
    /// The variable that names the device a [`cut_child`] measures on.
    const CUT_DEVICE: &str = "M2V_TEST_DEVICE";

    /// Whether the cut's bars hold on `device` of `instance`: where its type is a CPU's
    /// (lavapipe's).
    fn holds_the_bars(instance: &Instance, device: &Device) -> bool {
        let (_, vk_instance) = instance.raw();
        // SAFETY: the device's physical device is one of the instance's.
        let properties =
            unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
        properties.device_type == ash::vk::PhysicalDeviceType::CPU
    }

    /// The user-space instructions [`RenderCommandEncoder::continue_in`] retires, at most
    /// [`CUT_INSTRUCTIONS`]: the least of [`cut_child`]'s counts in
    /// [`CHILDREN`](crate::tests::budget::CHILDREN) processes of their own
    /// (`crate::tests::budget::counts_in_children`), since the count moves from process to process
    /// and hardly within one. The bar is lavapipe's and holds where the device's type is a CPU's;
    /// on a GPU the test prints its counts and holds none. Printed, and held, in an optimised build
    /// where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_cuts_a_pass_within_the_instruction_budget() {
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, instance, device| {
            if crate::tests::budget::counter(name).is_none() {
                return;
            }
            let counts = crate::tests::budget::counts_in_children(
                "tests::pass_cut::on_device::cut_child",
                &[(CUT_DEVICE, name)],
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let cut = counts.into_iter().min().unwrap_or(u64::MAX);
            let held = holds_the_bars(instance, &device);
            println!(
                "{name}: user-space instructions a cut of a pass: {cut} (the bar \
                 {CUT_INSTRUCTIONS}), the least of {} processes' {counts:?}, each the least of \
                 {CUTS} cuts{}",
                crate::tests::budget::CHILDREN,
                if held { "" } else { "; no bar on this device" }
            );
            crate::tests::budget::measured(name);
            assert!(
                !held || cut <= CUT_INSTRUCTIONS,
                "{name}: a cut {cut} instructions, over {CUT_INSTRUCTIONS}"
            );
        });
    }

    /// Run only by [`every_device_cuts_a_pass_within_the_instruction_budget`], in a process of its
    /// own: on the device [`CUT_DEVICE`] names, the user-space instructions the least of [`CUTS`]
    /// cuts retires on the encoding thread, reported (`crate::tests::budget::report`) after a line
    /// of their range, their mean and how many are past the bar or far out ([`FAR_CUT`]). Where the
    /// bars hold, at most [`FAR_CUTS`] are.
    #[test]
    #[ignore = "a child of every_device_cuts_a_pass_within_the_instruction_budget"]
    fn cut_child() {
        let wanted = std::env::var(CUT_DEVICE).expect("the device");
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let instance = crate::tests::validation::unlayered();
        let devices = devices_of_the_cfgs_kind(&instance);
        let (name, physical) = (devices.iter())
            .find(|(name, _)| *name == wanted)
            .expect("the calling test's device");
        let name = name.as_str();
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let Some(mut counter) = crate::tests::budget::counter(name) else {
            return;
        };
        for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
            (device.grant_indices(class, first, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        let state = state(name, &device, &d);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let uniforms = buffers.of(&device, &[0; 16]);
        let texture = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
        let sampler = ok(name, device.new_sampler_state(&SamplerDescriptor::new(), 1));
        let color = target(
            &device,
            PixelFormat::RGBA8Unorm,
            TextureUsage::RENDER_TARGET,
        );
        let queue = device.new_command_queue(4).expect("a queue");
        let mut counts = Vec::with_capacity(CUTS);
        for turn in 0..2 * CUTS {
            let first = queue.command_buffer().expect("a command buffer");
            let next = queue.command_buffer().expect("a command buffer");
            let mut encoder = ok(name, first.render_command_encoder(&pass(&color, None)));
            ok(name, encoder.set_render_pipeline_state(&state));
            ok(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(name, encoder.set_vertex_bytes(&[0; 64], 2));
            ok(name, encoder.set_fragment_buffer(Some(&uniforms), 0, 0));
            ok(name, encoder.set_fragment_texture(Some(&texture), 0));
            ok(name, encoder.set_fragment_sampler_state(Some(&sampler), 0));
            ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            let (cut, retired) = (counter.measure(|| encoder.continue_in(&next))).expect("a count");
            assert_eq!(ok(name, cut), PassCut::Cut, "{name}");
            ok(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &first);
            ran(name, &next);
            if turn >= CUTS {
                counts.push(retired);
            }
        }
        let mean = counts.iter().sum::<u64>() / counts.len() as u64;
        let (least, most) = counts
            .iter()
            .fold((u64::MAX, 0), |(low, high), &c| (low.min(c), high.max(c)));
        let over = |bar| counts.iter().filter(|&&count| count > bar).count();
        let (past, far) = (over(CUT_INSTRUCTIONS), over(least + FAR_CUT));
        println!(
            "{name}: a cut in this process: {least} to {most}, the mean {mean}; {past} of {CUTS} \
             past the bar, {far} more than {FAR_CUT} over the least"
        );
        assert!(
            !holds_the_bars(&instance, &device) || far <= FAR_CUTS,
            "{name}: {far} of {CUTS} cuts, more than {FAR_CUTS}, lie more than {FAR_CUT} \
             instructions over the least: {counts:?}"
        );
        crate::tests::budget::report(least);
    }
}
