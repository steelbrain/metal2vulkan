//! Images read by passes of their own, left in the attachment feedback layout for the next pass
//! (`crate::loops`).
//!
//! Each way a pass or another command can meet such an image is recorded here: a pass that reads it
//! again, one that draws into it and reads none of it, one that clears it, one that samples it from
//! a fragment or a vertex function, through a slot, an argument buffer or an execution, in its
//! first draw or a later one; a dispatch, a copy, mipmaps, a resolve; another command buffer, a cut
//! of the pass, an event. The device's own table of commands counts the moves to the layout and
//! from it, and that none is left there at a command buffer's end;
//! `Metrics::feedback_layouts_found` counts the moves not made. A device without the attachment
//! feedback loop moves none, and there the values alone are held.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::loops::LOOPS;
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, private_heap, ran};
    use crate::tests::draw::on_device::{
        examples, floats, kernel_state, library, state, Buffers, BLUE, GREEN,
    };
    use crate::tests::early_stages::on_device::{
        blue, copy, done, first, pipeline, read_last, texel, FORMAT, GREEN8, LONG,
    };
    use crate::tests::indirect::on_device::{commands, descriptor};
    use crate::tests::layouts::{feedback_moves, left_in_feedback, named, Recording};
    use crate::tests::passes_apart::on_device::{Kit, BLUE8, TRIANGLE};
    use crate::texture::TextureObject;
    use crate::{
        ClearColor, CommandBuffer, DispatchType, Gauges, IndirectCommandType, LoadAction, PassCut,
        RenderCommandEncoder, Resource, ResourceUsage, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    /// The left half of clip space, as `var_rect` takes it, which holds a target's first texel.
    const LEFT: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];

    /// The encoder of a pass that loads `texture`.
    fn loads(kit: &Kit<'_>, cb: &CommandBuffer, texture: &Texture) -> RenderCommandEncoder {
        let mut pass = blue(std::slice::from_ref(texture));
        pass.color_attachments[0].load_action = LoadAction::Load;
        done(kit.name, cb.render_command_encoder(&pass))
    }

    /// Draws `color` over the left half of a pass.
    fn left(kit: &Kit<'_>, encoder: &mut RenderCommandEncoder, color: [f32; 4]) {
        done(kit.name, encoder.set_render_pipeline_state(&kit.solid));
        done(kit.name, encoder.set_vertex_bytes(&floats(&LEFT), 0));
        done(kit.name, encoder.set_fragment_bytes(&floats(&color), 0));
        done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
    }

    /// A pass that draws `color` over the left half of `texture`, and reads none of it.
    fn halved(kit: &Kit<'_>, cb: &CommandBuffer, texture: &Texture, color: [f32; 4]) {
        let mut encoder = loads(kit, cb, texture);
        left(kit, &mut encoder, color);
        encoder.end_encoding();
    }

    /// A pass that draws the first texel of `texture`, its own target, over the whole of it.
    fn spread(kit: &Kit<'_>, cb: &CommandBuffer, texture: &Texture) {
        let mut encoder = loads(kit, cb, texture);
        kit.sample(&mut encoder, texture, 1);
        encoder.end_encoding();
    }

    /// Runs what `record` records, command buffers it hands back in the order to commit. On a
    /// device with the attachment feedback loop they hold `moves` image barriers to the feedback
    /// layout or from it, and `found` reads found their image there. No command buffer leaves an
    /// image there. `read` holds textures and the colour of their last texel after it.
    #[track_caller]
    fn runs(
        kit: &Kit<'_>,
        what: &str,
        [moves, found]: [u64; 2],
        read: &[(&Texture, [u8; 4])],
        record: impl FnOnce() -> Vec<CommandBuffer>,
    ) {
        let core = kit.device.core();
        let handle = core.device.handle();
        let counted = || {
            let found = kit.device.counters().metrics().feedback_layouts_found;
            [feedback_moves(handle), found]
        };
        let before = counted();
        let command_buffers = record();
        let (last, earlier) = command_buffers.split_last().expect("a command buffer");
        for cb in earlier {
            done(kit.name, cb.commit());
        }
        ran(kit.name, last);
        drop(command_buffers);
        let after = counted();
        for (at, (texture, color)) in read.iter().enumerate() {
            let last = texture.descriptor().width - 1;
            assert_eq!(
                texel(kit.name, kit.device, texture, last),
                *color,
                "{}: {what}: texture {at}",
                kit.name
            );
        }
        let got = [after[0] - before[0], after[1] - before[1]];
        println!("loops: {}: {what}: {got:?}", kit.name);
        let expected = match core.capabilities.feedback_loop {
            true => [moves, found],
            false => [0, 0],
        };
        assert_eq!(
            got, expected,
            "{}: {what}: moves to the feedback layout and from it, images found there",
            kit.name
        );
        assert_eq!(
            left_in_feedback(handle),
            0,
            "{}: {what}: left there by a command buffer",
            kit.name
        );
    }

    /// [`runs`] of the one command buffer `record` fills.
    #[track_caller]
    fn case(
        kit: &Kit<'_>,
        what: &str,
        counts: [u64; 2],
        read: &[(&Texture, [u8; 4])],
        record: impl FnOnce(&CommandBuffer),
    ) {
        runs(kit, what, counts, read, || {
            let cb = kit.queue.command_buffer().expect("a command buffer");
            record(&cb);
            vec![cb]
        });
    }

    /// How many renderings named `texture`'s image as an attachment in the feedback layout so far.
    fn looped_renderings(kit: &Kit<'_>, texture: &Texture) -> usize {
        let named = named(kit.device.core().device.handle(), texture.image());
        let there = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        (named.iter())
            .filter(|named| named.what == "an attachment" && named.layout == there)
            .count()
    }

    /// The cases on each device.
    fn each(body: impl Fn(&Kit<'_>)) {
        let _recording = Recording::start();
        each_device(|name, _, device| body(&Kit::new(name, &device)));
    }

    /// Passes that load their target find it where the last one left it, and one that clears it and
    /// reads it first does; one that clears it and draws into it, or draws nothing, finds it at
    /// home. A pass's first read of what it cleared, or of what it drew before a barrier, sees
    /// that.
    #[test]
    fn every_device_leaves_an_image_its_pass_read_in_the_feedback_layout() {
        each(|kit| {
            let x = kit.target(8);
            case(kit, "twice", [2, 1], &[(&x, GREEN8)], |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                spread(kit, cb, &x);
            });
            case(kit, "drawn between", [4, 0], &[(&x, BLUE8)], |cb| {
                spread(kit, cb, &x);
                halved(kit, cb, &x, BLUE);
                spread(kit, cb, &x);
            });
            case(kit, "drawn twice after", [2, 0], &[(&x, BLUE8)], |cb| {
                spread(kit, cb, &x);
                halved(kit, cb, &x, GREEN);
                kit.clear(cb, &x);
            });
            case(kit, "cleared between", [4, 0], &[(&x, BLUE8)], |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                kit.clear(cb, &x);
                spread(kit, cb, &x);
            });
            let looped = kit.device.core().capabilities.feedback_loop;
            let interrupts = || kit.device.counters().metrics().rendering_interrupts;
            let before = interrupts();
            case(kit, "cleared by its reader", [2, 1], &[(&x, BLUE8)], |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &x);
                kit.sample(&mut encoder, &x, 1);
                encoder.end_encoding();
            });
            if looped {
                // One for the pass before it, which goes on in the rendering of the first.
                assert_eq!(interrupts() - before, 2, "{}: for the clear", kit.name);
            }
            // With the program's own barrier between, and with none: one barrier either way.
            for barrier in [true, false] {
                let before = interrupts();
                case(kit, "drawn by its reader", [2, 1], &[(&x, GREEN8)], |cb| {
                    spread(kit, cb, &x);
                    let mut encoder = loads(kit, cb, &x);
                    left(kit, &mut encoder, GREEN);
                    if barrier {
                        done(kit.name, encoder.memory_barrier());
                    }
                    kit.sample(&mut encoder, &x, 1);
                    encoder.end_encoding();
                });
                if looped {
                    assert_eq!(interrupts() - before, 1, "{}: for the draw", kit.name);
                }
            }
        });
    }

    /// Three passes over one image in every order of a pass that loads and reads it, one that loads
    /// it and draws into it, and one that clears it and draws: the image moves to the feedback
    /// layout and home once for each run of passes that read it. No pass that clears it renders it
    /// there, where a driver may leave it uncompressed, and of the others only the first after such
    /// a run, which may have read it in a later draw.
    #[test]
    fn every_device_renders_no_pass_that_clears_an_image_in_the_feedback_layout() {
        each(|kit| {
            let x = kit.target(8);
            for order in 0..27u32 {
                let passes = [order / 9, order / 3 % 3, order % 3];
                let reads = passes.map(|pass| pass == 0);
                let runs = (0..3).filter(|&at| reads[at] && (at == 0 || !reads[at - 1]));
                let runs = runs.count() as u64;
                let found = reads.iter().filter(|&&reads| reads).count() as u64 - runs;
                let last = match passes.iter().rfind(|&&pass| pass != 0) {
                    Some(1) => GREEN8,
                    _ => BLUE8,
                };
                kit.blue(&x);
                let before = looped_renderings(kit, &x);
                let names = passes.map(|pass| ["reads", "draws", "clears"][pass as usize]);
                case(
                    kit,
                    &names.join(", "),
                    [2 * runs, found],
                    &[(&x, last)],
                    |cb| {
                        for pass in passes {
                            match pass {
                                0 => spread(kit, cb, &x),
                                1 => {
                                    let mut encoder = loads(kit, cb, &x);
                                    kit.fill(&mut encoder, GREEN);
                                    encoder.end_encoding();
                                }
                                _ => {
                                    let mut encoder = kit.open(cb, &x);
                                    kit.fill(&mut encoder, BLUE);
                                    encoder.end_encoding();
                                }
                            }
                        }
                    },
                );
                let there = |at: usize| reads[at] || passes[at] == 1 && at > 0 && reads[at - 1];
                let there = match kit.device.core().capabilities.feedback_loop {
                    true => (0..3).filter(|&at| there(at)).count(),
                    false => 0,
                };
                assert_eq!(
                    looped_renderings(kit, &x) - before,
                    there,
                    "{}: {names:?}: renderings of the image in the feedback layout",
                    kit.name
                );
            }
        });
    }

    /// What a pass of [`every_device_draws_the_same_in_every_order_of_passes`] does.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Pass {
        /// Loads the image and reads it in its first draw.
        Reads,
        /// Loads it and draws into it.
        Draws,
        /// Loads it, draws into it, then reads it.
        ReadsLater,
        /// Clears it and draws nothing.
        Clears,
        /// Clears it and draws into it.
        ClearsDraws,
        /// Clears it and reads it in its first draw.
        ClearsReads,
        /// Clears it, draws into it, then reads it.
        ClearsReadsLater,
    }

    /// Three passes over one image in every order: the image holds what the passes drew, whichever
    /// layout each found it in, and moves home before a pass that clears it and doesn't read it in
    /// its first draw, or at the end of one that reads none of it, and no other time.
    #[test]
    fn every_device_draws_the_same_in_every_order_of_passes() {
        use Pass::{Clears, ClearsDraws, ClearsReads, ClearsReadsLater, Draws, Reads, ReadsLater};
        const PASSES: [Pass; 7] = [
            Reads,
            Draws,
            ReadsLater,
            Clears,
            ClearsDraws,
            ClearsReads,
            ClearsReadsLater,
        ];
        each(|kit| {
            let x = kit.target(8);
            for order in 0..343 {
                let passes = [order / 49, order / 7 % 7, order % 7].map(|pass| PASSES[pass]);
                // The first texel, which the reads spread, and the last.
                let mut holds = [BLUE8; 2];
                let (mut moves, mut found, mut there) = (0, 0, false);
                for (at, pass) in passes.into_iter().enumerate() {
                    let color = [GREEN8, BLUE8][at % 2];
                    let reads = !matches!(pass, Draws | Clears | ClearsDraws);
                    let kept = there && reads && pass != ClearsReadsLater;
                    // Home, before the pass or at its end.
                    moves += u64::from(there && !kept);
                    found += u64::from(kept);
                    moves += u64::from(reads && !kept);
                    there = reads;
                    holds = match pass {
                        Reads => [holds[0]; 2],
                        Draws => [color, holds[1]],
                        ReadsLater | ClearsReadsLater => [color; 2],
                        Clears | ClearsReads => [BLUE8; 2],
                        ClearsDraws => [color, BLUE8],
                    };
                }
                moves += u64::from(there);
                kit.blue(&x);
                let what = format!("{passes:?}");
                case(kit, &what, [moves, found], &[(&x, holds[1])], |cb| {
                    for (at, pass) in passes.into_iter().enumerate() {
                        let mut encoder = match pass {
                            Reads | Draws | ReadsLater => loads(kit, cb, &x),
                            _ => kit.open(cb, &x),
                        };
                        if matches!(pass, Draws | ReadsLater | ClearsDraws | ClearsReadsLater) {
                            left(kit, &mut encoder, [GREEN, BLUE][at % 2]);
                        }
                        if !matches!(pass, Draws | Clears | ClearsDraws) {
                            kit.sample(&mut encoder, &x, 1);
                        }
                        encoder.end_encoding();
                    }
                });
                // What only the first texel holds.
                case(kit, "the first texel", [2, 0], &[(&x, holds[0])], |cb| {
                    spread(kit, cb, &x);
                });
            }
        });
    }

    /// Of two images left in the feedback layout, a pass that clears one and loads the other finds
    /// the one it clears at home and the other where it is, whether its first draw reads the loaded
    /// one or it draws nothing.
    #[test]
    fn every_device_takes_home_the_image_a_pass_clears_alone() {
        each(|kit| {
            let name = kit.name;
            let [x, y] = [8; 2].map(|side| kit.target(side));
            let names = ["colored_vertex", "first_texel_fragment"];
            let reading = pipeline(&examples(), names, (2, 1), false);
            let reading = state(name, kit.device, &reading);
            let looped = usize::from(kit.device.core().capabilities.feedback_loop);
            for draws in [true, false] {
                let before = [&x, &y].map(|of| looped_renderings(kit, of));
                let counts = [4, u64::from(draws)];
                case(
                    kit,
                    "one cleared, one loaded",
                    counts,
                    &[(&x, BLUE8), (&y, BLUE8)],
                    |cb| {
                        spread(kit, cb, &x);
                        spread(kit, cb, &y);
                        let mut d = blue(&[x.clone(), y.clone()]);
                        d.color_attachments[0].load_action = LoadAction::Load;
                        let mut encoder = done(name, cb.render_command_encoder(&d));
                        if draws {
                            done(name, encoder.set_render_pipeline_state(&reading));
                            done(name, encoder.set_vertex_buffer(Some(&kit.corners), 0, 0));
                            done(name, encoder.set_vertex_buffer(Some(&kit.nothing), 0, 1));
                            done(name, encoder.set_fragment_texture(Some(&x), 0));
                            done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                        }
                        encoder.end_encoding();
                    },
                );
                let after = [&x, &y].map(|of| looped_renderings(kit, of));
                assert_eq!(
                    [after[0] - before[0], after[1] - before[1]],
                    [2 * looped, looped],
                    "{name}: renderings of each in the feedback layout, the pass drawing {draws}"
                );
            }
        });
    }

    /// Another pass samples the image where it is, through its second element: by a fragment and by
    /// a vertex function, in its first draw or a later one with the same state and another texture
    /// before, whose own element it reads, as it does of a texture set after.
    #[test]
    fn every_device_samples_an_image_left_in_the_feedback_layout_there() {
        each(|kit| {
            let name = kit.name;
            let looped = kit.device.core().capabilities.feedback_loop;
            let [x, y, other] = [LONG, 8, 8].map(|side| kit.target(side));
            let reads = |encoder: &RenderCommandEncoder, texture: &Texture, there: bool, what| {
                let there = there && looped;
                assert_eq!(
                    encoder.reads_for_test(texture),
                    [!there, there],
                    "{name}: {what}: its own element, its second one"
                );
            };
            let read = [(&y, GREEN8), (&x, GREEN8)];
            case(kit, "by a fragment function", [2, 1], &read, |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                kit.sample(&mut encoder, &x, 1);
                reads(&encoder, &x, true, "the first draw");
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
            kit.blue(&y);
            case(kit, "among others", [2, 0], &[(&y, GREEN8)], |cb| {
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                kit.sample(&mut encoder, &other, 1);
                for (texture, there) in [(&x, true), (&other, false), (&x, true)] {
                    done(name, encoder.set_fragment_texture(Some(texture), 0));
                    done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                    reads(&encoder, texture, there, "one state's draws");
                }
                encoder.end_encoding();
            });
            let reading = library(&engine_dir().join("var_reads.ll"));
            let reading = pipeline(&reading, ["var_probe_read", "var_seen"], (2, 1), true);
            let reading = state(name, kit.device, &reading);
            let seen = [0; 2].map(|_: i32| kit.target(8));
            let read = [(&seen[1], GREEN8)];
            case(kit, "by a vertex function", [2, 1], &read, |cb| {
                spread(kit, cb, &x);
                let mut encoder = done(name, cb.render_command_encoder(&blue(&seen)));
                read_last(name, &mut encoder, &reading, &x);
                reads(&encoder, &x, true, "a vertex function");
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
        });
    }

    /// A draw that may reach a texture past its slots finds the image at home: the pass's first
    /// draw or a later one, whose rendering ends once for the move. The draws after it read the
    /// image through its own element again, whatever was pushed before, with nothing bound anew;
    /// and a pass that renders the image goes on in its own layout.
    #[test]
    fn every_device_takes_an_image_home_for_a_draw_that_may_reach_past_its_slots() {
        each(|kit| {
            let name = kit.name;
            let looped = kit.device.core().capabilities.feedback_loop;
            let [x, y, other] = [8; 3].map(|side| kit.target(side));
            let heap = library(&fixtures_dir().join("examples/heap_draws.ll"));
            let names = ["cover_vertex", "read_argument_fragment"];
            let through = state(name, kit.device, &pipeline(&heap, names, (1, 1), true));
            let id = |texture: &Texture| {
                let id = texture.gpu_resource_id().to_bits().to_le_bytes();
                kit.buffers.borrow_mut().of(kit.device, &id)
            };
            let [of_x, of_other] = [id(&x), id(&other)];
            let read = |encoder: &mut RenderCommandEncoder, texture: &Texture, id| {
                let sampled = Resource::Texture(texture);
                done(name, encoder.use_resource(sampled, ResourceUsage::READ));
                done(name, encoder.set_render_pipeline_state(&through));
                done(name, encoder.set_fragment_buffer(Some(id), 0, 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            };
            let after = [(&y, GREEN8), (&x, GREEN8)];
            case(kit, "through an argument buffer", [4, 0], &after, |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                read(&mut encoder, &x, &of_x);
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
            kit.blue(&y);
            let interrupts = || kit.device.counters().metrics().rendering_interrupts;
            let before = interrupts();
            case(kit, "by a later draw", [2, 0], &after, |cb| {
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                kit.sample(&mut encoder, &x, 1);
                assert_eq!(
                    encoder.reads_for_test(&x),
                    [!looped, looped],
                    "{name}: there"
                );
                read(&mut encoder, &x, &of_x);
                done(name, encoder.set_render_pipeline_state(&kit.sampling));
                done(name, encoder.set_vertex_buffer(Some(&kit.corners), 0, 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                assert_eq!(encoder.reads_for_test(&x), [true, false], "{name}: at home");
                encoder.end_encoding();
            });
            assert_eq!(interrupts() - before, u64::from(looped), "{name}");
            let after = [(&x, BLUE8)];
            case(kit, "of another, over the image", [4, 0], &after, |cb| {
                spread(kit, cb, &x);
                let mut encoder = loads(kit, cb, &x);
                read(&mut encoder, &other, &of_other);
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
            kit.blue(&y);
            // An execution whose command brings the state that reads through an argument buffer,
            // beside a state of the encoder's own that does not.
            let mut d = descriptor(0, 1);
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = false;
            let Some(commands) = commands(name, kit.device, &d, 1) else {
                return;
            };
            let mut d = pipeline(&heap, names, (1, 1), true);
            d.support_indirect_command_buffers = true;
            let own = state(name, kit.device, &d);
            let command = done(name, commands.indirect_render_command(0));
            done(name, command.set_render_pipeline_state(&own));
            done(name, command.set_fragment_buffer(Some(&of_x), 0, 0));
            done(name, command.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            let after = [(&y, GREEN8), (&x, GREEN8)];
            case(kit, "by an execution", [4, 0], &after, |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                let sampled = Resource::Texture(&x);
                done(name, encoder.use_resource(sampled, ResourceUsage::READ));
                done(name, encoder.set_render_pipeline_state(&kit.solid));
                done(name, encoder.execute_commands_in_buffer(&commands, 0..1));
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
            // An execution whose state reads the image through a slot of the encoder's.
            kit.blue(&y);
            let mut d = descriptor(2, 0);
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = false;
            let commands = done(name, kit.device.new_indirect_command_buffer(&d, 1));
            let names = ["colored_vertex", "first_texel_fragment"];
            let mut d = pipeline(&examples(), names, (1, 1), true);
            d.support_indirect_command_buffers = true;
            let own = state(name, kit.device, &d);
            let command = done(name, commands.indirect_render_command(0));
            done(name, command.set_render_pipeline_state(&own));
            done(name, command.set_vertex_buffer(Some(&kit.corners), 0, 0));
            done(name, command.set_vertex_buffer(Some(&kit.nothing), 0, 1));
            done(name, command.draw_primitives(TRIANGLE, 0, 6, 1, 0));
            case(kit, "by an execution's slots", [4, 0], &after, |cb| {
                spread(kit, cb, &x);
                let mut encoder = kit.open(cb, &y);
                done(name, encoder.set_render_pipeline_state(&kit.solid));
                done(name, encoder.set_fragment_texture(Some(&x), 0));
                done(name, encoder.execute_commands_in_buffer(&commands, 0..1));
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
        });
    }

    /// A command that is no draw finds the image at home: a dispatch that samples it, a copy of it,
    /// its mipmaps, a resolve into it; and so does a pass that writes it through its
    /// storage element.
    #[test]
    fn every_device_takes_an_image_home_for_a_command_that_is_no_draw() {
        each(|kit| {
            let name = kit.name;
            let x = kit.target(LONG);
            let invert = kernel_state(kit.device, &examples(), "invert_texels");
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, LONG, LONG);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = done(name, kit.device.new_texture(&d, kit.index()));
            let read = [(&stored, [255, 0, 255, 255]), (&x, GREEN8)];
            case(kit, "a dispatch", [4, 0], &read, |cb| {
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                let mut encoder = done(name, cb.compute_command_encoder(DispatchType::Serial));
                done(name, encoder.set_compute_pipeline_state(&invert));
                done(name, encoder.set_texture(Some(&x), 0));
                done(name, encoder.set_texture(Some(&stored), 1));
                done(name, encoder.dispatch_threads([LONG, LONG, 1], [8, 8, 1]));
                encoder.end_encoding();
                spread(kit, cb, &x);
            });
            let into = kit.buffers.borrow_mut().of(kit.device, &[7; 256]);
            case(kit, "a copy", [4, 0], &[(&x, GREEN8)], |cb| {
                spread(kit, cb, &x);
                copy(name, cb, &x, LONG - 1, &into);
                spread(kit, cb, &x);
            });
            assert_eq!(first(&into), GREEN8, "{name}: the copy");
            let mut d = *x.descriptor();
            d.mipmap_level_count = 2;
            let levels = done(name, kit.device.new_texture(&d, kit.index()));
            let level = |level: u32| {
                let of = level..level + 1;
                let view =
                    levels.new_texture_view(FORMAT, TextureType::Type2D, of, 0..1, kit.index());
                done(name, view)
            };
            let [whole, half] = [0, 1].map(level);
            // The level rendered and the one below it move there by a barrier each, home by one.
            case(kit, "mipmaps", [3, 0], &[(&half, GREEN8)], |cb| {
                kit.long(cb, &whole);
                spread(kit, cb, &whole);
                let mut blit = done(name, cb.blit_command_encoder());
                done(name, blit.generate_mipmaps(&levels));
                blit.end_encoding();
            });
            let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, FORMAT, LONG, LONG);
            d.sample_count = 4;
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let many = done(name, kit.device.new_texture_for_views(&d));
            let mut resolves = blue(std::slice::from_ref(&many));
            let [red, green, blue_, alpha] = BLUE.map(f64::from);
            let c = &mut resolves.color_attachments[0];
            c.clear_color = ClearColor::new(red, green, blue_, alpha);
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(x.clone());
            case(kit, "a resolve into it", [4, 0], &[(&x, BLUE8)], |cb| {
                spread(kit, cb, &x);
                done(name, cb.render_command_encoder(&resolves)).end_encoding();
                spread(kit, cb, &x);
            });
            let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
            let writes = pipeline(&writes, ["lw_cover", "lw_late_write"], (1, 1), true);
            let writes = state(name, kit.device, &writes);
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, 8, 8);
            d.usage = TextureUsage::RENDER_TARGET
                | TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = done(name, kit.device.new_texture(&d, kit.index()));
            let y = kit.target(8);
            kit.blue(&stored);
            let words = kit.buffers.borrow_mut().of(kit.device, &[0; 16]);
            case(kit, "a storage write", [4, 0], &[], |cb| {
                spread(kit, cb, &stored);
                let mut encoder = kit.open(cb, &y);
                done(name, encoder.set_render_pipeline_state(&writes));
                done(name, encoder.set_fragment_texture(Some(&stored), 0));
                done(name, encoder.set_fragment_buffer(Some(&words), 0, 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                encoder.end_encoding();
                spread(kit, cb, &stored);
            });
        });
    }

    /// A pass whose first use of a heap texture ends the Vulkan command buffer, which holds an
    /// earlier use of the same bytes, takes the image home in the one that ends: as the pass
    /// begins, for what it renders, and in the middle of it, for what it declares. A pass whose
    /// next command buffer cannot begin goes on, and its draws read the image at home, with nothing
    /// bound anew.
    #[test]
    fn every_device_takes_an_image_home_where_a_pass_ends_its_command_buffer() {
        each(|kit| {
            let name = kit.name;
            let looped = kit.device.core().capabilities.feedback_loop;
            let interrupts = || kit.device.counters().metrics().rendering_interrupts;
            let [x, y] = [8; 2].map(|side| kit.target(side));
            let (block, heap) = private_heap(name, kit.device);
            let d = *x.descriptor();
            let place = || done(name, kit.device.new_heap_texture(&d, kit.index(), heap, 0));
            let mut under = place();
            kit.blue(&under);
            let over = place();
            let after = [(&over, BLUE8), (&x, GREEN8)];
            case(kit, "as a pass begins", [4, 0], &after, |cb| {
                kit.sampled(cb, &under, &y, 1);
                halved(kit, cb, &x, GREEN);
                spread(kit, cb, &x);
                kit.clear(cb, &over);
                spread(kit, cb, &x);
                assert_eq!(cb.alias_checks_for_test().len(), 2, "{name}: they ended");
            });
            for fails in [false, true] {
                under = place();
                kit.blue(&under);
                let _over = place();
                kit.blue(&y);
                let before = interrupts();
                case(kit, "in a pass", [2, 0], &[(&y, GREEN8)], |cb| {
                    kit.sampled(cb, &under, &y, 1);
                    spread(kit, cb, &x);
                    let mut encoder = kit.open(cb, &y);
                    kit.sample(&mut encoder, &x, 1);
                    let there = [!looped, looped];
                    assert_eq!(encoder.reads_for_test(&x), there, "{name}: there");
                    let stands = &kit.device.core().stands.fail_begins;
                    stands.store(u32::from(fails), Relaxed);
                    let used = encoder.use_heap(block.id);
                    assert_eq!(used.is_err(), fails, "{name}: {used:?}");
                    assert_eq!(stands.load(Relaxed), 0, "{name}: a begin");
                    done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                    let home = [true, false];
                    assert_eq!(encoder.reads_for_test(&x), home, "{name}: at home");
                    encoder.end_encoding();
                });
                if looped {
                    println!("loops: {name}: {} interrupts", interrupts() - before);
                }
            }
        });
    }

    /// The whole image is in one layout: a pass that loads another level of it renders it there and
    /// takes it home, one that clears another level finds it at home, and one that samples another
    /// level reads it there.
    #[test]
    fn every_device_holds_every_level_of_an_image_left_in_the_feedback_layout() {
        each(|kit| {
            let name = kit.name;
            let y = kit.target(8);
            let mut d = *y.descriptor();
            d.mipmap_level_count = 2;
            let levels = done(name, kit.device.new_texture(&d, kit.index()));
            let level = |level: u32| {
                let of = level..level + 1;
                let view =
                    levels.new_texture_view(FORMAT, TextureType::Type2D, of, 0..1, kit.index());
                done(name, view)
            };
            let [whole, half] = [0, 1].map(level);
            let cb = kit.queue.command_buffer().expect("a command buffer");
            halved(kit, &cb, &whole, GREEN);
            kit.filled(&cb, &half);
            ran(name, &cb);
            let read = [(&y, GREEN8), (&whole, GREEN8)];
            case(kit, "another level sampled", [3, 1], &read, |cb| {
                spread(kit, cb, &whole);
                kit.sampled(cb, &half, &y, 1);
                spread(kit, cb, &whole);
            });
            let read = [(&half, BLUE8), (&whole, GREEN8)];
            case(kit, "another level rendered", [6, 0], &read, |cb| {
                spread(kit, cb, &whole);
                let mut encoder = loads(kit, cb, &half);
                kit.fill(&mut encoder, BLUE);
                encoder.end_encoding();
                spread(kit, cb, &whole);
            });
            // The level cleared and the other go home by a move each.
            case(kit, "another level cleared", [7, 0], &read, |cb| {
                spread(kit, cb, &whole);
                let pass = blue(std::slice::from_ref(&half));
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                left(kit, &mut encoder, BLUE);
                encoder.end_encoding();
                spread(kit, cb, &whole);
            });
        });
    }

    /// Every command buffer ends with its images at home, as another, encoded beside it or behind
    /// an event, finds them there.
    #[test]
    fn every_device_ends_a_command_buffer_with_its_images_at_home() {
        each(|kit| {
            let name = kit.name;
            let x = kit.target(8);
            runs(kit, "two encoded at once", [4, 0], &[(&x, GREEN8)], || {
                let [a, b] = [0; 2].map(|_: i32| kit.queue.command_buffer().expect("one"));
                spread(kit, &b, &x);
                halved(kit, &a, &x, GREEN);
                spread(kit, &a, &x);
                vec![a, b]
            });
            let event = done(name, kit.device.new_event());
            case(kit, "a signal between", [4, 0], &[(&x, GREEN8)], |cb| {
                spread(kit, cb, &x);
                done(name, cb.encode_signal_event(&event, 1));
                spread(kit, cb, &x);
            });
            case(kit, "a wait between", [4, 0], &[(&x, GREEN8)], |cb| {
                spread(kit, cb, &x);
                done(name, cb.encode_wait_for_event(&event, 1));
                spread(kit, cb, &x);
            });
        });
    }

    /// A pass over an image the pass before it left there, cut before its first draw
    /// (`RenderCommandEncoder::continue_in`): the image goes home with the command buffer, so the
    /// second piece renders it as a pass that finds it at home, and its first read of what it drew
    /// moves it there again, behind that draw.
    #[test]
    fn every_device_moves_an_image_there_again_behind_a_cut() {
        each(|kit| {
            let name = kit.name;
            let looped = kit.device.core().capabilities.feedback_loop;
            let interrupts = || kit.device.counters().metrics().rendering_interrupts;
            for clears in [false, true] {
                let x = kit.target(8);
                let before = interrupts();
                runs(kit, "behind a cut", [4, 0], &[(&x, GREEN8)], || {
                    let [a, b] = [0; 2].map(|_: i32| kit.queue.command_buffer().expect("one"));
                    spread(kit, &a, &x);
                    let mut encoder = match clears {
                        true => kit.open(&a, &x),
                        false => loads(kit, &a, &x),
                    };
                    assert_eq!(done(name, encoder.continue_in(&b)), PassCut::Cut, "{name}");
                    left(kit, &mut encoder, GREEN);
                    kit.sample(&mut encoder, &x, 1);
                    encoder.end_encoding();
                    vec![a, b]
                });
                if looped {
                    assert_eq!(
                        interrupts() - before,
                        1,
                        "{name}: the read waits for the draw, the pass clearing: {clears}"
                    );
                }
            }
        });
    }

    /// [`LOOPS`] images are left at a time: one more goes home at each of its passes' ends. None is
    /// whose bytes another resource reaches, in a heap or over a buffer.
    #[test]
    fn every_device_leaves_as_many_images_as_it_holds_and_none_another_resource_reaches() {
        each(|kit| {
            let name = kit.name;
            let many: Vec<Texture> = (0..=LOOPS).map(|_| kit.target(8)).collect();
            let held = LOOPS as u64;
            let last = [(&many[LOOPS], BLUE8)];
            case(kit, "one too many", [2 * held + 4, held], &last, |cb| {
                for texture in many.iter().chain(&many) {
                    spread(kit, cb, texture);
                }
            });
            // Again and again: what lives after 100 such command buffers lives after 200. A wait
            // returns before its recorder goes back, so how many recorders take turns, and whether
            // the ring keeps the block ahead, is the host's timing: those two are held to no more
            // than that, where one left behind a round would be 100 recorders or three ring blocks.
            // `the_ring_frees_a_burst_s_blocks_past_the_first_once_passed_over` and
            // `every_device_s_commit_and_wait_takes_two_recorders_and_one_pair` hold them exactly.
            let live = || {
                let all = kit.device.counters().gauges();
                let turns = (all.ring_blocks, all.idle_recorder_command_buffers);
                let rest = Gauges {
                    blocks: all.blocks - all.ring_blocks,
                    ring_blocks: 0,
                    idle_recorder_command_buffers: 0,
                    shared_idle_age_nanos: 0,
                    private_idle_age_nanos: 0,
                    ..all
                };
                (rest, turns)
            };
            let mut hundredth = None;
            for round in 1..=200 {
                let cb = kit.queue.command_buffer().expect("a command buffer");
                for texture in &many {
                    spread(kit, &cb, texture);
                }
                ran(name, &cb);
                drop(cb);
                if round == 100 {
                    settled(kit.device);
                    hundredth = Some(live());
                }
            }
            let (at_100, (rings, recorders)) = hundredth.expect("100 rounds");
            let since = Instant::now();
            while live().0 != at_100 && since.elapsed().as_secs() < 20 {
                std::thread::yield_now();
            }
            let (at_200, turns) = live();
            assert_eq!(at_200, at_100, "{name}: gauges of rounds 200 and 100");
            assert!(
                turns.0 <= rings + 1 && turns.1 <= recorders + 4,
                "{name}: ring blocks and idle command buffers of rounds 200 and 100: {turns:?}, \
                 {:?}",
                (rings, recorders)
            );
            let (_block, heap) = private_heap(name, kit.device);
            let mut d = *many[0].descriptor();
            let placed = done(name, kit.device.new_heap_texture(&d, kit.index(), heap, 0));
            let twice = |cb: &CommandBuffer, texture: &Texture| {
                kit.clear(cb, texture);
                halved(kit, cb, texture, GREEN);
                spread(kit, cb, texture);
                spread(kit, cb, texture);
            };
            case(kit, "in a heap", [4, 0], &[(&placed, GREEN8)], |cb| {
                twice(cb, &placed);
            });
            let mut buffers = Buffers::sized(kit.device, 2048);
            let bytes = buffers.of(kit.device, &[0; 2048]);
            d.storage_mode = StorageMode::Shared;
            let row = 256;
            let over = done(name, bytes.new_texture(&d, kit.index(), 0, row));
            let found = || kit.device.counters().metrics().feedback_layouts_found;
            let before = found();
            let cb = kit.queue.command_buffer().expect("a command buffer");
            twice(&cb, &over);
            ran(name, &cb);
            assert_eq!(first(&bytes), GREEN8, "{name}: the buffer's first texel");
            // Not even one in an image of its own, whose copies back read it at home.
            assert_eq!(found(), before, "{name}: found there over a buffer");
        });
    }

    /// An image left there orders its passes as any other, though no move of its own does: one that
    /// loads it and reads it again waits for the last, as does one that samples it through a slot
    /// and one that clears it. Once a barrier has ordered that, a pass begins beside one that
    /// shares nothing with it (`crate::unordered`).
    #[test]
    fn every_device_orders_passes_on_an_image_left_in_the_feedback_layout() {
        each(|kit| {
            let core = kit.device.core();
            let [x, long, y, z] = [LONG, LONG, 8, 8].map(|side| kit.target(side));
            let beside = core.capabilities.feedback_loop && core.capabilities.unified_layouts;
            let counted = || {
                let metrics = kit.device.counters().metrics();
                (metrics.passes_apart, metrics.pass_start_barriers)
            };
            let start = counted();
            let mut waited = [start.1; 4];
            case(kit, "one after another", [2, 1], &[(&x, GREEN8)], |cb| {
                kit.long(cb, &x);
                spread(kit, cb, &x);
                spread(kit, cb, &x);
            });
            waited[1] = counted().1;
            case(kit, "sampled by the next", [2, 0], &[(&z, GREEN8)], |cb| {
                spread(kit, cb, &x);
                kit.sampled(cb, &x, &z, 1);
            });
            waited[2] = counted().1;
            case(kit, "cleared by the next", [2, 0], &[(&x, BLUE8)], |cb| {
                spread(kit, cb, &x);
                kit.clear(cb, &x);
            });
            waited[3] = counted().1;
            assert_eq!(counted().0, start.0, "{}: passes that waited", kit.name);
            if beside {
                // The last pass alone: the first begins its command buffer, and one that reads what
                // the long one drew goes on in its rendering.
                // The image's move home orders the one that clears it.
                let waited = [1, 2, 3].map(|at| waited[at] - waited[at - 1]);
                assert_eq!(waited, [1, 1, 0], "{}: barriers they waited at", kit.name);
            }
            let read = [(&x, BLUE8), (&long, GREEN8), (&z, GREEN8)];
            case(kit, "beside another", [2, 1], &read, |cb| {
                spread(kit, cb, &x);
                kit.filled(cb, &y);
                // Its barrier orders what both rendered.
                kit.sampled(cb, &y, &z, 1);
                kit.long(cb, &long);
                spread(kit, cb, &x);
            });
            if beside {
                let apart = counted().0 - start.0;
                assert_eq!(apart, 3, "{}: passes beside others", kit.name);
            }
        });
    }
}
