//! Passes that wait for none of the passes before them (`crate::unordered`).
//!
//! A pass whose attachments and whose first draw's textures no pass since the last barrier wrote,
//! and whose attachments none read, begins with no barrier; `Metrics::passes_apart` counts it. Each
//! way two passes can meet is recorded here behind a pass long enough that one that did not wait
//! finds what was there before, and has the count say that it waited: what a pass wrote read by the
//! next's first draw or by a later one, what it read written, what it wrote written again; through
//! a view, another level, a heap's bytes or a buffer's; by a fragment, a vertex or a mesh function,
//! through a slot or an argument buffer, by an execution, and by an encoder that goes on in
//! another's rendering; and by a dispatch, a copy, mipmaps or a resolve. A device without unified
//! image layouts moves each pass's attachments and so counts none; there the values alone are held.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::render_encoder::INLINE_BARRIERS;
    use crate::tests::command::on_device::{each_device, private_heap, ran};
    use crate::tests::draw::on_device::{
        examples, floats, kernel_state, library, stage, state, Buffers, BLUE, GREEN,
    };
    use crate::tests::early_stages::on_device::{
        blue, copy, done, first, long, long_open, pipeline, read_last, target, texel, FORMAT,
        GREEN8, LONG, TIMES, WHOLE,
    };
    use crate::tests::indirect::on_device::{commands, descriptor};
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue, Device,
        DispatchType, IndexClass, IndirectCommandType, LoadAction, MeshPipelineDescriptor, PassCut,
        PrimitiveType, RenderCommandEncoder, RenderPipelineState, Resource, ResourceUsage,
        StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage, Viewport,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};
    use std::cell::RefCell;

    /// The first texture index the tests grant, and how many.
    const FIRST: u32 = 4096;
    const COUNT: u32 = 64;
    pub(crate) const BLUE8: [u8; 4] = [0, 0, 255, 255];
    pub(crate) const TRIANGLE: PrimitiveType = PrimitiveType::Triangle;
    /// A box over the whole of clip space, its depth 0, as `at_mesh` takes it.
    const WHOLE_BOX: [f32; 8] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];

    /// What the cases of one device draw with.
    pub(crate) struct Kit<'a> {
        pub(crate) name: &'a str,
        pub(crate) device: &'a Device,
        pub(crate) queue: CommandQueue,
        /// One colour over a rectangle.
        pub(crate) solid: RenderPipelineState,
        /// Texture 0's first texel, plus the vertices' colour.
        pub(crate) sampling: RenderPipelineState,
        /// Two triangles over the whole target, and a colour of nothing for each vertex.
        pub(crate) corners: Buffer,
        pub(crate) nothing: Buffer,
        pub(crate) buffers: RefCell<Buffers>,
        next: RefCell<u32>,
    }

    impl<'a> Kit<'a> {
        pub(crate) fn new(name: &'a str, device: &'a Device) -> Kit<'a> {
            done(
                name,
                device.grant_indices(IndexClass::Texture, FIRST, COUNT),
            );
            let (reads, examples) = (library(&engine_dir().join("var_reads.ll")), examples());
            let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
            let names = ["colored_vertex", "first_texel_fragment"];
            let sampling = pipeline(&examples, names, (1, 1), true);
            let mut buffers = Buffers::new(device);
            let [l, h] = [-1.0, 1.0];
            Kit {
                name,
                device,
                queue: device.new_command_queue(4).expect("a queue"),
                solid: state(name, device, &solid),
                sampling: state(name, device, &sampling),
                corners: buffers.of(device, &floats(&[l, l, h, l, l, h, h, l, h, h, l, h])),
                nothing: buffers.of(device, &floats(&[0.0; 24])),
                buffers: RefCell::new(buffers),
                next: RefCell::new(FIRST),
            }
        }

        /// The next index granted.
        pub(crate) fn index(&self) -> Option<u32> {
            let mut next = self.next.borrow_mut();
            *next += 1;
            assert!(*next <= FIRST + COUNT, "more textures than indices");
            Some(*next - 1)
        }

        /// A target of `side` texels a side that shaders read, its texels blue.
        pub(crate) fn target(&self, side: u32) -> Texture {
            let texture = target(self.device, side, self.index());
            self.blue(&texture);
            texture
        }

        /// Clears `texture` to blue in a command buffer of its own.
        pub(crate) fn blue(&self, texture: &Texture) {
            let cb = self.queue.command_buffer().expect("a command buffer");
            self.clear(&cb, texture);
            ran(self.name, &cb);
        }

        /// A pass that clears `texture` to blue and draws nothing.
        pub(crate) fn clear(&self, cb: &CommandBuffer, texture: &Texture) {
            let pass = blue(std::slice::from_ref(texture));
            done(self.name, cb.render_command_encoder(&pass)).end_encoding();
        }

        /// The encoder of a pass that clears `texture` to blue.
        pub(crate) fn open(&self, cb: &CommandBuffer, texture: &Texture) -> RenderCommandEncoder {
            let pass = blue(std::slice::from_ref(texture));
            done(self.name, cb.render_command_encoder(&pass))
        }

        /// The long pass over `texture`, which leaves it green.
        pub(crate) fn long(&self, cb: &CommandBuffer, texture: &Texture) {
            long(self.name, cb, texture, &self.solid, None);
        }

        /// Draws `color` over the whole of a pass.
        pub(crate) fn fill(&self, encoder: &mut RenderCommandEncoder, color: [f32; 4]) {
            done(self.name, encoder.set_render_pipeline_state(&self.solid));
            done(self.name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
            done(self.name, encoder.set_fragment_bytes(&floats(&color), 0));
            done(self.name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
        }

        /// A pass that draws green over the whole of `texture`.
        pub(crate) fn filled(&self, cb: &CommandBuffer, texture: &Texture) {
            let mut encoder = self.open(cb, texture);
            self.fill(&mut encoder, GREEN);
            encoder.end_encoding();
        }

        /// Draws the first texel of `from` over the whole of a pass, `times` times.
        pub(crate) fn sample(
            &self,
            encoder: &mut RenderCommandEncoder,
            from: &Texture,
            times: u32,
        ) {
            let name = self.name;
            done(name, encoder.set_render_pipeline_state(&self.sampling));
            done(name, encoder.set_vertex_buffer(Some(&self.corners), 0, 0));
            done(name, encoder.set_vertex_buffer(Some(&self.nothing), 0, 1));
            done(name, encoder.set_fragment_texture(Some(from), 0));
            done(name, encoder.draw_primitives(TRIANGLE, 0, 6, times, 0));
        }

        /// A pass that draws the first texel of `from` over the whole of `to`, `times` times.
        pub(crate) fn sampled(&self, cb: &CommandBuffer, from: &Texture, to: &Texture, times: u32) {
            let mut encoder = self.open(cb, to);
            self.sample(&mut encoder, from, times);
            encoder.end_encoding();
        }

        /// Runs `record`'s command buffer. On a device with unified image layouts `apart` passes of
        /// it began with no barrier, and `ended` renderings ended for a draw of theirs; on another
        /// none began so. `read` holds textures and the colour of their last texel after it.
        #[track_caller]
        pub(crate) fn case(
            &self,
            what: &str,
            [apart, ended]: [u64; 2],
            read: &[(&Texture, [u8; 4])],
            record: impl FnOnce(&CommandBuffer),
        ) {
            let counted = || {
                let m = self.device.counters().metrics();
                [m.passes_apart, m.rendering_interrupts]
            };
            let before = counted();
            let cb = self.queue.command_buffer().expect("a command buffer");
            record(&cb);
            ran(self.name, &cb);
            drop(cb);
            let after = counted();
            for (at, (texture, color)) in read.iter().enumerate() {
                let last = texture.descriptor().width - 1;
                assert_eq!(
                    texel(self.name, self.device, texture, last),
                    *color,
                    "{}: {what}: texture {at}",
                    self.name
                );
            }
            let got = [after[0] - before[0], after[1] - before[1]];
            println!("passes apart: {}: {what}: {got:?}", self.name);
            match self.device.core().capabilities.unified_layouts {
                true => assert_eq!(
                    got,
                    [apart, ended],
                    "{}: {what}: passes that waited for nothing, renderings ended",
                    self.name
                ),
                false => assert_eq!(got[0], 0, "{}: {what}", self.name),
            }
        }
    }

    /// [`Kit`]'s cases on each device.
    fn each(body: impl Fn(&Kit<'_>)) {
        each_device(|name, _, device| body(&Kit::new(name, &device)));
    }

    /// Passes that share nothing wait for nothing: ones that draw, one that samples what an earlier
    /// command buffer drew, two that sample the same texture, and one that clears alone. The next
    /// command buffer's first pass waits at none either and is not counted, as nothing is before
    /// it.
    #[test]
    fn every_device_has_no_pass_wait_that_shares_nothing_with_those_before() {
        each(|kit| {
            let [a, b, c, d, e, from] = [LONG, 8, 8, 8, 8, 8].map(|side| kit.target(side));
            kit.case("the texture", [0, 0], &[(&from, GREEN8)], |cb| {
                kit.filled(cb, &from);
            });
            let read = [
                (&a, GREEN8),
                (&b, GREEN8),
                (&c, GREEN8),
                (&d, GREEN8),
                (&e, BLUE8),
            ];
            let started = || kit.device.counters().metrics().pass_start_barriers;
            let before = started();
            kit.case("nothing shared", [4, 0], &read, |cb| {
                kit.long(cb, &a);
                kit.filled(cb, &b);
                kit.sampled(cb, &from, &c, 1);
                kit.sampled(cb, &from, &d, 1);
                kit.clear(cb, &e);
            });
            if kit.device.core().capabilities.unified_layouts {
                assert_eq!(
                    started(),
                    before,
                    "{}: barriers before the passes",
                    kit.name
                );
            }
        });
    }

    /// A pass whose first draw samples what an earlier one wrote waits for it: the one before it,
    /// one two passes back, one that cleared alone, and one read through a view of its texture and
    /// through a view of a level it did not write, which is compared by the image. A pass between
    /// the two that shares nothing does not wait.
    #[test]
    fn every_device_has_a_pass_wait_for_what_its_first_draw_samples() {
        each(|kit| {
            let [x, y, to] = [LONG, 8, 8].map(|side| kit.target(side));
            kit.case("written, sampled", [0, 0], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                kit.sampled(cb, &x, &to, 1);
            });
            kit.blue(&x);
            kit.case("two passes back", [1, 0], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                kit.filled(cb, &y);
                kit.sampled(cb, &x, &to, 1);
            });
            kit.case("cleared, sampled", [0, 0], &[(&to, BLUE8)], |cb| {
                kit.clear(cb, &x);
                kit.sampled(cb, &x, &to, 1);
            });
            let view = x.new_texture_view(FORMAT, TextureType::Type2D, 0..1, 0..1, kit.index());
            let view = done(kit.name, view);
            kit.case("sampled through a view", [0, 0], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                kit.sampled(cb, &view, &to, 1);
            });
            let mut d = *x.descriptor();
            d.mipmap_level_count = 2;
            let levels = done(kit.name, kit.device.new_texture(&d, kit.index()));
            let view = |level: u32| {
                let of = level..level + 1;
                let view =
                    levels.new_texture_view(FORMAT, TextureType::Type2D, of, 0..1, kit.index());
                done(kit.name, view)
            };
            let [whole, half] = [0, 1].map(view);
            kit.blue(&half);
            kit.case("another level", [0, 0], &[(&to, BLUE8)], |cb| {
                kit.long(cb, &whole);
                kit.sampled(cb, &half, &to, 1);
            });
        });
    }

    /// A pass that renders into what an earlier one samples waits for it, whichever stage samples
    /// it, and one that renders into what an earlier one rendered. So does one whose sampling pass
    /// had a barrier in its middle, after which the same bindings read again.
    #[test]
    fn every_device_has_a_pass_wait_to_write_what_one_before_it_touched() {
        each(|kit| {
            let [x, y, to] = [LONG, 8, LONG].map(|side| kit.target(side));
            let green = || {
                let cb = kit.queue.command_buffer().expect("a command buffer");
                kit.long(&cb, &x);
                ran(kit.name, &cb);
            };
            green();
            let read = [(&to, GREEN8), (&x, BLUE8)];
            kit.case("sampled, cleared", [0, 0], &read, |cb| {
                kit.sampled(cb, &x, &to, TIMES);
                kit.clear(cb, &x);
            });
            green();
            kit.case("sampled two passes back, cleared", [1, 0], &read, |cb| {
                kit.sampled(cb, &x, &to, TIMES);
                kit.filled(cb, &y);
                kit.clear(cb, &x);
            });
            green();
            kit.case(
                "sampled again behind a barrier, cleared",
                [1, 0],
                &read,
                |cb| {
                    kit.filled(cb, &y);
                    let mut encoder = kit.open(cb, &to);
                    kit.sample(&mut encoder, &x, 1);
                    done(kit.name, encoder.memory_barrier());
                    done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, TIMES, 0));
                    encoder.end_encoding();
                    kit.clear(cb, &x);
                },
            );
            green();
            // What a pass read before a barrier is asked again by one that reads it behind it.
            let [other, another] = [0; 2].map(|_: i32| kit.target(8));
            kit.case(
                "sampled ahead of a barrier and behind it, cleared",
                [1, 0],
                &read,
                |cb| {
                    kit.sampled(cb, &x, &other, 1);
                    kit.sampled(cb, &other, &another, 1);
                    kit.sampled(cb, &x, &to, TIMES);
                    kit.clear(cb, &x);
                },
            );
            green();
            // The second piece of a cut pass reads what was bound in the first.
            kit.case("sampled by a cut pass, cleared", [0, 0], &read, |cb| {
                let ahead = kit.queue.command_buffer().expect("a command buffer");
                let mut encoder = kit.open(&ahead, &to);
                kit.sample(&mut encoder, &x, 1);
                assert_eq!(done(kit.name, encoder.continue_in(cb)), PassCut::Cut);
                ran(kit.name, &ahead);
                done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, TIMES, 0));
                encoder.end_encoding();
                kit.clear(cb, &x);
            });
            kit.case("drawn, cleared", [0, 0], &[(&x, BLUE8)], |cb| {
                kit.long(cb, &x);
                kit.clear(cb, &x);
            });
            let reading = library(&engine_dir().join("var_reads.ll"));
            let reading = pipeline(&reading, ["var_probe_read", "var_seen"], (2, 1), true);
            let reading = state(kit.name, kit.device, &reading);
            let seen = [0; 2].map(|_: i32| kit.target(8));
            green();
            let read = [(&seen[1], GREEN8), (&x, BLUE8)];
            kit.case("read by a vertex function, cleared", [0, 0], &read, |cb| {
                let mut encoder = done(kit.name, cb.render_command_encoder(&blue(&seen)));
                read_last(kit.name, &mut encoder, &reading, &x);
                encoder.end_encoding();
                kit.clear(cb, &x);
            });
        });
    }

    /// A later draw of a pass that waited for nothing reads what an earlier pass wrote: the
    /// rendering ends once for the barrier. The draw has another state; or the state of the draw
    /// before it and another texture; or a vertex function that reads the texture.
    #[test]
    fn every_device_ends_a_rendering_for_a_later_draw_that_reads_an_earlier_pass() {
        each(|kit| {
            let [x, other, to] = [LONG, 8, 8].map(|side| kit.target(side));
            kit.case("another state", [1, 1], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                kit.fill(&mut encoder, BLUE);
                kit.sample(&mut encoder, &x, 1);
                kit.sample(&mut encoder, &x, 1);
                encoder.end_encoding();
            });
            kit.blue(&x);
            kit.case("another texture", [1, 1], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                kit.sample(&mut encoder, &other, 1);
                done(kit.name, encoder.set_fragment_texture(Some(&x), 0));
                done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                encoder.end_encoding();
            });
            kit.blue(&x);
            let what = "a texture bound before a draw that reads none";
            kit.case(what, [1, 1], &[(&to, GREEN8)], |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                done(kit.name, encoder.set_fragment_texture(Some(&x), 0));
                kit.fill(&mut encoder, BLUE);
                kit.sample(&mut encoder, &x, 1);
                encoder.end_encoding();
            });
            kit.blue(&x);
            kit.case("another in its place", [1, 0], &[(&to, BLUE8)], |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                done(kit.name, encoder.set_fragment_texture(Some(&x), 0));
                kit.sample(&mut encoder, &other, 1);
                encoder.end_encoding();
            });
            kit.blue(&x);
            let reads = library(&engine_dir().join("var_reads.ll"));
            let of = |names, writes, mask| {
                let mut d = pipeline(&reads, names, (2, 1), writes);
                if let Some(color) = &mut d.color_attachments[0] {
                    color.write_mask = mask;
                }
                state(kit.name, kit.device, &d)
            };
            let reading = of(["var_probe_read", "var_seen"], true, ColorWriteMask::ALL);
            let seen = [0; 2].map(|_: i32| kit.target(8));
            // A pass between them had the fragment stages alone wait for what the vertex function
            // reads.
            for (between, mask) in [(false, ColorWriteMask::ALL), (true, ColorWriteMask::RED)] {
                // Each a state apart, which remembers that a pass it began came to such a draw.
                let solid = of(["var_rect", "var_solid"], false, mask);
                let what = format!("a vertex function, a pass between {between}");
                kit.case(&what, [1, 1], &[(&seen[1], GREEN8)], |cb| {
                    kit.long(cb, &x);
                    if between {
                        kit.sampled(cb, &x, &to, 1);
                    }
                    let mut encoder = done(kit.name, cb.render_command_encoder(&blue(&seen)));
                    done(kit.name, encoder.set_render_pipeline_state(&solid));
                    done(kit.name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                    done(kit.name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                    done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                    read_last(kit.name, &mut encoder, &reading, &x);
                    encoder.end_encoding();
                });
                kit.blue(&x);
            }
            kit.case(
                "a vertex function's first draw",
                [0, 0],
                &[(&seen[1], GREEN8)],
                |cb| {
                    kit.long(cb, &x);
                    kit.sampled(cb, &x, &to, 1);
                    let mut encoder = done(kit.name, cb.render_command_encoder(&blue(&seen)));
                    read_last(kit.name, &mut encoder, &reading, &x);
                    encoder.end_encoding();
                },
            );
        });
    }

    /// An encoder that goes on in the rendering of the one before it (`crate::joined`), which
    /// waited for nothing: its first draw reads what the pass before that one wrote, by its
    /// fragment or by its vertex function, and ends the rendering once for the barrier.
    #[test]
    fn every_device_ends_a_rendering_gone_on_in_for_a_draw_that_reads_an_earlier_pass() {
        each(|kit| {
            let name = kit.name;
            let x = kit.target(LONG);
            let seen = [0; 2].map(|_: i32| kit.target(8));
            let reads = library(&engine_dir().join("var_reads.ll"));
            let of = |names, writes| {
                let d = pipeline(&reads, names, (2, 1), writes);
                state(name, kit.device, &d)
            };
            // Of two colours, and the first alone written: the one a pass is begun with.
            let solid = of(["var_rect", "var_solid"], false);
            let reading = of(["var_probe_read", "var_seen"], true);
            let mut goes_on = blue(&seen);
            for color in goes_on.color_attachments.iter_mut().take(2) {
                color.load_action = LoadAction::Load;
            }
            let to = kit.target(8);
            let mut alone = blue(std::slice::from_ref(&to));
            alone.color_attachments[0].load_action = LoadAction::Load;
            let joined = || kit.device.counters().metrics().renderings_joined;
            let before = joined();
            kit.case(
                "goes on, a fragment function",
                [1, 1],
                &[(&to, GREEN8)],
                |cb| {
                    kit.long(cb, &x);
                    kit.filled(cb, &to);
                    let mut encoder = done(name, cb.render_command_encoder(&alone));
                    kit.sample(&mut encoder, &x, 1);
                    encoder.end_encoding();
                },
            );
            assert_eq!(joined() - before, 1, "{name}: went on in a rendering");
            kit.blue(&x);
            let before = joined();
            let read = [(&seen[1], GREEN8)];
            kit.case("goes on, a vertex function", [1, 1], &read, |cb| {
                kit.long(cb, &x);
                let mut encoder = done(name, cb.render_command_encoder(&blue(&seen)));
                done(name, encoder.set_render_pipeline_state(&solid));
                done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                encoder.end_encoding();
                let mut encoder = done(name, cb.render_command_encoder(&goes_on));
                read_last(name, &mut encoder, &reading, &x);
                encoder.end_encoding();
            });
            assert_eq!(joined() - before, 1, "{name}: went on in a rendering");
        });
    }

    /// An execution of indirect commands may reach any texture, whatever the encoder's own state
    /// reads: one as a pass's first call has the pass wait, and one after a draw of a pass that
    /// waited for nothing ends the rendering for the barrier. A pass after one waits for whatever
    /// its commands read.
    #[test]
    fn every_device_has_an_execution_wait_for_the_passes_before() {
        each(|kit| {
            let name = kit.name;
            let [x, to] = [LONG, 8].map(|side| kit.target(side));
            let heap = library(&fixtures_dir().join("examples/heap_draws.ll"));
            let names = ["cover_vertex", "read_argument_fragment"];
            let mut d = pipeline(&heap, names, (1, 1), true);
            d.support_indirect_command_buffers = true;
            let through = state(name, kit.device, &d);
            let mut d = descriptor(0, 1);
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = false;
            let Some(commands) = commands(name, kit.device, &d, 1) else {
                return;
            };
            let id = x.gpu_resource_id().to_bits().to_le_bytes();
            let id = kit.buffers.borrow_mut().of(kit.device, &id);
            let command = done(name, commands.indirect_render_command(0));
            done(name, command.set_render_pipeline_state(&through));
            done(name, command.set_fragment_buffer(Some(&id), 0, 0));
            done(name, command.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            for (what, draws, counts) in [
                ("an execution first", false, [0, 0]),
                ("an execution after a draw", true, [1, 1]),
            ] {
                kit.case(what, counts, &[(&to, GREEN8)], |cb| {
                    kit.long(cb, &x);
                    let mut encoder = kit.open(cb, &to);
                    let sampled = Resource::Texture(&x);
                    done(name, encoder.use_resource(sampled, ResourceUsage::READ));
                    done(name, encoder.set_render_pipeline_state(&kit.solid));
                    if draws {
                        kit.fill(&mut encoder, BLUE);
                    }
                    done(name, encoder.execute_commands_in_buffer(&commands, 0..1));
                    encoder.end_encoding();
                });
                kit.blue(&x);
            }
            let cb = kit.queue.command_buffer().expect("a command buffer");
            kit.long(&cb, &x);
            ran(name, &cb);
            let read = [(&to, GREEN8), (&x, BLUE8)];
            kit.case("read by an execution, cleared", [0, 0], &read, |cb| {
                let mut encoder = kit.open(cb, &to);
                let sampled = Resource::Texture(&x);
                done(name, encoder.use_resource(sampled, ResourceUsage::READ));
                done(name, encoder.set_render_pipeline_state(&kit.solid));
                done(name, encoder.execute_commands_in_buffer(&commands, 0..1));
                encoder.end_encoding();
                kit.clear(cb, &x);
            });
        });
    }

    /// A mesh draw is asked what any draw is, by its fragment function's texture and by its mesh
    /// function's: as a pass's first draw, beside the passes before or behind them, and after a
    /// draw of a pass that waited for nothing. The command buffer's first mesh draw, which has a
    /// barrier of its own (`crate::unordered`), stands in a pass ahead of the others.
    #[test]
    fn every_device_has_a_mesh_draw_wait_for_what_it_reads_alone() {
        each(|kit| {
            let name = kit.name;
            if !(kit.device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME)
            {
                skipped(name, "no mesh set");
                return;
            }
            let corner = library(&engine_dir().join("mesh_barrier.ll"));
            let texels = library(&fixtures_dir().join("shader_programs/attachment_texels.ll"));
            let made = |mesh, fragment| {
                let mut d = MeshPipelineDescriptor::new(mesh);
                d.fragment = Some(stage(&texels, fragment));
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
                let samplers = crate::tests::no_constexpr_samplers;
                done(
                    name,
                    kit.device.new_mesh_render_pipeline_state(&d, samplers),
                )
            };
            // The first two cover a viewport's last pixel, of a target twice its side.
            let covers = || stage(&corner, "mesh_barrier_cover");
            let plain = made(covers(), "at_color");
            let sampling = made(covers(), "at_texel");
            let reading = made(stage(&texels, "at_mesh"), "at_meshed");
            let [x, ahead, to] = [LONG, 16, 16].map(|side| kit.target(side));
            let mesh = |encoder: &mut RenderCommandEncoder, state, color, threads| {
                let quarter = Viewport {
                    origin_x: 8.0,
                    origin_y: 8.0,
                    width: 8.0,
                    height: 8.0,
                    znear: 0.0,
                    zfar: 1.0,
                };
                done(name, encoder.set_viewport(quarter));
                done(name, encoder.set_render_pipeline_state(state));
                done(name, encoder.set_mesh_bytes(&floats(&WHOLE_BOX), 0));
                done(name, encoder.set_fragment_bytes(&floats(color), 0));
                let threads = [threads, 1, 1];
                let drawn = encoder.draw_mesh_threadgroups([1; 3], [1; 3], threads);
                done(name, drawn);
            };
            let none = [0.0; 4];
            // What a pass draws before the mesh draw, and which of its functions reads `x`.
            for (what, draws, reads, counts) in [
                ("a mesh draw that reads nothing", false, None, [2, 0]),
                ("a fragment function's", false, Some(false), [1, 0]),
                ("a mesh function's", false, Some(true), [1, 0]),
                ("a fragment function's, later", true, Some(false), [2, 1]),
                ("a mesh function's, later", true, Some(true), [2, 1]),
            ] {
                // Half of green, as the device rounds it, is what the mesh function's draws leave.
                let read = [(&to, GREEN8)];
                let exact = reads != Some(true);
                kit.case(what, counts, &read[..usize::from(exact)], |cb| {
                    let mut encoder = kit.open(cb, &ahead);
                    mesh(&mut encoder, &plain, &GREEN, 1);
                    encoder.end_encoding();
                    kit.long(cb, &x);
                    let mut encoder = kit.open(cb, &to);
                    if draws {
                        kit.fill(&mut encoder, BLUE);
                    }
                    match reads {
                        None => mesh(&mut encoder, &plain, &GREEN, 1),
                        Some(false) => {
                            done(name, encoder.set_fragment_texture(Some(&x), 0));
                            mesh(&mut encoder, &sampling, &none, 1);
                        }
                        Some(true) => {
                            done(name, encoder.set_mesh_texture(Some(&x), 0));
                            mesh(&mut encoder, &reading, &none, 4);
                        }
                    }
                    encoder.end_encoding();
                });
                if !exact {
                    let [red, green, blue, alpha] = texel(name, kit.device, &to, 15);
                    let half = |of| (127..=128).contains(&of);
                    assert!(
                        half(green) && half(alpha) && [red, blue] == [0; 2],
                        "{name}: {what}: {:?}",
                        [red, green, blue, alpha]
                    );
                }
                kit.blue(&x);
            }
        });
    }

    /// What a pass may touch past its texture slots has the passes around it wait: a buffer or a
    /// texture its functions write, and textures it reads through an argument buffer. A pass told
    /// to run after the queue's earlier work does, whatever it touches, from its start or, told so
    /// later, from its next draw.
    #[test]
    fn every_device_has_a_pass_wait_where_what_it_touches_is_not_known() {
        each(|kit| {
            let name = kit.name;
            let [a, x, b, to] = [LONG, LONG, 8, 8].map(|side| kit.target(side));
            let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
            let writes = pipeline(&writes, ["lw_cover", "lw_late_write"], (1, 1), true);
            let writes = state(name, kit.device, &writes);
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, 8, 8);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = done(name, kit.device.new_texture(&d, kit.index()));
            let words = kit.buffers.borrow_mut().of(kit.device, &[0; 16]);
            kit.case("a pass that writes memory", [0, 0], &[(&b, GREEN8)], |cb| {
                kit.long(cb, &a);
                let mut encoder = kit.open(cb, &to);
                done(name, encoder.set_render_pipeline_state(&writes));
                done(name, encoder.set_fragment_texture(Some(&stored), 0));
                done(name, encoder.set_fragment_buffer(Some(&words), 0, 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
                encoder.end_encoding();
                kit.filled(cb, &b);
            });
            let heap = library(&fixtures_dir().join("examples/heap_draws.ll"));
            let names = ["cover_vertex", "read_argument_fragment"];
            let through = state(name, kit.device, &pipeline(&heap, names, (1, 1), true));
            let id = x.gpu_resource_id().to_bits().to_le_bytes();
            let id = kit.buffers.borrow_mut().of(kit.device, &id);
            let read = |encoder: &mut RenderCommandEncoder| {
                let sampled = Resource::Texture(&x);
                done(name, encoder.use_resource(sampled, ResourceUsage::READ));
                done(name, encoder.set_render_pipeline_state(&through));
                done(name, encoder.set_fragment_buffer(Some(&id), 0, 0));
                done(name, encoder.draw_primitives(TRIANGLE, 0, 3, 1, 0));
            };
            let after = [(&to, GREEN8), (&x, BLUE8)];
            kit.case("read through an argument buffer", [0, 0], &after, |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                read(&mut encoder);
                encoder.end_encoding();
                kit.clear(cb, &x);
            });
            let after = [(&to, GREEN8)];
            kit.case("read so by a later draw", [1, 1], &after, |cb| {
                kit.long(cb, &x);
                let mut encoder = kit.open(cb, &to);
                kit.fill(&mut encoder, BLUE);
                read(&mut encoder);
                encoder.end_encoding();
            });
            kit.case("told to, from its start", [0, 0], &[(&b, GREEN8)], |cb| {
                kit.long(cb, &a);
                let mut encoder = kit.open(cb, &b);
                encoder.barrier_after_queue_stages();
                kit.fill(&mut encoder, GREEN);
                encoder.end_encoding();
            });
            kit.case("told to, after a draw", [1, 1], &[(&b, GREEN8)], |cb| {
                kit.long(cb, &a);
                let mut encoder = kit.open(cb, &b);
                kit.fill(&mut encoder, BLUE);
                encoder.barrier_after_queue_stages();
                kit.fill(&mut encoder, GREEN);
                encoder.end_encoding();
            });
            let fence = kit.device.new_fence();
            kit.case("a fence", [0, 0], &[(&b, GREEN8)], |cb| {
                let mut encoder = long_open(name, cb, &a, &kit.solid, None);
                done(name, encoder.update_fence(&fence));
                encoder.end_encoding();
                let mut encoder = kit.open(cb, &b);
                done(name, encoder.wait_for_fence(&fence));
                kit.fill(&mut encoder, GREEN);
                encoder.end_encoding();
            });
        });
    }

    /// Targets another resource reaches the bytes of: two textures at one place of a heap, and one
    /// over a buffer, in place where the device makes it so. The passes around one wait.
    #[test]
    fn every_device_has_a_pass_wait_where_its_target_s_memory_is_not_its_own() {
        each(|kit| {
            let name = kit.name;
            let [other, to] = [8, 8].map(|side| kit.target(side));
            let (_block, heap) = private_heap(name, kit.device);
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, LONG, LONG);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let [p, q] = [0; 2]
                .map(|_: i32| done(name, kit.device.new_heap_texture(&d, kit.index(), heap, 0)));
            kit.case("two of one place", [0, 0], &[(&q, GREEN8)], |cb| {
                kit.long(cb, &p);
                kit.filled(cb, &q);
            });
            kit.case("beside another", [0, 0], &[(&other, GREEN8)], |cb| {
                kit.long(cb, &q);
                kit.filled(cb, &other);
            });
            let bytes = u64::from(LONG * LONG * 4);
            let mut buffers = Buffers::sized(kit.device, bytes);
            let bytes = buffers.of(kit.device, &vec![0; bytes as usize]);
            d.storage_mode = StorageMode::Shared;
            let row = u64::from(LONG * 4);
            let over = done(name, bytes.new_texture(&d, kit.index(), 0, row));
            let alone = TextureObject::object(&over).memory_alone();
            let read = [(&to, GREEN8), (&other, GREEN8)];
            // Where the device makes an image of its own for it, the copies of it order themselves
            // (`crate::over`) and the values alone are held.
            let passes = |cb: &CommandBuffer| {
                kit.long(cb, &over);
                kit.filled(cb, &other);
                kit.clear(cb, &over);
                kit.long(cb, &over);
                kit.sampled(cb, &over, &to, 1);
            };
            match alone {
                true => {
                    let cb = kit.queue.command_buffer().expect("a command buffer");
                    passes(&cb);
                    ran(name, &cb);
                    for texture in [&to, &other] {
                        assert_eq!(texel(name, kit.device, texture, 7), GREEN8, "{name}");
                    }
                }
                false => kit.case("over a buffer", [0, 0], &read, passes),
            }
            assert_eq!(first(&bytes), GREEN8, "{name}: the buffer's first texel");
        });
    }

    /// Commands of other encoders order themselves against the passes around them: a dispatch that
    /// samples, a copy, mipmaps and a resolve, each of a texture the next pass clears, and a pass
    /// that samples what a resolve left.
    #[test]
    fn every_device_has_a_pass_wait_for_other_commands_reads() {
        each(|kit| {
            let name = kit.name;
            let [x, y, to] = [LONG, 8, 8].map(|side| kit.target(side));
            let invert = kernel_state(kit.device, &examples(), "invert_texels");
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, LONG, LONG);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = done(name, kit.device.new_texture(&d, kit.index()));
            let inverted = [255, 0, 255, 255];
            let read = [(&stored, inverted), (&x, BLUE8)];
            kit.case("sampled by a dispatch", [0, 0], &read, |cb| {
                kit.long(cb, &x);
                let mut encoder = done(name, cb.compute_command_encoder(DispatchType::Serial));
                done(name, encoder.set_compute_pipeline_state(&invert));
                done(name, encoder.set_texture(Some(&x), 0));
                done(name, encoder.set_texture(Some(&stored), 1));
                done(name, encoder.dispatch_threads([LONG, LONG, 1], [8, 8, 1]));
                encoder.end_encoding();
                kit.clear(cb, &x);
            });
            let into = kit.buffers.borrow_mut().of(kit.device, &[7; 256]);
            kit.case("copied", [0, 0], &[(&x, BLUE8)], |cb| {
                kit.long(cb, &x);
                copy(name, cb, &x, LONG - 1, &into);
                kit.clear(cb, &x);
            });
            assert_eq!(first(&into), GREEN8, "{name}: the copy");
            let mut d = *x.descriptor();
            d.mipmap_level_count = 2;
            let levels = done(name, kit.device.new_texture(&d, kit.index()));
            let half =
                levels.new_texture_view(FORMAT, TextureType::Type2D, 1..2, 0..1, kit.index());
            let half = done(name, half);
            kit.case(
                "made mipmaps of",
                [0, 0],
                &[(&half, GREEN8), (&levels, BLUE8)],
                |cb| {
                    kit.long(cb, &levels);
                    let mut blit = done(name, cb.blit_command_encoder());
                    done(name, blit.generate_mipmaps(&levels));
                    blit.end_encoding();
                    kit.clear(cb, &levels);
                },
            );
            let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, FORMAT, LONG, LONG);
            d.sample_count = 4;
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let many = done(name, kit.device.new_texture_for_views(&d));
            let mut resolves = blue(std::slice::from_ref(&many));
            let [red, green, blue_, alpha] = GREEN.map(f64::from);
            let c = &mut resolves.color_attachments[0];
            c.clear_color = ClearColor::new(red, green, blue_, alpha);
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(x.clone());
            let resolve = |cb: &CommandBuffer| {
                done(name, cb.render_command_encoder(&resolves)).end_encoding();
            };
            kit.case("resolved, sampled", [0, 0], &[(&to, GREEN8)], |cb| {
                resolve(cb);
                kit.sampled(cb, &x, &to, 1);
            });
            kit.blue(&x);
            let long_to = kit.target(LONG);
            let read = [(&long_to, BLUE8), (&x, GREEN8)];
            kit.case("sampled, resolved into", [0, 0], &read, |cb| {
                kit.sampled(cb, &x, &long_to, TIMES);
                resolve(cb);
            });
            kit.case("beside the resolve", [1, 0], &[(&y, GREEN8)], |cb| {
                resolve(cb);
                kit.filled(cb, &y);
            });
        });
    }

    /// More images than the set holds wait: a pass behind one more target than it names, and one
    /// behind a pass that sampled one more texture than it does.
    #[test]
    fn every_device_has_a_pass_wait_behind_more_images_than_are_kept() {
        each(|kit| {
            let many: Vec<Texture> = (0..33).map(|_| kit.target(8)).collect();
            let [a, b, c] = [0; 3].map(|_: i32| kit.target(8));
            for targets in [INLINE_BARRIERS, INLINE_BARRIERS + 1] {
                let what = format!("behind {targets} targets");
                let apart = INLINE_BARRIERS as u64;
                kit.case(&what, [apart, 0], &[(&a, GREEN8)], |cb| {
                    for texture in &many[..targets] {
                        kit.filled(cb, texture);
                    }
                    kit.filled(cb, &a);
                });
            }
            for textures in [32, 33] {
                let what = format!("behind {textures} textures sampled");
                kit.case(
                    &what,
                    [1 + u64::from(textures == 32), 0],
                    &[(&a, GREEN8)],
                    |cb| {
                        kit.filled(cb, &b);
                        let mut encoder = kit.open(cb, &c);
                        kit.sample(&mut encoder, &many[0], 1);
                        for texture in &many[1..textures] {
                            done(kit.name, encoder.set_fragment_texture(Some(texture), 0));
                            done(kit.name, encoder.draw_primitives(TRIANGLE, 0, 6, 1, 0));
                        }
                        encoder.end_encoding();
                        kit.filled(cb, &a);
                    },
                );
            }
        });
    }
}
