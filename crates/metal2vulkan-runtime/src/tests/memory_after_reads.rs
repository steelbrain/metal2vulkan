//! A draw writes memory that a draw before it read, a memory barrier between the two, under a device
//! cfg on every device of the cfg's kind: the earlier draw reads what lay there before the write, as
//! Metal orders everything on either side of an encoder's memory barrier.
//!
//! The functions are the owned fixture `forms/read_then_written`'s. Those that read do so after a
//! loop whose length a buffer gives, and those that write have none, so with no barrier in the
//! command buffer the write has the time to go first, wherever the device runs the two draws beside
//! each other: a vertex function's write beside the vertices and beside the fragments of the draw
//! before it, and a fragment function's beside that draw's fragments. A fragment function's write
//! behind another draw's vertices is held by the count alone, as a device rasterizes the two in
//! order.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{library, pass_of, read, stage, state, target, write};
    use crate::tests::layouts::{submitted, Ordered, Recording};
    use crate::{
        Buffer, ColorAttachmentDescriptor, CommandQueue, CullMode, Device, Error, LoadAction,
        MemoryClass, PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPipelineDescriptor,
        RenderPipelineState, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The target's side in pixels, one for each word of the buffer.
    const SIDE: u32 = crate::tests::draw::on_device::SIDE;
    const WORDS: u32 = SIDE * SIDE;
    /// The reading functions' loop length.
    const ROUNDS: u32 = 1 << 17;
    /// The passes of each pair of draws.
    const PASSES: u32 = 8;
    /// What the write adds to a word's number.
    const WRITTEN: u32 = 1 << 20;

    fn done<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// What a draw of a pass does.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Does {
        /// Its vertex function reads word `n` for pixel `n`.
        VertexReads,
        /// Its fragment function does.
        FragmentReads,
        /// Its vertex function writes every word, and it rasterizes nothing.
        VertexWrites,
        /// Its fragment function does, and it writes no colour.
        FragmentWrites,
        /// No draw: `memoryBarrierWithScope:` or `memoryBarrierWithResources:`, one call here.
        Barrier,
    }
    use Does::{Barrier, FragmentReads, FragmentWrites, VertexReads, VertexWrites};

    /// What the passes draw with.
    struct Scene<'a> {
        name: &'a str,
        queue: CommandQueue,
        /// By [`Does`], in its order.
        states: [RenderPipelineState; 4],
        words: Buffer,
    }

    impl Scene<'_> {
        fn new<'a>(name: &'a str, device: &Device) -> Scene<'a> {
            let library = library(&fixtures_dir().join("forms").join("read_then_written.ll"));
            let states = [
                ("late_vertex", Some("seen_word")),
                ("whole_target", Some("late_fragment")),
                ("write_vertex", None),
                ("whole_target", Some("write_fragment")),
            ]
            .map(|(vertex, fragment)| {
                let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
                d.fragment = fragment.map(|fragment| stage(&library, fragment));
                d.rasterization_enabled = fragment.is_some();
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
                state(name, device, &d)
            });
            let bytes = u64::from(WORDS * 4);
            let block = done(name, device.take_block(MemoryClass::Shared, bytes));
            Scene {
                name,
                queue: done(name, device.new_command_queue(4)),
                states,
                words: done(name, device.new_buffer(block.id, 0, bytes, None)),
            }
        }

        fn draw(&self, encoder: &mut RenderCommandEncoder, does: Does, rounds: u32) {
            let name = self.name;
            let first = match does {
                VertexReads | FragmentReads => [rounds, 0],
                VertexWrites | FragmentWrites => [WRITTEN, 0],
                Barrier => return done(name, encoder.memory_barrier()),
            };
            let first: Vec<u8> = first.iter().flat_map(|word| word.to_le_bytes()).collect();
            done(
                name,
                encoder.set_render_pipeline_state(&self.states[does as usize]),
            );
            match does {
                VertexReads | VertexWrites => {
                    done(name, encoder.set_vertex_bytes(&first, 0));
                    done(name, encoder.set_vertex_buffer(Some(&self.words), 0, 1));
                }
                _ => {
                    done(name, encoder.set_fragment_bytes(&first, 0));
                    done(name, encoder.set_fragment_buffer(Some(&self.words), 0, 1));
                }
            }
            let (primitives, vertices) = match does {
                VertexReads | VertexWrites => (PrimitiveType::Point, WORDS),
                _ => (PrimitiveType::Triangle, 3),
            };
            done(name, encoder.draw_primitives(primitives, 0, vertices, 1, 0));
        }

        /// One pass of `draws` over words that hold `held` and their number: the picture, a word a
        /// pixel, and the times its rendering ended inside it.
        fn pass(&self, device: &Device, draws: &[Does], rounds: u32, held: u32) -> (Vec<u32>, u64) {
            let words: Vec<u8> = (0..WORDS).flat_map(|n| (held + n).to_le_bytes()).collect();
            write(&self.words, &words);
            let into = target(device, PixelFormat::R32Uint, TextureUsage::RENDER_TARGET);
            let before = device.counters().metrics().rendering_interrupts;
            let command_buffer = done(self.name, self.queue.command_buffer());
            let d = pass_of(&into, LoadAction::Clear);
            let mut encoder = done(self.name, command_buffer.render_command_encoder(&d));
            encoder.set_cull_mode(CullMode::None);
            for &does in draws {
                self.draw(&mut encoder, does, rounds);
            }
            encoder.end_encoding();
            ran(self.name, &command_buffer);
            let ended = device.counters().metrics().rendering_interrupts - before;
            let seen = read(&into, 4);
            let words = seen.as_chunks::<4>().0;
            (
                words.iter().map(|&w| u32::from_le_bytes(w)).collect(),
                ended,
            )
        }
    }

    /// The picture of the earlier draw is of the words as they were before the later one wrote them.
    #[test]
    fn every_device_reads_memory_before_a_draw_behind_a_barrier_writes_it() {
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let mut faults = Vec::new();
            for (reads, writes) in [
                (VertexReads, VertexWrites),
                (FragmentReads, VertexWrites),
                (FragmentReads, FragmentWrites),
            ] {
                let mut late = 0;
                for at in 0..PASSES {
                    let held = (at + 1) << 10;
                    let draws = [reads, Barrier, writes];
                    let (seen, _) = scene.pass(&device, &draws, ROUNDS, held);
                    let wrong = |&(n, &word): &(u32, &u32)| word != held + n;
                    let wrong: Vec<_> = (0..).zip(&seen).filter(wrong).collect();
                    late += wrong.len();
                    if let Some((n, &word)) = wrong.iter().find(|(n, &w)| w != WRITTEN + n) {
                        panic!("{name}: {draws:?}: pixel {n} holds {word}, neither word's");
                    }
                }
                println!(
                    "memory_after_reads: {name}: {reads:?}, a barrier, {writes:?}: {late} of {} \
                     pixels read the later draw's word",
                    PASSES * WORDS
                );
                if late > 0 {
                    faults.push((reads, writes, late));
                }
            }
            assert!(
                faults.is_empty(),
                "{name}: pixels that read the later draw's word: {faults:?}"
            );
        });
    }

    /// The barrier goes before the first draw that writes, behind the draws the memory barrier
    /// followed: one end of the rendering with a barrier in it for each pass that has such a draw,
    /// and none for one that has not.
    #[test]
    fn every_device_ends_a_rendering_once_for_a_write_behind_a_read() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let handle = device.core().device.handle();
            for reads in [VertexReads, FragmentReads] {
                for writes in [VertexWrites, FragmentWrites] {
                    let cases: [(&[Does], u64); 9] = [
                        (&[reads, Barrier, writes], 1),
                        // It pays for every draw before it, and for the barriers' number once.
                        (&[reads, Barrier, reads, Barrier, reads, writes, writes], 1),
                        // Behind a write, the memory barrier ends the rendering itself.
                        (&[reads, Barrier, writes, Barrier, reads], 2),
                        (
                            &[reads, Barrier, writes, Barrier, reads, Barrier, writes],
                            3,
                        ),
                        // No draw writes, or none of the encoder's drew before the barrier, or no
                        // barrier comes, or none behind the read.
                        (&[reads, Barrier, reads], 0),
                        (&[reads, Barrier], 0),
                        (&[Barrier, writes], 0),
                        (&[reads, writes], 0),
                        (&[Barrier, reads, writes], 0),
                    ];
                    for (draws, ends) in cases {
                        let case = format!("{name}: {draws:?}");
                        let (_, ended) = scene.pass(&device, draws, 1, 0);
                        let submitted = submitted(handle);
                        // The last command buffers are the read-back's, which render nothing.
                        let order = (submitted.iter().rev())
                            .find(|order| order.contains(&Ordered::Rendering))
                            .expect("the pass's command buffer");
                        let at: Vec<usize> = (order.iter().enumerate())
                            .filter(|(_, command)| **command == Ordered::Rendering)
                            .map(|(at, _)| at)
                            .collect();
                        assert_eq!(
                            (ended, at.len() as u64),
                            (ends, ends + 1),
                            "{case}: {order:?}"
                        );
                        for between in at.windows(2) {
                            let between = &order[between[0]..between[1]];
                            assert!(between.contains(&Ordered::Barrier), "{case}: {order:?}");
                        }
                    }
                }
            }
        });
    }
}
