//! Render encoders that go on in one rendering, across small copies between buffers
//! (`crate::joined`), under a device cfg on every device of the cfg's kind. A program that updates a
//! buffer between two draws ends its render encoder, copies, and begins one on the same attachments
//! that loads them.
//!
//! Each case draws cells of a target, each cell's vertices copied into place between two encoders,
//! and compares every texel, the bytes the copies left and how many renderings the command buffer
//! recorded: one where the copies' order does not matter, and more where it does, each with the
//! texels and bytes the encoded order gives.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::coherence::merge;
    use crate::command::LoopEvent;
    use crate::device::lock;
    use crate::readback::timestamps;
    use crate::tests::budget;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, each_device_with, finished, not_coherent, ran,
        PATIENCE,
    };
    use crate::tests::draw::on_device::{
        bytes_of, fixture, floats, library, loop_events, stage, state, texels_of, write,
    };
    use crate::tests::managed::on_device::new_managed;
    use crate::times::Stamped;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandBufferError,
        CommandQueue, CompareFunction, DepthStencilDescriptor, Device, DeviceOptions, Error,
        FunctionDescriptor, IndexClass, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState,
        Resource, ScissorRect, StageSource, StorageMode, StoreAction, Texture, TextureDescriptor,
        TextureType, TextureUsage, Viewport, VisibilityResultMode,
    };
    use ash::vk;
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::{ColorWriteMask, DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::mpsc::channel;
    use std::sync::Arc;
    use std::time::Instant;

    /// The side of the cases' target, a cell a texel.
    const SIDE: u32 = 16;
    const CELLS: u32 = SIDE * SIDE;
    /// A cell's two triangles, the bytes of a vertex, and the bytes between two cells' vertices.
    const VERTICES: u32 = 6;
    const RECORD: u64 = 32;
    const APART: u64 = 1024;

    /// A state that takes `{ position, colour }` vertices of 32 bytes from buffer 0 and renders half
    /// the colour plus a quarter into `color`.
    fn vertex_state(color: PixelFormat) -> RenderPipelineDescriptor {
        let library = fixture("fca_vertex_unread_attribute");
        let constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
        let mut vertex = VertexDescriptor::new();
        for a in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0);
            vertex.attributes.insert(a, attribute);
        }
        let layout = VertexBufferLayoutDescriptor::new(Some(RECORD as u32));
        vertex.layouts.insert(0, layout);
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// The vertices of `cell` in `colour`, whose low three bits are its channels.
    fn cell_vertices(cell: u32, colour: u32) -> Vec<u8> {
        let at = |n: u32| n as f32 * 2.0 / SIDE as f32 - 1.0;
        // Rows go down the target and up clip space.
        let ([x, y], side) = ([at(cell % SIDE), -at(cell / SIDE)], 2.0 / SIDE as f32);
        let channel = |bit: u32| (colour >> bit & 1) as f32;
        let corners = [[0.0, 0.0], [side, 0.0], [0.0, side]];
        let other = [[side, 0.0], [side, side], [0.0, side]];
        let records: Vec<f32> = (corners.iter().chain(&other))
            .flat_map(|[dx, dy]| {
                let position = [x + dx, y - dy, 0.5, 1.0];
                [position, [channel(0), channel(1), channel(2), 1.0]].concat()
            })
            .collect();
        floats(&records)
    }

    /// The texel of a cell drawn in `colour`, or, for `None`, of the clear.
    fn texel(colour: Option<u32>) -> [u8; 4] {
        match colour {
            None => [0, 0, 0, 255],
            Some(colour) => [0, 1, 2, 3].map(|bit| match bit == 3 || colour >> bit & 1 == 1 {
                true => 191,
                false => 64,
            }),
        }
    }

    /// What the cases draw with, and the staging buffer that holds the vertices of cell `n` in
    /// colour `n` at `n * APART`.
    struct Scene<'a> {
        name: &'a str,
        queue: CommandQueue,
        state: RenderPipelineState,
        color: Texture,
        staging: Buffer,
    }

    impl Scene<'_> {
        fn new<'a>(name: &'a str, device: &'a Device) -> Scene<'a> {
            let bytes = u64::from(CELLS) * APART;
            let staging = shared(device, bytes);
            let mut contents = vec![0; bytes as usize];
            for cell in 0..CELLS {
                let vertices = cell_vertices(cell, cell);
                let at = (u64::from(cell) * APART) as usize;
                contents[at..at + vertices.len()].copy_from_slice(&vertices);
            }
            write(&staging, &contents);
            Scene {
                name,
                queue: device.new_command_queue(16).expect("a queue"),
                state: state(name, device, &vertex_state(PixelFormat::RGBA8Unorm)),
                color: target(device, PixelFormat::RGBA8Unorm),
                staging,
            }
        }

        fn command_buffer(&self) -> CommandBuffer {
            self.queue.command_buffer().expect("a command buffer")
        }

        /// A render encoder on the target that clears it at `first` and loads it otherwise, with
        /// the state set.
        fn encoder(&self, cb: &CommandBuffer, first: bool) -> RenderCommandEncoder {
            let load = match first {
                true => LoadAction::Clear,
                false => LoadAction::Load,
            };
            self.encoder_of(cb, &pass(&self.color, load))
        }

        fn encoder_of(&self, cb: &CommandBuffer, d: &RenderPassDescriptor) -> RenderCommandEncoder {
            let mut encoder = cb.render_command_encoder(d).expect("a render encoder");
            (encoder.set_render_pipeline_state(&self.state)).expect("the state");
            encoder
        }

        /// One encoder of one draw: the vertices at `at` of `buffer`.
        fn draw(&self, cb: &CommandBuffer, first: bool, buffer: &Buffer, at: u64) {
            let mut encoder = self.encoder(cb, first);
            draw_from(&mut encoder, buffer, at);
            encoder.end_encoding();
        }

        /// One blit encoder of one copy: the vertices of `cell` to `at` of `buffer`.
        fn update(&self, cb: &CommandBuffer, cell: u32, buffer: &Buffer, at: u64) {
            copy(
                cb,
                &self.staging,
                u64::from(cell) * APART,
                buffer,
                at,
                APART,
            );
        }

        /// How many renderings `cb` recorded.
        fn renderings(&self, cb: &CommandBuffer) -> usize {
            let ends = |event: &&LoopEvent| **event == LoopEvent::End;
            loop_events(cb).iter().filter(ends).count()
        }

        /// Runs `cb`, and holds its renderings and the target's texels: cell `n` in the colour of
        /// `drawn(n)`.
        #[track_caller]
        fn holds(
            &self,
            case: &str,
            cb: &CommandBuffer,
            renderings: usize,
            drawn: impl Fn(u32) -> Option<u32>,
        ) {
            let recorded = self.renderings(cb);
            ran(self.name, cb);
            self.texels_in(&self.color, case, drawn);
            println!("{}: {case}: {recorded} rendering(s)", self.name);
            assert_eq!(recorded, renderings, "{}: {case}: renderings", self.name);
        }

        #[track_caller]
        fn texels_in(&self, target: &Texture, case: &str, drawn: impl Fn(u32) -> Option<u32>) {
            let held = texels_of(target, 0, 0, 4 * CELLS as usize);
            for cell in 0..CELLS {
                let at = 4 * cell as usize;
                let expected = texel(drawn(cell));
                let near = |(a, b): (&u8, &u8)| a.abs_diff(*b) <= 1;
                assert!(
                    held[at..at + 4].iter().zip(&expected).all(near),
                    "{}: {case}: cell {cell}: {:?}, expected {expected:?}",
                    self.name,
                    &held[at..at + 4]
                );
            }
        }
    }

    /// `body` on each device in both forms with the scene's vertices fetched by vertex input, and by
    /// the vertex function itself, as a state made for indirect command buffers has it. A draw of
    /// either reads those of its vertices alone.
    fn each_scene(body: impl Fn(&str, &Device, &Scene<'_>)) {
        each_device_in_both_forms(|name, _, device| {
            for in_shader in [false, true] {
                let name = format!("{name}, in the shader {in_shader}");
                let mut d = vertex_state(PixelFormat::RGBA8Unorm);
                d.support_indirect_command_buffers = in_shader;
                let mut scene = Scene::new(&name, &device);
                scene.state = state(&name, &device, &d);
                body(&name, &device, &scene);
            }
        });
    }

    /// Draws the cell whose vertices lie at `at` of `buffer`.
    fn draw_from(encoder: &mut RenderCommandEncoder, buffer: &Buffer, at: u64) {
        (encoder.set_vertex_buffer(Some(buffer), 0, 0)).expect("the vertices");
        (encoder.draw_primitives(
            PrimitiveType::Triangle,
            (at / RECORD) as u32,
            VERTICES,
            1,
            0,
        ))
        .expect("a draw");
    }

    /// A state whose fragment function adds 1 to a word (`lw_late_write`), and writes the texel of a
    /// texture, but no colour.
    fn writer() -> RenderPipelineDescriptor {
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&writes, "lw_cover"));
        d.fragment = Some(stage(&writes, "lw_late_write"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.write_mask = ColorWriteMask::NONE;
        d.color_attachments[0] = Some(color);
        d
    }

    /// The texture [`writer`]'s fragment function writes, at index `index`.
    fn stored(device: &Device, index: u32) -> Texture {
        let format = PixelFormat::RGBA8Unorm;
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_WRITE;
        d.storage_mode = StorageMode::Private;
        (device.new_texture(&d, Some(index))).expect("a texture shaders write")
    }

    /// One fragment of `writer`, which adds 1 to word `word` of `words`; the encoder's last draw.
    fn add_one(
        encoder: &mut RenderCommandEncoder,
        writer: &RenderPipelineState,
        stored: &Texture,
        words: &Buffer,
        word: usize,
    ) {
        (encoder.set_render_pipeline_state(writer)).expect("the state");
        encoder.set_scissor_rect(ScissorRect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        });
        (encoder.set_fragment_texture(Some(stored), 0)).expect("the texture");
        (encoder.set_fragment_buffer(Some(words), 4 * word as u64, 0)).expect("the word");
        (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("a draw");
    }

    /// A blit encoder of one copy.
    fn copy(cb: &CommandBuffer, from: &Buffer, at: u64, to: &Buffer, into: u64, bytes: u64) {
        let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
        (encoder.copy_from_buffer_to_buffer(from, at, to, into, bytes)).expect("a copy");
        encoder.end_encoding();
    }

    fn shared(device: &Device, bytes: u64) -> Buffer {
        let block = device
            .take_block(MemoryClass::Shared, bytes)
            .expect("a block");
        (device.new_buffer(block.id, 0, bytes, Some(0))).expect("a buffer")
    }

    fn private(device: &Device, bytes: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Private, bytes)).expect("a block");
        (device.new_buffer(block.id, 0, bytes, None)).expect("a buffer")
    }

    fn target(device: &Device, format: PixelFormat) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).expect("a target")
    }

    /// A pass of `color`, loaded by `load` (a clear to opaque black) and stored.
    fn pass(color: &Texture, load: LoadAction) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.load_action = load;
        c.store_action = StoreAction::Store;
        c.clear_color = ClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        };
        d
    }

    /// Render encoders of one draw each, before each a copy of the draw's vertices from a Shared
    /// buffer: into a buffer of its own, Private or Managed, and into a range of its own of one
    /// buffer, Shared, Private or Managed. Every copy goes ahead and the encoders share one
    /// rendering; each cell is the one its draw's vertices give.
    #[test]
    fn every_device_joins_renderings_across_copies_no_earlier_draw_meets() {
        each_scene(|_, device, scene| {
            let whole = u64::from(CELLS) * APART;
            let bytes = device
                .take_block(MemoryClass::Shared, whole)
                .expect("a block");
            let managed = |at, length| new_managed(device, bytes.id, at, length, 0).expect("one");
            type Place<'a> = Box<dyn Fn(u32) -> (Buffer, u64) + 'a>;
            let one = |buffer: Buffer| -> Place<'static> {
                Box::new(move |cell| (buffer.clone(), u64::from(cell) * APART))
            };
            let cases: [(&str, Place<'_>); 5] = [
                ("own Private", Box::new(|_| (private(device, APART), 0))),
                (
                    "own Managed",
                    Box::new(|cell| (managed(u64::from(cell) * APART, APART), 0)),
                ),
                ("one Shared", one(shared(device, whole))),
                ("one Private", one(private(device, whole))),
                ("one Managed", one(managed(0, whole))),
            ];
            for (case, place) in &cases {
                const DRAWS: u32 = 16;
                let cb = scene.command_buffer();
                for cell in 0..DRAWS {
                    let (buffer, at) = place(cell);
                    scene.update(&cb, cell, &buffer, at);
                    scene.draw(&cb, cell == 0, &buffer, at);
                }
                scene.holds(case, &cb, 1, |cell| (cell < DRAWS).then_some(cell));
                drop(cb);
            }
        });
    }

    /// More draws than a segment's list of ranges holds ([`RANGES`](crate::joined::RANGES)), each
    /// of a range of one buffer that touches no other: one rendering still, every cell drawn; and
    /// the draws' encoders of two draws each, whose buffers count whole: the copies into buffers of
    /// their own go ahead, and one into the buffer the draws read stays, with its rendering.
    #[test]
    fn every_device_keeps_the_ranges_a_segment_reaches_within_their_bound() {
        each_scene(|_, device, scene| {
            let ring = private(device, u64::from(CELLS) * APART);
            let cb = scene.command_buffer();
            for cell in 0..CELLS {
                scene.update(&cb, cell, &ring, u64::from(cell) * APART);
                scene.draw(&cb, cell == 0, &ring, u64::from(cell) * APART);
            }
            scene.holds("a range a draw", &cb, 1, Some);
            let cb = scene.command_buffer();
            for pair in 0..8 {
                let buffer = private(device, 2 * APART);
                scene.update(&cb, 2 * pair, &buffer, 0);
                scene.update(&cb, 2 * pair + 1, &buffer, APART);
                let mut encoder = scene.encoder(&cb, pair == 0);
                draw_from(&mut encoder, &buffer, 0);
                draw_from(&mut encoder, &buffer, APART);
                encoder.end_encoding();
            }
            scene.holds("two draws an encoder", &cb, 1, |cell| {
                (cell < 16).then_some(cell)
            });
            let cb = scene.command_buffer();
            for pair in 0..2 {
                scene.update(&cb, 2 * pair, &ring, u64::from(2 * pair) * APART);
                let mut encoder = scene.encoder(&cb, pair == 0);
                draw_from(&mut encoder, &ring, u64::from(2 * pair) * APART);
                draw_from(&mut encoder, &ring, u64::from(2 * pair) * APART);
                encoder.end_encoding();
            }
            let drawn = |cell: u32| (cell == 0 || cell == 2).then_some(cell);
            scene.holds("two draws of one buffer", &cb, 2, drawn);
        });
    }

    /// A copy whose place matters keeps it, and the renderings on its two sides stay apart: one
    /// into the bytes an earlier draw read, whether that draw's vertices are listed or its buffer
    /// counts whole; one out of bytes the segment wrote before the rendering; and one out of and
    /// one into a buffer under the pass's own attachment. Copies that meet one another alone all go
    /// ahead, in their order.
    #[test]
    fn every_device_keeps_a_copy_whose_order_matters_in_its_place() {
        each_scene(|name, device, scene| {
            let buffer = private(device, 4 * APART);

            let cb = scene.command_buffer();
            for cell in 0..4 {
                scene.update(&cb, cell, &buffer, 0);
                scene.draw(&cb, cell == 0, &buffer, 0);
            }
            scene.holds("into what a draw read", &cb, 4, |cell| {
                (cell < 4).then_some(cell)
            });

            // The copy meets the last vertex alone of what the draw read.
            let cb = scene.command_buffer();
            scene.update(&cb, 1, &buffer, 0);
            scene.draw(&cb, true, &buffer, 0);
            let last = u64::from(VERTICES) * RECORD - 4;
            copy(&cb, &scene.staging, 2 * APART + last, &buffer, last, 4);
            scene.draw(&cb, false, &buffer, 0);
            assert_eq!(
                scene.renderings(&cb),
                2,
                "{name}: the last vertex's last bytes"
            );
            drop(cb);

            let cb = scene.command_buffer();
            scene.update(&cb, 5, &buffer, 0);
            scene.draw(&cb, true, &scene.staging, 0);
            copy(&cb, &buffer, 0, &buffer, APART, APART);
            scene.draw(&cb, false, &buffer, APART);
            let drawn = |cell: u32| (cell == 0 || cell == 5).then_some(cell);
            scene.holds("out of what the segment wrote", &cb, 2, drawn);

            let cb = scene.command_buffer();
            scene.draw(&cb, true, &scene.staging, 0);
            scene.update(&cb, 6, &buffer, 0);
            scene.update(&cb, 7, &buffer, 0);
            copy(&cb, &buffer, 0, &buffer, 2 * APART, APART);
            scene.update(&cb, 6, &buffer, 0);
            scene.draw(&cb, false, &buffer, 0);
            scene.draw(&cb, false, &buffer, 2 * APART);
            let drawn = |cell: u32| [0, 6, 7].contains(&cell).then_some(cell);
            scene.holds("copies that meet one another", &cb, 1, drawn);
        });
    }

    /// A copy behind an encoder that goes on in the rendering of the one before it and whose fragment
    /// function writes memory, with one more encoder on the target between: out of the word it wrote,
    /// into that word, and into the vertices it read, each stays behind it, whether the first encoder
    /// drew once or twice; and one between two buffers no encoder names goes ahead. The write itself
    /// waits for the draws before it, across one end of the rendering.
    #[test]
    fn every_device_keeps_a_copy_behind_a_joined_encoder_that_wrote_memory() {
        let writer = writer();
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let writer = state(name, &device, &writer);
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let stored = stored(&device, first);
            let word = |value: u32| {
                let buffer = shared(&device, 4);
                write(&buffer, &value.to_le_bytes());
                buffer
            };
            for draws in [1, 2] {
                for case in ["out of", "into", "into what it read", "apart"] {
                    let (written, other, vertices) = (word(0), word(100), shared(&device, APART));
                    write(&vertices, &cell_vertices(1, 1));
                    let cb = scene.command_buffer();
                    let mut encoder = scene.encoder(&cb, true);
                    for _ in 0..draws {
                        draw_from(&mut encoder, &scene.staging, 0);
                    }
                    encoder.end_encoding();
                    let mut encoder = scene.encoder(&cb, false);
                    draw_from(&mut encoder, &vertices, 0);
                    add_one(&mut encoder, &writer, &stored, &written, 0);
                    encoder.end_encoding();
                    scene.draw(&cb, false, &scene.staging, 2 * APART);
                    match case {
                        "out of" => copy(&cb, &written, 0, &other, 0, 4),
                        "into" => copy(&cb, &other, 0, &written, 0, 4),
                        "into what it read" => scene.update(&cb, 9, &vertices, 0),
                        _ => copy(&cb, &other, 0, &private(&device, 4), 0, 4),
                    }
                    scene.draw(&cb, false, &scene.staging, 3 * APART);
                    let renderings = if case == "apart" { 3 } else { 4 };
                    let case = format!("{case}, {draws} draws first");
                    let recorded = scene.renderings(&cb);
                    ran(name, &cb);
                    println!("{name}: {case}: {recorded} rendering(s)");
                    let drawn = |cell: u32| (cell < 4).then_some(cell);
                    scene.texels_in(&scene.color, &case, drawn);
                    let expected: [u32; 2] = match case.split(',').next() {
                        Some("out of") => [1, 1],
                        Some("into") => [100, 100],
                        _ => [1, 100],
                    };
                    let held = [&written, &other].map(bytes_of);
                    let expected = expected.map(|word| word.to_le_bytes().to_vec());
                    assert_eq!(
                        held, expected,
                        "{name}: {case}: the word written, the other"
                    );
                    assert_eq!(recorded, renderings, "{name}: {case}: renderings");
                }
            }
        });
    }

    /// Numbers of a fixed sequence (a 64-bit linear congruential generator's high bits), so that every
    /// run draws the same cases.
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, end: usize) -> usize {
            self.0 = (self.0)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % end
        }
    }

    /// Command buffers of encoders in an order drawn at random, each beside a model that runs them one
    /// after another: render encoders on one target of one to three draws, each of the vertices of a
    /// range of one of six buffers of each storage mode, some of which add 1 to a word in the fragment
    /// function; blit encoders of one copy between two ranges, from a staging buffer or between two
    /// words; and now and then a compute encoder, which ends every rendering. Whatever joined and
    /// whatever went ahead, every texel, range and word is the model's.
    #[test]
    fn every_device_gives_encoders_in_any_order_what_that_order_gives() {
        const RANGES: usize = 4;
        const COLOURS: u32 = 8;
        const DRAWN: u32 = 16;
        const WORDS: usize = 8;
        let writer = writer();
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let writer = state(name, &device, &writer);
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let stored = stored(&device, first);
            // The vertices of each cell in each colour.
            let vertices = shared(&device, u64::from(DRAWN * COLOURS) * APART);
            let mut contents = vec![0; vertices.length() as usize];
            for n in 0..DRAWN * COLOURS {
                let of = cell_vertices(n % DRAWN, n / DRAWN);
                let at = (u64::from(n) * APART) as usize;
                contents[at..at + of.len()].copy_from_slice(&of);
            }
            write(&vertices, &contents);
            let bytes = RANGES as u64 * APART;
            let block = (device.take_block(MemoryClass::Shared, 2 * bytes)).expect("a block");
            let managed = |at| new_managed(&device, block.id, at, bytes, 0).expect("one");
            let before = device.counters().metrics();
            let mut numbers = Numbers(7);
            for case in 0..64 {
                let buffers = [
                    shared(&device, bytes),
                    shared(&device, bytes),
                    private(&device, bytes),
                    private(&device, bytes),
                    managed(0),
                    managed(bytes),
                ];
                let words = shared(&device, 4 * WORDS as u64);
                write(&words, &[0; 4 * WORDS]);
                // What each range holds of `vertices`, each word, and each cell's colour.
                let mut held = [[None::<u32>; RANGES]; 6];
                let mut counted = [0_u32; WORDS];
                let mut drawn = [None::<u32>; DRAWN as usize];
                let place = |range: usize| range as u64 * APART;
                // Committed one after another, each while the ones before it may run.
                let parts = [0; 3].map(|_| scene.command_buffer());
                for (part, cb) in parts.iter().enumerate() {
                    if part == 0 {
                        scene.encoder(cb, true).end_encoding();
                    }
                    for _ in 0..40 {
                        let [b, r] = [numbers.below(6), numbers.below(RANGES)];
                        match numbers.below(16) {
                            0..=4 => {
                                let n = numbers.below((DRAWN * COLOURS) as usize);
                                copy(cb, &vertices, place(n), &buffers[b], place(r), APART);
                                held[b][r] = Some(n as u32);
                            }
                            5 => {
                                let [from, of] = [numbers.below(6), numbers.below(RANGES)];
                                if (from, of) != (b, r) && held[from][of].is_some() {
                                    let source = &buffers[from];
                                    copy(cb, source, place(of), &buffers[b], place(r), APART);
                                    held[b][r] = held[from][of];
                                }
                            }
                            6..=7 => {
                                let [from, to] = [numbers.below(WORDS), numbers.below(WORDS)];
                                if from != to {
                                    copy(cb, &words, 4 * from as u64, &words, 4 * to as u64, 4);
                                    counted[to] = counted[from];
                                }
                            }
                            8 => {
                                let kind = crate::DispatchType::Serial;
                                let encoder = cb.compute_command_encoder(kind);
                                encoder.expect("a compute encoder").end_encoding();
                            }
                            _ => {
                                let mut encoder = scene.encoder(cb, false);
                                for draw in 0..1 + numbers.below(3) {
                                    let at = (r + draw) % RANGES;
                                    let Some(n) = held[b][at] else { continue };
                                    draw_from(&mut encoder, &buffers[b], place(at));
                                    drawn[(n % DRAWN) as usize] = Some(n / DRAWN);
                                }
                                if numbers.below(3) == 0 {
                                    let word = numbers.below(WORDS);
                                    add_one(&mut encoder, &writer, &stored, &words, word);
                                    counted[word] += 1;
                                }
                                encoder.end_encoding();
                            }
                        }
                    }
                    cb.commit().expect("a commit");
                }
                for cb in &parts {
                    finished(name, cb);
                    assert_eq!(cb.error(), None, "{name}");
                }
                let case = format!("case {case}");
                let cell = |cell: u32| drawn.get(cell as usize).copied().flatten();
                scene.texels_in(&scene.color, &case, cell);
                let counts: Vec<u8> = counted.iter().flat_map(|w| w.to_le_bytes()).collect();
                assert_eq!(bytes_of(&words), counts, "{name}: {case}: the words");
                for (buffer, held) in buffers.iter().zip(held) {
                    let read = shared(&device, bytes);
                    let cb = scene.command_buffer();
                    copy(&cb, buffer, 0, &read, 0, bytes);
                    ran(name, &cb);
                    let read = bytes_of(&read);
                    for (range, n) in held.into_iter().enumerate() {
                        let Some(n) = n else { continue };
                        let (at, from) = (place(range) as usize, place(n as usize) as usize);
                        assert!(
                            read[at..at + APART as usize] == contents[from..from + APART as usize],
                            "{name}: {case}: range {range} of a buffer"
                        );
                    }
                }
            }
            let after = device.counters().metrics();
            let joined = after.renderings_joined - before.renderings_joined;
            let ahead = after.copies_ahead - before.copies_ahead;
            println!("{name}: {joined} encoders went on in a rendering, {ahead} copies ahead");
            assert!(joined > 100 && ahead > 100, "{name}: {joined}, {ahead}");
        });
    }

    /// A copy out of, and one into, the buffer the pass's attachment lies over: each stays between
    /// the two renderings, whatever image the attachment takes.
    #[test]
    fn every_device_keeps_a_copy_of_the_attachments_own_bytes_in_its_place() {
        each_device(|name, _, device| {
            let mut scene = Scene::new(name, &device);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let align = device.minimum_linear_texture_alignment(d.pixel_format);
            let pitch = u64::from(4 * SIDE).next_multiple_of(align.expect("an alignment"));
            let under = shared(&device, pitch * u64::from(SIDE));
            scene.color =
                (under.new_texture(&d, Some(first), 0, pitch)).expect("a texture over it");
            let out = shared(&device, 4);
            let cb = scene.command_buffer();
            scene.draw(&cb, true, &scene.staging, 0);
            copy(&cb, &under, 0, &out, 0, 4);
            scene.draw(&cb, false, &scene.staging, APART);
            // The texel of cell 2, which no draw covers.
            let patch = shared(&device, 4);
            write(&patch, &texel(Some(5)));
            copy(&cb, &patch, 0, &under, 8, 4);
            scene.draw(&cb, false, &scene.staging, 3 * APART);
            let drawn = |cell: u32| match cell {
                2 => Some(5),
                cell => [0, 1, 3].contains(&cell).then_some(cell),
            };
            scene.holds("the attachment's bytes", &cb, 3, drawn);
            let near = (bytes_of(&out).iter().zip(texel(Some(0)))).all(|(a, b)| a.abs_diff(b) <= 1);
            assert!(near, "{name}: read between the two: {:?}", bytes_of(&out));
        });
    }

    /// Encoders that do not go on in the rendering before them: one that clears its attachment, one
    /// of another attachment, one of a smaller render area, one with a visibility result buffer, and
    /// one with a fill, a compute encoder or a signal between. Each draws what it would alone; and
    /// one with nothing between, and one after an encoder that drew nothing, do.
    #[test]
    fn every_device_joins_no_rendering_of_another_pass() {
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let from = |cell: u32| u64::from(cell) * APART;
            let two = |between: &dyn Fn(&CommandBuffer), d: &RenderPassDescriptor| {
                let cb = scene.command_buffer();
                scene.draw(&cb, true, &scene.staging, 0);
                between(&cb);
                let mut encoder = scene.encoder_of(&cb, d);
                draw_from(&mut encoder, &scene.staging, from(1));
                encoder.end_encoding();
                cb
            };
            let load = pass(&scene.color, LoadAction::Load);
            let both = |cell: u32| (cell < 2).then_some(cell);
            let nothing = |_: &CommandBuffer| {};
            scene.holds("nothing between", &two(&nothing, &load), 1, both);
            let empty = |cb: &CommandBuffer| scene.encoder(cb, false).end_encoding();
            scene.holds("an encoder of no draw", &two(&empty, &load), 1, both);

            let clears = pass(&scene.color, LoadAction::Clear);
            let one = |cell: u32| (cell == 1).then_some(cell);
            scene.holds("a clear", &two(&nothing, &clears), 2, one);

            let mut smaller = load.clone();
            (smaller.render_target_width, smaller.render_target_height) = (SIDE, 1);
            let cb = scene.command_buffer();
            scene.draw(&cb, true, &scene.staging, 0);
            let mut encoder = scene.encoder_of(&cb, &smaller);
            let side = f64::from(SIDE);
            let whole = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: side,
                height: side,
                znear: 0.0,
                zfar: 1.0,
            };
            encoder.set_viewport(whole).expect("the target's viewport");
            // The second lies outside the area.
            draw_from(&mut encoder, &scene.staging, from(1));
            draw_from(&mut encoder, &scene.staging, from(SIDE + 1));
            encoder.end_encoding();
            scene.holds("a smaller area", &cb, 2, both);

            let mut counted = load.clone();
            let results = shared(&device, 8);
            write(&results, &[0xff; 8]);
            counted.visibility_result_buffer = Some(results.clone());
            let cb = scene.command_buffer();
            scene.draw(&cb, true, &scene.staging, 0);
            let mut encoder = scene.encoder_of(&cb, &counted);
            (encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0))
                .expect("a mode");
            draw_from(&mut encoder, &scene.staging, from(1));
            encoder.end_encoding();
            scene.holds("a visibility result buffer", &cb, 2, both);
            assert_eq!(
                bytes_of(&results),
                1_u64.to_le_bytes(),
                "{name}: one sample"
            );

            let other = target(&device, PixelFormat::RGBA8Unorm);
            let cb = two(
                &|cb| {
                    let mut encoder = scene.encoder_of(cb, &pass(&other, LoadAction::Clear));
                    draw_from(&mut encoder, &scene.staging, from(9));
                    encoder.end_encoding();
                },
                &load,
            );
            scene.holds("another attachment", &cb, 3, both);

            let filled = shared(&device, 16);
            let fill = |cb: &CommandBuffer| {
                let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
                (encoder.fill_buffer(&filled, 0..16, 7)).expect("a fill");
                encoder.end_encoding();
            };
            scene.holds("a fill", &two(&fill, &load), 2, both);
            assert_eq!(bytes_of(&filled), [7; 16], "{name}");
            let compute = |cb: &CommandBuffer| {
                let kind = crate::DispatchType::Serial;
                let encoder = cb.compute_command_encoder(kind).expect("a compute encoder");
                encoder.end_encoding();
            };
            scene.holds("a compute encoder", &two(&compute, &load), 2, both);
            let event = device.new_event().expect("an event");
            let signal = |cb: &CommandBuffer| cb.encode_signal_event(&event, 1).expect("a signal");
            scene.holds("a signal", &two(&signal, &load), 2, both);
        });
    }

    /// Draws of an earlier command buffer, of either queue form's submission, and of an earlier
    /// segment of the same one read a buffer that a copy writes ahead of its own segment: the copy
    /// waits for them. The earlier draws cover their cell of a target of their own many times over, so
    /// a copy that overtook any of them would leave another cell drawn there.
    #[test]
    fn every_device_orders_a_copy_ahead_behind_every_earlier_segment() {
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let buffer = private(&device, APART);
            let setup = scene.command_buffer();
            scene.update(&setup, 1, &buffer, 0);
            ran(name, &setup);
            let other = target(&device, PixelFormat::RGBA8Unorm);
            let many = |cb: &CommandBuffer| {
                let mut encoder = scene.encoder_of(cb, &pass(&other, LoadAction::Clear));
                (encoder.set_vertex_buffer(Some(&buffer), 0, 0)).expect("the vertices");
                for _ in 0..64 {
                    (encoder.draw_primitives(PrimitiveType::Triangle, 0, VERTICES, 4096, 0))
                        .expect("a draw");
                }
                encoder.end_encoding();
            };
            // The copy goes ahead of its segment, whose rendering is open.
            let then = |cb: &CommandBuffer| {
                scene.draw(cb, true, &scene.staging, 3 * APART);
                scene.update(cb, 2, &buffer, 0);
                scene.draw(cb, false, &buffer, 0);
            };
            let drawn = |cell: u32| [2, 3].contains(&cell).then_some(cell);
            let earlier = |case: &str| {
                let alone = |cell: u32| (cell == 1).then_some(cell);
                scene.texels_in(&other, case, alone);
            };
            for _ in 0..8 {
                let again = scene.command_buffer();
                scene.update(&again, 1, &buffer, 0);
                again.commit().expect("a commit");
                let (first, second) = (scene.command_buffer(), scene.command_buffer());
                many(&first);
                first.commit().expect("a commit");
                then(&second);
                scene.holds("an earlier command buffer", &second, 1, drawn);
                earlier("the earlier command buffer's draws");
                finished(name, &first);

                let cb = scene.command_buffer();
                let event = device.new_event().expect("an event");
                scene.update(&cb, 1, &buffer, 0);
                many(&cb);
                cb.encode_signal_event(&event, 1).expect("a signal");
                then(&cb);
                scene.holds("an earlier segment", &cb, 2, drawn);
                earlier("the earlier segment's draws");
            }
        });
    }

    /// The end of the copies that go ahead of a segment fails, or that of the segment itself: the
    /// commit answers it and neither runs. A submission out of memory twice withdraws both: the
    /// command buffer ends out of memory, the copy's bytes as they were. The next runs.
    #[test]
    fn every_device_runs_no_copy_ahead_of_a_segment_that_does_not_run() {
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let buffer = shared(&device, APART);
            write(&buffer, &[0; APART as usize]);
            let encode = || {
                let cb = scene.command_buffer();
                scene.draw(&cb, true, &scene.staging, 0);
                scene.update(&cb, 1, &buffer, 0);
                scene.draw(&cb, false, &buffer, 0);
                cb
            };
            let stands = &device.core().stands;
            for ahead in [true, false] {
                let cb = encode();
                match ahead {
                    true => stands.fail_ahead_ends.store(1, Relaxed),
                    false => stands.fail_segment_ends.store(1, Relaxed),
                }
                for _ in 0..2 {
                    let answer = cb.commit();
                    let ended = matches!(
                        answer,
                        Err(Error::Vulkan {
                            call: "vkEndCommandBuffer",
                            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                        })
                    );
                    assert!(ended, "{name}: ahead {ahead}: {answer:?}");
                }
                drop(cb);
            }
            let cb = encode();
            stands.fail_submits.store(2, Relaxed);
            cb.commit().expect("a commit");
            finished(name, &cb);
            assert_eq!(cb.error(), Some(CommandBufferError::OutOfMemory), "{name}");
            assert_eq!(
                bytes_of(&buffer),
                vec![0; APART as usize],
                "{name}: no copy ran"
            );
            let cb = encode();
            scene.holds("the next", &cb, 1, |cell| (cell < 2).then_some(cell));
        });
    }

    /// A copy that goes ahead writes a Managed buffer whose two copies agreed: the next synchronize,
    /// in the copy's command buffer or in the one after it, copies, and the host reads what the copy
    /// left (`crate::agreed`).
    #[test]
    fn every_device_synchronizes_what_a_copy_ahead_wrote() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let bytes = device
                .take_block(MemoryClass::Shared, APART)
                .expect("a block");
            let managed = new_managed(&device, bytes.id, 0, APART, 0).expect("a Managed buffer");
            let synchronize = |cb: &CommandBuffer| {
                let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
                (encoder.synchronize_resource(Resource::Buffer(&managed))).expect("a synchronize");
                encoder.end_encoding();
            };
            // Whether the synchronize is in a command buffer of its own, and a draw reads the copy.
            for (cell, apart, read) in [(1, false, true), (2, true, true), (3, true, false)] {
                let agree = scene.command_buffer();
                synchronize(&agree);
                ran(name, &agree);
                let cb = scene.command_buffer();
                scene.draw(&cb, true, &scene.staging, 0);
                scene.update(&cb, cell, &managed, 0);
                scene.draw(&cb, false, if read { &managed } else { &scene.staging }, 0);
                assert_eq!(scene.renderings(&cb), 1, "{name}: the copy goes ahead");
                let next = scene.command_buffer();
                synchronize(if apart { &next } else { &cb });
                ran(name, &cb);
                ran(name, &next);
                let vertices = cell_vertices(cell, cell);
                let held = bytes_of(&managed);
                assert!(
                    held[..vertices.len()] == vertices,
                    "{name}: cell {cell}: the host's bytes"
                );
            }
        });
    }

    /// Each of eight render encoders behind the first halves every texel of a target through
    /// `[[color(0)]]`, over the same pixels as all before it, a copy that goes ahead between each
    /// two. An encoder that goes on in the rendering reads what the one before it wrote, as Metal
    /// orders two passes: every texel holds 0.75 halved eight times, exact in `half`. The first draws
    /// the 0.75, or only clears to it. In each form a
    /// device reads its attachments in: its own; without tile images, so through the feedback loop
    /// where it has one; without the loop, through input attachments, ordered within a draw where
    /// the device orders them; and without that order.
    #[test]
    fn every_device_fetches_what_the_encoder_before_drew() {
        const WIDE: u32 = 512;
        fn options(without: &'static [&'static std::ffi::CStr]) -> DeviceOptions {
            DeviceOptions {
                without,
                ..DeviceOptions::default()
            }
        }
        const LOOP: &std::ffi::CStr = ash::ext::attachment_feedback_loop_layout::NAME;
        const TILE: &std::ffi::CStr = ash::ext::shader_tile_image::NAME;
        const ORDER: &std::ffi::CStr = ash::ext::rasterization_order_attachment_access::NAME;
        let views: [fn() -> DeviceOptions; 4] = [
            || options(&[]),
            || options(&[TILE]),
            || options(&[LOOP]),
            || options(&[LOOP, ORDER]),
        ];
        for view in views {
            each_device_with(view, |name, _, device| {
                let has = &device.core().capabilities;
                let form = match (
                    has.tile_image_color_read,
                    has.feedback_loop,
                    has.raster_order,
                ) {
                    (true, ..) => "the tile image",
                    (_, true, _) => "the feedback loop",
                    (.., true) => "ordered input attachments",
                    _ => "input attachments",
                };
                let queue = device.new_command_queue(4).expect("a queue");
                let first = IndexClass::Texture.range().start;
                let _grant =
                    (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
                let format = PixelFormat::RGBA16Float;
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, WIDE);
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Shared;
                let color = (device.new_texture(&d, Some(first))).expect("a target shaders read");
                let fills = state(name, &device, &vertex_state(format));
                let mut d = vertex_state(format);
                let fetch = fixture("fragment_fetch").function("fetch_ordered");
                let fetch = FunctionDescriptor::new(fetch.expect("the function"));
                d.fragment = Some(StageSource::Function(fetch));
                let halves = state(name, &device, &d);
                // Two triangles over the whole target, in white.
                let corners = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]];
                let other = [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                let records: Vec<f32> = (corners.iter().chain(&other))
                    .flat_map(|&[x, y]| [x, y, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0])
                    .collect();
                let vertices = shared(&device, APART);
                write(&vertices, &floats(&records));
                for cleared in [false, true] {
                    let before = device.counters().metrics();
                    let cb = queue.command_buffer().expect("a command buffer");
                    for n in 0..9 {
                        let own = private(&device, APART);
                        copy(&cb, &vertices, 0, &own, 0, APART);
                        let load = match n {
                            0 => LoadAction::Clear,
                            _ => LoadAction::Load,
                        };
                        let mut d = pass(&color, load);
                        // What the fill leaves, as the clear's colour of an encoder of no draw.
                        if cleared {
                            d.color_attachments[0].clear_color =
                                ClearColor::new(0.75, 0.75, 0.75, 0.75);
                        }
                        let encoder = cb.render_command_encoder(&d);
                        let mut encoder = encoder.expect("a render encoder");
                        if n > 0 || !cleared {
                            let state = if n == 0 { &fills } else { &halves };
                            (encoder.set_render_pipeline_state(state)).expect("the state");
                            draw_from(&mut encoder, &own, 0);
                        }
                        encoder.end_encoding();
                    }
                    ran(name, &cb);
                    let after = device.counters().metrics();
                    let what = if cleared { "a clear" } else { "a draw" };
                    println!(
                        "{name}: {what}, then reads through {form}: {} of 8 encoders joined, {} \
                         renderings ended inside one, {} barriers inside a rendering",
                        after.renderings_joined - before.renderings_joined,
                        after.rendering_interrupts - before.rendering_interrupts,
                        after.in_pass_barriers - before.in_pass_barriers
                    );
                    assert!(
                        after.renderings_joined > before.renderings_joined,
                        "{name}: {what}: the first read is in the rendering before it"
                    );
                    let half = (0x3a00_u16 - (8 << 10)).to_le_bytes();
                    let held = texels_of(&color, 0, 0, (8 * WIDE * WIDE) as usize);
                    let wrong = held.as_chunks::<2>().0.iter().filter(|c| **c != half);
                    assert_eq!(
                        wrong.count(),
                        0,
                        "{name}: {what}: channels off, through {form}"
                    );
                }
            });
        }
    }

    /// A copy that goes ahead of a rendering names the bytes it reads and those it writes, each at
    /// its own offset, where the command buffer holds the state of a device whose Shared memory is
    /// not host-coherent (`crate::coherence`); the buffer the draw takes its vertices from counts
    /// whole. Read before any commit; nothing is committed.
    #[test]
    fn every_device_names_the_bytes_a_copy_ahead_reaches_of_memory_not_coherent() {
        each_device(|name, instance, device| {
            let coherence = not_coherent(instance, &device);
            let scene = Scene::new(name, &device);
            let (from, to) = (shared(&device, 16_384), shared(&device, 16_384));
            let cb = scene.command_buffer();
            (cb.building(|building| {
                building.hold_coherence_for_test(coherence.recording());
                Ok(())
            }))
            .expect("a command buffer that records");
            scene.draw(&cb, true, &scene.staging, 0);
            copy(&cb, &from, 1028, &to, 4100, 516);
            let pair = cb.stamps_for_test().expect("a pair of timestamps");
            assert!(pair.ahead, "{name}: the copy goes ahead of the draw");
            let reach = (cb.building(|building| Ok(building.reach_for_test())))
                .expect("a command buffer that records")
                .expect("Shared memory reached");
            let span = |buffer: &Buffer, at, len| {
                (buffer.shared_span(at, len, coherence.atom)).expect("bytes of Shared memory")
            };
            let written = vec![span(&to, 4100, 516)];
            let mut reached = vec![
                span(&scene.staging, 0, u64::MAX),
                span(&from, 1028, 516),
                written[0],
            ];
            merge(&mut reached);
            assert_eq!(
                (&reach.reached, &reach.written),
                (&reached, &written),
                "{name}"
            );
        });
    }

    /// A command buffer's GPU times span the copies that go ahead of its first segment: its start is
    /// the timestamp at the head of those copies, which is no later than the segment's own, nor that
    /// than its end; with the copy its first command, no copy goes ahead and its start is the
    /// segment's. The timestamps are compared by their order alone, which holds on a loaded machine
    /// too, so a stamp recorded behind the copies in their own command buffer is not seen here.
    #[test]
    fn every_device_times_a_copy_ahead_with_its_command_buffer() {
        each_device(|name, _, device| {
            const BYTES: u64 = 32 << 20;
            let core = Arc::clone(device.core());
            let scene = Scene::new(name, &device);
            let (from, to) = (private(&device, BYTES), private(&device, BYTES));
            for copy_first in [false, true] {
                let before = device.counters().metrics().copies_ahead;
                let cb = scene.command_buffer();
                if copy_first {
                    copy(&cb, &from, 0, &to, 0, BYTES);
                }
                scene.draw(&cb, true, &scene.staging, 0);
                if !copy_first {
                    copy(&cb, &from, 0, &to, 0, BYTES);
                }
                scene.draw(&cb, false, &scene.staging, APART);
                let pair = cb.stamps_for_test().expect("a pair of timestamps");
                assert_eq!(pair.ahead, !copy_first, "{name}: copy first {copy_first}");
                // Read before its retirement resets the queries, which its handlers come before.
                let (send, receive) = channel();
                let reader = Arc::clone(&core);
                (cb.add_completed_handler(move |_| {
                    let read = |ahead| {
                        // SAFETY: the pair is the device's, and its retirement, which this handler
                        // is a step of, resets its queries after it.
                        unsafe { timestamps(&reader.device, pair.pool, pair.first, ahead) }
                    };
                    let copies = pair.ahead.then(|| pair.ahead_query());
                    send.send((read(None), read(copies)))
                        .expect("the test waits");
                }))
                .expect("a handler");
                lock(&core.stands.stamped).clear();
                ran(name, &cb);
                let (segment, whole) = receive.recv_timeout(PATIENCE).expect("the handler ran");
                let (begun, _) = segment.expect("the segment's timestamps");
                let (start, end) = whole.expect("the command buffer's timestamps");
                let taken = lock(&core.stands.stamped).clone();
                assert_eq!(
                    taken,
                    [Stamped { start, end }],
                    "{name}: the times it reports"
                );
                let ordered = |from, to| core.ticks.nanos(from, to) >= 0.0;
                assert!(
                    ordered(start, begun) && ordered(begun, end),
                    "{name}: copy first {copy_first}: {start}, its segment {begun}, end {end}"
                );
                let ahead = device.counters().metrics().copies_ahead - before;
                assert_eq!(ahead, u64::from(!copy_first), "{name}: the copies ahead");
                println!(
                    "{name}: copy first {copy_first}: {} ns before the segment's first command, {} \
                     ns in all",
                    core.ticks.span(start, begun),
                    core.ticks.span(start, end)
                );
            }
        });
    }

    /// A copy between two buffers its segment has not named, apart from every other, costs no more
    /// behind 60 or 480 of them than behind 8: what it reaches is noted, not looked up among what
    /// they reached, while no rendering is open before it. Printed, and held within 1 in 10, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_copies_between_many_buffers_at_no_cost() {
        const COPIES: usize = 480;
        const APIECE: u64 = 256;
        each_device(|name, _, device| {
            let Some(mut counter) = budget::counter(name) else {
                return;
            };
            let each = |class| -> Vec<Buffer> {
                let block = (device.take_block(class, (COPIES as u64 + 1) * 2 * APIECE))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                (0..=COPIES as u64)
                    .map(|n| {
                        (device.new_buffer(block.id, n * 2 * APIECE, APIECE, None))
                            .unwrap_or_else(|e| panic!("{name}: {e}"))
                    })
                    .collect()
            };
            let (from, to) = (each(MemoryClass::Shared), each(MemoryClass::Private));
            let queue = device.new_command_queue(4).expect("a queue");
            let costs = [8, 60, COPIES].map(|behind| {
                (0..4)
                    .map(|_| {
                        let mut counted = 0;
                        for _ in 0..COPIES / behind {
                            let cb = queue.command_buffer().expect("a command buffer");
                            // One first, so the counted ones begin no `VkCommandBuffer`.
                            copy(&cb, &from[0], 0, &to[0], 0, APIECE);
                            let ((), n) = (counter.measure(|| {
                                for (from, to) in from[1..].iter().zip(&to[1..]).take(behind) {
                                    copy(&cb, from, 0, to, 0, APIECE);
                                }
                            }))
                            .expect("a count");
                            counted += n;
                            ran(name, &cb);
                        }
                        counted / COPIES as u64
                    })
                    .min()
                    .expect("a round")
            });
            println!(
                "{name}: user-space instructions a blit encoder of one copy between buffers not \
                 named before: {} behind up to 8 others, {} behind 60, {} behind {COPIES}",
                costs[0], costs[1], costs[2]
            );
            budget::measured(name);
            assert!(
                (costs.iter()).all(|cost| cost * 10 <= costs[0] * 11),
                "{name}: {costs:?}"
            );
        });
    }

    /// The renderings joined and the copies that went ahead are counted.
    #[test]
    fn every_device_counts_the_renderings_joined_and_the_copies_ahead() {
        each_device(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ring = private(&device, 4 * APART);
            let counted = || {
                let metrics = device.counters().metrics();
                (metrics.renderings_joined, metrics.copies_ahead)
            };
            let before = counted();
            let cb = scene.command_buffer();
            for cell in 0..4 {
                scene.update(&cb, cell, &ring, u64::from(cell) * APART);
                scene.draw(&cb, cell == 0, &ring, u64::from(cell) * APART);
            }
            ran(name, &cb);
            let after = counted();
            assert_eq!((after.0 - before.0, after.1 - before.1), (3, 3), "{name}");
        });
    }

    /// The draws of a frame's command buffer in the cost printed below, and of its longer ones,
    /// and the most draws of a frame.
    const CUT_DRAWS: u64 = 16;
    const LONG_DRAWS: u64 = 100;
    const FRAME_DRAWS: u64 = 304;
    /// A draw's vertices there, and the bytes a copy writes.
    const CUT_VERTICES: u32 = 30;
    const COPIED: u64 = 1024;

    /// The GPU's time over a frame of 19 command buffers of 16 draws, each draw behind a copy of
    /// its 1 KiB of vertices: as a program encodes it that updates a buffer between draws, a render
    /// encoder a draw with a blit encoder between each two, against every copy first and one render
    /// encoder of all the draws; and the first over a frame of 3 command buffers of 100 draws, whose
    /// copies are each compared with up to 100 ranges of bytes. Printed per card, run by hand
    /// (`--run-ignored only`).
    #[test]
    #[ignore]
    fn passes_cut_by_copies_print_their_cost() {
        const FRAMES: usize = 60;
        let mut descriptor = vertex_state(PixelFormat::BGRA8Unorm);
        descriptor.depth_format = Some(PixelFormat::Depth32Float);
        each_device(|name, _, device| {
            let state = state(name, &device, &descriptor);
            let depth_state = {
                let mut d = DepthStencilDescriptor::default();
                d.depth_compare_function = CompareFunction::LessEqual;
                d.depth_write_enabled = true;
                device.new_depth_stencil_state(&d)
            };
            let attachment = |format| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 1024, 768);
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let (color, depth) = (
                attachment(PixelFormat::BGRA8Unorm),
                attachment(PixelFormat::Depth32Float),
            );
            let all = FRAME_DRAWS;
            let block = |class| device.take_block(class, all * COPIED).expect("a block");
            let (shared, private) = (block(MemoryClass::Shared), block(MemoryClass::Private));
            let ring_block = block(MemoryClass::Shared);
            let whole = |id| (device.new_buffer(id, 0, all * COPIED, Some(0))).expect("a buffer");
            let (staging, ring) = (whole(shared.id), whole(ring_block.id));
            let own: Vec<Buffer> = (0..all)
                .map(|n| {
                    (device.new_buffer(private.id, n * COPIED, COPIED, None)).expect("a buffer")
                })
                .collect();
            for n in 0..all {
                let (x, y) = ((n % 32) as f32 / 16.0 - 1.0, (n / 32) as f32 / 8.0 - 1.0);
                let records: Vec<f32> = (0..CUT_VERTICES)
                    .flat_map(|v| {
                        let (t, corner) = ((v / 3) as f32 * 0.004, v % 3);
                        let at = [[0.0, 0.0], [0.03, 0.0], [0.0, 0.03]][corner as usize];
                        [x + t + at[0], y + at[1], 0.5, 1.0, 1.0, 0.5, 0.0, 1.0]
                    })
                    .collect();
                let bytes = floats(&records);
                let contents = staging.contents().expect("the host's bytes");
                // SAFETY: the range lies in the buffer, which is alive, and no work reaches it yet.
                unsafe {
                    (bytes.as_ptr()).copy_to_nonoverlapping(
                        contents.as_ptr().add((n * COPIED) as usize),
                        bytes.len(),
                    )
                };
            }
            let queue = device.new_command_queue(32).expect("a queue");
            let into = |n: u64, shared: bool| match shared {
                true => (&ring, n * COPIED),
                false => (&own[n as usize], 0),
            };
            let encode = |cb: &CommandBuffer, first: u64, count: u64, shared: bool, load| {
                let d = attached(&color, &depth, load);
                let mut encoder = cb.render_command_encoder(&d).expect("a render encoder");
                (encoder.set_render_pipeline_state(&state)).expect("the state");
                (encoder.set_depth_stencil_state(Some(&depth_state))).expect("the tests");
                for n in first..first + count {
                    let (buffer, offset) = into(n, shared);
                    (encoder.set_vertex_buffer(Some(buffer), 0, 0)).expect("the vertices");
                    let start = (offset / 32) as u32;
                    (encoder.draw_primitives(PrimitiveType::Triangle, start, CUT_VERTICES, 1, 0))
                        .expect("a draw");
                }
                encoder.end_encoding();
            };
            let copy = |cb: &CommandBuffer, first: u64, count: u64, shared: bool| {
                let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
                for n in first..first + count {
                    let (buffer, offset) = into(n, shared);
                    (encoder.copy_from_buffer_to_buffer(
                        &staging,
                        n * COPIED,
                        buffer,
                        offset,
                        COPIED,
                    ))
                    .expect("a copy");
                }
                encoder.end_encoding();
            };
            let mut rows = vec![[Vec::new(), Vec::new(), Vec::new()]; 5];
            for round in 0..FRAMES + 5 {
                for (row, (shared, cut, draws)) in rows.iter_mut().zip([
                    (false, true, CUT_DRAWS),
                    (false, false, CUT_DRAWS),
                    (true, true, CUT_DRAWS),
                    (true, false, CUT_DRAWS),
                    (false, true, LONG_DRAWS),
                ]) {
                    let before = device.counters().metrics();
                    let began = Instant::now();
                    let each: Vec<CommandBuffer> = (0..FRAME_DRAWS / draws)
                        .map(|c| {
                            let cb = queue.command_buffer().expect("a command buffer");
                            let load = match c {
                                0 => LoadAction::Clear,
                                _ => LoadAction::Load,
                            };
                            match cut {
                                true => {
                                    for n in c * draws..(c + 1) * draws {
                                        copy(&cb, n, 1, shared);
                                        let load = match n {
                                            0 => LoadAction::Clear,
                                            _ => LoadAction::Load,
                                        };
                                        encode(&cb, n, 1, shared, load);
                                    }
                                }
                                false => {
                                    copy(&cb, c * draws, draws, shared);
                                    encode(&cb, c * draws, draws, shared, load);
                                }
                            }
                            cb.commit().expect("a commit");
                            cb
                        })
                        .collect();
                    let encoded = began.elapsed().as_nanos() as f64 / 1e3;
                    (each
                        .last()
                        .expect("a command buffer")
                        .wait_until_completed())
                    .expect("a wait");
                    let after = device.counters().metrics();
                    let run: u64 = (each.iter())
                        .map(|cb| cb.gpu_end_time() - cb.gpu_start_time())
                        .sum();
                    let span = each[each.len() - 1].gpu_end_time() - each[0].gpu_start_time();
                    if round >= 5 {
                        row[0].push(run as f64 / 1e3);
                        row[1].push(span as f64 / 1e3);
                        row[2].push(encoded);
                    } else if round == 0 {
                        println!(
                            "PASS-JOIN {name}: shared {shared} cut {cut}, {draws} draws a command \
                             buffer: passes {} barriers {}",
                            after.passes - before.passes,
                            after.barriers - before.barriers
                        );
                    }
                }
            }
            for (row, arm) in rows.iter_mut().zip([
                "own buffers, a pass a draw",
                "own buffers, one pass a command buffer",
                "one Shared buffer, a pass a draw",
                "one Shared buffer, one pass a command buffer",
                "own buffers, a pass a draw, 100 draws a command buffer",
            ]) {
                for (values, what) in row.iter_mut().zip(["GPU us", "GPU span us", "encode us"]) {
                    values.sort_by(f64::total_cmp);
                    let at = |q: usize| values[(values.len() - 1) * q / 4];
                    println!(
                        "PASS-JOIN {name}: {arm}: {what} a frame: median {:.1}, quartiles {:.1} \
                         to {:.1}, least {:.1}",
                        at(2),
                        at(1),
                        at(3),
                        at(0)
                    );
                }
            }
        });
    }

    /// A pass of `color`, loaded by `load`, and `depth`, both stored.
    fn attached(color: &Texture, depth: &Texture, load: LoadAction) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.load_action = load;
        c.store_action = StoreAction::Store;
        d.depth_attachment.texture = Some(depth.clone());
        d.depth_attachment.load_action = load;
        d.depth_attachment.store_action = StoreAction::Store;
        d
    }
}
