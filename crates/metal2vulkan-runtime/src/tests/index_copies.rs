//! Indices in imported host memory read from a copy in device memory (`crate::index_copies`), under
//! a device cfg on every device of the cfg's kind that imports host memory, in both forms of one
//! with unified memory: its own, which copies none, and the two-copy view, which copies as a device
//! with memory of its own does.
//!
//! Each draw is a triangle over one texel of a target, of three indices that every draw of a case
//! shares; `baseVertex` picks the texel. The indices are the first three of a cell's vertices, in
//! one colour, or the next three, in the other, so a texel tells which bytes its draw read. The
//! cases change them where a copy must not be read past the change, and compare every texel.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_in_both_forms, finished, ran};
    use crate::tests::draw::on_device::{fixture, floats, library, stage, state, texels_of, write};
    use crate::tests::import::on_device::HostImport;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue, Device,
        FunctionDescriptor, HeapRange, IndexBuffer, IndexClass, IndexType, LoadAction, MemoryClass,
        PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, ScissorRect, StageSource, StorageMode,
        StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage, VisibilityResultMode,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::{ColorWriteMask, DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::cell::Cell;
    use std::time::Duration;

    /// The side of the target, and its texels, a cell each.
    const SIDE: u32 = 16;
    const CELLS: u32 = SIDE * SIDE;
    /// A cell's vertices: a triangle in the first colour, and one in the second.
    const VERTICES: u32 = 6;
    /// A triangle's indices, and the two triangles' in turn.
    const CORNERS: u32 = 3;
    const FIRST: [u32; 3] = [0, 1, 2];
    const SECOND: [u32; 3] = [3, 4, 5];
    /// The draws of a segment, all of one range, that read the buffer: the range's first, and those
    /// that read a range again before one has its range copied. And more than those, for a copy.
    const UNCOPIED: u32 = 65;
    const HALF: u32 = CELLS / 2;
    /// The bytes ahead of a buffer's indices, which no draw reads.
    const AHEAD: u64 = 16;
    /// The most a case waits for an event.
    const PATIENCE: Duration = Duration::from_secs(60);

    /// What a texel shows: the clear, or the colour of the triangle over it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Seen {
        Clear,
        First,
        Second,
    }

    fn shared(device: &Device, bytes: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, bytes)).expect("a block");
        (device.new_buffer(block.id, 0, bytes, Some(0))).expect("a buffer")
    }

    /// What a buffer of `indices` holds: [`AHEAD`] bytes no draw reads, and them.
    fn contents(indices: &[u32], ty: IndexType) -> Vec<u8> {
        let mut contents = vec![0xff; AHEAD as usize];
        contents.extend(bytes_of(indices, ty));
        contents
    }

    /// The bytes of `indices` as `ty`.
    fn bytes_of(indices: &[u32], ty: IndexType) -> Vec<u8> {
        let of = |index: &u32| match ty {
            IndexType::UInt16 => (*index as u16).to_le_bytes().to_vec(),
            IndexType::UInt32 => index.to_le_bytes().to_vec(),
        };
        indices.iter().flat_map(of).collect()
    }

    fn size_of(ty: IndexType) -> u64 {
        match ty {
            IndexType::UInt16 => 2,
            IndexType::UInt32 => 4,
        }
    }

    /// The vertex and fragment functions of `fca_vertex_unread_attribute`: `{ position, colour }`
    /// vertices of 32 bytes from buffer 0, half the colour plus a quarter into the target.
    fn drawn() -> RenderPipelineDescriptor {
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
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        for a in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0);
            vertex.attributes.insert(a, attribute);
        }
        (vertex.layouts).insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
        d.vertex_descriptor = Some(vertex);
        d
    }

    struct Scene<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        state: RenderPipelineState,
        color: Texture,
        vertices: Buffer,
        /// The host memory the indices lie in, and its bytes taken.
        pages: HostImport,
        taken: Cell<u64>,
    }

    impl<'a> Scene<'a> {
        /// The scene, with `bytes` of host memory for its indices; `None`, said, where `device`
        /// imports none.
        fn new(name: &'a str, device: &'a Device, bytes: u64) -> Option<Scene<'a>> {
            let pages = HostImport::sized(name, device, bytes)?;
            let mut records: Vec<f32> = Vec::new();
            for cell in 0..CELLS {
                let at = |n: u32| n as f32 * 2.0 / SIDE as f32 - 1.0;
                let ([x, y], texel) = ([at(cell % SIDE), -at(cell / SIDE)], 2.0 / SIDE as f32);
                // Over the centre of its texel and of no other.
                let side = 1.9 * texel;
                for colour in [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]] {
                    for [dx, dy] in [[0.0, 0.0], [side, 0.0], [0.0, side]] {
                        records.extend([x + dx, y - dy, 0.5, 1.0]);
                        records.extend(colour);
                    }
                }
            }
            let contents = floats(&records);
            let vertices = shared(device, contents.len() as u64);
            write(&vertices, &contents);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            Some(Scene {
                name,
                device,
                queue: device.new_command_queue(16).expect("a queue"),
                state: state(name, device, &drawn()),
                color: device.new_texture_for_views(&d).expect("a target"),
                vertices,
                pages,
                taken: Cell::new(0),
            })
        }

        /// The scene goes, and the host memory with it. What lies in that goes first.
        fn end(self) {
            self.pages.end(self.device);
        }

        /// The next `bytes` of the host memory: where they start.
        fn takes(&self, bytes: u64) -> u64 {
            let at = self.taken.get().next_multiple_of(256);
            self.taken.set(at + bytes);
            at
        }

        fn command_buffer(&self) -> CommandBuffer {
            self.queue.command_buffer().expect("a command buffer")
        }

        /// A buffer of `indices` in the host memory, behind [`AHEAD`] bytes no draw reads.
        fn indices(&self, indices: &[u32], ty: IndexType) -> Buffer {
            let contents = contents(indices, ty);
            let (block, bytes) = (self.pages.block.id, contents.len() as u64);
            let buffer = (self
                .device
                .new_buffer(block, self.takes(bytes), bytes, None))
            .expect("a buffer");
            write(&buffer, &contents);
            buffer
        }

        /// A pass on the target, cleared where `first`, else loaded.
        fn pass(&self, first: bool) -> RenderPassDescriptor {
            let mut d = RenderPassDescriptor::default();
            let color = &mut d.color_attachments[0];
            color.texture = Some(self.color.clone());
            color.load_action = match first {
                true => LoadAction::Clear,
                false => LoadAction::Load,
            };
            color.store_action = StoreAction::Store;
            color.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            d
        }

        /// A render encoder of such a pass, set for the draws.
        fn encoder(&self, cb: &CommandBuffer, first: bool) -> RenderCommandEncoder {
            let mut encoder =
                (cb.render_command_encoder(&self.pass(first))).expect("a render encoder");
            self.sets(&mut encoder);
            encoder
        }

        fn sets(&self, encoder: &mut RenderCommandEncoder) {
            (encoder.set_render_pipeline_state(&self.state)).expect("the state");
            (encoder.set_vertex_buffer(Some(&self.vertices), 0, 0)).expect("the vertices");
        }

        /// An encoder that draws each of `cells` with the triangle's indices at `at` of `buffer`.
        fn draws(
            &self,
            cb: &CommandBuffer,
            cells: std::ops::Range<u32>,
            (buffer, at, ty): (&Buffer, u64, IndexType),
        ) {
            let mut encoder = self.encoder(cb, cells.start == 0);
            for cell in cells {
                draw(&mut encoder, cell, (buffer, at, ty));
            }
            encoder.end_encoding();
        }

        /// A blit encoder of one copy between two buffers.
        fn copy(&self, cb: &CommandBuffer, from: &Buffer, to: &Buffer) {
            let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
            (encoder.copy_from_buffer_to_buffer(from, AHEAD, to, AHEAD, to.length() - AHEAD))
                .expect("a copy");
            encoder.end_encoding();
        }

        /// The copies of indices so far, and their bytes.
        fn copies(&self) -> [u64; 2] {
            let metrics = self.device.counters().metrics();
            [metrics.index_copies, metrics.index_copy_bytes]
        }

        /// Runs `cb` and holds each texel, and the copies since `before`: `copies` and their bytes
        /// on a device without unified memory, none on one with it.
        #[track_caller]
        fn holds(
            &self,
            case: &str,
            cb: &CommandBuffer,
            (before, copies): ([u64; 2], [u64; 2]),
            seen: impl Fn(u32) -> Seen,
        ) {
            // A command buffer's counts go to the device's as it commits.
            ran(self.name, cb);
            self.shows(case, (before, copies), seen);
        }

        /// [`holds`](Self::holds), of a command buffer that ran.
        #[track_caller]
        fn shows(
            &self,
            case: &str,
            (before, copies): ([u64; 2], [u64; 2]),
            seen: impl Fn(u32) -> Seen,
        ) {
            let (name, after) = (self.name, self.copies());
            let held = texels_of(&self.color, 0, 0, 4 * CELLS as usize);
            for (cell, texel) in held.as_chunks::<4>().0.iter().enumerate() {
                let shown = match texel {
                    [0, 0, 0, _] => Seen::Clear,
                    [red, green, ..] if red > green => Seen::First,
                    _ => Seen::Second,
                };
                let expected = seen(cell as u32);
                assert_eq!(shown, expected, "{name}: {case}: cell {cell}: {texel:?}");
            }
            let made = [after[0] - before[0], after[1] - before[1]];
            println!("{name}: {case}: {} copies of {} bytes", made[0], made[1]);
            let expected = match self.device.has_unified_memory() {
                true => [0, 0],
                false => copies,
            };
            assert_eq!(made, expected, "{name}: {case}: copies and their bytes");
        }
    }

    /// Draws `cell`, by a list or by a strip of one triangle.
    fn draw(
        encoder: &mut RenderCommandEncoder,
        cell: u32,
        (buffer, offset, index_type): (&Buffer, u64, IndexType),
    ) {
        let kind = match cell / 4 % 2 {
            0 => PrimitiveType::Triangle,
            _ => PrimitiveType::TriangleStrip,
        };
        let indices = IndexBuffer {
            buffer,
            offset,
            index_type,
        };
        (encoder.draw_indexed_primitives(kind, CORNERS, indices, 1, (cell * VERTICES) as i32, 0))
            .expect("a draw");
    }

    fn below(count: u32, seen: Seen) -> impl Fn(u32) -> Seen {
        move |cell| if cell < count { seen } else { Seen::Clear }
    }

    /// Cells `0..half` in the first colour, and those up to `end` in the second.
    fn halves(half: u32, end: u32) -> impl Fn(u32) -> Seen {
        move |cell| match cell {
            cell if cell < half => Seen::First,
            cell if cell < end => Seen::Second,
            _ => Seen::Clear,
        }
    }

    /// A range that draws read again and again is copied once, past the first draws that do, and
    /// the next command buffer reads what the program wrote between the two. In a Shared block the
    /// runtime took it is never copied.
    #[test]
    fn every_device_draws_from_one_copy_of_indices_read_again() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            for ty in [IndexType::UInt16, IndexType::UInt32] {
                let bytes = u64::from(CORNERS) * size_of(ty);
                let imported = scene.indices(&FIRST, ty);
                let own = shared(&device, AHEAD + bytes);
                for (buffer, copied) in [(&imported, true), (&own, false)] {
                    for (indices, seen) in [(FIRST, Seen::First), (SECOND, Seen::Second)] {
                        write(buffer, &contents(&indices, ty));
                        for count in [1, 2, UNCOPIED, UNCOPIED + 1, CELLS] {
                            let copies = u64::from(copied && count > UNCOPIED);
                            let (cb, before) = (scene.command_buffer(), scene.copies());
                            scene.draws(&cb, 0..count, (buffer, AHEAD, ty));
                            scene.holds(
                                &format!("{count} draws of {ty:?}, {seen:?}, imported {copied}"),
                                &cb,
                                (before, [copies, copies * bytes]),
                                below(count, seen),
                            );
                        }
                    }
                }
            }
            scene.end();
        });
    }

    /// Past the first draws that read a range again, a range is copied at its third draw, and one
    /// that two draws read is not.
    #[test]
    fn every_device_copies_indices_at_the_third_draw_of_them() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            let first = scene.indices(&FIRST, ty);
            let second = scene.indices(&SECOND, ty);
            for more in 1..5 {
                let (cb, before) = (scene.command_buffer(), scene.copies());
                let mut encoder = scene.encoder(&cb, true);
                for cell in 0..HALF {
                    draw(&mut encoder, cell, (&first, AHEAD, ty));
                }
                for cell in HALF..HALF + more {
                    draw(&mut encoder, cell, (&second, AHEAD, ty));
                }
                encoder.end_encoding();
                let copies = 1 + u64::from(more > 2);
                let case = format!("{more} draws of a second range");
                let copied = (before, [copies, copies * 6]);
                scene.holds(&case, &cb, copied, halves(HALF, HALF + more));
            }
            drop((first, second));
            scene.end();
        });
    }

    /// Encoders in a row read one copy; two ranges of one buffer in turn have one each.
    #[test]
    fn every_device_keeps_a_copy_of_indices_across_encoders() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            let both = scene.indices(&[FIRST, SECOND].concat(), ty);
            let (cb, before) = (scene.command_buffer(), scene.copies());
            for from in (0..CELLS).step_by(32) {
                let mut encoder = scene.encoder(&cb, from == 0);
                for cell in from..from + 32 {
                    let at = AHEAD + u64::from(cell % 2) * 6;
                    draw(&mut encoder, cell, (&both, at, ty));
                }
                encoder.end_encoding();
            }
            let seen = |cell| match cell % 2 {
                0 => Seen::First,
                _ => Seen::Second,
            };
            scene.holds("eight encoders", &cb, (before, [2, 12]), seen);
            drop(both);
            scene.end();
        });
    }

    /// Indices of a buffer placed in a heap are copied as another buffer's are, and a blit into
    /// another buffer of the heap over the same bytes is a write of them.
    #[test]
    fn every_device_copies_indices_of_a_heap() {
        each_device_in_both_forms(|name, _, device| {
            let len = 1 << 16;
            let Some(scene) = Scene::new(name, &device, 2 * len) else {
                return;
            };
            let ty = IndexType::UInt16;
            let second = scene.indices(&SECOND, ty);
            let heap = HeapRange {
                block: scene.pages.block.id,
                offset: len,
                len,
            };
            let contents = contents(&FIRST, ty);
            for written in [false, true] {
                let bytes = contents.len() as u64;
                let place = || (device.new_heap_buffer(heap, 256, bytes)).expect("a heap's buffer");
                let (buffer, over) = (place(), place());
                write(&buffer, &contents);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                scene.draws(&cb, 0..HALF, (&buffer, AHEAD, ty));
                if written {
                    scene.copy(&cb, &second, &over);
                }
                scene.draws(&cb, HALF..CELLS, (&buffer, AHEAD, ty));
                let half = if written { HALF } else { CELLS };
                let case = format!("a heap's, written through another {written}");
                scene.holds(&case, &cb, (before, [1, 6]), halves(half, CELLS));
            }
            drop(second);
            scene.end();
        });
    }

    /// A blit that writes the indices between two draws of a command buffer: the draws after it
    /// read what it wrote, whether the ones before it had a copy or not.
    #[test]
    fn every_device_reads_indices_a_blit_wrote_after_the_copy() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            let second = scene.indices(&SECOND, ty);
            for (ahead, copies) in [(0, 0), (1, 0), (HALF, 1)] {
                let buffer = scene.indices(&FIRST, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                // With no draw before it, the blit is the command buffer's first command.
                if ahead > 0 {
                    scene.draws(&cb, 0..ahead, (&buffer, AHEAD, ty));
                }
                scene.copy(&cb, &second, &buffer);
                for from in [ahead, ahead + HALF / 2] {
                    scene.draws(&cb, from..from + HALF / 2, (&buffer, AHEAD, ty));
                }
                let case = format!("a blit behind {ahead} draws");
                let copied = (before, [copies, copies * 6]);
                scene.holds(&case, &cb, copied, halves(ahead, ahead + HALF));
            }
            drop(second);
            scene.end();
        });
    }

    /// A blit writes the indices before the segment's first draw of them, in a command buffer
    /// before the draws' or in a copy that goes ahead of the segment too (`crate::joined`): the
    /// copy of them comes after it.
    #[test]
    fn every_device_copies_indices_behind_a_copy_that_went_ahead() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            let (first, second) = (scene.indices(&FIRST, ty), scene.indices(&SECOND, ty));
            let written = [(); 2].map(|()| scene.indices(&FIRST, ty));
            let ahead = || device.counters().metrics().copies_ahead;

            let (cb, before) = (scene.command_buffer(), scene.copies());
            scene.copy(&cb, &second, &written[0]);
            cb.commit().expect("a commit");
            let cb = scene.command_buffer();
            scene.draws(&cb, 0..CELLS, (&written[0], AHEAD, ty));
            let seen = below(CELLS, Seen::Second);
            scene.holds("behind a command buffer", &cb, (before, [1, 6]), seen);

            let (cb, before, blits) = (scene.command_buffer(), scene.copies(), ahead());
            scene.draws(&cb, 0..HALF, (&first, AHEAD, ty));
            scene.copy(&cb, &second, &written[1]);
            scene.draws(&cb, HALF..CELLS, (&written[1], AHEAD, ty));
            let seen = halves(HALF, CELLS);
            scene.holds("behind a copy ahead", &cb, (before, [2, 12]), seen);
            assert_eq!(ahead() - blits, 1, "{name}: the blit went ahead");
            drop((first, second, written));
            scene.end();
        });
    }

    /// The program writes the indices after the commit, before it signals the event their draws
    /// wait for: the draws read what it wrote, from a copy of their own where the segment before
    /// the event had one.
    #[test]
    fn every_device_reads_indices_written_before_the_event_it_waits_for() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            for (ahead, copies) in [(0, 1), (HALF, 2)] {
                let event = device.new_shared_event().expect("an event");
                let buffer = scene.indices(&FIRST, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                if ahead > 0 {
                    scene.draws(&cb, 0..ahead, (&buffer, AHEAD, ty));
                }
                (cb.encode_signal_event(event.as_event(), 1)).expect("a signal");
                (cb.encode_wait_for_event(event.as_event(), 2)).expect("a wait");
                scene.draws(&cb, ahead..CELLS, (&buffer, AHEAD, ty));
                cb.commit().expect("a commit");
                let drawn = event.wait_until_signaled_value(1, PATIENCE);
                assert!(drawn.expect("a wait"), "{name}: the draws before the event");
                write(&buffer, &contents(&SECOND, ty));
                event.set_signaled_value(2);
                finished(name, &cb);
                assert_eq!(cb.error(), None, "{name}");
                let case = format!("a write behind {ahead} draws and the commit");
                scene.shows(&case, (before, [copies, copies * 6]), halves(ahead, CELLS));
            }
            scene.end();
        });
    }

    /// The draws of an encoder with a visibility result buffer read the buffer.
    #[test]
    fn every_device_copies_no_indices_for_draws_that_count() {
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let ty = IndexType::UInt16;
            let (buffer, counts) = (scene.indices(&FIRST, ty), shared(&device, 256));
            let (cb, before) = (scene.command_buffer(), scene.copies());
            let mut d = scene.pass(true);
            d.visibility_result_buffer = Some(counts.clone());
            let mut encoder = cb.render_command_encoder(&d).expect("a render encoder");
            scene.sets(&mut encoder);
            (encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0))
                .expect("a mode");
            for cell in 0..CELLS {
                draw(&mut encoder, cell, (&buffer, AHEAD, ty));
            }
            encoder.end_encoding();
            let seen = below(CELLS, Seen::First);
            scene.holds("a pass that counts", &cb, (before, [0, 0]), seen);
            drop(buffer);
            scene.end();
        });
    }

    /// A fragment function that adds 1 to the first index, after draws that share a copy of it: the
    /// next encoder's draws find the triangle with two corners the same, which covers nothing. So
    /// do those of the encoder of the write, behind a memory barrier.
    #[test]
    fn every_device_reads_indices_a_draw_wrote_after_the_copy() {
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&writes, "lw_cover"));
        d.fragment = Some(stage(&writes, "lw_late_write"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.write_mask = ColorWriteMask::NONE;
        d.color_attachments[0] = Some(color);
        each_device_in_both_forms(|name, _, device| {
            let Some(scene) = Scene::new(name, &device, 4096) else {
                return;
            };
            let writer = state(name, &device, &d);
            let format = PixelFormat::RGBA8Unorm;
            let mut stored = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            stored.usage = TextureUsage::SHADER_WRITE;
            stored.storage_mode = StorageMode::Private;
            let index = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let stored =
                (device.new_texture(&stored, Some(index))).expect("a texture shaders write");
            let ty = IndexType::UInt32;
            for (ahead, copies) in [(1, 0), (HALF, 1)] {
                let buffer = scene.indices(&FIRST, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                let mut encoder = scene.encoder(&cb, true);
                for cell in 0..ahead {
                    draw(&mut encoder, cell, (&buffer, AHEAD, ty));
                }
                (encoder.set_render_pipeline_state(&writer)).expect("the state");
                let texel = |side| ScissorRect {
                    x: 0,
                    y: 0,
                    width: side,
                    height: side,
                };
                encoder.set_scissor_rect(texel(1));
                (encoder.set_fragment_texture(Some(&stored), 0)).expect("the texture");
                (encoder.set_fragment_buffer(Some(&buffer), AHEAD, 0)).expect("the word");
                (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("a draw");
                encoder.end_encoding();
                scene.draws(&cb, HALF..CELLS, (&buffer, AHEAD, ty));
                let case = format!("a write behind {ahead} draws");
                let seen = below(ahead, Seen::First);
                scene.holds(&case, &cb, (before, [copies, copies * 12]), seen);
            }
            scene.end();
        });
    }

    /// Past the ranges a segment has in sight, and past the bytes it copies, a draw reads its
    /// buffer.
    #[test]
    fn every_device_bounds_the_copies_of_indices() {
        each_device_in_both_forms(|name, _, device| {
            // Two ranges of 9 MiB, each a triangle, then one with no area over and over.
            const COUNT: u32 = 9 << 18;
            let (ty, bytes) = (IndexType::UInt32, u64::from(COUNT) * 4);
            let Some(scene) = Scene::new(name, &device, 2 * bytes + (1 << 16)) else {
                return;
            };
            for (ranges, copies) in [(16, 16), (17, 0)] {
                let many: Vec<u32> = (0..ranges).flat_map(|_| FIRST).collect();
                let many = scene.indices(&many, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                let mut encoder = scene.encoder(&cb, true);
                for cell in 0..CELLS {
                    let at = AHEAD + u64::from(cell % ranges) * 12;
                    draw(&mut encoder, cell, (&many, at, ty));
                }
                encoder.end_encoding();
                let case = format!("{ranges} ranges in turn");
                let copied = (before, [copies, copies * 12]);
                scene.holds(&case, &cb, copied, below(CELLS, Seen::First));
            }

            let small = scene.indices(&FIRST, ty);
            let (block, at) = (scene.pages.block.id, scene.takes(2 * bytes));
            let large = (device.new_buffer(block, at, 2 * bytes, Some(0))).expect("a buffer");
            let mut contents = vec![0; bytes as usize + 12];
            contents[..12].copy_from_slice(&bytes_of(&FIRST, ty));
            contents[bytes as usize..].copy_from_slice(&bytes_of(&SECOND, ty));
            write(&large, &contents);
            let (cb, before) = (scene.command_buffer(), scene.copies());
            let mut encoder = scene.encoder(&cb, true);
            for cell in 0..HALF {
                draw(&mut encoder, cell, (&small, AHEAD, ty));
            }
            for cell in HALF..HALF + 6 {
                let indices = IndexBuffer {
                    buffer: &large,
                    offset: u64::from(cell % 2) * bytes,
                    index_type: ty,
                };
                let base = (cell * VERTICES) as i32;
                let kind = PrimitiveType::Triangle;
                (encoder.draw_indexed_primitives(kind, COUNT, indices, 1, base, 0))
                    .expect("a draw");
            }
            encoder.end_encoding();
            let seen = |cell| match cell {
                cell if cell >= HALF + 6 => Seen::Clear,
                cell if cell >= HALF && cell % 2 == 1 => Seen::Second,
                _ => Seen::First,
            };
            scene.holds("many bytes", &cb, (before, [2, 12 + bytes]), seen);
            drop((small, large));
            scene.end();
        });
    }
}
