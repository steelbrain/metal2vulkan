//! The CPU's bytes beside what the GPU writes, in the same 64-byte lines of memory, under a device
//! cfg, on every device of the cfg's kind: 64 RGBA8Unorm textures of 33 by 4 texels over one
//! buffer, whose rows start and end inside lines, in Shared memory, in host memory's import and in
//! a dma-buf's, each where the device takes it. While the GPU writes the textures, or the same
//! places of the buffer, a thread of the test writes the other bytes of the lines the GPU's bytes
//! end in, sweep after sweep, and reads each before it writes it: a byte that no longer holds the
//! thread's last write was put back. Lines that hold no byte of the GPU's are swept too, and must
//! keep every byte, as must every line while the GPU only reads. The bytes put back in the others
//! are printed, not held: Metal promises them to no program, and the Iris Xe puts them back
//! (the crate's README, Known gaps of memory blocks).
//!
//! Every sweep notes the host's time, so the test counts those that fell inside the command
//! buffers' GPU times: a round of writes the thread did not run beside would show nothing.
//!
//! The rows lie at the device's own pitch and at 256 bytes; a texture the device does not take in
//! place is written back by the runtime's copy, and the counts say which it was.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{examples, pass, run, starts_with_a_pass, target};
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        host_time, Block, Buffer, BufferLayout, ClearColor, CommandBuffer, CommandQueue,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        FunctionDescriptor, HeapRange, IndexClass, MemoryClass, PixelFormat, StageSource,
        StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

    const WIDTH: u32 = 33;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    const TARGETS: u64 = 64;
    /// The command buffers of each kind of write.
    const ROUNDS: usize = 8;
    const LINE: u64 = 64;

    /// What a command buffer does at every target.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Kind {
        /// A blit copies into the texture.
        TextureCopy,
        /// A pass clears the texture and stores it.
        TextureClear,
        /// A kernel writes the texture.
        TextureStore,
        /// A kernel reads the texture: the control, which writes nothing beside the thread.
        TextureRead,
        /// A blit copies a texture into the buffer's rows.
        BufferRows,
        /// A blit copies another buffer's bytes into each row.
        BufferCopy,
        /// A blit fills each row.
        BufferFill,
        /// A kernel writes each row's words.
        BufferStore,
    }

    impl Kind {
        const ALL: [Kind; 8] = [
            Kind::TextureCopy,
            Kind::TextureClear,
            Kind::TextureStore,
            Kind::TextureRead,
            Kind::BufferRows,
            Kind::BufferCopy,
            Kind::BufferFill,
            Kind::BufferStore,
        ];

        /// The usage of the textures over the buffer, `None` for a kind that uses none.
        fn usage(self) -> Option<TextureUsage> {
            match self {
                Kind::TextureCopy | Kind::TextureRead => Some(TextureUsage::SHADER_READ),
                Kind::TextureClear => Some(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET),
                Kind::TextureStore => Some(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE),
                _ => None,
            }
        }
    }

    /// Where the targets lie: `TARGETS` of them, `stride` apart from `first`, rows `pitch` apart.
    #[derive(Clone, Copy, Debug)]
    struct Places {
        first: u64,
        stride: u64,
        pitch: u64,
    }

    impl Places {
        /// Rows `pitch` apart, each target at a multiple of `alignment` and, where that is less
        /// than a line, inside a line; the last line before one target and the first after it
        /// hold no target's byte, and one line more on each side lies apart from both.
        fn new(pitch: u64, alignment: u64) -> Self {
            let span = pitch * u64::from(HEIGHT) + 6 * LINE;
            let first = (4 * LINE + 4).next_multiple_of(alignment.max(4));
            let stride = (span + 4).next_multiple_of(alignment.max(4));
            Places {
                first,
                stride,
                pitch,
            }
        }

        fn at(&self, target: u64) -> u64 {
            self.first + target * self.stride
        }

        fn end(&self) -> u64 {
            self.at(TARGETS)
        }

        /// The first byte of each row of `target`.
        fn rows(&self, target: u64) -> impl Iterator<Item = u64> {
            let (at, pitch) = (self.at(target), self.pitch);
            (0..u64::from(HEIGHT)).map(move |row| at + row * pitch)
        }
    }

    /// Where a byte the thread writes lies.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Beside {
        /// In the line a target starts in, before it.
        Before,
        /// Between two rows of a target, in a line one of them is in.
        Between,
        /// In the line a target ends in, after it.
        After,
        /// In a line no target has a byte in.
        Apart,
    }

    /// The lines the thread sweeps, each its bytes that no target holds.
    fn lines(places: &Places) -> Vec<(Beside, Vec<u64>)> {
        let mut lines = Vec::new();
        for target in 0..TARGETS {
            let at = places.at(target);
            let end = places.rows(target).last().expect("a row") + ROW;
            let held = |byte: u64| (at..end).contains(&byte) && (byte - at) % places.pitch < ROW;
            let (from, to) = (at / LINE - 2, end.div_ceil(LINE) + 2);
            for line in from..to {
                let bytes = line * LINE..(line + 1) * LINE;
                let free: Vec<u64> = bytes.clone().filter(|&byte| !held(byte)).collect();
                if free.is_empty() {
                    continue;
                }
                if free.len() as u64 == LINE {
                    lines.push((Beside::Apart, free));
                    continue;
                }
                let part = |beside, keep: &dyn Fn(u64) -> bool| {
                    let part: Vec<u64> = free.iter().copied().filter(|&b| keep(b)).collect();
                    (!part.is_empty()).then_some((beside, part))
                };
                lines.extend(part(Beside::Before, &|byte| byte < at));
                lines.extend(part(Beside::Between, &|byte| (at..end).contains(&byte)));
                lines.extend(part(Beside::After, &|byte| byte >= end));
            }
        }
        lines
    }

    /// The bytes found put back, by where they lie, and the time of each sweep.
    #[derive(Default)]
    struct Tally {
        lost: [u64; 4],
        sweeps: Vec<u64>,
    }

    /// Sweeps `lines` of the memory at `base` until `stop`, one byte of each a sweep, each read
    /// before it is written; then reads every one of them once more.
    fn sweep(base: usize, lines: &[(Beside, Vec<u64>)], stop: &AtomicBool) -> Tally {
        // SAFETY: every offset lies in the test's memory, mapped while the thread runs; the GPU's
        // accesses of its line are what the test observes, through atomic bytes.
        let byte = |at: u64| unsafe { AtomicU8::from_ptr((base + at as usize) as *mut u8) };
        let mut held: Vec<Vec<u8>> = lines
            .iter()
            .map(|(_, bytes)| {
                let read = |&at: &u64| byte(at).load(Ordering::Relaxed);
                bytes.iter().map(read).collect()
            })
            .collect();
        let mut tally = Tally::default();
        while !stop.load(Ordering::Acquire) {
            for ((beside, bytes), held) in lines.iter().zip(&mut held) {
                let at = tally.sweeps.len() % bytes.len();
                let cell = byte(bytes[at]);
                if cell.load(Ordering::Relaxed) != held[at] {
                    tally.lost[*beside as usize] += 1;
                }
                held[at] = held[at].wrapping_add(1);
                cell.store(held[at], Ordering::Relaxed);
            }
            tally.sweeps.push(host_time());
        }
        for ((beside, bytes), held) in lines.iter().zip(&held) {
            let lost = |(at, held): &(&u64, &u8)| byte(**at).load(Ordering::Relaxed) != **held;
            tally.lost[*beside as usize] += bytes.iter().zip(held).filter(lost).count() as u64;
        }
        tally
    }

    /// What the kinds take from, and write to, beside the targets.
    struct Sources {
        /// Bytes for the copies and the kernel's words.
        bytes: Buffer,
        /// A `Private` texture of the targets' shape.
        texture: Texture,
        /// Another, which the control's kernel writes.
        sink: Texture,
        invert: ComputePipelineState,
        scale: ComputePipelineState,
    }

    fn done(name: &str, result: Result<(), Error>) {
        result.unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// One command buffer of `kind` over every target.
    fn round(
        name: &str,
        queue: &CommandQueue,
        kind: Kind,
        (buffer, places): (&Buffer, &Places),
        textures: &[Texture],
        sources: &Sources,
    ) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let tight = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        let size = [WIDTH, HEIGHT, 1];
        match kind {
            Kind::TextureClear => {
                for texture in textures {
                    let mut d = pass(texture, None);
                    d.color_attachments[0].clear_color = ClearColor::new(0.25, 0.5, 0.75, 1.0);
                    let encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                }
            }
            Kind::TextureStore | Kind::TextureRead | Kind::BufferStore => {
                let mut encoder = (command_buffer
                    .compute_command_encoder(DispatchType::Concurrent))
                .expect("an encoder");
                if kind == Kind::BufferStore {
                    done(name, encoder.set_compute_pipeline_state(&sources.scale));
                    done(name, encoder.set_buffer(Some(&sources.bytes), 0, 0));
                    done(name, encoder.set_bytes(&2f32.to_ne_bytes(), 2));
                    for row in (0..TARGETS).flat_map(|target| places.rows(target)) {
                        done(name, encoder.set_buffer(Some(buffer), row, 1));
                        done(name, encoder.dispatch_threads([WIDTH, 1, 1], [WIDTH, 1, 1]));
                    }
                } else {
                    done(name, encoder.set_compute_pipeline_state(&sources.invert));
                    for texture in textures {
                        let (from, to) = match kind {
                            Kind::TextureStore => (&sources.texture, texture),
                            _ => (texture, &sources.sink),
                        };
                        done(name, encoder.set_texture(Some(from), 0));
                        done(name, encoder.set_texture(Some(to), 1));
                        done(name, encoder.dispatch_threads(size, [8, 4, 1]));
                    }
                }
                encoder.end_encoding();
            }
            _ => {
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                let place = TexturePlace::default();
                for target in 0..TARGETS {
                    match kind {
                        Kind::TextureCopy => {
                            let texture = &textures[target as usize];
                            let from = &sources.bytes;
                            let result =
                                encoder.copy_from_buffer(from, tight, size, texture, place);
                            done(name, result);
                        }
                        Kind::BufferRows => {
                            let layout = BufferLayout {
                                offset: places.at(target),
                                bytes_per_row: places.pitch,
                                bytes_per_image: 0,
                            };
                            let from = &sources.texture;
                            let result = encoder
                                .copy_from_texture_to_buffer(from, place, size, buffer, layout);
                            done(name, result);
                        }
                        _ => {
                            for row in places.rows(target) {
                                let result = match kind {
                                    Kind::BufferFill => {
                                        encoder.fill_buffer(buffer, row..row + ROW, 0x5a)
                                    }
                                    _ => encoder.copy_from_buffer_to_buffer(
                                        &sources.bytes,
                                        0,
                                        buffer,
                                        row,
                                        ROW,
                                    ),
                                };
                                done(name, result);
                            }
                        }
                    }
                }
                encoder.end_encoding();
            }
        }
        run(name, &command_buffer);
        command_buffer
    }

    /// The memory the targets lie in.
    struct Memory {
        what: &'static str,
        pointer: NonNull<u8>,
        buffer: Buffer,
        _block: Block,
    }

    /// Every kind over `memory` at each pitch: prints what the thread lost, and holds that a line
    /// none of the GPU's bytes lies in lost nothing, nor any line under the reads.
    fn over(name: &str, device: &Device, memory: &Memory, sources: &Sources, next: &mut u32) {
        let queue = device.new_command_queue(4).expect("a queue");
        let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut seen = 0;
        let mut pitches = vec![ROW.next_multiple_of(answer), ROW.next_multiple_of(256)];
        pitches.dedup();
        for (pitch, kind) in pitches
            .iter()
            .flat_map(|p| Kind::ALL.map(|kind| (*p, kind)))
        {
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = kind.usage().unwrap_or(TextureUsage::SHADER_READ);
            let alignment = device.linear_memory_alignment(&d).unwrap_or(4);
            // The buffer's kinds take a place inside a line on every device.
            let places = Places::new(pitch, if kind.usage().is_some() { alignment } else { 4 });
            assert!(
                places.end() <= memory.buffer.length(),
                "{name}: the targets' room"
            );
            let textures: Vec<Texture> = match kind.usage() {
                None => Vec::new(),
                Some(_) => (0..TARGETS)
                    .map(|target| {
                        *next += 1;
                        (memory
                            .buffer
                            .new_texture(&d, Some(*next - 1), places.at(target), pitch))
                        .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
                    })
                    .collect(),
            };
            let in_place = textures
                .iter()
                .filter(|t| t.copied_over().is_none())
                .count();
            // The first use, whose pipelines and passes are made, is not counted.
            round(
                name,
                &queue,
                kind,
                (&memory.buffer, &places),
                &textures,
                sources,
            );
            let lines = lines(&places);
            let stop = AtomicBool::new(false);
            let base = memory.pointer.as_ptr() as usize;
            let (tally, times) = std::thread::scope(|scope| {
                let thread = scope.spawn(|| sweep(base, &lines, &stop));
                let times: Vec<(u64, u64)> = (0..ROUNDS)
                    .map(|_| {
                        let target = (&memory.buffer, &places);
                        let ran = round(name, &queue, kind, target, &textures, sources);
                        (ran.gpu_start_time(), ran.gpu_end_time())
                    })
                    .collect();
                stop.store(true, Ordering::Release);
                (thread.join().expect("the sweeping thread"), times)
            });
            let inside = |&(start, end): &(u64, u64)| {
                (tally.sweeps.iter())
                    .filter(|&&at| (start..end).contains(&at))
                    .count()
            };
            let during: Vec<usize> = times.iter().map(inside).collect();
            seen += during.iter().sum::<usize>();
            let gpu: u64 = times
                .iter()
                .map(|(start, end)| end.saturating_sub(*start))
                .sum();
            let [before, between, after, apart] = tally.lost;
            let swept = |which: Beside| lines.iter().filter(|(b, _)| *b == which).count();
            println!(
                "line_bytes: {name}: {}: pitch {pitch} place alignment {alignment}: {kind:?}, {in_place} of {} \
                 in place: put back {before} before (of {} lines), {between} between ({}), \
                 {after} after ({}), {apart} apart ({}); {} sweeps, {} in the GPU's time in {} of \
                 {ROUNDS} rounds of {} us",
                memory.what,
                textures.len(),
                swept(Beside::Before),
                swept(Beside::Between),
                swept(Beside::After),
                swept(Beside::Apart),
                tally.sweeps.len(),
                during.iter().sum::<usize>(),
                during.iter().filter(|&&count| count > 0).count(),
                gpu / ROUNDS as u64 / 1000,
            );
            assert_eq!(apart, 0, "{name}: {}: {kind:?}: a line apart", memory.what);
            if kind == Kind::TextureRead {
                assert_eq!(tally.lost, [0; 4], "{name}: {}: a read", memory.what);
            }
        }
        assert!(
            seen > 0,
            "{name}: {}: no sweep ran in the GPU's time",
            memory.what
        );
    }

    /// `Device::heap_texture_size_and_align`'s alignment of an image, of every kind asked, is a
    /// multiple of the device's `nonCoherentAtomSize`, so no image placed by it starts in a line
    /// of the buffer before it (the Iris Xe's own alignment of a 1D `R8Unorm` image is 1).
    #[test]
    fn every_device_starts_a_heap_s_image_on_a_line_of_its_own() {
        each_device(Label::LineBytesImage, |name, _, device| {
            let atom = device.core().atom;
            let kinds = [
                TextureType::Type1D,
                TextureType::Type2D,
                TextureType::Type3D,
            ];
            let formats = [
                PixelFormat::R8Unorm,
                PixelFormat::RGBA8Unorm,
                PixelFormat::RGBA32Float,
            ];
            for (kind, format) in kinds
                .iter()
                .flat_map(|k| formats.map(|format| (*k, format)))
            {
                let mut d = TextureDescriptor::new(kind, format, 9, 1);
                d.storage_mode = StorageMode::Private;
                d.usage = TextureUsage::SHADER_READ;
                let fit = (device.heap_texture_size_and_align(&d))
                    .unwrap_or_else(|error| panic!("{name}: {kind:?} {format:?}: {error}"));
                assert_eq!(fit.align % atom, 0, "{name}: {kind:?} {format:?}: {fit:?}");
            }
        });
    }

    /// Two resources of one Shared heap, placed one after the other by the heap's own answers,
    /// lie in no line together: 64 pairs of texture buffers of nine texels, `R32Uint`, each at the
    /// first multiple of `Device::heap_texture_size_and_align`'s alignment past the one before it.
    /// A blit writes the first of every pair, command buffer after command buffer, while a thread
    /// stores into the bytes of the second, and no byte the thread stored is put back.
    #[test]
    fn every_device_places_no_two_heap_resources_in_one_line() {
        each_device(Label::LineBytesHeap, |name, _, device| {
            const TEXELS: u32 = 9;
            let mut d =
                TextureDescriptor::new(TextureType::TextureBuffer, PixelFormat::R32Uint, TEXELS, 1);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: the size: {error}"));
            const LEN: u64 = 64 << 10;
            let block = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: LEN,
            };
            let count = 2 * TARGETS as u32;
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, count)).expect("a grant");
            let mut at = 0;
            let placed: Vec<(u64, Texture)> = (0..count)
                .map(|n| {
                    let place = at;
                    at = (at + fit.size).next_multiple_of(fit.align);
                    let texture = (device.new_heap_texture(&d, Some(first + n), heap, place))
                        .unwrap_or_else(|error| panic!("{name}: at {place}: {error}"));
                    (place, texture)
                })
                .collect();
            let source_block = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let source = (device.new_buffer(source_block.id, 0, 4096, Some(0))).expect("a buffer");
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: fit.size,
                bytes_per_image: 0,
            };
            let lines: Vec<(Beside, Vec<u64>)> = (placed.iter().skip(1).step_by(2))
                .map(|(at, _)| (Beside::After, (*at..at + fit.size).collect()))
                .collect();
            let base = block.contents.expect("Shared").as_ptr() as usize;
            let stop = AtomicBool::new(false);
            let (tally, times) = std::thread::scope(|scope| {
                let thread = scope.spawn(|| sweep(base, &lines, &stop));
                let times: Vec<(u64, u64)> = (0..16 * ROUNDS)
                    .map(|_| {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        starts_with_a_pass(&command_buffer, &color);
                        let mut encoder =
                            command_buffer.blit_command_encoder().expect("an encoder");
                        for (_, texture) in placed.iter().step_by(2) {
                            let place = TexturePlace::default();
                            let size = [TEXELS, 1, 1];
                            let result =
                                encoder.copy_from_buffer(&source, layout, size, texture, place);
                            done(name, result);
                        }
                        encoder.end_encoding();
                        run(name, &command_buffer);
                        (
                            command_buffer.gpu_start_time(),
                            command_buffer.gpu_end_time(),
                        )
                    })
                    .collect();
                stop.store(true, Ordering::Release);
                (thread.join().expect("the sweeping thread"), times)
            });
            let during: usize = (times.iter())
                .map(|&(start, end)| {
                    (tally.sweeps.iter())
                        .filter(|&&at| (start..end).contains(&at))
                        .count()
                })
                .sum();
            println!(
                "line_bytes: {name}: a heap's texture buffers of {} bytes at multiples of {}: {} \
                 bytes put back in {} sweeps, {during} in the GPU's time",
                fit.size,
                fit.align,
                tally.lost.iter().sum::<u64>(),
                tally.sweeps.len(),
            );
            assert!(during > 0, "{name}: no sweep ran in the GPU's time");
            assert_eq!(tally.lost, [0; 4], "{name}: a heap's neighbour put back");
        });
    }

    #[test]
    fn every_device_s_writes_and_the_cpus_bytes_in_their_lines() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::LineBytes, |name, _, device| {
            let state = |function: &str| {
                let function = library.function(function).expect("the function");
                let source = StageSource::Function(FunctionDescriptor::new(function));
                (device.new_compute_pipeline_state(
                    &ComputePipelineDescriptor::new(source),
                    crate::tests::no_constexpr_samplers,
                ))
                .unwrap_or_else(|error| panic!("{name}: a kernel: {error}"))
            };
            let mut next = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, next, 4096)).expect("a grant");
            let mut private = || {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    WIDTH,
                    HEIGHT,
                );
                d.storage_mode = StorageMode::Private;
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                next += 1;
                (device.new_texture(&d, Some(next - 1)))
                    .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
            };
            let source_block = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sources = Sources {
                bytes: (device.new_buffer(source_block.id, 0, 4096, None)).expect("a buffer"),
                texture: private(),
                sink: private(),
                invert: state("invert_texels"),
                scale: state("scale_and_offset"),
            };
            const LEN: u64 = 1 << 20;
            let shared = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let memory = Memory {
                what: "Shared",
                pointer: shared.contents.expect("Shared"),
                buffer: (device.new_buffer(shared.id, 0, LEN, None)).expect("a buffer"),
                _block: shared,
            };
            over(name, &device, &memory, &sources, &mut next);
            drop(memory);
            if let Some((_, alignment)) = device.core().imports.host {
                let (pointer, mapping) = host_memory(LEN, alignment);
                let (release, released) = releasing();
                // SAFETY: the memory is the test's, allocated until it frees it after the
                // import's release.
                let (block, _) = unsafe { device.import_host_memory(pointer, LEN, release) }
                    .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
                let memory = Memory {
                    what: "host memory",
                    pointer,
                    buffer: (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer"),
                    _block: block,
                };
                over(name, &device, &memory, &sources, &mut next);
                drop(memory);
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                free(mapping);
            } else {
                println!("line_bytes: {name}: imports no host memory");
            }
            #[cfg(target_os = "linux")]
            dma_buf(name, &device, &sources, &mut next, LEN);
        });
    }

    /// [`over`] a dma-buf of the test's pages, where the kernel and the device take one.
    #[cfg(target_os = "linux")]
    fn dma_buf(name: &str, device: &Device, sources: &Sources, next: &mut u32, len: u64) {
        use std::os::fd::AsRawFd;
        let Some((fd, memfd)) = crate::tests::import::on_device::dma_buf(len) else {
            println!("line_bytes: {name}: no /dev/udmabuf here");
            return;
        };
        let (release, released) = releasing();
        let block = match device.import_dma_buf((fd, len), len, release) {
            Ok((block, _)) => block,
            Err(error) => {
                println!("line_bytes: {name}: no dma-buf import: {error}");
                return;
            }
        };
        // SAFETY: a new shared mapping of the test's memfd.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                memfd.as_raw_fd(),
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED, "{name}: the pages' mapping");
        let memory = Memory {
            what: "a dma-buf",
            pointer: NonNull::new(base.cast()).expect("a mapping's address"),
            buffer: (device.new_buffer(block.id, 0, len, None)).expect("a buffer"),
            _block: block,
        };
        over(name, device, &memory, sources, next);
        drop(memory);
        wait_until(device, "the release", || released.load(Ordering::SeqCst));
        // SAFETY: the mapping above, which nothing uses any more.
        assert_eq!(unsafe { libc::munmap(base, len as usize) }, 0);
    }
}
