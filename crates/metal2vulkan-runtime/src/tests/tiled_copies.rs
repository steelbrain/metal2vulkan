//! Tiled textures over a buffer (`Buffer::new_tiled_texture`), under a device cfg, on every device
//! of the cfg's kind, held to Metal's answers as the conformance crate's probe
//! `linear_texture_pitches.m` records them on an Intel Mac.
//!
//! - An RGBA8Unorm texture over a Shared buffer, at the device's own pitch for its rows and one
//!   alignment past it (which no linear image takes), follows the buffer's bytes until its first
//!   use by the GPU, a blit that reads it: a CPU write after the make and before that use is read.
//!   From then on a CPU write to the buffer with no call is not seen, by the next command buffer
//!   or by ten more. `did_modify_data` takes the whole buffer
//!   again. `replace_region` of row 0 writes the row into the buffer and takes the whole buffer
//!   again, the CPU's earlier write included. Those are three copies (`Metrics::tiled_fills`,
//!   their bytes in `Metrics::tiled_fill_bytes`), none at the make, and no counted copy
//!   (`Metrics::over_copies`).
//! - A blit's fill of the buffer committed before the texture's first use, in a command buffer of
//!   its own, is in the first fill. A blit's write into the texture stays in its image: the
//!   buffer keeps its bytes, a later read holds the write, and `did_modify_data` takes the
//!   buffer's bytes over it.
//! - A first use in a command buffer whose first command waits on an event, committed, takes the
//!   bytes the CPU wrote with no call while it waited, before the signal: the take is when the use
//!   runs. After `did_modify_data`, a CPU write with no call before the next use is read too.
//! - The take goes ahead of the segment that holds the first use, after its waits, as the
//!   conformance crate's probe records Metal's on an Intel Mac's two GPUs: (a) a blit of B into
//!   the buffer, then the first use, in one command buffer, reads A, and so does a later one;
//!   (a') the same with an event signal between the two, which the probe has no row of;
//!   (b) a use encoded before a CPU write of C and `did_modify_data`, committed after them, reads
//!   C; (c) a blit of B, a wait, then the first use: the CPU sees B, writes C and signals, and the
//!   use reads C; (c') the wait first, then a blit of B, then the first use, the CPU writing C
//!   while it waits: the use reads C and the buffer holds B. A take staged ahead of the wait
//!   reads A or B in (c) and (c'): the CPU's write in (c') waits for a command buffer of another
//!   queue, committed after the use's, to run.
//! - A tiled texture of three levels has each level past the first a 2x2 mean of the level above,
//!   within 1, as Metal's (the same probe), made at the first use and again after
//!   `did_modify_data` from the buffer's new bytes; two takes of the first level's bytes.
//!   `get_bytes` of its second level reads the level the GPU made, not the buffer.
//! - Metal's levels past the first of a tiled texture of an integer format are the GPU's (the
//!   same probe's `tiledint` group: the 5300M picks each 2x2's bottom-right texel, the UHD 630
//!   takes its mean rounded half up); here, of `RGBA8Uint` and `R32Uint` textures of three levels,
//!   24 by 8, 25 by 9 and 16 by 2 texels over rows of 256 bytes, each texel of a level past the
//!   first is the bottom-right texel of the 2x2 above it, at the first use and after
//!   `did_modify_data`, level 0 the buffer's rows. Of
//!   `RGB9E5Float`, whose levels Metal leaves to the GPU too (zero on the 5300M, neither zero nor
//!   a mean on the UHD 630), every level past the first is zero at each take, a write into one
//!   between them included.
//! - A command buffer that keeps a tiled texture owing no fill, by a blit from it, costs the
//!   calling thread, with its commit, what one keeping a plain texture does, within a tenth (an
//!   instruction budget, `crate::tests::budget`), and takes no fill.
//! - Over a Private buffer, and over a Managed buffer with a device copy, the make is
//!   `Refusal::TiledTextureNotShared`, naming the buffer's storage mode, as Metal answers nil there
//!   (over a Managed buffer, on the AMD GPU). With unified memory a Managed buffer is its bytes,
//!   and the tiled texture is made over it, as the Intel GPU makes one, of the Managed storage
//!   mode, as the public form's is.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::tests::layouts::{submit_thread_global_barriers, Recording};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandBuffer, CommandQueue, Device, Error, IndexClass, MemoryClass,
        Metrics, PixelFormat, Refusal, Region, StorageMode, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    const TEXELS: usize = (ROW * HEIGHT as u64) as usize;
    /// The buffer's length: past the rows of the longest pitch tried, two of the largest linear
    /// alignment, 4,096 bytes.
    const LEN: u64 = 65_536;
    /// The first texture index the tests grant.
    const INDEX: u32 = 4096;

    fn whole() -> Region {
        Region {
            origin: [0; 3],
            size: [WIDTH, HEIGHT, 1],
        }
    }

    /// A tiled texture's descriptor: read by shaders, as a guest's tiled textures are sampled.
    fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ;
        d
    }

    /// Bytes of `seed` over the whole buffer.
    fn bytes(seed: u8) -> Vec<u8> {
        (0..LEN).map(|i| (i % 251) as u8 ^ seed).collect()
    }

    /// The buffer's bytes.
    fn held(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("host bytes");
        // SAFETY: the buffer's bytes, which no command writes while the test reads them.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }

    /// Writes `bytes` over the buffer's, with no call.
    fn write(buffer: &Buffer, bytes: &[u8]) {
        let contents = buffer.contents().expect("host bytes");
        // SAFETY: the buffer holds `bytes.len()` bytes, and no command reads them meanwhile.
        unsafe {
            contents
                .as_ptr()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
    }

    /// The texture's rows as they lie in `bytes`, `pitch` apart from the buffer's start, packed.
    fn rows(bytes: &[u8], pitch: u64) -> Vec<u8> {
        (0..u64::from(HEIGHT))
            .flat_map(|row| {
                let at = (row * pitch) as usize;
                bytes[at..at + ROW as usize].iter().copied()
            })
            .collect()
    }

    /// The texture's texels as the GPU reads them: a blit of the whole texture into `scratch`, a
    /// plain texture of its descriptor, in a command buffer alone in its submission, run to
    /// completion; then `scratch`'s image, read by the device.
    fn read(name: &str, queue: &CommandQueue, texture: &Texture, scratch: &Texture) -> Vec<u8> {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        blit(&command_buffer, texture, scratch);
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let mut texels = vec![0; TEXELS];
        (scratch.image_bytes(&mut texels, ROW, whole(), 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        texels
    }

    fn blit(command_buffer: &CommandBuffer, from: &Texture, to: &Texture) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let at = TexturePlace::default();
        (encoder.copy_from_texture(from, at, [WIDTH, HEIGHT, 1], to, at)).expect("a copy");
        encoder.end_encoding();
    }

    /// What the texels read hold, by the bytes each value was laid from: the name of the first
    /// value whose rows they are, else `none`.
    fn holds(texels: &[u8], pitch: u64, values: &[(&'static str, &[u8])]) -> &'static str {
        (values.iter())
            .find(|(_, bytes)| texels == rows(bytes, pitch).as_slice())
            .map_or("none", |&(what, _)| what)
    }

    /// The metrics a tiled texture's life moved, from `before` to `after`: its fills, their
    /// bytes, and the counted copies.
    fn moved(before: &Metrics, after: &Metrics) -> [u64; 3] {
        [
            after.tiled_fills - before.tiled_fills,
            after.tiled_fill_bytes - before.tiled_fill_bytes,
            after.over_copies - before.over_copies,
        ]
    }

    #[test]
    fn every_device_takes_a_tiled_texture_at_its_first_use_and_again_only_when_told() {
        each_device(Label::TiledCopies, |name, _, device| {
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let own = ROW.next_multiple_of(align);
            (device.grant_indices(IndexClass::Texture, INDEX, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut plain = descriptor();
            plain.usage = TextureUsage::RENDER_TARGET;
            plain.storage_mode = StorageMode::Shared;
            let scratch =
                (device.new_texture_for_views(&plain)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (a, b, c) = (bytes(0x11), bytes(0x22), bytes(0x33));
            let mut misses = Vec::new();
            let shapes = [("at the device's pitch", own), ("past it", own + align)];
            for (index, (what, pitch)) in (INDEX..).zip(shapes) {
                let cpu = (device.take_block(MemoryClass::Shared, LEN))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let buffer = (device.new_buffer(cpu.id, 0, LEN, None))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                write(&buffer, &a);
                let before = device.counters().metrics();
                let texture = (buffer.new_tiled_texture(&descriptor(), Some(index), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                let own_image = texture.copied_over().is_some();
                let values = [
                    ("A", a.as_slice()),
                    ("B", b.as_slice()),
                    ("C", c.as_slice()),
                ];
                let mut expect = |step: &str, texels: &[u8], value: &'static str| {
                    let held = holds(texels, pitch, &values);
                    if held != value {
                        misses.push(format!("{what}: {step}: holds {held}, Metal's {value}"));
                    }
                };

                // Before its first use the texture follows the buffer.
                write(&buffer, &b);
                expect(
                    "read 1, the first use",
                    &read(name, &queue, &texture, &scratch),
                    "B",
                );
                // From then on a CPU write with no call is not seen.
                write(&buffer, &c);
                for round in 0..11 {
                    let texels = read(name, &queue, &texture, &scratch);
                    expect(&format!("read {} after C", round + 2), &texels, "B");
                }
                // `didModifyData` takes the whole buffer again.
                (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                expect(
                    "read after did_modify_data",
                    &read(name, &queue, &texture, &scratch),
                    "C",
                );
                // `replaceRegion:` of row 0 writes the row into the buffer and takes the whole
                // buffer again.
                write(&buffer, &a);
                let d = vec![0x44; ROW as usize];
                let row = Region {
                    origin: [0; 3],
                    size: [WIDTH, 1, 1],
                };
                (texture.replace_region(row, 0, 0, d.as_slice().into(), ROW, 0))
                    .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                if held(&buffer)[..ROW as usize] != d[..] {
                    misses.push(format!("{what}: replace_region: row 0 not in the buffer"));
                }
                let mut laid = rows(&a, pitch);
                laid[..ROW as usize].copy_from_slice(&d);
                if read(name, &queue, &texture, &scratch) != laid {
                    misses.push(format!(
                        "{what}: read after replace_region: not row 0 of D over A, Metal's"
                    ));
                }
                let after = device.counters().metrics();
                let [fills, fill_bytes, over_copies] = moved(&before, &after);
                println!(
                    "tiled_copies: {name}: {what} (pitch {pitch}, the counted copy's image: \
                     {own_image}): {fills} fills of {fill_bytes} bytes, {over_copies} counted \
                     copies"
                );
                let three = (3, 3 * TEXELS as u64, 0);
                if (fills, fill_bytes, over_copies) != three {
                    misses.push(format!(
                        "{what}: {fills} fills of {fill_bytes} bytes and {over_copies} counted \
                         copies, where Metal's copies are three, of {} bytes, and none counted",
                        three.1
                    ));
                }
                drop((texture, buffer));
                (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((scratch, queue));
        });
    }

    /// Runs one command buffer that `record` fills, alone in its submission, to completion.
    fn run(name: &str, queue: &CommandQueue, record: impl FnOnce(&CommandBuffer)) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        record(&command_buffer);
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    #[test]
    fn every_device_keeps_a_tiled_textures_gpu_writes_from_its_buffer() {
        each_device(Label::TiledWrites, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, INDEX, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut plain = descriptor();
            plain.usage = TextureUsage::RENDER_TARGET;
            plain.storage_mode = StorageMode::Shared;
            let scratch =
                (device.new_texture_for_views(&plain)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let written =
                (device.new_texture_for_views(&plain)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let g = vec![0x47; TEXELS];
            (written.replace_region(whole(), 0, 0, g.as_slice().into(), ROW, 0))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let cpu = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (device.new_buffer(cpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let a = bytes(0x11);
            write(&buffer, &a);
            let before = device.counters().metrics();
            let texture = (buffer.new_tiled_texture(&descriptor(), Some(INDEX), 0, ROW))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            // A blit's fill of the buffer, in a command buffer of its own committed before the
            // first use, is in the first fill.
            run(name, &queue, |command_buffer| {
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&buffer, 0..LEN, 0x5A)).expect("a fill");
                encoder.end_encoding();
            });
            let filled = vec![0x5A; LEN as usize];
            let mut misses = Vec::new();
            if read(name, &queue, &texture, &scratch) != rows(&filled, ROW) {
                misses.push("the first use: not the blit's fill of the buffer, Metal's");
            }
            // A blit's write into the texture stays in its image.
            run(name, &queue, |command_buffer| {
                blit(command_buffer, &written, &texture)
            });
            if held(&buffer) != filled {
                misses.push("the blit's write into the texture reached the buffer, not Metal's");
            }
            if read(name, &queue, &texture, &scratch) != g {
                misses.push("a read after the blit's write: not the write, Metal's");
            }
            // `didModifyData` takes the buffer's bytes over the write.
            (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {e}"));
            if read(name, &queue, &texture, &scratch) != rows(&filled, ROW) {
                misses.push("a read after did_modify_data: not the buffer's bytes, Metal's");
            }
            let after = device.counters().metrics();
            let [fills, fill_bytes, over_copies] = moved(&before, &after);
            println!(
                "tiled_writes: {name}: {fills} fills of {fill_bytes} bytes, {over_copies} counted \
                 copies"
            );
            if (fills, over_copies) != (2, 0) {
                misses.push("not two fills and no counted copy, Metal's");
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((texture, buffer, written, scratch, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    #[test]
    fn every_device_takes_a_tiled_texture_as_its_first_use_runs() {
        let _recording = Recording::start();
        each_device(Label::TiledAtRun, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, INDEX, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut plain = descriptor();
            plain.usage = TextureUsage::RENDER_TARGET;
            plain.storage_mode = StorageMode::Shared;
            let scratch =
                (device.new_texture_for_views(&plain)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let cpu = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (device.new_buffer(cpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (a, b, c) = (bytes(0x11), bytes(0x22), bytes(0x33));
            write(&buffer, &a);
            let before = device.counters().metrics();
            let texture = (buffer.new_tiled_texture(&descriptor(), Some(INDEX), 0, ROW))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let values = [
                ("A", a.as_slice()),
                ("B", b.as_slice()),
                ("C", c.as_slice()),
            ];
            let mut misses = Vec::new();
            // The first use is a command buffer whose first command waits on an event, committed;
            // the CPU writes B with no call while it waits, then signals.
            let event = device.new_shared_event().expect("a shared event");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            blit(&command_buffer, &texture, &scratch);
            command_buffer.commit().expect("a commit");
            std::thread::sleep(std::time::Duration::from_millis(50));
            write(&buffer, &b);
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let mut texels = vec![0; TEXELS];
            (scratch.image_bytes(&mut texels, ROW, whole(), 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let held = holds(&texels, ROW, &values);
            if held != "B" {
                misses.push(format!(
                    "the first use, run after the CPU's write: holds {held}, Metal's B"
                ));
            }
            // After `didModifyData`, a CPU write with no call before the next use is read.
            (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {e}"));
            write(&buffer, &c);
            let handle = device.core().device.handle();
            let globals = submit_thread_global_barriers(handle);
            run(name, &queue, |command_buffer| {
                blit(command_buffer, &texture, &scratch);
            });
            // The take leads its segment, behind the end barriers of what came before it. Counted
            // ahead of the readback of `scratch`, whose upload ends on a global barrier.
            assert_eq!(
                submit_thread_global_barriers(handle) - globals,
                0,
                "{name}: the take's global memory barriers"
            );
            (scratch.image_bytes(&mut texels, ROW, whole(), 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let held = holds(&texels, ROW, &values);
            if held != "C" {
                misses.push(format!(
                    "the use after did_modify_data and a later write: holds {held}, Metal's C"
                ));
            }
            let after = device.counters().metrics();
            let [fills, fill_bytes, over_copies] = moved(&before, &after);
            println!(
                "tiled_at_run: {name}: {fills} fills of {fill_bytes} bytes, {over_copies} counted \
                 copies"
            );
            if (fills, over_copies) != (2, 0) {
                misses.push(format!(
                    "{fills} fills and {over_copies} counted copies, where Metal's copies are two \
                     and none counted"
                ));
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((texture, buffer, scratch, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Level `level` of `texture` as the GPU reads it: a blit of the level into a plain texture of
    /// its size, in a command buffer alone in its submission, run to completion, then that
    /// texture's image, read by the device. `width` and `height` are the first level's.
    fn read_level(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        level: u32,
    ) -> Vec<u8> {
        let [width, height] = [WIDTH, HEIGHT].map(|e| (e >> level).max(1));
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, height);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        let scratch = (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
        run(name, queue, |command_buffer| {
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let from = TexturePlace {
                level,
                ..TexturePlace::default()
            };
            let size = [width, height, 1];
            (encoder.copy_from_texture(texture, from, size, &scratch, TexturePlace::default()))
                .expect("a copy");
            encoder.end_encoding();
        });
        let mut texels = vec![0; (width * height * 4) as usize];
        let region = Region {
            origin: [0; 3],
            size: [width, height, 1],
        };
        (scratch.image_bytes(&mut texels, u64::from(width) * 4, region, 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        texels
    }

    /// The level below `above`, `width` texels wide: each texel's channel the mean of the four
    /// above it, which Metal's tiled texture holds within 1.
    fn halved(above: &[u8], width: u32) -> Vec<u8> {
        let (width, row) = (width as usize, width as usize * 4);
        let height = above.len() / row;
        let [half_width, half_height] = [width, height].map(|e| (e / 2).max(1));
        let mut below = Vec::with_capacity(half_width * half_height * 4);
        for y in 0..half_height {
            for x in 0..half_width {
                for channel in 0..4 {
                    let at = |dx: usize, dy: usize| {
                        let (cx, cy) = ((2 * x + dx).min(width - 1), (2 * y + dy).min(height - 1));
                        u32::from(above[cy * row + cx * 4 + channel])
                    };
                    let sum = at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1);
                    below.push(((sum + 2) / 4) as u8);
                }
            }
        }
        below
    }

    #[test]
    fn every_device_makes_a_tiled_textures_levels_past_the_first_at_each_take() {
        each_device(Label::TiledLevels, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, INDEX, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let cpu = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (device.new_buffer(cpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (a, c) = (bytes(0x11), bytes(0x33));
            write(&buffer, &a);
            let mut d = descriptor();
            d.mipmap_level_count = 3;
            let before = device.counters().metrics();
            let texture = (buffer.new_tiled_texture(&d, Some(INDEX), 0, ROW))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut misses = Vec::new();
            // Each level past the first is a 2x2 mean of the one above, within 1, at the first
            // use and again after `didModifyData` takes the buffer's new bytes.
            let takes = [
                ("the first use", &a, false),
                ("after did_modify_data", &c, true),
            ];
            for (take, value, told) in takes {
                if told {
                    write(&buffer, value);
                    (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {e}"));
                }
                let levels: Vec<Vec<u8>> = (0..3)
                    .map(|level| read_level(name, &device, &queue, &texture, level))
                    .collect();
                if levels[0] != rows(value, ROW) {
                    misses.push(format!("{take}: level 0 is not the buffer's rows"));
                }
                // `getBytes` of a level past the first reads the image's level, not the buffer.
                let [width, height] = [WIDTH / 2, HEIGHT / 2];
                let mut got = vec![0; (width * height * 4) as usize];
                let region = Region {
                    origin: [0; 3],
                    size: [width, height, 1],
                };
                (texture.get_bytes(&mut got, u64::from(width) * 4, 0, region, 1, 0))
                    .unwrap_or_else(|e| panic!("{name}: {take}: {e}"));
                if got != levels[1] {
                    misses.push(format!("{take}: get_bytes of level 1 is not the level"));
                }
                for level in 1..3_usize {
                    let width = (WIDTH >> (level - 1)).max(1);
                    let want = halved(&levels[level - 1], width);
                    let got = &levels[level];
                    let off = (want.iter().zip(got))
                        .map(|(w, g)| w.abs_diff(*g))
                        .max()
                        .unwrap_or(u8::MAX);
                    if want.len() != got.len() || off > 1 {
                        misses.push(format!(
                            "{take}: level {level} is {off} off the 2x2 mean of the level above, \
                             where Metal's is within 1"
                        ));
                    }
                }
            }
            let after = device.counters().metrics();
            let [fills, fill_bytes, over_copies] = moved(&before, &after);
            println!(
                "tiled_levels: {name}: {fills} fills of {fill_bytes} bytes, {over_copies} counted \
                 copies"
            );
            if (fills, fill_bytes, over_copies) != (2, 2 * TEXELS as u64, 0) {
                misses.push(format!(
                    "{fills} fills of {fill_bytes} bytes and {over_copies} counted copies, where \
                     the takes are two of the first level's {TEXELS} bytes each, none counted"
                ));
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((texture, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// The width and height of `level` of a texture of `size`.
    fn level_size(size: [u32; 2], level: u32) -> [u32; 2] {
        size.map(|e| (e >> level).max(1))
    }

    /// The packed bytes of `level`'s texels of a texture of `size`, four a texel.
    fn level_len(size: [u32; 2], level: u32) -> usize {
        let [width, height] = level_size(size, level);
        (width * height * 4) as usize
    }

    /// Every level of `texture`, of `size` and `levels` levels, as the GPU reads it: a blit of each
    /// level into `out`, a Shared buffer, packed one after the other, the blits in one command
    /// buffer alone in its submission, run to completion; then the buffer's bytes. Any format of
    /// four bytes a texel reads as the words it stores.
    fn levels_of(
        name: &str,
        queue: &CommandQueue,
        texture: &Texture,
        size: [u32; 2],
        levels: u32,
        out: &Buffer,
    ) -> Vec<Vec<u8>> {
        run(name, queue, |command_buffer| {
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let mut offset = 0;
            for level in 0..levels {
                let [width, height] = level_size(size, level);
                let layout = BufferLayout {
                    offset,
                    bytes_per_row: u64::from(width) * 4,
                    bytes_per_image: 0,
                };
                let from = TexturePlace {
                    level,
                    ..TexturePlace::default()
                };
                (encoder.copy_from_texture_to_buffer(
                    texture,
                    from,
                    [width, height, 1],
                    out,
                    layout,
                ))
                .expect("a copy");
                offset += level_len(size, level) as u64;
            }
            encoder.end_encoding();
        });
        let bytes = held(out);
        let mut at = 0;
        (0..levels)
            .map(|level| {
                let level = bytes[at..at + level_len(size, level)].to_vec();
                at += level.len();
                level
            })
            .collect()
    }

    /// Which texel of the 2x2 of `above` (packed rows of a level of `size`) under each texel of
    /// `below` the texel is, word for word: the texels that are the top-left, top-right,
    /// bottom-left and bottom-right one, and those that are none of the four. Along a dimension
    /// of one texel, the 2x2's two corners there are that texel.
    fn picks(above: &[u8], size: [u32; 2], below: &[u8]) -> ([usize; 4], usize) {
        let [width, height] = size.map(|e| e as usize);
        let half = (width / 2).max(1);
        let words = above.as_chunks::<4>().0;
        let (mut picked, mut none) = ([0; 4], 0);
        for (i, texel) in below.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i % half, i / half);
            let at = |k: usize| {
                let column = (2 * x + k % 2).min(width - 1);
                let row = (2 * y + k / 2).min(height - 1);
                row * width + column
            };
            let corner = (0..4).rev().find(|&k| words[at(k)] == *texel);
            match corner {
                Some(k) => picked[k] += 1,
                None => none += 1,
            }
        }
        (picked, none)
    }

    #[test]
    fn every_device_makes_the_levels_metal_leaves_to_the_gpu_at_each_take() {
        each_device(Label::TiledGpuLevels, |name, _, device| {
            const FORMATS: [PixelFormat; 3] = [
                PixelFormat::RGBA8Uint,
                PixelFormat::R32Uint,
                PixelFormat::RGB9E5Float,
            ];
            // A width that is no power of two, odd sizes, and a level one texel high made from one
            // of one; rows of 256 bytes, the Intel Mac's linear alignment.
            const SIZES: [[u32; 2]; 3] = [[24, 8], [25, 9], [16, 2]];
            const PITCH: u64 = 256;
            let indices = (FORMATS.len() * SIZES.len()) as u32;
            (device.grant_indices(IndexClass::Texture, INDEX, indices))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let cpu = (device.take_block(MemoryClass::Shared, 2 * LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (device.new_buffer(cpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let out = (device.new_buffer(cpu.id, LEN, LEN, None))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut misses = Vec::new();
            let shapes = SIZES
                .iter()
                .flat_map(|&size| FORMATS.map(|format| (size, format)));
            for (index, (size, pixel_format)) in (INDEX..).zip(shapes) {
                let [width, height] = size;
                let shape = format!("{pixel_format:?} {width}x{height}");
                write(&buffer, &bytes(0x11));
                let mut d = descriptor();
                (d.pixel_format, d.width, d.height) = (pixel_format, width, height);
                d.mipmap_level_count = 3;
                let texture = match buffer.new_tiled_texture(&d, Some(index), 0, PITCH) {
                    Ok(texture) => texture,
                    Err(error) => {
                        misses.push(format!("{shape}: {error}, where Metal makes it"));
                        continue;
                    }
                };
                let zeroed = pixel_format == PixelFormat::RGB9E5Float;
                for (take, seed, told) in [
                    ("the first use", 0x22, false),
                    ("after did_modify_data", 0x33, true),
                ] {
                    if told {
                        // A write into level 1 between the takes, which the next take makes over.
                        write(&out, &[0xa5; LEN as usize]);
                        run(name, &queue, |command_buffer| {
                            let mut encoder =
                                command_buffer.blit_command_encoder().expect("an encoder");
                            let [width, height] = level_size(size, 1);
                            let layout = BufferLayout {
                                offset: 0,
                                bytes_per_row: u64::from(width) * 4,
                                bytes_per_image: 0,
                            };
                            let to = TexturePlace {
                                level: 1,
                                ..TexturePlace::default()
                            };
                            let size = [width, height, 1];
                            (encoder.copy_from_buffer(&out, layout, size, &texture, to))
                                .expect("a copy");
                            encoder.end_encoding();
                        });
                    }
                    let value = bytes(seed);
                    write(&buffer, &value);
                    if told {
                        (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {e}"));
                    }
                    let levels = levels_of(name, &queue, &texture, size, 3, &out);
                    let rows: Vec<u8> = (0..u64::from(height))
                        .flat_map(|row| {
                            let at = (row * PITCH) as usize;
                            value[at..at + width as usize * 4].iter().copied()
                        })
                        .collect();
                    if levels[0] != rows {
                        misses.push(format!("{shape}, {take}: level 0 is not the rows"));
                    }
                    for level in 1..3_u32 {
                        let got = &levels[level as usize];
                        if zeroed {
                            if got.iter().any(|&b| b != 0) {
                                misses.push(format!("{shape}, {take}: level {level} is not zero"));
                            }
                            continue;
                        }
                        let above = &levels[level as usize - 1];
                        let [above_width, above_height] = level_size(size, level - 1);
                        let (picked, none) = picks(above, [above_width, above_height], got);
                        println!(
                            "tiled_gpu_levels: {name}: {shape}, {take}, level {level}: top-left, \
                             top-right, bottom-left and bottom-right picks {picked:?}, {none} none \
                             of the four"
                        );
                        let texels = got.len() / 4;
                        if picked != [0, 0, 0, texels] {
                            misses.push(format!(
                                "{shape}, {take}: level {level} is not the bottom-right texel of \
                                 each 2x2 above it: {picked:?}, {none} none of the four"
                            ));
                        }
                    }
                }
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((buffer, out, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Encodes a blit that fills `buffer` whole with `value`.
    fn fill(command_buffer: &CommandBuffer, buffer: &Buffer, value: u8) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(buffer, 0..LEN, value)).expect("a fill");
        encoder.end_encoding();
    }

    /// Whether the CPU sees `buffer` filled whole with `value` within ten seconds: a command
    /// submitted earlier wrote it.
    fn seen(buffer: &Buffer, value: u8) -> bool {
        let contents = buffer.contents().expect("host bytes");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let bytes = contents.as_ptr();
        loop {
            let whole = (0..LEN as usize).all(|at| {
                // SAFETY: a byte of the buffer's, read volatile, as a command may write it.
                unsafe { bytes.add(at).read_volatile() == value }
            });
            if whole {
                return true;
            }
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn every_device_takes_a_tiled_texture_ahead_of_its_segment_after_its_waits() {
        each_device(Label::TiledSegments, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, INDEX, 5))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut plain = descriptor();
            plain.usage = TextureUsage::RENDER_TARGET;
            plain.storage_mode = StorageMode::Shared;
            let scratch =
                (device.new_texture_for_views(&plain)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (a, c) = (bytes(0x11), bytes(0x33));
            let b = vec![0x5A; LEN as usize];
            let values = [
                ("A", a.as_slice()),
                ("B", b.as_slice()),
                ("C", c.as_slice()),
            ];
            let event = device.new_shared_event().expect("a shared event");
            let other = device.new_command_queue(4).expect("a queue");
            let marks = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mark = (device.new_buffer(marks.id, 0, LEN, None))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut misses = Vec::new();
            let before = device.counters().metrics();
            let mut texels = vec![0; TEXELS];
            let scratch_holds = |texels: &mut [u8]| {
                (scratch.image_bytes(texels, ROW, whole(), 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                holds(texels, ROW, &values)
            };
            // Each row: a tiled texture over a buffer of A of its own, made, then its row.
            for (row, index) in ["a", "a'", "b", "c", "c'"].into_iter().zip(INDEX..) {
                let cpu = (device.take_block(MemoryClass::Shared, LEN))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let buffer = (device.new_buffer(cpu.id, 0, LEN, None))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                write(&buffer, &a);
                let texture = (buffer.new_tiled_texture(&descriptor(), Some(index), 0, ROW))
                    .unwrap_or_else(|e| panic!("{name}: {row}: {e}"));
                let mut expect = |step: &str, held: &str, value: &str| {
                    if held != value {
                        misses.push(format!("({row}) {step}: holds {held}, Metal's {value}"));
                    }
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                match row {
                    // A blit of B into the buffer, then the first use, in one command buffer: the
                    // take goes ahead of the blit.
                    "a" => {
                        fill(&command_buffer, &buffer, 0x5A);
                        blit(&command_buffer, &texture, &scratch);
                        command_buffer.commit().expect("a commit");
                    }
                    // A signal between the blit and the first use: the take still goes ahead of
                    // the blit, as a signal is no wait.
                    "a'" => {
                        let passed = device.new_event().expect("an event");
                        fill(&command_buffer, &buffer, 0x5A);
                        (command_buffer.encode_signal_event(&passed, 1)).expect("a signal");
                        blit(&command_buffer, &texture, &scratch);
                        command_buffer.commit().expect("a commit");
                    }
                    // A use encoded after the first, before the CPU's write of C and
                    // `didModifyData`, committed after them: Metal goes by the commit.
                    "b" => {
                        let first = read(name, &queue, &texture, &scratch);
                        expect("the first use", holds(&first, ROW, &values), "A");
                        blit(&command_buffer, &texture, &scratch);
                        write(&buffer, &c);
                        (texture.did_modify_data()).unwrap_or_else(|e| panic!("{name}: {e}"));
                        command_buffer.commit().expect("a commit");
                    }
                    // A blit of B, then a wait, then the first use, in one command buffer: the
                    // CPU sees B before the signal, then writes C and signals. A take staged
                    // ahead of the wait reads A or B.
                    "c" => {
                        fill(&command_buffer, &buffer, 0x5A);
                        (command_buffer.encode_wait_for_event(event.as_event(), 1))
                            .expect("a wait");
                        blit(&command_buffer, &texture, &scratch);
                        command_buffer.commit().expect("a commit");
                        let blitted = if seen(&buffer, 0x5A) { "B" } else { "none" };
                        expect("the buffer before the signal", blitted, "B");
                        write(&buffer, &c);
                        event.set_signaled_value(1);
                    }
                    // The wait first, then a blit of B, then the first use: the CPU writes C
                    // while it waits, then signals. The take goes ahead of the blit and after
                    // the wait; one staged ahead of the wait reads A. The CPU writes C only once
                    // a command buffer of another queue, committed after this one, ran: a take
                    // submitted at or after the commit and ahead of it ran too.
                    _ => {
                        (command_buffer.encode_wait_for_event(event.as_event(), 2))
                            .expect("a wait");
                        fill(&command_buffer, &buffer, 0x5A);
                        blit(&command_buffer, &texture, &scratch);
                        command_buffer.commit().expect("a commit");
                        run(name, &other, |marker| fill(marker, &mark, 0x77));
                        write(&buffer, &c);
                        event.set_signaled_value(2);
                    }
                }
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {row}");
                let (first, later) = match row {
                    "a" | "a'" => ("A", "A"),
                    _ => ("C", "C"),
                };
                expect("the use", scratch_holds(&mut texels), first);
                let again = holds(&read(name, &queue, &texture, &scratch), ROW, &values);
                expect("a later command buffer", again, later);
                let buffer_holds = holds(&rows(&held(&buffer), ROW), ROW, &values);
                let kept = match row {
                    "a" | "a'" | "c'" => "B",
                    _ => "C",
                };
                expect("the buffer after", buffer_holds, kept);
                drop((texture, buffer));
                (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            let after = device.counters().metrics();
            let [fills, fill_bytes, over_copies] = moved(&before, &after);
            println!(
                "tiled_segments: {name}: {fills} fills of {fill_bytes} bytes, {over_copies} \
                 counted copies"
            );
            // One fill a row, and a second at (b)'s commit after `didModifyData`.
            if (fills, over_copies) != (6, 0) {
                misses.push(format!(
                    "{fills} fills and {over_copies} counted copies, where Metal's copies are \
                     six and none counted"
                ));
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((scratch, queue, other, mark));
            (device.release_block(marks)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// User-space instructions of command buffers that each keep one texture, by a blit from it,
    /// with their commits: keeping a tiled texture that owes no fill, against keeping a plain
    /// Shared texture of its descriptor, within a tenth, the least of four alternating rounds of
    /// each. The submit thread's take of what each noted texture owes is not in the count, which is
    /// the calling thread's: no budget of the runtime's tests counts the submit thread. Printed,
    /// and held, in an optimised build where the kernel offers the counter (Linux;
    /// `crate::tests::budget`).
    #[test]
    fn every_device_keeps_a_tiled_texture_owing_nothing_at_no_cost() {
        const ROUNDS: usize = 4;
        const BUFFERS: usize = 64;
        let test = Label::TiledKeptInstructions;
        each_device(test, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            (device.grant_indices(IndexClass::Texture, INDEX, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(256).expect("a queue");
            let mut shared = descriptor();
            shared.storage_mode = StorageMode::Shared;
            let mut target = shared;
            target.usage = TextureUsage::RENDER_TARGET;
            let scratch =
                (device.new_texture_for_views(&target)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let plain =
                (device.new_texture_for_views(&shared)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let cpu = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (device.new_buffer(cpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            write(&buffer, &bytes(0x11));
            let tiled = (buffer.new_tiled_texture(&descriptor(), Some(INDEX), 0, ROW))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            // Its first use takes its fill: from here it owes none.
            read(name, &queue, &tiled, &scratch);
            let before = device.counters().metrics();
            let mut least = [u64::MAX; 2];
            for _ in 0..ROUNDS {
                for (arm, texture) in [&plain, &tiled].into_iter().enumerate() {
                    let (committed, count) = (counter.measure(|| {
                        (0..BUFFERS)
                            .map(|_| {
                                let command_buffer =
                                    queue.command_buffer().expect("a command buffer");
                                blit(&command_buffer, texture, &scratch);
                                command_buffer.commit().expect("a commit");
                                command_buffer
                            })
                            .collect::<Vec<_>>()
                    }))
                    .expect("a count");
                    for command_buffer in &committed {
                        finished(name, command_buffer);
                    }
                    drop(committed);
                    least[arm] = least[arm].min(count / BUFFERS as u64);
                }
            }
            let after = device.counters().metrics();
            let [fills, ..] = moved(&before, &after);
            let [kept_plain, kept_tiled] = least;
            println!(
                "tiled_kept_instructions: {name}: user-space instructions a command buffer that \
                 keeps one texture, by a blit, and its commit: {kept_plain} keeping a plain \
                 texture, {kept_tiled} keeping a tiled texture that owes no fill; {fills} fills"
            );
            crate::tests::budget::measured(test.name(), name);
            assert_eq!(
                fills, 0,
                "{name}: a tiled texture owing nothing took a fill"
            );
            assert!(
                kept_tiled * 10 <= kept_plain * 11,
                "{name}: a command buffer keeping a tiled texture that owes no fill: \
                 {kept_tiled} instructions against {kept_plain} keeping a plain texture"
            );
            drop((tiled, buffer, plain, scratch, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Makes a tiled texture over `buffer`, `what`, whose storage mode is `mode`: a miss where it
    /// is not refused as Metal answers nil there.
    fn refused(
        name: &str,
        what: &str,
        buffer: &Buffer,
        mode: StorageMode,
        misses: &mut Vec<String>,
    ) {
        match buffer.new_tiled_texture(&descriptor(), Some(INDEX), 0, ROW) {
            Err(Error::Refused(Refusal::TiledTextureNotShared { storage_mode })) => {
                assert_eq!(storage_mode, mode, "{name}: {what}")
            }
            Err(error) => panic!("{name}: {what}: {error}"),
            Ok(_) => misses.push(format!("{what}: made, where Metal answers nil")),
        }
    }

    #[test]
    fn every_device_refuses_a_tiled_texture_over_a_buffer_not_shared() {
        each_device(Label::TiledNotShared, |name, _, device: Device| {
            (device.grant_indices(IndexClass::Texture, INDEX, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut misses = Vec::new();
            let gpu = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let private =
                (device.new_buffer(gpu.id, 0, LEN, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
            refused(
                name,
                "a Private buffer",
                &private,
                StorageMode::Private,
                &mut misses,
            );
            let cpu = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let managed =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, LEN))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            // With unified memory a Managed buffer is its bytes, as a Shared buffer is, and Metal
            // makes the tiled texture over it (the UHD 630), of the buffer's storage mode, as it
            // makes the public form's.
            match device.has_unified_memory() {
                false => refused(
                    name,
                    "a Managed buffer",
                    &managed,
                    StorageMode::Managed,
                    &mut misses,
                ),
                true => {
                    let tiled = managed.new_tiled_texture(&descriptor(), Some(INDEX), 0, ROW);
                    let public = managed.new_texture(&descriptor(), Some(INDEX + 1), 0, ROW);
                    for (form, made) in [("tiled", tiled), ("public", public)] {
                        match made.map(|texture| texture.descriptor().storage_mode) {
                            Ok(StorageMode::Managed) => {}
                            Ok(mode) => misses.push(format!(
                                "the {form} form over a Managed buffer with unified memory: \
                                 {mode:?}, where Metal's is Managed"
                            )),
                            Err(error) => misses.push(format!(
                                "the {form} form over a Managed buffer with unified memory: \
                                 {error}, where Metal makes one"
                            )),
                        }
                    }
                }
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            drop((private, managed));
            (device.release_block(gpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }
}
