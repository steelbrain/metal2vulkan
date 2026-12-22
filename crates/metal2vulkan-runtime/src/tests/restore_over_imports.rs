//! The whole order of a restore on a device whose imports come back at a new address, on every
//! Linux device of the cfg's kind with capture and replay (ANV's among them, which replays no
//! import): a pool block taken again at its address, dma-bufs imported anew at another address over
//! new pages of the same bytes, and three textures made again at their old indices of the
//! consumer's grant: one over an import of one dma-buf, in place where the device takes its linear
//! image; one over an import of two dma-bufs, an image of its own with counted copies, or, on a
//! device that imports no two as one (ANV), over one dma-buf whose end its last row's pitch passes,
//! copied too; and one of the device's own, whose contents are given back
//! ([`Texture::import_contents`]). The textures' resource IDs are the same, and a kernel that
//! follows an address kept in the pool block to IDs kept there reads each texture's texel through
//! the block's bytes as they were saved. Every texel of each is what the first device's commands
//! wrote, and commands write through the new imports into the new pages.
//!
//! The restore runs on a second device of the same process, and in a new process.
//!
//! `llvm-as` assembles the kernel's library; without it the tests are skipped, visibly. So is each
//! device it covers nothing on, by a `SKIPPED` line that says why: no capture and replay, no import
//! of a dma-buf of host pages, or a host without `/dev/udmabuf`. Its last line counts the devices
//! it covered, with what each covered: how the two textures over imports were made.

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::argument_tier::on_device::{library, state};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::run;
    use crate::tests::import::on_device::{memfd, udmabuf};
    use crate::{
        Block, BlockCaptureInfo, Buffer, BufferLayout, Device, DeviceOptions, DispatchType, Error,
        Gauges, IndexClass, Library, Limit, MemoryClass, OverCause, PhysicalDevice, PixelFormat,
        Resource, ResourceUsage, StorageMode, Texture, TextureContentsInfo, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::time::Duration;

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 8;
    const ROW: u64 = WIDTH as u64 * 4;
    /// The bytes of a texture's texels, rows packed.
    const TEXELS: u64 = ROW * HEIGHT as u64;
    const NAMES: [&str; 3] = ["over one dma-buf", "over an import, copied", "of its own"];
    /// The places in the pool block: the table's address of the IDs, the IDs, the kernel's
    /// output, and a copy's rows.
    const IDS: u64 = 256;
    const OUT: u64 = 512;
    const ROWS: u64 = 4096;
    const BLOCK: u64 = 65_536;

    /// The texels of texture `index` in `round`, rows packed.
    fn texels(index: usize, round: u8) -> Vec<u8> {
        (0..TEXELS)
            .map(|at| (at as u8).wrapping_mul(13) ^ (at >> 8) as u8 ^ (index as u8 * 71 + round))
            .collect()
    }

    /// An import of `cuts` dma-bufs of one length over new pages holding `bytes`, and the pages;
    /// why not, where the host or the device takes none.
    fn import(
        name: &str,
        device: &Device,
        bytes: &[u8],
        cuts: u64,
    ) -> Result<(Block, File), String> {
        let len = bytes.len() as u64;
        let memfd = memfd(len);
        let cut = len / cuts;
        let chunks = (0..cuts)
            .map(|at| udmabuf(&memfd, at * cut, cut).map(|fd| (fd, cut)))
            .collect::<Option<Vec<_>>>();
        let Some(mut chunks) = chunks else {
            return Err("no /dev/udmabuf here".into());
        };
        let file = File::from(memfd);
        file.write_all_at(bytes, 0).expect("the host's bytes");
        let made = match cuts {
            1 => device.import_dma_buf(chunks.remove(0), len, None),
            _ => device.import_dma_bufs(chunks, len, None),
        };
        match made {
            Ok((block, _)) => Ok((block, file)),
            Err(Error::Limit(
                refused @ (Limit::ImportType { .. }
                | Limit::ImportCoherence { .. }
                | Limit::NoImport { .. }),
            )) => Err(format!("no dma-buf of host pages: {refused}")),
            Err(error) => panic!("{name}: an import: {error}"),
        }
    }

    /// The `len` bytes at `at` of a Shared buffer.
    fn get(buffer: &Buffer, at: u64, len: u64) -> Vec<u8> {
        assert!(at + len <= buffer.length());
        let contents = buffer.contents().expect("Shared").as_ptr();
        // SAFETY: the range lies in the buffer, which no pending command uses now.
        unsafe { std::slice::from_raw_parts(contents.add(at as usize), len as usize) }.to_vec()
    }

    /// Writes `bytes` at `at` of a Shared buffer.
    fn put(buffer: &Buffer, at: u64, bytes: &[u8]) {
        assert!(at + bytes.len() as u64 <= buffer.length());
        let contents = buffer.contents().expect("Shared").as_ptr();
        // SAFETY: the range lies in the buffer, which no pending command uses now.
        unsafe {
            (contents.add(at as usize)).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
    }

    /// Where a texture over an import lies: the import's bytes and dma-bufs, and the texture's
    /// place in them and pitch.
    struct Place {
        len: u64,
        cuts: u64,
        offset: u64,
        pitch: u64,
    }

    /// The two textures' places on `device`: the first over one dma-buf, its rows whole; the
    /// second's rows cross from one dma-buf of its import into the next, or, on a device that
    /// takes one dma-buf an import alone, its last row ends with the import, whose end its pitch
    /// passes.
    fn places(name: &str, device: &Device) -> [Place; 2] {
        let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = ROW.next_multiple_of(answer);
        let len = (2 * pitch * u64::from(HEIGHT)).next_multiple_of(4096);
        let one = Place {
            len,
            cuts: 1,
            offset: 0,
            pitch,
        };
        let copied = match device.dma_buf_granule() {
            Some(granule) => {
                let half = (4 * pitch).next_multiple_of(granule);
                Place {
                    len: 2 * half,
                    cuts: 2,
                    offset: half - 4 * pitch,
                    pitch,
                }
            }
            None => Place {
                len,
                cuts: 1,
                offset: len - (2 * pitch * u64::from(HEIGHT - 1) + ROW),
                pitch: 2 * pitch,
            },
        };
        [one, copied]
    }

    /// One device's objects.
    struct Made {
        pool: Block,
        imports: [(Block, File); 2],
        textures: [Texture; 3],
        /// Why each texture over an import is copied, `None` in place.
        causes: [Option<OverCause>; 2],
        kept: Buffer,
        device: Device,
    }

    /// The textures and what they lie over on `device`, whose pool block is `pool`: the imports
    /// over new pages of `bytes`, and each texture at its index from `first` of a grant.
    fn made(
        name: &str,
        device: Device,
        pool: Block,
        places: &[Place; 2],
        bytes: [&[u8]; 2],
    ) -> Result<Made, String> {
        let ok = |what: &str, error: Error| -> ! { panic!("{name}: {what}: {error}") };
        let first = IndexClass::Texture.range().start + 40;
        (device.grant_indices(IndexClass::Texture, first, 3))
            .unwrap_or_else(|error| ok("a grant", error));
        let imports = [
            import(name, &device, bytes[0], places[0].cuts)?,
            import(name, &device, bytes[1], places[1].cuts)?,
        ];
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let over = |at: usize| {
            let place = &places[at];
            let whole = (device.new_buffer(imports[at].0.id, 0, place.len, None))
                .unwrap_or_else(|error| ok("a buffer over an import", error));
            let cause = (whole.texture_copy_cause(&d, place.offset, place.pitch))
                .unwrap_or_else(|error| ok(NAMES[at], error));
            assert!(at == 0 || cause.is_some(), "{name}: {} in place", NAMES[at]);
            let texture =
                (whole.new_texture(&d, Some(first + at as u32), place.offset, place.pitch))
                    .unwrap_or_else(|error| ok(NAMES[at], error));
            (texture, cause)
        };
        let ((one, first_cause), (two, second_cause)) = (over(0), over(1));
        let mut own = d;
        own.storage_mode = StorageMode::Private;
        let own =
            (device.new_texture(&own, Some(first + 2))).unwrap_or_else(|error| ok(NAMES[2], error));
        let kept = (device.new_buffer(pool.id, 0, BLOCK, None))
            .unwrap_or_else(|error| ok("the pool block's buffer", error));
        Ok(Made {
            pool,
            imports,
            textures: [one, two, own],
            causes: [first_cause, second_cause],
            kept,
            device,
        })
    }

    impl Made {
        /// Copies `round`'s texels into the first `count` textures.
        fn write(&self, name: &str, count: usize, round: u8) {
            let queue = self.device.new_command_queue(1).expect("a queue");
            for (index, texture) in self.textures.iter().enumerate().take(count) {
                put(&self.kept, ROWS, &texels(index, round));
                let commands = queue.command_buffer().expect("a command buffer");
                let mut blit = commands.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer(&self.kept, rows(), size(), texture, start()))
                    .unwrap_or_else(|error| panic!("{name}: {}: {error}", NAMES[index]));
                blit.end_encoding();
                run(name, &commands);
            }
        }

        /// Checks that every texel of each texture, and the texel the kernel reads through the
        /// pool block's kept address and IDs, are `round`'s.
        fn check(&self, name: &str, library: &Library, round: u8) {
            let queue = self.device.new_command_queue(1).expect("a queue");
            for (index, texture) in self.textures.iter().enumerate() {
                let commands = queue.command_buffer().expect("a command buffer");
                let mut blit = commands.blit_command_encoder().expect("an encoder");
                (blit.copy_from_texture_to_buffer(texture, start(), size(), &self.kept, rows()))
                    .unwrap_or_else(|error| panic!("{name}: {}: {error}", NAMES[index]));
                blit.end_encoding();
                run(name, &commands);
                let got = get(&self.kept, ROWS, TEXELS);
                assert!(
                    got == texels(index, round),
                    "{name}: {}: every texel of round {round}",
                    NAMES[index]
                );
            }
            let read = state(name, &self.device, library, "ab_indexed");
            put(&self.kept, OUT, &[0xee; 48]);
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            done(encoder.set_compute_pipeline_state(&read));
            done(encoder.set_buffer(Some(&self.kept), 0, 0));
            done(encoder.set_buffer(Some(&self.kept), OUT, 1));
            for texture in &self.textures {
                done(encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ));
            }
            done(encoder.dispatch_threads([3, 1, 1], [1, 1, 1]));
            encoder.end_encoding();
            run(name, &commands);
            let got: Vec<u8> = (get(&self.kept, OUT, 48).as_chunks::<4>().0.iter())
                .map(|&word| (f32::from_le_bytes(word) * 255.0).round() as u8)
                .collect();
            let want: Vec<u8> = (0..3)
                .flat_map(|index| texels(index, round)[..4].to_vec())
                .collect();
            assert_eq!(
                got, want,
                "{name}: the texels read through the kept address and IDs in round {round}"
            );
        }

        /// The bytes of the two imports' pages.
        fn pages(&self) -> [Vec<u8>; 2] {
            [0, 1].map(|at| {
                let (block, file) = &self.imports[at];
                let mut bytes = vec![0; block.len as usize];
                file.read_exact_at(&mut bytes, 0).expect("the pages");
                bytes
            })
        }

        fn ids(&self) -> Vec<u8> {
            (self.textures.iter())
                .flat_map(|texture| texture.gpu_resource_id().to_bits().to_le_bytes())
                .collect()
        }

        /// Ends the device, whose gauges then read zero.
        fn end(self, name: &str) {
            let counters = self.device.counters();
            drop(self);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: the gauges after the teardown"
            );
        }
    }

    fn rows() -> BufferLayout {
        BufferLayout {
            offset: ROWS,
            bytes_per_row: ROW,
            bytes_per_image: TEXELS,
        }
    }

    fn size() -> [u32; 3] {
        [WIDTH, HEIGHT, 1]
    }

    fn start() -> TexturePlace {
        TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        }
    }

    /// What a consumer keeps of the first device.
    struct Saved {
        identity: Vec<u8>,
        capture: BlockCaptureInfo,
        pool: Vec<u8>,
        pages: [Vec<u8>; 2],
        contents: (TextureContentsInfo, Vec<Vec<u8>>),
        ids: Vec<u8>,
        imports: [Option<u64>; 2],
    }

    /// The first device: made, its textures written by commands and read, saved and torn down.
    fn saved(
        name: &str,
        physical: &PhysicalDevice,
        library: &Library,
    ) -> Result<([Place; 2], Saved), String> {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        if !device.buffer_device_address_capture_replay() {
            return Err("no capture and replay".into());
        }
        let places = places(name, &device);
        let pool = (device.take_block(MemoryClass::Shared, BLOCK))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let zeros = [0, 1].map(|at| vec![0; places[at].len as usize]);
        let made = made(name, device, pool, &places, [&zeros[0], &zeros[1]])?;
        let ids = made.ids();
        let table = made.pool.gpu_address.expect("an address") + IDS;
        put(&made.kept, 0, &table.to_le_bytes());
        put(&made.kept, IDS, &ids);
        made.write(name, 3, 1);
        made.check(name, library, 1);
        let idle = made.device.wait_idle(Duration::from_secs(60));
        assert!(matches!(idle, Ok(true)), "{name}: {idle:?}");
        let own = &made.textures[2];
        let info = (own.contents_info())
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .expect("contents");
        let mut into = vec![0; info.largest_piece as usize];
        let pieces = (0..info.pieces)
            .map(|piece| {
                let len = (own.export_contents(piece, &mut into))
                    .unwrap_or_else(|error| panic!("{name}: piece {piece}: {error}"));
                into[..len as usize].to_vec()
            })
            .collect();
        let saved = Saved {
            identity: made.device.replay_identity(),
            capture: (made.pool.capture_info()).unwrap_or_else(|error| panic!("{name}: {error}")),
            pool: get(&made.kept, 0, BLOCK),
            pages: made.pages(),
            contents: (info, pieces),
            ids,
            imports: [0, 1].map(|at| made.imports[at].0.gpu_address),
        };
        made.end(name);
        Ok((places, saved))
    }

    /// Restores `saved` on a new device of `physical`, `at` a place in words, and checks it. What
    /// it covered.
    fn restored(
        name: &str,
        physical: &PhysicalDevice,
        library: &Library,
        places: &[Place; 2],
        saved: &Saved,
        at: &str,
    ) -> String {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: the device {at}: {error}"));
        let counters = device.counters();
        // The pool's blocks first, before any import, texture or command.
        let pool = (device.take_block_replayed(saved.capture, &saved.identity))
            .unwrap_or_else(|error| panic!("{name}: the block again: {error}"));
        assert_eq!(pool.gpu_address, Some(saved.capture.gpu_address), "{name}");
        // Two imports of the same lengths ahead of the restored ones, which so lie elsewhere.
        let ahead = [0, 1].map(|at| {
            let zeros = vec![0; places[at].len as usize];
            import(name, &device, &zeros, places[at].cuts).expect("an import")
        });
        let pages = [&saved.pages[0][..], &saved.pages[1][..]];
        let made = made(name, device, pool, places, pages).expect("the imports anew");
        let imports = [0, 1].map(|at| made.imports[at].0.gpu_address);
        for one in 0..2 {
            assert_ne!(
                imports[one], saved.imports[one],
                "{name}: import {one} elsewhere"
            );
        }
        put(&made.kept, 0, &saved.pool);
        let (info, pieces) = &saved.contents;
        for (piece, bytes) in pieces.iter().enumerate() {
            (made.textures[2].import_contents(info, piece as u32, bytes.as_slice().into()))
                .unwrap_or_else(|error| panic!("{name}: piece {piece}: {error}"));
        }
        assert_eq!(made.ids(), saved.ids, "{name}: the resource IDs");
        let before = counters.metrics();
        made.check(name, library, 1);
        let after = counters.metrics();
        let copies = after.over_copies - before.over_copies;
        assert!(
            copies > 0,
            "{name}: the copied texture took its import's bytes"
        );
        made.write(name, 2, 2);
        let pages = made.pages();
        for one in 0..2 {
            for (y, row) in texels(one, 2).chunks(ROW as usize).enumerate() {
                let start = (places[one].offset + y as u64 * places[one].pitch) as usize;
                assert!(
                    &pages[one][start..start + row.len()] == row,
                    "{name}: {}: row {y} written through the new import",
                    NAMES[one]
                );
            }
        }
        println!(
            "restore_over_imports: {name}: {at}: the pool block again at {:#x}; imports at {:x?}, \
             were at {:x?}; imports replayed here: {}; {copies} counted copies",
            saved.capture.gpu_address,
            imports,
            saved.imports,
            made.device.dma_buf_replay_granule().is_some(),
        );
        let form = |cause: Option<OverCause>| match cause {
            None => "in place".to_string(),
            Some(cause) => format!("copied for {cause:?}"),
        };
        let line = format!(
            "{name}: a pool block, 2 imports at new addresses, 3 textures at their IDs ({}, {}, \
             contents given back) {at}",
            form(made.causes[0]),
            form(made.causes[1])
        );
        drop(ahead);
        made.end(name);
        line
    }

    impl Saved {
        /// The state as bytes, `places` with it: each part after its length.
        fn to_bytes(&self, places: &[Place; 2]) -> Vec<u8> {
            let words = |words: &[u64]| -> Vec<u8> {
                words.iter().flat_map(|word| word.to_le_bytes()).collect()
            };
            let (info, pieces) = &self.contents;
            let c = &self.capture;
            assert_eq!(c.class, MemoryClass::Shared);
            let mut parts = vec![
                self.identity.clone(),
                words(&[
                    c.alloc_len,
                    c.offset,
                    c.len,
                    c.gpu_address,
                    c.opaque_buffer_address,
                    c.opaque_memory_address,
                    c.imported.into(),
                ]),
                self.pool.clone(),
                self.pages[0].clone(),
                self.pages[1].clone(),
                self.ids.clone(),
                words(&self.imports.map(|address| address.unwrap_or(0))),
                words(
                    &(places.iter())
                        .flat_map(|p| [p.len, p.cuts, p.offset, p.pitch])
                        .collect::<Vec<_>>(),
                ),
                info.form.to_vec(),
                words(&[info.len, info.pieces.into(), info.largest_piece]),
            ];
            parts.extend(pieces.iter().cloned());
            (parts.iter())
                .flat_map(|part| [&(part.len() as u64).to_le_bytes()[..], part].concat())
                .collect()
        }

        /// [`to_bytes`](Self::to_bytes)'s state and places.
        fn from_bytes(mut bytes: &[u8]) -> ([Place; 2], Saved) {
            let mut parts = Vec::new();
            while let Some((len, rest)) = bytes.split_first_chunk::<8>() {
                let (part, rest) = rest.split_at(u64::from_le_bytes(*len) as usize);
                parts.push(part.to_vec());
                bytes = rest;
            }
            let pieces = parts.split_off(10);
            let words = |at: usize| -> Vec<u64> {
                (parts[at].as_chunks::<8>().0.iter())
                    .map(|&word| u64::from_le_bytes(word))
                    .collect()
            };
            let (c, i, p, n) = (words(1), words(6), words(7), words(9));
            let place = |p: &[u64]| Place {
                len: p[0],
                cuts: p[1],
                offset: p[2],
                pitch: p[3],
            };
            let saved = Saved {
                identity: parts[0].clone(),
                capture: BlockCaptureInfo {
                    class: MemoryClass::Shared,
                    alloc_len: c[0],
                    offset: c[1],
                    len: c[2],
                    gpu_address: c[3],
                    opaque_buffer_address: c[4],
                    opaque_memory_address: c[5],
                    imported: c[6] == 1,
                },
                pool: parts[2].clone(),
                pages: [parts[3].clone(), parts[4].clone()],
                ids: parts[5].clone(),
                imports: [0, 1].map(|at| (i[at] != 0).then_some(i[at])),
                contents: (
                    TextureContentsInfo {
                        form: parts[8].as_slice().try_into().expect("64 bytes"),
                        len: n[0],
                        pieces: n[1] as u32,
                        largest_piece: n[2],
                    },
                    pieces,
                ),
            };
            ([place(&p[..4]), place(&p[4..])], saved)
        }
    }

    /// Saves on every device of the cfg's kind and has `restore` restore each, given its place in
    /// the list; then prints what was covered.
    fn each_saved(
        form: &str,
        mut restore: impl FnMut(usize, &str, &PhysicalDevice, &Library, &[Place; 2], &Saved) -> String,
    ) {
        let Some(library) = library("ab_tier2") else {
            return;
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let mut covered = Vec::new();
        for (place, (name, physical)) in devices.iter().enumerate() {
            match saved(name, physical, &library) {
                Ok((places, saved)) => {
                    covered.push(restore(place, name, physical, &library, &places, &saved));
                }
                Err(why) => eprintln!("SKIPPED: restore_over_imports {form}: {name}: {why}"),
            }
        }
        println!(
            "restore_over_imports {form}: covered {} of {} devices: {}",
            covered.len(),
            devices.len(),
            covered.join("; ")
        );
    }

    #[test]
    fn every_device_restores_textures_at_their_ids_over_imports_made_anew() {
        each_saved(
            "on a second device",
            |_, name, physical, library, places, saved| {
                restored(name, physical, library, places, saved, "on a second device")
            },
        );
    }

    /// Names the file of the state a [`restore_child`] process restores, after the device's place
    /// in the list.
    const CHILD: &str = "M2V_RESTORE_OVER_IMPORTS_CHILD";

    /// What the process prints once it restored.
    const RESTORED: &str = "restored in a process of its own";

    /// In a process of its own ([`CHILD`]): what a device of the process that started it saved,
    /// restored ([`restored`]). Nothing in a run of its own.
    #[test]
    fn restore_child() {
        let Ok(text) = std::env::var(CHILD) else {
            return;
        };
        let (place, path) = text.split_once(',').expect("a place and a path");
        let (places, saved) = Saved::from_bytes(&std::fs::read(path).expect("the state"));
        let library = library("ab_tier2").expect("the library the parent assembled");
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        let (name, physical) = &devices[place.parse::<usize>().expect("a place")];
        let line = restored(
            name,
            physical,
            &library,
            &places,
            &saved,
            "in a new process",
        );
        println!("{RESTORED}: {line}");
    }

    /// The same restore in a new process, as a consumer that ended its own makes it: the first
    /// device is torn down, and the state crosses as bytes.
    #[test]
    fn every_device_restores_textures_at_their_ids_over_imports_in_a_new_process() {
        let executable = std::env::current_exe().expect("the test executable");
        each_saved("in a new process", |place, name, _, _, places, saved| {
            // The state in memory, which the child opens through this process's fds.
            let bytes = saved.to_bytes(places);
            let file = File::from(memfd(bytes.len() as u64));
            file.write_all_at(&bytes, 0).expect("the state");
            let path = format!("/proc/{}/fd/{}", std::process::id(), file.as_raw_fd());
            let output = std::process::Command::new(&executable)
                .args([
                    "--exact",
                    "tests::restore_over_imports::on_device::restore_child",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, format!("{place},{path}"))
                .output()
                .expect("a child");
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            println!("{text}");
            let line = text
                .lines()
                .find_map(|line| Some(line.split_once(RESTORED)?.1));
            match line {
                Some(line) if output.status.success() => line.trim_start_matches(": ").to_string(),
                _ => panic!("{name}: the new process: {:?}", output.status),
            }
        });
    }
}
