//! An import of dma-bufs taken again at its device address on a later device
//! ([`Device::import_dma_bufs_replayed`](crate::Device::import_dma_bufs_replayed)), and an import
//! whose block is shorter than its dma-bufs.
//!
//! Under a device cfg on Linux, on every device of the cfg's kind: the block's length ends every
//! buffer in it and its padding is bounded, typed; a kernel that reads past a buffer over the whole
//! block reads zeros, not the padding's bytes; and, on a device that says it replays an import's
//! address (`Device::dma_buf_replay_granule`), imports of one dma-buf and of several, whole and
//! padded, captured on one device beside blocks of the pool, are imported again at their device
//! addresses, over new dma-bufs of the same bytes, on a second device and in a new process, where
//! commands read and write them through; an import of a length off the granule is refused its
//! capture for its length, and a replay of another identity, another kind or other bytes is refused
//! typed with nothing imported. A device without a replay granule is named with why.

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{examples, run};
    use crate::tests::import::on_device::{memfd, releasing, udmabuf, wait_until};
    use crate::tests::labels::Label;
    use crate::{
        Block, BlockCaptureInfo, ComputePipelineDescriptor, Device, DeviceOptions, DispatchType,
        Error, FunctionDescriptor, Gauges, Limit, MemoryClass, PhysicalDevice, Refusal,
        ReplayDiffers, StageSource, Unreplayable,
    };
    use std::fs::File;
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// The byte at `at` of import `index`'s dma-bufs.
    fn byte(index: usize, at: u64) -> u8 {
        (at.wrapping_mul(7) ^ (at >> 8) ^ (index as u64 * 31 + 1)) as u8
    }

    /// The first `len` bytes of import `index`'s dma-bufs.
    fn bytes(index: usize, len: u64) -> Vec<u8> {
        (0..len).map(|at| byte(index, at)).collect()
    }

    /// dma-bufs of `cuts` bytes each, one after the other, of a new memfd that holds import
    /// `index`'s bytes, and the memfd; `None` where the host has no `/dev/udmabuf`.
    fn dma_bufs(index: usize, cuts: &[u64]) -> Option<(Vec<(OwnedFd, u64)>, File)> {
        let len = cuts.iter().sum();
        let memfd = memfd(len);
        let mut start = 0;
        let chunks = (cuts.iter())
            .map(|&cut| {
                let fd = udmabuf(&memfd, start, cut);
                start += cut;
                fd.map(|fd| (fd, cut))
            })
            .collect::<Option<Vec<_>>>()?;
        let file = File::from(memfd);
        file.write_all_at(&bytes(index, len), 0)
            .expect("the host's bytes");
        Some((chunks, file))
    }

    /// The imports the replay tests capture, on a device whose replay granule is `granule`: the
    /// bytes of each dma-buf, the block's length, and how the replay cuts the same bytes.
    fn shapes(granule: u64) -> [(Vec<u64>, u64, Vec<u64>); 5] {
        let page = 4096.min(granule);
        [
            (vec![granule], granule, vec![granule]),
            (vec![granule], page, vec![granule]),
            (vec![16 * granule], 16 * granule, vec![16 * granule]),
            (
                vec![granule, 2 * granule, granule],
                3 * granule + page,
                vec![2 * granule, 2 * granule],
            ),
            (vec![granule, granule], 2 * granule, vec![2 * granule]),
        ]
    }

    /// An import as `Device::import_dma_buf` makes one of one dma-buf, and
    /// `Device::import_dma_bufs` one of several.
    fn import(
        device: &Device,
        mut chunks: Vec<(OwnedFd, u64)>,
        length: u64,
        release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(Block, u32), Error> {
        match chunks.len() {
            1 => device.import_dma_buf(chunks.remove(0), length, release),
            _ => device.import_dma_bufs(chunks, length, release),
        }
    }

    /// What a consumer keeps of its imports and blocks: the captures, in the order they were made,
    /// and the identity.
    struct Kept {
        imports: Vec<BlockCaptureInfo>,
        blocks: Vec<BlockCaptureInfo>,
        identity: Vec<u8>,
    }

    /// The captures of [`shapes`]' imports and of a block of each class on a new device of
    /// `physical`, once the device is torn down. `None`, printed, for a device that replays no
    /// import's address, or takes no dma-buf of host pages, and a host without `/dev/udmabuf`.
    fn captured(name: &str, physical: &PhysicalDevice) -> Option<Kept> {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let Some(granule) = device.dma_buf_replay_granule() else {
            println!(
                "import_replay: {name}: replays no import's address; capture and replay {}, \
                 dma-bufs behind a sparse buffer at {:?}",
                device.buffer_device_address_capture_replay(),
                device.dma_buf_granule()
            );
            return None;
        };
        assert!(device.buffer_device_address_capture_replay(), "{name}");
        assert_eq!(device.dma_buf_granule(), Some(granule), "{name}");
        let block = |class| {
            (device.take_block(class, 1 << 20)).unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let capture = |block: &Block| {
            (block.capture_info()).unwrap_or_else(|error| panic!("{name}: a capture: {error}"))
        };
        let shared = block(MemoryClass::Shared);
        let mut held = Vec::new();
        for (index, (cuts, length, _)) in shapes(granule).into_iter().enumerate() {
            let Some((chunks, file)) = dma_bufs(index, &cuts) else {
                println!("import_replay: {name}: no /dev/udmabuf here; not run");
                return None;
            };
            let made = import(&device, chunks, length, None);
            let (import, _) = match made {
                Ok(made) => made,
                Err(Error::Limit(
                    refused @ (Limit::ImportType { .. } | Limit::ImportCoherence { .. }),
                )) => {
                    println!("import_replay: {name}: no dma-buf of host pages: {refused}");
                    return None;
                }
                Err(error) => panic!("{name}: import {index}: {error}"),
            };
            let captured = capture(&import);
            assert_eq!(
                (captured.imported, captured.alloc_len, captured.len),
                (true, cuts.iter().sum(), length),
                "{name}: import {index}'s capture"
            );
            assert_eq!(
                (Some(captured.gpu_address), captured.offset, import.len),
                (import.gpu_address, 0, length),
                "{name}: import {index}"
            );
            through(name, &device, &import, (index, &file), 0);
            held.push((import, file));
        }
        let private = block(MemoryClass::Private);
        let kept = Kept {
            imports: held.iter().map(|(import, _)| capture(import)).collect(),
            blocks: [&shared, &private].map(capture).to_vec(),
            identity: device.replay_identity(),
        };
        // An import off the granule works, and says what its address is not kept for.
        let (chunks, _file) = dma_bufs(9, &[granule + 4096]).expect("a dma-buf");
        match import(&device, chunks, granule + 4096, None) {
            Ok((off, _)) => {
                let answer = off.capture_info();
                assert!(
                    matches!(
                        answer,
                        Err(Error::Refused(Refusal::Unreplayable {
                            cause: Unreplayable::ImportLength
                        }))
                    ),
                    "{name}: an import off the granule: {answer:?}"
                );
            }
            Err(error) => panic!("{name}: an import off the granule: {error}"),
        }
        let counters = device.counters();
        drop((held, shared, private, device));
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: the first device's gauges after its teardown"
        );
        Some(kept)
    }

    /// Commands copy import `index`'s bytes out through `import` and other bytes, of `round`, in:
    /// each lands exact, the memfd `file` read by the host, and the padding is untouched.
    fn through(name: &str, device: &Device, import: &Block, of: (usize, &File), round: u8) {
        let (index, file) = of;
        let len = import.len;
        let shared = (device.take_block(MemoryClass::Shared, 2 * len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = |block: &Block, at| {
            (device.new_buffer(block.id, at, len, None))
                .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
        };
        let (over, out, back) = (buffer(import, 0), buffer(&shared, 0), buffer(&shared, len));
        assert_eq!(
            over.gpu_address(),
            import.gpu_address.expect("an import's address"),
            "{name}: import {index}'s buffer"
        );
        let slice = |buffer: &crate::Buffer| {
            let contents = buffer.contents().expect("Shared");
            // SAFETY: the buffer's bytes, which no pending command uses while the slice lives.
            unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) }
        };
        let queue = device.new_command_queue(1).expect("a queue");
        let copy = |from: &crate::Buffer, to: &crate::Buffer| {
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder = commands.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(from, 0, to, 0, len)).expect("a copy");
            encoder.end_encoding();
            run(name, &commands);
        };
        let total = file.metadata().expect("the memfd").len();
        let mut before = vec![0; total as usize];
        file.read_exact_at(&mut before, 0).expect("its bytes");
        copy(&over, &out);
        assert!(
            slice(&out) == &before[..len as usize],
            "{name}: import {index}: the bytes read through it"
        );
        let next: Vec<u8> = before.iter().map(|byte| byte ^ (round | 0x80)).collect();
        slice(&back).copy_from_slice(&next[..len as usize]);
        copy(&back, &over);
        let mut after = vec![0; total as usize];
        file.read_exact_at(&mut after, 0).expect("its bytes");
        assert!(
            after[..len as usize] == next[..len as usize],
            "{name}: import {index}: the bytes written through it"
        );
        assert!(
            after[len as usize..] == before[len as usize..],
            "{name}: import {index}: its padding written"
        );
    }

    /// Imports `kept`'s again on a new device of `physical`, the last first and among its blocks,
    /// each at its device address over new dma-bufs, and uses them; the wrong captures are refused
    /// first, with nothing made. The teardown leaves the gauges at zero.
    fn taken_again(name: &str, physical: &PhysicalDevice, kept: &Kept, at: &str) {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: the device {at}: {error}"));
        let counters = device.counters();
        let granule = device
            .dma_buf_replay_granule()
            .unwrap_or_else(|| panic!("{name}: the device {at} replays no import's address"));
        let identity = &kept.identity;
        let shapes = shapes(granule);
        // The imports alone: the block-maker thread makes the runtime's own memory meanwhile.
        let imports = || {
            let gauges = counters.gauges();
            (gauges.imports, gauges.import_bytes)
        };
        let refused = |what: &str, cuts: &[u64], capture: BlockCaptureInfo, identity: &[u8]| {
            let (chunks, _file) = dma_bufs(0, cuts).expect("dma-bufs");
            let (release, released) = releasing();
            let answer = device.import_dma_bufs_replayed(chunks, capture, identity, release);
            assert!(!released.load(Ordering::SeqCst), "{name}: {what}: released");
            assert_eq!(imports(), (0, 0), "{name}: {what}: something imported");
            match answer {
                Err(Error::Refused(refusal)) => refusal,
                other => panic!("{name}: {what}: {other:?}"),
            }
        };
        let first = kept.imports[0];
        let cuts = &shapes[0].2;
        let mut other = identity.clone();
        other[20] ^= 1;
        assert_eq!(
            refused("another identity", cuts, first, &other),
            Refusal::ReplayIdentity {
                differs: ReplayDiffers::Device
            }
        );
        assert_eq!(
            refused("a block's capture", cuts, kept.blocks[0], identity),
            Refusal::ReplayKind { imported: false }
        );
        assert_eq!(
            refused("more dma-bufs", &[granule; 2], first, identity),
            Refusal::ReplayLength {
                len: 2 * granule,
                captured: granule
            }
        );
        let long = BlockCaptureInfo {
            len: granule + 1,
            ..first
        };
        assert!(matches!(
            refused("a length past them", cuts, long, identity),
            Refusal::ImportLength { .. }
        ));
        let unaddressed = BlockCaptureInfo {
            opaque_buffer_address: 0,
            ..first
        };
        assert_eq!(
            refused("no address", cuts, unaddressed, identity),
            Refusal::Unreplayable {
                cause: Unreplayable::NoAddress
            }
        );
        match device.take_block_replayed(first, identity) {
            Err(Error::Refused(Refusal::ReplayKind { imported: true })) => {}
            other => panic!("{name}: an import's capture as a block: {other:?}"),
        }

        let block = |capture: BlockCaptureInfo| {
            let block = (device.take_block_replayed(capture, identity))
                .unwrap_or_else(|error| panic!("{name}: the replay of {capture:?}: {error}"));
            assert_eq!(block.gpu_address, Some(capture.gpu_address), "{name}");
            block
        };
        let one = block(kept.blocks[1]);
        let mut held = Vec::new();
        for (index, (_, length, cuts)) in shapes.iter().enumerate().rev() {
            let (chunks, file) = dma_bufs(index, cuts).expect("dma-bufs");
            let capture = kept.imports[index];
            let (release, released) = releasing();
            let (import, _) = (device.import_dma_bufs_replayed(chunks, capture, identity, release))
                .unwrap_or_else(|error| panic!("{name}: the replay of {capture:?}: {error}"));
            assert_eq!(
                (import.gpu_address, import.len, import.class),
                (Some(capture.gpu_address), *length, MemoryClass::Shared),
                "{name}: import {index} {at}"
            );
            assert_eq!(
                import.capture_info().ok(),
                Some(capture),
                "{name}: import {index}'s capture {at}"
            );
            held.push((index, import, file, released));
        }
        let two = block(kept.blocks[0]);
        // What holds an address keeps it: the replay of a live import fails.
        let (chunks, _file) = dma_bufs(0, cuts).expect("dma-bufs");
        match device.import_dma_bufs_replayed(chunks, first, identity, None) {
            Err(Error::Vulkan { .. } | Error::Limit(Limit::ReplayAddress { .. })) => {}
            other => panic!("{name}: a live import's address given again: {other:?}"),
        }
        for (index, import, file, _) in &held {
            through(name, &device, import, (*index, file), 1);
        }
        println!(
            "import_replay: {name}: {} imports and 2 blocks taken again at their device addresses \
             {at}, granule {granule}: {:x?}",
            held.len(),
            (kept.imports.iter())
                .map(|capture| (capture.gpu_address, capture.alloc_len, capture.len))
                .collect::<Vec<_>>()
        );
        let released: Vec<Arc<AtomicBool>> = (held.into_iter())
            .map(|(_, import, _, released)| {
                drop(import);
                released
            })
            .collect();
        wait_until(&device, "the imports' releases", || {
            released.iter().all(|one| one.load(Ordering::SeqCst))
        });
        drop((one, two, device));
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: gauges after teardown"
        );
    }

    #[test]
    fn every_device_that_replays_imports_takes_them_again_at_their_addresses() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            if let Some(kept) = captured(name, physical) {
                taken_again(name, physical, &kept, "on a second device");
            }
        }
    }

    /// Names the device, by its place in the list, whose captures an [`import_replay_child`]
    /// process takes again, its identity and them.
    const CHILD: &str = "M2V_IMPORT_REPLAY_CHILD";

    /// In a process of its own ([`CHILD`]): the captures of a device of the process that ended
    /// before it, taken again ([`taken_again`]). Nothing in a run of its own.
    #[test]
    fn import_replay_child() {
        let Ok(text) = std::env::var(CHILD) else {
            return;
        };
        let mut words = (text.split(',')).map(|word| word.parse::<u64>().expect("a number"));
        let mut next = || words.next().expect("a word");
        let place = next() as usize;
        let identity: Vec<u8> = (0..next()).map(|_| next() as u8).collect();
        let mut captures = || {
            (0..next())
                .map(|_| BlockCaptureInfo {
                    class: match next() {
                        1 => MemoryClass::Shared,
                        _ => MemoryClass::Private,
                    },
                    alloc_len: next(),
                    offset: next(),
                    len: next(),
                    gpu_address: next(),
                    opaque_buffer_address: next(),
                    opaque_memory_address: next(),
                    imported: next() == 1,
                })
                .collect::<Vec<_>>()
        };
        let kept = Kept {
            imports: captures(),
            blocks: captures(),
            identity,
        };
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        let (name, physical) = &devices[place];
        taken_again(name, physical, &kept, "in a new process");
    }

    #[test]
    fn every_device_that_replays_imports_takes_them_again_in_a_new_process() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let executable = std::env::current_exe().expect("the test executable");
        for (place, (name, physical)) in devices.iter().enumerate() {
            let Some(kept) = captured(name, physical) else {
                continue;
            };
            let numbers = |capture: &BlockCaptureInfo| {
                [
                    (capture.class == MemoryClass::Shared).into(),
                    capture.alloc_len,
                    capture.offset,
                    capture.len,
                    capture.gpu_address,
                    capture.opaque_buffer_address,
                    capture.opaque_memory_address,
                    capture.imported.into(),
                ]
            };
            let list = |captures: &[BlockCaptureInfo]| {
                std::iter::once(captures.len() as u64)
                    .chain(captures.iter().flat_map(numbers))
                    .collect::<Vec<_>>()
            };
            let words: Vec<String> = [place as u64, kept.identity.len() as u64]
                .into_iter()
                .chain(kept.identity.iter().map(|&byte| byte.into()))
                .chain(list(&kept.imports))
                .chain(list(&kept.blocks))
                .map(|word| word.to_string())
                .collect();
            let output = std::process::Command::new(&executable)
                .args([
                    "--exact",
                    "tests::import_replay::on_device::import_replay_child",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, words.join(","))
                .output()
                .expect("a child");
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            println!("{text}");
            assert!(
                output.status.success() && text.contains("taken again at their device addresses"),
                "{name}: the new process: {:?}",
                output.status
            );
        }
    }

    /// A block shorter than its dma-bufs ends every buffer in it; a length of 0, past the dma-bufs
    /// or a granule below them is refused with nothing imported; and a kernel that reads on past a
    /// buffer over the whole block, through the padding to its end, reads zeros there, while the
    /// padding holds other bytes: bound, the buffer's descriptor ends at its length, and at its
    /// address, the length the runtime pushes does.
    #[test]
    fn every_device_keeps_an_imports_padding_from_its_shaders() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::ImportPadding, |name, _, device| {
            let Some(granule) = device.dma_buf_granule() else {
                println!("import_replay: {name}: no granule, so no padding; not run");
                return;
            };
            let total = 4 * granule;
            let length = total - granule / 2;
            let floats = |total: u64| -> Vec<u8> {
                (0..total / 4)
                    .flat_map(|at| (at as f32 + 1.0).to_le_bytes())
                    .collect()
            };
            let made = || {
                let (chunks, file) = dma_bufs(0, &[total])?;
                file.write_all_at(&floats(total), 0).expect("the floats");
                Some((chunks, file))
            };
            let imports = || {
                let gauges = device.counters().gauges();
                (gauges.imports, gauges.import_bytes)
            };
            for refused in [0, total + 1, total - granule] {
                let Some((chunks, _file)) = made() else {
                    println!("import_replay: {name}: no /dev/udmabuf here; not run");
                    return;
                };
                let answer = import(&device, chunks, refused, None);
                assert!(
                    matches!(
                        answer,
                        Err(Error::Refused(Refusal::ImportLength { length, len, .. }))
                            if (length, len) == (refused, total)
                    ),
                    "{name}: a block of {refused} bytes: {answer:?}"
                );
                assert_eq!(
                    imports(),
                    (0, 0),
                    "{name}: {refused} bytes: something imported"
                );
            }
            let (chunks, file) = made().expect("a dma-buf");
            let (release, released) = releasing();
            let block = match import(&device, chunks, length, release) {
                Ok((block, _)) => block,
                Err(Error::Limit(
                    refused @ (Limit::ImportType { .. } | Limit::ImportCoherence { .. }),
                )) => {
                    println!("import_replay: {name}: no dma-buf of host pages: {refused}");
                    return;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            assert_eq!(block.len, length, "{name}: the block's length");
            assert_eq!(imports(), (1, total), "{name}: the bytes imported");
            let past = device.new_buffer(block.id, 0, length + 4, None).err();
            assert!(
                matches!(past, Some(Error::Refused(Refusal::BufferPastBlock { .. }))),
                "{name}: a buffer into the padding: {past:?}"
            );
            let source = StageSource::Function(FunctionDescriptor::new(
                (library.function("scale_and_offset")).expect("the function"),
            ));
            let state = (device.new_compute_pipeline_state(
                &ComputePipelineDescriptor::new(source),
                crate::tests::no_constexpr_samplers,
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let over = (device.new_buffer(block.id, 0, length, None)).expect("a buffer");
            let out = (device.take_block(MemoryClass::Shared, total))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sums = (device.new_buffer(out.id, 0, total, Some(0))).expect("a buffer");
            let queue = device.new_command_queue(1).expect("a queue");
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            done(encoder.set_compute_pipeline_state(&state));
            done(encoder.set_buffer(Some(&over), 0, 0));
            done(encoder.set_buffer(Some(&sums), 0, 1));
            done(encoder.set_bytes(&1.0f32.to_le_bytes(), 2));
            done(encoder.dispatch_threads([(total / 4) as u32, 1, 1], [64, 1, 1]));
            encoder.end_encoding();
            run(name, &commands);
            let contents = sums.contents().expect("Shared");
            // SAFETY: the buffer's bytes, which no command writes any more.
            let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), total as usize) };
            // The kernel writes each float read plus its index.
            for (at, &got) in read.as_chunks::<4>().0.iter().enumerate() {
                let held = match (at as u64) < length / 4 {
                    true => at as f32 + 1.0,
                    false => 0.0,
                };
                let got = f32::from_le_bytes(got);
                assert_eq!(
                    got,
                    held + at as f32,
                    "{name}: float {at} of {length} bytes"
                );
            }
            let mut kept = vec![0; total as usize];
            file.read_exact_at(&mut kept, 0).expect("the memfd's bytes");
            assert!(kept == floats(total), "{name}: the dma-buf's bytes changed");
            println!(
                "import_replay: {name}: {} bytes of padding read as zeros past a block of {length}; \
                 bound {}",
                total - length,
                device.translator().profile().binds_kernel_buffers()
            );
            drop((over, sums, out, queue, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
        });
    }
}
