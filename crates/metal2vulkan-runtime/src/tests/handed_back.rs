//! What the runtime does to an import's pages once the work that used them completed: nothing. A
//! consumer owns the bytes from the completion of its last command buffer that names the block, while
//! the block's memory is freed later, at one of the moments of `crate::memory::run`. Under a device
//! cfg, on every device of the cfg's kind, for host memory and, on Linux, dma-bufs: a command buffer
//! writes each import's bytes, its completed handler writes a pattern of the test's over them, and
//! the block goes back behind it. Work of every kind that names no import then runs without a pause,
//! while the imports are freed by each bound of the wait (a second, 32 pieces, 64 MiB), at a submit
//! and by `Device::free_given_back`; every byte of every import is the pattern's at its release, and
//! once all of the later work completed.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::argument_tier::on_device::{read_through, state as kernel};
    use crate::tests::command::on_device::{each_device, finished, within};
    use crate::tests::copy_over::on_device::copied_at;
    use crate::tests::draw::on_device as draw;
    use crate::tests::import::on_device::{free, host_memory, releasing};
    use crate::tests::skips::skipped;
    use crate::{
        Block, Buffer, CommandBuffer, CommandQueue, ComputePipelineState, Device, IndexClass,
        PixelFormat, PrimitiveType, RenderPipelineState, Texture, TextureUsage,
    };
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    const SECOND: u64 = 1_000_000_000;

    /// What frees the imports of a round.
    #[derive(Clone, Copy, Debug)]
    enum Frees {
        /// A command buffer left recording for a second.
        Second,
        /// More than 32 pieces given back.
        Pieces,
        /// More than 64 MiB given back.
        Bytes,
        /// `Device::free_given_back`.
        Call,
        /// The end of the submit of what records.
        Submit,
    }

    impl Frees {
        /// The imports of a round and the length of each at least.
        fn imports(self) -> (usize, u64) {
            match self {
                Frees::Second | Frees::Call | Frees::Submit => (3, 64 << 10),
                Frees::Pieces => (40, 64 << 10),
                Frees::Bytes => (17, 4 << 20),
            }
        }
    }

    /// The consumer's own view of an import's bytes.
    #[derive(Clone)]
    enum Pages {
        Host(Host),
        #[cfg(target_os = "linux")]
        File(Arc<std::fs::File>),
    }

    /// Host memory of the test's.
    #[derive(Clone, Copy)]
    struct Host(NonNull<u8>, Layout);

    // SAFETY: the memory is the test's until its import's release ran, and one thread at a time
    // touches it.
    unsafe impl Send for Host {}

    /// The byte the consumer writes at `at` of import `n`.
    fn pattern(n: usize, at: usize) -> u8 {
        ((at.wrapping_mul(31)) ^ (at >> 12) ^ n.wrapping_mul(97)) as u8
    }

    impl Pages {
        fn write(&self, n: usize, len: usize) {
            let bytes: Vec<u8> = (0..len).map(|at| pattern(n, at)).collect();
            match self {
                // SAFETY: `len` bytes of the test's, which no work uses.
                Pages::Host(Host(pointer, _)) => unsafe {
                    pointer
                        .as_ptr()
                        .copy_from_nonoverlapping(bytes.as_ptr(), len);
                },
                #[cfg(target_os = "linux")]
                Pages::File(file) => {
                    use std::os::unix::fs::FileExt;
                    file.write_all_at(&bytes, 0).expect("the consumer's bytes");
                }
            }
        }

        /// The first byte that is not the pattern's, with what is there.
        fn changed(&self, n: usize, len: usize) -> Option<(usize, u8)> {
            let mut bytes = vec![0; len];
            match self {
                // SAFETY: as in `write`.
                Pages::Host(Host(pointer, _)) => unsafe {
                    (pointer.as_ptr()).copy_to_nonoverlapping(bytes.as_mut_ptr(), len);
                },
                #[cfg(target_os = "linux")]
                Pages::File(file) => {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(&mut bytes, 0).expect("the pages");
                }
            }
            let changed = bytes.iter().enumerate();
            (changed.map(|(at, &byte)| (at, byte))).find(|&(at, byte)| byte != pattern(n, at))
        }
    }

    /// An import with the consumer's view of it.
    struct Import {
        block: Option<Block>,
        ran: Arc<AtomicBool>,
        pages: Pages,
        len: u64,
    }

    impl Import {
        fn host(device: &Device, len: u64, alignment: u64) -> Import {
            let (pointer, (_, layout)) = host_memory(len, alignment);
            let (release, ran) = releasing();
            // SAFETY: the memory is the test's, allocated until its release ran.
            let made = unsafe { device.import_host_memory(pointer, len, release) };
            let (block, _) = made.expect("an import");
            let pages = Pages::Host(Host(pointer, layout));
            Import {
                block: Some(block),
                ran,
                pages,
                len,
            }
        }

        /// `None`, said, where the device or the host takes none.
        #[cfg(target_os = "linux")]
        fn dma_buf(name: &str, device: &Device, len: u64) -> Option<Import> {
            let bytes = vec![0; len as usize];
            let made = crate::tests::import::on_device::import_memfd(name, device, &bytes, len);
            made.map(|(block, file, ran)| Import {
                block: Some(block),
                ran,
                pages: Pages::File(Arc::new(file)),
                len,
            })
        }

        fn released(&self) -> bool {
            self.ran.load(Ordering::SeqCst)
        }

        fn free(self, what: &str) {
            assert!(self.released(), "{what}: not released");
            match self.pages {
                Pages::Host(Host(pointer, layout)) => free((pointer, layout)),
                #[cfg(target_os = "linux")]
                Pages::File(_) => {}
            }
        }
    }

    /// Work that names no import: a fill and a copy of buffers, a dispatch that writes one and may
    /// reach past what it names, a draw, and a fill beneath a texture over a buffer in an image of
    /// its own, a pass that clears that texture, and a copy that reads its buffer behind it.
    struct Later<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        buffers: [Buffer; 2],
        kernel: ComputePipelineState,
        state: RenderPipelineState,
        vertices: (Buffer, Buffer),
        color: Texture,
        over: (Block, Buffer, Texture),
        _held: draw::Buffers,
    }

    impl<'a> Later<'a> {
        fn new(name: &'a str, device: &'a Device) -> Later<'a> {
            let library = draw::fixture("ab_pointers");
            let examples = draw::examples();
            let format = PixelFormat::RGBA8Unorm;
            let descriptor = draw::descriptor(&examples, "colored_fragment", format);
            let mut held = draw::Buffers::new(device);
            (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a grant");
            Later {
                name,
                device,
                queue: device.new_command_queue(8).expect("a queue"),
                buffers: [(); 2].map(|()| held.of(device, &[0x11; 4096])),
                kernel: kernel(name, device, &library, "ab_address"),
                state: draw::state(name, device, &descriptor),
                vertices: draw::vertices(device, &mut held),
                color: draw::target(device, format, TextureUsage::RENDER_TARGET),
                over: copied_at(name, device, (TextureUsage::RENDER_TARGET, false), 1),
                _held: held,
            }
        }

        /// One of each, recorded in a command buffer not committed yet.
        fn recorded(&self) -> CommandBuffer {
            let (name, [from, to]) = (self.name, &self.buffers);
            let work = self.queue.command_buffer().expect("a command buffer");
            let mut blit = work.blit_command_encoder().expect("an encoder");
            blit.fill_buffer(from, 0..4096, 0x5a).expect("a fill");
            blit.copy_from_buffer_to_buffer(from, 0, to, 0, 4096)
                .expect("a copy");
            (blit.fill_buffer(&self.over.1, 0..256, 0x33)).expect("a fill beneath a texture");
            blit.end_encoding();
            read_through(name, self.device, &self.kernel, &work, to.gpu_address());
            let mut encoder = (work.render_command_encoder(&draw::pass(&self.color, None)))
                .unwrap_or_else(|error| panic!("{name}: a pass: {error}"));
            let mut draws = || {
                encoder.set_render_pipeline_state(&self.state)?;
                encoder.set_vertex_buffer(Some(&self.vertices.0), 0, 0)?;
                encoder.set_vertex_buffer(Some(&self.vertices.1), 0, 1)?;
                encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)?;
                Ok(())
            };
            draws().unwrap_or_else(|error: crate::Error| panic!("{name}: a draw: {error}"));
            encoder.end_encoding();
            let clear = work.render_command_encoder(&draw::pass(&self.over.2, None));
            (clear.unwrap_or_else(|error| panic!("{name}: a clear: {error}"))).end_encoding();
            let mut blit = work.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(&self.over.1, 0, to, 0, 256))
                .expect("a copy of what the pass left");
            blit.end_encoding();
            work
        }

        fn committed(&self) -> CommandBuffer {
            let work = self.recorded();
            work.commit().expect("a commit");
            work
        }
    }

    /// One round: `imports` written by the GPU, then by the consumer as that completed, given back,
    /// and freed as `frees` has it while later work runs.
    fn round(
        name: &str,
        device: &Device,
        later: &Later<'_>,
        frees: Frees,
        mut imports: Vec<Import>,
    ) {
        let pool = &device.core().pool;
        let clock = pool.hold_idle_clock();
        let what = format!("{name}: {frees:?}");
        let work = later.queue.command_buffer().expect("a command buffer");
        let mut blit = work.blit_command_encoder().expect("an encoder");
        for (n, import) in imports.iter().enumerate() {
            let block = import.block.as_ref().expect("a block").id;
            let whole = (device.new_buffer(block, 0, import.len, None)).expect("a buffer");
            blit.fill_buffer(&whole, 0..import.len, 0xee)
                .expect("a fill");
            let (pages, len) = (import.pages.clone(), import.len as usize);
            work.add_completed_handler(move |_| pages.write(n, len))
                .expect("a handler");
        }
        blit.end_encoding();
        work.commit().expect("a commit");
        // What records as the blocks go keeps their frees waiting.
        let mut open = Some(later.recorded());
        finished(name, &work);
        drop(work);
        for import in &mut imports {
            drop(import.block.take());
        }
        pool.await_pass();
        // The frees each bound makes, with work running before, during and after them.
        let mut running = vec![later.committed()];
        match frees {
            Frees::Second => clock.advance(SECOND),
            Frees::Pieces | Frees::Bytes => {
                assert!(imports[0].released(), "{what}: the oldest past the bound");
            }
            Frees::Call => {
                // Memory of the later work's own may go with them.
                assert!(device.free_given_back() >= imports.len(), "{what}");
            }
            Frees::Submit => {}
        }
        running.push(later.committed());
        if let Some(open) = open.take() {
            open.commit().expect("a commit");
            running.push(open);
        }
        let check = |imports: &[Import], when: &str| {
            for (n, import) in imports.iter().enumerate() {
                let changed = import.pages.changed(n, import.len as usize);
                assert_eq!(changed, None, "{what}: import {n}: a byte changed, {when}");
            }
        };
        within("every release", || {
            running.push(later.committed());
            if running.len() > 6 {
                finished(name, &running.remove(0));
            }
            imports.iter().all(Import::released)
        });
        check(&imports, "at its release");
        for work in &running {
            finished(name, work);
        }
        check(&imports, "after the later work");
        drop(clock);
        println!("handed back: {what}: {} imports unchanged", imports.len());
        for import in imports {
            import.free(&what);
        }
    }

    #[test]
    fn no_byte_of_an_import_changes_once_its_work_completed() {
        each_device(|name, _, device| {
            let later = Later::new(name, &device);
            // What the device makes at its first work of each kind is made.
            finished(name, &later.committed());
            let rounds = [
                Frees::Second,
                Frees::Pieces,
                Frees::Bytes,
                Frees::Call,
                Frees::Submit,
            ];
            for frees in rounds {
                let (count, len) = frees.imports();
                match device.core().imports.host.as_ref() {
                    Some(&(_, alignment)) => {
                        let len = len.next_multiple_of(alignment);
                        let imports = (0..count).map(|_| Import::host(&device, len, alignment));
                        round(name, &device, &later, frees, imports.collect());
                    }
                    None => skipped(name, "imports no host memory"),
                }
                #[cfg(target_os = "linux")]
                {
                    let imports = (0..count).map(|_| Import::dma_buf(name, &device, len));
                    if let Some(imports) = imports.collect() {
                        round(name, &device, &later, frees, imports);
                    }
                }
            }
        });
    }
}
