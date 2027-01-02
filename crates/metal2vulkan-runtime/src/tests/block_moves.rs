//! Blocks moved into another block's dma-buf ([`crate::Device::move_blocks`]): which moves are
//! refused, and on every Linux device of the cfg's kind that binds dma-bufs into a sparse buffer:
//! that blocks over scattered pages, moved into one dma-buf of the same pages with a spare page
//! named many times between them, keep their addresses and captures and are read and written exact
//! by blits and by a kernel, and found by address, before and after, moved once and again; that
//! the imports they leave
//! are freed, each block's release runs at its own end, and the common import's after its last
//! block; that a move is refused with nothing changed while a submission is in flight; that
//! blocks move between the commits of another thread; and that the device's end frees them moved.

#[cfg(unix)]
use crate::import::{check_move, Member, Onto};
#[cfg(unix)]
use crate::BlockMoveRefused;

/// Each cause a member alone gives, and the edges of the range.
#[cfg(unix)]
#[test]
fn a_block_moves_only_whole_at_a_granule_into_a_like_import() {
    const G: u64 = 0x10000;
    let onto = Onto {
        len: 4 * G,
        memory_type: Some(3),
        granule: G,
    };
    let member = |len, sparse, memory_type, repeated| Member {
        len,
        sparse,
        memory_type,
        repeated,
    };
    let plain = member(2 * G, true, Some(3), false);
    assert_eq!(check_move(&onto, &plain, 0), Ok(()));
    assert_eq!(check_move(&onto, &plain, 2 * G), Ok(()));
    let range = |offset| {
        let (bytes, len) = (2 * G, 4 * G);
        Err(BlockMoveRefused::Range { offset, bytes, len })
    };
    assert_eq!(check_move(&onto, &plain, 3 * G), range(3 * G));
    let last = u64::MAX - G + 1;
    assert_eq!(check_move(&onto, &plain, last), range(last));
    assert_eq!(
        check_move(&onto, &plain, G / 2),
        Err(BlockMoveRefused::Offset {
            offset: G / 2,
            granule: G
        })
    );
    for (refused, cause) in [
        (
            member(2 * G, false, Some(3), false),
            BlockMoveRefused::NotSparse,
        ),
        (
            member(2 * G, true, Some(3), true),
            BlockMoveRefused::Repeated,
        ),
        (
            member(2 * G, true, Some(4), false),
            BlockMoveRefused::MemoryType,
        ),
    ] {
        assert_eq!(check_move(&onto, &refused, 0), Err(cause));
    }
}

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, finished, ran, Ends, PATIENCE};
    use crate::tests::compute::on_device::{add, WORDS};
    use crate::tests::draw::on_device::bytes_of;
    use crate::tests::import::on_device::{memfd, releasing, udmabuf_runs, wait_until};
    use crate::tests::skips::skipped;
    use crate::{
        Block, BlockId, BlockMoveRefused, Buffer, CommandQueue, Device, DispatchType, Error,
        Gauges, Limit, MemoryClass, Refusal,
    };
    use std::fs::File;
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    const PAGE: u64 = 4096;

    /// The pages of a memfd as a virtual machine's memory: the blocks' pages lie scattered over
    /// it, and `bytes` are what it holds.
    struct Pages {
        memfd: OwnedFd,
        file: File,
        bytes: Vec<u8>,
        /// A block's unit: a multiple of the device's granule, of some pages.
        unit: u64,
    }

    impl Pages {
        /// A memfd of 8 units, each word its own.
        fn new(granule: u64) -> Pages {
            let unit = granule.next_multiple_of(4 * PAGE);
            let memfd = memfd(8 * unit);
            let file = File::from(memfd.try_clone().expect("the memfd"));
            let bytes: Vec<u8> = (0..8 * unit as u32 / 4)
                .flat_map(|word| (word.wrapping_mul(0x9e37_79b1) ^ 0x5a5a_5a5a).to_le_bytes())
                .collect();
            file.write_all_at(&bytes, 0).expect("the memfd's bytes");
            Pages {
                memfd,
                file,
                bytes,
                unit,
            }
        }

        /// The scattered pages, by their offsets in the memfd, of `units` units from unit `first`.
        fn scattered(&self, first: u64, units: u64) -> Vec<u64> {
            // Prime to the memfd's page count, a power of two.
            const STRIDE: u64 = 7919;
            let (each, all) = (self.unit / PAGE, 8 * self.unit / PAGE);
            assert!(all.is_power_of_two());
            (first * each..(first + units) * each)
                .map(|page| page * STRIDE % all * PAGE)
                .collect()
        }

        /// One spare page, named for a whole unit.
        fn spare(&self) -> Vec<u64> {
            vec![self.scattered(7, 1)[0]; (self.unit / PAGE) as usize]
        }

        /// A dma-buf of `pages` in order, with its length.
        fn dma_buf(&self, pages: &[u64]) -> Option<(OwnedFd, u64)> {
            let runs: Vec<_> = pages.iter().map(|&at| (at, PAGE)).collect();
            Some((udmabuf_runs(&self.memfd, &runs)?, pages.len() as u64 * PAGE))
        }

        /// The memfd holds `bytes`.
        fn held(&self, what: &str) {
            let mut now = vec![0; self.bytes.len()];
            (self.file.read_exact_at(&mut now, 0)).expect("the memfd's bytes");
            let wrong = (0..now.len()).find(|&at| now[at] != self.bytes[at]);
            assert_eq!(wrong, None, "{what}: the memfd's bytes");
        }
    }

    /// A block over scattered pages, its buffer and its release's flag.
    struct Moved {
        block: Block,
        buffer: Buffer,
        pages: Vec<u64>,
        released: Arc<AtomicBool>,
    }

    impl Moved {
        /// Over `pages` in `cuts` dma-bufs.
        fn new(name: &str, device: &Device, all: &Pages, pages: Vec<u64>, cuts: usize) -> Moved {
            let chunks: Vec<_> = (pages.chunks(pages.len() / cuts))
                .map(|part| all.dma_buf(part).expect("a dma-buf"))
                .collect();
            let len = pages.len() as u64 * PAGE;
            let (release, released) = releasing();
            let (block, _) = (device.import_dma_bufs(chunks, len, release))
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            Moved {
                block,
                buffer,
                pages,
                released,
            }
        }

        fn released(&self) -> bool {
            self.released.load(Ordering::SeqCst)
        }

        /// The block's bytes as `all` holds them.
        fn bytes(&self, all: &Pages) -> Vec<u8> {
            (self.pages.iter())
                .flat_map(|&at| &all.bytes[at as usize..(at + PAGE) as usize])
                .copied()
                .collect()
        }

        /// Writes `bytes` at the block's byte `at` into `all`'s record of the memfd.
        fn note(&self, all: &mut Pages, at: u64, bytes: &[u8]) {
            for (at, &byte) in (at..).zip(bytes) {
                all.bytes[(self.pages[(at / PAGE) as usize] + at % PAGE) as usize] = byte;
            }
        }

        /// Commands read every byte of the block exact, then a kernel reads its last words and
        /// writes its first, and a blit writes across its first two pages, each landing in the
        /// memfd's pages it names and nowhere else.
        fn exact(&self, name: &str, device: &Device, queue: &CommandQueue, all: &mut Pages) {
            let len = self.buffer.length();
            let (_out_block, out) = shared(device, len);
            let (_from_block, from) = shared(device, 512);
            let next: Vec<u8> = (0..512).map(|at| (at * 7 % 251) as u8 ^ 0xa5).collect();
            write_bytes(&from, &next);
            let state = add(device);
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder = commands.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&self.buffer, 0, &out, 0, len))
                .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
            encoder.end_encoding();
            let mut encoder =
                (commands.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            let words = WORDS as u64 * 4;
            encoder
                .set_buffer(Some(&self.buffer), len - words, 0)
                .expect("a");
            let b: Vec<u8> = (0..WORDS as u32)
                .flat_map(|i| (1000 + i).to_le_bytes())
                .collect();
            encoder.set_bytes(&b, 1).expect("b");
            encoder.set_buffer(Some(&self.buffer), 0, 2).expect("o");
            (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            let mut encoder = commands.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&from, 0, &self.buffer, PAGE - 256, 512))
                .unwrap_or_else(|error| panic!("{name}: the write: {error}"));
            encoder.end_encoding();
            ran(name, &commands);

            let before = self.bytes(all);
            let got = bytes_of(&out);
            let wrong = (0..got.len()).find(|&at| got[at] != before[at]);
            assert_eq!(wrong, None, "{name}: the bytes read through the block");
            let sums: Vec<u8> = (before[(len - words) as usize..].as_chunks::<4>().0.iter())
                .zip(b.as_chunks::<4>().0)
                .flat_map(|(&a, &b)| {
                    (u32::from_le_bytes(a).wrapping_add(u32::from_le_bytes(b))).to_le_bytes()
                })
                .collect();
            self.note(all, 0, &sums);
            self.note(all, PAGE - 256, &next);
            all.held(name);
        }
    }

    fn shared(device: &Device, len: u64) -> (Block, Buffer) {
        let block = (device.take_block(MemoryClass::Shared, len)).expect("a Shared block");
        let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        (block, buffer)
    }

    fn write_bytes(buffer: &Buffer, bytes: &[u8]) {
        let pointer = buffer.contents().expect("a Shared buffer");
        assert_eq!(bytes.len() as u64, buffer.length());
        // SAFETY: the buffer is Shared, alive and `bytes`' length, and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), pointer.as_ptr(), bytes.len()) };
    }

    /// Whether `result` refuses a move as one that came while work was in flight.
    fn in_flight(result: &Result<(), Error>) -> bool {
        matches!(
            result,
            Err(Error::Refused(Refusal::BlockMove {
                cause: BlockMoveRefused::InFlight,
                ..
            }))
        )
    }

    /// Moves once nothing is in flight: the runtime may have a submission of its own there.
    pub(crate) fn moved(name: &str, device: &Device, onto: &Block, moves: &[(BlockId, u64)]) {
        let deadline = Instant::now() + PATIENCE;
        loop {
            let result = device.move_blocks(onto, moves);
            if !in_flight(&result) || Instant::now() >= deadline {
                return result.unwrap_or_else(|error| panic!("{name}: a move: {error}"));
            }
            std::thread::yield_now();
        }
    }

    /// One dma-buf's import, for blocks to move into, with its release's flag.
    fn onto(
        name: &str,
        device: &Device,
        all: &Pages,
        pages: &[Vec<u64>],
    ) -> (Block, Arc<AtomicBool>) {
        let (fd, len) = all.dma_buf(&pages.concat()).expect("a dma-buf");
        let (release, released) = releasing();
        let (block, _) = (device.import_dma_buf((fd, len), len, release))
            .unwrap_or_else(|error| panic!("{name}: the dma-buf to move into: {error}"));
        (block, released)
    }

    /// The device's granule, with the memfd; `None`, said, where the device or the host has none.
    fn pages(name: &str, device: &Device) -> Option<Pages> {
        let Some(granule) = device.dma_buf_granule() else {
            skipped(name, "binds no dma-buf into a sparse buffer");
            return None;
        };
        let all = Pages::new(granule);
        let Some((fd, len)) = all.dma_buf(&all.spare()) else {
            skipped(name, "no /dev/udmabuf here");
            return None;
        };
        match device.import_dma_buf((fd, len), len, None) {
            Ok((block, _)) => drop(block),
            Err(Error::Limit(Limit::ImportType { .. } | Limit::ImportCoherence { .. })) => {
                skipped(name, "no type taken for the dma-buf");
                return None;
            }
            Err(error) => panic!("{name}: an import: {error}"),
        }
        let core = device.core();
        wait_until(device, "the trial import's free", || {
            core.counters.gauges().imports == 0
        });
        Some(all)
    }

    /// Three blocks, the first over two dma-bufs, move into one dma-buf, and two of them on into
    /// another, as the module's words say.
    #[test]
    fn every_device_moves_blocks_into_one_dma_buf_and_reads_them_exact() {
        each_device(|name, _, device| {
            let Some(mut all) = pages(name, &device) else {
                return;
            };
            let (unit, counters) = (all.unit, device.counters());
            let queue = device.new_command_queue(4).expect("a queue");
            let imports = || counters.gauges().imports;
            let none = imports();
            let a = Moved::new(name, &device, &all, all.scattered(0, 2), 2);
            let b = Moved::new(name, &device, &all, all.scattered(2, 1), 1);
            let c = Moved::new(name, &device, &all, all.scattered(3, 1), 1);
            for block in [&a, &b, &c] {
                block.exact(name, &device, &queue, &mut all);
            }
            let of = |m: &Moved| {
                let capture = m.block.capture_info();
                let found = (device.block_addresses()).find(m.buffer.gpu_address() + 9);
                let (id, rest) = (m.block.id, m.block.len - 9);
                assert_eq!(
                    found.map(|at| (at.block, at.offset, at.rest)),
                    Some((id, 9, rest)),
                    "{name}: found by its address"
                );
                (
                    m.block.gpu_address,
                    m.block.len,
                    m.buffer.gpu_address(),
                    capture.map_err(|error| error.to_string()),
                )
            };
            let was = [&a, &b, &c].map(of);
            let layout = [
                all.spare(),
                a.pages.clone(),
                all.spare(),
                b.pages.clone(),
                c.pages.clone(),
            ];
            let (first, first_released) = onto(name, &device, &all, &layout);
            assert_eq!(imports(), none + 5, "{name}: four imports and the first's");
            let binds = || counters.metrics().sparse_binds;
            let bound = binds();

            // Refused, with nothing bound.
            let (pooled, _pooled_buffer) = shared(&device, unit);
            let cause = |onto: &Block, moves: &[(BlockId, u64)]| {
                let deadline = Instant::now() + PATIENCE;
                loop {
                    match device.move_blocks(onto, moves) {
                        Err(Error::Refused(Refusal::BlockMove { block, cause })) => {
                            if cause != BlockMoveRefused::InFlight || Instant::now() >= deadline {
                                return (block, cause);
                            }
                            std::thread::yield_now();
                        }
                        other => panic!("{name}: {other:?}"),
                    }
                }
            };
            let (a_id, b_id, gone_id) = (a.block.id, b.block.id, pooled.id);
            assert_eq!(
                cause(&pooled, &[(a.block.id, 0)]),
                (pooled.id, BlockMoveRefused::Onto)
            );
            assert_eq!(
                cause(&first, &[(a.block.id, unit), (pooled.id, 0)]),
                (pooled.id, BlockMoveRefused::NotSparse)
            );
            assert_eq!(
                cause(&first, &[(a.block.id, unit), (a.block.id, unit)]),
                (a_id, BlockMoveRefused::Repeated)
            );
            let (offset, granule) = (unit + 512, device.dma_buf_granule().expect("the granule"));
            assert_eq!(
                cause(&first, &[(a.block.id, unit), (b.block.id, offset)]),
                (b_id, BlockMoveRefused::Offset { offset, granule })
            );
            let (bytes, len) = (2 * unit, 6 * unit);
            let offset = 5 * unit;
            assert_eq!(
                cause(&first, &[(a.block.id, offset)]),
                (a_id, BlockMoveRefused::Range { offset, bytes, len })
            );
            let gone = device
                .new_buffer(pooled.id, 0, 512, None)
                .expect("a buffer");
            drop(pooled);
            assert_eq!(
                cause(&first, &[(gone_id, 0)]),
                (gone_id, BlockMoveRefused::Gone),
                "{name}: a block of the pool whose handle is gone"
            );
            drop(gone);
            (device.move_blocks(&first, &[])).expect("a move of no block");

            // A submission waits in the driver, behind a bind only the host lets go: refused, and
            // it reads the block as before.
            let core = device.core();
            let sparse = (core.imports.sparse.as_ref()).expect("the granule's binding");
            let gate = sparse.gate_binds(&core.device);
            let other = Moved::new(name, &device, &all, all.scattered(6, 1), 1);
            let commands = queue.command_buffer().expect("a command buffer");
            let (_out_block, out) = shared(&device, unit);
            let mut encoder = commands.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&b.buffer, 0, &out, 0, unit)).expect("a copy");
            encoder.end_encoding();
            let sent = counters.metrics().submissions;
            commands.commit().expect("a commit");
            let deadline = Instant::now() + PATIENCE;
            while counters.metrics().submissions == sent && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let refused = device.move_blocks(&first, &[(b.block.id, 4 * unit)]);
            gate.open();
            finished(name, &commands);
            drop((gate, other));
            wait_until(&device, "the other block's import", || {
                imports() == none + 5
            });
            assert!(in_flight(&refused), "{name}: in flight: {refused:?}");
            assert!(
                bytes_of(&out) == b.bytes(&all),
                "{name}: the copy in flight"
            );
            assert_eq!(binds(), bound + 1, "{name}: no refused move bound");

            moved(
                name,
                &device,
                &first,
                &[(a.block.id, unit), (b.block.id, 4 * unit)],
            );
            moved(name, &device, &first, &[(c.block.id, 5 * unit)]);
            assert_eq!(binds(), bound + 3, "{name}: one bind a move");
            wait_until(&device, "the imports left", || imports() == none + 1);
            assert_eq!([&a, &b, &c].map(of), was, "{name}: moved");
            for block in [&a, &b, &c] {
                block.exact(name, &device, &queue, &mut all);
                assert!(!block.released(), "{name}: a release at a move");
            }

            // The first dma-buf's handle goes; two blocks move on, and its import lives while the
            // third stays.
            drop(first);
            let layout = [c.pages.clone(), all.spare(), a.pages.clone()];
            let (second, second_released) = onto(name, &device, &all, &layout);
            moved(
                name,
                &device,
                &second,
                &[(a.block.id, 2 * unit), (c.block.id, 0)],
            );
            drop(second);
            assert_eq!([&a, &b, &c].map(of), was, "{name}: moved again");
            for block in [&c, &a, &b] {
                block.exact(name, &device, &queue, &mut all);
            }
            assert_eq!(imports(), none + 2, "{name}: two imports for three blocks");
            let flags = [&first_released, &second_released];
            let ran = || flags.map(|flag| flag.load(Ordering::SeqCst));
            assert_eq!(ran(), [false, false], "{name}: the dma-bufs in use");

            let Moved {
                block,
                buffer,
                released,
                ..
            } = b;
            drop((block, buffer));
            wait_until(&device, "the first dma-buf's release", || {
                released.load(Ordering::SeqCst) && ran()[0]
            });
            assert_eq!(imports(), none + 1, "{name}: the first dma-buf's import");
            assert!(!a.released() && !ran()[1], "{name}: the others stay");
            let released = Arc::clone(&a.released);
            drop(a);
            wait_until(&device, "a moved block's release", || {
                released.load(Ordering::SeqCst)
            });
            assert!(!ran()[1], "{name}: the second dma-buf still holds a block");
            c.exact(name, &device, &queue, &mut all);

            // A block its buffer alone holds moves by its number, and one gone does not.
            let (c_id, c_pages, c_bytes) = (c.block.id, c.pages.clone(), c.bytes(&all));
            let Moved {
                block,
                buffer,
                released,
                ..
            } = c;
            drop(block);
            let (third, third_released) = onto(name, &device, &all, &[c_pages]);
            moved(name, &device, &third, &[(c_id, 0)]);
            assert_eq!(cause(&third, &[(a_id, 0)]), (a_id, BlockMoveRefused::Gone));
            drop(third);
            wait_until(&device, "the second dma-buf's release", || ran()[1]);
            let (_read_block, read) = shared(&device, unit);
            let copies = queue.command_buffer().expect("a command buffer");
            let mut encoder = copies.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&buffer, 0, &read, 0, unit)).expect("a copy");
            encoder.end_encoding();
            crate::tests::command::on_device::ran(name, &copies);
            assert!(bytes_of(&read) == c_bytes, "{name}: moved by its number");

            // The device ends with one moved.
            drop((commands, copies, out, _out_block, read, _read_block));
            drop((_pooled_buffer, queue));
            drop((buffer, device));
            assert!(
                released.load(Ordering::SeqCst) && third_released.load(Ordering::SeqCst),
                "{name}: the releases by the device's end"
            );
            assert_eq!(counters.gauges(), Gauges::default(), "{name}: its gauges");
            println!(
                "block_moves: {name}: three blocks of {unit}-byte units over four imports moved \
                 into one and on into another, exact before and after"
            );
        });
    }

    /// A block moves back and forth between two dma-bufs of its pages while another thread commits
    /// command buffers that read it: each reads every byte exact, whichever side of a move its
    /// submission falls on, and moves come between them.
    #[test]
    fn every_device_moves_a_block_between_another_threads_commits() {
        const COMMITS: usize = 200;
        each_device(|name, _, device| {
            let Some(all) = pages(name, &device) else {
                return;
            };
            let a = Moved::new(name, &device, &all, all.scattered(0, 2), 1);
            let targets = [
                vec![a.pages.clone(), all.spare()],
                vec![all.spare(), a.pages.clone()],
            ]
            .map(|layout| onto(name, &device, &all, &layout).0);
            let expected = a.bytes(&all);
            let over = AtomicBool::new(false);
            let (moves, refused) = std::thread::scope(|scope| {
                let ends = Ends(&over);
                let mover = scope.spawn(|| {
                    let (mut moves, mut refused) = (0usize, 0usize);
                    while !over.load(Ordering::SeqCst) {
                        let side = moves % 2;
                        let result = (device)
                            .move_blocks(&targets[side], &[(a.block.id, side as u64 * all.unit)]);
                        match result {
                            Ok(()) => moves += 1,
                            refusal if in_flight(&refusal) => refused += 1,
                            Err(error) => panic!("{name}: a move: {error}"),
                        }
                        std::thread::yield_now();
                    }
                    (moves, refused)
                });
                let queue = device.new_command_queue(4).expect("a queue");
                let len = a.buffer.length();
                let (_out_block, out) = shared(&device, len);
                let mut wrong = None;
                for commit in 0..COMMITS {
                    write_bytes(&out, &vec![0; len as usize]);
                    let commands = queue.command_buffer().expect("a command buffer");
                    let mut encoder = commands.blit_command_encoder().expect("an encoder");
                    (encoder.copy_from_buffer_to_buffer(&a.buffer, 0, &out, 0, len))
                        .expect("a copy");
                    encoder.end_encoding();
                    commands.commit().expect("a commit");
                    finished(name, &commands);
                    if bytes_of(&out) != expected {
                        wrong.get_or_insert(commit);
                    }
                }
                drop(ends);
                let counted = mover.join().expect("the mover");
                assert_eq!(
                    wrong, None,
                    "{name}: the first commit that read wrong bytes"
                );
                counted
            });
            assert!(moves > 0, "{name}: no move between the commits");
            println!(
                "block_moves: {name}: {moves} moves beside {COMMITS} commits, {refused} refused \
                 with work in flight, every read exact"
            );
        });
    }
}
