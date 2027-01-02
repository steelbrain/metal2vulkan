//! Which block a GPU address lies in ([`crate::BlockAddresses`]): over ranges made up here, that an
//! address is found in the one block that holds it, that a block's end is the next one's start,
//! that a block given back is not found and one taken later at the same address is, on another
//! thread too, that a change costs a reader one copy of the list and no call more, and that changes
//! no reader asks for leave no long list; and on every device of the cfg's kind the same for blocks
//! of the pool, imported host memory and exported blocks. `block_moves` asks for blocks of
//! dma-bufs, before and after a move.

use crate::addresses::Table;
use crate::{BlockAddress, BlockId};
use std::sync::{mpsc, Arc};

const LEN: u64 = 1 << 16;

fn place(block: u64, offset: u64, rest: u64) -> Option<BlockAddress> {
    let block = BlockId(block);
    Some(BlockAddress {
        block,
        offset,
        rest,
    })
}

#[test]
fn an_address_is_found_in_the_block_that_holds_it() {
    const AT: u64 = 0x7f00_0000_0000;
    let table = Arc::<Table>::default();
    let mut reader = table.reader();
    for address in [0, 1, AT, u64::MAX] {
        assert_eq!(reader.find(address), None, "no block: {address:#x}");
    }
    // Taken out of order: 2 touches 1, and 3 stands alone at the top of the address space.
    let top = u64::MAX - LEN + 1;
    table.claimed(top, LEN, BlockId(3));
    table.claimed(AT + LEN, 2 * LEN, BlockId(2));
    table.claimed(AT, LEN, BlockId(1));
    let found = [
        (AT - 1, None),
        (AT, place(1, 0, LEN)),
        (AT + 5, place(1, 5, LEN - 5)),
        (AT + LEN - 1, place(1, LEN - 1, 1)),
        // The end of block 1 is block 2's first byte.
        (AT + LEN, place(2, 0, 2 * LEN)),
        (AT + 3 * LEN - 1, place(2, 2 * LEN - 1, 1)),
        (AT + 3 * LEN, None),
        (top - 1, None),
        (top, place(3, 0, LEN)),
        (u64::MAX, place(3, LEN - 1, 1)),
        (0, None),
    ];
    for &(before, _) in &found {
        for &(address, expected) in &found {
            // Whatever the last address was.
            reader.find(before);
            assert_eq!(
                reader.find(address),
                expected,
                "{address:#x} after {before:#x}"
            );
        }
    }
    table.close();
    for &(address, _) in &found {
        assert_eq!(reader.find(address), None, "closed: {address:#x}");
    }
    drop(table);
    assert_eq!(reader.find(AT), None, "the device is gone");
}

/// Each change costs a reader one copy, taken at its next `find`, however many changes there were;
/// two readers share one copy; and a `find` with no change before it takes none, found or not.
#[test]
fn a_reader_takes_the_lock_once_after_a_change() {
    let table = Arc::<Table>::default();
    let blocks = 300;
    for block in 1..=blocks {
        table.claimed(block * LEN, LEN, BlockId(block));
    }
    let (mut reader, mut other) = (table.reader(), table.reader());
    let all = |reader: &mut crate::BlockAddresses| {
        for block in (1..=blocks).rev().chain(1..=blocks) {
            assert_eq!(reader.find(block * LEN + 9), place(block, 9, LEN - 9));
            assert_eq!(reader.find((blocks + 2) * LEN), None);
        }
    };
    all(&mut reader);
    all(&mut other);
    assert_eq!((reader.copies, other.copies), (1, 1), "its making's own");
    table.claimed((blocks + 1) * LEN, LEN, BlockId(blocks + 1));
    table.released((blocks + 1) * LEN, BlockId(blocks + 1));
    all(&mut reader);
    all(&mut reader);
    assert_eq!((reader.copies, other.copies), (2, 1));
    all(&mut other);
    assert_eq!((reader.copies, other.copies), (2, 2));
}

/// Changes no reader asks for, in no order of the addresses: the device's list stays as long as the
/// blocks are many, and a reader made then finds what is there.
#[test]
fn a_list_no_reader_asks_for_stays_short() {
    let table = Arc::<Table>::default();
    let (held, last) = (500, 10_000);
    // Every start once in `held`, out of order.
    let at = |block: u64| (1 + block * 7 % held) * LEN;
    for block in 0..last {
        if block >= held {
            table.released(at(block - held), BlockId(1 + block - held));
        }
        table.claimed(at(block), LEN, BlockId(1 + block));
        assert!(table.held() <= 2 * held as usize + 257, "{}", table.held());
    }
    let mut reader = table.reader();
    for block in last - held..last {
        assert_eq!(reader.find(at(block)), place(1 + block, 0, LEN));
    }
    assert_eq!(table.held(), held as usize);
    for block in last - held..last {
        table.released(at(block), BlockId(1 + block));
        assert_eq!(reader.find(at(block)), None);
    }
    assert_eq!(table.held(), 0);
}

/// Blocks given back and taken in turn at one address by one thread, and looked up on another that
/// hears of each through a channel: always the one that is alive, and none between two.
#[test]
fn a_block_taken_on_another_thread_at_an_old_address_is_found_by_its_own_number() {
    const AT: u64 = 0x10_0000;
    let table = Arc::<Table>::default();
    let mut reader = table.reader();
    let (say, heard) = mpsc::channel();
    let (answer, answered) = mpsc::channel();
    let maker = std::thread::spawn({
        let table = Arc::clone(&table);
        move || {
            for block in 1..=2000 {
                table.claimed(AT, LEN, BlockId(block));
                say.send(Some(block)).expect("a listener");
                answered.recv().expect("an answer");
                table.released(AT, BlockId(block));
                say.send(None).expect("a listener");
                answered.recv().expect("an answer");
            }
        }
    });
    let mut rounds = 0;
    for alive in heard {
        let expected = alive.and_then(|block| place(block, 7, LEN - 7));
        assert_eq!(reader.find(AT + 7), expected, "{alive:?}");
        rounds += 1;
        answer.send(()).expect("the maker");
    }
    maker.join().expect("the maker's end");
    assert_eq!(rounds, 4000);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{place, LEN};
    use crate::tests::command::on_device::each_device;
    use crate::tests::import::on_device::HostImport;
    use crate::tests::skips::skipped;
    use crate::{Block, BlockAddresses, Device, ExportHandle, MemoryClass};
    use std::sync::mpsc;

    fn take(name: &str, device: &Device, class: MemoryClass) -> Block {
        (device.take_block(class, LEN)).unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"))
    }

    /// The first, an inner and the last byte of `block`, which starts at `start`, are found in it.
    fn found(name: &str, reader: &mut BlockAddresses, block: &Block, start: u64) {
        let (id, len) = (block.id.get(), block.len);
        for offset in [0, 4, len / 2 + 1, len - 1] {
            assert_eq!(
                reader.find(start + offset),
                place(id, offset, len - offset),
                "{name}: byte {offset} of {block:?}"
            );
        }
    }

    /// Blocks of the pool, by every byte tried; the end of one is the start of the next where they
    /// touch, as blocks taken one after another from one allocation do; a block whose handle is
    /// gone is not found, though a buffer keeps its memory, nor is anything once the device is torn
    /// down, by a reader that outlives it beside a handle that does.
    #[test]
    fn every_device_finds_the_block_of_an_address() {
        each_device(|name, _, device| {
            let mut reader = device.block_addresses();
            for class in [MemoryClass::Private, MemoryClass::Shared] {
                let mut blocks: Vec<_> = (0..6).map(|_| take(name, &device, class)).collect();
                let start = |block: &Block| block.gpu_address.expect("a pool block's address");
                blocks.sort_by_key(|block| start(block));
                for block in &blocks {
                    found(name, &mut reader, block, start(block));
                }
                let mut touching = 0;
                for pair in blocks.windows(2) {
                    let (end, next) = (start(&pair[0]) + pair[0].len, &pair[1]);
                    if end == start(next) {
                        let expected = place(next.id.get(), 0, next.len);
                        assert_eq!(reader.find(end), expected, "{name}: an end");
                        touching += 1;
                    }
                }
                assert!(touching > 0, "{name}: no two {class:?} blocks touch");

                let block = blocks.pop().expect("six blocks");
                let buffer = (device.new_buffer(block.id, 256, 512, None)).expect("a buffer");
                let (id, len) = (block.id.get(), block.len);
                let address = buffer.gpu_address();
                assert_eq!(reader.find(address), place(id, 256, len - 256), "{name}");
                let copies = reader.copies;
                drop(block);
                assert_eq!(reader.find(address), None, "{name}: a block given back");
                assert_eq!(reader.copies, copies + 1, "{name}: one change");
            }
            for address in [0, 1, u64::MAX] {
                assert_eq!(reader.find(address), None, "{name}: {address:#x}");
            }
            let kept = take(name, &device, MemoryClass::Private);
            let address = kept.gpu_address.expect("an address");
            found(name, &mut reader, &kept, address);
            drop(device);
            assert_eq!(reader.find(address), None, "{name}: after the teardown");
        });
    }

    /// Imported host memory, whose block's info states no address.
    #[test]
    fn every_device_finds_an_imported_block() {
        each_device(|name, _, device| {
            let mut reader = device.block_addresses();
            let Some(import) = HostImport::sized(name, &device, LEN) else {
                return;
            };
            let address = import.buffer.gpu_address();
            found(name, &mut reader, &import.block, address);
            import.end(&device);
            assert_eq!(reader.find(address), None, "{name}: an import let go");
        });
    }

    /// A block of each handle the device exports, whose info states no address.
    #[test]
    fn every_device_finds_an_exported_block() {
        each_device(|name, _, device| {
            let mut reader = device.block_addresses();
            let mut exports = 0;
            for handle in ExportHandle::ALL {
                if !device.core().exports.offers(handle) {
                    continue;
                }
                let (block, _export) = (device.new_exported_block(handle, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
                assert_eq!(block.gpu_address, None, "{name}: {handle:?}");
                let buffer = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
                found(name, &mut reader, &block, buffer.gpu_address());
                exports += 1;
            }
            if exports == 0 {
                skipped(name, "exports no block");
            }
        });
    }

    /// Blocks one thread takes and gives back are found, and not found, on another that hears of
    /// each: most land at the address of the one before.
    #[test]
    fn every_device_finds_the_blocks_another_thread_takes() {
        each_device(|name, _, device| {
            let mut reader = device.block_addresses();
            let (say, heard) = mpsc::channel::<([u64; 3], bool)>();
            let (answer, answered) = mpsc::channel();
            let device = &device;
            let (mut last, mut again) = (0, 0);
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    for _ in 0..200 {
                        let block = take(name, device, MemoryClass::Shared);
                        let address = block.gpu_address.expect("an address");
                        let of = [address, block.id.get(), block.len];
                        say.send((of, true)).expect("a listener");
                        answered.recv().expect("an answer");
                        drop(block);
                        say.send((of, false)).expect("a listener");
                        answered.recv().expect("an answer");
                    }
                });
                for ([address, id, len], alive) in heard {
                    let expected = if alive { place(id, 0, len) } else { None };
                    assert_eq!(reader.find(address), expected, "{name}: {id}, {alive}");
                    again += u32::from(alive && address == last);
                    last = address;
                    answer.send(()).expect("the taker");
                }
            });
            assert!(again > 0, "{name}: no block landed where the last one was");
        });
    }
}
