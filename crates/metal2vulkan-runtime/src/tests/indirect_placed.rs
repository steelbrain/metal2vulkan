//! Indirect command buffers in a block the consumer names
//! (`Device::new_indirect_command_buffer_in`), and kept across a device's end, on every device of
//! the cfg's kind with the extension:
//!
//! - a buffer at an offset of a block, whose bytes a fill ahead of the same commit writes, is reset
//!   and encoded as one of its own block is, draws as its draws direct, and writes no byte outside
//!   the size its size call answers; a block of exactly that size holds one at offset 0; the
//!   records' bytes, copied out and copied back over a buffer made anew at the same place, draw
//!   the same; every place it does not take is refused by name, and the size call refuses what the
//!   making refuses;
//! - on a device with capture and replay, the records' bytes, put back in the block taken again
//!   at its address on the next device of the same physical device, in the same process and in a
//!   new one, draw as they did with nothing encoded there: commands of buffers at their
//!   addresses, one whose fragment buffer is nil, which reads the zeros taken again at theirs, and
//!   one left reset. They draw so in the device's first commit, and where the zeros' bytes held
//!   ones before. The zeros are taken again once, before the first buffer, and from their own
//!   capture alone; a device that made no buffer answers none, and takes none for the question;
//! - the zeros read zero where their block held ones before, in the first commit after them.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::pipeline::address_word;
use crate::ring::SPARE;
use crate::tests::command::on_device::stocked;
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::draw::on_device::{library, pass, read, run, target, Buffers};
use crate::tests::indirect::on_device::{
    descriptor, direct, drawn, each_form, encode, encode_on_cpu, first, flagged, kernel, marks, ok,
    want, words, Scene, N,
};
use crate::tests::labels::Label;
use crate::{
    BlockCaptureInfo, BlockId, Buffer, ComputePipelineState, CullMode, Device, DeviceOptions,
    Error, Gap, IndexBuffer, IndexType, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
    IndirectCommandType, Library, MemoryClass, PhysicalDevice, PixelFormat, PrimitiveType, Refusal,
    RenderPipelineState, SizeAndAlign, TextureUsage, ZerosRefused,
};
use metal2vulkan::pipeline::IndirectDrawLayout;
use metal2vulkan_devtools::engine_dir;

/// The records' offset in their block.
const AT: u64 = 512;
/// The block's bytes past the records that a test watches.
const PAST: u64 = 256;

/// The bytes of `buffer`, copied out by a command buffer of its own.
fn copied_out(name: &str, device: &Device, buffer: &Buffer) -> Vec<u8> {
    let len = buffer.length();
    let mut out = Buffers::sized(device, len);
    let shared = out.of(device, &vec![0; len as usize]);
    copy(name, device, buffer, &shared);
    let contents = shared.contents().expect("a Shared buffer");
    // SAFETY: the buffer holds `len` bytes, and the copy into it completed.
    unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
}

/// All of `from` copied to `to` by a command buffer of its own.
fn copy(name: &str, device: &Device, from: &Buffer, to: &Buffer) {
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut e = ok(name, command_buffer.blit_command_encoder());
    ok(
        name,
        e.copy_from_buffer_to_buffer(from, 0, to, 0, from.length()),
    );
    e.end_encoding();
    run(name, &command_buffer);
}

/// `bytes` copied into `to`.
fn copied_in(name: &str, device: &Device, bytes: &[u8], to: &Buffer) {
    let from = Buffers::sized(device, bytes.len() as u64).of(device, bytes);
    copy(name, device, &from, to);
}

/// `len` bytes of a Private block of `device` at `capture`'s address, or at the pool's first free
/// range, hold ones, and the block is given back.
fn dirtied(name: &str, device: &Device, capture: Option<(&BlockCaptureInfo, &[u8])>, len: u64) {
    let block = ok(
        name,
        match capture {
            Some((&capture, identity)) => device.take_block_replayed(capture, identity),
            None => device.take_block(MemoryClass::Private, len),
        },
    );
    let ones = ok(name, device.new_buffer(block.id, 0, len, None));
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut e = ok(name, command_buffer.blit_command_encoder());
    ok(name, e.fill_buffer(&ones, 0..len, 0xff));
    e.end_encoding();
    run(name, &command_buffer);
}

/// The texels an execution of all of `commands` draws in a command buffer that first copies
/// `records` over them, at `over`.
fn put_back(
    name: &str,
    device: &Device,
    state: &RenderPipelineState,
    commands: &IndirectCommandBuffer,
    (records, over): (&[u8], &Buffer),
) -> Vec<u8> {
    let from = Buffers::sized(device, records.len() as u64).of(device, records);
    let color = target(device, PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut e = ok(name, command_buffer.blit_command_encoder());
    ok(
        name,
        e.copy_from_buffer_to_buffer(&from, 0, over, 0, from.length()),
    );
    e.end_encoding();
    let mut e = ok(
        name,
        command_buffer.render_command_encoder(&pass(&color, None)),
    );
    ok(name, e.set_render_pipeline_state(state));
    e.set_cull_mode(CullMode::None);
    ok(name, e.execute_commands_in_buffer(commands, 0..N));
    e.end_encoding();
    run(name, &command_buffer);
    read(&color, 16)
}

/// `records`, the scene's commands with command 3 reset, with command 1's fragment buffer nil:
/// its word is a reset command's.
fn with_nil(records: &mut [u8]) {
    let layout = IndirectDrawLayout::new(3, 1).expect("a layout");
    let word = |i| {
        let at = (layout.command(i) + u64::from(layout.fragment_slot(0))) as usize;
        at..at + 8
    };
    records.copy_within(word(3), word(1).start);
}

/// Command `i` of scene `s` as its kernel encodes it over a `reset` command: its slots' words, the
/// index token and the indexed draw.
fn encoded_by_hand(layout: &IndirectDrawLayout, s: &Scene, i: u32, reset: &[u8]) -> Vec<u8> {
    let mut command = reset.to_vec();
    let mut write = |at: u32, bytes: &[u8]| {
        command[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    };
    let own = 4 * u64::from(i);
    for (at, address) in [
        (layout.vertex_slot(0), s.marks.gpu_address() + own),
        (layout.vertex_slot(1), s.frame.gpu_address()),
        (layout.vertex_slot(2), s.xy.gpu_address()),
        (layout.fragment_slot(0), s.tints.gpu_address() + own),
    ] {
        write(at, &address_word(address).to_le_bytes());
    }
    write(layout.index(), &s.indices.gpu_address().to_le_bytes());
    let bytes = s.indices.length() as u32;
    write(
        layout.index() + 8,
        &words(&[bytes, IndirectDrawLayout::INDEX_UINT16]),
    );
    write(layout.draw(), &words(&[6, 1, first(i), 4 * i, i]));
    command
}

/// The scene's kernel and render state.
fn states(
    name: &str,
    device: &Device,
    library: &Library,
) -> (ComputePipelineState, RenderPipelineState) {
    let drawing = ("icb_indexed_vertex", "icb_indexed_fragment");
    (
        kernel(name, device, library, "icb_indexed_16"),
        flagged(name, device, library, drawing),
    )
}

/// The texels an execution of all of `commands` draws.
fn executed(
    name: &str,
    device: &Device,
    state: &RenderPipelineState,
    commands: &IndirectCommandBuffer,
) -> Vec<u8> {
    drawn(name, device, state, |e| {
        ok(name, e.execute_commands_in_buffer(commands, 0..N))
    })
}

#[test]
fn every_device_draws_commands_placed_in_a_block_as_their_draws_direct() {
    let Some(indexed) = library(&engine_dir().join("icb_merged_indexed.ll")) else {
        return;
    };
    each_form(Label::IcbPlaced, |name, _, device| {
        let d = descriptor(3, 1);
        if device.core().indirect.is_none() {
            println!("{name}: no form of indirect command buffers");
            return;
        }
        let SizeAndAlign { size, align } =
            ok(name, device.indirect_command_buffer_size_and_align(&d, N));
        let layout = IndirectDrawLayout::new(3, 1).expect("a layout");
        assert_eq!((size, align), (layout.bytes(N), 256), "{name}: the size");
        assert_eq!(
            device
                .core()
                .indirect
                .as_ref()
                .and_then(|i| i.zeros_address()),
            None,
            "{name}: zeros before the first buffer"
        );
        let (kernel, state) = states(name, &device, &indexed);
        let block = ok(name, device.take_block(MemoryClass::Private, 65536));
        let whole = AT + size + PAST;
        // Zeroed ahead of the same commit as the records are written: they come after.
        let around = ok(name, device.new_buffer(block.id, 0, whole, Some(0)));
        let place = |at| device.new_indirect_command_buffer_in(&d, N, block.id, at);
        let placed = ok(name, place(AT));
        assert_eq!(
            Some(placed.gpu_resource_id()),
            block.gpu_address.map(|address| address + AT),
            "{name}: the records' address"
        );
        let reset = copied_out(name, &device, &around);
        let command = |bytes: &[u8], i: u32| {
            let at = (AT + layout.command(i)) as usize;
            bytes[at..at + layout.stride() as usize].to_vec()
        };
        assert!(
            (0..N).all(|i| command(&reset, i) == command(&reset, 0))
                && command(&reset, 0).iter().any(|&byte| byte != 0),
            "{name}: every command reset"
        );
        // The bytes either side of the records are marked, and keep the marks.
        let mut marked = vec![0xa5; whole as usize];
        let records = AT as usize..(AT + size) as usize;
        marked[records.clone()].copy_from_slice(&reset[records.clone()]);
        copied_in(name, &device, &marked, &around);
        let mut buffers = Buffers::new(&device);
        let s = Scene::new(&device, &mut buffers, &placed);
        let at = (&s, &s.xy, 0);
        encode(name, &device, &kernel, &placed, at, N - 1);
        let direct = drawn(name, &device, &state, |e| {
            for i in 0..N - 1 {
                direct(name, e, at, i, 4 * i as i32);
            }
        });
        let drew = executed(name, &device, &state, &placed);
        assert_eq!(drew, direct, "{name}: the placed commands");
        assert_eq!(marks(name, &drew), want(&[0, 1, 2]), "{name}");
        let kept = copied_out(name, &device, &around);
        assert!(
            (kept.iter().enumerate()).all(|(at, &byte)| records.contains(&at) || byte == 0xa5),
            "{name}: a byte outside the records was written"
        );
        assert_ne!(command(&kept, 0), command(&reset, 0), "{name}");
        assert_eq!(command(&kept, 3), command(&reset, 3), "{name}");

        // Made anew at the same place, reset, then its bytes put back.
        drop(placed);
        let anew = ok(name, place(AT));
        let empty = executed(name, &device, &state, &anew);
        assert_eq!(marks(name, &empty), want(&[]), "{name}: reset anew");
        copied_in(name, &device, &kept, &around);
        let again = executed(name, &device, &state, &anew);
        assert_eq!(again, direct, "{name}: the records put back");

        // A block of the size the size call answers, where the largest fills whole blocks.
        let fit = (1..=8192)
            .map(|count| (count, layout.bytes(count)))
            .find(|&(_, bytes)| bytes > 65536)
            .expect("a count past one block");
        let exact = ok(name, device.take_block(MemoryClass::Private, fit.1));
        let of = |count| device.new_indirect_command_buffer_in(&d, count, exact.id, 0);
        assert_eq!(ok(name, of(fit.0)).size(), fit.0, "{name}");

        refusals(name, &device, &d, (block.id, block.len), size);
        println!(
            "{name}: {N} commands placed at byte {AT} of a block, three encoded, draw as their \
             draws direct, and again from their bytes put back"
        );
    });
}

/// What the CPU set of an indirect command buffer the program dropped is written over nothing placed
/// at its bytes since. With commands set and no commit after, the buffer goes, and another is made
/// 256 bytes past its start, before it or at it, whose records are those of one made in a block
/// nothing else used; or a plain buffer that starts zeroed, which reads zeros.
#[test]
fn every_device_writes_no_dropped_command_over_a_buffer_placed_across_it() {
    each_form(Label::IcbPlacedAcross, |name, _, device| {
        if device.core().indirect.is_none() {
            println!("{name}: no form of indirect command buffers");
            return;
        }
        let d = descriptor(3, 1);
        let size = ok(name, device.indirect_command_buffer_size_and_align(&d, N)).size;
        /// What is placed after the drop.
        enum Over {
            Commands,
            Zeros,
        }
        let records = |dropped: Option<u64>, at: u64, over: Over| {
            let block = ok(name, device.take_block(MemoryClass::Private, 65536));
            let place = |at| {
                ok(
                    name,
                    device.new_indirect_command_buffer_in(&d, N, block.id, at),
                )
            };
            if let Some(dropped) = dropped {
                let earlier = place(dropped);
                for i in 0..N {
                    let command = ok(name, earlier.indirect_render_command(i));
                    ok(
                        name,
                        command.draw_primitives(PrimitiveType::Triangle, 1, 2, 3, 4),
                    );
                }
            }
            let (_placed, zero_from) = match over {
                Over::Commands => (Some(place(at)), None),
                Over::Zeros => (None, Some(0)),
            };
            let over = ok(name, device.new_buffer(block.id, at, size, zero_from));
            copied_out(name, &device, &over)
        };
        let fresh = records(None, 256, Over::Commands);
        for (dropped, at) in [(0, 256), (256, 0), (256, 256)] {
            assert!(
                records(Some(dropped), at, Over::Commands) == fresh,
                "{name}: a buffer at {at} holds what was set of one dropped at {dropped}"
            );
            assert!(
                (records(Some(dropped), at, Over::Zeros).iter()).all(|&byte| byte == 0),
                "{name}: zeros at {at} hold what was set of a buffer dropped at {dropped}"
            );
        }
        println!("{name}: what was set of a dropped buffer is written over nothing placed there");
    });
}

/// What the CPU set of a placed indirect command buffer is written for the command buffers that use
/// it and have not committed, though the program dropped its last handle since: one executes its
/// commands, and one copies them to another buffer and executes those. A commit of neither comes
/// between the drop and theirs.
#[test]
fn every_device_draws_the_commands_of_a_buffer_dropped_before_the_commit() {
    let Some(indexed) = library(&engine_dir().join("icb_merged_indexed.ll")) else {
        return;
    };
    each_form(Label::IcbPlacedDropped, |name, _, device| {
        let d = descriptor(3, 1);
        if device.core().indirect.is_none() {
            println!("{name}: no form of indirect command buffers");
            return;
        }
        let state = states(name, &device, &indexed).1;
        let block = ok(name, device.take_block(MemoryClass::Private, 65536));
        let place = |at| {
            ok(
                name,
                device.new_indirect_command_buffer_in(&d, N, block.id, at),
            )
        };
        let (dropped, kept) = (place(0), place(32768));
        let mut buffers = Buffers::new(&device);
        let s = Scene::new(&device, &mut buffers, &dropped);
        let queue = ok(name, device.new_command_queue(4));
        let nothing = || run(name, &ok(name, queue.command_buffer()));
        // What making the buffers and the scene uploads goes first.
        nothing();
        let drawing = |commands: &IndirectCommandBuffer, copied: Option<&IndirectCommandBuffer>| {
            let command_buffer = ok(name, queue.command_buffer());
            if let Some(source) = copied {
                let mut e = ok(name, command_buffer.blit_command_encoder());
                let copy = e.copy_indirect_command_buffer(source, 0..N, commands, 0);
                ok(name, copy);
                e.end_encoding();
            }
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.set_render_pipeline_state(&state));
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(commands, 0..N));
            e.end_encoding();
            (command_buffer, color)
        };
        let executes = drawing(&dropped, None);
        let copies = drawing(&kept, Some(&dropped));
        for i in 0..N - 1 {
            encode_on_cpu(name, &dropped, &s, i, true);
        }
        drop(dropped);
        nothing();
        let direct = drawn(name, &device, &state, |e| {
            for i in 0..N - 1 {
                direct(name, e, (&s, &s.xy, 0), i, 4 * i as i32);
            }
        });
        for (what, (command_buffer, color)) in [("executed", executes), ("copied", copies)] {
            run(name, &command_buffer);
            assert!(read(&color, 16) == direct, "{name}: {what}");
        }
        println!("{name}: a dropped buffer's commands draw what was set of them");
    });
}

#[test]
fn every_device_reads_zeros_through_a_nil_buffer_in_the_first_commit_after_them() {
    let Some(indexed) = library(&engine_dir().join("icb_merged_indexed.ll")) else {
        return;
    };
    each_form(Label::IcbZeros, |name, _, device| {
        if device.core().indirect.is_none() {
            println!("{name}: no form of indirect command buffers");
            return;
        }
        // The pool's first free range, where the zeros and the records go, holds ones.
        dirtied(name, &device, None, 1 << 20);
        let (_, state) = states(name, &device, &indexed);
        let d = descriptor(3, 1);
        let size = ok(name, device.indirect_command_buffer_size_and_align(&d, N)).size;
        let block = ok(name, device.take_block(MemoryClass::Private, 65536));
        let zeroed = || {
            device
                .core()
                .indirect
                .as_ref()
                .expect("the state")
                .zeros_address()
        };
        assert_eq!(zeroed(), None, "{name}: zeros before the first buffer");
        let placed = ok(
            name,
            device.new_indirect_command_buffer_in(&d, N, block.id, 0),
        );
        let zeros = zeroed().expect("the device's zeros");
        let layout = IndirectDrawLayout::new(3, 1).expect("a layout");
        let mut buffers = Buffers::new(&device);
        let s = Scene::new(&device, &mut buffers, &placed);
        let over = ok(name, device.new_buffer(block.id, 0, size, None));
        // The records as the scene's kernel writes them, its commands' addresses the scene's.
        let mut records = layout.header(N, zeros, zeros).to_vec();
        let reset = layout.reset_command(address_word(zeros), zeros);
        records.extend((0..N - 1).flat_map(|i| encoded_by_hand(&layout, &s, i, &reset)));
        records.extend(&reset);
        with_nil(&mut records);
        let drew = put_back(name, &device, &state, &placed, (&records, &over));
        assert_eq!(drew, directly(name, &device, &state, &s), "{name}");
        println!("{name}: a nil fragment buffer reads zeros where the pool's bytes were ones");
    });
}

/// The places commands of `d` do not take, each refused by name, `block` being a Private block of
/// `len` bytes and `size` the records' bytes.
fn refusals(
    name: &str,
    device: &Device,
    d: &IndirectCommandBufferDescriptor,
    (block, len): (BlockId, u64),
    size: u64,
) {
    let refused = |block, at| match device.new_indirect_command_buffer_in(d, N, block, at) {
        Err(Error::Refused(refusal)) => refusal,
        other => panic!(
            "{name}: {block:?} at {at}: {:?}",
            other.err().map(|e| e.to_string())
        ),
    };
    let shared = ok(name, device.take_block(MemoryClass::Shared, 65536));
    assert!(
        matches!(
            refused(shared.id, 0),
            Refusal::PlacedBlock { block, class: MemoryClass::Private } if block == shared.id
        ),
        "{name}: a Shared block"
    );
    assert!(
        matches!(
            refused(block, 128),
            Refusal::PlacedAlignment {
                offset: 128,
                align: 256
            }
        ),
        "{name}: an offset of 128"
    );
    for at in [
        len,
        (len - size).next_multiple_of(256) + 256,
        u64::MAX - 255,
    ] {
        assert!(
            matches!(refused(block, at), Refusal::BufferPastBlock { offset, length, block_len }
                if (offset, length, block_len) == (at, size, len)),
            "{name}: records at {at} of {len} bytes"
        );
    }
    let gone = shared.id;
    drop(shared);
    assert!(
        matches!(
            device.new_indirect_command_buffer_in(d, N, gone, 0),
            Err(Error::NoSuchBlock(id)) if id == gone
        ),
        "{name}: a block given back"
    );
    let mut dispatches = *d;
    dispatches.command_types = IndirectCommandType::CONCURRENT_DISPATCH;
    for (d, count) in [(d, 0), (&dispatches, N)] {
        let made = device.new_indirect_command_buffer_in(d, count, block, 0);
        let sized = device.indirect_command_buffer_size_and_align(d, count);
        match (made.err(), sized.err()) {
            (
                Some(Error::Unsupported(Gap::IndirectCommandBuffers { kind: made })),
                Some(Error::Unsupported(Gap::IndirectCommandBuffers { kind: sized })),
            ) if made == sized => {}
            other => panic!("{name}: {count} commands: {other:?}"),
        }
    }
}

/// What a consumer keeps of a device's commands across its end.
struct Kept {
    identity: Vec<u8>,
    /// The captures of the zeros, the commands' block and the scene's.
    captures: [BlockCaptureInfo; 3],
    /// The records' bytes.
    records: Vec<u8>,
}

/// The records and captures of a device of `physical` that encoded commands 0 to 2 of the scene,
/// command 1 with a nil fragment buffer, once it is torn down; `None`, and a line that says why,
/// for a device that keeps none.
fn encoded(name: &str, physical: &PhysicalDevice, indexed: &Library) -> Option<Kept> {
    let device = ok(name, Device::new(physical, DeviceOptions::default()));
    let d = descriptor(3, 1);
    if device.core().indirect.is_none() {
        println!("icb_replay: {name}: no form of indirect command buffers");
        return None;
    }
    if !device.buffer_device_address_capture_replay() {
        assert!(
            matches!(
                device.indirect_command_zeros(),
                Err(Error::Limit(crate::Limit::NoCaptureReplay { .. }))
            ),
            "{name}: zeros without capture and replay"
        );
        println!("icb_replay: {name}: no capture and replay, nothing taken again");
        return None;
    }
    {
        // The block-maker thread still makes the new device's internals and each class's unit
        // ahead of need, which the gauge must not count here.
        let _stocked = stocked(device.core());
        let blocks = device.counters().gauges().blocks;
        assert_eq!(
            ok(name, device.indirect_command_zeros()),
            None,
            "{name}: zeros before the first buffer"
        );
        assert_eq!(
            device.counters().gauges().blocks,
            blocks,
            "{name}: the question allocates nothing"
        );
    }
    let size = ok(name, device.indirect_command_buffer_size_and_align(&d, N)).size;
    let block = ok(name, device.take_block(MemoryClass::Private, 131_072));
    let placed = ok(
        name,
        device.new_indirect_command_buffer_in(&d, N, block.id, AT),
    );
    let (kernel, state) = states(name, &device, indexed);
    let mut buffers = Buffers::new(&device);
    let s = Scene::new(&device, &mut buffers, &placed);
    encode(name, &device, &kernel, &placed, (&s, &s.xy, 0), N - 1);
    let over = ok(name, device.new_buffer(block.id, AT, size, None));
    let mut records = copied_out(name, &device, &over);
    with_nil(&mut records);
    copied_in(name, &device, &records, &over);
    let zeros = ok(name, device.indirect_command_zeros()).expect("a device's zeros");
    let nil = IndirectDrawLayout::NIL_AT as usize;
    assert_eq!(
        records[nil..nil + 8],
        zeros.gpu_address.to_le_bytes(),
        "{name}: the header's nil buffer"
    );
    let drew = executed(name, &device, &state, &placed);
    assert_eq!(
        drew,
        directly(name, &device, &state, &s),
        "{name}: as encoded"
    );
    let captures = [
        zeros,
        ok(name, block.capture_info()),
        ok(name, buffers.block().capture_info()),
    ];
    let identity = device.replay_identity();
    Some(Kept {
        identity,
        captures,
        records,
    })
}

/// The texels of the kept commands' draws made direct.
fn directly(name: &str, device: &Device, state: &RenderPipelineState, s: &Scene) -> Vec<u8> {
    drawn(name, device, state, |e| {
        let at = (s, &s.xy, 0);
        direct(name, e, at, 0, 0);
        ok(name, e.set_vertex_buffer(Some(&s.marks), 4, 0));
        ok(name, e.set_fragment_buffer(None, 0, 0));
        let indices = IndexBuffer {
            buffer: &s.indices,
            offset: 2 * u64::from(first(1)),
            index_type: IndexType::UInt16,
        };
        ok(
            name,
            e.draw_indexed_primitives(PrimitiveType::Triangle, 6, indices, 1, 4, 1),
        );
        direct(name, e, at, 2, 8);
    })
}

/// Takes `kept` again on a new device of `physical`, which encodes nothing, and draws it in the
/// commit that puts the records back: the device's first, or where `dirty` the first after the
/// zeros' bytes held ones.
fn drawn_again(
    name: &str,
    physical: &PhysicalDevice,
    indexed: &Library,
    kept: &Kept,
    (dirty, at): (bool, &str),
) {
    let device = ok(name, Device::new(physical, DeviceOptions::default()));
    let Kept {
        identity,
        captures: [zeros, block, scene],
        records,
    } = kept;
    let zeros_refused = |capture: &BlockCaptureInfo| match device
        .replay_indirect_command_zeros(*capture, identity)
    {
        Err(Error::Refused(Refusal::IndirectCommandZeros { cause })) => cause,
        other => panic!("{name}: {other:?}"),
    };
    assert_eq!(zeros_refused(scene), ZerosRefused::Capture, "{name}");
    if dirty {
        dirtied(name, &device, Some((zeros, identity)), zeros.len);
    }
    let refused = device.replay_indirect_command_zeros(*zeros, &identity[1..]);
    assert!(
        matches!(refused, Err(Error::Refused(Refusal::ReplayIdentity { .. }))),
        "{name}: {refused:?}"
    );
    ok(name, device.replay_indirect_command_zeros(*zeros, identity));
    assert_eq!(zeros_refused(zeros), ZerosRefused::Made, "{name}");
    assert_eq!(
        ok(name, device.indirect_command_zeros()).map(|zeros| zeros.gpu_address),
        Some(zeros.gpu_address),
        "{name}: the zeros' address"
    );
    let block = ok(name, device.take_block_replayed(*block, identity));
    let scene = ok(name, device.take_block_replayed(*scene, identity));
    // The replays, the zeros' among them, took nothing of the parameter ring, whose next block
    // could lie where a later replay's does. Asked until the ring's lock is free: the block-maker
    // thread holds it for a moment at each of its passes.
    let chunks = loop {
        match device.core().ring.chunks() {
            Some(chunks) => break chunks,
            None => std::thread::yield_now(),
        }
    };
    assert!(
        matches!(chunks, (0, 0) | (1, SPARE)),
        "{name}: the ring after the replays: {chunks:?}"
    );
    let d = descriptor(3, 1);
    let placed = ok(
        name,
        device.new_indirect_command_buffer_in(&d, N, block.id, AT),
    );
    // The scene's buffers at their places again, holding what they held.
    let mut buffers = Buffers::within(scene);
    let s = Scene::new(&device, &mut buffers, &placed);
    let (_, state) = states(name, &device, indexed);
    let len = records.len() as u64;
    let over = ok(name, device.new_buffer(block.id, AT, len, None));
    let drew = put_back(name, &device, &state, &placed, (records, &over));
    assert_eq!(
        drew,
        directly(name, &device, &state, &s),
        "{name}: the commands put back"
    );
    assert_eq!(marks(name, &drew), want(&[0, 1, 2]), "{name}");
    println!("icb_replay: {name}: the commands encoded before draw again {at}");
}

#[test]
fn every_device_with_capture_replay_draws_kept_commands_on_the_next_device() {
    let Some(indexed) = library(&engine_dir().join("icb_merged_indexed.ll")) else {
        return;
    };
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    for (name, physical) in &devices {
        if let Some(kept) = encoded(name, physical, &indexed) {
            for (dirty, at) in [
                (false, "in a second device's first commit"),
                (true, "on a third device, over zeros that held ones"),
            ] {
                drawn_again(name, physical, &indexed, &kept, (dirty, at));
            }
        }
    }
}

/// Names the device, by its place in the list, whose commands a [`replay_child`] process draws
/// again, and what is kept of them.
const REPLAY_CHILD: &str = "M2V_ICB_REPLAY_CHILD";

/// In a process of its own ([`REPLAY_CHILD`]): the commands of a device of the process that ended
/// before it, drawn again ([`drawn_again`]). Nothing in a run of its own.
#[test]
fn replay_child() {
    let Ok(text) = std::env::var(REPLAY_CHILD) else {
        return;
    };
    let indexed = library(&engine_dir().join("icb_merged_indexed.ll")).expect("the fixture");
    let mut words = (text.split(',')).map(|word| word.parse::<u64>().expect("a number"));
    let mut next = || words.next().expect("a word");
    let place = next() as usize;
    let identity = (0..next()).map(|_| next() as u8).collect();
    let captures = std::array::from_fn(|_| BlockCaptureInfo {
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
        imported: false,
    });
    let records = (0..next()).map(|_| next() as u8).collect();
    let kept = Kept {
        identity,
        captures,
        records,
    };
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    let (name, physical) = &devices[place];
    drawn_again(name, physical, &indexed, &kept, (false, "in a new process"));
}

/// All a consumer carries over is the captures' numbers, the identity and the records' bytes.
#[test]
fn every_device_with_capture_replay_draws_kept_commands_in_a_new_process() {
    let Some(indexed) = library(&engine_dir().join("icb_merged_indexed.ll")) else {
        return;
    };
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    let executable = std::env::current_exe().expect("the test executable");
    for (place, (name, physical)) in devices.iter().enumerate() {
        let Some(kept) = encoded(name, physical, &indexed) else {
            continue;
        };
        let words: Vec<String> = [place as u64, kept.identity.len() as u64]
            .into_iter()
            .chain(kept.identity.iter().map(|&byte| byte.into()))
            .chain(kept.captures.iter().flat_map(|capture| {
                [
                    (capture.class == MemoryClass::Shared).into(),
                    capture.alloc_len,
                    capture.offset,
                    capture.len,
                    capture.gpu_address,
                    capture.opaque_buffer_address,
                    capture.opaque_memory_address,
                ]
            }))
            .chain([kept.records.len() as u64])
            .chain(kept.records.iter().map(|&byte| byte.into()))
            .map(|word| word.to_string())
            .collect();
        let output = std::process::Command::new(&executable)
            .args([
                "--exact",
                "tests::indirect_placed::replay_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REPLAY_CHILD, words.join(","))
            .output()
            .expect("a child");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        println!("{text}");
        assert!(
            output.status.success() && text.contains("draw again in a new process"),
            "{name}: the new process: {:?}",
            output.status
        );
    }
}
