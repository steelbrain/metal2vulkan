//! Managed buffers: changed ranges merge where they overlap or touch; and, under a device cfg, on
//! every device of the cfg's kind, in the form Vulkan's device type picks and, on a device that
//! keeps one copy, in the two-copy form too, through the two-copy view
//! (`command::on_device::each_device_in_both_forms`): with a device copy where the device is
//! neither integrated nor a CPU, the copy holds the consumer's first bytes and zeros after them, a
//! changed range reaches it at the next commit that names the buffer and a range not marked changed
//! does not, a change submits nothing, and the copy-in at a commit adds one barrier; without one,
//! shaders read the consumer's bytes as they are. In both forms a command buffer reads the bytes
//! the consumer wrote and named before its commit (Metal's `didModifyRange:` contract), though the
//! consumer's buffer and block handles go before it runs; nothing writes under a pending command
//! buffer, where Metal leaves the range undefined for the GPU. A range is taken at the first commit
//! whose encoders name its buffer: a reader committed after a commit that does not name it reads
//! the bytes written after the name, with no second name. Each way an encoder names a buffer takes
//! it at its commit (a compute, vertex or fragment slot, `use_resource`, an index buffer, an
//! indirect dispatch's or draw's arguments, the tessellation factor and visibility result buffers,
//! a blit's copy source or destination, a fill, a copy into or out of a texture, a synchronize, and
//! a command that names a texture over the buffer), and a reach by address alone takes nothing; a
//! commit looks up only the Managed buffers with a device copy its encoders name, once each; a
//! buffer no encoder names keeps the bytes taken last, a range named narrower than a later
//! write is taken with its own bytes alone, and a commit that names the buffer with no range named
//! since its last copy-in records none. A commit with nothing for the GPU that names the buffer
//! (a declaration alone, or one dispatch of a kernel without effects) takes the ranges named before
//! it: with a device copy its one submission is the copy-in, it completes after it, it counts in
//! no stage histogram past its scheduling, and the next commit captures nothing; one with no
//! commands takes nothing, and the next commit that names the buffer takes the ranges. A range of
//! three 16 MiB units named arrives whole at one commit, which takes no staging and allocates
//! nothing. A Managed buffer over an imported dma-buf, a block the
//! runtime does not map, has no `contents`, and a kernel reads the bytes the consumer wrote through
//! its own mapping and named, in either form. Metal's two-copy rule holds where
//! `Device::has_unified_memory` is false: a kernel's write stays in the device copy, and a range
//! named with no host write puts the consumer's bytes back over it. A range past the buffer and a
//! Managed buffer over a Private block are refused, and every gauge reads zero after teardown. The
//! consumer places the device copy: at an odd offset of its Private block it holds the bytes there
//! and nowhere else, the consumer's slack after it and the bytes before it as the consumer left
//! them; a missing copy, a copy on a unified device, one in a Shared block, one in an exported
//! block and one past its block are refused.
//!
//! A texture over a Managed buffer in an image of its own, on every device: a command buffer of
//! another queue that runs ahead of the first of its own queue's to read it, that one in a group
//! held or held for room, reads the buffer's bytes, as does that one, and so over a Shared buffer
//! with that one in a group held; and a command buffer
//! committed before a capture of a range over it, in a group held or held for room, reads the
//! buffer's bytes outside that range, and the one that takes the capture the new bytes. A reader
//! of the buffer and a write of the texture on one queue run in the order they are committed,
//! whichever was encoded first, and a reader of another queue encoded before the write and
//! committed once it completed reads what it wrote. A fill of the buffer encoded right after an
//! event signal reaches a later reader of the texture; the part of an abandoned command buffer that
//! went in a group held writes the texture over what the buffer holds, and a loss that ends a group
//! held leaves no write of the texture pending; and a copy of the buffer that fails at its
//! command buffer's begin leaves the copy back a write of the texture owes to the same copy
//! encoded again. An indirect dispatch whose arguments lie in the buffer runs by the counts a
//! write of the texture before it left there, in the write's command buffer and in a later one.

use crate::capture::{merge, Captured};
use crate::submit::put_ahead;

#[test]
fn changed_ranges_merge_where_they_overlap_or_touch() {
    let mut ranges = Vec::new();
    merge(&mut ranges, 100, 200);
    merge(&mut ranges, 300, 400);
    assert_eq!(ranges, [(100, 200), (300, 400)]);
    merge(&mut ranges, 0, 50);
    assert_eq!(ranges, [(0, 50), (100, 200), (300, 400)], "before, apart");
    merge(&mut ranges, 200, 250);
    assert_eq!(
        ranges,
        [(0, 50), (100, 250), (300, 400)],
        "touching the end"
    );
    merge(&mut ranges, 290, 300);
    assert_eq!(
        ranges,
        [(0, 50), (100, 250), (290, 400)],
        "touching the start"
    );
    merge(&mut ranges, 120, 130);
    assert_eq!(ranges, [(0, 50), (100, 250), (290, 400)], "inside one");
    merge(&mut ranges, 40, 295);
    assert_eq!(ranges, [(0, 400)], "across three");
    merge(&mut ranges, 500, 600);
    merge(&mut ranges, 0, 1000);
    assert_eq!(ranges, [(0, 1000)], "over all");
}

/// A copy-in waits at its capture's number in the commit order: a command buffer committed before
/// it never takes it, and the first submitted at or after it does, ahead of its own commands,
/// whichever queue it is of and wherever the capturing one waits, so it waits for that one, which
/// takes a submission for it with nothing for the GPU; in a group it lands behind the members
/// before its taker and ahead of the taker (`crate::capture`, `crate::submit`).
#[test]
fn a_copy_in_goes_ahead_of_the_first_command_buffer_committed_at_or_after_its_capture() {
    let taker = |leads: &[u64]| {
        let mut captured = Captured::default();
        captured.push(5, 1, false, ());
        all(&mut captured, leads).first().map(|&(lead, ())| lead)
    };
    assert_eq!(taker(&[3, 4]), None, "only older command buffers go first");
    assert_eq!(taker(&[]), None, "nothing goes first");
    assert_eq!(
        taker(&[3, 5, 7]),
        Some(1),
        "the capturing one, after an older one"
    );
    assert_eq!(taker(&[6, 8]), Some(0), "a later one, its capturer held");

    // One enqueued first and committed after the one that goes last, and after the capture.
    assert_eq!(
        taker(&[7, 3]),
        Some(0),
        "the last one older than the capture"
    );
    assert_eq!(taker(&[4, 9, 3]), Some(1), "between two older ones");

    let mut captured = Captured::default();
    captured.push(5, 1, false, "five");
    captured.push(9, 1, false, "nine");
    // A submission of older command buffers, of the capturer's queue or another, takes nothing.
    assert!(
        all(&mut captured, &[2, 4]).is_empty(),
        "older ones leave both"
    );
    // One that holds an older command buffer and a later one: the first copy-in goes ahead of the
    // later one, after the older; the second stays.
    assert_eq!(
        all(&mut captured, &[4, 6]),
        [(1, "five")],
        "ahead of the later one"
    );
    // The second's capturer held: a later command buffer of another queue takes it.
    assert!(
        all(&mut captured, &[8]).is_empty(),
        "committed before the second"
    );
    assert_eq!(
        all(&mut captured, &[10, 11]),
        [(0, "nine")],
        "the first at or after it"
    );
    assert!(all(&mut captured, &[12]).is_empty(), "each goes once");
    // A command buffer with nothing for the GPU takes a submission only where one waits for it.
    assert!(!captured.waits_for(12, |_| false), "none waits");
    captured.push(13, 1, false, "thirteen");
    assert!(!captured.waits_for(12, |_| false), "not for an older one");
    assert!(captured.waits_for(13, |_| false), "for its capturer");
    assert!(
        captured.waits_for(15, |_| false),
        "for a later one, its capturer held"
    );
    assert_eq!(all(&mut captured, &[13]), [(0, "thirteen")]);
    // Two pending go ahead of the same command buffer, in their order.
    captured.push(13, 1, false, "thirteen");
    captured.push(14, 1, false, "fourteen");
    assert_eq!(
        all(&mut captured, &[12, 15]),
        [(1, "thirteen"), (1, "fourteen")],
        "both ahead of the later one, in commit order"
    );

    // A group of three, the capturer in the middle: its copy-in lands after the first member's
    // segments and ahead of the capturer's first; the last member begins where it did, one on.
    let mut captured = Captured::default();
    captured.push(5, 1, false, "copy-in 5");
    let mut segments = vec!["3a", "3b", "5a", "7a"];
    let mut starts = vec![0, 2, 3];
    let taken = all(&mut captured, &[3, 5, 7]);
    let kept = put_ahead(&mut segments, &mut starts, taken, |copy_in| *copy_in);
    assert_eq!(kept, ["copy-in 5"]);
    assert_eq!(
        segments,
        ["3a", "3b", "copy-in 5", "5a", "7a"],
        "after 3, ahead of 5"
    );
    assert_eq!(starts, [0, 2, 4], "5 begins with its copy-in, 7 one on");

    // Two captures in one group: each ahead of its own taker, the group's order kept.
    captured.push(4, 1, false, "copy-in 4");
    captured.push(6, 1, false, "copy-in 6");
    let mut segments = vec!["3a", "3b", "5a", "7a"];
    let mut starts = vec![0, 2, 3];
    let taken = all(&mut captured, &[3, 5, 7]);
    let kept = put_ahead(&mut segments, &mut starts, taken, |copy_in| *copy_in);
    assert_eq!(kept, ["copy-in 4", "copy-in 6"]);
    assert_eq!(
        segments,
        ["3a", "3b", "copy-in 4", "5a", "copy-in 6", "7a"],
        "4 ahead of 5, 6 ahead of 7"
    );
    assert_eq!(starts, [0, 2, 4]);
}

/// All the copy-ins the command buffers `leads` take, which name no buffer of one.
fn all<C>(captured: &mut Captured<C>, leads: &[u64]) -> Vec<(usize, C)> {
    captured.take(leads, u64::MAX, |_, _| false)
}

/// The pieces of a capture cut go with the command buffer whose commit captured them or with a
/// later one that names a buffer of the capture, submitted before it: one that names none leaves
/// them, and takes the other copy-ins. At most the bytes asked for go, but always the first. Once
/// their command buffer ended before it was submitted, any later one takes them
/// (`crate::capture`).
#[test]
fn the_pieces_of_a_large_copy_in_go_with_the_command_buffers_that_name_its_buffers() {
    let cut = || {
        let mut captured = Captured::default();
        for piece in ["a", "b", "c"] {
            captured.push(5, 16, true, piece);
        }
        captured.push(6, 1, false, "small");
        captured
    };
    let named = |_: u64, _: &&str| true;
    let mut captured = cut();
    assert!(captured.waits_for(5, |_| false), "its own");
    assert!(captured.waits_for(6, |_| false), "the small one");
    assert_eq!(
        captured.bytes(0, 5, |_| false),
        48,
        "its own command buffer"
    );
    assert_eq!(captured.bytes(0, 7, |_| false), 1, "one that names none");
    assert_eq!(captured.bytes(0, 7, |_| true), 49, "one that names it");
    assert_eq!(all(&mut captured, &[7]), [(0, "small")], "names none");
    assert!(!captured.waits_for(7, |_| false), "the pieces stay");
    assert_eq!(captured.take(&[5], 16, named), [(0, "a")], "one piece");
    assert_eq!(
        captured.take(&[5], 1, named),
        [(0, "b")],
        "always the first"
    );
    assert_eq!(all(&mut captured, &[4, 5]), [(1, "c")], "the last");

    let mut captured = cut();
    assert_eq!(
        captured.take(&[7, 8], u64::MAX, |lead, _| lead == 8),
        [(1, "a"), (1, "b"), (1, "c"), (0, "small")],
        "the pieces with the one that names them"
    );

    let mut captured = cut();
    captured.ended(5);
    assert_eq!(
        all(&mut captured, &[7]).len(),
        4,
        "its command buffer ended"
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::buffer::BufferObject;
    use crate::record::{self, Reach};
    use crate::submit::UNSEEN_JOINS;
    use crate::tests::command::on_device::{
        behind_busy, each_device, each_device_in_both_forms, fill, finished, ran, two_queues,
        within, Arena, Busy,
    };
    use crate::tests::compute::on_device::{
        add, add_reaching, add_unbound, quiet_step, step, WORDS,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, read as read_texels, state as render_state, target,
        texels, vertices, Buffers, BLUE,
    };
    use crate::tests::skips::other_form;
    use crate::texture::TextureObject;
    use crate::{
        BlitCommandEncoder, Block, BlockId, Buffer, BufferLayout, CommandBuffer,
        CommandBufferError, CommandBufferStatus, ComputePipelineState, Device, DispatchType, Error,
        ExportHandle, HostBytes, IndexBuffer, IndexClass, IndexType, MemoryClass, PixelFormat,
        PrimitiveType, Refusal, Region, Resource, ResourceUsage, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage, WHOLE_COPY_IN,
    };
    use ash::vk;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    const LEN: u64 = 64 << 10;

    /// The most one submission copies of what a commit takes (`crate::submit::COPY_RUN`).
    const PIECE: u64 = 16 << 20;

    /// [`Device::new_managed_buffer`] of `length` bytes at `offset` in Shared block `bytes`, placed
    /// as a consumer places it: its device copy, where the device keeps one, at the start of a
    /// Private block taken for it, one for buffers alone, which the buffer holds once the handle
    /// here is gone.
    pub(crate) fn new_managed(
        device: &Device,
        bytes: BlockId,
        offset: u64,
        length: u64,
        copied: u64,
    ) -> Result<Buffer, Error> {
        if device.has_unified_memory() {
            return device.new_managed_buffer((bytes, offset), None, length, copied);
        }
        let copy = device.take_buffer_block(MemoryClass::Private, length)?;
        device.new_managed_buffer((bytes, offset), Some((copy.id, 0)), length, copied)
    }

    /// The bytes shaders reach at `managed`'s address, `len` of them, copied by the GPU into
    /// `into`, a Shared buffer as long, by a command buffer whose commands name both.
    fn device_bytes(device: &Device, managed: &Buffer, into: &Buffer, len: u64) -> Vec<u8> {
        copied_bytes(device, managed, into, len, &[managed, into])
    }

    /// As [`device_bytes`], by a command buffer whose commands name `into` alone: they reach
    /// `managed` at its address, as a shader reaches a buffer whose address it loads, and name it
    /// to no encoder. `managed` lives until the copy completes.
    fn address_bytes(device: &Device, managed: &Buffer, into: &Buffer, len: u64) -> Vec<u8> {
        copied_bytes(device, managed, into, len, &[into])
    }

    /// The copy of [`device_bytes`] and [`address_bytes`], its command buffer naming `named`.
    fn copied_bytes(
        device: &Device,
        managed: &Buffer,
        into: &Buffer,
        len: u64,
        named: &[&Buffer],
    ) -> Vec<u8> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let (source, from) = managed.device_range();
        let (target, to) = into.device_range();
        command_buffer
            .record_for_test(named, |device, command| {
                let region = vk::BufferCopy {
                    src_offset: from,
                    dst_offset: to,
                    size: len,
                };
                // SAFETY: the command buffer is recording; both ranges are the buffers', which it
                // keeps or which live until it completes.
                unsafe { device.cmd_copy_buffer(command, source, target, &[region]) };
            })
            .expect("a copy");
        command_buffer.commit().expect("a commit");
        finished("the copy", &command_buffer);
        let contents = into.contents().expect("a Shared buffer");
        // SAFETY: the copy into the buffer completed, and its writes reach the host.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// Writes `bytes` at `at` in the consumer's bytes of `managed`.
    pub(crate) fn write(managed: &Buffer, at: u64, bytes: &[u8]) {
        let contents = managed.contents().expect("the consumer's bytes");
        // SAFETY: `at..at + bytes.len()` lies in the buffer, and nothing reads it meanwhile.
        unsafe {
            bytes
                .as_ptr()
                .copy_to_nonoverlapping(contents.as_ptr().add(at as usize), bytes.len())
        };
    }

    /// The first `len` bytes of a Shared buffer.
    fn read(buffer: &Buffer, len: usize) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is at least `len` long, and no GPU work writes it meanwhile.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) }.to_vec()
    }

    #[test]
    fn every_device_copies_a_managed_buffer_s_changed_ranges() {
        each_device_in_both_forms(|name, _, device| {
            let core = device.core();
            let copied = !core.unified_memory();
            let counters = device.counters();
            let cpu = (device.take_block(MemoryClass::Shared, 2 * LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let into = (device.new_buffer(cpu.id, LEN, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
            let start = (device.new_buffer(cpu.id, 0, LEN, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            write(&start, 0, &first);
            drop(start);

            // The first half copied, the rest zero.
            let managed = (new_managed(&device, cpu.id, 0, LEN, LEN / 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut expected = first.clone();
            if copied {
                expected[LEN as usize / 2..].fill(0);
            }
            assert!(
                device_bytes(&device, &managed, &into, LEN) == expected,
                "{name}: the bytes at creation (device copy: {copied})"
            );

            // Changed ranges, two of them overlapping; and a change not marked.
            for (at, len) in [(1000, 2000), (2000, 3000), (40_000, 1)] {
                write(&managed, at, &vec![0xA5; len as usize]);
                managed
                    .did_modify_range(at, len)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                expected[at as usize..(at + len) as usize].fill(0xA5);
            }
            write(&managed, 20_000, &[0x5A; 100]);
            if !copied {
                expected[20_000..20_100].fill(0x5A);
            }
            let before = counters.metrics().barriers;
            assert!(
                device_bytes(&device, &managed, &into, LEN) == expected,
                "{name}: the bytes after the changes (device copy: {copied})"
            );
            let named = counters.metrics().barriers - before;
            assert!(
                device_bytes(&device, &managed, &into, LEN) == expected,
                "{name}: the bytes with nothing named (device copy: {copied})"
            );
            // The copy-in adds one barrier, after its copies: the one ending each earlier command
            // buffer on the queue orders it after them.
            assert_eq!(
                named - (counters.metrics().barriers - before - named),
                u64::from(copied),
                "{name}: the barriers a copy-in adds (device copy: {copied})"
            );

            // A change only names its range: nothing is submitted until a commit.
            let before = counters.metrics().submissions;
            for change in 0..10_000 {
                managed
                    .did_modify_range((change * 8) % LEN, 4)
                    .unwrap_or_else(|error| panic!("{name}: change {change}: {error}"));
            }
            assert_eq!(
                counters.metrics().submissions - before,
                0,
                "{name}: changes submit nothing"
            );

            match managed.did_modify_range(LEN - 4, 8) {
                Err(Error::Refused(Refusal::ModifiedRange {
                    start,
                    length: 8,
                    buffer_length: LEN,
                })) if start == LEN - 4 => {}
                other => panic!("{name}: a range past the buffer: {other:?}"),
            }
            let private = (device.take_block(MemoryClass::Private, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            match device.new_managed_buffer((private.id, 0), None, 256, 0) {
                Err(Error::Refused(Refusal::ManagedBlockPrivate { block })) => {
                    assert_eq!(block, private.id, "{name}")
                }
                Err(error) => panic!("{name}: a Managed buffer over a Private block: {error}"),
                Ok(_) => panic!("{name}: a Managed buffer over a Private block was made"),
            }
            println!(
                "managed: {name}: device copy {copied}; metrics {:?}",
                counters.metrics()
            );
            drop((managed, into));
            for block in [cpu, private] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// The bytes of the whole of Private block `block`, `len` of them, copied by the GPU into
    /// `into`, a Shared buffer as long; `through` is a buffer in the block for the command buffer
    /// to keep, and `named` the buffers it names besides, whose named ranges its commit takes.
    fn block_bytes(
        device: &Device,
        through: &Buffer,
        into: &Buffer,
        len: u64,
        named: &[&Buffer],
    ) -> Vec<u8> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let (source, _) = through.device_range();
        let (target, to) = into.device_range();
        let kept: Vec<&Buffer> = [through, into]
            .into_iter()
            .chain(named.iter().copied())
            .collect();
        command_buffer
            .record_for_test(&kept, |device, command| {
                let region = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: to,
                    size: len,
                };
                // SAFETY: the command buffer is recording; both ranges are the buffers' blocks',
                // which it keeps.
                unsafe { device.cmd_copy_buffer(command, source, target, &[region]) };
            })
            .expect("a copy");
        command_buffer.commit().expect("a commit");
        finished("the copy", &command_buffer);
        read(into, len as usize)
    }

    /// The consumer places a Managed buffer's device copy, at any byte offset. Where the device
    /// keeps a copy: placed 4099 bytes into a Private block the consumer filled with `0xA5`,
    /// `gpu_address` is the block's address plus 4099; the copy's first 600 bytes take the
    /// consumer's bytes and the rest of its 1000 zeros, and nothing else of the block changes; a
    /// GPU write into the consumer's slack past the copy (at 5100 to 5200) stays through a later
    /// copy-in of the whole buffer, taken by a commit that names it, which lands at 4099 to 5099
    /// alone. Without one the buffer is
    /// its bytes, at their block's address plus their offset. A missing copy, a copy on a unified
    /// device, a copy in a Shared block, a copy in an exported block and a copy past its block are
    /// refused.
    #[test]
    fn every_device_places_a_managed_buffer_s_device_copy_where_the_consumer_says() {
        const BLOCK: u64 = 64 << 10;
        const AT: u64 = 4099;
        const LENGTH: u64 = 1000;
        const COPIED: u64 = 600;
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 2 * BLOCK))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first: Vec<u8> = (0..LENGTH).map(|i| (i * 7 % 251 + 1) as u8).collect();
            let start = (device.new_buffer(cpu.id, 0, LENGTH, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            write(&start, 0, &first);
            drop(start);
            if device.has_unified_memory() {
                let managed = (device.new_managed_buffer((cpu.id, AT), None, LENGTH, COPIED))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(
                    managed.gpu_address(),
                    cpu.gpu_address.expect("a taken block's address") + AT,
                    "{name}: one copy"
                );
                let private = (device.take_block(MemoryClass::Private, BLOCK))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                match device.new_managed_buffer((cpu.id, 0), Some((private.id, 0)), 256, 0) {
                    Err(Error::Refused(Refusal::ManagedCopyOnUnified)) => {}
                    other => panic!(
                        "{name}: a copy on a unified device: {:?}",
                        other.map(|_| ())
                    ),
                }
                println!("managed placed: {name}: no device copy");
                drop(managed);
                for block in [cpu, private] {
                    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                return;
            }
            let private = (device.take_block(MemoryClass::Private, BLOCK))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = (device.new_buffer(private.id, 0, BLOCK, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let into = (device.new_buffer(cpu.id, BLOCK, BLOCK, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (target, base) = whole.device_range();
            let fill = |range: std::ops::Range<u64>, word: u32, named: &[&Buffer]| {
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer
                    .record_for_test(&[&[&whole], named].concat(), |device, command| {
                        // SAFETY: the command buffer is recording; the range is the block's, which
                        // it keeps, and whole words.
                        unsafe {
                            device.cmd_fill_buffer(
                                command,
                                target,
                                base + range.start,
                                range.end - range.start,
                                word,
                            )
                        }
                    })
                    .expect("a fill");
                command_buffer.commit().expect("a commit");
                finished("the fill", &command_buffer);
            };
            fill(0..BLOCK, 0xA5A5_A5A5, &[]);

            let managed =
                (device.new_managed_buffer((cpu.id, 0), Some((private.id, AT)), LENGTH, COPIED))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                managed.gpu_address(),
                private.gpu_address.expect("a taken block's address") + AT,
                "{name}: the copy where the consumer placed it"
            );
            // The consumer's write into its slack, in the commit that names the buffer, so takes the
            // first bytes in.
            fill(5100..5200, 0x7777_7777, &[&managed]);
            let mut want = vec![0xA5; BLOCK as usize];
            want[AT as usize..(AT + COPIED) as usize].copy_from_slice(&first[..COPIED as usize]);
            want[(AT + COPIED) as usize..(AT + LENGTH) as usize].fill(0);
            want[5100..5200].fill(0x77);
            assert!(
                block_bytes(&device, &whole, &into, BLOCK, &[]) == want,
                "{name}: the block after the copy's creation and the slack write"
            );

            // The whole buffer named, and taken by the next commit that names the buffer: the
            // copy-in lands on the copy alone.
            let second: Vec<u8> = (0..LENGTH).map(|i| (i * 13 % 241 + 3) as u8).collect();
            write(&managed, 0, &second);
            (managed.did_modify_range(0, LENGTH)).unwrap_or_else(|error| panic!("{name}: {error}"));
            want[AT as usize..(AT + LENGTH) as usize].copy_from_slice(&second);
            assert!(
                block_bytes(&device, &whole, &into, BLOCK, &[&managed]) == want,
                "{name}: the block after a copy-in of the whole buffer"
            );

            let refused = |copy: Option<(BlockId, u64)>| {
                device
                    .new_managed_buffer((cpu.id, 0), copy, 256, 0)
                    .map(|_| ())
            };
            match refused(None) {
                Err(Error::Refused(Refusal::ManagedCopyMissing)) => {}
                other => panic!("{name}: no copy: {other:?}"),
            }
            match refused(Some((cpu.id, BLOCK))) {
                Err(Error::Refused(Refusal::ManagedCopyNotPrivate { block })) => {
                    assert_eq!(block, cpu.id, "{name}")
                }
                other => panic!("{name}: a copy in a Shared block: {other:?}"),
            }
            match refused(Some((private.id, private.len - 255))) {
                Err(Error::Refused(Refusal::BufferPastBlock {
                    offset,
                    length: 256,
                    block_len,
                })) => {
                    assert_eq!(
                        (offset, block_len),
                        (private.len - 255, private.len),
                        "{name}"
                    )
                }
                other => panic!("{name}: a copy past its block: {other:?}"),
            }
            let export = (ExportHandle::ALL.into_iter())
                .find_map(|handle| Some((handle, device.new_exported_block(handle, BLOCK).ok()?)));
            match export {
                Some((handle, (exported, _export))) => {
                    match refused(Some((exported.id, 0))) {
                        Err(Error::Refused(Refusal::ManagedCopyExported { block })) => {
                            assert_eq!(block, exported.id, "{name}")
                        }
                        other => panic!("{name}: a copy in an exported block: {other:?}"),
                    }
                    println!(
                        "managed placed: {name}: a copy in a {handle:?} exported block refused"
                    );
                }
                None => println!("managed placed: {name}: exports no handle"),
            }
            println!("managed placed: {name}: device copy at {AT} of its block");
            drop((managed, whole, into));
            for block in [cpu, private] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// The add kernel over `managed`, a zeroed buffer and `out`, encoded into `command_buffer`:
    /// `out` takes the bytes the kernel reads of `managed`.
    pub(crate) fn kernel(
        command_buffer: &CommandBuffer,
        state: &ComputePipelineState,
        buffers: [&Buffer; 3],
    ) {
        kernel_at(command_buffer, state, buffers, 0);
    }

    /// [`kernel`], reading `managed` from byte `at` on.
    fn kernel_at(
        command_buffer: &CommandBuffer,
        state: &ComputePipelineState,
        [managed, zero, out]: [&Buffer; 3],
        at: u64,
    ) {
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        (encoder.set_buffer(Some(managed), at, 0)).expect("a buffer");
        encoder.set_buffer(Some(zero), 0, 1).expect("a buffer");
        encoder.set_buffer(Some(out), 0, 2).expect("a buffer");
        (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
        encoder.end_encoding();
    }

    /// Metal's two-copy rule on `device`, its answer to `has_unified_memory` deciding which form
    /// holds. A Managed buffer of [`WORDS`] words, written and named; a kernel takes each word `x`
    /// to `x * 2 + 1`; the whole range is named again with no host write; a second kernel reads
    /// the buffer. With two copies (`has_unified_memory` false) the kernel's write stays in the
    /// device copy, the consumer's bytes keep the host's words, the second name puts them back
    /// over the copy and the reader reads the host's words, and the buffer's address is not its
    /// Shared range's: no such device makes a Managed buffer of one copy. With one copy the
    /// kernel's write is the buffer's bytes, which the reader reads. `alive` runs while the
    /// buffer lives, its kernels done.
    pub(crate) fn two_copy_rule(name: &str, device: &Device, alive: impl FnOnce(&Buffer)) {
        let two = !device.has_unified_memory();
        let len = (WORDS * 4) as u64;
        let mut arena = Arena::new(device);
        let (zero, out) = (arena.buffer(), arena.buffer());
        let cpu = (device.take_block(MemoryClass::Shared, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        // The device copy where the consumer places it: 4 KiB into a Private block it takes.
        let copy = two.then(|| {
            (device.take_block(MemoryClass::Private, len + 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        });
        let at = copy.as_ref().map(|copy| (copy.id, 4096));
        let managed = (device.new_managed_buffer((cpu.id, 0), at, len, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        match &copy {
            Some(copy) => assert_eq!(
                managed.gpu_address(),
                copy.gpu_address.expect("a taken block's address") + 4096,
                "{name}: a device that is not unified keeps a device copy where it is placed"
            ),
            None => assert_eq!(
                Some(managed.gpu_address()),
                cpu.gpu_address,
                "{name}: one copy"
            ),
        }
        let host: Vec<u32> = (0..WORDS as u32).map(|i| i * 3 + 7).collect();
        let bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        write(&managed, 0, &bytes(&host));
        (managed.did_modify_range(0, len)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(2).expect("a queue");

        let stepper = step(device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(&stepper)
            .expect("a state");
        encoder.set_buffer(Some(&managed), 0, 0).expect("a buffer");
        (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
        encoder.end_encoding();
        ran(name, &command_buffer);
        let stepped: Vec<u32> = host.iter().map(|x| x * 2 + 1).collect();
        assert!(
            read(&managed, len as usize) == bytes(if two { &host } else { &stepped }),
            "{name}: the consumer's bytes after the kernel's write (two copies: {two})"
        );

        // Named with no host write: the consumer's bytes go back over the device copy.
        (managed.did_modify_range(0, len)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let reader = add(device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        kernel(&command_buffer, &reader, [&managed, &zero, &out]);
        ran(name, &command_buffer);
        assert!(
            read(&out, len as usize) == bytes(if two { &host } else { &stepped }),
            "{name}: the reader reads {} (two copies: {two})",
            if two {
                "the host's words"
            } else {
                "the kernel's write"
            }
        );
        println!(
            "managed two copies: {name}: two copies {two}, the copy's block device-local {:?}",
            copy.as_ref().map(|copy| copy.device_local)
        );
        alive(&managed);
        drop((managed, zero, out, arena));
        for block in [Some(cpu), copy].into_iter().flatten() {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    #[test]
    fn every_device_keeps_metal_s_two_copy_rule_for_a_managed_buffer() {
        each_device_in_both_forms(|name, _, device| {
            two_copy_rule(name, &device, |_| {});
        });
    }

    /// A command buffer reads the bytes the consumer wrote and named before its commit, in either
    /// form (Metal's `didModifyRange:` contract): written and named, a kernel committed after reads
    /// them; written and named again, a kernel committed behind an event wait reads the second
    /// bytes once the event lets it run, though the consumer's buffer and block handles went
    /// before that, as what the commit took holds the consumer's block until its copy ran. Nothing
    /// here writes under a pending command buffer, where Metal leaves the range undefined for the
    /// GPU.
    #[test]
    fn every_device_takes_a_managed_buffer_s_bytes_at_the_commit() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.core().unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let (a, b) = (vec![0xA1; 256], vec![0xB2; 256]);
            let before = counters.metrics();

            write(&managed, 0, &a);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            kernel(&command_buffer, &state, [&managed, &zero, &out]);
            ran(name, &command_buffer);
            assert!(
                read(&out, 256) == a,
                "{name}: the bytes named before the commit (device copy: {copied})"
            );

            write(&managed, 0, &b);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let event = device.new_shared_event().expect("an event");
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            kernel(&held, &state, [&managed, &zero, &out]);
            held.commit().expect("a commit");
            drop(managed);
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
            event.set_signaled_value(1);
            finished("the held kernel", &held);
            assert_eq!(held.error(), None, "{name}");
            assert!(
                read(&out, 256) == b,
                "{name}: the bytes named before the held commit, the consumer's handles gone \
                 (device copy: {copied})"
            );

            // Each commit took its range once.
            let metrics = counters.metrics();
            let captured = metrics.managed_bytes_captured - before.managed_bytes_captured;
            assert_eq!(captured, if copied { 512 } else { 0 }, "{name}: captured");
            println!("managed at commit: {name}: device copy {copied}; metrics {metrics:?}");
            drop((command_buffer, held, event, queue, zero, out, arena));
        });
    }

    /// The most user-space instructions a commit that captures [`CAPTURED_BUFFERS`] Managed
    /// buffers executes on the committing thread, as lavapipe counts it
    /// ([`every_device_commits_a_capture_of_sixteen_buffers_within_the_instruction_budget`]):
    /// 12 781 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a
    /// tenth, rounded up.
    const CAPTURE_INSTRUCTIONS: u64 = 14_060;
    /// The Managed buffers that commit captures.
    const CAPTURED_BUFFERS: u64 = 16;
    /// The commits counted, each after one not counted.
    const CAPTURE_ROUNDS: usize = 16;

    /// The instructions of a commit that captures [`CAPTURED_BUFFERS`] Managed buffers
    /// (`crate::capture`): through the two-copy view, a command buffer whose recording keeps the
    /// buffers, each with one range of 256 bytes named before it, committed, so the commit takes
    /// the ranges into one copy-in, recorded on the committing thread. The least of
    /// [`CAPTURE_ROUNDS`] commits, as many run first so the counted ones find the recorders,
    /// pools and lists grown, is at most [`CAPTURE_INSTRUCTIONS`] where the device's type is a
    /// CPU's; on a GPU, where none was measured, the test prints it and holds none. Each commit
    /// captures the ranges' bytes, all of them. Printed, and held, in an optimised build where the
    /// kernel offers the counter (Linux; `crate::tests::budget`), on a device opened without the
    /// validation layer.
    #[test]
    fn every_device_commits_a_capture_of_sixteen_buffers_within_the_instruction_budget() {
        use crate::tests::command::on_device::open_each_device;
        use crate::DeviceOptions;
        let instance = crate::tests::validation::unlayered();
        let two_copies = || DeviceOptions {
            two_copies: true,
            ..DeviceOptions::default()
        };
        open_each_device(&instance, two_copies, |name, instance, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let cpu = (device.take_block(MemoryClass::Shared, CAPTURED_BUFFERS * 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..CAPTURED_BUFFERS)
                .map(|at| {
                    (new_managed(&device, cpu.id, at * 256, 256, 0))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let named: Vec<&Buffer> = buffers.iter().collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let mut least = u64::MAX;
            let mut captured = Vec::new();
            for _ in 0..CAPTURE_ROUNDS {
                for measured in [false, true] {
                    for buffer in &buffers {
                        (buffer.did_modify_range(0, 256))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                    }
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    (command_buffer.record_for_test(&named, |_, _| {}))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let before = counters.metrics().managed_bytes_captured;
                    let commit = || command_buffer.commit().expect("a commit");
                    match measured {
                        false => commit(),
                        true => least = least.min(counter.measure(commit).expect("a count").1),
                    }
                    captured.push(counters.metrics().managed_bytes_captured - before);
                    finished(name, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{name}");
                }
            }
            let (_, vk_instance) = instance.raw();
            // SAFETY: the device's physical device is one of the instance's.
            let properties =
                unsafe { vk_instance.get_physical_device_properties(device.core().physical) };
            let held = properties.device_type == vk::PhysicalDeviceType::CPU;
            println!(
                "{name}: user-space instructions a commit that captures {CAPTURED_BUFFERS} Managed \
                 buffers executes: {least}, the least of {CAPTURE_ROUNDS} (the bar \
                 {CAPTURE_INSTRUCTIONS}){}",
                if held { "" } else { "; no bar on this device" }
            );
            crate::tests::budget::measured(name);
            assert!(
                captured
                    .iter()
                    .all(|&bytes| bytes == CAPTURED_BUFFERS * 256),
                "{name}: each commit captures every range named: {captured:?}"
            );
            assert!(
                !held || least <= CAPTURE_INSTRUCTIONS,
                "{name}: a commit that captures {CAPTURED_BUFFERS} buffers {least} instructions, \
                 over {CAPTURE_INSTRUCTIONS}"
            );
            drop(named);
            drop((buffers, queue));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The Managed buffers' ranges named and their bytes made, which wait for a commit, stay
    /// bounded with no commit: each list drops the entries of buffers gone once it holds twice
    /// what its last such pass left, from [`SWEEP_FLOOR`](crate::capture::SWEEP_FLOOR) entries
    /// (`crate::capture::Changes`). Four times the floor of Managed buffers are made with their
    /// bytes, named and dropped, and nothing is committed: with a device copy, each list, and the
    /// index of the ranges named, fills to the floor and never holds more; with one copy, nothing
    /// is listed.
    #[test]
    fn every_device_bounds_what_managed_buffers_gone_left_for_a_commit() {
        use crate::capture::SWEEP_FLOOR;
        each_device_in_both_forms(|name, _, device| {
            let most = if device.core().unified_memory() {
                0
            } else {
                SWEEP_FLOOR
            };
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut peak = [0; 3];
            for made in 1..=4 * SWEEP_FLOOR {
                let managed = (new_managed(&device, cpu.id, 0, 256, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (managed.did_modify_range(0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                drop(managed);
                let entries = device.core().work.changes();
                for (seen, n) in peak.iter_mut().zip(entries) {
                    *seen = (*seen).max(n);
                }
                assert!(
                    entries.iter().all(|&n| n <= most),
                    "{name}: after {made} Managed buffers gone, [named, indexed, made] are \
                     {entries:?}, past {most}"
                );
            }
            println!("managed buffers gone: {name}: [named, indexed, made] at most {peak:?}");
            assert_eq!(peak, [most; 3], "{name}: each list filled to the floor");
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A range named takes the consumer's bytes at the first commit whose encoders name its
    /// buffer, not at an earlier commit that does not, in either form: zeros are written and the
    /// buffer named; a command buffer whose kernel reaches other buffers alone is committed and
    /// completes; a kernel that reads the buffer is encoded; a table is written over the zeros
    /// with no second name; that kernel's command buffer is committed and reads the table. Metal on
    /// a discrete Mac GPU (an AMD Radeon Pro 5300M) takes a named range at the first commit whose
    /// encoder binds its buffer (`Buffer::did_modify_range`), so a consumer that writes between
    /// its `didModifyRange:` and that commit has its GPU read the last bytes it wrote.
    #[test]
    fn every_device_takes_a_named_range_at_the_first_commit_that_names_its_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.core().unified_memory();
            let mut arena = Arena::new(&device);
            let (zero, other, out) = (arena.buffer(), arena.buffer(), arena.buffer());
            let scratch = arena.buffer();
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let table: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();

            write(&managed, 0, &[0; 256]);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let elsewhere = queue.command_buffer().expect("a command buffer");
            kernel(&elsewhere, &state, [&other, &zero, &scratch]);
            ran(name, &elsewhere);

            let reader = queue.command_buffer().expect("a command buffer");
            kernel(&reader, &state, [&managed, &zero, &out]);
            write(&managed, 0, &table);
            ran(name, &reader);
            assert!(
                read(&out, 256) == table,
                "{name}: the reader reads the table written after the name, taken at the first \
                 commit that names the buffer (device copy: {copied})"
            );
            drop((
                elsewhere, reader, queue, managed, zero, other, out, scratch, arena,
            ));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A new buffer's first bytes reach a shader by its address, and the last bytes the program
    /// wrote reach the first commit that names it, in either form. A buffer is made over 0x11s with
    /// all of its bytes the host's; a command buffer whose kernel may reach a resource at an address
    /// commits; 0x22s are written, no range of them named. By its address alone it reads 0x11s where
    /// the device keeps a copy, 0x22s where it does not; a kernel that binds it reads 0x22s.
    ///
    /// Where the kernel of that first command buffer may write at an address, the bytes a command
    /// then wrote into the buffer at its address stay, though a later commit is the first that
    /// names it: no later copy of the first bytes goes over them. A range named after it does.
    #[test]
    fn every_device_takes_a_new_buffer_s_bytes_early_for_its_address_and_again_at_its_name() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let mut arena = Arena::new(&device);
            let [zero, other, out, scratch, into] = [(); 5].map(|()| arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (reads, reaches, writes) =
                (add(&device), add_reaching(&device), add_unbound(&device));
            let queue = device.new_command_queue(4).expect("a queue");
            let made = |at: u64| {
                let block = (device.new_buffer(cpu.id, at, 256, None)).expect("a buffer");
                write(&block, 0, &[0x11; 256]);
                (new_managed(&device, cpu.id, at, 256, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let seen = |managed: &Buffer| {
                let reader = queue.command_buffer().expect("a command buffer");
                kernel(&reader, &reads, [managed, &zero, &out]);
                ran(name, &reader);
                read(&out, 256)
            };

            let managed = made(0);
            let elsewhere = queue.command_buffer().expect("a command buffer");
            kernel(&elsewhere, &reaches, [&other, &zero, &scratch]);
            ran(name, &elsewhere);
            write(&managed, 0, &[0x22; 256]);
            let first = if copied { 0x11 } else { 0x22 };
            assert!(
                address_bytes(&device, &managed, &into, 256) == [first; 256],
                "{name}: by its address, the bytes of its making (device copy: {copied})"
            );
            assert!(
                seen(&managed) == [0x22; 256],
                "{name}: bound, the last bytes"
            );

            let managed = made(4096);
            let writer = queue.command_buffer().expect("a command buffer");
            kernel(&writer, &writes, [&other, &zero, &scratch]);
            let (target, at) = managed.device_range();
            writer
                .record_for_test(&[], |device, command| {
                    record::barrier(device, command, Reach::Commands);
                    // SAFETY: the command buffer is recording; the range is the buffer's, whole
                    // words, and the buffer lives past the command buffer.
                    unsafe { device.cmd_fill_buffer(command, target, at, 128, 0x3333_3333) }
                })
                .expect("a fill");
            ran(name, &writer);
            let bytes = seen(&managed);
            assert!(
                bytes[..128] == [0x33; 128] && bytes[128..] == [0x11; 128],
                "{name}: the bytes a command wrote at its address, then those of the making \
                 (device copy: {copied}): {:?}",
                [bytes[0], bytes[255]]
            );
            write(&managed, 0, &[0x22; 256]);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(seen(&managed) == [0x22; 256], "{name}: a range named after");
            println!("managed first bytes: {name}: device copy {copied}: early and again");
            drop((elsewhere, writer, managed, queue, reads, reaches, writes));
            drop((zero, other, out, scratch, into, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Buffers made on one thread while another commits command buffers that name none of them,
    /// each written after its making with no range named, read those bytes at their first kernel, in
    /// either form.
    #[test]
    fn every_device_takes_new_buffers_bytes_beside_another_thread_s_commits() {
        const ROUNDS: u32 = 100;
        each_device_in_both_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [zero, other, out, scratch] = [(); 4].map(|()| arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (reads, reaches) = (add(&device), add_reaching(&device));
            let ended = std::sync::atomic::AtomicBool::new(false);
            let elsewhere = std::thread::scope(|scope| {
                let commits = scope.spawn(|| {
                    let queue = device.new_command_queue(4).expect("a queue");
                    let mut commits = 0;
                    while !ended.load(Ordering::Relaxed) {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        if commits % 2 == 0 {
                            kernel(&command_buffer, &reaches, [&other, &zero, &scratch]);
                        }
                        command_buffer.commit().expect("a commit");
                        commits += 1;
                    }
                    commits
                });
                // Ends the other thread at a failed check too.
                struct Ends<'a>(&'a std::sync::atomic::AtomicBool);
                impl Drop for Ends<'_> {
                    fn drop(&mut self) {
                        self.0.store(true, Ordering::Relaxed);
                    }
                }
                let ends = Ends(&ended);
                let queue = device.new_command_queue(4).expect("a queue");
                for round in 0..ROUNDS {
                    let managed = (new_managed(&device, cpu.id, 0, 256, 256))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let bytes = [round as u8 + 1; 256];
                    write(&managed, 0, &bytes);
                    let reader = queue.command_buffer().expect("a command buffer");
                    kernel(&reader, &reads, [&managed, &zero, &out]);
                    ran(name, &reader);
                    assert!(read(&out, 256) == bytes, "{name}: round {round}");
                }
                drop(ends);
                commits.join().expect("the other thread")
            });
            println!("managed first bytes: {name}: {ROUNDS} buffers beside {elsewhere} commits");
            assert!(elsewhere > 0, "{name}");
            drop((reads, reaches, zero, other, out, scratch, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A commit that names a Managed buffer records a copy-in only for a range named since the
    /// buffer's last one, in either form: after the first range is taken, three commits of a
    /// kernel that reads the buffer, with no range named, record no runtime command buffer and
    /// capture no byte; with one range of 16 bytes named alone, the next records exactly one runtime
    /// command buffer, the copy-in, of those 16 bytes where the device keeps a copy, and none
    /// where it does not.
    #[test]
    fn every_device_records_a_copy_in_only_for_a_range_named_since_the_last() {
        each_device_in_both_forms(|name, _, device| {
            let copied = u64::from(!device.core().unified_memory());
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            // The runtime command buffers and the bytes captured of one commit that names the
            // buffer.
            let commit = || {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                kernel(&command_buffer, &state, [&managed, &zero, &out]);
                ran(name, &command_buffer);
                let after = counters.metrics();
                (
                    after.runtime_command_buffers - before.runtime_command_buffers,
                    after.managed_bytes_captured - before.managed_bytes_captured,
                )
            };
            write(&managed, 0, &[0xA5; 256]);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(commit().1, 256 * copied, "{name}: the first range taken");
            for round in 0..3 {
                assert_eq!(
                    commit(),
                    (0, 0),
                    "{name}: commit {round} with no range named: runtime command buffers, bytes"
                );
            }
            write(&managed, 16, &[0x5A; 16]);
            (managed.did_modify_range_only(16, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                commit(),
                (copied, 16 * copied),
                "{name}: one range named: runtime command buffers, bytes"
            );
            drop((queue, state, managed, zero, out, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// What the tests below name: words an indirect dispatch takes as one threadgroup, an
    /// indirect draw as one vertex from vertex 1 (no triangle), an indexed indirect draw as one
    /// index from index 1, and 16-bit indices as indices 1 and 0; zeros after them, 256 bytes.
    fn arguments() -> Vec<u8> {
        let words = [1u32, 1, 1]
            .into_iter()
            .chain(std::iter::repeat(0))
            .take(64);
        words.flat_map(u32::to_le_bytes).collect()
    }

    /// A range named is taken at the first commit whose commands name its buffer as `encode` does
    /// (`way`), and not before, in either form. A Managed buffer of 256 bytes, its zeros taken;
    /// [`arguments`] written and named; a command buffer that reaches the buffer at its address
    /// alone ([`address_bytes`]) captures nothing at its commit and reads the zeros where the
    /// device keeps a copy, the arguments where it does not; `encode`'s command buffer captures
    /// the range at its commit where the device keeps a copy, nothing where it does not, and
    /// completes; the bytes shaders reach are then the arguments. Where `encode` writes the buffer
    /// it writes the bytes [`arguments`] holds there.
    fn takes_at_naming_commit(
        name: &str,
        device: &Device,
        way: &str,
        encode: impl Fn(&CommandBuffer, &Buffer),
    ) {
        takes_held_pieces_by_name(name, device, way, &encode);
        let copied = !device.has_unified_memory();
        let counters = device.counters();
        let captured = |from: u64| counters.metrics().managed_bytes_captured - from;
        let take = || {
            (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let (cpu, side) = (take(), take());
        let into = (device.new_buffer(side.id, 0, 256, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let managed = (new_managed(device, cpu.id, 0, 256, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (zeros, words) = (vec![0; 256], arguments());
        write(&managed, 0, &zeros);
        (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            device_bytes(device, &managed, &into, 256) == zeros,
            "{name}: {way}: the zeros taken"
        );
        write(&managed, 0, &words);
        (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let before = counters.metrics().managed_bytes_captured;
        let reached = address_bytes(device, &managed, &into, 256);
        assert_eq!(
            captured(before),
            0,
            "{name}: {way}: a reach by address alone captures nothing"
        );
        let last: &[u8] = if copied { &zeros } else { &words };
        assert!(
            reached == last,
            "{name}: {way}: a reach by address alone reads the bytes taken last (device copy: \
             {copied})"
        );

        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        encode(&command_buffer, &managed);
        let before = counters.metrics().managed_bytes_captured;
        command_buffer.commit().expect("a commit");
        assert_eq!(
            captured(before),
            256 * u64::from(copied),
            "{name}: {way}: captured at its commit (device copy: {copied})"
        );
        finished(way, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: {way}");
        let before = counters.metrics().managed_bytes_captured;
        assert!(
            address_bytes(device, &managed, &into, 256) == words,
            "{name}: {way}: the bytes shaders reach after its commit (device copy: {copied})"
        );
        assert_eq!(captured(before), 0, "{name}: {way}: taken once");
        println!("managed named: {name}: {way}: device copy {copied}");
        drop((command_buffer, queue, managed, into));
        for block in [cpu, side] {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    /// The pieces of a capture past [`PIECE`] bytes, whose command buffer is held at an event's
    /// wait, go with a command buffer of another queue whose commands name the buffer as `encode`
    /// does (`way`), and not with one committed before it that names it to no encoder, on a device
    /// that keeps a copy; nothing is taken on one that keeps none. The buffer's first 256 bytes
    /// are zeros, taken, then [`arguments`], named with every byte after them.
    fn takes_held_pieces_by_name(
        name: &str,
        device: &Device,
        way: &str,
        encode: impl Fn(&CommandBuffer, &Buffer),
    ) {
        if device.has_unified_memory() {
            return;
        }
        let length = PIECE + LEN;
        let cpu = (device.take_block(MemoryClass::Shared, length))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let side = (device.take_block(MemoryClass::Shared, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let into = device.new_buffer(side.id, 0, 256, None).expect("a buffer");
        let managed = (new_managed(device, cpu.id, 0, length, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        write(&managed, 0, &[0; 256]);
        (managed.did_modify_range_only(0, 256)).expect("a name");
        let zeros = device_bytes(device, &managed, &into, 256);
        assert_eq!(zeros, [0; 256], "{name}: {way}: the zeros taken");
        write(&managed, 0, &arguments());
        (managed.did_modify_range_only(0, length)).expect("a name");
        let queue = device.new_command_queue(1).expect("a queue");
        let event = device.new_shared_event().expect("an event");
        let capturing = queue.command_buffer().expect("a command buffer");
        (capturing.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        (capturing.record_for_test(&[&managed], |_, _| {})).expect("a name");
        capturing.commit().expect("a commit");
        assert!(
            address_bytes(device, &managed, &into, 256) == zeros,
            "{name}: {way}: one that names the buffer to no encoder goes without the pieces"
        );
        let other = device.new_command_queue(1).expect("a queue");
        let naming = other.command_buffer().expect("a command buffer");
        encode(&naming, &managed);
        naming.commit().expect("a commit");
        finished(way, &naming);
        assert_eq!(naming.error(), None, "{name}: {way}");
        assert!(
            address_bytes(device, &managed, &into, 256) == arguments(),
            "{name}: {way}: one that names it goes behind the pieces"
        );
        assert_eq!(
            capturing.status(),
            CommandBufferStatus::Committed,
            "{name}: {way}: the capturing one is held"
        );
        event.set_signaled_value(1);
        finished(way, &capturing);
        println!("managed pieces named: {name}: {way}");
        drop((capturing, naming, queue, other, managed, into));
        for block in [cpu, side] {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    /// The bytes [`large`] writes at `at`.
    fn large_byte(at: u64) -> u8 {
        (at / 256 % 251) as u8 + 1
    }

    /// Checks the 256 bytes of a large copy at each of `places`, copied one after the other to
    /// `into`.
    fn large_places(name: &str, into: &Buffer, places: &[u64]) {
        let bytes = read(into, 256 * places.len());
        for (at, got) in places.iter().zip(bytes.chunks(256)) {
            let first = got.iter().position(|&byte| byte != large_byte(*at));
            assert_eq!(first, None, "{name}: the bytes at {at}: {:?}", &got[..4]);
        }
    }

    /// A commit's copy into a Managed buffer's device copy past [`PIECE`] bytes goes in
    /// pieces, so a frame committed after it on another queue, which does not name the buffer,
    /// goes between them, and the command buffer that reads the buffer still reads every byte:
    /// of a range named, and of a new buffer's first bytes. The submit thread is held until both
    /// are committed. With one memory nothing is copied, and they go in their commits' order.
    #[test]
    fn every_device_lets_another_queue_s_frame_pass_a_large_managed_copy() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            const PIECES: u64 = 5;
            let length = PIECES * PIECE;
            let places: Vec<u64> = (0..=PIECES)
                .flat_map(|piece| [(piece * PIECE).wrapping_sub(256), piece * PIECE])
                .filter(|&at| at < length)
                .collect();
            let cpu = (device.take_block(MemoryClass::Shared, length)).expect("a block");
            let mut arena = Arena::new(&device);
            let drawn = arena.buffer();
            let side = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
            let into = device.new_buffer(side.id, 0, LEN, None).expect("a buffer");
            let (loads, frames) = (
                device.new_command_queue(4).expect("a queue"),
                device.new_command_queue(4).expect("a queue"),
            );
            for new in [false, true] {
                let first = if new { length } else { 0 };
                let managed = new_managed(&device, cpu.id, 0, length, first).expect("a buffer");
                for &at in &places {
                    write(&managed, at, &[large_byte(at); 256]);
                }
                if !new {
                    managed.did_modify_range_only(0, length).expect("a name");
                }
                let work = &device.core().work;
                let before = device.counters().metrics().submissions;
                work.pause();
                let load = loads.command_buffer().expect("a command buffer");
                let mut blit = load.blit_command_encoder().expect("an encoder");
                for (index, &at) in places.iter().enumerate() {
                    (blit.copy_from_buffer_to_buffer(&managed, at, &into, 256 * index as u64, 256))
                        .expect("a copy");
                }
                blit.end_encoding();
                load.commit().expect("a commit");
                let frame = frames.command_buffer().expect("a command buffer");
                fill(&frame, &drawn, 1);
                frame.commit().expect("a commit");
                work.resume();
                for cb in [&frame, &load] {
                    finished(name, cb);
                    assert_eq!(cb.error(), None, "{name}");
                }
                let sent = device.counters().metrics().submissions - before;
                let mut last = work.assigned().split_off(work.assigned().len() - 2);
                last.sort_unstable();
                let [(_, loaded), (_, framed)] = last[..] else {
                    unreachable!("two command buffers")
                };
                println!(
                    "managed copy passed: {name}: new {new}, {sent} submissions, the copy's \
                     command buffer at {loaded}, the frame at {framed}"
                );
                assert_eq!(
                    framed < loaded,
                    copied,
                    "{name}: new {new}: the frame passes"
                );
                let submissions = if copied { PIECES + 1 } else { 2 };
                assert_eq!(sent, submissions, "{name}: a submission a piece");
                large_places(name, &into, &places);
                drop((load, frame, managed));
            }
            drop((loads, frames, into, drawn, arena));
            for block in [cpu, side] {
                device.release_block(block).expect("a release");
            }
        });
    }

    /// A host wait for a command buffer ahead of which a large copy goes in pieces ends, and
    /// sends no more of them at once than its queue has room for: with the copy's command buffer
    /// behind one of its queue that waits for an event the host signals later, and with it on a
    /// queue of its own beside that one, whose wait ends first. Each reads its bytes.
    #[test]
    fn every_device_ends_a_host_wait_for_a_large_managed_copy_beside_a_held_queue() {
        each_device_in_both_forms(|name, _, device| {
            let length = 4 * PIECE;
            let places = [0, PIECE, length - 256];
            let mut arena = Arena::new(&device);
            let scratch = arena.buffer();
            let side = (device.take_block(MemoryClass::Shared, 2 * LEN)).expect("a block");
            let into =
                [0, LEN].map(|at| (device.new_buffer(side.id, at, LEN, None)).expect("a buffer"));
            let blocks = [(); 2]
                .map(|()| (device.take_block(MemoryClass::Shared, length)).expect("a block"));
            let (held, beside) = (
                device.new_command_queue(4).expect("a queue"),
                device.new_command_queue(4).expect("a queue"),
            );
            let event = device.new_shared_event().expect("an event");
            let holds = held.command_buffer().expect("a command buffer");
            fill(&holds, &scratch, 1);
            (holds.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            fill(&holds, &scratch, 2);
            holds.commit().expect("a commit");
            let [behind, own] = [(&held, 0), (&beside, 1)].map(|(queue, index)| {
                let managed =
                    new_managed(&device, blocks[index].id, 0, length, 0).expect("a buffer");
                for &at in &places {
                    write(&managed, at, &[large_byte(at); 256]);
                }
                managed.did_modify_range_only(0, length).expect("a name");
                let cb = queue.command_buffer().expect("a command buffer");
                let mut blit = cb.blit_command_encoder().expect("an encoder");
                for (to, &at) in places.iter().enumerate() {
                    let to = 256 * to as u64;
                    (blit.copy_from_buffer_to_buffer(&managed, at, &into[index], to, 256))
                        .expect("a copy");
                }
                blit.end_encoding();
                cb.commit().expect("a commit");
                cb
            });
            std::thread::scope(|scope| {
                let waits = [&behind, &own]
                    .map(|cb| scope.spawn(|| cb.wait_until_completed().expect("a wait")));
                finished(name, &own);
                assert_eq!(
                    behind.status(),
                    CommandBufferStatus::Committed,
                    "{name}: behind the wait"
                );
                event.set_signaled_value(1);
                finished(name, &behind);
                for wait in waits {
                    wait.join().expect("the wait ends");
                }
            });
            for (cb, into) in [&behind, &own].into_iter().zip(&into) {
                assert_eq!(cb.error(), None, "{name}");
                large_places(name, into, &places);
            }
            finished(name, &holds);
            drop((holds, behind, own, held, beside, scratch, into, arena));
            for block in blocks.into_iter().chain([side]) {
                device.release_block(block).expect("a release");
            }
        });
    }

    /// The last piece of a large copy, which goes with its command buffer, waits for room as the
    /// others do, though the host waits for that command buffer, so a queue keeps two pieces in
    /// flight at most: with a command buffer ahead of the copy and its first piece in flight
    /// behind the test's gate, the last goes only once nothing completed for the limit
    /// (`crate::submit::ROOM_LIMIT`). So with one that signals an event. With one memory nothing
    /// is copied, and the command buffer goes at the host's wait.
    #[test]
    fn every_device_keeps_two_pieces_of_a_large_managed_copy_in_flight_under_a_host_wait() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let length = 2 * PIECE;
            let places = [0, PIECE, length - 256];
            let work = &device.core().work;
            let cpu = (device.take_block(MemoryClass::Shared, length)).expect("a block");
            let side = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
            let into = device.new_buffer(side.id, 0, LEN, None).expect("a buffer");
            for signals in [false, true] {
                work.room_limit.store(0, Ordering::Relaxed);
                let managed = new_managed(&device, cpu.id, 0, length, 0).expect("a buffer");
                for &at in &places {
                    write(&managed, at, &[large_byte(at); 256]);
                }
                managed.did_modify_range_only(0, length).expect("a name");
                let queue = device.new_command_queue(4).expect("a queue");
                let event = device.new_shared_event().expect("an event");
                let mut busy = Busy::new(&device);
                busy.commit(name, &queue);
                let load = queue.command_buffer().expect("a command buffer");
                let mut blit = load.blit_command_encoder().expect("an encoder");
                for (index, &at) in places.iter().enumerate() {
                    (blit.copy_from_buffer_to_buffer(&managed, at, &into, 256 * index as u64, 256))
                        .expect("a copy");
                }
                blit.end_encoding();
                if signals {
                    (load.encode_signal_event(event.as_event(), 1)).expect("a signal");
                }
                load.commit().expect("a commit");
                load.send();
                within("the submit thread to take the commit in", || {
                    work.taken_in()
                });
                assert_eq!(
                    work.in_flight(load.queue()).0,
                    2,
                    "{name}: signals {signals}: in flight under a host wait"
                );
                if copied {
                    // A pass reads the limit set.
                    work.room_limit.store(200, Ordering::Relaxed);
                    work.pause();
                    work.resume();
                    within("the last piece at the limit", || {
                        work.in_flight(load.queue()) == (3, false)
                    });
                }
                busy.open();
                finished(name, &load);
                assert_eq!(load.error(), None, "{name}: signals {signals}");
                large_places(name, &into, &places);
                println!("managed copy two in flight: {name}: signals {signals}, copied {copied}");
            }
            drop(into);
            for block in [cpu, side] {
                device.release_block(block).expect("a release");
            }
        });
    }

    /// A command buffer with nothing for the GPU ends where the pieces of a large copy wait for
    /// room, its queue's work held in flight behind the test's gate: committed behind the copy's
    /// command buffer, and as the copy's own, which only declares the buffer, with a reader of the
    /// buffer on another queue to take the pieces first.
    #[test]
    fn every_device_ends_an_empty_command_buffer_where_a_large_managed_copy_waits() {
        each_device_in_both_forms(|name, _, device| {
            let length = 3 * PIECE;
            let work = &device.core().work;
            let cpu = (device.take_block(MemoryClass::Shared, length)).expect("a block");
            let mut arena = Arena::new(&device);
            let into = arena.buffer();
            let declares = |cb: &CommandBuffer, managed: &Buffer| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                (encoder.use_resource(Resource::Buffer(managed), ResourceUsage::READ))
                    .expect("a declaration");
                encoder.end_encoding();
            };
            for own in [false, true] {
                let managed = new_managed(&device, cpu.id, 0, length, 0).expect("a buffer");
                write(&managed, length - 256, &[9; 256]);
                managed.did_modify_range_only(0, length).expect("a name");
                let (queue, other) = (
                    device.new_command_queue(4).expect("a queue"),
                    device.new_command_queue(4).expect("a queue"),
                );
                let mut busy = Busy::new(&device);
                busy.commit(name, &queue);
                let first = queue.command_buffer().expect("a command buffer");
                match own {
                    true => declares(&first, &managed),
                    false => (first.record_for_test(&[&managed], |_, _| {})).expect("a name"),
                }
                first.commit().expect("a commit");
                let second = match own {
                    true => &other,
                    false => &queue,
                };
                let second = second.command_buffer().expect("a command buffer");
                if own {
                    let mut blit = second.blit_command_encoder().expect("an encoder");
                    (blit.copy_from_buffer_to_buffer(&managed, length - 256, &into, 0, 256))
                        .expect("a copy");
                    blit.end_encoding();
                }
                second.commit().expect("a commit");
                within("the submit thread to take the commits in", || {
                    work.taken_in()
                });
                busy.open();
                for cb in [&first, &second] {
                    finished(name, cb);
                    assert_eq!(cb.error(), None, "{name}: own {own}");
                }
                if own {
                    assert!(read(&into, 256) == [9; 256], "{name}: the bytes named");
                }
                println!("managed copy ahead of an empty: {name}: own {own}");
            }
            drop((into, arena));
            device.release_block(cpu).expect("a release");
        });
    }

    /// The pieces of a large copy whose command buffer ends before it is submitted, abandoned at
    /// an event's wait, go with the first command buffer submitted after it, whatever it names.
    #[test]
    fn every_device_takes_the_pieces_an_abandoned_command_buffer_left() {
        each_device_in_both_forms(|name, _, device| {
            let length = PIECE + LEN;
            let cpu = (device.take_block(MemoryClass::Shared, length)).expect("a block");
            let managed = new_managed(&device, cpu.id, 0, length, 0).expect("a buffer");
            let mut arena = Arena::new(&device);
            let into = arena.buffer();
            write(&managed, 0, &[7; 256]);
            managed.did_modify_range_only(0, length).expect("a name");
            let queue = device.new_command_queue(1).expect("a queue");
            let never = device.new_shared_event().expect("an event");
            let capturing = queue.command_buffer().expect("a command buffer");
            (capturing.encode_wait_for_event(never.as_event(), 1)).expect("a wait");
            (capturing.record_for_test(&[&managed], |_, _| {})).expect("a name");
            capturing.commit().expect("a commit");
            queue.abandon();
            finished(name, &capturing);
            assert_eq!(
                capturing.error(),
                Some(CommandBufferError::NotRun),
                "{name}"
            );
            assert_eq!(
                address_bytes(&device, &managed, &into, 256),
                [7; 256],
                "{name}: the pieces went"
            );
            drop((capturing, managed, into, arena));
            device.release_block(cpu).expect("a release");
        });
    }

    /// A texture over a Managed buffer's last bytes, in an image of its own, takes its copy in
    /// behind every piece of a large copy: with the copy's command buffer held at an event's wait,
    /// a command buffer of another queue that reads the texture reads the bytes named.
    #[test]
    fn every_device_reads_a_texture_over_a_large_managed_copy_behind_its_last_piece() {
        each_device_in_both_forms(|name, _, device| {
            // The texture lies across the end of the first piece.
            let at = PIECE - 256;
            let length = 2 * PIECE + LEN;
            let cpu = (device.take_block(MemoryClass::Shared, length)).expect("a block");
            let managed = new_managed(&device, cpu.id, 0, length, 0).expect("a buffer");
            let mut arena = Arena::new(&device);
            let (before, out) = (arena.buffer(), arena.buffer());
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                OVER_TEXELS[0],
                OVER_TEXELS[1],
            );
            d.usage = TextureUsage::SHADER_READ;
            let texture = (managed.new_texture(&d, Some(first), at, OVER_PITCH))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut bytes = vec![0x21; OVER_LEN as usize];
            write(&managed, at, &bytes);
            managed.did_modify_range_only(at, OVER_LEN).expect("a name");
            let reads = queue.command_buffer().expect("a command buffer");
            read_over(&reads, &texture, &before);
            reads.commit().expect("a commit");
            finished(name, &reads);
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = (index % 249) as u8 + 3;
            }
            write(&managed, at, &bytes);
            managed.did_modify_range_only(0, length).expect("a name");
            let event = device.new_shared_event().expect("an event");
            let capturing = queue.command_buffer().expect("a command buffer");
            (capturing.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            (capturing.record_for_test(&[&managed], |_, _| {})).expect("a name");
            capturing.commit().expect("a commit");
            let other = device.new_command_queue(4).expect("a queue");
            let reader = other.command_buffer().expect("a command buffer");
            read_over(&reader, &texture, &out);
            reader.commit().expect("a commit");
            finished(name, &reader);
            let rows = over_rows(&bytes);
            assert!(
                read(&out, rows.len()) == rows,
                "{name}: the texture's reader, the copy's command buffer held"
            );
            event.set_signaled_value(1);
            finished(name, &capturing);
            drop((
                reads, capturing, reader, texture, managed, before, out, arena,
            ));
            device.release_block(cpu).expect("a release");
        });
    }

    /// [`takes_at_naming_commit`] for each way a compute encoder names a buffer: a slot a dispatch
    /// reads, `use_resource` alone, and an indirect dispatch's arguments.
    #[test]
    fn every_device_takes_a_named_range_at_a_commit_whose_compute_encoder_names_its_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let state = add(&device);
            takes_at_naming_commit(name, &device, "a slot a dispatch reads", |cb, managed| {
                kernel(cb, &state, [managed, &zero, &out]);
            });
            assert!(
                read(&out, 256) == arguments(),
                "{name}: the dispatch read the bytes taken at its commit"
            );
            takes_at_naming_commit(name, &device, "use_resource", |cb, managed| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                let read = ResourceUsage::READ;
                (encoder.use_resource(Resource::Buffer(managed), read)).expect("a declaration");
                encoder.end_encoding();
            });
            takes_at_naming_commit(name, &device, "an indirect dispatch", |cb, managed| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                for (slot, buffer) in [&zero, &zero, &out].into_iter().enumerate() {
                    (encoder.set_buffer(Some(buffer), 0, slot as u32)).expect("a buffer");
                }
                (encoder.dispatch_threadgroups_with_indirect_buffer(managed, 0, [16, 1, 1]))
                    .expect("a dispatch");
                encoder.end_encoding();
            });
            drop((state, zero, out, arena));
        });
    }

    /// The ways a render encoder names a buffer that the test below takes.
    #[derive(Clone, Copy, Debug)]
    enum RenderWay {
        /// A vertex slot a draw reads.
        VertexSlot,
        /// A fragment slot, with a draw.
        FragmentSlot,
        /// `use_resource` alone.
        UseResource,
        /// An indexed draw's index buffer.
        IndexBuffer,
        /// An indirect draw's arguments.
        IndirectDraw,
        /// An indexed indirect draw's arguments.
        IndexedIndirectDraw,
        /// The tessellation factor buffer, set.
        TessellationFactors,
        /// The pass's visibility result buffer.
        VisibilityResults,
    }

    /// 16-bit indices from the start of `buffer`.
    fn u16_indices(buffer: &Buffer) -> IndexBuffer<'_> {
        IndexBuffer {
            buffer,
            offset: 0,
            index_type: IndexType::UInt16,
        }
    }

    /// [`takes_at_naming_commit`] for each way a render encoder names a buffer ([`RenderWay`]).
    #[test]
    fn every_device_takes_a_named_range_at_a_commit_whose_render_encoder_names_its_buffer() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_in_both_forms(|name, _, device| {
            let state = render_state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let indices = buffers.of(&device, &[0, 0, 1, 0, 2, 0, 0, 0]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            use RenderWay as W;
            let ways = [
                W::VertexSlot,
                W::FragmentSlot,
                W::UseResource,
                W::IndexBuffer,
                W::IndirectDraw,
                W::IndexedIndirectDraw,
                W::TessellationFactors,
                W::VisibilityResults,
            ];
            for way in ways {
                let what = format!("{way:?}");
                takes_at_naming_commit(name, &device, &what, |cb, managed| {
                    let mut d = pass(&color, None);
                    if let W::VisibilityResults = way {
                        d.visibility_result_buffer = Some(managed.clone());
                    }
                    let mut encoder = (cb.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {way:?}: {error}"));
                    let ok = |result: Result<(), Error>| {
                        result.unwrap_or_else(|error| panic!("{name}: {way:?}: {error}"))
                    };
                    let triangle = PrimitiveType::Triangle;
                    ok(encoder.set_render_pipeline_state(&state));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    match way {
                        W::VertexSlot => {
                            ok(encoder.set_vertex_buffer(Some(managed), 0, 0));
                            ok(encoder.draw_primitives(triangle, 0, 3, 1, 0));
                        }
                        W::FragmentSlot => {
                            ok(encoder.set_fragment_buffer(Some(managed), 0, 0));
                            ok(encoder.draw_primitives(triangle, 0, 3, 1, 0));
                        }
                        W::UseResource => {
                            let read = ResourceUsage::READ;
                            ok(encoder.use_resource(Resource::Buffer(managed), read));
                        }
                        W::IndexBuffer => {
                            let indexed = u16_indices(managed);
                            ok(encoder.draw_indexed_primitives(triangle, 3, indexed, 1, 0, 0));
                        }
                        W::IndirectDraw => {
                            ok(encoder.draw_primitives_indirect(triangle, managed, 0));
                        }
                        W::IndexedIndirectDraw => {
                            let indexed = u16_indices(&indices);
                            let draw = encoder
                                .draw_indexed_primitives_indirect(triangle, indexed, managed, 0);
                            ok(draw);
                        }
                        W::TessellationFactors => {
                            ok(encoder.set_tessellation_factor_buffer(Some(managed), 0, 0));
                        }
                        W::VisibilityResults => {}
                    }
                    encoder.end_encoding();
                });
            }
            drop((state, positions, colors, indices, color, buffers));
        });
    }

    /// The ways a blit encoder names a buffer that the test below takes.
    #[derive(Clone, Copy, Debug)]
    enum BlitWay {
        /// A copy's source.
        CopySource,
        /// A copy's destination.
        CopyDestination,
        /// A fill.
        Fill,
        /// A copy into a texture's source.
        TexelSource,
        /// A copy out of a texture's destination.
        TexelDestination,
        /// `synchronize_resource`.
        Synchronize,
    }

    /// [`takes_at_naming_commit`] for each way a blit encoder names a buffer ([`BlitWay`]).
    #[test]
    fn every_device_takes_a_named_range_at_a_commit_whose_blit_encoder_names_its_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (source, out) = (arena.buffer(), arena.buffer());
            write(&source, 0, &arguments());
            // 8 by 8 texels of 4 bytes: the 256 bytes.
            let texture = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let rows = BufferLayout {
                offset: 0,
                bytes_per_row: 32,
                bytes_per_image: 0,
            };
            let (at, size) = (TexturePlace::default(), [8, 8, 1]);
            use BlitWay as W;
            let ways = [
                W::CopySource,
                W::CopyDestination,
                W::Fill,
                W::TexelSource,
                W::TexelDestination,
                W::Synchronize,
            ];
            for way in ways {
                let what = format!("{way:?}");
                takes_at_naming_commit(name, &device, &what, |cb, managed| {
                    let mut blit = cb.blit_command_encoder().expect("an encoder");
                    let ok = |result: Result<(), Error>| {
                        result.unwrap_or_else(|error| panic!("{name}: {way:?}: {error}"))
                    };
                    match way {
                        W::CopySource => {
                            ok(blit.copy_from_buffer_to_buffer(managed, 0, &out, 0, 256));
                        }
                        W::CopyDestination => {
                            ok(blit.copy_from_buffer_to_buffer(&source, 0, managed, 0, 256));
                        }
                        W::Fill => ok(blit.fill_buffer(managed, 16..256, 0)),
                        W::TexelSource => {
                            ok(blit.copy_from_buffer(managed, rows, size, &texture, at));
                        }
                        W::TexelDestination => {
                            ok(blit.copy_from_buffer(&source, rows, size, &texture, at));
                            ok(blit.copy_from_texture_to_buffer(&texture, at, size, managed, rows));
                        }
                        W::Synchronize => ok(blit.synchronize_resource(Resource::Buffer(managed))),
                    }
                    blit.end_encoding();
                });
            }
            assert!(
                read(&out, 256) == arguments(),
                "{name}: the copy read the bytes taken at its commit"
            );
            drop((texture, source, out, arena));
        });
    }

    /// A buffer no encoder names keeps the bytes taken last, in either form, as Metal on a
    /// discrete Mac GPU (an AMD Radeon Pro 5300M) keeps them (`Buffer::did_modify_range`): zeros
    /// taken, a table written and named, three commits whose kernels reach other buffers alone,
    /// and a reach by address alone reads the zeros where the device keeps a copy, the table where
    /// it does not; none of them captures anything. The range stays with the buffer, which goes
    /// with it pending.
    #[test]
    fn every_device_keeps_the_bytes_taken_last_for_a_buffer_no_encoder_names() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, other, out, into) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let zeros = vec![0; 256];
            write(&managed, 0, &zeros);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                device_bytes(&device, &managed, &into, 256) == zeros,
                "{name}: the zeros"
            );
            let table: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
            write(&managed, 0, &table);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = counters.metrics().managed_bytes_captured;
            for _ in 0..3 {
                let elsewhere = queue.command_buffer().expect("a command buffer");
                kernel(&elsewhere, &state, [&other, &zero, &out]);
                ran(name, &elsewhere);
            }
            let reached = address_bytes(&device, &managed, &into, 256);
            let captured = counters.metrics().managed_bytes_captured - before;
            assert_eq!(captured, 0, "{name}: nothing names the buffer");
            let last: &[u8] = if copied { &zeros } else { &table };
            assert!(
                reached == last,
                "{name}: a reach by address alone reads the bytes taken last (device copy: \
                 {copied})"
            );
            drop(managed);
            let after = queue.command_buffer().expect("a command buffer");
            kernel(&after, &state, [&other, &zero, &out]);
            ran(name, &after);
            println!("managed never named: {name}: device copy {copied}");
            drop((after, queue, state, zero, other, out, into, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Bytes the consumer changed and never named reach the GPU with a range named beside them,
    /// as an AMD Radeon Pro 5300M uploads them (`Buffer::did_modify_range`): a buffer of 256 bytes
    /// taken whole at its making; every byte written again and `0..64` and `192..256` named, the
    /// 128 between them not; a kernel that reads the buffer reads every new byte, in either form.
    #[test]
    fn every_device_takes_the_bytes_left_out_between_two_named_ranges() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let run = |bytes: &[u8], captured: u64| {
                let before = counters.metrics().managed_bytes_captured;
                let reader = queue.command_buffer().expect("a command buffer");
                kernel(&reader, &state, [&managed, &zero, &out]);
                ran(name, &reader);
                assert!(
                    read(&out, 256) == bytes,
                    "{name}: the reader reads every byte written (device copy: {copied})"
                );
                assert_eq!(
                    counters.metrics().managed_bytes_captured - before,
                    captured * u64::from(copied),
                    "{name}: captured (device copy: {copied})"
                );
            };
            let bytes = |seed: u32| -> Vec<u8> { (0..256).map(|i| (i * 7 + seed) as u8).collect() };
            let mut last = bytes(3);
            write(&managed, 0, &last);
            run(&last, 256);
            for seed in [5, 9] {
                last = bytes(seed);
                write(&managed, 0, &last);
                for start in [0, 192] {
                    (managed.did_modify_range(start, 64))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                run(&last, 256);
            }
            run(&last, 0);
            println!("managed beside a name: {name}: device copy {copied}");
            drop((queue, state, managed, zero, out, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// [`every_device_takes_the_bytes_left_out_between_two_named_ranges`] for a draw: a buffer of
    /// zeros, the three positions of a triangle over the whole target written 64 bytes into it,
    /// the 64 bytes ahead of them and the last 64 named, a draw that reads the positions. Every
    /// texel is the triangle's; from the zeros the draw would cover none.
    #[test]
    fn every_device_draws_from_the_bytes_left_out_between_two_named_ranges() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let state = render_state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (_, colors) = vertices(&device, &mut buffers);
            let format = PixelFormat::RGBA8Unorm;
            let color = target(&device, format, TextureUsage::RENDER_TARGET);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let drawn = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&managed), 64, 0));
                // The three blue ones.
                ok(encoder.set_vertex_buffer(Some(&colors), 48, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                ran(name, &command_buffer);
                read_texels(&color, 4)
            };
            write(&managed, 0, &[0; 256]);
            let black = texels(|_, _| [0.0, 0.0, 0.0, 1.0]);
            assert!(drawn() == black, "{name}: the zeros cover no texel");
            write(&managed, 64, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            for start in [0, 192] {
                ok(managed.did_modify_range(start, 64));
            }
            assert!(
                drawn() == texels(|_, _| BLUE),
                "{name}: the draw reads the positions written (device copy: {copied})"
            );
            println!("managed beside a name, drawn: {name}: device copy {copied}");
            drop((queue, state, managed, color, colors, buffers));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A copy-in takes a buffer of [`WHOLE_COPY_IN`] bytes whole for 64 of them named, and a
    /// longer one's 64 bytes alone, where the device keeps a copy; `did_modify_range_only` takes
    /// its range alone of either; and [`Buffer::modified_range`] answers what the copy-in reads.
    /// The buffer's last 256 bytes, written and not named, are what a kernel then reads.
    #[test]
    fn every_device_takes_a_managed_buffer_whole_up_to_the_bound() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            for (length, bound) in [(WHOLE_COPY_IN, true), (WHOLE_COPY_IN + 256, false)] {
                let cpu = (device.take_block(MemoryClass::Shared, length))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let managed = (new_managed(&device, cpu.id, 0, length, length))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let ok = |named: Result<(), Error>| {
                    named.unwrap_or_else(|error| panic!("{name}: {length}: {error}"));
                };
                let reads = |end: u8, captured: u64| {
                    let before = counters.metrics().managed_bytes_captured;
                    let reader = queue.command_buffer().expect("a command buffer");
                    kernel_at(&reader, &state, [&managed, &zero, &out], length - 256);
                    ran(&format!("{name}: {length}"), &reader);
                    assert_eq!(
                        read(&out, 256),
                        [end; 256],
                        "{name}: {length}: the last bytes"
                    );
                    assert_eq!(
                        counters.metrics().managed_bytes_captured - before,
                        captured * u64::from(copied),
                        "{name}: {length}: captured (device copy: {copied})"
                    );
                };
                let all = |value: u8| write(&managed, 0, &vec![value; length as usize]);
                all(1);
                reads(1, length);
                // Named alone: nothing past it.
                all(2);
                ok(managed.did_modify_range_only(0, 64));
                reads(if copied { 1 } else { 2 }, 64);
                // Named by the two halves of `did_modify_range`.
                all(3);
                let whole = bound && copied;
                let range = (managed.modified_range(0, 64))
                    .unwrap_or_else(|error| panic!("{name}: {length}: {error}"));
                assert_eq!(
                    range.range(),
                    (0, if whole { length } else { 64 }),
                    "{name}: {length}: what the copy-in may read"
                );
                ok(range.did_modify());
                let end = if bound || !copied { 3 } else { 1 };
                reads(end, if whole { length } else { 64 });
                // A range of no bytes names nothing.
                all(4);
                ok(managed.did_modify_range(64, 0));
                reads(if copied { end } else { 4 }, 0);
                let past = managed.modified_range(length, 1).err();
                assert!(
                    matches!(past, Some(Error::Refused(Refusal::ModifiedRange { .. }))),
                    "{name}: {length}: a range past the buffer: {past:?}"
                );
                drop(managed);
                (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            println!("managed whole up to the bound: {name}: device copy {copied}");
            drop((queue, state, zero, out, arena));
        });
    }

    /// A Managed buffer made again over the bytes a save kept of it, as after a VM's resume: its
    /// device copy's bytes, some the GPU's, put back through another buffer over the copy's block,
    /// and the mark that a command wrote them given back ([`Buffer::device_copy_written`],
    /// [`Device::restore_managed_buffer`]). A range then named takes its own bytes alone, and the
    /// GPU's stay beside it, a change the consumer never named left out; made again as one no
    /// command wrote, the whole buffer is taken, that change with it. A buffer no command wrote answers false, and so does every buffer of a device that
    /// keeps one copy, whose kernel reads the consumer's bytes.
    #[test]
    fn every_device_keeps_the_gpu_s_bytes_of_a_managed_buffer_made_again() {
        const LENGTH: u64 = 256;
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let mut arena = Arena::new(&device);
            let (zero, out, saved) = (arena.buffer(), arena.buffer(), arena.buffer());
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"));
            };
            let block = |class| {
                (device.take_block(class, LENGTH)).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let blit = |record: &dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                ok(record(&mut encoder));
                encoder.end_encoding();
                ran(name, &command_buffer);
            };
            let seen = |managed: &Buffer| {
                let reader = queue.command_buffer().expect("a command buffer");
                kernel(&reader, &state, [managed, &zero, &out]);
                ran(name, &reader);
                read(&out, LENGTH as usize)
            };
            let cpu = block(MemoryClass::Shared);
            let first = (new_managed(&device, cpu.id, 0, LENGTH, LENGTH))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            write(&first, 0, &[0x11; LENGTH as usize]);
            ok(first.did_modify_range(0, LENGTH));
            seen(&first);
            assert!(!first.device_copy_written(), "{name}: read alone");
            blit(&|encoder| encoder.fill_buffer(&first, 128..192, 0x22));
            assert_eq!(first.device_copy_written(), copied, "{name}: after a fill");
            let mut kept = [0x11; LENGTH as usize];
            kept[128..192].fill(0x22);
            // The save: the bytes the device copy holds. A read of it leaves the mark.
            blit(&|encoder| encoder.copy_from_buffer_to_buffer(&first, 0, &saved, 0, LENGTH));
            assert_eq!(read(&saved, LENGTH as usize), kept, "{name}: the save");
            let written = first.device_copy_written();
            drop(first);
            // The consumer's bytes, the GPU's not among them where the device keeps a copy.
            let mut host = kept;
            if copied {
                host[128..192].fill(0x11);
            }
            for given_back in [true, false] {
                let mut now = host;
                let copy = copied.then(|| block(MemoryClass::Private));
                let place = copy.as_ref().map(|copy| (copy.id, 0));
                let again = (device.restore_managed_buffer(
                    (cpu.id, 0),
                    place,
                    LENGTH,
                    given_back && written,
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                write(&again, 0, &now);
                if let Some(copy) = &copy {
                    let bytes = (device.new_buffer(copy.id, 0, LENGTH, None))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    blit(&|encoder| {
                        encoder.copy_from_buffer_to_buffer(&saved, 0, &bytes, 0, LENGTH)
                    });
                }
                assert_eq!(again.device_copy_written(), given_back && copied, "{name}");
                assert_eq!(seen(&again), kept, "{name}: the bytes given back");
                // The first 64 bytes named, the last 64 changed and never named.
                now[..64].fill(0x33);
                now[192..].fill(0x44);
                write(&again, 0, &now);
                ok(again.did_modify_range(0, 64));
                let mut want = if given_back && copied { kept } else { now };
                want[..64].fill(0x33);
                assert_eq!(
                    seen(&again),
                    want,
                    "{name}: a range named, the mark given back: {given_back}"
                );
                drop(again);
                if let Some(copy) = copy {
                    ok(device.release_block(copy));
                }
            }
            ok(device.release_block(cpu));
            println!("managed made again: {name}: device copy {copied}");
            drop((queue, state, zero, out, saved, arena));
        });
    }

    /// The ways a command buffer writes a Managed buffer, or may, that the test below takes.
    #[derive(Clone, Copy, Debug)]
    enum GpuWrite {
        /// A slot a kernel writes.
        Slot,
        /// `use_resource` for writing alone, with a kernel that writes nothing of it.
        Declared,
        /// A blit's fill of its bytes `128..192`.
        Fill,
        /// A blit's copy into a texture over it.
        Texture,
        /// A kernel that may write through an address, the buffer declared for reading alone.
        Unbound,
    }

    /// Once a command that may write a Managed buffer's device copy is recorded, a copy-in takes
    /// the ranges named alone, as an AMD Radeon Pro 5300M does with a GPU's write pending
    /// (`Buffer::did_modify_range`), so the GPU's bytes stay outside them: for each [`GpuWrite`], a
    /// buffer taken whole at its making and written by the GPU; every byte of the consumer's
    /// written again and `0..64` named; a kernel reads the new bytes there and what the device
    /// copy held elsewhere. A range asked for before the write ([`Buffer::modified_range`]), which
    /// answered the whole buffer, and named after it takes its own bytes alone too. With one copy
    /// the kernel reads the consumer's bytes.
    #[test]
    fn every_device_keeps_the_gpu_s_bytes_beside_a_named_range() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, other, out, into) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let (reads, steps, unbound) = (add(&device), step(&device), add_unbound(&device));
            let queue = device.new_command_queue(4).expect("a queue");
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = 128u64.next_multiple_of(align);
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            for way in [
                GpuWrite::Slot,
                GpuWrite::Declared,
                GpuWrite::Fill,
                GpuWrite::Texture,
                GpuWrite::Unbound,
            ] {
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {way:?}: {error}"));
                };
                let length = pitch.max(256);
                let cpu = (device.take_block(MemoryClass::Shared, length))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let managed = (new_managed(&device, cpu.id, 0, length, length))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                write(&managed, 0, &vec![0x11; length as usize]);
                let asked = (managed.modified_range(0, 64))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let whole = if copied { length } else { 64 };
                assert_eq!(
                    asked.range(),
                    (0, whole),
                    "{name}: {way:?}: before the write"
                );
                let writer = queue.command_buffer().expect("a command buffer");
                match way {
                    GpuWrite::Slot | GpuWrite::Declared | GpuWrite::Unbound => {
                        let mut encoder = (writer.compute_command_encoder(DispatchType::Serial))
                            .expect("an encoder");
                        let usage = match way {
                            GpuWrite::Declared => ResourceUsage::WRITE,
                            _ => ResourceUsage::READ,
                        };
                        let (state, buffers): (_, &[&Buffer]) = match way {
                            GpuWrite::Slot => (&steps, &[&managed]),
                            GpuWrite::Unbound => (&unbound, &[&zero, &zero, &other]),
                            _ => (&reads, &[&zero, &zero, &other]),
                        };
                        ok(encoder.set_compute_pipeline_state(state));
                        for (slot, buffer) in buffers.iter().enumerate() {
                            ok(encoder.set_buffer(Some(buffer), 0, slot as u32));
                        }
                        if !matches!(way, GpuWrite::Slot) {
                            ok(encoder.use_resource(Resource::Buffer(&managed), usage));
                        }
                        ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                        encoder.end_encoding();
                    }
                    GpuWrite::Fill => {
                        let mut blit = writer.blit_command_encoder().expect("an encoder");
                        ok(blit.fill_buffer(&managed, 128..192, 0x77));
                        blit.end_encoding();
                    }
                    GpuWrite::Texture => {
                        let mut d = TextureDescriptor::new(
                            TextureType::Type2D,
                            PixelFormat::RGBA8Unorm,
                            32,
                            1,
                        );
                        d.usage = TextureUsage::SHADER_READ;
                        let texture = (managed.new_texture(&d, Some(first), 0, pitch))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        let mut blit = writer.blit_command_encoder().expect("an encoder");
                        let at = TexturePlace {
                            slice: 0,
                            level: 0,
                            origin: [0; 3],
                        };
                        let layout = BufferLayout {
                            offset: 0,
                            bytes_per_row: 128,
                            bytes_per_image: 0,
                        };
                        ok(blit.copy_from_buffer(&zero, layout, [32, 1, 1], &texture, at));
                        blit.end_encoding();
                    }
                }
                ok(writer.commit());
                finished("the writer", &writer);
                assert_eq!(writer.error(), None, "{name}: {way:?}");
                // A copy that names the buffer, so a texture's own image is back in its bytes.
                let mut held = device_bytes(&device, &managed, &into, 256);
                for (value, range) in [(0x22, Some(asked)), (0x33, None)] {
                    write(&managed, 0, &vec![value; length as usize]);
                    let range = match range {
                        Some(asked) => asked,
                        None => {
                            let now = (managed.modified_range(0, 64))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            assert_eq!(now.range(), (0, 64), "{name}: {way:?}: after the write");
                            now
                        }
                    };
                    ok(range.did_modify());
                    let before = counters.metrics().managed_bytes_captured;
                    let reader = queue.command_buffer().expect("a command buffer");
                    kernel(&reader, &reads, [&managed, &zero, &out]);
                    ok(reader.commit());
                    finished("the reader", &reader);
                    assert_eq!(reader.error(), None, "{name}: {way:?}");
                    let new = if copied { 64 } else { 256 };
                    held[..new].fill(value);
                    assert!(
                        read(&out, 256) == held,
                        "{name}: {way:?}: the named bytes new, the device copy's beside them \
                         (device copy: {copied})"
                    );
                    assert_eq!(
                        counters.metrics().managed_bytes_captured - before,
                        64 * u64::from(copied),
                        "{name}: {way:?}: the named range alone"
                    );
                }
                drop((writer, managed));
                (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            println!("managed written by the gpu: {name}: device copy {copied}");
            drop((queue, reads, steps, unbound, zero, other, out, into, arena));
        });
    }

    /// A range named narrower than a later write is taken with its own bytes as they are at the
    /// first commit that names the buffer, and nothing past it, once a command may have written
    /// the device copy, as the test's own copies out of it are recorded to (`Buffer::did_modify_range`;
    /// no Metal run measures the write after the name): zeros taken, `64..128` named, all 256 bytes then written
    /// with no name, and a kernel that reads the buffer reads the new bytes in `64..128` and
    /// zeros elsewhere where the device keeps a copy, the new bytes throughout where it does not.
    #[test]
    fn every_device_takes_a_narrow_named_range_and_nothing_past_it() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let mut arena = Arena::new(&device);
            let (zero, out, into) = (arena.buffer(), arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let zeros = vec![0; 256];
            write(&managed, 0, &zeros);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                device_bytes(&device, &managed, &into, 256) == zeros,
                "{name}: the zeros"
            );
            (managed.did_modify_range(64, 64)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let table: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
            write(&managed, 0, &table);
            let before = counters.metrics().managed_bytes_captured;
            let reader = queue.command_buffer().expect("a command buffer");
            kernel(&reader, &state, [&managed, &zero, &out]);
            reader.commit().expect("a commit");
            let captured = counters.metrics().managed_bytes_captured - before;
            finished("the reader", &reader);
            assert_eq!(reader.error(), None, "{name}");
            assert_eq!(
                captured,
                64 * u64::from(copied),
                "{name}: the named range alone"
            );
            let mut expected = table.clone();
            if copied {
                expected[..64].fill(0);
                expected[128..].fill(0);
            }
            assert!(
                read(&out, 256) == expected,
                "{name}: the reader reads the named range's new bytes{} (device copy: {copied})",
                if copied { " and zeros past it" } else { "" }
            );
            println!("managed narrow name: {name}: device copy {copied}");
            drop((reader, queue, state, managed, zero, out, into, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A texture over a Managed buffer names the buffer wherever a command names the texture
    /// (`Buffer::did_modify_range`), in either form: a row of the buffer written and named, a
    /// command buffer of other buffers captures nothing at its commit, and one whose one command
    /// copies the texture's texels captures the row at its commit where the device keeps a copy
    /// and reads it.
    #[test]
    fn every_device_takes_a_named_range_at_a_commit_that_names_a_texture_over_its_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let counters = device.counters();
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, mut bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let (scratch, out) = (arena.buffer(), arena.buffer());
            let queue = device.new_command_queue(4).expect("a queue");
            let row = OVER_PITCH as usize..(OVER_PITCH + OVER_ROW) as usize;
            bytes[row.clone()].fill(0x6D);
            write(&managed, OVER_PITCH, &bytes[row]);
            (managed.did_modify_range(OVER_PITCH, OVER_ROW))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = counters.metrics().managed_bytes_captured;
            let elsewhere = queue.command_buffer().expect("a command buffer");
            fill(&elsewhere, &scratch, 1);
            elsewhere.commit().expect("a commit");
            finished("a fill of another buffer", &elsewhere);
            let captured = counters.metrics().managed_bytes_captured - before;
            assert_eq!(captured, 0, "{name}: {form}: another buffer's commit");
            let reader = queue.command_buffer().expect("a command buffer");
            read_over(&reader, &texture, &out);
            let before = counters.metrics().managed_bytes_captured;
            reader.commit().expect("a commit");
            let captured = counters.metrics().managed_bytes_captured - before;
            finished("the texture's reader", &reader);
            assert_eq!(reader.error(), None, "{name}: {form}");
            assert_eq!(
                captured,
                OVER_ROW * u64::from(copied),
                "{name}: {form}: the reader's commit (device copy: {copied})"
            );
            assert!(
                read(&out, 4 * OVER_ROW as usize) == over_rows(&bytes),
                "{name}: {form}: the reader reads the row named"
            );
            println!("managed named through a texture: {name}: {form}");
            drop((
                elsewhere, reader, queue, texture, managed, scratch, out, arena,
            ));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A commit looks up among the ranges named only the Managed buffers with a device copy its
    /// encoders name (`crate::capture::Names`): a command buffer whose dispatch binds a Managed
    /// buffer and two Shared ones, and whose blits copy out of a texture over another Managed
    /// buffer and a texture over a Shared one into Shared buffers, looks up the two Managed
    /// buffers, once each, where the device keeps a copy, and nothing where it keeps one.
    #[test]
    fn every_device_s_commit_looks_up_only_the_managed_buffers_with_a_copy_it_names() {
        use crate::kept::Handle;
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.has_unified_memory();
            let take = || {
                (device.take_block(MemoryClass::Shared, 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (cpu, cpu_over, cpu_shared) = (take(), take(), take());
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (over_managed, _, texture, form) = over_texture(name, &device, cpu_over.id, true);
            // A texture over a Shared buffer, as `over_texture` makes one, at the next index.
            let over_shared = (device.new_buffer(cpu_shared.id, 0, OVER_LEN, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let index = IndexClass::Texture.range().start + 1;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                OVER_TEXELS[0],
                OVER_TEXELS[1],
            );
            d.usage = TextureUsage::SHADER_READ;
            let shared_texture = (over_shared.new_texture(&d, Some(index), 0, OVER_PITCH))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            let (zero, out, into, shared_into) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            let state = add(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            kernel(&command_buffer, &state, [&managed, &zero, &out]);
            read_over(&command_buffer, &texture, &into);
            read_over(&command_buffer, &shared_texture, &shared_into);
            let mut looked = command_buffer.capture_lookups();
            looked.sort_unstable();
            let mut want = match copied {
                true => vec![managed.address(), over_managed.address()],
                false => Vec::new(),
            };
            want.sort_unstable();
            assert_eq!(
                looked, want,
                "{name}: {form}: the buffers the commit looks up (device copy: {copied})"
            );
            ran(name, &command_buffer);
            drop((
                command_buffer,
                queue,
                state,
                texture,
                shared_texture,
                managed,
                over_managed,
                over_shared,
                zero,
                out,
                into,
                shared_into,
                arena,
            ));
            for block in [cpu, cpu_over, cpu_shared] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// The copy-in waits at its capture's number in the commit order, not on the command buffer
    /// whose commit captured it (`crate::capture`): with that one, whose kernel reads the buffer,
    /// held, waiting on an event of its own or behind a held command buffer of its queue, a kernel
    /// committed after it on another queue reads the bytes named before, at once, in either form.
    /// The capturing command buffer is still held when the reader completes.
    #[test]
    fn every_device_reads_bytes_named_before_its_commit_while_the_capturing_one_waits() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.core().unified_memory();
            let mut arena = Arena::new(&device);
            let (zero, out, scratch) = (arena.buffer(), arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let (queue, other) = (
                device.new_command_queue(4).expect("a queue"),
                device.new_command_queue(4).expect("a queue"),
            );
            for (behind, byte) in [(false, 0xB2), (true, 0xC3)] {
                let event = device.new_shared_event().expect("an event");
                // Behind: an older command buffer of the queue, committed before the bytes are
                // named, waits on the event; the capturing one waits on nothing of its own.
                let older = behind.then(|| {
                    let older = queue.command_buffer().expect("a command buffer");
                    (older.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
                    fill(&older, &scratch, 1);
                    older.commit().expect("a commit");
                    older
                });
                let bytes = vec![byte; 256];
                write(&managed, 0, &bytes);
                (managed.did_modify_range(0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let capturing = queue.command_buffer().expect("a command buffer");
                if !behind {
                    (capturing.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
                }
                kernel(&capturing, &state, [&managed, &zero, &scratch]);
                capturing.commit().expect("a commit");

                let reader = other.command_buffer().expect("a command buffer");
                kernel(&reader, &state, [&managed, &zero, &out]);
                ran(name, &reader);
                assert_eq!(
                    capturing.status(),
                    CommandBufferStatus::Committed,
                    "{name}: the capturing command buffer is held (behind: {behind})"
                );
                assert!(
                    read(&out, 256) == bytes,
                    "{name}: a later commit of another queue reads the bytes named before it, \
                     the capturing one held (behind: {behind}, device copy: {copied})"
                );
                event.set_signaled_value(1);
                finished("the capturing one", &capturing);
                if let Some(older) = &older {
                    finished("the older one", older);
                }
                drop((older, capturing, reader, event));
            }
            println!("managed capture held: {name}: device copy {copied}");
            drop((managed, state, queue, other, zero, out, scratch, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The copy-in never goes ahead of an older command buffer of its queue (`crate::capture`): one
    /// that writes the bytes shaders reach of the range, unsent behind an event wait, then the
    /// consumer's bytes named, then a reader on the same queue. With two copies the copy-in goes
    /// after the older one's write, and the reader reads the consumer's bytes; with one copy the
    /// older one's write is the buffer's bytes, written after the consumer's, which the reader
    /// reads.
    #[test]
    fn every_device_keeps_a_copy_in_behind_its_queue_s_older_command_buffers() {
        each_device_in_both_forms(|name, _, device| {
            let copied = !device.core().unified_memory();
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_shared_event().expect("an event");

            let writer = queue.command_buffer().expect("a command buffer");
            (writer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            fill(&writer, &managed, 0x7777_7777);
            writer.commit().expect("a commit");
            let bytes = vec![0xD4; 256];
            write(&managed, 0, &bytes);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let reader = queue.command_buffer().expect("a command buffer");
            kernel(&reader, &state, [&managed, &zero, &out]);
            reader.commit().expect("a commit");
            event.set_signaled_value(1);
            finished("the writer", &writer);
            finished("the reader", &reader);
            assert_eq!((writer.error(), reader.error()), (None, None), "{name}");
            let expected = if copied { bytes } else { vec![0x77; 256] };
            assert!(
                read(&out, 256) == expected,
                "{name}: the reader reads {} (device copy: {copied})",
                if copied {
                    "the consumer's bytes, copied in after the older write"
                } else {
                    "the older write, made after the consumer's"
                }
            );
            println!("managed capture order: {name}: device copy {copied}");
            drop((
                writer, reader, event, queue, managed, state, zero, out, arena,
            ));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A copy-in goes just ahead of its taker, behind every command buffer committed before its
    /// capture, wherever the upload of the capturing commit goes: in a submission of its own ahead
    /// of them, or ahead of an earlier command buffer in the taker's (`crate::capture`). No command
    /// buffer committed before the capture reads its bytes. A Managed buffer's 0x11s are taken at a
    /// first commit; R, committed on the queue, reads the buffer; the consumer writes 0x22s and
    /// names them; a second Managed buffer's device copy puts its zeroing in the upload of the next
    /// commit; and C, committed after on the same queue, reads the buffer and takes the capture.
    /// With `flushed`, R waits on an event, and every upload not yet submitted goes at once and
    /// completes while R and C are held: the upload goes alone, and C's submission, once the event
    /// is signalled, has none. Else R and C join one group behind the busy gate ([`behind_busy`]),
    /// the upload ahead of R in its submission. With two copies R reads the 0x11s; in either form C
    /// reads the 0x22s.
    fn copy_in_after_earlier(flushed: bool) {
        each_device_in_both_forms(|name, _, device| {
            let two = !device.has_unified_memory();
            let mut arena = Arena::new(&device);
            let (zero, r_out, c_out) = (arena.buffer(), arena.buffer(), arena.buffer());
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(16).expect("a queue");
            let event = device.new_shared_event().expect("an event");
            let (old, new) = (vec![0x11; 256], vec![0x22; 256]);
            write(&managed, 0, &old);
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = queue.command_buffer().expect("a command buffer");
            kernel(&first, &state, [&managed, &zero, &r_out]);
            first.commit().expect("a commit");
            finished("the first", &first);
            // The consumer's 0x22s named, and a second Managed buffer whose device copy's zeroing
            // goes in the upload of the next commit.
            let name_and_make = || {
                write(&managed, 0, &new);
                (managed.did_modify_range(0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (new_managed(&device, cpu.id, 4096, 256, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let commit = |out: &Buffer, wait: bool| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if wait {
                    (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
                }
                kernel(&command_buffer, &state, [&managed, &zero, out]);
                command_buffer.commit().expect("a commit");
                command_buffer
            };
            let (mut taken, mut grouped) = (None, false);
            if flushed {
                let reader = commit(&r_out, true);
                let other = name_and_make();
                let capturer = commit(&c_out, false);
                let core = device.core();
                let value = core.work.flush();
                (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(
                    (reader.status(), capturer.status()),
                    (
                        CommandBufferStatus::Committed,
                        CommandBufferStatus::Committed
                    ),
                    "{name}: R and C held as the upload completes"
                );
                event.set_signaled_value(1);
                taken = Some((reader, capturer, other));
            } else {
                behind_busy(name, &device, &queue, |_, _, _| {
                    let reader = commit(&r_out, false);
                    within(name, || reader.status() == CommandBufferStatus::Scheduled);
                    let other = name_and_make();
                    let capturer = commit(&c_out, false);
                    within(name, || capturer.status() == CommandBufferStatus::Scheduled);
                    grouped = device.core().work.in_flight(capturer.queue()).1;
                    taken = Some((reader, capturer, other));
                });
            }
            let (reader, capturer, other) = taken.expect("R and C");
            finished("R", &reader);
            finished("C", &capturer);
            assert_eq!((reader.error(), capturer.error()), (None, None), "{name}");
            let (r_bytes, c_bytes) = (read(&r_out, 256), read(&c_out, 256));
            println!(
                "{name}: device copy {two}; flushed {flushed}; R and C in the group held \
                 {grouped}; R read the bytes named before {} (its first bytes {:?}), C the new \
                 bytes {}",
                r_bytes == old,
                &r_bytes[..4],
                c_bytes == new
            );
            assert!(flushed || grouped, "{name}: R and C in the group held");
            if two {
                assert!(
                    r_bytes == old,
                    "{name}: R reads the bytes named before the capture"
                );
            }
            assert!(c_bytes == new, "{name}: C reads the new bytes");
            drop((reader, capturer, other, first, event, queue, state, managed));
            drop((zero, r_out, c_out, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// [`copy_in_after_earlier`] with the upload flushed alone while R and C are held.
    #[test]
    fn every_device_runs_a_copy_in_behind_an_earlier_reader_after_its_upload_went_ahead() {
        copy_in_after_earlier(true);
    }

    /// [`copy_in_after_earlier`] with R ahead of C in C's submission, behind its upload.
    #[test]
    fn every_device_runs_a_copy_in_behind_an_earlier_reader_in_its_submission() {
        copy_in_after_earlier(false);
    }

    /// A commit with nothing for the GPU takes the ranges named of the buffers its encoders name,
    /// and nothing of any other (`crate::capture`): a Managed buffer written and named, then a
    /// command buffer that `encode` leaves with nothing for the GPU, naming the buffer where
    /// `names`, committed and waited for. With a device copy, where it names the buffer its commit
    /// captured the range, its one submission was the copy-in, and it completed after it, its GPU
    /// start and end one time as for any command buffer with nothing for the GPU, it counted in
    /// none of the stage histograms its retirement fills (the copy's GPU run is the runtime's own,
    /// and its handlers waited for it), and the next commit captures nothing; where it does not,
    /// its commit captured nothing and the next commit, which names the buffer, captures the
    /// range. Either way that next commit reads the bytes in the device copy. With one copy nothing
    /// is captured or submitted. Without a copy-in it counts once in each stage histogram.
    fn empty_commit_takes_named_ranges(
        name: &str,
        device: &Device,
        names: bool,
        encode: impl FnOnce(&CommandBuffer, &Buffer),
    ) {
        let copied = !device.has_unified_memory();
        let counters = device.counters();
        let take = || {
            (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let (cpu, side) = (take(), take());
        let into = (device.new_buffer(side.id, 0, 256, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let managed = (new_managed(device, cpu.id, 0, 256, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        // The creation's upload goes first, with a commit of its own.
        device_bytes(device, &managed, &into, 256);
        let bytes = vec![0xE7; 256];
        write(&managed, 0, &bytes);
        (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        encode(&command_buffer, &managed);
        let before = counters.metrics();
        command_buffer.commit().expect("a commit");
        let committed = counters.metrics();
        finished("the empty one", &command_buffer);
        let after = counters.metrics();
        let captured = committed.managed_bytes_captured - before.managed_bytes_captured;
        let (one, now) = (u64::from(copied), u64::from(copied && names));
        assert_eq!(
            (
                captured,
                after.submissions - before.submissions,
                after.runtime_command_buffers - before.runtime_command_buffers,
            ),
            (256 * now, now, now),
            "{name}: captured at its commit, its submissions and the runtime's command buffers \
             in them (device copy: {copied}, names the buffer: {names})"
        );
        assert_eq!(
            (command_buffer.status(), command_buffer.error()),
            (CommandBufferStatus::Completed, None),
            "{name}"
        );
        let (start, end) = (
            command_buffer.gpu_start_time(),
            command_buffer.gpu_end_time(),
        );
        assert!(
            start == end && start > 0,
            "{name}: GPU times {start}, {end}"
        );
        // Its stages: commit to scheduled as it was scheduled, and the three its retirement fills,
        // which leave out one whose submission was the copy-in.
        let stages = |m: &crate::Metrics| {
            [
                m.commit_to_scheduled,
                m.scheduled_to_gpu_start,
                m.gpu_run,
                m.gpu_end_to_handler,
            ]
            .map(|histogram| histogram.iter().sum::<u64>())
        };
        let counted: Vec<u64> = (stages(&after).iter().zip(stages(&before)))
            .map(|(a, b)| a - b)
            .collect();
        assert_eq!(
            counted,
            [1, 1 - now, 1 - now, 1 - now],
            "{name}: the stages it counted (device copy: {copied}, names the buffer: {names})"
        );
        let read = device_bytes(device, &managed, &into, 256);
        let next = counters.metrics().managed_bytes_captured - after.managed_bytes_captured;
        assert_eq!(
            next,
            256 * (one - now),
            "{name}: the next commit, which names the buffer, captures what this one did not"
        );
        assert!(
            read == bytes,
            "{name}: the bytes shaders reach (device copy: {copied})"
        );
        println!("managed empty commit: {name}: device copy {copied}, {captured} bytes captured");
        drop((command_buffer, queue, managed, into));
        for block in [cpu, side] {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    #[test]
    fn every_device_takes_nothing_at_a_commit_with_no_commands() {
        each_device_in_both_forms(|name, _, device| {
            empty_commit_takes_named_ranges(name, &device, false, |_, _| {});
        });
    }

    /// [`empty_commit_takes_named_ranges`] with a command buffer whose one compute encoder
    /// declares the Managed buffer by `use_resource` and dispatches nothing.
    #[test]
    fn every_device_takes_named_ranges_at_a_commit_that_only_declares_the_buffer() {
        each_device_in_both_forms(|name, _, device| {
            empty_commit_takes_named_ranges(name, &device, true, |command_buffer, managed| {
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                let read = ResourceUsage::READ;
                (encoder.use_resource(Resource::Buffer(managed), read)).expect("a declaration");
                encoder.end_encoding();
            });
        });
    }

    /// [`empty_commit_takes_named_ranges`] with a command buffer whose one dispatch, over the
    /// Managed buffer, is of a kernel that writes no memory, and so records nothing.
    #[test]
    fn every_device_takes_named_ranges_at_a_commit_whose_dispatch_has_no_effects() {
        each_device_in_both_forms(|name, _, device| {
            let quiet = quiet_step(&device);
            let before = device.counters().metrics().dispatches_without_effects;
            empty_commit_takes_named_ranges(name, &device, true, |command_buffer, managed| {
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&quiet).expect("a state");
                encoder.set_buffer(Some(managed), 0, 0).expect("a buffer");
                (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])).expect("a dispatch");
                encoder.end_encoding();
            });
            let elided = device.counters().metrics().dispatches_without_effects - before;
            assert_eq!(elided, 1, "{name}: the dispatch recorded nothing");
        });
    }

    /// Records into `command_buffer` a copy of `at..at + len` of the bytes shaders reach at
    /// `managed`'s address into the same range of `into`, a Shared buffer.
    fn copy_out(
        command_buffer: &CommandBuffer,
        managed: &Buffer,
        into: &Buffer,
        at: u64,
        len: u64,
    ) {
        let (source, from) = managed.device_range();
        let (target, to) = into.device_range();
        command_buffer
            .record_for_test(&[managed, into], |device, command| {
                let region = vk::BufferCopy {
                    src_offset: from + at,
                    dst_offset: to + at,
                    size: len,
                };
                // SAFETY: the command buffer is recording; both ranges are the buffers', which it
                // keeps.
                unsafe { device.cmd_copy_buffer(command, source, target, &[region]) };
            })
            .expect("a copy");
    }

    /// A Managed buffer of `len` bytes with a device copy, its bytes `bytes` and named whole, and a
    /// Shared buffer as long to copy its device copy into, with their blocks.
    fn named_whole(
        device: &Device,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> (Buffer, Buffer, [Block; 2]) {
        let cpu = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let side = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let into = (device.new_buffer(side.id, 0, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let managed = (new_managed(device, cpu.id, 0, len, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        write(&managed, 0, bytes);
        (managed.did_modify_range(0, len)).unwrap_or_else(|error| panic!("{name}: {error}"));
        (managed, into, [cpu, side])
    }

    /// A range of three 16 MiB units named arrives whole at one commit, copied on the GPU from the
    /// consumer's block: the commit takes no staging and allocates nothing. It prints the commit's
    /// time on the host.
    #[test]
    fn every_device_copies_a_long_named_range_with_no_staging() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let counters = device.counters();
            device.core().pool.await_internals();
            let len = 3 * MemoryClass::Shared.block_len();
            let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let (managed, into, blocks) = named_whole(&device, name, len, &bytes);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            copy_out(&command_buffer, &managed, &into, 0, len);
            let before = (counters.metrics(), counters.gauges().staging_bytes);
            let began = Instant::now();
            command_buffer.commit().expect("a commit");
            let commit = began.elapsed();
            let after = (counters.metrics(), counters.gauges().staging_bytes);
            finished("the copy", &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert!(
                read(&into, len as usize) == bytes,
                "{name}: the named bytes"
            );
            assert_eq!(
                after.0.managed_bytes_captured - before.0.managed_bytes_captured,
                len,
                "{name}: captured"
            );
            assert_eq!(
                (after.0.consumer_allocations, after.1),
                (before.0.consumer_allocations, before.1),
                "{name}: the commit takes no staging and allocates nothing"
            );
            println!(
                "managed long range: {name}: {} MiB named, the commit {:.3} ms on the host",
                len >> 20,
                commit.as_secs_f64() * 1e3
            );
            drop((command_buffer, queue, managed, into));
            for block in blocks {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A Managed buffer over an imported dma-buf, a block the runtime does not map: the buffer
    /// has no `contents`, and the consumer writes the pages through its own mapping (here the
    /// memfd behind the dma-buf). Written and named, a kernel committed after reads the bytes,
    /// with a device copy or without; written and named again, the next one reads the new bytes.
    /// A device that imports no such dma-buf is passed over, as the import tests check its
    /// refusal.
    #[cfg(target_os = "linux")]
    #[test]
    fn every_device_makes_a_managed_buffer_over_an_imported_dma_buf() {
        use crate::tests::import::on_device::import_memfd;
        use std::os::unix::fs::FileExt;
        each_device_in_both_forms(|name, _, device| {
            const LEN: u64 = 64 << 10;
            let copied = !device.core().unified_memory();
            let Some((block, pages, _)) = import_memfd(name, &device, &[0; LEN as usize], LEN)
            else {
                return;
            };
            assert_eq!(
                (block.class, block.contents),
                (MemoryClass::Shared, None),
                "{name}: an imported dma-buf's block, Shared and not mapped by the runtime"
            );
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let managed = (new_managed(&device, block.id, 0, 256, 0)).unwrap_or_else(|error| {
                panic!("{name}: a Managed buffer over the import: {error}")
            });
            assert!(
                managed.contents().is_none(),
                "{name}: no mapping of the runtime's"
            );
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            for word in [0xA1u8, 0xB2] {
                let bytes = vec![word; 256];
                (pages.write_all_at(&bytes, 0)).expect("the consumer's write");
                (managed.did_modify_range(0, 256))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                kernel(&command_buffer, &state, [&managed, &zero, &out]);
                ran(name, &command_buffer);
                assert!(
                    read(&out, 256) == bytes,
                    "{name}: the bytes written through the consumer's mapping, {word:#x} \
                     (device copy: {copied})"
                );
            }
            println!("managed over a dma-buf: {name}: read twice (device copy: {copied})");
            drop((managed, queue, zero, out, arena));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The texels of the texture over a Managed buffer the tests below read, RGBA8Unorm.
    const OVER_TEXELS: [u32; 2] = [16, 4];
    const OVER_ROW: u64 = 64;
    /// A texel past the row: no device lays a linear image's rows there, so the texture is an
    /// image of its own.
    const OVER_PITCH: u64 = OVER_ROW + 4;
    const OVER_LEN: u64 = 512;

    /// A buffer of [`OVER_LEN`] bytes in Shared block `cpu`, its bytes written, and a texture over
    /// it at [`OVER_PITCH`] made after. Where `managed`, a Managed buffer whose bytes are named and
    /// taken by a commit that has run before the texture is made, so the texture's first copy in
    /// is owed by its making alone: with two copies (`Device::has_unified_memory` false) its
    /// buffer's entry owes it (`crate::over::ManagedOvers`); with one, as over a Shared buffer
    /// (else), the Shared rules copy it in for each submission (`crate::over`). Returns the
    /// buffer, its bytes, the texture and its form printed.
    fn over_texture(
        name: &str,
        device: &Device,
        cpu: BlockId,
        managed: bool,
    ) -> (Buffer, Vec<u8>, Texture, String) {
        let buffer = match managed {
            true => new_managed(device, cpu, 0, OVER_LEN, 0),
            false => device.new_buffer(cpu, 0, OVER_LEN, None),
        }
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let bytes: Vec<u8> = (0..OVER_LEN).map(|i| (i % 251) as u8 + 1).collect();
        write(&buffer, 0, &bytes);
        if managed {
            (buffer.did_modify_range(0, OVER_LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let capture = queue.command_buffer().expect("a command buffer");
            // Its commands name the buffer, so its commit takes the range.
            (capture.record_for_test(&[&buffer], |_, _| {})).expect("a command buffer's commands");
            capture.commit().expect("a commit");
            finished(name, &capture);
        }
        let first = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
        let mut d = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::RGBA8Unorm,
            OVER_TEXELS[0],
            OVER_TEXELS[1],
        );
        d.usage = TextureUsage::SHADER_READ;
        let texture = (buffer.new_texture(&d, Some(first), 0, OVER_PITCH))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (two, own, entry) = (
            !device.has_unified_memory(),
            texture.copied_over().is_some(),
            texture.managed_over().is_some(),
        );
        assert!(own, "{name}: an image of its own");
        assert_eq!(
            entry,
            managed && two,
            "{name}: owed by its buffer's entry over a Managed buffer with two copies"
        );
        let kind = if managed { "Managed" } else { "Shared" };
        let form = format!(
            "over a {kind} buffer, two copies {two}, an image of its own {own}, owed by its \
             buffer's entry {entry}"
        );
        (buffer, bytes, texture, form)
    }

    /// Encodes a copy of the texture's texels into `into`, packed.
    fn read_over(command_buffer: &CommandBuffer, texture: &Texture, into: &Buffer) {
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        let at = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: OVER_ROW,
            bytes_per_image: 0,
        };
        let size = [OVER_TEXELS[0], OVER_TEXELS[1], 1];
        (blit.copy_from_texture_to_buffer(texture, at, size, into, layout)).expect("a copy");
        blit.end_encoding();
    }

    /// The texture's texels as they lie in `bytes`, packed.
    fn over_rows(bytes: &[u8]) -> Vec<u8> {
        (0..u64::from(OVER_TEXELS[1]))
            .flat_map(|row| {
                let at = (row * OVER_PITCH) as usize;
                bytes[at..at + OVER_ROW as usize].iter().copied()
            })
            .collect()
    }

    /// A texture over a buffer in an image of its own ([`over_texture`], over a Managed buffer
    /// where `managed`, else a Shared one) is read by two queues behind the busy gate
    /// ([`two_queues`]): by A's command buffer numbered `reader`, the first of A's to read it, and
    /// by B1, committed after it and run before it. Both read the buffer's bytes: Metal's texture
    /// over a buffer shares the buffer's storage, and a command buffer committed after a
    /// `didModifyRange:` and a commit reads what it named (over a Shared buffer, what the host
    /// wrote before the commit). A3 is in A's
    /// group held when B1 is submitted, A4 held for room in no group. The form, A's submissions
    /// in flight and group held as B1 commits, and the order they ran in are printed.
    fn over_read_from_two_queues(reader: u32, managed: bool) {
        let body = |name: &str, _: &crate::Instance, device: Device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (buffer, bytes, texture, form) = over_texture(name, &device, cpu.id, managed);
            let mut arena = Arena::new(&device);
            let (a_read, b_read) = (arena.buffer(), arena.buffer());
            let encode =
                |number: u32, command_buffer: &CommandBuffer, after: bool| match (number, after) {
                    (6, false) => read_over(command_buffer, &texture, &b_read),
                    (number, false) if number == reader => {
                        read_over(command_buffer, &texture, &a_read)
                    }
                    _ => {}
                };
            let mut held = None;
            let log = two_queues(name, &device, (true, 2), encode, |_, a_work| {
                held = Some(device.core().work.in_flight(a_work[0].queue()));
            });
            let rows = over_rows(&bytes);
            let (a_bytes, b_bytes) = (read(&a_read, rows.len()), read(&b_read, rows.len()));
            println!(
                "{name}: {form}; A's submissions in flight and group held as B1 commits \
                 {held:?}; log {log:?}; A{reader} read the bytes {}, B1 {} (its first texels \
                 {:?}, the bytes' {:?})",
                a_bytes == rows,
                b_bytes == rows,
                &b_bytes[..8],
                &rows[..8]
            );
            assert_eq!(
                held,
                Some((2, true)),
                "{name}: A's group held as B1 commits"
            );
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: B1 ran ahead of A3 to A5");
            assert!(
                a_bytes == rows,
                "{name}: A{reader} reads the buffer's bytes"
            );
            assert!(b_bytes == rows, "{name}: B1 reads the buffer's bytes");
            drop((texture, buffer, a_read, b_read, arena));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        };
        // Over a Shared buffer the form is the same on every device.
        match managed {
            true => each_device_in_both_forms(body),
            false => each_device(body),
        }
    }

    /// [`over_read_from_two_queues`] with A3, in A's group held when B1 passes it, the first of
    /// A's to read the texture.
    #[test]
    fn every_device_reads_a_managed_texture_over_on_a_queue_passing_a_group_that_reads_it() {
        over_read_from_two_queues(3, true);
    }

    /// [`over_read_from_two_queues`] with A3, in A's group held when B1 passes it, over a Shared
    /// buffer: each submission copies the texture in for its own commands (`crate::over`).
    #[test]
    fn every_device_reads_a_shared_texture_over_on_a_queue_passing_a_group_that_reads_it() {
        over_read_from_two_queues(3, false);
    }

    /// [`over_read_from_two_queues`] with A4, held for room in no group when B1 passes it, the
    /// first of A's to read the texture.
    #[test]
    fn every_device_reads_a_managed_texture_over_on_a_queue_passing_one_held_for_room() {
        over_read_from_two_queues(4, true);
    }

    /// A copy in a texture over a Managed buffer in an image of its own owes ([`over_texture`])
    /// stays owed to a command buffer committed before a capture that copies the texture in, as
    /// that capture's copy in runs ahead of a later command buffer only (`crate::capture`). Behind
    /// the busy gate ([`behind_busy`]), R reads the texture; then the consumer writes and names
    /// the texture's last row, and C, committed after on the same queue, takes the capture and
    /// reads the texture. R runs first and reads the buffer's bytes in the other rows (Metal
    /// leaves the named row undefined for it, `MTLBuffer.h` `didModifyRange:`); C reads the new
    /// bytes in every row. With `held`, [`UNSEEN_JOINS`] command buffers join the queue's group
    /// held first, so R is held for room in no group when C commits; else R is in the group held.
    fn over_read_before_a_capture(held: bool) {
        each_device_in_both_forms(|name, _, device| {
            let counters = device.counters();
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, mut bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let before = over_rows(&bytes);
            let mut arena = Arena::new(&device);
            let (r_read, c_read) = (arena.buffer(), arena.buffer());
            let queue = device.new_command_queue(16).expect("a queue");
            let mut kept = Vec::new();
            let mut counted = 0;
            behind_busy(name, &device, &queue, |_, _, _| {
                for _ in 0..UNSEEN_JOINS * usize::from(held) {
                    let joins = queue.command_buffer().expect("a command buffer");
                    (joins.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                    joins.commit().expect("a commit");
                    kept.push(joins);
                }
                let room = counters.metrics().held_for_room;
                let reader = queue.command_buffer().expect("a command buffer");
                read_over(&reader, &texture, &r_read);
                reader.commit().expect("a commit");
                within(name, || reader.status() == CommandBufferStatus::Scheduled);
                counted = counters.metrics().held_for_room - room;
                let at = 3 * OVER_PITCH;
                let row = at as usize..(at + OVER_ROW) as usize;
                bytes[row.clone()].fill(0xC5);
                write(&managed, at, &bytes[row]);
                (managed.did_modify_range(at, OVER_ROW))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let capturer = queue.command_buffer().expect("a command buffer");
                read_over(&capturer, &texture, &c_read);
                capturer.commit().expect("a commit");
                within(name, || capturer.status() == CommandBufferStatus::Scheduled);
                kept.extend([reader, capturer]);
            });
            for command_buffer in &kept {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let (after, unnamed) = (over_rows(&bytes), 3 * OVER_ROW as usize);
            let (r_bytes, c_bytes) = (read(&r_read, after.len()), read(&c_read, after.len()));
            println!(
                "{name}: {form}; R held for room {counted}; R read the bytes outside the \
                 named row {} (its first texels {:?}, the bytes' {:?}), C the new bytes {}",
                r_bytes[..unnamed] == before[..unnamed],
                &r_bytes[..8],
                &before[..8],
                c_bytes == after
            );
            assert_eq!(counted, u64::from(held), "{name}: R held for room");
            assert!(
                r_bytes[..unnamed] == before[..unnamed],
                "{name}: R reads the buffer's bytes outside the named row"
            );
            assert!(c_bytes == after, "{name}: C reads the new bytes");
            drop((texture, managed, r_read, c_read, arena, queue, kept));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A texture made over a Managed buffer after a commit took a range of it, that command buffer
    /// still in the group held behind the busy gate ([`behind_busy`]), reads the bytes named, in a
    /// command buffer that joins the group: the copy into the texture's image goes behind the copy
    /// of the range.
    #[test]
    fn every_device_reads_a_texture_made_over_a_managed_buffer_behind_a_held_capture() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let managed = new_managed(&device, cpu.id, 0, OVER_LEN, 0).expect("a buffer");
            let mut arena = Arena::new(&device);
            let out = arena.buffer();
            let queue = device.new_command_queue(16).expect("a queue");
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            write(&managed, 0, &[0x11; OVER_LEN as usize]);
            managed.did_modify_range_only(0, OVER_LEN).expect("a name");
            let older = queue.command_buffer().expect("a command buffer");
            (older.record_for_test(&[&managed], |_, _| {})).expect("a name");
            older.commit().expect("a commit");
            finished(name, &older);
            let bytes: Vec<u8> = (0..OVER_LEN).map(|i| (i % 251) as u8 + 1).collect();
            let mut kept = Vec::new();
            behind_busy(name, &device, &queue, |_, _, _| {
                write(&managed, 0, &bytes);
                managed.did_modify_range_only(0, OVER_LEN).expect("a name");
                let capturing = queue.command_buffer().expect("a command buffer");
                (capturing.record_for_test(&[&managed], |_, _| {})).expect("a name");
                capturing.commit().expect("a commit");
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    OVER_TEXELS[0],
                    OVER_TEXELS[1],
                );
                d.usage = TextureUsage::SHADER_READ;
                let texture = (managed.new_texture(&d, Some(index), 0, OVER_PITCH))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let reader = queue.command_buffer().expect("a command buffer");
                read_over(&reader, &texture, &out);
                reader.commit().expect("a commit");
                within(name, || reader.status() == CommandBufferStatus::Scheduled);
                kept.extend([capturing, reader]);
            });
            for cb in &kept {
                finished(name, cb);
                assert_eq!(cb.error(), None, "{name}");
            }
            let rows = over_rows(&bytes);
            let got = read(&out, rows.len());
            assert!(got == rows, "{name}: the texture reads {:?}", &got[..8]);
            drop((older, kept, managed, out, arena, queue));
            device.release_block(cpu).expect("a release");
        });
    }

    /// [`over_read_before_a_capture`] with R in the group held when C commits.
    #[test]
    fn every_device_reads_a_managed_texture_over_in_a_group_ahead_of_a_later_capture() {
        over_read_before_a_capture(false);
    }

    /// [`over_read_before_a_capture`] with R held for room in no group when C commits.
    #[test]
    fn every_device_reads_a_managed_texture_over_held_for_room_ahead_of_a_later_capture() {
        over_read_before_a_capture(true);
    }

    /// Encodes a copy of `from`'s bytes, packed, into the texture's texels.
    fn write_over(command_buffer: &CommandBuffer, texture: &Texture, from: &Buffer) {
        write_rows(command_buffer, texture, from, OVER_TEXELS[1]);
    }

    /// Encodes a copy of `from`'s bytes, packed, into the texture's first `rows` rows.
    fn write_rows(command_buffer: &CommandBuffer, texture: &Texture, from: &Buffer, rows: u32) {
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: OVER_ROW,
            bytes_per_image: 0,
        };
        let size = [OVER_TEXELS[0], rows, 1];
        let at = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        (blit.copy_from_buffer(from, layout, size, texture, at)).expect("a copy");
        blit.end_encoding();
    }

    /// A texture over a Managed buffer in an image of its own ([`over_texture`]) owes its copy in,
    /// a fill of the buffer on the GPU having run since it was read. Behind the busy gate
    /// ([`behind_busy`]) a command buffer writes the texture's first row, waits at an event nothing
    /// signals, and is abandoned with that first part in the group held: the part goes, and the
    /// texture takes its copy in first, as the part writes one row of it alone. A reader of the
    /// buffer then finds the fill in the other rows, not the texels the image held before it.
    #[test]
    fn every_device_copies_a_managed_texture_over_in_for_the_sent_part_of_an_abandoned_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, _, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let (first, pattern) = (arena.buffer(), arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, OVER_LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let into = (device.new_buffer(block.id, 0, OVER_LEN, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            write(&pattern, 0, &[0x3C; OVER_ROW as usize]);
            let queue = device.new_command_queue(16).expect("a queue");
            let never = device.new_shared_event().expect("a shared event");
            let reads = queue.command_buffer().expect("a command buffer");
            read_over(&reads, &texture, &first);
            let mut blit = reads.blit_command_encoder().expect("an encoder");
            (blit.fill_buffer(&managed, 0..OVER_LEN, 0x77)).expect("a fill");
            blit.end_encoding();
            reads.commit().expect("a commit");
            finished(name, &reads);
            let mut kept = None;
            behind_busy(name, &device, &queue, |_, _, _| {
                let writes = queue.command_buffer().expect("a command buffer");
                write_rows(&writes, &texture, &pattern, 1);
                (writes.encode_wait_for_event(never.as_event(), 1)).expect("a wait");
                fill(&writes, &first, 1);
                writes.commit().expect("a commit");
                within("the first part in the group held", || {
                    device.core().work.in_flight(writes.queue()).1
                });
                let before = device.counters().metrics().submissions;
                queue.abandon();
                within("the group sent", || {
                    device.counters().metrics().submissions > before
                });
                kept = Some(writes);
            });
            let writes = kept.expect("the command buffer abandoned");
            finished(name, &writes);
            assert_eq!(writes.error(), Some(CommandBufferError::NotRun), "{name}");
            let reader = queue.command_buffer().expect("a command buffer");
            let mut blit = reader.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(&managed, 0, &into, 0, OVER_LEN)).expect("a copy");
            blit.end_encoding();
            reader.commit().expect("a commit");
            finished(name, &reader);
            let bytes = read(&into, OVER_LEN as usize);
            let rest = &bytes[OVER_PITCH as usize..];
            println!(
                "{name}: {form}; the first row {:?}, the rest the fill's {}",
                &bytes[..8],
                rest.iter().all(|&byte| byte == 0x77)
            );
            assert_eq!(
                rest.iter().position(|&byte| byte != 0x77),
                None,
                "{name}: the fill past the row written (the first byte that differs)"
            );
            drop((reads, writes, reader, texture, managed, into, arena));
            for block in [cpu, block] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// The bytes a commit copies into a Managed buffer's device copy count in the expected run of
    /// the command buffer they go ahead of, 16 MiB as the most a submission holds, so copies that
    /// would pass it together go in no one submission: behind the busy work, three commits of a
    /// queue whose command buffers ran 1 ms each name a Managed buffer. Of a small range they go
    /// as one group; of three quarters of the bound, as three submissions. With one memory nothing
    /// is copied, and they go as one group.
    #[test]
    fn every_device_counts_the_bytes_a_commit_copies_in_its_expected_run() {
        each_device_in_both_forms(|name, _, device| {
            let length = 12 << 20;
            let cpu = (device.take_block(MemoryClass::Shared, length + LEN)).expect("a block");
            let managed = new_managed(&device, cpu.id, 0, length, length).expect("a buffer");
            let into = device
                .new_buffer(cpu.id, length, LEN, None)
                .expect("a buffer");
            for (named, copies) in [(256, false), (length, true)] {
                let queue = device.new_command_queue(16).expect("a queue");
                behind_busy(name, &device, &queue, |busy, before, _| {
                    let sent = || device.counters().metrics().submissions - before;
                    let held: Vec<_> = (0..3)
                        .map(|_| {
                            managed.did_modify_range_only(0, named).expect("a name");
                            let cb = queue.command_buffer().expect("a command buffer");
                            let mut blit = cb.blit_command_encoder().expect("an encoder");
                            (blit.copy_from_buffer_to_buffer(&managed, 0, &into, 0, 256))
                                .expect("a copy");
                            blit.end_encoding();
                            cb.commit().expect("a commit");
                            cb
                        })
                        .collect();
                    for cb in &held {
                        within(name, || cb.status() != CommandBufferStatus::Committed);
                    }
                    let first = sent();
                    queue.send_now(held.last().expect("a command buffer"));
                    let split = copies && !device.has_unified_memory();
                    let groups = if split { 3 } else { 1 };
                    within(name, || sent() >= first + groups);
                    busy.open();
                    for cb in &held {
                        finished(name, cb);
                    }
                    println!(
                        "managed copy run: {name}: {named} bytes named, {} submissions",
                        sent() - first
                    );
                    assert_eq!(sent(), first + groups, "{name}: {named} bytes a commit");
                });
            }
            drop((managed, into));
            device.release_block(cpu).expect("a release");
        });
    }

    /// A GPU write of a texture over a Managed buffer in an image of its own ([`over_texture`]),
    /// by a command buffer committed before a capture over part of the texture's bytes and not
    /// yet submitted as the capture is taken, reaches a command buffer committed after the
    /// capture outside the range named: Metal's device copy keeps a GPU write outside a
    /// `didModifyRange:`'s range, and the range's new bytes reach a command buffer committed after
    /// it (`MTLBuffer.h`). Behind the busy gate ([`behind_busy`]), W copies a pattern into the
    /// whole texture; then the consumer writes and names the texture's last row, and R, committed
    /// after on the same queue, takes the capture and reads the texture. R reads W's pattern in
    /// the other rows and, with two copies, the new bytes in the named row; with one, W's write
    /// there races the consumer's, which Metal leaves undefined. With `held`, [`UNSEEN_JOINS`]
    /// command buffers join the queue's group held first, so W is held for room in no group when
    /// R commits; else W is in the group held. There, with two copies, R, which takes the copy-in,
    /// leads its own group, so W's group goes first (`crate::capture::Captured::names_written`):
    /// W's submission is counted before R is scheduled, while the busy work still holds the GPU.
    /// Held for room, or with one copy, nothing goes before the busy work ends.
    fn over_write_before_a_capture(held: bool) {
        each_device_in_both_forms(|name, _, device| {
            let counters = device.counters();
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let len = over_rows(&bytes).len();
            let mut arena = Arena::new(&device);
            let (pattern, r_read) = (arena.buffer(), arena.buffer());
            write(&pattern, 0, &vec![0x3C; len]);
            let queue = device.new_command_queue(16).expect("a queue");
            let mut kept = Vec::new();
            let (mut counted, mut unsent, mut in_flight, mut split) = (0, false, (0, false), false);
            behind_busy(name, &device, &queue, |_, _, _| {
                for _ in 0..UNSEEN_JOINS * usize::from(held) {
                    let joins = queue.command_buffer().expect("a command buffer");
                    (joins.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                    joins.commit().expect("a commit");
                    kept.push(joins);
                }
                let metrics = counters.metrics();
                let (room, sent) = (metrics.held_for_room, metrics.submissions);
                let writer = queue.command_buffer().expect("a command buffer");
                write_over(&writer, &texture, &pattern);
                writer.commit().expect("a commit");
                within(name, || writer.status() == CommandBufferStatus::Scheduled);
                counted = counters.metrics().held_for_room - room;
                let at = 3 * OVER_PITCH;
                write(&managed, at, &[0xC5; OVER_ROW as usize]);
                (managed.did_modify_range(at, OVER_ROW))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let reader = queue.command_buffer().expect("a command buffer");
                read_over(&reader, &texture, &r_read);
                // Read before R's commit, which takes the capture first: W's group may go as R
                // is staged after it (`crate::capture`).
                unsent = counters.metrics().submissions == sent;
                in_flight = device.core().work.in_flight(writer.queue());
                reader.commit().expect("a commit");
                within(name, || reader.status() == CommandBufferStatus::Scheduled);
                split = counters.metrics().submissions > sent;
                kept.extend([writer, reader]);
            });
            for command_buffer in &kept {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let (r_bytes, named) = (read(&r_read, len), 3 * OVER_ROW as usize);
            let (outside, inside) = (
                r_bytes[..named].iter().all(|&byte| byte == 0x3C),
                r_bytes[named..].iter().all(|&byte| byte == 0xC5),
            );
            println!(
                "{name}: {form}; W held for room {counted}, the queue's submissions in \
                 flight and group held as R commits {in_flight:?}, W not yet submitted as R's \
                 commit took the capture {unsent}, W's group sent ahead of R as R came, the busy \
                 work still holding the GPU {split}; R read W's bytes outside the named row \
                 {outside} (its first texels {:?}), the new bytes in it {inside} (its first \
                 texels there {:?})",
                &r_bytes[..8],
                &r_bytes[named..named + 8]
            );
            assert_eq!(counted, u64::from(held), "{name}: W held for room");
            assert!(
                unsent,
                "{name}: W not yet submitted as the capture is taken"
            );
            let two = !device.has_unified_memory();
            assert_eq!(
                split,
                two && !held,
                "{name}: W's group goes ahead of R as R comes only in the group held, with two copies"
            );
            assert!(outside, "{name}: R reads W's bytes outside the named row");
            if two {
                assert!(inside, "{name}: R reads the new bytes in the named row");
            }
            drop((texture, managed, pattern, r_read, arena, queue, kept));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// [`over_write_before_a_capture`] with W in the group held when R commits.
    #[test]
    fn every_device_keeps_a_managed_texture_over_s_write_in_a_group_outside_a_later_capture() {
        over_write_before_a_capture(false);
    }

    /// [`over_write_before_a_capture`] with W held for room in no group when R commits.
    #[test]
    fn every_device_keeps_a_managed_texture_over_s_write_held_for_room_outside_a_later_capture() {
        over_write_before_a_capture(true);
    }

    /// A write of a texture over a Managed buffer in an image of its own ([`over_texture`]) by A3,
    /// in A's group held, and a capture of the texture's last row taken by B1, committed after on
    /// another queue and run ahead of A3 ([`two_queues`]): B1 takes the copy-in, which runs before
    /// the write and copies nothing back for it (`crate::capture`). B1 reads the buffer's bytes
    /// outside the named row and, with two copies, the new bytes in it; A4, committed before the
    /// capture and run after A3, reads A3's bytes outside the named row; and a blit that reads the
    /// buffer once all completed, taking the copy back A3 owes, reads A3's bytes there too.
    #[test]
    fn every_device_keeps_a_managed_texture_over_s_write_held_behind_a_passing_capture() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let len = over_rows(&bytes).len();
            let mut arena = Arena::new(&device);
            let (pattern, a_read, b_read, later) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            write(&pattern, 0, &vec![0x3C; len]);
            let encode =
                |number: u32, command_buffer: &CommandBuffer, after: bool| match (number, after) {
                    (3, false) => write_over(command_buffer, &texture, &pattern),
                    (4, false) => read_over(command_buffer, &texture, &a_read),
                    (6, false) => read_over(command_buffer, &texture, &b_read),
                    _ => {}
                };
            let at = 3 * OVER_PITCH;
            let mut held = None;
            let log = two_queues(name, &device, (true, 2), encode, |_, a_work| {
                held = Some(device.core().work.in_flight(a_work[0].queue()));
                write(&managed, at, &[0xC5; OVER_ROW as usize]);
                (managed.did_modify_range(at, OVER_ROW))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            });
            let queue = device.new_command_queue(1).expect("a queue");
            let reader = queue.command_buffer().expect("a command buffer");
            let mut blit = reader.blit_command_encoder().expect("an encoder");
            let whole = later.length();
            (blit.copy_from_buffer_to_buffer(&managed, 0, &later, 0, whole)).expect("a copy");
            blit.end_encoding();
            reader.commit().expect("a commit");
            finished(name, &reader);
            let (rows, named) = (over_rows(&bytes), 3 * OVER_ROW as usize);
            let (a_bytes, b_bytes) = (read(&a_read, len), read(&b_read, len));
            let held_bytes = read(&later, whole as usize);
            let (b_outside, b_inside, a_outside) = (
                b_bytes[..named] == rows[..named],
                b_bytes[named..].iter().all(|&byte| byte == 0xC5),
                a_bytes[..named].iter().all(|&byte| byte == 0x3C),
            );
            let kept = (0..3).all(|row| {
                let at = (row * OVER_PITCH) as usize;
                held_bytes[at..at + OVER_ROW as usize]
                    .iter()
                    .all(|&byte| byte == 0x3C)
            });
            println!(
                "{name}: {form}; A's submissions in flight and group held as B1 commits \
                 {held:?}; log {log:?}; B1 read the buffer's bytes outside the named row \
                 {b_outside} (its first texels {:?}, the bytes' {:?}), the new bytes in it \
                 {b_inside}; A4 read A3's bytes outside it {a_outside}; the buffer read after \
                 holds A3's bytes outside it {kept}",
                &b_bytes[..8],
                &rows[..8]
            );
            assert_eq!(
                held,
                Some((2, true)),
                "{name}: A's group held as B1 commits"
            );
            assert_eq!(log, [0, 1, 6, 3, 4, 2], "{name}: B1 ran ahead of A3 to A5");
            assert!(
                b_outside,
                "{name}: B1 reads the buffer's bytes outside the named row"
            );
            if !device.has_unified_memory() {
                assert!(b_inside, "{name}: B1 reads the new bytes in the named row");
            }
            assert!(
                a_outside,
                "{name}: A4 reads A3's bytes outside the named row"
            );
            assert!(
                kept,
                "{name}: the buffer holds A3's bytes outside the named row"
            );
            drop((texture, managed, pattern, a_read, b_read, later, arena));
            drop((reader, queue));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A part of a texture over a Managed buffer ([`over_texture`]) written by the CPU
    /// (`replace_region`) while a write of the whole texture is committed and held at an event:
    /// every texel beside the part is the held write's, though the CPU's bytes there are older. In
    /// the part, which Metal leaves to the race, a device with two copies holds the CPU's texels:
    /// the call's rows go in ahead of the reader and behind the write committed before them.
    #[test]
    fn every_device_keeps_a_held_write_beside_a_part_of_a_managed_texture_the_cpu_writes() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let len = over_rows(&bytes).len();
            let mut arena = Arena::new(&device);
            let (pattern, out) = (arena.buffer(), arena.buffer());
            write(&pattern, 0, &vec![0x3C; len]);
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_shared_event().expect("an event");
            let writer = queue.command_buffer().expect("a command buffer");
            (writer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            write_over(&writer, &texture, &pattern);
            writer.commit().expect("a commit");
            let part = Region {
                origin: [1, 1, 0],
                size: [2, 2, 1],
            };
            (texture.replace_region(part, 0, 0, HostBytes::from(&[0xC5; 16][..]), 8, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_ne!(writer.status(), CommandBufferStatus::Completed, "{name}");
            let reader = queue.command_buffer().expect("a command buffer");
            read_over(&reader, &texture, &out);
            reader.commit().expect("a commit");
            event.set_signaled_value(1);
            for command_buffer in [&writer, &reader] {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let two = !device.has_unified_memory();
            println!("{name}: {form}");
            for (index, texel) in read(&out, len).chunks(4).enumerate() {
                let (x, y) = (index as u64 % (OVER_ROW / 4), index as u64 / (OVER_ROW / 4));
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                match inside {
                    true if two => assert_eq!(texel, [0xC5; 4], "{name}: the part at {x}, {y}"),
                    true => {}
                    false => assert_eq!(texel, [0x3C; 4], "{name}: beside it at {x}, {y}"),
                }
            }
            drop((texture, managed, pattern, out, arena, queue, writer, reader));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The bytes the device has copied between a texture over a Managed buffer's device copy and
    /// its image of its own, either way: [`Metrics::over_copy_bytes`](crate::Metrics) less those
    /// over Private and over Shared memory.
    fn managed_over_bytes(device: &Device) -> u64 {
        let m = device.counters().metrics();
        m.over_copy_bytes - m.over_copy_bytes_private - m.over_copy_bytes_shared
    }

    /// `bytes`, a buffer's, with the texels of the texture over it at [`OVER_PITCH`] all `value`.
    fn over_filled(bytes: &[u8], value: u8) -> Vec<u8> {
        let mut filled = bytes.to_vec();
        for row in 0..u64::from(OVER_TEXELS[1]) {
            let at = (row * OVER_PITCH) as usize;
            filled[at..at + OVER_ROW as usize].fill(value);
        }
        filled
    }

    /// Encodes a copy of the whole of `buffer`, [`OVER_LEN`] bytes, into `into`.
    fn read_whole(command_buffer: &CommandBuffer, buffer: &Buffer, into: &Buffer) {
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        (blit.copy_from_buffer_to_buffer(buffer, 0, into, 0, OVER_LEN)).expect("a copy");
        blit.end_encoding();
    }

    /// A reader of a Managed buffer and a write of a texture over it in an image of its own
    /// ([`over_texture`]) run in the order Metal gives them, whichever was encoded first: on one
    /// queue, the order they are committed, a queue being "a serial queue of command buffers"
    /// (`MTLCommandQueue.h`) to whose end a commit appends a command buffer not yet enqueued, as
    /// `enqueue` does (`MTLCommandBuffer.h`); on two, a reader committed once the write completed
    /// runs after it. P reads the texture and completes, so its image holds the buffer's bytes. W
    /// copies a pattern into the whole texture and R copies the whole buffer into a Shared buffer,
    /// W encoded first where `writer_first`, else R; the one encoded later is committed first.
    /// With `other_queue`, R is of another queue, committed once W completed. Once both completed,
    /// L copies the whole buffer again. R reads the buffer's bytes where it was committed first,
    /// else W's pattern in the texture's rows; L reads W's pattern there; both read the buffer's
    /// bytes outside them. The form, the copies R recorded as it was encoded, those made as R and
    /// W went, and what R and L read are printed.
    fn over_read_in_commit_order(writer_first: bool, other_queue: bool) {
        each_device_in_both_forms(|name, _, device| {
            let counters = device.counters();
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let (pattern, p_read) = (arena.buffer(), arena.buffer());
            write(&pattern, 0, &vec![0x3C; over_rows(&bytes).len()]);
            let whole = |at: u64| {
                (device.new_buffer(cpu.id, at * OVER_LEN, OVER_LEN, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (r_read, l_read) = (whole(1), whole(2));
            let queue = device.new_command_queue(16).expect("a queue");
            let other = device.new_command_queue(16).expect("a queue");
            let filler = queue.command_buffer().expect("a command buffer");
            read_over(&filler, &texture, &p_read);
            filler.commit().expect("a commit");
            finished(name, &filler);
            let writer = queue.command_buffer().expect("a command buffer");
            let reads_on = if other_queue { &other } else { &queue };
            let reader = reads_on.command_buffer().expect("a command buffer");
            if writer_first {
                write_over(&writer, &texture, &pattern);
            }
            let copies = counters.metrics().over_copies;
            read_whole(&reader, &managed, &r_read);
            let recorded = counters.metrics().over_copies - copies;
            if !writer_first {
                write_over(&writer, &texture, &pattern);
            }
            let written = over_filled(&bytes, 0x3C);
            let (first, second, r_owed, owed) = match writer_first {
                true => (
                    &reader,
                    &writer,
                    &bytes,
                    "R first, R read the buffer's bytes",
                ),
                false => (&writer, &reader, &written, "W first, R read W's pattern"),
            };
            let copies = counters.metrics().over_copies;
            first.commit().expect("a commit");
            if other_queue {
                finished(name, first);
            }
            second.commit().expect("a commit");
            for command_buffer in [&writer, &reader] {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            let went = counters.metrics().over_copies - copies;
            let later = queue.command_buffer().expect("a command buffer");
            read_whole(&later, &managed, &l_read);
            later.commit().expect("a commit");
            finished(name, &later);
            let len = OVER_LEN as usize;
            let (r_bytes, l_bytes) = (read(&r_read, len), read(&l_read, len));
            println!(
                "{name}: {form}; W encoded first {writer_first}, R of another queue \
                 {other_queue}; copies R recorded as it was encoded {recorded}, made as R and W \
                 went {went}; committed {owed} {} (its first texels {:?}); L read W's pattern {} \
                 (its first texels {:?})",
                r_bytes == *r_owed,
                &r_bytes[..8],
                l_bytes == written,
                &l_bytes[..8]
            );
            assert!(
                r_bytes == *r_owed,
                "{name}: R reads what Metal's order leaves"
            );
            assert!(
                l_bytes == written,
                "{name}: L reads W's pattern in the texture's rows"
            );
            drop((texture, managed, pattern, p_read, r_read, l_read, arena));
            drop((filler, writer, reader, later, queue, other));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// [`over_read_in_commit_order`] with W encoded first and R committed first.
    #[test]
    fn every_device_reads_a_managed_buffer_ahead_of_a_write_over_it_encoded_before_it() {
        over_read_in_commit_order(true, false);
    }

    /// [`over_read_in_commit_order`] with R encoded first and W committed first.
    #[test]
    fn every_device_reads_a_managed_buffer_after_a_write_over_it_encoded_after_it() {
        over_read_in_commit_order(false, false);
    }

    /// [`over_read_in_commit_order`] with R encoded first on another queue and committed once W
    /// completed.
    #[test]
    fn every_device_reads_a_managed_buffer_on_another_queue_after_a_completed_write_over_it() {
        over_read_in_commit_order(false, true);
    }

    /// A fill of a Managed buffer encoded right after an event signal, in the segment the signal
    /// begins, owes the texture over it in an image of its own ([`over_texture`]) its copy in from
    /// that segment's submission on: W reads the texture, signals an event, then fills the whole
    /// buffer; R, committed once W completed, reads the texture and finds the fill, as Metal's
    /// texture over a buffer shares the buffer's storage. The segment that signals goes in a
    /// submission of its own ahead of the fill's, and W, which keeps the texture, reads it in
    /// both. The form and what W and R read are printed.
    #[test]
    fn every_device_reads_a_managed_buffer_s_fill_after_a_signal_through_a_texture_over_it() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let (w_read, r_read) = (arena.buffer(), arena.buffer());
            let event = (device.new_event()).unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(16).expect("a queue");
            let writer = queue.command_buffer().expect("a command buffer");
            read_over(&writer, &texture, &w_read);
            (writer.encode_signal_event(&event, 1)).expect("a signal");
            let mut blit = writer.blit_command_encoder().expect("an encoder");
            (blit.fill_buffer(&managed, 0..OVER_LEN, 0x5A)).expect("a fill");
            blit.end_encoding();
            writer.commit().expect("a commit");
            finished(name, &writer);
            let reader = queue.command_buffer().expect("a command buffer");
            read_over(&reader, &texture, &r_read);
            let copied = managed_over_bytes(&device);
            reader.commit().expect("a commit");
            finished(name, &reader);
            let copied = managed_over_bytes(&device) - copied;
            let rows = over_rows(&bytes);
            let filled = vec![0x5A; rows.len()];
            let (w_bytes, r_bytes) = (read(&w_read, rows.len()), read(&r_read, rows.len()));
            println!(
                "{name}: {form}; W read the buffer's bytes {}, R read the fill {} (its \
                 first texels {:?}); R's copies over the device copy {copied} bytes",
                w_bytes == rows,
                r_bytes == filled,
                &r_bytes[..8]
            );
            assert!(w_bytes == rows, "{name}: W reads the buffer's bytes");
            assert!(r_bytes == filled, "{name}: R reads the fill");
            if texture.managed_over().is_some() {
                assert!(
                    copied > 0,
                    "{name}: R's submission copies the texture in from the device copy"
                );
            }
            drop((texture, managed, w_read, r_read, arena));
            drop((writer, reader, queue, event));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// An indirect dispatch reads its arguments in a Managed buffer it names at no slot, as Metal
    /// reads them: from the storage the buffer shares with a texture over it in an image of its
    /// own ([`over_texture`]). The buffer first holds counts of one threadgroup, written through
    /// the texture and read out of the buffer; then a copy writes counts of four threadgroups into
    /// the texture, and the dispatch runs four, encoded in the copy's command buffer and, over
    /// again, in one committed once the copy completed. The form and the words each dispatch wrote,
    /// 16 a threadgroup, are printed.
    #[test]
    fn every_device_dispatches_by_counts_written_through_a_texture_over_a_managed_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, _, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let (one, four) = (arena.buffer(), arena.buffer());
            let (word, zero, out) = (arena.buffer(), arena.buffer(), arena.buffer());
            for (buffer, words) in [(&one, [1u32, 1, 1]), (&four, [4, 1, 1])] {
                write(buffer, 0, &[0; 256]);
                write(buffer, 0, &words.map(u32::to_le_bytes).concat());
            }
            write(&word, 0, &[0x11; 256]);
            write(&zero, 0, &[0; 256]);
            let held = (device.new_buffer(cpu.id, OVER_LEN, OVER_LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let run = |command_buffer: &CommandBuffer| {
                ran(name, command_buffer);
            };
            let ran = [false, true].map(|later| {
                let first = queue.command_buffer().expect("a command buffer");
                write_over(&first, &texture, &one);
                read_whole(&first, &managed, &held);
                run(&first);
                assert!(
                    read(&held, 12) == [1u32, 1, 1].map(u32::to_le_bytes).concat(),
                    "{name}: the buffer holds the first counts"
                );
                write(&out, 0, &[0; 256]);
                let writer = queue.command_buffer().expect("a command buffer");
                write_over(&writer, &texture, &four);
                let mut next = None;
                if later {
                    run(&writer);
                    next = Some(queue.command_buffer().expect("a command buffer"));
                }
                let last = next.as_ref().unwrap_or(&writer);
                let mut encoder =
                    (last.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                for (slot, buffer) in (0..).zip([&word, &zero, &out]) {
                    (encoder.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
                }
                (encoder.dispatch_threadgroups_with_indirect_buffer(&managed, 0, [16, 1, 1]))
                    .expect("a dispatch");
                encoder.end_encoding();
                run(last);
                let words = read(&out, 256);
                words.chunks(4).filter(|word| *word == [0x11; 4]).count()
            });
            println!(
                "{name}: {form}; words written by the counts of the copy's own command \
                 buffer and of one before: {ran:?} of {WORDS}"
            );
            assert_eq!(ran, [WORDS; 2], "{name}: four threadgroups of 16 words");
            drop((texture, managed, one, four, word, zero, out, held, arena));
            drop((state, queue));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A blit copy whose command buffer cannot begin fails before it takes anything owed: W copies
    /// a pattern into the texture over a Managed buffer in an image of its own ([`over_texture`])
    /// and waits for an event's value the host set before; the copy of the whole buffer that
    /// follows, in the segment the wait begins, fails once at the begin of its command buffer
    /// (`Stands::fail_begins`) with [`Error::Vulkan`], and the same copy encoded again reads W's
    /// pattern in the texture's rows: the copy back W's write owes is still owed to it. The form
    /// and what the copy read are printed.
    #[test]
    fn every_device_keeps_a_copy_back_owed_past_a_copy_that_could_not_begin() {
        each_device_in_both_forms(|name, _, device| {
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (managed, bytes, texture, form) = over_texture(name, &device, cpu.id, true);
            let mut arena = Arena::new(&device);
            let pattern = arena.buffer();
            write(&pattern, 0, &vec![0x3C; over_rows(&bytes).len()]);
            let copied = (device.new_buffer(cpu.id, OVER_LEN, OVER_LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let event = device.new_shared_event().expect("a shared event");
            event.set_signaled_value(1);
            let queue = device.new_command_queue(16).expect("a queue");
            let writer = queue.command_buffer().expect("a command buffer");
            write_over(&writer, &texture, &pattern);
            (writer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            let mut blit = writer.blit_command_encoder().expect("an encoder");
            let core = device.core();
            core.stands
                .fail_begins
                .store(1, std::sync::atomic::Ordering::Relaxed);
            let failed = blit.copy_from_buffer_to_buffer(&managed, 0, &copied, 0, OVER_LEN);
            assert_eq!(
                core.stands
                    .fail_begins
                    .load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{name}: the copy's begin failed"
            );
            assert!(
                matches!(failed, Err(Error::Vulkan { .. })),
                "{name}: the copy fails at its begin: {failed:?}"
            );
            let backs = managed_over_bytes(&device);
            (blit.copy_from_buffer_to_buffer(&managed, 0, &copied, 0, OVER_LEN)).expect("a copy");
            let backs = managed_over_bytes(&device) - backs;
            blit.end_encoding();
            ran(name, &writer);
            let written = over_filled(&bytes, 0x3C);
            let got = read(&copied, OVER_LEN as usize);
            println!(
                "{name}: {form}; the copy read W's pattern {} (its first texels {:?}); \
                 its copies back over the device copy {backs} bytes",
                got == written,
                &got[..8]
            );
            assert!(got == written, "{name}: the copy reads W's pattern");
            if texture.managed_over().is_some() {
                assert!(
                    backs > 0,
                    "{name}: the copy takes W's copy back in its own commands"
                );
            }
            drop((texture, managed, pattern, copied, arena));
            drop((writer, queue, event));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
