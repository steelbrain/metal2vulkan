//! Which synchronizes of a Managed buffer copy (`crate::agreed`), under a device cfg, on every
//! device of the cfg's kind in both forms.
//!
//! - One whose buffer nothing used since its last synchronize copies nothing, in a command buffer of
//!   its own or beside one that copies: the host's bytes are the device copy's.
//! - One behind anything that may have written the device copy copies: a fill, a kernel that reads
//!   the buffer, a kernel that writes it through an address the host stored, with no encoder call
//!   that names it, a blit into a texture over it, in place or in an image of its own, a range named
//!   with `did_modify_range`, a command buffer committed after the synchronize's that runs ahead of
//!   it, a submission that failed for want of memory.
//! - Commands behind a synchronize in its command buffer leave it the bytes it had there.
//! - A buffer made again over bytes brought back copies, and so does each of more buffers than the
//!   runtime remembers.

use crate::tests::command::on_device::{
    behind_busy, each_device_in_both_forms, finished, ran, shared_event, within, Arena,
};
use crate::tests::draw::on_device::{fixture, kernel_state};
use crate::tests::managed::on_device::new_managed;
use crate::{
    BlitCommandEncoder, Buffer, CommandBuffer, CommandBufferError, CommandBufferStatus,
    CommandQueue, Device, DispatchType, IndexClass, MemoryClass, PixelFormat, Resource,
    TextureDescriptor, TexturePlace, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::time::Duration;

const LEN: u64 = 4096;

/// The consumer's bytes of `buffer`.
fn held(buffer: &Buffer) -> Vec<u8> {
    let contents = buffer.contents().expect("the consumer's bytes");
    // SAFETY: the buffer is as long, and no GPU work writes it meanwhile.
    unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
}

/// Writes `bytes` at the start of the consumer's bytes of `buffer`.
fn write(buffer: &Buffer, bytes: &[u8]) {
    let contents = buffer.contents().expect("the consumer's bytes");
    assert!(bytes.len() as u64 <= buffer.length());
    // SAFETY: the buffer holds `bytes.len()` bytes, and no command reads them meanwhile.
    unsafe { (contents.as_ptr()).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
}

/// Records what `record` does in a blit encoder of `command_buffer`.
fn blit(command_buffer: &CommandBuffer, record: impl FnOnce(&mut BlitCommandEncoder)) {
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    record(&mut encoder);
    encoder.end_encoding();
}

fn fill(encoder: &mut BlitCommandEncoder, buffer: &Buffer, value: u8) {
    (encoder.fill_buffer(buffer, 0..buffer.length(), value)).expect("a fill");
}

fn synchronize(encoder: &mut BlitCommandEncoder, buffer: &Buffer) {
    (encoder.synchronize_resource(Resource::Buffer(buffer))).expect("a synchronize");
}

/// A device in one form, and a queue of it.
struct Run<'a> {
    name: &'a str,
    device: &'a Device,
    queue: CommandQueue,
    /// The device keeps a copy of a Managed buffer.
    copied: bool,
}

impl Run<'_> {
    fn command_buffer(&self) -> CommandBuffer {
        self.queue.command_buffer().expect("a command buffer")
    }

    /// The synchronizes that copied nothing while `work` ran.
    fn spared(&self, work: impl FnOnce()) -> u64 {
        let spared = || self.device.counters().metrics().synchronizations_spared;
        let before = spared();
        work();
        spared() - before
    }

    /// Fills `buffer` with `value` and synchronizes it: both copies agree.
    fn agree(&self, buffer: &Buffer, value: u8) {
        let command_buffer = self.command_buffer();
        blit(&command_buffer, |encoder| {
            fill(encoder, buffer, value);
            synchronize(encoder, buffer);
        });
        ran(self.name, &command_buffer);
        assert_eq!(held(buffer), vec![value; LEN as usize], "{}", self.name);
    }

    /// Synchronizes `buffer` in a command buffer of its own, which copies unless `spared`, and
    /// leaves the host `want`.
    fn synchronizes(&self, what: &str, buffer: &Buffer, spared: bool, want: &[u8]) {
        let name = self.name;
        let count = self.spared(|| {
            let command_buffer = self.command_buffer();
            blit(&command_buffer, |encoder| synchronize(encoder, buffer));
            ran(name, &command_buffer);
        });
        assert!(held(buffer) == want, "{name}: {what}: the host's bytes");
        let want = u64::from(spared && self.copied);
        assert_eq!(
            count, want,
            "{name}: {what}: synchronizes that copied nothing"
        );
    }
}

/// `body` on every device in both forms, with a Managed buffer of [`LEN`] bytes over the block it
/// is given.
fn each(body: impl Fn(&Run<'_>, &Buffer, &mut Arena)) {
    each_device_in_both_forms(|name, _, device| {
        let mut arena = Arena::new(&device);
        let cpu = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
        let managed = (new_managed(&device, cpu.id, 0, LEN, 0)).expect("a Managed buffer");
        let run = Run {
            name,
            device: &device,
            queue: device.new_command_queue(8).expect("a queue"),
            copied: !device.has_unified_memory(),
        };
        body(&run, &managed, &mut arena);
        drop((run, managed, arena));
        (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
    });
}

#[test]
fn a_synchronize_behind_no_use_copies_nothing_and_one_behind_a_blit_copies() {
    each(|run, managed, arena| {
        let name = run.name;
        let first = run.command_buffer();
        blit(&first, |encoder| synchronize(encoder, managed));
        assert_eq!(run.spared(|| ran(name, &first)), 0, "{name}: the first");
        run.agree(managed, 0x11);
        let ones = vec![0x11; LEN as usize];
        run.synchronizes("nothing since", managed, true, &ones);
        run.synchronizes("nothing since, again", managed, true, &ones);

        // Twice in one command buffer is once.
        let twice = run.command_buffer();
        blit(&twice, |encoder| {
            synchronize(encoder, managed);
            synchronize(encoder, managed);
        });
        let count = run.spared(|| ran(name, &twice));
        assert_eq!(count, u64::from(run.copied), "{name}: twice");

        // Read by a copy: it counts as a use.
        let out = arena.buffer();
        let reads = run.command_buffer();
        blit(&reads, |encoder| {
            (encoder.copy_from_buffer_to_buffer(managed, 0, &out, 0, 256)).expect("a copy");
        });
        ran(name, &reads);
        assert_eq!(held(&out), vec![0x11; 256], "{name}: the copy's read");
        run.synchronizes("a copy from it", managed, false, &ones);

        // Written with no synchronize.
        let writes = run.command_buffer();
        blit(&writes, |encoder| fill(encoder, managed, 0x22));
        ran(name, &writes);
        run.synchronizes("a fill", managed, false, &vec![0x22; LEN as usize]);

        // One beside another that copies.
        let block = (run.device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
        let other = (new_managed(run.device, block.id, 0, LEN, 0)).expect("a Managed buffer");
        let both = run.command_buffer();
        blit(&both, |encoder| {
            fill(encoder, &other, 0x33);
            synchronize(encoder, managed);
            synchronize(encoder, &other);
        });
        let count = run.spared(|| ran(name, &both));
        assert_eq!(count, u64::from(run.copied), "{name}: one of two");
        assert_eq!(held(managed), vec![0x22; LEN as usize], "{name}: agreed");
        assert_eq!(held(&other), vec![0x33; LEN as usize], "{name}: copied");
        drop((first, twice, reads, writes, both, other));
        (run.device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
    });
}

#[test]
fn a_synchronize_behind_a_write_through_an_address_alone_brings_its_bytes() {
    let library = fixture("ob2_loaded_pointer");
    each(|run, managed, arena| {
        let name = run.name;
        let state = kernel_state(run.device, &library, "ob2_loaded_pointer");
        // Thread t reads word t and writes word 8 + t of the buffer whose address `holder` holds.
        let (words, holder, out) = (arena.buffer(), arena.buffer(), arena.buffer());
        let places: Vec<u8> = (0..16u32).flat_map(u32::to_le_bytes).collect();
        write(&words, &places);
        write(&holder, &managed.gpu_address().to_le_bytes());
        run.agree(managed, 0x11);
        run.synchronizes("nothing since", managed, true, &vec![0x11; LEN as usize]);

        let command_buffer = run.command_buffer();
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(&state).expect("a state");
        for (index, buffer) in (0..).zip([&words, &holder, &out]) {
            (encoder.set_buffer(Some(buffer), 0, index)).expect("a buffer");
        }
        (encoder.dispatch_threads([8, 1, 1], [8, 1, 1])).expect("a dispatch");
        encoder.end_encoding();
        assert!(
            command_buffer.writes_unbound(),
            "{name}: through an address"
        );
        ran(name, &command_buffer);
        let mut want = vec![0x11; LEN as usize];
        for t in 0..8u32 {
            let at = (32 + 4 * t) as usize;
            want[at..at + 4].copy_from_slice(&(0xB000_0000 | t).to_le_bytes());
        }
        run.synchronizes("written through an address", managed, false, &want);
        run.synchronizes("nothing since that", managed, true, &want);
        drop((command_buffer, state, words, holder, out));
    });
}

#[test]
fn a_synchronize_behind_the_cpu_s_named_bytes_copies_and_keeps_them() {
    each(|run, managed, arena| {
        run.agree(managed, 0x11);
        let table: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        write(managed, &table);
        (managed.did_modify_range(0, LEN)).expect("a range");
        run.synchronizes("a range named", managed, false, &table);
        run.synchronizes("nothing since", managed, true, &table);
        let out = arena.buffer();
        let reads = run.command_buffer();
        blit(&reads, |encoder| {
            (encoder.copy_from_buffer_to_buffer(managed, 0, &out, 0, 256)).expect("a copy");
        });
        ran(run.name, &reads);
        assert_eq!(held(&out), table[..256], "{}: the GPU's bytes", run.name);
        drop((reads, out));
    });
}

#[test]
fn a_synchronize_with_commands_behind_it_keeps_the_bytes_it_had() {
    each(|run, managed, _| {
        let name = run.name;
        run.agree(managed, 0x11);
        let command_buffer = run.command_buffer();
        blit(&command_buffer, |encoder| {
            fill(encoder, managed, 0x22);
            synchronize(encoder, managed);
            fill(encoder, managed, 0x33);
        });
        ran(name, &command_buffer);
        let device_copy = run.copied;
        let between = if device_copy { 0x22 } else { 0x33 };
        assert_eq!(
            held(managed),
            vec![between; LEN as usize],
            "{name}: between"
        );
        run.synchronizes("the later fill", managed, false, &vec![0x33; LEN as usize]);

        // An event signalled and waited for behind a synchronize ends the part it is in.
        let event = shared_event(run.device);
        let parts = run.command_buffer();
        blit(&parts, |encoder| {
            fill(encoder, managed, 0x44);
            synchronize(encoder, managed);
        });
        (parts.encode_signal_event(event.as_event(), 1)).expect("a signal");
        (parts.encode_wait_for_event(event.as_event(), 2)).expect("a wait");
        blit(&parts, |encoder| {
            fill(encoder, managed, 0x55);
            synchronize(encoder, managed);
        });
        parts.commit().expect("a commit");
        assert!(
            event
                .wait_until_signaled_value(1, Duration::from_secs(10))
                .expect("a wait"),
            "{name}: the signal"
        );
        assert_eq!(held(managed), vec![0x44; LEN as usize], "{name}: the part");
        event.set_signaled_value(2);
        finished(name, &parts);
        assert_eq!(parts.error(), None, "{name}");
        assert_eq!(held(managed), vec![0x55; LEN as usize], "{name}: the end");
        drop((command_buffer, parts, event));
    });
}

/// The copy runs ahead of the event signalled behind its synchronize, in the part the signal ends,
/// so the host has the bytes once it sees the event: whatever comes next, a wait or a command,
/// ends that one part and no other.
#[test]
fn a_synchronize_ahead_of_a_signal_copies_ahead_of_it() {
    each(|run, managed, _| {
        let name = run.name;
        let ends = || run.device.core().stands.segment_ends.load(SeqCst);
        for waits in [true, false] {
            let event = shared_event(run.device);
            let parts = run.command_buffer();
            let before = ends();
            blit(&parts, |encoder| {
                fill(encoder, managed, 0x44);
                synchronize(encoder, managed);
            });
            assert_eq!(ends() - before, 0, "{name}: parts ended by a synchronize");
            (parts.encode_signal_event(event.as_event(), 1)).expect("a signal");
            if waits {
                (parts.encode_wait_for_event(event.as_event(), 2)).expect("a wait");
            }
            blit(&parts, |encoder| fill(encoder, managed, 0x55));
            assert_eq!(
                ends() - before,
                1,
                "{name}: parts ended by the signal (a wait next: {waits})"
            );
            parts.commit().expect("a commit");
            event.set_signaled_value(2);
            finished(name, &parts);
            assert_eq!(parts.error(), None, "{name}");
            run.synchronizes("the later fill", managed, false, &vec![0x55; LEN as usize]);
            drop((parts, event));
        }
    });
}

#[test]
fn a_synchronize_that_runs_behind_a_later_commit_s_write_copies() {
    each(|run, managed, _| {
        let name = run.name;
        run.agree(managed, 0x11);
        let event = shared_event(run.device);
        let other = run.device.new_command_queue(4).expect("a queue");
        let waits = run.command_buffer();
        (waits.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        blit(&waits, |encoder| synchronize(encoder, managed));
        let count = run.spared(|| {
            waits.commit().expect("a commit");
            let writes = other.command_buffer().expect("a command buffer");
            blit(&writes, |encoder| fill(encoder, managed, 0x22));
            (writes.encode_signal_event(event.as_event(), 1)).expect("a signal");
            ran(name, &writes);
            finished(name, &waits);
        });
        assert_eq!(waits.error(), None, "{name}");
        assert_eq!(held(managed), vec![0x22; LEN as usize], "{name}: its bytes");
        assert_eq!(count, 0, "{name}: it copied");
        drop((waits, other, event));
    });
}

/// The write committed first and still running, on the synchronize's queue or another, the
/// synchronize encoded after it or before it.
#[test]
fn a_synchronize_behind_a_write_still_running_copies_whichever_was_encoded_first() {
    each(|run, managed, _| {
        let name = run.name;
        let other = run.device.new_command_queue(4).expect("a queue");
        let busy_queue = run.device.new_command_queue(16).expect("a queue");
        let sent = || run.device.counters().metrics().submissions;
        let forms = [(false, false), (false, true), (true, false), (true, true)];
        for (value, (elsewhere, encoded_first)) in (0x20..).zip(forms) {
            let what = format!("{name}: another queue {elsewhere}, encoded first {encoded_first}");
            run.agree(managed, 0x11);
            let writer = if elsewhere { &other } else { &run.queue };
            let synchronizing = || {
                let command_buffer = run.command_buffer();
                blit(&command_buffer, |encoder| synchronize(encoder, managed));
                command_buffer
            };
            let mut pair = None;
            let count = run.spared(|| {
                behind_busy(name, run.device, &busy_queue, |_, _, _| {
                    let early = encoded_first.then(synchronizing);
                    let writes = writer.command_buffer().expect("a command buffer");
                    blit(&writes, |encoder| fill(encoder, managed, value));
                    let before = sent();
                    writes.commit().expect("a commit");
                    within(&what, || sent() > before);
                    let synchronizes = early.unwrap_or_else(synchronizing);
                    synchronizes.commit().expect("a commit");
                    within(&what, || {
                        synchronizes.status() != CommandBufferStatus::Committed
                    });
                    assert_eq!(writes.status(), CommandBufferStatus::Scheduled, "{what}");
                    pair = Some((writes, synchronizes));
                });
                let (writes, synchronizes) = pair.as_ref().expect("both");
                for command_buffer in [writes, synchronizes] {
                    finished(name, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{what}");
                }
            });
            assert!(
                held(managed) == vec![value; LEN as usize],
                "{what}: its bytes"
            );
            assert_eq!(count, 0, "{what}: it copied");
        }
        drop((other, busy_queue));
    });
}

#[test]
fn a_synchronize_behind_one_that_never_ran_copies() {
    each(|run, managed, _| {
        let name = run.name;
        // With one copy the synchronize records nothing, so its command buffer takes no submission.
        if !run.copied {
            return;
        }
        let writes = run.command_buffer();
        blit(&writes, |encoder| fill(encoder, managed, 0x11));
        ran(name, &writes);
        let stands = &run.device.core().stands;
        stands.fail_submits.store(2, Relaxed);
        let failed = run.command_buffer();
        blit(&failed, |encoder| synchronize(encoder, managed));
        failed.commit().expect("a commit");
        finished(name, &failed);
        let error = Some(CommandBufferError::OutOfMemory);
        assert_eq!(failed.error(), error, "{name}: withdrawn");
        run.synchronizes("one that failed", managed, false, &vec![0x11; LEN as usize]);
        drop((writes, failed));
    });
}

#[test]
fn a_synchronize_behind_a_write_of_a_texture_over_the_buffer_copies() {
    const SIDE: u32 = 8;
    const ROW: u64 = 4 * SIDE as u64;
    each(|run, managed, arena| {
        let name = run.name;
        let format = PixelFormat::RGBA8Unorm;
        let align = (run.device.minimum_linear_texture_alignment(format)).expect("an alignment");
        (run.device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_READ;
        let source = arena.buffer();
        write(&source, &[0xAB; 256]);
        // The device's own pitch, then one alignment past it, which no linear image takes.
        let own = ROW.next_multiple_of(align);
        for (index, pitch) in [(4096, own), (4097, own + align)] {
            run.agree(managed, 0x11);
            let texture = (managed.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let writes = run.command_buffer();
            blit(&writes, |encoder| {
                let rows = crate::BufferLayout {
                    offset: 0,
                    bytes_per_row: ROW,
                    bytes_per_image: 0,
                };
                let at = TexturePlace::default();
                (encoder.copy_from_buffer(&source, rows, [SIDE, SIDE, 1], &texture, at))
                    .expect("a copy");
            });
            ran(name, &writes);
            drop((writes, texture));
            let mut want = vec![0x11; LEN as usize];
            for row in 0..u64::from(SIDE) {
                let at = (row * pitch) as usize;
                want[at..at + ROW as usize].fill(0xAB);
            }
            run.synchronizes(&format!("pitch {pitch}"), managed, false, &want);
        }
        drop(source);
    });
}

#[test]
fn a_synchronize_of_a_buffer_made_again_copies() {
    each_device_in_both_forms(|name, _, device| {
        let cpu = (device.take_block(MemoryClass::Shared, 1)).expect("a Shared block");
        let run = Run {
            name,
            device: &device,
            queue: device.new_command_queue(4).expect("a queue"),
            copied: !device.has_unified_memory(),
        };
        let block = (run.copied)
            .then(|| (device.take_block(MemoryClass::Private, LEN)).expect("a Private block"));
        let copy = block.as_ref().map(|block| (block.id, 0));
        let before =
            (device.new_managed_buffer((cpu.id, 0), copy, LEN, 0)).expect("a Managed buffer");
        run.agree(&before, 0x11);
        drop(before);
        let again = (device.restore_managed_buffer((cpu.id, 0), copy, LEN, false))
            .expect("a Managed buffer made again");
        run.synchronizes("made again", &again, false, &vec![0x11; LEN as usize]);
        run.synchronizes("nothing since", &again, true, &vec![0x11; LEN as usize]);
        drop((run, again));
        for block in [Some(cpu), block].into_iter().flatten() {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    });
}

/// Past the bound it forgets every buffer, and keeps the last named: their next synchronizes copy.
#[test]
fn more_buffers_than_it_holds_copy_again() {
    const EACH: u64 = 256;
    let count = crate::agreed::MOST as u64 + 1;
    each_device_in_both_forms(|name, _, device| {
        let copied = !device.has_unified_memory();
        let cpu = (device.take_block(MemoryClass::Shared, count * EACH)).expect("a Shared block");
        let block = copied.then(|| {
            (device.take_block(MemoryClass::Private, count * EACH)).expect("a Private block")
        });
        let buffers: Vec<Buffer> = (0..count)
            .map(|i| {
                let copy = block.as_ref().map(|block| (block.id, i * EACH));
                (device.new_managed_buffer((cpu.id, i * EACH), copy, EACH, 0))
                    .expect("a Managed buffer")
            })
            .collect();
        let queue = device.new_command_queue(4).expect("a queue");
        let spared = || device.counters().metrics().synchronizations_spared;
        for (value, again) in [(Some(0x11), 0), (None, 1)] {
            let before = spared();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            blit(&command_buffer, |encoder| {
                for buffer in &buffers {
                    if let Some(value) = value {
                        fill(encoder, buffer, value);
                    }
                }
                for buffer in &buffers {
                    synchronize(encoder, buffer);
                }
            });
            ran(name, &command_buffer);
            let want = again * u64::from(copied);
            assert_eq!(spared() - before, want, "{name}: past the bound");
            let right = (buffers.iter()).all(|buffer| held(buffer) == [0x11; EACH as usize]);
            assert!(right, "{name}: the host's bytes");
        }
        drop((buffers, queue));
        for block in [Some(cpu), block].into_iter().flatten() {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    });
}
