//! A command buffer that goes ahead of one committed before it, as two threads that each commit
//! what they encoded make it: both took their places by `enqueue`, and the later place was
//! committed first. Under a device cfg, on every device of the cfg's kind, what the program did
//! before the one ahead was committed is there as it runs, though the command buffer that goes last
//! in their submission was committed before it: a Managed buffer's named range, whose bytes the
//! command buffer ahead then writes over for good, in the two-copy form too; a `replace_region`; and
//! a new texture's zeros.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::tests::command::on_device::{
    each_device, each_device_in_both_forms, fill, finished, ran, within, Arena,
};
use crate::tests::draw::on_device::{bytes_of, put, target, SIDE};
use crate::tests::managed::on_device::{new_managed, write};
use crate::{
    Buffer, BufferLayout, CommandBuffer, CommandBufferStatus, CommandQueue, Device, MemoryClass,
    PixelFormat, Texture, TexturePlace, TextureUsage,
};

const LEN: u64 = 1024;

/// The bytes of a texture, and of a row of it.
const ROW: u64 = SIDE as u64 * 4;
const TEXELS: u64 = ROW * SIDE as u64;

/// Two command buffers of `queue` enqueued one behind the other. The one behind fills `aside` and is
/// committed; then `encodes` does what the program does before the commit of the one ahead, which
/// goes to it open; that one is committed, and both complete.
fn committed_behind(
    name: &str,
    queue: &CommandQueue,
    aside: &Buffer,
    encodes: impl FnOnce(&CommandBuffer),
) {
    let made = || {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        command_buffer.enqueue().expect("an enqueue");
        command_buffer
    };
    let (ahead, behind) = (made(), made());
    fill(&behind, aside, 1);
    behind.commit().expect("a commit");
    encodes(&ahead);
    assert_eq!(
        behind.status(),
        CommandBufferStatus::Committed,
        "{name}: it waits behind the one enqueued first"
    );
    ahead.commit().expect("a commit");
    for command_buffer in [&ahead, &behind] {
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }
}

/// Shared bytes for what the GPU copies out, 0x55 each.
fn out(name: &str, device: &Device, length: u64) -> Buffer {
    let block = (device.take_block(MemoryClass::Shared, length))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let buffer = (device.new_buffer(block.id, 0, length, None))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    write(&buffer, 0, &vec![0x55; length as usize]);
    buffer
}

fn copy_out(name: &str, command_buffer: &CommandBuffer, texture: &Texture, to: &Buffer) {
    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
    let layout = BufferLayout {
        offset: 0,
        bytes_per_row: ROW,
        bytes_per_image: 0,
    };
    let at = TexturePlace::default();
    (blit.copy_from_texture_to_buffer(texture, at, [SIDE, SIDE, 1], to, layout))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    blit.end_encoding();
}

/// The range named goes into the device copy ahead of the command buffer that goes first: it reads
/// those bytes, and what it writes there after stays.
#[test]
fn every_device_copies_a_managed_range_in_ahead_of_one_enqueued_first_and_committed_last() {
    each_device_in_both_forms(|name, _, device| {
        let mut arena = Arena::new(&device);
        let aside = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let block = (device.take_block(MemoryClass::Shared, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let managed = (new_managed(&device, block.id, 0, LEN, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (first, seen, left) = (
            out(name, &device, LEN),
            out(name, &device, LEN),
            out(name, &device, LEN),
        );
        let copied = |command_buffer: &CommandBuffer, to: &Buffer, then: Option<u8>| {
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(&managed, 0, to, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if let Some(byte) = then {
                (blit.fill_buffer(&managed, 0..LEN, byte))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            blit.end_encoding();
        };
        write(&managed, 0, &[0xA5; LEN as usize]);
        let before = queue.command_buffer().expect("a command buffer");
        copied(&before, &first, None);
        ran(name, &before);

        committed_behind(name, &queue, &aside, |ahead| {
            write(&managed, 0, &[0x3C; LEN as usize]);
            (managed.did_modify_range(0, LEN)).unwrap_or_else(|error| panic!("{name}: {error}"));
            copied(ahead, &seen, Some(0x77));
        });
        let after = queue.command_buffer().expect("a command buffer");
        copied(&after, &left, None);
        ran(name, &after);

        for (what, bytes, byte) in [
            ("the first bytes", &first, 0xA5),
            ("the bytes named before its commit", &seen, 0x3C),
            ("what it wrote", &left, 0x77),
        ] {
            assert!(
                bytes_of(bytes) == vec![byte; LEN as usize],
                "{name}: {what}: {:x?}",
                &bytes_of(bytes)[..8]
            );
        }
    });
}

/// The texels of a `replace_region` called before its commit are there as it runs.
#[test]
fn every_device_writes_texels_ahead_of_one_enqueued_first_and_committed_last() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let aside = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let texture = target(&device, PixelFormat::RGBA8Unorm, TextureUsage::SHADER_READ);
        put(&texture, 0, 0, &[0xA1; TEXELS as usize]);
        let (first, seen) = (out(name, &device, TEXELS), out(name, &device, TEXELS));
        let before = queue.command_buffer().expect("a command buffer");
        copy_out(name, &before, &texture, &first);
        ran(name, &before);

        committed_behind(name, &queue, &aside, |ahead| {
            put(&texture, 0, 0, &[0xB2; TEXELS as usize]);
            copy_out(name, ahead, &texture, &seen);
        });
        for (what, bytes, byte) in [
            ("the first texels", &first, 0xA1),
            ("the texels written before its commit", &seen, 0xB2),
        ] {
            assert!(
                bytes_of(bytes) == vec![byte; TEXELS as usize],
                "{name}: {what}: {:x?}",
                &bytes_of(bytes)[..8]
            );
        }
    });
}

/// A texture made before its commit is zeroed, and in the layout its commands take it in, as it
/// runs, over memory another texture's texels lay in before.
#[test]
fn every_device_zeroes_a_texture_ahead_of_one_enqueued_first_and_committed_last() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let aside = arena.buffer();
        let queue = device.new_command_queue(4).expect("a queue");
        let texture = || target(&device, PixelFormat::RGBA8Unorm, TextureUsage::SHADER_READ);
        let earlier = texture();
        put(&earlier, 0, 0, &[0xFF; TEXELS as usize]);
        let (first, seen) = (out(name, &device, TEXELS), out(name, &device, TEXELS));
        let before = queue.command_buffer().expect("a command buffer");
        copy_out(name, &before, &earlier, &first);
        ran(name, &before);
        drop((before, earlier));
        within("the earlier texture's end", || {
            device.counters().gauges().textures == 0
        });

        committed_behind(name, &queue, &aside, |ahead| {
            copy_out(name, ahead, &texture(), &seen);
        });
        for (what, bytes, byte) in [
            ("the earlier texture's texels", &first, 0xFF),
            ("the new texture's", &seen, 0),
        ] {
            assert!(
                bytes_of(bytes) == vec![byte; TEXELS as usize],
                "{name}: {what}: {:x?}",
                &bytes_of(bytes)[..8]
            );
        }
    });
}
