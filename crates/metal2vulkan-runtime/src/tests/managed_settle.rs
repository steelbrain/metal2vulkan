//! Managed buffers saved with their device and made again on a later one, under a device cfg, on
//! every device of the cfg's kind, in the form Vulkan's device type picks and in the two-copy form
//! too (`command::on_device::each_device_in_both_forms`): once
//! [`Device::settle_managed_copies`] returned, the block of a device copy holds what a command
//! that names the buffer would read (the GPU's write never synchronized, a write of a texture over
//! the buffer that nothing read since, a range named that no commit took, and a buffer's first
//! bytes from its making), by one submission, and by none where nothing is owed; it is refused
//! while a command buffer is in flight; and [`Device::restore_managed_buffer`] over the bytes
//! saved, on a fresh device, reads the same through a kernel and through a texture over it, keeps
//! the consumer's bytes as they were, and takes a range named later alone, the GPU's bytes about
//! it kept. A settle straight after the idle wait makes the copy back of the last submission's
//! write of a texture, wherever the submit thread is by then: the write owes it before the
//! completion thread can learn of the submission. A range a commit took, whose command buffer an
//! abandon ended before it ran, is still owed, and a settle makes its copy.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::device::lock;
use crate::tests::command::on_device::{each_device_in_both_forms, finished, PATIENCE};
use crate::tests::compute::on_device::{add, WORDS};
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::labels::Label;
use crate::tests::skips::other_form;
use crate::texture::TextureObject;
use crate::{
    Block, Buffer, CommandBufferError, Device, DeviceOptions, DispatchType, Error, IndexClass,
    MemoryClass, PixelFormat, Refusal, Region, StorageMode, Texture, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

const LEN: u64 = 8192;
const WIDTH: u32 = 16;
const HEIGHT: u32 = 4;
const ROW: usize = WIDTH as usize * 4;
/// Where the GPU's fill, the texture's rows and the range named lie in the buffer.
const FILLED: std::ops::Range<usize> = 0..256;
const TEXTURE: u64 = 1024;
const NAMED: std::ops::Range<usize> = 4096..4160;

/// The bytes the host has mapped of a buffer.
fn host(buffer: &Buffer) -> Vec<u8> {
    let contents = buffer.contents().expect("host bytes");
    // SAFETY: the buffer's bytes, which no command writes while the test reads them.
    unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
}

/// Writes `bytes` from byte `at` of those.
fn put(buffer: &Buffer, at: usize, bytes: &[u8]) {
    assert!(at + bytes.len() <= buffer.length() as usize);
    let contents = buffer.contents().expect("host bytes");
    // SAFETY: the bytes lie in the buffer, and no command reaches them meanwhile.
    unsafe { (contents.as_ptr().add(at)).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
}

/// `LEN` bytes of a Private block at `private`, read into the host's or written from them, by a
/// buffer of no kind the runtime tracks a second copy of.
fn moved(device: &Device, private: &Block, bytes: Option<&[u8]>) -> Vec<u8> {
    let block = device
        .take_block(MemoryClass::Shared, LEN)
        .expect("a block");
    let side = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
    let whole = (device.new_buffer(private.id, 0, LEN, None)).expect("a buffer");
    if let Some(bytes) = bytes {
        put(&side, 0, bytes);
    }
    let (from, to) = match bytes {
        Some(_) => (&side, &whole),
        None => (&whole, &side),
    };
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
    (blit.copy_from_buffer_to_buffer(from, 0, to, 0, LEN)).expect("a copy");
    blit.end_encoding();
    command_buffer.commit().expect("a commit");
    finished("a block's copy", &command_buffer);
    host(&side)
}

/// What a kernel reads of `buffer`, bound: each run of its words added to zeros.
fn read(device: &Device, buffer: &Buffer) -> Vec<u8> {
    let block = device
        .take_block(MemoryClass::Shared, 2 * LEN)
        .expect("a block");
    let zeros = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
    let sums = (device.new_buffer(block.id, LEN, LEN, Some(0))).expect("a buffer");
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder =
        (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
    (encoder.set_compute_pipeline_state(&add(device))).expect("a state");
    let run = WORDS as u64 * 4;
    for at in (0..LEN).step_by(run as usize) {
        for (slot, bound) in [buffer, &zeros, &sums].into_iter().enumerate() {
            (encoder.set_buffer(Some(bound), at, slot as u32)).expect("a buffer");
        }
        (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
    }
    encoder.end_encoding();
    command_buffer.commit().expect("a commit");
    finished("the kernel", &command_buffer);
    host(&sums)
}

fn texels() -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
    d.usage = TextureUsage::RENDER_TARGET;
    d
}

/// A row pitch past the device's own for the texture's rows, which no linear image takes: the
/// texture over a buffer is an image of its own.
fn pitch(device: &Device) -> u64 {
    let align =
        (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm)).expect("an alignment");
    (ROW as u64).next_multiple_of(align) + align
}

const WHOLE: Region = Region {
    origin: [0; 3],
    size: [WIDTH, HEIGHT, 1],
};

/// A blit of `from` into `to`, whole, run to its end.
fn blit(device: &Device, from: &Texture, to: &Texture) {
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    let at = TexturePlace::default();
    (encoder.copy_from_texture(from, at, WHOLE.size, to, at)).expect("a copy");
    encoder.end_encoding();
    command_buffer.commit().expect("a commit");
    finished("a blit", &command_buffer);
}

/// A plain texture of the texels' shape.
fn plain(device: &Device) -> Texture {
    let mut d = texels();
    d.storage_mode = StorageMode::Shared;
    device.new_texture_for_views(&d).expect("a texture")
}

#[test]
fn every_device_saves_managed_buffers_settled_and_makes_them_again() {
    each_device_in_both_forms(Label::ManagedSettled, |name, instance, device| {
        let copied = !device.has_unified_memory();
        let submissions = || device.counters().metrics().submissions;
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let managed = |device: &Device, seed: u8, copied_bytes: u64| {
            let shared = device
                .take_block(MemoryClass::Shared, LEN)
                .expect("a block");
            let private = copied.then(|| {
                device
                    .take_block(MemoryClass::Private, LEN)
                    .expect("a block")
            });
            let start = (device.new_buffer(shared.id, 0, LEN, None)).expect("a buffer");
            let bytes: Vec<u8> = (0..LEN).map(|at| (at % 251) as u8 ^ seed).collect();
            put(&start, 0, &bytes);
            let copy = private.as_ref().map(|block| (block.id, 0));
            let buffer = (device.new_managed_buffer((shared.id, 0), copy, LEN, copied_bytes))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (buffer, shared, private)
        };
        let (buffer, _shared, private) = managed(&device, 0, LEN);
        let mut expected = host(&buffer);
        let mut theirs = expected.clone();

        // The GPU writes the buffer, then a texture over it: neither is synchronized, and nothing
        // reads the texture's rows again.
        let queue = device.new_command_queue(2).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(&buffer, FILLED.start as u64..FILLED.end as u64, 0x5a))
            .expect("a fill");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        expected[FILLED].fill(0x5a);
        let pitch = pitch(&device);
        let drawn: Vec<u8> = (0..ROW * HEIGHT as usize)
            .map(|at| (at as u8).wrapping_mul(7) ^ 0xc6)
            .collect();
        let from = plain(&device);
        (from.replace_region(WHOLE, 0, 0, (&drawn[..]).into(), ROW as u64, 0)).expect("texels");
        let over = (buffer.new_texture(&texels(), Some(4096), TEXTURE, pitch))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            over.managed_over().is_some(),
            copied,
            "{name}: its own image"
        );
        blit(&device, &from, &over);
        for (row, texels) in drawn.chunks(ROW).enumerate() {
            let at = TEXTURE as usize + row * pitch as usize;
            expected[at..at + ROW].copy_from_slice(texels);
        }

        // A command buffer in flight, held at an event: refused, and nothing submitted.
        let event = device.new_shared_event().expect("an event");
        let held = queue.command_buffer().expect("a command buffer");
        (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        held.commit().expect("a commit");
        match device.settle_managed_copies() {
            Err(Error::Refused(Refusal::ContentsInFlight { command_buffers: 1 })) => {}
            other => panic!("{name}: with a command buffer in flight: {other:?}"),
        }
        event.set_signaled_value(1);
        finished(name, &held);

        // The consumer names a range, and makes a buffer; no commit follows.
        put(&buffer, NAMED.start, &[0xc3; 64]);
        (buffer.did_modify_range(NAMED.start as u64, NAMED.len() as u64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        expected[NAMED].fill(0xc3);
        theirs[NAMED].fill(0xc3);
        let (made, _made_shared, made_private) = managed(&device, 0x3c, LEN);
        let first = host(&made);

        assert!(device.wait_idle(Duration::from_secs(60)).expect("a wait"));
        let before = submissions();
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            submissions() - before,
            u64::from(copied),
            "{name}: one submission for all that was owed"
        );
        let before = submissions();
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(submissions(), before, "{name}: nothing owed any more");
        if !copied {
            theirs.copy_from_slice(&expected);
        }
        assert!(host(&buffer) == theirs, "{name}: the consumer's own bytes");
        let written = buffer.device_copy_written();
        assert_eq!(written, copied, "{name}: a command wrote the device copy");
        let saved = private.map(|private| moved(&device, &private, None));
        let made_saved = made_private.map(|private| moved(&device, &private, None));
        if let (Some(saved), Some(made_saved)) = (&saved, &made_saved) {
            let differ = saved.iter().zip(&expected).position(|(a, b)| a != b);
            assert_eq!(differ, None, "{name}: the device copy's block");
            assert!(
                *made_saved == first,
                "{name}: the block of the one just made"
            );
        }

        // A fresh device, as a later process opens it.
        let (_, physical) = (devices_of_the_cfgs_kind(instance).into_iter())
            .find(|(other, _)| name.trim_end_matches(", two copies") == other)
            .unwrap_or_else(|| panic!("{name}: gone"));
        let options = DeviceOptions {
            two_copies: name.ends_with(", two copies"),
            ..DeviceOptions::default()
        };
        let fresh =
            Device::new(&physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        (fresh.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let shared = (fresh.take_block(MemoryClass::Shared, LEN)).expect("a block");
        let back = (fresh.new_buffer(shared.id, 0, LEN, None)).expect("a buffer");
        put(&back, 0, &theirs);
        let private = saved.map(|saved| {
            let private = (fresh.take_block(MemoryClass::Private, LEN)).expect("a block");
            moved(&fresh, &private, Some(&saved));
            private
        });
        let copy = private.as_ref().map(|block| (block.id, 0));
        let before = fresh.counters().metrics();
        let restored = (fresh.restore_managed_buffer((shared.id, 0), copy, LEN, written))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let after = fresh.counters().metrics();
        assert_eq!(after.submissions, before.submissions, "{name}: the restore");
        let differ = (read(&fresh, &restored).iter().zip(&expected)).position(|(a, b)| a != b);
        assert_eq!(
            differ, None,
            "{name}: what a kernel reads of the restored buffer"
        );
        assert!(
            host(&restored) == theirs,
            "{name}: the consumer's bytes after"
        );
        let over = (restored.new_texture(&texels(), Some(4096), TEXTURE, pitch))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let to = plain(&fresh);
        blit(&fresh, &over, &to);
        let mut bytes = vec![0; drawn.len()];
        (to.get_bytes(&mut bytes, ROW as u64, 0, WHOLE, 0, 0)).expect("texels");
        assert!(bytes == drawn, "{name}: what a texture over it holds");
        drop(over);

        // Four bytes named of a wider change: those alone, the GPU's bytes about them kept.
        put(&restored, FILLED.start, &[0x99; 256]);
        (restored.did_modify_range(FILLED.start as u64 + 4, 4)).expect("a range");
        match copied {
            true => expected[FILLED.start + 4..FILLED.start + 8].fill(0x99),
            false => expected[FILLED].fill(0x99),
        }
        let differ = (read(&fresh, &restored).iter().zip(&expected)).position(|(a, b)| a != b);
        assert_eq!(differ, None, "{name}: a range named after the restore");
    });
}

/// A command buffer that names a Managed buffer takes a range named at its commit, waits at an event
/// nothing signals, and is abandoned: it never ran, and neither did the copy of the range. Once
/// `Device::wait_idle` answered true, `Device::settle_managed_copies` makes that copy, by one
/// submission: the device copy's block holds the range's bytes.
#[test]
fn a_settle_after_an_abandon_makes_the_copy_the_abandoned_command_buffer_took() {
    each_device_in_both_forms(Label::ManagedSettledAfterAnAbandon, |name, _, device| {
        if device.has_unified_memory() {
            other_form(name, "unified memory: no copy of a Managed buffer");
            return;
        }
        let shared = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
        let private = (device.take_block(MemoryClass::Private, LEN)).expect("a block");
        let out = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
        let start = (device.new_buffer(shared.id, 0, LEN, None)).expect("a buffer");
        put(&start, 0, &[0x11; LEN as usize]);
        let copy = Some((private.id, 0));
        let buffer = (device.new_managed_buffer((shared.id, 0), copy, LEN, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));

        put(&buffer, NAMED.start, &[0xc3; 64]);
        (buffer.did_modify_range(NAMED.start as u64, NAMED.len() as u64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let never = device.new_shared_event().expect("an event");
        let into = (device.new_buffer(out.id, 0, LEN, None)).expect("a buffer");
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        (command_buffer.encode_wait_for_event(never.as_event(), 1)).expect("a wait");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        (blit.copy_from_buffer_to_buffer(&buffer, 0, &into, 0, LEN)).expect("a copy");
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        queue.abandon();
        finished(name, &command_buffer);
        assert_eq!(
            command_buffer.error(),
            Some(CommandBufferError::NotRun),
            "{name}"
        );
        assert!(device.wait_idle(PATIENCE).expect("a wait"), "{name}");
        let before = device.counters().metrics().submissions;
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));
        let submissions = device.counters().metrics().submissions - before;
        let mut expected = vec![0x11; LEN as usize];
        expected[NAMED].fill(0xc3);
        let saved = moved(&device, &private, None);
        let differ = saved.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(
            (differ, submissions),
            (None, 1),
            "{name}: (the first byte of the device copy's block that differs, submissions)"
        );
        println!("{name}: the copy an abandoned command buffer took is made by the settle");
    });
}

/// A blit writes a texture over a Managed buffer's device copy, in an image of its own, and the
/// submit thread is held just after it handed the submission to the completion thread: once
/// `Device::wait_idle` answered true, the copy back is already owed, and
/// `Device::settle_managed_copies` makes it.
#[test]
fn a_settle_after_the_idle_wait_makes_the_last_writes_copy_back() {
    each_device_in_both_forms(Label::ManagedSettledAtTheIdleWait, |name, _, device| {
        if device.has_unified_memory() {
            other_form(name, "unified memory: no copy of a Managed buffer");
            return;
        }
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let shared = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
        let private = (device.take_block(MemoryClass::Private, LEN)).expect("a block");
        let start = (device.new_buffer(shared.id, 0, LEN, None)).expect("a buffer");
        put(&start, 0, &[0x11; LEN as usize]);
        let copy = Some((private.id, 0));
        let buffer = (device.new_managed_buffer((shared.id, 0), copy, LEN, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = pitch(&device);
        let drawn: Vec<u8> = (0..ROW * HEIGHT as usize)
            .map(|at| (at as u8).wrapping_mul(5) ^ 0x3a)
            .collect();
        let from = plain(&device);
        (from.replace_region(WHOLE, 0, 0, (&drawn[..]).into(), ROW as u64, 0)).expect("texels");
        let over = (buffer.new_texture(&texels(), Some(4096), TEXTURE, pitch))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(over.managed_over().is_some(), "{name}: its own image");
        assert!(device.wait_idle(PATIENCE).expect("a wait"), "{name}");

        let work = &device.core().work;
        let (handed, reached) = mpsc::channel();
        let (go, held) = mpsc::channel::<()>();
        let held = Mutex::new(held);
        // An earlier submission's hand-over may only now return, its completion already seen.
        let (core, earlier) = (Arc::downgrade(device.core()), work.progress());
        *lock(&work.handed_over) = Some(Arc::new(move || {
            if core
                .upgrade()
                .is_none_or(|core| core.work.progress() == earlier)
            {
                return;
            }
            let _ = handed.send(());
            // Let go by the test, or as it unwinds.
            let _ = lock(&held).recv();
        }));
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let at = TexturePlace::default();
        (encoder.copy_from_texture(&from, at, WHOLE.size, &over, at)).expect("a copy");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        (reached.recv_timeout(PATIENCE)).expect("the submission handed over");
        assert!(device.wait_idle(PATIENCE).expect("a wait"), "{name}");
        let owing = !work.managed_owing().is_empty();
        *lock(&work.handed_over) = None;
        assert!(
            owing,
            "{name}: the device is idle, and the last write's copy back is owed"
        );
        drop(go);
        (device.settle_managed_copies()).unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut expected = vec![0x11; LEN as usize];
        for (row, texels) in drawn.chunks(ROW).enumerate() {
            let at = TEXTURE as usize + row * pitch as usize;
            expected[at..at + ROW].copy_from_slice(texels);
        }
        let saved = moved(&device, &private, None);
        let differ = saved.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(differ, None, "{name}: the device copy's block");
        println!("{name}: the last write's copy back, owed as the idle wait returned, is made");
    });
}
