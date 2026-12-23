//! A buffer on memory of its own (`crate::own_buffer`) whose first allocation fails for want of
//! memory while the pool holds idle memory, under a device cfg on every device of the cfg's kind:
//! the idle allocation is freed and the buffer made on its second call, so the Metal call that
//! needed it, which has no error in Metal, returns none. One test a keeper: the parameter ring, a
//! block of it and a long write's own; a staging region; the zero source. The preprocess region's is
//! `every_device_makes_a_preprocess_region_again_after_a_free` (`tests::indirect`). The first
//! call fails through a stand-in (`Stands::fail_own`), and the block-maker thread fails every make
//! of the runtime's internals (`MakerTest::Fail`), so the calls that need them make them.
//!
//! And a panic of the consumer's unmap in that free goes out of the call that made the buffer, and
//! the next call that needs one makes it.

use crate::memory::MakerTest;
use crate::own_buffer::OwnKind;
use crate::ring::CHUNK;
use crate::tests::allocation_retries::{holds, idle};
use crate::tests::command::on_device::{
    each_device_with, finished, stocked, word, Arena, PATIENCE,
};
use crate::tests::compute::on_device::{add, WORDS};
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::labels::Label;
use crate::{
    AllocationId, AllocationInfo, BlockMappings, Device, DeviceOptions, DispatchType, HostBytes,
    MemoryClass, PixelFormat, Region, StorageMode, Texture, TextureDescriptor, TextureType,
    TextureUsage,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{mpsc, Arc};

/// The options of a device whose block-maker thread makes none of the runtime's internals.
fn unmade() -> DeviceOptions {
    DeviceOptions {
        maker: MakerTest::Fail,
        ..DeviceOptions::default()
    }
}

/// Runs `call`, which makes a buffer for `kind`, with an idle allocation in the pool and the
/// buffer's first allocation failing: it fails, the idle one is freed, and the second call goes.
fn retried(name: &str, device: &Device, kind: OwnKind, what: &str, call: impl FnOnce()) {
    let allocation = idle(
        name,
        device,
        MemoryClass::Private,
        2 * MemoryClass::Private.block_len(),
    );
    let before = device.counters().metrics();
    let fails = &device.core().stands.fail_own[kind.place()];
    fails.store(1, Relaxed);
    call();
    assert_eq!(fails.swap(0, Relaxed), 0, "{name}: {what}: the first call");
    let now = device.counters().metrics();
    let retries = [
        now.allocation_retries - before.allocation_retries,
        now.allocation_retries_made - before.allocation_retries_made,
    ];
    println!("{name}: {what} out of memory: retries and those that went {retries:?}");
    assert_eq!(retries, [1, 1], "{name}: {what}: the retry, which went");
    assert!(
        !holds(device, MemoryClass::Private, allocation),
        "{name}: {what}: the idle allocation freed"
    );
}

/// The device's first parameters take the ring's first block, and a `set_bytes` past a chunk a
/// block of its own: each dispatch adds the bytes it was given.
#[test]
fn a_ring_block_out_of_memory_frees_idle_memory_and_goes_on_its_retry() {
    each_device_with(Label::OwnBufferRing, unmade, |name, _, device| {
        let mut arena = Arena::new(&device);
        let (a, o) = (arena.buffer(), arena.buffer());
        let state = add(&device);
        let queue = device.new_command_queue(2).expect("a queue");
        let _stocked = stocked(device.core());
        for (what, byte, len) in [
            ("the ring's first block", 7u8, WORDS * 4),
            ("a long write's own block", 9, CHUNK as usize + WORDS * 4),
        ] {
            retried(name, &device, OwnKind::RingBlock, what, || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&a), 0, 0).expect("a buffer");
                (encoder.set_bytes(&vec![byte; len], 1))
                    .unwrap_or_else(|error| panic!("{name}: {what}: set_bytes: {error}"));
                encoder.set_buffer(Some(&o), 0, 2).expect("a buffer");
                (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {what}: a dispatch: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                let added = u32::from_ne_bytes([byte; 4]);
                assert_eq!(word(&o), added, "{name}: {what}: what the dispatch read");
            });
        }
    });
}

const SIDE: u32 = 64;

/// A Shared RGBA8 texture of [`SIDE`] texels a side, which no shader reads.
fn texture(name: &str, device: &Device) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Shared;
    (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// The whole of a [`texture`], and the bytes of its rows and of all of it.
fn whole() -> (Region, u64, usize) {
    let region = Region {
        origin: [0; 3],
        size: [SIDE, SIDE, 1],
    };
    (region, u64::from(SIDE) * 4, (SIDE * SIDE * 4) as usize)
}

/// The device's first copy, a `replace_region`, makes the first staging region; the bytes read
/// back are the bytes written.
#[test]
fn a_staging_region_out_of_memory_frees_idle_memory_and_goes_on_its_retry() {
    each_device_with(Label::OwnBufferStaging, unmade, |name, _, device| {
        let texture = texture(name, &device);
        let (region, row, len) = whole();
        let bytes: Vec<u8> = (0..len).map(|at| (at % 251) as u8).collect();
        let _stocked = stocked(device.core());
        retried(name, &device, OwnKind::Staging, "a staging region", || {
            (texture.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), row, 0))
                .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
        });
        let mut read = vec![0; len];
        (texture.get_bytes(&mut read, row, 0, region, 0, 0))
            .unwrap_or_else(|error| panic!("{name}: a read: {error}"));
        assert!(read == bytes, "{name}: the bytes read are those written");
    });
}

/// The device's first fill beside whole words makes the zero source, which holds the fill's bytes.
#[test]
fn a_zero_source_out_of_memory_frees_idle_memory_and_goes_on_its_retry() {
    each_device_with(Label::OwnBufferZeroSource, unmade, |name, _, device| {
        let mut arena = Arena::new(&device);
        let buffer = arena.buffer();
        let queue = device.new_command_queue(1).expect("a queue");
        let _stocked = stocked(device.core());
        retried(
            name,
            &device,
            OwnKind::ZeroSource,
            "the zero source",
            || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder()).expect("an encoder");
                (blit.fill_buffer(&buffer, 1..3, 0xab))
                    .unwrap_or_else(|error| panic!("{name}: a fill: {error}"));
                blit.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
            },
        );
        let read = word(&buffer).to_ne_bytes();
        assert_eq!(read, [0, 0xab, 0xab, 0], "{name}: the bytes filled");
    });
}

/// The consumer's hooks: the first unmap once armed panics.
#[derive(Default)]
struct Panics(AtomicU32);

impl BlockMappings for Panics {
    fn map(&self, _: &AllocationInfo) -> bool {
        true
    }

    fn unmap(&self, _: AllocationId) {
        if (self
            .0
            .try_update(Relaxed, Relaxed, |left| left.checked_sub(1)))
        .is_ok()
        {
            panic!("the consumer's unmap");
        }
    }
}

/// The consumer's unmap panics in the free a ring block's make runs, then in a staging region's, each
/// on a device of its own: the panic goes out of the call, and the next call that needs the ring's
/// block, or the region, makes it, on another thread.
#[test]
fn a_panic_of_the_unmap_leaves_the_ring_and_the_staging_to_the_next_call() {
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    for (name, physical) in &devices {
        for kind in [OwnKind::RingBlock, OwnKind::Staging] {
            let hook = Arc::new(Panics::default());
            let options = DeviceOptions {
                block_mappings: Some(hook.clone() as Arc<dyn BlockMappings>),
                ..unmade()
            };
            let device = Device::new(physical, options).expect("a device");
            let texture = texture(name, &device);
            let call = |device: &Device| match kind {
                OwnKind::RingBlock => device.core().ring.nil(device.core()).map(drop),
                _ => {
                    let (region, row, len) = whole();
                    let bytes = vec![0x5a; len];
                    texture.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), row, 0)
                }
            };
            let _stocked = stocked(device.core());
            let len = 2 * MemoryClass::Private.block_len();
            idle(name, &device, MemoryClass::Private, len);
            device.core().stands.fail_own[kind.place()].store(1, Relaxed);
            hook.0.store(1, Relaxed);
            let first = catch_unwind(AssertUnwindSafe(|| call(&device)));
            assert!(first.is_err(), "{name}: {kind:?}: the panic goes out");
            let (answers, answered) = mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(|| answers.send(call(&device).map_err(|error| error.to_string())));
                let answer = answered.recv_timeout(PATIENCE);
                if answer.is_err() {
                    // It waits for a make no thread runs: the scope would wait for it too.
                    eprintln!("{name}: {kind:?}: the next call never returned");
                    std::process::abort();
                }
                assert_eq!(answer, Ok(Ok(())), "{name}: {kind:?}: the next call");
            });
        }
    }
}
