//! A block's address taken again on a later device ([`Device::take_block_replayed`],
//! [`Block::capture_info`](crate::Block::capture_info)), and the identity a replay checks
//! ([`Device::replay_identity`]): each part of it is compared, and a capture of another version,
//! device or driver is refused naming which.
//!
//! Under a device cfg, on every device of the cfg's kind: on a device with capture and replay,
//! blocks of both classes captured on one device are taken again at their device addresses on the
//! next device of the same physical device, after the first is torn down, in the same process and
//! in a new one, and used there, by buffers and by a texture in place over one; a replay that
//! cannot land at its capture's address fails with `Limit::ReplayAddress`, leaves the block-maker
//! thread making allocations ahead of need again and frees what it made; a replay frees the idle
//! allocations whose device addresses its own takes, of either class, and no other, and the
//! parameter ring's block where it lies there; between replays the block-maker thread makes nothing
//! with a device address, so up to the last of them every range of the runtime's that a replay
//! could meet is one it gives up; a capture whose block is no block of the pool is refused
//! (`Refusal::ReplayRange`), as one of another identity is (`Refusal::ReplayIdentity`), with
//! nothing made; and a device without capture and replay answers no capture and refuses every
//! replay, saying whether it lacks the feature or its driver has the fault
//! (`Limit::NoCaptureReplay`).

use crate::replay::{differs, of_parts};
use crate::ReplayDiffers;
#[cfg(unix)]
use crate::{
    floor,
    memory::{ALLOCATION_LEN, GRANULE},
    replay::{CAPTURE_VERSION, POOL_BUFFER, POOL_MEMORY},
    BlockCaptureInfo, MemoryClass,
};
use ash::vk;
#[cfg(unix)]
use metal2vulkan::{
    bind::{function_table_entry_offset, function_table_header},
    metal::PrimitiveType,
    pipeline::{FunctionHandle, IndirectDispatchLayout, IndirectDrawLayout, IndirectMeshLayout},
};

/// An identity is another's where any byte of it differs, and names the version before the device
/// before the driver: each of the device's UUID and IDs, and of the driver's UUID and version,
/// alone; and bytes of another length are another version's.
#[test]
fn an_identity_names_the_part_that_differs() {
    let of = |vendor, device, version| {
        vk::PhysicalDeviceProperties::default()
            .vendor_id(vendor)
            .device_id(device)
            .driver_version(version)
    };
    let own = of_parts([1; 16], [2; 16], &of(3, 4, 5));
    assert_eq!(differs(&own, &own), None, "its own");
    let mut covered = 0;
    for at in 0..own.len() {
        let mut other = own.clone();
        other[at] ^= 1;
        let want = match at {
            0..4 => ReplayDiffers::Version,
            4..28 => ReplayDiffers::Device,
            _ => ReplayDiffers::Driver,
        };
        assert_eq!(differs(&own, &other), Some(want), "byte {at}");
        covered += 1;
    }
    assert_eq!(covered, 48, "the identity's bytes");
    for (other, want) in [
        (
            of_parts([9; 16], [2; 16], &of(3, 4, 5)),
            ReplayDiffers::Device,
        ),
        (
            of_parts([1; 16], [2; 16], &of(9, 4, 5)),
            ReplayDiffers::Device,
        ),
        (
            of_parts([1; 16], [2; 16], &of(3, 9, 5)),
            ReplayDiffers::Device,
        ),
        (
            of_parts([1; 16], [9; 16], &of(3, 4, 5)),
            ReplayDiffers::Driver,
        ),
        (
            of_parts([1; 16], [2; 16], &of(3, 4, 9)),
            ReplayDiffers::Driver,
        ),
        (
            of_parts([9; 16], [9; 16], &of(9, 9, 9)),
            ReplayDiffers::Device,
        ),
        (Vec::new(), ReplayDiffers::Version),
        (own[1..].to_vec(), ReplayDiffers::Version),
    ] {
        assert_eq!(differs(&own, &other), Some(want), "{other:?}");
    }
}

/// What each version of a capture means ([`CAPTURE_VERSION`]), the last this build's: the fields of
/// a capture, and what a replay makes from them that the fields do not say. A change of any of it
/// is another version: add a line, and never edit one a build was released with.
#[cfg(unix)]
const MEANT: [(u32, &str); 6] = [
    (
    1,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40, zeros 0x10000 less 0x80000000; \
     table [1, 3], entries from 0x8 by 0x4, null 0",
    ),
    // A patch command holds its factor scale.
    (
    2,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40, patches at 0x10, 0x18, 0x20 scaled \
     at 0x28, zeros 0x10000 less 0x80000000; table [1, 3], entries from 0x8 by 0x4, null 0",
    ),
    // A command holds its draw's primitive type, and its strides where it takes them. A buffer of
    // dispatches is new.
    (
    3,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40 typed at [90, 94, 118, 98, 11c], \
     patches at 0x10, 0x18, 0x20 scaled at 0x28, strides at 0x8 before 0x10 of 0x58, zeros 0x10000 less 0x80000000; dispatches [3, 1, 0, 80, b, 0, b, 0], slots at 0x0, counts at 0x8, \
     0x18, regions at 0x28, 0x48, 0x68; table [1, 3], entries from 0x8 by 0x4, null 0",
    ),
    // A render command holds the word of its pipeline state, past the last command. Mesh draws are
    // written down too.
    (
    4,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40 typed at [90, 94, 120, 98, 124], \
     patches at 0x10, 0x18, 0x20 scaled at 0x28, strides at 0x8 before 0x10 of 0x58, zeros 0x10000 less 0x80000000; dispatches [3, 1, 0, 80, b, 0, b, 0], slots at 0x0, counts at 0x8, \
     0x18, regions at 0x28, 0x48, 0x68; table [1, 3], entries from 0x8 by 0x4, null 0; \
     states at 0x128, of dispatches at 0x14, 0x24, of meshes [3, 0, 1, 98, 10101, 0, b, 0] at 0x200",
    ),
    // A command of a buffer of dispatches holds its threadgroup memory lengths.
    (
    5,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40 typed at [90, 94, 120, 98, 124], \
     patches at 0x10, 0x18, 0x20 scaled at 0x28, strides at 0x8 before 0x10 of 0x58, zeros 0x10000 less 0x80000000; dispatches [3, 1, 2, 88, b, 0, b, 0], slots at 0x0, counts at 0x8, \
     0x18, regions at 0x28, 0x48, 0x68, lengths from 0x80; table [1, 3], entries from 0x8 by 0x4, null 0; \
     states at 0x128, of dispatches at 0x14, 0x24, of meshes [3, 0, 1, 98, 10101, 0, b, 0] at 0x200",
    ),
    // A patch command holds its count of control points in the word of its factor scale.
    (
    6,
    "BlockCaptureInfo { class: Private, alloc_len: 1, offset: 2, len: 3, gpu_address: 4, \
     opaque_buffer_address: 5, opaque_memory_address: 6, imported: true }; unit 0x1000000, granule \
     0x10000; pool buffer 0x201ff flags 0x10, memory flags 0x6; import buffer 0x201ff flags 0x11; \
     types 0 and 2, 1 and 3; commands [3, 1, 1, 50, a, 0, b, 0] 0x20, command [c, 0, c, 0, a, 0, 0, \
     1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], draws at 0x2c, 0x40 typed at [90, 94, 120, 98, 124], \
     patches at 0x10, 0x18, 0x20 scaled at 0x28 with 5 points as 3f800005, strides at 0x8 before 0x10 of 0x58, zeros 0x10000 less 0x80000000; dispatches [3, 1, 2, 88, b, 0, b, 0], slots at 0x0, counts at 0x8, \
     0x18, regions at 0x28, 0x48, 0x68, lengths from 0x80; table [1, 3], entries from 0x8 by 0x4, null 0; \
     states at 0x128, of dispatches at 0x14, 0x24, of meshes [3, 0, 1, 98, 10101, 0, b, 0] at 0x200",
    ),
];

/// [`CAPTURE_VERSION`] moves with what a capture means and with nothing else: the last line of
/// [`MEANT`] is this build's, under its version, and no two versions mean the same. A build that
/// changed a constant of it and kept the version would make other objects from an earlier build's
/// captures than the ones their addresses were read from.
#[cfg(unix)]
#[test]
fn a_capture_s_version_moves_with_what_it_means() {
    let fields = BlockCaptureInfo {
        class: MemoryClass::Private,
        alloc_len: 1,
        offset: 2,
        len: 3,
        gpu_address: 4,
        opaque_buffer_address: 5,
        opaque_memory_address: 6,
        imported: true,
        buffers_only: false,
        host_mapped: false,
    };
    // The rule that chooses each class's memory type, on a device with one type of each kind and
    // on one whose first cached type is not coherent.
    use vk::MemoryPropertyFlags as Flags;
    let types = |kinds: &[Flags]| {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: kinds.len() as u32,
            ..Default::default()
        };
        for (kind, flags) in memory.memory_types.iter_mut().zip(kinds) {
            kind.property_flags = *flags;
        }
        let chosen = floor::choose(&memory, u32::MAX).expect("every type");
        format!("{} and {}", chosen.private, chosen.shared)
    };
    // What the runtime writes into a block the consumer named.
    let words = |bytes: &[u8]| {
        let words =
            (bytes.chunks(4)).map(|word| u32::from_le_bytes(word.try_into().unwrap_or([0xff; 4])));
        format!("{:x?}", words.collect::<Vec<u32>>())
    };
    let commands = IndirectDrawLayout::new(1, 1).expect("a layout");
    let strided = commands.with_strides(true);
    let dispatches = IndirectDispatchLayout::new(1).expect("a layout");
    let dispatches = dispatches.with_lengths(2);
    let meshes = IndirectMeshLayout::new([1; 3]).expect("a layout");
    let typed: Vec<u64> = (PrimitiveType::ALL.iter())
        .map(|&of| commands.draws(3, 1, of))
        .collect();
    let entry = function_table_entry_offset;
    let written = format!(
        "commands {} {:#x}, command {}, draws at {:#x}, {:#x} typed at {typed:x?}, patches at {:#x}, \
         {:#x}, {:#x} scaled at {:#x} with 5 points as {:x}, strides at {:#x} before {:#x} of {:#x}, zeros {:#x} less \
         {:#x}; dispatches {}, slots at {:#x}, counts at {:#x}, {:#x}, regions at {:#x}, {:#x}, \
         {:#x}, lengths from {:#x}; table {:x?}, entries from {:#x} by {:#x}, null {:x}; states at {:#x}, of dispatches \
         at {:#x}, {:#x}, of meshes {} at {:#x}",
        words(&commands.header(3, 0xa, 0xb)),
        commands.command(0),
        words(&commands.reset_command(0xc, 0xa)),
        commands.draw(),
        commands.plain_draw(),
        commands.factors(),
        commands.patch_indices(),
        commands.control_point_indices(),
        commands.factor_scale(),
        IndirectDrawLayout::patch_word(1.0, 5),
        strided.vertex_stride(0),
        strided.fragment_slot(0),
        strided.stride(),
        crate::indirect::ZEROS,
        0u64.wrapping_sub(crate::pipeline::address_word(0)),
        words(&dispatches.header(3, 0xb)),
        dispatches.slot(0),
        dispatches.counts(true),
        dispatches.counts(false),
        dispatches.region(true),
        dispatches.region(false),
        dispatches.stage_in_region(),
        dispatches.length(0),
        function_table_header(3),
        entry(0),
        entry(1) - entry(0),
        FunctionHandle::NULL_WORD,
        commands.state(3, 1),
        dispatches.state(true),
        dispatches.state(false),
        words(&meshes.header(3, 0xb)),
        meshes.state(3, 1),
    );
    let ring = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
    let cached = Flags::HOST_VISIBLE | Flags::HOST_CACHED;
    // The words for buffers alone and for memory the host can map, which a capture kept before each
    // does not hold, need no version of their own while a capture without them means what it did.
    let fields = format!("{fields:?}");
    let fields = (fields
        .strip_suffix(", buffers_only: false, host_mapped: false }")
        .map(|kept| format!("{kept} }}")))
    .unwrap_or(fields);
    let meant = format!(
        "{fields}; unit {ALLOCATION_LEN:#x}, granule {GRANULE:#x}; pool buffer {usage:#x} flags \
         {:#x}, memory flags {:#x}; import buffer {usage:#x} flags {:#x}; types {}, {}; \
         {written}",
        POOL_BUFFER.as_raw(),
        (vk::MemoryAllocateFlags::DEVICE_ADDRESS | POOL_MEMORY).as_raw(),
        crate::import::sparse_flags(true).as_raw(),
        types(&[Flags::DEVICE_LOCAL, ring, cached | Flags::HOST_COHERENT]),
        types(&[Flags::empty(), ring, cached, cached | Flags::HOST_COHERENT]),
        usage = floor::BUFFER_USAGE.as_raw(),
    );
    assert_eq!(
        MEANT.last(),
        Some(&(CAPTURE_VERSION, meant.as_str())),
        "what a capture means changed: bump CAPTURE_VERSION and add its line to MEANT"
    );
    for (at, (version, meant)) in MEANT.iter().enumerate() {
        for (later, other) in &MEANT[at + 1..] {
            assert!(
                version < later && meant != other,
                "versions {version}, {later}"
            );
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::counters::Site;
    use crate::fault::RangeKind;
    use crate::floor::DriverBug;
    use crate::memory::{MakerTest, Memory, ALLOCATION_LEN};
    use crate::tests::command::on_device::idle_clock_held;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::import::on_device::HostImport;
    use crate::tests::skips::skipped;
    use crate::tests::unit_waits::Told;
    use crate::{
        BlockCaptureInfo, BlockMappings, Buffer, BufferLayout, Device, DeviceOptions, Error,
        Gauges, IndexClass, Limit, MakeCause, MemoryClass, PhysicalDevice, PixelFormat, Refusal,
        ReplayDiffers, ReplayGap, TextureDescriptor, TexturePlace, TextureType, Unreplayable,
    };
    use std::process::{Command, ExitStatus};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long the block-maker thread has to make a unit ahead of need: it makes one in
    /// milliseconds on every device of the matrix.
    const PATIENCE: Duration = Duration::from_secs(30);

    /// The pool's replay of `capture`, whatever the device's capture and replay: with no opaque
    /// addresses it is Vulkan's plain allocation.
    fn replay(device: &Device, capture: BlockCaptureInfo) -> Result<Memory, Error> {
        let core = device.core();
        let site = Site::take(capture.class);
        (core.pool).take_replayed(core, capture, core.max_block_len, site)
    }

    fn wait_until(name: &str, what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + PATIENCE;
        while !done() {
            assert!(
                Instant::now() < deadline,
                "{name}: timed out waiting for {what}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// A replay whose capture names the device address of a live Private allocation, as a Shared
    /// unit's first block with no opaque address, cannot land there: the live allocation holds that
    /// address, so the replay fails with `Limit::ReplayAddress`, which names the other address it
    /// was given. Then the block-maker thread makes the Shared class's next unit once a take breaks
    /// its last wholly free one, and the device's gauges are all zero after its teardown: no
    /// allocation of the replay is left behind.
    #[test]
    fn every_device_makes_ahead_again_and_leaks_nothing_after_a_replay_that_misses() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, idle_clock_held())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            core.pool.await_internals();
            let counters = device.counters();
            let class = MemoryClass::Shared;
            let len = class.block_len();
            wait_until(name, "the Shared unit made ahead", || {
                core.pool.stocked(class)
            });
            let private = (device.take_block(MemoryClass::Private, 1))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let held = private
                .gpu_address
                .and_then(|address| address.checked_sub(private.offset))
                .unwrap_or_else(|| panic!("{name}: the Private block's address"));
            let capture = BlockCaptureInfo {
                class,
                alloc_len: len,
                offset: 0,
                len: 2 << 20,
                gpu_address: held,
                opaque_buffer_address: 0,
                opaque_memory_address: 0,
                imported: false,
                buffers_only: false,
                host_mapped: false,
            };
            let replayed = replay(&device, capture);
            println!(
                "capture_replay: {name}: the replay at a live allocation's address answered {:?}",
                replayed.as_ref().map(|memory| memory.address)
            );
            match replayed {
                Err(Error::Limit(Limit::ReplayAddress { wanted, address })) => {
                    assert_eq!(wanted, held, "{name}: the address the replay wanted");
                    assert_ne!(
                        address, held,
                        "{name}: a live allocation's address given again"
                    );
                }
                Err(error) => panic!("{name}: the replay failed otherwise: {error}"),
                Ok(memory) => panic!(
                    "{name}: the replay answered a block at {:#x} for a capture at {held:#x}",
                    memory.address
                ),
            }
            // The class's wholly free unit taken whole: the block-maker thread makes the next.
            let whole = (device.take_block(class, len))
                .unwrap_or_else(|error| panic!("{name}: a Shared block of 16 MiB: {error}"));
            wait_until(name, "the Shared unit made ahead after the replay", || {
                core.pool.stocked(class)
            });
            drop((whole, private));
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "capture_replay: {name}: the block-maker thread made ahead again after the \
                 replay, gauges zero after teardown"
            );
        }
    }

    /// A capture whose block is no block of the pool (of no bytes, past its allocation's end,
    /// off the granule, below its device address, in an allocation of no length the pool makes) is
    /// refused before anything is made. Two devices of one physical device answer one identity. On
    /// a device with capture and replay, a block answers a capture, and a replay under an identity
    /// with any one byte changed is `Refusal::ReplayIdentity`, naming the byte's part. On a device
    /// without, a block answers none and `Device::take_block_replayed` refuses with
    /// `Limit::NoCaptureReplay`, whose gap is the driver-bug row where the row applies and the
    /// feature elsewhere.
    #[test]
    fn every_device_refuses_a_capture_that_is_no_block_of_the_pool() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            let class = MemoryClass::Shared;
            let len = class.block_len();
            let at = 1u64 << 40;
            // The allocations of takes and replays alone: the block-maker thread's, which it may
            // make at any time of a new device, are not among them.
            let made = counters.metrics().shared_take_allocations.count;
            for (what, offset, bytes, alloc_len, gpu_address) in [
                ("of no bytes", 0, 0, len, at),
                (
                    "past its allocation's end",
                    len - (64 << 10),
                    2 << 20,
                    len,
                    at,
                ),
                ("off the granule", 4096, 2 << 20, len, at),
                ("in a unit shorter than the pool's", 0, 2 << 20, len / 2, at),
                ("that is part of a long allocation", 0, 2 << 20, 2 * len, at),
                ("below its device address", 2 << 20, 2 << 20, len, 4096),
            ] {
                let capture = BlockCaptureInfo {
                    class,
                    alloc_len,
                    offset,
                    len: bytes,
                    gpu_address,
                    opaque_buffer_address: 0,
                    opaque_memory_address: 0,
                    imported: false,
                    buffers_only: false,
                    host_mapped: false,
                };
                match replay(&device, capture) {
                    Err(Error::Refused(Refusal::ReplayRange { .. })) => {}
                    Err(error) => panic!("{name}: a capture {what}: {error}"),
                    Ok(_) => panic!("{name}: a capture {what} answered a block"),
                }
            }
            assert_eq!(
                counters.metrics().shared_take_allocations.count,
                made,
                "{name}: an allocation made for a refused capture"
            );
            let block = (device.take_block(class, 1))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            let identity = device.replay_identity();
            let second = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: a second device: {error}"));
            assert_eq!(identity.len(), 48, "{name}: the identity's bytes");
            assert_eq!(
                identity,
                second.replay_identity(),
                "{name}: the identity on a second device"
            );
            match device.buffer_device_address_capture_replay() {
                true => {
                    let capture = (block.capture_info())
                        .unwrap_or_else(|error| panic!("{name}: a block's capture: {error}"));
                    let unaddressed = BlockCaptureInfo {
                        opaque_memory_address: 0,
                        ..capture
                    };
                    let refused = (device.take_block_replayed(unaddressed, &identity)).err();
                    assert!(
                        matches!(
                            refused,
                            Some(Error::Refused(Refusal::Unreplayable {
                                cause: Unreplayable::NoAddress
                            }))
                        ),
                        "{name}: a capture with no opaque address of its memory: {refused:?}"
                    );
                    for at in 0..identity.len() {
                        let want = match at {
                            0..4 => ReplayDiffers::Version,
                            4..28 => ReplayDiffers::Device,
                            _ => ReplayDiffers::Driver,
                        };
                        let mut other = identity.clone();
                        other[at] ^= 1;
                        match device.take_block_replayed(capture, &other) {
                            Err(Error::Refused(Refusal::ReplayIdentity { differs })) => {
                                assert_eq!(differs, want, "{name}: the part named for byte {at}")
                            }
                            Err(error) => panic!("{name}: a replay of another identity: {error}"),
                            Ok(_) => panic!("{name}: a replay of another identity took a block"),
                        }
                    }
                }
                false => {
                    let captured = block.capture_info();
                    assert!(
                        matches!(captured, Err(Error::Limit(Limit::NoCaptureReplay { .. }))),
                        "{name}: a capture with no feature: {captured:?}"
                    );
                    let capture = BlockCaptureInfo {
                        class,
                        alloc_len: len,
                        offset: 0,
                        len: 2 << 20,
                        gpu_address: at,
                        opaque_buffer_address: 0,
                        opaque_memory_address: 0,
                        imported: false,
                        buffers_only: false,
                        host_mapped: false,
                    };
                    let row = (physical.check())
                        .unwrap_or_else(|below| panic!("{name}: {below}"))
                        .driver_bugs
                        .contains(&DriverBug::CaptureReplay);
                    match device.take_block_replayed(capture, &identity) {
                        Err(Error::Limit(Limit::NoCaptureReplay { gap })) => {
                            let want = match row {
                                true => ReplayGap::DriverBug,
                                false => ReplayGap::Feature,
                            };
                            assert_eq!(gap, want, "{name}: why it takes no block again");
                        }
                        Err(error) => panic!("{name}: a replay with no feature: {error}"),
                        Ok(_) => panic!("{name}: a replay with no feature answered a block"),
                    }
                }
            }
            println!(
                "capture_replay: {name}: captures that are no block of the pool refused; \
                 bufferDeviceAddressCaptureReplay {}",
                device.buffer_device_address_capture_replay()
            );
            drop(block);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
        }
    }

    /// An imported block's capture is refused naming the import on a device that takes blocks
    /// again, so that a consumer learns of it while the guest still runs, and as any block's on a
    /// device that does not.
    #[test]
    fn every_device_refuses_an_imported_blocks_capture() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let Some(host) = HostImport::sized(name, &device, 64 << 10) else {
                continue;
            };
            let captured = host.block.capture_info();
            println!("capture_replay: {name}: an import's capture answered {captured:?}");
            match (device.buffer_device_address_capture_replay(), &captured) {
                (
                    true,
                    Err(Error::Refused(Refusal::Unreplayable {
                        cause: Unreplayable::Imported,
                    })),
                )
                | (false, Err(Error::Limit(Limit::NoCaptureReplay { .. }))) => {}
                _ => panic!("{name}: an import's capture: {captured:?}"),
            }
            host.end(&device);
        }
    }

    /// The allocations of both classes, by number.
    fn allocations(device: &Device) -> Vec<crate::AllocationId> {
        let pool = &device.core().pool;
        [MemoryClass::Private, MemoryClass::Shared]
            .into_iter()
            .flat_map(|class| pool.allocations(class))
            .map(|(id, ..)| id)
            .collect()
    }

    /// A replay frees the idle allocations whose device addresses its allocation takes, and no
    /// other: a Private replay at the device address of the device's idle Shared unit, the class's
    /// reserve, which the idle rule never frees and the replay cannot take as its own (another
    /// class), frees that unit before its make, whatever the make answers, and every other
    /// allocation of the device stays.
    #[test]
    fn every_device_frees_the_idle_allocation_whose_addresses_a_replay_takes_and_no_other() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, idle_clock_held())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            core.pool.await_internals();
            let counters = device.counters();
            let len = MemoryClass::Shared.block_len();
            let idle = core.pool.idle_ranges(MemoryClass::Shared);
            let [(target, ref range)] = idle[..] else {
                panic!("{name}: the Shared class's one idle unit, not {idle:?}");
            };
            let at = range.start;
            let before = allocations(&device);
            let class = MemoryClass::Private;
            let capture = BlockCaptureInfo {
                class,
                alloc_len: len,
                offset: 0,
                len: 2 << 20,
                gpu_address: at,
                opaque_buffer_address: 0,
                opaque_memory_address: 0,
                imported: false,
                buffers_only: false,
                host_mapped: false,
            };
            let replayed = replay(&device, capture);
            println!(
                "capture_replay: {name}: the Private replay at the idle Shared unit's address \
                 answered {:?}",
                replayed.as_ref().map(|memory| memory.address)
            );
            let after = allocations(&device);
            match replayed {
                Ok(memory) => {
                    assert_eq!(memory.address, at, "{name}: the replayed block's address");
                    core.pool.give_back(memory);
                }
                Err(Error::Limit(Limit::ReplayAddress { wanted, .. })) => {
                    assert_eq!(wanted, at, "{name}: the address the replay wanted")
                }
                Err(error) => panic!("{name}: the replay failed otherwise: {error}"),
            }
            assert!(
                !after.contains(&target),
                "{name}: the idle Shared unit at the replay's address was not freed"
            );
            let kept: Vec<_> = before.iter().filter(|&&id| id != target).collect();
            assert!(
                kept.iter().all(|id| after.contains(id)),
                "{name}: a replay freed an allocation it does not take the addresses of: \
                 {before:?} before, {after:?} after"
            );
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "capture_replay: {name}: the replay freed the one idle allocation at its \
                 addresses and kept {} others",
                kept.len()
            );
        }
    }

    /// Uses `blocks`, taken again on `device`: the host's bytes in the first Shared one go to each
    /// Private one through a buffer, come out of a texture in place over that buffer into the
    /// second Shared one, and are the bytes written.
    fn use_blocks(name: &str, device: &Device, blocks: &[crate::Block]) {
        const SIDE: u32 = 64;
        let of = |class| blocks.iter().filter(move |block| block.class == class);
        let shared: Vec<_> = of(MemoryClass::Shared).collect();
        let descriptor =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        let pitch = {
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .expect("an alignment");
            u64::from(SIDE * 4).next_multiple_of(align)
        };
        let len = pitch * u64::from(SIDE);
        let buffer = |block: &crate::Block| {
            (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: a buffer in {:?}: {error}", block.id))
        };
        let bytes = |buffer: &Buffer| {
            let contents = buffer.contents().expect("a Shared buffer's bytes");
            // SAFETY: the buffer's bytes, which no command uses while the test holds the slice.
            unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) }
        };
        let (from, to) = (buffer(shared[0]), buffer(shared[1]));
        let privates: Vec<_> = of(MemoryClass::Private).collect();
        assert_eq!(privates.len(), 3, "{name}: the Private blocks");
        (device.grant_indices(IndexClass::Texture, 4096, 3))
            .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
        let queue = device.new_command_queue(2).expect("a queue");
        for (index, block) in (4096..).zip(privates) {
            let round = (index % 251) as u8;
            for (at, byte) in bytes(&from).iter_mut().enumerate() {
                *byte = (at % 253) as u8 ^ round;
            }
            bytes(&to).fill(0);
            let middle = buffer(block);
            let texture = (middle.new_texture(&descriptor, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a texture over the buffer: {error}"));
            let commands = queue.command_buffer().expect("a command buffer");
            let mut encoder = commands.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&from, 0, &middle, 0, len)).expect("a copy in");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: pitch,
                bytes_per_image: len,
            };
            let place = TexturePlace::default();
            (encoder.copy_from_texture_to_buffer(&texture, place, [SIDE, SIDE, 1], &to, layout))
                .expect("a copy out");
            encoder.end_encoding();
            commands.commit().expect("a commit");
            commands.wait_until_completed().expect("its completion");
            let (want, got) = (bytes(&from), bytes(&to));
            for row in 0..SIDE as usize {
                let row = row * pitch as usize..row * pitch as usize + SIDE as usize * 4;
                assert!(
                    want[row.clone()] == got[row.clone()],
                    "{name}: bytes {row:?} of block {:?} read through its texture",
                    block.id
                );
            }
        }
    }

    /// The block sizes the replay tests capture: blocks of both classes, at offsets past their
    /// allocations' first byte, and one of each in a long allocation of its own.
    const TAKES: [(MemoryClass, u64); 6] = [
        (MemoryClass::Shared, 1 << 20),
        (MemoryClass::Shared, 3 << 20),
        (MemoryClass::Private, 1 << 20),
        (MemoryClass::Private, 2 << 20),
        (MemoryClass::Shared, 20 << 20),
        (MemoryClass::Private, 20 << 20),
    ];

    /// The captures of [`TAKES`] on a new device of `physical`, made with `options`, and its
    /// identity, once the device is torn down; `None`, and a line that names it, for a device
    /// without capture and replay.
    fn captured(
        name: &str,
        physical: &PhysicalDevice,
        options: DeviceOptions,
    ) -> Option<(Vec<BlockCaptureInfo>, Vec<u8>)> {
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        if !device.buffer_device_address_capture_replay() {
            skipped(name, "no capture and replay");
            return None;
        }
        let blocks: Vec<crate::Block> = (TAKES.iter())
            .map(|&(class, len)| {
                (device.take_block(class, len))
                    .unwrap_or_else(|error| panic!("{name}: a {class:?} block: {error}"))
            })
            .collect();
        let captures: Vec<BlockCaptureInfo> = (blocks.iter())
            .map(|block| {
                let capture = (block.capture_info())
                    .unwrap_or_else(|error| panic!("{name}: a block's capture: {error}"));
                assert_eq!(
                    (Some(capture.gpu_address), capture.offset, capture.len),
                    (block.gpu_address, block.offset, block.len),
                    "{name}: the capture of block {:?}",
                    block.id
                );
                capture
            })
            .collect();
        assert!(
            captures.iter().any(|capture| capture.offset > 0),
            "{name}: no block past its allocation's first byte: {captures:?}"
        );
        let identity = device.replay_identity();
        let counters = device.counters();
        drop((blocks, device));
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: the first device's gauges after its teardown"
        );
        Some((captures, identity))
    }

    /// Takes `captures` again on a new device of `physical`, the last first, each at its device
    /// address, class, length and offset; then a take lands, the block-maker thread makes ahead
    /// again, buffers and a texture in place over one use the blocks, and the teardown leaves the
    /// gauges at zero.
    fn taken_again(
        name: &str,
        physical: &PhysicalDevice,
        captures: &[BlockCaptureInfo],
        identity: &[u8],
        at: &str,
    ) {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: the device {at}: {error}"));
        let counters = device.counters();
        let replayed: Vec<crate::Block> = (captures.iter().rev())
            .map(|&capture| {
                let block = (device.take_block_replayed(capture, identity))
                    .unwrap_or_else(|error| panic!("{name}: the replay of {capture:?}: {error}"));
                assert_eq!(
                    (block.gpu_address, block.class, block.len, block.offset),
                    (
                        Some(capture.gpu_address),
                        capture.class,
                        capture.len,
                        capture.offset
                    ),
                    "{name}: the replayed block of {capture:?}"
                );
                let again = (block.capture_info())
                    .unwrap_or_else(|error| panic!("{name}: a replayed block's: {error}"));
                // A unit this device made ahead may lie at the address: the block is taken from it,
                // whatever build captured it. No long allocation is made ahead.
                let ahead = again.host_mapped && capture.alloc_len == ALLOCATION_LEN;
                let expected = BlockCaptureInfo {
                    host_mapped: capture.host_mapped || ahead,
                    ..capture
                };
                assert_eq!(again, expected, "{name}: the replayed block's own capture");
                block
            })
            .collect();
        // Nothing of the runtime's is in a replay's way once they are over but what holds a block
        // of the consumer's, and what the making left elsewhere.
        {
            let core = device.core();
            // Never quiet meanwhile, and the zero source made: the thread allocates and frees
            // nothing.
            let _clock = core.pool.hold_idle_clock();
            wait_until(name, "the zero source", || core.zero_source.get().is_some());
            own_memory(name, &device, &replayed);
        }
        let after = (device.take_block(MemoryClass::Shared, 1))
            .unwrap_or_else(|error| panic!("{name}: a take after the replays: {error}"));
        wait_until(name, "a Shared unit made ahead after the replays", || {
            device.core().pool.stocked(MemoryClass::Shared)
        });
        use_blocks(name, &device, &replayed);
        println!(
            "capture_replay: {name}: {} blocks taken again at their device addresses {at}: {:?}",
            replayed.len(),
            (captures.iter())
                .map(|capture| (capture.class, capture.gpu_address, capture.offset))
                .collect::<Vec<_>>()
        );
        drop((replayed, after));
        drop(device);
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: gauges after teardown"
        );
    }

    /// On a device with capture and replay, blocks captured on one device ([`TAKES`]) are taken
    /// again at their device addresses, and used, on the next device of the same physical device,
    /// once the first is torn down ([`taken_again`]). A device without it answers no capture (the
    /// refusal test checks it) and is named and passed over.
    #[test]
    fn every_device_with_capture_replay_takes_captured_blocks_again_at_their_addresses() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let options = DeviceOptions::default();
            if let Some((captures, identity)) = captured(name, physical, options) {
                taken_again(name, physical, &captures, &identity, "on a second device");
            }
        }
    }

    /// The captures of a build before Private memory the host can map, on a device made as that
    /// build made it, do not have the word ([`BlockCaptureInfo::host_mapped`]) and carry the
    /// identity of this one; each block is taken again at its device address in the Private type
    /// it was made in, answers the same capture, and is used, its textures among it
    /// ([`taken_again`]), on a device whose own Private blocks have the word where its memory is
    /// the host's.
    #[test]
    fn every_device_with_capture_replay_takes_again_the_blocks_of_a_build_before_host_mapped_memory(
    ) {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let older = DeviceOptions {
                unmapped_private: true,
                ..DeviceOptions::default()
            };
            let Some((captures, identity)) = captured(name, physical, older) else {
                continue;
            };
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let (own, before) = (core.memory_types.private, core.unmapped_private);
            let block = (device.take_block(MemoryClass::Private, 1))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let capture = (block.capture_info()).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(capture.host_mapped, core.maps_private(), "{name}: the word");
            assert_eq!(identity, device.replay_identity(), "{name}: the identity");
            drop((block, device));
            println!("capture_replay: {name}: Private type {own}, {before} in the captures' build");
            assert!(
                captures
                    .iter()
                    .all(|capture| own == before || !capture.host_mapped),
                "{name}: the word in an older build's captures: {captures:?}"
            );
            taken_again(
                name,
                physical,
                &captures,
                &identity,
                "from an older build's",
            );
        }
    }

    /// The runtime's own memory on `device` while its consumer holds blocks of the pool alone: the
    /// pool's allocations that hold no block, and the parameter ring's blocks, which a replay gives
    /// up where they are in its way. Fails on any other range with a device address (every kind is
    /// named here, so a new one does not compile until it is given its place), and where the live
    /// `vkAllocateMemory` calls are more than those ranges and the zero source, which has no device
    /// address: a kind of allocation this does not know.
    fn own_memory(name: &str, device: &Device, held: &[crate::Block]) -> (usize, usize) {
        let core = device.core();
        let live = core.spans.live();
        let (mut idle, mut rings) = (0, 0);
        for span in &live {
            let holds = |block: &crate::Block| {
                (block.gpu_address).is_some_and(|at| at.wrapping_sub(span.address) < span.len)
            };
            match span.kind {
                RangeKind::Allocation(..) => idle += usize::from(!held.iter().any(holds)),
                RangeKind::RingBlock => rings += 1,
                RangeKind::Import
                | RangeKind::Export(_)
                | RangeKind::Sparse
                | RangeKind::TexelSwizzles
                | RangeKind::HandleLevels
                | RangeKind::HandleWords
                | RangeKind::Preprocess => {
                    panic!("{name}: memory a replay could meet and not give up: {span:?}")
                }
            }
        }
        let zero_source = usize::from(core.zero_source.get().is_some());
        assert_eq!(
            device.counters().gauges().blocks as usize,
            live.len() + zero_source,
            "{name}: live allocations of a kind not named here, beside {live:?}"
        );
        (idle, rings)
    }

    /// Between a device's making and the consumer's first call that is no replay, the runtime's own
    /// memory is only what a replay gives up ([`own_memory`]), and nothing is added to it: each
    /// replay asks for the address of what is there. The first lands at an allocation the making
    /// stocked, of the other class, and the next at the parameter ring's block, each on a device of
    /// its own that the block-maker thread settled on; the one in the way is freed, whether or not
    /// the replay then gets its address; and with time to make more, the thread makes nothing. The
    /// first take ends that: the ring has its block again, and each class a unit made ahead.
    ///
    /// On a device without capture and replay the same call is Vulkan's plain allocation, which
    /// lands anywhere, so the thread's side of it is held on every device.
    #[test]
    fn every_device_s_own_memory_between_replays_is_what_a_replay_gives_up() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            for ring in [false, true] {
                let device = Device::new(physical, idle_clock_held())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let core = device.core();
                // Never quiet by the clock, so what the thread does not make is the replays' doing.
                let clock = core.pool.hold_idle_clock();
                core.pool.await_internals();
                // One wholly free unit in each of the pool's stores.
                let units = core.pool.stores().count();
                assert_eq!(
                    own_memory(name, &device, &[]),
                    (units, 1),
                    "{name}: at the making"
                );
                let live = core.spans.live();
                let target = (live.iter())
                    .find(|span| match span.kind {
                        RangeKind::RingBlock => ring,
                        RangeKind::Allocation(_, class) => !ring && class == MemoryClass::Shared,
                        _ => false,
                    })
                    .expect("what the making made");
                let capture = BlockCaptureInfo {
                    class: MemoryClass::Private,
                    alloc_len: 16 << 20,
                    offset: 0,
                    len: 16 << 20,
                    gpu_address: target.address,
                    opaque_buffer_address: target.address,
                    opaque_memory_address: target.address,
                    imported: false,
                    buffers_only: false,
                    host_mapped: false,
                };
                let capture = match core.capture_replay {
                    Ok(()) => capture,
                    Err(_) => BlockCaptureInfo {
                        opaque_buffer_address: 0,
                        opaque_memory_address: 0,
                        ..capture
                    },
                };
                let replayed = replay(&device, capture);
                let landed = replayed.as_ref().map(|memory| memory.address);
                let gave = |live: &[crate::FaultRange]| {
                    !(live.iter()).any(|span| (span.kind, span.made) == (target.kind, target.made))
                };
                assert!(gave(&core.spans.live()), "{name}: {target:?} kept");
                let before = counted(&core.spans.live());
                // The thread, awake and with an ask for the ring's block where it was given up.
                for _ in 0..3 {
                    core.pool.await_pass();
                }
                assert_eq!(
                    counted(&core.spans.live()),
                    before,
                    "{name}: made between the replays"
                );
                assert_eq!(before.1, usize::from(!ring), "{name}: the ring's blocks");
                println!(
                    "capture_replay: {name}: a replay at the {:?} there, answered {landed:?}, gave \
                     it up; nothing made after it before a take",
                    target.kind
                );
                if let Ok(memory) = replayed {
                    core.pool.give_back(memory);
                }
                let take = (device.take_block(MemoryClass::Shared, 1))
                    .unwrap_or_else(|error| panic!("{name}: a take: {error}"));
                wait_until(name, "the ring's block and a unit of each class", || {
                    [MemoryClass::Private, MemoryClass::Shared].map(|c| core.pool.stocked(c))
                        == [true; 2]
                        && counted(&core.spans.live()).1 == 1
                });
                own_memory(name, &device, &[]);
                drop(take);
                drop(clock);
            }
        }
    }

    /// The pool's allocations and the ring's blocks among `live`.
    fn counted(live: &[crate::FaultRange]) -> (usize, usize) {
        let rings = (live.iter()).filter(|span| span.kind == RangeKind::RingBlock);
        let rings = rings.count();
        (live.len() - rings, rings)
    }

    /// A long block taken before the block-maker thread did anything (parked before its first work)
    /// is taken again on a later device whose thread did all of its first work. A driver that
    /// places captured memory among the rest from the lowest address up (Mesa's Intel driver) gives
    /// the block the place the later device's ring has, which the replay gives up; it refused the
    /// replay with `VK_ERROR_OUT_OF_DEVICE_MEMORY` where the ring kept it.
    #[test]
    fn every_device_takes_again_a_block_taken_before_the_block_maker_thread_s_first_work() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let park = Arc::new(Barrier::new(2));
            let options = DeviceOptions {
                maker: MakerTest::Park(Arc::clone(&park)),
                ..DeviceOptions::default()
            };
            let device =
                Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
            park.wait();
            let captured = device.buffer_device_address_capture_replay().then(|| {
                let block = (device.take_block(MemoryClass::Shared, 20 << 20))
                    .unwrap_or_else(|error| panic!("{name}: a long block: {error}"));
                (block.capture_info()).unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let identity = device.replay_identity();
            park.wait();
            drop(device);
            let Some(capture) = captured else {
                skipped(name, "no capture and replay");
                continue;
            };
            let told = Arc::new(Told::default());
            let options = DeviceOptions {
                block_mappings: Some(Arc::clone(&told) as Arc<dyn BlockMappings>),
                ..DeviceOptions::default()
            };
            let device = Device::new(physical, options)
                .unwrap_or_else(|error| panic!("{name}: the later device: {error}"));
            device.core().pool.await_internals();
            let end = capture.gpu_address + capture.alloc_len;
            let met = (device.core().spans.live().iter()).any(|span| {
                span.kind == RangeKind::RingBlock
                    && (capture.gpu_address..end).contains(&span.address)
            });
            let block = (device.take_block_replayed(capture, &identity))
                .unwrap_or_else(|error| panic!("{name}: the replay of {capture:?}: {error}"));
            assert_eq!(block.gpu_address, Some(capture.gpu_address), "{name}");
            let cause = (told.all().iter())
                .find(|made| made.id == block.allocation)
                .map(|made| made.make_cause);
            assert_eq!(
                cause,
                Some(MakeCause::Replay),
                "{name}: what asked for the allocation, as the consumer's map is told"
            );
            println!(
                "capture_replay: {name}: a block taken before the block-maker thread's first work \
                 taken again at {:#x}; the later device's ring lay there: {met}",
                capture.gpu_address
            );
        }
    }

    /// Names the device, by its place in the list, whose captures a [`replay_child`] process takes
    /// again, its identity and them.
    const REPLAY_CHILD: &str = "M2V_CAPTURE_REPLAY_CHILD";

    /// A capture as its numbers: what a consumer keeps of one across a process's end.
    pub(crate) fn numbers_of(capture: &BlockCaptureInfo) -> [u64; 10] {
        [
            (capture.class == MemoryClass::Shared).into(),
            capture.alloc_len,
            capture.offset,
            capture.len,
            capture.gpu_address,
            capture.opaque_buffer_address,
            capture.opaque_memory_address,
            capture.imported.into(),
            capture.buffers_only.into(),
            capture.host_mapped.into(),
        ]
    }

    /// The capture whose numbers ([`numbers_of`]) `next` gives in their order.
    pub(crate) fn capture_of(next: &mut impl FnMut() -> u64) -> BlockCaptureInfo {
        BlockCaptureInfo {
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
            buffers_only: next() == 1,
            host_mapped: next() == 1,
        }
    }

    /// Runs the test at the path `test` alone in a process of its own, with `text` in the variable
    /// `variable`, and prints what it printed: that, and how the process ended.
    pub(crate) fn child(test: &str, variable: &str, text: &str) -> (String, ExitStatus) {
        let output = Command::new(std::env::current_exe().expect("the test executable"))
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(variable, text)
            .output()
            .expect("a child");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        println!("{text}");
        (text, output.status)
    }

    /// In a process of its own ([`REPLAY_CHILD`]): the captures of a device of the process that
    /// ended before it, taken again ([`taken_again`]). Nothing in a run of its own.
    #[test]
    fn replay_child() {
        let Ok(text) = std::env::var(REPLAY_CHILD) else {
            return;
        };
        let mut words = (text.split(',')).map(|word| word.parse::<u64>().expect("a number"));
        let mut next = || words.next().expect("a word");
        let place = next() as usize;
        let identity: Vec<u8> = (0..next()).map(|_| next() as u8).collect();
        let captures: Vec<_> = (0..next()).map(|_| capture_of(&mut next)).collect();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        let (name, physical) = &devices[place];
        taken_again(name, physical, &captures, &identity, "in a new process");
    }

    /// On a device with capture and replay, blocks captured in this process ([`TAKES`]) are taken
    /// again at their device addresses, and used, in a new one ([`replay_child`]), once this one's
    /// device is torn down: all a consumer carries over is the captures' numbers and the identity.
    #[test]
    fn every_device_with_capture_replay_takes_captured_blocks_again_in_a_new_process() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (place, (name, physical)) in devices.iter().enumerate() {
            let Some((captures, identity)) = captured(name, physical, DeviceOptions::default())
            else {
                continue;
            };
            let words: Vec<String> = [place as u64, identity.len() as u64]
                .into_iter()
                .chain(identity.iter().map(|&byte| byte.into()))
                .chain([captures.len() as u64])
                .chain(captures.iter().flat_map(numbers_of))
                .map(|word| word.to_string())
                .collect();
            let (text, status) = child(
                "tests::capture_replay::on_device::replay_child",
                REPLAY_CHILD,
                &words.join(","),
            );
            assert!(
                status.success() && text.contains("taken again at their device addresses"),
                "{name}: the new process: {status:?}"
            );
        }
    }
}
