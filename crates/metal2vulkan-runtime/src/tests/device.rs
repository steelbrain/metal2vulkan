//! The instance, the device and its counters: that the handles cross threads, that an object's
//! handle is two words, and, under a device cfg, that every device of the cfg's kind opens,
//! presents on the queue its family offers, places its blocks and the ring's chunks at multiples
//! of 16, is torn down with its gauges at zero, and enables the consumer's extensions and features
//! it offers; and that it is made with one queue, which it gets once and presents and submits on,
//! however many queues its family offers.

use crate::device::replay_gap;
use crate::floor::DriverBug;
use crate::{
    BlockId, BlockInfo, BlockMappings, Buffer, CommandBuffer, CommandBufferError,
    CommandBufferStatus, CommandQueue, ConsumerFeature, Counters, Device, DeviceExtension,
    DeviceOptions, Event, Gauges, Instance, Metrics, PhysicalDevice, ReplayGap, SharedEvent,
};

#[test]
fn the_handles_cross_threads() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Instance>();
    send_sync::<PhysicalDevice>();
    send_sync::<Device>();
    send_sync::<DeviceOptions>();
    send_sync::<DeviceExtension>();
    send_sync::<ConsumerFeature>();
    send_sync::<Counters>();
    send_sync::<BlockId>();
    send_sync::<BlockInfo>();
    send_sync::<Buffer>();
    send_sync::<std::sync::Arc<dyn BlockMappings>>();
    send_sync::<CommandQueue>();
    send_sync::<CommandBuffer>();
    send_sync::<CommandBufferStatus>();
    send_sync::<CommandBufferError>();
    send_sync::<Event>();
    send_sync::<SharedEvent>();
}

/// Each thread of the runtime's that may enter a driver's compiler has `COMPILE_STACK`: the helper
/// that makes a render state's other form, the one thread `render.rs` starts, and in `device.rs`
/// the threads that run the consumer's handlers and listeners, which may make a pipeline state. The
/// sources are read, as no call answers a running thread's stack on every OS.
#[test]
fn the_threads_that_may_compile_have_the_compile_stack() {
    let render = include_str!("../render.rs");
    let device = include_str!("../device.rs");
    let helper = (render.split_once("thread::Builder::new()"))
        .and_then(|(_, rest)| rest.split_once("spawn_scoped"))
        .expect("the helper's start");
    assert!(helper
        .0
        .contains(".stack_size(crate::device::COMPILE_STACK)"));
    assert!(!helper.1.contains("thread::Builder::new()"), "one thread");
    let handlers = (device.split_once("fn spawn(name"))
        .and_then(|(_, rest)| rest.split_once("start(builder"))
        .expect("a runtime thread's start");
    assert!(handlers
        .0
        .contains("let hands_on = role == Role::Submit || role.completes();"));
    assert!(handlers.0.contains("if hands_on {"));
    assert!(handlers.0.contains("stack_size(COMPILE_STACK)"));
}

/// A buffer's, a texture's and a sampler state's handle is two words, the object and the device,
/// as an event's and a queue's are: what a command buffer keeps of them is the object alone.
#[test]
fn an_object_handle_is_the_object_and_the_device() {
    use crate::{SamplerState, Texture};
    let two = 2 * std::mem::size_of::<usize>();
    assert_eq!(std::mem::size_of::<Buffer>(), two);
    assert_eq!(std::mem::size_of::<Texture>(), two);
    assert_eq!(std::mem::size_of::<SamplerState>(), two);
    assert_eq!(std::mem::size_of::<Event>(), two);
    assert_eq!(std::mem::size_of::<CommandQueue>(), two);
}

#[test]
fn new_counters_read_zero_from_every_clone() {
    let counters = Counters::new();
    let clone = counters.clone();
    drop(counters);
    assert_eq!(clone.metrics(), Metrics::default());
    assert_eq!(clone.gauges(), Gauges::default());
}

/// Device creation enables `bufferDeviceAddressCaptureReplay` where the device reports it and its
/// driver is not one of the driver-bug row `DriverBug::CaptureReplay`, and nowhere else; and a
/// device without it says which of the two it is.
#[test]
fn capture_replay_takes_the_reported_feature_and_no_driver_of_its_row() {
    let answer = |reported: bool, bugs: &[DriverBug]| {
        let mut device = super::floor::at_the_floor();
        let feature = &mut device.features.vulkan12;
        feature.buffer_device_address_capture_replay = reported.into();
        device.driver_bugs = bugs.to_vec();
        let capabilities = crate::floor::decide(&device).unwrap_or_else(|below| panic!("{below}"));
        let enabled = (capabilities.features.vulkan12).buffer_device_address_capture_replay;
        assert_eq!(
            enabled == ash::vk::TRUE,
            capabilities.buffer_device_address_capture_replay,
            "the feature enabled where the capability holds"
        );
        capabilities.buffer_device_address_capture_replay
    };
    let row = [DriverBug::CaptureReplay];
    assert!(answer(true, &[]), "reported, by a driver of no row");
    assert!(answer(true, &[DriverBug::LinearPlanePitch]), "another row");
    assert!(!answer(true, &row), "reported, by a driver of the row");
    assert!(!answer(false, &[]), "not reported");
    assert_eq!(replay_gap(&row), ReplayGap::DriverBug);
    assert_eq!(replay_gap(&[]), ReplayGap::Feature);
}

/// Every device of the cfg's kind the loader lists opens (CPU devices under `m2v_cpu_icd`, the
/// others under `m2v_gpu`; the legs pick one with `VK_DRIVER_FILES` and `MESA_VK_DEVICE_SELECT`).
/// Its queue family does graphics and compute, its memory types have the flags the floor asks of
/// each, and a block of each class and the ring's nil buffer and zero range lie at multiples of 16
/// in the device address space; the presenting queue is the runtime's own, the family's first,
/// however many queues the family offers, and it runs a submission from another thread. Dropped
/// before its instance or after, the device is torn down with every gauge at zero.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_of_the_cfgs_kind_opens_presents_and_tears_down_to_zero() {
    use crate::floor::{PRIVATE_MEMORY, RING_MEMORY, SHARED_MEMORY};
    use ash::vk;

    // The instance's handle drops before what it made: its watch checks the log after them.
    let (instance, watch) = crate::tests::validation::instance(&[]).split();
    let physicals = instance.physical_devices().expect("the physical devices");
    let mut opened = Vec::new();
    for physical in &physicals {
        let (_, vk_instance) = instance.raw();
        // SAFETY: `physical` is one of `instance`'s.
        let properties = unsafe { vk_instance.get_physical_device_properties(physical.raw()) };
        let cpu = properties.device_type == vk::PhysicalDeviceType::CPU;
        if cpu != cfg!(m2v_cpu_icd) {
            continue;
        }
        opened.push(physical.clone());
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let counters = device.counters();

        let raw = device.raw();
        assert_eq!(raw.physical_device, physical.raw());
        // SAFETY: as above.
        let families =
            unsafe { vk_instance.get_physical_device_queue_family_properties(physical.raw()) };
        let family = families[raw.queue_family_index as usize];
        assert!(
            family
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
            "{name}: family {} has flags {:#x}",
            raw.queue_family_index,
            family.queue_flags.as_raw()
        );
        // How many queues the family offers, for the leg's log: the presenting queue is the
        // family's first wherever it offers one or more.
        println!(
            "{name}: queue family {} offers {} queues",
            raw.queue_family_index, family.queue_count
        );
        // SAFETY: the device was made with this family's first queue.
        let expected = unsafe { raw.device.get_device_queue(raw.queue_family_index, 0) };
        // The memory types are the device's, with the flags the floor asks of each.
        let memory_types = device.memory_types();
        // SAFETY: as above.
        let memory = unsafe { vk_instance.get_physical_device_memory_properties(physical.raw()) };
        for (index, flags) in [
            (memory_types.private, PRIVATE_MEMORY),
            (memory_types.shared, SHARED_MEMORY),
            (memory_types.ring, RING_MEMORY),
        ] {
            let kind = memory.memory_types_as_slice()[index as usize];
            assert!(
                kind.property_flags.contains(flags),
                "{name}: memory type {index} has flags {:#x}, not {:#x}",
                kind.property_flags.as_raw(),
                flags.as_raw()
            );
        }
        // Shared storage takes a host-coherent cached type where the device has one, as the
        // rule before the flushes did (the first host-visible, host-coherent, host-cached type
        // a buffer can use): every lab card has one, so its index is the one it was. Each type
        // is printed, for the leg's log.
        let types = memory.memory_types_as_slice();
        for (index, kind) in types.iter().enumerate() {
            println!(
                "{name}: memory type {index}: {}",
                crate::floor::flag_names(kind.property_flags)
            );
        }
        let coherent = SHARED_MEMORY | vk::MemoryPropertyFlags::HOST_COHERENT;
        if types
            .iter()
            .any(|kind| kind.property_flags.contains(coherent))
        {
            let kind = types[memory_types.shared as usize];
            assert!(
                kind.property_flags.contains(coherent),
                "{name}: Shared memory type {} is not host-coherent, and the device has one that is",
                memory_types.shared
            );
        }
        println!("{name}: memory types chosen {memory_types:?}");
        // The buffers' alignment, a power of two (Vulkan's memory requirements), printed for the
        // leg's log.
        let alignment = device.buffer_alignment();
        assert!(
            alignment.is_power_of_two(),
            "{name}: buffer alignment {alignment}"
        );
        println!("{name}: buffer alignment {alignment}");
        // Vulkan places a buffer's address at a multiple of the largest of its memory
        // requirements' alignment and its usages' offset alignments (`vkGetBufferDeviceAddress`),
        // which may be below 16. The ring starts its chunks on 16 wherever that is
        // (`crate::ring::chunk_starts`); a block's buffers take its allocation's address, where
        // Metal's offset rule (a device buffer's offset aligned to its type, up to 16) asks a base
        // at a multiple of 16. Every device the tests open places a block of each class, and the
        // ring's nil buffer and zero range, at one.
        let limits = &properties.limits;
        let promised = [
            alignment,
            limits.min_storage_buffer_offset_alignment,
            limits.min_uniform_buffer_offset_alignment,
            limits.min_texel_buffer_offset_alignment,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        println!("{name}: buffer addresses at a multiple of {promised}, as Vulkan promises");
        for class in [crate::MemoryClass::Private, crate::MemoryClass::Shared] {
            let block = (device.take_block(class, 64 << 10))
                .unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, 16, None))
                .unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"));
            let address = buffer.gpu_address();
            assert_eq!(address % 16, 0, "{name}: a {class:?} block at {address:#x}");
        }
        let core = device.core();
        for (what, address) in [("nil", core.ring.nil(core)), ("zero", core.ring.zero(core))] {
            let address =
                address.unwrap_or_else(|error| panic!("{name}: the ring's {what}: {error}"));
            assert_eq!(address % 16, 0, "{name}: the ring's {what} at {address:#x}");
        }
        assert_eq!(
            device.has_unified_memory(),
            matches!(
                properties.device_type,
                vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
            )
        );
        // The driver's answer where the device lists the extension that asks it, and none where
        // not. Lavapipe, the one CPU device, answers its tile.
        let granularity = device.render_area_granularity();
        println!("{name}: render area granularity {granularity:?}");
        let asked = (device.extensions().iter())
            .any(|listed| listed.as_c_str() == ash::khr::maintenance5::NAME);
        assert_eq!(granularity.is_some(), asked, "{name}: {granularity:?}");
        assert!(
            granularity.is_none_or(|[width, height]| width > 0 && height > 0),
            "{name}: {granularity:?}"
        );
        if cpu {
            assert_eq!(granularity, Some([64, 64]), "{name}");
        }

        // The presenting queue runs a submission, from a thread other than the device's maker.
        let presenting = device.clone();
        let submitted = std::thread::spawn(move || {
            let raw = presenting.raw();
            // SAFETY: the device is live; the fence is destroyed below.
            let fence = unsafe {
                raw.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .expect("a fence");
            let queue = presenting.with_present_queue(|queue| {
                // SAFETY: the queue is held for the call; an empty batch signals the fence.
                unsafe { raw.device.queue_submit2(queue, &[], fence) }.expect("an empty submit");
                queue
            });
            // SAFETY: the fence was submitted; it is not in use once waited for.
            unsafe {
                raw.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .expect("the fence signals");
                raw.device.destroy_fence(fence, None);
            }
            queue
        })
        .join()
        .expect("the presenting thread");
        assert_eq!(
            submitted, expected,
            "{name}: the presenting queue is the runtime's, the family's first of {}",
            family.queue_count
        );
        // Set 1's two default samplers, and nothing else.
        assert_eq!(counters.gauges().device_samplers, 2, "{name}");

        drop(device);
        let gauges = counters.gauges();
        for (kind, value) in [
            ("buffers", gauges.buffers),
            ("textures", gauges.textures),
            ("samplers", gauges.samplers),
            ("pipelines", gauges.pipelines),
            ("libraries", gauges.libraries),
            ("command_buffers", gauges.command_buffers),
            ("descriptor_slots", gauges.descriptor_slots),
            ("blocks", gauges.blocks),
            ("events", gauges.events),
            ("device_samplers", gauges.device_samplers),
            ("lod_clamp_variants", gauges.lod_clamp_variants),
            ("level_elements", gauges.level_elements),
            ("kernel_variants", gauges.kernel_variants),
        ] {
            println!(
                "M2V-MATRIX gauge {}/{kind}@drop {value}",
                crate::tests::labels::Label::DeviceTeardown
            );
        }
        assert_eq!(gauges, Gauges::default(), "{name}: gauges after teardown");
        println!(
            "device: {name} opened; presenting on the runtime's queue, the first of {} in its \
             family; memory types {:?}; unified memory {}",
            family.queue_count,
            memory_types,
            properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
                || properties.device_type == vk::PhysicalDeviceType::CPU
        );
    }
    assert!(
        !opened.is_empty(),
        "the loader lists no device of this cfg's kind"
    );
    // A physical device holds its instance, and a device holds both: with the instance's handle
    // and the physical devices dropped first, the device still opens and is torn down last.
    let physical = opened[0].clone();
    drop((instance, physicals, opened));
    let device = Device::new(&physical, DeviceOptions::default())
        .expect("a device after the instance's handle dropped");
    drop(physical);
    drop(device);
    drop(watch);
}

/// The view the one-queue tests open each device through (`DeviceOptions::queue_families`): each
/// queue family offers at least 16 queues, as the first family of an RTX 2080 under NVIDIA's
/// driver does. The device's making reads its family so, while the Vulkan device is the same: a
/// making that took a second queue where the family offers one would take it on every device under
/// the view, lavapipe, whose family offers one, included.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
fn sixteen_queues_a_family() -> DeviceOptions {
    fn view(families: &mut [ash::vk::QueueFamilyProperties]) {
        for family in families {
            family.queue_count = family.queue_count.max(16);
        }
    }
    DeviceOptions {
        queue_families: Some(view),
        ..DeviceOptions::default()
    }
}

/// Every device of the cfg's kind is made with one queue, however many its family offers: opened
/// through a view in which its family offers 16 ([`sixteen_queues_a_family`]), the create info it
/// was made with names one queue create info, of the device's family, with a queue count of 1 and
/// no flags (`crate::tests::layouts::queues_asked`). Presenting on a second queue of the family
/// lost the device on GTX 10-series cards (the crate's README, "Presenting").
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_is_made_with_one_queue_however_many_its_family_offers() {
    use crate::tests::command::on_device::each_device_with;
    use crate::tests::labels::Label;
    use crate::tests::layouts::{queues_asked, QueueAsked, Recording};
    let _recording = Recording::start();
    each_device_with(
        Label::OneQueueMade,
        sixteen_queues_a_family,
        |name, _, device| {
            let raw = device.raw();
            // SAFETY: the physical device is the instance's.
            let families = unsafe {
                (raw.instance).get_physical_device_queue_family_properties(raw.physical_device)
            };
            let own = families[raw.queue_family_index as usize].queue_count;
            let offered = own.max(16);
            let asked = queues_asked(raw.device.handle())
                .unwrap_or_else(|| panic!("{name}: the device was made while recording"));
            let family = raw.queue_family_index;
            println!("{name}: queue family {family} offers {own} queues, {offered} under the view");
            println!("{name}: the device was made with {asked:?}");
            let one = QueueAsked {
                family,
                count: 1,
                flags: 0,
            };
            assert_eq!(asked, [one], "{name}: one queue, of the {offered} offered");
        },
    );
}

/// Every device of the cfg's kind gets its one queue once, and presents and submits on it, opened
/// through a view in which its family offers 16 queues ([`sixteen_queues_a_family`]): its making
/// calls `vkGetDeviceQueue` once, for the first queue of its family, and `vkGetDeviceQueue2` never
/// (`crate::tests::layouts::queues_gotten`); `Device::with_present_queue` hands that queue; and
/// every `vkQueueSubmit2` call of the device, a command buffer's fill among them, names that queue
/// and no other (`crate::tests::layouts::submitted_on`).
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_gets_one_queue_and_presents_and_submits_on_it() {
    use crate::tests::command::on_device::{each_device_with, fill, finished, word, Arena};
    use crate::tests::labels::Label;
    use crate::tests::layouts::{queues_gotten, submitted_on, Recording};
    let _recording = Recording::start();
    each_device_with(
        Label::OneQueueUsed,
        sixteen_queues_a_family,
        |name, _, device| {
            let raw = device.raw();
            let handle = raw.device.handle();
            // Read before the test gets a queue of its own.
            let gotten = queues_gotten(handle);
            println!("{name}: the device's making got {gotten:?}");
            assert_eq!(
                gotten.len(),
                1,
                "{name}: the device's making gets one queue: {gotten:?}"
            );
            let queue = gotten[0].queue;
            assert_eq!(
                (gotten[0].family, gotten[0].index, gotten[0].flags),
                (raw.queue_family_index, 0, 0),
                "{name}: the queue the device gets is its family's first"
            );
            let presenting = device.with_present_queue(|presenting| presenting);
            assert_eq!(
                presenting, queue,
                "{name}: the presenting queue is the queue the device got"
            );
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let command_queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = command_queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &buffer, 7);
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(word(&buffer), 7, "{name}: the fill");
            assert_eq!(
                submitted_on(handle),
                [queue],
                "{name}: every vkQueueSubmit2 call of the device names its one queue"
            );
            assert_eq!(
                queues_gotten(handle),
                gotten,
                "{name}: the device gets no queue after its making"
            );
        },
    );
}

/// A device that places the pool's allocations off a multiple of 16 (4 bytes past the address
/// Vulkan gives, the test answer `DeviceOptions::placed_past`, as a device whose buffers'
/// memory requirements and offset alignments are all 4 may) hands out no block there, of either
/// class: a take is refused with [`crate::Limit::AllocationAddress`], naming the class and the
/// address, and its allocation is freed, so no block is left once the device is torn down.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_hands_out_no_block_at_an_address_off_16() {
    use crate::tests::command::on_device::each_device_with;
    use crate::tests::labels::Label;
    use crate::{Error, Limit, MemoryClass};
    let placed_off = || DeviceOptions {
        placed_past: 4,
        ..DeviceOptions::default()
    };
    each_device_with(Label::PlacedOff16, placed_off, |name, _, device| {
        for class in [MemoryClass::Private, MemoryClass::Shared] {
            match device.take_block(class, 64 << 10) {
                Ok(block) => {
                    let buffer = (device.new_buffer(block.id, 0, 16, None))
                        .unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"));
                    panic!(
                        "{name}: a {class:?} block handed out at {:#x}",
                        buffer.gpu_address()
                    );
                }
                Err(Error::Limit(Limit::AllocationAddress {
                    class: refused,
                    address,
                })) => {
                    assert_eq!(refused, class, "{name}");
                    assert_eq!(address % 16, 4, "{name}: {class:?} at {address:#x}");
                    println!("{name}: a {class:?} block at {address:#x} refused");
                }
                Err(other) => panic!("{name}: {class:?}: {other}"),
            }
        }
        let counters = device.counters();
        drop(device);
        assert_eq!(counters.gauges().blocks, 0, "{name}: blocks after teardown");
    });
}

/// A device torn down while its cache directory's removal thread runs waits for it: opened on a
/// directory with two dead generations, its removal paused 200 ms (the test seam
/// `cache::REMOVAL_PAUSE`), and dropped at once, the device's every gauge reads zero,
/// `Gauges::threads` among them, and the dead generations are gone.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_joins_its_cache_directory_s_removal_at_teardown() {
    use crate::cache::{Store, Versions, REMOVAL_PAUSE};
    use std::sync::atomic::Ordering::Relaxed;

    REMOVAL_PAUSE.store(200, Relaxed);
    use crate::tests::devices_of_the_cfgs_kind;

    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    for (name, physical) in &devices {
        let dir = std::env::temp_dir().join(format!("m2v-rt-removal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Generations 1 to 4 made through a store of its own, 4 young; then 1 and 2, dead, refilled
        // as a run cut short in their removal leaves them.
        let store = Store::open(dir.clone(), 1000, Counters::new(), Versions::BUILT);
        for n in 0..16_u32 {
            assert!(store.put(&format!("translations/{n:064x}"), &[1; 100]));
        }
        store.settle();
        drop(store);
        for number in [1, 2] {
            let generation = dir.join(format!("g{number}"));
            std::fs::create_dir_all(&generation).expect("the generation");
            for n in 0..100 {
                std::fs::write(generation.join(format!("dead{n:04}")), [0; 10]).expect("a file");
            }
        }
        let options = DeviceOptions {
            pipeline_cache_dir: Some(dir.clone()),
            ..DeviceOptions::default()
        };
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        let counters = device.counters();
        drop(device);
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: gauges after teardown"
        );
        assert!(
            !dir.join("g1").exists() && !dir.join("g2").exists(),
            "{name}: the dead generations removed by the teardown's end"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The consumer's extensions: the instance and every device of the cfg's kind enable each one they
/// offer, once, after the floor's (and the instance's after the portability listing, where the
/// loader offers it), and pass over the rest; with the tests' own driver, each one the loader or
/// that driver offers, then direct driver loading. `VK_EXT_swapchain_maintenance1` goes
/// with its feature structure, and only where the instance has its dependency. A device's floor
/// extensions include the clock calibration extension its own listing and time-domain query
/// qualify, before the consumer's.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_of_the_cfgs_kind_enables_the_consumers_extensions_it_offers() {
    use crate::floor;
    use crate::tests::devices_of_the_cfgs_kind;
    use ash::vk;
    use std::ffi::CStr;

    let missing: &CStr = c"VK_M2V_no_such_extension";
    let surface = [
        ash::khr::get_surface_capabilities2::NAME,
        ash::ext::surface_maintenance1::NAME,
    ];
    let instance = crate::tests::validation::instance(&[
        surface[0],
        missing,
        surface[1],
        floor::INSTANCE_EXTENSIONS[0],
        surface[0],
    ]);
    let (entry, vk_instance) = instance.raw();
    // SAFETY: the loader is loaded.
    let mut offered = unsafe { entry.enumerate_instance_extension_properties(None) }
        .expect("the instance extensions");
    // Where the tests give the loader a driver of their own, its extensions count too: the
    // loader does not ask such a driver for them.
    let direct = crate::tests::validation::direct_driver();
    if let Some(driver) = direct {
        // SAFETY: the driver's library stays loaded for the process.
        let own = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: driver,
            })
        };
        // SAFETY: the driver is loaded.
        offered.extend(
            unsafe { own.enumerate_instance_extension_properties(None) }
                .expect("the driver's instance extensions"),
        );
    }
    let offers = |name: &CStr| {
        offered
            .iter()
            .any(|properties| properties.extension_name_as_c_str() == Ok(name))
    };
    let mut expected: Vec<&CStr> = floor::INSTANCE_EXTENSIONS.to_vec();
    expected.extend(
        (floor::OPTIONAL_INSTANCE_EXTENSIONS.iter())
            .chain(&surface)
            .copied()
            .filter(|&name| offers(name)),
    );
    if direct.is_some() {
        expected.push(ash::lunarg::direct_driver_loading::NAME);
    }
    let enabled: Vec<&CStr> = instance.extensions().iter().map(|n| n.as_c_str()).collect();
    assert_eq!(enabled, expected, "the instance's extensions");
    let maintenance = enabled.contains(&ash::ext::surface_maintenance1::NAME);

    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(
        !devices.is_empty(),
        "the loader lists no device of this cfg's kind"
    );
    for (name, physical) in &devices {
        // SAFETY: `physical` is one of `instance`'s.
        let listed = unsafe { vk_instance.enumerate_device_extension_properties(physical.raw()) }
            .expect("the device extensions");
        let lists = |name: &CStr| {
            listed
                .iter()
                .any(|properties| properties.extension_name_as_c_str() == Ok(name))
        };
        let mut answer = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut answer)
            .push_next(&mut vulkan11);
        // SAFETY: as above; `answer` and `vulkan11` live through the call.
        unsafe { vk_instance.get_physical_device_features2(physical.raw(), &mut features) };
        let ycbcr = vulkan11.sampler_ycbcr_conversion == vk::TRUE;
        let swapchain = ash::ext::swapchain_maintenance1::NAME;
        let offered = lists(swapchain) && answer.swapchain_maintenance1 == vk::TRUE;
        // The border swizzle's structure is read only from a device that lists its extension.
        let border = ash::ext::border_color_swizzle::NAME;
        let mut swizzles = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        if lists(border) {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut swizzles);
            // SAFETY: as above; `swizzles` lives through the call.
            unsafe { vk_instance.get_physical_device_features2(physical.raw(), &mut features) };
        }
        let from_image = swizzles.border_color_swizzle_from_image == vk::TRUE;
        // So is the barycentric one.
        let mut weights = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        if lists(ash::khr::fragment_shader_barycentric::NAME) {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut weights);
            // SAFETY: as above; `weights` lives through the call.
            unsafe { vk_instance.get_physical_device_features2(physical.raw(), &mut features) };
        }
        let barycentric = weights.fragment_shader_barycentric == vk::TRUE;
        // So is the mesh stages' one, beside the core feature they take.
        let mut stages = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut features = vk::PhysicalDeviceFeatures2::default();
        if lists(ash::ext::mesh_shader::NAME) {
            features = features.push_next(&mut stages);
        }
        // SAFETY: as above; `stages` lives through the call.
        unsafe { vk_instance.get_physical_device_features2(physical.raw(), &mut features) };
        let multi_draw = features.features.multi_draw_indirect == vk::TRUE;
        let mesh = stages.task_shader == vk::TRUE && stages.mesh_shader == vk::TRUE && multi_draw;
        // So is unified image layouts' one.
        let mut layouts = floor::UnifiedImageLayoutsFeatures::default();
        if (floor::UNIFIED_LAYOUT_EXTENSIONS.iter()).all(|&name| lists(name)) {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut layouts);
            // SAFETY: as above; `layouts` lives through the call.
            unsafe { vk_instance.get_physical_device_features2(physical.raw(), &mut features) };
        }
        let unified = layouts.unified_image_layouts == vk::TRUE;

        let mut asked = vec![
            DeviceExtension::new(missing),
            DeviceExtension::new(floor::DEVICE_EXTENSIONS[0]),
        ];
        if maintenance {
            asked.push(DeviceExtension::with_features(
                swapchain,
                vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
                    .swapchain_maintenance1(true),
                |answer| answer.swapchain_maintenance1 == vk::TRUE,
            ));
        }
        let options = DeviceOptions {
            extensions: asked,
            features: vec![
                ConsumerFeature::SamplerYcbcrConversion,
                ConsumerFeature::SamplerYcbcrConversion,
            ],
            ..DeviceOptions::default()
        };
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut expected: Vec<&CStr> = floor::DEVICE_EXTENSIONS.to_vec();
        expected.extend(
            floor::OPTIONAL_EXTENSIONS
                .iter()
                .copied()
                .filter(|&name| lists(name)),
        );
        // The attachment reads' extensions, where device creation took them.
        if device.core().capabilities.feedback_loop {
            expected.extend(floor::ATTACHMENT_READ_EXTENSIONS);
        }
        if device.core().capabilities.raster_order {
            expected.extend(floor::RASTER_ORDER_EXTENSIONS);
        }
        // The border swizzle's, where the device reports it from the image.
        if from_image {
            expected.extend(floor::BORDER_SWIZZLE_EXTENSIONS);
        }
        // The barycentric one, where the device reports its feature.
        if barycentric {
            expected.extend(floor::BARYCENTRIC_EXTENSIONS);
        }
        // The indirect commands' one, where device creation took it.
        if (device.core().indirect.as_ref()).is_some_and(|indirect| !indirect.reads_records()) {
            expected.extend(floor::INDIRECT_COMMANDS);
        }
        // The mesh stages' one, where the device reports all three of their features.
        if mesh {
            expected.extend(floor::MESH_EXTENSIONS);
        }
        // Unified image layouts', where the device reports its feature.
        if unified {
            expected.extend(floor::UNIFIED_LAYOUT_EXTENSIONS);
        }
        // The pipeline libraries' pair, where device creation took it.
        if device.core().capabilities.pipeline_libraries {
            expected.extend(floor::PIPELINE_LIBRARY_EXTENSIONS);
        }
        // The clock calibration's: the first of the floor's calibration extensions the device
        // lists whose time domains, by that extension's own query, hold both of the floor's.
        let calibrates = |extension: &CStr| {
            // SAFETY: `physical` is one of `instance`'s, and it lists `extension`, so the loader
            // resolves the extension's query.
            let domains = unsafe {
                match extension == ash::khr::calibrated_timestamps::NAME {
                    true => ash::khr::calibrated_timestamps::Instance::new(entry, vk_instance)
                        .get_physical_device_calibrateable_time_domains(physical.raw()),
                    false => ash::ext::calibrated_timestamps::Instance::new(entry, vk_instance)
                        .get_physical_device_calibrateable_time_domains(physical.raw()),
                }
            }
            .unwrap_or_default();
            (floor::TIME_DOMAINS.iter()).all(|domain| domains.contains(domain))
        };
        expected.extend(
            (floor::CALIBRATED_TIMESTAMP_EXTENSIONS.into_iter())
                .find(|&extension| lists(extension) && calibrates(extension)),
        );
        if maintenance && offered {
            expected.push(swapchain);
        }
        let enabled: Vec<&CStr> = device.extensions().iter().map(|n| n.as_c_str()).collect();
        assert_eq!(enabled, expected, "{name}: the device's extensions");
        println!("extensions: {name}: {enabled:?}");
        // The consumer's feature, asked twice, is enabled once where the device reports it.
        let granted: &[ConsumerFeature] = if ycbcr {
            &[ConsumerFeature::SamplerYcbcrConversion]
        } else {
            &[]
        };
        assert_eq!(device.features(), granted, "{name}: the device's features");
        println!("features: {name}: {:?}", device.features());
    }
}

/// The translator's profile on every device of the cfg's kind holds only what device creation
/// enabled: the floor's `robustImageAccess`, `robustImageAccess2` and `nullDescriptor`, whatever the
/// device reports.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_of_the_cfgs_kind_gives_the_translator_only_what_it_enables() {
    use crate::tests::devices_of_the_cfgs_kind;
    use metal2vulkan::device::VkFeature;

    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(
        !devices.is_empty(),
        "the loader lists no device of this cfg's kind"
    );
    for (name, physical) in &devices {
        let device = Device::new(physical, DeviceOptions::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let profile = device.core().translator.profile();
        let enabled = &profile.enabled().features;
        for on in [
            VkFeature::RobustImageAccess,
            VkFeature::RobustImageAccess2,
            VkFeature::NullDescriptor,
        ] {
            assert!(enabled.contains(&on), "{name}: {on:?}");
        }
        // An image read out of range is the device's; a texel buffer's is still the shader's.
        assert!(profile.device_reads_texels(false), "{name}: image reads");
        assert!(!profile.device_reads_texels(true), "{name}: texel buffers");
        println!(
            "profile: {name}: robustImageAccess, robustImageAccess2 and nullDescriptor enabled"
        );
    }
}
