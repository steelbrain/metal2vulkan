//! `capture_replay_repro makes [MAKES]`: whether a device makes a buffer and its memory with the
//! capture-replay flags where no address is asked for.
//!
//! A buffer of `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` with no
//! `VkBufferOpaqueCaptureAddressCreateInfo`, or one whose address is 0, asks for no address, and
//! so does memory of `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` with no
//! `VkMemoryOpaqueCaptureAddressAllocateInfo` or an address of 0 (Vulkan 1.4): neither may fail
//! with `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, which names an asked address the device cannot
//! give.
//!
//! Each form of [`Form`] runs in each scene of [`Scene`]: `MAKES` (default 64) buffers of
//! [`LENGTHS`] in turn, device-local and host-visible by turns, each bound to memory of its own,
//! the oldest past [`KEPT`] freed first. Then, for a form with the flags, 16 of them again, each
//! freed and made at once at the addresses the device gave it. It prints a line a form and scene:
//! the makes that failed, and the first one's number, call and answer.
//!
//! On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, each form with the flags
//! failed in all 64 makes, at `vkCreateBuffer`, on a second device beside a live first, of the same
//! instance and of another; and in none on one device or on one made after another was destroyed,
//! where the 16 made again took their addresses. Without the flags none failed.

use ash::vk;
use std::collections::VecDeque;
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIB: u64 = 1 << 20;
const LENGTHS: [u64; 6] = [64 * MIB, MIB, 16 * MIB, 96 * MIB, 1 << 16, 64 * MIB];
const KEPT: usize = 6;
const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// How the buffers and their memory are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    FlagsAndNoStructure,
    FlagsAndAddressesOf0,
    NoFlags,
}

/// The device the buffers are made on.
#[derive(Clone, Copy, Debug)]
enum Scene {
    OneDevice,
    ASecondDeviceBesideTheFirst,
    ADeviceAfterAnotherWasDestroyed,
    ADeviceOfASecondInstance,
}

/// The makes of a run, those that failed, and the first of them.
#[derive(Default)]
struct Tally {
    made: u32,
    failed: u32,
    first: Option<String>,
}

struct Made {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct Gpu {
    device: ash::Device,
    types: [u32; 2],
}

impl Gpu {
    /// A device of `physical` with capture and replay, `None` where it does not report it.
    fn new(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Option<Gpu>> {
        let mut reported = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut reported);
        // SAFETY: `physical` is one of `instance`'s, and the chain lives through the call.
        let memory = unsafe {
            instance.get_physical_device_features2(physical, &mut features);
            instance.get_physical_device_memory_properties(physical)
        };
        if reported.buffer_device_address_capture_replay != vk::TRUE {
            return Ok(None);
        }
        let find = |want: vk::MemoryPropertyFlags| {
            (0u32..)
                .zip(memory.memory_types_as_slice())
                .find(|(_, ty)| ty.property_flags.contains(want))
                .map(|(index, _)| index)
        };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = [
            find(vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?,
            find(host).ok_or("no host-visible type")?,
        ];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let mut twelve = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .buffer_device_address_capture_replay(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut twelve);
        // SAFETY: the infos live through the call, and the device reports the features.
        let device = unsafe { instance.create_device(physical, &info, None)? };
        Ok(Some(Gpu { device, types }))
    }

    /// A buffer of `len` bytes in memory of its own, made as `form` says, at the opaque addresses
    /// `at` (its buffer's and its memory's) where it names some; the call that failed and its
    /// answer otherwise.
    fn make(
        &self,
        form: Form,
        (len, ty): (u64, u32),
        at: Option<(u64, u64)>,
    ) -> std::result::Result<Made, (&'static str, vk::Result)> {
        let device = &self.device;
        let (buffer_at, memory_at) = at.unwrap_or_default();
        let mut buffer_at =
            vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(buffer_at);
        let mut memory_at =
            vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(memory_at);
        let mut info = vk::BufferCreateInfo::default().size(len).usage(USAGE);
        let mut flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
        if form != Form::NoFlags {
            info = info.flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
            flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let chained = at.is_some() || form == Form::FlagsAndAddressesOf0;
        if chained {
            info = info.push_next(&mut buffer_at);
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(flags);
        // SAFETY: the infos live through their calls and are valid for the enabled features; what
        // was made is destroyed where a later call fails.
        unsafe {
            let buffer =
                (device.create_buffer(&info, None)).map_err(|error| ("vkCreateBuffer", error))?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(ty)
                .push_next(&mut flags);
            if chained {
                info = info.push_next(&mut memory_at);
            }
            let memory = device.allocate_memory(&info, None).map_err(|error| {
                device.destroy_buffer(buffer, None);
                ("vkAllocateMemory", error)
            })?;
            let made = Made { buffer, memory };
            if let Err(error) = device.bind_buffer_memory(buffer, memory, 0) {
                self.free(&made);
                return Err(("vkBindBufferMemory", error));
            }
            Ok(made)
        }
    }

    fn free(&self, made: &Made) {
        // SAFETY: no command names either.
        unsafe {
            self.device.destroy_buffer(made.buffer, None);
            self.device.free_memory(made.memory, None);
        }
    }

    /// `made`'s device address, and the opaque addresses of its buffer and its memory.
    fn addresses(&self, made: &Made) -> (u64, (u64, u64)) {
        let of = vk::BufferDeviceAddressInfo::default().buffer(made.buffer);
        let from = vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(made.memory);
        // SAFETY: both were made with the capture-replay flags, and the buffer is bound.
        unsafe {
            (
                self.device.get_buffer_device_address(&of),
                (
                    self.device.get_buffer_opaque_capture_address(&of),
                    self.device.get_device_memory_opaque_capture_address(&from),
                ),
            )
        }
    }

    /// Makes `makes` buffers of `form`, and with the flags 16 of them again at their addresses:
    /// the two tallies.
    fn run(&self, form: Form, makes: u32) -> (Tally, Tally) {
        let (mut tally, mut again) = (Tally::default(), Tally::default());
        let mut kept = VecDeque::new();
        for make in 0..makes {
            let kind = (
                LENGTHS[make as usize % LENGTHS.len()],
                self.types[make as usize % 2],
            );
            if kept.len() == KEPT {
                kept.pop_front().iter().for_each(|old| self.free(old));
            }
            tally.made += 1;
            match self.make(form, kind, None) {
                Ok(made) if form != Form::NoFlags && make % (makes / 16).max(1) == 0 => {
                    let (address, opaque) = self.addresses(&made);
                    self.free(&made);
                    again.made += 1;
                    match self.make(form, kind, Some(opaque)) {
                        Ok(made) => {
                            let at = self.addresses(&made).0;
                            if at != address {
                                again.fail(make, &format!("at {at:#x}, asked at {address:#x}"));
                            }
                            kept.push_back(made);
                        }
                        Err((call, error)) => again.fail(make, &format!("{call} {error:?}")),
                    }
                }
                Ok(made) => kept.push_back(made),
                Err((call, error)) => tally.fail(make, &format!("{call} {error:?}")),
            }
        }
        kept.iter().for_each(|old| self.free(old));
        (tally, again)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything made on it was freed.
        unsafe { self.device.destroy_device(None) };
    }
}

impl Tally {
    fn fail(&mut self, make: u32, why: &str) {
        self.failed += 1;
        (self.first).get_or_insert_with(|| format!(", the first at make {make}: {why}"));
    }

    fn line(&self) -> String {
        let first = self.first.as_deref().unwrap_or_default();
        format!("{} of {} failed{first}", self.failed, self.made)
    }
}

/// Runs every form in every scene and answers whether nothing failed.
pub(crate) fn main(makes: u32) -> Result<bool> {
    // SAFETY: the loader is the system's Vulkan loader, loaded once and kept for the process.
    let entry = unsafe { ash::Entry::load()? };
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let first = |instance: &ash::Instance| -> Result<vk::PhysicalDevice> {
        // SAFETY: `instance` is live.
        let physical = unsafe { instance.enumerate_physical_devices()? };
        Ok(*physical.first().ok_or("no device")?)
    };
    // SAFETY: the create info and what it points to live through the calls; each instance outlives
    // its devices, and both are destroyed at the end, or by the process's end where a call fails.
    let (instance, other) = unsafe {
        (
            entry.create_instance(&info, None)?,
            entry.create_instance(&info, None)?,
        )
    };
    let physical = first(&instance)?;
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: `physical` is `instance`'s, and the chain lives through the call.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    let properties = properties.properties;
    println!(
        "device {} ({:04x}:{:04x}), driver {} {} ({:#x})",
        properties.device_name_as_c_str()?.to_string_lossy(),
        properties.vendor_id,
        properties.device_id,
        driver.driver_name_as_c_str()?.to_string_lossy(),
        driver.driver_info_as_c_str()?.to_string_lossy(),
        properties.driver_version,
    );
    let mut clean = true;
    for form in [
        Form::NoFlags,
        Form::FlagsAndAddressesOf0,
        Form::FlagsAndNoStructure,
    ] {
        for scene in [
            Scene::OneDevice,
            Scene::ASecondDeviceBesideTheFirst,
            Scene::ADeviceAfterAnotherWasDestroyed,
            Scene::ADeviceOfASecondInstance,
        ] {
            let Some(before) = Gpu::new(&instance, physical)? else {
                println!("the device does not report bufferDeviceAddressCaptureReplay");
                return Ok(true);
            };
            // The first device's own buffers, alive beside the second's.
            let kept: Vec<_> = [64 * MIB, MIB]
                .into_iter()
                .flat_map(|len| before.types.map(|ty| before.make(form, (len, ty), None)))
                .flatten()
                .collect();
            let gone = |before: &Gpu| kept.iter().for_each(|made| before.free(made));
            let (tally, again) = match scene {
                Scene::OneDevice => {
                    let run = before.run(form, makes);
                    gone(&before);
                    run
                }
                Scene::ASecondDeviceBesideTheFirst | Scene::ADeviceOfASecondInstance => {
                    let second = match scene {
                        Scene::ADeviceOfASecondInstance => Gpu::new(&other, first(&other)?)?,
                        _ => Gpu::new(&instance, physical)?,
                    };
                    let run = second.ok_or("no second device")?.run(form, makes);
                    gone(&before);
                    run
                }
                Scene::ADeviceAfterAnotherWasDestroyed => {
                    gone(&before);
                    drop(before);
                    let next = Gpu::new(&instance, physical)?.ok_or("no second device")?;
                    next.run(form, makes)
                }
            };
            println!(
                "{form:?}, {scene:?}: {}; at their addresses again {}",
                tally.line(),
                again.line()
            );
            clean &= tally.failed + again.failed == 0;
        }
    }
    // SAFETY: every device of both was destroyed.
    unsafe {
        other.destroy_instance(None);
        instance.destroy_instance(None);
    }
    Ok(clean)
}
