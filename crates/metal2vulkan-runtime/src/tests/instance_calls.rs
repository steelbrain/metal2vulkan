//! The calls with which the Vulkan loader loads and unloads a driver, the listing of the instance
//! extensions, `vkCreateInstance` and `vkDestroyInstance`, run one at a time in the process, whatever
//! threads make and drop instances (`crate::instance`). The loader opens every installed driver at
//! each listing, so a start lists the extensions, and the physical devices, in one call each. The
//! loader here is the test's own: functions that count the calls inside them, and lists longer than
//! the buffer they are given. So the tests need no Vulkan loader and no device.

use crate::instance::{listed, Instance};
use ash::vk;
use ash::vk::Handle;
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Barrier;
use std::time::Duration;

/// The threads, each making and dropping an instance of its own at once.
const THREADS: usize = 4;
/// How long each call of the loader takes.
const CALL: Duration = Duration::from_millis(5);

/// The calls inside the loader now, the most there were at once, and how many there were of the
/// listing, the creation, the destruction and the listing of the physical devices.
static INSIDE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static CALLS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// One call of the loader that loads or unloads drivers: the listing (0), the creation (1) or the
/// destruction (2).
fn called(which: usize) {
    CALLS[which].fetch_add(1, SeqCst);
    MOST.fetch_max(INSIDE.fetch_add(1, SeqCst) + 1, SeqCst);
    std::thread::sleep(CALL);
    INSIDE.fetch_sub(1, SeqCst);
}

unsafe extern "system" fn list(
    _layer: *const c_char,
    count: *mut u32,
    _properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    called(0);
    // SAFETY: the count is the caller's.
    unsafe { *count = 0 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn create(
    _info: *const vk::InstanceCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    instance: *mut vk::Instance,
) -> vk::Result {
    called(1);
    // SAFETY: the handle is the caller's. Nothing but this loader reads it.
    unsafe { *instance = vk::Instance::from_raw(1) };
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy(
    _instance: vk::Instance,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    called(2);
}

/// The physical devices the loader lists, through drivers it holds loaded: that call (3) may run
/// beside another.
const DEVICES: u64 = 3;

unsafe extern "system" fn devices(
    _instance: vk::Instance,
    count: *mut u32,
    devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    CALLS[3].fetch_add(1, SeqCst);
    // SAFETY: the count and the buffer, where there is one, are the caller's, of the count's handles.
    unsafe {
        let room = if devices.is_null() { 0 } else { *count };
        for at in 0..DEVICES.min(u64::from(room)) {
            devices
                .add(at as usize)
                .write(vk::PhysicalDevice::from_raw(at + 1));
        }
        match devices.is_null() || u64::from(room) >= DEVICES {
            true => {
                *count = DEVICES as u32;
                vk::Result::SUCCESS
            }
            false => vk::Result::INCOMPLETE,
        }
    }
}

unsafe extern "system" fn address(
    _instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: the name is a string of the caller's; each function is cast to the type its caller
    // casts it back from.
    unsafe {
        match CStr::from_ptr(name).to_bytes() {
            b"vkEnumerateInstanceExtensionProperties" => std::mem::transmute::<
                vk::PFN_vkEnumerateInstanceExtensionProperties,
                vk::PFN_vkVoidFunction,
            >(list),
            b"vkCreateInstance" => {
                std::mem::transmute::<vk::PFN_vkCreateInstance, vk::PFN_vkVoidFunction>(create)
            }
            b"vkDestroyInstance" => {
                std::mem::transmute::<vk::PFN_vkDestroyInstance, vk::PFN_vkVoidFunction>(destroy)
            }
            b"vkEnumeratePhysicalDevices" => std::mem::transmute::<
                vk::PFN_vkEnumeratePhysicalDevices,
                vk::PFN_vkVoidFunction,
            >(devices),
            _ => None,
        }
    }
}

/// The calls of [`long_list`], whose entries are [`LONG`] in number and named by their place.
static LONG_CALLS: AtomicUsize = AtomicUsize::new(0);
const LONG: usize = 7;

unsafe extern "system" fn long_list(
    _layer: *const c_char,
    count: *mut u32,
    properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    LONG_CALLS.fetch_add(1, SeqCst);
    // SAFETY: the count and the buffer, where there is one, are the caller's, of the count's entries.
    unsafe {
        if properties.is_null() {
            *count = LONG as u32;
            return vk::Result::SUCCESS;
        }
        let written = LONG.min(*count as usize);
        for at in 0..written {
            let mut entry = vk::ExtensionProperties::default();
            entry.extension_name[0] = b'a' as c_char + at as c_char;
            properties.add(at).write(entry);
        }
        *count = written as u32;
        match written == LONG {
            true => vk::Result::SUCCESS,
            false => vk::Result::INCOMPLETE,
        }
    }
}

unsafe extern "system" fn long_address(
    _instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: as `address`'s.
    unsafe {
        match CStr::from_ptr(name).to_bytes() {
            b"vkEnumerateInstanceExtensionProperties" => std::mem::transmute::<
                vk::PFN_vkEnumerateInstanceExtensionProperties,
                vk::PFN_vkVoidFunction,
            >(long_list),
            _ => None,
        }
    }
}

/// A list longer than the buffer comes whole, in its order, through a buffer twice as long at each
/// call; one the buffer just holds takes one call.
#[test]
fn a_list_of_extensions_longer_than_the_buffer_comes_whole() {
    // SAFETY: the function answers for the one call made here and lives as long as the program.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: long_address,
        })
    };
    // Rooms of 2, 4 and 8; of 7; and of 256.
    for (room, calls) in [(2, 3), (LONG, 1), (256, 1)] {
        let before = LONG_CALLS.load(SeqCst);
        // SAFETY: the loader is this test's.
        let names = unsafe { listed(&entry, room) }.expect("the list");
        let names: Vec<_> = names.iter().map(|name| name.to_bytes()).collect();
        assert_eq!(names, [b"a", b"b", b"c", b"d", b"e", b"f", b"g"], "{room}");
        assert_eq!(LONG_CALLS.load(SeqCst) - before, calls, "{room}");
    }
}

/// Of several threads that make and drop instances at once, no two are inside the loader's listing,
/// creation or destruction at the same time, and each start lists the extensions and the physical
/// devices once each.
#[test]
fn instances_are_listed_made_and_destroyed_one_at_a_time() {
    let gate = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                // SAFETY: the function answers for the calls the runtime makes of a loader; it and
                // they live as long as the program.
                let entry = unsafe {
                    ash::Entry::from_static_fn(ash::StaticFn {
                        get_instance_proc_addr: address,
                    })
                };
                gate.wait();
                // SAFETY: the loader is this test's, and no driver is given.
                let made = unsafe { Instance::made(entry, &[], &[]) };
                gate.wait();
                let made = made.expect("an instance of the test's loader");
                let devices = made.physical_devices().expect("the physical devices");
                let raw: Vec<_> = devices.iter().map(|one| one.raw().as_raw()).collect();
                assert_eq!(raw, [1, 2, 3], "the physical devices");
                gate.wait();
                drop((devices, made));
            });
        }
    });
    let calls = CALLS.each_ref().map(|calls| calls.load(SeqCst));
    assert_eq!(
        calls, [THREADS; 4],
        "the listings of extensions, the creations, the destructions and the listings of devices"
    );
    assert_eq!(
        MOST.load(SeqCst),
        1,
        "calls inside the loader at the same time"
    );
}
