//! The calls with which the Vulkan loader loads and unloads a driver, the listing of the instance
//! extensions, `vkCreateInstance` and `vkDestroyInstance`, run one at a time in the process, whatever
//! threads make and drop instances (`crate::instance`). The loader opens every installed driver at
//! each listing and at each creation, so a start creates its instance first, and lists the
//! extensions, in one call, only where the loader refuses one; the physical devices are listed in one
//! call too. The loader here is the test's own: functions that count the calls inside them, lists
//! longer than the buffer they are given, and one that offers what a test says. So the tests need no
//! Vulkan loader and no device.

use crate::instance::{listed, Instance};
use crate::Error;
use ash::vk;
use ash::vk::Handle;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Barrier;
use std::time::Duration;

/// The threads, each making and dropping an instance of its own at once.
const THREADS: usize = 4;
/// The floor's instance extension, and the optional one.
const SURFACE: &CStr = ash::khr::surface::NAME;
const PORTABILITY: &CStr = ash::khr::portability_enumeration::NAME;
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

/// The extensions the creation of `info` names.
///
/// # Safety
///
/// `info` is a creation's, which lives through the call.
unsafe fn named(info: *const vk::InstanceCreateInfo<'_>) -> Vec<CString> {
    // SAFETY: by the caller, the names are as many strings as the count says.
    unsafe {
        let info = &*info;
        (0..info.enabled_extension_count as usize)
            .map(|at| CStr::from_ptr(*info.pp_enabled_extension_names.add(at)).to_owned())
            .collect()
    }
}

/// Refuses each extension but the floor's, as this loader's list is empty.
unsafe extern "system" fn create(
    info: *const vk::InstanceCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    instance: *mut vk::Instance,
) -> vk::Result {
    called(1);
    // SAFETY: the creation's information is the caller's.
    if unsafe { named(info) } != [SURFACE.to_owned()] {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }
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
/// creation or destruction at the same time, and each start, whose first creation the loader refuses
/// an extension, lists the extensions once and creates once more, and lists the physical devices once.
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
        calls,
        [THREADS, 2 * THREADS, THREADS, THREADS],
        "the listings of extensions, the creations, the destructions and the listings of devices"
    );
    assert_eq!(
        MOST.load(SeqCst),
        1,
        "calls inside the loader at the same time"
    );
}

/// One call of the loader that offers what a test says ([`Offers`]).
#[derive(Clone, Debug, PartialEq)]
enum Call {
    List,
    /// The extensions named, and whether portability devices are asked for.
    Create(Vec<CString>, bool),
}

/// The extensions this thread's loader offers, what else its creation answers, and its calls.
struct Offers {
    offered: Vec<CString>,
    answer: vk::Result,
    calls: Vec<Call>,
}

thread_local! {
    static OFFERS: RefCell<Offers> = const {
        RefCell::new(Offers {
            offered: Vec::new(),
            answer: vk::Result::SUCCESS,
            calls: Vec::new(),
        })
    };
}

unsafe extern "system" fn offered_list(
    _layer: *const c_char,
    count: *mut u32,
    properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    OFFERS.with_borrow_mut(|offers| {
        offers.calls.push(Call::List);
        // SAFETY: the count and the buffer are the caller's, whose first buffer holds more entries
        // than a test offers.
        unsafe {
            assert!(!properties.is_null() && *count as usize >= offers.offered.len());
            for (at, name) in offers.offered.iter().enumerate() {
                let mut entry = vk::ExtensionProperties::default();
                for (to, &byte) in entry.extension_name.iter_mut().zip(name.to_bytes()) {
                    *to = byte as c_char;
                }
                properties.add(at).write(entry);
            }
            *count = offers.offered.len() as u32;
        }
    });
    vk::Result::SUCCESS
}

unsafe extern "system" fn offered_create(
    info: *const vk::InstanceCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    instance: *mut vk::Instance,
) -> vk::Result {
    // SAFETY: the creation's information is the caller's.
    let (names, flags) = unsafe { (named(info), (*info).flags) };
    OFFERS.with_borrow_mut(|offers| {
        let portability = flags.contains(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        let known = names.iter().all(|name| offers.offered.contains(name));
        offers.calls.push(Call::Create(names, portability));
        match known {
            false => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
            true => {
                // SAFETY: the handle is the caller's. Nothing but this loader reads it.
                unsafe { *instance = vk::Instance::from_raw(1) };
                offers.answer
            }
        }
    })
}

unsafe extern "system" fn offered_destroy(
    _instance: vk::Instance,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
}

unsafe extern "system" fn offered_address(
    _instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: as `address`'s.
    unsafe {
        match CStr::from_ptr(name).to_bytes() {
            b"vkEnumerateInstanceExtensionProperties" => std::mem::transmute::<
                vk::PFN_vkEnumerateInstanceExtensionProperties,
                vk::PFN_vkVoidFunction,
            >(offered_list),
            b"vkCreateInstance" => std::mem::transmute::<
                vk::PFN_vkCreateInstance,
                vk::PFN_vkVoidFunction,
            >(offered_create),
            b"vkDestroyInstance" => std::mem::transmute::<
                vk::PFN_vkDestroyInstance,
                vk::PFN_vkVoidFunction,
            >(offered_destroy),
            _ => None,
        }
    }
}

/// What an instance asked for `extensions` comes to with a loader that offers `offered` and whose
/// creation answers `answer` where it offers each name: the extensions the instance says it enabled,
/// or the error, and the loader's calls.
fn started(
    offered: &[&CStr],
    answer: vk::Result,
    extensions: &[&CStr],
) -> (Result<Vec<CString>, Error>, Vec<Call>) {
    OFFERS.set(Offers {
        offered: owned(offered),
        answer,
        calls: Vec::new(),
    });
    // SAFETY: the function answers for the calls the runtime makes of a loader; it and they live as
    // long as the program.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: offered_address,
        })
    };
    // SAFETY: the loader is this test's, and no driver is given.
    let made = unsafe { Instance::made(entry, extensions, &[]) };
    let enabled = made.map(|instance| instance.extensions().to_vec());
    let calls = OFFERS.with_borrow(|offers| offers.calls.clone());
    (enabled, calls)
}

fn owned(names: &[&CStr]) -> Vec<CString> {
    names.iter().map(|&name| name.to_owned()).collect()
}

/// Two extensions of a consumer's.
const METAL: &CStr = ash::ext::metal_surface::NAME;
const HEADLESS: &CStr = ash::ext::headless_surface::NAME;

/// Where the loader offers every extension, the instance takes one creation and no listing, each
/// name once.
#[test]
fn an_instance_whose_extensions_are_all_offered_lists_none() {
    let offered = [HEADLESS, SURFACE, PORTABILITY, METAL];
    let asked = [METAL, SURFACE, METAL, HEADLESS];
    let (enabled, calls) = started(&offered, vk::Result::SUCCESS, &asked);
    let all = owned(&[SURFACE, PORTABILITY, METAL, HEADLESS]);
    assert_eq!(enabled.expect("the instance"), all);
    assert_eq!(calls, [Call::Create(all, true)]);
}

/// Where the loader refuses an extension, the extensions are listed once and the instance is created
/// again with the offered ones, which are those it says it enabled.
#[test]
fn an_instance_refused_an_extension_is_made_with_the_offered_ones() {
    // The consumer's own is not offered; then the optional one is not, and with it goes the flag.
    for (offered, kept, portability) in [
        (
            [SURFACE, PORTABILITY, METAL],
            [SURFACE, PORTABILITY, METAL],
            true,
        ),
        (
            [SURFACE, METAL, HEADLESS],
            [SURFACE, METAL, HEADLESS],
            false,
        ),
    ] {
        let (enabled, calls) = started(&offered, vk::Result::SUCCESS, &[METAL, HEADLESS]);
        let (all, kept) = (
            owned(&[SURFACE, PORTABILITY, METAL, HEADLESS]),
            owned(&kept),
        );
        assert_eq!(enabled.expect("the instance"), kept);
        assert_eq!(
            calls,
            [
                Call::Create(all, true),
                Call::List,
                Call::Create(kept, portability)
            ]
        );
    }
}

/// Another error of the creation is returned as it is, with no listing and no second creation; and a
/// loader without the floor's extension still refuses the instance.
#[test]
fn an_instance_refused_for_another_reason_is_not_made_again() {
    let offered = [SURFACE, PORTABILITY];
    let refused = vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    let (enabled, calls) = started(&offered, refused, &[]);
    assert!(
        matches!(enabled, Err(Error::Vulkan { result, .. }) if result == refused),
        "{enabled:?}"
    );
    assert_eq!(calls, [Call::Create(owned(&offered), true)]);

    let (enabled, calls) = started(&[PORTABILITY], vk::Result::SUCCESS, &[]);
    let missing = vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    assert!(
        matches!(enabled, Err(Error::Vulkan { result, .. }) if result == missing),
        "{enabled:?}"
    );
    let floor = || Call::Create(owned(&offered), true);
    assert_eq!(calls, [floor(), Call::List, floor()]);
}
