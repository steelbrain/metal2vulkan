//! The calls with which the Vulkan loader loads and unloads a driver, the listing of the instance
//! extensions, `vkCreateInstance` and `vkDestroyInstance`, run one at a time in the process, whatever
//! threads make and drop instances (`crate::instance`). The loader here is the test's own: three
//! functions that count the calls inside them. So the test needs no Vulkan loader and no device.

use crate::instance::Instance;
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
/// listing, the creation and the destruction.
static INSIDE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static CALLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// One call of the loader, the listing (0), the creation (1) or the destruction (2).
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
            _ => None,
        }
    }
}

/// Of several threads that make and drop instances at once, no two are inside the loader's listing,
/// creation or destruction at the same time.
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
                drop(made.expect("an instance of the test's loader"));
            });
        }
    });
    let calls = CALLS.each_ref().map(|calls| calls.load(SeqCst));
    assert!(calls[0] >= THREADS, "the listings: {calls:?}");
    assert_eq!(
        calls[1..],
        [THREADS; 2],
        "the creations and the destructions"
    );
    assert_eq!(
        MOST.load(SeqCst),
        1,
        "calls inside the loader at the same time"
    );
}
