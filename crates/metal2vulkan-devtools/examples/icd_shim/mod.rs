//! What the device tests' driver shims share (`no_feedback_loop_icd`, `no_unified_layouts_icd`,
//! `cached_types_incoherent_icd`, `no_linear_storage_icd` and `gtx_10_icd`): the driver whose library
//! `M2V_SHIM_DRIVER` names, loaded once and never unloaded, and the three entry points the loader
//! takes from a driver, each the driver's own. The example that includes this module defines `shim::wrapped`, which gives the
//! loader, for an entry point the driver offers, the shim's wrapper where the shim changes that
//! entry point, and the driver's otherwise.

use ash::vk;
use std::ffi::{c_char, CStr};
use std::sync::OnceLock;

type Negotiate = unsafe extern "system" fn(*mut u32) -> vk::Result;
type PhysicalProcAddr =
    unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction;

/// The driver's entry points the loader calls.
struct Driver {
    instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    physical_proc_addr: Option<PhysicalProcAddr>,
    negotiate: Option<Negotiate>,
}

/// The driver, loaded once and never unloaded.
fn driver() -> &'static Driver {
    static DRIVER: OnceLock<Driver> = OnceLock::new();
    DRIVER.get_or_init(|| {
        let path = std::env::var_os("M2V_SHIM_DRIVER")
            .expect("M2V_SHIM_DRIVER names the driver's library");
        let path = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()))
            .expect("a path without a NUL");
        // SAFETY: a path; the library's initialisers are the driver's own.
        let library = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        assert!(!library.is_null(), "the driver's library does not load");
        // SAFETY: the library is loaded and stays so; each name is a C string.
        let symbol = |name: &CStr| unsafe { libc::dlsym(library, name.as_ptr()) };
        let instance_proc_addr = symbol(c"vk_icdGetInstanceProcAddr");
        assert!(
            !instance_proc_addr.is_null(),
            "the driver exports no vk_icdGetInstanceProcAddr"
        );
        let physical = symbol(c"vk_icdGetPhysicalDeviceProcAddr");
        let negotiate = symbol(c"vk_icdNegotiateLoaderICDInterfaceVersion");
        // SAFETY: each symbol a driver for the loader exports is its entry point of that type.
        unsafe {
            Driver {
                instance_proc_addr: std::mem::transmute::<
                    *mut libc::c_void,
                    vk::PFN_vkGetInstanceProcAddr,
                >(instance_proc_addr),
                physical_proc_addr: (!physical.is_null())
                    .then(|| std::mem::transmute::<*mut libc::c_void, PhysicalProcAddr>(physical)),
                negotiate: (!negotiate.is_null())
                    .then(|| std::mem::transmute::<*mut libc::c_void, Negotiate>(negotiate)),
            }
        }
    })
}

/// The including example's `shim::wrapped` over the driver's entry point `real` of `name`, where
/// the driver offers one.
fn offered(name: *const c_char, real: vk::PFN_vkVoidFunction) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader names an entry point by a C string.
    real.map(|real| crate::shim::wrapped(unsafe { CStr::from_ptr(name) }, real))
}

/// The loader's version negotiation: the driver's.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    version: *mut u32,
) -> vk::Result {
    match driver().negotiate {
        // SAFETY: the loader's argument.
        Some(negotiate) => unsafe { negotiate(version) },
        None => vk::Result::SUCCESS,
    }
}

/// The loader's entry point lookup: the driver's, through the example's `shim::wrapped`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader's arguments.
    let real = unsafe { (driver().instance_proc_addr)(instance, name) };
    offered(name, real)
}

/// The loader's physical-device entry point lookup: the driver's, through the example's
/// `shim::wrapped`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    let real = match driver().physical_proc_addr {
        // SAFETY: the loader's arguments.
        Some(lookup) => unsafe { lookup(instance, name) },
        None => None,
    };
    offered(name, real)
}
