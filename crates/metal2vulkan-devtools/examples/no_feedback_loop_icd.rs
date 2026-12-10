//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names (lavapipe's, in CI), but for `VK_EXT_attachment_feedback_loop_layout` and
//! `VK_EXT_image_drm_format_modifier`, which its devices' extension lists leave out. Every other
//! entry point is the driver's own, and every object the driver's, so a device made through it is
//! the driver's device without the attachment feedback loop and without format modifiers: the
//! venue of the runtime's forms for such a device (CI's lavapipe leg without the loop), every pass
//! through render pass objects and a dma-buf surface in the copy form for the missing modifier
//! (`SurfaceCopy::NoModifier`).
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone, as CI's lavapipe image is; elsewhere the library is empty.

#[cfg(target_os = "linux")]
mod shim {
    use ash::vk;
    use std::ffi::{c_char, CStr};
    use std::sync::OnceLock;

    /// The device extensions the shim's devices do not list.
    const HIDDEN: [&CStr; 2] = [
        ash::ext::attachment_feedback_loop_layout::NAME,
        ash::ext::image_drm_format_modifier::NAME,
    ];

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
            let path =
                std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()))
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
                    physical_proc_addr: (!physical.is_null()).then(|| {
                        std::mem::transmute::<*mut libc::c_void, PhysicalProcAddr>(physical)
                    }),
                    negotiate: (!negotiate.is_null())
                        .then(|| std::mem::transmute::<*mut libc::c_void, Negotiate>(negotiate)),
                }
            }
        })
    }

    /// The driver's `vkEnumerateDeviceExtensionProperties`, which the wrapper calls.
    static ENUMERATE: OnceLock<vk::PFN_vkEnumerateDeviceExtensionProperties> = OnceLock::new();

    /// `vkEnumerateDeviceExtensionProperties` of the driver, less each of [`HIDDEN`].
    unsafe extern "system" fn enumerate_device_extension_properties(
        physical: vk::PhysicalDevice,
        layer: *const c_char,
        count: *mut u32,
        properties: *mut vk::ExtensionProperties,
    ) -> vk::Result {
        let enumerate = *ENUMERATE.get().expect("asked for through the shim");
        let mut listed = 0;
        // SAFETY: the loader's arguments, and a count to fill.
        let result = unsafe { enumerate(physical, layer, &mut listed, std::ptr::null_mut()) };
        if result != vk::Result::SUCCESS {
            return result;
        }
        let mut all = vec![vk::ExtensionProperties::default(); listed as usize];
        // SAFETY: as above, with room for `listed` properties.
        let result = unsafe { enumerate(physical, layer, &mut listed, all.as_mut_ptr()) };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return result;
        }
        all.truncate(listed as usize);
        all.retain(|e| !HIDDEN.iter().any(|&h| e.extension_name_as_c_str() == Ok(h)));
        // SAFETY: the loader's count, which it reads and writes.
        let room = unsafe { &mut *count };
        if properties.is_null() {
            *room = all.len() as u32;
            return vk::Result::SUCCESS;
        }
        let written = (*room as usize).min(all.len());
        // SAFETY: the loader's array holds `*count` properties.
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), properties, written) };
        *room = written as u32;
        match written < all.len() {
            true => vk::Result::INCOMPLETE,
            false => vk::Result::SUCCESS,
        }
    }

    /// The wrapper where `name` is the enumeration, after taking the driver's from `real`; else
    /// `real` itself.
    fn wrapped(name: *const c_char, real: vk::PFN_vkVoidFunction) -> vk::PFN_vkVoidFunction {
        // SAFETY: the loader names an entry point by a C string.
        let name = unsafe { CStr::from_ptr(name) };
        let (Some(real), true) = (real, name == c"vkEnumerateDeviceExtensionProperties") else {
            return real;
        };
        // SAFETY: the driver's entry point of that name is of that type.
        let enumerate = unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn(),
                vk::PFN_vkEnumerateDeviceExtensionProperties,
            >(real)
        };
        ENUMERATE.get_or_init(|| enumerate);
        // SAFETY: the wrapper is of that type.
        Some(unsafe {
            std::mem::transmute::<
                vk::PFN_vkEnumerateDeviceExtensionProperties,
                unsafe extern "system" fn(),
            >(enumerate_device_extension_properties)
        })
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

    /// The loader's entry point lookup: the driver's, its device extension list wrapped.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
        instance: vk::Instance,
        name: *const c_char,
    ) -> vk::PFN_vkVoidFunction {
        // SAFETY: the loader's arguments.
        let real = unsafe { (driver().instance_proc_addr)(instance, name) };
        wrapped(name, real)
    }

    /// The loader's physical-device entry point lookup: the driver's, its device extension list
    /// wrapped.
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
        wrapped(name, real)
    }
}
