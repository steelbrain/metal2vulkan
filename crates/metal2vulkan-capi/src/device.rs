//! A device's description, the features and extensions to enable, and the device to translate for.

use std::ffi::{c_char, c_void, CStr};

use ash::vk;
use ash::vk::Handle;
use translator::device::{ApiVersion, Device, DeviceDescription, EnableSet};

use crate::border::{answer, changed, create, destroy, fill, item, read, seen, M2VString, Sized32};
use crate::error::{Fault, M2VError};
use crate::extensions::{extension_name, extension_of, feature_name, feature_of};
use crate::numbers::{M2VArgumentBuffersTier, M2VReadWriteTextureTier, M2VStatus};

/// A Vulkan physical device, as the program creates its `VkDevice` of it. Changed by one thread at a
/// time.
pub struct M2VDeviceDescription {
    description: DeviceDescription,
}

/// The device pipelines are translated for. Immutable: any thread may use it, and several may
/// translate with it at once.
pub struct M2VDevice {
    pub(crate) device: Device,
}

/// Features and extensions to enable together. Changed by one thread at a time.
pub struct M2VEnableSet {
    enables: EnableSet,
    /// The features' names, in the set's order, which the accessors answer.
    features: Vec<String>,
    /// The extensions' names.
    extensions: Vec<&'static CStr>,
}

impl M2VEnableSet {
    fn of(enables: EnableSet) -> M2VEnableSet {
        M2VEnableSet {
            features: enables
                .features
                .iter()
                .map(|of| feature_name(*of))
                .collect(),
            extensions: (enables.extensions.iter())
                .filter_map(|of| extension_name(*of))
                .collect(),
            enables,
        }
    }
}

/// A Vulkan function of any type, as `vkGetInstanceProcAddr` gives it.
pub type M2VVulkanFunction = Option<unsafe extern "system" fn()>;

/// The type of `vkGetInstanceProcAddr`, whose instance is a `VkInstance`.
pub type M2VGetInstanceProcAddr = Option<
    unsafe extern "system" fn(instance: *mut c_void, name: *const c_char) -> M2VVulkanFunction,
>;

/// A fault of the Vulkan driver that no query of Vulkan's tells. Each is off unless the program knows
/// its driver to have it; `docs/API.md`, section 1, names the drivers known to.
pub type M2VDriverFault = u32;

/// A module that holds `OpQuantizeToF16` may end the process.
pub const M2V_DRIVER_FAULT_QUANTIZE_TO_F16_UNUSABLE: M2VDriverFault = 1;
/// A loop that only adds up 64-bit numbers which count up themselves may end the process.
pub const M2V_DRIVER_FAULT_COUNTER_SUMS_UNUSABLE: M2VDriverFault = 2;
/// The compiler takes the largest number a product can be too low.
pub const M2V_DRIVER_FAULT_INTEGER_BOUNDS_MISREAD: M2VDriverFault = 3;
/// The compiler reads a `bool` that a loop carries wrong.
pub const M2V_DRIVER_FAULT_LOOP_BOOLS_MISREAD: M2VDriverFault = 4;

/// Metal's answers for the device (`MTLDevice`'s properties).
///
/// Rust: `device::MetalDeviceProperties`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VDeviceProperties {
    pub struct_size: u32,
    /// `argumentBuffersSupport`.
    pub argument_buffers_tier: M2VArgumentBuffersTier,
    /// `readWriteTextureSupport`.
    pub read_write_texture_tier: M2VReadWriteTextureTier,
    pub max_texture_dimension_2d: u32,
    pub max_threadgroup_memory_length: u32,
    pub max_total_threads_per_threadgroup: u32,
    /// `maxThreadsPerThreadgroup`: width, height, depth.
    pub max_threads_per_threadgroup: [u32; 3],
    pub thread_execution_width: u32,
    /// The sample counts a render target takes, a `VkSampleCountFlags`.
    pub raster_sample_counts: u32,
    pub supports_32bit_float_filtering: bool,
    pub supports_depth24_stencil8: bool,
    pub max_buffer_length: u64,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VDeviceProperties {}

/// Creates the description of a device that a Khronos profiles JSON describes, such as `vulkaninfo`
/// writes with `--json`. `profile` names one of its profiles, and is empty where it holds one.
///
/// Rust: `device::DeviceDescription::from_khronos_json`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_create_from_json(
    json: M2VString,
    profile: M2VString,
    out: *mut *mut M2VDeviceDescription,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: text, by the header.
        let (json, profile) = unsafe { (json.read("json")?, profile.read("profile")?) };
        let profile = (!profile.is_empty()).then_some(profile);
        Ok(M2VDeviceDescription {
            description: DeviceDescription::from_khronos_json(json, profile)?,
        })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Creates the description of a `VkPhysicalDevice`: what it supports. Only the features and extensions
/// the program enables at `vkCreateDevice` may stay in it: pass those to
/// [`m2v_device_description_set_enabled`] before the device is created of it.
///
/// `get` is `vkGetInstanceProcAddr`, `instance` a `VkInstance` of Vulkan 1.1 or later,
/// `physical_device` a `VkPhysicalDevice` of it, and `instance_version` the `apiVersion` the instance
/// was created with. Nothing of them is kept.
///
/// Rust: `device::DeviceDescription::query`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_create_from_vulkan(
    get: M2VGetInstanceProcAddr,
    instance: *mut c_void,
    physical_device: *mut c_void,
    instance_version: u32,
    out: *mut *mut M2VDeviceDescription,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        let get = get.ok_or_else(|| Fault::argument("get is NULL"))?;
        if instance.is_null() || physical_device.is_null() {
            return Err(Fault::argument("instance or physical_device is NULL"));
        }
        // SAFETY: both are `vkGetInstanceProcAddr`'s type: a dispatchable handle is a pointer, and
        // the function returned a pointer that may be null.
        let get: vk::PFN_vkGetInstanceProcAddr = unsafe { std::mem::transmute(get) };
        let functions = ash::StaticFn {
            get_instance_proc_addr: get,
        };
        let instance = vk::Instance::from_raw(instance.expose_provenance() as u64);
        let physical_device =
            vk::PhysicalDevice::from_raw(physical_device.expose_provenance() as u64);
        // SAFETY: a live instance and its own `vkGetInstanceProcAddr`, by the header.
        let instance = unsafe { ash::Instance::load(&functions, instance) };
        let version = ApiVersion::from_packed(instance_version);
        // SAFETY: a physical device of that instance, by the header.
        let description = unsafe { DeviceDescription::query(&instance, physical_device, version) }?;
        Ok(M2VDeviceDescription { description })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Keeps of the description only what `enabled` holds: what the program enables at `vkCreateDevice`.
/// Refused, and the description as it was, where the set breaks a rule of Vulkan's between features;
/// the error names it.
///
/// Rust: `device::DeviceDescription::with_enabled`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_set_enabled(
    description: *mut M2VDeviceDescription,
    enabled: *const M2VEnableSet,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let run = || {
        // SAFETY: two objects, by the header.
        let (description, enabled) = unsafe {
            (
                changed(description, "description")?,
                seen(enabled, "enabled")?,
            )
        };
        let with = description
            .description
            .clone()
            .with_enabled(&enabled.enables)?;
        description.description = with;
        Ok(())
    };
    // SAFETY: the caller's pointer, by the header.
    unsafe { answer(error, run) }
}

/// States whether the driver has the fault `fault`. The translation then keeps clear of it.
///
/// Rust: `device::DeviceDescription.quantize_to_f16_unusable`,
/// `device::DeviceDescription.counter_sums_unusable`,
/// `device::DeviceDescription.integer_bounds_misread`,
/// `device::DeviceDescription.loop_bools_misread`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_set_driver_fault(
    description: *mut M2VDeviceDescription,
    fault: M2VDriverFault,
    has: bool,
) -> M2VStatus {
    let run = || {
        // SAFETY: a description, by the header.
        let of = &mut unsafe { changed(description, "description") }?.description;
        *match fault {
            M2V_DRIVER_FAULT_QUANTIZE_TO_F16_UNUSABLE => &mut of.quantize_to_f16_unusable,
            M2V_DRIVER_FAULT_COUNTER_SUMS_UNUSABLE => &mut of.counter_sums_unusable,
            M2V_DRIVER_FAULT_INTEGER_BOUNDS_MISREAD => &mut of.integer_bounds_misread,
            M2V_DRIVER_FAULT_LOOP_BOOLS_MISREAD => &mut of.loop_bools_misread,
            _ => return Err(Fault::argument(format!("no driver fault is {fault}"))),
        } = has;
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Destroys the description. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_destroy(description: *mut M2VDeviceDescription) {
    // SAFETY: a description not destroyed yet, by the header.
    unsafe { destroy(description) }
}

/// Creates the set of everything the described device supports that a translation can use. Enable it
/// whole, or leave out what the program does not want: the translator refuses what then lacks a
/// feature and names it.
///
/// Rust: `device::DeviceDescription::recommended_enables`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_description_create_recommended_enables(
    description: *const M2VDeviceDescription,
    out: *mut *mut M2VEnableSet,
) -> M2VStatus {
    let make = || {
        // SAFETY: a description, by the header.
        let description = unsafe { seen(description, "description") }?;
        Ok(M2VEnableSet::of(
            description.description.recommended_enables(),
        ))
    };
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe { create(out, std::ptr::null_mut(), make) }
}

/// Creates an empty set.
///
/// Rust: `device::EnableSet::new`
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_create(out: *mut *mut M2VEnableSet) -> M2VStatus {
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe {
        create(out, std::ptr::null_mut(), || {
            Ok(M2VEnableSet::of(EnableSet::new()))
        })
    }
}

/// Adds the feature of `name`, its member's in `VkPhysicalDevice*Features`, such as `shaderInt64`.
/// `known` is then whether the translator has a use for it: one it has none for is no error, and the
/// set stays as it is. `known` may be `NULL`.
///
/// Rust: `device::EnableSet.features`
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_add_feature(
    set: *mut M2VEnableSet,
    name: M2VString,
    known: *mut bool,
) -> M2VStatus {
    let run = || {
        // SAFETY: a set and text, by the header.
        let (set, name) = unsafe { (changed(set, "set")?, name.read("name")?) };
        let feature = feature_of(name);
        if let Some(feature) = feature {
            let mut enables = set.enables.clone();
            enables.features.insert(feature);
            *set = M2VEnableSet::of(enables);
        }
        // SAFETY: null or the caller's `bool`, by the header.
        if let Some(known) = unsafe { known.as_mut() } {
            *known = feature.is_some();
        }
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Adds the extension of `name`, such as `VK_EXT_mesh_shader`, as
/// [`m2v_enable_set_add_feature`] does a feature.
///
/// Rust: `device::EnableSet.extensions`
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_add_extension(
    set: *mut M2VEnableSet,
    name: M2VString,
    known: *mut bool,
) -> M2VStatus {
    let run = || {
        // SAFETY: a set and text, by the header.
        let (set, name) = unsafe { (changed(set, "set")?, name.read("name")?) };
        let extension = extension_of(name);
        if let Some(extension) = extension {
            let mut enables = set.enables.clone();
            enables.extensions.insert(extension);
            *set = M2VEnableSet::of(enables);
        }
        // SAFETY: null or the caller's `bool`, by the header.
        if let Some(known) = unsafe { known.as_mut() } {
            *known = extension.is_some();
        }
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// How many features the set holds.
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_feature_count(set: *const M2VEnableSet) -> usize {
    // SAFETY: a set, by the header.
    unsafe { read(set, 0, |set| set.features.len()) }
}

/// The name of feature `index`, which lasts until the set is changed or destroyed; empty where there
/// is none.
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_feature(
    set: *const M2VEnableSet,
    index: usize,
) -> M2VString {
    let of = |set: &M2VEnableSet| {
        let name = set.features.get(index);
        name.map_or(M2VString::NONE, |name| M2VString::of(name))
    };
    // SAFETY: a set, by the header.
    unsafe { read(set, M2VString::NONE, of) }
}

/// How many extensions the set holds.
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_extension_count(set: *const M2VEnableSet) -> usize {
    // SAFETY: a set, by the header.
    unsafe { read(set, 0, |set| set.extensions.len()) }
}

/// The name of extension `index`, NUL-terminated for `ppEnabledExtensionNames`, for as long as the
/// library is loaded; `NULL` where there is none.
///
/// Vulkan gave two of them a second name (`VK_KHR_robustness2`, `VK_KHR_line_rasterization`): a device
/// that lists only that one is enabled by it.
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_extension(
    set: *const M2VEnableSet,
    index: usize,
) -> *const c_char {
    let of =
        |set: &M2VEnableSet| item(&set.extensions, index, "extension").map(|name| name.as_ptr());
    // SAFETY: a set, by the header.
    unsafe {
        read(set, std::ptr::null(), |set| {
            of(set).unwrap_or(std::ptr::null())
        })
    }
}

/// Destroys the set. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_enable_set_destroy(set: *mut M2VEnableSet) {
    // SAFETY: a set not destroyed yet, by the header.
    unsafe { destroy(set) }
}

/// Creates the device of a description, which is copied. It is no `VkDevice` and needs none: the same
/// description makes the same device anywhere.
///
/// Rust: `device::Device::from_queries`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_create(
    description: *const M2VDeviceDescription,
    out: *mut *mut M2VDevice,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: a description, by the header.
        let description = unsafe { seen(description, "description") }?;
        Ok(M2VDevice {
            device: Device::from_queries(description.description.clone())?,
        })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Writes Metal's answers for the device at `out`.
///
/// Rust: `device::Device::metal_properties`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_get_properties(
    device: *const M2VDevice,
    out: *mut M2VDeviceProperties,
) -> M2VStatus {
    let run = || {
        // SAFETY: a device, by the header.
        let of = unsafe { seen(device, "device") }?.device.metal_properties();
        let properties = M2VDeviceProperties {
            struct_size: 0,
            argument_buffers_tier: of.argument_buffers_tier.as_raw(),
            read_write_texture_tier: of.read_write_texture_tier.as_raw(),
            max_texture_dimension_2d: of.max_texture_dimension_2d,
            max_threadgroup_memory_length: of.max_threadgroup_memory_length,
            max_total_threads_per_threadgroup: of.max_total_threads_per_threadgroup,
            max_threads_per_threadgroup: of.max_threads_per_threadgroup,
            thread_execution_width: of.thread_execution_width,
            raster_sample_counts: of.raster_sample_counts.as_raw(),
            supports_32bit_float_filtering: of.supports_32bit_float_filtering,
            supports_depth24_stencil8: of.supports_depth24_stencil8,
            max_buffer_length: of.max_buffer_length,
        };
        // SAFETY: `out` is the caller's structure, by the header.
        unsafe { fill(out, properties, "out") }
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Creates the set of everything a pipeline translated for the device can need enabled.
///
/// Rust: `device::Device::required_enables`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_create_required_enables(
    device: *const M2VDevice,
    out: *mut *mut M2VEnableSet,
) -> M2VStatus {
    let make = || {
        // SAFETY: a device, by the header.
        let device = unsafe { seen(device, "device") }?;
        Ok(M2VEnableSet::of(device.device.required_enables()))
    };
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe { create(out, std::ptr::null_mut(), make) }
}

/// Writes the 32 bytes that say which devices share artifacts at `out`: two devices of the same bytes
/// do.
///
/// Rust: `device::Device::profile_fingerprint`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_get_fingerprint(
    device: *const M2VDevice,
    out: *mut u8,
) -> M2VStatus {
    let run = || {
        // SAFETY: a device, by the header.
        let fingerprint = unsafe { seen(device, "device") }?
            .device
            .profile_fingerprint();
        // SAFETY: null or 32 bytes the call may write, by the header.
        *unsafe { changed(out.cast::<[u8; 32]>(), "out") }? = fingerprint;
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Destroys the device; its pipelines live on. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_device_destroy(device: *mut M2VDevice) {
    // SAFETY: a device not destroyed yet, by the header.
    unsafe { destroy(device) }
}
