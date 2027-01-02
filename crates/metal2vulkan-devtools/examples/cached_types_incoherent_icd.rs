//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names, but for its memory types, which `vkGetPhysicalDeviceMemoryProperties`,
//! `vkGetPhysicalDeviceMemoryProperties2` and its KHR alias answer with `HOST_COHERENT` taken from
//! every type that is host-visible, host-coherent and host-cached, as the runtime's tests' view of
//! the refused device's shape takes it
//! (`tests::command::on_device::cached_types_incoherent`). Every other entry point is the
//! driver's own, and every object the driver's, so a device made through it is the driver's
//! device with no type both cached and coherent: the runtime's Shared memory takes a cached type
//! that is not coherent and makes its flushes and invalidates
//! ("Shared memory's coherence" in docs/runtime/MEMORY.md), in any build's device tests, a
//! consumer's among them.
//!
//! It changes only what the device answers: the memory under those types stays coherent, and
//! Vulkan allows both calls on coherent memory. So a run through it shows which flush and
//! invalidate calls the runtime makes and counts, never that a missed one loses bytes. Lavapipe
//! cannot take it: its one memory type also holds the parameter ring, which needs a coherent type,
//! so through the shim it is below the runtime's floor.
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone; elsewhere the library is empty. The driver's loading and the
//! loader's entry points are `icd_shim`'s, which it shares with `no_feedback_loop_icd` and
//! `no_unified_layouts_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
mod shim {
    use ash::vk;
    use std::ffi::CStr;
    use std::sync::OnceLock;

    /// The driver's `vkGetPhysicalDeviceMemoryProperties`, which its wrapper calls.
    static MEMORY: OnceLock<vk::PFN_vkGetPhysicalDeviceMemoryProperties> = OnceLock::new();

    /// The driver's `vkGetPhysicalDeviceMemoryProperties2`, or its KHR alias, which their wrapper
    /// calls.
    static MEMORY2: OnceLock<vk::PFN_vkGetPhysicalDeviceMemoryProperties2> = OnceLock::new();

    /// `memory` with `HOST_COHERENT` taken from every type that is host-visible, host-coherent and
    /// host-cached, so no type is both cached and coherent; every other type keeps its flags.
    fn cached_types_incoherent(memory: &mut vk::PhysicalDeviceMemoryProperties) {
        use ash::vk::MemoryPropertyFlags as F;
        let all = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
        let count = memory.memory_type_count as usize;
        for kind in &mut memory.memory_types[..count] {
            if kind.property_flags.contains(all) {
                kind.property_flags &= !F::HOST_COHERENT;
            }
        }
    }

    /// `vkGetPhysicalDeviceMemoryProperties` of the driver, through [`cached_types_incoherent`].
    unsafe extern "system" fn memory_properties(
        physical: vk::PhysicalDevice,
        memory: *mut vk::PhysicalDeviceMemoryProperties,
    ) {
        let query = *MEMORY.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments.
        unsafe { query(physical, memory) };
        // SAFETY: the loader's structure, which the driver filled.
        cached_types_incoherent(unsafe { &mut *memory });
    }

    /// `vkGetPhysicalDeviceMemoryProperties2` of the driver, its memory properties through
    /// [`cached_types_incoherent`] and the rest of its chain the driver's.
    unsafe extern "system" fn memory_properties2(
        physical: vk::PhysicalDevice,
        memory: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
    ) {
        let query = *MEMORY2.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments.
        unsafe { query(physical, memory) };
        // SAFETY: the loader's structure, which the driver filled.
        cached_types_incoherent(unsafe { &mut (*memory).memory_properties });
    }

    /// The wrapper where `name` is one of the memory properties queries, after taking the driver's
    /// from `real`; else `real` itself.
    pub(crate) fn wrapped(
        name: &CStr,
        real: unsafe extern "system" fn(),
    ) -> unsafe extern "system" fn() {
        type Untyped = unsafe extern "system" fn();
        type Memory = vk::PFN_vkGetPhysicalDeviceMemoryProperties;
        type Memory2 = vk::PFN_vkGetPhysicalDeviceMemoryProperties2;
        match name.to_bytes() {
            b"vkGetPhysicalDeviceMemoryProperties" => {
                // SAFETY: the driver's entry point of that name is of that type.
                MEMORY.get_or_init(|| unsafe { std::mem::transmute::<Untyped, Memory>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Memory, Untyped>(memory_properties) }
            }
            b"vkGetPhysicalDeviceMemoryProperties2"
            | b"vkGetPhysicalDeviceMemoryProperties2KHR" => {
                // SAFETY: the driver's entry point of either name is of that type, the KHR one
                // an alias of the other.
                MEMORY2.get_or_init(|| unsafe { std::mem::transmute::<Untyped, Memory2>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Memory2, Untyped>(memory_properties2) }
            }
            _ => real,
        }
    }
}
