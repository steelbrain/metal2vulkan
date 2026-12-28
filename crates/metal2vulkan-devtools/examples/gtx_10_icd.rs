//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names (lavapipe's, or a card's), its devices answering no more than a GeForce GTX 10 card of
//! NVIDIA's driver 580 does in what decides the runtime's forms. The card's answers are those of
//! the committed profile `nvidia-pascal-linux.json`:
//!
//! - of the driver's device extensions, those the profile lists, less those `M2V_SHIM_HIDE` names
//!   (an older driver of the same card: 536 lists no `VK_KHR_dynamic_rendering_local_read`,
//!   `VK_KHR_maintenance5` or `VK_KHR_maintenance8`);
//! - no `shaderFloat16`, no `borderColorSwizzleFromImage` and no
//!   `descriptorBindingUniformBufferUpdateAfterBind`;
//! - 15 uniform buffers a stage and 180 a set, their offsets and robust sizes at 256 bytes, no
//!   allocation of 4 GiB, and the card's ranges of texel offsets, interpolation offsets, line
//!   widths and sampler bias, where the driver's are wider;
//! - NVIDIA's driver ID and the profile's driver version, so the driver-bug table's rows are the
//!   card's too.
//!
//! What the driver lacks of the card, a shim cannot add: lavapipe's subgroups stay narrower. The
//! device's name, its type and its formats are the driver's own, and so is every object, so what a
//! test reads is the driver's arithmetic through the forms such a card takes.
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone, as CI's lavapipe image is; elsewhere the library is empty. The
//! driver's loading and the loader's entry points are `icd_shim`'s, and the enumeration less the
//! hidden extensions `icd_shim/hide.rs`'s, which it shares with `no_feedback_loop_icd` and
//! `no_unified_layouts_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
#[path = "icd_shim/hide.rs"]
mod hide;

#[cfg(target_os = "linux")]
mod shim {
    use ash::vk;
    use std::ffi::CStr;
    use std::sync::OnceLock;

    /// The card's profile: the device extensions it lists, each a member `"VK_..."` of an object.
    const PROFILE: &str =
        include_str!("../../metal2vulkan-validation/profiles/nvidia-pascal-linux.json");

    /// The profile's `driverVersion`, 580.178.04 as NVIDIA packs it.
    const DRIVER_VERSION: u32 = (580 << 22) | (178 << 14) | (4 << 6);

    /// Uniform buffers in a stage's descriptors, and dynamic ones in a set's.
    const STAGE_UNIFORMS: u32 = 15;

    /// Uniform buffers in a descriptor set.
    const SET_UNIFORMS: u32 = 180;

    /// The alignment of a uniform buffer's offset and of its size under robust access, in bytes.
    const UNIFORM_ALIGNMENT: vk::DeviceSize = 256;

    /// The largest allocation, in bytes.
    const ALLOCATION: vk::DeviceSize = 4_292_870_144;

    /// The driver's `vkGetPhysicalDeviceFeatures2`, or its KHR alias, which their wrapper calls.
    static FEATURES: OnceLock<vk::PFN_vkGetPhysicalDeviceFeatures2> = OnceLock::new();

    /// The driver's `vkGetPhysicalDeviceProperties`, which its wrapper calls.
    static PROPERTIES: OnceLock<vk::PFN_vkGetPhysicalDeviceProperties> = OnceLock::new();

    /// The driver's `vkGetPhysicalDeviceProperties2`, or its KHR alias, which their wrapper calls.
    static PROPERTIES2: OnceLock<vk::PFN_vkGetPhysicalDeviceProperties2> = OnceLock::new();

    /// Whether the card's profile lists no extension `name`.
    pub(crate) fn hidden(name: &CStr) -> bool {
        !(name.to_str()).is_ok_and(|name| PROFILE.contains(&format!("\"{name}\":")))
    }

    /// Calls `each` with the type and the address of every link of a chain that starts at `next`.
    ///
    /// # Safety
    ///
    /// `next` is null or the first of a chain of Vulkan output structures, live for the call.
    unsafe fn walk(
        next: *mut std::ffi::c_void,
        mut each: impl FnMut(vk::StructureType, *mut vk::BaseOutStructure<'static>),
    ) {
        let mut next = next.cast::<vk::BaseOutStructure<'static>>();
        while !next.is_null() {
            // SAFETY: a Vulkan output structure starts with its type and its next link.
            let (s_type, after) = unsafe { ((*next).s_type, (*next).p_next) };
            each(s_type, next);
            next = after;
        }
    }

    /// `vkGetPhysicalDeviceFeatures2` of the driver, less the features the card has not.
    unsafe extern "system" fn features2(
        physical: vk::PhysicalDevice,
        features: *mut vk::PhysicalDeviceFeatures2<'_>,
    ) {
        let query = *FEATURES.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments; each link is written as the structure its type names, and
        // nothing else borrows it.
        unsafe {
            query(physical, features);
            walk((*features).p_next, |s_type, link| match s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceVulkan12Features<'_>>();
                    link.shader_float16 = vk::FALSE;
                    link.descriptor_binding_uniform_buffer_update_after_bind = vk::FALSE;
                }
                vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceShaderFloat16Int8Features<'_>>();
                    link.shader_float16 = vk::FALSE;
                }
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES => {
                    let link =
                        &mut *link.cast::<vk::PhysicalDeviceDescriptorIndexingFeatures<'_>>();
                    link.descriptor_binding_uniform_buffer_update_after_bind = vk::FALSE;
                }
                vk::StructureType::PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT => {
                    let link =
                        &mut *link.cast::<vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'_>>();
                    link.border_color_swizzle_from_image = vk::FALSE;
                }
                _ => {}
            });
        }
    }

    /// `properties` with the card's driver version and limits, where the driver's are wider.
    fn narrowed(properties: &mut vk::PhysicalDeviceProperties) {
        properties.driver_version = DRIVER_VERSION;
        let limits = &mut properties.limits;
        for (limit, most) in [
            (
                &mut limits.max_per_stage_descriptor_uniform_buffers,
                STAGE_UNIFORMS,
            ),
            (
                &mut limits.max_descriptor_set_uniform_buffers_dynamic,
                STAGE_UNIFORMS,
            ),
            (&mut limits.max_descriptor_set_uniform_buffers, SET_UNIFORMS),
            (&mut limits.max_texel_offset, 7),
            (&mut limits.max_fragment_dual_src_attachments, 1),
        ] {
            *limit = (*limit).min(most);
        }
        let alignment = &mut limits.min_uniform_buffer_offset_alignment;
        *alignment = (*alignment).max(UNIFORM_ALIGNMENT);
        limits.min_texel_offset = limits.min_texel_offset.max(-8);
        limits.min_interpolation_offset = limits.min_interpolation_offset.max(-0.5);
        limits.max_interpolation_offset = limits.max_interpolation_offset.min(0.4375);
        limits.max_sampler_lod_bias = limits.max_sampler_lod_bias.min(15.0);
        limits.line_width_range[1] = limits.line_width_range[1].min(64.0);
    }

    /// `vkGetPhysicalDeviceProperties` of the driver, through [`narrowed`].
    unsafe extern "system" fn properties(
        physical: vk::PhysicalDevice,
        properties: *mut vk::PhysicalDeviceProperties,
    ) {
        let query = *PROPERTIES.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments, and its structure, which the driver filled.
        unsafe {
            query(physical, properties);
            narrowed(&mut *properties);
        }
    }

    /// `vkGetPhysicalDeviceProperties2` of the driver, through [`narrowed`], and in its chain the
    /// card's driver ID, its largest allocation, its uniform buffers under update after bind and
    /// their robust size.
    unsafe extern "system" fn properties2(
        physical: vk::PhysicalDevice,
        properties: *mut vk::PhysicalDeviceProperties2<'_>,
    ) {
        let query = *PROPERTIES2.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments; each link is written as the structure its type names, and
        // nothing else borrows it.
        unsafe {
            query(physical, properties);
            narrowed(&mut (*properties).properties);
            walk((*properties).p_next, |s_type, link| match s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceVulkan12Properties<'_>>();
                    link.driver_id = vk::DriverId::NVIDIA_PROPRIETARY;
                    updated(
                        &mut link.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                        &mut link.max_descriptor_set_update_after_bind_uniform_buffers,
                        &mut link.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    );
                }
                vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceDriverProperties<'_>>();
                    link.driver_id = vk::DriverId::NVIDIA_PROPRIETARY;
                }
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => {
                    let link =
                        &mut *link.cast::<vk::PhysicalDeviceDescriptorIndexingProperties<'_>>();
                    updated(
                        &mut link.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                        &mut link.max_descriptor_set_update_after_bind_uniform_buffers,
                        &mut link.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    );
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceVulkan11Properties<'_>>();
                    let size = &mut link.max_memory_allocation_size;
                    *size = (*size).min(ALLOCATION);
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceMaintenance3Properties<'_>>();
                    let size = &mut link.max_memory_allocation_size;
                    *size = (*size).min(ALLOCATION);
                }
                vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT => {
                    let link = &mut *link.cast::<vk::PhysicalDeviceRobustness2PropertiesEXT<'_>>();
                    let size = &mut link.robust_uniform_buffer_access_size_alignment;
                    *size = (*size).max(UNIFORM_ALIGNMENT);
                }
                _ => {}
            });
        }
    }

    /// The card's uniform buffers under update after bind, a stage's, a set's and a set's dynamic
    /// ones, where the driver's are more.
    fn updated(stage: &mut u32, set: &mut u32, dynamic: &mut u32) {
        *stage = (*stage).min(STAGE_UNIFORMS);
        *set = (*set).min(SET_UNIFORMS);
        *dynamic = (*dynamic).min(STAGE_UNIFORMS);
    }

    /// The wrapper where `name` is a query the shim narrows, after taking the driver's from `real`;
    /// else what `icd_shim/hide.rs` gives.
    pub(crate) fn wrapped(
        name: &CStr,
        real: unsafe extern "system" fn(),
    ) -> unsafe extern "system" fn() {
        type Untyped = unsafe extern "system" fn();
        type Features = vk::PFN_vkGetPhysicalDeviceFeatures2;
        type Properties = vk::PFN_vkGetPhysicalDeviceProperties;
        type Properties2 = vk::PFN_vkGetPhysicalDeviceProperties2;
        match name.to_bytes() {
            b"vkGetPhysicalDeviceFeatures2" | b"vkGetPhysicalDeviceFeatures2KHR" => {
                // SAFETY: the driver's entry point of either name is of that type, the KHR one an
                // alias of the other.
                FEATURES.get_or_init(|| unsafe { std::mem::transmute::<Untyped, Features>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Features, Untyped>(features2) }
            }
            b"vkGetPhysicalDeviceProperties" => {
                // SAFETY: the driver's entry point of that name is of that type.
                PROPERTIES
                    .get_or_init(|| unsafe { std::mem::transmute::<Untyped, Properties>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Properties, Untyped>(properties) }
            }
            b"vkGetPhysicalDeviceProperties2" | b"vkGetPhysicalDeviceProperties2KHR" => {
                // SAFETY: as for the features.
                PROPERTIES2
                    .get_or_init(|| unsafe { std::mem::transmute::<Untyped, Properties2>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Properties2, Untyped>(properties2) }
            }
            _ => crate::hide::wrapped(name, real),
        }
    }
}
