//! A render content's first draw of lines, where its descriptor names no topology class and its
//! state was finished as triangles: on a device with graphics pipeline libraries (the device
//! lists `VK_KHR_pipeline_library` and `VK_EXT_graphics_pipeline_library`, reports
//! `graphicsPipelineLibrary`, and answers `graphicsPipelineLibraryFastLinking` and
//! `graphicsPipelineLibraryIndependentInterpolationDecoration`, on a driver without the driver-bug
//! row `floor::DriverBug::PipelineLibraries`), the line class's `VkPipeline`
//! hands the driver no fragment stage: the fragment function the triangle class's make compiled
//! is not compiled again for the line class.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `examples/runtime_examples.ll`'s `colored_vertex` and `colored_fragment`, its descriptor naming
//! no class. `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::render::{PipelineCall, Raster};
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, state};
    use crate::tests::labels::Label;
    use crate::{Device, PixelFormat};
    use ash::vk;

    /// Whether the device offers graphics pipeline libraries with fast linking and independent
    /// interpolation decorations, read from the device itself, on a driver the driver-bug row
    /// `DriverBug::PipelineLibraries` does not take.
    fn offers_libraries(device: &Device) -> bool {
        let core = device.core();
        let instance = core.instance.vk();
        // SAFETY: the physical device is the instance's.
        let listed = unsafe { instance.enumerate_device_extension_properties(core.physical) }
            .expect("the device extensions");
        let lists = |name: &std::ffi::CStr| {
            (listed.iter()).any(|properties| properties.extension_name_as_c_str() == Ok(name))
        };
        if !lists(ash::khr::pipeline_library::NAME)
            || !lists(ash::ext::graphics_pipeline_library::NAME)
        {
            return false;
        }
        let mut library = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut library);
        // SAFETY: as above; the device lists the extension, and `library` lives through the call.
        unsafe { instance.get_physical_device_features2(core.physical, &mut features) };
        let mut linking = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut vulkan12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut linking)
            .push_next(&mut vulkan12);
        // SAFETY: as above, `linking` and `vulkan12` living through the call.
        unsafe { instance.get_physical_device_properties2(core.physical, &mut properties) };
        let read = properties.properties;
        let row =
            crate::driver_bugs::applying(&read, &vulkan12).contains(&DriverBug::PipelineLibraries);
        library.graphics_pipeline_library == vk::TRUE
            && linking.graphics_pipeline_library_fast_linking == vk::TRUE
            && linking.graphics_pipeline_library_independent_interpolation_decoration == vk::TRUE
            && !row
    }

    #[test]
    fn the_first_draw_of_lines_compiles_no_fragment_stage_again() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::LineFirstDraw, |name, _, device| {
            let offered = offers_libraries(&device);
            assert_eq!(
                device.core().capabilities.pipeline_libraries,
                offered,
                "{name}: the device's form is its query's"
            );
            let state = state(name, &device, &plain);
            let compiled = &*state.inner.compiled;
            let finished = lock(&compiled.passes).len();
            let fragment = |calls: &[PipelineCall]| {
                (calls.iter())
                    .filter(|call| call.stages & vk::ShaderStageFlags::FRAGMENT.as_raw() != 0)
                    .count()
            };
            assert!(
                fragment(&lock(&compiled.passes)) > 0,
                "{name}: the triangle class's make compiled the fragment function"
            );
            (compiled.pipeline(
                vk::PrimitiveTopology::LINE_LIST,
                Raster::default(),
                false,
                true,
            ))
            .unwrap_or_else(|error| panic!("{name}: lines: {error}"));
            let lines = lock(&compiled.passes)[finished..].to_vec();
            let raw: Vec<u32> = (lines.iter()).map(|call| call.stages).collect();
            assert!(
                (lines.iter()).any(|call| call.stages & vk::ShaderStageFlags::VERTEX.as_raw() != 0),
                "{name}: the first draw of lines compiled its class's vertex stage: {raw:?}"
            );
            if offered {
                assert_eq!(
                    fragment(&lines),
                    0,
                    "{name}: the stages the first draw of lines handed the driver: {raw:?}"
                );
            }
        });
    }
}
