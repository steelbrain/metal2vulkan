//! A probe of graphics pipeline libraries (`VK_EXT_graphics_pipeline_library`, which the floor
//! does not hold), run by hand once per card (`--run-ignored only`), asserting nothing about time:
//! what a heavy content's line-class `VkPipeline` costs after its triangle-class one, made whole as
//! the runtime makes each today, and linked from libraries.
//!
//! The contents: `grd_many_vertex` with `grd_half_many_samples`, 40 samples of each of its eight
//! textures through one runtime sampler, into two `RGBA16Float` colours, its
//! `inputPrimitiveTopology` unset (plain); and the same descriptor's content lowered for a 4:2:2
//! texture at texture 3, its 40 sites decoded (4:2:2). Each content of each arm of each round is
//! made on a device of its own, which enables the extension as a consumer's
//! (`DeviceOptions::extensions`), so no driver cache of an earlier make holds its shaders; the job
//! keeps the driver's disk cache off. The arms, in an order that turns each round:
//! - whole: the triangle class's pipeline as `finish_pipeline` makes it, then the line class's as
//!   a content's first line draw makes it ([`RenderCompiled::pipeline`]);
//! - fast: the four libraries (vertex input interface with the triangle list, pre-rasterization
//!   shaders, fragment shader, fragment output interface), the triangle pipeline linked from them,
//!   then a vertex input interface library with the line list and the line pipeline linked from it
//!   and the same three others;
//! - optimized: the same, each library made with `RETAIN_LINK_TIME_OPTIMIZATION_INFO` and each
//!   link with `LINK_TIME_OPTIMIZATION`.
//!
//! Each library takes the state a whole pipeline of the content takes at the default raster
//! state, the line class's Bresenham chain in the pre-rasterization library both links share: a
//! filled triangle list rasterizes no line, so it draws what the whole triangle pipeline draws.
//! Every create goes through the device's pipeline cache, as the runtime's do. Each create's
//! milliseconds go to standard error between markers, so under `RADV_DEBUG=shaderstats` the
//! shaders the driver compiled in it show between them.

use super::{lines_by_device_rule, stage_infos, subgroup_sizes, Raster, RenderCompiled, DYNAMIC};
use crate::tests::command::on_device::within;
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::draw::on_device::library;
use crate::{
    ColorAttachmentDescriptor, Device, DeviceExtension, DeviceOptions, FunctionDescriptor,
    PixelFormat, RenderPipelineDescriptor, RenderPipelineState, StageSource,
};
use ash::vk;
use metal2vulkan_devtools::engine_dir;
use std::time::Instant;

/// How an arm makes the two classes' pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Whole,
    Fast,
    Optimized,
}

/// Creates by their step, each with its milliseconds.
type Steps = Vec<(&'static str, f64)>;

/// One arm's milliseconds: the triangle class's creates, then the line class's, each by its step.
struct Row {
    case: &'static str,
    arm: Arm,
    triangle: Steps,
    lines: Steps,
}

impl Row {
    fn total(steps: &[(&'static str, f64)]) -> f64 {
        steps.iter().map(|&(_, ms)| ms).sum()
    }
}

/// The device options of every arm: the runtime's, with the extension and its feature asked for
/// as a consumer's.
fn options() -> DeviceOptions {
    DeviceOptions {
        extensions: vec![
            DeviceExtension::new(ash::khr::pipeline_library::NAME),
            DeviceExtension::with_features(
                ash::ext::graphics_pipeline_library::NAME,
                vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                    .graphics_pipeline_library(true),
                |answer| answer.graphics_pipeline_library == vk::TRUE,
            ),
        ],
        ..DeviceOptions::default()
    }
}

/// Whether the device enabled the extension; prints the device's answers about it.
fn enabled(name: &str, device: &Device) -> bool {
    let raw = device.raw();
    // SAFETY: the physical device is the instance's.
    let listed =
        unsafe { (raw.instance).enumerate_device_extension_properties(raw.physical_device) }
            .expect("the device's extensions");
    let lists = |wanted: &std::ffi::CStr| {
        (listed.iter()).any(|extension| extension.extension_name_as_c_str() == Ok(wanted))
    };
    let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut gpl);
    // SAFETY: as above; `gpl` lives through the call.
    unsafe { (raw.instance).get_physical_device_features2(raw.physical_device, &mut features) };
    let mut linking = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
    let mut dynamic = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    if lists(ash::ext::graphics_pipeline_library::NAME) {
        properties = properties.push_next(&mut linking);
    }
    if lists(ash::ext::extended_dynamic_state3::NAME) {
        properties = properties.push_next(&mut dynamic);
    }
    // SAFETY: as above; each chained structure is of an extension the device lists, and lives
    // through the call.
    unsafe { (raw.instance).get_physical_device_properties2(raw.physical_device, &mut properties) };
    let api = properties.properties.api_version;
    eprintln!(
        "gplprobe: {name}: driver {:?} {:?}, Vulkan {}.{}.{}",
        driver.driver_name_as_c_str().unwrap_or_default(),
        driver.driver_info_as_c_str().unwrap_or_default(),
        vk::api_version_major(api),
        vk::api_version_minor(api),
        vk::api_version_patch(api),
    );
    eprintln!(
        "gplprobe: {name}: lists VK_EXT_graphics_pipeline_library {}, VK_KHR_pipeline_library {}, \
         VK_EXT_extended_dynamic_state3 {}",
        lists(ash::ext::graphics_pipeline_library::NAME),
        lists(ash::khr::pipeline_library::NAME),
        lists(ash::ext::extended_dynamic_state3::NAME),
    );
    eprintln!(
        "gplprobe: {name}: VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT \
         graphicsPipelineLibrary {}",
        gpl.graphics_pipeline_library,
    );
    eprintln!(
        "gplprobe: {name}: VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT \
         graphicsPipelineLibraryFastLinking {} graphicsPipelineLibraryIndependentInterpolationDecoration {}",
        linking.graphics_pipeline_library_fast_linking,
        linking.graphics_pipeline_library_independent_interpolation_decoration,
    );
    eprintln!(
        "gplprobe: {name}: VkPhysicalDeviceExtendedDynamicState3PropertiesEXT \
         dynamicPrimitiveTopologyUnrestricted {}",
        dynamic.dynamic_primitive_topology_unrestricted,
    );
    let names: Vec<&std::ffi::CStr> = device.extensions().iter().map(|n| n.as_c_str()).collect();
    names.contains(&ash::ext::graphics_pipeline_library::NAME)
        && names.contains(&ash::khr::pipeline_library::NAME)
}

/// `vkCreateGraphicsPipelines` of `info` through the device's pipeline cache, timed, between
/// markers on standard error.
fn create(
    label: &str,
    compiled: &RenderCompiled,
    info: &vk::GraphicsPipelineCreateInfo,
) -> (vk::Pipeline, f64) {
    let core = &compiled.core;
    let creation = crate::cache::creation(core);
    eprintln!("gplprobe-begin {label}");
    let began = Instant::now();
    // SAFETY: the modules, the layout, the libraries and the cache are the device's; the state is
    // the content's, as `RenderCompiled::make` gives it.
    let made = unsafe {
        (core.device).create_graphics_pipelines(creation.handle(), std::slice::from_ref(info), None)
    };
    let ms = began.elapsed().as_secs_f64() * 1e3;
    drop(creation);
    let pipeline = made.unwrap_or_else(|(_, result)| panic!("{label}: {result}"))[0];
    eprintln!("gplprobe-end {label}: {ms:.2} ms");
    (pipeline, ms)
}

/// The library of `parts` of `compiled`'s content, its vertex input interface of `topology`, with
/// `flags` beside the library flag: the state `RenderCompiled::make` gives a whole pipeline at the
/// default raster state, the line class's Bresenham chain included, and of the stages those
/// `parts` take.
fn library_of(
    label: &str,
    compiled: &RenderCompiled,
    parts: vk::GraphicsPipelineLibraryFlagsEXT,
    topology: vk::PrimitiveTopology,
    flags: vk::PipelineCreateFlags,
) -> (vk::Pipeline, f64) {
    use vk::GraphicsPipelineLibraryFlagsEXT as L;
    let fixed = &compiled.fixed;
    let mut subgroups = subgroup_sizes(&compiled.stages);
    let stages: Vec<_> = (stage_infos(&compiled.stages, &mut subgroups).into_iter())
        .filter(|info| match info.stage {
            vk::ShaderStageFlags::VERTEX => parts.contains(L::PRE_RASTERIZATION_SHADERS),
            vk::ShaderStageFlags::FRAGMENT => parts.contains(L::FRAGMENT_SHADER),
            stage => panic!("{label}: a {stage:?} stage"),
        })
        .collect();
    let mut divided = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&fixed.divisors);
    let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&fixed.bindings)
        .vertex_attribute_descriptions(&fixed.attributes);
    if !fixed.divisors.is_empty() {
        vertex_input = vertex_input.push_next(&mut divided);
    }
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let raster = Raster::default();
    let mut rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(raster.clamp || fixed.fold)
        .polygon_mode(vk::PolygonMode::FILL)
        .rasterizer_discard_enable(fixed.discard)
        .line_width(1.0);
    let mut line = vk::PipelineRasterizationLineStateCreateInfoEXT::default()
        .line_rasterization_mode(vk::LineRasterizationModeEXT::BRESENHAM);
    if !lines_by_device_rule(fixed) {
        rasterization = rasterization.push_next(&mut line);
    }
    let words = fixed.sample_mask.map(|mask| [mask, u32::MAX]);
    let count = fixed.samples.as_raw().div_ceil(32) as usize;
    let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(fixed.samples)
        .alpha_to_coverage_enable(fixed.alpha_to_coverage)
        .alpha_to_one_enable(fixed.alpha_to_one);
    if let Some(words) = &words {
        multisample = multisample.sample_mask(&words[..count.min(words.len())]);
    }
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
    let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&fixed.blends);
    if let Some(op) = fixed.logic_op {
        blend = blend.logic_op_enable(true).logic_op(op);
    }
    let states: Vec<vk::DynamicState> = (DYNAMIC.iter().copied())
        .chain(
            fixed
                .discard
                .then_some(vk::DynamicState::RASTERIZER_DISCARD_ENABLE),
        )
        .collect();
    let dynamic_states = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&fixed.colors)
        .depth_attachment_format(fixed.depth)
        .stencil_attachment_format(fixed.stencil);
    let mut subset = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(parts);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags | vk::PipelineCreateFlags::LIBRARY_KHR)
        .push_next(&mut rendering)
        .push_next(&mut subset)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic_states)
        .layout(compiled.core.layout);
    create(label, compiled, &info)
}

/// The pipeline linked from `libraries`, with `flags`.
fn link(
    label: &str,
    compiled: &RenderCompiled,
    libraries: &[vk::Pipeline],
    flags: vk::PipelineCreateFlags,
) -> (vk::Pipeline, f64) {
    let fixed = &compiled.fixed;
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&fixed.colors)
        .depth_attachment_format(fixed.depth)
        .stencil_attachment_format(fixed.stencil);
    let mut linked = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .push_next(&mut rendering)
        .push_next(&mut linked)
        .layout(compiled.core.layout);
    create(label, compiled, &info)
}

/// The two classes' pipelines of `state`'s content made as `arm` makes them, each create's
/// milliseconds by its step; the probe's own pipelines destroyed after.
fn arm_of(label: &str, arm: Arm, state: &RenderPipelineState) -> [Steps; 2] {
    use vk::GraphicsPipelineLibraryFlagsEXT as L;
    use vk::PrimitiveTopology as T;
    let compiled = &state.inner.compiled;
    if arm == Arm::Whole {
        let counters = &compiled.core.counters;
        let nanos = || counters.metrics().pipeline_creation_nanos;
        eprintln!("gplprobe-begin {label} triangle whole");
        let before = nanos();
        state
            .finish_pipeline()
            .expect("the triangle class's pipeline");
        let triangle = (nanos() - before) as f64 / 1e6;
        eprintln!("gplprobe-end {label} triangle whole: {triangle:.2} ms");
        eprintln!("gplprobe-begin {label} lines whole");
        let before = nanos();
        (compiled.pipeline(T::LINE_LIST, Raster::default(), false))
            .expect("the line class's pipeline");
        let lines = (nanos() - before) as f64 / 1e6;
        eprintln!("gplprobe-end {label} lines whole: {lines:.2} ms");
        return [vec![("whole", triangle)], vec![("whole", lines)]];
    }
    let (kept, linking) = match arm {
        Arm::Optimized => (
            vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT,
            vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT,
        ),
        _ => (
            vk::PipelineCreateFlags::empty(),
            vk::PipelineCreateFlags::empty(),
        ),
    };
    let part = |step: &'static str, parts, topology| {
        let (made, ms) = library_of(
            &format!("{label} {step}"),
            compiled,
            parts,
            topology,
            compiled.flags | kept,
        );
        (made, (step, ms))
    };
    let parts = [
        ("vertex input", L::VERTEX_INPUT_INTERFACE),
        ("pre-rasterization", L::PRE_RASTERIZATION_SHADERS),
        ("fragment shader", L::FRAGMENT_SHADER),
        ("fragment output", L::FRAGMENT_OUTPUT_INTERFACE),
    ];
    let (libraries, mut triangle): (Vec<vk::Pipeline>, Steps) = (parts.iter())
        .map(|&(step, parts)| part(step, parts, T::TRIANGLE_LIST))
        .unzip();
    let (linked_triangle, ms) = link(
        &format!("{label} triangle link"),
        compiled,
        &libraries,
        compiled.flags | linking,
    );
    triangle.push(("link", ms));
    let (lines_input, step) = part("vertex input", L::VERTEX_INPUT_INTERFACE, T::LINE_LIST);
    let shared = [lines_input, libraries[1], libraries[2], libraries[3]];
    let (linked_lines, ms) = link(
        &format!("{label} lines link"),
        compiled,
        &shared,
        compiled.flags | linking,
    );
    let lines = vec![step, ("link", ms)];
    for pipeline in [linked_triangle, linked_lines]
        .into_iter()
        .chain(libraries)
        .chain([lines_input])
    {
        // SAFETY: the pipeline is the probe's, of the device, and no command buffer records it.
        unsafe { compiled.core.device.destroy_pipeline(pipeline, None) };
    }
    [triangle, lines]
}

/// The median of `values`.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// See the module's documentation. Run under `METAL2VULKAN_TEST_UNVALIDATED=1` with the driver's
/// disk cache off (`MESA_SHADER_CACHE_DISABLE=true`) for the times, and once under
/// `RADV_DEBUG=shaderstats` for the shaders each create compiled.
#[test]
#[ignore]
fn library_links_print_per_card() {
    let Some(many) = library(&engine_dir().join("grd_half_many_samples.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            many.function(name).expect("the function"),
        ))
    };
    let mut descriptor = RenderPipelineDescriptor::new(function("grd_many_vertex"));
    descriptor.fragment = Some(function("grd_half_many_samples"));
    for color in &mut descriptor.color_attachments[..2] {
        *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    }
    let instance = crate::tests::validation::instance(&[]);
    let devices = devices_of_the_cfgs_kind(&instance);
    assert!(!devices.is_empty(), "no device of this cfg's kind");
    let arms = [Arm::Whole, Arm::Fast, Arm::Optimized];
    for (name, physical) in &devices {
        let device =
            Device::new(physical, options()).unwrap_or_else(|error| panic!("{name}: {error}"));
        if !enabled(name, &device) {
            eprintln!("gplprobe: {name}: no graphics pipeline libraries; nothing timed");
            continue;
        }
        drop(device);
        let mut rows = Vec::new();
        for round in 1..=3 {
            for at in 0..arms.len() {
                let arm = arms[(at + round - 1) % arms.len()];
                for case in ["plain", "4:2:2"] {
                    let device = Device::new(physical, options())
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    // The device's own first work done, so no internal make runs beside the
                    // creates.
                    device.core().pool.await_internals();
                    within("the seed", || device.core().caches.is_seeded());
                    let plain = (device.new_render_pipeline_state(&descriptor, |samplers| {
                        Ok((0..samplers.len() as u32).collect())
                    }))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let state = match case {
                        "plain" => plain,
                        _ => {
                            let chroma = crate::kernel_map::Chroma {
                                slots: [0, 1 << 3],
                                handles: false,
                            };
                            (plain.for_draws(&device, (0, [0; 2], chroma)))
                                .unwrap_or_else(|error| panic!("{name}: {case}: {error}"))
                        }
                    };
                    let label = format!("{name}: {case}: {arm:?} round {round}:");
                    let [triangle, lines] = arm_of(&label, arm, &state);
                    eprintln!(
                        "gplprobe-row {label} triangle {triangle:?} = {:.2} ms; lines {lines:?} = {:.2} ms",
                        Row::total(&triangle),
                        Row::total(&lines),
                    );
                    rows.push(Row {
                        case,
                        arm,
                        triangle,
                        lines,
                    });
                    drop(state);
                    drop(device);
                }
            }
        }
        for case in ["plain", "4:2:2"] {
            let of = |arm: Arm, class: fn(&Row) -> &Steps| {
                median(
                    (rows.iter())
                        .filter(|row| row.case == case && row.arm == arm)
                        .map(|row| Row::total(class(row)))
                        .collect(),
                )
            };
            for arm in arms {
                eprintln!(
                    "gplprobe-median {name}: {case}: {arm:?}: triangle {:.2} ms, lines {:.2} ms",
                    of(arm, |row| &row.triangle),
                    of(arm, |row| &row.lines),
                );
            }
            let whole = of(Arm::Whole, |row| &row.lines);
            for arm in [Arm::Fast, Arm::Optimized] {
                eprintln!(
                    "gplprobe-ratio {name}: {case}: lines whole / lines {arm:?} = {:.1}",
                    whole / of(arm, |row| &row.lines),
                );
            }
        }
    }
}
