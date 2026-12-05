//! A probe of graphics pipeline libraries (`VK_EXT_graphics_pipeline_library`, which the floor
//! does not hold), run by hand once per card (`--run-ignored only`), asserting nothing about time:
//! what a content's line-class `VkPipeline` costs after its triangle-class one, made whole as the
//! runtime makes each today and linked from libraries, and how each draws.
//!
//! The contents: `grd_many_vertex` with `grd_half_many_samples`, 40 samples of each of its eight
//! textures through one runtime sampler, into two `RGBA16Float` colours, its
//! `inputPrimitiveTopology` unset (plain); the same descriptor's content lowered for a 4:2:2
//! texture at fragment texture 3, its 40 sites decoded (4:2:2); and `dic_full_screen` with
//! `dic_post_process`, whose vertex function reads two `[[stage_in]]` attributes from buffers 0
//! and 5, into one `RGBA16Float` colour (attributes). Each content of each arm of each round is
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
//!
//! Then each arm draws through the runtime's render encoder into a 1920 by 1080 frame, a library
//! arm's linked pipelines put in the content's cells, where a draw finds them as it finds the ones
//! the runtime makes: after a command buffer that binds everything and draws nothing, the wall
//! time of a command buffer of the first triangle draw (a strip of the frame's corners), then of
//! the first line draw (a strip of the same corners, 20 instances), then of a second triangle
//! draw, each recorded, committed and waited for, and each into a 16 by 16 viewport, so the GPU's
//! share of it is small; then, once the GPU has drawn for 300 ms, the median of three readings of
//! the GPU time of one triangle draw over the whole frame, read in bands of rows, a command buffer
//! each, and of one line strip, read from a line draw of as many instances, up to 20, as take
//! about 150 ms. The pipelines the runtime made during the draws are printed too: none, where the
//! draws took the arm's own.

use super::{
    lines_by_device_rule, stage_infos, subgroup_sizes, Gauge, Main, Raster, RenderCompiled, DYNAMIC,
};
use crate::kernel_map::Chroma;
use crate::tests::command::on_device::{each_device_with, within};
use crate::tests::draw::on_device::{floats, library};
use crate::tests::{devices_of_the_cfgs_kind, no_constexpr_samplers};
use crate::{
    Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue, Device,
    DeviceExtension, DeviceOptions, Error, FunctionDescriptor, IndexClass, IndexGrant, LoadAction,
    MemoryClass, PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
    RenderPipelineDescriptor, RenderPipelineState, SamplerDescriptor, SamplerMinMagFilter,
    SamplerState, ScissorRect, StageSource, StorageMode, Texture, TextureDescriptor, TextureType,
    TextureUsage, Viewport,
};
use ash::vk;
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
use metal2vulkan::metal::{DataType, VertexFormat};
use metal2vulkan::pipeline::{
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan_devtools::engine_dir;
use std::time::{Duration, Instant};

/// The frame's width and height.
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The side of each sampled texture.
const SIDE: u32 = 512;
/// The command buffers of a GPU time's median.
const RUNS: usize = 3;
/// The instances of a line draw.
const LINE_INSTANCES: u32 = 20;
/// The viewport of the first draws.
const SMALL: Viewport = Viewport {
    origin_x: 0.0,
    origin_y: 0.0,
    width: 16.0,
    height: 16.0,
    znear: 0.0,
    zfar: 1.0,
};
/// How long the GPU draws before its times are read.
const WARM: Duration = Duration::from_millis(300);

/// A content the probe makes and draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Plain,
    Chroma,
    Attributes,
}

impl Case {
    fn label(self) -> &'static str {
        match self {
            Case::Plain => "plain",
            Case::Chroma => "4:2:2",
            Case::Attributes => "attributes",
        }
    }
}

/// How an arm makes the two classes' pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Whole,
    Fast,
    Optimized,
}

/// Creates by their step, each with its milliseconds.
type Steps = Vec<(&'static str, f64)>;

/// One arm's milliseconds: the triangle class's creates, then the line class's, each by its step;
/// the wall time of the first triangle draw's command buffer, of the first line draw's and of the
/// second triangle draw's; and the GPU time of a triangle draw and of a line draw.
struct Row {
    case: Case,
    arm: Arm,
    triangle: Steps,
    lines: Steps,
    first: [f64; 3],
    gpu: [f64; 2],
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
            stage => panic!("{label}: a stage {:#x}", stage.as_raw()),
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

/// The two classes' pipelines of `content` made as `arm` makes them, each create's milliseconds by
/// its step. A library arm's linked pipelines go into the content's cells, where its draws find
/// them as they find the ones the runtime makes, counted as the runtime counts its own; and the
/// content frees them with its own, in order: the linked ones first, then the libraries, which it
/// holds in later cells no draw takes (the point class at raster states the probe never sets), so each
/// library outlives the pipelines linked from it.
fn arm_of(label: &str, arm: Arm, content: &RenderPipelineState) -> [Steps; 2] {
    use vk::GraphicsPipelineLibraryFlagsEXT as L;
    use vk::PrimitiveTopology as T;
    let compiled = &content.inner.compiled;
    let counters = &compiled.core.counters;
    if arm == Arm::Whole {
        let nanos = || counters.metrics().pipeline_creation_nanos;
        eprintln!("gplprobe-begin {label} triangle whole");
        let before = nanos();
        (content.finish_pipeline()).expect("the triangle class's pipeline");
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
        let label = format!("{label} {step}");
        let (made, ms) = library_of(&label, compiled, parts, topology, compiled.flags | kept);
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
    let flags = compiled.flags | linking;
    let (linked_triangle, ms) = link(
        &format!("{label} triangle link"),
        compiled,
        &libraries,
        flags,
    );
    triangle.push(("link", ms));
    let (lines_input, step) = part("vertex input", L::VERTEX_INPUT_INTERFACE, T::LINE_LIST);
    let shared = [lines_input, libraries[1], libraries[2], libraries[3]];
    let (linked_lines, ms) = link(&format!("{label} lines link"), compiled, &shared, flags);
    let lines = vec![step, ("link", ms)];
    let cells = &compiled.cells;
    let place = |cell: &Main, pipeline| {
        assert!(
            cell.made.set(pipeline).is_ok(),
            "{label}: a cell's pipeline was made before the link"
        );
        counters.rise(Gauge::Pipelines);
    };
    place(&cells.primary, linked_triangle);
    place(
        &cells.later_cell(T::LINE_LIST, Raster::default()),
        linked_lines,
    );
    for (at, library) in libraries.into_iter().chain([lines_input]).enumerate() {
        let raster = Raster {
            clamp: at & 1 != 0,
            lines: at & 2 != 0,
            positions: at & 4 != 0,
        };
        place(&cells.later_cell(T::POINT_LIST, raster), library);
    }
    [triangle, lines]
}

/// The frame the probe draws into and what its draws bind, made once per device.
struct Scene {
    queue: CommandQueue,
    /// The two `RGBA16Float` colours, 1920 by 1080.
    colors: [Texture; 2],
    /// Eight `RGBA8Unorm` textures, `SIDE` a side, at indices 1 to 8.
    textures: Vec<Texture>,
    /// A `GBGR422` texture, `SIDE` a side, at index 9, over the buffer beside it.
    chroma: Texture,
    _chroma_bytes: Buffer,
    /// A linear sampler state at index 1.
    sampler: SamplerState,
    /// The frame's corners, a float4 position each and a float2 coordinate each.
    vertices: [Buffer; 2],
    _grants: Vec<IndexGrant>,
}

/// A Shared buffer holding `bytes`, in a block of its own.
fn shared(name: &str, device: &Device, bytes: &[u8]) -> Buffer {
    let len = bytes.len() as u64;
    let block =
        (device.take_block(MemoryClass::Shared, len)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let buffer =
        (device.new_buffer(block.id, 0, len, None)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let contents = buffer.contents().expect("a Shared buffer");
    // SAFETY: the buffer holds `len` bytes, and no work is pending on it.
    unsafe { (bytes.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), bytes.len()) };
    buffer
}

impl Scene {
    fn new(name: &str, device: &Device) -> Scene {
        let grants = [(IndexClass::Texture, 9), (IndexClass::Sampler, 1)]
            .map(|(class, count)| {
                (device.grant_indices(class, 1, count)).unwrap_or_else(|e| panic!("{name}: {e}"))
            })
            .into();
        let mut d = SamplerDescriptor::new();
        d.min_filter = SamplerMinMagFilter::Linear;
        d.mag_filter = SamplerMinMagFilter::Linear;
        let sampler = (device.new_sampler_state(&d, 1)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let textures = (1..=8)
            .map(|index| {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            })
            .collect();
        let pitch = 2 * u64::from(SIDE);
        let chroma_bytes = shared(
            name,
            device,
            &vec![0x80; (pitch * u64::from(SIDE)) as usize],
        );
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::GBGR422, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_READ;
        let chroma = (chroma_bytes.new_texture(&d, Some(9), 0, pitch))
            .unwrap_or_else(|e| panic!("{name}: GBGR422: {e}"));
        let colors = [0, 1].map(|_| {
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA16Float,
                WIDTH,
                HEIGHT,
            );
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"))
        });
        let corners = [
            -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0,
        ];
        let coordinates = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let vertices = [
            shared(name, device, &floats(&corners)),
            shared(name, device, &floats(&coordinates)),
        ];
        Scene {
            queue: device.new_command_queue(4).expect("a queue"),
            colors,
            textures,
            chroma,
            _chroma_bytes: chroma_bytes,
            sampler,
            vertices,
            _grants: grants,
        }
    }

    /// A pass over the frame's colours `case`'s state renders into, each cleared.
    fn pass(&self, case: Case) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let count = match case {
            Case::Attributes => 1,
            _ => 2,
        };
        for (at, color) in (d.color_attachments.iter_mut())
            .zip(&self.colors)
            .take(count)
        {
            at.texture = Some(color.clone());
            at.load_action = LoadAction::Clear;
            at.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
        }
        d
    }

    /// `base` and what `case` draws with bound, then `draws`.
    fn record(
        &self,
        encoder: &mut RenderCommandEncoder,
        (case, base): (Case, &RenderPipelineState),
        draws: Draws,
    ) -> Result<(), Error> {
        encoder.set_render_pipeline_state(base)?;
        if let Some(viewport) = draws.viewport {
            encoder.set_viewport(viewport)?;
        }
        if let Some((y, height)) = draws.rows {
            encoder.set_scissor_rect(ScissorRect {
                x: 0,
                y: u64::from(y),
                width: u64::from(WIDTH),
                height: u64::from(height),
            });
        }
        match case {
            Case::Attributes => {
                encoder.set_vertex_buffer(Some(&self.vertices[0]), 0, 0)?;
                encoder.set_vertex_buffer(Some(&self.vertices[1]), 0, 5)?;
                encoder.set_fragment_texture(Some(&self.textures[0]), 0)?;
            }
            _ => {
                for (slot, texture) in (0..).zip(&self.textures) {
                    let texture = match (case, slot) {
                        (Case::Chroma, 3) => &self.chroma,
                        _ => texture,
                    };
                    encoder.set_fragment_texture(Some(texture), slot)?;
                }
                let scale = [1.0 / WIDTH as f32, 1.0 / HEIGHT as f32, 1.0, 0.0];
                encoder.set_fragment_bytes(&floats(&scale), 0)?;
            }
        }
        encoder.set_fragment_sampler_state(Some(&self.sampler), 0)?;
        for _ in 0..draws.count {
            encoder.draw_primitives(draws.primitive, 0, 4, draws.instances, 0)?;
        }
        Ok(())
    }

    /// A command buffer of [`record`](Self::record)'s pass, committed and complete with no
    /// error.
    fn run(&self, name: &str, drawn: (Case, &RenderPipelineState), draws: Draws) -> CommandBuffer {
        let command_buffer = self.queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&self.pass(drawn.0)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        (self.record(&mut encoder, drawn, draws)).unwrap_or_else(|e| panic!("{name}: {e}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        (command_buffer.wait_until_completed()).expect("a wait outside a scheduled handler");
        if let Some(error) = command_buffer.error() {
            panic!("{name}: the command buffer's error {error:?}");
        }
        command_buffer
    }

    /// The GPU nanoseconds of a command buffer of `draws`.
    fn gpu_nanos(&self, name: &str, drawn: (Case, &RenderPipelineState), draws: Draws) -> u64 {
        let done = self.run(name, drawn, draws);
        (done.gpu_end_time()).saturating_sub(done.gpu_start_time())
    }
}

/// One command buffer's draws: `count` draws of `primitive` over the frame's four corners,
/// `instances` each, into `viewport` where not the whole frame, shading the rows `rows` holds
/// (the first and the count) where not every row.
#[derive(Clone, Copy)]
struct Draws {
    primitive: PrimitiveType,
    instances: u32,
    count: usize,
    viewport: Option<Viewport>,
    rows: Option<(u32, u32)>,
}

/// A strip of the frame's corners, once.
const TRIANGLES: Draws = Draws {
    primitive: PrimitiveType::TriangleStrip,
    instances: 1,
    count: 1,
    viewport: None,
    rows: None,
};
/// A strip of the same corners, `LINE_INSTANCES` times.
const LINES: Draws = Draws {
    primitive: PrimitiveType::LineStrip,
    instances: LINE_INSTANCES,
    ..TRIANGLES
};
/// The GPU time a band of a triangle read is made to take, and the rows of the band that
/// measures it.
const BAND: Duration = Duration::from_millis(150);
const PROBE_ROWS: u32 = 8;

/// The draws of `drawn` (its case, and the state its encoder takes): the first draws' wall
/// milliseconds and a draw's GPU milliseconds, as the module's documentation says; and the
/// pipelines the runtime made during them. A triangle draw's GPU time is read band by band, each
/// band a command buffer of its own of rows that take about `BAND` (from a draw of `PROBE_ROWS`
/// rows), summed over the frame's rows, so no command buffer runs long on a slow GPU.
fn draws_of(
    label: &str,
    device: &Device,
    scene: &Scene,
    drawn: (Case, &RenderPipelineState),
) -> ([f64; 3], [f64; 2], u64) {
    let made = || device.counters().metrics().pipelines_created;
    let before = made();
    let small = |draws: Draws| Draws {
        viewport: Some(SMALL),
        ..draws
    };
    scene.run(
        label,
        drawn,
        Draws {
            count: 0,
            ..small(TRIANGLES)
        },
    );
    let wall = |draws: Draws| {
        let began = Instant::now();
        scene.run(label, drawn, small(draws));
        began.elapsed().as_secs_f64() * 1e3
    };
    let first = [wall(TRIANGLES), wall(LINES), wall(TRIANGLES)];
    let rows = |y, height| Draws {
        rows: Some((y, height)),
        ..TRIANGLES
    };
    let probe = scene.gpu_nanos(label, drawn, rows(0, PROBE_ROWS)).max(1);
    let band = (u128::from(PROBE_ROWS) * BAND.as_nanos() / u128::from(probe))
        .clamp(u128::from(PROBE_ROWS), u128::from(HEIGHT)) as u32;
    let frame = || -> u64 {
        (0..HEIGHT)
            .step_by(band as usize)
            .map(|y| scene.gpu_nanos(label, drawn, rows(y, band.min(HEIGHT - y))))
            .sum()
    };
    let warming = Instant::now();
    while warming.elapsed() < WARM {
        scene.gpu_nanos(label, drawn, rows(0, band));
    }
    let read = |nanos: &dyn Fn() -> u64| {
        let mut times: Vec<u64> = (0..RUNS).map(|_| nanos()).collect();
        times.sort_unstable();
        times[RUNS / 2] as f64 / 1e6
    };
    // A line draw of as many instances, up to `LINE_INSTANCES`, as take about `BAND`, from a draw
    // of one; its time read a strip's.
    let one = Draws {
        instances: 1,
        ..LINES
    };
    let strip = scene.gpu_nanos(label, drawn, one).max(1);
    let instances =
        (BAND.as_nanos() / u128::from(strip)).clamp(1, u128::from(LINE_INSTANCES)) as u32;
    let lines = Draws { instances, ..LINES };
    let gpu = [
        read(&frame),
        read(&|| scene.gpu_nanos(label, drawn, lines)) / f64::from(instances),
    ];
    eprintln!(
        "gplprobe-band {label} {band} rows a band ({probe} ns for {PROBE_ROWS} rows); \
         {instances} line strips a draw ({strip} ns for one)"
    );
    (first, gpu, made() - before)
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
    let (Some(many), Some(post)) = (
        library(&engine_dir().join("grd_half_many_samples.ll")),
        library(&engine_dir().join("dic_post_process.ll")),
    ) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            many.function(name).expect("the function"),
        ))
    };
    let mut grd = RenderPipelineDescriptor::new(function("grd_many_vertex"));
    grd.fragment = Some(function("grd_half_many_samples"));
    for color in &mut grd.color_attachments[..2] {
        *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    }
    // `dic_post_process`' state as `tests::render` makes it: its bool constants 0 false, 1 true,
    // 3 false and 4 true, attribute 0 a float4 from buffer 0 at stride 16 and attribute 1 a
    // float2 from buffer 5 at stride 8.
    let bool_of = |on: bool| FunctionConstantValue::new(DataType::Bool, [u8::from(on)]);
    let constants = FunctionConstantValues::defaults()
        .with_index(0, bool_of(false))
        .with_index(1, bool_of(true))
        .with_index(3, bool_of(false))
        .with_index(4, bool_of(true));
    let function = |name| {
        let mut f = FunctionDescriptor::new(post.function(name).expect("the function"));
        f.constants = constants.clone();
        f.specialized = true;
        StageSource::Function(f)
    };
    let mut dic = RenderPipelineDescriptor::new(function("dic_full_screen"));
    dic.fragment = Some(function("dic_post_process"));
    dic.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    let mut vertex = VertexDescriptor::new();
    for (attribute, format, buffer, stride) in [
        (0, VertexFormat::Float4, 0, 16),
        (1, VertexFormat::Float2, 5, 8),
    ] {
        (vertex.attributes).insert(attribute, VertexAttributeDescriptor::new(format, 0, buffer));
        (vertex.layouts).insert(buffer, VertexBufferLayoutDescriptor::new(Some(stride)));
    }
    dic.vertex_descriptor = Some(vertex);
    let arms = [Arm::Whole, Arm::Fast, Arm::Optimized];
    let cases = [Case::Plain, Case::Chroma, Case::Attributes];
    each_device_with("library_links", options, |name, instance, device| {
        if !enabled(name, &device) {
            eprintln!("gplprobe: {name}: no graphics pipeline libraries; nothing timed");
            return;
        }
        drop(device);
        let devices = devices_of_the_cfgs_kind(instance);
        let (_, physical) = (devices.iter())
            .find(|(other, _)| other.as_str() == name)
            .expect("the device's physical device");
        let mut rows = Vec::new();
        for round in 1..=3 {
            for at in 0..arms.len() {
                let arm = arms[(at + round - 1) % arms.len()];
                for case in cases {
                    let device = Device::new(physical, options())
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    // The device's own first work done, so no internal make runs beside the
                    // creates.
                    device.core().pool.await_internals();
                    within("the seed", || device.core().caches.is_seeded());
                    let scene = Scene::new(name, &device);
                    let descriptor = match case {
                        Case::Attributes => &dic,
                        _ => &grd,
                    };
                    let base = (device
                        .new_render_pipeline_state(descriptor, no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                    // The content a draw with a 4:2:2 texture at fragment texture 3 takes, which
                    // the device's map of contents holds.
                    let content = match case {
                        Case::Chroma => {
                            let chroma = Chroma {
                                slots: [0, 1 << 3],
                                handles: false,
                            };
                            (base.for_draws(&device, (0, [0; 2], chroma)))
                                .unwrap_or_else(|error| panic!("{name}: {case:?}: {error}"))
                        }
                        _ => base.clone(),
                    };
                    let label = format!("{name}: {}: {arm:?} round {round}:", case.label());
                    let [triangle, lines] = arm_of(&label, arm, &content);
                    let (first, gpu, made) = draws_of(&label, &device, &scene, (case, &base));
                    eprintln!(
                        "gplprobe-row {label} triangle {triangle:?} = {:.2} ms; lines {lines:?} = \
                         {:.2} ms; first draws: triangle {:.2} ms, lines {:.2} ms, second \
                         triangle {:.2} ms; GPU: a triangle draw {:.3} ms, a line strip {:.3} ms; \
                         pipelines the runtime made during the draws {made}",
                        Row::total(&triangle),
                        Row::total(&lines),
                        first[0],
                        first[1],
                        first[2],
                        gpu[0],
                        gpu[1],
                    );
                    rows.push(Row {
                        case,
                        arm,
                        triangle,
                        lines,
                        first,
                        gpu,
                    });
                    drop((content, base, scene));
                    drop(device);
                }
            }
        }
        for case in cases {
            let of = |arm: Arm, value: &dyn Fn(&Row) -> f64| {
                median(
                    (rows.iter())
                        .filter(|row| row.case == case && row.arm == arm)
                        .map(value)
                        .collect(),
                )
            };
            let case = case.label();
            for arm in arms {
                eprintln!(
                    "gplprobe-median {name}: {case}: {arm:?}: creates: triangle {:.2} ms, lines \
                     {:.2} ms; first draws: triangle {:.2} ms, lines {:.2} ms, second triangle \
                     {:.2} ms; GPU: a triangle draw {:.3} ms, a line strip {:.3} ms",
                    of(arm, &|row| Row::total(&row.triangle)),
                    of(arm, &|row| Row::total(&row.lines)),
                    of(arm, &|row| row.first[0]),
                    of(arm, &|row| row.first[1]),
                    of(arm, &|row| row.first[2]),
                    of(arm, &|row| row.gpu[0]),
                    of(arm, &|row| row.gpu[1]),
                );
            }
            let whole = |value: &dyn Fn(&Row) -> f64| of(Arm::Whole, value);
            for arm in [Arm::Fast, Arm::Optimized] {
                eprintln!(
                    "gplprobe-ratio {name}: {case}: {arm:?}: lines create whole / {arm:?} {:.1}; \
                     GPU {arm:?} / whole: triangle {:.3}, lines {:.3}",
                    whole(&|row| Row::total(&row.lines)) / of(arm, &|row| Row::total(&row.lines)),
                    of(arm, &|row| row.gpu[0]) / whole(&|row| row.gpu[0]),
                    of(arm, &|row| row.gpu[1]) / whole(&|row| row.gpu[1]),
                );
            }
        }
    });
}
