//! The runtime's own kernels (`metal2vulkan::pipeline::OwnKernel`) and draws
//! (`metal2vulkan::pipeline::own_draw`): each made once a device, at its first use, from the
//! translator's modules for the device's profile, through the device's one pipeline cache and its
//! pipeline layout (counted as a pipeline made, in `Metrics::pipelines_created` and the
//! `pipelines` gauge), and destroyed with the device.
//!
//! A draw's pipeline is made for one [`DrawKey`]: its write, and the format and samples of the
//! attachment it renders into, dynamic rendering's. They are bounded: ten writes, a device's depth
//! and stencil formats Metal's formats take or the one format of a colour texel's bytes, and its
//! sample counts.
//!
//! A kernel that reads an image of the runtime's own, which no index of set 1 names, reads it
//! through a set 1 of its own that holds that image alone ([`Reads`]).

use crate::cache::Key;
use crate::counters::{FirstUse, Gauge, OWN};
use crate::device::{lock, Core};
use crate::each_pixel::each_pixel;
use crate::error::Error;
use crate::pass::MAX_COLOR_ATTACHMENTS;
use crate::pipeline::made_through_cache;
use crate::times::host_time;
use ash::vk;
use metal2vulkan::metal::PixelFormat;
use metal2vulkan::pipeline::{
    own_clear_draw, own_draw, own_kernel, own_level_draw, own_stencil_draw, own_ycbcr_draw,
    LevelSource, LevelTexels, OwnDrawModules, OwnKernel, SampleAspect, SampleBytes, SampleWrite,
    TexelBytes, YCbCrDraw,
};
use std::sync::{Mutex, MutexGuard};

/// What one of the runtime's own draws is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawKey {
    pub(crate) write: SampleWrite,
    /// The format of the attachment it renders into.
    pub(crate) format: vk::Format,
    /// The attachment's samples, one bit.
    pub(crate) samples: vk::SampleCountFlags,
}

/// What a draw that makes a texture's level from the one above it is made for: the texture's
/// element, the format of the attachment, and the word its texels are stored as, where they are. As
/// many as the colour formats a device filters and renders, for each of the three elements.
type LevelKey = (LevelSource, vk::Format, LevelTexels);

/// What a draw that stores a bit of a fragment function's stencil outputs is made for: the format
/// of the stencil attachment, and its samples.
type StencilKey = (vk::Format, vk::SampleCountFlags);

/// What a draw that clears a colour of a pass is made for ([`crate::drawn_clears`]): the formats of
/// the pass's attachments, one sample each, and which color attachment it writes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClearKey {
    /// As `Pass::formats`, undefined past its last.
    colors: [vk::Format; MAX_COLOR_ATTACHMENTS],
    count: u8,
    depth: vk::Format,
    stencil: vk::Format,
    color: u8,
}

/// How many such draws a device makes: a pass past them keeps its load's clear.
pub(crate) const CLEAR_DRAWS: usize = 64;

impl ClearKey {
    /// The draw into color attachment `color` of a rendering of `colors`, at most
    /// [`MAX_COLOR_ATTACHMENTS`], and of `depth` and `stencil`, undefined for none.
    pub(crate) fn new(
        colors: &[vk::Format],
        [depth, stencil]: [vk::Format; 2],
        color: u8,
    ) -> ClearKey {
        ClearKey {
            colors: std::array::from_fn(|at| colors.get(at).copied().unwrap_or_default()),
            count: colors.len() as u8,
            depth,
            stencil,
            color,
        }
    }
}

impl DrawKey {
    /// The draws that write one region of the attachment, each its bit ([`SampleBytes::BIT_AT`],
    /// 8 for none), stencil reference and stencil write mask: for a stencil written by bits the
    /// draw that clears it, then one a bit; else one.
    pub(crate) fn draws(self) -> Vec<(u32, u32, u32)> {
        match self.write {
            SampleWrite::StencilBit => std::iter::once((8, 0, 0xff))
                .chain((0..8).map(|bit| (bit, 0xff, 1 << bit)))
                .collect(),
            _ => vec![(8, 0, 0xff)],
        }
    }
}

/// How `core`'s device writes the samples of `aspect`: a stencil through its export where the
/// device has it, else bit by bit.
pub(crate) fn sample_write(core: &Core, aspect: SampleAspect) -> SampleWrite {
    match aspect {
        SampleAspect::Depth16 => SampleWrite::Depth16,
        SampleAspect::Depth24 => SampleWrite::Depth24,
        SampleAspect::Depth32 => SampleWrite::Depth32,
        SampleAspect::Color(texel) => SampleWrite::Color(texel),
        SampleAspect::Stencil => match core.translator.profile().fragment().stencil_export {
            true => SampleWrite::StencilExport,
            false => SampleWrite::StencilBit,
        },
    }
}

/// The unsigned integer format of the bytes of a colour texel, Metal's and Vulkan's, which the
/// runtime's own work reads and renders a multisample image's samples in, whatever its format.
pub(crate) fn units_format(texel: TexelBytes) -> (PixelFormat, vk::Format) {
    match texel {
        TexelBytes::One => (PixelFormat::R8Uint, vk::Format::R8_UINT),
        TexelBytes::Two => (PixelFormat::R16Uint, vk::Format::R16_UINT),
        TexelBytes::Four => (PixelFormat::R32Uint, vk::Format::R32_UINT),
        TexelBytes::Eight => (PixelFormat::RG32Uint, vk::Format::R32G32_UINT),
        TexelBytes::Sixteen => (PixelFormat::RGBA32Uint, vk::Format::R32G32B32A32_UINT),
    }
}

/// The parameter block of the runtime's own work over the samples of a region ([`SampleBytes`]).
#[derive(Clone, Copy)]
pub(crate) struct SampleRun {
    /// The device address of the region's first unit.
    pub(crate) address: u64,
    /// The bytes from one row's first unit to the next's.
    pub(crate) row: u32,
    pub(crate) origin: [u32; 2],
    pub(crate) size: [u32; 2],
    pub(crate) samples: u32,
    /// The kernel's: the image's element of set 1's sampled-image array, and its slice there.
    pub(crate) element: u32,
    pub(crate) slice: u32,
    /// The bit a [`SampleWrite::StencilBit`] draw writes.
    pub(crate) bit: u32,
}

impl SampleRun {
    /// The block's bytes.
    pub(crate) fn block(&self) -> [u8; SampleBytes::BYTES as usize] {
        let mut block = [0; SampleBytes::BYTES as usize];
        let mut put = |at: u32, bytes: &[u8]| {
            block[at as usize..][..bytes.len()].copy_from_slice(bytes);
        };
        put(SampleBytes::ADDRESS_AT, &self.address.to_le_bytes());
        for (at, value) in [
            (SampleBytes::ROW_AT, self.row),
            (SampleBytes::ORIGIN_AT, self.origin[0]),
            (SampleBytes::ORIGIN_AT + 4, self.origin[1]),
            (SampleBytes::WIDTH_AT, self.size[0]),
            (SampleBytes::SAMPLES_AT, self.samples),
            (SampleBytes::TEXTURE_AT, self.element),
            (SampleBytes::BIT_AT, self.bit),
            (SampleBytes::LAYER_AT, self.slice),
            (SampleBytes::HEIGHT_AT, self.size[1]),
        ] {
            put(at, &value.to_le_bytes());
        }
        block
    }
}

/// The stencil state of the runtime's own draws into a stencil attachment: each fragment replaces,
/// under the write mask and with the reference recorded before the draw ([`REPLACED`]).
const REPLACES: vk::StencilOpState = vk::StencilOpState {
    fail_op: vk::StencilOp::KEEP,
    pass_op: vk::StencilOp::REPLACE,
    depth_fail_op: vk::StencilOp::KEEP,
    compare_op: vk::CompareOp::ALWAYS,
    compare_mask: 0xff,
    write_mask: 0xff,
    reference: 0,
};

/// The dynamic states of [`REPLACES`].
const REPLACED: [vk::DynamicState; 2] = [
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
];

/// A device's own kernels and draws made so far: each with its modules and its pipeline.
#[derive(Default)]
pub(crate) struct OwnKernels {
    made: Mutex<Vec<(OwnKernel, vk::ShaderModule, vk::Pipeline)>>,
    drawn: Mutex<Vec<(DrawKey, [vk::ShaderModule; 2], vk::Pipeline)>>,
    ycbcr: Mutex<Vec<(YCbCrDraw, [vk::ShaderModule; 2], vk::Pipeline)>>,
    levels: Mutex<Vec<(LevelKey, [vk::ShaderModule; 2], vk::Pipeline)>>,
    stencils: Mutex<Vec<(StencilKey, [vk::ShaderModule; 2], vk::Pipeline)>>,
    /// At most [`CLEAR_DRAWS`].
    clears: Mutex<Vec<(ClearKey, [vk::ShaderModule; 2], vk::Pipeline)>>,
    /// Held by the thread that makes one of `clears`.
    making_clear: Mutex<()>,
    /// Made at the first use ([`OwnKernels::reads`]).
    reads: Mutex<Option<Reads>>,
}

/// What the runtime's own kernels read an image of its own through: a set of set 1's place that
/// holds one sampled image at binding 0, where a kernel's sampled-image array is, so the kernel
/// reads the image at index 0 of it; the pipeline layout of that set and the push range; and the
/// kernels made with it. One use at a time writes the set and waits for its work before the next.
pub(crate) struct Reads {
    /// Set 0's layout, of no binding, and set 1's.
    sets: [vk::DescriptorSetLayout; 2],
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) layout: vk::PipelineLayout,
    made: Vec<(OwnKernel, vk::ShaderModule, vk::Pipeline)>,
}

impl Reads {
    /// The layouts, the pool and the set, of `core`'s device; what was made is destroyed where a
    /// later call fails.
    fn new(core: &Core) -> Result<Reads, Error> {
        let mut reads = Reads {
            sets: [vk::DescriptorSetLayout::null(); 2],
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            made: Vec::new(),
        };
        match reads.make(core) {
            Ok(()) => Ok(reads),
            Err(error) => {
                // SAFETY: nothing uses what was made.
                unsafe { reads.destroy(core) };
                Err(error)
            }
        }
    }

    fn make(&mut self, core: &Core) -> Result<(), Error> {
        let device = &core.device;
        let image = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        for (layout, bindings) in self.sets.iter_mut().zip([&[][..], &image[..]]) {
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
            // SAFETY: the device is live.
            *layout = unsafe { device.create_descriptor_set_layout(&info, None) }
                .map_err(Error::vulkan("vkCreateDescriptorSetLayout"))?;
        }
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: the device is live.
        self.pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateDescriptorPool"))?;
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&self.sets[1..]);
        // SAFETY: the pool holds the one set, of the layout.
        let sets = unsafe { device.allocate_descriptor_sets(&info) }
            .map_err(Error::vulkan("vkAllocateDescriptorSets"))?;
        self.set = sets[0];
        // The one push field of the runtime's own kernels: their block's device address.
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 8,
        }];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&self.sets)
            .push_constant_ranges(&push);
        // SAFETY: the set layouts are the device's.
        self.layout = unsafe { device.create_pipeline_layout(&info, None) }
            .map_err(Error::vulkan("vkCreatePipelineLayout"))?;
        Ok(())
    }

    /// `kernel`'s pipeline of this layout, made now where it is not yet.
    ///
    /// Err: as [`OwnKernels::pipeline`].
    pub(crate) fn pipeline(
        &mut self,
        core: &Core,
        kernel: OwnKernel,
    ) -> Result<vk::Pipeline, Error> {
        kernel_pipeline(core, &mut self.made, kernel, self.layout)
    }

    /// The set's image is `view`, in the general layout.
    ///
    /// # Safety
    ///
    /// No work that uses the set is pending, and the view outlives the work that will.
    pub(crate) unsafe fn hold(&self, core: &Core, view: vk::ImageView) {
        let image = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image);
        // SAFETY: the caller's contract; the set is this one's, of one sampled image.
        unsafe { core.device.update_descriptor_sets(&[write], &[]) };
    }

    /// # Safety
    ///
    /// No command buffer that used any of it is pending, and none uses it again.
    unsafe fn destroy(&mut self, core: &Core) {
        let device = &core.device;
        // SAFETY: the caller's contract; a null handle is destroyed as nothing.
        unsafe {
            for (_, module, pipeline) in self.made.drain(..) {
                device.destroy_pipeline(pipeline, None);
                device.destroy_shader_module(module, None);
                core.counters.fall(Gauge::Pipelines);
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            for layout in self.sets {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// `words` as a shader module of `core`'s device.
fn module(core: &Core, words: &[u32]) -> Result<vk::ShaderModule, Error> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: the words are the translator's SPIR-V for the device's profile.
    unsafe { core.device.create_shader_module(&info, None) }.map_err(|result| Error::Vulkan {
        call: "vkCreateShaderModule",
        result,
    })
}

/// The calling thread waited since `began` for a pipeline of the runtime's own.
fn waited(core: &Core, began: u64) {
    (core.counters).first_use_wait(FirstUse::Own, host_time().saturating_sub(began));
}

/// `kernel`'s pipeline of `layout` among `made`, made now where it is not yet
/// ([`OwnKernels::pipeline`]).
fn kernel_pipeline(
    core: &Core,
    made: &mut Vec<(OwnKernel, vk::ShaderModule, vk::Pipeline)>,
    kernel: OwnKernel,
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, Error> {
    if let Some(&(_, _, pipeline)) = made.iter().find(|(held, ..)| *held == kernel) {
        return Ok(pipeline);
    }
    crate::submit::hand_over();
    let began = host_time();
    let words = own_kernel(kernel, core.translator.profile()).map_err(Error::translation)?;
    let module = module(core, &words)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let (key, call) = (Some(Key::of(&words)), "vkCreateComputePipelines");
    let pipeline = made_through_cache(core, &OWN, key, call, |cache, feedback| {
        let info = info.push_next(feedback);
        // SAFETY: the module, the layout and the cache are the device's; the feedback is
        // Vulkan 1.3's.
        unsafe { core.device.create_compute_pipelines(cache, &[info], None) }
    });
    match pipeline {
        Ok(pipeline) => {
            made.push((kernel, module, pipeline));
            waited(core, began);
            Ok(pipeline)
        }
        Err(error) => {
            // SAFETY: no pipeline was made of the module.
            unsafe { core.device.destroy_shader_module(module, None) };
            Err(error)
        }
    }
}

/// What a draw's pipeline of the runtime's own is made with, past its modules
/// ([`draw_pipeline`]).
struct DrawStates<'a> {
    /// What the states differ by among the pipelines of one pair of modules: the format of the
    /// attachment it renders into, undefined where the modules state it, and its samples.
    of: (vk::Format, vk::SampleCountFlags),
    /// Where it writes one color attachment and leaves the rendering's others as they are, which,
    /// and the format of each of the rendering's attachments.
    alone: Option<(u8, &'a [vk::Format])>,
    multisample: vk::PipelineMultisampleStateCreateInfo<'a>,
    depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'a>,
    /// The formats of the attachments it renders into.
    rendering: vk::PipelineRenderingCreateInfo<'a>,
    /// Its dynamic states beside the viewport and the scissor.
    dynamic: &'a [vk::DynamicState],
    layout: vk::PipelineLayout,
}

/// The pipeline of one draw of the runtime's own, of `words`, with its two modules: one triangle
/// with no vertex input, every colour attachment written whole and unblended, or one alone.
///
/// Err: [`Error::Vulkan`] where a module or the pipeline cannot be made.
fn draw_pipeline(
    core: &Core,
    words: &OwnDrawModules,
    states: DrawStates<'_>,
) -> Result<([vk::ShaderModule; 2], vk::Pipeline), Error> {
    let vertex = module(core, &words.vertex)?;
    let fragment = match module(core, &words.fragment) {
        Ok(fragment) => fragment,
        Err(error) => {
            // SAFETY: no pipeline was made of the module.
            unsafe { core.device.destroy_shader_module(vertex, None) };
            return Err(error);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment)
            .name(c"main"),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let written = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let written: Vec<_> = (0..states.rendering.color_attachment_count)
        .map(|at| match states.alone {
            Some((color, _)) if u32::from(color) != at => Default::default(),
            _ => written,
        })
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&written);
    let dynamic = [
        &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR][..],
        states.dynamic,
    ]
    .concat();
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut rendering = states.rendering;
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&states.multisample)
        .depth_stencil_state(&states.depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(states.layout)
        .push_next(&mut rendering);
    let call = "vkCreateGraphicsPipelines";
    let (format, samples) = states.of;
    let mut key = (Key::of(&words.vertex).with(Key::of(&words.fragment)))
        .and(format.as_raw() as u64)
        .and(u64::from(samples.as_raw()));
    for format in states.alone.iter().flat_map(|(_, formats)| *formats) {
        key = key.and(format.as_raw() as u64);
    }
    let pipeline = made_through_cache(core, &OWN, Some(key), call, |cache, feedback| {
        let info = info.push_next(feedback);
        // SAFETY: the modules, the layout and the cache are the device's; the rendering's formats
        // are the attachments', which render the states' samples; the feedback is Vulkan 1.3's.
        unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
    });
    match pipeline {
        Ok(pipeline) => Ok(([vertex, fragment], pipeline)),
        Err(error) => {
            // SAFETY: no pipeline was made of the modules.
            unsafe {
                core.device.destroy_shader_module(vertex, None);
                core.device.destroy_shader_module(fragment, None);
            }
            Err(error)
        }
    }
}

/// A device's [`Reads`], held by one caller.
pub(crate) struct OwnReads<'a>(MutexGuard<'a, Option<Reads>>);

impl std::ops::Deref for OwnReads<'_> {
    type Target = Reads;
    fn deref(&self) -> &Reads {
        (self.0.as_ref()).expect("made as it was taken")
    }
}

impl std::ops::DerefMut for OwnReads<'_> {
    fn deref_mut(&mut self) -> &mut Reads {
        (self.0.as_mut()).expect("made as it was taken")
    }
}

impl OwnKernels {
    /// What a kernel reads an image of the runtime's own through, made now where it is not yet,
    /// for the caller alone until it lets go of it.
    ///
    /// Err: [`Error::Vulkan`] where a layout, the pool or the set cannot be made.
    pub(crate) fn reads(&self, core: &Core) -> Result<OwnReads<'_>, Error> {
        let mut reads = lock(&self.reads);
        if reads.is_none() {
            *reads = Some(Reads::new(core)?);
        }
        Ok(OwnReads(reads))
    }

    /// `kernel`'s pipeline on `core`'s device, made now where it is not yet: the calling thread
    /// waits for it, a first-use wait, as another that asks meanwhile does.
    ///
    /// Err: [`Error::Translation`] where the translator makes no module of it for the device's
    /// profile; [`Error::Vulkan`] where the module or the pipeline cannot be made.
    pub(crate) fn pipeline(&self, core: &Core, kernel: OwnKernel) -> Result<vk::Pipeline, Error> {
        kernel_pipeline(core, &mut lock(&self.made), kernel, core.layout)
    }

    /// The pipeline of the draw `key` on `core`'s device, made now where it is not yet, as
    /// [`pipeline`](Self::pipeline) makes a kernel's. It draws one triangle (`VertexIndex` 0 to 2,
    /// no vertex input) into dynamic rendering's depth attachment (the depth writes: depth
    /// test `ALWAYS`, depth writes on), stencil attachment (the stencil writes: stencil test
    /// `ALWAYS`, pass `REPLACE`, its write mask and reference dynamic) or one colour attachment
    /// (a colour texel's bytes, unblended) of `key`'s format and samples, every sample shaded
    /// (`minSampleShading` 1), with the viewport and scissor dynamic.
    ///
    /// Err: [`Error::Translation`] where the translator makes no module of it for the device's
    /// profile; [`Error::Vulkan`] where a module or the pipeline cannot be made.
    pub(crate) fn draw(&self, core: &Core, key: DrawKey) -> Result<vk::Pipeline, Error> {
        let mut drawn = lock(&self.drawn);
        if let Some(&(_, _, pipeline)) = drawn.iter().find(|(held, ..)| *held == key) {
            return Ok(pipeline);
        }
        let began = host_time();
        let words = own_draw(key.write, core.translator.profile()).map_err(Error::translation)?;
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(key.samples)
            .sample_shading_enable(true)
            .min_sample_shading(1.0);
        let (depth, stencil) = match key.write.aspect() {
            SampleAspect::Depth16 | SampleAspect::Depth24 | SampleAspect::Depth32 => (true, false),
            SampleAspect::Stencil => (false, true),
            SampleAspect::Color(_) => (false, false),
        };
        let face = REPLACES;
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth)
            .depth_write_enable(depth)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(stencil)
            .front(face)
            .back(face);
        let formats = [key.format];
        let rendering = vk::PipelineRenderingCreateInfo::default();
        let rendering = match (depth, stencil) {
            (true, _) => rendering.depth_attachment_format(key.format),
            (_, true) => rendering.stencil_attachment_format(key.format),
            (false, false) => rendering.color_attachment_formats(&formats),
        };
        let states = DrawStates {
            of: (key.format, key.samples),
            alone: None,
            multisample,
            depth_stencil,
            rendering,
            dynamic: match stencil {
                true => &REPLACED,
                false => &[],
            },
            layout: core.layout,
        };
        let (modules, pipeline) = draw_pipeline(core, &words, states)?;
        drawn.push((key, modules, pipeline));
        waited(core, began);
        Ok(pipeline)
    }

    /// Fullscreen helper pipeline for [`YCbCrDraw`] (`RGB8_444_2P` and `RGB8_420_2P` render target
    /// load/store, and the converted formats' loads).
    pub(crate) fn ycbcr_draw(&self, core: &Core, draw: YCbCrDraw) -> Result<vk::Pipeline, Error> {
        let mut list = lock(&self.ycbcr);
        if let Some(&(_, _, pipeline)) = list.iter().find(|(held, ..)| *held == draw) {
            return Ok(pipeline);
        }
        let began = host_time();
        let words = own_ycbcr_draw(draw, core.translator.profile()).map_err(Error::translation)?;
        let (formats, layout): (&[vk::Format], _) = match draw {
            YCbCrDraw::StoreRgb84442p => {
                (&[vk::Format::R8_UNORM, vk::Format::R8G8_UNORM], core.layout)
            }
            YCbCrDraw::StoreRgb84202pLuma => (&[vk::Format::R8_UNORM], core.layout),
            YCbCrDraw::StoreRgb84202pChroma => (&[vk::Format::R8G8_UNORM], core.layout),
            YCbCrDraw::LoadRgb84442p | YCbCrDraw::LoadRgb84202p | YCbCrDraw::LoadConverted(_) => (
                &[vk::Format::R16G16B16A16_SFLOAT],
                core.planes_layout.unwrap_or(core.layout),
            ),
        };
        let states = DrawStates {
            of: (vk::Format::UNDEFINED, vk::SampleCountFlags::TYPE_1),
            alone: None,
            multisample: vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1),
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default(),
            rendering: vk::PipelineRenderingCreateInfo::default().color_attachment_formats(formats),
            dynamic: &[],
            layout,
        };
        let (modules, pipeline) = draw_pipeline(core, &words, states)?;
        list.push((draw, modules, pipeline));
        waited(core, began);
        Ok(pipeline)
    }

    /// The pipeline of the draw that makes a level of a texture from the one above it, or the
    /// resolve of a pass's samples
    /// (`metal2vulkan::pipeline::own_level_draw`), made for `key` at its first use.
    ///
    /// Err: as [`draw`](Self::draw).
    pub(crate) fn level_draw(&self, core: &Core, key: LevelKey) -> Result<vk::Pipeline, Error> {
        let mut list = lock(&self.levels);
        if let Some(&(_, _, pipeline)) = list.iter().find(|(held, ..)| *held == key) {
            return Ok(pipeline);
        }
        let began = host_time();
        let (source, format, texels) = key;
        let words = own_level_draw(source, texels, core.translator.profile())
            .map_err(Error::translation)?;
        let formats = [format];
        let states = DrawStates {
            of: (format, vk::SampleCountFlags::TYPE_1),
            alone: None,
            multisample: vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1),
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default(),
            rendering: vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats),
            dynamic: &[],
            layout: core.layout,
        };
        let (modules, pipeline) = draw_pipeline(core, &words, states)?;
        list.push((key, modules, pipeline));
        waited(core, began);
        Ok(pipeline)
    }

    /// The pipeline of the draws that store the bits of a fragment function's stencil outputs into
    /// a stencil attachment of `key` (`metal2vulkan::pipeline::own_stencil_draw`), made at its
    /// first use, a sample each fragment's, its write mask and reference dynamic.
    ///
    /// Err: as [`draw`](Self::draw).
    pub(crate) fn stencil_draw(&self, core: &Core, key: StencilKey) -> Result<vk::Pipeline, Error> {
        let mut list = lock(&self.stencils);
        if let Some(&(_, _, pipeline)) = list.iter().find(|(held, ..)| *held == key) {
            return Ok(pipeline);
        }
        let began = host_time();
        let (format, samples) = key;
        let multisampled = samples != vk::SampleCountFlags::TYPE_1;
        let words = own_stencil_draw(multisampled, core.translator.profile())
            .map_err(Error::translation)?;
        let states = DrawStates {
            of: key,
            alone: None,
            multisample: vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(samples)
                .sample_shading_enable(multisampled)
                .min_sample_shading(1.0),
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default()
                .stencil_test_enable(true)
                .front(REPLACES)
                .back(REPLACES),
            rendering: vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(format),
            dynamic: &REPLACED,
            layout: core.layout,
        };
        let (modules, pipeline) = draw_pipeline(core, &words, states)?;
        list.push((key, modules, pipeline));
        waited(core, began);
        Ok(pipeline)
    }

    /// The pipeline of the draw that clears the colour `key` names, null where none was made
    /// ([`make_clear_draw`](Self::make_clear_draw)): a lookup, which waits for no make.
    pub(crate) fn clear_draw(&self, key: &ClearKey) -> vk::Pipeline {
        (lock(&self.clears).iter())
            .find(|(held, ..)| held == key)
            .map_or(vk::Pipeline::null(), |&(_, _, pipeline)| pipeline)
    }

    /// Makes [`clear_draw`](Self::clear_draw)'s pipeline of `key` where it is not made, one past
    /// [`CLEAR_DRAWS`] never: a draw that writes that color attachment whole, unblended, with the
    /// colour in the push range (`metal2vulkan::pipeline::own_clear_draw`), and no other, tests and
    /// writes neither depth nor stencil, and is shaded by the pixel (`crate::each_pixel`). One
    /// thread makes at a time.
    ///
    /// Err: as [`draw`](Self::draw).
    pub(crate) fn make_clear_draw(&self, core: &Core, key: ClearKey) -> Result<(), Error> {
        let _making = lock(&self.making_clear);
        if self.clear_draw(&key) != vk::Pipeline::null() || lock(&self.clears).len() == CLEAR_DRAWS
        {
            return Ok(());
        }
        let mut words = own_clear_draw(key.color.into(), core.translator.profile())
            .map_err(Error::translation)?;
        words.fragment = each_pixel(words.fragment);
        let colors = &key.colors[..usize::from(key.count)];
        let formats = [colors, &[key.depth, key.stencil]].concat();
        let states = DrawStates {
            of: (
                key.colors[usize::from(key.color)],
                vk::SampleCountFlags::TYPE_1,
            ),
            alone: Some((key.color, &formats)),
            multisample: vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1),
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default(),
            rendering: vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(colors)
                .depth_attachment_format(key.depth)
                .stencil_attachment_format(key.stencil),
            dynamic: &[],
            layout: core.layout,
        };
        let (modules, pipeline) = draw_pipeline(core, &words, states)?;
        lock(&self.clears).push((key, modules, pipeline));
        Ok(())
    }

    /// Destroys every kernel and draw made.
    ///
    /// # Safety
    ///
    /// No command buffer that used one is pending, and none is used again.
    pub(crate) unsafe fn destroy(&self, core: &Core) {
        if let Some(mut reads) = lock(&self.reads).take() {
            // SAFETY: the caller's contract.
            unsafe { reads.destroy(core) };
        }
        for (_, module, pipeline) in lock(&self.made).drain(..) {
            // SAFETY: the caller's contract.
            unsafe {
                core.device.destroy_pipeline(pipeline, None);
                core.device.destroy_shader_module(module, None);
            }
            core.counters.fall(Gauge::Pipelines);
        }
        let (mut drawn, mut ycbcr) = (lock(&self.drawn), lock(&self.ycbcr));
        let drawn = drawn
            .drain(..)
            .map(|(_, modules, pipeline)| (modules, pipeline));
        let ycbcr = ycbcr
            .drain(..)
            .map(|(_, modules, pipeline)| (modules, pipeline));
        let mut levels = lock(&self.levels);
        let levels = levels
            .drain(..)
            .map(|(_, modules, pipeline)| (modules, pipeline));
        let mut stencils = lock(&self.stencils);
        let stencils = stencils
            .drain(..)
            .map(|(_, modules, pipeline)| (modules, pipeline));
        let mut clears = lock(&self.clears);
        let clears = clears
            .drain(..)
            .map(|(_, modules, pipeline)| (modules, pipeline));
        for (modules, pipeline) in (drawn.chain(ycbcr).chain(levels).chain(stencils)).chain(clears)
        {
            // SAFETY: the caller's contract.
            unsafe {
                core.device.destroy_pipeline(pipeline, None);
                for module in modules {
                    core.device.destroy_shader_module(module, None);
                }
            }
            core.counters.fall(Gauge::Pipelines);
        }
    }
}
