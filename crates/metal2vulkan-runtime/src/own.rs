//! The runtime's own kernels (`metal2vulkan::pipeline::OwnKernel`) and draws
//! (`metal2vulkan::pipeline::own_draw`): each made once a device, at its first use, from the
//! translator's modules for the device's profile, through the device's one pipeline cache and its
//! pipeline layout (counted as a pipeline made, in `Metrics::pipelines_created` and the
//! `pipelines` gauge), and destroyed with the device.
//!
//! A draw's pipeline is made for one [`DrawKey`]: its write, and the format and samples of the
//! depth or stencil attachment it renders into, dynamic rendering's. They are bounded: three
//! writes, a device's depth and stencil formats Metal's formats take, and its sample counts.

use crate::counters::Gauge;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::pipeline::made_through_cache;
use ash::vk;
use metal2vulkan::pipeline::{
    own_draw, own_kernel, own_ycbcr_draw, OwnKernel, SampleWrite, YCbCrDraw,
};
use std::sync::Mutex;

/// What one of the runtime's own draws is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawKey {
    pub(crate) write: SampleWrite,
    /// The format of the depth or stencil attachment it renders into.
    pub(crate) format: vk::Format,
    /// The attachment's samples, one bit.
    pub(crate) samples: vk::SampleCountFlags,
}

/// A device's own kernels and draws made so far: each with its modules and its pipeline.
#[derive(Default)]
pub(crate) struct OwnKernels {
    made: Mutex<Vec<(OwnKernel, vk::ShaderModule, vk::Pipeline)>>,
    drawn: Mutex<Vec<(DrawKey, [vk::ShaderModule; 2], vk::Pipeline)>>,
    ycbcr: Mutex<Vec<(YCbCrDraw, [vk::ShaderModule; 2], vk::Pipeline)>>,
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

impl OwnKernels {
    /// `kernel`'s pipeline on `core`'s device, made now where it is not yet: the calling thread
    /// waits for it, a first-use wait, as another that asks meanwhile does.
    ///
    /// Err: [`Error::Translation`] where the translator makes no module of it for the device's
    /// profile; [`Error::Vulkan`] where the module or the pipeline cannot be made.
    pub(crate) fn pipeline(&self, core: &Core, kernel: OwnKernel) -> Result<vk::Pipeline, Error> {
        let mut made = lock(&self.made);
        if let Some(&(_, _, pipeline)) = made.iter().find(|(held, ..)| *held == kernel) {
            return Ok(pipeline);
        }
        let words = own_kernel(kernel, core.translator.profile()).map_err(Error::translation)?;
        let module = module(core, &words)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(core.layout);
        let pipeline = made_through_cache(core, "vkCreateComputePipelines", |cache, feedback| {
            let info = info.push_next(feedback);
            // SAFETY: the module, the layout and the cache are the device's; the feedback is
            // Vulkan 1.3's.
            unsafe { core.device.create_compute_pipelines(cache, &[info], None) }
        });
        match pipeline {
            Ok(pipeline) => {
                made.push((kernel, module, pipeline));
                Ok(pipeline)
            }
            Err(error) => {
                // SAFETY: no pipeline was made of the module.
                unsafe { core.device.destroy_shader_module(module, None) };
                Err(error)
            }
        }
    }

    /// The pipeline of the draw `key` on `core`'s device, made now where it is not yet, as
    /// [`pipeline`](Self::pipeline) makes a kernel's. It draws one triangle (`VertexIndex` 0 to 2,
    /// no vertex input) into dynamic rendering's depth attachment ([`SampleWrite::Depth16`]: depth
    /// test `ALWAYS`, depth writes on) or stencil attachment (the stencil writes: stencil test
    /// `ALWAYS`, pass `REPLACE`, its write mask and reference dynamic) of `key`'s format and
    /// samples, every sample shaded (`minSampleShading` 1), with the viewport and scissor dynamic
    /// and no colour attachment.
    ///
    /// Err: [`Error::Translation`] where the translator makes no module of it for the device's
    /// profile; [`Error::Vulkan`] where a module or the pipeline cannot be made.
    pub(crate) fn draw(&self, core: &Core, key: DrawKey) -> Result<vk::Pipeline, Error> {
        let mut drawn = lock(&self.drawn);
        if let Some(&(_, _, pipeline)) = drawn.iter().find(|(held, ..)| *held == key) {
            return Ok(pipeline);
        }
        let words = own_draw(key.write, core.translator.profile()).map_err(Error::translation)?;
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
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(key.samples)
            .sample_shading_enable(true)
            .min_sample_shading(1.0);
        let depth = key.write == SampleWrite::Depth16;
        let face = vk::StencilOpState {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::REPLACE,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
            compare_mask: 0xff,
            write_mask: 0xff,
            reference: 0,
        };
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth)
            .depth_write_enable(depth)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(!depth)
            .front(face)
            .back(face);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        let mut dynamic = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        if !depth {
            dynamic.extend([
                vk::DynamicState::STENCIL_WRITE_MASK,
                vk::DynamicState::STENCIL_REFERENCE,
            ]);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering = match depth {
            true => vk::PipelineRenderingCreateInfo::default().depth_attachment_format(key.format),
            false => {
                vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(key.format)
            }
        };
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(core.layout)
            .push_next(&mut rendering);
        let pipeline = made_through_cache(core, "vkCreateGraphicsPipelines", |cache, feedback| {
            let info = info.push_next(feedback);
            // SAFETY: the modules, the layout and the cache are the device's; the rendering's
            // formats are the attachment's, which renders `key`'s samples; the feedback is
            // Vulkan 1.3's.
            unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
        });
        match pipeline {
            Ok(pipeline) => {
                drawn.push((key, [vertex, fragment], pipeline));
                Ok(pipeline)
            }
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

    /// Fullscreen helper pipeline for [`YCbCrDraw`] (`RGB8_444_2P` and `RGB8_420_2P` render target
    /// load/store, and the converted formats' loads).
    pub(crate) fn ycbcr_draw(&self, core: &Core, draw: YCbCrDraw) -> Result<vk::Pipeline, Error> {
        let mut list = lock(&self.ycbcr);
        if let Some(&(_, _, pipeline)) = list.iter().find(|(held, ..)| *held == draw) {
            return Ok(pipeline);
        }
        let words = own_ycbcr_draw(draw, core.translator.profile()).map_err(Error::translation)?;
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
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let att_blend = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let blends_store = [att_blend, att_blend];
        let blends_load = [att_blend];
        let formats_store = [vk::Format::R8_UNORM, vk::Format::R8G8_UNORM];
        let formats_load = [vk::Format::R16G16B16A16_SFLOAT];
        let formats_luma = [vk::Format::R8_UNORM];
        let formats_chroma = [vk::Format::R8G8_UNORM];
        let (attachments, formats, layout): (
            &[vk::PipelineColorBlendAttachmentState],
            &[vk::Format],
            vk::PipelineLayout,
        ) = match draw {
            YCbCrDraw::StoreRgb84442p => (&blends_store, &formats_store, core.layout),
            YCbCrDraw::StoreRgb84202pLuma => (&blends_load, &formats_luma, core.layout),
            YCbCrDraw::StoreRgb84202pChroma => (&blends_load, &formats_chroma, core.layout),
            YCbCrDraw::LoadRgb84442p | YCbCrDraw::LoadRgb84202p | YCbCrDraw::LoadConverted(_) => (
                &blends_load,
                &formats_load,
                core.planes_layout.unwrap_or(core.layout),
            ),
        };
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        let pipeline = made_through_cache(core, "vkCreateGraphicsPipelines", |cache, feedback| {
            let info = info.push_next(feedback);
            // SAFETY: the modules, layout and cache are the device's; the feedback is Vulkan
            // 1.3's.
            unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
        });
        match pipeline {
            Ok(pipeline) => {
                list.push((draw, [vertex, fragment], pipeline));
                Ok(pipeline)
            }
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

    /// Destroys every kernel and draw made.
    ///
    /// # Safety
    ///
    /// No command buffer that used one is pending, and none is used again.
    pub(crate) unsafe fn destroy(&self, core: &Core) {
        for (_, module, pipeline) in lock(&self.made).drain(..) {
            // SAFETY: the caller's contract.
            unsafe {
                core.device.destroy_pipeline(pipeline, None);
                core.device.destroy_shader_module(module, None);
            }
            core.counters.fall(Gauge::Pipelines);
        }
        for (_, modules, pipeline) in lock(&self.drawn).drain(..) {
            // SAFETY: the caller's contract.
            unsafe {
                core.device.destroy_pipeline(pipeline, None);
                for module in modules {
                    core.device.destroy_shader_module(module, None);
                }
            }
            core.counters.fall(Gauge::Pipelines);
        }
        for (_, modules, pipeline) in lock(&self.ycbcr).drain(..) {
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
