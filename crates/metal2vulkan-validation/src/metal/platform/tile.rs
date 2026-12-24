//! Tile execution, coverage initialization, and threadgroup-memory layout.

use super::{
    make_render_targets, mtl_size, set_color_attachments, threads_per_threadgroup_total,
    threads_per_threadgroup_within_limit, Execution, OutputAttachments, StageSlots, TablePipeline,
    Texture,
};
use crate::case::{AuthoredCase, ImplicitImageblockCoverage};
use crate::gpu::compile;
use crate::metal::MetalRunError;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLColorWriteMask, MTLCommandEncoder, MTLDevice, MTLLibrary, MTLPipelineOption,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLRenderStages, MTLTexture,
    MTLTileRenderPipelineDescriptor,
};
use std::collections::BTreeMap;

/// Execute a kernel-based tile function whose implicit imageblock fields alias render-pass
/// color attachments. Metal exposes this ABI through a tile render pipeline, not a compute
/// pipeline; using the latter would compile the function but leave its attachment storage
/// unbound.
pub(super) fn execute_tile(execution: Execution<'_>) -> Result<Vec<u8>, MetalRunError> {
    let Execution {
        context,
        case,
        resources,
        ..
    } = execution;
    let device = execution.device();
    let loaded = execution.load(&[])?;
    let render_targets = make_render_targets(device, &context.queue, resources, false)?;
    let dispatch = case
        .dispatch
        .as_ref()
        .ok_or_else(|| "tile kernel case has no dispatch".to_string())?;

    let pipeline_descriptor = MTLTileRenderPipelineDescriptor::new();
    unsafe { pipeline_descriptor.setTileFunction(&loaded.function) };
    unsafe { pipeline_descriptor.setRasterSampleCount(1) };
    // `threadgroupSizeMatchesTileSize` lets Metal pick the threadgroup for the tile function
    // instead of taking the one the case authored. A tile function with an *explicit*
    // imageblock is sized from that imageblock rather than from the render pass, so Metal
    // caps `maxTotalThreadsPerThreadgroup` far below the authored tile -- 4 instead of 256 for
    // a 16x16 tile whose imageblock is 16 bytes a sample. `dispatchThreadsPerTile` past that
    // cap is dropped with no error and a `Completed` command buffer, so the case reads back
    // its own authored bytes. Pin the threadgroup to what the case dispatches and let Metal
    // size the pipeline from the function.
    pipeline_descriptor.setThreadgroupSizeMatchesTileSize(false);
    pipeline_descriptor
        .setRequiredThreadsPerThreadgroup(mtl_size(dispatch.threads_per_threadgroup));
    // The limit is the required size's threads, the limit Metal answers for such a pipeline it
    // compiles for the first time. Metal keeps a tile pipeline it has compiled and returns it for
    // a later descriptor of the same function that differs only in `requiredThreadsPerThreadgroup`,
    // in this process or a later one, with the first pipeline's limit (measured on an M3 Max,
    // macOS 27.0.1). A case's limit would then follow whichever case of its function ran first:
    // the 8x8 case of a fixture got 16 after its 4x4 case. The descriptor's own limit separates
    // the pipelines, so each threadgroup size gets a pipeline of its own.
    pipeline_descriptor.setMaxTotalThreadsPerThreadgroup(threads_per_threadgroup_total(
        dispatch.threads_per_threadgroup,
        "Metal tile",
    )?);
    if let Some(linked) = &loaded.linked.descriptor {
        pipeline_descriptor.setLinkedFunctions(Some(linked));
    }
    let pipeline_attachments = pipeline_descriptor.colorAttachments();
    for (index, texture) in &render_targets {
        let attachment = unsafe { pipeline_attachments.objectAtIndexedSubscript(*index as usize) };
        attachment.setPixelFormat(texture.pixelFormat());
    }
    let pipeline = compile::bounded("tile render pipeline creation", || {
        device.newRenderPipelineStateWithTileDescriptor_options_reflection_error(
            &pipeline_descriptor,
            MTLPipelineOption::None,
            None,
        )
    })
    .map_err(|error| {
        super::pipelines::pipeline_failure(device, "create tile render pipeline", &error)
    })?;
    // Refuse a dispatch past the pipeline's limit before any encoder exists: an encoder dropped
    // without `endEncoding` aborts the process.
    threads_per_threadgroup_within_limit(
        dispatch.threads_per_threadgroup,
        pipeline.maxTotalThreadsPerThreadgroup(),
        "Metal tile",
    )?;
    let coverage_pipeline = make_tile_coverage_pipeline(device, &render_targets)?;
    let mut made = loaded.make(TablePipeline::Render(&pipeline, MTLRenderStages::Tile))?;

    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    set_color_attachments(&pass, &render_targets);
    let imageblock = case.imageblock.as_ref().ok_or_else(|| {
        "implicit imageblock tile kernel has no imageblock dimensions".to_string()
    })?;
    if imageblock.implicit_coverage != Some(ImplicitImageblockCoverage::FullSingleSample) {
        return Err("implicit imageblock tile kernel requires full_single_sample coverage".into());
    }
    pass.setTileWidth(imageblock.dimensions[0] as usize);
    pass.setTileHeight(imageblock.dimensions[1] as usize);
    // The tile memory a render pass reserves defaults to what its colour attachments need. A
    // tile function with an explicit imageblock can need more -- 24 bytes a sample against the
    // 18 that rgba16+rgba16+r16 attachments imply -- and Metal then refuses the pipeline on
    // the encoder. The pipeline knows the number it needs, so ask it.
    pass.setImageblockSampleLength(pipeline.imageblockSampleLength());
    pass.setRenderTargetWidth(dispatch.grid[0] as usize);
    pass.setRenderTargetHeight(dispatch.grid[1] as usize);
    let threadgroup_layout = tile_threadgroup_memory_layout(case)?;
    if let Some((_, total)) = threadgroup_layout.last() {
        pass.setThreadgroupMemoryLength(*total);
    }

    let (command_buffer, encoder) = execution.render_encoder(&pass)?;
    encoder.setRenderPipelineState(&coverage_pipeline);
    unsafe { encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
    encoder.setRenderPipelineState(&pipeline);
    made.bind(StageSlots::Tile(&encoder), &BTreeMap::new())?;
    for ((binding, length), (offset, _)) in case
        .threadgroup_memory
        .iter()
        .map(|resource| (resource.binding, resource.length))
        .zip(&threadgroup_layout)
    {
        unsafe {
            encoder.setThreadgroupMemoryLength_offset_atIndex(
                length as usize,
                *offset,
                binding as usize,
            )
        };
    }
    encoder.dispatchThreadsPerTile(mtl_size(dispatch.threads_per_threadgroup));
    encoder.endEncoding();
    made.run(&command_buffer, "Metal tile dispatch")?;
    Ok(made.output(OutputAttachments {
        colors: &render_targets,
        ..OutputAttachments::default()
    })?)
}

fn make_tile_coverage_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    render_targets: &[(u32, Texture)],
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
    let source = NSString::from_str(
        r#"
#include <metal_stdlib>
using namespace metal;
struct CoverageVertex { float4 position [[position]]; };
vertex CoverageVertex metal2vulkan_tile_coverage_vertex(uint id [[vertex_id]]) {
    const float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    return CoverageVertex { float4(positions[id], 0.0, 1.0) };
}
fragment half4 metal2vulkan_tile_coverage_fragment() { return half4(0.0h); }
"#,
    );
    let library = compile::bounded("tile coverage library compilation", || {
        device.newLibraryWithSource_options_error(&source, None)
    })
    .map_err(|error| format!("compile tile coverage pipeline: {error}"))?;
    let vertex = library
        .newFunctionWithName(&NSString::from_str("metal2vulkan_tile_coverage_vertex"))
        .ok_or_else(|| "generated tile coverage library has no vertex function".to_string())?;
    let fragment = library
        .newFunctionWithName(&NSString::from_str("metal2vulkan_tile_coverage_fragment"))
        .ok_or_else(|| "generated tile coverage library has no fragment function".to_string())?;
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(&vertex));
    descriptor.setFragmentFunction(Some(&fragment));
    let attachments = descriptor.colorAttachments();
    for (index, texture) in render_targets {
        let attachment = unsafe { attachments.objectAtIndexedSubscript(*index as usize) };
        attachment.setPixelFormat(texture.pixelFormat());
        attachment.setWriteMask(MTLColorWriteMask::None);
    }
    compile::bounded("tile coverage pipeline creation", || {
        device.newRenderPipelineStateWithDescriptor_error(&descriptor)
    })
    .map_err(|error| format!("create tile coverage pipeline: {error}"))
}

fn tile_threadgroup_memory_layout(case: &AuthoredCase) -> Result<Vec<(usize, usize)>, String> {
    let mut end = 0usize;
    case.threadgroup_memory
        .iter()
        .map(|resource| {
            let offset = end;
            end = end
                .checked_add(resource.length as usize)
                .ok_or_else(|| "tile threadgroup-memory length overflows".to_string())?;
            let result = (offset, end);
            end = end
                .checked_add(15)
                .map(|value| value & !15)
                .ok_or_else(|| "tile threadgroup-memory alignment overflows".to_string())?;
            Ok(result)
        })
        .collect()
}
