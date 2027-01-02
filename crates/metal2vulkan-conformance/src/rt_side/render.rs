//! The rt side's render vocabulary: targets, render pipeline states, depth and stencil states, and
//! one command buffer of passes, read-backs, copies and dispatches ([`RenderWork`]).
//!
//! A pass field or a step the runtime has no counterpart of answers `Unavailable` with its Metal
//! name and ends that piece of the work: its encoder is ended with what came before, as Metal keeps
//! a pass's other commands, and the command buffer still commits. A range setter is its slots set
//! one by one, which is what Metal's range call is.

use super::compute::usage;
use super::{keep, on_a_thread, rows_layout, waited_for, RtSide, QUEUE_COMMAND_BUFFERS, WAIT};
use crate::case::{Answer, Failure, Handle, PassOutcome, Side};
use crate::compute_pass::{ComputePass, ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    let_go, AttachmentPlace, BlitStep, BufferRows, CommitsAt, MeshPipelineSpec, NewFunctions,
    NewPipelines, OnQueue, Released, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, StageFunction, StageLinked, StepResource, TargetSpec, TexelPlace, ViewportRect,
};
use crate::transcript::{Negative, Value};
use crate::values::{
    LoadAction, MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, StoreAction,
    StoreActionOptions, VisibilityResultMode, VisibilityResultType,
};
use crate::work::Plane;
use metal2vulkan::metal::{
    DataType, PatchType, PixelFormat, PrimitiveType, TriangleFillMode, VertexFormat,
};
use metal2vulkan::pipeline::LinkedFunctions;
use metal2vulkan_runtime as rt;

/// A typed error of the runtime as the failure it records.
fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

/// `origin` in the first level and slice of a 2D texture.
fn flat_place(origin: [u32; 2]) -> rt::TexturePlace {
    rt::TexturePlace {
        slice: 0,
        level: 0,
        origin: [origin[0], origin[1], 0],
    }
}

/// The runtime's place for a case's.
const fn texel_place(place: &TexelPlace) -> rt::TexturePlace {
    rt::TexturePlace {
        slice: place.at.slice,
        level: place.at.level,
        origin: [place.origin[0], place.origin[1], place.at.depth_plane],
    }
}

/// The option of a copy that moves `plane`.
fn option_of(plane: Plane) -> Answer<rt::BlitOption> {
    match plane {
        Plane::Whole => Ok(rt::BlitOption::None),
        Plane::Depth => Ok(rt::BlitOption::DepthFromDepthStencil),
        Plane::Stencil => Ok(rt::BlitOption::StencilFromDepthStencil),
        Plane::RowLinearPvrtc => Err(Failure::unavailable("MTLBlitOptionRowLinearPVRTC")),
    }
}

/// Whether `piece` writes from the host where it stands in its list.
fn written_by_the_host(piece: &RenderWork) -> bool {
    matches!(
        piece,
        RenderWork::ModifyBuffer { .. }
            | RenderWork::WriteArguments { .. }
            | RenderWork::ReplaceRegion { .. }
            | RenderWork::ReplaceSlice { .. }
            | RenderWork::EncodeCommand { .. }
            | RenderWork::SetEvent(_)
    )
}

/// Whether the host writes behind something `work` encodes: the pieces a list is cut into then wait
/// for the case's own commit, as the whole list does. What it writes ahead of everything holds none.
fn written_behind(work: &[RenderWork]) -> bool {
    (work.iter().skip_while(|piece| written_by_the_host(piece))).any(written_by_the_host)
}

/// The indirect command buffers whose commands `piece` executes.
fn executed(piece: &RenderWork) -> Vec<Handle> {
    match piece {
        RenderWork::Pass(pass) => (pass.steps.iter())
            .filter_map(|step| match step {
                RenderStep::ExecuteCommands { commands, .. }
                | RenderStep::ExecuteCommandsOfRange { commands, .. } => Some(*commands),
                _ => None,
            })
            .collect(),
        RenderWork::Compute { steps, .. } => (steps.iter())
            .filter_map(|step| match step {
                ComputeStep::ExecuteCommands { commands, .. }
                | ComputeStep::ExecuteCommandsOfRange { commands, .. } => Some(*commands),
                _ => None,
            })
            .collect(),
        RenderWork::ComputeCommands { commands, .. }
        | RenderWork::InheritedComputeCommands { commands, .. }
        | RenderWork::ComputeCommandsOfRange { commands, .. } => vec![*commands],
        _ => Vec::new(),
    }
}

/// What the encoding of a case's command buffer came to.
struct Encoded {
    /// Why each piece of the work was refused, where one was.
    refused: Vec<Option<Failure>>,
    /// The command buffers that hold the work ahead of what the case commits itself, in its order:
    /// none, but where a test has the work cut.
    ahead: Vec<rt::CommandBuffer>,
}

/// What a committed command buffer ended with, waited for within [`WAIT`]. Behind the pieces'
/// refusals come those of the executions it left for its commit or for what the GPU writes, which had
/// answered `Ok`: they are all there once it ended, and of the command buffers its work was cut into
/// each holds its own.
fn ended(command_buffer: &rt::CommandBuffer, encoded: Encoded) -> PassOutcome {
    let Encoded { mut refused, ahead } = encoded;
    let word = waited_for(command_buffer, WAIT);
    for held in ahead.iter().chain([command_buffer]) {
        let late = held.take_refused_executions();
        refused.extend((late.iter()).map(|refused| Some(Failure::of_rt(&refused.error))));
    }
    let Some(word) = word else {
        return PassOutcome {
            refused,
            status: Value::Nothing(Negative::NeverReturned),
            error: None,
        };
    };
    PassOutcome {
        refused,
        status: Value::unit_variant(word),
        error: (command_buffer.error()).map(|error| Value::unit_variant(format!("{error:?}"))),
    }
}

/// The runtime's load action for a case's.
fn load(action: LoadAction) -> Answer<rt::LoadAction> {
    Ok(match action {
        LoadAction::DontCare => rt::LoadAction::DontCare,
        LoadAction::Load => rt::LoadAction::Load,
        LoadAction::Clear => rt::LoadAction::Clear,
    })
}

/// The runtime's store action for a case's.
fn store(action: StoreAction) -> Answer<rt::StoreAction> {
    Ok(match action {
        StoreAction::DontCare => rt::StoreAction::DontCare,
        StoreAction::Store => rt::StoreAction::Store,
        StoreAction::MultisampleResolve => rt::StoreAction::MultisampleResolve,
        StoreAction::StoreAndMultisampleResolve => rt::StoreAction::StoreAndMultisampleResolve,
        StoreAction::Unknown => rt::StoreAction::Unknown,
        StoreAction::CustomSampleDepthStore => rt::StoreAction::CustomSampleDepthStore,
    })
}

/// A depth or stencil attachment's store action options, refused where set: the runtime's
/// attachments have no field for them. A colour attachment's one option,
/// `MTLStoreActionOptionCustomSamplePositions`, is left out, as the program that uses the runtime
/// leaves it out: the samples it keeps the positions of resolve to their average wherever they lie.
fn optionless(options: StoreActionOptions) -> Answer<()> {
    if options != StoreActionOptions::default() {
        return Err(Failure::unavailable("storeActionOptions"));
    }
    Ok(())
}

/// A depth or stencil attachment's place, refused where it names a depth plane, which the
/// runtime's depth and stencil attachments have no field for, and its options as [`optionless`].
fn plain(place: &AttachmentPlace, options: StoreActionOptions) -> Answer<()> {
    if place.depth_plane != 0 {
        return Err(Failure::unavailable("depthPlane"));
    }
    optionless(options)
}

/// The runtime's depth resolve filter for a case's.
fn depth_filter(
    filter: MultisampleDepthResolveFilter,
) -> Answer<rt::MultisampleDepthResolveFilter> {
    Ok(match filter {
        MultisampleDepthResolveFilter::Sample0 => rt::MultisampleDepthResolveFilter::Sample0,
        MultisampleDepthResolveFilter::Min => rt::MultisampleDepthResolveFilter::Min,
        MultisampleDepthResolveFilter::Max => rt::MultisampleDepthResolveFilter::Max,
    })
}

/// The runtime's stencil resolve filter for a case's.
fn stencil_filter(
    filter: MultisampleStencilResolveFilter,
) -> Answer<rt::MultisampleStencilResolveFilter> {
    Ok(match filter {
        MultisampleStencilResolveFilter::Sample0 => rt::MultisampleStencilResolveFilter::Sample0,
        MultisampleStencilResolveFilter::DepthResolvedSample => {
            rt::MultisampleStencilResolveFilter::DepthResolvedSample
        }
    })
}

/// The runtime's viewport of the case's.
fn viewport(rect: &ViewportRect) -> rt::Viewport {
    rt::Viewport {
        origin_x: rect.origin[0],
        origin_y: rect.origin[1],
        width: rect.size[0],
        height: rect.size[1],
        znear: rect.depth[0],
        zfar: rect.depth[1],
    }
}

/// The runtime's scissor rectangle of the case's.
fn scissor(rect: &ScissorBox) -> rt::ScissorRect {
    rt::ScissorRect {
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
    }
}

/// The indices of the samplers of functions that declare none ([`crate::render::NewPipeline`]): those of their reads
/// and writes, which take nothing at their index.
fn no_samplers(samplers: &[rt::NumberedSampler]) -> Result<Vec<u32>, rt::Error> {
    Ok(vec![0; samplers.len()])
}

impl RtSide<'_> {
    /// Lets go of the object `released` names and makes the one its handle names from then on.
    fn release(&mut self, released: Released) -> Answer<()> {
        match released {
            Released::Buffer(handle) => {
                let bytes = vec![0xff; self.held(handle)?.length() as usize];
                self.buffer(&bytes)?;
                let (_, block) = let_go(&mut self.buffers, handle)?;
                self.left_blocks.push(block);
            }
            Released::Texture(handle) => {
                let held = self.held_texture(handle)?.descriptor();
                let format = held.pixel_format.as_raw();
                let mut request =
                    crate::texture::TextureRequest::read_2d(format, held.width, held.height)
                        .used(held.usage);
                request.private = held.storage_mode == rt::StorageMode::Private;
                request.managed = held.storage_mode == rt::StorageMode::Managed;
                self.texture(&request)?;
                let_go(&mut self.textures, handle)?;
            }
            Released::Sampler(handle) => {
                self.sampler(&crate::case::SamplerSpec::new())?;
                let_go(&mut self.samplers, handle)?;
            }
            Released::DepthState(handle) => {
                self.depth_stencil_state(&rt::DepthStencilDescriptor::default())?;
                let_go(&mut self.depth_stencils, handle)?;
            }
            Released::Pipeline { released, other } => {
                let state = (self.render_pipelines.get(other.0 as usize))
                    .cloned()
                    .ok_or_else(|| {
                        Failure::named("NoSuchHandle", format!("pipeline {}", other.0))
                    })?;
                keep(&mut self.render_pipelines, state);
                let_go(&mut self.render_pipelines, released)?;
            }
        }
        Ok(())
    }

    /// Makes the pipelines of `new` and lets go of those their handles named.
    fn make_pipelines(&mut self, new: &NewPipelines) -> Answer<()> {
        enum Made {
            Render(rt::RenderPipelineState),
            Kernel(rt::ComputePipelineState),
        }
        let device = &self.on.device;
        let mut makers = Vec::new();
        for of in &new.pipelines {
            let library = self.held_library(of.library)?;
            makers.push(move || {
                let function = |entry: &str, constant: Option<u32>| {
                    let function = library.function(entry).map_err(|error| {
                        Failure::named("NewFunctionWithName", format!("{error:?}"))
                    })?;
                    let mut function = rt::FunctionDescriptor::new(function);
                    if let Some(constant) = constant {
                        function.constants =
                            crate::function_facts::constant_values(&[ConstantValue {
                                at: ConstantAt::Index(0),
                                data_type: DataType::UInt,
                                bytes: constant.to_le_bytes().to_vec(),
                            }]);
                        function.specialized = true;
                    }
                    Ok::<_, Failure>(rt::StageSource::Function(function))
                };
                match of.functions {
                    NewFunctions::Render {
                        vertex,
                        fragment,
                        color,
                    } => {
                        let mut descriptor =
                            rt::RenderPipelineDescriptor::new(function(vertex, None)?);
                        descriptor.fragment = Some(function(fragment, Some(of.constant))?);
                        descriptor.color_attachments[0] =
                            Some(super::fields::color_descriptor(&color));
                        device
                            .new_render_pipeline_state(&descriptor, no_samplers)
                            .map(Made::Render)
                            .map_err(of_rt)
                    }
                    NewFunctions::Kernel(entry) => {
                        let descriptor =
                            rt::ComputePipelineDescriptor::new(function(entry, Some(of.constant))?);
                        device
                            .new_compute_pipeline_state(&descriptor, no_samplers)
                            .map(Made::Kernel)
                            .map_err(of_rt)
                    }
                }
            });
        }
        let made = crate::render::all_made(new.at_once, makers)?;
        for (of, made) in new.pipelines.iter().zip(made) {
            match made {
                Made::Render(state) => {
                    keep(&mut self.render_pipelines, state);
                    let_go(&mut self.render_pipelines, of.into)?;
                }
                Made::Kernel(state) => {
                    keep(&mut self.pipelines, state);
                    let_go(&mut self.pipelines, of.into)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn held_sampler(&self, handle: Handle) -> Answer<&rt::SamplerState> {
        (self.samplers.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("sampler {}", handle.0)))
    }

    /// `newTextureWithDescriptor:` of a render target: Shared, Managed or Private, multisampled or
    /// of the shape the spec states, at a texture index where a shader reaches it. A target over a
    /// buffer is the buffer's `newTextureWithDescriptor:offset:bytesPerRow:` of one level of 2D,
    /// whose storage is the buffer's. A target in a placement heap is the heap's
    /// `newTextureWithDescriptor:offset:`. A target over a surface's plane is framebuffer-only and
    /// rotated, by Apple's private descriptor setters, which the runtime has no counterpart of:
    /// `setRotation:` where it turns, else `setFramebufferOnly:`.
    pub(super) fn make_target(&mut self, spec: &TargetSpec) -> Answer<Handle> {
        if let Some(plane) = &spec.surface {
            return Err(Failure::unavailable(match plane.rotation {
                0 => "setFramebufferOnly:",
                _ => "setRotation:",
            }));
        }
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            spec.format,
            spec.size[0],
            spec.size[1],
        );
        let mut usage = match spec.rendered {
            true => rt::TextureUsage::RENDER_TARGET,
            false => rt::TextureUsage::empty(),
        };
        if spec.shader_read {
            usage |= rt::TextureUsage::SHADER_READ;
        }
        if spec.shader_write {
            usage |= rt::TextureUsage::SHADER_WRITE;
        }
        if spec.pixel_format_view {
            usage |= rt::TextureUsage::PIXEL_FORMAT_VIEW;
        }
        if spec.unknown_usage {
            usage = rt::TextureUsage::empty();
        }
        descriptor.usage = usage;
        if let Some(over) = &spec.over_buffer {
            if let Some(why) = over.unsafe_stride() {
                return Err(Failure::named("WouldEndMetalsProcess", why));
            }
            let index = self.on.texture_index(spec.format, usage);
            let buffer = self.held(over.buffer)?;
            let texture = (buffer.new_texture(&descriptor, index, over.offset, over.bytes_per_row))
                .map_err(of_rt)?;
            return Ok(self.keep_texture(texture));
        }
        descriptor.storage_mode = match (spec.shared, spec.managed) {
            _ if spec.memoryless => rt::StorageMode::Memoryless,
            (true, _) => rt::StorageMode::Shared,
            (false, true) => rt::StorageMode::Managed,
            (false, false) => rt::StorageMode::Private,
        };
        // The shape before the samples, so a multisampled array target keeps the array type the
        // shape states.
        if let Some(shape) = &spec.shape {
            descriptor.texture_type = shape.texture_type;
            descriptor.mipmap_level_count = shape.levels;
            descriptor.array_length = shape.array_length;
            descriptor.depth = shape.depth;
        }
        if spec.samples > 1 {
            if spec.shape.is_none() {
                descriptor.texture_type = rt::TextureType::Type2DMultisample;
            }
            descriptor.sample_count = spec.samples;
        }
        let index = self.on.texture_index(spec.format, usage);
        let device = &self.on.device;
        let texture = match &spec.heap {
            Some(place) => {
                let heap = self.held_heap(place.heap)?.range;
                device.new_heap_texture(&descriptor, index, heap, place.offset)
            }
            None => device.new_texture(&descriptor, index),
        }
        .map_err(of_rt)?;
        Ok(self.keep_texture(texture))
    }

    /// The function `stage` names, of `library` where it names none of its own.
    fn stage_source(
        &self,
        library: Handle,
        stage: &StageFunction<'_>,
        linked: Option<StageLinked<'_>>,
    ) -> Answer<rt::StageSource> {
        let named = stage.library.unwrap_or(library);
        let function = (self.held_library(named)?.function(stage.entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        let mut function = rt::FunctionDescriptor::new(function);
        if let Some(constants) = stage.constants {
            function.constants = crate::function_facts::constant_values(constants);
        }
        if let Some(linked) = linked {
            let mut functions = LinkedFunctions::new();
            for name in linked.functions {
                let linked = (self.held_library(named)?.function(name))
                    .map_err(|error| self.on.translation_failure(&error))?;
                functions = functions.with_function(linked);
            }
            function = function.with_linked(functions);
        }
        Ok(rt::StageSource::Function(function))
    }

    /// [`crate::case::Side::mesh_render_pipeline`]: the runtime's state of the pipeline `spec`
    /// describes.
    pub(super) fn make_mesh_render_pipeline(
        &mut self,
        library: Handle,
        spec: &MeshPipelineSpec<'_>,
    ) -> Answer<Handle> {
        let stage = |stage: &StageFunction<'_>| self.stage_source(library, stage, None);
        let mut descriptor = rt::MeshPipelineDescriptor::new(stage(&spec.mesh)?);
        descriptor.object = spec.object.as_ref().map(stage).transpose()?;
        descriptor.fragment = spec.fragment.as_ref().map(stage).transpose()?;
        for (at, color) in spec.colors.iter().enumerate() {
            let slot = (descriptor.color_attachments.get_mut(at))
                .ok_or_else(|| Failure::named("NoSuchAttachment", format!("color {at}")))?;
            // Metal's own `MTLPixelFormatInvalid`, an attachment the state has none of.
            if color.format != PixelFormat::Invalid {
                *slot = Some(super::fields::color_descriptor(color));
            }
        }
        descriptor.max_vertex_amplification_count = spec.max_amplification;
        descriptor.rasterization_enabled = spec.rasterization;
        descriptor.support_indirect_command_buffers = spec.indirect_commands;
        descriptor.raster_sample_count = spec.samples;
        descriptor.depth_format = spec.depth_format;
        descriptor.stencil_format = spec.stencil_format;
        let on = self.on;
        let state = (on.device)
            .new_mesh_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_drawing(
            |budget| descriptor.reflection(budget),
            None,
            &descriptor.color_attachments,
            state,
        ))
    }

    /// One command of a blit encoder.
    fn encode_blit_step(&self, blit: &mut rt::BlitCommandEncoder, step: &BlitStep) -> Answer<()> {
        let whole = |size: &[u32; 2]| [size[0], size[1], 1];
        // The buffer that holds the rows of a copy, and their layout.
        let rows = |rows: &BufferRows, size: &[u32; 2], texture: &rt::Texture| {
            let buffer = self.held(rows.buffer)?;
            let layout = rows_layout(texture, *size, rows.row_pitch, buffer, rows.offset)?;
            Ok::<_, Failure>((buffer, layout))
        };
        let done = match step {
            BlitStep::Across {
                from,
                from_place,
                size,
                into,
                into_place,
            } => blit.copy_from_texture(
                self.held_texture(*from)?,
                texel_place(from_place),
                whole(size),
                self.held_texture(*into)?,
                texel_place(into_place),
            ),
            BlitStep::In {
                from,
                size,
                into,
                into_place,
                plane,
            } => {
                let into = self.held_texture(*into)?;
                let (buffer, layout) = rows(from, size, into)?;
                blit.copy_from_buffer_with_options(
                    buffer,
                    layout,
                    whole(size),
                    into,
                    texel_place(into_place),
                    option_of(*plane)?,
                )
            }
            BlitStep::Out {
                from,
                from_place,
                size,
                into,
                plane,
            } => {
                let from = self.held_texture(*from)?;
                let (buffer, layout) = rows(into, size, from)?;
                blit.copy_from_texture_to_buffer_with_options(
                    from,
                    texel_place(from_place),
                    whole(size),
                    buffer,
                    layout,
                    option_of(*plane)?,
                )
            }
            BlitStep::Bytes {
                from,
                from_offset,
                into,
                into_offset,
                length,
            } => blit.copy_from_buffer_to_buffer(
                self.held(*from)?,
                *from_offset,
                self.held(*into)?,
                *into_offset,
                *length,
            ),
            BlitStep::Fill {
                buffer,
                offset,
                length,
                value,
            } => blit.fill_buffer(self.held(*buffer)?, *offset..*offset + *length, *value),
            BlitStep::Mipmaps(texture) => blit.generate_mipmaps(self.held_texture(*texture)?),
            BlitStep::Synchronize(resource) => blit.synchronize_resource(match resource {
                StepResource::Texture(texture) => {
                    rt::Resource::Texture(self.held_texture(*texture)?)
                }
                StepResource::Buffer(buffer) => rt::Resource::Buffer(self.held(*buffer)?),
                StepResource::Commands(_) => {
                    return Err(Failure::unavailable("synchronizeResource: of commands"));
                }
            }),
        };
        done.map_err(|error| Failure::of_rt(&error))
    }

    /// `newRenderPipelineStateWithDescriptor:error:` of the descriptor the spec states, but for the
    /// label, which the runtime takes nowhere.
    pub(super) fn make_render_pipeline(
        &mut self,
        library: Handle,
        spec: &RenderPipelineSpec<'_>,
    ) -> Answer<Handle> {
        let descriptor = self.descriptor_of(library, spec)?;
        self.hears_of_a_patch(library, &spec.vertex, descriptor.vertex_descriptor.as_ref());
        self.hears(|heard| heard.blends("render_pipeline", &descriptor.color_attachments));
        let on = self.on;
        let state = (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_drawing(
            |budget| descriptor.reflection(budget),
            descriptor.vertex_descriptor.as_ref(),
            &descriptor.color_attachments,
            state,
        ))
    }

    /// Has a side that listens hear how `descriptor` steps the buffers of `vertex`, where that is a
    /// post-tessellation function.
    fn hears_of_a_patch(
        &mut self,
        library: Handle,
        vertex: &StageFunction<'_>,
        descriptor: Option<&rt::VertexDescriptor>,
    ) {
        let (Some(_), Some(descriptor)) = (&self.heard, descriptor) else {
            return;
        };
        let held = self.held_library(vertex.library.unwrap_or(library)).ok();
        let function = held.and_then(|held| held.function(vertex.entry).ok());
        let facts = function.and_then(|of| of.properties(&metal2vulkan::Budget::standard()).ok());
        if facts.is_none_or(|facts| facts.patch_type() == PatchType::None) {
            return;
        }
        let lies_in = |index: &u32| {
            let mut attributes = descriptor.attributes.values();
            attributes.any(|of| of.format != VertexFormat::Invalid && of.buffer_index == *index)
        };
        let steps: Vec<_> = (descriptor.layouts.iter())
            .filter(|(index, _)| lies_in(index))
            .map(|(index, layout)| (*index, layout.step_function))
            .collect();
        self.hears(|heard| heard.patch("render_pipeline", steps));
    }

    /// The descriptor `spec` states.
    pub(super) fn descriptor_of(
        &mut self,
        library: Handle,
        spec: &RenderPipelineSpec<'_>,
    ) -> Answer<rt::RenderPipelineDescriptor> {
        let [vertex, fragment] = spec.linked;
        let mut descriptor =
            rt::RenderPipelineDescriptor::new(self.stage_source(library, &spec.vertex, vertex)?);
        descriptor.fragment = (spec.fragment.as_ref())
            .map(|stage| self.stage_source(library, stage, fragment))
            .transpose()?;
        if let Some(linked) = vertex {
            descriptor.max_vertex_call_stack_depth = linked.depth;
        }
        if let Some(linked) = fragment {
            descriptor.max_fragment_call_stack_depth = linked.depth;
        }
        let apart = super::fields::pipeline_fields(spec)?;
        descriptor.color_attachments = apart.color_attachments;
        descriptor.depth_format = apart.depth_format;
        descriptor.stencil_format = apart.stencil_format;
        descriptor.raster_sample_count = apart.raster_sample_count;
        descriptor.rasterization_enabled = apart.rasterization_enabled;
        descriptor.vertex_descriptor = apart.vertex_descriptor;
        descriptor.support_indirect_command_buffers = apart.support_indirect_command_buffers;
        descriptor.tessellation = apart.tessellation;
        descriptor.alpha_to_coverage = apart.alpha_to_coverage;
        descriptor.alpha_to_one = apart.alpha_to_one;
        descriptor.input_primitive_topology = apart.input_primitive_topology;
        descriptor.max_vertex_amplification_count = apart.max_vertex_amplification_count;
        descriptor.private = apart.private;
        Ok(descriptor)
    }

    /// One command buffer of `work` in order, committed and waited for within [`WAIT`].
    pub(super) fn run_render(&mut self, work: &[RenderWork]) -> Answer<PassOutcome> {
        let queue = self.queue()?.clone();
        let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
        self.pieces_wait(written_behind(work));
        let encoded = self.encode_list(&queue, &mut command_buffer, work, &[]);
        {
            self.ahead_of_the_commits()?;
            command_buffer.commit().map_err(of_rt)?;
        }
        Ok(ended(&command_buffer, encoded))
    }

    /// [`crate::case::Side::render_on_queues`].
    pub(super) fn run_on_queues(
        &mut self,
        queued: &[OnQueue<'_>],
        commits: CommitsAt,
    ) -> Answer<Vec<PassOutcome>> {
        let events = (0..OnQueue::events(queued))
            .map(|_| self.on.device.new_shared_event().map_err(of_rt))
            .collect::<Result<Vec<_>, _>>()?;
        let mut made = Vec::new();
        let mut enqueued = Vec::new();
        for OnQueue { queue, work } in queued {
            let queue = match *queue {
                0 => self.queue()?.clone(),
                1 => {
                    self.other_queue()?;
                    let queue = self.queue().cloned();
                    self.other_queue()?;
                    queue?
                }
                more => {
                    while self.more_queues.len() < more - 1 {
                        let room = QUEUE_COMMAND_BUFFERS + self.room_of_the_cuts();
                        let queue = self.on.device.new_command_queue(room).map_err(of_rt)?;
                        self.more_queues.push(queue);
                    }
                    self.more_queues[more - 2].clone()
                }
            };
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            self.pieces_wait(match commits {
                CommitsAt::FromTheLast => {
                    command_buffer.enqueue().map_err(of_rt)?;
                    enqueued.push((queue, command_buffer, work));
                    continue;
                }
                CommitsAt::AsEncoded => written_behind(work),
                CommitsAt::AfterTheLast => {
                    (queued.iter()).any(|queued| queued.work.iter().any(written_by_the_host))
                }
            });
            let encoded = self.encode_list(&queue, &mut command_buffer, work, &events);
            if commits == CommitsAt::AsEncoded {
                self.ahead_of_the_commits()?;
                command_buffer.commit().map_err(of_rt)?;
            }
            if commits == CommitsAt::AfterTheLast {
                self.takes_its_place(&command_buffer)?;
            }
            made.push((command_buffer, encoded));
        }
        if commits == CommitsAt::AfterTheLast {
            self.ahead_of_the_commits()?;
            for (command_buffer, _) in &made {
                command_buffer.commit().map_err(of_rt)?;
            }
        }
        for (queue, mut command_buffer, work) in enqueued.into_iter().rev() {
            // Whole: a piece's place would lie behind every one enqueued already.
            let refused = self
                .kept_whole(|side| side.encode_work(&queue, &mut command_buffer, work, &events));
            command_buffer.commit().map_err(of_rt)?;
            let encoded = Encoded {
                refused,
                ahead: Vec::new(),
            };
            made.insert(0, (command_buffer, encoded));
        }
        Ok((made.into_iter())
            .map(|(command_buffer, encoded)| ended(&command_buffer, encoded))
            .collect())
    }

    /// Encodes `work` into `command_buffer`, on a thread of its own where a test has it so.
    fn encode_list(
        &mut self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        work: &[RenderWork],
        events: &[rt::SharedEvent],
    ) -> Encoded {
        let first = self.pieces_so_far();
        let refused = on_a_thread(self.encodes_elsewhere(), || {
            self.encode_work(queue, command_buffer, work, events)
        });
        Encoded {
            refused,
            ahead: self.pieces_from(first),
        }
    }

    /// The indirect command buffers whose commands `piece` changes as the command buffer runs: those
    /// a kernel is given to write, and the one a blit copies commands into.
    fn changed(&self, piece: &RenderWork) -> Vec<Handle> {
        match piece {
            RenderWork::CopyCommands { into, .. } => vec![*into],
            RenderWork::Fenced(fenced) => self.changed(&fenced.command),
            _ => self.given(piece, USAGE_WRITE),
        }
    }

    /// Those whose commands `piece` may copy as the command buffer runs: those a kernel is given at
    /// all, and the one a blit copies commands from.
    fn copied(&self, piece: &RenderWork) -> Vec<Handle> {
        match piece {
            RenderWork::CopyCommands { from, .. } => vec![*from],
            RenderWork::Fenced(fenced) => self.copied(&fenced.command),
            _ => self.given(piece, USAGE_READ | USAGE_WRITE),
        }
    }

    /// Those a kernel of `piece` is given for one of `usages`, or in an argument buffer.
    fn given(&self, piece: &RenderWork, usages: u64) -> Vec<Handle> {
        let given = |resource: &PassResource, usage: &u64| match resource {
            PassResource::Commands(commands) if usage & usages != 0 => Some(*commands),
            _ => None,
        };
        match piece {
            RenderWork::Dispatch(dispatch) => (self.argument_commands.iter())
                .filter(|(arguments, _)| dispatch.buffers.iter().any(|(held, _)| held == arguments))
                .map(|(_, commands)| *commands)
                .collect(),
            RenderWork::Compute { steps, .. } => (steps.iter())
                .flat_map(|step| match step {
                    ComputeStep::UseResource { resource, usage } => {
                        Vec::from_iter(given(resource, usage))
                    }
                    ComputeStep::UseResources { usage, resources } => (resources.iter())
                        .filter_map(|resource| given(resource, usage))
                        .collect(),
                    _ => Vec::new(),
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Whether the GPU changes, from the piece `at` of `work` on, indirect commands that it executes
    /// ahead of them or in that piece itself, or copies in a piece before it.
    fn changes_what_ran(&self, work: &[RenderWork], at: usize) -> bool {
        let mut ran = Vec::from_iter(work[..=at].iter().flat_map(executed));
        ran.extend(work[..at].iter().flat_map(|piece| self.copied(piece)));
        !ran.is_empty()
            && (work[at..].iter())
                .any(|piece| (self.changed(piece).iter()).any(|commands| ran.contains(commands)))
    }

    /// Encodes `work` in order: why each piece was refused, where one was. `event` is the one its
    /// event commands name, where the call has one.
    fn encode_work(
        &mut self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        work: &[RenderWork],
        events: &[rt::SharedEvent],
    ) -> Vec<Option<Failure>> {
        let event = |at: usize| {
            let no_event = || Failure::named("NoEvent", "a command buffer of `render` names none");
            (events.get(at)).ok_or_else(no_event)
        };
        let mut refused = Vec::with_capacity(work.len());
        for (at, piece) in work.iter().enumerate() {
            self.parts_a_change(|| self.changes_what_ran(work, at));
            if at > 0 {
                if let Err(failure) = self.ahead_of_an_encoder(queue, command_buffer) {
                    refused.push(Some(failure));
                    continue;
                }
            }
            let answered = match piece {
                RenderWork::Pass(pass) => {
                    let mut notes = Vec::new();
                    let encoded = self.encode_pass(queue, command_buffer, pass, &mut notes);
                    self.encoder_notes.extend(notes);
                    encoded
                }
                RenderWork::ReadTexture {
                    texture,
                    into,
                    offset,
                    row_pitch,
                    size,
                    plane,
                    at,
                } => (|| {
                    let option = option_of(*plane)?;
                    let (texture, into) = (self.held_texture(*texture)?, self.held(*into)?);
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    self.waits(|fence| blit.wait_for_fence(fence))?;
                    let place = rt::TexturePlace {
                        slice: at.slice,
                        level: at.level,
                        origin: [0, 0, at.depth_plane],
                    };
                    let layout = rows_layout(texture, *size, *row_pitch, into, *offset)?;
                    let copied = blit.copy_from_texture_to_buffer_with_options(
                        texture,
                        place,
                        [size[0], size[1], 1],
                        into,
                        layout,
                        option,
                    );
                    self.updates(|fence| blit.update_fence(fence))?;
                    blit.end_encoding();
                    copied.map_err(of_rt)
                })(),
                RenderWork::CopyBuffer {
                    from,
                    from_offset,
                    into,
                    into_offset,
                    length,
                } => (|| {
                    let (from, into) = (self.held(*from)?, self.held(*into)?);
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    self.waits(|fence| blit.wait_for_fence(fence))?;
                    let copied = blit.copy_from_buffer_to_buffer(
                        from,
                        *from_offset,
                        into,
                        *into_offset,
                        *length,
                    );
                    self.updates(|fence| blit.update_fence(fence))?;
                    blit.end_encoding();
                    copied.map_err(of_rt)
                })(),
                RenderWork::FillBuffer {
                    buffer,
                    offset,
                    length,
                    value,
                } => (|| {
                    let buffer = self.held(*buffer)?;
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let filled = blit.fill_buffer(buffer, *offset..*offset + *length, *value);
                    blit.end_encoding();
                    filled.map_err(of_rt)
                })(),
                RenderWork::ModifyBuffer {
                    buffer,
                    offset,
                    bytes,
                } => (|| {
                    let buffer = self.held(*buffer)?;
                    super::work::write_at(buffer, *offset, bytes)?;
                    (buffer.did_modify_range(*offset, bytes.len() as u64)).map_err(of_rt)
                })(),
                RenderWork::WriteArguments { buffer, slots } => (|| {
                    let bytes = self.argument_words(slots)?;
                    let buffer = self.held(*buffer)?;
                    super::work::write_at(buffer, 0, &bytes)?;
                    (buffer.did_modify_range(0, bytes.len() as u64)).map_err(of_rt)
                })(),
                RenderWork::ReplaceRegion {
                    texture,
                    origin,
                    size,
                    row_pitch,
                    bytes,
                } => (|| {
                    let texture = self.held_texture(*texture)?.clone();
                    let region = rt::Region {
                        origin: [origin[0], origin[1], 0],
                        size: [size[0], size[1], 1],
                    };
                    self.replace(&texture, (region, 0, 0), bytes, ((*row_pitch).into(), 0))
                })(),
                RenderWork::ReplaceSlice {
                    texture,
                    at,
                    size,
                    row_pitch,
                    bytes,
                } => (|| {
                    let texture = self.held_texture(*texture)?.clone();
                    let region = rt::Region {
                        origin: [0, 0, at.depth_plane],
                        size: [size[0], size[1], 1],
                    };
                    let place = (region, at.level, at.slice);
                    self.replace(&texture, place, bytes, ((*row_pitch).into(), 0))
                })(),
                RenderWork::SynchronizeTexture(texture) => (|| {
                    let texture = self.held_texture(*texture)?;
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let synchronized = blit.synchronize_resource(rt::Resource::Texture(texture));
                    blit.end_encoding();
                    synchronized.map_err(of_rt)
                })(),
                RenderWork::Fenced(fenced) if !crate::render::Fenced::takes(&fenced.command) => {
                    Err(fenced.refusal())
                }
                RenderWork::Fenced(fenced) => {
                    self.fencing = Some((fenced.fence, fenced.waits, fenced.updates));
                    let command = std::slice::from_ref(&*fenced.command);
                    let encoded = self.encode_work(queue, command_buffer, command, &[]);
                    self.fencing = None;
                    encoded.into_iter().flatten().next().map_or(Ok(()), Err)
                }
                RenderWork::Release(released) => self.release(*released),
                RenderWork::MakePipelines(new) => self.make_pipelines(new),
                RenderWork::WriteTexture {
                    from,
                    offset,
                    row_pitch,
                    size,
                    texture,
                } => (|| {
                    let (from, texture) = (self.held(*from)?, self.held_texture(*texture)?);
                    let note = super::upload_note(texture, rt::BlitOption::None);
                    let layout = rt::BufferLayout {
                        bytes_per_image: 0,
                        ..rows_layout(texture, *size, *row_pitch, from, *offset)?
                    };
                    let place = rt::TexturePlace {
                        slice: 0,
                        level: 0,
                        origin: [0; 3],
                    };
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    self.waits(|fence| blit.wait_for_fence(fence))?;
                    let copied =
                        blit.copy_from_buffer(from, layout, [size[0], size[1], 1], texture, place);
                    self.updates(|fence| blit.update_fence(fence))?;
                    blit.end_encoding();
                    self.encoder_notes.extend(note);
                    copied.map_err(of_rt)
                })(),
                RenderWork::WriteTextureAt {
                    from,
                    offset,
                    row_pitch,
                    size,
                    texture,
                    origin,
                } => (|| {
                    let (from, texture) = (self.held(*from)?, self.held_texture(*texture)?);
                    let note = super::upload_note(texture, rt::BlitOption::None);
                    let layout = rt::BufferLayout {
                        bytes_per_image: 0,
                        ..rows_layout(texture, *size, *row_pitch, from, *offset)?
                    };
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let place = flat_place(*origin);
                    let copied =
                        blit.copy_from_buffer(from, layout, [size[0], size[1], 1], texture, place);
                    blit.end_encoding();
                    self.encoder_notes.extend(note);
                    copied.map_err(of_rt)
                })(),
                RenderWork::WriteTexturePlane {
                    from,
                    offset,
                    row_pitch,
                    size,
                    texture,
                    plane,
                    at,
                } => (|| {
                    let option = option_of(*plane)?;
                    let (from, texture) = (self.held(*from)?, self.held_texture(*texture)?);
                    let layout = rt::BufferLayout {
                        bytes_per_image: 0,
                        ..rows_layout(texture, *size, *row_pitch, from, *offset)?
                    };
                    let place = rt::TexturePlace {
                        slice: at.slice,
                        level: at.level,
                        origin: [0, 0, at.depth_plane],
                    };
                    let size = [size[0], size[1], 1];
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let copied = blit
                        .copy_from_buffer_with_options(from, layout, size, texture, place, option);
                    blit.end_encoding();
                    copied.map_err(of_rt)
                })(),
                RenderWork::CopyTexture {
                    from,
                    from_origin,
                    size,
                    into,
                    into_origin,
                } => (|| {
                    let (from, into) = (self.held_texture(*from)?, self.held_texture(*into)?);
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let copied = blit.copy_from_texture(
                        from,
                        flat_place(*from_origin),
                        [size[0], size[1], 1],
                        into,
                        flat_place(*into_origin),
                    );
                    blit.end_encoding();
                    copied.map_err(of_rt)
                })(),
                RenderWork::Blit(pass) => (|| {
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    for &fence in &pass.waits {
                        blit.wait_for_fence(self.held_fence(fence)?)
                            .map_err(of_rt)?;
                    }
                    let encoded = (pass.steps.iter())
                        .try_for_each(|step| self.encode_blit_step(&mut blit, step));
                    if let Some(fence) = pass.updates {
                        blit.update_fence(self.held_fence(fence)?).map_err(of_rt)?;
                    }
                    blit.end_encoding();
                    encoded
                })(),
                RenderWork::WaitForEvent(value) => event(0).and_then(|event| {
                    (command_buffer.encode_wait_for_event(event.as_event(), *value)).map_err(of_rt)
                }),
                RenderWork::SignalEvent(value) => event(0).and_then(|event| {
                    (command_buffer.encode_signal_event(event.as_event(), *value)).map_err(of_rt)
                }),
                RenderWork::WaitForEventAt { event: at, value } => event(*at).and_then(|event| {
                    (command_buffer.encode_wait_for_event(event.as_event(), *value)).map_err(of_rt)
                }),
                RenderWork::SignalEventAt { event: at, value } => event(*at).and_then(|event| {
                    (command_buffer.encode_signal_event(event.as_event(), *value)).map_err(of_rt)
                }),
                RenderWork::SetEvent(value) => {
                    event(0).map(|event| event.set_signaled_value(*value))
                }
                RenderWork::Dispatch(dispatch) => (|| {
                    let state =
                        (self.pipelines.get(dispatch.pipeline.0 as usize)).ok_or_else(|| {
                            Failure::named(
                                "NoSuchHandle",
                                format!("compute pipeline {}", dispatch.pipeline.0),
                            )
                        })?;
                    let mut encoder = (command_buffer
                        .compute_command_encoder(rt::DispatchType::Serial))
                    .map_err(of_rt)?;
                    self.waits(|fence| encoder.wait_for_fence(fence))?;
                    let encoded = (|| {
                        encoder.set_compute_pipeline_state(state).map_err(of_rt)?;
                        for (index, (held, offset)) in dispatch.buffers.iter().enumerate() {
                            (encoder.set_buffer(Some(self.held(*held)?), *offset, index as u32))
                                .map_err(of_rt)?;
                        }
                        for (index, held) in dispatch.textures.iter().enumerate() {
                            (encoder.set_texture(Some(self.held_texture(*held)?), index as u32))
                                .map_err(of_rt)?;
                        }
                        for (arguments, commands) in &self.argument_commands {
                            if dispatch.buffers.iter().any(|(held, _)| held == arguments) {
                                let commands = self.held_commands(*commands)?;
                                let commands = rt::Resource::IndirectCommandBuffer(commands);
                                (encoder.use_resource(commands, rt::ResourceUsage::WRITE))
                                    .map_err(of_rt)?;
                            }
                        }
                        (encoder.dispatch_threads(dispatch.grid, dispatch.threads)).map_err(of_rt)
                    })();
                    self.updates(|fence| encoder.update_fence(fence))?;
                    encoder.end_encoding();
                    encoded
                })(),
                RenderWork::Compute { dispatching, steps } => {
                    let pass = ComputePass {
                        dispatching: *dispatching,
                        steps,
                    };
                    (self.encode_compute_pass(command_buffer, &pass)).and_then(|refused| {
                        refused.into_iter().flatten().next().map_or(Ok(()), Err)
                    })
                }
                RenderWork::ResetCommands {
                    commands,
                    first,
                    count,
                } => (|| {
                    let commands = self.held_commands(*commands)?;
                    let range = super::states::command_range(*first, *count);
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let reset = blit.reset_commands_in_buffer(commands, range);
                    blit.end_encoding();
                    reset.map_err(of_rt)
                })(),
                RenderWork::CopyCommands {
                    from,
                    first,
                    count,
                    into,
                    into_index,
                } => (|| {
                    let (from, into) = (self.held_commands(*from)?, self.held_commands(*into)?);
                    let range = super::states::command_range(*first, *count);
                    let at = super::states::command_range(*into_index, 0).start;
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let copied = blit.copy_indirect_command_buffer(from, range, into, at);
                    blit.end_encoding();
                    copied.map_err(of_rt)
                })(),
                RenderWork::GenerateMipmaps(texture) => (|| {
                    let texture = self.held_texture(*texture)?;
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let made = blit.generate_mipmaps(texture);
                    blit.end_encoding();
                    made.map_err(of_rt)
                })(),
                RenderWork::OptimizeCommands {
                    commands,
                    first,
                    count,
                } => (|| {
                    let commands = self.held_commands(*commands)?;
                    let range = super::states::command_range(*first, *count);
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let optimized = blit.optimize_indirect_command_buffer(commands, range);
                    blit.end_encoding();
                    optimized.map_err(of_rt)
                })(),
                RenderWork::ComputeCommands {
                    commands,
                    first,
                    count,
                    used,
                } => (|| {
                    let commands = self.held_commands(*commands)?;
                    let range = super::states::command_range(*first, *count);
                    self.of_compute_commands(command_buffer, used, |encoder| {
                        encoder.execute_commands_in_buffer(commands, range)
                    })
                })(),
                RenderWork::ComputeCommandsOfRange {
                    commands,
                    range,
                    offset,
                    used,
                } => (|| {
                    let commands = self.held_commands(*commands)?;
                    let range = self.held(*range)?;
                    self.of_compute_commands(command_buffer, used, |encoder| {
                        encoder.execute_commands_in_buffer_with_range(commands, range, *offset)
                    })
                })(),
                RenderWork::EncodeCommand {
                    commands,
                    at,
                    command,
                } => (|| {
                    let commands = self.held_commands(*commands)?;
                    let at = super::states::command_range(*at, 0).start;
                    let refused = self.encode_command(commands, at, command)?;
                    refused.into_iter().flatten().next().map_or(Ok(()), Err)
                })(),
                RenderWork::InheritedComputeCommands {
                    pipeline,
                    buffers,
                    commands,
                    first,
                    count,
                } => (|| {
                    let state = self.held_pipeline(*pipeline)?;
                    let commands = self.held_commands(*commands)?;
                    let range = super::states::command_range(*first, *count);
                    let mut encoder = (command_buffer
                        .compute_command_encoder(rt::DispatchType::Serial))
                    .map_err(of_rt)?;
                    let encoded = (|| {
                        encoder.set_compute_pipeline_state(state).map_err(of_rt)?;
                        for (index, (held, offset)) in buffers.iter().enumerate() {
                            (encoder.set_buffer(Some(self.held(*held)?), *offset, index as u32))
                                .map_err(of_rt)?;
                        }
                        (encoder.execute_commands_in_buffer(commands, range)).map_err(of_rt)
                    })();
                    encoder.end_encoding();
                    encoded
                })(),
            };
            if answered.is_ok() {
                match piece {
                    RenderWork::Dispatch(dispatch) => {
                        self.dispatched.insert(dispatch.pipeline.0 as usize);
                    }
                    RenderWork::EncodeCommand { command, .. } => self.holds_states_of(command, &[]),
                    RenderWork::Compute { steps, .. } => {
                        self.dispatched
                            .extend(steps.iter().filter_map(|step| match step {
                                ComputeStep::Pipeline(state) => Some(state.0 as usize),
                                _ => None,
                            }));
                    }
                    RenderWork::Pass(pass) => {
                        self.drawn
                            .extend(pass.steps.iter().filter_map(|step| match step {
                                RenderStep::Pipeline(state) => Some(state.0 as usize),
                                _ => None,
                            }));
                        let notes = pass.steps.iter().filter_map(|step| match step {
                            RenderStep::DepthBias(v) if v.bias != 0.0 || v.slope_scale != 0.0 => {
                                Some(rt::RenderCommandEncoder::DEPTH_BIAS_NOTE)
                            }
                            RenderStep::DepthStencilState(state) => (self.depth_stencils)
                                .get(state.0 as usize)
                                .and_then(rt::DepthStencilState::precision_note),
                            RenderStep::VisibilityResultMode {
                                mode: VisibilityResultMode::Boolean | VisibilityResultMode::Counting,
                                ..
                            } => Some(rt::RenderCommandEncoder::VISIBILITY_NOTE),
                            RenderStep::FillMode(TriangleFillMode::Lines) => {
                                Some(rt::RenderCommandEncoder::LINE_NOTE)
                            }
                            RenderStep::Draw { primitive, .. }
                            | RenderStep::DrawInstanced { primitive, .. }
                            | RenderStep::DrawPlain { primitive, .. }
                            | RenderStep::DrawIndexed { primitive, .. }
                            | RenderStep::DrawIndexedPlain { primitive, .. }
                            | RenderStep::DrawIndexedInstanced { primitive, .. }
                            | RenderStep::DrawIndirect { primitive, .. }
                            | RenderStep::DrawIndexedIndirect { primitive, .. }
                                if matches!(
                                    primitive,
                                    PrimitiveType::Line | PrimitiveType::LineStrip
                                ) =>
                            {
                                Some(rt::RenderCommandEncoder::LINE_NOTE)
                            }
                            _ => None,
                        });
                        let notes: Vec<rt::PrecisionNote> = notes.collect();
                        self.encoder_notes.extend(notes);
                    }
                    _ => {}
                }
            }
            refused.push(answered.err());
        }
        refused
    }

    /// One compute encoder of `command_buffer` that makes the buffers `used` resident, each with
    /// whether the commands write it, and calls `execute`.
    fn of_compute_commands(
        &self,
        command_buffer: &rt::CommandBuffer,
        used: &[(Handle, bool)],
        execute: impl FnOnce(&mut rt::ComputeCommandEncoder) -> Result<(), rt::Error>,
    ) -> Answer<()> {
        let mut encoder =
            (command_buffer.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        let encoded = (|| {
            for (held, written) in used {
                let usage = match written {
                    true => rt::ResourceUsage::READ | rt::ResourceUsage::WRITE,
                    false => rt::ResourceUsage::READ,
                };
                let used = rt::Resource::Buffer(self.held(*held)?);
                encoder.use_resource(used, usage).map_err(of_rt)?;
            }
            execute(&mut encoder).map_err(of_rt)
        })();
        encoder.end_encoding();
        encoded
    }

    /// One render pass of `pass` encoded into `command_buffer`: its encoder ended with the steps
    /// before the first that was refused, which is the answer. Once its encoder is made, the
    /// pass's static notes (`RenderPassDescriptor::precision_notes`) go into `notes`.
    fn encode_pass(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        pass: &RenderPass,
        notes: &mut Vec<rt::PrecisionNote>,
    ) -> Answer<()> {
        if pass.rate_map.is_some() {
            return Err(Failure::unavailable("rasterizationRateMap"));
        }
        let mut descriptor = rt::RenderPassDescriptor::default();
        if let Some(size) = pass.size {
            descriptor.render_target_width = size[0];
            descriptor.render_target_height = size[1];
            descriptor.default_raster_sample_count = pass.raster_samples;
        }
        descriptor.render_target_array_length = pass.array_length;
        for (at, color) in pass.colors.iter().enumerate() {
            let Some(held) = color.texture else { continue };
            let attachment = (descriptor.color_attachments.get_mut(at))
                .ok_or_else(|| Failure::named("NoSuchAttachment", format!("color {at}")))?;
            attachment.texture = Some(self.held_texture(held)?.clone());
            attachment.level = color.place.level;
            attachment.slice = color.place.slice;
            attachment.depth_plane = color.place.depth_plane;
            attachment.resolve_texture = (color.resolve)
                .map(|resolve| self.held_texture(resolve).cloned())
                .transpose()?;
            attachment.resolve_level = color.place.resolve_level;
            attachment.resolve_slice = color.place.resolve_slice;
            attachment.resolve_depth_plane = color.place.resolve_depth_plane;
            attachment.load_action = load(color.load)?;
            attachment.store_action = store(color.store)?;
            let [red, green, blue, alpha] = color.clear;
            attachment.clear_color = rt::ClearColor::new(red, green, blue, alpha);
        }
        if let Some(depth) = &pass.depth {
            plain(&depth.place, depth.options)?;
            let attachment = &mut descriptor.depth_attachment;
            attachment.texture = Some(self.held_texture(depth.texture)?.clone());
            attachment.level = depth.place.level;
            attachment.slice = depth.place.slice;
            attachment.resolve_texture = (depth.resolve)
                .map(|resolve| self.held_texture(resolve).cloned())
                .transpose()?;
            attachment.resolve_level = depth.place.resolve_level;
            attachment.resolve_slice = depth.place.resolve_slice;
            attachment.resolve_depth_plane = depth.place.resolve_depth_plane;
            attachment.depth_resolve_filter = depth_filter(depth.filter)?;
            attachment.load_action = load(depth.load)?;
            attachment.store_action = store(depth.store)?;
            attachment.clear_depth = depth.clear;
        }
        if let Some(stencil) = &pass.stencil {
            plain(&stencil.place, stencil.options)?;
            let attachment = &mut descriptor.stencil_attachment;
            attachment.texture = Some(self.held_texture(stencil.texture)?.clone());
            attachment.level = stencil.place.level;
            attachment.slice = stencil.place.slice;
            attachment.resolve_texture = (stencil.resolve)
                .map(|resolve| self.held_texture(resolve).cloned())
                .transpose()?;
            attachment.resolve_level = stencil.place.resolve_level;
            attachment.resolve_slice = stencil.place.resolve_slice;
            attachment.resolve_depth_plane = stencil.place.resolve_depth_plane;
            attachment.stencil_resolve_filter = stencil_filter(stencil.filter)?;
            attachment.load_action = load(stencil.load)?;
            attachment.store_action = store(stencil.store)?;
            attachment.clear_stencil = stencil.clear;
        }
        if let Some(visibility) = pass.visibility {
            descriptor.visibility_result_buffer = Some(self.held(visibility)?.clone());
        }
        descriptor.visibility_result_type = match pass.visibility_type {
            VisibilityResultType::Reset => rt::VisibilityResultType::Reset,
            VisibilityResultType::Accumulate => rt::VisibilityResultType::Accumulate,
        };
        descriptor.sample_positions = (pass.positions.iter())
            .map(|p| rt::SamplePosition::new(p.x, p.y))
            .collect();
        descriptor.open_gl_mode_enabled = pass.opengl_mode;
        let mut encoder = (command_buffer.render_command_encoder(&descriptor)).map_err(of_rt)?;
        notes.extend(descriptor.precision_notes());
        let mode = pass.opengl_mode;
        // The runtime's encoder is told what lists do in the mode.
        let started = match mode {
            true => encoder.set_primitive_restart(rt::PrimitiveRestart::AllOnesInLists),
            false => Ok(()),
        };
        let encoded = started.map_err(of_rt).and_then(|()| {
            (pass.steps.iter()).try_for_each(|step| {
                self.ahead_of_a_step(queue, command_buffer, &mut encoder, Some(step))?;
                self.step(&mut encoder, step, mode)
            })?;
            self.ahead_of_a_step(queue, command_buffer, &mut encoder, None)
        });
        encoder.end_encoding();
        encoded
    }

    /// One step of a pass on `encoder`, the pass in OpenGL mode where `opengl_mode`.
    fn step(
        &self,
        encoder: &mut rt::RenderCommandEncoder,
        step: &RenderStep,
        opengl_mode: bool,
    ) -> Answer<()> {
        let buffer = |handle: Handle| self.held(handle);
        let texture = |handle: Handle| self.held_texture(handle);
        let resource = |held: &StepResource| match held {
            StepResource::Buffer(held) => buffer(*held).map(rt::Resource::Buffer),
            StepResource::Texture(held) => texture(*held).map(rt::Resource::Texture),
            StepResource::Commands(held) => {
                (self.held_commands(*held)).map(rt::Resource::IndirectCommandBuffer)
            }
        };
        let sampler = |handle: Handle| self.held_sampler(handle);
        let indices = |held: Handle, offset: u64, index_type: rt::IndexType| {
            buffer(held).map(|buffer| rt::IndexBuffer {
                buffer,
                offset,
                index_type,
            })
        };
        match step {
            RenderStep::Pipeline(state) => {
                let state = (self.render_pipelines.get(state.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("render pipeline {}", state.0))
                })?;
                encoder.set_render_pipeline_state(state).map_err(of_rt)
            }
            RenderStep::DepthStencilState(state) => {
                let state = (self.depth_stencils.get(state.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("depth/stencil state {}", state.0))
                })?;
                encoder.set_depth_stencil_state(Some(state)).map_err(of_rt)
            }
            RenderStep::StencilReference(value) => {
                encoder.set_stencil_reference_value(*value);
                Ok(())
            }
            // The consumer drops the call, as docs/runtime/DEVICE.md says.
            RenderStep::ColorAttachmentMap { .. } => Ok(()),
            RenderStep::LineWidth { bits } => {
                encoder.set_line_width(f32::from_bits(*bits));
                Ok(())
            }
            RenderStep::ProvokingVertexMode(mode) => {
                let mode = match mode {
                    0 => rt::ProvokingVertexMode::FirstVertex,
                    1 => rt::ProvokingVertexMode::LastVertex,
                    other => return Err(Failure::named("NoSuchMode", other.to_string())),
                };
                encoder.set_provoking_vertex_mode(mode).map_err(of_rt)
            }
            RenderStep::PrimitiveRestartIndex(index) => {
                // Metal reads the index's low 32 bits.
                let restart = match opengl_mode {
                    true => rt::PrimitiveRestart::IndexInLists(*index as u32),
                    false => rt::PrimitiveRestart::Index(*index as u32),
                };
                encoder.set_primitive_restart(restart).map_err(of_rt)
            }
            RenderStep::PrimitiveRestartOff(_) => {
                (encoder.set_primitive_restart(rt::PrimitiveRestart::Never)).map_err(of_rt)
            }
            // Of either `BOOL`, but in a pass in OpenGL mode, where a `NO` restarts nothing.
            RenderStep::PrimitiveRestart(enabled) => {
                let restart = match (opengl_mode, enabled) {
                    (true, true) => rt::PrimitiveRestart::AllOnesInLists,
                    (true, false) => rt::PrimitiveRestart::Never,
                    (false, _) => rt::PrimitiveRestart::AllOnes,
                };
                encoder.set_primitive_restart(restart).map_err(of_rt)
            }
            RenderStep::DrawMeshThreadgroups { groups, mesh } => {
                (encoder.draw_mesh_threadgroups(*groups, [1; 3], *mesh)).map_err(of_rt)
            }
            RenderStep::DrawObjectThreadgroups {
                groups,
                object,
                mesh,
            } => (encoder.draw_mesh_threadgroups(*groups, *object, *mesh)).map_err(of_rt),
            RenderStep::DrawObjectThreads {
                threads,
                object,
                mesh,
            } => (encoder.draw_mesh_threads(*threads, *object, *mesh)).map_err(of_rt),
            RenderStep::DrawObjectThreadgroupsIndirect {
                buffer: held,
                offset,
                object,
                mesh,
            } => (encoder.draw_mesh_threadgroups_indirect(buffer(*held)?, *offset, *object, *mesh))
                .map_err(of_rt),
            RenderStep::ObjectBytes { bytes, index } => {
                encoder.set_object_bytes(bytes, *index).map_err(of_rt)
            }
            RenderStep::MeshBytes { bytes, index } => {
                encoder.set_mesh_bytes(bytes, *index).map_err(of_rt)
            }
            RenderStep::ObjectBufferOffset { offset, index } => {
                (encoder.set_object_buffer_offset(*offset, *index)).map_err(of_rt)
            }
            RenderStep::MeshBufferOffset { offset, index } => {
                (encoder.set_mesh_buffer_offset(*offset, *index)).map_err(of_rt)
            }
            RenderStep::ObjectBuffer {
                buffer: held,
                offset,
                index,
            } => (encoder.set_object_buffer(Some(buffer(*held)?), *offset, *index)).map_err(of_rt),
            RenderStep::MeshBuffer {
                buffer: held,
                offset,
                index,
            } => (encoder.set_mesh_buffer(Some(buffer(*held)?), *offset, *index)).map_err(of_rt),
            RenderStep::ObjectThreadgroupMemory { length, index } => {
                (encoder.set_object_threadgroup_memory_length(*length, *index)).map_err(of_rt)
            }
            RenderStep::ObjectTexture { texture, index } => {
                let texture = self.held_texture(*texture)?;
                (encoder.set_object_texture(Some(texture), *index)).map_err(of_rt)
            }
            RenderStep::MeshTexture { texture, index } => {
                let texture = self.held_texture(*texture)?;
                (encoder.set_mesh_texture(Some(texture), *index)).map_err(of_rt)
            }
            RenderStep::AlphaTestReference { bits } => {
                encoder.set_alpha_test_reference_value(f32::from_bits(*bits));
                Ok(())
            }
            RenderStep::DepthBias(v) => {
                encoder.set_depth_bias(v.bias, v.slope_scale, v.clamp);
                Ok(())
            }
            RenderStep::FillMode(mode) => encoder.set_triangle_fill_mode(*mode).map_err(of_rt),
            RenderStep::VisibilityResultMode { mode, offset } => {
                let mode = match mode {
                    VisibilityResultMode::Disabled => rt::VisibilityResultMode::Disabled,
                    VisibilityResultMode::Boolean => rt::VisibilityResultMode::Boolean,
                    VisibilityResultMode::Counting => rt::VisibilityResultMode::Counting,
                };
                (encoder.set_visibility_result_mode(mode, *offset)).map_err(of_rt)
            }
            RenderStep::DepthClip(mode) | RenderStep::DepthClipPrivately(mode) => {
                encoder.set_depth_clip_mode(*mode).map_err(of_rt)
            }
            RenderStep::StencilReferences { front, back } => {
                encoder.set_stencil_front_back_reference_value(*front, *back);
                Ok(())
            }
            RenderStep::VertexBuffer {
                buffer: held,
                offset,
                index,
            } => (encoder.set_vertex_buffer(Some(buffer(*held)?), *offset, *index)).map_err(of_rt),
            RenderStep::FragmentBuffer {
                buffer: held,
                offset,
                index,
            } => {
                (encoder.set_fragment_buffer(Some(buffer(*held)?), *offset, *index)).map_err(of_rt)
            }
            RenderStep::VertexBuffers { buffers, first } => (buffers.iter().zip(*first..))
                .try_for_each(|((held, offset), index)| {
                    (encoder.set_vertex_buffer(Some(buffer(*held)?), *offset, index)).map_err(of_rt)
                }),
            RenderStep::FragmentBuffers { buffers, first } => (buffers.iter().zip(*first..))
                .try_for_each(|((held, offset), index)| {
                    (encoder.set_fragment_buffer(Some(buffer(*held)?), *offset, index))
                        .map_err(of_rt)
                }),
            RenderStep::VertexBufferWithStride {
                buffer: held,
                offset,
                stride,
                index,
            } => (encoder.set_vertex_buffer_with_attribute_stride(
                Some(buffer(*held)?),
                *offset,
                *stride,
                *index,
            ))
            .map_err(of_rt),
            RenderStep::VertexBuffersWithStrides { buffers, first } => {
                (buffers.iter().zip(*first..)).try_for_each(|((held, offset, stride), index)| {
                    (encoder.set_vertex_buffer_with_attribute_stride(
                        Some(buffer(*held)?),
                        *offset,
                        *stride,
                        index,
                    ))
                    .map_err(of_rt)
                })
            }
            RenderStep::VertexBufferOffset { offset, index } => encoder
                .set_vertex_buffer_offset(*offset, *index)
                .map_err(of_rt),
            RenderStep::VertexBufferOffsetWithStride {
                offset,
                stride,
                index,
            } => (encoder.set_vertex_buffer_offset_with_attribute_stride(*offset, *stride, *index))
                .map_err(of_rt),
            RenderStep::FragmentBufferOffset { offset, index } => encoder
                .set_fragment_buffer_offset(*offset, *index)
                .map_err(of_rt),
            RenderStep::VertexBytes { bytes, index } => {
                encoder.set_vertex_bytes(bytes, *index).map_err(of_rt)
            }
            RenderStep::VertexBytesWithStride {
                bytes,
                stride,
                index,
            } => (encoder.set_vertex_bytes_with_attribute_stride(bytes, *stride, *index))
                .map_err(of_rt),
            RenderStep::FragmentBytes { bytes, index } => {
                encoder.set_fragment_bytes(bytes, *index).map_err(of_rt)
            }
            RenderStep::VertexTexture {
                texture: held,
                index,
            } => (encoder.set_vertex_texture(Some(texture(*held)?), *index)).map_err(of_rt),
            RenderStep::FragmentTexture {
                texture: held,
                index,
            } => (encoder.set_fragment_texture(Some(texture(*held)?), *index)).map_err(of_rt),
            RenderStep::FragmentTextureSampled {
                texture: held,
                texture_index,
                sampler: with,
                sampler_index,
            } => {
                let (held, with) = (texture(*held)?, sampler(*with)?);
                (encoder.set_fragment_texture(Some(held), *texture_index))
                    .and_then(|()| encoder.set_fragment_sampler_state(Some(with), *sampler_index))
                    .map_err(of_rt)
            }
            RenderStep::VertexTextures { textures, first } => (textures.iter().zip(*first..))
                .try_for_each(|(held, index)| {
                    (encoder.set_vertex_texture(Some(texture(*held)?), index)).map_err(of_rt)
                }),
            RenderStep::FragmentTextures { textures, first } => (textures.iter().zip(*first..))
                .try_for_each(|(held, index)| {
                    (encoder.set_fragment_texture(Some(texture(*held)?), index)).map_err(of_rt)
                }),
            RenderStep::VertexSampler {
                sampler: held,
                index,
            } => (encoder.set_vertex_sampler_state(Some(sampler(*held)?), *index)).map_err(of_rt),
            RenderStep::FragmentSampler {
                sampler: held,
                index,
            } => (encoder.set_fragment_sampler_state(Some(sampler(*held)?), *index)).map_err(of_rt),
            RenderStep::VertexSamplers { samplers, first } => (samplers.iter().zip(*first..))
                .try_for_each(|(held, index)| {
                    (encoder.set_vertex_sampler_state(Some(sampler(*held)?), index)).map_err(of_rt)
                }),
            RenderStep::FragmentSamplers { samplers, first } => (samplers.iter().zip(*first..))
                .try_for_each(|(held, index)| {
                    (encoder.set_fragment_sampler_state(Some(sampler(*held)?), index))
                        .map_err(of_rt)
                }),
            RenderStep::VertexSamplerClamped {
                sampler: held,
                clamp,
                index,
            } => (encoder.set_vertex_sampler_state_with_lod_clamps(
                Some(sampler(*held)?),
                clamp.min,
                clamp.max,
                *index,
            ))
            .map_err(of_rt),
            RenderStep::FragmentSamplerClamped {
                sampler: held,
                clamp,
                index,
            } => (encoder.set_fragment_sampler_state_with_lod_clamps(
                Some(sampler(*held)?),
                clamp.min,
                clamp.max,
                *index,
            ))
            .map_err(of_rt),
            RenderStep::VertexSamplersClamped { samplers, first } => {
                (samplers.iter().zip(*first..)).try_for_each(|((held, clamp), index)| {
                    (encoder.set_vertex_sampler_state_with_lod_clamps(
                        Some(sampler(*held)?),
                        clamp.min,
                        clamp.max,
                        index,
                    ))
                    .map_err(of_rt)
                })
            }
            RenderStep::FragmentSamplersClamped { samplers, first } => {
                (samplers.iter().zip(*first..)).try_for_each(|((held, clamp), index)| {
                    (encoder.set_fragment_sampler_state_with_lod_clamps(
                        Some(sampler(*held)?),
                        clamp.min,
                        clamp.max,
                        index,
                    ))
                    .map_err(of_rt)
                })
            }
            RenderStep::Viewport(rect) => encoder.set_viewport(viewport(rect)).map_err(of_rt),
            RenderStep::Viewports(rects) => {
                let viewports: Vec<rt::Viewport> = rects.iter().map(viewport).collect();
                encoder.set_viewports(&viewports).map_err(of_rt)
            }
            RenderStep::Scissor(rect) => {
                encoder.set_scissor_rect(scissor(rect));
                Ok(())
            }
            RenderStep::Scissors(rects) => {
                let rects: Vec<rt::ScissorRect> = rects.iter().map(scissor).collect();
                encoder.set_scissor_rects(&rects).map_err(of_rt)
            }
            RenderStep::Cull(mode) => {
                encoder.set_cull_mode(*mode);
                Ok(())
            }
            RenderStep::FrontFacing(winding) => {
                encoder.set_front_facing_winding(*winding);
                Ok(())
            }
            RenderStep::BlendColor(channels) => {
                let [red, green, blue, alpha] = channels.0;
                encoder.set_blend_color(red, green, blue, alpha);
                Ok(())
            }
            // Metal's short draw selectors are the long ones with its documented defaults.
            RenderStep::Draw {
                primitive,
                first,
                count,
                instances,
            }
            | RenderStep::DrawInstanced {
                primitive,
                first,
                count,
                instances,
            } => {
                (encoder.draw_primitives(*primitive, *first, *count, *instances, 0)).map_err(of_rt)
            }
            RenderStep::DrawPlain {
                primitive,
                first,
                count,
            } => (encoder.draw_primitives(*primitive, *first, *count, 1, 0)).map_err(of_rt),
            RenderStep::DrawIndexed {
                primitive,
                count,
                index_type,
                indices: held,
                offset,
                instances,
                base_vertex,
                base_instance,
            } => encoder
                .draw_indexed_primitives(
                    *primitive,
                    *count,
                    indices(*held, *offset, *index_type)?,
                    *instances,
                    *base_vertex,
                    *base_instance,
                )
                .map_err(of_rt),
            RenderStep::DrawIndexedPlain {
                primitive,
                count,
                index_type,
                indices: held,
                offset,
            } => encoder
                .draw_indexed_primitives(
                    *primitive,
                    *count,
                    indices(*held, *offset, *index_type)?,
                    1,
                    0,
                    0,
                )
                .map_err(of_rt),
            RenderStep::DrawIndexedInstanced {
                primitive,
                count,
                index_type,
                indices: held,
                offset,
                instances,
            } => encoder
                .draw_indexed_primitives(
                    *primitive,
                    *count,
                    indices(*held, *offset, *index_type)?,
                    *instances,
                    0,
                    0,
                )
                .map_err(of_rt),
            RenderStep::DrawIndirect {
                primitive,
                arguments,
                offset,
            } => (encoder.draw_primitives_indirect(*primitive, buffer(*arguments)?, *offset))
                .map_err(of_rt),
            RenderStep::DrawIndexedIndirect {
                primitive,
                index_type,
                indices: held,
                index_offset,
                arguments,
                offset,
            } => encoder
                .draw_indexed_primitives_indirect(
                    *primitive,
                    indices(*held, *index_offset, *index_type)?,
                    buffer(*arguments)?,
                    *offset,
                )
                .map_err(of_rt),
            RenderStep::TessellationFactorBuffer {
                buffer: held,
                offset,
                instance_stride,
            } => {
                let held = held.map(buffer).transpose()?;
                (encoder.set_tessellation_factor_buffer(held, *offset, *instance_stride))
                    .map_err(of_rt)
            }
            RenderStep::TessellationFactorScale { bits } => {
                encoder.set_tessellation_factor_scale(f32::from_bits(*bits));
                Ok(())
            }
            RenderStep::DrawPatches {
                control_points,
                first,
                count,
                patch_indices,
                patch_index_offset,
                instances,
                base_instance,
            } => {
                let indices = match patch_indices {
                    Some(held) => Some((buffer(*held)?, *patch_index_offset)),
                    None => None,
                };
                (encoder.draw_patches(
                    *control_points,
                    *first,
                    *count,
                    indices,
                    *instances,
                    *base_instance,
                ))
                .map_err(of_rt)
            }
            RenderStep::DrawIndexedPatches {
                control_points,
                first,
                count,
                patch_indices,
                patch_index_offset,
                control_point_indices,
                control_point_index_offset,
                instances,
                base_instance,
            } => {
                let patches = match patch_indices {
                    Some(held) => Some((buffer(*held)?, *patch_index_offset)),
                    None => None,
                };
                let indices = rt::PatchIndexBuffers {
                    patches,
                    control_points: (buffer(*control_point_indices)?, *control_point_index_offset),
                };
                (encoder.draw_indexed_patches(
                    *control_points,
                    *first,
                    *count,
                    indices,
                    *instances,
                    *base_instance,
                ))
                .map_err(of_rt)
            }
            RenderStep::DrawPatchesIndirect {
                control_points,
                patch_indices,
                patch_index_offset,
                arguments,
                offset,
            } => {
                let indices = match patch_indices {
                    Some(held) => Some((buffer(*held)?, *patch_index_offset)),
                    None => None,
                };
                let arguments = buffer(*arguments)?;
                (encoder.draw_patches_indirect(*control_points, indices, arguments, *offset))
                    .map_err(of_rt)
            }
            RenderStep::DrawIndexedPatchesIndirect {
                control_points,
                patch_indices,
                patch_index_offset,
                control_point_indices,
                control_point_index_offset,
                arguments,
                offset,
            } => {
                let patches = match patch_indices {
                    Some(held) => Some((buffer(*held)?, *patch_index_offset)),
                    None => None,
                };
                let indices = rt::PatchIndexBuffers {
                    patches,
                    control_points: (buffer(*control_point_indices)?, *control_point_index_offset),
                };
                let arguments = buffer(*arguments)?;
                (encoder.draw_indexed_patches_indirect(
                    *control_points,
                    indices,
                    arguments,
                    *offset,
                ))
                .map_err(of_rt)
            }
            RenderStep::ColorStoreAction { action, index } => {
                (encoder.set_color_store_action(store(*action)?, *index as usize)).map_err(of_rt)
            }
            RenderStep::DepthStoreAction(action) => {
                (encoder.set_depth_store_action(store(*action)?)).map_err(of_rt)
            }
            RenderStep::StencilStoreAction(action) => {
                (encoder.set_stencil_store_action(store(*action)?)).map_err(of_rt)
            }
            // The runtime's calls name no stages: a wait and an update are of every one.
            RenderStep::WaitForFence { fence, .. } => {
                (encoder.wait_for_fence(self.held_fence(*fence)?)).map_err(of_rt)
            }
            RenderStep::UpdateFence { fence, .. } => {
                (encoder.update_fence(self.held_fence(*fence)?)).map_err(of_rt)
            }
            RenderStep::BarrierScope { scope, .. } => {
                encoder.memory_barrier_with_scope(*scope).map_err(of_rt)
            }
            // The runtime's calls name no stages: a use declares the access for every one, and a
            // barrier orders every one.
            RenderStep::BarrierResources { resources, .. } => {
                let held: Answer<Vec<_>> = resources.iter().map(resource).collect();
                encoder.memory_barrier_with_resources(&held?).map_err(of_rt)
            }
            RenderStep::TileBuffer { .. }
            | RenderStep::TileTexture { .. }
            | RenderStep::TileFunctionTable { .. }
            | RenderStep::TileThreadgroupMemory { .. }
            | RenderStep::VertexAmplification(_)
            | RenderStep::DispatchThreadsPerTile(_) => Err(Failure::unavailable(step.call())),
            RenderStep::UseResource {
                resource: held,
                usage: bits,
            }
            | RenderStep::UseResourceInStages {
                resource: held,
                usage: bits,
                ..
            } => {
                (encoder.use_resource(resource(held)?, usage(bits.as_raw() as u64)?)).map_err(of_rt)
            }
            RenderStep::UseResources {
                resources,
                usage: bits,
            }
            | RenderStep::UseResourcesInStages {
                resources,
                usage: bits,
                ..
            } => {
                let usage = usage(bits.as_raw() as u64)?;
                for held in resources {
                    (encoder.use_resource(resource(held)?, usage)).map_err(of_rt)?;
                }
                Ok(())
            }
            RenderStep::UseBuffer {
                buffer: held,
                write,
                ..
            } => {
                let usage = match write {
                    true => rt::ResourceUsage::READ | rt::ResourceUsage::WRITE,
                    false => rt::ResourceUsage::READ,
                };
                (encoder.use_resource(rt::Resource::Buffer(buffer(*held)?), usage)).map_err(of_rt)
            }
            RenderStep::ExecuteCommands {
                commands,
                first,
                count,
            } => {
                let range = super::states::command_range(*first, *count);
                (encoder.execute_commands_in_buffer(self.held_commands(*commands)?, range))
                    .map_err(of_rt)
            }
            RenderStep::ExecuteCommandsOfRange {
                commands,
                range,
                offset,
            } => (encoder.execute_commands_in_buffer_with_range(
                self.held_commands(*commands)?,
                buffer(*range)?,
                *offset,
            ))
            .map_err(of_rt),
            RenderStep::UseHeap(heap) | RenderStep::UseHeapInStages { heap, .. } => {
                (encoder.use_heap(self.held_heap(*heap)?.block.id)).map_err(of_rt)
            }
            RenderStep::UseHeaps(heaps) | RenderStep::UseHeapsInStages { heaps, .. } => {
                for heap in heaps {
                    (encoder.use_heap(self.held_heap(*heap)?.block.id)).map_err(of_rt)?;
                }
                Ok(())
            }
        }
    }
}
