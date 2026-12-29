//! The rt side's mesh render pipeline calls: a state of a case's object, mesh and fragment
//! functions over its targets, with or without `supportIndirectCommandBuffers`; one pass of a
//! case's mesh steps; what a made state answers of its limits; a mesh descriptor read back before
//! any state is made; and an indirect command buffer of mesh commands and a pass that executes it.
//!
//! The runtime takes Metal's mesh descriptor as the translator's
//! ([`rt::MeshPipelineDescriptor`]), so a descriptor is stated and read through the walk both
//! sides share ([`crate::descriptor_reads`]). The runtime keeps no label and takes no binary
//! archive, and it makes no tile render state, so those getters answer refused fields.

use super::states::refuses_as_metal;
use super::{keep, waited_for, RtSide, WAIT};
use crate::case::{
    Answer, CommandDraw, Failure, Field, Handle, MeshCommand, MeshFunctions, MeshSlots, MeshStage,
    MeshStep, PassOutcome,
};
use crate::descriptor_reads;
use crate::mesh_descriptors::{DescriptorSpec, MeshDescriptorFacts};
use crate::pipeline_limits::{floored, Creation, MeshLimitsSpec, MeshStateLimits};
use crate::transcript::{Negative, Value};
use metal2vulkan_runtime as rt;

/// A typed error of the runtime as the failure it records.
fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

/// `label`: the runtime keeps none, on a descriptor or on what it makes of one.
fn label() -> Field<Option<String>> {
    Err(Failure::unavailable("label"))
}

/// `binaryArchives`: the runtime takes no binary archive.
fn binary_archives() -> Field<u64> {
    Err(Failure::unavailable("binaryArchives"))
}

/// `maxTotalThreadsPerThreadgroup`, a tile threadgroup's: the runtime makes no tile render state,
/// so a drawing state has no such getter.
fn tile_threads() -> Field<u64> {
    Err(Failure::unavailable("maxTotalThreadsPerThreadgroup"))
}

/// The mesh family's colour format, [`crate::case::TARGET_FORMAT`].
const TARGET: rt::PixelFormat = rt::PixelFormat::RGBA32Uint;

/// The mesh family's depth format ([`MeshFunctions::depth`]).
const DEPTH: rt::PixelFormat = rt::PixelFormat::Depth32Float;

impl RtSide<'_> {
    /// The translator's mesh descriptor of the library's `mesh` function, and of `object` where
    /// the case names one, every other field Metal's default.
    pub(super) fn mesh_stages(
        &self,
        library: Handle,
        object: Option<&str>,
        mesh: &str,
    ) -> Answer<rt::MeshPipelineDescriptor> {
        let mut descriptor = rt::MeshPipelineDescriptor::new(self.kernel(library, mesh)?);
        descriptor.object = object
            .map(|object| self.kernel(library, object))
            .transpose()?;
        Ok(descriptor)
    }

    /// [`crate::case::Side::mesh_pipeline`], and with `for_commands`
    /// [`crate::case::Side::mesh_pipeline_for_commands`]: the runtime's state of the functions over
    /// `functions.attachments` colour attachments of [`TARGET`].
    pub(super) fn mesh_state(
        &mut self,
        library: Handle,
        functions: &MeshFunctions<'_>,
        for_commands: bool,
    ) -> Answer<Handle> {
        let mut descriptor = self.mesh_stages(library, functions.object, functions.mesh)?;
        descriptor.fragment = Some(self.kernel(library, functions.fragment)?);
        if let Some(constants) = functions.constants {
            let stages = [
                Some(&mut descriptor.mesh),
                descriptor.object.as_mut(),
                descriptor.fragment.as_mut(),
            ];
            for stage in stages.into_iter().flatten() {
                if let rt::StageSource::Function(function) = stage {
                    function.constants = crate::function_facts::constant_values(constants);
                }
            }
        }
        for at in 0..functions.attachments as usize {
            let slot = (descriptor.color_attachments.get_mut(at))
                .ok_or_else(|| Failure::named("NoSuchAttachment", format!("color {at}")))?;
            *slot = Some(rt::ColorAttachmentDescriptor::new(TARGET));
        }
        descriptor.depth_format = functions.depth.then_some(DEPTH);
        descriptor.support_indirect_command_buffers = for_commands;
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

    /// [`crate::case::Side::mesh_pass`]: one render pass over `targets`, each cleared to zero and
    /// stored, and `depth`, cleared to 1 and stored, every step encoded whatever an earlier one answered (a refused call leaves the
    /// encoder as it was), then the command buffer committed and waited for within [`WAIT`].
    pub(super) fn run_mesh_pass(
        &mut self,
        targets: &[Handle],
        depth: Option<Handle>,
        steps: &[MeshStep],
    ) -> Answer<PassOutcome> {
        let pass = self.mesh_targets(targets, depth)?;
        let queue = self.queue()?.clone();
        let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        let refused: Vec<Option<Failure>> = (steps.iter())
            .map(|step| {
                (self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder))
                    .and_then(|()| self.mesh_step(&mut encoder, step))
                    .err()
            })
            .collect();
        encoder.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        for (step, refused) in steps.iter().zip(&refused) {
            if refused.is_some() {
                continue;
            }
            match step {
                MeshStep::Pipeline(state) => {
                    self.drawn.insert(state.0 as usize);
                }
                MeshStep::DepthStencilState(state) => {
                    let state = self.depth_stencils.get(state.0 as usize);
                    let note = state.and_then(rt::DepthStencilState::precision_note);
                    self.encoder_notes.extend(note);
                }
                MeshStep::DepthBias(v) if v.bias != 0.0 || v.slope_scale != 0.0 => {
                    (self.encoder_notes).insert(rt::RenderCommandEncoder::DEPTH_BIAS_NOTE);
                }
                _ => {}
            }
        }
        Ok(mesh_outcome(refused, &command_buffer))
    }

    /// A range setter of the object or the mesh stage: the runtime's setter of one slot, once a
    /// slot of the range.
    fn mesh_range(
        &self,
        encoder: &mut rt::RenderCommandEncoder,
        stage: MeshStage,
        first: u32,
        slots: &MeshSlots,
    ) -> Answer<()> {
        let sampler_step = |sampler, clamp, index| match stage {
            MeshStage::Object => MeshStep::ObjectSampler {
                sampler,
                clamp,
                index,
            },
            MeshStage::Mesh => MeshStep::MeshSampler {
                sampler,
                clamp,
                index,
            },
        };
        let steps: Vec<MeshStep> = match slots {
            MeshSlots::Buffers(buffers) => (buffers.iter().zip(first..))
                .map(|(&(buffer, offset), index)| match stage {
                    MeshStage::Object => MeshStep::ObjectBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    MeshStage::Mesh => MeshStep::MeshBuffer {
                        buffer,
                        offset,
                        index,
                    },
                })
                .collect(),
            MeshSlots::Textures(textures) => (textures.iter().zip(first..))
                .map(|(&texture, index)| match stage {
                    MeshStage::Object => MeshStep::ObjectTexture { texture, index },
                    MeshStage::Mesh => MeshStep::MeshTexture { texture, index },
                })
                .collect(),
            MeshSlots::Samplers(samplers) => (samplers.iter().zip(first..))
                .map(|(&sampler, index)| sampler_step(sampler, None, index))
                .collect(),
            MeshSlots::ClampedSamplers(samplers) => (samplers.iter().zip(first..))
                .map(|(&(sampler, clamp), index)| sampler_step(sampler, Some(clamp), index))
                .collect(),
        };
        for step in &steps {
            self.mesh_step(encoder, step)?;
        }
        Ok(())
    }

    /// The pass over `targets`, each cleared to zero and stored, and `depth`, cleared to 1 and
    /// stored.
    fn mesh_targets(
        &self,
        targets: &[Handle],
        depth: Option<Handle>,
    ) -> Answer<rt::RenderPassDescriptor> {
        let mut pass = rt::RenderPassDescriptor::default();
        for (at, &target) in targets.iter().enumerate() {
            let texture = self.held_texture(target)?.clone();
            let attachment = (pass.color_attachments.get_mut(at))
                .ok_or_else(|| Failure::named("NoSuchAttachment", format!("color {at}")))?;
            attachment.texture = Some(texture);
            attachment.load_action = rt::LoadAction::Clear;
            attachment.clear_color = rt::ClearColor::new(0.0, 0.0, 0.0, 0.0);
            attachment.store_action = rt::StoreAction::Store;
        }
        if let Some(depth) = depth {
            let attachment = &mut pass.depth_attachment;
            attachment.texture = Some(self.held_texture(depth)?.clone());
            attachment.load_action = rt::LoadAction::Clear;
            attachment.clear_depth = 1.0;
            attachment.store_action = rt::StoreAction::Store;
        }
        Ok(pass)
    }

    /// One step of a mesh pass on `encoder`.
    fn mesh_step(&self, encoder: &mut rt::RenderCommandEncoder, step: &MeshStep) -> Answer<()> {
        match step {
            MeshStep::Pipeline(state) => {
                let state = (self.render_pipelines.get(state.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("mesh pipeline {}", state.0))
                })?;
                encoder.set_render_pipeline_state(state).map_err(of_rt)
            }
            MeshStep::ObjectBuffer {
                buffer,
                offset,
                index,
            } => (encoder.set_object_buffer(Some(self.held(*buffer)?), *offset, *index))
                .map_err(of_rt),
            MeshStep::ObjectBytes { bytes, index } => {
                encoder.set_object_bytes(bytes, *index).map_err(of_rt)
            }
            MeshStep::MeshBuffer {
                buffer,
                offset,
                index,
            } => {
                (encoder.set_mesh_buffer(Some(self.held(*buffer)?), *offset, *index)).map_err(of_rt)
            }
            MeshStep::ObjectThreadgroupMemoryLength { length, index } => {
                (encoder.set_object_threadgroup_memory_length(*length, *index)).map_err(of_rt)
            }
            MeshStep::MeshBytes { bytes, index } => {
                encoder.set_mesh_bytes(bytes, *index).map_err(of_rt)
            }
            MeshStep::ObjectBufferOffset { offset, index } => {
                (encoder.set_object_buffer_offset(*offset, *index)).map_err(of_rt)
            }
            MeshStep::MeshBufferOffset { offset, index } => {
                (encoder.set_mesh_buffer_offset(*offset, *index)).map_err(of_rt)
            }
            MeshStep::ObjectTexture { texture, index } => (encoder
                .set_object_texture(Some(self.held_texture(*texture)?), *index))
            .map_err(of_rt),
            MeshStep::MeshTexture { texture, index } => (encoder
                .set_mesh_texture(Some(self.held_texture(*texture)?), *index))
            .map_err(of_rt),
            MeshStep::ObjectSampler {
                sampler,
                clamp,
                index,
            } => {
                let sampler = Some(self.held_sampler(*sampler)?);
                match clamp {
                    None => encoder.set_object_sampler_state(sampler, *index),
                    Some(clamp) => encoder.set_object_sampler_state_with_lod_clamps(
                        sampler, clamp.min, clamp.max, *index,
                    ),
                }
                .map_err(of_rt)
            }
            MeshStep::MeshSampler {
                sampler,
                clamp,
                index,
            } => {
                let sampler = Some(self.held_sampler(*sampler)?);
                match clamp {
                    None => encoder.set_mesh_sampler_state(sampler, *index),
                    Some(clamp) => encoder.set_mesh_sampler_state_with_lod_clamps(
                        sampler, clamp.min, clamp.max, *index,
                    ),
                }
                .map_err(of_rt)
            }
            MeshStep::Range {
                stage,
                first,
                slots,
            } => self.mesh_range(encoder, *stage, *first, slots),
            MeshStep::DepthStencilState(state) => {
                let state = (self.depth_stencils.get(state.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("depth/stencil state {}", state.0))
                })?;
                encoder.set_depth_stencil_state(Some(state)).map_err(of_rt)
            }
            MeshStep::DepthBias(v) => {
                encoder.set_depth_bias(v.bias, v.slope_scale, v.clamp);
                Ok(())
            }
            MeshStep::DrawThreadgroups {
                groups,
                object,
                mesh,
            } => (encoder.draw_mesh_threadgroups(*groups, *object, *mesh)).map_err(of_rt),
            MeshStep::DrawThreads {
                threads,
                object,
                mesh,
            } => (encoder.draw_mesh_threads(*threads, *object, *mesh)).map_err(of_rt),
            MeshStep::DrawIndirect {
                buffer,
                offset,
                object,
                mesh,
            } => (encoder.draw_mesh_threadgroups_indirect(
                self.held(*buffer)?,
                *offset,
                *object,
                *mesh,
            ))
            .map_err(of_rt),
            // The runtime's calls take no stages: a barrier orders every one.
            MeshStep::BarrierScope { scope: bits, .. } => {
                let named = (u32::try_from(*bits).ok())
                    .and_then(|bits| metal2vulkan::metal::BarrierScope::try_from(bits).ok());
                let scope = named
                    .ok_or_else(|| Failure::named("NoSuchBarrierScope", format!("{bits:#x}")))?;
                encoder.memory_barrier_with_scope(scope).map_err(of_rt)
            }
            MeshStep::BarrierResources { buffers, .. } => {
                let held: Answer<Vec<_>> = (buffers.iter())
                    .map(|&buffer| self.held(buffer).map(rt::Resource::Buffer))
                    .collect();
                encoder.memory_barrier_with_resources(&held?).map_err(of_rt)
            }
        }
    }

    /// [`crate::case::Side::mesh_pipeline_limits`]: the runtime's state of the descriptor,
    /// rasterization disabled, and what it answers of its limits, or Metal's refusal where the
    /// runtime's error is one.
    pub(super) fn mesh_limits(
        &mut self,
        library: Handle,
        spec: &MeshLimitsSpec<'_>,
    ) -> Answer<Creation<MeshStateLimits>> {
        let mut descriptor = self.mesh_stages(library, spec.object, spec.mesh)?;
        descriptor.rasterization_enabled = false;
        descriptor.max_vertex_amplification_count = spec.amplification;
        let stated = |held: u32| (held != 0).then_some(held);
        descriptor.max_total_threads_per_object_threadgroup = stated(spec.max_object);
        descriptor.max_total_threads_per_mesh_threadgroup = stated(spec.max_mesh);
        descriptor.max_total_threadgroups_per_mesh_grid = stated(spec.max_grid);
        descriptor.payload_memory_length = stated(spec.payload);
        let on = self.on;
        let state = match (on.device)
            .new_mesh_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
        {
            Ok(state) => state,
            Err(error) if refuses_as_metal(&error) => return Ok(Creation::refused()),
            Err(error) => return Err(on.failure(&error)),
        };
        let object = spec.object.is_some();
        Ok(Creation::made(MeshStateLimits {
            max_total_threads_per_object_threadgroup: object
                .then(|| floored(u64::from(state.max_total_threads_per_object_threadgroup()))),
            max_total_threads_per_mesh_threadgroup: floored(u64::from(
                state.max_total_threads_per_mesh_threadgroup(),
            )),
            object_thread_execution_width: object
                .then(|| u64::from(state.object_thread_execution_width())),
            mesh_thread_execution_width: u64::from(state.mesh_thread_execution_width()),
            max_total_threadgroups_per_mesh_grid: u64::from(
                state.max_total_threadgroups_per_mesh_grid(),
            ),
            required_threads_per_object_threadgroup: state
                .required_threads_per_object_threadgroup()
                .map(u64::from),
            required_threads_per_mesh_threadgroup: state
                .required_threads_per_mesh_threadgroup()
                .map(u64::from),
            max_total_threads_per_threadgroup: tile_threads(),
        }))
    }

    /// [`crate::case::Side::mesh_descriptor_facts`]: the translator's descriptor of the library's
    /// stages, stated and reset as the spec's shape says, then read. The runtime has no mutable
    /// descriptor object, so Metal's `init` is `MeshPipelineDescriptor::new` and its `reset` is the
    /// same call again, the stages set again after it, as the Metal side sets them.
    pub(super) fn mesh_descriptor(
        &self,
        library: Handle,
        spec: &DescriptorSpec<'_>,
    ) -> Answer<MeshDescriptorFacts> {
        let fresh = || -> Answer<rt::MeshPipelineDescriptor> {
            let mut descriptor = self.mesh_stages(library, spec.object, spec.mesh)?;
            descriptor.fragment = Some(self.kernel(library, spec.fragment)?);
            Ok(descriptor)
        };
        let mut descriptor = fresh()?;
        if spec.shape.sets() {
            descriptor_reads::state_mesh(&mut descriptor);
        }
        if spec.shape.resets() {
            descriptor = fresh()?;
        }
        Ok(descriptor_reads::read_mesh(
            &descriptor,
            label(),
            binary_archives(),
            !spec.shape.resets(),
        ))
    }

    /// [`crate::case::Side::mesh_command_buffer`]: the runtime's indirect command buffer of both
    /// mesh draw kinds, each command, which the CPU encodes, setting its own state and buffers.
    pub(super) fn mesh_commands(&mut self, commands: &[MeshCommand]) -> Answer<Handle> {
        let mut descriptor = rt::IndirectCommandBufferDescriptor::new();
        descriptor.command_types = rt::IndirectCommandType::DRAW_MESH_THREADGROUPS
            | rt::IndirectCommandType::DRAW_MESH_THREADS;
        descriptor.inherit_pipeline_state = false;
        descriptor.inherit_buffers = false;
        descriptor.max_object_buffer_bind_count = 1;
        descriptor.max_mesh_buffer_bind_count = 1;
        let count = u32::try_from(commands.len().max(1))
            .map_err(|_| Failure::named("TooManyCommands", format!("{}", commands.len())))?;
        let on = self.on;
        let made = (on.device.new_indirect_command_buffer(&descriptor, count))
            .map_err(|error| on.failure(&error))?;
        for (at, command) in (0..).zip(commands) {
            let encoded = made.indirect_render_command(at).map_err(of_rt)?;
            let state =
                (self.render_pipelines.get(command.pipeline.0 as usize)).ok_or_else(|| {
                    Failure::named(
                        "NoSuchHandle",
                        format!("mesh pipeline {}", command.pipeline.0),
                    )
                })?;
            encoded.set_render_pipeline_state(state).map_err(of_rt)?;
            for &(buffer, index) in &command.object_buffers {
                let buffer = Some(self.held(buffer)?);
                encoded.set_object_buffer(buffer, 0, index).map_err(of_rt)?;
            }
            for &(buffer, index) in &command.mesh_buffers {
                let buffer = Some(self.held(buffer)?);
                encoded.set_mesh_buffer(buffer, 0, index).map_err(of_rt)?;
            }
            match command.draw {
                CommandDraw::Threadgroups {
                    groups,
                    object,
                    mesh,
                } => encoded.draw_mesh_threadgroups(groups, object, mesh),
                CommandDraw::Threads {
                    threads,
                    object,
                    mesh,
                } => encoded.draw_mesh_threads(threads, object, mesh),
            }
            .map_err(of_rt)?;
            self.drawn.insert(command.pipeline.0 as usize);
        }
        Ok(keep(&mut self.indirect_commands, made))
    }

    /// [`crate::case::Side::execute_mesh_commands`]: one render pass over `targets`, as
    /// [`run_mesh_pass`](Self::run_mesh_pass)'s, that declares `used` read and written and
    /// executes every command of `commands`. The runtime orders what a pass uses by the encoder,
    /// whichever of its stages does.
    pub(super) fn run_mesh_commands(
        &mut self,
        targets: &[Handle],
        commands: Handle,
        used: &[Handle],
    ) -> Answer<PassOutcome> {
        let pass = self.mesh_targets(targets, None)?;
        let buffer = self.held_commands(commands)?.clone();
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        let usage = rt::ResourceUsage::READ | rt::ResourceUsage::WRITE;
        let mut refused = Vec::with_capacity(used.len() + 2);
        for &used in used {
            let used = rt::Resource::Buffer(self.held(used)?);
            refused.push(encoder.use_resource(used, usage).map_err(of_rt).err());
        }
        let executed = encoder.execute_commands_in_buffer(&buffer, 0..buffer.size());
        refused.push(executed.map_err(of_rt).err());
        encoder.end_encoding();
        refused.push(command_buffer.commit().map_err(of_rt).err());
        Ok(mesh_outcome(refused, &command_buffer))
    }
}

/// What a mesh pass whose steps answered `refused` ended as, once `command_buffer`, committed,
/// ended within [`WAIT`].
fn mesh_outcome(refused: Vec<Option<Failure>>, command_buffer: &rt::CommandBuffer) -> PassOutcome {
    match waited_for(command_buffer, WAIT) {
        None => PassOutcome {
            refused,
            status: Value::Nothing(Negative::NeverReturned),
            error: None,
        },
        Some(word) => PassOutcome {
            refused,
            status: Value::unit_variant(word),
            error: (command_buffer.error()).map(|error| Value::unit_variant(format!("{error:?}"))),
        },
    }
}
