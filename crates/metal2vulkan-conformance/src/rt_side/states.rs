//! The rt side's state and target calls that the runtime has the counterpart of: a compute state's
//! limit under its descriptor, a compute state for indirect commands (the runtime's typed refusal),
//! a compute state of a whole descriptor, a command queue's slots, a fragment fill, an indirect
//! command buffer whose commands the CPU encodes, an execution of one over a range the GPU writes,
//! and a render target of the mesh family's format.

use super::{keep, waited_for, RtSide, QUEUE_COMMAND_BUFFERS, WAIT};
use crate::case::{
    Answer, CommandCopier, CommandCopies, CopyState, EncodedRange, FragmentFill, FragmentFilled,
    Handle, HostCall, RangeWrite, Side, StageInput,
};
use crate::indirect_commands::{
    CommandsMade, ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::pipeline_facts::ComputeStateSpec;
use crate::pipeline_limits::{floored, ComputeLimitsSpec, ComputeStateLimits, Creation};
use crate::transcript::{Negative, Value};
use metal2vulkan_runtime as rt;

/// A typed error of the runtime as the failure it records.
fn of_rt(error: rt::Error) -> crate::case::Failure {
    crate::case::Failure::of_rt(&error)
}

/// Commands `first..first + count`, a bound past `u32` its last, which no buffer reaches.
pub(super) fn command_range(first: u64, count: u64) -> std::ops::Range<u32> {
    let bound = |at: u64| u32::try_from(at).unwrap_or(u32::MAX);
    bound(first)..bound(first.saturating_add(count))
}

/// Whether the runtime's error is Metal's own refusal of the descriptor: its validation's
/// (`Refused`) or the translator's refusal of a descriptor Metal refuses (`InvalidDescriptor`).
pub(super) fn refuses_as_metal(error: &rt::Error) -> bool {
    matches!(
        error,
        rt::Error::Refused(_)
            | rt::Error::Translation {
                error: metal2vulkan::error::Error::InvalidDescriptor(_),
                ..
            }
    )
}

impl RtSide<'_> {
    /// The library's `entry` as a stage of a descriptor.
    pub(super) fn kernel(&self, library: Handle, entry: &str) -> Answer<rt::StageSource> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(rt::StageSource::Function(rt::FunctionDescriptor::new(
            function,
        )))
    }

    /// [`crate::case::Side::compute_pipeline_limits`]: the runtime's state of the descriptor, and
    /// its `maxTotalThreadsPerThreadgroup`, or Metal's refusal where the runtime's error is one.
    pub(super) fn compute_limits(
        &mut self,
        library: Handle,
        spec: &ComputeLimitsSpec<'_>,
    ) -> Answer<Creation<ComputeStateLimits>> {
        let mut descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, spec.entry)?);
        descriptor.max_total_threads_per_threadgroup =
            (spec.max_total_threads != 0).then_some(spec.max_total_threads);
        let on = self.on;
        match (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
        {
            Ok(state) => Ok(Creation::made(ComputeStateLimits {
                max_total_threads_per_threadgroup: floored(u64::from(
                    state.max_total_threads_per_threadgroup(),
                )),
            })),
            Err(error) if refuses_as_metal(&error) => Ok(Creation::refused()),
            Err(error) => Err(on.failure(&error)),
        }
    }

    /// [`crate::case::Side::compute_pipeline_for_commands`]: the runtime's state of the kernel
    /// with `supportIndirectCommandBuffers` set, under the stage input where the case names one.
    pub(super) fn compute_state_for_commands(
        &mut self,
        library: Handle,
        entry: &str,
        stage_input: Option<&StageInput>,
    ) -> Answer<Handle> {
        let mut descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, entry)?);
        descriptor.support_indirect_command_buffers = true;
        descriptor.stage_input = stage_input.map(super::fields::stage_input_descriptor);
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(keep(&mut self.pipelines, state))
    }

    /// [`crate::case::Side::compute_pipeline_with_descriptor`]: the runtime's state of the
    /// descriptor's kernel, `supportIndirectCommandBuffers` and `requiredThreadsPerThreadgroup`.
    /// The runtime takes no label: a state's label is its consumer's.
    pub(super) fn described_compute(
        &mut self,
        library: Handle,
        spec: &ComputeStateSpec<'_>,
    ) -> Answer<Handle> {
        let kernel = match spec.constants {
            None => self.kernel(library, spec.entry)?,
            Some(constants) => {
                let function = (self.held_library(library)?.function(spec.entry))
                    .map_err(|error| self.on.translation_failure(&error))?;
                let mut function = rt::FunctionDescriptor::new(function);
                function.constants = crate::function_facts::constant_values(constants);
                rt::StageSource::Function(function)
            }
        };
        let mut descriptor = rt::ComputePipelineDescriptor::new(kernel);
        descriptor.support_indirect_command_buffers = spec.support_indirect_command_buffers;
        descriptor.required_threads_per_threadgroup = spec.required_threads_per_threadgroup;
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(keep(&mut self.pipelines, state))
    }

    /// [`crate::case::Side::queue_slots`]: the probe both sides run, on a queue of the runtime's
    /// made with `max` (`newCommandQueue`'s count where none is named) and another queue.
    pub(super) fn slots(
        &mut self,
        max: Option<u32>,
        cap: u32,
    ) -> Answer<crate::queue_slots::QueueSlots> {
        let device = &self.on.device;
        let queue =
            (device.new_command_queue(max.unwrap_or(QUEUE_COMMAND_BUFFERS))).map_err(of_rt)?;
        let other = (device.new_command_queue(QUEUE_COMMAND_BUFFERS)).map_err(of_rt)?;
        crate::queue_slots::probe(
            cap,
            move || queue.command_buffer().map_err(of_rt),
            || other.command_buffer().is_ok(),
        )
    }

    /// [`crate::case::Side::fragment_fill`]: the runtime's state of the two functions over one
    /// colour attachment of the fill's format, a Private target, one pass that loads nothing and
    /// stores, the buffers at fragment indices 0 and up, one `drawPrimitives:` of triangles, and
    /// then a blit of level 0 into a Shared buffer, each command buffer waited for within
    /// [`WAIT`].
    pub(super) fn fill(&mut self, fill: &FragmentFill<'_>) -> Answer<FragmentFilled> {
        let function = |name: &str| -> Answer<rt::StageSource> {
            let function = (self.held_library(fill.library)?.function(name))
                .map_err(|error| self.on.translation_failure(&error))?;
            Ok(rt::StageSource::Function(rt::FunctionDescriptor::new(
                function,
            )))
        };
        let mut descriptor = rt::RenderPipelineDescriptor::new(function(fill.vertex)?);
        descriptor.fragment = Some(function(fill.fragment)?);
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(fill.format));
        let on = self.on;
        let state = (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let [width, height] = fill.size;
        let mut target =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, fill.format, width, height);
        target.usage = rt::TextureUsage::RENDER_TARGET;
        target.storage_mode = rt::StorageMode::Private;
        let index = on.texture_index(target.pixel_format, target.usage);
        let target = on.device.new_texture(&target, index).map_err(of_rt)?;
        let bound = (fill.buffers.iter())
            .map(|&handle| self.held(handle).cloned())
            .collect::<Answer<Vec<rt::Buffer>>>()?;
        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(target.clone());
        attachment.load_action = rt::LoadAction::DontCare;
        attachment.store_action = rt::StoreAction::Store;
        let queue = self.queue()?.clone();
        let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        let encoded = (|| {
            encoder.set_render_pipeline_state(&state).map_err(of_rt)?;
            for (index, buffer) in bound.iter().enumerate() {
                (encoder.set_fragment_buffer(Some(buffer), 0, index as u32)).map_err(of_rt)?;
            }
            self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
            (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, fill.vertices, 1, 0))
                .map_err(of_rt)
        })();
        encoder.end_encoding();
        encoded?;
        command_buffer.commit().map_err(of_rt)?;
        let status = waited_for(&command_buffer, WAIT)
            .map_or(Value::Nothing(Negative::NeverReturned), Value::unit_variant);
        let at = keep(&mut self.render_pipelines, state);
        self.drawn.insert(at.0 as usize);
        let bytes = self.read_level(&target, fill.size, fill.row_pitch)?;
        keep(&mut self.textures, target);
        Ok(FragmentFilled { status, bytes })
    }

    /// [`Side::encoded_range`]: the runtime's indirect command buffer
    /// (`Device::new_indirect_command_buffer`), encoded by the kernel through its
    /// `gpu_resource_id`, and executed over the range a buffer holds
    /// (`RenderCommandEncoder::execute_commands_in_buffer_with_range`), all in one command
    /// buffer, the range written first as the run states.
    pub(super) fn execute_range(&mut self, run: &EncodedRange<'_>) -> Answer<FragmentFilled> {
        let function = |side: &Self, library: Handle, name: &str| -> Answer<rt::StageSource> {
            let function = (side.held_library(library)?.function(name))
                .map_err(|error| side.on.translation_failure(&error))?;
            Ok(rt::StageSource::Function(rt::FunctionDescriptor::new(
                function,
            )))
        };
        let on = self.on;
        // A render pipeline over one attachment of the run's format: the commands' state, or the
        // rasterization-disabled writer of the range.
        let render_state = |vertex: rt::StageSource, fragment: Option<rt::StageSource>| {
            let rasterizes = fragment.is_some();
            let mut descriptor = rt::RenderPipelineDescriptor::new(vertex);
            descriptor.fragment = fragment;
            descriptor.rasterization_enabled = rasterizes;
            descriptor.support_indirect_command_buffers = rasterizes;
            descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(run.format));
            // The commands' state takes the run's vertex descriptor and tessellation state.
            if rasterizes {
                descriptor.vertex_descriptor =
                    (run.vertex_layout.as_ref()).map(super::fields::vertex_descriptor);
                descriptor.tessellation =
                    (run.tessellation.as_ref()).map(super::fields::tessellation_descriptor);
            }
            (on.device)
                .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
                .map_err(|error| on.failure(&error))
        };
        let kernel = match run.kernel {
            None => None,
            Some(name) => {
                let kernel = rt::ComputePipelineDescriptor::new(function(self, run.library, name)?);
                let state = (on.device)
                    .new_compute_pipeline_state(&kernel, |samplers| Ok(on.sampler_ids(samplers)));
                Some(state.map_err(|error| on.failure(&error))?)
            }
        };
        let state = render_state(
            function(self, run.library, run.vertex)?,
            Some(function(self, run.library, run.fragment)?),
        )?;
        let (writer, from, params) = match run.written {
            RangeWrite::Copied { from } => (None, Some(self.held(from)?.clone()), None),
            RangeWrite::Drawn {
                library,
                function: name,
                params,
            } => (
                Some(render_state(function(self, library, name)?, None)?),
                None,
                Some(self.held(params)?.clone()),
            ),
        };
        let mut descriptor = rt::IndirectCommandBufferDescriptor::new();
        descriptor.command_types =
            rt::IndirectCommandType::from_bits(u64::from(run.command_types.as_raw()));
        descriptor.inherit_pipeline_state = true;
        descriptor.inherit_buffers = run.inherited.is_some();
        descriptor.max_vertex_buffer_bind_count = run.bind_counts[0];
        descriptor.max_fragment_buffer_bind_count = run.bind_counts[1];
        let icb = (on.device)
            .new_indirect_command_buffer(&descriptor, run.commands)
            .map_err(of_rt)?;
        for call in run.host {
            match call {
                HostCall::Command { command, steps } => {
                    let encoded = icb.indirect_render_command(*command).map_err(of_rt)?;
                    for step in steps {
                        self.encode_render_command(&encoded, step)?;
                    }
                }
                HostCall::Reset { first, count } => {
                    icb.reset(*first..first + count).map_err(of_rt)?;
                }
            }
        }
        let arguments = self.buffer(&icb.gpu_resource_id().to_le_bytes())?;
        let arguments = self.held(arguments)?.clone();
        // The buffer the pass executes: the encoded one, or the one its commands are copied into.
        let executed = match run.copied {
            Some(CommandCopies { within: false, .. }) => (on.device)
                .new_indirect_command_buffer(&descriptor, run.commands)
                .map_err(of_rt)?,
            Some(CommandCopies { within: true, .. }) | None => icb.clone(),
        };
        let copier = match run.copied.map(|copied| copied.by) {
            None | Some(CommandCopier::Blit { .. }) => None,
            Some(
                CommandCopier::Kernel {
                    library,
                    function: name,
                    copies,
                    count,
                }
                | CommandCopier::Vertex {
                    library,
                    function: name,
                    copies,
                    count,
                },
            ) => {
                let mut ids = executed.gpu_resource_id().to_le_bytes().to_vec();
                ids.extend(icb.gpu_resource_id().to_le_bytes());
                let ids = self.buffer(&ids)?;
                let stage = function(self, library, name)?;
                let state = match run.copied.map(|copied| copied.by) {
                    Some(CommandCopier::Vertex { .. }) => {
                        CopyState::Vertex(render_state(stage, None)?)
                    }
                    _ => CopyState::Kernel(
                        (on.device)
                            .new_compute_pipeline_state(
                                &rt::ComputePipelineDescriptor::new(stage),
                                |samplers| Ok(on.sampler_ids(samplers)),
                            )
                            .map_err(|error| on.failure(&error))?,
                    ),
                };
                let buffers = [self.held(ids)?.clone(), self.held(copies)?.clone()];
                Some((state, buffers, count))
            }
        };
        let cloned = |side: &Self, handles: &[Handle]| {
            (handles.iter())
                .map(|&handle| side.held(handle).cloned())
                .collect::<Answer<Vec<rt::Buffer>>>()
        };
        let buffers = cloned(self, run.buffers)?;
        let used = cloned(self, run.used)?;
        let mut inherited = Vec::new();
        for bound in run.inherited.unwrap_or_default() {
            inherited.push((bound, self.held(bound.buffer)?.clone()));
        }
        let range = self.held(run.range)?.clone();
        let [width, height] = run.size;
        let mut target =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, run.format, width, height);
        target.usage = rt::TextureUsage::RENDER_TARGET;
        target.storage_mode = rt::StorageMode::Private;
        let index = on.texture_index(target.pixel_format, target.usage);
        let target = on.device.new_texture(&target, index).map_err(of_rt)?;
        let queue = self.queue()?.clone();
        let mut command_buffer = queue.command_buffer().map_err(of_rt)?;

        // The kernel encodes the commands, one thread a command.
        if let Some(kernel) = &kernel {
            let mut compute = (command_buffer.compute_command_encoder(rt::DispatchType::Serial))
                .map_err(of_rt)?;
            let encoded = (|| {
                compute.set_compute_pipeline_state(kernel).map_err(of_rt)?;
                (compute.set_buffer(Some(&arguments), 0, 0)).map_err(of_rt)?;
                for (index, buffer) in (1..).zip(&buffers) {
                    (compute.set_buffer(Some(buffer), 0, index)).map_err(of_rt)?;
                }
                let written = rt::Resource::IndirectCommandBuffer(&icb);
                (compute.use_resource(written, rt::ResourceUsage::WRITE)).map_err(of_rt)?;
                let threads = [run.commands, 1, 1];
                (compute.dispatch_threads(threads, [run.commands.min(64), 1, 1])).map_err(of_rt)
            })();
            compute.end_encoding();
            encoded?;
        }

        if let Some(CommandCopies {
            by: CommandCopier::Blit { first, count, to },
            ..
        }) = run.copied
        {
            let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
            let copied =
                blit.copy_indirect_command_buffer(&icb, first..first + count, &executed, to);
            blit.end_encoding();
            copied.map_err(of_rt)?;
        }
        let copy_uses = [
            (&icb, rt::ResourceUsage::READ),
            (&executed, rt::ResourceUsage::WRITE),
        ];
        match &copier {
            None => {}
            Some((CopyState::Kernel(kernel), buffers, count)) => {
                let mut compute = (command_buffer
                    .compute_command_encoder(rt::DispatchType::Serial))
                .map_err(of_rt)?;
                let encoded = (|| {
                    compute.set_compute_pipeline_state(kernel).map_err(of_rt)?;
                    for (index, buffer) in (0..).zip(buffers) {
                        (compute.set_buffer(Some(buffer), 0, index)).map_err(of_rt)?;
                    }
                    for (commands, usage) in copy_uses {
                        let used = rt::Resource::IndirectCommandBuffer(commands);
                        compute.use_resource(used, usage).map_err(of_rt)?;
                    }
                    (compute.dispatch_threads([*count, 1, 1], [(*count).min(64), 1, 1]))
                        .map_err(of_rt)
                })();
                compute.end_encoding();
                encoded?;
            }
            Some((CopyState::Vertex(state), buffers, count)) => {
                let mut pass = rt::RenderPassDescriptor::default();
                pass.color_attachments[0].texture = Some(target.clone());
                let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
                self.encoder_notes.extend(pass.precision_notes());
                let encoded = (|| {
                    for (commands, usage) in copy_uses {
                        let used = rt::Resource::IndirectCommandBuffer(commands);
                        encoder.use_resource(used, usage).map_err(of_rt)?;
                    }
                    encoder.set_render_pipeline_state(state).map_err(of_rt)?;
                    for (index, buffer) in (0..).zip(buffers) {
                        (encoder.set_vertex_buffer(Some(buffer), 0, index)).map_err(of_rt)?;
                    }
                    self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                    (encoder.draw_primitives(rt::PrimitiveType::Point, 0, *count, 1, 0))
                        .map_err(of_rt)
                })();
                encoder.end_encoding();
                encoded?;
            }
        }

        if let Some(from) = &from {
            let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
            let copied = blit.copy_from_buffer_to_buffer(from, 0, &range, run.offset, 8);
            blit.end_encoding();
            copied.map_err(of_rt)?;
        }

        let mut pass = rt::RenderPassDescriptor::default();
        let attachment = &mut pass.color_attachments[0];
        attachment.texture = Some(target.clone());
        attachment.load_action = rt::LoadAction::Clear;
        attachment.clear_color = rt::ClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        };
        attachment.store_action = rt::StoreAction::Store;
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        let encoded = (|| {
            for buffer in &used {
                (encoder.use_resource(rt::Resource::Buffer(buffer), rt::ResourceUsage::READ))
                    .map_err(of_rt)?;
            }
            if let (Some(writer), Some(params)) = (&writer, &params) {
                encoder.set_render_pipeline_state(writer).map_err(of_rt)?;
                (encoder.set_vertex_buffer(Some(params), 0, 0)).map_err(of_rt)?;
                (encoder.set_vertex_buffer(Some(&range), run.offset, 1)).map_err(of_rt)?;
                self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                (encoder.draw_primitives(rt::PrimitiveType::Point, 0, 2, 1, 0)).map_err(of_rt)?;
                encoder.memory_barrier().map_err(of_rt)?;
            }
            encoder.set_render_pipeline_state(&state).map_err(of_rt)?;
            for (bound, buffer) in &inherited {
                let (offset, index) = (bound.offset, bound.index);
                match bound.fragment {
                    true => encoder.set_fragment_buffer(Some(buffer), offset, index),
                    false => encoder.set_vertex_buffer(Some(buffer), offset, index),
                }
                .map_err(of_rt)?;
            }
            self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
            (encoder.execute_commands_in_buffer_with_range(&executed, &range, run.offset))
                .map_err(of_rt)
        })();
        encoder.end_encoding();
        encoded?;
        command_buffer.commit().map_err(of_rt)?;
        let status = waited_for(&command_buffer, WAIT)
            .map_or(Value::Nothing(Negative::NeverReturned), Value::unit_variant);
        let (copy_kernel, copy_state) = match copier {
            Some((CopyState::Kernel(kernel), ..)) => (Some(kernel), None),
            Some((CopyState::Vertex(state), ..)) => (None, Some(state)),
            None => (None, None),
        };
        for kernel in kernel.into_iter().chain(copy_kernel) {
            let at = keep(&mut self.pipelines, kernel);
            self.dispatched.insert(at.0 as usize);
        }
        for state in std::iter::once(state).chain(writer).chain(copy_state) {
            let at = keep(&mut self.render_pipelines, state);
            self.drawn.insert(at.0 as usize);
        }
        let bytes = self.read_level(&target, run.size, run.row_pitch)?;
        keep(&mut self.textures, target);
        Ok(FragmentFilled { status, bytes })
    }

    /// [`Side::indirect_command_buffer`]: the runtime's indirect command buffer of the descriptor,
    /// each command encoded by the CPU, and what each step answered.
    pub(super) fn encoded_commands(
        &mut self,
        spec: &IcbDescriptor,
        commands: &[EncodedCommand],
    ) -> Answer<CommandsMade> {
        // The runtime's descriptor has no field for the last six, nor for the colour mapping it
        // refuses: a command it makes draws with the executing encoder's states, whatever
        // `inherit*` says.
        let IcbDescriptor {
            command_types,
            inherit_pipeline_state,
            inherit_buffers,
            max_vertex_buffer_bind_count,
            max_fragment_buffer_bind_count,
            max_kernel_buffer_bind_count,
            support_dynamic_attribute_stride,
            support_color_attachment_mapping,
            max_kernel_threadgroup_memory_bind_count,
            max_object_buffer_bind_count,
            max_mesh_buffer_bind_count,
            max_object_threadgroup_memory_bind_count,
            inherit_depth_stencil_state: _,
            inherit_depth_bias: _,
            inherit_depth_clip_mode: _,
            inherit_cull_mode: _,
            inherit_front_facing_winding: _,
            inherit_triangle_fill_mode: _,
        } = *spec;
        if support_color_attachment_mapping {
            return Err(crate::case::Failure::unavailable(
                "supportColorAttachmentMapping",
            ));
        }
        let mut descriptor = rt::IndirectCommandBufferDescriptor::new();
        descriptor.command_types =
            rt::IndirectCommandType::from_bits(u64::from(command_types.as_raw()));
        descriptor.inherit_pipeline_state = inherit_pipeline_state;
        descriptor.inherit_buffers = inherit_buffers;
        descriptor.max_vertex_buffer_bind_count = max_vertex_buffer_bind_count;
        descriptor.max_fragment_buffer_bind_count = max_fragment_buffer_bind_count;
        descriptor.max_kernel_buffer_bind_count = max_kernel_buffer_bind_count;
        descriptor.max_kernel_threadgroup_memory_bind_count =
            max_kernel_threadgroup_memory_bind_count;
        descriptor.max_object_buffer_bind_count = max_object_buffer_bind_count;
        descriptor.max_mesh_buffer_bind_count = max_mesh_buffer_bind_count;
        descriptor.max_object_threadgroup_memory_bind_count =
            max_object_threadgroup_memory_bind_count;
        descriptor.support_dynamic_attribute_stride = support_dynamic_attribute_stride;
        let made = (self.on.device)
            .new_indirect_command_buffer(&descriptor, commands.len() as u32)
            .map_err(of_rt)?;
        let mut refused = Vec::with_capacity(commands.len());
        for (at, command) in (0..).zip(commands) {
            refused.push(self.encode_command(&made, at, command)?);
        }
        for (command, refused) in std::iter::zip(commands, &refused) {
            self.holds_states_of(command, refused);
        }
        Ok(CommandsMade {
            commands: keep(&mut self.indirect_commands, made),
            refused,
        })
    }

    /// The indirect command buffer of `handle`.
    pub(super) fn held_commands(&self, handle: Handle) -> Answer<&rt::IndirectCommandBuffer> {
        (self.indirect_commands.get(handle.0 as usize)).ok_or_else(|| {
            let what = format!("indirect command buffer {}", handle.0);
            crate::case::Failure::named("NoSuchHandle", what)
        })
    }

    /// `command` encoded as command `at` of `commands`, and what each of its steps refused.
    pub(super) fn encode_command(
        &self,
        commands: &rt::IndirectCommandBuffer,
        at: u32,
        command: &EncodedCommand,
    ) -> Answer<Vec<Option<crate::case::Failure>>> {
        Ok(match command {
            EncodedCommand::Render(steps) => {
                let encoded = commands.indirect_render_command(at).map_err(of_rt)?;
                (steps.iter())
                    .map(|step| self.encode_render_command(&encoded, step).err())
                    .collect()
            }
            EncodedCommand::Compute(steps) => {
                let encoded = commands.indirect_compute_command(at).map_err(of_rt)?;
                (steps.iter())
                    .map(|step| self.encode_compute_command(&encoded, step).err())
                    .collect()
            }
        })
    }

    /// Holds the pipeline states `command` set, but at a step in `refused`, among the ones a pass
    /// set: they announce their notes too ([`Side::announced`]).
    pub(super) fn holds_states_of(
        &mut self,
        command: &EncodedCommand,
        refused: &[Option<crate::case::Failure>],
    ) {
        let took = |at: &usize| refused.get(*at).is_none_or(Option::is_none);
        match command {
            EncodedCommand::Render(steps) => {
                let taken = (steps.iter().enumerate()).filter(|(at, _)| took(at));
                self.drawn.extend(taken.filter_map(|(_, step)| match step {
                    RenderCommandStep::Pipeline(state) => Some(state.0 as usize),
                    _ => None,
                }));
            }
            EncodedCommand::Compute(steps) => {
                let taken = (steps.iter().enumerate()).filter(|(at, _)| took(at));
                self.dispatched
                    .extend(taken.filter_map(|(_, step)| match step {
                        ComputeCommandStep::Pipeline(state) => Some(state.0 as usize),
                        _ => None,
                    }));
            }
        }
    }

    /// One call on `encoder`, a command the CPU encodes; a call the runtime's command does not have
    /// answers `Unavailable` with its Metal selector.
    pub(super) fn encode_render_command(
        &self,
        encoder: &rt::IndirectRenderCommand,
        step: &RenderCommandStep,
    ) -> Answer<()> {
        let encoded = match step {
            RenderCommandStep::VertexBuffer {
                buffer,
                offset,
                index,
            } => encoder.set_vertex_buffer(Some(self.held(*buffer)?), *offset, *index),
            RenderCommandStep::VertexBufferWithStride {
                buffer,
                offset,
                stride,
                index,
            } => encoder.set_vertex_buffer_with_attribute_stride(
                Some(self.held(*buffer)?),
                *offset,
                *stride,
                *index,
            ),
            RenderCommandStep::FragmentBuffer {
                buffer,
                offset,
                index,
            } => encoder.set_fragment_buffer(Some(self.held(*buffer)?), *offset, *index),
            RenderCommandStep::Draw {
                primitive,
                first,
                count,
                instances,
                base_instance,
            } => encoder.draw_primitives(*primitive, *first, *count, *instances, *base_instance),
            RenderCommandStep::DrawIndexed {
                primitive,
                count,
                index_type,
                indices,
                offset,
                instances,
                base_vertex,
                base_instance,
            } => {
                let indices = rt::IndexBuffer {
                    buffer: self.held(*indices)?,
                    offset: *offset,
                    index_type: *index_type,
                };
                encoder.draw_indexed_primitives(
                    *primitive,
                    *count,
                    indices,
                    *instances,
                    *base_vertex,
                    *base_instance,
                )
            }
            RenderCommandStep::DrawPatches {
                control_points,
                first,
                count,
                patch_indices,
                patch_index_offset,
                instances,
                base_instance,
                factors,
                factor_offset,
                factor_instance_stride,
            } => {
                let patch_indices = match patch_indices {
                    Some(buffer) => Some((self.held(*buffer)?, *patch_index_offset)),
                    None => None,
                };
                let factors = rt::CommandFactors {
                    buffer: self.held(*factors)?,
                    offset: *factor_offset,
                    instance_stride: *factor_instance_stride,
                };
                let patches = rt::CommandPatches {
                    number_of_patch_control_points: *control_points,
                    patch_start: *first,
                    patch_count: *count,
                    instance_count: *instances,
                    base_instance: *base_instance,
                };
                encoder.draw_patches(patches, patch_indices, factors)
            }
            RenderCommandStep::DrawIndexedPatches {
                control_points,
                first,
                count,
                patch_indices,
                patch_index_offset,
                control_point_indices,
                control_point_index_offset,
                instances,
                base_instance,
                factors,
                factor_offset,
                factor_instance_stride,
            } => {
                let indices = rt::PatchIndexBuffers {
                    patches: match patch_indices {
                        Some(buffer) => Some((self.held(*buffer)?, *patch_index_offset)),
                        None => None,
                    },
                    control_points: (
                        self.held(*control_point_indices)?,
                        *control_point_index_offset,
                    ),
                };
                let factors = rt::CommandFactors {
                    buffer: self.held(*factors)?,
                    offset: *factor_offset,
                    instance_stride: *factor_instance_stride,
                };
                let patches = rt::CommandPatches {
                    number_of_patch_control_points: *control_points,
                    patch_start: *first,
                    patch_count: *count,
                    instance_count: *instances,
                    base_instance: *base_instance,
                };
                encoder.draw_indexed_patches(patches, indices, factors)
            }
            RenderCommandStep::Pipeline(state) => {
                let state = (self.render_pipelines.get(state.0 as usize)).ok_or_else(|| {
                    let what = format!("render pipeline {}", state.0);
                    crate::case::Failure::named("NoSuchHandle", what)
                })?;
                encoder.set_render_pipeline_state(state)
            }
            RenderCommandStep::ObjectBuffer {
                buffer,
                offset,
                index,
            } => encoder.set_object_buffer(Some(self.held(*buffer)?), *offset, *index),
            RenderCommandStep::MeshBuffer {
                buffer,
                offset,
                index,
            } => encoder.set_mesh_buffer(Some(self.held(*buffer)?), *offset, *index),
            RenderCommandStep::ObjectThreadgroupMemoryLength { length, index } => {
                encoder.set_object_threadgroup_memory_length(*length, *index)
            }
            RenderCommandStep::DrawMeshThreadgroups {
                groups,
                object,
                mesh,
            } => encoder.draw_mesh_threadgroups(*groups, *object, *mesh),
            RenderCommandStep::DrawMeshThreads {
                threads,
                object,
                mesh,
            } => encoder.draw_mesh_threads(*threads, *object, *mesh),
            RenderCommandStep::Barrier => encoder.set_barrier(),
            RenderCommandStep::ClearBarrier => encoder.clear_barrier(),
            RenderCommandStep::Reset => {
                encoder.reset();
                Ok(())
            }
        };
        encoded.map_err(of_rt)
    }

    /// One call on `encoder`, a compute command the CPU encodes.
    fn encode_compute_command(
        &self,
        encoder: &rt::IndirectComputeCommand,
        step: &ComputeCommandStep,
    ) -> Answer<()> {
        match step {
            ComputeCommandStep::Pipeline(state) => {
                encoder.set_compute_pipeline_state(self.held_pipeline(*state)?)
            }
            ComputeCommandStep::KernelBuffer {
                buffer,
                offset,
                index,
            } => encoder.set_kernel_buffer(Some(self.held(*buffer)?), *offset, *index),
            ComputeCommandStep::KernelBufferWithStride {
                buffer,
                offset,
                stride,
                index,
            } => encoder.set_kernel_buffer_with_attribute_stride(
                Some(self.held(*buffer)?),
                *offset,
                *stride,
                *index,
            ),
            ComputeCommandStep::ThreadgroupMemoryLength { length, index } => {
                encoder.set_threadgroup_memory_length(*length, *index)
            }
            ComputeCommandStep::StageInRegion { origin, size } => {
                encoder.set_stage_in_region(rt::Region {
                    origin: *origin,
                    size: *size,
                });
                Ok(())
            }
            ComputeCommandStep::ImageblockSize { width, height } => {
                encoder.set_imageblock_size(*width, *height)
            }
            ComputeCommandStep::DispatchThreadgroups { groups, threads } => {
                encoder.concurrent_dispatch_threadgroups(*groups, *threads)
            }
            ComputeCommandStep::DispatchThreads { threads, per_group } => {
                encoder.concurrent_dispatch_threads(*threads, *per_group)
            }
            ComputeCommandStep::Barrier => encoder.set_barrier(),
            ComputeCommandStep::ClearBarrier => encoder.clear_barrier(),
            ComputeCommandStep::Reset => {
                encoder.reset();
                Ok(())
            }
        }
        .map_err(of_rt)
    }

    /// Level 0 of `texture`, `size` texels, blitted into a Shared buffer at `row_pitch` bytes a
    /// row and read once that command buffer completed within [`WAIT`].
    fn read_level(
        &mut self,
        texture: &rt::Texture,
        size: [u32; 2],
        row_pitch: u32,
    ) -> Answer<Vec<u8>> {
        let length = u64::from(row_pitch) * u64::from(size[1]);
        let back = self.zeroed_buffer(length as usize)?;
        let into = self.held(back)?.clone();
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        let place = rt::TexturePlace {
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
        };
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(row_pitch),
            bytes_per_image: length,
        };
        let copied =
            blit.copy_from_texture_to_buffer(texture, place, [size[0], size[1], 1], &into, layout);
        blit.end_encoding();
        copied.map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        if waited_for(&command_buffer, WAIT).is_none() {
            return Err(crate::case::Failure::named(
                "ReadBackNeverReturned",
                "the blit of the target into a buffer did not complete",
            ));
        }
        self.read_buffer(back, 0, length as usize)
    }
}
