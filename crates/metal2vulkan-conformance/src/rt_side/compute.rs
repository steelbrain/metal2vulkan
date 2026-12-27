//! The rt side's compute pass: one encoder of a case's commands ([`ComputeStep`]), committed and
//! waited for.
//!
//! A step the runtime has no counterpart of answers `Unavailable` with its Metal call, and the
//! pass goes on with the steps after it, as Metal's encoder keeps the commands around one it
//! drops. A range setter is its slots set one by one, which is what Metal's range call is. Both
//! barrier forms are the runtime's one barrier (`memory_barrier`), and the encoder's
//! `dispatchType` is the consumer's own: the runtime takes it as the encoder's argument and keeps
//! no getter.

use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle, Side};
use crate::compute_pass::{
    ComputePass, ComputePassOutcome, ComputeStep, Dispatching, PassResource,
};
use crate::render::let_go;
use crate::transcript::{Negative, Value};
use metal2vulkan_runtime as rt;

/// A typed error of the runtime as the failure it records.
fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

/// The runtime's usage for the raw bits a case states: `MTLResourceUsageRead`, `Write` and
/// `Sample`, a refusal of any other bit, and `Unavailable` for
/// no bit, a usage the runtime's type does not state.
pub(super) fn usage(bits: u64) -> Answer<rt::ResourceUsage> {
    if bits & !7 != 0 {
        return Err(Failure::named("NoSuchResourceUsage", format!("{bits:#x}")));
    }
    [
        (1, rt::ResourceUsage::READ),
        (2, rt::ResourceUsage::WRITE),
        (4, rt::ResourceUsage::SAMPLE),
    ]
    .into_iter()
    .filter(|(bit, _)| bits & bit != 0)
    .map(|(_, usage)| usage)
    .reduce(|held, usage| held | usage)
    .ok_or_else(|| Failure::unavailable("useResource with no usage"))
}

/// A case's `MTLBarrierScope` bits, refused past `Buffers`, `Textures` and `RenderTargets`.
fn scope(bits: u64) -> Answer<()> {
    match bits & !7 {
        0 => Ok(()),
        _ => Err(Failure::named("NoSuchBarrierScope", format!("{bits:#x}"))),
    }
}

impl RtSide<'_> {
    /// The resource a step names.
    fn resource(&self, named: &PassResource) -> Answer<rt::Resource<'_>> {
        Ok(match named {
            PassResource::Buffer(handle) => rt::Resource::Buffer(self.held(*handle)?),
            PassResource::Texture(handle) => rt::Resource::Texture(self.held_texture(*handle)?),
            PassResource::Commands(handle) => {
                rt::Resource::IndirectCommandBuffer(self.held_commands(*handle)?)
            }
        })
    }

    pub(super) fn held_pipeline(&self, handle: Handle) -> Answer<&rt::ComputePipelineState> {
        (self.pipelines.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("compute pipeline {}", handle.0)))
    }

    /// One step encoded into `encoder`.
    fn compute_step(
        &self,
        encoder: &mut rt::ComputeCommandEncoder,
        step: &ComputeStep,
    ) -> Answer<()> {
        match step {
            // The pass's own ([`encode_compute_pass`](Self::encode_compute_pass)).
            ComputeStep::NewTexture { .. } => Ok(()),
            ComputeStep::Pipeline(state) => {
                (encoder.set_compute_pipeline_state(self.held_pipeline(*state)?)).map_err(of_rt)
            }
            ComputeStep::Buffer {
                buffer,
                offset,
                index,
            } => (encoder.set_buffer(Some(self.held(*buffer)?), *offset, *index)).map_err(of_rt),
            ComputeStep::BufferOffset { offset, index } => {
                encoder.set_buffer_offset(*offset, *index).map_err(of_rt)
            }
            ComputeStep::Buffers { buffers, first } => {
                for (at, (buffer, offset)) in (*first..).zip(buffers) {
                    (encoder.set_buffer(Some(self.held(*buffer)?), *offset, at)).map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::Bytes { bytes, index } => encoder.set_bytes(bytes, *index).map_err(of_rt),
            ComputeStep::Texture { texture, index } => {
                (encoder.set_texture(Some(self.held_texture(*texture)?), *index)).map_err(of_rt)
            }
            ComputeStep::Textures { textures, first } => {
                for (at, texture) in (*first..).zip(textures) {
                    (encoder.set_texture(Some(self.held_texture(*texture)?), at)).map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::Sampler { sampler, index } => (encoder
                .set_sampler_state(Some(self.held_sampler(*sampler)?), *index))
            .map_err(of_rt),
            ComputeStep::Samplers { samplers, first } => {
                for (at, sampler) in (*first..).zip(samplers) {
                    (encoder.set_sampler_state(Some(self.held_sampler(*sampler)?), at))
                        .map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::ClampedSampler {
                sampler,
                lod_min,
                lod_max,
                index,
            } => (encoder.set_sampler_state_with_lod_clamps(
                Some(self.held_sampler(*sampler)?),
                *lod_min,
                *lod_max,
                *index,
            ))
            .map_err(of_rt),
            ComputeStep::ClampedSamplers { samplers, first } => {
                for (at, (sampler, lod_min, lod_max)) in (*first..).zip(samplers) {
                    (encoder.set_sampler_state_with_lod_clamps(
                        Some(self.held_sampler(*sampler)?),
                        *lod_min,
                        *lod_max,
                        at,
                    ))
                    .map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::ThreadgroupMemory { length, index } => {
                (encoder.set_threadgroup_memory_length(*length, *index)).map_err(of_rt)
            }
            ComputeStep::ImageblockSize { width, height } => {
                (encoder.set_imageblock_size(*width, *height)).map_err(of_rt)
            }
            ComputeStep::FunctionTable { table, index } => {
                let table = (self.function_tables.get(table.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("function table {}", table.0))
                })?;
                (encoder.set_visible_function_table(Some(table), *index)).map_err(of_rt)
            }
            ComputeStep::AccelerationStructure { .. } | ComputeStep::IntersectionTable { .. } => {
                Err(Failure::unavailable(step.call()))
            }
            ComputeStep::UseResource {
                resource,
                usage: bits,
            } => (encoder.use_resource(self.resource(resource)?, usage(*bits)?)).map_err(of_rt),
            ComputeStep::UseResources {
                resources,
                usage: bits,
            } => {
                let usage = usage(*bits)?;
                for resource in resources {
                    (encoder.use_resource(self.resource(resource)?, usage)).map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::BarrierScope { scope: bits } => scope(*bits).map(|()| {
                encoder.memory_barrier();
            }),
            ComputeStep::BarrierResources { resources } => {
                for resource in resources {
                    self.resource(resource)?;
                }
                encoder.memory_barrier();
                Ok(())
            }
            ComputeStep::DispatchThreadgroups { groups, threads } => encoder
                .dispatch_threadgroups(*groups, *threads)
                .map_err(of_rt),
            ComputeStep::DispatchThreadgroupsIndirect {
                buffer,
                offset,
                threads,
            } => (encoder.dispatch_threadgroups_with_indirect_buffer(
                self.held(*buffer)?,
                *offset,
                *threads,
            ))
            .map_err(of_rt),
            ComputeStep::DispatchThreads { grid, threads } => {
                (encoder.dispatch_threads(*grid, *threads)).map_err(of_rt)
            }
            ComputeStep::ExecuteCommandsOfRange {
                commands,
                range,
                offset,
            } => {
                let (commands, range) = (self.held_commands(*commands)?, self.held(*range)?);
                (encoder.execute_commands_in_buffer_with_range(commands, range, *offset))
                    .map_err(of_rt)
            }
            ComputeStep::BufferWithStride {
                buffer,
                offset,
                stride,
                index,
            } => (encoder.set_buffer_with_attribute_stride(
                Some(self.held(*buffer)?),
                *offset,
                *stride,
                *index,
            ))
            .map_err(of_rt),
            ComputeStep::BuffersWithStrides { buffers, first } => {
                for (at, (buffer, offset, stride)) in (*first..).zip(buffers) {
                    (encoder.set_buffer_with_attribute_stride(
                        Some(self.held(*buffer)?),
                        *offset,
                        *stride,
                        at,
                    ))
                    .map_err(of_rt)?;
                }
                Ok(())
            }
            ComputeStep::BufferOffsetWithStride {
                offset,
                stride,
                index,
            } => (encoder.set_buffer_offset_with_attribute_stride(*offset, *stride, *index))
                .map_err(of_rt),
            ComputeStep::BytesWithStride {
                bytes,
                stride,
                index,
            } => (encoder.set_bytes_with_attribute_stride(bytes, *stride, *index)).map_err(of_rt),
            ComputeStep::StageInRegion { origin, size } => {
                encoder.set_stage_in_region(rt::Region {
                    origin: *origin,
                    size: *size,
                });
                Ok(())
            }
            ComputeStep::StageInRegionIndirect { buffer, offset } => (encoder
                .set_stage_in_region_with_indirect_buffer(self.held(*buffer)?, *offset))
            .map_err(of_rt),
            ComputeStep::UseHeap { heap } => self.use_heap(encoder, *heap),
            ComputeStep::WaitForFence { fence } => {
                (encoder.wait_for_fence(self.held_fence(*fence)?)).map_err(of_rt)
            }
            ComputeStep::UpdateFence { fence } => {
                (encoder.update_fence(self.held_fence(*fence)?)).map_err(of_rt)
            }
            ComputeStep::ExecuteCommands {
                commands,
                first,
                count,
            } => {
                let range = super::states::command_range(*first, *count);
                encoder
                    .execute_commands_in_buffer(self.held_commands(*commands)?, range)
                    .map_err(of_rt)
            }
            ComputeStep::UseHeaps { heaps } => {
                (heaps.iter()).try_for_each(|heap| self.use_heap(encoder, *heap))
            }
        }
    }

    fn use_heap(&self, encoder: &mut rt::ComputeCommandEncoder, heap: Handle) -> Answer<()> {
        (encoder.use_heap(self.held_heap(heap)?.range.block)).map_err(of_rt)
    }

    /// One compute encoder of `command_buffer` with `pass`'s steps, ended: what each step refused.
    pub(super) fn encode_compute_pass(
        &mut self,
        command_buffer: &rt::CommandBuffer,
        pass: &ComputePass<'_>,
    ) -> Answer<Vec<Option<Failure>>> {
        let mut encoder = (command_buffer.compute_command_encoder(match pass.dispatching {
            Dispatching::Serial => rt::DispatchType::Serial,
            Dispatching::Concurrent => rt::DispatchType::Concurrent,
        }))
        .map_err(of_rt)?;
        let refused = (pass.steps.iter())
            .map(|step| match step {
                ComputeStep::NewTexture { spec, texture } => (self.target(spec))
                    .and_then(|_| let_go(&mut self.textures, *texture).map(drop))
                    .err(),
                step => self.compute_step(&mut encoder, step).err(),
            })
            .collect();
        encoder.end_encoding();
        Ok(refused)
    }

    /// One compute pass of `pass`'s steps in one command buffer, committed and waited for within
    /// [`WAIT`].
    pub(super) fn run_compute_pass(
        &mut self,
        pass: &ComputePass<'_>,
    ) -> Answer<ComputePassOutcome> {
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let refused = self.encode_compute_pass(&command_buffer, pass)?;
        let set: Vec<usize> = std::iter::zip(pass.steps, &refused)
            .filter_map(|(step, refused)| match (step, refused) {
                (ComputeStep::Pipeline(state), None) => Some(state.0 as usize),
                _ => None,
            })
            .collect();
        command_buffer.commit().map_err(of_rt)?;
        self.dispatched.extend(set);
        let dispatch_type = Failure::named(
            "TheConsumers",
            "an encoder's dispatchType is the argument it was made with: metal2vulkan-runtime keeps no \
             getter and leaves it to its consumer",
        )
        .recorded();
        let Some(word) = waited_for(&command_buffer, WAIT) else {
            return Ok(ComputePassOutcome {
                refused,
                dispatch_type,
                status: Value::Nothing(Negative::NeverReturned),
                error: None,
            });
        };
        Ok(ComputePassOutcome {
            refused,
            dispatch_type,
            status: Value::unit_variant(word),
            error: (command_buffer.error()).map(|error| Value::unit_variant(format!("{error:?}"))),
        })
    }
}
