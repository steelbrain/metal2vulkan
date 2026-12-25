//! The rt side's dispatch of a pipeline of OpenCL mode: each argument at the index the runtime's
//! own reflection gives it.

use super::reflection::all;
use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle, Side};
use crate::function_bindings::BindingFacts;
use crate::opencl_arguments::{
    OpenClArgument, OpenClDispatch, HIDDEN_BUFFERS, OFFSET_AND_DIMENSIONS,
};
use metal2vulkan::Budget;
use metal2vulkan_runtime as rt;

/// The bytes the second and third hidden buffers get.
const HIDDEN_BYTES: usize = 1024;

impl RtSide<'_> {
    /// [`Side::open_cl_bindings`].
    pub(super) fn reflected_open_cl(
        &self,
        library: Handle,
        entry: &str,
    ) -> Answer<Vec<BindingFacts>> {
        let mut descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, entry)?);
        descriptor.open_cl_mode_enabled = true;
        let held = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(all(held.bindings()))
    }

    /// [`Side::open_cl_dispatch`]: a pointer's buffer bound, a value's bytes set
    /// (`setBytes:length:atIndex:`).
    pub(super) fn dispatched_open_cl(
        &mut self,
        library: Handle,
        dispatch: &OpenClDispatch<'_>,
    ) -> Answer<Vec<Vec<u8>>> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let on = self.on;
        let mut descriptor =
            rt::ComputePipelineDescriptor::new(self.kernel(library, dispatch.entry)?);
        descriptor.open_cl_mode_enabled = true;
        let mut indices: Vec<u32> = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| on.translation_failure(&error))?
            .bindings()
            .iter()
            .map(|binding| binding.index())
            .filter(|&index| index >= HIDDEN_BUFFERS)
            .collect();
        indices.sort_unstable();
        if indices.len() != dispatch.arguments.len() {
            return Err(Failure::named(
                "UnplacedArguments",
                format!("{} of {}", indices.len(), dispatch.arguments.len()),
            ));
        }
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let hidden = self.zeroed_buffer(HIDDEN_BYTES)?;
        let mut buffers = Vec::new();
        for argument in dispatch.arguments {
            buffers.push(match argument {
                OpenClArgument::Pointer(bytes) => Some(self.buffer(bytes)?),
                OpenClArgument::Value(_) => None,
            });
        }
        let queue = self.queue()?.clone();
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder =
            (command_buffer.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        let words: Vec<u8> = (OFFSET_AND_DIMENSIONS.iter())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        encoder.set_bytes(&words, 0).map_err(of_rt)?;
        for index in 1..HIDDEN_BUFFERS {
            (encoder.set_buffer(Some(self.held(hidden)?), 0, index)).map_err(of_rt)?;
        }
        for ((argument, buffer), &index) in dispatch.arguments.iter().zip(&buffers).zip(&indices) {
            match (argument, buffer) {
                (OpenClArgument::Value(bytes), _) => encoder.set_bytes(bytes, index),
                (OpenClArgument::Pointer(_), Some(buffer)) => {
                    encoder.set_buffer(Some(self.held(*buffer)?), 0, index)
                }
                (OpenClArgument::Pointer(_), None) => encoder.set_buffer(None, 0, index),
            }
            .map_err(of_rt)?;
        }
        let threads = [dispatch.threads, 1, 1];
        encoder.dispatch_threads(threads, threads).map_err(of_rt)?;
        encoder.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        if waited_for(&command_buffer, WAIT).is_none() {
            return Err(Failure::named("CommandBuffer", "it never completed"));
        }
        if let Some(error) = command_buffer.error() {
            return Err(Failure::named("CommandBuffer", format!("{error:?}")));
        }
        self.dispatched.insert(self.pipelines.len());
        self.pipelines.push(state);
        let mut held = Vec::new();
        for (argument, buffer) in dispatch.arguments.iter().zip(&buffers) {
            if let (OpenClArgument::Pointer(bytes), Some(buffer)) = (argument, buffer) {
                held.push(self.read_buffer(*buffer, 0, bytes.len())?);
            }
        }
        Ok(held)
    }
}
