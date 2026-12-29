//! Executions of an indirect command buffer's dispatches of which some held none when they were
//! encoded: what such a command dispatches is found at the command buffer's commit, as Metal reads
//! a command when the GPU reaches it.
//!
//! What a dispatch's pipeline is made for no record holds (`crate::command_states`), so an
//! execution binds the pipelines its commands have as it is recorded. One over a range with a
//! command that nothing was encoded of has no pipeline to bind for it yet, and a program may encode
//! that command until the commit. So nothing of it is recorded where the call is: the command
//! buffer's segment ends there, one is left empty in its place, and the commands after go in the
//! next. The commit records the execution into the segment left, with what every command of its
//! range holds then, and nothing there where still none holds a dispatch.
//!
//! The price is the execution's alone: a `VkCommandBuffer` more before it and one of its own, with
//! the barriers that end them. An execution whose commands all hold a dispatch is recorded where it
//! is called, and so is one of commands that inherit the encoder's buffers, which the encoder binds
//! others in after the call, one while a texture over a buffer or a heap's placement would order it
//! against what the encoder declared, and one of commands a function may have encoded: their sizes
//! are the functions'. What a pipeline is made for changes behind none of those
//! ([`IndirectCommandsKind::StateAfterExecution`](crate::IndirectCommandsKind::StateAfterExecution)).
//!
//! A copy over some of the commands, in the same command buffer, gives them others for what comes
//! after it, so the executions left are recorded ahead of it, with what the commands hold then.
//!
//! What the call would have refused of a command encoded since is found there, when the call has long
//! answered `Ok`. It costs the program that execution alone, as at the call: nothing of it is
//! recorded, the segment left for it stays empty, and the command buffer hands its error back
//! ([`CommandBuffer::take_refused_executions`]). Where the device or the driver fails, or the
//! consumer has work to do first, the execution is still left and the commit fails.

use std::ops::Range;

use crate::buffer::Buffer;
use crate::command::{Building, CommandBuffer};
use crate::counters::Metric;
use crate::encoder::ComputeCommandEncoder;
use crate::error::{Error, Limit};
use crate::indirect::IndirectCommandBuffer;
use crate::pipeline::ComputePipelineState;

/// An execution to be recorded.
pub(crate) struct Deferred {
    /// The segment left for it, by its place among the command buffer's.
    pub(crate) segment: usize,
    /// The indirect command buffer.
    pub(crate) commands: IndirectCommandBuffer,
    /// The commands it runs, or may run.
    pub(crate) range: Range<u32>,
    /// The buffer the GPU reads the range in, and where.
    pub(crate) held: Option<(Buffer, u64)>,
    /// The encoder's pipeline state, for commands that inherit it.
    pub(crate) state: Option<ComputePipelineState>,
    /// The encoder declared a heap.
    pub(crate) heaps: bool,
}

/// Where an execution that is refused is counted, by what refused it; `None` for an error that is no
/// refusal of what the program encoded, which the same execution may not meet again.
pub(crate) fn refusal(error: &Error) -> Option<Metric> {
    match error {
        Error::Refused(_) => Some(Metric::IndirectRefusedExecutions),
        Error::Unsupported(_)
        | Error::Translation { .. }
        | Error::Limit(
            Limit::ThreadgroupMemory { .. }
            | Limit::ThreadgroupThreads { .. }
            | Limit::DispatchPieces { .. },
        ) => Some(Metric::IndirectUnsupportedExecutions),
        _ => None,
    }
}

/// Records every execution `building`, of `command_buffer`, left, in order, but for those refused,
/// whose errors `command_buffer` takes. The recording outside them has ended, or goes on in a
/// segment after them.
///
/// Err: what else [`ComputeCommandEncoder::execute_commands_in_buffer`] answers, the execution that
/// failed and those after it still left: [`Error::Vulkan`], [`Error::StageUnfilled`],
/// [`Error::Quiesced`] and the memory's limits.
pub(crate) fn record(
    command_buffer: &CommandBuffer,
    building: Box<Building>,
) -> (Box<Building>, Result<(), Error>) {
    let mut encoder = ComputeCommandEncoder::over(command_buffer, building, true);
    let mut recorded = Ok(());
    while let Some(left) = encoder.building().next_deferred() {
        let after = encoder.building().enter(left.segment);
        let ran = encoder.run_deferred(&left);
        let building = encoder.building();
        let Err(error) = building.leave(after, ran) else {
            continue;
        };
        let Some(refused) = refusal(&error) else {
            building.defer(left);
            recorded = Err(error);
            break;
        };
        building.count(refused);
        (left.commands.states()).drops(building.uncommitted(), &left.range);
        command_buffer.refused_execution(error);
    }
    (encoder.into_building(), recorded)
}
