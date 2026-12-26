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

use std::ops::Range;

use crate::buffer::Buffer;
use crate::command::{Building, CommandBuffer};
use crate::encoder::ComputeCommandEncoder;
use crate::error::Error;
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

/// Records every execution `building`, of `command_buffer`, left, in order. The recording outside
/// them has ended, or goes on in a segment after them.
///
/// Err: as [`ComputeCommandEncoder::execute_commands_in_buffer`], the execution that failed and
/// those after it still left.
pub(crate) fn record(
    command_buffer: &CommandBuffer,
    building: Box<Building>,
) -> (Box<Building>, Result<(), Error>) {
    let mut encoder = ComputeCommandEncoder::over(command_buffer, building, true);
    let mut recorded = Ok(());
    while let (Ok(()), Some(left)) = (&recorded, encoder.building().next_deferred()) {
        let after = encoder.building().enter(left.segment);
        let ran = encoder.run_deferred(&left);
        recorded = encoder.building().leave(after, ran);
        if recorded.is_err() {
            encoder.building().defer(left);
        }
    }
    (encoder.into_building(), recorded)
}
