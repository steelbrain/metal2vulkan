//! What a command buffer holds that is recorded behind its commit: commands the CPU can name only
//! once the GPU has run what the command buffer holds before them.
//!
//! An encoder's call leaves a segment empty for them ([`Building::leave_later`]) with a [`Later`]:
//! what records them, into a command buffer of the runtime's own that the program never sees
//! (`QueueInner::aside`), with its own recorder, ring chunks and kept list. So nothing it takes is
//! anything the parts before it still use.
//!
//! The submit thread holds the queue's list at the segment, as at an event's wait, until the
//! progress value of the command buffer's own part before it is seen complete
//! (`submit::Awaits::Part`), and no other queue but one that waits on a fence the command buffer
//! updates: Metal, which has no such hold, would have submitted the update. It then records, with the
//! work lock let go, and the segments recorded go in the place of the one left
//! ([`Gpu::fill_later`]). Where that needs a pipeline no one made yet, the thread hands its place to
//! another first (`submit::hand_over`), so no other queue's work waits for the make: it records on,
//! puts what it recorded in the list, and ends. The command buffer is one all the same: its status,
//! times and handlers are those of the whole, and what each part keeps goes back as the whole
//! retires.
//!
//! What records may refuse what the GPU named: none of it runs, the rest of the command buffer does,
//! and [`CommandBuffer::take_refused_executions`] answers the error.
//!
//! A device that closes waits for the parts held so, as for what it submitted; one that is lost ends
//! them with the rest.
//!
//! [`Building::leave_later`]: crate::command::Building::leave_later

use std::sync::Arc;

use crate::command::{CbInner, CommandBuffer, Gpu, Pending, RefusedExecution};
use crate::deferred::refusal;
use crate::device::Core;
use crate::error::Error;
use crate::IndirectCommandType;

/// What records a [`Later`], into the command buffer it is given, no encoder of which is open as it
/// returns, for the one committed at the place it is given in the device's commit order.
///
/// What it holds holds no handle of the program's device ([`Device::aside`]), as nothing a command
/// buffer in flight keeps does: the program's last handle is the device's last.
///
/// [`Device::aside`]: crate::Device::aside
type Record = Box<dyn FnOnce(&CommandBuffer, u64) -> Result<(), Error> + Send>;

/// Commands to be recorded once the submit thread reaches their segment.
pub(crate) struct Later {
    /// They wait for the command buffer's part before them; else they need what an earlier such
    /// wait of the command buffer brought alone.
    pub(crate) waits: bool,
    /// The types of the commands it is an execution of.
    command_types: IndirectCommandType,
    into: CommandBuffer,
    record: Record,
}

impl Later {
    /// What `record` records `into` a command buffer of the runtime's own, an execution of commands
    /// of `command_types`.
    pub(crate) fn new(
        waits: bool,
        command_types: IndirectCommandType,
        into: CommandBuffer,
        record: Record,
    ) -> Later {
        Later {
            waits,
            command_types,
            into,
            record,
        }
    }

    /// The types of the commands it is an execution of.
    pub(crate) fn command_types(&self) -> IndirectCommandType {
        self.command_types
    }

    /// Records it, a part of the command buffer committed at `place` in the device's commit order, on
    /// the submit thread or the one that was it, with no lock held: the record made, or
    /// `None` where it holds nothing for the GPU.
    ///
    /// Err: what recorded it answers, or [`Error::Vulkan`] where its commands do not end.
    pub(crate) fn run(self, core: &Core, place: u64) -> Result<Option<Box<Gpu>>, Error> {
        let Later { into, record, .. } = self;
        record(&into, place)?;
        into.finish_aside(core)
    }
}

/// Puts what `ran`, a [`Later`] of `cb`'s of commands of `command_types`, recorded in the segment left
/// for it, the next of `pending`. Refused, it leaves the segment empty and `cb` keeps the error; where
/// the device or the driver failed, `cb` ends with [`CommandBufferError::OutOfMemory`], or with the
/// device's loss.
///
/// [`CommandBufferError::OutOfMemory`]: crate::CommandBufferError::OutOfMemory
pub(crate) fn put(
    core: &Core,
    cb: &Arc<CbInner>,
    pending: &mut Pending,
    (command_types, ran): (IndirectCommandType, Result<Option<Box<Gpu>>, Error>),
) {
    let at = pending.next;
    match ran {
        Ok(part) => {
            if let (Some(coherence), Some(reach)) = (
                &core.coherence,
                part.as_ref()
                    .and_then(|part| part.coherence.as_ref()?.reach.as_ref()),
            ) {
                coherence.committed(reach, Arc::as_ptr(cb) as usize);
            }
            pending.gpu.fill_later(at, part);
        }
        Err(error) => {
            pending.gpu.fill_later(at, None);
            match refusal(&error) {
                Some(refused) => {
                    core.counters.count(refused);
                    cb.refused_execution(RefusedExecution {
                        command_types,
                        error,
                    });
                }
                None => pending.out_of_memory(at, &core.counters),
            }
        }
    }
}
