//! The numbers pipeline states have as their `gpuResourceID`: one set of the process, of the compute
//! and the render states made for indirect command buffers alike. A command's record names its
//! state by it (`IndirectDispatchLayout::state`), and a program keeps it in its argument buffers.
//!
//! A state takes the next number at the first need of it, or has the one the consumer gives it
//! before that ([`PipelineStateId`]). A number is one state's for as long as anything holds the
//! state, and the runtime hands out none twice, nor one that was ever granted: what a program
//! keeps of a state that is gone names no later state, but the one a consumer grants the number
//! again for.

use crate::device::lock;
use crate::error::{Error, PipelineStateIdCause, Refusal};
use crate::Device;
use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

/// The largest number a grant takes. The runtime's own lie past every grant, so as many are left.
const MOST: u64 = i32::MAX as u64;

/// The process's numbers.
struct Ids {
    /// The next the runtime takes itself: past each one taken and each one ever granted.
    next: u32,
    /// Those a state has, or that are granted to one.
    held: BTreeSet<u32>,
    /// Some were granted.
    granted: bool,
}

static IDS: Mutex<Ids> = Mutex::new(Ids {
    next: 1,
    held: BTreeSet::new(),
    granted: false,
});

/// A number held: free again as it is dropped.
#[derive(Debug)]
struct Held(u32);

impl Held {
    /// The next number of the runtime's own.
    fn next() -> Held {
        let mut ids = lock(&IDS);
        let id = ids.next;
        ids.next += 1;
        ids.held.insert(id);
        Held(id)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        lock(&IDS).held.remove(&self.0);
    }
}

/// No Metal counterpart: a number granted for one pipeline state to have as its `gpuResourceID`
/// ([`Device::grant_pipeline_state_ids`]), which
/// [`ComputePipelineState::set_gpu_resource_id`](crate::ComputePipelineState::set_gpu_resource_id)
/// or [`RenderPipelineState::set_gpu_resource_id`](crate::RenderPipelineState::set_gpu_resource_id)
/// takes. The grant ends with that state, or as this is dropped where no state took it.
#[derive(Debug)]
pub struct PipelineStateId(Held);

impl PipelineStateId {
    /// The number.
    pub fn id(&self) -> u64 {
        u64::from(self.0 .0)
    }
}

/// No Metal counterpart: why a pipeline state did not take the number it was given, and the number,
/// still granted, for another state to take.
#[derive(Debug)]
pub struct PipelineStateIdRefused {
    /// [`PipelineStateIdCause::Unflagged`] or [`PipelineStateIdCause::Numbered`].
    pub cause: PipelineStateIdCause,
    /// The number, which no state has.
    pub id: PipelineStateId,
}

impl PipelineStateIdRefused {
    /// The refusal as the runtime's error, [`Refusal::PipelineStateId`] of the number and the cause.
    pub fn error(&self) -> Error {
        refused(self.id.id(), self.cause)
    }
}

impl std::fmt::Display for PipelineStateIdRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error().fmt(f)
    }
}

impl std::error::Error for PipelineStateIdRefused {}

/// The number of one state made for indirect command buffers, none until something needs it.
#[derive(Default)]
pub(crate) struct StateId(OnceLock<Held>);

impl StateId {
    /// The number, from now on the state's.
    pub(crate) fn word(&self) -> u32 {
        self.0.get_or_init(Held::next).0
    }

    /// Gives the state `id`, or answers it back where the state has a number.
    pub(crate) fn give(&self, id: PipelineStateId) -> Result<(), PipelineStateId> {
        self.0.set(id.0).map_err(PipelineStateId)
    }
}

/// Whether the process granted numbers: its argument buffers may then hold some of an earlier
/// process's states that no state here has.
pub(crate) fn granted() -> bool {
    lock(&IDS).granted
}

/// For the device tests: the process is again one that granted no numbers.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn forget_grants_for_test() {
    lock(&IDS).granted = false;
}

fn refused(id: u64, cause: PipelineStateIdCause) -> Error {
    Error::Refused(Refusal::PipelineStateId { id, cause })
}

/// Gives a state whose number is `own`, `None` for one made for no commands, the number `id`.
///
/// Err: [`PipelineStateIdCause::Unflagged`] and [`PipelineStateIdCause::Numbered`], with `id`.
pub(crate) fn give(
    own: Option<&StateId>,
    id: PipelineStateId,
) -> Result<(), PipelineStateIdRefused> {
    let (id, cause) = match own {
        Some(own) => match own.give(id) {
            Ok(()) => return Ok(()),
            Err(id) => (id, PipelineStateIdCause::Numbered),
        },
        None => (id, PipelineStateIdCause::Unflagged),
    };
    Err(PipelineStateIdRefused { cause, id })
}

/// [`Device::grant_pipeline_state_ids`].
pub(crate) fn grant(ids: &[u64]) -> Result<Vec<PipelineStateId>, Error> {
    let mut taken = lock(&IDS);
    let mut own = BTreeSet::new();
    for &id in ids {
        let word = match id {
            1..=MOST => id as u32,
            _ => return Err(refused(id, PipelineStateIdCause::OutOfRange)),
        };
        if taken.held.contains(&word) || !own.insert(word) {
            return Err(refused(id, PipelineStateIdCause::Taken));
        }
    }
    if let Some(last) = own.last() {
        taken.next = taken.next.max(last + 1);
        taken.granted = true;
    }
    taken.held.extend(&own);
    Ok(ids
        .iter()
        .map(|&id| PipelineStateId(Held(id as u32)))
        .collect())
}

impl Device {
    /// No Metal counterpart: grants each number of `ids` for one pipeline state to have as its
    /// `gpuResourceID`, answered in their order, so that a consumer that makes a program's states
    /// again in a later process gives each the number the program holds of it. The numbers are the
    /// process's, one set for compute and render states and for every device.
    ///
    /// The consumer grants its whole list before it asks for any state's
    /// [`gpu_resource_id`](crate::ComputePipelineState::gpu_resource_id) or gives a command a
    /// state, in any order and with gaps: a state that was given no number takes one past every
    /// number granted until then, and no later state is handed a granted number, whether its
    /// grant has ended or not. Dropping a [`PipelineStateId`] no state took ends its grant, so
    /// dropping the whole answer frees every number of it, though no state was ever made with one,
    /// and the same list can be granted again. A number a state had, given or its own, can be granted
    /// once nothing holds that state: no handle, no command it is set on, no
    /// [`CommandRecords`](crate::CommandRecords), and no command buffer that has not completed.
    ///
    /// Err: [`Refusal::PipelineStateId`] of [`PipelineStateIdCause::OutOfRange`] for 0, no state's
    /// number, and for one past `i32::MAX`; of [`PipelineStateIdCause::Taken`] for one a state has
    /// or that is granted, or that `ids` holds twice: the first such of `ids`. None is granted then.
    pub fn grant_pipeline_state_ids(&self, ids: &[u64]) -> Result<Vec<PipelineStateId>, Error> {
        grant(ids)
    }
}
