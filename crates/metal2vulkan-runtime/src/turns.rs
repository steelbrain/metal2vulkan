//! One submission at a time on the GPU, where the driver-bug row
//! `floor::DriverBug::WrongPages` applies: each submit info waits, on the GPU, for the
//! one before it, by a timeline semaphore of the runtime's that every info signals in turn. No
//! other driver's infos wait for one another, and there the semaphore is never made.
//!
//! Every submission of the runtime's goes through one call ([`crate::submit::queue_submit2`]),
//! with the queue held, so the values follow the queue's order. Nothing waits on the host.

use ash::vk;
use std::sync::{Mutex, PoisonError};

use crate::complete::timeline;
use crate::device::{lock, Core};
use crate::error::Error;
use crate::submit::{at_all, Info};

/// The semaphore of the turns, made with the first submission that needs it.
#[derive(Default)]
pub(crate) struct Turns(Mutex<Option<Turn>>);

/// The timeline semaphore, and the value the last info that went signals: 0 before the first.
struct Turn {
    semaphore: vk::Semaphore,
    last: u64,
}

impl Turns {
    /// Calls `go` with `infos`, each made to wait for the one before it, the first for the last of
    /// the submission before: the caller holds the queue. A failed call signals nothing (a
    /// `vkQueueSubmit2` out of memory leaves everything it names as it was, and a lost device runs
    /// nothing more), so its values go to the next one.
    pub(crate) fn submit(
        &self,
        core: &Core,
        infos: &[Info<'_>],
        go: impl FnOnce(&[vk::SubmitInfo2<'_>]) -> Result<(), vk::Result>,
    ) -> Result<(), vk::Result> {
        let mut turn = lock(&self.0);
        if turn.is_none() {
            let semaphore = timeline(&core.device).map_err(|error| match error {
                Error::Vulkan { result, .. } => result,
                _ => vk::Result::ERROR_UNKNOWN,
            })?;
            *turn = Some(Turn { semaphore, last: 0 });
        }
        let Some(turn) = turn.as_mut() else {
            unreachable!("made above");
        };
        let (semaphore, first) = (turn.semaphore, turn.last);
        let chained: Vec<_> = (infos.iter().zip(first..))
            .map(|(info, before)| {
                let with = |more: &[_], value| [more, &[at_all(semaphore, value)]].concat();
                (with(info.waits, before), with(info.signals, before + 1))
            })
            .collect();
        let infos: Vec<vk::SubmitInfo2<'_>> = (infos.iter().zip(&chained))
            .map(|(info, (waits, signals))| {
                info.submit()
                    .wait_semaphore_infos(waits)
                    .signal_semaphore_infos(signals)
            })
            .collect();
        go(&infos)?;
        turn.last = first + infos.len() as u64;
        Ok(())
    }

    /// Destroys the semaphore, at the device's teardown, the device idle.
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        let turn = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(turn) = turn.take() {
            // SAFETY: the device is idle, and nothing submits any more.
            unsafe { device.destroy_semaphore(turn.semaphore, None) };
        }
    }
}
