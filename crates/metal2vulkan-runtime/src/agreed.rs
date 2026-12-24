//! The Managed buffers whose two copies agree, which a `synchronizeResource:` need not copy.
//!
//! On a device whose Shared memory is not device-local a Managed buffer has a device copy beside
//! the consumer's bytes. A synchronize brings the first into the second; until something may have
//! written either again, another synchronize would copy the bytes the host has already. Metal's
//! header leaves a range the CPU wrote and did not name undefined for the GPU's accesses, a
//! synchronize among them (`MTLBuffer.h`, `didModifyRange:`), so what is left to know is the
//! writes of the device copy.
//!
//! - **Decided in submission order.** A command buffer may be recorded, or committed, before one
//!   that runs ahead of it. So a command buffer that ends in synchronizes leaves its last Vulkan
//!   command buffer open ([`Late`]), and the submit thread ends it as its group goes, when the order
//!   on the device's one `VkQueue` is known: with the copies still needed ahead of its end barrier,
//!   or with none. A synchronize that more commands follow in its command buffer, one of a texture,
//!   and one of a buffer with a texture over it in an image of its own copies always.
//! - **A use is a write.** [`Agreed`] holds a buffer from the submission of a synchronize of all of
//!   it until the submission of anything that may write its device copy, and it never guesses: a
//!   command buffer that names the buffer at all, in a slot, a blit, a declaration or through a
//!   texture over it, but for its synchronize, takes it out, whether it writes it or reads it. One
//!   that may write through an address, an argument buffer's or an indirect command buffer's
//!   commands (`CommandBuffer::writes_unbound`) takes every buffer out, as it may write one that
//!   nothing names. So does a submission that failed for want of memory, whose copies never ran.
//! - **The CPU's writes.** A copy-in of the ranges named takes its buffer out too, though it leaves
//!   both copies the same. A buffer made again over bytes brought back
//!   (`Device::restore_managed_buffer`) is a new one, which was never in.

use crate::buffer::{BufferInner, BufferObject};
use crate::command::{DeviceLoss, Gpu};
use crate::counters::Metric;
use crate::device::Core;
use crate::kept::AddressHasher;
use crate::record::{self, Reach};
use crate::times::Pair;
use ash::vk;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::{Arc, Weak};

/// The most buffers [`Agreed`] holds: past them it forgets all, and their next synchronizes copy.
pub(crate) const MOST: usize = 1024;

/// The buffers whose device copy and consumer's bytes agree, by address. A weak hold keeps an
/// address from reuse while it is here, so a buffer made later is never taken for one gone.
#[derive(Default)]
pub(crate) struct Agreed(HashMap<usize, Weak<BufferInner>, BuildHasherDefault<AddressHasher>>);

impl Agreed {
    /// A synchronize of all of `buffer` goes, and nothing in its submission writes the device copy
    /// after it.
    fn add(&mut self, buffer: &Arc<BufferInner>) {
        if self.0.len() >= MOST {
            self.0.retain(|_, buffer| buffer.strong_count() > 0);
            if self.0.len() >= MOST {
                self.0.clear();
            }
        }
        self.0
            .insert(Arc::as_ptr(buffer) as usize, Arc::downgrade(buffer));
    }

    fn holds(&self, buffer: &Arc<BufferInner>) -> bool {
        self.0.contains_key(&(Arc::as_ptr(buffer) as usize))
    }

    /// `gpu`, a command buffer's, goes, or a part of it, `late` the synchronizes it ends in, where
    /// its end goes: takes out each buffer it may write, then ends it ([`Late::end`]).
    ///
    /// Err: the end's failure, which loses the device.
    pub(crate) fn goes(
        &mut self,
        core: &Core,
        gpu: &Gpu,
        late: Option<Box<Late>>,
    ) -> Result<(), DeviceLoss> {
        let mut late = late;
        for (buffer, copies) in late.iter_mut().flat_map(|late| &mut late.buffers) {
            *copies |= gpu.writes_unbound || !self.holds(buffer);
        }
        match gpu.writes_unbound {
            true => self.forget(),
            false => self.used(gpu.kept.managed.iter().copied()),
        }
        late.map_or(Ok(()), |late| late.end(core, self))
    }

    /// It holds none.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// What goes now may write the device copies of the buffers at `addresses`.
    pub(crate) fn used(&mut self, addresses: impl Iterator<Item = usize>) {
        if !self.0.is_empty() {
            addresses.for_each(|address| {
                self.0.remove(&address);
            });
        }
    }

    /// What goes now may write any device copy.
    pub(crate) fn forget(&mut self) {
        self.0.clear();
    }
}

/// The synchronizes a command buffer ends in so far, each of a whole Managed buffer with a device
/// copy, none recorded: its Vulkan command buffer stays open for them.
pub(crate) struct Late {
    pub(crate) command: vk::CommandBuffer,
    /// Each buffer once, with whether it is known to need its copy: the command buffer named it
    /// before the synchronize, so may have written it, or, as it goes, [`Agreed::goes`] says so.
    pub(crate) buffers: Vec<(Arc<BufferInner>, bool)>,
    /// From its commit: its end timestamp.
    pub(crate) end: Option<Pair>,
    /// From its commit: whether commands go ahead of the copies that their barrier has to order.
    pub(crate) behind: bool,
}

impl Late {
    /// None yet, over `command`, the open command buffer of the recording's last segment.
    pub(crate) fn new(command: vk::CommandBuffer) -> Late {
        Late {
            command,
            buffers: Vec::new(),
            end: None,
            behind: true,
        }
    }

    /// Ends the command buffer as its group goes: records the copies it needs, behind one barrier,
    /// and its end barrier, and leaves each of its buffers in `agreed`, but for one with a texture
    /// over it in an image of its own, whose writes reach the device copy later.
    fn end(self, core: &Core, agreed: &mut Agreed) -> Result<(), DeviceLoss> {
        let copied = (self.buffers.iter()).filter(|(_, copies)| *copies);
        let copies = copied.clone().count();
        let spared = (self.buffers.len() - copies) as u64;
        core.counters.synchronizations_spared(spared);
        if copies > 0 && self.behind {
            record::barrier(&core.device, self.command, Reach::Commands);
            core.counters.count(Metric::BlitBarriers);
        }
        for (buffer, _) in copied {
            // SAFETY: the command buffer is recording, outside any render pass, and only the submit
            // thread has it; it keeps the buffer until it retires.
            unsafe { buffer.copy_back(&core.device, self.command, 0, buffer.length()) };
        }
        for (buffer, _) in &self.buffers {
            match buffer.managed_overs() {
                None => agreed.add(buffer),
                Some(_) => agreed.used(std::iter::once(Arc::as_ptr(buffer) as usize)),
            }
        }
        // It reaches the host, as the segment of a synchronize does.
        let reach = Some(Reach::Host);
        record::end(
            &core.device,
            self.command,
            reach,
            &[],
            self.end,
            &core.counters,
        )
        .map_err(DeviceLoss::of("vkEndCommandBuffer"))
    }
}
