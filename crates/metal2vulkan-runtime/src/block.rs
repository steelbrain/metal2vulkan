//! The consumer's handle of a block ([`Block`]): one claim, which its clones share and whose last
//! handle's drop gives the block back.

use crate::device::{lock, Core};
use crate::error::Error;
use crate::memory::{self, BlockInfo};
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

/// No Metal counterpart: rt's own handle of a block of memory the consumer places buffers in, as
/// a placement `MTLHeap`'s buffers sit in its memory
/// ([`Device::take_block`](crate::Device::take_block)), or as a no-copy buffer's bytes are the
/// memory it was made over (`Device::import_dma_buf` on Unix,
/// [`Device::import_host_memory`](crate::Device::import_host_memory)), or as another API reaches
/// it by a handle ([`Device::new_exported_block`](crate::Device::new_exported_block)). It derefs
/// to the block's [`BlockInfo`], plain data.
///
/// Clones share one claim. Dropping the last handle gives the block back, as
/// [`Device::release_block`](crate::Device::release_block) does: the block's memory lives until
/// the last handle and the last buffer, command buffer or upload using it are gone, and is then
/// a free range of its allocation; an imported block's memory is freed, and then its release runs;
/// an exported block's memory is freed.
/// While a handle lives, the block's number names it to
/// [`Device::new_buffer`](crate::Device::new_buffer) and the other calls that take one; once the
/// last is gone, they answer [`Error::NoSuchBlock`]. The device's
/// teardown frees every allocation, blocks still claimed included, each after the consumer's
/// [`BlockMappings::unmap`](crate::BlockMappings::unmap) of it returned; a handle dropped after
/// that does nothing.
#[derive(Clone)]
pub struct Block {
    claim: Arc<Claim>,
}

/// One claim of a block, which every clone of its handle shares.
pub(crate) struct Claim {
    info: BlockInfo,
    /// The device, which the block holds while the slot does.
    core: Weak<Core>,
    /// The block, until the last handle drops or the device's teardown takes it.
    block: Mutex<Option<Arc<memory::Block>>>,
    /// An exported block's: where its making completes, the point the other API's first access
    /// waits for ([`Block::wait_until_ready`]); unset for every other block.
    ready: OnceLock<Arc<AtomicU64>>,
}

impl Block {
    /// A handle of a new claim of `block`, whose info is `info`, on `core`'s device; the device
    /// keeps the claim by the block's number ([`Core::claims`]).
    pub(crate) fn claim(core: &Arc<Core>, info: BlockInfo, block: memory::Block) -> Block {
        let (address, len) = (block.memory.address, block.memory.len);
        let claim = Arc::new(Claim {
            info,
            core: Arc::downgrade(core),
            block: Mutex::new(Some(Arc::new(block))),
            ready: OnceLock::new(),
        });
        lock(&core.claims).insert(info.id, Arc::downgrade(&claim));
        // After the number, which an address found is then good for.
        core.addresses.claimed(address, len, info.id);
        Block { claim }
    }

    /// No Metal counterpart: what
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed) on a later device of the
    /// same physical device and driver needs, with
    /// [`Device::replay_identity`](crate::Device::replay_identity), to take this block again at its
    /// device address ([`BlockCaptureInfo`](crate::BlockCaptureInfo)); for an import of dma-bufs,
    /// what `Device::import_dma_bufs_replayed` (on Unix) needs.
    ///
    /// Err: [`Limit::NoCaptureReplay`](crate::Limit::NoCaptureReplay) on a device whose
    /// [`Device::buffer_device_address_capture_replay`](crate::Device::buffer_device_address_capture_replay)
    /// is false; [`Refusal::Unreplayable`](crate::Refusal::Unreplayable) for a block whose address
    /// a later device gives no block again, naming why ([`Unreplayable`](crate::Unreplayable)): an
    /// exported block, host memory, and dma-bufs where `Device::dma_buf_replay_granule` (on Unix)
    /// is `None`, or one whose length is no multiple of it. A consumer that asks before it ends
    /// its process learns there that such a block lives; [`Error::Quiesced`] once the device is
    /// torn down.
    pub fn capture_info(&self) -> Result<memory::BlockCaptureInfo, Error> {
        let (core, block) = self.held()?;
        crate::replay::enabled(&core)?;
        core.pool.capture_info(&block.memory)
    }

    /// Whether the block is of `core`'s device.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Weak::as_ptr(&self.claim.core) == Arc::as_ptr(core)
    }

    /// An exported block's point where its making completes ([`Block::wait_until_ready`]);
    /// `None` for every other block.
    pub(crate) fn ready(&self) -> Option<Arc<AtomicU64>> {
        self.claim.ready.get().cloned()
    }

    /// Sets an exported block's `ready` point, once, at its make
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)).
    pub(crate) fn set_ready(&self, ready: Arc<AtomicU64>) {
        self.claim.ready.get_or_init(|| ready);
    }

    /// Its device and the block, while the claim holds it.
    ///
    /// Err: [`Error::Quiesced`] once the device's teardown took the block.
    pub(crate) fn held(&self) -> Result<(Arc<Core>, Arc<memory::Block>), Error> {
        let core = self.claim.core.upgrade().ok_or(Error::Quiesced)?;
        let block = self.claim.block().ok_or(Error::Quiesced)?;
        Ok((core, block))
    }
}

impl Claim {
    /// The block, while the claim holds it.
    pub(crate) fn block(&self) -> Option<Arc<memory::Block>> {
        lock(&self.block).clone()
    }

    /// At the device's teardown: the block, which the claim no longer holds.
    pub(crate) fn take(&self) -> Option<Arc<memory::Block>> {
        lock(&self.block).take()
    }
}

impl Deref for Block {
    type Target = BlockInfo;

    fn deref(&self) -> &BlockInfo {
        &self.claim.info
    }
}

impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Block").field(&self.claim.info).finish()
    }
}

impl Drop for Claim {
    /// The last handle is gone: the device forgets the block's number and gives the block back,
    /// as [`Device::release_block`](crate::Device::release_block) does, unless its teardown took
    /// the block first.
    fn drop(&mut self) {
        let slot = self.block.get_mut().unwrap_or_else(PoisonError::into_inner);
        let (Some(block), Some(core)) = (slot.take(), self.core.upgrade()) else {
            return;
        };
        // Ahead of the block's memory, whose addresses another block may have next.
        core.addresses.released(block.memory.address, self.info.id);
        lock(&core.claims).remove(&self.info.id);
        core.work.release_block(&core, &block);
    }
}
