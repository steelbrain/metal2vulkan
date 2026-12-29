//! The parameter ring: memory of the floor's ring type (device-local, host-visible, coherent) that
//! the host writes and the GPU reads by address. It holds parameter blocks longer than the push
//! range and the bytes of `set_bytes`, which a draw's vertex input also reads through the block's
//! buffer.
//!
//! The ring is made of 2 MiB blocks, each split into chunks of 64 KiB, each chunk at a multiple of
//! the ring's alignment (at least 16) in the device address space: 32 where Vulkan places the
//! block's address at a multiple of that alignment, and 31 where it places it off it
//! ([`chunk_starts`]). A command buffer takes
//! chunks as it records, writes each byte once, and gives them back when it retires, so the GPU
//! never reads a chunk the host is writing. A take takes a chunk of the first block, in the order
//! the blocks were made, that has one free, so the later blocks are the first to fall idle. The
//! block-maker thread makes them, off every caller's thread (`crate::memory::Internal`): the
//! first as its first work once the device's making starts it, and the next each time a take
//! leaves fewer chunks free than a block holds, so a block's chunks are free ahead of the takes
//! and the ring holds at most one block more than the most chunks in use at once need. It makes
//! one block at a time, without the ring's lock: a take or a give-back never waits for the
//! driver's allocation. It takes an ask up before it makes the block, so a take that asks again
//! once the ring has that block, before the thread is done with it, asks anew, and the thread
//! makes the next block after it: no ask goes unanswered. A take that finds no chunk free while
//! a take's ask for the next block is not yet taken up (the thread is freeing, or making
//! something else) claims it ([`Pool::claim`](crate::memory::Pool::claim)) and makes the block on
//! its own thread, counted at the ring's site as below. A take that finds no chunk free while the
//! block-maker thread makes the next waits for it, or for a chunk given back, counted in
//! [`Metrics::maker_waits`](crate::Metrics::maker_waits). Where it made none (its make failed, or
//! it had stopped), a take that finds no chunk free makes the block on its own thread, without
//! the ring's lock, counted in
//! [`Metrics::ring_block_allocations`](crate::Metrics::ring_block_allocations), and takes that
//! meet it then wait for it. The runtime never reads the ring back.
//!
//! A write longer than a chunk (`set_bytes` data past 64 KiB, longer than an Apple M3 Max takes)
//! takes no chunk: it takes a block of the ring type of its own, as long as the write, its
//! alignment and its zeroed tail need, made on the writing thread and counted at the same site,
//! which its command buffer keeps until it retires and then gives back to the block-maker thread
//! to free ([`Writes::write_at`]).
//!
//! The idle rule ([`Ring::due`]) frees a block past the first on the block-maker thread once every
//! chunk of it has been free for the runtime's idle age and idle events since
//! (`crate::memory::idle_due`), where the ring, at its fewest free chunks since the block fell
//! idle, kept more than a block's chunks free without it, so neither a take in that time nor the
//! next would have asked for a block. The first block is kept for the device's life, but where a
//! replay of a captured block needs its address ([`Ring::clear`]), and so is a block that holds a
//! chunk kept for it (below). So the blocks a burst made go once the takes fall back, down to what
//! the takes since need and a block's chunks ahead of them; a ring in steady use frees no block it
//! would make again. A block the ring's own type had no room for lies in the Shared type
//! ([`OwnBuffer::make`]), behind every block that does not, so a take takes a chunk of it only where
//! none of theirs is free. Past the first, it goes once every chunk of it has been free for
//! [`SPILLED_NANOS`] too, whatever the ring keeps free without it: the next take then asks for a
//! block of the ring's own type again. Once the device is quiet
//! (`crate::memory::QUIET_NANOS`) every idle block past
//! the first goes, and the ring keeps its first block alone until its next take asks for the next.
//!
//! One chunk, taken at the first ask and kept for the device's life, is the nil buffer
//! ([`Ring::nil`]): 64 KiB of zeros, at a multiple of 16 like every chunk, so it meets any buffer
//! argument's alignment. A buffer argument nothing is bound to reads it, as Metal's nil buffer
//! reads zeros. A read past its 64 KiB, and a write through it, are not covered.
//!
//! Another, taken the same way, is the zero range ([`Ring::zero`]): zeros that no command and no
//! buffer argument reaches, which a checked load of a buffer argument outside its buffer reads
//! (the translator's `PushField::ZeroAddress`), so it reads zero. The same chunk holds the device's
//! fence word, `metal2vulkan::pipeline::SEQ_CST_FENCE_WORD` bytes in: one per device, since the
//! device has one ring and the chunk is never given back, which every sequentially consistent fence
//! adds 1 to, so those fences are totally ordered. No load reads past the chunk's first 64 bytes,
//! and nothing reads the word; its value may be any.
//!
//! A pipeline content holds the constant data its functions read by address the same way
//! (`crate::constants`): a chunk, or a block of its own past one, until the content goes.
//!
//! A third is the whole execution range ([`Ring::whole`]): Metal's
//! `MTLIndirectCommandBufferExecutionRange` of every command, location 0 and length `u32::MAX`,
//! which a direct draw of a state made for indirect command buffers, and an execution over a range
//! the CPU gives, point the vertex function's range at (the translator's
//! `PushField::IndirectRange`). Nothing writes it after its first ask.

use crate::counters::Gauge;
use crate::device::{lock, Core};
use crate::error::{Error, Limit};
use crate::memory::{self, Due, Internal, Mapping, Pass, Stamp, Wake};
use crate::own_buffer::{OwnBuffer, OwnKind};
use ash::vk;
use metal2vulkan::device::DeviceProfile;
use metal2vulkan::pipeline::ConstantData;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

/// A chunk's length: the most one write takes.
pub(crate) const CHUNK: u64 = 64 * 1024;
// The zero range's chunk holds the device's fence word.
const _: () = assert!(metal2vulkan::pipeline::SEQ_CST_FENCE_WORD + 4 <= CHUNK);
/// A ring block's length.
pub(crate) const BLOCK: u64 = 32 * CHUNK;
/// The chunks of a block: a take that leaves fewer free asks the block-maker thread for the
/// next block.
pub(crate) const SPARE: usize = (BLOCK / CHUNK) as usize;
/// How long a block in the Shared type is idle before it goes ([`Ring::due`]), beside the idle rule's
/// own bounds: ten seconds. While the ring's own type stays full, the make that follows fails in it
/// again and frees the pool's idle memory before it spills, so it is made once in that time at most.
pub(crate) const SPILLED_NANOS: u64 = 10 * memory::QUIET_NANOS;
/// The least alignment of every write: a parameter block's, and Metal's for `setBytes` data.
const ALIGN: u64 = 16;

/// The device's ring.
pub(crate) struct Ring {
    state: Mutex<State>,
    /// The alignment of every write in the device address space: [`ALIGN`], or the translator's
    /// buffer base alignment where that is larger (`DeviceProfile::buffer_base_alignment`). A
    /// chunk starts at a multiple of it ([`chunk_starts`]) and a write at a multiple of it in its
    /// chunk, so a write's offset in its block's buffer is a multiple of the device's
    /// `minStorageBufferOffsetAlignment`: a `set_bytes` copy a kernel reaches through a storage
    /// buffer of set 0 (`crate::bound`) starts its descriptor at its own first byte.
    align: u64,
    /// The alignment of every chunk's start in the device address space: `align`, or
    /// `metal2vulkan::device::CONSTANT_COPY_ALIGNMENT` where that is larger on a device that binds
    /// constant-space arguments as uniform buffers, whose `set_bytes` copies lie at multiples of
    /// it ([`Writes::write_constant`]).
    chunk_align: u64,
    /// The nil buffer's address, once asked ([`Ring::nil`]), read with no lock.
    nil: OnceLock<u64>,
    /// The zero range's address, once asked ([`Ring::zero`]), read with no lock.
    zero: OnceLock<u64>,
    /// The whole execution range's address, once asked ([`Ring::whole`]), read with no lock.
    whole: OnceLock<u64>,
    /// A block made, or chunks given back, while a block was being made.
    changed: Condvar,
    /// For the device tests: where set, the making of a block, the block-maker thread's or a
    /// take's, meets the test at the barrier twice before it allocates, once parked and once
    /// released; so does the block-maker thread's answer that it makes none
    /// (`crate::memory::MakerTest::Fail`), once the ring has it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) park: Mutex<Option<std::sync::Arc<std::sync::Barrier>>>,
    /// For the device tests: the takes that began to wait for the block-maker thread's block.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) waits: std::sync::atomic::AtomicU32,
    /// For the device tests: the takes that fail out of device memory from now.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail: std::sync::atomic::AtomicU32,
}

struct State {
    /// The blocks in the ring's own memory type and then those that spilled
    /// ([`OwnBuffer::spilled`]), each in the order they were made: a take takes a chunk of the first
    /// with one free.
    blocks: Vec<RingBlock>,
    /// The free chunks of every block.
    free: usize,
    /// Who makes the next block.
    next: Next,
}

/// Who makes the ring's next block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    /// No one: a block's chunks are free, or the block-maker thread made none.
    Unasked,
    /// The block-maker thread, asked for it ([`Internal::RingBlock`]).
    Maker,
    /// A take, on its own thread, where the block-maker thread made none.
    Take,
}

struct RingBlock {
    own: OwnBuffer,
    /// Its free chunks.
    free: Vec<Chunk>,
    /// Its chunks ([`chunk_starts`]).
    chunks: usize,
    /// Where every chunk of it is free: since when, and the fewest chunks the ring had free since
    /// then.
    idle: Option<Idle>,
}

/// A block's idle time ([`RingBlock::idle`]).
#[derive(Clone, Copy)]
struct Idle {
    since: Stamp,
    low: usize,
}

/// A chunk: its device address, its host address, and its block's buffer with its offset there.
#[derive(Clone, Copy)]
pub(crate) struct Chunk {
    address: u64,
    host: Mapping,
    buffer: vk::Buffer,
    offset: u64,
}

/// Where a write into the ring lies: its device address, and its block's buffer with its offset
/// there.
#[derive(Clone, Copy)]
pub(crate) struct Placed {
    pub(crate) address: u64,
    pub(crate) buffer: vk::Buffer,
    pub(crate) offset: u64,
}

impl Placed {
    /// Where the bytes `offset` bytes past it lie, of the same write.
    pub(crate) fn past(&self, offset: u64) -> Placed {
        Placed {
            address: self.address + offset,
            offset: self.offset + offset,
            ..*self
        }
    }
}

impl Chunk {
    /// Where the bytes `offset` bytes into the chunk lie.
    fn placed(&self, offset: u64) -> Placed {
        Placed {
            address: self.address + offset,
            buffer: self.buffer,
            offset: self.offset + offset,
        }
    }
}

/// Bytes of the ring a command buffer took and writes later ([`Writes::reserve`]): where they
/// lie, and their host address and length.
pub(crate) struct Reserved {
    pub(crate) placed: Placed,
    host: Mapping,
    len: u64,
}

impl Reserved {
    /// Copies `bytes` into the reserved bytes from byte `at` of them.
    ///
    /// # Safety
    ///
    /// `at..at + bytes.len()` lies in the reserved bytes, and no work submitted reads them: the
    /// command buffer that reserved them is still recording, or its segment that reads them is not
    /// submitted yet.
    pub(crate) unsafe fn write(&self, at: u64, bytes: &[u8]) {
        debug_assert!(at + bytes.len() as u64 <= self.len);
        // SAFETY: `at..at + bytes.len()` lies in the reserved bytes, which the command buffer alone
        // writes until it retires, and which no pending work reads, by the caller.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.host.at(at).as_ptr(), bytes.len())
        };
    }
}

impl Ring {
    /// The ring of a new device whose writes lie at multiples of `align` (at least [`ALIGN`]),
    /// whose first block the block-maker thread makes as its first work (`crate::memory::run`).
    pub(crate) fn new(align: u64, chunk_align: u64) -> Ring {
        Ring {
            align: align.max(ALIGN),
            chunk_align: chunk_align.max(align).max(ALIGN),
            state: Mutex::new(State {
                blocks: Vec::new(),
                free: 0,
                next: Next::Maker,
            }),
            nil: OnceLock::new(),
            zero: OnceLock::new(),
            whole: OnceLock::new(),
            changed: Condvar::new(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            park: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            waits: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// A free chunk. A take that leaves fewer than [`SPARE`] free, with no block being made, asks
    /// the block-maker thread for the next. Where none is free, the take claims that ask where the
    /// thread has not taken it up ([`Pool::claim`](crate::memory::Pool::claim)) and makes the
    /// block itself, the first block excepted, which is the thread's first work; it waits while
    /// the block-maker thread or another take makes a block (a wait for the block-maker thread is
    /// counted), and makes one itself where neither does.
    fn take(&self, core: &Core) -> Result<Chunk, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.fail)
            .try_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |left| left.checked_sub(1),
            )
            .is_ok()
        {
            let failed = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            return Err(Error::vulkan("vkAllocateMemory")(failed));
        }
        let mut state = lock(&self.state);
        // When this take began to wait for the block-maker thread's block.
        let mut since = None;
        // Whether it tried to claim the ask of the block-maker thread.
        let mut tried = false;
        loop {
            if let Some(chunk) = state.take() {
                let ask = state.next == Next::Unasked && state.free < SPARE;
                if ask {
                    state.next = Next::Maker;
                }
                drop(state);
                waited(core, since);
                if ask && !core.pool.ask(Internal::RingBlock) {
                    self.unasked();
                }
                return Ok(chunk);
            }
            match state.next {
                Next::Unasked => break,
                // The ask of a take, for the next block: the first block, the device's own ask,
                // is the block-maker thread's first work, or, where a replay gave the last block
                // up ([`clear`](Self::clear)), its first after this event, which ends the replays.
                // Without the ring's lock, which is never held while the pool's is taken.
                Next::Maker if !tried => {
                    tried = true;
                    let first = state.blocks.is_empty();
                    drop(state);
                    let claimed = !first && core.pool.claim(Internal::RingBlock);
                    if first {
                        core.pool.event(crate::host_time());
                    }
                    state = lock(&self.state);
                    if claimed {
                        break;
                    }
                    continue;
                }
                Next::Maker => {
                    since.get_or_insert_with(|| {
                        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                        (self.waits).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::host_time()
                    });
                }
                Next::Take => {}
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        waited(core, since);
        state.next = Next::Take;
        drop(state);
        // A panic of the consumer's unmap in it goes on out of the call, once the other takes may
        // make the block.
        let made = panic::catch_unwind(AssertUnwindSafe(|| make(core, BLOCK)));
        let mut state = lock(&self.state);
        state.next = Next::Unasked;
        self.changed.notify_all();
        let made = match made {
            Ok(made) => made?,
            Err(panicked) => {
                drop(state);
                panic::resume_unwind(panicked)
            }
        };
        let chunk = state.add(made, self.chunk_align);
        core.counters.rise(Gauge::RingBlocks);
        state.taken();
        Ok(chunk)
    }

    /// On the block-maker thread: makes the block asked of it ([`Internal::RingBlock`]) and hands
    /// its chunks to the takes. Err where the make failed: a take that finds no chunk free then
    /// makes the next block.
    pub(crate) fn make_ahead(&self, core: &Core) -> Result<(), Error> {
        let made = make(core, BLOCK);
        let mut state = lock(&self.state);
        state.next = Next::Unasked;
        self.changed.notify_all();
        let first = state.add(made?, self.chunk_align);
        core.counters.rise(Gauge::RingBlocks);
        state.give(vec![first], core.pool.stamp());
        Ok(())
    }

    /// The block-maker thread makes no block asked of it: it has stopped, or (in the device
    /// tests) its make fails at once. A take that finds no chunk free makes the block.
    pub(crate) fn unasked(&self) {
        let mut state = lock(&self.state);
        if state.next == Next::Maker {
            state.next = Next::Unasked;
            self.changed.notify_all();
        }
    }

    /// The alignment of every write's device address in the ring: the translator's buffer base
    /// alignment (`DeviceProfile::buffer_base_alignment`), at least 16.
    pub(crate) fn align(&self) -> u64 {
        self.align
    }

    /// The nil buffer's address (the module docs): a chunk of zeros, taken and zeroed at the
    /// first ask and never given back, so no command buffer writes it.
    pub(crate) fn nil(&self, core: &Core) -> Result<u64, Error> {
        self.kept(core, &self.nil, &[])
    }

    /// The zero range's address (the module docs): a chunk of zeros taken as the nil buffer's
    /// is, which nothing is bound to; only the fence word past its first 64 bytes is written, by
    /// shaders' atomic adds. A multiple of 16.
    pub(crate) fn zero(&self, core: &Core) -> Result<u64, Error> {
        self.kept(core, &self.zero, &[])
    }

    /// The whole execution range's address (the module docs): a chunk taken as the nil buffer's
    /// is, its first 8 bytes location 0 and length `u32::MAX`, the rest zeros.
    pub(crate) fn whole(&self, core: &Core) -> Result<u64, Error> {
        self.kept(core, &self.whole, &[0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff])
    }

    /// The address of the chunk `which` holds, taken at its first ask, its bytes `head` and zeros
    /// after them, and never given back. Every later ask reads it with no lock and no locked
    /// instruction: a draw or a dispatch whose bindings changed asks again (the lock budget,
    /// `crate::tests::locks`).
    fn kept(&self, core: &Core, which: &OnceLock<u64>, head: &[u8]) -> Result<u64, Error> {
        if let Some(&address) = which.get() {
            return Ok(address);
        }
        let chunk = self.take(core)?;
        // SAFETY: the chunk is out of every command buffer's hands and no pending work reads it:
        // the host alone writes it, once; `head` is shorter than a chunk.
        unsafe {
            let at = chunk.host.at(0).as_ptr();
            std::ptr::write_bytes(at, 0, CHUNK as usize);
            std::ptr::copy_nonoverlapping(head.as_ptr(), at, head.len());
        }
        let address = *which.get_or_init(|| chunk.address);
        if address != chunk.address {
            // Another thread's ask made it first: the chunk goes back.
            self.give_back(core, vec![chunk]);
        }
        Ok(address)
    }

    /// Takes back a retired command buffer's chunks. Where a block past the first has every chunk
    /// free then, the block-maker thread is woken to weigh it ([`due`](Self::due)).
    fn give_back(&self, core: &Core, chunks: Vec<Chunk>) {
        let now = core.pool.stamp();
        let mut state = lock(&self.state);
        let idle = state.give(chunks, now);
        if state.next != Next::Unasked {
            self.changed.notify_all();
        }
        drop(state);
        if idle {
            core.pool.nudge();
        }
    }

    /// On the idle rule's pass `pass` (the module docs): the last block past the first whose
    /// chunks have all been free since a time the pass finds due ([`memory::idle_due`]), whatever
    /// that time for a call short of memory, where the ring at its fewest free chunks since kept
    /// more than a block's chunks free without it, taken out of the ring to free; so is one that
    /// spilled, idle for [`SPILLED_NANOS`] too, whatever the ring kept free; once the device is quiet, the last idle block past the first, however few chunks the ring kept free. Else
    /// when one such block will be due where nothing changes (`Err`). `None` where no block past
    /// the first meets it, or a block is being made. A block that does not meet the fewest free
    /// chunks now meets it in this idle time no more: the ring's fewest free chunks since only
    /// fall.
    pub(crate) fn due(&self, pass: Pass) -> Option<Result<memory::Loose, Wake>> {
        let mut state = lock(&self.state);
        if state.next != Next::Unasked {
            return None;
        }
        let mut wake = None;
        let mut gone = None;
        for (index, block) in state.blocks.iter().enumerate().skip(1).rev() {
            let Some(idle) = block.idle else {
                continue;
            };
            let spilled = block.own.spilled;
            if pass != Pass::Quiet && !spilled && idle.low <= block.chunks + SPARE {
                continue;
            }
            let due = match pass {
                Pass::At(now)
                    if spilled && now.at < idle.since.at.saturating_add(SPILLED_NANOS) =>
                {
                    Due::At(idle.since.at.saturating_add(SPILLED_NANOS))
                }
                // For a call short of memory, by the rule of the ring's own blocks.
                Pass::Short if idle.low <= block.chunks + SPARE => continue,
                Pass::At(now) => memory::idle_due(idle.since, now),
                Pass::Short | Pass::Quiet => Due::Now,
            };
            match due {
                Due::Now => {
                    gone = Some(index);
                    break;
                }
                due => wake = Some(Wake::of(due).min(wake.unwrap_or_default())),
            }
        }
        match gone {
            Some(index) => Some(Ok(state.remove(index))),
            None => wake.map(Err),
        }
    }

    /// Before a replay makes memory at `len` bytes at device address `wanted`
    /// ([`Pool::take_replayed`](crate::memory::Pool::take_replayed)): takes the blocks that lie
    /// among them and have every chunk free out of the ring, for the caller to free. Where that
    /// leaves the ring none, the block-maker thread is asked for its first again, which it makes
    /// once the replays are over. A block with a chunk taken stays: the consumer encoded before it
    /// replayed.
    pub(crate) fn clear(&self, core: &Core, wanted: u64, len: u64) -> Vec<memory::Loose> {
        let end = wanted.saturating_add(len);
        let mut state = lock(&self.state);
        let gone: Vec<memory::Loose> = (0..state.blocks.len())
            .rev()
            .filter_map(|index| {
                let block = &state.blocks[index];
                (block.idle.is_some()
                    && block.own.address < end
                    && wanted < block.own.address + BLOCK)
                    .then(|| state.remove(index))
            })
            .collect();
        let ask = !gone.is_empty() && state.blocks.is_empty() && state.next == Next::Unasked;
        if ask {
            state.next = Next::Maker;
        }
        drop(state);
        if ask && !core.pool.ask(Internal::RingBlock) {
            self.unasked();
        }
        gone
    }

    /// For the device tests: the ring's blocks and free chunks where its lock is free now, else
    /// None.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn chunks(&self) -> Option<(usize, usize)> {
        (self.state.try_lock().ok()).map(|state| (state.blocks.len(), state.free))
    }

    /// For the device tests: fills every free chunk with words of 1, as chunks used before may hold.
    /// Returns how many.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn fill_free(&self) -> usize {
        let state = lock(&self.state);
        for chunk in state.blocks.iter().flat_map(|block| &block.free) {
            // SAFETY: the chunk's bytes lie in its block's mapping, and no command buffer holds a
            // free chunk, nor takes one while the lock is held.
            unsafe {
                let words = chunk.host.at(0).cast::<u32>();
                (0..CHUNK as usize / 4).for_each(|at| words.add(at).write(1));
            }
        }
        state.free
    }

    /// For the device tests: of each block, in the order takes try them, whether it spilled.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn spilled(&self) -> Vec<bool> {
        let state = lock(&self.state);
        (state.blocks.iter())
            .map(|block| block.own.spilled)
            .collect()
    }

    /// For the device tests: whether the ring's next block waits on an ask of the block-maker
    /// thread.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn asked(&self) -> bool {
        lock(&self.state).next == Next::Maker
    }

    /// For the device tests: the 16 bytes of the ring at the offset `at` answers for the buffer of the
    /// block that holds them.
    #[cfg(any(all(test, any(m2v_gpu, m2v_cpu_icd)), m2v_draws_checked))]
    pub(crate) fn bytes_at(&self, at: impl Fn(&OwnBuffer) -> Option<u64>) -> Option<[u8; 16]> {
        let state = lock(&self.state);
        let (own, offset) = (state.blocks.iter())
            .find_map(|block| at(&block.own).map(|offset| (&block.own, offset)))?;
        assert!(offset + 16 <= own.len, "bytes of the ring");
        // SAFETY: the bytes lie in the block's buffer, which the lock keeps, mapped whole, and the
        // test's thread alone writes the parameters it looks at.
        Some(unsafe { own.host().at(offset).cast::<[u8; 16]>().read() })
    }

    /// For the device tests: meets the test at [`park`](Self::park) twice where it is set.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn meet_park(&self) {
        let park = lock(&self.park).clone();
        if let Some(park) = park {
            park.wait();
            park.wait();
        }
    }

    /// Frees every block, returning how many it freed.
    ///
    /// # Safety
    ///
    /// No pending work reads the ring.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) -> usize {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(|error| error.into_inner());
        let freed = state.blocks.len();
        for block in state.blocks.drain(..) {
            // SAFETY: by the caller.
            unsafe { block.own.destroy(device) };
        }
        freed
    }
}

impl State {
    /// Keeps the block `own`, whose writes lie at multiples of `align`: its chunks but the first
    /// are free, and the first is the caller's ([`chunk_starts`]).
    fn add(&mut self, own: OwnBuffer, align: u64) -> Chunk {
        let (buffer, address, host) = (own.buffer, own.address, own.host());
        let (skew, chunks) = chunk_starts(address, align);
        let chunk = |index: u64| {
            let offset = skew + index * CHUNK;
            Chunk {
                address: address + offset,
                // SAFETY: the chunk lies in the block's mapping.
                host: Mapping::new(unsafe { host.at(offset) }),
                buffer,
                offset,
            }
        };
        let free: Vec<Chunk> = (1..chunks).rev().map(chunk).collect();
        self.free += free.len();
        // Ahead of the blocks that spilled, where it did not.
        let spilled = (self.blocks.iter()).position(|block| block.own.spilled);
        let at = match own.spilled {
            true => None,
            false => spilled,
        };
        let block = RingBlock {
            own,
            free,
            chunks: chunks as usize,
            idle: None,
        };
        self.blocks.insert(at.unwrap_or(self.blocks.len()), block);
        chunk(0)
    }

    /// A free chunk of the first block that has one, taken.
    fn take(&mut self) -> Option<Chunk> {
        let block = self
            .blocks
            .iter_mut()
            .find(|block| !block.free.is_empty())?;
        let chunk = block.free.pop()?;
        block.idle = None;
        self.free -= 1;
        self.taken();
        Some(chunk)
    }

    /// A take, which leaves the ring the chunks it has free: the low of every idle block.
    fn taken(&mut self) {
        let free = self.free;
        for idle in self
            .blocks
            .iter_mut()
            .filter_map(|block| block.idle.as_mut())
        {
            idle.low = idle.low.min(free);
        }
    }

    /// Takes back `chunks` at `now`, one give-back: each block that then has every chunk free is
    /// idle from `now`, with the chunks the ring has free once all are back. True where such a
    /// block is past the first.
    fn give(&mut self, chunks: Vec<Chunk>, now: Stamp) -> bool {
        let mut idle = Vec::new();
        for chunk in chunks {
            let Some(index) =
                (self.blocks.iter()).position(|block| block.own.buffer == chunk.buffer)
            else {
                continue;
            };
            self.free += 1;
            let block = &mut self.blocks[index];
            block.free.push(chunk);
            if block.free.len() == block.chunks {
                idle.push(index);
            }
        }
        let free = self.free;
        for &index in &idle {
            self.blocks[index].idle = Some(Idle {
                since: now,
                low: free,
            });
        }
        idle.iter().any(|&index| index > 0)
    }

    /// Takes the block at `index` out, every chunk of it free, for the block-maker thread to free:
    /// the ring has its chunks free no longer, so neither has any idle block's low.
    fn remove(&mut self, index: usize) -> memory::Loose {
        let block = self.blocks.remove(index);
        self.free -= block.chunks;
        for idle in self
            .blocks
            .iter_mut()
            .filter_map(|block| block.idle.as_mut())
        {
            idle.low = idle.low.saturating_sub(block.chunks);
        }
        memory::Loose::Buffer(block.own, Some((Gauge::RingBlocks, 1)))
    }
}

/// Where the chunks of a block at device address `address` lie, for writes at multiples of
/// `align` (a power of two, at most 256): the first at the block's first byte whose address is a
/// multiple of `align` (its offset in the block, the skew), each next [`CHUNK`] past it, and as
/// many as the block holds whole. Vulkan places a buffer's address at a multiple of the largest
/// of its memory requirements' alignment and the offset alignments of its usages
/// (`vkGetBufferDeviceAddress`), which may be less than 16: a block placed at a multiple of
/// `align` has a skew of 0 and [`SPARE`] chunks, and any other one fewer. The skew is a multiple
/// of the block's own placement, so a chunk's offset in the block's buffer is a multiple of the
/// device's `minStorageBufferOffsetAlignment`, which that placement holds.
pub(crate) fn chunk_starts(address: u64, align: u64) -> (u64, u64) {
    let skew = address.next_multiple_of(align) - address;
    (skew, (BLOCK - skew) / CHUNK)
}

/// Counts a take's wait for the block-maker thread's block, begun at `since` where it waited.
fn waited(core: &Core, since: Option<u64>) {
    if let Some(since) = since {
        (core.counters).maker_wait(crate::host_time().saturating_sub(since));
    }
}

/// A block of `len` bytes, the ring's ([`BLOCK`]) or a long write's own ([`OwnBuffer::make`]).
fn make(core: &Core, len: u64) -> Result<OwnBuffer, Error> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.ring.meet_park();
    OwnBuffer::make(core, OwnKind::RingBlock, len)
}

/// What a `set_bytes` copy's bound, its length rounded up to a multiple of it, is a multiple of on
/// a device of `profile`: the larger of its `robustStorageBufferAccessSizeAlignment` (1 or 4) and
/// 4. A compute copy's views take that bound as their range, a kernel that reaches the copy
/// at its address checks it against that bound (`crate::encoder`), and the ring zeroes the
/// copy's tail up to it ([`Writes::write_constant`]): every 32-bit word that holds a byte of the
/// copy lies within the range, so it reads as the copy's bytes and zeros on every device, whatever
/// the device rounds a range up to and however it reads a word partly past one. A wider access
/// that straddles the bound reads as the device checks it: a view's as one access or as 32-bit
/// accesses, as robust buffer access 2 allows, and a kernel's at the copy's address as one, which
/// reads zero.
pub(crate) fn copy_unit(profile: &DeviceProfile) -> u64 {
    let limits = profile.limits();
    limits.robust_storage_buffer_access_size_alignment.max(4)
}

/// A command buffer's part of the ring: the chunks it took, the last one being written, and the
/// blocks of its own its writes longer than a chunk took.
#[derive(Default)]
pub(crate) struct Writes {
    chunks: Vec<Chunk>,
    /// Bytes used of the last chunk.
    used: u64,
    /// The blocks of the writes longer than a chunk, each given back to the block-maker thread
    /// to free once the command buffer retired or never ran, and what it shares with others past
    /// the first (`shared`).
    own: Vec<Own>,
    /// What it shares with one other ([`Writes::share`]): a pass cut in two shares once in each of
    /// its command buffers, which make no list for it.
    shared: Option<Arc<Writes>>,
}

/// What a command buffer's part of the ring holds beside its own chunks.
enum Own {
    /// The block of a write longer than a chunk.
    Block(OwnBuffer),
    /// Writes two command buffers' commands read ([`Writes::share`]): the last of the two to
    /// retire, or to drop uncommitted, gives them back.
    Shared(Arc<Writes>),
}

impl Writes {
    /// Copies `bytes` into the ring at a device address that is a multiple of the ring's
    /// alignment (at least 16 bytes, `Ring::align`), and returns where it lies.
    ///
    /// Err: as [`write_at`](Self::write_at).
    pub(crate) fn write(&mut self, core: &Core, bytes: &[u8]) -> Result<Placed, Error> {
        self.write_at(core, bytes, core.ring.align, (0, 0))
    }

    /// Copies `bytes`, a `set_bytes` copy of a compute encoder, into the ring as [`write`]
    /// does, with its tail zeroed up to its bound ([`copy_unit`]), within its chunk or its block
    /// of its own: a view of it, whose range is that bound (`crate::bound`), and a kernel that
    /// checks it at its address against that bound, read the copy's bytes and then zeros, never
    /// an earlier write's bytes. On a device whose kernels read constant-space arguments through
    /// uniform buffers ([`Core::constant_views`]) it lies at a multiple of
    /// `metal2vulkan::device::CONSTANT_COPY_ALIGNMENT`, with its tail zeroed up to the next
    /// multiple of the device's `robustUniformBufferAccessSizeAlignment` past its bound, within
    /// its chunk: a uniform view of it, whose range robust buffer access 2 may check rounded up
    /// to that granule, reads zeros there too. A copy longer than a chunk, which a uniform view
    /// never reads (`crate::encoder`'s copies past 64 KiB take the storage view), takes the tail
    /// up to its bound alone.
    ///
    /// Err: as [`write_at`](Self::write_at).
    ///
    /// [`write`]: Self::write
    pub(crate) fn write_constant(&mut self, core: &Core, bytes: &[u8]) -> Result<Placed, Error> {
        let (len, bases) = (bytes.len() as u64, &core.bases);
        let bound = bases.copy_bound(len);
        let (align, end) = match core.constant_views {
            true => (
                metal2vulkan::device::CONSTANT_COPY_ALIGNMENT.max(bases.storage),
                bases.padded_bound(len),
            ),
            false => (bases.storage, bound),
        };
        self.write_at(core, bytes, align, (end - len, bound - len))
    }

    /// Copies `bytes` into the ring at a device address that is a multiple of `align` (a power of
    /// two, at most the ring's chunk alignment), followed by `tail` zeros within the chunk, and
    /// returns where the bytes lie. Bytes and tail longer than a chunk go to a block of their own
    /// ([`place_own`](Self::place_own)), followed there by `own` zeros.
    ///
    /// Err: as [`Ring::take`] where the ring has no chunk free; as
    /// [`place_own`](Self::place_own) for a write longer than a chunk.
    fn write_at(
        &mut self,
        core: &Core,
        bytes: &[u8],
        align: u64,
        (tail, own): (u64, u64),
    ) -> Result<Placed, Error> {
        let (placed, host) = self.place(core, bytes.len() as u64, align, (tail, own))?;
        // SAFETY: as many bytes were placed there, which this command buffer alone writes until it
        // retires, and which no pending work reads.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), host.at(0).as_ptr(), bytes.len());
        }
        Ok(placed)
    }

    /// Copies `data` into the ring as [`write`](Self::write) does, the addresses it holds made from
    /// the one it lies at.
    ///
    /// Err: as [`write_at`](Self::write_at).
    pub(crate) fn write_data(&mut self, core: &Core, data: &ConstantData) -> Result<Placed, Error> {
        let (placed, host) = self.place(core, data.len() as u64, core.ring.align, (0, 0))?;
        let bytes = data.at(placed.address);
        // SAFETY: as in [`write_at`](Self::write_at).
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), host.at(0).as_ptr(), bytes.len());
        }
        Ok(placed)
    }

    /// `len` bytes for [`write_at`](Self::write_at) to fill, their tail zeroed: where they lie, and
    /// their mapping.
    #[inline]
    fn place(
        &mut self,
        core: &Core,
        len: u64,
        align: u64,
        (tail, own): (u64, u64),
    ) -> Result<(Placed, Mapping), Error> {
        if len + tail > CHUNK {
            return self.place_own(core, len, align, own);
        }
        let (chunk, offset) = self.take(core, len + tail, align)?;
        // SAFETY: `offset..offset + len + tail` lies in the chunk, which this command buffer
        // alone writes until it retires, and which no pending work reads: its last command
        // buffer retired.
        let host = unsafe {
            std::ptr::write_bytes(chunk.host.at(offset + len).as_ptr(), 0, tail as usize);
            Mapping::new(chunk.host.at(offset))
        };
        Ok((chunk.placed(offset), host))
    }

    /// Takes `len` bytes of the ring, at most a chunk, at a device address that is a multiple of
    /// the ring's alignment, which the command buffer writes later ([`Reserved::write`]), before
    /// it is submitted: so a command whose bytes are known only at a call that cannot fail (an
    /// encoder's end) takes their memory at one that can.
    pub(crate) fn reserve(&mut self, core: &Core, len: u64) -> Result<Reserved, Error> {
        let (chunk, offset) = self.take(core, len, core.ring.align)?;
        Ok(Reserved {
            placed: chunk.placed(offset),
            // SAFETY: `offset..offset + len` lies in the chunk.
            host: Mapping::new(unsafe { chunk.host.at(offset) }),
            len,
        })
    }

    /// Takes `bytes` bytes, more than a chunk, in a block of their own ([`make`]) from its first byte
    /// whose device address is a multiple of `align`, which lies less than `align` past the
    /// block's start, at an offset in its buffer that is a multiple of the device's
    /// `minStorageBufferOffsetAlignment` as a chunk's is ([`chunk_starts`]), followed by `tail`
    /// zeros; returns where the bytes lie, and their mapping. The command buffer keeps the block until it retires
    /// ([`give_back`]), and no other write lands in it.
    ///
    /// Err: [`Limit::BlockLen`] where the bytes, that alignment and the tail are past the device's
    /// longest block; what [`make`] returns.
    ///
    /// [`give_back`]: Self::give_back
    fn place_own(
        &mut self,
        core: &Core,
        bytes: u64,
        align: u64,
        tail: u64,
    ) -> Result<(Placed, Mapping), Error> {
        // A slice is at most `isize::MAX` bytes, `align` at most 256 and `tail` less than a copy's
        // unit ([`copy_unit`]), 4: no overflow.
        let len = bytes + (align - 1) + tail;
        if len > core.max_block_len {
            return Err(Error::Limit(Limit::BlockLen {
                len,
                max: core.max_block_len,
            }));
        }
        let made = make(core, len)?;
        let (buffer, address, host) = (made.buffer, made.address, made.host());
        let skew = address.next_multiple_of(align) - address;
        // SAFETY: `skew + bytes + tail` lies in the block, which this command buffer alone holds and
        // no work reads yet.
        let held = unsafe {
            std::ptr::write_bytes(host.at(skew + bytes).as_ptr(), 0, tail as usize);
            Mapping::new(host.at(skew))
        };
        self.own.push(Own::Block(made));
        let placed = Placed {
            address: address + skew,
            buffer,
            offset: skew,
        };
        Ok((placed, held))
    }

    /// `len` bytes, at most a chunk, of the last chunk taken from a multiple of `align` (a power
    /// of two, at most the ring's chunk alignment), or of a chunk taken now where it has no room:
    /// the chunk and their offset in it.
    #[inline]
    fn take(&mut self, core: &Core, len: u64, align: u64) -> Result<(Chunk, u64), Error> {
        debug_assert!(len <= CHUNK);
        let start = self.used.next_multiple_of(align);
        match self.chunks.last() {
            Some(chunk) if start + len <= CHUNK => {
                self.used = start + len;
                Ok((*chunk, start))
            }
            _ => {
                let chunk = core.ring.take(core)?;
                self.chunks.push(chunk);
                self.used = len;
                Ok((chunk, 0))
            }
        }
    }

    /// Gives the chunks back, and the blocks of its own to the block-maker thread to free, once
    /// the command buffer retired or never ran.
    pub(crate) fn give_back(self, core: &Core) {
        if !self.chunks.is_empty() {
            core.ring.give_back(core, self.chunks);
        }
        for own in (self.shared.map(Own::Shared).into_iter()).chain(self.own) {
            match own {
                // SAFETY: the command buffer that wrote the block retired or never ran, and so
                // did one that shares its writes, so no pending work reads it, and the block's
                // buffer is the only thing bound to its memory.
                Own::Block(block) => unsafe {
                    core.pool
                        .give_back_loose(memory::Loose::Buffer(block, None));
                },
                Own::Shared(shared) => {
                    if let Some(writes) = Arc::into_inner(shared) {
                        writes.give_back(core);
                    }
                }
            }
        }
    }

    /// Everything written so far, held by `next`'s command buffer too, whose commands read some of
    /// it: it goes back to the ring once both retired or dropped. This one's next write takes a
    /// new chunk.
    pub(crate) fn share(&mut self, next: &mut Writes) {
        let shared = Arc::new(std::mem::take(self));
        next.hold(Arc::clone(&shared));
        self.hold(shared);
    }

    /// Holds `shared` until its command buffer retired or dropped.
    fn hold(&mut self, shared: Arc<Writes>) {
        match self.shared {
            None => self.shared = Some(shared),
            Some(_) => self.own.push(Own::Shared(shared)),
        }
    }
}
