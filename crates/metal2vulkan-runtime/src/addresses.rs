//! Which block a GPU address lies in ([`Device::block_addresses`]).
//!
//! The device keeps the ranges of the blocks the consumer holds in one list ([`Table`]). A claim of
//! a block ([`crate::block::Claim`]) writes one entry at the list's end as it starts, and one as it
//! ends, however many blocks there are; the list is put in the order of addresses where a reader
//! asks for it. A reader looks an address up in a copy of it that no one writes, and takes the
//! list's lock only for a new copy, once the list's count of changes has moved.

use crate::device::{lock, Device};
use crate::memory::BlockId;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A claimed block's range of device addresses, or, of no bytes, the end of a claim of the block
/// that began at `start`.
#[derive(Clone, Copy)]
struct Span {
    start: u64,
    len: u64,
    block: BlockId,
}

impl Span {
    /// A range no address is in.
    const EMPTY: Span = Span {
        start: 0,
        len: 0,
        block: BlockId(0),
    };

    /// Where `address` is in the block, if it is.
    #[inline]
    fn place(&self, address: u64) -> Option<BlockAddress> {
        let offset = address.wrapping_sub(self.start);
        (offset < self.len).then(|| BlockAddress {
            block: self.block,
            offset,
            rest: self.len - offset,
        })
    }
}

/// The ranges of the blocks the consumer holds, which the device and its readers share. It holds
/// numbers alone: no block and no device lives by it.
#[derive(Default)]
pub(crate) struct Table {
    /// How often `spans` changed, moved under its lock after each change.
    changes: AtomicU64,
    spans: Mutex<Spans>,
}

#[derive(Default)]
struct Spans {
    /// The blocks by their starts, `sorted` of them, then what changed since, in its order.
    all: Vec<Span>,
    sorted: usize,
    /// The copy of the sorted list the readers share, made by the first that asks after a change.
    shared: Option<Arc<[Span]>>,
}

impl Spans {
    /// The changes the list holds, past as many as it has sorted blocks, before they are put in
    /// their places though no reader asks: so it stays as long as the blocks are many, and a change
    /// costs its share of a sorting.
    const LATE: usize = 256;

    /// Puts every change in its place.
    fn sort(&mut self) {
        // The sort is stable: of those at one start the last says how it is now. Two live blocks
        // share no address, and a claim ends before its memory is another's.
        self.all.sort_by_key(|span| span.start);
        self.all.dedup_by(|next, last| {
            let same = next.start == last.start;
            if same {
                *last = *next;
            }
            same
        });
        self.all.retain(|span| span.len != 0);
        self.sorted = self.all.len();
    }
}

impl Table {
    fn change(&self, span: Span) {
        let mut spans = lock(&self.spans);
        spans.all.push(span);
        if spans.all.len() > 2 * spans.sorted + Spans::LATE {
            spans.sort();
        }
        spans.shared = None;
        // Under the lock, so that a reader's count is of the copy it takes.
        self.changes.fetch_add(1, Ordering::Release);
    }

    /// A claim starts of the block `block`, `len` bytes at `start`.
    pub(crate) fn claimed(&self, start: u64, len: u64, block: BlockId) {
        self.change(Span { start, len, block });
    }

    /// The claim of `block`, at `start`, has ended.
    pub(crate) fn released(&self, start: u64, block: BlockId) {
        let len = 0;
        self.change(Span { start, len, block });
    }

    /// The device's teardown: no address is in a block from here on.
    pub(crate) fn close(&self) {
        let mut spans = lock(&self.spans);
        *spans = Spans::default();
        self.changes.fetch_add(1, Ordering::Release);
    }

    /// The entries of the list.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        lock(&self.spans).all.len()
    }

    /// A reader of the table.
    pub(crate) fn reader(self: &Arc<Self>) -> BlockAddresses {
        let mut reader = BlockAddresses {
            table: Arc::clone(self),
            spans: Arc::default(),
            changes: 0,
            last: Span::EMPTY,
            #[cfg(test)]
            copies: 0,
        };
        reader.renew();
        reader
    }
}

/// No Metal counterpart: where a GPU address lies ([`BlockAddresses::find`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAddress {
    /// The block's number.
    pub block: BlockId,
    /// The address's offset in the block.
    pub offset: u64,
    /// The bytes from the address to the block's end, at least one.
    pub rest: u64,
}

/// No Metal counterpart: finds the block a GPU address lies in, for a consumer whose program binds
/// by address alone, as `MTL4ArgumentTable`'s `setAddress:atIndex:` does
/// ([`Device::block_addresses`]).
///
/// One for each thread that encodes, or each encoder. It keeps no block and no device alive, and
/// outlives both.
pub struct BlockAddresses {
    table: Arc<Table>,
    /// The table's ranges, by their starts, as of `changes`.
    spans: Arc<[Span]>,
    changes: u64,
    /// The range the last address was found in, one of `spans`.
    last: Span,
    /// How many copies of the table it took, each under the table's lock.
    #[cfg(test)]
    pub(crate) copies: u64,
}

impl BlockAddresses {
    /// No Metal counterpart: the block `address` lies in, with the offset in it and the bytes that
    /// are left from there to its end.
    ///
    /// Every block the consumer holds a handle of is found, imported and exported ones included.
    /// `None` for any other address: zero, one that was never a block's, one of memory the runtime
    /// keeps for itself, or one of a block whose last handle is dropped, though a buffer or work in
    /// flight may still keep its memory. Metal leaves the use of such an address undefined; a
    /// consumer binds nil there. The address just past a block's end is not in it: it is the next
    /// block's where one begins there. After the device's teardown every address is `None`.
    ///
    /// A call sees each block taken or given back before it, by whatever order the consumer's own
    /// threads keep; numbers are never used twice, so an old answer never names a newer block at
    /// the same address.
    ///
    /// **The caller checks that the program may use the block.** One device serves every program of
    /// the consumer, and this finds the blocks of all of them, so an address a program made up can
    /// name another program's memory. The answer is the block's number, and no
    /// [`Buffer`](crate::Buffer), for that reason: look the number up in the asking program's own
    /// list, and bind only what stands there.
    ///
    /// **When to use it.** Where the program's list of buffers holds the one the address is in, bind
    /// that buffer's own [`Buffer`](crate::Buffer) with the offset: the binding then ends where the
    /// buffer does, and no lookup here is needed. This is for an address in no single buffer: in a
    /// heap's memory, across several buffers, or in none the consumer has a record of. Bind it
    /// through one `Buffer` over the whole block, kept beside the block: the binding then reaches
    /// to the block's end, as Metal gives no length with an address. A Managed buffer's
    /// [`gpu_address`](crate::Buffer::gpu_address) on a device that keeps a device copy
    /// ([`Device::has_unified_memory`](crate::Device::has_unified_memory) false) is the copy's,
    /// whose block is found as any other; but its copies follow the `Buffer`, so bind that one.
    ///
    /// Cost: no lock and no locked instruction, and a few instructions where the address is in the
    /// block the last one was in; otherwise a binary search of the blocks. The first call after a
    /// block was taken or given back takes one lock and puts the device's list in order, which costs
    /// by how many blocks there are; taking a block does not.
    #[inline]
    pub fn find(&mut self, address: u64) -> Option<BlockAddress> {
        if self.table.changes.load(Ordering::Acquire) != self.changes {
            self.renew();
        }
        match self.last.place(address) {
            Some(place) => Some(place),
            None => self.search(address),
        }
    }

    fn search(&mut self, address: u64) -> Option<BlockAddress> {
        let next = self.spans.partition_point(|span| span.start <= address);
        let span = self.spans[..next].last()?;
        let place = span.place(address)?;
        self.last = *span;
        Some(place)
    }

    /// Takes the table's ranges as they are now.
    #[cold]
    fn renew(&mut self) {
        let mut spans = lock(&self.table.spans);
        if spans.shared.is_none() {
            spans.sort();
        }
        let Spans { all, shared, .. } = &mut *spans;
        self.spans = Arc::clone(shared.get_or_insert_with(|| Arc::from(all.as_slice())));
        self.changes = self.table.changes.load(Ordering::Relaxed);
        self.last = Span::EMPTY;
        #[cfg(test)]
        {
            self.copies += 1;
        }
    }
}

impl std::fmt::Debug for BlockAddresses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockAddresses")
            .field("blocks", &self.spans.len())
            .finish_non_exhaustive()
    }
}

impl Device {
    /// No Metal counterpart: a reader that finds the block a GPU address lies in
    /// ([`BlockAddresses::find`]), for a program that binds by address, as Metal 4's argument
    /// tables do. Take one for each thread that encodes, and keep it: a new one copies nothing that
    /// a kept one would not, but takes the lock.
    pub fn block_addresses(&self) -> BlockAddresses {
        self.core().addresses.reader()
    }
}
