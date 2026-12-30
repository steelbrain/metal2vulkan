//! What a command buffer keeps of the objects its encoders use: each buffer, texture, sampler
//! state and pipeline state once, as Metal's command buffer retains each object once, each
//! kernel variant past its kernel's cells that it dispatches (`crate::pipeline::Listed`), each
//! attachment view its passes render through (`crate::texture::AttachmentView`), what they begin
//! through (`crate::render_pass::BegunHeld`) and each heap's block they use, until the
//! command buffer retires; and what of memory another API shares each of its segments uses,
//! noted for its commit's hand-over lists (`crate::handed::Noted`), with no count. The first use
//! of an object in a recording takes its one reference, of the object alone ([`Handle::Kept`]): nothing a command buffer keeps counts as a
//! handle of the device, so the consumer's last handle is the device's last whatever work is in
//! flight.
//! Every later use, and every binding slot an encoder fills with it, borrows the object alone
//! ([`Lent`]), one word as the list keeps it, and changes no count. The lists and their address
//! sets keep their capacity from one recording of a queue to the next, up to [`KEPT_BOUND`]
//! objects each, so a recording past the first allocates for its objects only where it uses more
//! than any before it did, or more than the bound. They live in the command buffer's record
//! (`crate::command::Gpu`), one allocation that moves whole between the queue and its command
//! buffers, so a command buffer allocates and frees none of it.

use crate::buffer::Buffer;
use crate::command_states::Running;
use crate::encoder::Parameters;
use crate::fault::{BoundState, Held, HeldPipeline};
use crate::handed::Noted;
use crate::joined::Ranges;
use crate::memory::Block;
use crate::pass::Pass;
use crate::pipeline::{Compiled, ComputePipelineState, Listed};
use crate::render::RenderPipelineState;
use crate::render_encoder::DrawLists;
use crate::render_pass::BegunHeld;
use crate::sampler::SamplerState;
use crate::tables::ArgumentTables;
use crate::texture::{AttachmentView, Texture};
use std::hash::Hasher;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// A handle to a shared object: its `Arc`, and, where the object is one that holds its device
/// for the consumer (a buffer, a texture, a sampler state), a handle of the device beside it.
pub(crate) trait Handle {
    /// The object alone, which holds no handle of the device: what a command buffer keeps of
    /// it, and what an encoder borrows.
    type Kept: Clone + Uncount;

    /// The object, as the handle holds it.
    fn object(&self) -> &Self::Kept;

    /// `object`'s address: its `Arc`'s pointer, the same for every handle to it, and no other
    /// object's while it lives.
    fn address_of(object: &Self::Kept) -> usize;

    /// Where `object` notes the list that keeps it; `None` for a kind that notes none.
    fn kept_by(_object: &Self::Kept) -> Option<&KeptBy> {
        None
    }

    /// The object's address ([`address_of`](Self::address_of)).
    fn address(&self) -> usize {
        Self::address_of(self.object())
    }
}

/// The recording of the list that kept an object last ([`Kept`]), as the object notes it: a list
/// that finds its own there keeps the object, and looks it up nowhere. Any other number says
/// nothing: another recording may have kept the object since. An object of a kind that notes its
/// list is kept by one list a recording.
#[derive(Default)]
pub(crate) struct KeptBy(AtomicU64);

/// The number a list numbers its next [`RECORDINGS`] recordings from. Never one a list had before,
/// as an object may note it still: a program that takes a million of these a second reaches the
/// last after 570 years.
static NEXT_RECORDING: AtomicU64 = AtomicU64::new(RECORDINGS);

/// The recordings a list numbers before it takes more: it takes the first of them with the one
/// atomic add of all of them.
const RECORDINGS: u64 = 1 << 10;

/// The number of a list's first recording, past every list's so far.
fn first_recording() -> u64 {
    NEXT_RECORDING.fetch_add(RECORDINGS, Relaxed)
}

/// What a thing of the runtime's own notes of the list that keeps it.
pub(crate) trait Noting {
    fn kept_by(&self) -> Option<&KeptBy> {
        None
    }
}

impl Noting for Listed {}
impl Noting for Compiled {}
impl Noting for BegunHeld {}
/// Two lists of a recording may keep one.
impl Noting for Block {}

/// A thing of the runtime's own that is no object of the consumer's: its `Arc` alone.
impl<T: Noting> Handle for Arc<T> {
    type Kept = Arc<T>;

    fn object(&self) -> &Arc<T> {
        self
    }

    fn address_of(object: &Arc<T>) -> usize {
        Arc::as_ptr(object) as usize
    }

    fn kept_by(object: &Arc<T>) -> Option<&KeptBy> {
        object.kept_by()
    }
}

/// An object borrowed from what a recording keeps: the object alone, as the list keeps it
/// ([`Handle::Kept`]), which this copy neither retains nor releases. A command buffer keeps the
/// object until it retires, and an encoder's tables, which hold its borrows, end with the encoder,
/// before its command buffer can commit.
pub(crate) struct Lent<T: Handle>(ManuallyDrop<T::Kept>);

impl<T: Handle> Lent<T> {
    /// A borrow of `object`.
    ///
    /// # Safety
    ///
    /// The recording the borrow is used in keeps the object until after the borrow's last use.
    unsafe fn of(object: &T::Kept) -> Lent<T> {
        // SAFETY: the caller keeps the object alive past the borrow's last use.
        Lent(unsafe { object.uncounted() })
    }

    /// The object's address ([`Handle::address_of`]).
    pub(crate) fn address(&self) -> usize {
        T::address_of(&self.0)
    }
}

impl<T: Handle> Deref for Lent<T> {
    type Target = T::Kept;

    fn deref(&self) -> &T::Kept {
        &self.0
    }
}

impl<T: Handle> Clone for Lent<T> {
    fn clone(&self) -> Lent<T> {
        // SAFETY: the same object as `self`, which the recording keeps as long.
        Lent(unsafe { self.0.uncounted() })
    }
}

/// An object of which a copy that takes no count can be made: an `Arc`, or a state that is one.
pub(crate) trait Uncount: Sized {
    /// Another copy of the object, made of the same pointer, that took no count: dropping it
    /// would give back what it never took, so it is never dropped.
    ///
    /// # Safety
    ///
    /// The object lives past the copy's last use.
    unsafe fn uncounted(&self) -> ManuallyDrop<Self>;
}

impl<T> Uncount for Arc<T> {
    unsafe fn uncounted(&self) -> ManuallyDrop<Arc<T>> {
        // SAFETY: the pointer is a live `Arc`'s; the copy is never dropped, and the caller keeps
        // the allocation alive past its last use.
        ManuallyDrop::new(unsafe { Arc::from_raw(Arc::as_ptr(self)) })
    }
}

/// An `Arc` borrowed from an owner that outlives every use of it: the same allocation, which this
/// copy neither retains nor releases, so taking it executes no locked instruction.
pub(crate) struct Uncounted<T>(ManuallyDrop<Arc<T>>);

impl<T> Uncounted<T> {
    /// A borrow of `arc`.
    ///
    /// # Safety
    ///
    /// `arc`'s allocation lives past the borrow's last use.
    pub(crate) unsafe fn of(arc: &Arc<T>) -> Uncounted<T> {
        // SAFETY: the pointer is a live `Arc`'s; the copy is never dropped, so it gives back no
        // count it did not take, and the caller keeps the allocation alive past its last use.
        Uncounted(ManuallyDrop::new(unsafe {
            Arc::from_raw(Arc::as_ptr(arc))
        }))
    }
}

impl<T> Deref for Uncounted<T> {
    type Target = Arc<T>;

    fn deref(&self) -> &Arc<T> {
        &self.0
    }
}

/// The most objects a list of one kind keeps room for past its recording: at the command
/// buffer's retirement a list that grew past it is freed, with its address set, so a rare large
/// recording costs its allocations once and leaves no memory kept. One bound for every kind: past
/// the 99th percentile of the distinct objects of each kind per command buffer in two recorded
/// game streams (at most 128, of textures), and a cap on memory, not a fit to them: a smaller
/// bound for one kind would make every recording that used one more object of it allocate again.
///
/// At most, then, a queue keeps in each record of a retired command buffer (`crate::command::Gpu`)
/// eleven lists at the bound, each 128 handles (1 KiB) and an address set of 256 places (2 KiB),
/// the set of blocks written ([`ByKind::wrote_blocks`]) of 256 places (2 KiB) and the notes of
/// memory another API shares ([`ByKind::handed`]), 128 of 24 bytes (3 KiB), and the bytes a
/// segment's commands reach ([`ByKind::ranges`]), 384 of 32 bytes (12 KiB): 50 KiB; however many
/// encoders it had, one's argument tables ([`ByKind::tables`], at most 12 KiB), dispatch parameters
/// ([`ByKind::parameters`], at most 14 KiB: the fields of every slot, twice for the lists' growth),
/// vertex buffers and push bytes ([`ByKind::draw_lists`], at most 2 KiB) and checked pass with its
/// lists' room ([`ByKind::pass`], at most 8 KiB); and the record's own lists
/// (`crate::command::Gpu::clear`, at most 10 KiB): 96 KiB, so 6 MiB for the 64 records a queue
/// keeps at most (`crate::queue`).
pub(crate) const KEPT_BOUND: usize = 128;

/// A set of numbers other than 0, addresses of objects or numbers of blocks, asked at every binding
/// for one it mostly holds: a power of two of places, at most half of them taken, each number at the
/// first place not taken from the one its hash picks.
#[derive(Default)]
pub(crate) struct Numbers {
    places: Vec<u64>,
    len: usize,
    /// The places of the last recording's set past [`KEPT_BOUND`] numbers, which was freed: where
    /// this one passes the bound too it takes as many at once, and not twice its own again and
    /// again, each time with every number moved.
    had: usize,
}

impl Numbers {
    /// The fewest places of a set that holds a number.
    const LEAST: usize = 32;

    /// The place `number`'s hash picks of `places`, whose upper half's bits depend on more of the
    /// number than the low bits an allocation's alignment leaves zero; past the end where there
    /// are none.
    #[inline]
    fn first(places: &[u64], number: u64) -> usize {
        let mixed = number.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((mixed >> 32) ^ (mixed >> 47)) as usize & places.len().wrapping_sub(1)
    }

    /// Where `number` is among `places`, or the place it takes; `places` has one not taken.
    fn find(places: &[u64], number: u64) -> usize {
        let mut at = Self::first(places, number);
        while places[at] != 0 && places[at] != number {
            at = (at + 1) & (places.len() - 1);
        }
        at
    }

    /// Adds `number`: whether the set did not hold it.
    #[inline]
    pub(crate) fn insert(&mut self, number: u64) -> bool {
        debug_assert_ne!(number, 0, "no address and no block's number");
        self.places.get(Self::first(&self.places, number)) != Some(&number) && self.add(number)
    }

    /// [`insert`](Self::insert) of a number that is not at the place its hash picks.
    fn add(&mut self, number: u64) -> bool {
        if !self.places.is_empty() {
            let at = Self::find(&self.places, number);
            if self.places[at] == number {
                return false;
            }
            if 2 * (self.len + 1) <= self.places.len() {
                self.places[at] = number;
                self.len += 1;
                return true;
            }
        }
        self.grow();
        let at = Self::find(&self.places, number);
        self.places[at] = number;
        self.len += 1;
        true
    }

    /// Takes twice the places, or as many as the last set past the bound had, and moves each number
    /// to its new one.
    #[cold]
    fn grow(&mut self) {
        let twice = (2 * self.places.len()).max(Self::LEAST);
        let room = match twice > 2 * KEPT_BOUND {
            true => twice.max(self.had),
            false => twice,
        };
        let mut places = vec![0; room];
        for &held in self.places.iter().filter(|&&held| held != 0) {
            let at = Self::find(&places, held);
            places[at] = held;
        }
        self.places = places;
    }

    /// Whether the set holds `number`.
    pub(crate) fn contains(&self, number: u64) -> bool {
        !self.places.is_empty() && self.places[Self::find(&self.places, number)] == number
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The numbers the set has room for.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.places.len() / 2
    }

    /// Takes every number out. The room is kept for up to [`KEPT_BOUND`] numbers and freed past
    /// them.
    pub(crate) fn clear(&mut self) {
        if self.places.len() > 2 * KEPT_BOUND {
            // What these numbers needed, which may be less than the set had.
            self.had = (2 * self.len).next_power_of_two();
            self.places = Vec::new();
            self.len = 0;
        } else if self.len != 0 {
            self.places.fill(0);
            self.len = 0;
        }
    }
}

/// Empties `list`, keeping its room for the next recording up to `bound` items.
pub(crate) fn empty<T>(list: &mut Vec<T>, bound: usize) {
    list.clear();
    if list.capacity() > bound {
        list.shrink_to_fit();
    }
}

/// How a list kept an object before it was asked to ([`Kept::hold_asked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Before {
    /// It did, and the object notes it.
    Noted,
    /// It did, and the object does not: another recording has kept it since, or this one held it
    /// apart ([`Kept::hold_apart`]).
    Kept,
    /// It did not.
    Not,
}

/// The objects of one kind a recording keeps, each once, in the order first used.
pub(crate) struct Kept<T: Handle> {
    list: Vec<T::Kept>,
    addresses: Numbers,
    /// The number of this recording, which the objects kept in it note ([`KeptBy`]).
    recording: u64,
}

impl<T: Handle> Default for Kept<T> {
    fn default() -> Kept<T> {
        Kept {
            list: Vec::new(),
            addresses: Numbers::default(),
            recording: first_recording(),
        }
    }
}

impl<T: Handle> Kept<T> {
    /// Keeps `object` where it is not kept yet, taking its one reference, and lends it.
    ///
    /// # Safety
    ///
    /// The borrow is used only while this list keeps its objects, before it is cleared, and while
    /// the recording holds a handle of the object's device: before its commit.
    pub(crate) unsafe fn keep(&mut self, object: &T) -> Lent<T> {
        // SAFETY: the caller's contract.
        unsafe { self.keep_object(object.object()) }
    }

    /// [`keep`](Self::keep) of an object itself, which no handle of the consumer's need hold: a
    /// sampler state's variant (`crate::sampler`).
    ///
    /// # Safety
    ///
    /// As [`keep`](Self::keep).
    #[inline(always)]
    pub(crate) unsafe fn keep_object(&mut self, object: &T::Kept) -> Lent<T> {
        self.hold_object(object);
        // SAFETY: the list keeps the object now, until it is cleared, past which the caller uses
        // no borrow.
        unsafe { Lent::of(object) }
    }

    /// [`keep`](Self::keep), and how the list kept `object` before.
    ///
    /// # Safety
    ///
    /// As [`keep`](Self::keep).
    #[inline(always)]
    pub(crate) unsafe fn keep_asked(&mut self, object: &T::Kept) -> (Lent<T>, Before) {
        let before = self.hold_asked(object);
        // SAFETY: the list keeps the object now, until it is cleared, past which the caller uses
        // no borrow.
        (unsafe { Lent::of(object) }, before)
    }

    /// Keeps `object` where it is not kept yet: whether it was not.
    pub(crate) fn hold(&mut self, object: &T) -> bool {
        self.hold_object(object.object())
    }

    /// [`hold`](Self::hold) of an object itself.
    #[inline(always)]
    pub(crate) fn hold_object(&mut self, object: &T::Kept) -> bool {
        self.hold_asked(object) == Before::Not
    }

    /// [`hold_object`](Self::hold_object), and how the list kept the object before.
    #[inline(always)]
    pub(crate) fn hold_asked(&mut self, object: &T::Kept) -> Before {
        // Relaxed: this list alone writes the number of its recording, behind keeping the object,
        // so whoever reads that number here reads what this recording did, on this thread or on one
        // that handed the recording over. Another list's write, at any moment and in any order,
        // leaves another number, which asks the set.
        match T::kept_by(object) {
            Some(by) if by.0.load(Relaxed) == self.recording => Before::Noted,
            _ => match self.hold_unnoted(object) {
                true => Before::Not,
                false => Before::Kept,
            },
        }
    }

    /// [`hold_object`](Self::hold_object) of an object that is not to note it: whoever keeps it
    /// again is told [`Before::Kept`], never [`Before::Noted`], until [`note`](Self::note).
    pub(crate) fn hold_apart(&mut self, object: &T::Kept) -> bool {
        let first = self.addresses.insert(T::address_of(object) as u64);
        if first {
            self.list.push(object.clone());
        }
        first
    }

    /// `object`, which the list keeps, notes it from here on.
    pub(crate) fn note(&self, object: &T::Kept) {
        if let Some(by) = T::kept_by(object) {
            by.0.store(self.recording, Relaxed);
        }
    }

    /// [`hold_object`](Self::hold_object) of an object that does not note this recording: one it
    /// does not keep, or one another recording kept since.
    #[inline(never)]
    fn hold_unnoted(&mut self, object: &T::Kept) -> bool {
        let first = self.hold_apart(object);
        if first {
            self.note(object);
        }
        first
    }

    /// The objects kept, in the order first used.
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, T::Kept> {
        self.list.iter()
    }

    /// How many objects are kept.
    pub(crate) fn len(&self) -> usize {
        self.list.len()
    }

    /// Makes the recording the last of those the list has numbers for: its clear takes more.
    #[cfg(test)]
    pub(crate) fn last_number(&mut self) {
        self.recording |= RECORDINGS - 1;
    }

    /// The objects the list has room for.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.list.capacity()
    }

    /// Releases every object. A list with room for more than [`KEPT_BOUND`] is freed, with its
    /// address set; one within it keeps its room and its set's for the next recording.
    pub(crate) fn clear(&mut self) {
        empty(&mut self.list, KEPT_BOUND);
        self.addresses.clear();
        self.recording += 1;
        if self.recording.is_multiple_of(RECORDINGS) {
            self.recording = first_recording();
        }
    }
}

/// An allocation an encoder holds from its making to its end, where it goes back to the lists its
/// command buffer keeps for the next encoder ([`ByKind::tables`], [`ByKind::parameters`],
/// [`ByKind::pass`]).
pub(crate) struct Loan<T>(ManuallyDrop<Box<T>>);

impl<T> Loan<T> {
    pub(crate) fn new(held: Box<T>) -> Loan<T> {
        Loan(ManuallyDrop::new(held))
    }

    /// The allocation, given back.
    ///
    /// # Safety
    ///
    /// Called at most once, and nothing uses the loan after it.
    pub(crate) unsafe fn give_back(&mut self) -> Box<T> {
        // SAFETY: the caller's contract.
        unsafe { ManuallyDrop::take(&mut self.0) }
    }
}

impl<T> Deref for Loan<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for Loan<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// The lists of each kind a recording keeps.
#[derive(Default)]
pub(crate) struct ByKind {
    pub(crate) buffers: Kept<Buffer>,
    pub(crate) textures: Kept<Texture>,
    pub(crate) samplers: Kept<SamplerState>,
    pub(crate) pipelines: Kept<ComputePipelineState>,
    pub(crate) render_pipelines: Kept<RenderPipelineState>,
    pub(crate) variants: Kept<Arc<Listed>>,
    /// The variants of kernels the recording dispatched, of which a state keeps only its last
    /// two.
    pub(crate) contents: Kept<Arc<Compiled>>,
    /// The attachment views the recording's passes rendered through: a texture evicts only a
    /// view no list holds.
    pub(crate) attachment_views: Kept<Arc<AttachmentView>>,
    /// Each heap's block the commands use (`useHeap:`): a block released meanwhile is reused only
    /// after the command buffer retires.
    pub(crate) blocks: Kept<Arc<Block>>,
    /// Each block declared read (`CommandBuffer::declare_read_block`): reached, and not written
    /// (`crate::coherence`).
    pub(crate) read_blocks: Kept<Arc<Block>>,
    /// The render pass objects and framebuffers the recording's passes began through, on a device
    /// without the attachment feedback loop (`crate::render_pass`).
    pub(crate) render_passes: Kept<Arc<BegunHeld>>,
    /// The address of each Managed buffer with a device copy the recording's encoders named, as
    /// [`Handle::address_of`] gives it: one entry at the first keep of each buffer of `buffers`
    /// that is one, and of each texture of `textures` over one (`crate::command`), so at most
    /// the buffers and textures kept. What its commit looks up among the ranges named
    /// (`crate::capture::Names`): only such a buffer can have a range named.
    pub(crate) managed: Vec<usize>,
    /// The numbers of the blocks of the Shared memory the recording's commands write as they name
    /// it, each once, on every device: what `CommandBuffer::wrote_block` answers
    /// (`crate::command`). A set, so a write costs one lookup however many blocks the recording
    /// wrote; past [`KEPT_BOUND`] blocks it is freed at the command buffer's retirement, as a list
    /// past the bound is.
    pub(crate) wrote_blocks: Numbers,
    /// What of memory another API shares the recording's encoder calls noted for their segments'
    /// hand-overs (`crate::handed::Noted`), each with its segment's index, each resource once a
    /// segment, in the order noted: pointers that take no count, to resources the recording keeps
    /// through what holds them, which its commit lists in each segment's hand-over and clears
    /// (`crate::command`). Past [`KEPT_BOUND`] it is freed at the command buffer's retirement, as
    /// a list past the bound is.
    pub(crate) handed: Vec<(Noted, usize)>,
    /// From its first execution, copy or function's encoding of indirect commands on: what tells
    /// their buffer that the recording has not retired (`crate::command_states`).
    pub(crate) running: Option<Arc<Running>>,
    /// The bytes of buffers the current segment's commands reach (`crate::joined`).
    pub(crate) ranges: Ranges,
    /// The argument tables the recording's compute and render encoders took in turn, binding
    /// nothing while they lie here; `None` before the first and while one holds them.
    pub(crate) tables: Option<ArgumentTables>,
    /// The parameters the dispatches of the recording's compute encoders filled in turn, whose room
    /// the next encoder's take, likewise.
    pub(crate) parameters: Option<Box<Parameters>>,
    /// The room the draws of the recording's render encoders in turn took for their vertex buffers
    /// and push bytes, likewise.
    pub(crate) draw_lists: Option<DrawLists>,
    /// The checked pass of the recording's render encoders in turn, likewise: it holds nothing
    /// while it lies here.
    pub(crate) pass: Option<Box<Pass>>,
}

impl ByKind {
    /// How many it keeps of each kind a draw may keep.
    #[cfg(m2v_draws_checked)]
    pub(crate) fn counts(&self) -> [usize; 11] {
        [
            self.buffers.list.len(),
            self.textures.list.len(),
            self.samplers.list.len(),
            self.render_pipelines.list.len(),
            self.variants.list.len(),
            self.attachment_views.list.len(),
            self.blocks.list.len(),
            self.read_blocks.list.len(),
            self.managed.len(),
            self.wrote_blocks.len,
            self.handed.len(),
        ]
    }

    /// The pipeline states the recording set, in the order first set, render states first, then
    /// the variants its dispatches ran, each with the driver calls that made its pipelines: what
    /// a loss names of a command buffer in flight.
    pub(crate) fn held_pipelines(&self) -> Vec<HeldPipeline> {
        let held = |state, (functions, kernel, creations): Held| HeldPipeline {
            state,
            functions,
            kernel,
            creations,
        };
        let render = (self.render_pipelines.iter()).map(|state| {
            let bound = BoundState::Render(state.inner.tag.load(Relaxed));
            held(Some(bound), state.inner.compiled.held())
        });
        let compute = (self.pipelines.iter()).map(|state| {
            let bound = BoundState::Compute(state.inner.tag.load(Relaxed));
            held(Some(bound), state.inner.compiled.held())
        });
        let variants = (self.contents.iter()).map(|content| held(None, content.held()));
        render.chain(compute).chain(variants).collect()
    }

    /// Releases every object, keeping each list's capacity, within [`KEPT_BOUND`], for the next
    /// recording.
    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.read_blocks.clear();
        self.render_passes.clear();
        // Before the textures: a texture whose last hold is that list's frees its views as it drops.
        self.attachment_views.clear();
        self.buffers.clear();
        self.textures.clear();
        self.samplers.clear();
        self.pipelines.clear();
        self.render_pipelines.clear();
        self.variants.clear();
        self.contents.clear();
        empty(&mut self.managed, KEPT_BOUND);
        self.wrote_blocks.clear();
        empty(&mut self.handed, KEPT_BOUND);
        self.running = None;
        self.ranges.retire();
    }
}

/// Hashes an object's address, or a key of integers (a block's number): each
/// integer's bits mixed into the hash so that its low bits, which an allocation's alignment
/// leaves zero and which pick a set's bucket, depend on every bit of every integer.
#[derive(Default)]
pub(crate) struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8 | u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }

    fn write_u64(&mut self, word: u64) {
        let mixed = (self.0.rotate_left(26) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 29);
    }

    fn write_usize(&mut self, address: usize) {
        self.write_u64(address as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}
