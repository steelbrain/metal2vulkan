//! The hazard sets of a command buffer's compute encoders: the resources read and the resources
//! written since the last barrier, by resource. A heap's resources take one id there, the heap's
//! ([`HeapId`]), as resources of one heap may share bytes, and two of them conflict where the bytes
//! they are placed at meet ([`Hazards::meets`]). The sets are a
//! table indexed by resource id with a generation counter, so starting them again costs one
//! increment. They carry across the encoders of a command buffer until a barrier, so a write after
//! an encoder that only read still finds the read.

use crate::alias::Places;
use crate::device::Core;
use crate::memory::BlockId;
use crate::texture::HeapRange;
use metal2vulkan::metal::BindingAccess;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// How a dispatch uses a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Access {
    Read,
    Write,
    ReadWrite,
}

impl Access {
    pub(crate) fn writes(self) -> bool {
        matches!(self, Access::Write | Access::ReadWrite)
    }

    pub(crate) fn reads(self) -> bool {
        matches!(self, Access::Read | Access::ReadWrite)
    }

    /// Metal's name of it: `MTLBindingAccess`.
    pub(crate) fn binding(self) -> BindingAccess {
        match self {
            Access::Read => BindingAccess::ReadOnly,
            Access::Write => BindingAccess::WriteOnly,
            Access::ReadWrite => BindingAccess::ReadWrite,
        }
    }
}

/// The own id [`Accesses::each`](crate::encoder::Accesses::each) gives with the id of an older
/// buffer whose bytes the buffer reached lies over: no resource's id.
pub(crate) const OVER: u32 = u32::MAX;

/// What an access depends on in the sets ([`Hazards::dependency`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dependency {
    /// A write of the resource: the access reads or writes what was written.
    Write,
    /// Only a read of it: the access writes what was read.
    Read,
}

/// The bytes one access marked of a resource that takes a shared id.
struct Marks {
    id: u32,
    written: bool,
    start: u64,
    end: u64,
}

/// The most accesses the sets keep the bytes of ([`Hazards::mark_bytes`]): one past them may be of
/// any bytes.
pub(crate) const SPANS: usize = 32;

/// The sets.
pub(crate) struct Hazards {
    /// Per resource id, the generations it was last read and last written in; a mark of an older
    /// generation is in neither set.
    marks: Vec<[u32; 2]>,
    /// The same marks of the accesses made of a resource's bytes through the buffers over them that
    /// a dispatch used later ([`Ids::first_use`]), by the id that resource has in `marks`: its own
    /// uses depend on them, and two such buffers that share no byte stay apart.
    over: Vec<[u32; 2]>,
    /// The generation `over` was last marked in: of an older one, it holds nothing.
    overlaid: u32,
    /// The bytes of the marks of resources that take a shared id in `marks` (a heap's,
    /// [`HeapId`]), of the generation `spanned`, at most [`SPANS`], a mark within an earlier one
    /// left out; of an older generation, none. A conflict through a shared id stands where the
    /// bytes meet, and a resource's own always do.
    spans: Vec<Marks>,
    /// A mark of `spanned` found no room in `spans`.
    overflowed: bool,
    spanned: u32,
    /// The current generation, from 1.
    generation: u32,
    /// The first generation whose writes no barrier since has ordered before indirect argument
    /// reads: one between dispatches reaches those only where the dispatch after it is indirect,
    /// so a write outlives in this the barriers that end its generation.
    arguments_from: u32,
    /// Since the last barrier that reached indirect argument reads: something was written through
    /// an address outside every resource, or the generations started over, so any buffer may hold
    /// arguments written since; or a barrier owed to everything written was recorded without
    /// reaching them ([`paid`](Self::paid)).
    arguments_wild: bool,
    /// Something was written before a barrier recorded since the last one that reached indirect
    /// argument reads.
    arguments_behind: bool,
    /// Since the last barrier: something was written, through a resource or through an address
    /// outside every resource.
    wrote: bool,
    /// Since the last barrier: something was read or written.
    touched: bool,
    /// Since the last barrier: something was read through an address outside every resource,
    /// which may have been any resource a later write reaches.
    read_wild: bool,
    /// The calls that changed the sets, a mark's or a barrier's: while it stays the same, so do
    /// they ([`Marked`]).
    changes: u64,
}

/// The sets as one dispatch's marks left them: while they are unchanged since, its next run with
/// the same accesses finds them already marked, and its dependencies without a walk of them
/// (`crate::encoder`'s `dispatch_hazards`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Marked {
    /// [`Hazards::changes`] after the marks.
    changes: u64,
    /// The sets hold the dispatch's marks alone: they were empty before them.
    alone: bool,
    /// The dispatch writes a resource it names by an id of its own, so what it marked, it depends
    /// on.
    pub(crate) writes: bool,
    /// The same of a resource that takes a shared id.
    pub(crate) shares: bool,
    /// It writes: a resource it names, or through an address outside every resource.
    pub(crate) wrote: bool,
}

impl Marked {
    /// Whether `hazards` are as the dispatch's marks left them.
    pub(crate) fn holds(&self, hazards: &Hazards) -> bool {
        self.changes == hazards.changes
    }

    /// Whether the sets held its marks alone, so that a barrier and the same marks after it leave
    /// them as they are.
    pub(crate) fn alone(&self) -> bool {
        self.alone
    }
}

impl Default for Hazards {
    fn default() -> Hazards {
        Hazards {
            marks: Vec::new(),
            over: Vec::new(),
            overlaid: 0,
            spans: Vec::new(),
            overflowed: false,
            spanned: 0,
            generation: 1,
            arguments_from: 1,
            arguments_wild: false,
            arguments_behind: false,
            wrote: false,
            touched: false,
            read_wild: false,
            changes: 0,
        }
    }
}

impl Hazards {
    /// Empty sets one barrier from their generations starting over, for `tests::hazard`.
    #[cfg(test)]
    pub(crate) fn at_last_generation() -> Hazards {
        Hazards {
            generation: u32::MAX,
            ..Hazards::default()
        }
    }

    /// What `access` of resource `id` depends on in the sets, where it conflicts with them: it
    /// reads or writes a resource in the written set (`Write`), or writes one in the read set
    /// alone (`Read`).
    pub(crate) fn dependency(&self, id: u32, access: Access) -> Option<Dependency> {
        depends(&self.marks, self.generation, id, access)
    }

    /// [`dependency`](Self::dependency) on what was done to the resource's bytes through a buffer
    /// over them that a dispatch used later ([`mark_over`](Self::mark_over)).
    pub(crate) fn over_dependency(&self, id: u32, access: Access) -> Option<Dependency> {
        depends(&self.over, self.generation, id, access)
    }

    /// Adds `access` of resource `id` to the sets.
    pub(crate) fn mark(&mut self, id: u32, access: Access) {
        self.changes += 1;
        set(&mut self.marks, self.generation, id, access);
        if access.writes() {
            self.wrote = true;
        }
        self.touched = true;
    }

    /// Adds `access`, made through a buffer over its bytes, of the older resource `id`, beside the
    /// buffer's own [`mark`](Self::mark).
    pub(crate) fn mark_over(&mut self, id: u32, access: Access) {
        self.changes += 1;
        self.overlaid = self.generation;
        set(&mut self.over, self.generation, id, access);
    }

    /// Whether [`over_dependency`](Self::over_dependency) can find anything.
    pub(crate) fn overlaid(&self) -> bool {
        self.overlaid == self.generation
    }

    /// Adds the bytes `[start, end)` of an access of a resource that takes the shared id `id`, in
    /// the memory the id's resources share; `None` where they are not known, which are any.
    pub(crate) fn mark_bytes(&mut self, id: u32, bytes: Option<[u64; 2]>, access: Access) {
        if self.spanned != self.generation {
            self.spanned = self.generation;
            self.spans.clear();
            self.overflowed = false;
        }
        let [start, end] = bytes.unwrap_or(ANY);
        let written = access.writes();
        let held = (self.spans.iter()).any(|marks| {
            marks.id == id
                && (marks.written || !written)
                && marks.start <= start
                && end <= marks.end
        });
        if held {
            return;
        }
        if self.spans.len() == SPANS {
            self.overflowed = true;
            return;
        }
        self.spans.push(Marks {
            id,
            written,
            start,
            end,
        });
    }

    /// Whether `access` of `bytes` of a resource that takes the shared id `id` conflicts with a
    /// mark of that id whose bytes meet them ([`mark_bytes`](Self::mark_bytes)): bytes not known
    /// meet any, and so do marks that found no room.
    pub(crate) fn meets(&self, id: u32, bytes: Option<[u64; 2]>, access: Access) -> bool {
        let [start, end] = bytes.unwrap_or(ANY);
        self.spanned == self.generation
            && (self.overflowed
                || (self.spans.iter()).any(|marks| {
                    marks.id == id
                        && (marks.written || access.writes())
                        && marks.start < end
                        && start < marks.end
                }))
    }

    /// A write through an address outside every resource.
    pub(crate) fn mark_wild_write(&mut self) {
        self.changes += 1;
        self.arguments_wild = true;
        self.wrote = true;
        self.touched = true;
    }

    /// A read through an address outside every resource: no resource to mark, but it was touched,
    /// and any later write may be of what it read.
    pub(crate) fn mark_wild_read(&mut self) {
        self.changes += 1;
        self.touched = true;
        self.read_wild = true;
    }

    /// Whether an indirect dispatch's arguments in resource `id`, which lies over the buffers
    /// `older`, may hold a write that no barrier since has ordered before their read.
    pub(crate) fn arguments_unordered(&self, id: u32, older: &[u32]) -> bool {
        let written = |marks: &[[u32; 2]], id: u32| {
            (marks.get(id as usize)).is_some_and(|&[_, written]| written >= self.arguments_from)
        };
        self.arguments_wild
            || written(&self.marks, id)
            || written(&self.over, id)
            || older.iter().any(|&id| written(&self.marks, id))
    }

    /// Whether memory no resource names, which only addresses reach, may hold a write that no
    /// barrier since has ordered before indirect argument reads.
    pub(crate) fn unnamed_arguments_unordered(&self) -> bool {
        self.arguments_wild || self.arguments_behind || self.wrote
    }

    /// Whether anything was written since the last barrier.
    pub(crate) fn wrote(&self) -> bool {
        self.wrote
    }

    /// Whether anything was read or written since the last barrier.
    pub(crate) fn touched(&self) -> bool {
        self.touched
    }

    /// Whether anything was read through an address outside every resource since the last
    /// barrier.
    pub(crate) fn read_wild(&self) -> bool {
        self.read_wild
    }

    /// The sets as they are now, right after the marks of a dispatch that writes a resource it
    /// names by an id of its own (`writes`) or by a shared one (`shares`) and `wrote` anything,
    /// `alone` where they were empty before those marks.
    pub(crate) fn marked(&self, alone: bool, [writes, shares]: [bool; 2], wrote: bool) -> Marked {
        Marked {
            changes: self.changes,
            alone,
            writes,
            shares,
            wrote,
        }
    }

    /// For the checks of an unoptimised build: whether the sets hold each access of `accesses`, by
    /// its id there ([`mark`](Self::mark)), and, where `alone`, no other resource.
    #[cfg(debug_assertions)]
    pub(crate) fn hold(
        &self,
        accesses: impl Iterator<Item = ([u32; 2], Access)>,
        alone: bool,
    ) -> bool {
        let marked = |marks: &[[u32; 2]], id: u32, access: Access| {
            marks.get(id as usize).is_some_and(|&[read, written]| {
                (!access.reads() || read == self.generation)
                    && (!access.writes() || written == self.generation)
            })
        };
        let mut ids = std::collections::HashSet::new();
        let each = accesses.fold(true, |held, ([tracked, own], access)| {
            if own == OVER {
                return held && marked(&self.over, tracked, access);
            }
            ids.insert(tracked);
            held && marked(&self.marks, tracked, access)
        });
        let now = |mark: &[u32; 2]| mark.contains(&self.generation);
        each && (!alone || self.marks.iter().filter(|mark| now(mark)).count() == ids.len())
    }

    /// For the device tests: whether the sets hold a table of marks.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn holds_table(&self) -> bool {
        self.marks.capacity() + self.over.capacity() > 0
    }

    /// Starts both sets again, at a barrier.
    pub(crate) fn clear(&mut self) {
        if self.generation == u32::MAX {
            self.marks.fill([0, 0]);
            self.over.fill([0, 0]);
            self.overlaid = 0;
            self.spanned = 0;
            self.generation = 0;
            self.arguments_from = 1;
            self.arguments_wild = true;
        }
        self.generation += 1;
        self.changes += 1;
        self.wrote = false;
        self.touched = false;
        self.read_wild = false;
    }

    /// [`clear`](Self::clear) at a barrier recorded just now, which ordered every write before
    /// indirect argument reads too where `arguments`.
    pub(crate) fn restart(&mut self, arguments: bool) {
        self.arguments_behind |= self.wrote;
        self.clear();
        if arguments {
            self.arguments_from = self.generation;
            self.arguments_wild = false;
            self.arguments_behind = false;
        }
    }

    /// A barrier owed to the commands after it, whatever they name (a memory barrier, an
    /// encoder's end), was paid by one that did not reach indirect argument reads, before the sets
    /// start again at it. It orders the bytes written, not the resources they were written
    /// through, and two blocks imported from one memory hold buffers that know nothing of each
    /// other: any buffer may hold arguments written since the last barrier that reached such reads.
    pub(crate) fn paid(&mut self) {
        self.arguments_wild |= self.wrote || self.arguments_behind;
    }
}

/// The bytes of a resource where they are not known.
const ANY: [u64; 2] = [0, u64::MAX];

/// What `access` of resource `id` depends on in `marks` at `generation`: a write of it, or a read
/// of it alone where the access writes.
fn depends(marks: &[[u32; 2]], generation: u32, id: u32, access: Access) -> Option<Dependency> {
    let &[read, written] = marks.get(id as usize)?;
    if written == generation {
        Some(Dependency::Write)
    } else if access.writes() && read == generation {
        Some(Dependency::Read)
    } else {
        None
    }
}

/// Marks `access` of resource `id` in `marks` at `generation`.
fn set(marks: &mut Vec<[u32; 2]>, generation: u32, id: u32, access: Access) {
    let index = id as usize;
    if index >= marks.len() {
        marks.resize(index + 1, [0, 0]);
    }
    let mark = &mut marks[index];
    if access.reads() {
        mark[0] = generation;
    }
    if access.writes() {
        mark[1] = generation;
    }
}

/// Resource ids: small and dense, so the sets' table stays short; an id is reused once its
/// resource is gone. A reused id can only add a barrier, never lose one.
pub(crate) struct Ids {
    state: std::sync::Mutex<IdState>,
    /// The bytes of the live buffers in no heap that a dispatch used ([`first_use`]), as shaders
    /// reach them, and those of each heap one used a buffer of: by block and first byte, their end
    /// and the id. Those of one map are disjoint, and each buffer is in the first map that holds
    /// none of its bytes, so there are as many maps as buffers lay over one another. Behind a lock
    /// of their own, which no making takes.
    ///
    /// [`first_use`]: Self::first_use
    used: Mutex<Vec<Used>>,
}

/// By block and first byte, a buffer's end and its id.
type Used = BTreeMap<(BlockId, u64), (u64, u32)>;

struct IdState {
    next: u32,
    free: Vec<u32>,
}

impl Ids {
    pub(crate) fn new() -> Ids {
        Ids {
            state: std::sync::Mutex::new(IdState {
                next: 0,
                free: Vec::new(),
            }),
            used: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn take(&self) -> u32 {
        let mut state = crate::device::lock(&self.state);
        match state.free.pop() {
            Some(id) => id,
            None => {
                state.next += 1;
                state.next - 1
            }
        }
    }

    pub(crate) fn give_back(&self, id: u32) {
        crate::device::lock(&self.state).free.push(id);
    }

    /// A dispatch uses buffer `id`, over the bytes from `start` to `end` of `block`, for the first
    /// time: the ids of the live buffers a dispatch used before it that any of those bytes belong
    /// to. An access through it depends on what was done through each of those, and theirs on what
    /// was done through it; two buffers that only share a third's bytes stay apart, whatever that
    /// one covers. A buffer no dispatch used is in no hazard sets, so of any two in them over one
    /// byte, the one used later has the other's id, whichever was made first. A heap stands here as
    /// one buffer of all its bytes, by its id: its buffers lie over each other by their placements.
    pub(crate) fn first_use(&self, id: u32, block: BlockId, start: u64, end: u64) -> Box<[u32]> {
        // One of no byte takes its place as one of a byte.
        let end = end.max(start.saturating_add(1));
        let mut used = crate::device::lock(&self.used);
        let mut before = Vec::new();
        let mut free = None;
        for (at, ranges) in used.iter().enumerate() {
            let found = before.len();
            let met = (ranges.range((block, 0)..(block, end)).rev())
                .take_while(|(_, &(its_end, _))| its_end > start);
            before.extend(met.map(|(_, &(_, id))| id));
            if before.len() == found {
                free = free.or(Some(at));
            }
        }
        let at = free.unwrap_or_else(|| {
            used.push(Used::new());
            used.len() - 1
        });
        used[at].insert((block, start), (end, id));
        before.into()
    }

    /// Buffer `id`, over `block`'s bytes from `start`, which a dispatch used, is gone: ahead of its
    /// id ([`give_back`](Self::give_back)). One used after it keeps the id, which can only add a
    /// barrier.
    pub(crate) fn last_use(&self, id: u32, block: BlockId, start: u64) {
        let mut used = crate::device::lock(&self.used);
        let of =
            |ranges: &&mut Used| (ranges.get(&(block, start))).is_some_and(|&(_, its)| its == id);
        if let Some(ranges) = used.iter_mut().find(of) {
            ranges.remove(&(block, start));
        }
    }
}

/// A heap's id in the hazard sets, which every resource placed in the heap takes there in place
/// of its own: Metal tracks a heap's resources as one ("tracking is done at the granularity of the
/// heap", `MTLHeap.h`'s `hazardTrackingMode`), so a write through any of them orders every later
/// use of any other, whether or not their bytes meet. An exported surface's planes in place take
/// one alike ([`HeapId::unit`]). Its id goes back once no resource holds it.
pub(crate) struct HeapId {
    core: Arc<Core>,
    id: u32,
    /// Its resources' live placements, whose bytes meeting link them (`crate::alias`).
    places: Mutex<Places>,
    /// The heap's block and its bytes there; `None` of an exported surface's id.
    bytes: Option<(BlockId, [u64; 2])>,
    /// From a dispatch's first use of a buffer of the heap: the ids of the buffers in no heap over
    /// any of its bytes that a dispatch had used ([`Ids::first_use`]).
    older: OnceLock<Box<[u32]>>,
}

impl HeapId {
    /// A new id that resources over one memory take as one: an exported surface's planes in
    /// place.
    pub(crate) fn unit(core: &Arc<Core>) -> Arc<HeapId> {
        HeapId::new(core, None)
    }

    fn new(core: &Arc<Core>, bytes: Option<(BlockId, [u64; 2])>) -> Arc<HeapId> {
        Arc::new(HeapId {
            core: Arc::clone(core),
            id: core.ids.take(),
            places: Mutex::new(Places::default()),
            bytes,
            older: OnceLock::new(),
        })
    }

    /// The block the heap lies in; `None` of an exported surface's id.
    pub(crate) fn block(&self) -> Option<BlockId> {
        self.bytes.map(|(block, _)| block)
    }

    /// The ids of the buffers in no heap over any of the heap's bytes that a dispatch used before
    /// it used a buffer of the heap, as it does now.
    pub(crate) fn older(&self) -> &[u32] {
        self.older.get_or_init(|| match self.bytes {
            Some((block, [start, end])) => self.core.ids.first_use(self.id, block, start, end),
            None => Box::default(),
        })
    }

    /// The id.
    pub(crate) fn get(&self) -> u32 {
        self.id
    }

    /// Its resources' placements.
    pub(crate) fn places(&self) -> &Mutex<Places> {
        &self.places
    }

    /// For an unoptimised build's checks: [`HeapIds::joins`] of its device.
    #[cfg(debug_assertions)]
    pub(crate) fn joins(&self) -> u64 {
        self.core.heap_ids.joins()
    }

    /// A placement of the heap began to take part (`gained`) or ceased to (`crate::alias`). The
    /// device's first to, while none does, begins a new look of its commands at the placements they
    /// use ([`HeapIds::look`]).
    pub(crate) fn linked(&self, gained: bool) {
        let looks = &self.core.heap_ids.looks;
        if !gained {
            looks.fetch_sub(1, Relaxed);
            return;
        }
        // Behind the placement's flag, which the caller raised.
        self.core.heap_ids.joins.fetch_add(1, Release);
        let mut old = looks.load(Relaxed);
        loop {
            let look = match old as u32 {
                0 => old.wrapping_add(1 << 32),
                _ => old,
            };
            match looks.compare_exchange_weak(old, look + 1, Relaxed, Relaxed) {
                Ok(_) => return,
                Err(now) => old = now,
            }
        }
    }

    /// A texture of the heap was placed unmoved (`gained`), or moved or was released unmoved
    /// (`crate::alias`).
    pub(crate) fn unmoved(&self, gained: bool) {
        let unmoved = &self.core.heap_ids.unmoved;
        match gained {
            true => unmoved.fetch_add(1, Relaxed),
            false => unmoved.fetch_sub(1, Relaxed),
        };
    }
}

impl Drop for HeapId {
    fn drop(&mut self) {
        if let (Some(_), Some((block, [start, _]))) = (self.older.get(), self.bytes) {
            self.core.ids.last_use(self.id, block, start);
        }
        self.core.ids.give_back(self.id);
    }
}

/// The heaps that hold a resource, by their block and their offset in it, each held weakly by
/// the device and strongly by its resources: the entries of heaps gone are dropped once there are
/// as many as there were entries at the last such pass, so the map stays within twice the live
/// heaps (and [`HEAP_IDS_PRUNE`]).
#[derive(Default)]
pub(crate) struct HeapIds {
    state: Mutex<HeapIdState>,
    /// The device's heap placements that take part (`crate::alias`), in the low half: while none
    /// does, a command's uses look at no placement. In the high half, how often the first began to
    /// while none did, which tells one look from another ([`look`](Self::look)). One word, so a
    /// thread that read a look finds that one or a later state.
    looks: AtomicU64,
    /// How often one began to take part ([`joins`](Self::joins)).
    joins: AtomicU64,
    /// The last number taken ([`number`](Self::number)).
    numbers: AtomicU64,
    /// The device's unmoved heap textures (`crate::alias`): while none is, a `useHeap:` looks at no
    /// heap.
    unmoved: AtomicUsize,
}

#[derive(Default)]
struct HeapIdState {
    heaps: HashMap<(BlockId, u64), Weak<HeapId>>,
    prune_at: usize,
}

/// The entries at which [`HeapIds`] first drops the gone heaps'.
const HEAP_IDS_PRUNE: usize = 64;

impl HeapIds {
    /// Whether a heap placement of the device takes part.
    pub(crate) fn any_linked(&self) -> bool {
        self.looks.load(Relaxed) as u32 != 0
    }

    /// The look the device's commands are in, which lasts while a heap placement takes part; `None`
    /// while none does. Where it is the same at two times, every command between the two looked at
    /// the placements it used.
    pub(crate) fn look(&self) -> Option<u32> {
        let looks = self.looks.load(Relaxed);
        (looks as u32 != 0).then_some((looks >> 32) as u32)
    }

    /// How often a heap placement of the device began to take part. A thread that reads a count
    /// finds each placement counted in it taking part, until it ceases to: so none did begin to
    /// between two reads of one count.
    pub(crate) fn joins(&self) -> u64 {
        self.joins.load(Acquire)
    }

    /// A number for commands that use heap placements, above every earlier one
    /// (`crate::command::Building::number`).
    pub(crate) fn number(&self) -> u64 {
        self.numbers.fetch_add(1, Relaxed) + 1
    }

    /// Whether a heap texture of the device is unmoved.
    pub(crate) fn any_unmoved(&self) -> bool {
        self.unmoved.load(Relaxed) != 0
    }

    /// The live heaps in `block`.
    pub(crate) fn heaps_in(&self, block: BlockId) -> Vec<Arc<HeapId>> {
        let state = crate::device::lock(&self.state);
        (state.heaps.iter())
            .filter(|((of, _), _)| *of == block)
            .filter_map(|(_, id)| id.upgrade())
            .collect()
    }

    /// The id of `heap`, a new one where no resource of it lives.
    pub(crate) fn of(&self, core: &Arc<Core>, heap: &HeapRange) -> Arc<HeapId> {
        let HeapRange { block, offset, len } = *heap;
        let mut state = crate::device::lock(&self.state);
        if let Some(id) = (state.heaps.get(&(block, offset))).and_then(Weak::upgrade) {
            return id;
        }
        if state.heaps.len() >= state.prune_at.max(HEAP_IDS_PRUNE) {
            state.heaps.retain(|_, id| id.strong_count() > 0);
            state.prune_at = state.heaps.len() * 2;
        }
        let id = HeapId::new(core, Some((block, [offset, offset.saturating_add(len)])));
        state.heaps.insert((block, offset), Arc::downgrade(&id));
        id
    }

    /// For the tests: the entries the map holds, gone heaps' among them.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn entries(&self) -> usize {
        crate::device::lock(&self.state).heaps.len()
    }
}
