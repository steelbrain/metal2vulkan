//! Pointer cells: store-to-load forwarding through closed allocas.
//!
//! A pointer stored into an alloca and loaded back is, without this, a pointer loaded from
//! memory: `Dynamic`, the device address it holds, which no handle, arena, or buffer-table pointer
//! can take. When every access to the alloca is
//! visible, the loaded pointer is instead one of the pointers stored at its slot, so its fact is
//! the join of theirs, and the cell holds each pointer in its lowered representation
//! (`lower::access::cell`).
//!
//! **Slots.** A pointer access into a cell lands at its exact byte offset ([`Slot::At`]) or, when
//! the offset is not a translation-time constant, anywhere ([`Slot::Any`]). A load at `o` reads the
//! pointers stored at `o` and at `Any`; a load at `Any` reads every slot of the cell.
//!
//! **Closure.** The analysis first assumes every alloca forwards, runs the fixpoint, and then
//! verifies each alloca against the final facts ([`verify`]). An alloca is **open** (its pointer
//! loads stay `Dynamic`) when some instruction reaches it other than through address arithmetic
//! (`getelementptr`, casts, `phi`, `select`, `freeze`), a plain load or store address, a memory
//! intrinsic's operand (`memset`, `memcpy`, `memmove`: its bytes are a data access), a compare, a
//! `ptrtoint` (**Spilled pointers**), or a pointer stored into a forwarding cell: an atomic, any
//! other call, an aggregate holding it that leaves SSA, a load or store of an aggregate that holds
//! pointers, or a store of its pointer into other memory. An aggregate stays a value when its every
//! use, and every use of each aggregate built on it, is an `extractvalue`, the aggregate operand of an
//! `insertvalue`, or an incoming value of a `phi` of such aggregates (a struct of `array_ref`s
//! passed by value to an inlined function): a pointer inserted into it reaches only the
//! extractions of it, which provenance reads as the pointer itself, so its accesses are theirs.
//! It is open too when its slots are not disciplined: two pointer slots overlap, one slot is
//! accessed as two pointer types, a pointer access at an unknown offset meets any data access, a
//! data access (a load or store of a non-pointer, a memory intrinsic's bytes) overlaps a pointer
//! slot, or a data access's bytes are not translation-time constants (a GEP into an array
//! field whose indices stay in their arrays reaches its array's bytes, `provenance`'s **Array
//! fields**); unless it is a pool (below). And every alloca is open when some
//! access goes through a thread-space pointer that may be `Dynamic` (it may alias any alloca). A
//! verification that opens allocas or makes pools reruns the fixpoint with them open or pooled; a
//! second one opens every alloca, so the analysis runs at most three rounds.
//!
//! **Pools**. An alloca reached only through the accesses above whose slots are not disciplined, some
//! pointer access of which is of a thread-space pointer, and every such pointer it holds an arena
//! pointer (null, a stack allocation, or `Dynamic`; not a table parameter's), forwards as a pool
//! ([`CellFacts::pooled`]): its data may overlap its pointers, and its pointer accesses may be at any
//! offset (an array of structs indexed at run time, each holding a thread pointer into the array). A
//! pointer of another space in it is data, as in an open alloca ([`CellFacts::mixed`]): a device
//! pointer is stored as its address, and one loaded is `Dynamic` (a union of a thread pointer, a
//! device pointer and a number). That loses which pointer it is, so an alloca that holds one is a pool
//! in the second analysis alone, where folding its elements did not keep its slots apart. Each round
//! verifies its pools again: one reached otherwise, or holding another thread pointer, opens. A
//! pointer loaded from a pool is any pointer whose bytes may be there, or bytes no pointer wrote: the
//! join of the pointers that leak, and null. A pointer leaks when it is stored into a pool; when it is
//! a pool's (data read from a pool may carry its bytes anywhere); when it is stored into memory that
//! does not forward it (data read back from there may carry it); and when an instruction turns it into
//! data or hands it to code no cell sees ([`escapes`]: `ptrtoint`, an aggregate or vector built of it,
//! a call other than an intrinsic's, an atomic's value, a return). Every pool holds every leaked
//! pointer, so a pointer moved as data (a byte copy, a `memcpy`, an integer of its bits) between
//! pools, or out of any memory into a pool, is among its loads' pointers. A pointer that is `Dynamic`
//! among them makes the loads `Dynamic`, and every access through them then opens every alloca, as
//! above. The lowered pool holds each thread pointer as its `u32` arena offset and a zero word
//! (`lower::access::cell`), the bytes its data reads there; a load of bytes no pointer wrote reads
//! whatever they hold, an arena offset that Metal's pointer of those bytes would not have, both
//! undefined to dereference.
//!
//! **Spilled pointers**. A `ptrtoint` of a thread pointer whose integer is observed, or stored where
//! no cell forwards it, lets the integer go anywhere, computed on as well as copied
//! ([`Cells::spills`]): the pointer leaks at an unknown offset. A thread pointer an `inttoptr` makes
//! of an integer no cell forwards is, in such a function, one of the pointers that leak, at an
//! unknown offset, or null ([`Cx::spilled`]): no other object's address was ever data, so Metal
//! defines no pointer to one. In a function that spills none it stays `Dynamic`.
//!
//! **The second analysis**. Where the first leaves a thread or threadgroup pointer in an open cell,
//! which no lowering stores ([`loses`]), it runs once more and follows a pointer's offsets in each
//! alloca apart ([`super::folds::Sums`]), folded where the alloca holds arrays (below). A pointer
//! that is one object's member or another's, at another offset in each, so has a slot in both. A
//! load through a pointer that is null alone reads nothing yet, as the pointer may be one not known
//! to be more; where it stays null alone no run reaches the load, and a thread or threadgroup
//! pointer it reads is null ([`Cells::nowhere`]). In the first analysis it reads any pointer, which
//! is refused, so such a load brings the second about too.
//!
//! **Folded cells**. An array of structures indexed at run time, whose elements hold a number beside
//! a pointer, or pointers to different objects, has undisciplined slots: the offset of an access is
//! unknown, so its data meets its pointers. The second analysis reads each cell that holds arrays of
//! pointers, or of structures that hold them, as one element of each, all its elements lain over
//! one another ([`fold`], [`super::folds`]). A slot is then a place in that
//! element, and a data access covers the places of its bytes, on from the element's start past its
//! end. Accesses that meet in memory meet as places, so the discipline above over places keeps
//! pointers from data as it does over offsets, and no layout is taken on trust: an access of another
//! type, a copy of part of an element, a step that is no whole number of elements, or bytes at an
//! offset not known at all make the cell undisciplined. It then folds no more, and is read as in
//! the first analysis. A folded cell's load reads the pointers stored at its slot in any element.
//! The second analysis runs at most four rounds.
//!
//! **Slot copies**. A `memcpy` or `memmove` of a translation-time constant length between two
//! pointers into forwarding cells at constant offsets moves each source pointer slot that lies
//! wholly inside the copied bytes to the destination slot at the same distance from the copy's
//! start: the destination slot holds the source slot's pointers, and the copy's other bytes are
//! data copied onto data. Such a copy keeps both cells closed when no pointer access of either is
//! at an unknown offset, no slot straddles either end of the copied bytes, and every destination
//! slot inside them is a slot of every source cell at the same distance and of the same type
//! ([`settle_copies`]). The lowered copy moves the arena bytes that hold each slot's lowered
//! representation (`lower::access::copy`), which the destination's loads read as their own:
//! provenance joins the copied pointers into the destination slot's loads (their roots and
//! classes), so the representations agree as a store's and its loads' do. Any other copy is a
//! data access of its bytes, as above. This is MPS's `_MPSNDArrays` shape: a struct holding a
//! buffer-table pointer, copied whole into the struct each kernel call takes.
//!
//! **Pointer bits**. A `ptrtoint` of a pointer to an integer of the pointer's store size, every use
//! of which is the value of a plain store ([`bit_stores`]), moves the pointer's bits into memory
//! and nowhere else. When every one of those stores lands in forwarding cells, each is a store of
//! the pointer: the slot holds the pointer (its lowered representation), and the integer is never
//! observed ([`CellFacts::bits`]). Otherwise the stores are data, and the pointer is a spilled one.
//! Likewise a plain integer load of a pointer's store size whose every
//! use is an `inttoptr` to a pointer of that size ([`word_loads`]) reads a pointer's bits and only
//! turns them back into the pointer: through a forwarding cell it is a load of the slot's pointer,
//! each `inttoptr` that pointer ([`CellFacts::words`]), as the round trip is through a handle
//! array. And a plain integer load of that size whose every use is the value of a plain store of it
//! ([`bit_copies`]) copies the bytes it reads to each store's address: between forwarding cells at
//! constant offsets it is a slot copy of 8 bytes, as a `memcpy` of them is.
//!
//! A load from a slot that no store reaches reads an undefined pointer: the null root (a valid
//! refinement), assigned once the facts are settled so a transiently empty slot never adds it.
//!
//! **Zero fills**. A `memset` of zero bytes of a translation-time constant length into forwarding
//! cells at a constant offset ([`zero_fill`]) writes null over every pointer slot it covers: zero
//! bytes read back as null in every lowered representation, so the fill is not a data access of its
//! bytes. The analysis is flow-insensitive: a load from a slot that a zero fill covers reads null
//! as well as every pointer stored there, and a load at an unknown offset reads null when its cell
//! has any zero bytes. A slot copy moves the zero bytes inside the copied bytes to the destination
//! at the same distance from the copy's start. Such a fill keeps its cells closed when it covers
//! each pointer slot wholly or not at all and, where some pointer access of the cell is at an
//! unknown offset, every such access lies at a multiple of the pointer's size (its offset's proven
//! alignment), as each end of the fill does, so the fill covers whole slots wherever the access
//! lands ([`disciplined`]); any other `memset` is a data access, as above. The lowered fill writes the
//! zero bytes as it would into any private memory.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::air::intrinsics::LlvmIntrinsic;
use crate::air::ir::{
    AddrSpace, Body, Call, Callee, CastOp, Inst, InstId, InstKind, Type, TypeId, Value,
};
use crate::budget::{tree_bytes, Meter};
use crate::error::Error;
use crate::memory::union_find::UnionFind;

use super::folds::{Folds, Sum};
use super::{grow, map_entry_bytes, push_working, Cx, Extent, OffsetRange, PtrFact, Root};

/// Where a pointer access into a cell lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Slot {
    /// At this byte offset from the cell's start.
    At(i64),
    /// Anywhere in the cell.
    Any,
}

impl Slot {
    pub(crate) fn of(range: OffsetRange) -> Slot {
        range.exact().map_or(Slot::Any, Slot::At)
    }
}

/// The endpoints of a copy between forwarding cells ([`Cx::copy_endpoints`]).
#[derive(Clone)]
pub(crate) struct CopyEnds {
    /// Where the copied bytes start in each source cell.
    pub(crate) src: Vec<End>,
    /// Where they start in each destination cell.
    pub(crate) dst: Vec<End>,
}

/// Where a copy's bytes start in one cell.
#[derive(Clone)]
pub(crate) struct End {
    pub(crate) cell: InstId,
    /// The offset; in a folded cell, that of the same bytes in the first element where the copy's
    /// element is not known.
    pub(crate) at: i64,
    /// The cell's arrays, where it folds.
    pub(crate) folds: Option<Rc<Folds>>,
}

impl End {
    /// The slot `x` bytes past the copy's start.
    pub(crate) fn slot(&self, x: i64) -> Slot {
        let at = self.at.saturating_add(x);
        Slot::At(self.folds.as_ref().map_or(at, |f| f.byte(at)))
    }

    /// How far past the start of the `len` copied bytes the pointers of slot `o` lie that are
    /// wholly inside them, in order: at most one in a cell that does not fold, one an element in a
    /// folded one.
    pub(crate) fn held(&self, o: i64, len: i64) -> impl Iterator<Item = i64> + '_ {
        let past = o.saturating_sub(self.at);
        let apart = self.folds.as_ref().map_or(0, |f| f.apart(o));
        let first = match apart {
            0 => past,
            _ => past.rem_euclid(apart),
        };
        let more = move |x: &i64| x.checked_add(apart).filter(|_| apart > 0);
        std::iter::successors(Some(first), more)
            .take_while(move |x| x.checked_add(POINTER_BYTES).is_some_and(|end| end <= len))
            .filter(move |x| *x >= 0 && self.slot(*x) == Slot::At(o))
    }

    /// Whether the place `x` bytes past the copy's start lies inside a pointer of slot `o`.
    fn cuts(&self, o: i64, x: i64) -> bool {
        (1..POINTER_BYTES).any(|back| self.slot(x.saturating_sub(back)) == Slot::At(o))
    }
}

/// The bytes `[lo, hi)` as a cell holds them: their places in one that folds
/// ([`Folds::bytes`]).
fn places(folds: Option<&Rc<Folds>>, lo: i64, hi: i64) -> Vec<(i64, i64)> {
    match folds {
        Some(f) if lo < hi => {
            let mut out = Vec::new();
            f.bytes(lo, hi, &mut out);
            out
        }
        _ => vec![(lo, hi)],
    }
}

/// The alloca roots of a forwarding pointer's root set.
pub(super) fn allocas(roots: &[Root]) -> Vec<InstId> {
    roots
        .iter()
        .filter_map(|r| match r {
            Root::Alloca(a) => Some(*a),
            _ => None,
        })
        .collect()
}

/// Which allocas forward the pointers stored into them (the analysis's verdict).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CellFacts {
    /// No alloca forwards (the verification failed twice).
    pub all_open: bool,
    /// Allocas whose pointer loads are `Dynamic`.
    pub open: BTreeSet<InstId>,
    /// Forwarding allocas whose slots are not disciplined, each holding thread-space pointers: one
    /// loaded from it is one of the pool's pointers (module doc, **Pools**).
    pub pooled: BTreeSet<InstId>,
    /// The pools that hold pointers of other spaces too, each of which is data there: its address
    /// (module doc, **Pools**).
    pub mixed: BTreeSet<InstId>,
    /// The loads and stores of pointers that go through forwarding cells only: each moves the
    /// pointer's lowered representation (`lower::access::cell`).
    pub accesses: BTreeSet<InstId>,
    /// The slot group of each access in `accesses`, named by its first access: the stores and loads
    /// that meet at a cell slot share one group, joined through a pointer into several cells, an
    /// access at an unknown offset (the whole cell), and a slot copy (its source and destination
    /// slots). A group's loads read the bytes its stores write, so their encodings fix the one the
    /// group's stores write (`lower::access::cell`).
    pub groups: BTreeMap<InstId, InstId>,
    /// The `ptrtoint`s whose bits go only into forwarding cells, with their pointers: each use
    /// stores the integer into a forwarding cell, so the store is a store of the pointer (its
    /// lowered representation) and the integer is never observed.
    pub bits: BTreeMap<InstId, Value>,
    /// The integer loads from forwarding cells that only `inttoptr`s read, each with one of its
    /// `inttoptr`s: each is a load of the slot's pointer, held as that pointer's lowered
    /// representation, and each `inttoptr` a copy of it.
    pub words: BTreeMap<InstId, InstId>,
    /// Some thread pointer's bits are observed as an integer (module doc, **Spilled pointers**).
    pub spilled: bool,
}

impl CellFacts {
    /// Whether a pointer with `roots` addresses only forwarding cells: every root but null is an
    /// alloca that is not open, and there is one.
    pub fn forwards(&self, roots: &[Root]) -> bool {
        if self.all_open {
            return false;
        }
        let mut any = false;
        for r in roots {
            match r {
                Root::Null => {}
                Root::Alloca(a) if !self.open.contains(a) => any = true,
                _ => return false,
            }
        }
        any
    }

    /// Whether the pointers a load or store moves through a pointer with `roots` go through forwarding
    /// cells: any thread pointer where they forward, and one of another space (`thread` false) where
    /// none is a pool that holds it as data.
    pub fn carries(&self, roots: &[Root], thread: bool) -> bool {
        let data = |r: &Root| matches!(r, Root::Alloca(a) if self.mixed.contains(a));
        self.forwards(roots) && (thread || !roots.iter().any(data))
    }

    /// The slot group of cell access `access` ([`CellFacts::groups`]).
    pub fn group(&self, access: InstId) -> Option<InstId> {
        self.groups.get(&access).copied()
    }

    /// The bytes the verdict holds, as the ledger charges them.
    pub fn retained_bytes(&self) -> usize {
        (self.open.len() + self.pooled.len() + self.mixed.len() + self.accesses.len())
            * map_entry_bytes::<InstId, ()>()
            + self.groups.len() * map_entry_bytes::<InstId, InstId>()
            + self.bits.len() * map_entry_bytes::<InstId, Value>()
            + self.words.len() * map_entry_bytes::<InstId, InstId>()
    }

    /// The pointer whose bits `v` is when `v` is a `ptrtoint` in [`CellFacts::bits`].
    pub fn bits_of(&self, v: Value) -> Option<Value> {
        match v {
            Value::Inst(c) => self.bits.get(&c).copied(),
            _ => None,
        }
    }
}

/// The slot groups of the cell accesses ([`CellFacts::groups`]) as they form.
pub(crate) struct SlotGroups {
    /// The accesses, sorted, and which of them share a group, by index.
    ids: Vec<InstId>,
    sets: UnionFind,
}

impl SlotGroups {
    pub(crate) fn new(accesses: &BTreeSet<InstId>, m: &mut Meter) -> Result<SlotGroups, Error> {
        m.charge(std::mem::size_of::<InstId>().saturating_mul(accesses.len()))?;
        Ok(SlotGroups {
            ids: accesses.iter().copied().collect(),
            sets: UnionFind::with_len(accesses.len(), m)?,
        })
    }

    /// Put accesses `a` and `b` in one group (an id that is no access is ignored).
    pub(crate) fn union(&mut self, a: InstId, b: InstId, m: &mut Meter) -> Result<(), Error> {
        match (self.ids.binary_search(&a), self.ids.binary_search(&b)) {
            (Ok(i), Ok(j)) => self.sets.union(i as u32, j as u32, m),
            _ => Ok(()),
        }
    }

    /// Each access's group, named by its smallest access, so the name does not depend on the
    /// order of the unions.
    pub(crate) fn finish(mut self, m: &mut Meter) -> Result<BTreeMap<InstId, InstId>, Error> {
        let n = self.ids.len();
        m.charge(n.saturating_mul(map_entry_bytes::<InstId, InstId>()))?;
        let names_bytes = n.saturating_mul(std::mem::size_of::<Option<InstId>>());
        m.charge(names_bytes)?;
        let mut names: Vec<Option<InstId>> = vec![None; n];
        let mut out = BTreeMap::new();
        for (i, &a) in self.ids.iter().enumerate() {
            m.tick(1)?;
            let root = self.sets.find(i as u32, m)?;
            if let Some(name) = names.get_mut(root as usize) {
                out.insert(a, *name.get_or_insert(a));
            }
        }
        m.release(names_bytes + n * std::mem::size_of::<InstId>() + self.sets.charged());
        Ok(out)
    }
}

/// The ledger bytes of one slot's contents, of one reader, and of one cell's zero bytes.
const CONTENT_BYTES: usize = map_entry_bytes::<(InstId, Slot), PtrFact>();
const READER_BYTES: usize = map_entry_bytes::<(InstId, u32), ()>();
const ZERO_BYTES: usize = map_entry_bytes::<(InstId, i64, i64), ()>();

/// Forwarding's working state in one round of the analysis.
#[derive(Default)]
pub(crate) struct Cells {
    pub(crate) facts: CellFacts,
    /// The loads that read `Dynamic` handles whatever their slots hold (`provenance::analyze`).
    pub(crate) heap: BTreeSet<InstId>,
    /// Every store of a pointer value, `(value, address)`, found once.
    pub(crate) stores: Vec<(Value, Value)>,
    /// The pointer index and address of every load of a pointer, found once.
    pub(crate) loads: Vec<(u32, Value)>,
    /// Every `memcpy` or `memmove` of a translation-time constant length between two
    /// thread-space pointers, `(destination, source, length)`, found once.
    pub(crate) copies: Vec<(Value, Value, u64)>,
    /// Every store of a pointer's bits, `(store, ptrtoint, pointer, address)`, found once
    /// ([`bit_stores`]); its `(pointer, address)` is in `stores` too.
    pub(crate) bit_stores: Vec<(InstId, InstId, Value, Value)>,
    /// Every pointer-word load, by load: its address and the `inttoptr`s that read it, found once
    /// ([`word_loads`]); each `inttoptr`'s pointer index and the address are in `loads` too.
    pub(crate) word_loads: BTreeMap<InstId, (Value, Vec<InstId>)>,
    /// Every copy of pointer bits, `(load, store)` of each plain integer load of a pointer's store
    /// size whose every use is the value of a plain store, found once ([`bit_copies`]); each
    /// `(destination, source, 8)` is in `copies` too.
    pub(crate) bit_copies: Vec<(InstId, InstId)>,
    /// Every `memset` of zero bytes of a translation-time constant length into thread memory,
    /// `(address, length)`, found once ([`zero_fill`]).
    pub(crate) zero_fills: Vec<(Value, u64)>,
    /// Every thread-space pointer an instruction turns into data or hands to code no cell sees
    /// (`ptrtoint`, an aggregate or vector built of it, a call other than an intrinsic's, an
    /// atomic's value, a return), found once ([`escapes`]): data may carry it into a pool.
    pub(crate) escapes: Vec<Value>,
    /// Every `ptrtoint` of a thread pointer, with the pointer, and the pointer index of every
    /// `inttoptr` to one, each found once (module doc, **Spilled pointers**).
    pub(crate) spills: Vec<(InstId, Value)>,
    made: Vec<u32>,
    /// The join of every pointer whose bytes data may carry into a pool (module doc, **Pools**);
    /// `None` while there is none.
    leaked: Option<PtrFact>,
    /// The join of the pointers stored at each slot of each cell.
    contents: BTreeMap<(InstId, Slot), PtrFact>,
    /// `(cell, lo, hi)`: the bytes `[lo, hi)` of a cell that a zero fill writes, at its own
    /// address or through slot copies.
    zeros: BTreeSet<(InstId, i64, i64)>,
    /// `(cell, load)`: the loads that read each cell, revisited when its contents grow.
    readers: BTreeSet<(InstId, u32)>,
    /// The worklist drained and a store pass found nothing new: a slot that holds nothing now is
    /// never written.
    pub(crate) settled: bool,
    /// Ledger bytes of `contents`, `readers`, and `zeros`.
    bytes: usize,
    /// Whether this is the second analysis (module doc).
    pub(crate) fine: bool,
    /// The arrays of each cell that folds.
    folds: BTreeMap<InstId, Rc<Folds>>,
}

impl Cells {
    /// Forget one round's contents and readers.
    pub(crate) fn reset(&mut self, m: &mut Meter) {
        m.release(self.bytes);
        self.bytes = 0;
        self.contents.clear();
        self.readers.clear();
        self.zeros.clear();
        self.leaked = None;
        self.settled = false;
    }

    /// The failed verifications after which every alloca opens.
    pub(crate) fn rounds(&self) -> u32 {
        if self.fine {
            4
        } else {
            2
        }
    }

    /// Whether a pointer with `roots` is null alone, in the second analysis. While the analysis runs
    /// it may be one of the pointers it is not known to be yet, so a load through it reads none.
    fn nowhere(&self, roots: &[Root]) -> bool {
        self.fine && roots == [Root::Null]
    }

    /// The arrays of cell `a`, where it folds.
    fn folds(&self, a: InstId) -> Option<&Rc<Folds>> {
        self.folds.get(&a)
    }

    /// Cell `a` folds no more.
    pub(crate) fn unfold(&mut self, a: InstId, m: &mut Meter) {
        if let Some(f) = self.folds.remove(&a) {
            m.release(map_entry_bytes::<InstId, Rc<Folds>>().saturating_add(f.retained_bytes()));
        }
    }

    /// The slot of cell `a` that a pointer addresses whose offsets are in `range` and, where the
    /// analysis follows each alloca's own, `sum`: its offset, or in a folded cell the place of its
    /// eight bytes.
    fn place(&self, a: InstId, range: OffsetRange, sum: Sum) -> Slot {
        let Some(folds) = self.folds(a) else {
            return Slot::of(sum.within(range));
        };
        let Some((at, 0)) = folds.place(sum, POINTER_BYTES) else {
            return Slot::Any;
        };
        // One that lies over an element's end has no one place.
        match places(Some(folds), at, at.saturating_add(POINTER_BYTES))[..] {
            [(lo, _)] => Slot::At(lo),
            _ => Slot::Any,
        }
    }

    /// Where a copy of `len` bytes through a pointer at the offsets of `range` and `sum`
    /// ([`Cells::place`]) starts in cell `a`, when that is one place.
    fn end(&self, a: InstId, range: OffsetRange, sum: Sum, len: i64) -> Option<End> {
        let folds = self.folds(a);
        let at = match folds {
            Some(folds) => match folds.place(sum, len)? {
                (at, 0) => at,
                _ => return None,
            },
            None => sum.within(range).exact()?,
        };
        Some(End {
            cell: a,
            at,
            folds: folds.cloned(),
        })
    }

    /// The bytes of cell `a` that an access of `len` bytes (`None`: not known) through a pointer at
    /// the offsets of `range` and `sum` ([`Cells::place`]) may touch.
    fn extent(&self, a: InstId, range: OffsetRange, sum: Sum, len: Option<u64>) -> Extent {
        let Some(folds) = self.folds(a) else {
            let range = sum.within(range);
            return Extent::of(range, len.map(super::Reach::at));
        };
        let known = || {
            let len = i64::try_from(len?).ok()?;
            let (at, past) = folds.place(sum, len)?;
            Some((at, at.checked_add(past)?.checked_add(len)?))
        };
        known().map_or(Extent::Unknown, |(lo, hi)| Extent::Span { lo, hi })
    }

    /// Whether some load or `inttoptr` may read a pointer data carries.
    fn reads_leaks(&self) -> bool {
        !self.facts.pooled.is_empty() || !(self.spills.is_empty() || self.made.is_empty())
    }

    /// Add the zero bytes `[lo, hi)` to cell `a`; whether they are new.
    fn add_zeros(&mut self, a: InstId, lo: i64, hi: i64, m: &mut Meter) -> Result<bool, Error> {
        let mut grew = false;
        for (lo, hi) in places(self.folds(a), lo, hi) {
            if lo < hi && !self.zeros.contains(&(a, lo, hi)) {
                self.charge(ZERO_BYTES, m)?;
                grew |= self.zeros.insert((a, lo, hi));
            }
        }
        Ok(grew)
    }

    /// Whether a pointer load at `slot` of cell `a` may read its zero bytes: some meet the slot's
    /// bytes, or the slot is unknown and the cell has some.
    fn zeroed(&self, a: InstId, slot: Slot, m: &mut Meter) -> Result<bool, Error> {
        for &(_, lo, hi) in self
            .zeros
            .range((a, i64::MIN, i64::MIN)..=(a, i64::MAX, i64::MAX))
        {
            m.tick(1)?;
            let meets = match slot {
                Slot::Any => true,
                Slot::At(o) => lo < o.saturating_add(POINTER_BYTES) && o < hi,
            };
            if meets {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn charge(&mut self, n: usize, m: &mut Meter) -> Result<(), Error> {
        m.charge(n)?;
        self.bytes = self.bytes.saturating_add(n);
        Ok(())
    }
}

impl Cx<'_> {
    /// Whether `v` is a pointer to thread or threadgroup memory, which no memory holds.
    fn in_arena(&self, v: Value) -> bool {
        let space = self.space_of_value(v);
        matches!(space, Some(AddrSpace::Thread | AddrSpace::Threadgroup))
    }

    /// Whether `v` is a pointer to thread memory.
    pub(super) fn in_thread(&self, v: Value) -> bool {
        self.space_of_value(v) == Some(AddrSpace::Thread)
    }

    /// The slot of cell `a` that a pointer with fact `f` addresses ([`Cells::place`]).
    pub(super) fn place(&self, a: InstId, f: PtrFact) -> Slot {
        self.cells.place(a, f.range, self.sum_in(a, f))
    }

    /// The bytes of cell `a` an access through a pointer with fact `f` may touch
    /// ([`Cells::extent`]).
    fn extent(&self, a: InstId, f: PtrFact, len: Option<u64>) -> Extent {
        self.cells.extent(a, f.range, self.sum_in(a, f), len)
    }

    /// The fact of the pointer that load `at` (pointer index `me`) reads through a pointer with
    /// fact `f`, when `f` addresses only forwarding cells: the join of the pointers stored at the
    /// slots it reads; none yet while `f` is null alone, and null where it stays so. `None` for any
    /// other load.
    pub(super) fn cell_load(
        &mut self,
        at: InstId,
        me: u32,
        f: PtrFact,
        m: &mut Meter,
    ) -> Result<Option<PtrFact>, Error> {
        let roots = self.sets.get(f.roots);
        if self.cells.nowhere(roots) {
            if !self.cells.settled {
                return Ok(Some(PtrFact::BOTTOM));
            }
            if self.in_arena(Value::Inst(at)) {
                let s = self.sets.single(Root::Null, m)?;
                return Ok(Some(PtrFact::at(s, 0)));
            }
        }
        let read = self.ptr_values.get(me as usize);
        let read = read.and_then(|v| self.values.value(*v));
        if !self
            .cells
            .facts
            .carries(roots, read.is_some_and(|v| self.in_thread(v)))
        {
            return Ok(None);
        }
        let cells = allocas(roots);
        let mut out = PtrFact::BOTTOM;
        let mut zeroed = false;
        for a in cells {
            let slot = self.place(a, f);
            if self.cells.readers.insert((a, me)) {
                self.cells.charge(READER_BYTES, m)?;
            }
            // A pool's load reads any of its pointers, or bytes no pointer wrote (module doc).
            let pooled = self.cells.facts.pooled.contains(&a);
            zeroed = zeroed || pooled || self.cells.zeroed(a, slot, m)?;
            let all = (a, Slot::At(i64::MIN))..=(a, Slot::Any);
            for (&(_, s), x) in self.cells.contents.range(all) {
                m.tick(1)?;
                if pooled || slot == Slot::Any || s == Slot::Any || s == slot {
                    out = out.join(*x, &mut self.sets, m)?;
                }
            }
        }
        // Zero bytes over the slot read back as null (module doc).
        if zeroed {
            let s = self.sets.single(Root::Null, m)?;
            out = self.join(out, PtrFact::at(s, 0), m)?;
        }
        if out == PtrFact::BOTTOM && self.cells.settled {
            let s = self.sets.single(Root::Null, m)?;
            out = PtrFact::at(s, 0);
        }
        if out != PtrFact::BOTTOM && self.cells.heap.contains(&at) {
            let s = self.sets.single(Root::Dynamic, m)?;
            out = self.join(out, PtrFact::unknown(s), m)?;
        }
        Ok(Some(out))
    }

    /// Join `f` into slot `slot` of cell `a`; whether its contents grew.
    fn hold(&mut self, a: InstId, slot: Slot, f: PtrFact, m: &mut Meter) -> Result<bool, Error> {
        let old = self.cells.contents.get(&(a, slot)).copied();
        let new = self.join(old.unwrap_or(PtrFact::BOTTOM), f, m)?;
        if Some(new) == old {
            return Ok(false);
        }
        if old.is_none() {
            self.cells.charge(CONTENT_BYTES, m)?;
        }
        self.cells.contents.insert((a, slot), new);
        Ok(true)
    }

    /// Join every stored pointer into the slots its store writes, and add each zero fill's bytes
    /// to the cells it writes; the loads of every cell whose contents grew, to revisit.
    pub(super) fn store_pass(&mut self, m: &mut Meter) -> Result<Vec<u32>, Error> {
        let mut grew: Vec<InstId> = Vec::new();
        let leaked = self.cells.leaked;
        for i in 0..self.cells.stores.len() {
            m.tick(1)?;
            let Some(&(val, ptr)) = self.cells.stores.get(i) else {
                break;
            };
            let pf = self.get(ptr, m)?;
            let vf = self.get(val, m)?;
            if pf == PtrFact::BOTTOM || vf == PtrFact::BOTTOM {
                continue;
            }
            let roots = self.sets.get(pf.roots);
            if !self.cells.facts.carries(roots, self.in_thread(val)) {
                // A thread-space pointer stored where no cell forwards it: data read back from
                // there may carry it into a pool.
                if self.cells.reads_leaks() && self.space_of_value(val) == Some(AddrSpace::Thread) {
                    self.leak(vf, m)?;
                }
                continue;
            }
            let cells = allocas(roots);
            for a in cells {
                // A pool keeps its pointers whatever their slots.
                let slot = if self.cells.facts.pooled.contains(&a) {
                    Slot::Any
                } else {
                    self.place(a, pf)
                };
                if self.hold(a, slot, vf, m)? {
                    grew.push(a);
                }
            }
        }
        for i in 0..self.cells.zero_fills.len() {
            m.tick(1)?;
            let Some(&(ptr, len)) = self.cells.zero_fills.get(i) else {
                break;
            };
            let pf = self.get(ptr, m)?;
            for (a, lo, hi) in self.zero_bytes(pf, len).unwrap_or_default() {
                if self.cells.add_zeros(a, lo, hi, m)? {
                    grew.push(a);
                }
            }
        }
        self.copy_pass(&mut grew, m)?;
        self.pool_pass(&mut grew, m)?;
        grew.sort_unstable();
        grew.dedup();
        let mut out = Vec::new();
        for a in grew {
            for &(_, l) in self.cells.readers.range((a, 0)..=(a, u32::MAX)) {
                m.tick(1)?;
                out.push(l);
            }
        }
        if self.cells.leaked != leaked && !self.cells.spills.is_empty() {
            out.extend_from_slice(&self.cells.made);
        }
        Ok(out)
    }

    /// A thread pointer made of an integer no cell forwards, in a function that spills one
    /// (module doc, **Spilled pointers**); `None` in any other.
    pub(super) fn spilled(&mut self, m: &mut Meter) -> Result<Option<PtrFact>, Error> {
        if self.cells.spills.is_empty() {
            return Ok(None);
        }
        let null = self.sets.single(Root::Null, m)?;
        let null = PtrFact::at(null, 0);
        Ok(Some(match self.cells.leaked {
            Some(l) => self.join(PtrFact::unknown(l.roots), null, m)?,
            None => null,
        }))
    }

    /// The cells a zero fill of `len` bytes through a pointer with fact `pf` writes, each with its
    /// bytes there, when the pointer addresses only forwarding cells at one place in each; `None`
    /// otherwise (the fill is then a data access of its bytes, [`verify`]).
    fn zero_bytes(&self, pf: PtrFact, len: u64) -> Option<Vec<(InstId, i64, i64)>> {
        let len = i64::try_from(len).ok()?;
        let roots = self.sets.get(pf.roots);
        if pf == PtrFact::BOTTOM || !self.cells.facts.forwards(roots) {
            return None;
        }
        let bytes = |a: InstId| {
            let end = self.cells.end(a, pf.range, self.sum_in(a, pf), len)?;
            Some((a, end.at, end.at.checked_add(len)?))
        };
        allocas(roots).into_iter().map(bytes).collect()
    }

    /// The cells of a slot copy's endpoints and where its bytes start in each, when both pointers
    /// address only forwarding cells, at one place in each; `None` otherwise (the copy is then a
    /// data access of its bytes, [`verify`]).
    pub(super) fn copy_endpoints(
        &mut self,
        dst: Value,
        src: Value,
        len: i64,
        m: &mut Meter,
    ) -> Result<Option<CopyEnds>, Error> {
        let (df, sf) = (self.get(dst, m)?, self.get(src, m)?);
        if df == PtrFact::BOTTOM || sf == PtrFact::BOTTOM {
            return Ok(None);
        }
        let (droots, sroots) = (self.sets.get(df.roots), self.sets.get(sf.roots));
        // The bytes of a pool that holds other spaces' pointers are data.
        if !self.cells.facts.carries(droots, false) || !self.cells.facts.carries(sroots, false) {
            return Ok(None);
        }
        let ends = |roots: &[Root], f: PtrFact| {
            let cells = allocas(roots).into_iter();
            let end = |a| self.cells.end(a, f.range, self.sum_in(a, f), len);
            cells.map(end).collect()
        };
        let (dst, src): (Option<Vec<End>>, _) = (ends(droots, df), ends(sroots, sf));
        Ok(dst.zip(src).map(|(dst, src)| CopyEnds { src, dst }))
    }

    /// Carry the pointers a slot copy moves: the contents of each source slot that lies wholly
    /// inside the copied bytes join the destination slot at the same distance from the copy's
    /// start, and a source cell's contents at an unknown offset join the destination's; the
    /// source's zero bytes inside the copied bytes are the destination's at the same distance.
    /// Repeated until no content grows, so a chain of copies carries its pointers to its end;
    /// the cells whose contents grew are added to `grew`.
    fn copy_pass(&mut self, grew: &mut Vec<InstId>, m: &mut Meter) -> Result<(), Error> {
        loop {
            let mut changed = false;
            for i in 0..self.cells.copies.len() {
                m.tick(1)?;
                let Some(&(dst, src, len)) = self.cells.copies.get(i) else {
                    break;
                };
                let Ok(len) = i64::try_from(len) else {
                    continue;
                };
                let Some(ends) = self.copy_endpoints(dst, src, len, m)? else {
                    continue;
                };
                for b in &ends.dst {
                    let mut moved: Vec<(Slot, PtrFact)> = Vec::new();
                    let mut zeros: Vec<(i64, i64)> = Vec::new();
                    let mut bytes = 0usize;
                    let mut add = || {
                        self.move_contents(&ends.src, b, len, &mut moved, &mut bytes, m)?;
                        self.move_zeros(&ends.src, len, &mut zeros, &mut bytes, m)?;
                        let mut grown = false;
                        for &(slot, x) in &moved {
                            grown |= self.hold(b.cell, slot, x, m)?;
                        }
                        for &(lo, hi) in &zeros {
                            m.tick(1)?;
                            let (lo, hi) = (b.at.checked_add(lo), b.at.checked_add(hi));
                            if let (Some(lo), Some(hi)) = (lo, hi) {
                                grown |= self.cells.add_zeros(b.cell, lo, hi, m)?;
                            }
                        }
                        if grown {
                            grow(grew, 1, m)?;
                            grew.push(b.cell);
                        }
                        Ok::<bool, Error>(grown)
                    };
                    let grown = add();
                    m.release(bytes);
                    changed |= grown?;
                }
            }
            if !changed {
                return Ok(());
            }
        }
    }

    /// Join `f` into the pointers whose bytes data may carry into a pool.
    fn leak(&mut self, f: PtrFact, m: &mut Meter) -> Result<(), Error> {
        if f == PtrFact::BOTTOM {
            return Ok(());
        }
        let f = self.summed(f);
        self.cells.leaked = Some(match self.cells.leaked {
            Some(l) => self.join(l, f, m)?,
            None => f,
        });
        Ok(())
    }

    /// Carry the pointers data may move between pools (module doc, **Pools**): every pool's
    /// pointers, every escaping pointer, and every thread-space pointer stored where no cell
    /// forwards it (joined by the store pass) leak; every pool holds what leaks. The pools whose
    /// contents grew are added to `grew`. One work unit per pool, per pool's content and per
    /// escaping pointer.
    fn pool_pass(&mut self, grew: &mut Vec<InstId>, m: &mut Meter) -> Result<(), Error> {
        if !self.cells.reads_leaks() {
            return Ok(());
        }
        for i in 0..self.cells.escapes.len() {
            m.tick(1)?;
            let Some(&v) = self.cells.escapes.get(i) else {
                break;
            };
            let f = self.get(v, m)?;
            self.leak(f, m)?;
        }
        for i in 0..self.cells.spills.len() {
            m.tick(1)?;
            let Some(&(c, v)) = self.cells.spills.get(i) else {
                break;
            };
            let f = self.get(v, m)?;
            if f != PtrFact::BOTTOM && !self.cells.facts.bits.contains_key(&c) {
                self.leak(PtrFact::unknown(f.roots), m)?;
            }
        }
        let mut next = self.next_pool(None);
        while let Some(a) = next {
            m.tick(1)?;
            let all = (a, Slot::At(i64::MIN))..=(a, Slot::Any);
            let mut held = PtrFact::BOTTOM;
            for (_, x) in self.cells.contents.range(all) {
                m.tick(1)?;
                held = held.join(*x, &mut self.sets, m)?;
            }
            self.leak(held, m)?;
            next = self.next_pool(Some(a));
        }
        let Some(leaked) = self.cells.leaked else {
            return Ok(());
        };
        let mut next = self.next_pool(None);
        while let Some(a) = next {
            m.tick(1)?;
            if self.hold(a, Slot::Any, leaked, m)? {
                grow(grew, 1, m)?;
                grew.push(a);
            }
            next = self.next_pool(Some(a));
        }
        Ok(())
    }

    /// The first pool after `after` (the first of all for `None`) that is not open.
    fn next_pool(&self, after: Option<InstId>) -> Option<InstId> {
        use std::ops::Bound::{Excluded, Unbounded};
        let from = after.map_or(Unbounded, Excluded);
        self.cells
            .facts
            .pooled
            .range((from, Unbounded))
            .find(|a| !self.cells.facts.open.contains(a))
            .copied()
    }

    /// The contents a slot copy of `len` bytes from `src` moves, each at its slot of `to`, into
    /// `moved` (a working vector whose charges `bytes` counts).
    fn move_contents(
        &self,
        src: &[End],
        to: &End,
        len: i64,
        moved: &mut Vec<(Slot, PtrFact)>,
        bytes: &mut usize,
        m: &mut Meter,
    ) -> Result<(), Error> {
        for from in src {
            let all = (from.cell, Slot::At(i64::MIN))..=(from.cell, Slot::Any);
            for (&(_, slot), x) in self.cells.contents.range(all) {
                m.tick(1)?;
                let Slot::At(o) = slot else {
                    push_working(moved, (Slot::Any, *x), bytes, m)?;
                    continue;
                };
                for past in from.held(o, len) {
                    m.tick(1)?;
                    push_working(moved, (to.slot(past), *x), bytes, m)?;
                }
            }
        }
        Ok(())
    }

    /// The zero bytes a slot copy of `len` bytes from `src` moves, each past the copy's start, into
    /// `zeros` (a working vector whose charges `bytes` counts): each source zero range clipped to
    /// the copied bytes. A folded cell's may be of any element, so every byte counts as zero.
    fn move_zeros(
        &self,
        src: &[End],
        len: i64,
        zeros: &mut Vec<(i64, i64)>,
        bytes: &mut usize,
        m: &mut Meter,
    ) -> Result<(), Error> {
        for from in src {
            let all = (from.cell, i64::MIN, i64::MIN)..=(from.cell, i64::MAX, i64::MAX);
            for &(_, lo, hi) in self.cells.zeros.range(all) {
                m.tick(1)?;
                let (lo, hi) = match from.folds {
                    Some(_) => (0, len),
                    None => (
                        lo.saturating_sub(from.at).max(0),
                        hi.saturating_sub(from.at).min(len),
                    ),
                };
                if lo < hi {
                    push_working(zeros, (lo, hi), bytes, m)?;
                }
            }
        }
        Ok(())
    }

    /// The loads of pointers through forwarding cells whose fact is still empty, once the facts
    /// are settled: they read slots no store writes.
    pub(super) fn unwritten_loads(&mut self, m: &mut Meter) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        for i in 0..self.cells.loads.len() {
            m.tick(1)?;
            let Some(&(me, ptr)) = self.cells.loads.get(i) else {
                break;
            };
            if self.facts.get(me as usize) != Some(&PtrFact::BOTTOM) {
                continue;
            }
            let pf = self.get(ptr, m)?;
            let roots = self.sets.get(pf.roots);
            if self.cells.nowhere(roots) || self.cells.facts.forwards(roots) {
                out.push(me);
            }
        }
        Ok(out)
    }
}

/// What the verification learns about one alloca.
#[derive(Default)]
struct Use {
    /// The cell's arrays, where it folds: its slots and its bytes are places.
    folds: Option<Rc<Folds>>,
    /// Exact pointer slots, with the pointer type accessed there.
    slots: BTreeMap<i64, TypeId>,
    /// The pointer type of a pointer access at an unknown offset.
    wild: Option<TypeId>,
    /// Some pointer access at an unknown offset is not proven to lie at a multiple of the
    /// pointer's size.
    wild_unaligned: bool,
    /// The bytes of each data access, `[lo, hi)`, ordered, each once.
    data: BTreeSet<(i64, i64)>,
    /// Some data access has bytes that are not translation-time constants.
    data_unknown: bool,
    /// The bytes of each zero fill into the cell at a constant offset, `[lo, hi)`, ordered, each
    /// once: null over the pointer slots they cover (module doc).
    zero: BTreeSet<(i64, i64)>,
    /// Some pointer access is of a thread pointer, and some of a pointer of another space.
    thread: bool,
    other: bool,
    /// One slot is accessed as two pointer types.
    retyped: bool,
    /// Reached otherwise than through its disciplined accesses.
    open: bool,
}

/// What is learnt about alloca `a`, charged when it is its first.
fn use_of<'u>(
    cx: &Cx<'_>,
    uses: &'u mut BTreeMap<InstId, Use>,
    a: InstId,
    m: &mut Meter,
) -> Result<&'u mut Use, Error> {
    if !uses.contains_key(&a) {
        m.charge(map_entry_bytes::<InstId, Use>())?;
    }
    Ok(uses.entry(a).or_insert_with(|| Use {
        folds: cx.cells.folds(a).cloned(),
        ..Use::default()
    }))
}

/// Whether some thread or threadgroup pointer is stored into an alloca that does not forward it, or
/// loaded through a pointer that is null alone: memory holds no such pointer, so its store and its
/// load are refused (`lower::access`).
pub(super) fn loses(cx: &mut Cx<'_>, body: &Body, m: &mut Meter) -> Result<bool, Error> {
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Load { ptr, .. } = &inst.kind else {
            continue;
        };
        if cx.in_arena(Value::Inst(id)) && cx.in_arena(*ptr) {
            let f = cx.get(*ptr, m)?;
            if cx.sets.get(f.roots) == [Root::Null] {
                return Ok(true);
            }
        }
    }
    // The first stores are those of pointers' bits, which are data where no cell forwards them.
    for i in cx.cells.bit_stores.len()..cx.cells.stores.len() {
        m.tick(1)?;
        let Some(&(val, ptr)) = cx.cells.stores.get(i) else {
            break;
        };
        if !cx.in_arena(val) {
            continue;
        }
        let f = cx.get(ptr, m)?;
        let roots = cx.sets.get(f.roots);
        let cell = roots.iter().any(|r| matches!(r, Root::Alloca(_)));
        if cell && !cx.cells.facts.forwards(roots) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Start the second analysis (module doc), with the cells folded whose elements repeat; `false`, and
/// nothing changed, where it has been done.
pub(super) fn fold(cx: &mut Cx<'_>, body: &Body, m: &mut Meter) -> Result<bool, Error> {
    if cx.cells.fine {
        return Ok(false);
    }
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Alloca { ty, count, .. } = &inst.kind else {
            continue;
        };
        if let Some(folds) = Folds::of(cx, *ty, cx.const_index(*count), m)? {
            m.charge(map_entry_bytes::<InstId, Rc<Folds>>())?;
            m.charge(folds.retained_bytes())?;
            cx.cells.folds.insert(id, Rc::new(folds));
        }
    }
    cx.cells.fine = true;
    let facts = &mut cx.cells.facts;
    let held = facts.open.len() + facts.pooled.len() + facts.mixed.len();
    m.release(held * map_entry_bytes::<InstId, ()>());
    facts.open.clear();
    facts.pooled.clear();
    facts.mixed.clear();
    facts.all_open = false;
    Ok(true)
}

/// List in [`Cells`] the pointer accesses forwarding reads: the stores, loads, copies and zero
/// fills of pointers, and what moves a pointer as its bits. Only a function that holds an alloca
/// has a use for them.
pub(super) fn list_accesses(cx: &mut Cx<'_>, body: &Body, m: &mut Meter) -> Result<(), Error> {
    // The pointer stores and loads forwarding reads, found once; a store of a pointer's bits stores
    // that pointer when its cells forward.
    let bit_stores = bit_stores(cx, body, m)?;
    grow(&mut cx.cells.stores, bit_stores.len(), m)?;
    for &(_, _, p, ptr) in &bit_stores {
        cx.cells.stores.push((p, ptr));
    }
    cx.cells.bit_stores = bit_stores;
    // And a pointer-word load is a load of the pointer its `inttoptr`s are.
    let word_loads = word_loads(cx, body, m)?;
    for (addr, casts) in word_loads.values() {
        for &c in casts {
            if let Some(me) = cx.ptr_index(Value::Inst(c)) {
                grow(&mut cx.cells.loads, 1, m)?;
                cx.cells.loads.push((me as u32, *addr));
            }
        }
    }
    cx.cells.word_loads = word_loads;
    // And a copy of pointer bits is a slot copy of their 8 bytes where its cells forward.
    let bit_copies = bit_copies(cx, body, m)?;
    grow(&mut cx.cells.copies, bit_copies.len(), m)?;
    for &(l, s) in &bit_copies {
        if let (Some(InstKind::Load { ptr: src, .. }), Some(InstKind::Store { ptr: dst, .. })) = (
            body.insts.get(l).map(|i| &i.kind),
            body.insts.get(s).map(|i| &i.kind),
        ) {
            cx.cells.copies.push((*dst, *src, 8));
        }
    }
    cx.cells.bit_copies = bit_copies;
    // And the pointers data may carry into a pool.
    cx.cells.escapes = escapes(cx, body, m)?;
    for (id, inst) in body.insts.iter() {
        match &inst.kind {
            InstKind::Store { val, ptr, .. } if cx.space_of_value(*val).is_some() => {
                grow(&mut cx.cells.stores, 1, m)?;
                cx.cells.stores.push((*val, *ptr));
            }
            InstKind::Load { ptr, .. } if cx.space_of(inst.ty).is_some() => {
                if let Some(me) = cx.ptr_index(Value::Inst(id)) {
                    grow(&mut cx.cells.loads, 1, m)?;
                    cx.cells.loads.push((me as u32, *ptr));
                }
            }
            InstKind::Cast {
                op: CastOp::PtrToInt,
                v,
            } if cx.space_of_value(*v) == Some(AddrSpace::Thread) => {
                grow(&mut cx.cells.spills, 1, m)?;
                cx.cells.spills.push((id, *v));
            }
            InstKind::Cast {
                op: CastOp::IntToPtr,
                ..
            } if cx.space_of(inst.ty) == Some(AddrSpace::Thread) => {
                if let Some(me) = cx.ptr_index(Value::Inst(id)) {
                    grow(&mut cx.cells.made, 1, m)?;
                    cx.cells.made.push(me as u32);
                }
            }
            InstKind::Call(call) => {
                if let Some(copy) = constant_copy(cx, call) {
                    grow(&mut cx.cells.copies, 1, m)?;
                    cx.cells.copies.push(copy);
                }
                // A zero fill writes null over the cell slots it covers.
                if let Some(fill) = zero_fill(cx, call) {
                    grow(&mut cx.cells.zero_fills, 1, m)?;
                    cx.cells.zero_fills.push(fill);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The allocas that pointers are stored into or loaded from and that the final facts of this
/// round show are not closed (module doc), in order: every such alloca when some access goes
/// through a thread-space pointer that may be `Dynamic`; and the closed ones whose slots are not
/// disciplined that become pools. An alloca no pointer access reaches needs no verdict:
/// forwarding only changes pointer loads.
pub(super) fn verify(cx: &mut Cx<'_>, body: &Body, m: &mut Meter) -> Result<Verdict, Error> {
    m.release(
        cx.cells.facts.bits.len() * map_entry_bytes::<InstId, Value>()
            + cx.cells.facts.words.len() * map_entry_bytes::<InstId, InstId>(),
    );
    cx.cells.facts.bits.clear();
    cx.cells.facts.words.clear();
    if cx.cells.facts.all_open {
        return Ok(Verdict::default());
    }
    let bits = pointer_bits(cx, m)?;
    let words = pointer_words(cx, m)?;
    let copied = bit_copy_ends(cx, body, m)?;
    let held = held_insertions(cx, body, m)?;
    let result = verify_round(cx, body, &bits, &words, &copied, &held, m);
    m.release(held.len() * map_entry_bytes::<InstId, ()>());
    drop(held);
    let copied_bytes = copied.0.len() * map_entry_bytes::<InstId, Vec<CopyEnds>>()
        + copied.1.len() * map_entry_bytes::<InstId, InstId>();
    drop(copied);
    m.release(copied_bytes);
    let (by_store, by_cast) = bits;
    m.release(
        by_store.len() * map_entry_bytes::<InstId, InstId>()
            + by_cast.len() * map_entry_bytes::<InstId, (Value, bool)>(),
    );
    let failed = result?;
    for (c, (p, all)) in by_cast {
        if all {
            m.charge(map_entry_bytes::<InstId, Value>())?;
            cx.cells.facts.bits.insert(c, p);
        }
    }
    for (l, c) in words {
        cx.cells.facts.words.insert(l, c);
    }
    Ok(failed)
}

/// The copies of pointer bits that are slot copies under this round's facts: by load, the ends
/// of each of its stores' copies when every one of them is a slot copy; and each store's load.
type BitCopies = (BTreeMap<InstId, Vec<CopyEnds>>, BTreeMap<InstId, InstId>);

fn bit_copy_ends(cx: &mut Cx<'_>, body: &Body, m: &mut Meter) -> Result<BitCopies, Error> {
    let mut ends: BTreeMap<InstId, Option<Vec<CopyEnds>>> = BTreeMap::new();
    let mut stores = BTreeMap::new();
    let mut charged = 0usize;
    for i in 0..cx.cells.bit_copies.len() {
        m.tick(1)?;
        let Some(&(load, store)) = cx.cells.bit_copies.get(i) else {
            break;
        };
        let (dst, src) = match (body.insts.get(store), body.insts.get(load)) {
            (
                Some(Inst {
                    kind: InstKind::Store { ptr: d, .. },
                    ..
                }),
                Some(Inst {
                    kind: InstKind::Load { ptr: s, .. },
                    ..
                }),
            ) => (*d, *s),
            _ => return Err(super::invariant("a bit copy that is no load and store")),
        };
        m.charge(map_entry_bytes::<InstId, InstId>())?;
        stores.insert(store, load);
        let end = cx.copy_endpoints(dst, src, POINTER_BYTES, m)?;
        if !ends.contains_key(&load) {
            m.charge(map_entry_bytes::<InstId, Vec<CopyEnds>>())?;
            charged += map_entry_bytes::<InstId, Vec<CopyEnds>>();
        }
        let e = ends.entry(load).or_insert_with(|| Some(Vec::new()));
        match (e.as_mut(), end) {
            (Some(v), Some(c)) => {
                grow(v, 1, m)?;
                v.push(c);
            }
            _ => *e = None,
        }
    }
    let whole: BTreeMap<InstId, Vec<CopyEnds>> = ends
        .into_iter()
        .filter_map(|(l, e)| Some((l, e?)))
        .collect();
    m.release(charged.saturating_sub(whole.len() * map_entry_bytes::<InstId, Vec<CopyEnds>>()));
    Ok((whole, stores))
}

/// The pointer-word loads whose address forwards under this round's facts, each with its first
/// `inttoptr` (charged as [`CellFacts::words`] holds them).
fn pointer_words(cx: &mut Cx<'_>, m: &mut Meter) -> Result<BTreeMap<InstId, InstId>, Error> {
    use std::ops::Bound::{Excluded, Unbounded};
    let mut out = BTreeMap::new();
    // Walk the loads by key, reading each entry in place: `cx.get` needs the context mutably.
    let mut next = cx.cells.word_loads.keys().next().copied();
    while let Some(l) = next {
        m.tick(1)?;
        next = cx
            .cells
            .word_loads
            .range((Excluded(l), Unbounded))
            .next()
            .map(|(k, _)| *k);
        let entry = cx.cells.word_loads.get(&l).and_then(|(a, cs)| {
            let thread = cs.iter().all(|c| cx.in_thread(Value::Inst(*c)));
            Some((*a, *cs.first()?, thread))
        });
        let Some((addr, c, thread)) = entry else {
            continue;
        };
        let f = cx.get(addr, m)?;
        if f != PtrFact::BOTTOM && cx.cells.facts.carries(cx.sets.get(f.roots), thread) {
            m.charge(map_entry_bytes::<InstId, InstId>())?;
            out.insert(l, c);
        }
    }
    Ok(out)
}

/// The stores of pointer bits by store (each naming its `ptrtoint`), and each such `ptrtoint`
/// with its pointer and whether every store of it lands in forwarding cells, under this round's
/// facts.
type Bits = (BTreeMap<InstId, InstId>, BTreeMap<InstId, (Value, bool)>);

fn pointer_bits(cx: &mut Cx<'_>, m: &mut Meter) -> Result<Bits, Error> {
    let mut by_store = BTreeMap::new();
    let mut by_cast: BTreeMap<InstId, (Value, bool)> = BTreeMap::new();
    for i in 0..cx.cells.bit_stores.len() {
        m.tick(1)?;
        let Some(&(store, c, p, addr)) = cx.cells.bit_stores.get(i) else {
            break;
        };
        let f = cx.get(addr, m)?;
        let thread = cx.in_thread(p);
        let forwards = f != PtrFact::BOTTOM && cx.cells.facts.carries(cx.sets.get(f.roots), thread);
        m.charge(map_entry_bytes::<InstId, InstId>())?;
        by_store.insert(store, c);
        match by_cast.get_mut(&c) {
            Some(e) => e.1 &= forwards,
            None => {
                m.charge(map_entry_bytes::<InstId, (Value, bool)>())?;
                by_cast.insert(c, (p, forwards));
            }
        }
    }
    Ok((by_store, by_cast))
}

/// The `insertvalue`s whose aggregate stays a value (module doc): every use of it, and of each
/// aggregate built on it, is an `extractvalue`, the aggregate operand of an `insertvalue`, or an
/// incoming value of a `phi` of such aggregates. One work unit per instruction and per aggregate
/// that leaves; the set is charged to the ledger, which [`verify`] returns.
fn held_insertions(cx: &Cx<'_>, body: &Body, m: &mut Meter) -> Result<BTreeSet<InstId>, Error> {
    let types = cx.e.module.types();
    // An `insertvalue` or a `phi` of an aggregate that holds a pointer.
    let builds = |v: Value| match v {
        Value::Inst(c) => body.insts.get(c).is_some_and(|i| {
            matches!(i.kind, InstKind::InsertValue { .. } | InstKind::Phi { .. })
                && types.get(i.ty).is_some_and(Type::is_aggregate)
                && types.holds_pointer(i.ty)
        }),
        _ => false,
    };
    // The aggregates some use takes out of SSA, and those still to follow to what they are built on.
    let mut left: BTreeSet<InstId> = BTreeSet::new();
    let mut work: Vec<InstId> = Vec::new();
    let mut grown = 0usize;
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let keeps = |v: Value| match &inst.kind {
            InstKind::ExtractValue { agg, .. } | InstKind::InsertValue { agg, .. } => *agg == v,
            // A `phi` of an aggregate that holds a pointer is itself such an aggregate.
            InstKind::Phi { .. } => true,
            _ => false,
        };
        let mut found = Ok(());
        inst.kind.for_each_value(|v| {
            if found.is_err() || !builds(v) || keeps(v) {
                return;
            }
            if let Value::Inst(c) = v {
                found = leave(c, (&mut left, &mut work, &mut grown), m);
            }
        });
        found?;
    }
    // An aggregate built on one that leaves leaves with it.
    while let Some(c) = work.pop() {
        m.tick(1)?;
        let (agg, incoming) = match body.insts.get(c).map(|i| &i.kind) {
            Some(InstKind::InsertValue { agg, .. }) => (Some(*agg), &[][..]),
            Some(InstKind::Phi { incoming, .. }) => (None, &incoming[..]),
            _ => (None, &[][..]),
        };
        for v in agg.into_iter().chain(incoming.iter().map(|(v, _)| *v)) {
            if let (Value::Inst(a), true) = (v, builds(v)) {
                leave(a, (&mut left, &mut work, &mut grown), m)?;
            }
        }
    }
    m.release(grown);
    let mut held = BTreeSet::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if matches!(inst.kind, InstKind::InsertValue { .. })
            && builds(Value::Inst(id))
            && !left.contains(&id)
        {
            m.charge(map_entry_bytes::<InstId, ()>())?;
            held.insert(id);
        }
    }
    m.release(left.len() * map_entry_bytes::<InstId, ()>());
    Ok(held)
}

/// Record that aggregate `c` leaves SSA ([`held_insertions`]): new, it is charged to the ledger and
/// queued to follow.
fn leave(
    c: InstId,
    (left, work, grown): (&mut BTreeSet<InstId>, &mut Vec<InstId>, &mut usize),
    m: &mut Meter,
) -> Result<(), Error> {
    if left.insert(c) {
        m.charge(map_entry_bytes::<InstId, ()>())?;
        push_working(work, c, grown, m)?;
    }
    Ok(())
}

/// [`verify`]'s walk of one round, with the round's pointer bits. Its working tables are
/// returned to the ledger when it returns ([`Round::charged`]).
fn verify_round(
    cx: &mut Cx<'_>,
    body: &Body,
    bits: &Bits,
    words: &BTreeMap<InstId, InstId>,
    ends: &BitCopies,
    held: &BTreeSet<InstId>,
    m: &mut Meter,
) -> Result<Verdict, Error> {
    let mut round = Round::default();
    let r = round.walk(cx, body, (bits, words, ends, held), m);
    m.release(round.charged());
    r
}

/// The working tables of one [`verify_round`]: the cells' uses, the slot copies, and an operand
/// buffer, charged to the ledger as they grow.
#[derive(Default)]
struct Round {
    uses: BTreeMap<InstId, Use>,
    copies: Vec<(CopyEnds, i64)>,
    operands: Vec<Value>,
    /// The bytes `copies` and `operands` charged as they grew.
    grown: usize,
}

/// What a round reads besides the body: the pointer bits, the pointer words, the bit copies, and
/// the insertions into aggregates that stay values.
type RoundInputs<'r> = (
    &'r Bits,
    &'r BTreeMap<InstId, InstId>,
    &'r BitCopies,
    &'r BTreeSet<InstId>,
);

impl Round {
    /// The ledger bytes the tables hold: every cell's entry, exact slot, data range, and zero
    /// range as its insertion charged it (each is charged once, when it is new), and the vectors' growth.
    fn charged(&self) -> usize {
        let range = tree_bytes(1, std::mem::size_of::<(i64, i64)>());
        let contents: usize = self
            .uses
            .values()
            .map(|u| {
                u.slots
                    .len()
                    .saturating_mul(map_entry_bytes::<i64, TypeId>())
                    .saturating_add(u.data.len().saturating_mul(range))
                    .saturating_add(u.zero.len().saturating_mul(range))
            })
            .fold(0, usize::saturating_add);
        self.uses
            .len()
            .saturating_mul(map_entry_bytes::<InstId, Use>())
            .saturating_add(contents)
            .saturating_add(self.grown)
    }

    fn walk(
        &mut self,
        cx: &mut Cx<'_>,
        body: &Body,
        ((by_store, by_cast), words, (copy_ends, copy_stores), held): RoundInputs<'_>,
        m: &mut Meter,
    ) -> Result<Verdict, Error> {
        // The pointer a store of pointer bits stores, when it is a store of that pointer.
        let bits_stored = |store: InstId| {
            let c = by_store.get(&store)?;
            by_cast.get(c).filter(|e| e.1).map(|e| e.0)
        };
        let uses = &mut self.uses;
        let mut aliased = false;
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            // A `memset`, `memcpy`, or `memmove` touches its pointers' bytes as data: a copy that
            // reaches a pointer slot moves or clobbers the pointer, so it opens the cell through the
            // slot discipline, and one that stays clear of the slots keeps it. A copy between
            // forwarding cells at constant offsets is instead a slot copy, settled below.
            if let InstKind::Call(call) = &inst.kind {
                if let Some((pointers, len)) = memory_intrinsic(cx, call) {
                    // A zero fill into forwarding cells at a constant offset writes null over the
                    // slots it covers, not data (module doc).
                    if note_zeros(cx, uses, call, m)? {
                        continue;
                    }
                    if let Some(copy) = slot_copy(cx, call, m)? {
                        for c in copy.0.src.iter().chain(&copy.0.dst) {
                            use_of(cx, uses, c.cell, m)?;
                        }
                        push_working(&mut self.copies, copy, &mut self.grown, m)?;
                        continue;
                    }
                    for (i, &v) in call.args.iter().enumerate() {
                        if i < pointers {
                            note_data(cx, uses, &mut aliased, v, len, m)?;
                        } else {
                            open_roots(cx, uses, v, m)?;
                        }
                    }
                    continue;
                }
            }
            // A copy of pointer bits between forwarding cells is a slot copy of its 8 bytes,
            // settled with the others; its load and stores access no slot themselves.
            if let Some(ends) = copy_ends.get(&id) {
                for e in ends {
                    for c in e.src.iter().chain(&e.dst) {
                        use_of(cx, uses, c.cell, m)?;
                    }
                    push_working(
                        &mut self.copies,
                        (e.clone(), POINTER_BYTES),
                        &mut self.grown,
                        m,
                    )?;
                }
                continue;
            }
            if copy_stores
                .get(&id)
                .is_some_and(|l| copy_ends.contains_key(l))
            {
                continue;
            }
            match &inst.kind {
                // A pointer-word load through forwarding cells is a load of the pointer its
                // `inttoptr`s are: an access of each of their types.
                InstKind::Load { ptr, .. } if words.contains_key(&id) => {
                    // Each `inttoptr` by its index, read in place (`note_access` needs the context).
                    let cast = |cx: &Cx<'_>, k: usize| {
                        cx.cells
                            .word_loads
                            .get(&id)
                            .and_then(|(_, cs)| cs.get(k))
                            .copied()
                    };
                    let mut k = 0;
                    while let Some(c) = cast(cx, k) {
                        k += 1;
                        let ty = body.insts.get(c).map(|i| i.ty).ok_or_else(|| {
                            super::invariant("a pointer word's inttoptr is missing")
                        })?;
                        note_access(cx, uses, &mut aliased, *ptr, ty, m)?;
                    }
                }
                InstKind::Load { ptr, .. } => {
                    note_access(cx, uses, &mut aliased, *ptr, inst.ty, m)?;
                }
                // A store of pointer bits into forwarding cells is a store of the pointer.
                InstKind::Store { ptr, .. } if bits_stored(id).is_some() => {
                    let p = bits_stored(id).unwrap_or(*ptr);
                    let ty = cx
                        .value_ty(p)
                        .ok_or_else(|| super::invariant("a stored pointer without a type"))?;
                    note_access(cx, uses, &mut aliased, *ptr, ty, m)?;
                }
                InstKind::Store { val, ptr, .. } => {
                    let ty = cx
                        .value_ty(*val)
                        .ok_or_else(|| super::invariant("a stored value without a type"))?;
                    note_access(cx, uses, &mut aliased, *ptr, ty, m)?;
                    if cx.space_of(ty).is_some() {
                        let pf = cx.get(*ptr, m)?;
                        if !cx.cells.facts.forwards(cx.sets.get(pf.roots)) {
                            open_roots(cx, uses, *val, m)?;
                        }
                    }
                }
                InstKind::Gep { .. }
                | InstKind::Phi { .. }
                | InstKind::Select { .. }
                | InstKind::Freeze(_)
                | InstKind::ICmp { .. }
                | InstKind::Cast {
                    op: CastOp::Bitcast,
                    ..
                } => {}
                // Pointer bits stored only into forwarding cells: the stores are the pointer's.
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    ..
                } if by_cast.get(&id).is_some_and(|e| e.1) => {}
                // A thread pointer's integer reaches no memory: a pointer made of one is one of those
                // that leak, or `Dynamic`, which opens every alloca (module doc, **Spilled
                // pointers**).
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                } if cx.space_of_value(*v) == Some(AddrSpace::Thread) => {}
                // A pointer inserted into an aggregate that stays a value reaches only the
                // extractions of it, which are the pointer itself (module doc).
                InstKind::InsertValue { .. } if held.contains(&id) => {}
                other => {
                    // Any other operand use reaches the memory it points to: an atomic, a call, an
                    // aggregate.
                    let operands = &mut self.operands;
                    operands.clear();
                    let mut count = 0usize;
                    other.for_each_value(|_| count += 1);
                    super::grow_working(operands, count, &mut self.grown, m)?;
                    other.for_each_value(|v| operands.push(v));
                    for &v in operands.iter() {
                        if cx.space_of_value(v) == Some(AddrSpace::Thread) {
                            let f = cx.get(v, m)?;
                            if cx.sets.get(f.roots).contains(&Root::Dynamic)
                                && matches!(
                                    other,
                                    InstKind::AtomicRmw { .. }
                                        | InstKind::CmpXchg { .. }
                                        | InstKind::Call(_)
                                )
                            {
                                aliased = true;
                            }
                        }
                        open_roots(cx, uses, v, m)?;
                    }
                }
            }
        }
        settle_copies(uses, &self.copies, m)?;
        let mut out = Verdict::default();
        for (a, u) in uses.iter() {
            m.tick(1)?;
            if cx.cells.facts.open.contains(a) || !u.pointers() {
                continue;
            }
            if aliased {
                grow(&mut out.open, 1, m)?;
                out.open.push(*a);
                continue;
            }
            let pooled = cx.cells.facts.pooled.contains(a);
            if !pooled && disciplined(u, m)? {
                continue;
            }
            // Folded, its accesses meet: the next round reads it as a cell that does not fold.
            if u.folds.is_some() {
                grow(&mut out.unfolded, 1, m)?;
                out.unfolded.push(*a);
                continue;
            }
            // A cell reached only through its accesses whose slots are not disciplined forwards
            // as a pool when every thread pointer it holds is an arena pointer and it holds one; a
            // pool that this round's facts show reached otherwise, or holding another thread
            // pointer, opens (module doc). One with pointers of other spaces too is a pool in the
            // second analysis alone, where its elements did not fold. Its slots hold those pointers'
            // facts until the next round reads them as data, so until then the stores tell.
            let mixed = u.other && !cx.cells.facts.mixed.contains(a);
            let pool = !u.open
                && u.thread
                && match (u.other && !cx.cells.fine, mixed) {
                    (true, _) => false,
                    (_, true) => stores_arena(cx, *a, m)?,
                    _ => arena_only(cx, *a, m)?,
                };
            if pool && (!pooled || mixed) {
                grow(&mut out.pooled, 1, m)?;
                out.pooled.push((*a, u.other));
            } else if !pool {
                grow(&mut out.open, 1, m)?;
                out.open.push(*a);
            }
        }
        Ok(out)
    }
}

/// What one round's verification finds ([`verify`]).
#[derive(Default)]
pub(super) struct Verdict {
    /// The allocas it opens.
    pub(super) open: Vec<InstId>,
    /// The allocas that forward as pools from the next round, each with whether it holds pointers of
    /// other spaces too.
    pub(super) pooled: Vec<(InstId, bool)>,
    /// The cells that fold no more from the next round.
    pub(super) unfolded: Vec<InstId>,
}

impl Verdict {
    /// The round's facts stand: nothing opens, no pool is new and every fold holds.
    pub(super) fn holds(&self) -> bool {
        self.open.is_empty() && self.pooled.is_empty() && self.unfolded.is_empty()
    }

    /// The ledger bytes the lists hold.
    pub(super) fn bytes(&self) -> usize {
        (self.open.capacity() + self.unfolded.capacity())
            .saturating_mul(std::mem::size_of::<InstId>())
            .saturating_add(
                (self.pooled.capacity()).saturating_mul(std::mem::size_of::<(InstId, bool)>()),
            )
    }
}

/// Whether every thread pointer stored into cell `a` is an arena pointer, as [`arena_only`] asks of its
/// contents. One work unit per store and per root.
fn stores_arena(cx: &mut Cx<'_>, a: InstId, m: &mut Meter) -> Result<bool, Error> {
    for i in 0..cx.cells.stores.len() {
        m.tick(1)?;
        let Some(&(val, ptr)) = cx.cells.stores.get(i) else {
            break;
        };
        let into = cx.get(ptr, m)?;
        if !cx.in_thread(val) || !cx.sets.get(into.roots).contains(&Root::Alloca(a)) {
            continue;
        }
        let held = cx.get(val, m)?;
        if !in_arena_only(cx.sets.get(held.roots), m)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `roots` are all of a thread pointer in the arena: null, a stack allocation, or `Dynamic`.
fn in_arena_only(roots: &[Root], m: &mut Meter) -> Result<bool, Error> {
    m.tick(u32::try_from(roots.len()).unwrap_or(u32::MAX))?;
    let arena = |r: &Root| matches!(r, Root::Null | Root::Alloca(_) | Root::Dynamic);
    Ok(roots.iter().all(arena))
}

/// Whether every pointer cell `a` holds this round is an arena pointer of the thread space: null,
/// a stack allocation, or `Dynamic` (some arena offset). A table parameter, a global, or an
/// intrinsic's pointer has another representation. One work unit per slot's content and per root.
fn arena_only(cx: &Cx<'_>, a: InstId, m: &mut Meter) -> Result<bool, Error> {
    let all = (a, Slot::At(i64::MIN))..=(a, Slot::Any);
    for (_, x) in cx.cells.contents.range(all) {
        m.tick(1)?;
        if !in_arena_only(cx.sets.get(x.roots), m)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The thread-space pointers in `body` that an instruction turns into data or hands to code no
/// cell sees ([`Cells::escapes`]): every thread-space operand of an instruction other than a load
/// or store (whose stored pointer the store pass follows), an address computation (`getelementptr`,
/// `bitcast`, `phi`, `select`, `freeze`), a compare, or a call of an `air.*` or `llvm.*` intrinsic
/// (whose pointer operands are memory it reads or writes). One work unit per instruction and per
/// operand.
fn escapes(cx: &Cx<'_>, body: &Body, m: &mut Meter) -> Result<Vec<Value>, Error> {
    let mut out = Vec::new();
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::Load { .. }
            | InstKind::Store { .. }
            | InstKind::Gep { .. }
            | InstKind::Phi { .. }
            | InstKind::Select { .. }
            | InstKind::Freeze(_)
            | InstKind::ICmp { .. }
            | InstKind::Cast {
                op: CastOp::Bitcast,
                ..
            } => continue,
            InstKind::Call(call)
                if matches!(call.callee, Callee::Air { .. } | Callee::Llvm { .. }) =>
            {
                continue
            }
            _ => {}
        }
        let mut found = Ok(());
        inst.kind.for_each_value(|v| {
            if found.is_err() || cx.space_of_value(v) != Some(AddrSpace::Thread) {
                return;
            }
            found = m
                .tick(1)
                .map_err(Error::from)
                .and_then(|()| grow(&mut out, 1, m))
                .map(|()| out.push(v));
        });
        found?;
    }
    Ok(out)
}

/// The candidates of `body` that some use reads other than as `allowed` lets it: `allowed(id, inst,
/// c)` says whether instruction `id` may read candidate `c`, asked for each operand that is one
/// until one use may not. One work unit per instruction; the set is on the ledger while the walk
/// fills it.
fn observed(
    body: &Body,
    candidate: impl Fn(InstId) -> bool,
    mut allowed: impl FnMut(InstId, &Inst, InstId, &mut Meter) -> Result<bool, Error>,
    m: &mut Meter,
) -> Result<BTreeSet<InstId>, Error> {
    let entry = map_entry_bytes::<InstId, ()>();
    let mut observed: BTreeSet<InstId> = BTreeSet::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let mut found = Ok(());
        inst.kind.for_each_value(|v| {
            let Value::Inst(c) = v else {
                return;
            };
            if found.is_err() || !candidate(c) || observed.contains(&c) {
                return;
            }
            found = allowed(id, inst, c, m).and_then(|may| {
                if !may {
                    m.charge(entry)?;
                    observed.insert(c);
                }
                Ok(())
            });
        });
        found?;
    }
    m.release(observed.len() * entry);
    Ok(observed)
}

/// The stores of pointer bits in `body`: each plain store whose value is a `ptrtoint` of a pointer
/// to an integer of the pointer's store size, every use of which is the value of a plain store;
/// `(store, ptrtoint, pointer, address)`.
fn bit_stores(
    cx: &Cx<'_>,
    body: &Body,
    m: &mut Meter,
) -> Result<Vec<(InstId, InstId, Value, Value)>, Error> {
    let mut casts: BTreeMap<InstId, Value> = BTreeMap::new();
    let mut charged = 0usize;
    let mut out = Vec::new();
    let mut find = |charged: &mut usize| -> Result<(), Error> {
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Cast {
                op: CastOp::PtrToInt,
                v,
            } = &inst.kind
            else {
                continue;
            };
            let Some(pty) = cx.value_ty(*v).filter(|t| cx.space_of(*t).is_some()) else {
                continue;
            };
            let (Some(a), Some(b)) = (cx.layouts.store_size(pty), cx.layouts.store_size(inst.ty))
            else {
                continue;
            };
            if a == b {
                m.charge(map_entry_bytes::<InstId, Value>())?;
                *charged += map_entry_bytes::<InstId, Value>();
                casts.insert(id, *v);
            }
        }
        if casts.is_empty() {
            return Ok(());
        }
        // A use other than a plain store's value observes the integer.
        let stored = |id: InstId, inst: &Inst, c: InstId, m: &mut Meter| -> Result<bool, Error> {
            let InstKind::Store {
                ptr, atomic: None, ..
            } = &inst.kind
            else {
                return Ok(false);
            };
            if let Some(&p) = casts.get(&c) {
                grow(&mut out, 1, m)?;
                out.push((id, c, p, *ptr));
            }
            Ok(true)
        };
        let observed = observed(body, |c| casts.contains_key(&c), stored, m)?;
        out.retain(|(_, c, _, _)| !observed.contains(c));
        Ok(())
    };
    let found = find(&mut charged);
    m.release(charged);
    found?;
    Ok(out)
}

/// The pointer-word loads of `body`: each plain integer load whose every use is an `inttoptr` that
/// round-trips it (`provenance::round_trip`: to a pointer of the load's store size), with its
/// address and those `inttoptr`s.
fn word_loads(
    cx: &Cx<'_>,
    body: &Body,
    m: &mut Meter,
) -> Result<BTreeMap<InstId, (Value, Vec<InstId>)>, Error> {
    // The round trips, by the load they read.
    let mut out: BTreeMap<InstId, (Value, Vec<InstId>)> = BTreeMap::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Cast {
            op: CastOp::IntToPtr,
            v: Value::Inst(l),
        } = &inst.kind
        else {
            continue;
        };
        let Some(ptr) = super::round_trip(cx.e, cx.layouts, body, Value::Inst(*l), inst.ty) else {
            continue;
        };
        if !out.contains_key(l) {
            m.charge(map_entry_bytes::<InstId, (Value, Vec<InstId>)>())?;
        }
        let e = out.entry(*l).or_insert((ptr, Vec::new()));
        grow(&mut e.1, 1, m)?;
        e.1.push(id);
    }
    if out.is_empty() {
        return Ok(out);
    }
    // A load with any other use is an integer.
    let trip = |id: InstId, _: &Inst, l: InstId, _: &mut Meter| -> Result<bool, Error> {
        Ok(out.get(&l).is_some_and(|(_, cs)| cs.contains(&id)))
    };
    let observed = observed(body, |l| out.contains_key(&l), trip, m)?;
    for l in observed {
        if let Some((_, cs)) = out.remove(&l) {
            m.release(
                map_entry_bytes::<InstId, (Value, Vec<InstId>)>()
                    + cs.capacity() * std::mem::size_of::<InstId>(),
            );
        }
    }
    Ok(out)
}

/// The copies of pointer bits in `body`: `(load, store)` for each store whose value is a plain
/// integer load of a pointer's store size, every use of which is the value of a plain store.
fn bit_copies(cx: &Cx<'_>, body: &Body, m: &mut Meter) -> Result<Vec<(InstId, InstId)>, Error> {
    let mut loads: BTreeSet<InstId> = BTreeSet::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Load {
            volatile: false,
            atomic: None,
            ..
        } = &inst.kind
        else {
            continue;
        };
        let int = matches!(
            cx.e.module.types().get(inst.ty),
            Some(crate::air::ir::Type::Int(_))
        );
        if int && cx.layouts.store_size(inst.ty) == Some(POINTER_BYTES as u64) {
            m.charge(map_entry_bytes::<InstId, ()>())?;
            loads.insert(id);
        }
    }
    let mut out = Vec::new();
    if loads.is_empty() {
        return Ok(out);
    }
    let stored = |id: InstId, inst: &Inst, l: InstId, m: &mut Meter| -> Result<bool, Error> {
        let plain = matches!(
            inst.kind,
            InstKind::Store {
                volatile: false,
                atomic: None,
                ..
            }
        );
        if plain {
            grow(&mut out, 1, m)?;
            out.push((l, id));
        }
        Ok(plain)
    };
    let observed = observed(body, |l| loads.contains(&l), stored, m)?;
    out.retain(|(l, _)| !observed.contains(l));
    m.release(loads.len() * map_entry_bytes::<InstId, ()>());
    Ok(out)
}

/// The slot copy a `memcpy` or `memmove` call is, if it is one: a translation-time constant length
/// between two pointers into forwarding cells at constant offsets.
fn slot_copy(
    cx: &mut Cx<'_>,
    call: &Call,
    m: &mut Meter,
) -> Result<Option<(CopyEnds, i64)>, Error> {
    let Some((dst, src, len)) = constant_copy(cx, call) else {
        return Ok(None);
    };
    let Ok(len) = i64::try_from(len) else {
        return Ok(None);
    };
    Ok((cx.copy_endpoints(dst, src, len, m)?).map(|ends| (ends, len)))
}

/// Settle the slot copies. A copy moves each source pointer slot that lies wholly inside its bytes
/// to the destination slot at the same distance from the copy's start, so those slots become the
/// destination's too, with their pointer types (to a fixpoint, for chains of copies). A copy is
/// disciplined when neither side has a pointer access at an unknown offset, no pointer slot of
/// either side straddles the copied bytes' ends, and each destination slot inside them is a slot of
/// every source cell at the same distance, of the same type: the copy then moves pointers onto
/// pointer slots and data onto data. Any other copy opens the cells it touches through its bytes,
/// as the data access it then is: a cell that is open, or that a copy cannot keep closed, makes
/// each of its copies a data access of the other side's copied bytes, repeated until no more cells
/// open.
fn settle_copies(
    uses: &mut BTreeMap<InstId, Use>,
    copies: &[(CopyEnds, i64)],
    m: &mut Meter,
) -> Result<(), Error> {
    if copies.is_empty() {
        return Ok(());
    }
    // The destination slots each copy implies.
    loop {
        let mut changed = false;
        for (ends, len) in copies {
            m.tick(1)?;
            let mut moved: Vec<(i64, TypeId)> = Vec::new();
            let mut moved_bytes = 0usize;
            let placed = (|| {
                for to in &ends.dst {
                    moved.clear();
                    for from in &ends.src {
                        let Some(u) = uses.get(&from.cell) else {
                            continue;
                        };
                        for (&o, &ty) in &u.slots {
                            m.tick(1)?;
                            for past in from.held(o, *len) {
                                m.tick(1)?;
                                if let Slot::At(t) = to.slot(past) {
                                    push_working(&mut moved, (t, ty), &mut moved_bytes, m)?;
                                }
                            }
                        }
                    }
                    let Some(u) = uses.get_mut(&to.cell) else {
                        continue;
                    };
                    for &(t, ty) in &moved {
                        m.tick(1)?;
                        match u.slots.get(&t) {
                            Some(&had) if had == ty => {}
                            Some(_) => u.open = true,
                            None => {
                                m.charge(map_entry_bytes::<i64, TypeId>())?;
                                u.slots.insert(t, ty);
                                changed = true;
                            }
                        }
                    }
                }
                Ok::<(), Error>(())
            })();
            m.release(moved_bytes);
            placed?;
        }
        if !changed {
            break;
        }
    }
    let mut kept = Kept::default();
    let settled = kept.settle(uses, copies, m);
    m.release(kept.charged);
    settled
}

/// Which copies are data accesses and which cells are disciplined, as [`settle_copies`] settles
/// them: the working tables, charged to the ledger as they grow.
#[derive(Default)]
struct Kept {
    /// Whether each copy is a data access of its bytes.
    data: Vec<bool>,
    /// Whether each cell of a copy is disciplined ([`disciplined`]): read once, then kept as data
    /// accesses are added to the cell.
    cells: BTreeMap<InstId, bool>,
    /// The ledger bytes the tables hold.
    charged: usize,
}

impl Kept {
    /// Mark the copies that do not keep their cells closed as data accesses, and add their
    /// bytes to both sides' data, until no more cells open.
    fn settle(
        &mut self,
        uses: &mut BTreeMap<InstId, Use>,
        copies: &[(CopyEnds, i64)],
        m: &mut Meter,
    ) -> Result<(), Error> {
        // Copies that keep their cells closed; the others are data accesses.
        for (ends, len) in copies {
            m.tick(1)?;
            let data = !copy_disciplined(uses, ends, *len, m)?;
            push_working(&mut self.data, data, &mut self.charged, m)?;
        }
        for (ends, _) in copies {
            for End { cell: c, .. } in ends.src.iter().chain(&ends.dst) {
                m.tick(1)?;
                if self.cells.contains_key(c) {
                    continue;
                }
                let Some(u) = uses.get(c) else { continue };
                let kept = disciplined(u, m)?;
                m.charge(map_entry_bytes::<InstId, bool>())?;
                self.charged = self
                    .charged
                    .saturating_add(map_entry_bytes::<InstId, bool>());
                self.cells.insert(*c, kept);
            }
        }
        loop {
            let mut changed = false;
            for (i, (ends, len)) in copies.iter().enumerate() {
                m.tick(1)?;
                let mut broken = self.data.get(i).copied().unwrap_or(true);
                for c in ends.src.iter().chain(&ends.dst) {
                    if broken {
                        break;
                    }
                    m.tick(1)?;
                    broken = self.cells.get(&c.cell) == Some(&false);
                }
                if !broken {
                    continue;
                }
                if let Some(d) = self.data.get_mut(i) {
                    if !*d {
                        *d = true;
                        changed = true;
                    }
                }
                for End { cell, at, .. } in ends.src.iter().chain(&ends.dst) {
                    let hi = at.saturating_add(*len);
                    m.tick(1)?;
                    let Some(u) = uses.get_mut(cell) else {
                        continue;
                    };
                    if !note_range(u, (*at, hi), m)? {
                        continue;
                    }
                    // One more data access leaves a disciplined cell disciplined when it keeps
                    // clear of every pointer slot, and of a wild access, which no data may meet
                    // ([`disciplined`]).
                    if let Some(k) = self.cells.get_mut(cell) {
                        if *k && (u.wild.is_some() || !clear_of_slots(u, *at, hi)) {
                            *k = false;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return Ok(());
            }
        }
    }
}

/// Whether one copy moves pointer slots onto pointer slots and data onto data ([`settle_copies`]):
/// one work unit per cell, per slot, and per destination slot it reads.
fn copy_disciplined(
    uses: &BTreeMap<InstId, Use>,
    ends: &CopyEnds,
    len: i64,
    m: &mut Meter,
) -> Result<bool, Error> {
    for c in ends.src.iter().chain(&ends.dst) {
        m.tick(1)?;
        let Some(u) = uses.get(&c.cell).filter(|u| u.wild.is_none()) else {
            return Ok(false);
        };
        // No slot straddles either end of the copied bytes.
        for &o in u.slots.keys() {
            m.tick(1)?;
            if c.cuts(o, 0) || c.cuts(o, len) {
                return Ok(false);
            }
        }
    }
    // Every destination slot inside the copied bytes is a slot of every source cell.
    for to in &ends.dst {
        let Some(u) = uses.get(&to.cell) else {
            return Ok(false);
        };
        // A cell that does not fold has the slots between the copy's ends alone to read.
        let inside = match to.folds {
            Some(_) => u.slots.range(..),
            None => u.slots.range(to.at..to.at.saturating_add(len)),
        };
        for (&q, &ty) in inside {
            m.tick(1)?;
            for from in &ends.src {
                m.tick(1)?;
                let Some(held) = uses.get(&from.cell) else {
                    return Ok(false);
                };
                for past in to.held(q, len) {
                    m.tick(1)?;
                    let Slot::At(pre) = from.slot(past) else {
                        return Ok(false);
                    };
                    if held.slots.get(&pre) != Some(&ty) {
                        return Ok(false);
                    }
                }
            }
        }
    }
    Ok(true)
}

impl Use {
    /// Some pointer is stored into or loaded from the alloca: only then does forwarding matter.
    fn pointers(&self) -> bool {
        self.wild.is_some() || !self.slots.is_empty()
    }
}

/// Whether one alloca's accesses keep its pointer slots apart from each other and from its data:
/// one work unit per slot and per data access it reads.
fn disciplined(u: &Use, m: &mut Meter) -> Result<bool, Error> {
    if u.open || u.retyped {
        return Ok(false);
    }
    if let Some(w) = u.wild {
        if !u.data.is_empty() || u.data_unknown {
            return Ok(false);
        }
        // A zero fill beside them covers whole slots: every access at an unknown offset lies at
        // a multiple of the pointer's size, and so does each end of every fill.
        let whole = |&(lo, hi): &(i64, i64)| {
            lo.rem_euclid(POINTER_BYTES) == 0 && hi.rem_euclid(POINTER_BYTES) == 0
        };
        if !u.zero.is_empty() && (u.wild_unaligned || !u.zero.iter().all(whole)) {
            return Ok(false);
        }
        for t in u.slots.values() {
            m.tick(1)?;
            if *t != w {
                return Ok(false);
            }
        }
        return fills_cover_slots(u, m);
    }
    if u.data_unknown {
        return Ok(false);
    }
    let mut last: Option<i64> = None;
    for &o in u.slots.keys() {
        m.tick(1)?;
        if last.is_some_and(|l| o.saturating_sub(l) < POINTER_BYTES) {
            return Ok(false);
        }
        last = Some(o);
    }
    // Every data access keeps clear of every pointer slot.
    for &(lo, hi) in &u.data {
        m.tick(1)?;
        if !clear_of_slots(u, lo, hi) {
            return Ok(false);
        }
    }
    fills_cover_slots(u, m)
}

/// Whether every zero fill of `u` covers each exact pointer slot wholly or not at all.
fn fills_cover_slots(u: &Use, m: &mut Meter) -> Result<bool, Error> {
    for &(lo, hi) in &u.zero {
        m.tick(1)?;
        if lo >= hi {
            continue;
        }
        for &o in u
            .slots
            .range(lo.saturating_sub(POINTER_BYTES - 1)..hi)
            .map(|(o, _)| o)
        {
            m.tick(1)?;
            if o < lo || o.saturating_add(POINTER_BYTES) > hi {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether data bytes `[lo, hi)` keep clear of every pointer slot of `u`: the slot nearest below
/// their end does.
fn clear_of_slots(u: &Use, lo: i64, hi: i64) -> bool {
    places(u.folds.as_ref(), lo, hi)
        .into_iter()
        .all(|(lo, hi)| {
            (u.slots.range(..hi).next_back())
                .is_none_or(|(&o, _)| o.saturating_add(POINTER_BYTES) <= lo)
        })
}

/// Add data bytes `[lo, hi)` to `u`'s data accesses, charging a new entry to the ledger; whether
/// they were new.
fn note_range(u: &mut Use, (lo, hi): (i64, i64), m: &mut Meter) -> Result<bool, Error> {
    let mut new = false;
    for range in places(u.folds.as_ref(), lo, hi) {
        if !u.data.contains(&range) {
            m.charge(tree_bytes(1, std::mem::size_of::<(i64, i64)>()))?;
            new |= u.data.insert(range);
        }
    }
    Ok(new)
}

/// The store size of a pointer (the AIR datalayout's `p:64`).
pub(super) const POINTER_BYTES: i64 = 8;

/// Record an access of type `ty` through `ptr`.
fn note_access(
    cx: &mut Cx<'_>,
    uses: &mut BTreeMap<InstId, Use>,
    aliased: &mut bool,
    ptr: Value,
    ty: TypeId,
    m: &mut Meter,
) -> Result<(), Error> {
    if cx.space_of_value(ptr) != Some(AddrSpace::Thread) {
        return Ok(());
    }
    let f = cx.get(ptr, m)?;
    let roots = cx.sets.get(f.roots).to_vec();
    if roots.contains(&Root::Dynamic) {
        *aliased = true;
    }
    let pointer = cx.space_of(ty).is_some();
    let size = cx.layouts.store_size(ty);
    // A pointer moved through an address that does not forward is lost to every cell it reaches.
    let thread = cx.space_of(ty) == Some(AddrSpace::Thread);
    let lost = pointer && !cx.cells.facts.carries(&roots, thread);
    for r in roots {
        let Root::Alloca(a) = r else { continue };
        let mixed = cx.cells.facts.mixed.contains(&a);
        let u = use_of(cx, uses, a, m)?;
        u.thread |= thread;
        u.other |= pointer && !thread;
        // A pool holds another space's pointer as data.
        if lost && mixed && !thread {
            continue;
        }
        if lost {
            u.open = true;
        } else if pointer {
            if size != Some(POINTER_BYTES as u64) {
                u.open = true;
                continue;
            }
            match cx.place(a, f) {
                Slot::At(o) => {
                    if !u.slots.contains_key(&o) {
                        m.charge(map_entry_bytes::<i64, TypeId>())?;
                    }
                    u.retyped |= u.slots.insert(o, ty).is_some_and(|t| t != ty);
                }
                Slot::Any => {
                    u.retyped |= u.wild.replace(ty).is_some_and(|t| t != ty);
                    u.wild_unaligned |= (1i64 << f.align) < POINTER_BYTES;
                }
            }
        } else if cx.e.module.types().holds_pointer(ty) {
            u.open = true;
        } else {
            match cx.extent(a, f, size) {
                Extent::Empty => {}
                Extent::Span { lo, hi } => {
                    note_range(u, (lo, hi), m)?;
                }
                Extent::Unknown => u.data_unknown = true,
            }
        }
    }
    Ok(())
}

/// The copy `call` is when it is a `memcpy` or `memmove` of a translation-time constant length
/// between two thread-space pointers: `(destination, source, length)`.
fn constant_copy(cx: &Cx<'_>, call: &Call) -> Option<(Value, Value, u64)> {
    let (2, Some(len)) = memory_intrinsic(cx, call)? else {
        return None;
    };
    let [dst, src, ..] = call.args[..] else {
        return None;
    };
    let thread = |v| cx.space_of_value(v) == Some(AddrSpace::Thread);
    (thread(dst) && thread(src)).then_some((dst, src, len))
}

/// The zero fill `call` is when it is a `memset` of zero bytes of a translation-time constant,
/// non-zero length into thread memory: `(address, length)` (module doc).
fn zero_fill(cx: &Cx<'_>, call: &Call) -> Option<(Value, u64)> {
    let (1, Some(len)) = memory_intrinsic(cx, call)? else {
        return None;
    };
    let [dst, fill, ..] = call.args[..] else {
        return None;
    };
    let zero = cx.const_index(fill) == Some(0);
    (zero && len > 0 && cx.space_of_value(dst) == Some(AddrSpace::Thread)).then_some((dst, len))
}

/// Record the zero bytes `call` writes when it is a zero fill into forwarding cells at a
/// translation-time constant offset; whether it is.
fn note_zeros(
    cx: &mut Cx<'_>,
    uses: &mut BTreeMap<InstId, Use>,
    call: &Call,
    m: &mut Meter,
) -> Result<bool, Error> {
    let Some((ptr, len)) = zero_fill(cx, call) else {
        return Ok(false);
    };
    let f = cx.get(ptr, m)?;
    let Some(filled) = cx.zero_bytes(f, len) else {
        return Ok(false);
    };
    for (a, lo, hi) in filled {
        let u = use_of(cx, uses, a, m)?;
        for range in places(u.folds.as_ref(), lo, hi) {
            if !u.zero.contains(&range) {
                m.charge(tree_bytes(1, std::mem::size_of::<(i64, i64)>()))?;
                u.zero.insert(range);
            }
        }
    }
    Ok(true)
}

/// The pointer operands (the first `n`) of a memory intrinsic and its byte count when that is a
/// translation-time constant; `None` for any other call.
fn memory_intrinsic(cx: &Cx<'_>, call: &Call) -> Option<(usize, Option<u64>)> {
    let n = match &call.callee {
        Callee::Llvm {
            op: LlvmIntrinsic::Memset { .. },
            ..
        } => 1,
        Callee::Llvm {
            op: LlvmIntrinsic::Memcpy { .. },
            ..
        } => 2,
        _ => return None,
    };
    let len = call
        .args
        .get(2)
        .and_then(|&l| cx.const_index(l))
        .and_then(|l| u64::try_from(l).ok());
    Some((n, len))
}

/// Record a data access of `len` bytes (unknown when `None`) through `ptr`.
fn note_data(
    cx: &mut Cx<'_>,
    uses: &mut BTreeMap<InstId, Use>,
    aliased: &mut bool,
    ptr: Value,
    len: Option<u64>,
    m: &mut Meter,
) -> Result<(), Error> {
    if cx.space_of_value(ptr) != Some(AddrSpace::Thread) {
        return Ok(());
    }
    let f = cx.get(ptr, m)?;
    let roots = cx.sets.get(f.roots).to_vec();
    if roots.contains(&Root::Dynamic) {
        *aliased = true;
    }
    for r in roots {
        let Root::Alloca(a) = r else { continue };
        let u = use_of(cx, uses, a, m)?;
        match cx.extent(a, f, len) {
            Extent::Empty => {}
            Extent::Span { lo, hi } => {
                note_range(u, (lo, hi), m)?;
            }
            Extent::Unknown => u.data_unknown = true,
        }
    }
    Ok(())
}

/// Open every alloca pointer operand `v` may reach.
fn open_roots(
    cx: &mut Cx<'_>,
    uses: &mut BTreeMap<InstId, Use>,
    v: Value,
    m: &mut Meter,
) -> Result<(), Error> {
    if cx.space_of_value(v) != Some(AddrSpace::Thread) {
        return Ok(());
    }
    let f = cx.get(v, m)?;
    for r in cx.sets.get(f.roots).to_vec() {
        if let Root::Alloca(a) = r {
            use_of(cx, uses, a, m)?.open = true;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter() -> Meter {
        crate::pipeline::testing::meter()
    }

    /// Cell `x` (instruction 0) holds a pointer slot at 0 and `data` data accesses of four bytes
    /// past it; cell `y` (instruction 1) is empty. `copies` copies of `x`'s first 8 bytes into
    /// `y` each move the slot onto `y`'s slot 0, so each keeps both cells closed. Settled, the
    /// work units charged.
    fn settle(copies: usize, data: i64) -> u64 {
        let (x, y) = (InstId::new(0), InstId::new(1));
        let ty = TypeId::new(7);
        let mut cell = Use::default();
        cell.slots.insert(0, ty);
        for i in 0..data {
            cell.data.insert((8 + 4 * i, 12 + 4 * i));
        }
        let mut uses = BTreeMap::from([(x, cell), (y, Use::default())]);
        let end = |cell| End {
            cell,
            at: 0,
            folds: None,
        };
        let copy = CopyEnds {
            src: vec![end(x)],
            dst: vec![end(y)],
        };
        let copies = vec![(copy, 8); copies];
        let mut m = meter();
        settle_copies(&mut uses, &copies, &mut m).expect("settle");
        assert_eq!(
            m.ledger(),
            map_entry_bytes::<i64, TypeId>() as u64,
            "y's slot alone"
        );
        let (Some(xu), Some(yu)) = (uses.get(&x), uses.get(&y)) else {
            panic!("the cells");
        };
        assert_eq!(yu.slots.get(&0), Some(&ty), "the copy moved the slot");
        let mut check = meter();
        assert!(disciplined(xu, &mut check).expect("x") && disciplined(yu, &mut check).expect("y"));
        m.work()
    }

    /// Settling slot copies is metered by what it reads. A cell's data accesses are read once, so
    /// 1024 more of them in the copied cell cost at least 1024 units and at most a few per access
    /// whether 64 or 1024 copies read the cell. Checks that read every slot and data access of both
    /// cells again per copy and round, unticked, would charge 1024 more data accesses nothing.
    #[test]
    fn settling_slot_copies_reads_each_cell_s_data_once_and_charges_it() {
        for copies in [64, 1024] {
            let (few, many) = (settle(copies, 0), settle(copies, 1024));
            assert!(
                many >= few + 1024,
                "{copies} copies: {many} units against {few}"
            );
            assert!(
                many <= few + 2 * 1024,
                "{copies} copies: {many} units against {few}"
            );
        }
    }

    /// A data access already noted is noted once: the cell's accesses are an ordered set, and a
    /// copy that breaks adds its bytes to each side once, whatever the number of rounds or
    /// copies (each lookup a search, not a scan).
    #[test]
    fn a_broken_copy_adds_its_bytes_once() {
        let (x, y) = (InstId::new(0), InstId::new(1));
        let ty = TypeId::new(7);
        let mut cell = Use::default();
        cell.slots.insert(0, ty);
        let wild = Use {
            wild: Some(ty),
            ..Use::default()
        };
        let mut uses = BTreeMap::from([(x, cell), (y, wild)]);
        let end = |cell, at| End {
            cell,
            at,
            folds: None,
        };
        let copy = CopyEnds {
            src: vec![end(x, 16)],
            dst: vec![end(y, 0)],
        };
        let copies = vec![(copy, 8); 32];
        let mut m = meter();
        settle_copies(&mut uses, &copies, &mut m).expect("settle");
        let (Some(xu), Some(yu)) = (uses.get(&x), uses.get(&y)) else {
            panic!("the cells");
        };
        assert_eq!(xu.data.iter().copied().collect::<Vec<_>>(), vec![(16, 24)]);
        assert_eq!(yu.data.iter().copied().collect::<Vec<_>>(), vec![(0, 8)]);
        assert!(disciplined(xu, &mut m).expect("x"));
        assert!(
            !disciplined(yu, &mut m).expect("y"),
            "data met a wild access"
        );
    }
}
