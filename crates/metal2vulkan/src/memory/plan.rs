//! `MemoryPlan`: slots, arenas, typed allocas, constant globals, the blob.
//!
//! [`analyze_memory`] runs the provenance analysis ([`super::provenance`]) over the specialized
//! entry and turns its facts into the plan every memory leaf reads:
//!
//! - **Representations**: the [`Repr`] of every pointer value, which `select` demotes it to. A
//!   buffer pointer is wide exactly when one of its roots is in the root component of `Dynamic`
//!   (`super::roots::wide_roots`), so a pointer and its operands share one width. A buffer slot
//!   root whose pointer escapes (stored as a value, or `ptrtoint`) stays static, and its stored or
//!   converted address is `SlotGuestBase` plus its displacement; a program-scope constant's is wide. Such a slot's window is `Whole`
//!   when its own accesses give none.
//! - **Slots**: every buffer or argument-buffer parameter an instruction reaches, and every
//!   accessed element of a buffer table (an `array_ref` of buffers), with its access set, its
//!   proven [`Window`], and whether it needs its guest base (`PushField::SlotGuestBase`:
//!   `ptrtoint`, a stored pointer, or a cross-root compare). The slot's form and view kind are
//!   `select`'s; the plan only states the facts.
//! - **Threadgroup arena**: static threadgroup globals first, each at its own alignment, then the
//!   `[[threadgroup(n)]]` parameter regions, whose lengths are specialization inputs. The static
//!   size is exactly the sum of the allocations plus alignment padding: no sink word.
//! - **Typed threadgroup objects**: a kernel's static threadgroup global whose every access is a
//!   plain load or store of exactly the subobject at its offset shape, and whose pointers merge
//!   with no other root, escape or are stored, is a `Workgroup` variable of its own type out of the
//!   arena, its leaves in their held forms, where the kernel has no regions or imageblock, no
//!   threadgroup pointer of unknown root, and the held objects fit the device's limit
//!   (`Planner::typed_threadgroup`).
//! - **Private arena and typed allocas**: an alloca whose every access is a plain load or store of
//!   exactly the subobject at its offset shape, whose pointers never merge with another root or
//!   escape, and whose type holds no pointer, is typed, while the function's typed objects stay
//!   within their room (`alloca::Room`); every other alloca has a place in the private arena. A
//!   pointer-holding alloca is a pointer cell: a closed one holds each stored pointer in its
//!   lowered representation, an open one a buffer pointer as its 8-byte guest address.
//! - **Constant globals**: a closed, type-consistent constant is a `Private` variable with its
//!   initializer, unless it would take the function's typed objects past their room
//!   (`alloca::Room`); any other one is placed in the **constant blob**, a `Private` array of
//!   the module (`memory::blob`).
//!
//! Every refusal of a represented construct belongs to the family that lowers it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::abi_index::AbiIndex;
use super::alloca::{self, Room, Strides, TypedSize};
use super::provenance::{
    self, grow, imageblock_cell, indices_of, twos, CellFacts, Class, ConstForm, Extent,
    HandleClass, Indices, OffsetRange, PrivForm, Provenance, Repr, Root, RootSetId, RootSets,
    RootUse, Shape, ALIGN_LOG_CAP,
};
use super::window;
use crate::air::abi::{self, AbiInt, ImageblockArg, ImageblockKind, ParamRole};
use crate::air::ir::{
    AddrSpace, CastOp, Const, ConstExpr, ConstId, Global, GlobalId, InstId, InstKind, Type, TypeId,
    TypeLayouts, Value, ValueId, ValueIndex,
};
use crate::air::Entry;
use crate::budget::{tree_bytes, vec_bytes, Meter};
use crate::device::DeviceProfile;
use crate::error::{invariant, AccessCause, Error, Feature, ImageblockCause, Limit, Unsupported};
use crate::pipeline::interface::{AccessSet, Window};
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};

/// One buffer slot the entry reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    pub slot: SlotRef,
    /// The entry parameter bound to the slot.
    pub param: u32,
    /// For an element of a buffer-table parameter, the element: the slot is `first + element` of
    /// the table's argument-table range. `None` for a buffer parameter.
    pub element: Option<u32>,
    pub space: AddrSpace,
    /// An argument buffer (`air.indirect_buffer`).
    pub argument_buffer: bool,
    /// What the function's accesses do (an atomic reads and writes).
    pub access: AccessSet,
    /// What the function's accesses through a dynamic root may do to the slot: a slot whose
    /// address escapes may come back as a loaded or converted
    /// pointer, which every access of the dynamic root may be. It writes where some such access
    /// writes, and reads where some reads or writes: a store through a device address merges its
    /// partial words with two atomics, which read the word they modify, and whether one does is
    /// known only at its emission. Empty for a slot whose address does not escape. The stage
    /// interface reports it beside [`SlotPlan::access`]; lowering reads only `access`.
    pub wide: AccessSet,
    /// Some access is an atomic read-modify-write.
    pub atomic: bool,
    /// The proven window; `None` when the slot is never accessed.
    pub window: Option<Window>,
    /// The slot's guest base address is observed.
    pub guest_base: bool,
    /// The function may keep the slot's address past its run: a pointer into the slot, or into the
    /// buffer table it is an element of, becomes an integer, is stored into memory that is not
    /// followed or is an atomic's value, or goes to an operation that records it or may
    /// ([`RootUse::escapes`], [`RootUse::handed`]). A pointer the function only accesses memory
    /// through, compares, or holds in a private cell and loads back is not kept; where one that may
    /// be any of several is kept, each of them is. No lowering reads it, and no artifact holds it
    /// (`Device::kept_buffer_addresses`).
    pub kept: bool,
}

/// An object in an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArenaObject {
    Global(GlobalId),
    Alloca(InstId),
}

/// One statically sized object of an arena, at its byte offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArenaEntry {
    pub object: ArenaObject,
    pub offset: u64,
    pub size: u64,
    pub align: u64,
}

/// A `[[threadgroup(n)]]` parameter region: its length is the pipeline's threadgroup memory
/// length for `index`, a specialization input, so it follows the static entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DynamicRegion {
    pub param: u32,
    pub index: u32,
    pub align: u64,
}

/// A kernel's explicit imageblock: `width · height` cells `cell_bytes` apart (the larger of
/// `air.imageblock_data_size` and the widest access through a cell pointer, rounded up to
/// `air.arg_type_align_size`, so every cell is as aligned as the first), the extent the compute
/// encoder sets, so it follows the `[[threadgroup(n)]]` regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageblockRegion {
    pub param: u32,
    pub cell_bytes: u32,
}

/// The layout of one arena: exact sizes, no sink word.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArenaLayout {
    /// The static objects, in object order whatever order they were placed in.
    pub entries: Vec<ArenaEntry>,
    /// The end of the static objects (that of the last one placed).
    pub static_size: u64,
    /// The static objects lie where Metal places them (the threadgroup arena's): an integer address
    /// names a byte of them. Metal's placement of an arena's objects is otherwise unobservable.
    pub metal_layout: bool,
    pub dynamic: Vec<DynamicRegion>,
    /// The threadgroup arena's imageblock, last.
    pub imageblock: Option<ImageblockRegion>,
    /// Why the threadgroup arena has no imageblock where the entry's imageblock parameters give
    /// it none: the cause a use of the imageblock refuses with (`lower::access::imageblock`).
    pub imageblock_refused: Option<ImageblockCause>,
    /// The arena keeps its first word ([`NULL_WORD`] bytes) for the null pointer: no object lies
    /// at offset 0, so a pointer into it that may be null is null at offset 0, the value zero
    /// bytes hold. The private arena keeps it when some pointer into it may be null
    /// (`lower::access::local`).
    pub null_word: bool,
    /// Some pointer into the threadgroup arena may be null: a pointer's value is its offset plus
    /// [`NULL_BELOW`], so null is 0 there too, and an access takes the bias off again. No byte is
    /// kept for it, as a kernel may fill the whole of the device's threadgroup memory.
    pub null_below: bool,
    /// The private arena lives in device memory the runtime owns, one slot a thread
    /// (`RuntimeFact::PrivateArena`), not in the driver's scratch: a kernel's private memory past
    /// the floor ([`Planner::private_memory`]).
    pub device: bool,
}

impl ArenaLayout {
    /// How far a pointer's value lies above its offset.
    pub fn bias(&self) -> u32 {
        if self.null_below {
            NULL_BELOW
        } else {
            0
        }
    }

    /// Place `object` of `size` bytes at the next offset aligned to `align`. The private arena
    /// places its objects in object order (instruction order), each strictly after the last
    /// placed, so [`ArenaLayout::entry`] is a search; placing one at or before the last is an
    /// invariant violation.
    fn place(
        &mut self,
        object: ArenaObject,
        size: u64,
        align: u64,
        m: &mut Meter,
    ) -> Result<u64, Error> {
        if self.entries.last().is_some_and(|e| e.object >= object) {
            return Err(invariant("an arena object placed out of order"));
        }
        self.push(object, size, align, m)
    }

    /// Place `object` of `size` bytes at the next offset aligned to `align`, in any order.
    fn push(
        &mut self,
        object: ArenaObject,
        size: u64,
        align: u64,
        m: &mut Meter,
    ) -> Result<u64, Error> {
        let offset = round_up(self.static_size, align).ok_or_else(too_large)?;
        let end = offset.checked_add(size).ok_or_else(too_large)?;
        grow(&mut self.entries, 1, m)?;
        self.static_size = end;
        self.entries.push(ArenaEntry {
            object,
            offset,
            size,
            align,
        });
        Ok(offset)
    }

    /// The arena of `objects` (object, size, alignment) placed in their order, each at the next
    /// offset aligned to its alignment from 0 (the threadgroup arena's, in Metal's order), its
    /// entries then sorted into object order so [`ArenaLayout::entry`] is a search (one sort; the
    /// offsets are unchanged). An object placed twice is an invariant violation.
    fn in_placement_order(
        objects: &[(ArenaObject, u64, u64)],
        m: &mut Meter,
    ) -> Result<ArenaLayout, Error> {
        let mut arena = ArenaLayout::default();
        for &(object, size, align) in objects {
            m.tick(1)?;
            arena.push(object, size, align, m)?;
        }
        arena.entries.sort_unstable_by_key(|e| e.object);
        if arena
            .entries
            .windows(2)
            .any(|w| matches!(w, [a, b] if a.object == b.object))
        {
            return Err(invariant("an arena object placed twice"));
        }
        Ok(arena)
    }

    /// The entry of `object`: a binary search, the entries being in object order
    /// ([`ArenaLayout::place`]).
    pub fn entry(&self, object: ArenaObject) -> Option<&ArenaEntry> {
        let at = self
            .entries
            .binary_search_by_key(&object, |e| e.object)
            .ok()?;
        self.entries.get(at)
    }
}

/// The bytes an arena keeps for the null pointer ([`ArenaLayout::null_word`]): one word.
pub const NULL_WORD: u64 = 4;

/// How far a pointer's value lies above its offset in a threadgroup arena some pointer into which
/// may be null ([`ArenaLayout::null_below`]): past null's 0, and a multiple of every alignment.
pub const NULL_BELOW: u32 = 256;

/// The least alignment of Metal's static threadgroup objects: a `uchar[3]` after a `ushort[5]`
/// at 0 lies at 12 (measured on an M3 Max and an M4).
const METAL_TG_ALIGN: u64 = 4;

/// The static threadgroup objects a constant or an instruction names ([`Planner::metal_order`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Named {
    None,
    One(GlobalId),
    /// Two or more.
    Many,
}

impl Named {
    /// What `self` and `other` name together.
    fn and(self, other: Named) -> Named {
        match (self, other) {
            (Named::None, x) | (x, Named::None) => x,
            (Named::One(a), Named::One(b)) if a == b => Named::One(a),
            _ => Named::Many,
        }
    }
}

/// A typed allocation: a `Function` variable of `count` elements of `ty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocaPlan {
    pub inst: InstId,
    pub ty: TypeId,
    pub count: u64,
    /// Its simdgroup matrices hold only fragments, and it holds each as its lane's two elements
    /// (`alloca::TypedNode::Fragment`).
    pub fragments: bool,
}

/// A typed threadgroup object: a static threadgroup global held as a `Workgroup` variable of its
/// own type (`memory::alloca`'s typed shape, each leaf in its held form), out of the arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedPlan {
    pub global: GlobalId,
    pub ty: TypeId,
    /// The variable's bytes of workgroup memory, an upper bound
    /// ([`super::alloca::TypedTy::held_bytes`] rounded up to 16), its sink leaf included.
    pub bytes: u64,
    /// The flat form of an object some access indexes at an offset that is not one constant
    /// (`RootUse::indexed`): its type a nest of arrays over one scalar or vector leaf, declared as
    /// `leaves + 1` leaves, the last the sink (`lower::access::local`).
    pub flat: Option<FlatShared>,
}

/// A typed threadgroup object declared flat ([`SharedPlan::flat`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlatShared {
    /// The leaf: the scalar or vector type the nest of arrays holds.
    pub leaf: TypeId,
    /// The object's leaves: the product of its arrays' lengths.
    pub leaves: u32,
    /// The leaf's size in Metal's layout, a power of two.
    pub leaf_bytes: u32,
}

/// Where a program-scope constant, or a thread-local global, lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstGlobalForm {
    /// A `Private` variable with its initializer, accessed by typed access chains: a constant's,
    /// which nothing writes, or a thread-local global's (`Global::thread_local`), which each
    /// thread holds and writes as its own, from the initializer, as Metal runs it.
    Private,
    /// At `offset` in the constant blob.
    Blob { offset: u64 },
}

/// One program-scope constant the entry reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConstGlobalPlan {
    pub global: GlobalId,
    pub form: ConstGlobalForm,
}

/// The steps from a constant address to the constant it lies in.
const ADDRESS_STEPS: usize = 64;

/// The constant blob: the initializers of every blob-form constant at their offsets. The bytes are
/// allocated once at their final length and shared, by selection and the artifact, without a copy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstantBlob {
    pub bytes: Arc<[u8]>,
    /// Where in `bytes` a constant holds the address of another, sorted: the 64-bit word there is
    /// the other's offset in `bytes`, to which whoever holds the bytes adds their address. Only the
    /// pipeline's hold any.
    pub addresses: Arc<[u32]>,
    /// The pipeline holds the bytes, a multiple of 16 of them, in memory the function reads at a
    /// pushed address, not the module (`memory::blob`, `Planner::const_globals`).
    pub device: bool,
}

/// The program-scope constants placed ([`Planner::place_consts`]): each one's form, and the
/// initializer, type and offset of each in the blob, `len` bytes long.
#[derive(Default)]
struct PlacedConsts {
    globals: Vec<ConstGlobalPlan>,
    blob: Vec<(ConstId, TypeId, usize)>,
    len: usize,
    /// The offset of each constant another holds the address of.
    pointed: BTreeMap<GlobalId, u64>,
}

/// The memory plan of one entry.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub values: ValueIndex,
    /// The datalayout of every AIR type (GEP strides, store sizes, and struct field offsets for
    /// the access leaves).
    pub layouts: TypeLayouts,
    /// By `ValueId`; `Some` exactly for pointer values (arguments, instructions, and the pointer
    /// constants instructions use).
    pub repr: Vec<Option<Repr>>,
    /// The interned root sets `repr` names.
    pub sets: RootSets,
    /// The offset range of every pointer value and the base-2 logarithm of the alignment its
    /// offset is known to have (`PtrFact::align`), sorted by value.
    pub offsets: Vec<(ValueId, OffsetRange, u8)>,
    /// Buffer parameters some access of the function states a wider alignment for than their
    /// argument's, by parameter, each with that alignment's base-2 logarithm
    /// ([`stated_alignments`]).
    pub stated: Vec<(u32, u8)>,
    /// The device and constant pointer values, and those into the private arena, whose offset is a
    /// constant plus a dynamic multiple of each of some strides (`Shape::Strided`: one dynamic index a nested array level), with that
    /// base and those strides, sorted by value.
    pub strided: Vec<(ValueId, i64, Strides)>,
    /// The offset shape of every pointer value into a typed object, sorted by value: what typed
    /// the object's accesses, and so what each access's chain is made of.
    pub shapes: Vec<(ValueId, alloca::Shape)>,
    /// The root set of every pointer value, sorted by value (a representation names it only for
    /// buffer pointers and handles).
    pub root_sets: Vec<(ValueId, RootSetId)>,
    pub slots: Vec<SlotPlan>,
    /// Each slot's root (`Param` for a buffer parameter, `BufferElement` for an element of a
    /// buffer table) with its index in `slots`, sorted by root, so a root's slot is one search
    /// ([`MemoryPlan::slot_of_root`]).
    pub slot_roots: Vec<(Root, u32)>,
    pub tg_arena: ArenaLayout,
    /// The static threadgroup globals held as typed `Workgroup` objects, in global order, out of
    /// `tg_arena` ([`Planner::typed_threadgroup`]).
    pub typed_shared: Vec<SharedPlan>,
    /// The static part of Metal's own threadgroup layout, every static object at its place
    /// (Metal's `staticThreadgroupMemoryLength`): `tg_arena`'s own static part, or with typed
    /// objects the layout's that holds them too.
    pub tg_metal_static: u64,
    pub priv_arena: ArenaLayout,
    pub typed_allocas: Vec<AllocaPlan>,
    /// The bytes of private memory a thread holds where a driver backs it with scratch memory,
    /// which selection holds to the device's Function storage: the private arena (its pointers
    /// merge, escape, or reinterpret its bytes) unless it lives in device memory
    /// ([`ArenaLayout::device`]), and each typed alloca (a recursion's call stacks
    /// among them) and each constant held as a `Private` variable that some access indexes at run
    /// time, each at its allocation size, and the constant blob where it is the module's
    /// `Private` words (`memory::blob`) and some access reaches it at an offset only the run
    /// knows, at their size. An object reached only at constant offsets counts
    /// nothing: a driver holds its parts in registers. Nothing is shared between objects whose
    /// lives do not overlap, so the sum is conservative.
    pub private_bytes: u64,
    pub const_globals: Vec<ConstGlobalPlan>,
    /// Each constant global with its index in `const_globals`, sorted by global
    /// ([`MemoryPlan::const_global`]).
    pub const_index: Vec<(GlobalId, u32)>,
    pub blob: Option<ConstantBlob>,
    /// Which allocas forward the pointers stored into them (pointer cells).
    pub cells: CellFacts,
    /// The GEPs whose indices lowering holds to their arrays, sorted
    /// (`provenance::Provenance::held_geps`).
    pub held_geps: Vec<InstId>,
    /// What each GEP's run-time indices are known to be, sorted.
    pub indices: Vec<(InstId, Indices)>,
    /// The entry's bindings by parameter and layouts' members by offset, indexed once.
    pub abi: AbiIndex,
    /// The `<64 x T>` instructions that are simdgroup matrices' fragments, sorted
    /// (`memory::fragment`: elements 2..63 zero or undefined; [`MemoryPlan::is_fragment`]).
    pub fragment_values: Vec<InstId>,
}

impl MemoryPlan {
    /// Whether `<64 x T>` instruction `id` is a simdgroup matrix's fragment: its elements 2..63
    /// are zero or undefined (`memory::fragment`).
    pub fn is_fragment(&self, id: InstId) -> bool {
        self.fragment_values.binary_search(&id).is_ok()
    }

    /// The representation of `v`, if it is a pointer value.
    pub fn repr(&self, v: Value) -> Option<Repr> {
        let id = self.values.id(v)?;
        self.repr.get(id.index()).copied().flatten()
    }

    /// The roots of a root set.
    pub fn roots(&self, id: RootSetId) -> &[Root] {
        self.sets.get(id)
    }

    /// The offset range of pointer value `v` from its root.
    pub fn offset(&self, v: Value) -> Option<OffsetRange> {
        let id = self.values.id(v)?;
        let at = self
            .offsets
            .binary_search_by_key(&id, |(v, _, _)| *v)
            .ok()?;
        self.offsets.get(at).map(|(_, r, _)| *r)
    }

    /// The base-2 logarithm of a power of two (at most `ALIGN_LOG_CAP`) that divides every
    /// offset pointer value `v` may take from its roots (`PtrFact::align`); 0 for a value without
    /// a fact.
    pub fn offset_twos(&self, v: Value) -> u8 {
        let Some(id) = self.values.id(v) else {
            return 0;
        };
        self.offsets
            .binary_search_by_key(&id, |(v, _, _)| *v)
            .ok()
            .and_then(|at| self.offsets.get(at))
            .map_or(0, |(_, _, a)| *a)
    }

    /// The base-2 logarithm of a power of two (at most `ALIGN_LOG_CAP`) that divides the byte
    /// offset of root `r`'s first byte in the word memory an access of it reaches:
    ///
    /// - a buffer parameter's, its descriptor view's residual, which is congruent to the bind
    ///   offset modulo 16 (`memory::views::BASE_ALIGNMENT`): Metal binds a buffer at an offset that
    ///   is a multiple of the alignment of the data its function consumes, which AIR states as
    ///   `air.arg_type_align_size` (Metal's API validation fails a `float4 *` buffer bound at
    ///   offset 4: "must be a multiple of 16", `probes/vector_access_placement.m` in the
    ///   conformance crate);
    /// - a `[[threadgroup(n)]]` region's, its region's alignment;
    /// - an arena object's or a blob constant's, its offset;
    /// - the null root's, the cap: nothing is accessed there;
    /// - any other root's (a buffer table's element, a dynamic or an intrinsic's root), 0.
    ///
    /// Where `stated` (`LoweringInputs::stated_alignments`), a buffer parameter's is at least the
    /// alignment its accesses state ([`MemoryPlan::stated`]).
    pub fn base_twos(&self, e: &Entry, r: Root, stated: bool) -> u8 {
        match r {
            Root::Null => ALIGN_LOG_CAP,
            Root::Param(p) => match self.tg_arena.dynamic.iter().find(|d| d.param == p) {
                Some(d) => twos(i128::from(d.align)),
                None => {
                    let access = (self.stated.iter())
                        .find(|&&(param, _)| stated && param == p)
                        .map_or(0, |&(_, twos)| twos);
                    argument_twos(&self.abi, e, p).max(access)
                }
            },
            Root::Global(g) => {
                let object = ArenaObject::Global(g);
                let entry = self
                    .tg_arena
                    .entry(object)
                    .or_else(|| self.priv_arena.entry(object));
                match (entry, self.const_global(g).map(|c| c.form)) {
                    (Some(entry), _) => twos(i128::from(entry.offset)),
                    (None, Some(ConstGlobalForm::Blob { offset })) => twos(i128::from(offset)),
                    _ => 0,
                }
            }
            Root::Alloca(id) => self
                .priv_arena
                .entry(ArenaObject::Alloca(id))
                .map_or(0, |entry| twos(i128::from(entry.offset))),
            _ => 0,
        }
    }

    /// The alignment in bytes (at most 16) proven for every byte offset at which pointer value `v`
    /// reaches its word memory: the least over its roots' bases ([`MemoryPlan::base_twos`]) and
    /// its offset from them ([`MemoryPlan::offset_twos`]). An access's own `align` is not a proof:
    /// Metal places a `float4` whose address is a multiple of 4 and not of 16 at that address,
    /// though its AIR states `align 16`; where `stated`, it is one for its buffer's bind address,
    /// which the consumer then holds to it ([`MemoryPlan::base_twos`]).
    pub fn proven_align(&self, e: &Entry, v: Value, stated: bool) -> u64 {
        let roots = self.roots_of(v).unwrap_or(&[]);
        let base = roots
            .iter()
            .map(|r| self.base_twos(e, *r, stated))
            .min()
            .unwrap_or(0);
        1 << base.min(self.offset_twos(v))
    }

    /// `(base, strides)` when the offset of `v`, a device or constant pointer or one into the
    /// private arena, is `base` plus a dynamic multiple of each stride (`Shape::Strided`); `None`
    /// for any other shape.
    pub fn strided(&self, v: Value) -> Option<(i64, Strides)> {
        let id = self.values.id(v)?;
        let at = self
            .strided
            .binary_search_by_key(&id, |(v, _, _)| *v)
            .ok()?;
        self.strided
            .get(at)
            .map(|(_, base, strides)| (*base, *strides))
    }

    /// The offset shape of pointer value `v` into a typed object; `None` for any other value.
    pub fn shape(&self, v: Value) -> Option<alloca::Shape> {
        let id = self.values.id(v)?;
        let at = self.shapes.binary_search_by_key(&id, |(v, _)| *v).ok()?;
        self.shapes.get(at).map(|(_, shape)| *shape)
    }

    /// The roots pointer value `v` may point into.
    pub fn roots_of(&self, v: Value) -> Option<&[Root]> {
        let id = self.values.id(v)?;
        let at = self.root_sets.binary_search_by_key(&id, |(v, _)| *v).ok()?;
        self.root_sets.get(at).map(|(_, r)| self.sets.get(*r))
    }

    /// The slot index of buffer parameter `param` (a buffer table has one slot per accessed
    /// element instead; see [`MemoryPlan::slot_of_root`]).
    pub fn slot_of_param(&self, param: u32) -> Option<usize> {
        self.slot_of_root(Root::Param(param))
    }

    /// The slot index of buffer root `r`: a buffer parameter, or an element of a buffer table.
    /// `None` for every other root. A search of [`MemoryPlan::slot_roots`].
    pub fn slot_of_root(&self, r: Root) -> Option<usize> {
        if !matches!(r, Root::Param(_) | Root::BufferElement { .. }) {
            return None;
        }
        let at = self.slot_roots.binary_search_by_key(&r, |(k, _)| *k).ok()?;
        self.slot_roots.get(at).map(|(_, i)| *i as usize)
    }

    /// The plan of constant global `g`, when an instruction reaches it: a search of
    /// [`MemoryPlan::const_index`].
    pub fn const_global(&self, g: GlobalId) -> Option<&ConstGlobalPlan> {
        let at = self
            .const_index
            .binary_search_by_key(&g, |(k, _)| *k)
            .ok()?;
        let (_, i) = self.const_index.get(at)?;
        self.const_globals.get(*i as usize)
    }

    /// Whether the entry declares static threadgroup objects, in the arena or typed.
    pub fn has_static_threadgroup_objects(&self) -> bool {
        !self.tg_arena.entries.is_empty() || !self.typed_shared.is_empty()
    }

    /// The bytes of workgroup memory the typed threadgroup objects take ([`SharedPlan::bytes`]).
    pub fn typed_shared_bytes(&self) -> u64 {
        self.typed_shared
            .iter()
            .fold(0u64, |sum, s| sum.saturating_add(s.bytes))
    }

    /// The bytes the plan's tables hold, as the ledger charges them.
    pub fn retained_bytes(&self) -> usize {
        self.repr.capacity() * std::mem::size_of::<Option<Repr>>()
            + self.offsets.capacity() * std::mem::size_of::<(ValueId, OffsetRange, u8)>()
            + self.stated.capacity() * std::mem::size_of::<(u32, u8)>()
            + self.strided.capacity() * std::mem::size_of::<(ValueId, i64, Strides)>()
            + self.shapes.capacity() * std::mem::size_of::<(ValueId, alloca::Shape)>()
            + self.root_sets.capacity() * std::mem::size_of::<(ValueId, RootSetId)>()
            + self.sets.retained_bytes()
            + self.slots.capacity() * std::mem::size_of::<SlotPlan>()
            + self.slot_roots.capacity() * std::mem::size_of::<(Root, u32)>()
            + self.const_index.capacity() * std::mem::size_of::<(GlobalId, u32)>()
            + (self.tg_arena.entries.capacity() + self.priv_arena.entries.capacity())
                * std::mem::size_of::<ArenaEntry>()
            + self.tg_arena.dynamic.capacity() * std::mem::size_of::<DynamicRegion>()
            + self.typed_allocas.capacity() * std::mem::size_of::<AllocaPlan>()
            + self.typed_shared.capacity() * std::mem::size_of::<SharedPlan>()
            + self.const_globals.capacity() * std::mem::size_of::<ConstGlobalPlan>()
            + self.blob.as_ref().map_or(0, |b| b.bytes.len())
            + self.layouts.retained_bytes()
            + self.cells.retained_bytes()
            + self.abi.retained_bytes()
            + self.held_geps.capacity() * std::mem::size_of::<InstId>()
            + self.indices.capacity() * std::mem::size_of::<(InstId, Indices)>()
    }

    /// Whether lowering holds the run-time indices of `getelementptr` `id` to their arrays
    /// (`provenance::Provenance::held_geps`).
    pub fn is_held_gep(&self, id: InstId) -> bool {
        self.held_geps.binary_search(&id).is_ok()
    }

    /// What the run-time indices of `getelementptr` `id` are known to be.
    pub fn indices(&self, id: InstId) -> Indices {
        indices_of(&self.indices, id)
    }

    /// `(slot index, exact byte offset)` when `v` is a buffer pointer whose only root is one
    /// slot, at a constant offset.
    #[cfg(test)]
    pub fn static_slot(&self, v: Value) -> Option<(usize, i64)> {
        let Some(Repr::BufPtr { roots, .. }) = self.repr(v) else {
            return None;
        };
        let [r] = self.roots(roots) else {
            return None;
        };
        Some((self.slot_of_root(*r)?, self.offset(v)?.exact()?))
    }
}

/// The access family's refusal of the structure `cause` names.
fn not_lowered(cause: AccessCause) -> Error {
    Unsupported::access(cause).into()
}

fn too_large() -> Error {
    Unsupported::not_representable(Feature::ThreadgroupMemorySize).into()
}

/// The base-2 logarithm of the alignment buffer parameter `param` of `e` states
/// (`air.arg_type_align_size`), at most `ALIGN_LOG_CAP`; 0 where it states none.
fn argument_twos(abi: &AbiIndex, e: &Entry, param: u32) -> u8 {
    abi.binding(e, param)
        .and_then(|b| b.ty.align)
        .map_or(0, |a| twos(i128::from(a)))
}

/// The buffer parameters whose memory a load or store of 8 or 16 bytes reaches whole at an
/// alignment past their argument's, each with the widest such alignment's base-2 logarithm
/// ([`MemoryPlan::stated`]), sorted by parameter: a kernel that takes a `float *`, or a structure of
/// `float`s, and reads it through a `float4 *`. The program states that alignment (AIR's `align` on
/// the access, a vector's own in MSL and in OpenCL C; a `packed_float4` or a `vload4` states its
/// element's), and the access lies at a multiple of it from the buffer's bind address, so a bind
/// address that is a multiple of it is the only one at which the access is where it says it is.
///
/// An argument of an alignment below 4 is left out: its buffer may be bound at any byte, and no
/// variant reaches one bound off a multiple of 4 at its words
/// (`LoweringInputs::word_bound_buffers`). One work unit per instruction.
fn stated_alignments(e: &Entry, plan: &MemoryPlan, m: &mut Meter) -> Result<Vec<(u32, u8)>, Error> {
    let mut out: Vec<(u32, u8)> = Vec::new();
    let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
        return Ok(out);
    };
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let (ptr, ty, align) = match &inst.kind {
            InstKind::Load { ptr, align, .. } => (*ptr, Some(inst.ty), *align),
            InstKind::Store {
                ptr, val, align, ..
            } => (*ptr, e.module.value_ty(e.func, *val), *align),
            _ => continue,
        };
        let width: u8 = match ty.and_then(|t| plan.layouts.store_size(t)) {
            Some(8) => 3,
            Some(16) => 4,
            _ => continue,
        };
        if align.map_or(1, |a| a.bytes()) < 1 << width || plan.offset_twos(ptr) < width {
            continue;
        }
        for root in plan.roots_of(ptr).unwrap_or(&[]) {
            let Root::Param(param) = *root else { continue };
            if !(2..width).contains(&argument_twos(&plan.abi, e, param)) {
                continue;
            }
            match out.binary_search_by_key(&param, |&(p, _)| p) {
                Ok(at) => {
                    if let Some((_, twos)) = out.get_mut(at) {
                        *twos = width.max(*twos);
                    }
                }
                Err(at) => {
                    grow(&mut out, 1, m)?;
                    out.insert(at, (param, width));
                }
            }
        }
    }
    Ok(out)
}

/// Each slot's root with its index ([`MemoryPlan::slot_roots`]), sorted by root: of equal roots
/// the first slot is kept, which a scan of the slots would find. One work unit per slot.
fn slot_roots(slots: &[SlotPlan], m: &mut Meter) -> Result<Vec<(Root, u32)>, Error> {
    let mut out = Vec::new();
    m.reserve_exact(&mut out, slots.len())?;
    for (i, s) in slots.iter().enumerate() {
        m.tick(1)?;
        let root = match s.element {
            None => Root::Param(s.param),
            Some(element) => Root::BufferElement {
                param: s.param,
                element,
            },
        };
        let i = u32::try_from(i).map_err(|_| invariant("more slots than u32"))?;
        out.push((root, i));
    }
    out.sort_by_key(|(r, _)| *r);
    out.dedup_by_key(|(r, _)| *r);
    Ok(out)
}

/// Each constant global with its index ([`MemoryPlan::const_index`]), sorted by global: of equal
/// globals the first is kept. One work unit per constant.
fn const_index(
    const_globals: &[ConstGlobalPlan],
    m: &mut Meter,
) -> Result<Vec<(GlobalId, u32)>, Error> {
    let mut out = Vec::new();
    m.reserve_exact(&mut out, const_globals.len())?;
    for (i, c) in const_globals.iter().enumerate() {
        m.tick(1)?;
        let i = u32::try_from(i).map_err(|_| invariant("more constants than u32"))?;
        out.push((c.global, i));
    }
    out.sort_by_key(|(g, _)| *g);
    out.dedup_by_key(|(g, _)| *g);
    Ok(out)
}

/// Whether sorted root set `roots` holds the dynamic root.
fn has_dynamic(roots: &[Root]) -> bool {
    roots.binary_search(&Root::Dynamic).is_ok()
}

/// The parameter of a buffer table when `roots` is exactly that table.
fn buffer_table_root(abi: &AbiIndex, roots: &[Root]) -> Option<u32> {
    match roots {
        [Root::Param(p)] if abi.buffer_table(*p).is_some() => Some(*p),
        _ => None,
    }
}

/// The window of a slot whose accesses give `window`, given its uses `u`: a slot whose address
/// escapes is reached by the pointers recovered from it, which may reach any byte, so it is `Whole`
/// when its own accesses give none (its root entry carries its guest address).
fn escaped_window(window: Option<Window>, u: &RootUse) -> Option<Window> {
    match window {
        None if u.escapes => Some(Window::Whole),
        w => w,
    }
}

fn round_up(value: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    value.checked_next_multiple_of(align)
}

/// The pipeline stage of an AIR entry point.
pub fn stage_of(e: &Entry) -> Stage {
    match e.ep.stage {
        abi::Stage::Kernel { .. } => Stage::Kernel,
        abi::Stage::Vertex { .. } => Stage::Vertex,
        abi::Stage::Fragment { .. } => Stage::Fragment,
        abi::Stage::Object { .. } => Stage::Object,
        abi::Stage::Mesh { .. } => Stage::Mesh,
    }
}

/// Analyze the memory of `e` for profile `p`.
///
/// Every table the analysis builds is charged to the ledger before it is reserved. The working
/// tables die with the analysis, so on return the ledger holds exactly the plan's
/// [`MemoryPlan::retained_bytes`], and after a refusal nothing.
pub fn analyze_memory(e: &Entry, p: &DeviceProfile, m: &mut Meter) -> Result<MemoryPlan, Error> {
    let before = m.ledger();
    let result = analyze(e, p, m);
    let spent = usize::try_from(m.ledger().saturating_sub(before)).unwrap_or(usize::MAX);
    m.release(spent);
    let plan = result?;
    m.charge(plan.retained_bytes())?;
    Ok(plan)
}

#[cfg(test)]
thread_local! {
    /// Tests only: the memory analyses this thread has run.
    pub(crate) static ANALYSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn analyze(e: &Entry, p: &DeviceProfile, m: &mut Meter) -> Result<MemoryPlan, Error> {
    #[cfg(test)]
    ANALYSES.set(ANALYSES.get() + 1);
    let layouts = TypeLayouts::new(&e.layout, e.module.types(), m)?;
    let prov = provenance::analyze(e, &layouts, m)?;
    Planner {
        e,
        layouts,
        prov,
        p,
    }
    .plan(m)
}

/// What [`Planner::reprs`] derives.
struct Reprs {
    repr: Vec<Option<Repr>>,
    offsets: Vec<(ValueId, OffsetRange, u8)>,
    strided: Vec<(ValueId, i64, Strides)>,
    shapes: Vec<(ValueId, alloca::Shape)>,
    root_sets: Vec<(ValueId, RootSetId)>,
}

/// How a typed object would hold a type ([`Planner::fit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    /// Typed, within the function's room.
    Typed,
    /// Typed, but past the room: the object is held untyped.
    OverRoom,
    /// No typed object holds the type.
    Untyped,
}

struct Planner<'a> {
    e: &'a Entry,
    /// Moved into the plan: the access leaves read GEP strides and store sizes from it.
    layouts: TypeLayouts,
    prov: Provenance,
    /// The profile, whose held forms decide which allocas a typed object can hold.
    p: &'a DeviceProfile,
}

/// Where an aggregate constant's parts lie in its bytes ([`Planner::parts_at`]).
#[derive(Clone, Copy)]
enum PartsAt<'a> {
    /// A struct's fields, at their offsets.
    Fields(&'a [TypeId], &'a [u64]),
    /// An array's elements or a vector's lanes, of one type, this many bytes apart.
    Strided(TypeId, u64),
}

impl PartsAt<'_> {
    /// Part `i`'s type and byte offset.
    fn part(self, i: usize) -> Option<(TypeId, u64)> {
        match self {
            PartsAt::Fields(fields, offs) => Some((*fields.get(i)?, *offs.get(i)?)),
            PartsAt::Strided(elem, stride) => {
                Some((elem, u64::try_from(i).ok()?.checked_mul(stride)?))
            }
        }
    }
}

impl Planner<'_> {
    fn uses(&self, r: Root) -> RootUse {
        self.prov.uses.get(&r).copied().unwrap_or_default()
    }

    /// What the accesses through the dynamic root may do to a buffer slot whose root has uses
    /// `u` ([`SlotPlan::wide`]): an escaping slot is in the dynamic root's reach, so it is written
    /// where the dynamic root is written, and read where it is read or written (a store through a
    /// device address may merge).
    fn wide_access(&self, u: &RootUse) -> AccessSet {
        if !u.escapes {
            return AccessSet::UNUSED;
        }
        let d = self.uses(Root::Dynamic);
        AccessSet {
            read: d.read || d.write,
            write: d.write,
        }
    }

    fn plan(self, m: &mut Meter) -> Result<MemoryPlan, Error> {
        self.check_tables()?;
        let dynamic = self.any_dynamic_buffer_root() || self.kept_constants().next().is_some();
        let slots = self.slots(dynamic, m)?;
        // What the function's typed objects may still declare.
        let mut room = Room::new();
        let wide_roots = self.wide_roots(dynamic, m)?;
        let (const_globals, blob, const_bytes) = self.const_globals(&wide_roots, &mut room, m)?;
        let tg_arena = self.threadgroup_arena(&[], m)?;
        let (priv_arena, typed_allocas, fragment_values, private_bytes) =
            self.private_memory(&mut room, const_bytes, m)?;
        let tg_metal_static = tg_arena.static_size;
        let (mut tg_arena, typed_shared) = self.typed_threadgroup(tg_arena, &mut room, m)?;
        tg_arena.null_below = self.threadgroup_may_be_null(m)?;
        room.release(m);
        let Reprs {
            repr,
            offsets,
            strided,
            shapes,
            root_sets,
        } = self.reprs(
            &const_globals,
            &typed_allocas,
            &typed_shared,
            &wide_roots,
            m,
        )?;
        let slot_roots = slot_roots(&slots, m)?;
        let const_index = const_index(&const_globals, m)?;
        let Planner {
            e, prov, layouts, ..
        } = self;
        let mut plan = MemoryPlan {
            values: prov.values,
            layouts,
            repr,
            sets: prov.sets.into_table(),
            offsets,
            stated: Vec::new(),
            strided,
            shapes,
            root_sets,
            slots,
            slot_roots,
            tg_arena,
            typed_shared,
            tg_metal_static,
            priv_arena,
            typed_allocas,
            private_bytes,
            const_globals,
            const_index,
            blob,
            cells: prov.cells,
            abi: prov.abi,
            held_geps: prov.held_geps,
            indices: prov.indices,
            fragment_values,
        };
        plan.stated = stated_alignments(e, &plan, m)?;
        Ok(plan)
    }

    /// The private arena, the typed allocas, the `<64 x T>` instructions that are fragments
    /// ([`Planner::allocas`]) and the private bytes ([`Planner::private_bytes`]). Under the
    /// identity domains, whose consumer supplies the memory (`PushField::PrivateArenaAddress`), a
    /// kernel whose private bytes pass the floor every device holds
    /// (`device::function_storage::FLOOR`) keeps its private memory in device memory instead: every
    /// alloca an access indexes at run time, a recursion's call stacks among them, goes in the
    /// arena, which lives in the runtime's memory
    /// ([`ArenaLayout::device`]) and leaves the private bytes. The kernel's own bytes decide, never
    /// a device fact; the bytes left are held to the floor as before.
    fn private_memory(
        &self,
        room: &mut Room,
        const_bytes: u64,
        m: &mut Meter,
    ) -> Result<(ArenaLayout, Vec<AllocaPlan>, Vec<InstId>, u64), Error> {
        let start = room.copy(m)?;
        let (arena, typed, values) = self.allocas(room, false, m)?;
        let bytes = self.private_bytes(&arena, &typed, const_bytes, m)?;
        let kernel = stage_of(self.e) == Stage::Kernel;
        let floor = crate::device::function_storage::FLOOR;
        if !kernel || bytes <= floor {
            start.release(m);
            return Ok((arena, typed, values, bytes));
        }
        std::mem::replace(room, start).release(m);
        let (mut arena, typed, values) = self.allocas(room, true, m)?;
        arena.device = true;
        let bytes = self.private_bytes(&arena, &typed, const_bytes, m)?;
        Ok((arena, typed, values, bytes))
    }

    /// The bytes of private memory a thread holds where a driver backs it with scratch memory
    /// ([`MemoryPlan::private_bytes`]): the private arena's size where it is not in device memory,
    /// the allocation size of each typed alloca some access indexes at run time, and the
    /// constants' `const_bytes` ([`Planner::const_bytes`]). An alloca that holds simdgroup matrices
    /// as fragments holds each as its two elements ([`super::fragment::bytes`]).
    fn private_bytes(
        &self,
        arena: &ArenaLayout,
        typed: &[AllocaPlan],
        const_bytes: u64,
        m: &mut Meter,
    ) -> Result<u64, Error> {
        let mut bytes = if arena.device { 0 } else { arena.static_size };
        bytes = bytes.saturating_add(const_bytes);
        for a in typed
            .iter()
            .filter(|a| self.uses(Root::Alloca(a.inst)).indexed)
        {
            let size = if a.fragments {
                super::fragment::bytes(self.e.module.types(), &self.layouts, a.ty, m)?
            } else {
                self.layouts.alloc_size(a.ty)
            };
            let size = size.ok_or_else(|| not_lowered(AccessCause::PrivateType))?;
            bytes = bytes.saturating_add(size.saturating_mul(a.count));
        }
        Ok(bytes)
    }

    /// The allocation size of the `Private` constants of `placed` that `counted` takes.
    fn private_consts(
        &self,
        placed: &PlacedConsts,
        counted: impl Fn(GlobalId, &Global) -> bool,
    ) -> Result<u64, Error> {
        let mut bytes = 0u64;
        for c in &placed.globals {
            let global = self
                .e
                .module
                .global(c.global)
                .ok_or_else(|| invariant("a constant global out of range"))?;
            if c.form != ConstGlobalForm::Private || !counted(c.global, global) {
                continue;
            }
            let size = self
                .layouts
                .alloc_size(global.value_ty)
                .ok_or_else(|| not_lowered(AccessCause::GlobalVariable))?;
            bytes = bytes.saturating_add(size);
        }
        Ok(bytes)
    }

    /// The bytes of the constants `placed` a thread holds where a driver backs its private memory
    /// with scratch memory: the allocation size of each `Private` constant some access indexes at
    /// run time, and the size of the module's words of the blob, unless the pipeline holds it
    /// (`device`), where some access reaches them at an offset only the run knows.
    fn const_bytes(&self, placed: &PlacedConsts, device: bool) -> Result<u64, Error> {
        let indexed = |g: GlobalId, _: &Global| self.uses(Root::Global(g)).indexed;
        let mut bytes = self.private_consts(placed, indexed)?;
        // A blob offset only the run knows: an index, or a pointer that merges with another
        // root's or is read back from a cell.
        let run_time = |c: &ConstGlobalPlan| {
            let u = self.uses(Root::Global(c.global));
            u.indexed || u.merged || u.stored
        };
        let in_blob = |c: &&ConstGlobalPlan| matches!(c.form, ConstGlobalForm::Blob { .. });
        if !device && placed.globals.iter().filter(in_blob).any(run_time) {
            bytes = bytes.saturating_add(super::blob::padded(placed.len as u64));
        }
        Ok(bytes)
    }

    /// The root set of every buffer (device or constant space, not handle class) pointer.
    fn buffer_root_sets(&self) -> impl Iterator<Item = RootSetId> + '_ {
        let types = self.e.module.types();
        self.prov
            .facts
            .iter()
            .zip(&self.prov.classes)
            .filter(move |((v, _), c)| {
                let space = self
                    .prov
                    .values
                    .value(*v)
                    .and_then(|v| self.e.module.value_ty(self.e.func, v))
                    .and_then(|t| match types.get(t) {
                        Some(Type::Ptr { space }) => Some(*space),
                        _ => None,
                    });
                !matches!(c, Class::Handle(_))
                    && matches!(space, Some(AddrSpace::Device | AddrSpace::Constant))
            })
            .map(|((_, f), _)| f.roots)
    }

    /// The distinct root sets of the buffer pointers ([`Planner::buffer_root_sets`]), each once,
    /// in the order first seen: one work unit per pointer, the record of the sets seen charged to
    /// the ledger while it lives. The vector's charge is added to `charged`, which the caller
    /// returns when it drops it.
    fn distinct_buffer_root_sets(
        &self,
        charged: &mut usize,
        m: &mut Meter,
    ) -> Result<Vec<RootSetId>, Error> {
        let n = self.prov.sets.len();
        m.charge(n)?;
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        let result = (|| {
            for id in self.buffer_root_sets() {
                m.tick(1)?;
                if let Some(s) = seen.get_mut(id.index()) {
                    if !*s {
                        *s = true;
                        provenance::push_working(&mut out, id, charged, m)?;
                    }
                }
            }
            Ok(())
        })();
        m.release(n);
        result.map(|()| out)
    }

    /// Whether some buffer (device or constant space, byte class) pointer has a dynamic root
    /// (a set is sorted, so each is one search).
    fn any_dynamic_buffer_root(&self) -> bool {
        self.buffer_root_sets()
            .any(|id| has_dynamic(self.prov.sets.get(id)))
    }

    fn slots(&self, dynamic: bool, m: &mut Meter) -> Result<Vec<SlotPlan>, Error> {
        let stage = stage_of(self.e);
        let mut slots = Vec::new();
        for b in &self.e.ep.params {
            let (arg, argument_buffer) = match &b.role {
                ParamRole::Buffer(arg) => (arg, false),
                ParamRole::ArgumentBuffer(arg) => (arg, true),
                _ => continue,
            };
            let u = self.uses(Root::Param(b.param));
            if !u.referenced {
                continue;
            }
            if !matches!(arg.space, AddrSpace::Device | AddrSpace::Constant) {
                return Err(invariant("a buffer role outside device and constant space"));
            }
            // The parameter's own use: a buffer table's for each of its elements, whose pointers
            // a table that leaves the function takes along.
            let table = u;
            let keeps = |u: &RootUse| u.escapes || u.handed;
            let slot = |index, element, u: &RootUse, size| SlotPlan {
                slot: SlotRef {
                    stage,
                    class: SlotClass::Buffer,
                    index,
                },
                param: b.param,
                element,
                space: arg.space,
                argument_buffer,
                access: AccessSet {
                    read: u.read,
                    write: u.write,
                },
                wide: self.wide_access(u),
                atomic: u.atomic,
                window: escaped_window(window::window(u.extent, size, dynamic), u),
                guest_base: u.escapes || u.cross_compare,
                kept: keeps(u) || keeps(&table),
            };
            if self.prov.abi.buffer_table(b.param).is_some() {
                // A buffer table: one slot per element an access reaches. The table itself is only
                // read (provenance refuses every other access).
                let (AbiInt::Const(first), AbiInt::Const(_)) =
                    (arg.location.index, arg.location.count)
                else {
                    return Err(not_lowered(AccessCause::UnfixedLocation));
                };
                let range = Root::BufferElement {
                    param: b.param,
                    element: 0,
                }..=Root::BufferElement {
                    param: b.param,
                    element: u32::MAX,
                };
                for (r, eu) in self.prov.uses.range(range) {
                    let Root::BufferElement { element, .. } = *r else {
                        return Err(invariant("a table range holds another root"));
                    };
                    if !eu.referenced {
                        continue;
                    }
                    let index = first
                        .checked_add(element)
                        .ok_or_else(|| not_lowered(AccessCause::OffsetWidth))?;
                    grow(&mut slots, 1, m)?;
                    slots.push(slot(index, Some(element), eu, None));
                }
                continue;
            }
            let (AbiInt::Const(index), AbiInt::Const(count)) =
                (arg.location.index, arg.location.count)
            else {
                return Err(not_lowered(AccessCause::UnfixedLocation));
            };
            if count != 1 {
                return Err(not_lowered(AccessCause::BufferArray));
            }
            grow(&mut slots, 1, m)?;
            slots.push(slot(index, None, &u, arg.buffer_size));
        }
        Ok(slots)
    }

    /// A buffer table is a pointer to the argument table's own entries: it is only read, through
    /// loads of whole entries (provenance refuses every other access). A table pointer that
    /// escapes, merges with another root, or is compared across roots has no model (the entries are
    /// in no arena). A threadgroup role passed as a table (an array of regions) has no arena model
    /// either.
    fn check_tables(&self) -> Result<(), Error> {
        for b in &self.e.ep.params {
            let u = self.uses(Root::Param(b.param));
            if !u.referenced {
                continue;
            }
            if self.prov.abi.buffer_table(b.param).is_some()
                && (u.escapes || u.merged || u.cross_compare)
            {
                return Err(not_lowered(AccessCause::ArgumentTable));
            }
            if let ParamRole::Threadgroup(arg) = &b.role {
                let space = self
                    .e
                    .module
                    .func(self.e.func)
                    .and_then(|f| match self.e.module.types().get(f.ty) {
                        Some(Type::Function { params, .. }) => params.get(b.param as usize),
                        _ => None,
                    })
                    .and_then(|&t| self.e.module.types().ptr_space(t));
                if space == Some(AddrSpace::Thread) || arg.location.count != AbiInt::Const(1) {
                    return Err(not_lowered(AccessCause::ArgumentTable));
                }
            }
        }
        Ok(())
    }

    fn is_static_sampler(&self, g: GlobalId) -> bool {
        self.e.static_samplers.iter().any(|(s, _)| *s == g)
    }

    /// The form of every program-scope constant an instruction reaches, the blob, and the
    /// constants' private bytes ([`Planner::const_bytes`]).
    ///
    /// Constants of 4 KiB or more together
    /// ([`PIPELINE_BYTES`](super::blob::PIPELINE_BYTES)) are the pipeline's, all of them
    /// ([`ConstantBlob::device`]): the blob then also holds each typed one, and none counts as
    /// private memory. So no module holds a constant of that size, which a driver would store
    /// element by element in each pipeline it makes. The function's own constants decide, never a
    /// device fact. A blob that holds a wide root (`wide_roots`) is the pipeline's too, whatever
    /// its size, and moves no other constant.
    ///
    /// Constants that hold the addresses of others, which only a load reads, need one: they are the
    /// pipeline's too, all of them, with those they point at ([`Planner::pointed_at`]).
    ///
    /// The blob is shared with the artifact, so it is allocated once, at its final length, after
    /// every constant is placed. Placing checks every blob-form constant's initializer for every
    /// refusal the writer can meet but the meter's ([`Planner::blob_nodes`], over the writer's part
    /// layout, [`Planner::parts_at`]) before it charges any constant's bytes or the work of writing
    /// it, so an initializer's refusal is met before the blob's bytes are charged, whichever
    /// constant is placed first, and a function refused that way allocates no blob. The meter's
    /// refusals can fall elsewhere: the check charges a work unit per distinct part, the writing
    /// charged one per path, so a refusal of the initializer can now come before a work refusal,
    /// and the writer's own charges can still meet the ledger cap after the blob is allocated.
    fn const_globals(
        &self,
        wide_roots: &BTreeSet<Root>,
        room: &mut Room,
        m: &mut Meter,
    ) -> Result<(Vec<ConstGlobalPlan>, Option<ConstantBlob>, u64), Error> {
        let pointed = self.pointed_at(m)?;
        let start = room.copy(m)?;
        let mut placed = self.place_consts(room, &pointed, pointed.is_some(), m)?;
        let shared = |_: GlobalId, global: &Global| !global.thread_local;
        let module = (self.private_consts(&placed, shared)?)
            .saturating_add(super::blob::padded(placed.len as u64));
        let moved = module >= super::blob::PIPELINE_BYTES || pointed.is_some();
        // A pointer that is either a constant or an address is that address: the constant has one
        // where the pipeline holds it. It merges, so it is in the blob already.
        let device = moved || wide_roots.iter().any(|r| matches!(r, Root::Global(_)));
        if moved && pointed.is_none() {
            std::mem::replace(room, start).release(m);
            placed = self.place_consts(room, &pointed, true, m)?;
        } else {
            start.release(m);
        }
        let private = self.const_bytes(&placed, device)?;
        let PlacedConsts {
            globals,
            blob,
            len,
            pointed,
        } = placed;
        if blob.is_empty() {
            return Ok((globals, None, private));
        }
        // One allocation of the `len` bytes placing charged, padded to 16 where the pipeline holds
        // them: the iterator's length is exact.
        let len = if device {
            len.next_multiple_of(16)
        } else {
            len
        };
        let mut bytes: Arc<[u8]> = std::iter::repeat_n(0u8, len).collect();
        let written = Arc::get_mut(&mut bytes)
            .ok_or_else(|| invariant("the constant blob is shared before it is written"))?;
        let mut addresses = Vec::new();
        for &(init, ty, at) in &blob {
            self.serialize((init, ty, at), written, (&pointed, &mut addresses), m)?;
        }
        addresses.sort_unstable();
        let blob = ConstantBlob {
            bytes,
            addresses: addresses.into(),
            device,
        };
        Ok((globals, Some(blob), private))
    }

    /// The constants whose addresses the entry's constants hold, or those they point at in turn,
    /// where any does. None is reached by an instruction of its own: a pointer a constant holds is
    /// loaded.
    fn pointed_at(&self, m: &mut Meter) -> Result<Option<BTreeSet<GlobalId>>, Error> {
        let consts = self.e.module.consts();
        let mut stack: Vec<ConstId> = Vec::new();
        for &root in self.prov.uses.keys() {
            let Root::Global(g) = root else { continue };
            let global = self.e.module.global(g);
            let global = global.filter(|g| g.space == AddrSpace::Constant && !g.thread_local);
            stack.extend(global.and_then(|g| g.init));
        }
        let mut pointed = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut held = 0usize;
        let walked = (|| -> Result<(), Error> {
            while let Some(c) = stack.pop() {
                m.tick(1)?;
                m.hold::<ConstId>(&mut held, 4)?;
                if !seen.insert(c) {
                    continue;
                }
                if let Some((g, _)) = self.constant_address(c) {
                    if pointed.insert(g) {
                        stack.extend(self.e.module.global(g).and_then(|g| g.init));
                    }
                } else if let Some(Const::Aggregate(parts)) = consts.get(c).map(|c| &c.value) {
                    stack.extend(parts.iter().copied());
                }
            }
            Ok(())
        })();
        m.release(held);
        walked?;
        Ok((!pointed.is_empty()).then_some(pointed))
    }

    /// The program-scope constant that constant `c` is an address in, as a pointer or as a 64-bit
    /// integer, and the bytes past its start. `None` for any other constant, and for an address of a constexpr sampler, which no bytes
    /// hold.
    fn constant_address(&self, c: ConstId) -> Option<(GlobalId, i64)> {
        let consts = self.e.module.consts();
        let (mut c, mut past) = (c, 0i64);
        for _ in 0..ADDRESS_STEPS {
            let at = consts.get(c)?;
            match &at.value {
                Const::GlobalAddr(g) => {
                    let global = self.e.module.global(*g)?;
                    let data = global.space == AddrSpace::Constant && !global.thread_local;
                    return (data && !self.is_static_sampler(*g)).then_some((*g, past));
                }
                Const::Expr(ConstExpr::Cast {
                    op: CastOp::Bitcast,
                    ops: [from],
                }) => c = *from,
                Const::Expr(ConstExpr::Cast {
                    op: CastOp::PtrToInt,
                    ops: [from],
                }) if self.e.module.types().get(at.ty) == Some(&Type::Int(64)) => c = *from,
                Const::Expr(ConstExpr::Gep { src_ty, ops, .. }) => {
                    let (&base, indices) = ops.split_first()?;
                    let indices: Vec<Value> = indices.iter().map(|&i| Value::Const(i)).collect();
                    let step =
                        provenance::gep_displacement(self.e, &self.layouts, *src_ty, &indices);
                    let (Some(step), strides) = step.ok()? else {
                        return None;
                    };
                    if !strides.is_empty() {
                        return None;
                    }
                    (c, past) = (base, past.checked_add(step)?);
                }
                _ => return None,
            }
        }
        None
    }

    /// Decide the form of each program-scope constant, and place each blob-form one at its
    /// offset. With `moved`, each constant is in the blob but a thread's own object, and those
    /// `pointed` at, which no instruction names, follow the ones it does.
    ///
    /// Every blob-form constant's initializer is checked for the writer's refusals
    /// ([`Planner::blob_nodes`]) before any constant's bytes are charged, and only then are the
    /// bytes and the work of writing each charged, in placement order. So a refused initializer
    /// is refused as itself, before the ledger or the work meter sees the blob, wherever it is
    /// placed: the order of the globals, which follows the entry's reach, does not decide whether a
    /// function reports its refusal or the meter's.
    fn place_consts(
        &self,
        room: &mut Room,
        pointed: &Option<BTreeSet<GlobalId>>,
        moved: bool,
        m: &mut Meter,
    ) -> Result<PlacedConsts, Error> {
        let mut out = PlacedConsts::default();
        let addressed = |g: &GlobalId| pointed.as_ref().is_some_and(|p| p.contains(g));
        // Each placed constant's end in the blob and the nodes writing it visits; the working
        // list's bytes are released once it is charged.
        let mut costs: Vec<(usize, u64)> = Vec::new();
        let mut working = 0usize;
        let placing = (|| -> Result<(), Error> {
            for (&root, u) in &self.prov.uses {
                let Root::Global(g) = root else { continue };
                let global = self
                    .e
                    .module
                    .global(g)
                    .ok_or_else(|| invariant("a global root out of range"))?;
                match global.space {
                    AddrSpace::Threadgroup => continue,
                    AddrSpace::Constant if self.is_static_sampler(g) => continue,
                    AddrSpace::Constant => {}
                    // A thread-local global is each thread's own object (the reader reads one only
                    // in the thread space).
                    AddrSpace::Thread if global.thread_local => {}
                    // Memory has no model of a device or another thread-space global.
                    _ => return Err(not_lowered(AccessCause::GlobalVariable)),
                }
                let Some(init) = global.init else {
                    return Err(not_lowered(AccessCause::GlobalVariable));
                };
                // A pointer stored into a pointer cell is read back without its definitions,
                // which the typed form's access chains are read from. A thread-local global's
                // writes are its thread's own, which its `Private` variable holds.
                let shared = !global.thread_local && u.write;
                let closed = !u.merged && !u.escapes && !u.stored && !u.cross_compare && !shared;
                // A type no typed object holds stays `Private`: selection refuses it, as before,
                // which only sends a typed object past the room to the blob.
                let moved = moved && !global.thread_local;
                let private = closed
                    && u.typed
                    && !moved
                    && self.fit(global.value_ty, room, m)? != Fit::OverRoom;
                let form = if private {
                    ConstGlobalForm::Private
                } else if global.thread_local {
                    // The blob is read-only and shared by every thread: no form for a thread's own
                    // object.
                    return Err(not_lowered(AccessCause::GlobalVariable));
                } else {
                    let (offset, cost) = self.place_in_blob((g, global, init), &mut out, m)?;
                    provenance::push_working(&mut costs, cost, &mut working, m)?;
                    if addressed(&g) {
                        out.pointed.insert(g, offset);
                    }
                    ConstGlobalForm::Blob { offset }
                };
                grow(&mut out.globals, 1, m)?;
                out.globals.push(ConstGlobalPlan { global: g, form });
            }
            for &g in pointed.iter().flatten() {
                if out.pointed.contains_key(&g) {
                    continue;
                }
                let global =
                    (self.e.module.global(g)).ok_or_else(|| invariant("a global out of range"))?;
                let init = global
                    .init
                    .ok_or_else(|| not_lowered(AccessCause::GlobalVariable))?;
                let (offset, cost) = self.place_in_blob((g, global, init), &mut out, m)?;
                provenance::push_working(&mut costs, cost, &mut working, m)?;
                out.pointed.insert(g, offset);
            }
            // Each constant's bytes, then the work of writing it, in placement order.
            let mut charged = 0usize;
            for &(end, nodes) in &costs {
                m.charge(end.saturating_sub(charged))?;
                m.tick(u32::try_from(nodes).unwrap_or(u32::MAX))?;
                charged = end;
            }
            Ok(())
        })();
        m.release(working);
        placing.map(|()| out)
    }

    /// Place constant `g`, whose initializer is `init`, at the blob's end: its offset, the blob's
    /// new length and the nodes writing it visits. The initializer's refusals are met here; its
    /// bytes and its writing's work are charged once every initializer is checked.
    fn place_in_blob(
        &self,
        (g, global, init): (GlobalId, &Global, ConstId),
        out: &mut PlacedConsts,
        m: &mut Meter,
    ) -> Result<(u64, (usize, u64)), Error> {
        let align = self.global_align(g, global.value_ty)?;
        let size = self
            .layouts
            .alloc_size(global.value_ty)
            .ok_or_else(|| not_lowered(AccessCause::GlobalVariable))?;
        let offset =
            round_up(out.len as u64, align).ok_or_else(|| not_lowered(AccessCause::OffsetWidth))?;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| not_lowered(AccessCause::OffsetWidth))?;
        let end = usize::try_from(end).map_err(|_| not_lowered(AccessCause::OffsetWidth))?;
        let nodes = self.blob_nodes(init, global.value_ty, m)?;
        let at = usize::try_from(offset).map_err(|_| not_lowered(AccessCause::OffsetWidth))?;
        grow(&mut out.blob, 1, m)?;
        out.blob.push((init, global.value_ty, at));
        out.len = end;
        Ok((offset, (end, nodes)))
    }

    fn global_align(&self, g: GlobalId, ty: TypeId) -> Result<u64, Error> {
        let global = self
            .e
            .module
            .global(g)
            .ok_or_else(|| invariant("a global out of range"))?;
        let abi = self
            .layouts
            .abi_align(ty)
            .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
        Ok(global.align.map_or(abi, |a| a.bytes().max(abi)))
    }

    /// The nodes [`Planner::serialize`] visits writing constant `c` of type `ty` (one per path:
    /// a part reached twice counts twice), or the first refusal it meets. The walk visits each
    /// distinct pair of a constant and a type once, a work unit each, in the writer's order (each
    /// node's own checks, then its parts, the last first), and lays out an aggregate's parts as the
    /// writer does ([`Planner::parts_at`]). A part already checked holds no refusal, so of the
    /// initializer's refusals the first met is the one the writer meets. The writer's bounds checks
    /// are invariants the part layout's own checks imply. The meter's refusals follow this walk's
    /// work units and charges, not the writer's.
    fn blob_nodes(&self, c: ConstId, ty: TypeId, m: &mut Meter) -> Result<u64, Error> {
        enum Step {
            Enter(ConstId, TypeId),
            Exit((ConstId, TypeId), Box<[(ConstId, TypeId)]>),
        }
        let escaping =
            || -> Error { Unsupported::not_implemented(Feature::ConstantGlobalEscaping).into() };
        let consts = self.e.module.consts();
        let entry = tree_bytes(1, std::mem::size_of::<((ConstId, TypeId), u64)>());
        let mut nodes: BTreeMap<(ConstId, TypeId), u64> = BTreeMap::new();
        let mut held = 0usize;
        let mut stack = Vec::new();
        grow(&mut stack, 1, m)?;
        stack.push(Step::Enter(c, ty));
        let walked = (|| -> Result<u64, Error> {
            while let Some(step) = stack.pop() {
                let (key, parts) = match step {
                    Step::Exit(key, parts) => (key, parts),
                    Step::Enter(c, ty) => {
                        if nodes.contains_key(&(c, ty)) {
                            continue;
                        }
                        m.tick(1)?;
                        let k = consts
                            .get(c)
                            .ok_or_else(|| invariant("a constant out of range"))?;
                        let parts: Box<[(ConstId, TypeId)]> = match &k.value {
                            Const::Null | Const::Undef | Const::Poison => Box::new([]),
                            Const::Int(_) | Const::Wide(_) | Const::Float(_) => {
                                let n = self
                                    .layouts
                                    .store_size(ty)
                                    .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
                                usize::try_from(n)
                                    .map_err(|_| not_lowered(AccessCause::OffsetWidth))?;
                                Box::new([])
                            }
                            Const::Aggregate(elems) => {
                                // The parts, held twice: by the node's exit and while entered.
                                let bytes = elems
                                    .len()
                                    .saturating_mul(2 * std::mem::size_of::<(ConstId, TypeId)>());
                                m.hold::<u8>(&mut held, bytes)?;
                                let at = self.parts_at(ty, elems.len())?;
                                elems
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &e)| at.part(i).map(|(t, _)| (e, t)))
                                    .collect::<Option<_>>()
                                    .ok_or_else(|| invariant("a constant's part out of range"))?
                            }
                            Const::GlobalAddr(_) | Const::Expr(_)
                                if self.constant_address(c).is_some() =>
                            {
                                Box::new([])
                            }
                            Const::GlobalAddr(_)
                            | Const::FuncAddr(_)
                            | Const::Expr(_)
                            | Const::InlineAsm(_)
                            | Const::Unmodeled(..) => return Err(escaping()),
                        };
                        grow(&mut stack, parts.len().saturating_add(1), m)?;
                        stack.push(Step::Exit((c, ty), parts.clone()));
                        stack.extend(parts.iter().map(|&(c, t)| Step::Enter(c, t)));
                        continue;
                    }
                };
                let below = parts.iter().try_fold(1u64, |n, part| {
                    nodes
                        .get(part)
                        .map(|&p| n.saturating_add(p))
                        .ok_or_else(|| invariant("a constant's part was not walked"))
                })?;
                m.hold::<u8>(&mut held, entry)?;
                nodes.insert(key, below);
            }
            nodes
                .get(&(c, ty))
                .copied()
                .ok_or_else(|| invariant("a constant was not walked"))
        })();
        m.release(held.saturating_add(vec_bytes(&stack)));
        walked
    }

    /// Where the `n` parts of an aggregate constant of type `ty` lie in its bytes, as the AIR
    /// datalayout lays it out in memory: a struct's fields at their offsets, an array's elements at
    /// their allocation size apart, and a vector's lanes packed at their width, which must be whole
    /// bytes (a vector of narrower lanes packs bits, which the blob does not write). Placing a
    /// constant ([`Planner::blob_nodes`]) and writing it ([`Planner::serialize`]) both read this,
    /// so they meet the same refusals. A part count other than the type's, or a part that would
    /// pass the aggregate's bytes, is an invariant violation: no write passes the constant's own
    /// bytes.
    fn parts_at(&self, ty: TypeId, n: usize) -> Result<PartsAt<'_>, Error> {
        let types = self.e.module.types();
        let (at, count) = match types.get(ty) {
            Some(Type::Struct { fields, .. }) => {
                let offs = self
                    .layouts
                    .field_offsets(ty)
                    .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
                (PartsAt::Fields(fields, offs), fields.len().min(offs.len()))
            }
            Some(Type::Array { elem, len }) => {
                let stride = self
                    .layouts
                    .alloc_size(*elem)
                    .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
                let count = usize::try_from(*len).unwrap_or(usize::MAX);
                (PartsAt::Strided(*elem, stride), count)
            }
            Some(Type::Vector { elem, len }) => {
                let lane = self
                    .layouts
                    .store_size(*elem)
                    .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
                let bits = match types.get(*elem) {
                    Some(Type::Int(w)) => u64::from(*w),
                    _ => lane.saturating_mul(8),
                };
                if lane.checked_mul(8) != Some(bits) {
                    return Err(not_lowered(AccessCause::Initializer));
                }
                (PartsAt::Strided(*elem, lane), *len as usize)
            }
            _ => return Err(not_lowered(AccessCause::Initializer)),
        };
        if count != n {
            return Err(invariant("an aggregate constant of the wrong arity"));
        }
        // Each part within the aggregate's bytes; a part of no known size refuses where it is
        // written, as before.
        let total = self
            .layouts
            .store_size(ty)
            .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
        let last = match at {
            PartsAt::Fields(..) => 0..n,
            PartsAt::Strided(..) => n.saturating_sub(1)..n,
        };
        for i in last {
            let (t, off) = at
                .part(i)
                .ok_or_else(|| invariant("a constant's part out of range"))?;
            if let Some(size) = self.layouts.store_size(t) {
                if off.checked_add(size).is_none_or(|end| end > total) {
                    return Err(invariant("a constant's part past its bytes"));
                }
            }
        }
        Ok(at)
    }

    /// Write constant `c` of type `ty` as its in-memory bytes at `at` of `out` (little endian,
    /// the AIR datalayout: [`Planner::parts_at`]), never past its own bytes. The address of another
    /// constant is that one's offset in `out` (`pointed`), and `addresses` gets the word's place. Any
    /// other constant expression has no bytes; placing the constant met every such refusal first
    /// ([`Planner::blob_nodes`]) and charged the nodes this visits.
    fn serialize(
        &self,
        (c, ty, at): (ConstId, TypeId, usize),
        out: &mut [u8],
        (pointed, addresses): (&BTreeMap<GlobalId, u64>, &mut Vec<u32>),
        m: &mut Meter,
    ) -> Result<(), Error> {
        let escaping =
            || -> Error { Unsupported::not_implemented(Feature::ConstantGlobalEscaping).into() };
        let consts = self.e.module.consts();
        // The constant's own bytes: no write may pass them.
        let end = self
            .layouts
            .store_size(ty)
            .and_then(|n| usize::try_from(n).ok())
            .and_then(|n| at.checked_add(n))
            .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
        let mut stack = vec![(c, ty, at)];
        while let Some((c, ty, at)) = stack.pop() {
            let k = consts
                .get(c)
                .ok_or_else(|| invariant("a constant out of range"))?;
            match &k.value {
                Const::Null | Const::Undef | Const::Poison => {}
                Const::Int(_) | Const::Wide(_) | Const::Float(_) => {
                    let words = match &k.value {
                        Const::Int(v) | Const::Float(v) => std::slice::from_ref(v),
                        Const::Wide(words) => words,
                        _ => &[],
                    };
                    let n = self
                        .layouts
                        .store_size(ty)
                        .ok_or_else(|| not_lowered(AccessCause::Initializer))?;
                    let n =
                        usize::try_from(n).map_err(|_| not_lowered(AccessCause::OffsetWidth))?;
                    let to = at
                        .checked_add(n)
                        .filter(|&to| to <= end)
                        .ok_or_else(|| invariant("a blob write past its constant"))?;
                    let dst = out
                        .get_mut(at..to)
                        .ok_or_else(|| invariant("a blob write out of range"))?;
                    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
                    for (d, byte) in dst.iter_mut().zip(bytes.chain(std::iter::repeat(0))) {
                        *d = byte;
                    }
                }
                Const::Aggregate(elems) => {
                    let placed_bytes = elems
                        .len()
                        .saturating_mul(std::mem::size_of::<(TypeId, u64)>());
                    m.charge(placed_bytes)?;
                    let parts = self.parts_at(ty, elems.len())?;
                    let placed: Vec<(TypeId, u64)> = (0..elems.len())
                        .map(|i| parts.part(i))
                        .collect::<Option<_>>()
                        .ok_or_else(|| invariant("a constant's part out of range"))?;
                    grow(&mut stack, elems.len(), m)?;
                    for (&e, (t, off)) in elems.iter().zip(placed) {
                        let off = usize::try_from(off)
                            .map_err(|_| not_lowered(AccessCause::OffsetWidth))?;
                        stack.push((e, t, at.saturating_add(off)));
                    }
                    m.release(placed_bytes);
                }
                Const::GlobalAddr(_) | Const::Expr(_) => {
                    let (g, past) = self.constant_address(c).ok_or_else(escaping)?;
                    let offset = (pointed.get(&g))
                        .ok_or_else(|| invariant("a constant pointed at without its place"))?
                        .wrapping_add_signed(past);
                    let dst = (out.get_mut(at..end))
                        .and_then(|rest| rest.first_chunk_mut::<8>())
                        .ok_or_else(|| invariant("a blob address past its constant"))?;
                    *dst = offset.to_le_bytes();
                    grow(addresses, 1, m)?;
                    addresses.push(
                        u32::try_from(at).map_err(|_| not_lowered(AccessCause::OffsetWidth))?,
                    );
                }
                Const::FuncAddr(_) | Const::InlineAsm(_) | Const::Unmodeled(..) => {
                    return Err(escaping())
                }
            }
        }
        Ok(())
    }

    /// The threadgroup arena: the static globals as Metal lays them out, then the parameter
    /// regions.
    ///
    /// Metal places a kernel's static threadgroup objects in the reverse of the order of their
    /// last references in the function, each at the next offset aligned to its alignment and to
    /// at least 4 bytes, from 0 ([`Planner::metal_order`]; measured on an M3 Max and an M4). The
    /// layout is otherwise unobservable, but an integer threadgroup address names a byte of it
    /// (`lower::access::local`), so the arena is that layout. The globals of `typed` (in global
    /// order) are held out of it ([`Planner::typed_threadgroup`]): the rest keep Metal's order.
    fn threadgroup_arena(&self, typed: &[SharedPlan], m: &mut Meter) -> Result<ArenaLayout, Error> {
        let (order, metal_layout) = self.metal_order(m)?;
        let mut objects = Vec::new();
        grow(&mut objects, order.len(), m)?;
        for g in order {
            if typed.binary_search_by_key(&g, |s| s.global).is_ok() {
                continue;
            }
            let global = self
                .e
                .module
                .global(g)
                .ok_or_else(|| invariant("a global out of range"))?;
            let size = self
                .layouts
                .alloc_size(global.value_ty)
                .ok_or_else(|| not_lowered(AccessCause::GlobalVariable))?;
            let align = self.global_align(g, global.value_ty)?.max(METAL_TG_ALIGN);
            objects.push((ArenaObject::Global(g), size, align));
        }
        let mut arena = ArenaLayout::in_placement_order(&objects, m)?;
        arena.metal_layout = metal_layout;
        for b in &self.e.ep.params {
            let ParamRole::Threadgroup(arg) = &b.role else {
                continue;
            };
            let AbiInt::Const(index) = arg.location.index else {
                return Err(not_lowered(AccessCause::UnfixedLocation));
            };
            // Metal threadgroup lengths are multiples of 16 bytes; every region starts on one.
            grow(&mut arena.dynamic, 1, m)?;
            arena.dynamic.push(DynamicRegion {
                param: b.param,
                index,
                align: 16,
            });
        }
        (arena.imageblock, arena.imageblock_refused) = match self.imageblock() {
            Ok(region) => (region, None),
            Err(cause) => (None, Some(cause)),
        };
        Ok(arena)
    }

    /// The flat form of a threadgroup object of type `ty` ([`FlatShared`]): `ty` a nest of one or
    /// more arrays over one scalar or vector leaf whose size in Metal's layout is a power of two,
    /// its leaves at most `u32::MAX - 1`. `None` for any other type.
    fn flat_shared(&self, ty: TypeId) -> Option<FlatShared> {
        let types = self.e.module.types();
        let (mut leaf, mut leaves, mut depth) = (ty, 1u64, 0u32);
        while let Some(Type::Array { elem, len }) = types.get(leaf) {
            leaves = leaves.checked_mul(*len)?;
            leaf = *elem;
            depth += 1;
            if depth > super::alloca::MAX_DEPTH {
                return None;
            }
        }
        let scalar_or_vector = match types.get(leaf) {
            Some(Type::Vector { elem, .. }) => types
                .get(*elem)
                .is_some_and(|t| t.is_float() || matches!(t, Type::Int(_))),
            Some(t) => t.is_float() || matches!(t, Type::Int(_)),
            None => false,
        };
        let leaf_bytes = self.layouts.alloc_size(leaf)?;
        let leaves = u32::try_from(leaves)
            .ok()
            .filter(|n| *n > 0 && *n < u32::MAX)?;
        (depth > 0 && scalar_or_vector && leaf_bytes.is_power_of_two()).then_some(FlatShared {
            leaf,
            leaves,
            leaf_bytes: u32::try_from(leaf_bytes).ok()?,
        })
    }

    /// The static threadgroup globals held as typed objects, and the arena of the rest (`full`
    /// when none is typed).
    ///
    /// A global is a `Workgroup` variable of its own type, each leaf in its held form
    /// (`memory::alloca`: a `half` in an `f32` that is always a `half` value, a `float` as itself),
    /// where every access of it is a plain load or store of exactly the subobject at its offset
    /// shape, its pointers merge with no other root, escape, are stored or compared with another
    /// root's, and no atomic reaches it ([`RootUse`]). Its loads and stores are then those of the
    /// held value through an access chain, contained by clamping each dynamic index to its level
    /// (`lower::access::local`), with no conversion to and from a `half`'s bits and no sub-word
    /// merge of a word's other bytes, which the arena's two word atomics do: the value a load
    /// returns is the one the last store stored, as in Metal's memory, NaN bits included. A
    /// 32-bit array's element is one typed load or store whose clamped indices hoist out of a
    /// loop, where the arena checks each word's byte offset.
    ///
    /// Only a kernel's static objects, without `[[threadgroup(n)]]` regions or an imageblock: Metal
    /// reports its static length (`tg_metal_static`), and the encoder's lengths must fit beside
    /// it, which the consumer checks against the reported length. A held object may take more bytes
    /// than Metal's (a `half`'s four), so an object is typed only while the function's workgroup
    /// memory stays within the device's limit with the whole arena counted, and only where the
    /// held object takes at most twice its own bytes (no 8-bit leaf held in four times them).
    /// Without a threadgroup pointer of no known object (`Root::Dynamic`: loaded, or an integer
    /// address), as such a pointer could address any byte of Metal's layout. The objects take
    /// their size from `room`, as typed allocas do. An object some access indexes
    /// at an offset that is not one constant is typed only where it is a nest of arrays over one
    /// scalar or vector leaf of a power-of-two size, declared flat with one sink leaf after its
    /// own ([`FlatShared`]); any other such object (a struct, or arrays of one) stays in the
    /// arena, whose sink contains it.
    fn typed_threadgroup(
        &self,
        full: ArenaLayout,
        room: &mut Room,
        m: &mut Meter,
    ) -> Result<(ArenaLayout, Vec<SharedPlan>), Error> {
        if full.entries.is_empty() || !self.threadgroup_typable(m)? {
            return Ok((full, Vec::new()));
        }
        let limit = super::arena::workgroup_limit(
            crate::pipeline::sym::Stage::Kernel,
            &self.p.fields().limits,
        );
        let available = limit.available.saturating_sub(limit.wrapper);
        let mut total = full.static_size;
        let mut typed: Vec<SharedPlan> = Vec::new();
        let chosen = (|| -> Result<(), Error> {
            for e in &full.entries {
                m.tick(1)?;
                let ArenaObject::Global(g) = e.object else {
                    continue;
                };
                let ty = self
                    .e
                    .module
                    .global(g)
                    .ok_or_else(|| invariant("a global out of range"))?
                    .value_ty;
                let u = self.uses(Root::Global(g));
                let plain = u.dereferenced
                    && u.typed
                    && !(u.atomic || u.merged || u.escapes || u.stored || u.cross_compare);
                if !plain || self.e.module.types().holds_pointer(ty) {
                    continue;
                }
                let flat = match u.indexed {
                    true => match self.flat_shared(ty) {
                        Some(f) => Some(f),
                        None => continue,
                    },
                    false => None,
                };
                let Some(shape) = super::alloca::typed_ty(self.e, self.p, ty, false, m)?.ok()
                else {
                    continue;
                };
                let size = shape.size();
                let held = shape.held_bytes(m);
                shape.release(m);
                let held = held?;
                let twice = e.size.saturating_mul(2).checked_next_multiple_of(16);
                if twice.is_none_or(|t| held.checked_next_multiple_of(16).is_none_or(|b| b > t)) {
                    continue;
                }
                // A flat object's sink: one more leaf, in its held form.
                let sink = flat.map_or(0, |f| held / u64::from(f.leaves));
                let bytes = held
                    .saturating_add(sink)
                    .checked_next_multiple_of(16)
                    .unwrap_or(u64::MAX);
                let Some(grown) = total.checked_add(bytes).filter(|t| *t <= available) else {
                    continue;
                };
                if !room.take(ty, size, m)? {
                    continue;
                }
                total = grown;
                grow(&mut typed, 1, m)?;
                typed.push(SharedPlan {
                    global: g,
                    ty,
                    bytes,
                    flat,
                });
            }
            Ok(())
        })();
        chosen?;
        if typed.is_empty() {
            return Ok((full, typed));
        }
        // The objects are in global order (the arena's entries are), as the lookups search them.
        let mut arena = self.threadgroup_arena(&typed, m)?;
        arena.metal_layout = false;
        Ok((arena, typed))
    }

    /// Whether the entry's static threadgroup globals may be typed
    /// ([`Planner::typed_threadgroup`]): a kernel without `[[threadgroup(n)]]` regions or an
    /// imageblock, none of whose threadgroup pointers (values or constants) may have the dynamic
    /// root.
    fn threadgroup_typable(&self, m: &mut Meter) -> Result<bool, Error> {
        if !matches!(self.e.ep.stage, crate::air::abi::Stage::Kernel { .. }) {
            return Ok(false);
        }
        let regions = self
            .e
            .ep
            .params
            .iter()
            .any(|b| matches!(b.role, ParamRole::Threadgroup(_) | ParamRole::Imageblock(_)));
        if regions {
            return Ok(false);
        }
        let types = self.e.module.types();
        let values = self.prov.values;
        let threadgroup = |v: Value| {
            self.e
                .module
                .value_ty(self.e.func, v)
                .and_then(|t| types.get(t))
                .is_some_and(|t| {
                    matches!(
                        t,
                        Type::Ptr {
                            space: AddrSpace::Threadgroup | AddrSpace::ThreadgroupImageblock
                        }
                    )
                })
        };
        let facts = self
            .prov
            .facts
            .iter()
            .filter_map(|(v, f)| Some((values.value(*v)?, f)))
            .chain(
                self.prov
                    .const_facts
                    .iter()
                    .map(|(c, f)| (Value::Const(*c), f)),
            );
        for (v, f) in facts {
            m.tick(1)?;
            if threadgroup(v) && has_dynamic(self.prov.sets.get(f.roots)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The entry's static threadgroup objects in the order Metal places them, and whether that
    /// order is known to be Metal's.
    ///
    /// Metal places the objects in the reverse of the order of their last references in the
    /// function: walking the body backwards (blocks in layout order, each block's instructions in
    /// order, an instruction's operands and the constants they name), the first object met lies
    /// at 0, the next after it, and so on. Measured on an M3 Max and an M4 over kernels whose
    /// module order, first-reference order and last-reference order all differ, last references
    /// in either arm of a branch and in an atomic, and objects that a function constant removes.
    /// The order is known only when the body names every object and no instruction or constant
    /// names two of them (whose order no measurement fixes); otherwise the objects are placed in
    /// module order, which nothing observes, and no integer address reads them
    /// ([`ArenaLayout::metal_layout`]). A module declaring function constants is refused there
    /// too: Metal lays out the specialized function.
    fn metal_order(&self, m: &mut Meter) -> Result<(Vec<GlobalId>, bool), Error> {
        let globals = &self.e.module.parts().globals;
        let mut tg: Vec<GlobalId> = Vec::new();
        for (g, global) in globals.iter() {
            m.tick(1)?;
            if global.space == AddrSpace::Threadgroup {
                grow(&mut tg, 1, m)?;
                tg.push(g);
            }
        }
        if tg.is_empty() {
            return Ok((tg, true));
        }
        let body = self
            .e
            .module
            .func(self.e.func)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("the entry function has no body"))?;
        // The threadgroup object each constant names, children before parents (`ConstTable::iter`).
        let consts = self.e.module.consts();
        let mut named: Vec<Named> = Vec::new();
        grow(&mut named, consts.len(), m)?;
        for (_, k) in consts.iter() {
            m.tick(1)?;
            let here = match &k.value {
                Const::GlobalAddr(g)
                    if globals.get(*g).map(|x| x.space) == Some(AddrSpace::Threadgroup) =>
                {
                    Named::One(*g)
                }
                v => v.children().iter().try_fold(Named::None, |acc, c| {
                    m.tick(1)?;
                    Ok::<_, Error>(
                        acc.and(named.get(c.raw() as usize).copied().unwrap_or(Named::None)),
                    )
                })?,
            };
            named.push(here);
        }
        // Each object's last reference: the index of the instruction that names it last.
        let mut last: BTreeMap<GlobalId, usize> = BTreeMap::new();
        let entry = tree_bytes(1, std::mem::size_of::<(GlobalId, usize)>());
        let mut charged = 0usize;
        let mut known = true;
        let walk = (|| -> Result<(), Error> {
            for (at, (_, inst)) in body.insts.iter().enumerate() {
                m.tick(1)?;
                let mut here = Named::None;
                inst.kind.for_each_value(|v| {
                    if let Value::Const(c) = v {
                        here =
                            here.and(named.get(c.raw() as usize).copied().unwrap_or(Named::None));
                    }
                });
                match here {
                    Named::None => {}
                    Named::One(g) => {
                        if last.insert(g, at).is_none() {
                            m.charge(entry)?;
                            charged += entry;
                        }
                    }
                    Named::Many => known = false,
                }
            }
            Ok(())
        })();
        let order = walk.and_then(|()| {
            known &= last.len() == tg.len();
            if known {
                let mut by_last: Vec<(usize, GlobalId)> = Vec::new();
                grow(&mut by_last, last.len(), m)?;
                by_last.extend(last.iter().map(|(&g, &at)| (at, g)));
                by_last.sort_unstable_by(|a, b| b.cmp(a));
                Ok(by_last.into_iter().map(|(_, g)| g).collect())
            } else {
                Ok(tg)
            }
        });
        m.release(charged);
        Ok((order?, known))
    }

    /// The threadgroup arena's imageblock region, when it has a model; `None` for an entry with
    /// no imageblock, and the cause where its imageblock parameters give it none, which
    /// `lower::access::imageblock` refuses a use with.
    ///
    /// A kernel's explicit imageblock parameter: exactly one explicit imageblock with an
    /// `air.imageblock_data_size` and a power-of-two `air.arg_type_align_size`, unaliased.
    /// `air.imageblock_data` names no imageblock, so a kernel with two has none
    /// ([`ImageblockCause::TwoImageblocks`]); one without a data size is
    /// [`ImageblockCause::DataSize`], and another layout without a model
    /// [`ImageblockCause::Layout`]. The cell stride is the data size
    /// rounded up to the alignment (Metal's own sizes already are multiples): the layout is
    /// unobservable, and a stride that is not would misalign every other cell's fields. A cell
    /// pointer may reach past the data size (a `{half v}` cell stored as a `half2`, a slice of a
    /// `half2` from it), which Metal holds, each cell its own (its imageblock is 8 bytes a pixel
    /// for that layout, measured on the M3): the stride then covers the widest access through a
    /// cell pointer, [`Planner::imageblock_reach`].
    ///
    /// A tile function's implicit imageblock: with an explicit layout aliased onto it, that
    /// layout's cell, as above but a whole number of words (its members are the attachments'
    /// texels at their offsets); with only one implicit imageblock, its layout's members' extent
    /// rounded up to a word. No function observes the stride. `lower::access::tile` checks the layouts against each other and the
    /// attachments.
    fn imageblock(&self) -> Result<Option<ImageblockRegion>, ImageblockCause> {
        let of = |kind: ImageblockKind| {
            self.e.ep.params.iter().filter_map(move |b| match &b.role {
                ParamRole::Imageblock(arg) if arg.kind == kind => Some((b, arg)),
                _ => None,
            })
        };
        let mut explicit = of(ImageblockKind::Explicit);
        let mut implicit = of(ImageblockKind::Implicit);
        let (first_explicit, second_explicit) = (explicit.next(), explicit.next());
        let (first_implicit, second_implicit) = (implicit.next(), implicit.next());
        if second_explicit.is_some() || second_implicit.is_some() {
            return Err(ImageblockCause::TwoImageblocks);
        }
        let layout = ImageblockCause::Layout;
        match (first_explicit, first_implicit) {
            (Some((b, arg)), implicit) if arg.alias_implicit || implicit.is_none() => {
                let size = (arg.data_size.filter(|n| *n > 0)).ok_or(ImageblockCause::DataSize)?;
                let align = (b.ty.align.filter(|a| a.is_power_of_two())).ok_or(layout)?;
                // A tile function's cells are whole words, which its staging zeroes where no
                // attachment texel covers them (`lower::access::tile`).
                let align = if arg.alias_implicit {
                    align.max(4)
                } else {
                    align
                };
                let size = match arg.alias_implicit {
                    true => size,
                    false => size.max(self.imageblock_reach().ok_or(layout)?),
                };
                Ok(Some(ImageblockRegion {
                    param: b.param,
                    cell_bytes: size.checked_next_multiple_of(align).ok_or(layout)?,
                }))
            }
            (None, Some((b, arg))) => Ok(Some(ImageblockRegion {
                param: b.param,
                cell_bytes: self.implicit_cell_bytes(arg).ok_or(layout)?,
            })),
            (None, None) => Ok(None),
            // An unaliased explicit imageblock beside an implicit one has no model.
            (Some(_), _) => Err(layout),
        }
    }

    /// An implicit imageblock's cell bytes: its layout's members' extent rounded up to a word,
    /// `None` for a layout it does not name or past 4 GiB.
    fn implicit_cell_bytes(&self, arg: &ImageblockArg) -> Option<u32> {
        let layout = self.e.structs.get(usize::try_from(arg.layout?.0).ok()?)?;
        let mut end = 0u32;
        for m in &layout.members {
            let n = m.size.checked_mul(m.array_len.max(1))?;
            end = end.max(m.offset.checked_add(n)?);
        }
        Some(end.checked_next_multiple_of(4)?.max(4))
    }

    /// The end of the widest access through a kernel's cell pointers (`air.imageblock_data`):
    /// the highest byte past its cell's start that a load, a store, an atomic, or a slice write
    /// reaches through one, 0 for none. An access at an offset the analysis does not bound, or
    /// before the cell, adds nothing: `lower::access` and `lower::texture::slice` check each
    /// against the cell and refuse what it does not hold.
    fn imageblock_reach(&self) -> Option<u32> {
        let mut end = 0u32;
        for (r, u) in &self.prov.uses {
            if !imageblock_cell(self.e, *r) {
                continue;
            }
            if let Extent::Span { lo, hi } = u.extent {
                if lo >= 0 {
                    end = end.max(u32::try_from(hi).ok()?);
                }
            }
        }
        Some(end)
    }

    /// Whether `v` is an implicit imageblock parameter.
    fn implicit_imageblock_param(&self, v: Value) -> bool {
        let Value::Arg(a) = v else { return false };
        self.e.ep.params.iter().any(|b| {
            b.param == a.raw()
                && matches!(&b.role, ParamRole::Imageblock(arg) if arg.kind == ImageblockKind::Implicit)
        })
    }

    /// The entry's payload parameter (`air.payload`), if it has one.
    fn payload_param(&self) -> Option<u32> {
        self.e
            .ep
            .params
            .iter()
            .find(|b| matches!(b.role, ParamRole::Payload { .. }))
            .map(|b| b.param)
    }

    /// Whether the entry has an implicit imageblock or an explicit one aliased onto it: tile
    /// shading.
    fn tile_shading(&self) -> bool {
        self.e.ep.params.iter().any(|b| match &b.role {
            ParamRole::Imageblock(arg) => {
                arg.kind == ImageblockKind::Implicit || arg.alias_implicit
            }
            _ => false,
        })
    }

    /// How a typed object would hold type `ty`: its shape is built ([`super::alloca::typed_ty`], in
    /// work linear in its distinct types), and a shape whose size fits in `room` takes it
    /// from the room. The shape is dropped and its ledger bytes returned; a budget stop is an
    /// error, never an untyped placement.
    fn fit(&self, ty: TypeId, room: &mut Room, m: &mut Meter) -> Result<Fit, Error> {
        Ok(match self.shape_size(ty, false, m)? {
            Some(size) if room.take(ty, size, m)? => Fit::Typed,
            Some(_) => Fit::OverRoom,
            None => Fit::Untyped,
        })
    }

    /// The size of the typed shape of `ty`, with its simdgroup matrices as fragments when
    /// `fragments`; `None` when no typed object holds it. The shape is dropped and its ledger bytes returned.
    fn shape_size(
        &self,
        ty: TypeId,
        fragments: bool,
        m: &mut Meter,
    ) -> Result<Option<TypedSize>, Error> {
        Ok(
            match super::alloca::typed_ty(self.e, self.p, ty, fragments, m)? {
                Ok(shape) => {
                    let out = shape.size();
                    shape.release(m);
                    Some(out)
                }
                Err(_) => None,
            },
        )
    }

    /// The allocas a typed object may hold, in instruction order: each one's type, and its size with
    /// its simdgroup matrices as fragments. Those that hold matrices
    /// and fit `room` in instruction order, as every typed object before them does, are the
    /// candidates for holding fragments (`memory::fragment`). The vector's charge is added to
    /// `charged`.
    fn eligible(
        &self,
        body: &crate::air::ir::Body,
        mut room: Room,
        charged: &mut usize,
        m: &mut Meter,
    ) -> Result<(Vec<(InstId, TypeId, TypedSize)>, BTreeSet<InstId>), Error> {
        let mut out = Vec::new();
        let mut candidates = BTreeSet::new();
        for (id, inst) in body.insts.iter() {
            let InstKind::Alloca { ty, .. } = &inst.kind else {
                continue;
            };
            let u = self.uses(Root::Alloca(id));
            // A pointer-holding alloca is a pointer cell in the arena.
            let cell = self.e.module.types().holds_pointer(*ty);
            if !u.typed || u.merged || u.escapes || u.stored || u.cross_compare || cell {
                continue;
            }
            let Some(size) = self.shape_size(*ty, true, m)? else {
                continue;
            };
            provenance::grow_working(&mut out, 1, charged, m)?;
            out.push((id, *ty, size));
            if room.take(*ty, size, m)? && size.fragments {
                m.charge(provenance::map_entry_bytes::<InstId, ()>())?;
                *charged = charged.saturating_add(provenance::map_entry_bytes::<InstId, ()>());
                candidates.insert(id);
            }
        }
        room.release(m);
        Ok((out, candidates))
    }

    /// The private arena and the typed allocas, in instruction order. An alloca a typed object
    /// cannot hold, or one past `room`, has its place in the arena; so, where `device`, does one an
    /// access indexes at run time ([`Planner::private_memory`]).
    ///
    /// An alloca that holds simdgroup matrices is typed only when they hold fragments
    /// (`memory::fragment`): the candidates are found in a first pass over the room, and the held
    /// ones take their room first. They fit together, since they fit among the first pass's typed
    /// objects; the other allocas then take the room left in instruction order. With them, the `<64
    /// x T>` instructions that are fragments.
    fn allocas(
        &self,
        room: &mut Room,
        device: bool,
        m: &mut Meter,
    ) -> Result<(ArenaLayout, Vec<AllocaPlan>, Vec<InstId>), Error> {
        let body = self
            .e
            .module
            .func(self.e.func)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("the entry function has no body"))?;
        let mut charged = 0;
        let placed = self.place_allocas(body, (room, device), &mut charged, m);
        m.release(charged);
        placed
    }

    fn place_allocas(
        &self,
        body: &crate::air::ir::Body,
        (room, device): (&mut Room, bool),
        charged: &mut usize,
        m: &mut Meter,
    ) -> Result<(ArenaLayout, Vec<AllocaPlan>, Vec<InstId>), Error> {
        let (eligible, candidates) = self.eligible(body, room.copy(m)?, charged, m)?;
        let super::fragment::Fragments { held, values } =
            super::fragment::held(self.e, &self.layouts, &self.prov, &candidates, m)?;
        for (id, ty, size) in &eligible {
            if held.contains(id) && !room.take(*ty, *size, m)? {
                return Err(invariant("allocas holding fragments past the room"));
            }
        }
        let mut arena = ArenaLayout::default();
        if self.private_may_be_null(m)? {
            arena.static_size = NULL_WORD;
            arena.null_word = true;
        }
        let mut typed = Vec::new();
        let mut next = eligible.iter().peekable();
        for (id, inst) in body.insts.iter() {
            let InstKind::Alloca { ty, count, align } = &inst.kind else {
                continue;
            };
            let count =
                (self.e.module.int(*count)).ok_or_else(|| not_lowered(AccessCause::AllocaCount))?;
            // A type with a member no typed object holds (a chunked vector) has a place in the
            // arena, whose leaves hold every such member; so does a simdgroup matrix's `<64 x
            // half>` storage that holds more than fragments.
            let shape = next.next_if(|(e, _, _)| *e == id).copied();
            let fragments = held.contains(&id);
            let typed_here = match shape {
                Some(_) if fragments => true,
                Some(_) if device && self.uses(Root::Alloca(id)).indexed => false,
                Some((_, _, size)) if !size.fragments => room.take(*ty, size, m)?,
                _ => false,
            };
            if typed_here {
                grow(&mut typed, 1, m)?;
                typed.push(AllocaPlan {
                    inst: id,
                    ty: *ty,
                    count,
                    fragments,
                });
                continue;
            }
            // An arena past `u64` is past its `u32` offsets' bound, which selection checks when a
            // pointer into the arena is used; a ledger refusal stays.
            let size = self
                .layouts
                .alloc_size(*ty)
                .ok_or_else(|| not_lowered(AccessCause::PrivateType))?
                .checked_mul(count)
                .ok_or(Error::LimitExceeded(Limit::PrivateArenaBytes))?;
            let abi = self
                .layouts
                .abi_align(*ty)
                .ok_or_else(|| not_lowered(AccessCause::PrivateType))?;
            let align = align.map_or(abi, |a| a.bytes().max(abi));
            arena
                .place(ArenaObject::Alloca(id), size, align, m)
                .map_err(|err| {
                    if err == too_large() {
                        Error::LimitExceeded(Limit::PrivateArenaBytes)
                    } else {
                        err
                    }
                })?;
        }
        Ok((arena, typed, values))
    }

    /// Whether some pointer into the private arena may be null: a root set holds an alloca and
    /// the null root (a `phi` or `select` of an alloca's address and null, or a pointer a cell
    /// may hold null at). Such an alloca is merged, so it is never typed: its pointers are
    /// private-arena offsets. So may one whose bits are an integer (`CellFacts::spilled`): no
    /// object's may be null's 0. One work unit per interned set.
    fn private_may_be_null(&self, m: &mut Meter) -> Result<bool, Error> {
        if self.prov.cells.spilled {
            return Ok(true);
        }
        for roots in self.prov.sets.iter() {
            m.tick(1)?;
            if roots.first() == Some(&Root::Null)
                && roots.iter().any(|r| matches!(r, Root::Alloca(_)))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether some pointer into the threadgroup arena may be null: a root set holds the null
    /// root and a threadgroup object, a `[[threadgroup(n)]]` region or a cell of the imageblock,
    /// the arena's last region. Such an object is merged, so it is never typed. One work unit per
    /// interned set and per root of one that holds null.
    fn threadgroup_may_be_null(&self, m: &mut Meter) -> Result<bool, Error> {
        for roots in self.prov.sets.iter() {
            m.tick(1)?;
            if roots.first() != Some(&Root::Null) {
                continue;
            }
            for r in roots {
                m.tick(1)?;
                if self.in_threadgroup_memory(*r) || imageblock_cell(self.e, *r) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether `root` is a threadgroup object or a `[[threadgroup(n)]]` region.
    fn in_threadgroup_memory(&self, root: Root) -> bool {
        match root {
            Root::Global(g) => {
                self.e.module.global(g).map(|x| x.space) == Some(AddrSpace::Threadgroup)
            }
            Root::Param(p) => (self.e.ep.params.iter())
                .any(|b| b.param == p && matches!(b.role, ParamRole::Threadgroup(_))),
            _ => false,
        }
    }

    /// The wide roots, of a function where a buffer pointer has a dynamic root (`dynamic`): the
    /// component of that root over the buffer pointers' root sets, so a pointer and every operand
    /// it is computed from share one width. A buffer root whose pointer escapes stays static: a
    /// loaded pointer is the device address it holds, and an escaping root's stored or converted
    /// address is `SlotGuestBase` plus its displacement.
    ///
    /// So is a constant whose address the function keeps ([`Planner::kept_constants`]), and where
    /// one constant is, every one compared with another: the two sides of a compare share one
    /// width.
    ///
    /// Each distinct set is joined once, so the union-find reads the roots of the interned sets,
    /// not of every pointer.
    fn wide_roots(&self, dynamic: bool, m: &mut Meter) -> Result<BTreeSet<Root>, Error> {
        if !dynamic {
            return Ok(BTreeSet::new());
        }
        let mut charged = 0;
        let wide = (|| {
            let distinct = self.distinct_buffer_root_sets(&mut charged, m)?;
            let mut kept = Vec::new();
            for root in self.kept_constants() {
                m.tick(1)?;
                provenance::push_working(&mut kept, [Root::Dynamic, root], &mut charged, m)?;
            }
            let mut compared = Vec::new();
            for (root, _) in self.constants().filter(|(_, u)| u.cross_compare) {
                m.tick(1)?;
                provenance::push_working(&mut compared, root, &mut charged, m)?;
            }
            let sets = (distinct.iter().map(|id| self.prov.sets.get(*id)))
                .chain(kept.iter().map(<[Root; 2]>::as_slice))
                .chain([compared.as_slice()]);
            super::roots::wide_roots(sets, m)
        })();
        m.release(charged);
        wide
    }

    /// Each program-scope constant whose address the function keeps or decides by: made an integer,
    /// stored in memory threads share, or compared with a pointer that is no constant's
    /// ([`provenance::RootUse::addressed`]). A pointer read back from there is an address, so the
    /// constant has one, in memory the pipeline holds ([`Planner::const_globals`]).
    fn kept_constants(&self) -> impl Iterator<Item = Root> + '_ {
        (self.constants())
            .filter(|(_, u)| u.escapes || u.addressed)
            .map(|(root, _)| root)
    }

    /// Each program-scope constant the function reaches that has bytes, with its uses.
    fn constants(&self) -> impl Iterator<Item = (Root, &RootUse)> + '_ {
        (self.prov.uses.iter()).filter_map(|(&root, u)| {
            let Root::Global(g) = root else { return None };
            let constant = (self.e.module.global(g))
                .is_some_and(|g| g.space == AddrSpace::Constant && !g.thread_local);
            (constant && !self.is_static_sampler(g)).then_some((root, u))
        })
    }

    /// The representation of every pointer value, the offsets, and the handle-table classes.
    fn reprs(
        &self,
        const_globals: &[ConstGlobalPlan],
        typed_allocas: &[AllocaPlan],
        typed_shared: &[SharedPlan],
        wide_roots: &BTreeSet<Root>,
        m: &mut Meter,
    ) -> Result<Reprs, Error> {
        let values = self.prov.values;
        let mut repr: Vec<Option<Repr>> = Vec::new();
        m.reserve_exact(&mut repr, values.len())?;
        repr.resize(values.len(), None);
        let mut offsets = Vec::new();
        m.reserve(
            &mut offsets,
            self.prov.facts.len() + self.prov.const_facts.len(),
        )?;
        let mut strided = Vec::new();
        let mut shapes = Vec::new();
        let mut root_sets = Vec::new();
        m.reserve(
            &mut root_sets,
            self.prov.facts.len() + self.prov.const_facts.len(),
        )?;
        let types = self.e.module.types();
        // The two lookup maps below (`InstId` and `GlobalId` keys are both `u32` newtypes).
        m.charge(
            (typed_allocas.len() + const_globals.len())
                .saturating_mul(provenance::map_entry_bytes::<InstId, u32>()),
        )?;
        let typed: BTreeMap<InstId, u32> = typed_allocas
            .iter()
            .enumerate()
            .filter_map(|(i, a)| Some((a.inst, u32::try_from(i).ok()?)))
            .collect();
        let private: BTreeMap<GlobalId, u32> = const_globals
            .iter()
            .enumerate()
            .filter(|(_, c)| c.form == ConstGlobalForm::Private)
            .filter_map(|(i, c)| Some((c.global, u32::try_from(i).ok()?)))
            .collect();
        // Walked in place: the facts, then the pointer constants (no n-sized copy).
        let entries = self
            .prov
            .facts
            .iter()
            .zip(self.prov.classes.iter().copied())
            .map(|((v, f), c)| (*v, *f, c))
            .chain(self.prov.const_facts.iter().filter_map(|(c, f)| {
                let v = values.id(Value::Const(*c))?;
                let class = match self.e.module.consts().get(*c).map(|k| &k.value) {
                    Some(Const::GlobalAddr(g)) if self.is_static_sampler(*g) => {
                        Class::Handle(HandleClass::Sampler)
                    }
                    _ => Class::Unknown,
                };
                Some((v, *f, class))
            }));
        for (v, f, class) in entries {
            m.tick(1)?;
            // An implicit imageblock's pointer parameter has no lowered form: a tile function
            // reaches the imageblock through its intrinsics, and any pointer computed from the
            // parameter is refused below.
            if values
                .value(v)
                .is_some_and(|v| self.implicit_imageblock_param(v))
            {
                continue;
            }
            let ty = values
                .value(v)
                .and_then(|v| self.e.module.value_ty(self.e.func, v))
                .ok_or_else(|| invariant("a pointer value without a type"))?;
            let Some(Type::Ptr { space }) = types.get(ty) else {
                return Err(invariant("a pointer fact on a non-pointer value"));
            };
            let roots = self.prov.sets.get(f.roots);
            let array = self.prov.abi.handle_arrays(roots);
            let table = buffer_table_root(&self.prov.abi, roots);
            let r = match (class, *space) {
                (Class::Handle(class), _) => Repr::Handle {
                    class,
                    cands: f.roots,
                },
                (Class::Byte | Class::Unknown, _) if array.is_some() => Repr::HandleArray {
                    class: array.ok_or_else(|| invariant("a handle array without a class"))?,
                },
                (Class::Byte | Class::Unknown, AddrSpace::Thread) if table.is_some() => {
                    Repr::BufferTable {
                        param: table.ok_or_else(|| invariant("a buffer table without a param"))?,
                    }
                }
                (Class::Conflict, _) => {
                    return Err(Unsupported::not_representable(Feature::HandleAsPointer).into())
                }
                // An imageblock cell pointer is an offset into the threadgroup arena, where the
                // imageblock is the last region: only `air.imageblock_data` makes one, and a
                // pointer that may be null is null at 0. Any other (an implicit imageblock's
                // parameter) is tile shading's when the entry has an implicit imageblock.
                (_, AddrSpace::ThreadgroupImageblock) => {
                    let cell = |r: &Root| *r == Root::Null || imageblock_cell(self.e, *r);
                    if !roots.iter().all(cell) {
                        let refusal = if self.tile_shading() {
                            Unsupported::not_implemented(Feature::TileShading)
                        } else {
                            Unsupported::imageblocks(ImageblockCause::CellPointer)
                        };
                        return Err(refusal.into());
                    }
                    Repr::TgPtr
                }
                // A pointer into a typed threadgroup object has it as its one root: the object's
                // pointers merge with no other's (`Planner::typed_threadgroup`).
                (_, AddrSpace::Threadgroup) => match roots {
                    [Root::Global(g)] => match typed_shared.binary_search_by_key(g, |s| s.global) {
                        Ok(i) => Repr::TgTyped(
                            u32::try_from(i).map_err(|_| invariant("a typed object past u32"))?,
                        ),
                        Err(_) => Repr::TgPtr,
                    },
                    _ => Repr::TgPtr,
                },
                // An object or mesh function's payload: an offset into its payload arena, for a
                // pointer whose one root is the payload parameter; any other is not implemented. In
                // any other function, and as a mesh output that is no handle, the address space
                // is refused. So is a ray's payload, whose functions nothing runs.
                (_, AddrSpace::ObjectData)
                    if matches!(
                        self.e.ep.stage,
                        crate::air::abi::Stage::Object { .. } | crate::air::abi::Stage::Mesh { .. }
                    ) =>
                {
                    match (roots, self.payload_param()) {
                        ([Root::Param(p)], Some(payload)) if *p == payload => Repr::PayloadPtr,
                        _ => return Err(Unsupported::not_implemented(Feature::MeshShading).into()),
                    }
                }
                (
                    _,
                    space @ (AddrSpace::RayData | AddrSpace::ObjectData | AddrSpace::MeshOutput),
                ) => {
                    return Err(
                        Unsupported::not_implemented(Feature::AddressSpace(space.raw())).into(),
                    )
                }
                // Canonicalization gives every generic pointer one space or refuses it
                // (`canon::generic`).
                (_, AddrSpace::Generic) => {
                    return Err(invariant("a generic pointer survived canonicalization"))
                }
                (_, AddrSpace::Thread) => match roots {
                    [Root::Alloca(a)] => match typed.get(a) {
                        Some(&i) => Repr::PrivPtr(PrivForm::Typed(i)),
                        None => Repr::PrivPtr(PrivForm::Arena),
                    },
                    // A thread-local global, the one thread-space global placed: its `Private`
                    // variable (`ConstGlobalForm::Private`).
                    [Root::Global(g)] => match private.get(g) {
                        Some(&i) => Repr::ConstPtr(ConstForm::Private(i)),
                        None => Repr::PrivPtr(PrivForm::Arena),
                    },
                    // A table of handles or buffers is in no memory: no one offset names an element
                    // of it or a place in the arena.
                    _ if roots.iter().any(|r| self.prov.abi.table(*r)) => {
                        return Err(Unsupported::not_representable(Feature::HandleAsPointer).into())
                    }
                    _ => Repr::PrivPtr(PrivForm::Arena),
                },
                (_, AddrSpace::Device | AddrSpace::Constant) => {
                    let private = match roots {
                        [Root::Global(g)] => private.get(g).copied(),
                        _ => None,
                    };
                    match private {
                        Some(i) => Repr::ConstPtr(ConstForm::Private(i)),
                        // Every non-null root of a buffer pointer's set is in one component
                        // (`wide_roots` joined them), and a pointer constant's set holds at
                        // most one, so its first non-null root decides its width.
                        None => Repr::BufPtr {
                            roots: f.roots,
                            wide: roots
                                .iter()
                                .find(|r| **r != Root::Null)
                                .is_some_and(|r| wide_roots.contains(r)),
                        },
                    }
                }
            };
            if let Some(slot) = repr.get_mut(v.index()) {
                *slot = Some(r);
            }
            let untyped = matches!(r, Repr::BufPtr { .. } | Repr::PrivPtr(PrivForm::Arena));
            if let (true, Shape::Strided { base, strides }) = (untyped, f.shape) {
                grow(&mut strided, 1, m)?;
                strided.push((v, base, strides));
            }
            let typed = matches!(
                r,
                Repr::TgTyped(_) | Repr::PrivPtr(PrivForm::Typed(_)) | Repr::ConstPtr(_)
            );
            if let Some(shape) = f.shape.known().filter(|_| typed) {
                grow(&mut shapes, 1, m)?;
                shapes.push((v, shape));
            }
            offsets.push((v, f.range, f.align));
            root_sets.push((v, f.roots));
        }
        offsets.sort_unstable_by_key(|(v, _, _)| *v);
        strided.sort_unstable_by_key(|(v, _, _)| *v);
        shapes.sort_unstable_by_key(|(v, _)| *v);
        root_sets.sort_unstable_by_key(|(v, _)| *v);
        Ok(Reprs {
            repr,
            offsets,
            strided,
            shapes,
            root_sets,
        })
    }
}

#[cfg(test)]
mod tests;
