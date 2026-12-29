//! `lower::access`: loads, stores, address arithmetic, atomics, and memory intrinsics.
//!
//! **Pointer values**. A buffer pointer whose root set holds only static parameter slots (and
//! possibly null) is the fat pointer `uvec2(root, offset)`: `root` is `2 + n` for `[[buffer(n)]]`
//! (0 is null) and `offset` the `u32` Metal byte offset from the slot's bind offset, wrapping
//! (static roots need no `Int64`). A GEP is integer arithmetic on the offset with strides
//! from the AIR datalayout, and reads an `i64` index that is a zero or sign extension of a narrower
//! value as that value ([`index`]); `bitcast`, `addrspacecast`, and `freeze` copy the pointer,
//! `select` selects it, and a phi or a block-crossing pointer is demoted as the `uvec2`
//! ([`lowered_pointer`], [`spirv_type`]).
//!
//! **Accesses** ([`Access`]). A non-atomic load or store of a scalar or 2–4-lane vector is one
//! leaf (`memory::leaf`) through the slot's descriptor view (`memory::views`): the
//! descriptor-relative byte offset is the slot's `SlotBindOffset` residual plus the pointer's
//! offset, or the pointer's offset alone through a uniform view, whose descriptor starts at the bind
//! address ([`AccessPlan::uniform`]). A pointer with several candidate slots is dispatched by a switch-at-use on its root; the
//! default arm is the null root, whose load is 0 and whose store is dropped. A narrow float's arms
//! carry its bits beside its value (`leaf::carried`), so a load stored unchanged keeps the bits
//! its arm read, a NaN's payload included. Containment is the
//! normative check (`memory::contain`) against the storage view's bound size (`OpArrayLength`,
//! the padded range). Four 4-byte stores of one block at consecutive words of one slot, with
//! nothing between them that touches memory, are emitted together where the last stands
//! ([`quad`]): one 16-byte store where each invocation finds their address a multiple of 16 and the
//! 16 bytes inside the slot, else the four. Loads of one block at neighbouring constant offsets of
//! a slot nothing writes, reached by its device address, are read from one pointer, and so are those
//! at neighbouring offsets of one loaded `constant` pointer ([`joined`]).
//!
//! **Slots** ([`finish_slots`]). A kernel's slot that its device binds
//! (`DeviceProfile::binds_kernel_buffers`) and that only its own typed accesses reach is a storage
//! view of set 0 at its pushed bind offset; every other slot is read at its device address
//! (`BufferForm::Psb`, the PSB leaf of `psb`). The pulled vertex fetch's source buffers are slots
//! under the same rules ([`pulled`]): one sharing a read-only buffer argument's Metal index is that
//! argument's slot, widened to a `Whole` storage slot; any other is a read-only `Whole` storage
//! slot of its own.
//!
//! **Census names**. A slot's form is decided after its accesses are selected, so a strategy's
//! census name reads the finished plan ([`AccessPlan::check`], [`BufferReach`]): an access that
//! reaches a device-address slot or a wide pointer's allocation is named apart from a descriptor
//! access of the same strategy (`.psb`, or `.psb_and_view` when it may reach both), and `.checked`
//! names the check its targets take as emitted. A strategy whose side may be an arena or buffer
//! memory names that side's
//! [`SideReach`] (`.arena`), and a memory intrinsic names each side apart (`.to_<reach>`,
//! `.from_<reach>`, `copy::MemOp::name`).
//!
//! **Arenas** ([`local`]): threadgroup and private-arena pointers are `u32` byte offsets into their
//! arena (`memory::arena`); typed allocas and constant `Private` globals are typed objects with
//! clamped dynamic indices (`memory::alloca`). A kernel's explicit imageblock is the threadgroup
//! arena's last region, its cells reached through `air.imageblock_data` ([`imageblock`]).
//!
//! **The `ArgumentTable`** ([`table`]). Push fields that do not fit the stage's push window are
//! read from the stage's `ArgumentTable` uniform buffer, which this family declares and counts as
//! one more uniform descriptor in the per-stage limits.
//!
//! **Atomics, memory intrinsics, and the constant blob**: `air` and LLVM memory atomics on buffer
//! slots, wide pointers, and the threadgroup arena, typed (`u64`, native `f32` add) ones through
//! device addresses ([`atomic`]); `memcpy`/`memmove`/`memset` between buffers, wide pointers,
//! arenas, and the blob ([`copy`]); pointers into the pipeline constant blob and loads through them
//! ([`blob`]).
//!
//! **Buffer tables** ([`buffer_table`]): table pointers are `u32` offsets into the table; a load of
//! an element pointer is the element's static fat pointer, a dynamic element index clamped into the
//! elements the load may read.
//!
//! **Dynamic roots** ([`dynamic`]): pointers loaded from memory (buffers and pointer cells that do
//! not forward) or made from integers, pointers whose address escapes, and every pointer sharing a
//! root component with them, are wide pointers: the `u64` device address of the byte each names,
//! which is also its Metal address. An access through one is at that address as given, with no
//! root table, search, bounds check or count, apart from the null floor (an access under 64 KiB
//! loads the zero range and stores nothing) and a speculative load, which is its slot's access;
//! a stored or converted pointer is its Metal address.
//!
//! **Handles** ([`handle`]): texture and sampler values with static candidates are `u32` handle
//! indices (`memory::handles`); a `select`, `phi`, `freeze`, or cast of them is integer arithmetic,
//! and a handle-array parameter is a byte offset whose element loads yield the element slot's
//! handle, clamped into the elements the load may read. A texture handle loaded from an argument
//! buffer is its set-1 heap element, the index its resource ID holds. A visible-function table
//! loaded from one is its resource ID, the device address of its words ([`function_table`]).
//!
//! **Pointer values** ([`mod@pointer`]): `null`, `undef`, and `poison` pointers are the null root
//! (a `select` side, a phi's incoming value, a GEP base, an access's pointer); compares of device
//! and constant pointers compare offsets within one object and Metal addresses (`SlotGuestBase`
//! plus displacement, or a wide pointer's address) otherwise; a stored or converted static pointer
//! is its Metal address; an instruction on a handle of a family lowered elsewhere is refused as
//! that family.
//!
//! **Volatile accesses**. A volatile load or store is selected as the same instruction without
//! `volatile` and then takes its volatile form (`volatile_form`): every word load and store it
//! composes carries SPIR-V's `Volatile` (performed, once, never combined), in the function's memory
//! model, whose coherence it keeps. Loads of read-only memories (the constant blob, typed constant
//! objects) stay plain, and a handle's load (MSL copies no texture or sampler from a volatile place)
//! and a buffer-table element's, which reads no memory at the access, are refused volatile.
//!
//! Not lowered yet (`Unsupported{Lowering(Access), NotImplemented}`): coherent accesses of
//! threadgroup memory, 64-bit threadgroup atomics, compares involving the constant blob or a
//! typed constant and another object, and aggregate accesses.

pub mod atomic;
pub mod blob;
pub mod buffer_table;
pub mod cell;
pub mod copy;
pub mod dynamic;
mod emit;
pub(crate) mod extent;
pub mod function_table;
pub mod handle;
pub mod icb;
pub mod imageblock;
pub mod index;
pub mod joined;
pub mod local;
pub mod object;
pub(crate) mod phis;
pub mod pointer;
pub(crate) mod psb;
pub mod pulled;
pub mod quad;
pub(crate) mod root_sets;
pub mod table;
pub mod tile;

pub use emit::emit;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiInt, ParamBinding, ParamRole};
use crate::air::ir::gep::{Over, Step};
use crate::air::ir::{AddrSpace, CastOp, Inst, InstId, InstKind, Type, Value, ValueId};
use crate::budget::Meter;
use crate::device::DeviceProfile;
use crate::error::{AccessCause, Error, Feature, ImageblockCause, LowerFamily, Unsupported};
use crate::lower::emit::EmitCx;
use crate::lower::select::{DescriptorCounts, FamilyPlans, Plan, SelectCx, SlotChoice};
use crate::lower::strategy::FamilyStrategy;
use crate::memory::contain::Check;
use crate::memory::leaf::{self, Coherence, Leaf, Units};
use crate::memory::plan::{ConstantBlob, SlotPlan};
use crate::memory::provenance::{Repr, Root};
use crate::memory::views::{self, View};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::{AccessSet, BufferForm, PushLoc, PushPlacement, Window};
use crate::pipeline::sym::{PushField, SlotRef, Stage};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, TypeId, Value as SValue};
use crate::spirv::ir::{Constant, ExecMode, Type as SType};

/// The root number of the null pointer.
pub const NULL_ROOT: u32 = 0;

/// The root number of the constant blob in a static fat pointer whose root set mixes blob-form
/// constant globals with parameter slots: above every slot's `2 + n`.
pub const BLOB_ROOT: u32 = u32::MAX;

/// The root number of `[[buffer(n)]]`.
pub fn slot_root(index: u32) -> u32 {
    index.saturating_add(2)
}

/// The access strategies.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AccessStrategy {
    /// A static-root fat pointer computed from other pointers.
    Pointer(PtrOp),
    /// A leaf load.
    Load(Access),
    /// A leaf store.
    Store(Access),
    /// Four 4-byte stores of one block at consecutive words of one slot, emitted where the last
    /// of them stands ([`quad`]): one 16-byte store where its offset is a multiple of 16, else
    /// the four.
    Quad(Box<quad::Quad>),
    /// A store of a [`quad::Quad`] other than its last: nothing here.
    Joined,
    /// An arena pointer or access (threadgroup and private arenas).
    Local(local::LocalStrategy),
    /// A memory atomic.
    Atomic(atomic::AtomicAccess),
    /// A pointer into the constant blob, or a load through one.
    Blob(blob::BlobStrategy),
    /// `llvm.memcpy`, `llvm.memmove`, or `llvm.memset`.
    Memory(copy::MemOp),
    /// A buffer-table pointer or element-pointer load.
    Table(buffer_table::TableStrategy),
    /// A wide (dynamic-root) pointer or an access through one.
    Dynamic(dynamic::DynStrategy),
    /// A texture or sampler handle value, or a handle-array offset.
    Handle(handle::HandleStrategy),
    /// A pointer compare, or a static pointer converted or stored.
    Value(pointer::PointerValue),
    /// A pointer stored into or loaded from a forwarding pointer cell.
    Cell(cell::CellStrategy),
    /// A kernel imageblock's cell pointer or extent.
    Imageblock(imageblock::ImageblockStrategy),
    /// An indirect-command object's word.
    Object(object::ObjectWord),
    /// An indirect-command operation's writes into its command's records under the identity
    /// domains.
    Commands(icb::Command),
    /// The commands an indirect command buffer holds.
    CommandCount(icb::Count),
    /// A word of a visible-function table read by its resource id.
    FunctionTable(function_table::TableWord),
}

/// An operand of a static fat pointer `select`: a fat pointer, or a pointer into the constant
/// blob (its offset) that the `select` places under [`BLOB_ROOT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtrSide {
    Fat(ValueId),
    Blob(local::LocalPtr),
    /// The null pointer constant (`null`, `undef`, or `poison`): `uvec2(0, 0)`.
    Null,
}

/// The operand `v` of a fat-pointer `select`.
fn select_side(cx: &mut SelectCx<'_>, v: Value) -> Result<PtrSide, Error> {
    if pointer::null_constant(cx, v) {
        return Ok(PtrSide::Null);
    }
    if blob::is_blob(cx, v)? {
        blob::use_blob(cx)?;
        return Ok(PtrSide::Blob(blob::blob_ptr(cx, v)?));
    }
    statics(cx, v)?;
    Ok(PtrSide::Fat(operand(cx, v)?))
}

/// A pointer-valued instruction on static-root fat pointers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtrOp {
    Gep(Gep),
    /// `bitcast`, `addrspacecast`, or `freeze`: the operand itself.
    Copy {
        of: ValueId,
    },
    /// `select c, t, f`.
    Select {
        c: ValueId,
        t: PtrSide,
        f: PtrSide,
    },
    /// A pointer loaded through a pointer that can only be null (a gated-off buffer argument,
    /// or a pointer loaded through one), or the `inttoptr` of an integer so loaded: the null
    /// pointer `uvec2(0, 0)`, as the zero a load there reads; no memory is read.
    NullLoad,
}

/// `getelementptr`: `offset + konst + Σ index · stride`, in wrapping `u32` arithmetic (the
/// low 32 bits of LLVM's wrapping 64-bit GEP arithmetic).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gep {
    pub base: ValueId,
    /// The constant part, mod 2^32.
    pub konst: u32,
    /// The dynamic indices with their byte strides (mod 2^32).
    pub terms: Vec<(ValueId, u32, IndexForm)>,
}

/// How a GEP index operand (held in the arithmetic family's form) becomes the index value mod
/// 2^32: its sign extension for an index of the operand's own type, or the extension an index
/// extension applies ([`index`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexForm {
    /// `i1`, sign-extended: `select(x, -1, 0)`.
    Bool,
    /// `i1`, zero-extended (`zext i1 to i64`): `select(x, 1, 0)`.
    BoolZero,
    /// `i2..i31` zero-extended in a `u32`: shifted up and arithmetically back.
    Narrow { bits: u8 },
    /// `i32`, sign-extended (a plain `i32` index, or `sext i32 to i64`).
    Word,
    /// `i2..i32` zero-extended (`zext` to `i64`): held zero-extended in a `u32`. The same word as
    /// [`IndexForm::Word`] modulo 2³²; only a 64-bit offset (a wide pointer) tells them apart.
    WordZero,
    /// `i33..i64` in a `u64`: its low word.
    Wide,
}

/// The dynamic terms of a GEP offset: `(index, byte stride mod 2^32, index form)`.
pub type GepTerms = Vec<(ValueId, u32, IndexForm)>;

/// One candidate slot of an access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    /// The slot, as an index into the memory plan's slots.
    pub slot: usize,
    /// Its root number (the switch-at-use literal).
    pub root: u32,
}

/// A leaf load or store through a static-root pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Access {
    pub ptr: ValueId,
    /// The stored value (stores only).
    pub value: Option<ValueId>,
    pub leaf: Leaf,
    /// The candidate slots, by root.
    pub targets: Vec<Target>,
    /// The pointer may be null (the switch default).
    pub null: bool,
    /// The coherence of a `*_coherent` access; `None` for the function's own.
    pub coherence: Option<Coherence>,
    /// A volatile access: every word it loads or stores carries `Volatile`.
    pub volatile: bool,
    /// The pointer may point into the constant blob (a load only): the blob, read under
    /// [`BLOB_ROOT`] in the switch-at-use, checked in the shader.
    pub blob: bool,
    /// A speculative load (`InstKind::Load`'s `speculative`), which runs where the program did
    /// not run it: under the identity domains with containment on, a slot it reaches by its
    /// device address is checked against its buffer whatever the load's offset
    /// ([`note_variable`], `emit::prepare`).
    pub speculative: bool,
}

impl Access {
    fn words(&self) -> u32 {
        let per = self
            .targets
            .iter()
            .map(|_| {
                // The residual reads, and the containment check (the PSB form,
                // which a slot may take after selection, costs the most).
                leaf_words(&self.leaf) + 64 + 160
            })
            .fold(0u32, u32::saturating_add);
        let blob = match self.blob {
            true => leaf_words(&self.leaf).saturating_add(96),
            false => 0,
        };
        per.saturating_add(blob)
            .saturating_add(16u32.saturating_mul(self.targets.len() as u32 + 2))
    }
}

fn leaf_words(l: &Leaf) -> u32 {
    l.cost()
}

impl Access {
    /// The buffer memory the access reaches in the finished plan `slots`: its targets' slots, and
    /// the constant blob's view when the pointer may point there.
    pub fn reach(&self, slots: &AccessPlan) -> BufferReach {
        let blob = if self.blob {
            BufferReach::VIEWS
        } else {
            BufferReach::NONE
        };
        slots.reach(&self.targets).union(blob)
    }

    /// Whether some target is checked in the shader as `slots` emits it ([`AccessPlan::check`]).
    fn checked(&self, slots: &AccessPlan) -> bool {
        self.targets
            .iter()
            .any(|t| slots.check(t) == Check::InShader)
    }

    /// The census name of a load or store named `base` (`access.load`, `access.store`):
    /// `.switch` for several candidate slots, then the reach of its targets
    /// ([`BufferReach::qualifier`]), then `.checked` when one of them is checked in the shader.
    fn name(&self, base: &'static str, slots: &AccessPlan) -> Cow<'static, str> {
        let switch = if self.targets.len() > 1 {
            ".switch"
        } else {
            ""
        };
        let checked = if self.checked(slots) { ".checked" } else { "" };
        match (switch, self.reach(slots).qualifier(), checked) {
            ("", "", "") => base.into(),
            (switch, reach, checked) => format!("{base}{switch}{reach}{checked}").into(),
        }
    }
}

/// How a strategy's accesses reach buffer memory: through descriptor views, which the shader
/// checks, by device address (a `BufferForm::Psb` slot, or a wide pointer), which is
/// checked in the shader unless containment is off, or both. Arenas and typed
/// objects are neither: their containment is their own ([`SideReach`]).
///
/// The census names a strategy that may reach either by its reach ([`BufferReach::qualify`]), so
/// that one name never covers two leaf encodings: a run of a descriptor access is no evidence for
/// a device-address access of the same strategy, nor the reverse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferReach {
    /// Some access is through a descriptor view.
    pub views: bool,
    /// Some access is by device address.
    pub addresses: bool,
}

impl BufferReach {
    /// No buffer memory.
    pub const NONE: BufferReach = BufferReach {
        views: false,
        addresses: false,
    };
    /// Descriptor views only.
    pub const VIEWS: BufferReach = BufferReach {
        views: true,
        addresses: false,
    };
    /// Device addresses only.
    pub const ADDRESSES: BufferReach = BufferReach {
        views: false,
        addresses: true,
    };

    /// Both reaches.
    pub fn union(self, other: BufferReach) -> BufferReach {
        BufferReach {
            views: self.views || other.views,
            addresses: self.addresses || other.addresses,
        }
    }

    /// The census qualifier of the reach: none without a device address, `.psb` with device
    /// addresses only, `.psb_and_view` with both.
    pub fn qualifier(self) -> &'static str {
        match (self.views, self.addresses) {
            (_, false) => "",
            (false, true) => ".psb",
            (true, true) => ".psb_and_view",
        }
    }

    /// The qualifier without its dot (`psb`, `psb_and_view`), or none for descriptor views alone.
    pub fn token(self) -> Option<&'static str> {
        self.qualifier().strip_prefix('.')
    }

    /// The census name `base` qualified by the reach ([`BufferReach::qualifier`]).
    pub fn qualify(self, base: &'static str) -> Cow<'static, str> {
        match self.qualifier() {
            "" => base.into(),
            q => format!("{base}{q}").into(),
        }
    }
}

/// What one side of an access reaches when it may be an arena or buffer memory (a memory
/// intrinsic's endpoint, a simdgroup block, a pointer word): buffer memory ([`BufferReach`]), or
/// the threadgroup or private arena, whose units are contained in the shader in every leg (unless
/// containment is off; a unit at a constant offset inside the arena's translation-time size needs
/// no check), whatever the profile's buffer encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideReach {
    /// Buffer memory: descriptor views, device addresses, or both.
    Buffer(BufferReach),
    /// An arena.
    Arena,
}

impl SideReach {
    /// The census token of the side: none for descriptor views alone (or no memory), else the
    /// buffer reach's ([`BufferReach::token`]) or `arena`.
    pub fn token(self) -> Option<&'static str> {
        match self {
            SideReach::Buffer(b) => b.token(),
            SideReach::Arena => Some("arena"),
        }
    }

    /// The census name `base` of a strategy with one side, qualified by the side's token
    /// (`base.<token>`).
    pub fn qualify(self, base: &'static str) -> Cow<'static, str> {
        match self.token() {
            None => base.into(),
            Some(t) => format!("{base}.{t}").into(),
        }
    }
}

impl AccessPlan {
    /// Whether target `t`'s slot is reached by its device address (`finish_slots`).
    pub fn by_address(&self, t: &Target) -> bool {
        matches!(
            self.slots.get(t.slot).copied().flatten(),
            Some(SlotLowering::Psb { .. })
        )
    }

    /// The containment check target `t` is named by: the in-shader check for a storage view, and
    /// for a device-address slot that reads its pushed length ([`AccessPlan::bounded`]), against
    /// which its accesses at an offset that is not a constant are checked (`emit::prepare`); none
    /// for any other device-address slot, which no access reaches at a run-time offset.
    pub fn check(&self, t: &Target) -> Check {
        match self.by_address(t) && !self.bounded.contains(&t.slot) {
            true => Check::None,
            false => Check::InShader,
        }
    }

    /// The reach of static-root `targets` ([`BufferReach`]).
    pub fn reach(&self, targets: &[Target]) -> BufferReach {
        targets
            .iter()
            .map(|t| {
                if self.by_address(t) {
                    BufferReach::ADDRESSES
                } else {
                    BufferReach::VIEWS
                }
            })
            .fold(BufferReach::NONE, BufferReach::union)
    }

    /// The form `finish_slots` gave pulled source buffer `slot` ([`pulled`]): its accessed slot's,
    /// or its own.
    pub fn source_lowering(&self, slot: SlotRef) -> Option<SlotLowering> {
        match self.pulled.iter().find(|p| p.slot == slot)?.reach {
            pulled::Reach::Shared { slot } => self.slots.get(slot).copied().flatten(),
            pulled::Reach::Own(l) => Some(l),
        }
    }

    /// The reach of the pulled reads of source buffer `slot` ([`AccessPlan::source_lowering`]).
    pub fn source_reach(&self, slot: SlotRef) -> BufferReach {
        match self.source_lowering(slot) {
            Some(SlotLowering::Psb { .. }) => BufferReach::ADDRESSES,
            Some(SlotLowering::View) => BufferReach::VIEWS,
            None => BufferReach::NONE,
        }
    }
}

impl FamilyStrategy for AccessStrategy {
    fn name(&self, plans: &FamilyPlans) -> Cow<'static, str> {
        let slots = &plans.access;
        match self {
            AccessStrategy::Pointer(PtrOp::Gep(_)) => "access.gep".into(),
            AccessStrategy::Pointer(PtrOp::Copy { .. }) => "access.pointer_copy".into(),
            AccessStrategy::Pointer(PtrOp::Select { .. }) => "access.pointer_select".into(),
            AccessStrategy::Pointer(PtrOp::NullLoad) => "access.pointer_null_load".into(),
            AccessStrategy::Load(a) => a.name("access.load", slots),
            AccessStrategy::Store(a) => a.name("access.store", slots),
            AccessStrategy::Quad(q) => q.stores[0].name("access.store_quad", slots),
            AccessStrategy::Joined => "access.store_joined".into(),
            AccessStrategy::Local(l) => l.name(&slots.local).into(),
            AccessStrategy::Atomic(a) => a.name(slots),
            AccessStrategy::Blob(b) => b.name().into(),
            AccessStrategy::Memory(m) => m.name(slots),
            AccessStrategy::Table(t) => t.name().into(),
            AccessStrategy::Dynamic(d) => d.name(slots),
            AccessStrategy::Handle(h) => h.name(slots),
            AccessStrategy::Value(p) => p.name(slots),
            AccessStrategy::Cell(c) => c.name().into(),
            AccessStrategy::Imageblock(i) => i.name().into(),
            AccessStrategy::Object(o) => o.name(slots),
            AccessStrategy::Commands(c) => c.name(),
            AccessStrategy::CommandCount(_) => icb::Count::NAME.into(),
            AccessStrategy::FunctionTable(_) => "access.function_table.word".into(),
        }
    }

    fn words(&self) -> u32 {
        match self {
            AccessStrategy::Pointer(PtrOp::Gep(g)) => {
                12u32.saturating_add(12u32.saturating_mul(g.terms.len() as u32))
            }
            AccessStrategy::Pointer(PtrOp::Copy { .. }) => 2,
            AccessStrategy::Pointer(PtrOp::Select { .. }) => 6,
            AccessStrategy::Pointer(PtrOp::NullLoad) => 2,
            AccessStrategy::Load(a) | AccessStrategy::Store(a) => a.words(),
            AccessStrategy::Quad(q) => q.words(),
            AccessStrategy::Joined => 0,
            AccessStrategy::Local(l) => l.words(),
            AccessStrategy::Atomic(a) => a.words(),
            AccessStrategy::Blob(b) => b.words(),
            AccessStrategy::Memory(m) => m.words(),
            AccessStrategy::Table(t) => t.words(),
            AccessStrategy::Dynamic(d) => d.words(),
            AccessStrategy::Handle(h) => h.words(),
            AccessStrategy::Value(p) => p.words(),
            AccessStrategy::Cell(c) => c.words(),
            AccessStrategy::Imageblock(i) => i.words(),
            AccessStrategy::Object(o) => o.words(),
            AccessStrategy::Commands(c) => c.words(),
            AccessStrategy::CommandCount(_) => icb::Count::WORDS,
            AccessStrategy::FunctionTable(_) => function_table::TableWord::WORDS,
        }
    }
}

pub(crate) fn not_lowered(family: LowerFamily) -> Error {
    Unsupported::not_implemented(Feature::Lowering(family)).into()
}

/// The access family's refusal of the structure `cause` names.
fn refuse(cause: AccessCause) -> Error {
    Unsupported::access(cause).into()
}

/// The candidate slots and null-ness of static-root buffer pointer `v`, or the refusal of any
/// other pointer, including one that may point into the constant blob ([`buffer_roots`]).
fn static_roots(cx: &SelectCx<'_>, v: Value, m: &mut Meter) -> Result<(Vec<Target>, bool), Error> {
    let s = statics(cx, v)?;
    if s.in_blob {
        return Err(refuse(AccessCause::ConstantAddress));
    }
    Ok((held(s, m)?, s.null))
}

/// The candidate slots, null-ness, and blob-ness of static-root buffer pointer `v`: whether its
/// root set holds a blob-form constant global, besides parameter slots and null. Every buffer root
/// (a parameter or an element of a buffer table) maps to its slot through
/// `MemoryPlan::slot_of_root`; any other root is refused.
fn buffer_roots(
    cx: &SelectCx<'_>,
    v: Value,
    m: &mut Meter,
) -> Result<(Vec<Target>, bool, bool), Error> {
    let s = statics(cx, v)?;
    Ok((held(s, m)?, s.null, s.in_blob))
}

/// What [`buffer_roots`] reads, without copying the candidates: the set's facts, which
/// `root_sets::plan` read once for the function. A pointer whose candidates are only checked, not
/// held, reads them here at no cost per root.
fn statics<'c>(cx: &'c SelectCx<'_>, v: Value) -> Result<&'c root_sets::Statics, Error> {
    let Some(Repr::BufPtr { roots, wide: false }) = cx.memory.repr(v) else {
        return Err(refuse(AccessCause::PointerForm));
    };
    let set = cx
        .root_sets
        .get(roots)
        .ok_or_else(|| cx.invariant("a buffer pointer's root set was not read"))?;
    set.statics.as_ref().map_err(|r| r.error(cx))
}

/// The candidates of `s`, as an access holds them: one work unit per candidate, which also
/// stands for the walks of them the access makes while it is selected (placing them, noting their
/// units, and noting an ordered access's slots), and their bytes charged to the ledger for the
/// rest of the attempt, as the plan holds its strategies until emission ends.
fn held(s: &root_sets::Statics, m: &mut Meter) -> Result<Vec<Target>, Error> {
    let n = s.targets.len();
    m.tick(u32::try_from(n).unwrap_or(u32::MAX))?;
    m.charge(n.saturating_mul(std::mem::size_of::<Target>()))?;
    Ok(s.targets.to_vec())
}

/// The lowered representation of pointer value `v`: the fat pointer of a static-root buffer
/// pointer. A phi's incoming null constant is the null fat pointer, which the copy on its edge
/// materializes (`pointer::phi_incoming`), as it places a pointer into the blob under
/// [`BLOB_ROOT`]; any other constant incoming pointer is refused.
pub fn lowered_pointer(cx: &SelectCx<'_>, v: Value) -> Result<DemoteTy, Error> {
    if let Some(d) = object::lowered_pointer(cx, v) {
        return Ok(d);
    }
    if let Some(d) = handle::lowered_pointer(cx, v)? {
        return Ok(d);
    }
    if let Some(d) = dynamic::lowered_pointer(cx, v)? {
        return Ok(d);
    }
    if let Some(d) = local::lowered_pointer(cx, v)? {
        return Ok(d);
    }
    if let Some(d) = blob::lowered_pointer(cx, v)? {
        return Ok(d);
    }
    if let Some(d) = buffer_table::lowered_pointer(cx, v) {
        return Ok(d);
    }
    statics(cx, v)?;
    // The phi's incoming values, read once per phi.
    if let Some(e) = phis::incoming(cx, v)?.and_then(|i| phis::fat_refusal(cx, i)) {
        return Err(e);
    }
    Ok(DemoteTy::FatPtr)
}

/// The SPIR-V type of a pointer representation `ty`: `uvec2` for a fat pointer, `u32` for an arena
/// offset or a handle index, `u64` for a device address, `None` for the others.
pub fn spirv_type(mb: &mut ModuleBuilder, ty: &DemoteTy) -> BResult<Option<TypeId>> {
    match ty {
        DemoteTy::Address => Ok(Some(mb.uint_ty(64)?)),
        DemoteTy::ArenaOffset | DemoteTy::HandleIndex => Ok(Some(mb.uint_ty(32)?)),
        DemoteTy::FatPtr => {
            let u = mb.uint_ty(32)?;
            Ok(Some(mb.ty(SType::Vector { elem: u, len: 2 })?))
        }
        _ => Ok(None),
    }
}

/// How an accessed slot is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotLowering {
    /// Through its storage view.
    View,
    /// Through its device address (`BufferForm::Psb`). `start` is the start of the slot's window
    /// relative to the bind offset (0 for `Window::Whole`): the `u32` pointer offset is recovered
    /// as the unique 64-bit displacement in `[start, start + 2³²)` congruent to it (`psb`).
    Psb { start: i64 },
}

/// The access family's part of the per-function plan: how each accessed slot is reached, by
/// memory-plan slot index (the plan's `slots` carry the forms).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AccessPlan {
    pub slots: Vec<Option<SlotLowering>>,
    /// The narrow units device-address accesses load and store directly (`psb::narrow_units` of
    /// the profile): a sub-word store there is one narrow store instead of two word atomics.
    pub psb_units: Units,
    /// Under the identity domains, the buffer slots
    /// an access may reach at a byte offset that is not a translation-time constant, or a
    /// speculative load reaches ([`Access::speculative`], [`note_variable`]): each reads its
    /// `PushField::SlotBounds`, and each of those accesses whose emitted offset is not a constant,
    /// and each speculative load, is checked against its buffer (`emit::prepare`).
    pub variable: BTreeSet<SlotRef>,
    /// Under the identity domains, the buffer slots
    /// a load, a copy's read or a pulled fetch may reach, at any offset ([`note_variable`]): a
    /// read of one of `variable` whose emitted offset is not a constant is checked, and where the
    /// slot is reached by its device address reads `PushField::ZeroAddress` outside its buffer
    /// (`emit::prepare`, `pulled`), whatever offset its own access proved.
    pub read: BTreeSet<SlotRef>,
    /// Under the identity domains, the buffer slots
    /// an access reaches at a translation-time constant offset before the argument's address (a
    /// negative one, [`place_targets`]): no uniform view, which starts at the bind address, holds
    /// those bytes ([`AccessPlan::uniform`]).
    pub before: BTreeSet<SlotRef>,
    /// Under the identity domains, the buffer slots
    /// an access reaches at an offset that lowering does not emit as a translation-time constant
    /// ([`note_indexed`]): a load, store or atomic at an index the memory plan does not prove one
    /// value, through a `select` or phi of pointers or a pointer of several roots, and a copy that
    /// loops or starts at such an offset. None is a uniform view ([`AccessPlan::uniform`]). A
    /// speculative load at a constant offset is not one: it is emitted at that offset, and a uniform
    /// view's robust access contains it as a storage view's does.
    pub indexed: BTreeSet<SlotRef>,
    /// The memory-plan slots reached by their device address that read their
    /// `PushField::SlotBounds` ([`AccessPlan::variable`]): an access of one whose emitted offset
    /// is not a constant is checked against it (`emit::prepare`), and every access of one is
    /// named checked ([`AccessPlan::check`]).
    pub bounded: BTreeSet<usize>,
    /// Under the identity domains, a kernel on a device that binds its buffer arguments
    /// (`DeviceProfile::binds_kernel_buffers`): its storage views are its slots' buffers, each
    /// bound over its buffer, and its pipeline's robust buffer access 2 contains them
    /// (`RuntimeFact::RobustStorageBuffers`), so a view's load or store is not checked in the
    /// shader (`emit::prepare`); an atomic is (`emit::prepare_atomic`).
    pub robust_views: bool,
    /// The memory-plan slots of `robust_views`' storage views that are uniform views instead, on
    /// a device that binds constant-space arguments so (`DeviceProfile::binds_constant_buffers`):
    /// a constant-space argument that nothing writes, that no volatile or coherent access reaches,
    /// that no visible-function table is, and that every access reaches at a translation-time
    /// constant offset at or past the argument's address (none of [`AccessPlan::indexed`] or
    /// [`AccessPlan::before`]), but one the dispatch binds where no uniform range holds it
    /// (`LoweringInputs::storage_constant_buffers`). Its descriptor starts at the bind address, so
    /// it pushes no `SlotBindOffset` and an access reads it at its own offset, a constant. Its
    /// units are words, `uvec2` and `uvec4`: a narrower leaf is read from its word.
    pub uniform: BTreeSet<usize>,
    /// The words each uniform view declares (`DeviceProfile::uniform_view_words`); 0 where the
    /// function has none.
    pub uniform_words: u32,
    /// The arenas the function uses.
    pub local: local::LocalPlan,
    /// The function's index extensions ([`index`]): planned before any instruction is selected
    /// ([`index::plan_extensions`]).
    pub index_extensions: BTreeSet<InstId>,
    /// The function's index words ([`index`]): planned with the index extensions.
    pub index_words: BTreeSet<InstId>,
    /// The function's handle words ([`handle`]), each with its handle's class: integer loads of an
    /// argument-buffer member's resource id that only `inttoptr`s back to the handle read, held as
    /// the handle.
    pub handle_words: BTreeMap<InstId, crate::memory::provenance::HandleClass>,
    /// The constant handles ([`handle`]): each non-null pointer constant a handle phi takes in, with
    /// its handle index.
    pub handle_constants: BTreeMap<crate::air::ir::ConstId, u32>,
    /// The handle phis whose every constant incoming value is a handle: null, or one of
    /// `handle_constants` ([`handle`]).
    pub constant_phis: BTreeSet<InstId>,
    /// The `select`s and `phi`s that take a static handle beside an argument buffer's
    /// ([`handle`]).
    pub heap_merges: BTreeSet<InstId>,
    /// The static handles those merges take, and those stored where argument buffers' handles are
    /// read, each with its heap handle's parts.
    pub heap_sides: BTreeMap<ValueId, handle::HeapSide>,
    /// An upper estimate of the words the samplings of textures chosen among slots make their
    /// heap handles with (`handle::plan_chosen`).
    pub chosen_words: u32,
    /// The stores of handles into thread memory held as data ([`cell`]) and into device memory
    /// ([`handle`]), each writing its handle's resource ID.
    pub data_handles: BTreeSet<InstId>,
    /// The stores of handles, and of pointers no cell encodes, whose bytes nothing reads, which
    /// write nothing ([`cell`]).
    pub unread_stores: BTreeSet<InstId>,
    /// The `ptrtoint`s of handles whose every use is one of those stores, which store the handles.
    pub handle_bits: BTreeSet<InstId>,
    /// The argument buffers' textures held as their resource IDs, which such a store writes: every
    /// handle of a group, or none ([`handle`]).
    pub kept_ids: BTreeSet<InstId>,
    /// The slot groups of thread memory ([`cell`]) that hold such textures, as their IDs too.
    pub kept_cells: BTreeSet<InstId>,
    /// The groups of handles tried, each with whether it is held so.
    pub kept_groups: BTreeMap<u32, bool>,
    /// The encodings the loads of each pointer-cell slot group read ([`cell`]), by group: planned
    /// before any store is selected ([`cell::plan_reads`]).
    pub cell_reads: BTreeMap<InstId, cell::Reads>,
    /// The `ptrtoint`s whose bits go only into forwarding cells (`CellFacts::bits`) and whose
    /// pointer a cell holds in its own encoding: each emits nothing, and its stores store its
    /// pointer ([`cell`]). A wide pointer's bits take the integer path.
    pub cell_bits: BTreeSet<InstId>,
    /// The pointer-word loads from forwarding cells (`CellFacts::words`) whose pointer a cell holds
    /// in its own encoding: each loads its `inttoptr`s' pointer ([`cell`]). A wide pointer's word
    /// is loaded as data.
    pub cell_words: BTreeSet<InstId>,
    /// The push placement spills into the stage's `ArgumentTable` uniform buffer, whose descriptor
    /// `finish_slots` counted and whose fields this family reads ([`table`]).
    pub argument_table: bool,
    /// The constant blob the function reads ([`blob`]); the artifact carries the bytes of one the
    /// pipeline holds.
    pub blob: Option<ConstantBlob>,
    /// Wide pointers and the slots they reach ([`dynamic`]).
    pub dynamic: dynamic::DynamicPlan,
    /// Slots a typed atomic (`u64`, or a native `f32` add) reaches: reached by device address,
    /// the only typed alias of a slot's words ([`atomic`]).
    pub typed_slots: BTreeSet<usize>,
    /// The pulled vertex fetch's source buffers, by Metal index ([`pulled`]).
    pub pulled: Vec<pulled::PulledSlot>,
    /// Memory-plan slots whose Metal address (`SlotGuestBase`) a pointer compare reads
    /// ([`mod@pointer`]): a slot no access bounds gets the window `Whole`, so the consumer binds it
    /// and writes the field.
    pub observed: BTreeSet<usize>,
    /// Memory-plan slots a volatile, coherent, or atomic access reaches: what they read may change
    /// while the dispatch or draw runs.
    pub ordered: BTreeSet<usize>,
    /// Memory-plan slots whose memory nothing in the module writes ([`unwritten_slots`]), read
    /// through a storage view or, under the identity domains, their device address: their views
    /// are decorated `NonWritable`, and their device-address loads go through `NonWritable` places
    /// (`psb::PsbMem::read_only`), so the device may read them as read-only memory (on RADV a
    /// uniform read is a scalar load).
    pub unwritten: BTreeSet<usize>,
    /// Memory-plan slots read or written through a storage view whose memory no other argument and
    /// no pointer reaches, nor another dispatch while this one runs ([`unaliased_slots`]): the only
    /// view of one is not decorated `Aliased`.
    pub unaliased: BTreeSet<usize>,
    /// The loads of a block at neighbouring constant offsets, read from one pointer ([`joined`]).
    pub joined: joined::Joined,
    /// Memory-plan slots reached under the identity domains from their address as it is, each
    /// with the alignment the consumer holds that address to ([`address_alignment`],
    /// `RuntimeFact::AddressAlignment`): their argument's, or 4 (8 where a 64-bit atomic may reach
    /// it) for a slot of `LoweringInputs::word_bound_buffers`, at least the granularity their
    /// accesses reach ([`AccessPlan::reach`]). No access rounds the address
    /// (`psb::prepare_direct`), and a leaf at an offset proven a multiple of 8 or 16 is accessed
    /// at that alignment where the address is held to it (`memory::leaf`'s whole words), else at
    /// the address's. Every other device-address slot is reached from the word below each access
    /// (`psb::prepare_at`).
    pub aligned: BTreeMap<usize, u32>,
    /// The granularity in bytes at which the static-root accesses of each memory-plan slot reach
    /// its memory, the widest over them ([`note_reach`]): an access whose leaf is one narrow unit
    /// ([`leaf_reach`]) that unit's size, a 64-bit atomic 8, and any other 4, as it reaches words
    /// or wider units from a 4-aligned base. A slot whose alignment is below 4 is reached from its
    /// address as it is only where its alignment is at least this.
    pub reach: BTreeMap<usize, u32>,
    /// Some 64-bit atomic goes through a wide pointer ([`atomic`]), which may reach any slot's
    /// memory: a slot of `LoweringInputs::word_bound_buffers` is held to 8 ([`AccessPlan::aligned`]).
    pub wide_atomics64: bool,
    /// The units ([`Units`]) the static-root accesses of each slot read or write whole, by
    /// memory-plan slot index: narrow units whose storage access the profile has, and `uvec2`
    /// and `uvec4` units. The slot gets a view of each that its final view kind holds
    /// (`views::UnitViews::declare`).
    pub units: BTreeMap<usize, Units>,
    /// The handle loads of indirect-command objects whose every use is an encoder operand
    /// ([`object::plan_objects`]): each is its field's word, a `u64`.
    pub objects: BTreeSet<InstId>,
    /// The typed loads and stores whose access chain takes its defining `getelementptr`'s own
    /// index operands ([`local`]'s line-up rule), each with those operands: the access reads them
    /// where it stands, beside its pointer (`FamilyPlans::reads`).
    pub typed_indices: BTreeMap<InstId, Vec<Value>>,
    /// A heap read the shader checks observes its texel's alpha (`lower::texture`): every heap
    /// handle carries its texture's out-of-bounds-alpha flag beside its element
    /// (`memory::handles::Lookup::Flagged`), from the resource ID's word
    /// (`access::handle::identity_handle`).
    pub heap_alpha: bool,
    /// Some visible-function table is read by its resource ID ([`function_table`]), which takes
    /// the zero range's address ([`place_zero_address`]).
    pub table_words: bool,
    /// A heap texture's read through a sampler may hand back its border texels
    /// (`lower::texture::Through`), which bits 0-11 of the texture's resource ID's word hold
    /// (`docs/RESOURCE-ID.md`), as they do a slot's: each heap handle carries its word's low bits
    /// (`lower::texture::HANDLE_WORD`), which the read takes them from.
    pub heap_border: bool,
    /// A heap texture's `float` sample, gather or read of a sampled image maps an extended-range
    /// texture's UNORM codes to Metal's values (`lower::texture::extended_unorm`), which the
    /// texture's word decides: each heap handle carries its word's low bits
    /// (`lower::texture::HANDLE_WORD`) and, where the word names such a format,
    /// `extended_unorm::HANDLE_EXTENDED`.
    pub heap_extended: bool,
    /// With [`heap_extended`](Self::heap_extended), no such access maps the codes of a texture of
    /// an extended-range format held as UNORM codes, each being the device's texel: the function is
    /// lowered under `LoweringInputs::no_extended_handles`, and for neither a two-plane nor a
    /// `BGR10_XR_sRGB` texture through a handle.
    pub heap_uncoded: bool,
    /// A `float` access of a plain 2D texture through a handle, a write too, takes a padded 10-bit
    /// plane's codes where the texture's word names one (`LoweringInputs::padded_handles`): each
    /// heap handle carries the marks [`heap_extended`](Self::heap_extended)'s do
    /// (`lower::texture::PADDED_MARK`).
    pub heap_padded: bool,
    /// A `float` write of a storage image through a handle stores the texel as its texture's format
    /// is held (`LoweringInputs::alias_handles`): each handle of [`stored_handles`] carries which
    /// where its word names such a format (`lower::texture::alias`).
    ///
    /// [`stored_handles`]: Self::stored_handles
    pub heap_aliased: bool,
    /// Under `LoweringInputs::alias_handles`, the loads that define a storage image's handle.
    pub stored_handles: BTreeSet<ValueId>,
    /// With [`heap_extended`](Self::heap_extended), the function is lowered under
    /// `LoweringInputs::chroma_handles`: each heap handle carries whether its texture is of a
    /// 4:2:2 format (`lower::texture::chroma::HANDLE_CHROMA`), and each such access through a
    /// handle decodes where it is.
    pub heap_chroma: bool,
    /// With [`heap_extended`](Self::heap_extended), the function is lowered under
    /// `LoweringInputs::two_plane_handles`: each heap handle carries whether its texture is held in
    /// two planes (`lower::texture::planes::HANDLE_PLANES`), with its format's shape and the
    /// surface's range and matrix, and each such access through a handle reads Metal's texel where
    /// it is.
    pub heap_two_plane: bool,
    /// With [`heap_two_plane`](Self::heap_two_plane), such a texture may be of an `_sRGB` format
    /// (`LoweringInputs::two_plane_srgb`).
    pub heap_srgb_planes: bool,
    /// With [`heap_extended`](Self::heap_extended), the function is lowered under
    /// `LoweringInputs::xr_srgb_handles`: each heap handle carries whether its texture is of
    /// `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` (`lower::texture::extended_unorm::HANDLE_SRGB`), and each such access through a
    /// handle takes its colours through the sRGB transfer where it is.
    pub heap_xr_srgb: bool,
    /// The relaxed atomic loads an exit of a loop holding them depends on ([`atomic::spin`]): each
    /// acquires its memory. Planned before any instruction is selected.
    pub spins: BTreeSet<InstId>,
}

impl AccessPlan {
    /// Whether each heap handle carries the marks of its texture's format
    /// (`lower::texture::extended_unorm::handle_marks`) beside its word's low bits.
    pub fn marks_handles(&self) -> bool {
        (self.heap_extended && !self.heap_uncoded) || self.heap_chroma || self.heap_padded
    }

    /// The function reads, samples or gathers a `float` colour image through a handle, lowered
    /// under `inputs`.
    pub fn reads_float_handles(&mut self, inputs: &crate::pipeline::LoweringInputs) {
        self.heap_extended = true;
        self.heap_chroma = inputs.chroma_handles;
        self.heap_two_plane = inputs.two_plane_handles;
        self.heap_srgb_planes = inputs.two_plane_handles && inputs.two_plane_srgb;
        self.heap_xr_srgb = inputs.xr_srgb_handles;
        self.heap_uncoded = AccessPlan::uncoded_handles(inputs);
    }

    /// No handle names a texture whose codes a function lowered under `inputs` maps
    /// (`lower::texture::extended_unorm`).
    pub fn uncoded_handles(inputs: &crate::pipeline::LoweringInputs) -> bool {
        inputs.no_extended_handles && !inputs.two_plane_handles && !inputs.xr_srgb_handles
    }

    /// The form of the function's heap texture handles: flagged where they carry the
    /// out-of-bounds alpha ([`heap_alpha`](Self::heap_alpha)).
    pub fn lookup(&self) -> crate::memory::handles::Lookup {
        use crate::memory::handles::Lookup;
        match self.heap_alpha {
            true => Lookup::Flagged,
            false => Lookup::Element,
        }
    }
}

/// The access family's module-scope objects.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    /// The view of each accessed slot, by memory-plan slot index.
    pub views: Vec<Option<View>>,
    /// The arenas.
    pub local: local::LocalDecl,
    /// The constant blob's words, when the function reads the blob.
    pub blob: Option<crate::memory::blob::BlobWords>,
    /// The unit views of each accessed slot, by memory-plan slot index.
    pub units: Vec<views::UnitViews>,
}

/// Plan a used resource parameter (buffer, argument buffer, threadgroup, indirect constant).
/// Buffer and argument-buffer parameters are pointer values (their fat pointer); the other roles
/// are lowered elsewhere.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    match b.role {
        // A buffer table's value is an offset into the table; its elements are planned where their
        // pointers are loaded.
        ParamRole::Buffer(_) | ParamRole::ArgumentBuffer(_)
            if buffer_table::is_table_param(cx.entry, b) =>
        {
            Ok(())
        }
        ParamRole::Buffer(_) | ParamRole::ArgumentBuffer(_) if dynamic::is_wide_param(cx, b) => {
            dynamic::select_param(cx, b)
        }
        ParamRole::Buffer(_) | ParamRole::ArgumentBuffer(_) => {
            if cx.memory.slot_of_param(b.param).is_none() {
                // A parameter no access reaches has no slot; its value is never needed, except
                // by a pointer use that is not an access, which is refused where it is selected.
                return Ok(());
            }
            match statics(cx, Value::Arg(crate::air::ir::ArgIdx::new(b.param)))? {
                s if s.in_blob => Err(refuse(AccessCause::ConstantAddress)),
                _ => Ok(()),
            }
        }
        // A tile function's is its tile's memory, which the pass keeps. An object or mesh
        // function's payload is its own arena.
        ParamRole::Threadgroup(_) | ParamRole::Payload { .. } => local::select_param(cx, b),
        // The imageblock's value (a struct holding its opaque base) has no lowered form: a kernel
        // reaches the imageblock only through its intrinsics.
        ParamRole::Imageblock(_) => {
            Err(Unsupported::imageblocks(ImageblockCause::ParameterValue).into())
        }
        _ => Err(refuse(AccessCause::Parameter)),
    }
}

/// The value of a resource parameter `b`: the fat pointer `uvec2(2 + n, 0)` of `[[buffer(n)]]`.
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    if let ParamRole::Threadgroup(_) | ParamRole::Payload { .. } = &b.role {
        return local::param_value(cx, fb, b);
    }
    if buffer_table::is_table_param(cx.entry, b) {
        return buffer_table::param_value(fb);
    }
    if let Some(v) = dynamic::param_value(cx, fb, b)? {
        return Ok(v);
    }
    let index = match &b.role {
        ParamRole::Buffer(arg) | ParamRole::ArgumentBuffer(arg) => match arg.location.index {
            AbiInt::Const(i) => Some(i),
            _ => None,
        },
        _ => None,
    };
    let Some(index) = index else {
        return Err(cx.fail(format!("parameter {} is no buffer slot", b.param)));
    };
    let u = fb.uint_ty(32)?;
    let v2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let root = fb.module().scalar_const(u, u64::from(slot_root(index)))?;
    let zero = fb.module().scalar_const(u, 0)?;
    let c = fb.module().constant(Constant::Composite {
        ty: v2,
        parts: [root, zero].into(),
    })?;
    fb.module().const_value(c)
}

/// Choose the form of every accessed slot and of every pulled vertex source buffer, and add their
/// descriptors to `cx.descriptors`. Returns the form of each accessed slot, by memory-plan slot
/// index (`None` for slots the function does not access).
///
/// A slot is its device address, read from its own `SlotGuestBase`, and declares
/// `DeviceAddresses`; a kernel's slot on a device that binds its buffer arguments
/// (`DeviceProfile::binds_kernel_buffers`) is its storage view, unless a wide pointer, a typed
/// atomic or the stage-in fetch reaches it or the dispatch binds it below its argument's
/// alignment.
///
/// A pulled source buffer ([`pulled`]) shares the accessed slot of its Metal index, widened to a
/// `Whole` slot that the fetch reads too (a window outside the first 2³² bytes above the bind
/// offset is refused), or is a read-only `Whole` slot of its own, its device address. The working
/// tables are charged while they run.
pub fn finish_slots(
    cx: &mut SelectCx<'_>,
    m: &mut Meter,
) -> Result<Vec<Option<SlotChoice>>, Error> {
    let work = cx.memory.slots.len().saturating_mul(SLOT_WORK_BYTES);
    m.charge(work)?;
    let result = place_slots(cx, m);
    m.release(work);
    result
}

/// The ledger bytes `place_slots` works in per memory-plan slot: its form and window.
const SLOT_WORK_BYTES: usize =
    std::mem::size_of::<Option<SlotLowering>>() + std::mem::size_of::<Option<Window>>();

/// The field a slot's device address is read from under the identity domains: its Metal address,
/// the bound buffer's `gpuAddress` plus the bind offset, which is its Vulkan device address there,
/// less [`SLOT_ADDRESS_BIAS`] (`SlotGuestBase`'s value, a `uvec2`, low word first).
fn address_field(slot: SlotRef) -> PushField {
    PushField::SlotGuestBase(slot)
}

/// The bias of a buffer slot's `SlotGuestBase` word under the identity domains, 2^31: the runtime
/// pushes the slot's address less it. An access adds its 32-bit byte offset plus the bias, one
/// 32-bit add, to the word as an unsigned value: into the word's low half, with the carry into its
/// high half ([`psb::prepare_direct`]), which is the address plus the offset read as signed. Every
/// other read of the word adds the bias back the same way ([`pointer::slot_address`]). Neither is
/// a 64-bit add of a constant.
pub(crate) const SLOT_ADDRESS_BIAS: u64 = 1 << 31;

/// An access of buffer slot `slot`, a read where `read`, whose byte offset is a translation-time
/// constant only where `fixed`. Under the identity domains, a slot an access may reach at another
/// offset is checked
/// ([`AccessPlan::variable`]) and reads its `PushField::SlotBounds`, and a read is noted at any
/// offset ([`AccessPlan::read`]): which reads take `PushField::ZeroAddress` is known once the
/// slots' forms are ([`place_zero_address`]). A speculative load ([`Access::speculative`]) is
/// noted as at another offset, whatever its own. An access at a constant offset of a slot no other
/// access reaches at another stays unchecked.
pub(crate) fn note_variable(cx: &mut SelectCx<'_>, slot: SlotRef, fixed: bool, read: bool) {
    if read {
        cx.families.access.read.insert(slot);
    }
    if fixed {
        return;
    }
    cx.families.access.variable.insert(slot);
    cx.push.insert(PushField::SlotBounds(slot));
}

/// An access reaches buffer slot `slot` at an offset that lowering does not emit as a
/// translation-time constant ([`AccessPlan::indexed`]), under the identity domains.
pub(crate) fn note_indexed(cx: &mut SelectCx<'_>, slot: SlotRef) {
    cx.families.access.indexed.insert(slot);
}

/// Place `PushField::ZeroAddress` where some read may be checked on a slot reached by its device
/// address (`emit::prepare`, `pulled`): a slot of `variable` that a read reaches
/// ([`AccessPlan::read`]), in the device-address form of `lowering` (by memory-plan slot index)
/// or `own` (a pulled fetch's own source slots); and nowhere else. A read of a storage view
/// clamps its offset instead, and an atomic outside its buffer runs nothing. A read whose own
/// offset the memory plan proves one value counts too: emission checks it where its emitted
/// offset is not a constant (a select or a phi of pointers), which is not known before it, so
/// where every such read's emitted offset is a constant the field is placed and not read. A read of
/// a visible-function table by its resource ID takes the field too ([`function_table`]). A
/// `seq_cst` fence's add reaches the device's fence word past it too
/// (`sync::barrier::total_order`), so a function with one keeps the field.
fn place_zero_address(
    cx: &mut SelectCx<'_>,
    lowering: &[Option<SlotLowering>],
    own: &[(SlotRef, SlotLowering)],
) {
    let access = &cx.families.access;
    let checked_read =
        |slot: &SlotRef| access.variable.contains(slot) && access.read.contains(slot);
    let shared = (cx.memory.slots.iter().zip(lowering))
        .any(|(plan, l)| matches!(l, Some(SlotLowering::Psb { .. })) && checked_read(&plan.slot));
    let pulled =
        (own.iter()).any(|(s, l)| matches!(l, SlotLowering::Psb { .. }) && checked_read(s));
    let own_address = cx.families.barrier.fence_word || access.dynamic.derefs || access.table_words;
    match shared || pulled || own_address {
        true => cx.push.insert(PushField::ZeroAddress),
        false => cx.push.remove(&PushField::ZeroAddress),
    };
}

/// Whether static-root pointer `ptr`'s byte offset from its roots is a translation-time
/// constant: the memory plan proves it one value.
pub(crate) fn fixed_offset(cx: &SelectCx<'_>, ptr: Value) -> bool {
    constant_offset(cx, ptr).is_some()
}

/// Static-root pointer `ptr`'s byte offset from its roots, where the memory plan proves it one
/// value.
pub(crate) fn constant_offset(cx: &SelectCx<'_>, ptr: Value) -> Option<i64> {
    cx.memory.offset(ptr).and_then(|o| o.exact())
}

/// The slots of Metal's buffer argument table, which set 0 binds
/// (`DeviceProfile::binds_kernel_buffers`).
const BUFFER_TABLE_SLOTS: u32 = 31;

/// [`finish_slots`]'s placement, in its charged working tables.
fn place_slots(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<Vec<Option<SlotChoice>>, Error> {
    let p = cx.profile;
    let memory = cx.memory;
    let stage = cx.stage;
    let sources: Vec<SlotRef> = cx
        .families
        .stage_io
        .buffers
        .iter()
        .map(|&b| crate::lower::stage_io::fetch::slot(stage, b))
        .collect();
    if stage == Stage::Object {
        plan_regions(cx, &sources)?;
    }
    // A kernel on a device that binds its buffer arguments reaches each through its storage view,
    // bound over its buffer and contained by the pipeline's robustness
    // (`DeviceProfile::binds_kernel_buffers`); a slot a wide pointer, a typed atomic or the
    // stage-in fetch reaches keeps its device address, as every slot of another stage does.
    let bound = stage == Stage::Kernel && p.binds_kernel_buffers();
    // The slots whose addresses the dispatch may bind at a multiple of 4 below their argument's
    // alignment. A slot past Metal's buffer table, which a kernel of OpenCL mode takes
    // (`air::canon::opencl`), is one always: set 0 binds the table's slots alone, and no consumer's
    // mask of slots names it.
    let word_bound =
        |cx: &SelectCx<'_>, s: &SlotRef| s.index >= BUFFER_TABLE_SLOTS || cx.word_bound(s);
    let shared_slot = |s: SlotRef| {
        memory
            .slots
            .iter()
            .position(|m| m.slot == s && m.window.is_some())
    };
    let mut lowering: Vec<Option<SlotLowering>> = Vec::with_capacity(memory.slots.len());
    let mut windows: Vec<Option<Window>> = Vec::with_capacity(memory.slots.len());
    for (i, plan) in memory.slots.iter().enumerate() {
        m.tick(1)?;
        // A slot only a compare reaches, its own or a wide pointer's, is planned for its guest base.
        let access = &cx.families.access;
        let observed = (access.observed.contains(&i) || access.dynamic.slots.contains(&i))
            .then_some(Window::Whole);
        let Some(window) = plan.window.or(observed) else {
            lowering.push(None);
            windows.push(None);
            continue;
        };
        let shared = sources.contains(&plan.slot);
        let window = if shared {
            pulled::share(window)?
        } else {
            window
        };
        windows.push(Some(window));
        // Every slot is its device address, but a kernel's that its device binds (`bound`), other
        // than one the dispatch binds at a multiple of 4 below its argument's alignment
        // (`LoweringInputs::word_bound_buffers`): a view's `uvec4` and `uvec2` units take the bind
        // offset to be a multiple of that alignment (`memory::leaf`). A slot a wide pointer may
        // reach, or a typed atomic, which needs a typed pointer, keeps its device address.
        let binds = bound && !shared && !word_bound(cx, &plan.slot);
        let l = if binds
            && !cx.families.access.dynamic.slots.contains(&i)
            && !cx.families.access.typed_slots.contains(&i)
        {
            SlotLowering::View
        } else {
            psb_lowering(window)?
        };
        lowering.push(Some(l));
    }
    // Source buffers no accessed slot shares: read-only `Whole` slots of their own, each its device
    // address, as every slot is.
    let mut own: Vec<(SlotRef, SlotLowering)> = Vec::new();
    for &s in &sources {
        if shared_slot(s).is_none() {
            own.push((s, psb_lowering(Window::Whole)?));
        }
    }
    let mut slots = Vec::with_capacity(memory.slots.len());
    let addressed_slot = |cx: &mut SelectCx<'_>, slot: SlotRef| {
        cx.push.remove(&PushField::SlotBindOffset(slot));
        cx.push.insert(address_field(slot));
    };
    for (i, (plan, (l, w))) in (memory.slots.iter())
        .zip(lowering.iter().zip(&windows))
        .enumerate()
    {
        let (Some(l), Some(window)) = (l, w) else {
            slots.push(None);
            continue;
        };
        let form = match l {
            SlotLowering::View => {
                // A constant-space slot that nothing writes and that every access reaches at a
                // constant offset at or past its address is a uniform view where the consumer asks
                // for them and the device binds such slots so (`AccessPlan::uniform`).
                let uniform = bound
                    && cx.inputs.uniform_constant_buffers
                    && p.binds_constant_buffers()
                    && plan.space == AddrSpace::Constant
                    && !cx.inputs.storage_constant_buffers.contains(&plan.slot)
                    && !cx.entry.function_tables.contains(&plan.slot.index)
                    && !plan.access.write
                    && !plan.wide.write
                    && !plan.atomic
                    && !cx.families.access.ordered.contains(&i)
                    && !cx.families.access.indexed.contains(&plan.slot)
                    && !cx.families.access.before.contains(&plan.slot);
                if uniform {
                    cx.families.access.uniform.insert(i);
                    cx.families.access.uniform_words = p.uniform_view_words();
                    // It is read in words: a uniform block of 2-byte or 1-byte units needs a
                    // feature the translator asks no device for. A narrow unit at a constant
                    // offset is its word shifted by a constant (`memory::leaf`).
                    if let Some(units) = cx.families.access.units.get_mut(&i) {
                        (units.u16, units.u8) = (false, false);
                    }
                    // Its descriptor starts at the bind address: no residual is pushed.
                    cx.push.remove(&PushField::SlotBindOffset(plan.slot));
                }
                // A bound slot's accesses are not checked in the shader: the pipeline's
                // robustness contains them (`AccessPlan::robust_views`).
                if bound {
                    cx.families.access.variable.remove(&plan.slot);
                    cx.push.remove(&PushField::SlotBounds(plan.slot));
                    // Its view's words and units take its address to be a multiple of its
                    // argument's alignment: the dispatch checks it, as a device-address slot's.
                    if let Some(align) = address_alignment(cx, plan).filter(|a| *a >= 2) {
                        cx.facts.insert(RuntimeFact::AddressAlignment {
                            slot: plan.slot,
                            align,
                        });
                    }
                }
                BufferForm::Descriptor
            }
            SlotLowering::Psb { .. } => {
                addressed_slot(cx, plan.slot);
                if cx.families.access.variable.contains(&plan.slot) {
                    cx.families.access.bounded.insert(i);
                }
                if let Some(align) = address_alignment(cx, plan) {
                    // A word memory's base is a multiple of 4; a slot each of whose accesses is
                    // one narrow unit needs only that unit's alignment.
                    let reach = cx.families.access.reach.get(&i).copied().unwrap_or(4);
                    // A slot bound at a multiple of 4 below its argument's alignment is held to
                    // what its accesses need: 4 for words, 8 where a 64-bit atomic may reach it.
                    let align = match word_bound(cx, &plan.slot) {
                        true if cx.families.access.wide_atomics64 => align.min(8),
                        true => align.min(reach.max(4)),
                        false => align,
                    };
                    if align >= 2 {
                        cx.facts.insert(RuntimeFact::AddressAlignment {
                            slot: plan.slot,
                            align,
                        });
                    }
                    if align >= reach.min(4) {
                        cx.families.access.aligned.insert(i, align);
                    }
                }
                BufferForm::Psb
            }
        };
        // The slot's reported access is its own accesses' and what the accesses through the
        // dynamic root may do to it (`SlotPlan::wide`).
        let access = AccessSet {
            read: plan.access.read || plan.wide.read,
            write: plan.access.write || plan.wide.write,
        };
        slots.push(Some(SlotChoice {
            slot: plan.slot,
            form,
            // A shared slot is the function's and the fetch's (`pulled::shared_access`).
            access: if sources.contains(&plan.slot) {
                pulled::shared_access(access)
            } else {
                access
            },
            window: *window,
        }));
    }
    for (slot, l) in &own {
        if let SlotLowering::Psb { .. } = l {
            addressed_slot(cx, *slot);
        }
    }
    let views = slots
        .iter()
        .flatten()
        .any(|c| c.form == BufferForm::Descriptor);
    if bound && views {
        cx.families.access.robust_views = true;
        cx.facts.insert(RuntimeFact::RobustStorageBuffers);
    }
    place_zero_address(cx, &lowering, &own);
    // A bound kernel's storage and uniform views are its only descriptors of this family.
    let views = slots
        .iter()
        .flatten()
        .filter(|c| c.form == BufferForm::Descriptor)
        .count();
    let uniform = cx.families.access.uniform.len();
    cx.descriptors = cx.descriptors.plus(&DescriptorCounts {
        storage_buffers: u32::try_from(views - uniform).unwrap_or(u32::MAX),
        uniform_buffers: u32::try_from(uniform).unwrap_or(u32::MAX),
        ..DescriptorCounts::default()
    });
    let window = (crate::lower::push::base(cx), p.push_window());
    cx.families.access.argument_table = table::spills(stage, window, &cx.push);
    // A function whose fields spill, of any stage, reads them from a parameter block whose address
    // its window holds first: a render pipeline's stages too, in their shares of the device's one
    // range (`push::vertex_end`).
    if cx.families.access.argument_table {
        cx.push.insert(PushField::ArgumentTableAddress);
    }
    let mut sourced: Vec<pulled::PulledSlot> = own
        .iter()
        .map(|&(s, l)| pulled::PulledSlot {
            slot: s,
            reach: pulled::Reach::Own(l),
        })
        .collect();
    for &s in &sources {
        if let Some(slot) = shared_slot(s) {
            sourced.push(pulled::PulledSlot {
                slot: s,
                reach: pulled::Reach::Shared { slot },
            });
        }
    }
    sourced.sort_by_key(|p| p.slot.index);
    cx.families.access.pulled = sourced;
    cx.families.access.unwritten = unwritten_slots(cx, &lowering, &sources);
    cx.families.access.unaliased = unaliased_slots(cx, &lowering, &sources);
    cx.families.access.slots = lowering;
    cx.families.access.psb_units = psb::narrow_units(p);
    Ok(slots)
}

/// The alignment (2, 4, 8 or 16) the consumer holds a device-address slot's address to under the
/// identity domains: its argument's `air.arg_type_align_size`, at most 16, or what its accesses
/// state where that is wider and the function holds it to that ([`SelectCx::holds_stated`]).
/// Metal's API validation
/// refuses a buffer bound at an offset that is not a multiple of its argument type's alignment
/// ("must be a multiple of 4 but was set to 2" for a `uint *` argument, "of 16 ... 8" for a
/// `float4 *`, "of 2 ... 1" for a `ushort *`; `probes/vector_access_placement.m` in the conformance
/// crate), though plain Metal runs one of 8 or 16 bound at a multiple of 4, each element at its
/// own address (`probes/misaligned_buffer_binds.m`): a slot the dispatch binds so
/// (`LoweringInputs::word_bound_buffers`) is held to less, what its accesses need. A slot whose
/// alignment is at least 4 is then reached from its address as it is ([`AccessPlan::aligned`]),
/// and one held to less where each of its accesses is one narrow unit no wider than its alignment
/// ([`AccessPlan::reach`]). 1 for an argument with no alignment or one of 1, which states none;
/// `None` for a buffer-table element and an argument buffer.
fn address_alignment(cx: &SelectCx<'_>, plan: &SlotPlan) -> Option<u32> {
    if plan.element.is_some() || plan.argument_buffer {
        return None;
    }
    // A slot bound below what its accesses state is held to its argument's.
    let stated = cx.holds_stated() && !cx.word_bound(&plan.slot);
    let twos = (cx.memory)
        .base_twos(cx.entry, Root::Param(plan.param), stated)
        .min(4);
    Some(1 << twos)
}

/// The string attribute by which Metal's compiler declares that a buffer argument's memory is
/// reached through no other argument: every buffer argument of the AIR it emits carries it.
const BUFFER_NO_ALIAS: &[u8] = b"air-buffer-no-alias";

/// Whether parameter `param` of `e`'s function carries [`BUFFER_NO_ALIAS`]: the memory of the
/// buffer argument it is is reached through no other argument.
pub(super) fn unaliased(e: &crate::air::Entry, param: u32) -> bool {
    let module = &e.module;
    module
        .func(e.func)
        .and_then(|f| f.params.get(param as usize))
        .is_some_and(|p| {
            p.attrs
                .strings
                .iter()
                .any(|&(key, _)| module.symbols().get(key) == Some(BUFFER_NO_ALIAS))
        })
}

/// The memory-plan slots whose memory nothing in the module writes, among those read through a
/// storage view (`lowering`) or, under the identity domains, through their device address: a
/// plain buffer argument the AIR declares unaliased ([`BUFFER_NO_ALIAS`]) that no store or atomic
/// of the function reaches, through the slot or through a pointer its address may come back as
/// (`SlotPlan::wide`), and that no volatile or coherent access reads (what it reads may change
/// while the dispatch runs). Being unaliased, its memory is no other argument's, so no write of
/// the module lands on it. A device-address `constant` argument is one too, aliased or not: Metal's
/// `constant` address space is read-only, so no write of a Metal program lands on it while it
/// runs. A buffer-table element and a pulled fetch's source are left out.
fn unwritten_slots(
    cx: &SelectCx<'_>,
    lowering: &[Option<SlotLowering>],
    sources: &[SlotRef],
) -> BTreeSet<usize> {
    if cx.entry.module.func(cx.entry.func).is_none() {
        return BTreeSet::new();
    }
    let unaliased = |param: u32| unaliased(cx.entry, param);
    cx.memory
        .slots
        .iter()
        .zip(lowering)
        .enumerate()
        .filter(|&(i, (plan, l))| {
            let unwritten = !plan.access.write && !plan.wide.write && unaliased(plan.param);
            let read_only = match l {
                Some(SlotLowering::View) => unwritten,
                Some(SlotLowering::Psb { .. }) => unwritten || plan.space == AddrSpace::Constant,
                _ => false,
            };
            read_only
                && plan.element.is_none()
                && !sources.contains(&plan.slot)
                && !plan.atomic
                && !cx.families.access.ordered.contains(&i)
        })
        .map(|(i, _)| i)
        .collect()
}

/// The memory-plan slots reached through a storage view (`lowering`) whose memory nothing but the
/// slot reaches: a plain buffer argument the AIR declares unaliased ([`BUFFER_NO_ALIAS`]) whose
/// address no access may come back as (`SlotPlan::wide`). A store to another argument leaves it as
/// it was, and a store to it leaves the others. A buffer-table element and a pulled fetch's source
/// are left out, and so is a slot that nothing in the function writes and an atomic, volatile or
/// coherent access reads (`AccessPlan::ordered`): another dispatch or draw may write it while this
/// one runs. Mesa's Radeon and Intel drivers (`nir_opt_access`, read from 20.2.0 to 26.3.3) take a
/// buffer that is not `Aliased`, in a shader that does not write it, for one nobody writes, and move
/// even an atomic load that acquires out of the loop that waits on it.
fn unaliased_slots(
    cx: &SelectCx<'_>,
    lowering: &[Option<SlotLowering>],
    sources: &[SlotRef],
) -> BTreeSet<usize> {
    if cx.entry.module.func(cx.entry.func).is_none() {
        return BTreeSet::new();
    }
    cx.memory
        .slots
        .iter()
        .zip(lowering)
        .enumerate()
        .filter(|&(i, (plan, l))| {
            matches!(l, Some(SlotLowering::View))
                && plan.element.is_none()
                && !(plan.wide.read || plan.wide.write)
                && (plan.access.write || !cx.families.access.ordered.contains(&i))
                && !sources.contains(&plan.slot)
                && unaliased(cx.entry, plan.param)
        })
        .map(|(i, _)| i)
        .collect()
}

/// The checks and push fields of an object function, whose draw's pieces fold its grid
/// (`bind::mesh_arguments`), before its slots' forms are chosen: neither a stage-input descriptor
/// or fetch (`sources`) nor a tile function's attachments. It reads its draw's group counts at
/// `GroupCountsAddress` and the rest of its region from its own `DispatchRegion`, whatever builtins
/// it reads ([`object_region`]), or from its command's record (`stage_io::record::plan_own`); its
/// workgroups past Metal's last threadgroup return early as wholes.
fn plan_regions(cx: &mut SelectCx<'_>, sources: &[SlotRef]) -> Result<(), Error> {
    if !sources.is_empty()
        || cx.inputs.stage_input.is_some()
        || cx.inputs.tile_attachments.is_some()
    {
        return Err(Unsupported::not_implemented(Feature::GpuEncodedIndirectCommands).into());
    }
    if cx.families.stage_io.record.is_none() {
        cx.push.insert(PushField::DispatchRegion);
    }
    cx.push.insert(PushField::GroupCountsAddress);
    Ok(())
}

/// The three threadgroup counts at `address` (Metal's `MTLDispatchThreadgroupsIndirectArguments`,
/// three `u32`s at a multiple of 4).
pub(crate) fn group_counts(fb: &mut FunctionBuilder<'_>, address: SValue) -> BResult<[SValue; 3]> {
    let u32_ = fb.uint_ty(32)?;
    let access = crate::spirv::ir::MemAccess {
        aligned: Some(4),
        ..crate::spirv::ir::MemAccess::default()
    };
    let mut count = |at: u64| {
        let place = match at {
            0 => address,
            at => {
                let offset = fb.u64_value(4 * at)?;
                fb.binary(crate::spirv::ir::BinOp::IAdd, address, offset)?
            }
        };
        let place = fb.device_place(place, u32_)?;
        fb.load(place, access)
    };
    Ok([count(0)?, count(1)?, count(2)?])
}

/// The `DispatchRegion` value (`array<uvec4, 2>`) of a folded object function's draw: its own
/// field, as the draw pushed it (its threadgroup size `L`, and its threads per grid and partial
/// flag where the draw states them), whose first `xyz`, a region base no folded function reads,
/// holds the draw's three group counts, read at `GroupCountsAddress` (Metal's
/// `MTLDispatchThreadgroupsIndirectArguments`, three `u32`s at a multiple of 4). Routed here by
/// `EmitCx::push_field` for a folded object function's `DispatchRegion`.
pub fn object_region(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let pushed = cx.held_push_field(fb, PushField::DispatchRegion)?;
    let address = cx.push_field(fb, PushField::GroupCountsAddress)?;
    let mut words = group_counts(fb, address)?.to_vec();
    let u32_ = fb.uint_ty(32)?;
    let first = fb.composite_extract(pushed, &[0])?;
    words.push(fb.composite_extract(first, &[3])?);
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let first = fb.composite_construct(uvec4, &words)?;
    let second = fb.composite_extract(pushed, &[1])?;
    region_value(fb, [first, second])
}

/// The value of a region's push field (`array<uvec4, 2>`) of its two `uvec4`s `halves`.
pub(crate) fn region_value(fb: &mut FunctionBuilder<'_>, halves: [SValue; 2]) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let two = fb.module().scalar_const(u32_, 2)?;
    let region = fb.module().ty(SType::Array {
        elem: uvec4,
        len: two,
        stride: Some(16),
    })?;
    fb.composite_construct(region, &halves)
}

/// The device-address lowering of a slot with `window`: the window's start fixes how the `u32`
/// pointer offset maps back to a 64-bit displacement from the bind offset, which is exact for every
/// window of at most 2³² bytes. A `Bounded` window longer than that holds constant offsets the
/// `u32` offset cannot tell apart; it needs a wide static pointer, which is not implemented.
fn psb_lowering(window: Window) -> Result<SlotLowering, Error> {
    match window {
        Window::Whole => Ok(SlotLowering::Psb { start: 0 }),
        Window::Bounded { start, len } if len <= 1u64 << 32 => Ok(SlotLowering::Psb { start }),
        Window::Bounded { .. } => Err(refuse(AccessCause::OffsetWidth)),
    }
}

/// Accept the push placement: every field placed in the `ArgumentTable` is read from the parameter
/// block at the pushed `ArgumentTableAddress`, which [`finish_slots`] placed from the same field
/// set.
pub fn accept_placement(cx: &SelectCx<'_>, placement: &PushPlacement) -> Result<(), Error> {
    let spilled = placement
        .fields
        .iter()
        .any(|f| matches!(f.loc, PushLoc::ArgumentTable { .. }));
    if spilled != cx.families.access.argument_table {
        return Err(
            cx.invariant("the push placement disagrees with the counted ArgumentTable descriptor")
        );
    }
    Ok(())
}

/// The value of push field `field` placed in the stage's `ArgumentTable` (routed here by
/// `EmitCx::push_field` for every field the push block does not hold).
pub fn table_field(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    field: PushField,
) -> BResult<SValue> {
    // The table is the parameter block at the pushed address.
    let offset = cx.plan.push.fields.iter().find_map(|f| match f.loc {
        PushLoc::ArgumentTable { offset } if f.field == field => Some(offset),
        _ => None,
    });
    let read = match offset {
        Some(offset) => {
            let block = cx.push_field(fb, PushField::ArgumentTableAddress)?;
            let mut lines = Vec::new();
            for line in table::lines(offset, field) {
                lines.push((line, cx.block_line(fb, block, line)?));
            }
            Some(table::field_of_lines(fb, &lines, offset, field)?)
        }
        None => None,
    };
    match read {
        Some(v) => Ok(v),
        None => Err(cx.fail(format!(
            "a strategy reads the unplaced push field {field:?}"
        ))),
    }
}

/// Declare the access family's module-scope objects: the view of every accessed slot.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    _modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let mut d = Declared {
        local: local::declare(mb, plan)?,
        blob: match &plan.families.access.blob {
            Some(b) => Some(crate::memory::blob::declare(mb, b)?),
            None => None,
        },
        ..Declared::default()
    };
    for (i, s) in plan.slots.iter().enumerate() {
        let lowering = plan.families.access.slots.get(i).copied().flatten();
        let uniform = plan.families.access.uniform.contains(&i);
        let words = uniform.then_some(plan.families.access.uniform_words);
        let view = match (s, lowering) {
            (Some(c), Some(SlotLowering::View)) => Some(views::declare_in(mb, c.slot, words)?),
            _ => None,
        };
        if let (Some(c), Some(_)) = (s, view) {
            let binding = views::binding_symbol(c.slot);
            if plan.families.access.unwritten.contains(&i) {
                mb.unwritten_buffer(binding);
            }
            if plan.families.access.unaliased.contains(&i) {
                mb.unaliased_buffer(binding);
            }
        }
        d.views.push(view);
        let units = plan
            .families
            .access
            .units
            .get(&i)
            .copied()
            .unwrap_or(Units::NONE);
        d.units.push(match (s, view) {
            (Some(c), Some(_)) => views::UnitViews::declare(mb, c.slot, units, words)?,
            _ => views::UnitViews::NONE,
        });
    }
    Ok(d)
}

/// The value id of an instruction or parameter operand, or of a null device or constant pointer
/// constant (`null`, `undef`, or `poison`: the null fat pointer `uvec2(0, 0)`,
/// `pointer::null_operand`); any other constant is refused.
fn operand(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if matches!(v, Value::Const(_)) && !pointer::null_constant(cx, v) {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    cx.values
        .id(v)
        .ok_or_else(|| cx.invariant("an operand out of the value range"))
}

fn index_form(cx: &SelectCx<'_>, v: Value) -> Result<IndexForm, Error> {
    let ty = cx
        .value_ty(v)
        .and_then(|t| cx.entry.module.types().get(t))
        .ok_or_else(|| cx.invariant("a GEP index without a type"))?;
    Ok(match ty {
        Type::Int(1) => IndexForm::Bool,
        Type::Int(bits @ 2..=31) => IndexForm::Narrow { bits: *bits },
        Type::Int(32) => IndexForm::Word,
        Type::Int(33..=64) => IndexForm::Wide,
        _ => return Err(refuse(AccessCause::IndexType)),
    })
}

fn select_gep(
    cx: &mut SelectCx<'_>,
    at: InstId,
    src_ty: crate::air::ir::TypeId,
    base: Value,
    indices: &[Value],
) -> Result<Gep, Error> {
    statics(cx, Value::Inst(at))?;
    statics(cx, base)?;
    let base = operand(cx, base)?;
    let (konst, terms) = gep_offset(cx, src_ty, indices)?;
    Ok(Gep { base, konst, terms })
}

/// The offset a GEP adds to its base: its constant part and its dynamic terms, from the AIR
/// datalayout, shared by buffer and arena pointers. The offset is Metal's wrapping 64-bit sum
/// taken modulo 2^32: the low words of [`gep_offset_wide`].
fn gep_offset(
    cx: &mut SelectCx<'_>,
    src_ty: crate::air::ir::TypeId,
    indices: &[Value],
) -> Result<(u32, GepTerms), Error> {
    let (konst, terms) = gep_offset_wide(cx, src_ty, indices)?;
    Ok((
        konst as u32,
        terms
            .into_iter()
            .map(|(v, stride, form)| (v, stride as u32, form))
            .collect(),
    ))
}

/// The dynamic terms of a 64-bit GEP offset: `(index, byte stride mod 2^64, index form)`.
pub type WideGepTerms = Vec<(ValueId, u64, IndexForm)>;

/// The offset a GEP adds to its base as Metal's wrapping 64-bit sum (a wide pointer's offset): its
/// constant part and its dynamic terms, from the AIR datalayout. Indices are read through the
/// index-extension rule.
fn gep_offset_wide(
    cx: &mut SelectCx<'_>,
    src_ty: crate::air::ir::TypeId,
    indices: &[Value],
) -> Result<(u64, WideGepTerms), Error> {
    let (konst, terms) = gep_offset_indexed(cx, src_ty, indices)?;
    Ok((
        konst,
        terms
            .into_iter()
            .map(|t| (t.index, t.stride, t.form))
            .collect(),
    ))
}

/// A dynamic term of a GEP offset ([`gep_offset_indexed`]): the GEP's index operand, that index
/// read through the index-extension rule, its byte stride mod 2^64, and what it steps over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexedTerm {
    operand: Value,
    index: ValueId,
    form: IndexForm,
    stride: u64,
    over: Over,
}

/// [`gep_offset_wide`]'s constant part and dynamic terms, each with what its index steps over, in
/// the GEP's index order.
fn gep_offset_indexed(
    cx: &mut SelectCx<'_>,
    src_ty: crate::air::ir::TypeId,
    indices: &[Value],
) -> Result<(u64, Vec<IndexedTerm>), Error> {
    let layouts = &cx.memory.layouts;
    let mut dynamic = Vec::new();
    let mut konst: u64 = 0;
    let mut terms = Vec::new();
    let unread = || refuse(AccessCause::AddressComputation);
    for step in cx.entry.module.gep_steps(layouts, src_ty, indices) {
        match step.ok_or_else(unread)? {
            Step::Field(offset) => konst = konst.wrapping_add(offset),
            Step::Elements {
                index,
                konst: k,
                elem,
                over,
            } => {
                let scale = layouts.alloc_size(elem).ok_or_else(unread)?;
                match k {
                    Some(k) => konst = konst.wrapping_add((k as u64).wrapping_mul(scale)),
                    None if scale == 0 => {}
                    None => dynamic.push((index, scale, over)),
                }
            }
        }
    }
    for (i, stride, over) in dynamic {
        // An index extension is read as its narrow operand; any other index as itself.
        let (v, form) = match index::narrowed(cx, i) {
            Some(n) => n,
            None => (i, index_form(cx, i)?),
        };
        terms.push(IndexedTerm {
            operand: i,
            index: operand(cx, v)?,
            form,
            stride,
            over,
        });
    }
    Ok((konst, terms))
}

/// The leaf access of a value of type `ty` at `ptr`, a store of `value` where it has one, aligned
/// as `align` states; a speculative load where `speculative` ([`access_with_leaf`]).
fn select_access(
    cx: &mut SelectCx<'_>,
    (ptr, value): (Value, Option<Value>),
    (ty, align): (crate::air::ir::TypeId, Option<crate::air::ir::Align>),
    speculative: bool,
    m: &mut Meter,
) -> Result<Access, Error> {
    let roots = blob_roots(cx, ptr, value.is_some(), m)?;
    let align = align.map_or(1, |a| a.bytes());
    let proven = cx.proven_align(ptr);
    let leaf = leaf::leaf_of(cx.entry, cx.profile, &cx.memory.layouts, ty, align, proven)?;
    let access = access_with_leaf(cx, ptr, leaf, roots, (value.is_some(), speculative))?;
    Ok(Access {
        value: value.map(|v| cx.value_operand(v)).transpose()?,
        ..access
    })
}

/// The candidate targets of static-root pointer `ptr` ([`buffer_roots`]), accessed as a write
/// when `write`, and whether `ptr` may point into the constant blob, which the function then
/// reads. The blob is constant: a write through such a pointer is refused. Loads, stores, and
/// memory intrinsics' endpoints (`copy::endpoint`) share it.
fn blob_roots(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    write: bool,
    m: &mut Meter,
) -> Result<(Vec<Target>, bool, bool), Error> {
    let (targets, null, in_blob) = buffer_roots(cx, ptr, m)?;
    if in_blob && write {
        return Err(refuse(AccessCause::ReadOnlyStore));
    }
    if in_blob {
        blob::use_blob(cx)?;
    }
    Ok((targets, null, in_blob))
}

/// Read the `SlotBindOffset` of each of `targets`' slots. Every static-root access places its
/// targets here ([`access_with_leaf`], `copy::endpoint`), each at byte offset `at` where the
/// memory plan proves it one value, a translation-time constant, and at another
/// ([`note_indexed`]) where it does not: checked where `at` is none or the access is
/// `speculative` ([`note_variable`]), and at a constant offset before the argument's address where
/// `at` is negative ([`AccessPlan::before`]).
fn place_targets(
    cx: &mut SelectCx<'_>,
    targets: &[Target],
    (write, at, speculative): (bool, Option<i64>, bool),
    reach: u32,
) -> Result<(), Error> {
    for t in targets {
        let plan = cx
            .memory
            .slots
            .get(t.slot)
            .ok_or_else(|| cx.invariant("a target names a missing slot"))?;
        let slot = plan.slot;
        cx.push.insert(PushField::SlotBindOffset(slot));
        note_variable(cx, slot, at.is_some() && !speculative, !write);
        if at.is_none() {
            note_indexed(cx, slot);
        }
        if at.is_some_and(|a| a < 0) {
            cx.families.access.before.insert(slot);
        }
        note_reach(cx, t.slot, reach);
    }
    Ok(())
}

/// An access reaches memory-plan slot `slot` at the granularity `reach` ([`AccessPlan::reach`]).
fn note_reach(cx: &mut SelectCx<'_>, slot: usize, reach: u32) {
    let r = cx.families.access.reach.entry(slot).or_insert(0);
    *r = (*r).max(reach);
}

/// The granularity at which an access of `leaf` reaches a device-address memory on profile `p`
/// ([`AccessPlan::reach`]): a [`leaf::Path::OneWord`] leaf of a narrow unit the profile has is
/// that one unit, so its size; any other leaf reaches words or wider units, so 4.
fn leaf_reach(p: &DeviceProfile, leaf: &Leaf) -> u32 {
    match leaf.path == leaf::Path::OneWord && psb::narrow_units(p).has(leaf.bytes) {
        true => leaf.bytes,
        false => 4,
    }
}

/// Give each slot of `targets` the unit views that read or write `leaf` (a store when `write`)
/// in whole units ([`leaf::leaf_units`]): the narrow views the profile can access, and the `uvec2`
/// and `uvec4` views.
fn note_units(
    cx: &mut SelectCx<'_>,
    targets: &[Target],
    leaf: &Leaf,
    write: bool,
) -> Result<(), Error> {
    let units = leaf::leaf_units(leaf, write).intersect(Units::storage_on(cx.profile));
    if units.is_empty() {
        return Ok(());
    }
    for t in targets {
        if cx.memory.slots.get(t.slot).is_none() {
            return Err(cx.invariant("a target names a missing slot"));
        }
        let entry = cx
            .families
            .access
            .units
            .entry(t.slot)
            .or_insert(Units::NONE);
        *entry = entry.union(units);
    }
    Ok(())
}

/// The access of `leaf` through static-root pointer `ptr`, a store where `write`, with the
/// candidates, null-ness and blob-ness [`buffer_roots`] read, placed by [`place_targets`]: a
/// speculative load's checked as one at an offset that is not a translation-time constant, though
/// it is emitted at its own. A stored value is the caller's.
fn access_with_leaf(
    cx: &mut SelectCx<'_>,
    ptr: Value,
    leaf: Leaf,
    (targets, null, blob): (Vec<Target>, bool, bool),
    (write, speculative): (bool, bool),
) -> Result<Access, Error> {
    let at = constant_offset(cx, ptr);
    let reach = leaf_reach(cx.profile, &leaf);
    place_targets(cx, &targets, (write, at, speculative), reach)?;
    note_units(cx, &targets, &leaf, write)?;
    Ok(Access {
        ptr: operand(cx, ptr)?,
        value: None,
        leaf,
        targets,
        null,
        coherence: None,
        volatile: false,
        blob,
        speculative,
    })
}

/// A `air.{load,store}.{device,system}_coherent` access through a static-root buffer pointer: the
/// plain leaf access with `NonPrivatePointer` and `MakePointerVisible` (a load) or
/// `MakePointerAvailable` (a store) at `Device` scope, which selects the Vulkan memory model, on a
/// profile with that model and its device scope; elsewhere the plain access through `Coherent`
/// resources under `GLSL450` (`sync::memory_model::coherent_access`). System coherence is `Device`
/// scope, the widest of one logical device (the reading of Metal's all-devices scope). A coherent
/// access of another memory is not implemented.
fn select_coherent(
    cx: &mut SelectCx<'_>,
    inst: &Inst,
    call: &crate::air::ir::Call,
    c: &crate::air::intrinsics::Coherent,
    m: &mut Meter,
) -> Result<AccessStrategy, Error> {
    use crate::air::intrinsics::AccessKind;
    let arg = |i: usize| -> Result<Value, Error> {
        call.args
            .get(i)
            .copied()
            .ok_or_else(|| cx.invariant("a coherent access without its operands"))
    };
    let (ptr, value, ty) = match c.kind {
        AccessKind::Load => (arg(0)?, None, inst.ty),
        AccessKind::Store => {
            let v = arg(0)?;
            let ty = cx
                .value_ty(v)
                .ok_or_else(|| cx.invariant("a coherent store's value without a type"))?;
            (arg(1)?, Some(v), ty)
        }
    };
    if !matches!(c.space, AddrSpace::Device | AddrSpace::Constant) {
        return Err(refuse(AccessCause::CoherentMemory));
    }
    // The intrinsic states no alignment: the value's natural (ABI) one.
    let align = cx
        .memory
        .layouts
        .abi_align(ty)
        .and_then(crate::air::ir::Align::from_bytes);
    let mut a = select_access(cx, (ptr, value), (ty, align), false, m)?;
    a.coherence = Some(crate::lower::sync::memory_model::coherent_access(cx));
    a.volatile = c.volatile;
    Ok(match c.kind {
        AccessKind::Load => AccessStrategy::Load(a),
        AccessKind::Store => AccessStrategy::Store(a),
    })
}

fn is_ptr_ty(cx: &SelectCx<'_>, ty: crate::air::ir::TypeId) -> bool {
    matches!(cx.entry.module.types().get(ty), Some(Type::Ptr { .. }))
}

/// Select the strategy of access instruction `inst`, metering any walk it takes in `m`.
pub fn select(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    m: &mut Meter,
) -> Result<AccessStrategy, Error> {
    if let Some(plain) = non_volatile(inst) {
        let s = volatile_form(select(cx, at, &plain, m)?)?;
        note_ordered(cx, &s);
        return Ok(s);
    }
    if let Some(s) = function_table::select(cx, inst)? {
        return Ok(AccessStrategy::FunctionTable(s));
    }
    if let Some(s) = imageblock::select(cx, inst)? {
        return Ok(AccessStrategy::Imageblock(s));
    }
    // Under the identity domains an indirect-command operation is `icb`'s; its object word's
    // handle load stays `object`'s.
    if let Some(c) = icb::select_count(cx, inst)? {
        return Ok(AccessStrategy::CommandCount(c));
    }
    if let Some(c) = icb::select(cx, inst, m)? {
        return Ok(AccessStrategy::Commands(c));
    }
    if let Some(s) = object::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Object(s));
    }
    if let Some(s) = cell::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Cell(s));
    }
    if let Some(s) = handle::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Handle(s));
    }
    if let Some(s) = pointer::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Value(s));
    }
    if let Some(s) = dynamic::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Dynamic(s));
    }
    if let Some(s) = local::select(cx, at, inst, m)? {
        return Ok(AccessStrategy::Local(s));
    }
    if let Some(s) = blob::select(cx, at, inst)? {
        return Ok(AccessStrategy::Blob(s));
    }
    if let Some(a) = atomic::select(cx, at, inst, m)? {
        let s = AccessStrategy::Atomic(a);
        note_ordered(cx, &s);
        return Ok(s);
    }
    if let InstKind::Call(call) = &inst.kind {
        if let crate::air::ir::Callee::Air {
            op: crate::air::intrinsics::AirIntrinsic::Coherent(c),
            ..
        } = &call.callee
        {
            let s = select_coherent(cx, inst, call, c, m)?;
            note_ordered(cx, &s);
            return Ok(s);
        }
    }
    if let Some(op) = copy::select(cx, at, inst, m)? {
        let s = AccessStrategy::Memory(op);
        note_ordered(cx, &s);
        return Ok(s);
    }
    if let Some(s) = buffer_table::select(cx, at, inst)? {
        return Ok(AccessStrategy::Table(s));
    }
    match &inst.kind {
        // A buffer pointer loaded through one that can only be null, or the integer round trip of
        // such a load: provenance makes it the null pointer alone.
        InstKind::Load {
            volatile: false,
            atomic: None,
            ..
        }
        | InstKind::Cast {
            op: CastOp::IntToPtr,
            ..
        } if pointer::null_load(cx, Value::Inst(at)) => {
            Ok(AccessStrategy::Pointer(PtrOp::NullLoad))
        }
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            speculative,
            ..
        } if !is_ptr_ty(cx, inst.ty) => Ok(AccessStrategy::Load(select_access(
            cx,
            (*ptr, None),
            (inst.ty, *align),
            *speculative,
            m,
        )?)),
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } => {
            let ty = cx
                .value_ty(*val)
                .ok_or_else(|| cx.invariant("a stored value without a type"))?;
            if is_ptr_ty(cx, ty) {
                return Err(refuse(AccessCause::PointerStore));
            }
            Ok(AccessStrategy::Store(select_access(
                cx,
                (*ptr, Some(*val)),
                (ty, *align),
                false,
                m,
            )?))
        }
        InstKind::Gep {
            src_ty,
            base,
            indices,
            ..
        } => Ok(AccessStrategy::Pointer(PtrOp::Gep(select_gep(
            cx, at, *src_ty, *base, indices,
        )?))),
        InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v,
        }
        | InstKind::Freeze(v)
            if is_ptr_ty(cx, inst.ty) =>
        {
            statics(cx, Value::Inst(at))?;
            statics(cx, *v)?;
            Ok(AccessStrategy::Pointer(PtrOp::Copy {
                of: operand(cx, *v)?,
            }))
        }
        InstKind::Select { c, t, f, .. } if is_ptr_ty(cx, inst.ty) => {
            statics(cx, Value::Inst(at))?;
            let t = select_side(cx, *t)?;
            let f = select_side(cx, *f)?;
            let c = match c {
                Value::Const(_) => return Err(refuse(AccessCause::ConstantCondition)),
                c => operand(cx, *c)?,
            };
            Ok(AccessStrategy::Pointer(PtrOp::Select { c, t, f }))
        }
        _ => Err(refuse(AccessCause::Operation)),
    }
}

/// Record the static slots a volatile, coherent, or atomic access `s` reaches
/// (`AccessPlan::ordered`): an atomic load reads words other invocations may write.
fn note_ordered(cx: &mut SelectCx<'_>, s: &AccessStrategy) {
    if let AccessStrategy::Atomic(atomic::AtomicAccess {
        mem: atomic::AtomicMem::Buffer { targets, .. },
        ..
    }) = s
    {
        let slots: Vec<usize> = targets.iter().map(|t| t.slot).collect();
        cx.families.access.ordered.extend(slots);
        return;
    }
    let ordered = |a: &Access| a.volatile || a.coherence.is_some();
    let accesses: Vec<&Access> = match s {
        AccessStrategy::Load(a) | AccessStrategy::Store(a) => vec![a],
        AccessStrategy::Memory(m) => {
            let mut v = Vec::new();
            if let copy::Endpoint::Buffer(a) = &m.dst {
                v.push(a);
            }
            if let copy::Source::Copy {
                from: copy::Endpoint::Buffer(a),
                ..
            } = &m.src
            {
                v.push(a);
            }
            v
        }
        _ => Vec::new(),
    };
    for a in accesses.into_iter().filter(|a| ordered(a)) {
        cx.families
            .access
            .ordered
            .extend(a.targets.iter().map(|t| t.slot));
    }
}

/// The same instruction as the volatile non-atomic load or store `inst`, without `volatile`;
/// `None` for any other instruction (an atomic one is the atomic family's whatever its flag).
fn non_volatile(inst: &Inst) -> Option<Inst> {
    if !matches!(
        inst.kind,
        InstKind::Load {
            volatile: true,
            atomic: None,
            ..
        } | InstKind::Store {
            volatile: true,
            atomic: None,
            ..
        }
    ) {
        return None;
    }
    let mut plain = inst.clone();
    if let InstKind::Load { volatile, .. } | InstKind::Store { volatile, .. } = &mut plain.kind {
        *volatile = false;
    }
    Some(plain)
}

/// The volatile form of strategy `s`, selected for a volatile load or store as if it were plain:
/// the same accesses, every word of which carries `Volatile`. A load of read-only memory (the
/// constant blob, a typed constant object) is the plain load: its words cannot change while the
/// dispatch runs. Any other strategy is refused: a handle's load, whose type MSL copies from no
/// volatile place, and a buffer-table element's, which reads no memory at the access.
fn volatile_form(s: AccessStrategy) -> Result<AccessStrategy, Error> {
    Ok(match s {
        AccessStrategy::Load(a) => AccessStrategy::Load(Access {
            volatile: true,
            ..a
        }),
        AccessStrategy::Store(a) => AccessStrategy::Store(Access {
            volatile: true,
            ..a
        }),
        AccessStrategy::Local(l) => AccessStrategy::Local(l.volatile()?),
        AccessStrategy::Dynamic(d) => AccessStrategy::Dynamic(d.volatile()?),
        AccessStrategy::Cell(c) => AccessStrategy::Cell(c.volatile()),
        AccessStrategy::Value(p) => AccessStrategy::Value(p.volatile()?),
        AccessStrategy::Blob(b @ blob::BlobStrategy::Load(_)) => AccessStrategy::Blob(b),
        _ => return Err(refuse(AccessCause::Volatile)),
    })
}
