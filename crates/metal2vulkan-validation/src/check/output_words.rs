//! What an entry's stores show of the words of each buffer they write ([`Stores`]), and from it,
//! of each word of a case's output ([`output_words`]).
//!
//! The scan follows every value of the entry byte by byte: which float lane a byte belongs to (a
//! `float`'s or a `half`'s, kept through bitcasts, lane moves and the `zext`/`shl`/`or` that pack
//! two halves into a word), and which operation families ([`Family`]) may feed it, through every
//! operand, a `select`'s condition, a load's address, and the conditions of the branches a `phi`
//! or a store depends on. A load of memory the entry writes, a call outside the closed intrinsic
//! set, and an intrinsic family the scan does not model feed [`Family::Unknown`], which every note
//! reaches.
//!
//! A store is placed when its address is its buffer argument plus `A * g + B` bytes, `g` one
//! component of `[[thread_position_in_grid]]` and `A`, `B` constants. When every store to a
//! kernel's output buffer is so placed, at one `A` with each store's bytes inside `[0, A)`, and the
//! dispatch's grid has one thread along its other axes, every thread writes only its own `A`
//! bytes: the words repeat every `A` bytes, each with the facts of the stores that write it.
//! Otherwise every word takes the union of every store's facts.
//!
//! A fragment entry's render target is written by the colour it returns for that attachment
//! ([`Stores::returned`]): each word of a texel takes the families of the lanes of that colour its
//! channels hold, with those of the entry's other outputs that decide whether or how the write
//! lands (a depth, a sample mask, a stencil reference, a second blend source) and, where a return
//! or a discard depends on a branch, those of every branch condition. A target the entry writes no
//! colour to (an imageblock's), and another stage's, take their lanes from the declared format and
//! are fed by anything.

use super::interface::{AirInterface, Param};
use crate::case::{AuthoredCase, OutputSelection, TextureFormat};
use crate::observation_contract::words::{Families, Family, OutputWords, WordFacts, WordShape};
use crate::observation_contract::{FloatLane, ObservationLanes};
use metal2vulkan::Budget;
use metal2vulkan_air::abi::{Builtin, OutputRole, ParamRole, Stage as AbiStage};
use metal2vulkan_air::budget::Meter;
use metal2vulkan_air::graph::{Cfg, PostDomTree};
use metal2vulkan_air::intrinsics::{
    AirIntrinsic, Fragment, LlvmFloatOp, LlvmIntrinsic, MathFn, NumKind,
};
use metal2vulkan_air::ir::{
    AddrSpace, BinOp, Body, Callee, CastOp, Const, ConstId, FuncId, Idx, Inst, InstKind, Module,
    Type, TypeId, TypeLayouts, Value,
};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// The largest value, in bytes, the scan follows byte by byte; an entry with a larger one is not
/// scanned.
const LARGEST_VALUE: u64 = 4096;

/// The most passes the scan's fixed point takes; an entry that needs more is not scanned.
const PASSES: usize = 64;

/// The longest chain of links [`Scan::base`], [`Scan::address`] and [`Scan::affine`] follow below
/// the value they answer.
const DEPTH: u8 = 64;

#[cfg(test)]
thread_local! {
    /// The values this thread's scans have answered in [`Scan::base`], [`Scan::address`] and
    /// [`Scan::affine`], and the most a test lets them answer.
    static VISITS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, u64::MAX)) };
}

/// Count one value [`Scan::base`], [`Scan::address`] or [`Scan::affine`] answers. A test bounds
/// how many a scan answers, and past its bound the scan panics rather than walk on.
fn visit() {
    #[cfg(test)]
    VISITS.with(|visits| {
        let (count, bound) = visits.get();
        assert!(count < bound, "the scan answered more than {bound} values");
        visits.set((count + 1, bound));
    });
}

/// How an analysis answers one value: at once, or from the answers of the values it reads.
enum Step<T> {
    Answer(T),
    Reads(Vec<Value>),
}

/// What an analysis knows of one instruction's value.
#[derive(Clone, Copy)]
enum Slot<T> {
    /// Not answered yet.
    Open,
    /// Being answered: a value that reads it again lies on a cycle.
    Busy,
    /// Answered, with the longest chain of links below it, at most `DEPTH + 1`.
    Done(T, u8),
}

/// The answer of an analysis for `root`, each instruction answered once into `memo`: `step`
/// answers a value at once or names the values it reads, whose answers, in that order, `combine`
/// takes. A value with a chain of more than [`DEPTH`] links below it answers `cut`, and so does a
/// value on a cycle, whose chain has no end. Every `combine` answers `cut` where a value it reads
/// does, so this is the answer of the recursion that stops `DEPTH` links below `root` with `cut`,
/// at one visit a value rather than one a path.
fn solve<T: Copy>(
    memo: &[Cell<Slot<T>>],
    root: Value,
    cut: T,
    step: impl Fn(Value) -> Step<T>,
    combine: impl Fn(Value, &[T]) -> T,
) -> T {
    /// A value being answered: the values it reads, their answers so far and the longest chain
    /// below them.
    struct Frame<T> {
        value: Value,
        reads: Vec<Value>,
        answers: Vec<T>,
        height: u8,
    }
    let slot = |value: Value| match value {
        Value::Inst(id) => memo.get(id.index()),
        _ => None,
    };
    // A value's answer and chain where known or answered at once; otherwise its frame.
    let open = |value: Value| -> Result<(T, u8), Frame<T>> {
        match slot(value).map(Cell::get) {
            Some(Slot::Done(answer, height)) => return Ok((answer, height)),
            Some(Slot::Busy) => return Ok((cut, DEPTH + 1)),
            Some(Slot::Open) | None => {}
        }
        visit();
        match step(value) {
            Step::Answer(answer) => {
                if let Some(slot) = slot(value) {
                    slot.set(Slot::Done(answer, 0));
                }
                Ok((answer, 0))
            }
            Step::Reads(reads) => {
                if let Some(slot) = slot(value) {
                    slot.set(Slot::Busy);
                }
                Err(Frame {
                    value,
                    answers: Vec::with_capacity(reads.len()),
                    reads,
                    height: 0,
                })
            }
        }
    };
    let mut stack = match open(root) {
        Ok((answer, _)) => return answer,
        Err(frame) => vec![frame],
    };
    let mut last = cut;
    while let Some(mut top) = stack.pop() {
        if let Some(&read) = top.reads.get(top.answers.len()) {
            match open(read) {
                Ok((answer, height)) => {
                    top.answers.push(answer);
                    top.height = top.height.max(height + 1);
                    stack.push(top);
                }
                Err(frame) => {
                    stack.push(top);
                    stack.push(frame);
                }
            }
            continue;
        }
        let height = top.height.min(DEPTH + 1);
        let answer = if height > DEPTH {
            cut
        } else {
            combine(top.value, &top.answers)
        };
        if let Some(slot) = slot(top.value) {
            slot.set(Slot::Done(answer, height));
        }
        if let Some(parent) = stack.last_mut() {
            parent.answers.push(answer);
            parent.height = parent.height.max(height + 1);
        }
        last = answer;
    }
    last
}

/// What one byte of a value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteKind {
    /// Byte `n` of a `float`.
    Float(u8),
    /// Byte `n` of a `half`.
    Half(u8),
    /// A byte known to be zero.
    Zero,
    /// Anything else.
    Other,
}

/// One byte of a value: what it is, and the families that may feed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteFact {
    pub kind: ByteKind,
    pub fed: Families,
}

impl ByteFact {
    fn join(self, other: ByteFact) -> ByteFact {
        ByteFact {
            kind: if self.kind == other.kind {
                self.kind
            } else {
                ByteKind::Other
            },
            fed: self.fed.union(other.fed),
        }
    }

    fn feed(self, fed: Families) -> ByteFact {
        ByteFact {
            kind: self.kind,
            fed: self.fed.union(fed),
        }
    }
}

/// Where a store's bytes land in its buffer: at `period * g + offset`, `g` component `axis` of
/// the writing thread's `[[thread_position_in_grid]]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub axis: u32,
    pub period: u64,
    pub offset: u64,
}

/// One store into a buffer argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreFacts {
    /// `None`: the scan cannot place it.
    pub place: Option<Place>,
    /// The stored bytes, with the families of the branches the store depends on.
    pub bytes: Vec<ByteFact>,
    /// Its address is a multiple of 4.
    pub word_aligned: bool,
}

/// Every write into one buffer argument.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferWrites {
    pub stores: Vec<StoreFacts>,
    /// A write the scan cannot describe: an atomic, a call that writes through the argument.
    pub opaque: bool,
}

/// What an entry's stores show of the buffers it writes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stores {
    /// By the entry's LLVM parameter index.
    pub buffers: BTreeMap<u32, BufferWrites>,
    /// The entry writes device memory through a pointer no buffer argument roots: any buffer may
    /// be written.
    pub unrooted_device_write: bool,
    /// A fragment entry's returned value, by field (`OutputBinding::field`: the value itself is
    /// field 0 where it is no struct): the families of each lane of the field (one lane for a
    /// scalar), joined over the entry's returns, each fed by every branch condition where a
    /// return or a discard depends on one. Empty for any other entry, and where the scan does not
    /// follow the returned value.
    pub returned: BTreeMap<u32, Vec<Families>>,
}

/// Where a pointer points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Param(u32),
    Global(metal2vulkan_air::ir::GlobalId),
    Other,
}

/// `A * g + B`, `g` a grid component (`axis`, or no component where `scale` is 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Affine {
    axis: Option<u32>,
    scale: i128,
    offset: i128,
}

impl Affine {
    fn constant(offset: i128) -> Affine {
        Affine {
            axis: None,
            scale: 0,
            offset,
        }
    }

    fn add(self, other: Affine) -> Option<Affine> {
        let axis = match (self.axis, other.axis) {
            (Some(a), Some(b)) if a != b => return None,
            (a, b) => a.or(b),
        };
        Some(Affine {
            axis,
            scale: self.scale.checked_add(other.scale)?,
            offset: self.offset.checked_add(other.offset)?,
        })
    }

    fn times(self, factor: i128) -> Option<Affine> {
        Some(Affine {
            axis: self.axis,
            scale: self.scale.checked_mul(factor)?,
            offset: self.offset.checked_mul(factor)?,
        })
    }
}

/// Scan the entry `entry` of `module` (parameters `params`, stage `stage`). `None` when its body,
/// layouts or a value are past what the scan follows.
pub fn scan(module: &Module, entry: FuncId, params: &[Param], stage: AbiStage) -> Option<Stores> {
    let body = module.func(entry)?.body.as_ref()?;
    let mut meter = Meter::new(&Budget::default());
    let layouts = TypeLayouts::new(module.data_layout(), module.types(), &mut meter).ok()?;
    let mut scan = Scan {
        module,
        entry,
        body,
        layouts: &layouts,
        params: params_facts(module, entry, params, stage),
        positions: params
            .iter()
            .filter(|param| {
                matches!(
                    param.binding.role,
                    ParamRole::Builtin(Builtin::ThreadPositionInGrid)
                )
            })
            .map(|param| param.binding.param)
            .collect(),
        written: BTreeSet::new(),
        facts: vec![None; body.insts.len()],
        control: Families::NONE,
        bases: vec![Cell::new(Slot::Open); body.insts.len()],
        addresses: vec![Cell::new(Slot::Open); body.insts.len()],
        affines: vec![Cell::new(Slot::Open); body.insts.len()],
    };
    let mut stores = Stores::default();
    scan.writes(&mut stores);
    scan.fixed_point()?;
    scan.collect(&mut stores, &mut meter)?;
    if matches!(stage, AbiStage::Fragment { .. }) {
        stores.returned = scan.returned(&mut meter).unwrap_or_default();
    }
    Some(stores)
}

/// The families each parameter feeds: a fragment function's inputs feed [`Family::StageInput`],
/// a thread's place in its simdgroup or quad [`Family::Group`], a kernel's other built-ins
/// nothing, and a non-kernel, non-fragment entry's inputs [`Family::Unknown`].
fn params_facts(
    module: &Module,
    entry: FuncId,
    params: &[Param],
    stage: AbiStage,
) -> BTreeMap<u32, Families> {
    let count = module
        .func(entry)
        .map_or(0, |function| function.params.len());
    (0..count as u32)
        .map(|index| {
            let role = params
                .iter()
                .find(|param| param.binding.param == index)
                .map(|param| &param.binding.role);
            let group = matches!(
                role,
                Some(ParamRole::Builtin(
                    Builtin::ThreadIndexInSimdgroup
                        | Builtin::ThreadIndexInQuadgroup
                        | Builtin::SimdgroupIndexInThreadgroup
                        | Builtin::QuadgroupIndexInThreadgroup
                        | Builtin::ThreadsPerSimdgroup
                        | Builtin::SimdgroupsPerThreadgroup
                        | Builtin::QuadgroupsPerThreadgroup
                        | Builtin::DispatchSimdgroupsPerThreadgroup
                        | Builtin::DispatchQuadgroupsPerThreadgroup
                ))
            );
            let resource = matches!(
                role,
                Some(
                    ParamRole::Buffer(_)
                        | ParamRole::ArgumentBuffer(_)
                        | ParamRole::Threadgroup(_)
                        | ParamRole::Texture(_)
                        | ParamRole::Sampler { .. }
                )
            );
            let families = if group {
                Families::NONE.with(Family::Group)
            } else if resource {
                Families::NONE
            } else {
                match stage {
                    AbiStage::Kernel { .. } => match role {
                        Some(ParamRole::Builtin(_)) => Families::NONE,
                        _ => Families::NONE.with(Family::Unknown),
                    },
                    AbiStage::Fragment { .. } => Families::NONE.with(Family::StageInput),
                    _ => Families::NONE.with(Family::Unknown),
                }
            };
            (index, families)
        })
        .collect()
}

struct Scan<'a> {
    module: &'a Module,
    entry: FuncId,
    body: &'a Body,
    layouts: &'a TypeLayouts,
    params: BTreeMap<u32, Families>,
    /// The `[[thread_position_in_grid]]` parameters.
    positions: BTreeSet<u32>,
    /// The parameters the entry writes through.
    written: BTreeSet<u32>,
    /// Per instruction, its value's bytes; `None` before the scan reaches it, and for an
    /// instruction with no value.
    facts: Vec<Option<Vec<ByteFact>>>,
    /// The families of every branch condition.
    control: Families,
    /// Per instruction, what [`Self::base`] knows of its value.
    bases: Vec<Cell<Slot<Base>>>,
    /// Per instruction, what [`Self::address`] knows of its value.
    addresses: Vec<Cell<Slot<Option<Affine>>>>,
    /// Per instruction, what [`Self::affine`] knows of its value.
    affines: Vec<Cell<Slot<Option<Affine>>>>,
}

impl Scan<'_> {
    fn types(&self) -> &metal2vulkan_air::ir::TypeTable {
        self.module.types()
    }

    fn value_ty(&self, value: Value) -> Option<TypeId> {
        self.module.value_ty(self.entry, value)
    }

    fn inst(&self, value: Value) -> Option<&Inst> {
        match value {
            Value::Inst(id) => self.body.insts.get(id),
            _ => None,
        }
    }

    /// The byte kinds of a value of type `ty`, each `fed`.
    fn natural(&self, ty: TypeId, fed: Families) -> Option<Vec<ByteFact>> {
        let kinds = self.kinds(ty)?;
        Some(
            kinds
                .into_iter()
                .map(|kind| ByteFact { kind, fed })
                .collect(),
        )
    }

    fn kinds(&self, ty: TypeId) -> Option<Vec<ByteKind>> {
        let size = self.layouts.alloc_size(ty)?;
        if size > LARGEST_VALUE {
            return None;
        }
        Some(match self.types().get(ty)? {
            Type::Float => (0..4).map(ByteKind::Float).collect(),
            Type::Half => (0..2).map(ByteKind::Half).collect(),
            Type::Vector { elem, len } => {
                let lane = self.kinds(*elem)?;
                let width = self.layouts.store_size(*elem)? as usize;
                let mut bytes = Vec::new();
                for _ in 0..*len {
                    bytes.extend(lane.iter().copied().take(width));
                }
                bytes
            }
            Type::Array { elem, len } => {
                let stride = self.layouts.alloc_size(*elem)? as usize;
                let mut lane = self.kinds(*elem)?;
                lane.resize(stride, ByteKind::Other);
                let mut bytes = Vec::new();
                for _ in 0..*len {
                    bytes.extend(lane.iter().copied());
                }
                bytes
            }
            Type::Struct { fields, .. } => {
                let offsets = self.layouts.field_offsets(ty)?.to_vec();
                let mut bytes = vec![ByteKind::Other; size as usize];
                for (field, offset) in fields.iter().zip(offsets) {
                    for (at, kind) in self.kinds(*field)?.into_iter().enumerate() {
                        *bytes.get_mut(offset as usize + at)? = kind;
                    }
                }
                bytes
            }
            _ => vec![ByteKind::Other; size as usize],
        })
    }

    /// The lane count and lane width of a value of type `ty`: a vector's, or one lane.
    fn lanes(&self, ty: TypeId) -> Option<(usize, usize)> {
        match self.types().get(ty)? {
            Type::Vector { elem, len } => {
                Some((*len as usize, self.layouts.store_size(*elem)? as usize))
            }
            _ => Some((1, self.layouts.alloc_size(ty)? as usize)),
        }
    }

    /// The bytes of `value`; `None` for an instruction the scan has not reached.
    fn value(&self, value: Value) -> Option<Vec<ByteFact>> {
        match value {
            Value::Inst(id) => self.facts.get(id.index())?.clone(),
            Value::Arg(arg) => {
                let fed = self
                    .params
                    .get(&u32::try_from(arg.index()).ok()?)
                    .copied()
                    .unwrap_or(Families::NONE.with(Family::Unknown));
                self.natural(self.value_ty(value)?, fed)
            }
            Value::Const(id) => self.constant(id),
        }
    }

    fn constant(&self, id: ConstId) -> Option<Vec<ByteFact>> {
        let constant = self.module.consts().get(id)?;
        let mut bytes = self.natural(constant.ty, Families::NONE)?;
        let integer = |bits: u8| bits.is_multiple_of(8);
        match (&constant.value, self.types().get(constant.ty)?) {
            (Const::Int(raw), Type::Int(bits)) if integer(*bits) => {
                for (at, byte) in bytes.iter_mut().enumerate() {
                    if (raw >> (8 * at)) & 0xff == 0 {
                        byte.kind = ByteKind::Zero;
                    }
                }
            }
            (Const::Null, _) => {
                for byte in &mut bytes {
                    if byte.kind == ByteKind::Other {
                        byte.kind = ByteKind::Zero;
                    }
                }
            }
            (Const::Aggregate(elements), Type::Vector { elem, .. }) => {
                let width = self.layouts.store_size(*elem)? as usize;
                for (lane, element) in elements.iter().enumerate() {
                    let lane_bytes = self.constant(*element)?;
                    for (at, byte) in lane_bytes.into_iter().take(width).enumerate() {
                        *bytes.get_mut(lane * width + at)? = byte;
                    }
                }
            }
            _ => {}
        }
        Some(bytes)
    }

    /// The integer `value` holds: a constant, or a vector of one constant in every lane.
    fn constant_int(&self, value: Value) -> Option<u64> {
        let Value::Const(id) = value else {
            return None;
        };
        let constant = self.module.consts().get(id)?;
        match &constant.value {
            Const::Int(raw) => Some(*raw),
            Const::Null => Some(0),
            Const::Aggregate(elements) => {
                let mut values = elements
                    .iter()
                    .map(|element| self.constant_int(Value::Const(*element)));
                let first = values.next()??;
                values.all(|value| value == Some(first)).then_some(first)
            }
            _ => None,
        }
    }

    /// Every family that feeds any byte of `bytes`.
    fn fed(bytes: &[ByteFact]) -> Families {
        bytes
            .iter()
            .fold(Families::NONE, |fed, byte| fed.union(byte.fed))
    }

    /// The families of each of `lanes` lanes of `value`: its own lane where it has as many,
    /// every byte's otherwise.
    fn lane_fed(&self, value: Value, lanes: usize) -> Option<Vec<Families>> {
        let bytes = self.value(value)?;
        let ty = self.value_ty(value)?;
        let (own, width) = self.lanes(ty)?;
        Some(if own == lanes && lanes > 1 {
            bytes
                .chunks(width.max(1))
                .map(Self::fed)
                .chain(std::iter::repeat(Families::NONE))
                .take(lanes)
                .collect()
        } else {
            vec![Self::fed(&bytes); lanes]
        })
    }

    /// A value of type `ty` whose lane `l` is fed by lane `l` of each operand (or every byte of
    /// an operand of another shape) and `extra`; its bytes are `ty`'s kinds, or `Other` where
    /// `opaque`.
    fn lanewise(
        &self,
        ty: TypeId,
        operands: &[Value],
        extra: Families,
        opaque: bool,
    ) -> Option<Vec<ByteFact>> {
        let (lanes, width) = self.lanes(ty)?;
        let mut fed = vec![extra; lanes];
        for operand in operands {
            for (lane, families) in self.lane_fed(*operand, lanes)?.into_iter().enumerate() {
                fed[lane] = fed[lane].union(families);
            }
        }
        let mut bytes = self.natural(ty, Families::NONE)?;
        for (at, byte) in bytes.iter_mut().enumerate() {
            byte.fed = fed[(at / width.max(1)).min(lanes - 1)];
            if opaque {
                byte.kind = ByteKind::Other;
            }
        }
        Some(bytes)
    }

    /// Mark what each write writes: the parameters a store, an atomic or a writing call writes
    /// through, the device pointers no parameter roots, and each buffer's writes the scan cannot
    /// describe.
    fn writes(&mut self, stores: &mut Stores) {
        let mut targets = Vec::new();
        let body = self.body;
        for (_, inst) in body.insts.iter() {
            match &inst.kind {
                InstKind::Store { ptr, .. } => targets.push((*ptr, false)),
                InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                    targets.push((*ptr, true))
                }
                InstKind::Call(call) if writes_through(&call.callee) => {
                    for arg in call.args.iter() {
                        if self.value_ty(*arg).is_some_and(|ty| {
                            matches!(self.types().get(ty), Some(Type::Ptr { .. }))
                        }) {
                            targets.push((*arg, true));
                        }
                    }
                }
                _ => {}
            }
        }
        for (ptr, opaque) in targets {
            match self.base(ptr) {
                Base::Param(param) => {
                    self.written.insert(param);
                    if opaque {
                        stores.buffers.entry(param).or_default().opaque = true;
                    }
                }
                Base::Global(_) => {}
                Base::Other => {
                    let space = self
                        .value_ty(ptr)
                        .and_then(|ty| match self.types().get(ty) {
                            Some(Type::Ptr { space }) => Some(*space),
                            _ => None,
                        });
                    if !matches!(
                        space,
                        Some(AddrSpace::Thread | AddrSpace::Threadgroup | AddrSpace::Constant)
                    ) {
                        stores.unrooted_device_write = true;
                    }
                }
            }
        }
    }

    /// The object `ptr` points into: [`Base::Other`] where its pointers come from more than one
    /// object, from anything but a buffer argument or a global, through more than [`DEPTH`] links
    /// (GEPs, casts, selects and phis), or round a cycle.
    fn base(&self, ptr: Value) -> Base {
        solve(
            &self.bases,
            ptr,
            Base::Other,
            |ptr| self.base_step(ptr),
            |_, bases| {
                let first = bases.first().copied().unwrap_or(Base::Other);
                if bases.iter().all(|base| *base == first) {
                    first
                } else {
                    Base::Other
                }
            },
        )
    }

    /// How [`Self::base`] answers `ptr`: an argument or a global at once, a GEP, a cast, a select
    /// or a phi from the objects of the pointers it reads (one alone where they all agree).
    fn base_step(&self, ptr: Value) -> Step<Base> {
        match ptr {
            Value::Arg(arg) => {
                Step::Answer(u32::try_from(arg.index()).map_or(Base::Other, Base::Param))
            }
            Value::Const(id) => {
                Step::Answer(match self.module.consts().get(id).map(|c| &c.value) {
                    Some(Const::GlobalAddr(global)) => Base::Global(*global),
                    _ => Base::Other,
                })
            }
            Value::Inst(_) => match self.inst(ptr).map(|inst| &inst.kind) {
                Some(InstKind::Gep { base, .. }) => Step::Reads(vec![*base]),
                Some(InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                }) => Step::Reads(vec![*v]),
                Some(InstKind::Select { t, f, .. }) => Step::Reads(vec![*t, *f]),
                Some(InstKind::Phi { incoming, .. }) => {
                    Step::Reads(incoming.iter().map(|(value, _)| *value).collect())
                }
                _ => Step::Answer(Base::Other),
            },
        }
    }

    /// The families a load through `ptr` reads beyond its address: none from an input, constant
    /// memory, or a global never written; [`Family::Unknown`] from memory the entry writes.
    fn memory(&self, ptr: Value) -> Families {
        match self.base(ptr) {
            Base::Param(param) if !self.written.contains(&param) => Families::NONE,
            Base::Global(global)
                if self
                    .module
                    .global(global)
                    .is_some_and(|global| global.constant) =>
            {
                Families::NONE
            }
            _ => Families::NONE.with(Family::Unknown),
        }
    }

    /// Run every instruction until no fact changes.
    fn fixed_point(&mut self) -> Option<()> {
        let body = self.body;
        for _ in 0..PASSES {
            let mut changed = false;
            let mut control = self.control;
            for (id, inst) in body.insts.iter() {
                match &inst.kind {
                    InstKind::CondBr { c: value, .. } | InstKind::Switch { v: value, .. } => {
                        if let Some(bytes) = self.value(*value) {
                            control = control.union(Self::fed(&bytes));
                        }
                        continue;
                    }
                    _ => {}
                }
                let Some(bytes) = self.transfer(inst) else {
                    continue;
                };
                let slot = self.facts.get_mut(id.index())?;
                let joined = match slot.take() {
                    Some(old) if old.len() == bytes.len() => {
                        let joined = old
                            .iter()
                            .zip(&bytes)
                            .map(|(old, new)| old.join(*new))
                            .collect::<Vec<_>>();
                        changed |= joined != old;
                        joined
                    }
                    _ => {
                        changed = true;
                        bytes
                    }
                };
                *slot = Some(joined);
            }
            changed |= control != self.control;
            self.control = control;
            if !changed {
                return Some(());
            }
        }
        None
    }

    /// The bytes of `inst`'s value from its operands' current facts, each fed by
    /// [`Family::HalfArithmetic`] too where `inst` is a `half` operation
    /// ([`Self::half_operation`]); `None` for an instruction with no value, or whose operands the
    /// scan has not reached.
    fn transfer(&self, inst: &Inst) -> Option<Vec<ByteFact>> {
        let bytes = self.transfer_bytes(inst)?;
        if !self.half_operation(inst) {
            return Some(bytes);
        }
        let half = Families::NONE.with(Family::HalfArithmetic);
        Some(bytes.into_iter().map(|byte| byte.feed(half)).collect())
    }

    /// Whether `ty` is a `half` or a vector of them.
    fn is_half(&self, ty: TypeId) -> bool {
        match self.types().get(ty) {
            Some(Type::Half) => true,
            Some(Type::Vector { elem, .. }) => matches!(self.types().get(*elem), Some(Type::Half)),
            _ => false,
        }
    }

    /// Whether `inst` is a `half`-typed operation or a conversion to or from `half`
    /// ([`Family::HalfArithmetic`]): a float operator or negation whose result is a `half`, a
    /// float cast whose result or operand is one, or a call of a family ([`callee_families`]) whose
    /// result or an argument is one.
    fn half_operation(&self, inst: &Inst) -> bool {
        match &inst.kind {
            InstKind::BinOp { op, .. } => {
                matches!(
                    op,
                    BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv | BinOp::FRem
                ) && self.is_half(inst.ty)
            }
            InstKind::FNeg { .. } => self.is_half(inst.ty),
            InstKind::Cast { op, v } => {
                matches!(
                    op,
                    CastOp::FPTrunc
                        | CastOp::FPExt
                        | CastOp::FPToUI
                        | CastOp::FPToSI
                        | CastOp::UIToFP
                        | CastOp::SIToFP
                ) && (self.is_half(inst.ty) || self.value_ty(*v).is_some_and(|t| self.is_half(t)))
            }
            InstKind::Call(call) => {
                callee_families(&call.callee) != Families::NONE
                    && (self.is_half(inst.ty)
                        || call
                            .args
                            .iter()
                            .any(|arg| self.value_ty(*arg).is_some_and(|t| self.is_half(t))))
            }
            _ => false,
        }
    }

    /// The bytes of `inst`'s value from its operands' current facts ([`Self::transfer`]).
    fn transfer_bytes(&self, inst: &Inst) -> Option<Vec<ByteFact>> {
        let ty = inst.ty;
        let unknown = Families::NONE.with(Family::Unknown);
        match &inst.kind {
            InstKind::BinOp { op, a, b, .. } => self.binop(ty, *op, *a, *b),
            InstKind::FNeg { v, .. } => self.lanewise(
                ty,
                &[*v],
                Families::NONE.with(Family::FloatArithmetic),
                false,
            ),
            InstKind::Cast { op, v } => self.cast(ty, *op, *v),
            InstKind::ICmp { a, b, .. } => self.lanewise(ty, &[*a, *b], Families::NONE, true),
            InstKind::FCmp { a, b, .. } => self.lanewise(
                ty,
                &[*a, *b],
                Families::NONE.with(Family::FloatArithmetic),
                true,
            ),
            InstKind::Select { c, t, f, .. } => {
                let (t, f) = (self.value(*t)?, self.value(*f)?);
                let (lanes, width) = self.lanes(ty)?;
                let condition = self.lane_fed(*c, lanes)?;
                Some(
                    t.iter()
                        .zip(&f)
                        .enumerate()
                        .map(|(at, (t, f))| {
                            t.join(*f)
                                .feed(condition[(at / width.max(1)).min(lanes - 1)])
                        })
                        .collect(),
                )
            }
            InstKind::Freeze(v) => self.value(*v),
            InstKind::ExtractElement { vec, idx } => {
                let bytes = self.value(*vec)?;
                let (lanes, width) = self.lanes(self.value_ty(*vec)?)?;
                match self.constant_int(*idx) {
                    Some(lane) if (lane as usize) < lanes => {
                        let start = lane as usize * width;
                        bytes.get(start..start + width).map(<[ByteFact]>::to_vec)
                    }
                    _ => {
                        let index = Self::fed(&self.value(*idx)?);
                        let mut joined = bytes.get(..width)?.to_vec();
                        for lane in bytes.chunks(width.max(1)) {
                            for (at, byte) in lane.iter().enumerate() {
                                joined[at] = joined[at].join(*byte);
                            }
                        }
                        Some(joined.into_iter().map(|byte| byte.feed(index)).collect())
                    }
                }
            }
            InstKind::InsertElement { vec, elt, idx } => {
                let mut bytes = self.value(*vec)?;
                let element = self.value(*elt)?;
                let (lanes, width) = self.lanes(ty)?;
                match self.constant_int(*idx) {
                    Some(lane) if (lane as usize) < lanes => {
                        let start = lane as usize * width;
                        for (at, byte) in element.into_iter().take(width).enumerate() {
                            *bytes.get_mut(start + at)? = byte;
                        }
                    }
                    _ => {
                        let index = Self::fed(&self.value(*idx)?);
                        for (at, byte) in bytes.iter_mut().enumerate() {
                            *byte = byte.join(*element.get(at % width.max(1))?).feed(index);
                        }
                    }
                }
                Some(bytes)
            }
            InstKind::ShuffleVector { a, b, mask } => {
                let (left, right) = (self.value(*a)?, self.value(*b)?);
                let (left_lanes, width) = self.lanes(self.value_ty(*a)?)?;
                let undefined = self.natural(ty, Families::NONE)?;
                let mut bytes = Vec::new();
                for (lane, pick) in mask.iter().enumerate() {
                    let source = match pick {
                        Some(pick) if (*pick as usize) < left_lanes => {
                            left.get(*pick as usize * width..(*pick as usize + 1) * width)
                        }
                        Some(pick) => {
                            let pick = *pick as usize - left_lanes;
                            right.get(pick * width..(pick + 1) * width)
                        }
                        None => undefined.get(lane * width..(lane + 1) * width),
                    };
                    bytes.extend_from_slice(source?);
                }
                Some(bytes)
            }
            InstKind::ExtractValue { agg, indices } => {
                let bytes = self.value(*agg)?;
                let (offset, member) = self.member(self.value_ty(*agg)?, indices)?;
                let size = self.kinds(member)?.len();
                bytes.get(offset..offset + size).map(<[ByteFact]>::to_vec)
            }
            InstKind::InsertValue { agg, val, indices } => {
                let mut bytes = self.value(*agg)?;
                let (offset, _) = self.member(ty, indices)?;
                for (at, byte) in self.value(*val)?.into_iter().enumerate() {
                    *bytes.get_mut(offset + at)? = byte;
                }
                Some(bytes)
            }
            InstKind::Alloca { .. } => self.natural(ty, Families::NONE),
            InstKind::Load { ptr, atomic, .. } => {
                let mut fed = Self::fed(&self.value(*ptr)?).union(self.memory(*ptr));
                if atomic.is_some() {
                    fed = fed.with(Family::Unknown);
                }
                self.natural(ty, fed)
            }
            InstKind::Gep { base, indices, .. } => {
                let mut fed = Self::fed(&self.value(*base)?);
                for index in indices.iter() {
                    fed = fed.union(Self::fed(&self.value(*index)?));
                }
                self.natural(ty, fed)
            }
            InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. } => self.natural(ty, unknown),
            InstKind::Call(call) => {
                if matches!(self.types().get(ty), Some(Type::Void)) {
                    return None;
                }
                let family = callee_families(&call.callee);
                self.lanewise(ty, &call.args, family, false)
            }
            InstKind::Phi { incoming, .. } => {
                let mut joined: Option<Vec<ByteFact>> = None;
                for (value, _) in incoming.iter() {
                    let Some(bytes) = self.value(*value) else {
                        continue;
                    };
                    joined = Some(match joined {
                        Some(held) if held.len() == bytes.len() => held
                            .iter()
                            .zip(&bytes)
                            .map(|(held, new)| held.join(*new))
                            .collect(),
                        Some(_) => self.natural(ty, unknown)?,
                        None => bytes,
                    });
                }
                joined.map(|bytes| bytes.into_iter().map(|b| b.feed(self.control)).collect())
            }
            InstKind::Store { .. }
            | InstKind::Fence(_)
            | InstKind::Ret(_)
            | InstKind::Br { .. }
            | InstKind::CondBr { .. }
            | InstKind::Switch { .. }
            | InstKind::Unreachable => None,
        }
    }

    fn binop(&self, ty: TypeId, op: BinOp, a: Value, b: Value) -> Option<Vec<ByteFact>> {
        let arithmetic = |family| self.lanewise(ty, &[a, b], Families::NONE.with(family), false);
        match op {
            BinOp::FAdd | BinOp::FSub | BinOp::FMul => arithmetic(Family::FloatArithmetic),
            BinOp::FDiv | BinOp::FRem => arithmetic(Family::Division),
            BinOp::Shl | BinOp::LShr => {
                let shift = self.constant_int(b);
                let (lanes, width) = self.lanes(ty)?;
                match shift {
                    Some(shift) if shift % 8 == 0 && (shift / 8) < width as u64 => {
                        let by = (shift / 8) as usize;
                        let bytes = self.value(a)?;
                        let mut out = Vec::with_capacity(bytes.len());
                        for lane in 0..lanes {
                            let lane = bytes.get(lane * width..(lane + 1) * width)?;
                            for at in 0..width {
                                let source = if op == BinOp::Shl {
                                    at.checked_sub(by)
                                } else {
                                    Some(at + by).filter(|from| *from < width)
                                };
                                out.push(match source {
                                    Some(from) => lane[from],
                                    None => ByteFact {
                                        kind: ByteKind::Zero,
                                        fed: Families::NONE,
                                    },
                                });
                            }
                        }
                        Some(out)
                    }
                    _ => self.lanewise(ty, &[a, b], Families::NONE, true),
                }
            }
            BinOp::Or => {
                let (left, right) = (self.value(a)?, self.value(b)?);
                Some(
                    left.iter()
                        .zip(&right)
                        .map(|(l, r)| match (l.kind, r.kind) {
                            (ByteKind::Zero, _) => r.feed(l.fed),
                            (_, ByteKind::Zero) => l.feed(r.fed),
                            _ => ByteFact {
                                kind: ByteKind::Other,
                                fed: l.fed.union(r.fed),
                            },
                        })
                        .collect(),
                )
            }
            BinOp::And => match self.constant_int(b) {
                Some(mask) => {
                    let (_, width) = self.lanes(ty)?;
                    let bytes = self.value(a)?;
                    Some(
                        bytes
                            .into_iter()
                            .enumerate()
                            .map(|(at, byte)| match (mask >> (8 * (at % width))) & 0xff {
                                0 => ByteFact {
                                    kind: ByteKind::Zero,
                                    fed: Families::NONE,
                                },
                                0xff => byte,
                                _ => ByteFact {
                                    kind: ByteKind::Other,
                                    fed: byte.fed,
                                },
                            })
                            .collect(),
                    )
                }
                None => self.lanewise(ty, &[a, b], Families::NONE, true),
            },
            _ => self.lanewise(ty, &[a, b], Families::NONE, true),
        }
    }

    fn cast(&self, ty: TypeId, op: CastOp, v: Value) -> Option<Vec<ByteFact>> {
        let float = Families::NONE.with(Family::FloatArithmetic);
        match op {
            CastOp::Bitcast => {
                let bytes = self.value(v)?;
                let mut out = self.natural(ty, Families::NONE)?;
                if out.len() != bytes.len() {
                    return self.lanewise(ty, &[v], Families::NONE, true);
                }
                let typed = out.iter().any(|byte| byte.kind != ByteKind::Other);
                for (out, byte) in out.iter_mut().zip(bytes) {
                    *out = if typed { out.feed(byte.fed) } else { byte };
                }
                Some(out)
            }
            CastOp::ZExt | CastOp::SExt | CastOp::Trunc => {
                let bytes = self.value(v)?;
                let (lanes, to) = self.lanes(ty)?;
                let (from_lanes, from) = self.lanes(self.value_ty(v)?)?;
                let whole = |ty: TypeId| match self.types().get(ty) {
                    Some(Type::Int(bits)) => bits.is_multiple_of(8),
                    Some(Type::Vector { elem, .. }) => {
                        matches!(self.types().get(*elem), Some(Type::Int(bits)) if bits.is_multiple_of(8))
                    }
                    _ => false,
                };
                if lanes != from_lanes || !whole(ty) || !whole(self.value_ty(v)?) {
                    return self.lanewise(ty, &[v], Families::NONE, true);
                }
                let mut out = Vec::with_capacity(lanes * to);
                for lane in 0..lanes {
                    let source = bytes.get(lane * from..(lane + 1) * from)?;
                    let lane_fed = Self::fed(source);
                    for at in 0..to {
                        out.push(match source.get(at) {
                            Some(byte) => *byte,
                            None if op == CastOp::ZExt => ByteFact {
                                kind: ByteKind::Zero,
                                fed: Families::NONE,
                            },
                            None => ByteFact {
                                kind: ByteKind::Other,
                                fed: lane_fed,
                            },
                        });
                    }
                }
                Some(out)
            }
            CastOp::FPTrunc | CastOp::FPExt | CastOp::UIToFP | CastOp::SIToFP => {
                self.lanewise(ty, &[v], float, false)
            }
            CastOp::FPToUI | CastOp::FPToSI => self.lanewise(ty, &[v], float, true),
            CastOp::PtrToInt | CastOp::IntToPtr | CastOp::AddrSpaceCast => {
                self.lanewise(ty, &[v], Families::NONE, true)
            }
        }
    }

    /// The byte offset and type of the member of an aggregate of type `ty` that `indices` name.
    fn member(&self, ty: TypeId, indices: &[u32]) -> Option<(usize, TypeId)> {
        let mut offset = 0u64;
        let mut ty = ty;
        for index in indices {
            match self.types().get(ty)? {
                Type::Struct { fields, .. } => {
                    offset += *self.layouts.field_offsets(ty)?.get(*index as usize)?;
                    ty = *fields.get(*index as usize)?;
                }
                Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                    offset += u64::from(*index) * self.layouts.alloc_size(*elem)?;
                    ty = *elem;
                }
                _ => return None,
            }
        }
        Some((usize::try_from(offset).ok()?, ty))
    }

    /// The stores into each buffer argument, with what they store.
    fn collect(&self, stores: &mut Stores, meter: &mut Meter) -> Option<()> {
        let unconditional = self.unconditional_blocks(meter);
        for (block, _) in self.body.blocks.iter() {
            let conditional = !unconditional.contains(&block);
            for (_, inst) in self.body.block_insts(block) {
                let InstKind::Store {
                    val, ptr, align, ..
                } = &inst.kind
                else {
                    continue;
                };
                let Base::Param(param) = self.base(*ptr) else {
                    continue;
                };
                let size = self.layouts.store_size(self.value_ty(*val)?)? as usize;
                let mut bytes = self.value(*val)?;
                bytes.truncate(size);
                let address = Self::fed(&self.value(*ptr)?);
                let control = if conditional {
                    self.control
                } else {
                    Families::NONE
                };
                let bytes = bytes
                    .into_iter()
                    .map(|byte| byte.feed(address).feed(control))
                    .collect();
                let place = self.place(*ptr);
                let word_aligned = align.is_some_and(|align| align.bytes() >= 4)
                    && place.is_none_or(|place| place.offset % 4 == 0 && place.period % 4 == 0);
                stores
                    .buffers
                    .entry(param)
                    .or_default()
                    .stores
                    .push(StoreFacts {
                        place,
                        bytes,
                        word_aligned,
                    });
            }
        }
        Some(())
    }

    /// The families of each lane of each field of the value the entry returns
    /// ([`Stores::returned`]), joined over its returns. `None` where a returned value is one the
    /// scan has not reached, or two returns return values of different shapes.
    fn returned(&self, meter: &mut Meter) -> Option<BTreeMap<u32, Vec<Families>>> {
        let unconditional = self.unconditional_blocks(meter);
        let mut value: Option<(Value, Vec<ByteFact>)> = None;
        let mut conditional = false;
        for (block, _) in self.body.blocks.iter() {
            let gated = !unconditional.contains(&block);
            for (_, inst) in self.body.block_insts(block) {
                match &inst.kind {
                    InstKind::Ret(Some(returned)) => {
                        let bytes = self.value(*returned)?;
                        conditional |= gated;
                        value = Some(match value {
                            Some((first, held)) if held.len() == bytes.len() => (
                                first,
                                held.iter().zip(&bytes).map(|(a, b)| a.join(*b)).collect(),
                            ),
                            Some(_) => return None,
                            None => (*returned, bytes),
                        });
                    }
                    InstKind::Call(call)
                        if matches!(
                            call.callee,
                            Callee::Air {
                                op: AirIntrinsic::Fragment(Fragment::Discard),
                                ..
                            }
                        ) =>
                    {
                        conditional |= gated;
                    }
                    _ => {}
                }
            }
        }
        let Some((first, mut bytes)) = value else {
            return Some(BTreeMap::new());
        };
        if conditional {
            bytes = bytes
                .into_iter()
                .map(|byte| byte.feed(self.control))
                .collect();
        }
        let ty = self.value_ty(first)?;
        let fields = match self.types().get(ty)? {
            Type::Struct { fields, .. } => u32::try_from(fields.len()).ok()?,
            _ => {
                return Some(BTreeMap::from([(0, self.lane_families(&bytes, ty)?)]));
            }
        };
        (0..fields)
            .map(|field| {
                let (offset, member) = self.member(ty, &[field])?;
                let size = self.kinds(member)?.len();
                let lanes = self.lane_families(bytes.get(offset..offset + size)?, member)?;
                Some((field, lanes))
            })
            .collect()
    }

    /// The families of each lane of `bytes`, a value of type `ty`.
    fn lane_families(&self, bytes: &[ByteFact], ty: TypeId) -> Option<Vec<Families>> {
        let (lanes, width) = self.lanes(ty)?;
        let lanes = bytes
            .chunks(width.max(1))
            .map(Self::fed)
            .take(lanes)
            .collect::<Vec<_>>();
        (!lanes.is_empty()).then_some(lanes)
    }

    /// The blocks every path from the entry's first block to its exit passes through: a store
    /// there runs whatever a branch decides.
    fn unconditional_blocks(&self, meter: &mut Meter) -> BTreeSet<metal2vulkan_air::ir::BlockId> {
        let Some((first, _)) = self.body.blocks.iter().next() else {
            return BTreeSet::new();
        };
        let Ok(cfg) = Cfg::build(self.body, meter) else {
            return BTreeSet::new();
        };
        let Ok(pdom) = PostDomTree::compute(&cfg, meter) else {
            return BTreeSet::new();
        };
        self.body
            .blocks
            .iter()
            .map(|(block, _)| block)
            .filter(|block| pdom.post_dominates(*block, first))
            .collect()
    }

    /// Where a store through `ptr` lands in its buffer argument.
    fn place(&self, ptr: Value) -> Option<Place> {
        let address = self.address(ptr)?;
        let axis = address.axis?;
        (address.scale > 0 && address.offset >= 0).then_some(Place {
            axis,
            period: u64::try_from(address.scale).ok()?,
            offset: u64::try_from(address.offset).ok()?,
        })
    }

    /// `ptr`'s byte offset from its buffer argument, affine in a grid component, through at most
    /// [`DEPTH`] links (GEPs and casts).
    fn address(&self, ptr: Value) -> Option<Affine> {
        solve(
            &self.addresses,
            ptr,
            None,
            |ptr| match ptr {
                Value::Arg(_) => Step::Answer(Some(Affine::constant(0))),
                Value::Const(_) => Step::Answer(None),
                Value::Inst(_) => match self.inst(ptr).map(|inst| &inst.kind) {
                    Some(InstKind::Cast {
                        op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                        v: below,
                    })
                    | Some(InstKind::Gep { base: below, .. }) => Step::Reads(vec![*below]),
                    _ => Step::Answer(None),
                },
            },
            |ptr, below| self.address_link(ptr, below.first().copied().flatten()),
        )
    }

    /// The offset of `ptr`, a cast or a GEP, from the offset `below` of the pointer it reads.
    fn address_link(&self, ptr: Value, below: Option<Affine>) -> Option<Affine> {
        let mut address = below?;
        match &self.inst(ptr)?.kind {
            InstKind::Cast { .. } => Some(address),
            InstKind::Gep {
                src_ty, indices, ..
            } => {
                let (first, inner) = indices.split_first()?;
                let stride = i128::from(self.layouts.alloc_size(*src_ty)?);
                address = address.add(self.affine(*first)?.times(stride)?)?;
                let mut ty = *src_ty;
                for index in inner {
                    match self.types().get(ty)? {
                        Type::Struct { fields, .. } => {
                            let field = usize::try_from(self.constant_int(*index)?).ok()?;
                            let offset = *self.layouts.field_offsets(ty)?.get(field)?;
                            address = address.add(Affine::constant(i128::from(offset)))?;
                            ty = *fields.get(field)?;
                        }
                        Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                            let stride = i128::from(self.layouts.alloc_size(*elem)?);
                            address = address.add(self.affine(*index)?.times(stride)?)?;
                            ty = *elem;
                        }
                        _ => return None,
                    }
                }
                Some(address)
            }
            _ => None,
        }
    }

    /// The integer `value`, affine in a grid component, through at most [`DEPTH`] links
    /// (extensions and the operators [`Self::affine_link`] follows).
    fn affine(&self, value: Value) -> Option<Affine> {
        solve(
            &self.affines,
            value,
            None,
            |value| match self.inst(value).map(|inst| &inst.kind) {
                Some(InstKind::Cast {
                    op: CastOp::ZExt | CastOp::SExt,
                    v,
                }) => Step::Reads(vec![*v]),
                Some(InstKind::BinOp {
                    op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl | BinOp::Or,
                    a,
                    b,
                    ..
                }) => Step::Reads(vec![*a, *b]),
                _ => Step::Answer(self.affine_leaf(value)),
            },
            |value, read| self.affine_link(value, read),
        )
    }

    /// The integer `value` where it reads no other: a constant, or a grid component.
    fn affine_leaf(&self, value: Value) -> Option<Affine> {
        match value {
            Value::Const(id) => {
                let constant = self.module.consts().get(id)?;
                let Type::Int(bits) = self.types().get(constant.ty)? else {
                    return None;
                };
                let raw = self.constant_int(value)?;
                let shift = 64 - u32::from(*bits).min(64);
                Some(Affine::constant(i128::from(
                    ((raw << shift) as i64) >> shift,
                )))
            }
            Value::Arg(arg) => {
                let param = u32::try_from(arg.index()).ok()?;
                let scalar = matches!(self.types().get(self.value_ty(value)?)?, Type::Int(_));
                (self.positions.contains(&param) && scalar).then_some(Affine {
                    axis: Some(0),
                    scale: 1,
                    offset: 0,
                })
            }
            Value::Inst(_) => match &self.inst(value)?.kind {
                InstKind::ExtractElement {
                    vec: Value::Arg(arg),
                    idx,
                } => {
                    let param = u32::try_from(arg.index()).ok()?;
                    let lane = self.constant_int(*idx)?;
                    (self.positions.contains(&param) && lane < 3).then_some(Affine {
                        axis: Some(lane as u32),
                        scale: 1,
                        offset: 0,
                    })
                }
                _ => None,
            },
        }
    }

    /// The integer `value`, an extension or an operator, from the answers `read` of its
    /// operands: `x + y`, `x - y`, `x * c`, `x << c` and `x | c` where `c` lies below every set bit
    /// `x` can have.
    fn affine_link(&self, value: Value, read: &[Option<Affine>]) -> Option<Affine> {
        let InstKind::BinOp { op, .. } = &self.inst(value)?.kind else {
            return *read.first()?;
        };
        let (left, right) = (*read.first()?, *read.get(1)?);
        let constant =
            |side: Option<Affine>| side.filter(|side| side.scale == 0).map(|side| side.offset);
        match op {
            BinOp::Add => left?.add(right?),
            BinOp::Sub => left?.add(right?.times(-1)?),
            BinOp::Mul => match (constant(left), constant(right)) {
                (_, Some(factor)) => left?.times(factor),
                (Some(factor), _) => right?.times(factor),
                _ => None,
            },
            BinOp::Shl => {
                let shift = u32::try_from(constant(right)?).ok()?;
                left?.times(1i128.checked_shl(shift)?)
            }
            BinOp::Or => {
                let (x, c) = match (constant(left), constant(right)) {
                    (_, Some(c)) => (left?, c),
                    (Some(c), _) => (right?, c),
                    _ => return None,
                };
                let zeros = |v: i128| if v == 0 { 127 } else { v.trailing_zeros() };
                let low = zeros(x.scale).min(zeros(x.offset));
                (c >= 0 && low < 127 && c < (1i128 << low))
                    .then(|| x.add(Affine::constant(c)))
                    .flatten()
            }
            _ => None,
        }
    }
}

/// Whether a call to `callee` may write memory through a pointer it receives.
fn writes_through(callee: &Callee) -> bool {
    match callee {
        Callee::Air { op, .. } => !matches!(
            op,
            AirIntrinsic::Math(_)
                | AirIntrinsic::Convert(_)
                | AirIntrinsic::Pack(_)
                | AirIntrinsic::Interleave(_)
                | AirIntrinsic::Derivative(_)
                | AirIntrinsic::BoolReduce(_)
                | AirIntrinsic::Texture(_)
                | AirIntrinsic::Sampler(_)
                | AirIntrinsic::Sync(_)
                | AirIntrinsic::Group(_)
                | AirIntrinsic::MaskVote(_)
                | AirIntrinsic::IsUniform(_)
                | AirIntrinsic::SimdgroupSize(_)
                | AirIntrinsic::GlobalBuiltin(_)
                | AirIntrinsic::WorkItem(_)
                | AirIntrinsic::FunctionConstant(_)
                | AirIntrinsic::Fragment(_)
                | AirIntrinsic::Interpolate(_)
                | AirIntrinsic::PointerSpace(_)
                | AirIntrinsic::PatchControlPoints
        ),
        Callee::Llvm { op, .. } => matches!(
            op,
            LlvmIntrinsic::Memset { .. } | LlvmIntrinsic::Memcpy { .. } | LlvmIntrinsic::Agx(_)
        ),
        _ => true,
    }
}

/// The families a call's result adds to its arguments'.
fn callee_families(callee: &Callee) -> Families {
    use Family as F;
    let one = |family| Families::NONE.with(family);
    match callee {
        Callee::Air { op, .. } => match op {
            AirIntrinsic::Math(math) => match math.f {
                MathFn::Fma | MathFn::Mad => one(F::Fma),
                MathFn::Dot => one(F::Dot),
                MathFn::Mix => one(F::Mix),
                MathFn::FMin
                | MathFn::FMax
                | MathFn::Min
                | MathFn::Max
                | MathFn::Clamp
                | MathFn::FMin3
                | MathFn::FMax3
                | MathFn::FMedian3
                | MathFn::Saturate => one(F::MinMax),
                MathFn::Abs(_)
                | MathFn::AbsDiff(_)
                | MathFn::IMin(_)
                | MathFn::IMax(_)
                | MathFn::IClamp(_)
                | MathFn::IMin3(_)
                | MathFn::IMax3(_)
                | MathFn::IMedian3(_)
                | MathFn::MulHi(_)
                | MathFn::MadHi(_)
                | MathFn::MadSat(_)
                | MathFn::Mul24(_)
                | MathFn::Mad24(_)
                | MathFn::AddSat(_)
                | MathFn::SubSat(_)
                | MathFn::HAdd(_)
                | MathFn::RHAdd(_)
                | MathFn::ExtractBits(_)
                | MathFn::InsertBits(_)
                | MathFn::Popcount
                | MathFn::ReverseBits
                | MathFn::Bswap
                | MathFn::Rotate
                | MathFn::Clz { .. }
                | MathFn::Ctz { .. } => Families::NONE,
                _ => one(F::Function),
            },
            AirIntrinsic::Convert(convert) => {
                if convert.dst_kind == NumKind::Float || convert.src_kind == NumKind::Float {
                    one(F::FloatArithmetic)
                } else {
                    Families::NONE
                }
            }
            AirIntrinsic::Pack(_) => one(F::Pack),
            AirIntrinsic::Interleave(_) => Families::NONE,
            AirIntrinsic::Texture(_) | AirIntrinsic::Sampler(_) => one(F::Texture),
            AirIntrinsic::Derivative(_)
            | AirIntrinsic::Group(_)
            | AirIntrinsic::IsUniform(_)
            | AirIntrinsic::SimdgroupSize(_)
            | AirIntrinsic::SimdMatrix(_)
            | AirIntrinsic::GlobalBuiltin(_)
            | AirIntrinsic::Fragment(Fragment::IsHelperThread) => one(F::Group),
            AirIntrinsic::Interpolate(_) => one(F::StageInput),
            AirIntrinsic::BoolReduce(_)
            | AirIntrinsic::MaskVote(_)
            | AirIntrinsic::FunctionConstant(_)
            | AirIntrinsic::WorkItem(_)
            | AirIntrinsic::PointerSpace(_)
            | AirIntrinsic::PatchControlPoints => Families::NONE,
            _ => one(F::Unknown),
        },
        Callee::Llvm { op, .. } => match op {
            LlvmIntrinsic::Float { op, .. } => match op {
                LlvmFloatOp::FMulAdd | LlvmFloatOp::Fma => one(F::Fma),
                LlvmFloatOp::MinNum | LlvmFloatOp::MaxNum => one(F::MinMax),
                LlvmFloatOp::FAbs | LlvmFloatOp::CopySign => one(F::FloatArithmetic),
                LlvmFloatOp::Exp2
                | LlvmFloatOp::Log2
                | LlvmFloatOp::Sqrt
                | LlvmFloatOp::Floor
                | LlvmFloatOp::Ceil
                | LlvmFloatOp::Trunc
                | LlvmFloatOp::Round
                | LlvmFloatOp::Rint
                | LlvmFloatOp::Exp
                | LlvmFloatOp::Log => one(F::Function),
            },
            LlvmIntrinsic::Int { .. }
            | LlvmIntrinsic::NarrowInt { .. }
            | LlvmIntrinsic::Overflowing { .. }
            | LlvmIntrinsic::Abs { .. }
            | LlvmIntrinsic::Cttz { .. }
            | LlvmIntrinsic::Ctlz { .. } => Families::NONE,
            _ => one(F::Unknown),
        },
        _ => one(F::Unknown),
    }
}

/// The shape of a word of four bytes.
fn shape(bytes: [ByteKind; 4]) -> WordShape {
    use ByteKind as K;
    if bytes == [K::Float(0), K::Float(1), K::Float(2), K::Float(3)] {
        return WordShape::Float;
    }
    let half = |low: ByteKind, high: ByteKind| low == K::Half(0) && high == K::Half(1);
    let (low, high) = (half(bytes[0], bytes[1]), half(bytes[2], bytes[3]));
    if low || high {
        WordShape::Halves { low, high }
    } else {
        WordShape::Opaque
    }
}

/// The looser of two words' shapes.
fn join_shape(left: WordShape, right: WordShape) -> WordShape {
    match (left, right) {
        (a, b) if a == b => a,
        (
            WordShape::Halves { low, high },
            WordShape::Halves {
                low: other_low,
                high: other_high,
            },
        ) if (low && other_low) || (high && other_high) => WordShape::Halves {
            low: low && other_low,
            high: high && other_high,
        },
        _ => WordShape::Opaque,
    }
}

impl AirInterface {
    /// What the entry's stores show of each word of `case`'s output ([`output_words`]).
    pub fn output_words(&self, case: &AuthoredCase) -> OutputWords {
        output_words(case, self)
    }
}

/// The words of `case`'s output as its declared format alone shows them
/// ([`ObservationLanes::of`]): every note reaches them.
pub fn output_words_by_format(case: &AuthoredCase) -> OutputWords {
    let shape = match ObservationLanes::of(case) {
        ObservationLanes::Float(FloatLane::Float) => WordShape::Float,
        ObservationLanes::Float(FloatLane::Half) => WordShape::Halves {
            low: true,
            high: true,
        },
        ObservationLanes::Integer | ObservationLanes::Untyped => WordShape::Opaque,
    };
    OutputWords::uniform(WordFacts::unknown(shape))
}

/// What `interface`'s entry shows of each word of `case`'s output (the module documentation). An
/// output that is neither a buffer argument's range nor a render target the entry returns a colour
/// for takes its lanes from its declared format ([`ObservationLanes::of`]) and is fed by anything.
pub fn output_words(case: &AuthoredCase, interface: &AirInterface) -> OutputWords {
    let typed = || output_words_by_format(case);
    if let OutputSelection::RenderTarget { index, .. } = case.output {
        return render_target_words(case, interface, index).unwrap_or_else(typed);
    }
    let OutputSelection::Buffer {
        binding, offset, ..
    } = case.output
    else {
        return typed();
    };
    let (Some(stores), Some(param)) = (
        interface.stores.as_ref(),
        interface.params.iter().find(|param| {
            !param.table
                && matches!(param.binding.role, ParamRole::Buffer(_))
                && param.slots() == Some((binding, 1))
        }),
    ) else {
        return typed();
    };
    let kernel = matches!(interface.stage, AbiStage::Kernel { .. });
    let Some(writes) = stores.buffers.get(&param.binding.param) else {
        return OutputWords::uniform(if stores.unrooted_device_write {
            WordFacts::unknown(WordShape::Opaque)
        } else {
            WordFacts::UNWRITTEN
        });
    };
    if kernel && !writes.opaque && !stores.unrooted_device_write {
        if let Some(words) = placed_words(case, writes, offset) {
            return words;
        }
    }
    let mut joined = None;
    let mut fed = Families::NONE;
    for store in &writes.stores {
        let store_shape = if store.word_aligned && store.bytes.len() % 4 == 0 {
            store
                .bytes
                .chunks(4)
                .map(|word| shape([word[0].kind, word[1].kind, word[2].kind, word[3].kind]))
                .reduce(join_shape)
                .unwrap_or(WordShape::Opaque)
        } else {
            WordShape::Opaque
        };
        joined = Some(joined.map_or(store_shape, |held| join_shape(held, store_shape)));
        fed = fed.union(Scan::fed(&store.bytes));
    }
    if writes.opaque || stores.unrooted_device_write {
        fed = fed.with(Family::Unknown);
    }
    OutputWords::uniform(WordFacts {
        shape: joined.unwrap_or(WordShape::Opaque),
        fed_by: fed,
    })
}

/// The words of render target `index` of a fragment case (the module documentation): each channel
/// of a texel is fed by the lane of the colour the entry returns for the target that it holds (by
/// every lane where the colour has fewer lanes than the format channels), and by the entry's other
/// outputs bar other targets' colours. `None` where the entry is no fragment function, returns no
/// live colour for the target, writes an imageblock, or the scan does not follow its returned
/// value; and for a format whose channels are not equal runs of bytes in order.
fn render_target_words(
    case: &AuthoredCase,
    interface: &AirInterface,
    index: u32,
) -> Option<OutputWords> {
    if !matches!(interface.stage, AbiStage::Fragment { .. }) {
        return None;
    }
    let returned = &interface.stores.as_ref()?.returned;
    let format = case
        .render_targets
        .iter()
        .find(|target| target.index == index)?
        .format;
    let mut color = None;
    let mut beside = Families::NONE;
    for output in interface.outputs.iter().filter(|output| output.live) {
        let lanes = returned.get(&output.binding.field)?;
        match &output.binding.role {
            OutputRole::RenderTarget {
                attachment,
                index: source,
                ..
            } if super::interface::constant_int(*attachment) == Some(index) => {
                if *source == 0 {
                    color = Some(lanes);
                } else {
                    beside = beside.union(union(lanes));
                }
            }
            OutputRole::RenderTarget { attachment, .. } => {
                super::interface::constant_int(*attachment)?;
            }
            OutputRole::ImageblockData(_) => return None,
            _ => beside = beside.union(union(lanes)),
        }
    }
    let color = color?;
    let channels = color_channels(format)?;
    let texel = format.bytes_per_pixel();
    let width = texel / channels;
    let channel = |at: usize| {
        color
            .get(at)
            .copied()
            .unwrap_or_else(|| union(color))
            .union(beside)
    };
    // A word holds the bytes `4w .. 4w + 4` of the output, texels laid end to end: the facts
    // repeat every texel, or every word where a texel is smaller than a word.
    let period = texel.max(4) / 4;
    let shape = output_words_by_format(case).word(0).shape;
    let words = (0..period)
        .map(|word| WordFacts {
            shape,
            fed_by: (4 * word..4 * word + 4)
                .map(|byte| channel(byte % texel / width))
                .fold(Families::NONE, Families::union),
        })
        .collect();
    Some(OutputWords {
        words,
        written_words: None,
    })
}

/// The union of `lanes`.
fn union(lanes: &[Families]) -> Families {
    lanes
        .iter()
        .fold(Families::NONE, |all, lane| all.union(*lane))
}

/// How many channels a texel of `format` holds, each an equal run of its bytes in channel order;
/// `None` for a format a render target cannot have or whose channels are packed otherwise.
fn color_channels(format: TextureFormat) -> Option<usize> {
    use TextureFormat as F;
    match format {
        F::R8Unorm | F::R16Float | F::R16Uint | F::R32Uint | F::R32Sint | F::R32Float => Some(1),
        F::Rg16Float | F::Rg32Float => Some(2),
        F::Rgba8Unorm
        | F::Rgba8Uint
        | F::Rgba8Sint
        | F::Rgba16Float
        | F::Rgba16Uint
        | F::Rgba16Sint
        | F::Rgba32Uint
        | F::Rgba32Sint
        | F::Rgba32Float => Some(4),
        _ => None,
    }
}

/// The words of a kernel's output buffer whose every store is placed in its own thread's bytes
/// (the module documentation), from the output's byte `offset`; `None` where a store is not.
fn placed_words(case: &AuthoredCase, writes: &BufferWrites, offset: u64) -> Option<OutputWords> {
    let mut places = writes.stores.iter().map(|store| store.place);
    let first = places.next()??;
    let period = first.period;
    if period % 4 != 0 || offset % 4 != 0 || period / 4 > LARGEST_VALUE {
        return None;
    }
    for store in &writes.stores {
        let place = store.place?;
        if place.axis != first.axis
            || place.period != period
            || place.offset + store.bytes.len() as u64 > period
        {
            return None;
        }
    }
    let grid = case.dispatch.as_ref()?.grid;
    if (0..3).any(|axis| axis != first.axis as usize && grid[axis] != 1) {
        return None;
    }
    let mut bytes: Vec<Option<ByteFact>> = vec![None; period as usize];
    for store in &writes.stores {
        let start = store.place?.offset as usize;
        for (at, byte) in store.bytes.iter().enumerate() {
            let slot = bytes.get_mut(start + at)?;
            *slot = Some(slot.map_or(*byte, |held| held.join(*byte)));
        }
    }
    let words = bytes
        .chunks(4)
        .map(|word| {
            if word.iter().all(Option::is_none) {
                return WordFacts::UNWRITTEN;
            }
            let kind = |at: usize| word[at].map_or(ByteKind::Other, |byte| byte.kind);
            WordFacts {
                shape: shape([kind(0), kind(1), kind(2), kind(3)]),
                fed_by: word
                    .iter()
                    .flatten()
                    .fold(Families::NONE, |fed, byte| fed.union(byte.fed)),
            }
        })
        .collect::<Vec<_>>();
    let count = words.len();
    let skip = (offset / 4) as usize % count;
    let rotated = words[skip..]
        .iter()
        .chain(&words[..skip])
        .copied()
        .collect();
    let threads = u64::from(grid[first.axis as usize]);
    let written = (threads * period).saturating_sub(offset).div_ceil(4);
    Some(OutputWords {
        words: rotated,
        written_words: Some(written),
    })
}

#[cfg(test)]
mod tests;
