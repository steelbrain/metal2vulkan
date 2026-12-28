//! A branch's short arms, which Metal's backend speculates.
//!
//! Metal's backend runs a branch's arms of plain computation in every lane that reaches the
//! branch, and picks each result the arms join with by the branch's condition (if-conversion).
//! A group operation in such an arm then runs in every lane of the branch's block: Metal's
//! `quad_broadcast_first` in `if (t % 3 != 0) r = quad_broadcast_first(10 t + 1);` answers with
//! the quad's lane 0 whether it takes the arm or not, where the AIR's branch would give the quad's
//! first lane that takes it.
//!
//! **What Metal does** (the Apple M3 Max, macOS 27.0.1, runtime-compiled MSL 64-thread kernels
//! whose arms the condition `t % 3 != 0` takes, read in their AIR (`xcrun metal -S -emit-llvm`)):
//! - **The operations.** An arm holding a quad shuffle, broadcast, vote (`all`, `any`,
//!   `ballot`, `is_first`, `active_threads_mask`) or `quad_broadcast_first`, a simdgroup shuffle
//!   (not `simd_broadcast`) or `simd_is_first` is speculated: each answers over the lanes of the
//!   branch's block. One holding a quad reduction or scan, `simd_broadcast`,
//!   `simd_broadcast_first`, a simdgroup reduction, scan or vote other than `is_first` is not, and
//!   the arm's other operations then keep the arm's lanes too (all 52 measured, each beside a
//!   `quad_broadcast_first`).
//! - **The rest of the arm.** Integer and float arithmetic (a division too), conversions,
//!   `freeze`, `select`, `sqrt`, and a load through a `constant` reference parameter are
//!   speculated; a device, threadgroup or texture read, an atomic, a store, a loop, or a second
//!   exit are not. A store that repeats the branch's block's last store to the same pointer is
//!   speculated as a store of the chosen value (`out[t] = 7777; if (c) out[t] = ...;`); a store
//!   to another pointer is not.
//! - **The size.** One arm (a triangle): speculated up to 25 instructions (a sunk store and the
//!   branch not counted), not from 26, for arms of 32-bit integer arithmetic (chains with and
//!   without multiplications, divisions, one or two results), comparisons and selects of values,
//!   `freeze`s and up to eight quad broadcasts. An arm holding another kind is not known to follow
//!   that budget: one of quad votes, 16-bit masks, casts and selects of constants is speculated at
//!   21 instructions and not at 25 (`r = quad_is_first() | quad_active_threads_mask() << 1 |
//!   quad_all(...) << 5 | ...;`, with its `%` replaced by a mask too). Two arms (a diamond):
//!   speculated up to 25 in both together, not from 26; and where the arm the condition's true
//!   edge takes holds at most 3 instructions and no call, whenever the other arm holds at most 25
//!   (up to 28 in both measured). An arm of at most 3 instructions with a call on the false edge
//!   is not exempt (1 + 25 and 3 + 25 not speculated).
//! - **Nesting.** A short branch inside an arm is speculated first and counts with the arm it
//!   joins (`if (c) { if (d) x = ...; r = op(x); }`); a branch inside a loop is speculated alike.
//! - **One end for several branches.** `if (a) { r = op(x); if (b) r = op(r); }` leads every path to
//!   one block. Its branches are speculated from the inside out all the same, measured up to 13
//!   instructions in all.
//! - **A function at a time.** The arms are decided in the function they are written in, before a call
//!   its compiler left is inlined: an arm that calls such a function, or sets a variable one was
//!   given the address of, is not speculated. A visible function is decided by its own library's
//!   setting, whatever kernel calls it.
//! - **Without optimization.** A function `metal -O0` made (`optnone`) is decided with its variables
//!   in memory: an arm that sets one another block reads is not speculated, so nearly no `if` is. Of
//!   the choices, `c ? op(x) : y` is where its arm holds one group operation and at most 10
//!   instructions, the loads and stores of a variable of its own among them, but not at 15, nor
//!   beside another arm's operation, in or around another choice, with three variables of its own, or with a
//!   load of a variable a function was given. `-Os` changes nothing here.
//! - **An empty other arm**, as unoptimized code has it where its functions are not marked: speculated
//!   at 26 instructions, not at 29.
//! - **A loop a `break` leaves**, whose trip count its source states, is written out trip after trip
//!   (not under `-Os` or `-O0`), and some of its last trips are then speculated together.
//!
//! [`expand`] speculates each outermost branch Metal speculates whose arms hold a group operation
//! that answers differently there (the operations above): the branch becomes a jump into its arm (a
//! diamond's arms run one after the other), each value the arms join with becomes a `select` on the
//! condition, and a sunk store stores the chosen value where the arms join. Each load of the arms, a
//! `constant` reference's, then runs in lanes the program did not run it in, and is marked
//! speculative ([`InstKind::Load`]'s `speculative`): lowering contains it where the reference is
//! unbound or bound shorter than the load, as the constant-reference hoist's loads (`const_hoist`). A
//! branch whose arms hold no such operation is left as it is, as is one whose arms hold an
//! instruction no measurement covers (a vector or aggregate operation, an address computation, a math
//! function other than `sqrt`, a call outside the families above, a load other than a `constant`
//! reference's), that join with more than two values or with a pointer, that divide integers by a
//! value (speculated, a division by zero where the condition guarded it is undefined in SPIR-V), that
//! hold 22 to 25 instructions with one of a kind the budget was not measured with ([`OFF_EDGE`]), or
//! of one of the two diamond shapes no probe covers (a small arm without a call on the false edge, or
//! with one on the true edge, past 25 together), or of a form the points above leave open: those keep
//! the AIR's lanes, where Metal may speculate them; and so does a loop a `break` leaves. An entry
//! holding such a branch whose arms hold a group operation of the speculated families, or such a
//! loop, records it ([`super::Entry::unmeasured_speculation`]), and its pipeline the precision note
//! of an unmeasured speculation.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::{Cfg, LoopForest, PostDomTree};
use crate::intrinsics::{AirIntrinsic, GroupOp, GroupScope, Math, MathFn, TexOp};
use crate::ir::{AddrSpace, Arena, BinOp, BlockId, Body, Callee, Idx, Inst, InstId, InstKind};
use crate::ir::{ConstTable, FnAttrs, FuncId, Function, Param, Type, TypeId, TypeTable, Value};

use super::ends::{self, Shared};
use super::promote::has_memory;
use super::rewrite::{filled, rebuilt, scoped, unread_values, BodyEdit};

/// The most instructions Metal's backend speculates in a branch's arms, measured with arms of
/// 32-bit integer arithmetic, comparisons and selects of values, `freeze`s and quad broadcasts.
const BUDGET: usize = 25;

/// The most instructions Metal was measured to speculate in arms holding another kind (a vote, a
/// cast, a 16-bit operation, a select of a constant): 21 speculated, 25 of the same kinds not. Such
/// an arm of 22 to [`BUDGET`] instructions is unknown.
const OFF_EDGE: usize = 21;

/// The most instructions of a diamond's arm on the condition's true edge, without a call, that
/// Metal speculates beside a whole budget in the other arm.
const SMALL: usize = 3;

/// The most instructions Metal speculates in an arm beside an empty one, which its compiler removes
/// where it optimizes, and the fewest it was measured not to.
const BESIDE_NOTHING: usize = 26;
const NOT_BESIDE_NOTHING: usize = 29;

/// The most instructions Metal was measured to speculate in arms that end where other paths do.
const SHARED: usize = 13;

/// The most instructions Metal was measured to speculate in an arm whose variables lie in memory, its
/// loads and stores among them; one of 15 is not.
const IN_MEMORY: usize = 10;

/// The instructions before a branch searched for the store a sunk store repeats: LLVM's
/// SimplifyCFG window (the measured store lies three back).
const LOOKBACK: usize = 9;

/// The deepest nesting of branches inside an arm the walk follows.
const DEPTH: usize = 8;

/// The most blocks one arm's walk takes.
const ARM_BLOCKS: usize = 64;

/// What Metal does with a branch's arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Speculated: the arms run in every lane of the branch's block.
    Speculated,
    /// Kept: a measured reason keeps the branch.
    Kept,
    /// No measurement covers the arms.
    Unknown,
}

/// What an arm holds.
#[derive(Clone, Copy, Debug, Default)]
struct Content {
    /// The instructions Metal counts.
    cost: usize,
    /// The group operations that answer over the branch's block's lanes when speculated.
    groups: usize,
    /// The variables in memory it sets, in a function that is not optimized.
    sets: usize,
    /// Something Metal never speculates.
    blocker: bool,
    /// Something no measurement covers.
    unmeasured: bool,
    /// A call.
    calls: bool,
    /// An instruction of a kind the budget was not measured with ([`OFF_EDGE`]).
    off_edge: bool,
    /// A branch whose arms end where other paths do ([`SHARED`]).
    shared: bool,
}

impl Content {
    fn add(&mut self, o: Content) {
        self.cost = self.cost.saturating_add(o.cost);
        self.groups = self.groups.saturating_add(o.groups);
        self.sets = self.sets.saturating_add(o.sets);
        self.blocker |= o.blocker;
        self.unmeasured |= o.unmeasured;
        self.calls |= o.calls;
        self.off_edge |= o.off_edge;
        self.shared |= o.shared;
    }
}

/// One arm: the blocks from `first` to `last`, entered from the branch's block alone.
#[derive(Clone, Debug)]
struct Arm {
    first: BlockId,
    last: BlockId,
    /// The arm the condition's true edge takes.
    on_true: bool,
    blocks: Vec<BlockId>,
    content: Content,
    /// The branches nested in the arm.
    inner: Vec<Fold>,
}

/// A branch whose arms rejoin at `join`: one arm (a triangle) or two (a diamond).
#[derive(Clone, Debug)]
struct Fold {
    head: BlockId,
    cond: Value,
    arms: Vec<Arm>,
    join: BlockId,
    /// A sunk store: the branch's block's store and the arm's store to the same pointer.
    sunk: Option<(InstId, InstId)>,
    content: Content,
    decision: Decision,
}

/// The function a body is of.
#[derive(Clone, Copy)]
pub(super) struct Of<'a> {
    pub param_tys: &'a [TypeId],
    pub params: &'a [Param],
    /// Its attributes; none where what it called is inlined into it.
    pub attrs: Option<&'a FnAttrs>,
    /// The functions of its module.
    pub funcs: &'a Arena<FuncId, Function>,
}

/// The variables of a body that lie in memory.
struct Locals {
    /// By instruction, the allocation its address lies in.
    root: Vec<Option<InstId>>,
    vars: BTreeMap<InstId, Variable>,
}

/// How a body uses an allocation.
#[derive(Clone, Copy, Debug)]
struct Variable {
    /// The one block that uses it.
    only: Option<BlockId>,
    /// Whether every use is a load or a store at an offset its text states, so that a compiler reads
    /// it as a value: no function was given its address, and the run indexes nothing of it.
    value: bool,
}

impl Locals {
    fn of(body: &Body, m: &mut Meter, held: &mut usize) -> Result<Locals, Error> {
        let mut root: Vec<Option<InstId>> = filled(m, held, body.insts.len(), None)?;
        let mut vars: BTreeMap<InstId, Variable> = BTreeMap::new();
        for (b, _) in body.blocks.iter() {
            for (id, i) in body.block_insts(b) {
                m.tick(1)?;
                let of = |v: Value| match v {
                    Value::Inst(i) => root.get(i.index()).copied().flatten(),
                    _ => None,
                };
                // What the instruction's address is derived from, and what it reads, writes or steps
                // into as a value's part.
                let (derives, plain) = match &i.kind {
                    InstKind::Alloca { .. } => (Some(id), None),
                    InstKind::Gep { base, indices, .. } => {
                        let stated = indices.iter().all(|v| matches!(v, Value::Const(_)));
                        (of(*base), of(*base).filter(|_| stated))
                    }
                    InstKind::Cast { v, .. } => (of(*v), of(*v)),
                    InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } => (None, of(*ptr)),
                    _ => (None, None),
                };
                let mut stored = false;
                if let InstKind::Store { val, .. } = &i.kind {
                    stored = of(*val).is_some();
                }
                i.kind.for_each_value(|v| {
                    let Some(a) = of(v) else { return };
                    let value = plain == Some(a) && !stored;
                    let var = vars.entry(a).or_insert(Variable {
                        only: Some(b),
                        value,
                    });
                    var.only = var.only.filter(|&o| o == b);
                    var.value &= value;
                });
                if let Some(slot) = root.get_mut(id.index()) {
                    *slot = derives;
                }
            }
        }
        let bytes = vars.len() * std::mem::size_of::<(InstId, Variable)>();
        m.charge(bytes)?;
        *held += bytes;
        Ok(Locals { root, vars })
    }

    /// The variable `ptr` lies in.
    fn variable(&self, ptr: Value) -> Option<Variable> {
        let Value::Inst(i) = ptr else { return None };
        let root = self.root.get(i.index()).copied().flatten()?;
        self.vars.get(&root).copied()
    }
}

/// What the walk reads.
struct Cx<'a> {
    body: &'a Body,
    cfg: &'a Cfg<BlockId>,
    types: &'a TypeTable,
    consts: &'a ConstTable,
    /// The function.
    of: Of<'a>,
    /// Whether its compiler was told not to optimize it, so that its variables lie in memory.
    optnone: bool,
    /// Its variables in memory, where it has one.
    locals: Option<Locals>,
    /// The values nothing with an effect reads ([`unread_values`]).
    unread: &'a [bool],
    /// The blocks that end a branch whose arms end where other paths do ([`own_ends`]), and whether
    /// Metal was measured to take one of its shape.
    ends: &'a BTreeMap<BlockId, bool>,
}

impl<'a> Cx<'a> {
    fn preds(&self, b: BlockId) -> Vec<BlockId> {
        self.cfg.predecessors(b).collect()
    }

    /// The instructions of block `b` but the values nothing reads, which Metal's compiler deleted
    /// before its backend counts an arm.
    fn insts(&self, b: BlockId) -> impl Iterator<Item = &'a Inst> {
        let unread = self.unread;
        (self.body.block_insts(b))
            .filter(move |(i, _)| !unread.get(i.index()).copied().unwrap_or(false))
            .map(|(_, inst)| inst)
    }

    fn value_ty(&self, v: Value) -> Option<TypeId> {
        self.body.value_ty(self.consts, self.of.param_tys, v)
    }

    /// Whether `c` compares a value stepped by a constant with a constant, as a loop's counter is.
    fn counter(&self, c: Value) -> bool {
        let inst = |v: Value| match v {
            Value::Inst(i) => self.body.insts.get(i).map(|i| &i.kind),
            _ => None,
        };
        let stepped = |v: Value| match inst(v) {
            Some(InstKind::BinOp { a, b, .. }) => {
                matches!(b, Value::Const(_)) && matches!(inst(*a), Some(InstKind::Phi { .. }))
            }
            Some(InstKind::Phi { incoming, .. }) => {
                (incoming.iter()).any(|(v, _)| matches!(v, Value::Const(_)))
            }
            _ => false,
        };
        match inst(c) {
            Some(InstKind::ICmp { a, b, .. }) => match (a, b) {
                (v, Value::Const(_)) | (Value::Const(_), v) => stepped(*v),
                _ => false,
            },
            _ => false,
        }
    }

    fn is_pointer(&self, v: Value) -> bool {
        self.value_ty(v)
            .and_then(|t| self.types.get(t))
            .is_some_and(|t| matches!(t, Type::Ptr { .. }))
    }

    fn space(&self, v: Value) -> Option<AddrSpace> {
        match self.types.get(self.value_ty(v)?)? {
            Type::Ptr { space } => Some(*space),
            _ => None,
        }
    }

    /// Whether `v` is a 32-bit integer.
    fn word(&self, v: Value) -> bool {
        self.value_ty(v)
            .and_then(|t| self.types.get(t))
            .is_some_and(|t| *t == Type::Int(32))
    }

    /// Whether an instruction of kind `kind` is of a kind the budget was measured with: 32-bit
    /// integer arithmetic, a comparison of 32-bit integers, a select of two values that are not
    /// constants, a `freeze`, or a broadcast or shuffle of a group (`BUDGET`).
    fn on_edge(&self, kind: &InstKind) -> bool {
        match kind {
            InstKind::BinOp { a, b, .. } => self.word(*a) && self.word(*b),
            InstKind::ICmp { a, b, .. } => self.word(*a) && self.word(*b),
            InstKind::Select { t, f, .. } => {
                !matches!(t, Value::Const(_)) && !matches!(f, Value::Const(_)) && self.word(*t)
            }
            InstKind::Freeze(_) => true,
            InstKind::Call(c) => match &c.callee {
                Callee::Air {
                    op: AirIntrinsic::Group(g),
                    ..
                } => !matches!(
                    g.op,
                    GroupOp::IsFirst
                        | GroupOp::All
                        | GroupOp::Any
                        | GroupOp::Ballot
                        | GroupOp::ActiveThreadsMask
                ),
                _ => false,
            },
            _ => false,
        }
    }

    /// The content of instruction `kind` in block `b` of an arm (a store is the caller's).
    fn class(&self, kind: &InstKind, b: BlockId) -> Content {
        let c = self.cost_class(kind, b);
        Content {
            off_edge: !self.on_edge(kind),
            ..c
        }
    }

    /// [`Cx::class`] but whether its kind is on the budget's edge.
    fn cost_class(&self, kind: &InstKind, b: BlockId) -> Content {
        let plain = Content {
            cost: 1,
            ..Content::default()
        };
        let blocker = Content {
            blocker: true,
            ..plain
        };
        let unmeasured = Content {
            unmeasured: true,
            ..plain
        };
        match kind {
            // An integer division by a value the arm's condition may guard: speculated, it would
            // divide by zero in a lane that takes no arm, which SPIR-V leaves undefined, where
            // Metal's division answers (a division was measured speculated).
            InstKind::BinOp {
                op: BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem,
                b,
                ..
            } if !matches!(b, Value::Const(_)) => unmeasured,
            InstKind::BinOp { .. }
            | InstKind::FNeg { .. }
            | InstKind::Cast { .. }
            | InstKind::ICmp { .. }
            | InstKind::FCmp { .. }
            | InstKind::Select { .. }
            | InstKind::Freeze(_) => plain,
            InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => match (*ptr, self.space(*ptr)) {
                (Value::Arg(n), Some(AddrSpace::Constant))
                    if self
                        .of
                        .params
                        .get(n.index())
                        .is_some_and(|p| p.attrs.dereferenceable.is_some()) =>
                {
                    plain
                }
                (_, Some(AddrSpace::Device | AddrSpace::Threadgroup)) => blocker,
                // A variable a function was given.
                (p, Some(AddrSpace::Thread)) if self.optnone => match self.variable(p) {
                    Some(v) if !v.value => blocker,
                    _ => plain,
                },
                _ => unmeasured,
            },
            InstKind::Store { .. } if self.optnone && self.sets_value(kind, b) => {
                Content { sets: 1, ..plain }
            }
            InstKind::Load { .. }
            | InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence(_) => blocker,
            InstKind::Call(c) => {
                let call = Content {
                    calls: true,
                    ..plain
                };
                match &c.callee {
                    Callee::Air { op, .. } => match op {
                        AirIntrinsic::Group(g) => match speculated(g.scope, g.op) {
                            true => Content { groups: 1, ..call },
                            false => Content {
                                blocker: true,
                                ..call
                            },
                        },
                        // The measured calls: `sqrt` and a conversion.
                        AirIntrinsic::Math(Math {
                            f: MathFn::Sqrt, ..
                        })
                        | AirIntrinsic::Convert(_)
                            if !c.args.iter().any(|&a| self.is_pointer(a)) =>
                        {
                            call
                        }
                        AirIntrinsic::Atomic(_) => Content {
                            blocker: true,
                            ..call
                        },
                        AirIntrinsic::Texture(t) if t.op == TexOp::Read => Content {
                            blocker: true,
                            ..call
                        },
                        _ => Content {
                            unmeasured: true,
                            ..call
                        },
                    },
                    // A function its compiler left as a call.
                    Callee::Direct(f)
                        if (self.of.funcs.get(*f)).is_some_and(|f| f.attrs.noinline) =>
                    {
                        Content {
                            blocker: true,
                            ..call
                        }
                    }
                    _ => Content {
                        unmeasured: true,
                        ..call
                    },
                }
            }
            _ => unmeasured,
        }
    }

    /// The variable in memory `ptr` lies in.
    fn variable(&self, ptr: Value) -> Option<Variable> {
        self.locals.as_ref()?.variable(ptr)
    }

    /// Whether `kind`, in block `b`, stores to a variable that is a value to Metal's compiler where it
    /// decides the arms: in an unoptimized function one `b` alone uses, in another each one this
    /// translator left in memory all the same.
    fn sets_value(&self, kind: &InstKind, b: BlockId) -> bool {
        let InstKind::Store { ptr, .. } = kind else {
            return false;
        };
        self.variable(*ptr)
            .is_some_and(|v| v.value && (!self.optnone || v.only == Some(b)))
    }

    /// The content of block `b`'s instructions but its terminator, its PHIs counted as the
    /// selects they become where `joined` (a nested branch's join).
    fn block(&self, b: BlockId, joined: bool) -> Content {
        let mut c = Content::default();
        for i in self.insts(b) {
            match &i.kind {
                k if k.is_terminator() => {}
                InstKind::Phi { .. } if joined => c.cost = c.cost.saturating_add(1),
                InstKind::Phi { .. } => c.unmeasured = true,
                k => c.add(self.class(k, b)),
            }
        }
        c
    }

    /// Walk an arm from `first`, entered from `from` alone: the blocks it runs through, nested
    /// branches folded, to the first block it reaches that more than its last block enters.
    /// `None` where it is no arm (a second entry, a loop, a return or switch).
    fn walk(
        &self,
        first: BlockId,
        from: BlockId,
        depth: usize,
        m: &mut Meter,
    ) -> Result<Option<(Arm, BlockId)>, Error> {
        if self.preds(first) != [from] {
            return Ok(None);
        }
        let mut arm = Arm {
            first,
            last: first,
            on_true: false,
            blocks: Vec::new(),
            content: Content::default(),
            inner: Vec::new(),
        };
        let mut b = first;
        let mut joined = false;
        loop {
            m.tick(1)?;
            if arm.blocks.len() >= ARM_BLOCKS {
                return Ok(None);
            }
            arm.blocks.push(b);
            arm.content.add(self.block(b, joined));
            arm.last = b;
            match self.body.terminator(b).map(|t| &t.kind) {
                Some(InstKind::Br { dest, .. }) => {
                    if self.preds(*dest) == [b] && *dest != first {
                        b = *dest;
                        joined = false;
                        continue;
                    }
                    return Ok(Some((arm, *dest)));
                }
                Some(InstKind::CondBr { .. }) if depth < DEPTH => {
                    let Some(inner) = self.fold(b, depth + 1, m)? else {
                        return Ok(None);
                    };
                    for a in &inner.arms {
                        arm.blocks.extend(a.blocks.iter().copied());
                        arm.content.add(a.content);
                    }
                    let join = inner.join;
                    arm.content.shared |= inner.content.shared;
                    if arm.blocks.contains(&join) {
                        return Ok(None);
                    }
                    arm.inner.push(inner);
                    b = join;
                    joined = true;
                }
                _ => return Ok(None),
            }
        }
    }

    /// The branch ending block `head` as Metal's backend folds it, when its arms rejoin.
    fn fold(&self, head: BlockId, depth: usize, m: &mut Meter) -> Result<Option<Fold>, Error> {
        let Some(InstKind::CondBr { c, t, f, .. }) = self.body.terminator(head).map(|i| &i.kind)
        else {
            return Ok(None);
        };
        let (c, t, f) = (*c, *t, *f);
        if t == f || t == head || f == head {
            return Ok(None);
        }
        let wt = self.walk(t, head, depth, m)?;
        let wf = self.walk(f, head, depth, m)?;
        let joins = |j: BlockId, a: BlockId, b: BlockId| {
            let mut p = self.preds(j);
            p.sort();
            let mut want = vec![a, b];
            want.sort();
            p == want
        };
        let (arms, join) = match (wt, wf) {
            (Some((mut a, exit)), _) if exit == f && joins(f, head, a.last) => {
                a.on_true = true;
                (vec![a], f)
            }
            (_, Some((a, exit))) if exit == t && joins(t, head, a.last) => (vec![a], t),
            (Some((mut a, ea)), Some((b, eb))) if ea == eb && joins(ea, a.last, b.last) => {
                a.on_true = true;
                (vec![a, b], ea)
            }
            _ => return Ok(None),
        };
        let mut content = Content::default();
        let mut sunk = None;
        for a in &arms {
            content.add(a.content);
        }
        if let Some(&measured) = self.ends.get(&join) {
            content.shared = true;
            content.unmeasured |= !measured;
        }
        // The values the arms join with: one or two measured, each a `select` the lowering takes
        // (a pointer's is not one).
        let joined: Vec<TypeId> = self
            .insts(join)
            .filter(|i| matches!(i.kind, InstKind::Phi { .. }))
            .map(|i| i.ty)
            .collect();
        content.unmeasured |= joined.len() > 2
            || joined
                .iter()
                .any(|&t| matches!(self.types.get(t), Some(Type::Ptr { .. })));
        // A store in the arms: speculated only as one arm's single store repeating the branch's
        // block's last store to its pointer.
        let stores: Vec<(InstId, BlockId)> = arms
            .iter()
            .flat_map(|a| a.blocks.iter().copied())
            .flat_map(|b| {
                self.body
                    .block_insts(b)
                    .filter(move |(_, i)| {
                        matches!(i.kind, InstKind::Store { .. })
                            && !(self.optnone && self.sets_value(&i.kind, b))
                    })
                    .map(move |(id, _)| (id, b))
            })
            .collect();
        match (&arms[..], &stores[..]) {
            (_, []) => {}
            ([a], [(s, b)]) if !self.optnone && a.blocks.len() == 1 && *b == a.first => {
                match self.repeated(head, *s) {
                    // Not counted, and no blocker. The branch's block's store moves to where the
                    // arms join: a read after it in that block would read past it (unmeasured).
                    Some(h) => {
                        sunk = Some((h, *s));
                        content.blocker = self.blocked_but(a.first, *s);
                        content.cost = content.cost.saturating_sub(1);
                        content.unmeasured |= self.read_after(head, h);
                    }
                    None => self.stored(&arms, &mut content),
                }
            }
            _ => self.stored(&arms, &mut content),
        }
        let decision = match self.optnone {
            true => decide_in_memory(&arms, content),
            false => decide(&arms, content),
        };
        Ok(Some(Fold {
            head,
            cond: c,
            arms,
            join,
            sunk,
            content,
            decision,
        }))
    }

    /// The two ways into the block where the arms of the branch ending `head` end, where other paths
    /// enter it too, and how many arms there are.
    fn shared(&self, head: BlockId, m: &mut Meter) -> Result<Option<(Shared, usize)>, Error> {
        let Some(&InstKind::CondBr { t, f, .. }) = self.body.terminator(head).map(|i| &i.kind)
        else {
            return Ok(None);
        };
        if t == f || t == head || f == head {
            return Ok(None);
        }
        let wt = self.walk(t, head, 0, m)?.map(|(a, exit)| (a.last, exit));
        let wf = self.walk(f, head, 0, m)?.map(|(a, exit)| (a.last, exit));
        let (from, join, arms) = match (wt, wf) {
            (Some((last, exit)), _) if exit == f => ([head, last], f, 1),
            (_, Some((last, exit))) if exit == t => ([head, last], t, 1),
            (Some((a, ea)), Some((b, eb))) if ea == eb => ([a, b], ea, 2),
            _ => return Ok(None),
        };
        let others = self.preds(join).len() > 2;
        Ok(others.then_some((Shared { from, join }, arms)))
    }

    /// What the stores of `arms`, none of which is sunk, make of `content`: a reason to keep the
    /// arms, or no measured one where each sets a variable Metal's compiler may read as a value.
    fn stored(&self, arms: &[Arm], content: &mut Content) {
        let blocks = || arms.iter().flat_map(|a| a.blocks.iter().copied());
        let kept = |b: BlockId, k: &InstKind| self.class(k, b).blocker && !self.sets_value(k, b);
        content.blocker = blocks().any(|b| {
            let mut insts = self.insts(b).filter(|i| !i.kind.is_terminator());
            insts.any(|i| kept(b, &i.kind))
        });
        content.unmeasured |= !content.blocker;
    }

    /// Whether block `b` holds a blocker other than its store `store`.
    fn blocked_but(&self, b: BlockId, store: InstId) -> bool {
        self.body
            .block_insts(b)
            .filter(|&(id, i)| id != store && !i.kind.is_terminator())
            .any(|(_, i)| self.class(&i.kind, b).blocker)
    }

    /// Whether an instruction of block `head` after `store` but its terminator reads memory.
    fn read_after(&self, head: BlockId, store: InstId) -> bool {
        self.body
            .block_insts(head)
            .skip_while(|&(id, _)| id != store)
            .skip(1)
            .filter(|(_, i)| !i.kind.is_terminator())
            .any(|(_, i)| match &i.kind {
                InstKind::Load { .. } => true,
                InstKind::Call(_) => {
                    let c = self.class(&i.kind, head);
                    c.unmeasured || c.blocker
                }
                _ => false,
            })
    }

    /// The store of block `head` that arm store `store` repeats: the last instruction before the
    /// branch that writes memory, within [`LOOKBACK`], a plain store of the same type to the same
    /// pointer.
    fn repeated(&self, head: BlockId, store: InstId) -> Option<InstId> {
        let InstKind::Store {
            val,
            ptr,
            volatile: false,
            atomic: None,
            ..
        } = self.body.insts.get(store)?.kind
        else {
            return None;
        };
        let ty = self.value_ty(val);
        let insts: Vec<(InstId, &InstKind)> = self
            .body
            .block_insts(head)
            .map(|(id, i)| (id, &i.kind))
            .collect();
        for &(id, kind) in insts.iter().rev().take(LOOKBACK) {
            match kind {
                InstKind::Store {
                    val: v,
                    ptr: p,
                    volatile: false,
                    atomic: None,
                    ..
                } => return (*p == ptr && self.value_ty(*v) == ty).then_some(id),
                k if writes(k) => return None,
                _ => {}
            }
        }
        None
    }
}

/// Whether `kind` may write memory.
fn writes(kind: &InstKind) -> bool {
    match kind {
        InstKind::Store { .. }
        | InstKind::AtomicRmw { .. }
        | InstKind::CmpXchg { .. }
        | InstKind::Fence(_) => true,
        InstKind::Call(c) => match &c.callee {
            Callee::Air { op, .. } => match op {
                AirIntrinsic::Math(_) | AirIntrinsic::Convert(_) | AirIntrinsic::Group(_) => false,
                AirIntrinsic::Texture(t) => !matches!(
                    t.op,
                    TexOp::Read
                        | TexOp::Sample { .. }
                        | TexOp::SampleGrad { .. }
                        | TexOp::Gather { .. }
                ),
                _ => true,
            },
            _ => true,
        },
        _ => false,
    }
}

/// Whether Metal's backend speculates an arm holding group operation `op` of `scope` (the
/// module docs).
fn speculated(scope: GroupScope, op: GroupOp) -> bool {
    use GroupOp as G;
    match op {
        G::Shuffle
        | G::ShuffleUp
        | G::ShuffleDown
        | G::ShuffleXor
        | G::ShuffleRotateDown
        | G::ShuffleRotateUp
        | G::ShuffleAndFillUp
        | G::ShuffleAndFillDown
        | G::IsFirst => true,
        G::Broadcast | G::BroadcastFirst | G::All | G::Any | G::Ballot | G::ActiveThreadsMask => {
            scope == GroupScope::Quad
        }
        G::Sum
        | G::Min
        | G::Max
        | G::And
        | G::Or
        | G::Xor
        | G::Product
        | G::PrefixExclusiveSum
        | G::PrefixInclusiveSum
        | G::PrefixExclusiveProduct
        | G::PrefixInclusiveProduct => false,
    }
}

/// What Metal does with arms `arms` of content `content` (the module docs).
fn decide(arms: &[Arm], content: Content) -> Decision {
    let inner = arms.iter().flat_map(|a| a.inner.iter());
    let mut unknown = false;
    for i in inner {
        match i.decision {
            Decision::Speculated => {}
            Decision::Kept => return Decision::Kept,
            Decision::Unknown => unknown = true,
        }
    }
    if content.blocker {
        return Decision::Kept;
    }
    if unknown || content.unmeasured {
        return Decision::Unknown;
    }
    let within = |n: usize| n <= BUDGET;
    // Within the budget, an arm of a kind it was not measured with is known speculated only up to
    // `OFF_EDGE`, and arms that end where other paths do up to `SHARED`.
    let known = (!content.off_edge || content.cost <= OFF_EDGE)
        && (!content.shared || content.cost <= SHARED);
    let measured = match known {
        true => Decision::Speculated,
        false => Decision::Unknown,
    };
    match arms {
        [_] => match within(content.cost) {
            true => measured,
            false => Decision::Kept,
        },
        [a, b] => {
            let (t, f) = match a.on_true {
                true => (a.content, b.content),
                false => (b.content, a.content),
            };
            let small = |c: Content| c.cost <= SMALL;
            if within(content.cost)
                || (small(t) && !t.calls && within(f.cost))
                || (f.cost == 0 && t.cost <= BESIDE_NOTHING)
            {
                measured
            } else if (small(f) && !f.calls && within(t.cost))
                || (small(t) && t.calls && within(f.cost))
                || (f.cost == 0 && t.cost < NOT_BESIDE_NOTHING)
            {
                Decision::Unknown
            } else {
                Decision::Kept
            }
        }
        _ => Decision::Unknown,
    }
}

/// What Metal does with arms `arms` of content `content` in a function its compiler was told not to
/// optimize (the module docs): the measured forms alone, whatever else one holds kept.
fn decide_in_memory(arms: &[Arm], content: Content) -> Decision {
    let both = arms.iter().filter(|a| a.content.groups > 0).count() > 1;
    let nested = arms.iter().any(|a| !a.inner.is_empty());
    let more = content.groups > 1 || content.sets > 2 || content.cost > 14;
    if content.blocker || both || nested || more {
        return Decision::Kept;
    }
    let alone = arms.iter().filter(|a| a.content.cost > 0).count() <= 1;
    match alone && !content.unmeasured && content.sets <= 1 && content.cost <= IN_MEMORY {
        true => Decision::Speculated,
        false => Decision::Unknown,
    }
}

/// Record in `edit` the speculation of `fold` and of the branches nested in its arms.
fn flatten(
    body: &Body,
    fold: &Fold,
    edit: &mut BodyEdit,
    value_ty: &dyn Fn(Value) -> Option<TypeId>,
) {
    let c = fold.cond;
    let term = |b: BlockId| body.blocks.get(b).and_then(|k| k.last());
    let Some(head_term) = term(fold.head) else {
        return;
    };
    // Each load of the arms runs in every lane of the branch's block.
    for a in &fold.arms {
        for &b in &a.blocks {
            for (id, i) in body.block_insts(b) {
                if !matches!(i.kind, InstKind::Load { .. }) {
                    continue;
                }
                let mut kind = i.kind.clone();
                if let InstKind::Load { speculative, .. } = &mut kind {
                    *speculative = true;
                }
                edit.rewrite.insert(id, kind);
            }
        }
    }
    match &fold.arms[..] {
        [a] => {
            edit.rewrite.insert(
                head_term,
                InstKind::Br {
                    dest: a.first,
                    hints: None,
                },
            );
        }
        [a, b] => {
            edit.rewrite.insert(
                head_term,
                InstKind::Br {
                    dest: a.first,
                    hints: None,
                },
            );
            if let Some(last) = term(a.last) {
                edit.rewrite.insert(
                    last,
                    InstKind::Br {
                        dest: b.first,
                        hints: None,
                    },
                );
            }
        }
        _ => return,
    }
    // Each value the arms join with: the true edge's value where the condition holds.
    for (id, i) in body.block_insts(fold.join) {
        let InstKind::Phi { incoming, fmf } = &i.kind else {
            continue;
        };
        let from = |b: BlockId| incoming.iter().find(|&&(_, p)| p == b).map(|&(v, _)| v);
        let (on_true, on_false) = match &fold.arms[..] {
            [a] => match a.on_true {
                true => (from(a.last), from(fold.head)),
                false => (from(fold.head), from(a.last)),
            },
            [a, b] => match a.on_true {
                true => (from(a.last), from(b.last)),
                false => (from(b.last), from(a.last)),
            },
            _ => (None, None),
        };
        if let (Some(t), Some(f)) = (on_true, on_false) {
            edit.rewrite
                .insert(id, InstKind::Select { c, t, f, fmf: *fmf });
        }
    }
    // A sunk store: the arm's store becomes the chosen value, which the branch's block's store,
    // moved to where the arms join, stores.
    if let (Some((h, s)), [a]) = (fold.sunk, &fold.arms[..]) {
        if let (
            Some(InstKind::Store {
                val: v0,
                ptr,
                align,
                ..
            }),
            Some(InstKind::Store { val: v1, .. }),
        ) = (
            body.insts.get(h).map(|i| &i.kind),
            body.insts.get(s).map(|i| &i.kind),
        ) {
            let (t, f) = match a.on_true {
                true => (*v1, *v0),
                false => (*v0, *v1),
            };
            if let Some(ty) = value_ty(*v0) {
                edit.rewrite.insert(s, InstKind::select(c, t, f));
                edit.retype.insert(s, ty);
                edit.rewrite
                    .insert(h, InstKind::store(Value::Inst(s), *ptr, *align));
                edit.moved.insert(h, fold.join);
            }
        }
    }
    for a in &fold.arms {
        for inner in &a.inner {
            flatten(body, inner, edit, value_ty);
        }
    }
}

/// `body` with an end of its own for each branch whose arms end where other paths do, the branches
/// inside its arms first, and those ends, each with whether Metal was measured to speculate arms of
/// its shape: one arm, that ends at no loop's start. `None` where no branch is so.
fn own_ends(
    body: &Body,
    unread: &[bool],
    (types, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
) -> Result<Option<(Body, BTreeMap<BlockId, bool>)>, Error> {
    let mut ends = BTreeMap::new();
    let mut next: Option<Body> = None;
    let mut heads = Vec::new();
    // A branch in an arm is seen in one round, the branch around it in the next.
    for round in 0..=DEPTH {
        let body = next.as_ref().unwrap_or(body);
        let found = scoped(m, |m, held| {
            let cfg = Cfg::build(body, m)?;
            *held += cfg.ledger_bytes();
            let cx = Cx {
                body,
                cfg: &cfg,
                types,
                consts,
                of,
                optnone: false,
                locals: None,
                unread,
                ends: &ends,
            };
            let mut found = Vec::new();
            for (b, _) in body.blocks.iter() {
                m.tick(1)?;
                found.extend(cx.shared(b, m)?);
            }
            if round == 0 && !found.is_empty() {
                let forest = LoopForest::compute(&cfg, m)?;
                heads.extend(forest.loops().map(|l| forest.header(l)));
                m.release(forest.ledger_bytes());
            }
            Ok(found)
        })?;
        if found.is_empty() {
            break;
        }
        for (n, (s, arms)) in found.iter().enumerate() {
            let measured = *arms == 1 && round < DEPTH && !heads.contains(&s.join);
            ends.insert(ends::block(body, n)?, measured);
        }
        let found: Vec<Shared> = found.into_iter().map(|(s, _)| s).collect();
        let made = ends::apart(body, &found, m)?;
        if let Some(old) = next.replace(made) {
            old.release(m);
        }
    }
    Ok(next.map(|b| (b, ends)))
}

/// Whether `cx`'s body holds a loop of a trip count its source states that a branch leaves early and
/// that holds a group operation of the speculated kinds. Metal's backend writes such a loop out, trip
/// after trip, and then speculates some of the last trips for every thread that reaches them.
fn left_early(cx: &Cx<'_>, m: &mut Meter) -> Result<bool, Error> {
    let forest = LoopForest::compute(cx.cfg, m)?;
    let mut found = false;
    for l in forest.loops() {
        let (mut group, mut counted, mut left) = (false, false, false);
        for b in forest.blocks(l) {
            m.tick(1)?;
            group |= cx.insts(b).any(|i| answers(&i.kind));
            let Some(InstKind::CondBr { c, t, f, .. }) = cx.body.terminator(b).map(|i| &i.kind)
            else {
                continue;
            };
            if forest.contains(l, *t) && forest.contains(l, *f) {
                continue;
            }
            match cx.counter(*c) {
                true => counted = true,
                false => left = true,
            }
        }
        found |= group && counted && left;
    }
    m.release(forest.ledger_bytes());
    Ok(found)
}

/// The branches of `cx`'s body as Metal's backend folds them, by the block ending in each.
fn folds(cx: &Cx<'_>, m: &mut Meter) -> Result<BTreeMap<BlockId, Fold>, Error> {
    let mut out = BTreeMap::new();
    for (b, _) in cx.body.blocks.iter() {
        m.tick(1)?;
        if let Some(fold) = cx.fold(b, 0, m)? {
            out.insert(b, fold);
        }
    }
    if cx.optnone {
        kept_behind_others(cx, &mut out, m)?;
    }
    Ok(out)
}

/// Of an unoptimized function's branches in `folds`, those not every thread reaches: Metal keeps a
/// choice inside another choice's arm, and nothing measured the others.
fn kept_behind_others(
    cx: &Cx<'_>,
    folds: &mut BTreeMap<BlockId, Fold>,
    m: &mut Meter,
) -> Result<(), Error> {
    let pdom = PostDomTree::compute(cx.cfg, m)?;
    let entry = BlockId::new(0);
    let behind: Vec<(BlockId, Decision)> = (folds.iter())
        .filter(|(b, f)| f.decision == Decision::Speculated && !pdom.post_dominates(**b, entry))
        .map(|(&b, _)| {
            let holds = |o: &Fold| o.arms.iter().any(|a| a.blocks.contains(&b));
            let choice = folds.values().any(|o| !o.content.blocker && holds(o));
            let decision = match choice {
                true => Decision::Kept,
                false => Decision::Unknown,
            };
            (b, decision)
        })
        .collect();
    for (b, decision) in behind {
        if let Some(f) = folds.get_mut(&b) {
            f.decision = decision;
        }
    }
    m.release(pdom.ledger_bytes());
    Ok(())
}

/// What Metal's backend does with each branch of `body` whose arms rejoin, by the block ending
/// in it.
#[cfg(test)]
pub(super) fn decisions(
    body: &Body,
    (types, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
) -> Result<BTreeMap<BlockId, Decision>, Error> {
    let (found, _) = scoped(m, |m, held| {
        let unread = unread_values(body, m, held)?;
        analysed(body, (&unread, &BTreeMap::new()), (types, consts), of, m)
    })?;
    Ok(found.into_iter().map(|(b, f)| (b, f.decision)).collect())
}

/// The branches of `body` as Metal's backend folds them ([`folds`]), its CFG built and returned, and
/// whether a loop of it is one of [`left_early`]'s, in a function that is optimized;
/// `unread` its [`unread_values`] and `ends` its [`own_ends`].
fn analysed(
    body: &Body,
    (unread, ends): (&[bool], &BTreeMap<BlockId, bool>),
    (types, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
) -> Result<(BTreeMap<BlockId, Fold>, bool), Error> {
    scoped(m, |m, held| {
        let cfg = Cfg::build(body, m)?;
        *held += cfg.ledger_bytes();
        let locals = match has_memory(body) {
            true => Some(Locals::of(body, m, held)?),
            false => None,
        };
        let cx = Cx {
            body,
            cfg: &cfg,
            types,
            consts,
            of,
            optnone: of.attrs.is_some_and(|a| a.optnone),
            locals,
            unread,
            ends,
        };
        let early = !cx.optnone && left_early(&cx, m)?;
        Ok((folds(&cx, m)?, early))
    })
}

/// Whether an instruction of `body` is a group operation that answers over the branch's block's
/// lanes in a speculated arm.
pub(super) fn answers_by_branch(body: &Body) -> bool {
    body.insts.values().any(|inst| answers(&inst.kind))
}

/// Whether `kind` is such an operation.
fn answers(kind: &InstKind) -> bool {
    match kind.air_call() {
        Some((_, AirIntrinsic::Group(g), _)) => speculated(g.scope, g.op),
        _ => false,
    }
}

/// Speculate each outermost branch of `body` that Metal's backend speculates and whose arms hold
/// a group operation that answers over the branch's block's lanes there (the module docs), in
/// function `of`. Also whether a branch whose arms
/// hold such an operation is one no measurement decides ([`Decision::Unknown`]): it keeps the AIR's
/// lanes, where Metal's backend may speculate it.
pub(super) fn expand(
    body: Body,
    (types, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let (next, unmeasured) = expanded(&body, (types, consts), of, m)?;
    Ok(match next {
        Some(next) => {
            body.release(m);
            (next, unmeasured)
        }
        None => (body, unmeasured),
    })
}

/// [`expand`] of a body that stays: the new one where a branch is speculated.
pub(super) fn expanded(
    body: &Body,
    (types, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
) -> Result<(Option<Body>, bool), Error> {
    // Only an arm's group operation makes either answer.
    if !answers_by_branch(body) {
        return Ok((None, false));
    }
    scoped(m, |m, held| {
        let unread = unread_values(body, m, held)?;
        speculated_in(body, &unread, (types, consts), of, m, held)
    })
}

/// [`expanded`] of a body that holds such an operation, `unread` its [`unread_values`]: the new body
/// where a branch is speculated, which leaves those values out.
fn speculated_in(
    body: &Body,
    unread: &[bool],
    tables: (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(Option<Body>, bool), Error> {
    let none = BTreeMap::new();
    let (found, early) = analysed(body, (unread, &none), tables, of, m)?;
    let mut unmeasured = early || unknown(&found);
    // In an unoptimized function every path of a statement has an end of its own, or sets a variable.
    let split = match of.attrs.is_some_and(|a| a.optnone) {
        true => None,
        false => own_ends(body, unread, tables, of, m)?,
    };
    if let Some((split, ends)) = split {
        let unread = unread_values(&split, m, held)?;
        let (found, _) = analysed(&split, (&unread, &ends), tables, of, m)?;
        unmeasured |= unknown(&found);
        let folds = outermost(&found);
        let made = match folds.iter().any(|f| f.content.shared) {
            true => Some(folded(&split, &unread, &folds, tables, of, m, held)?),
            false => None,
        };
        split.release(m);
        if made.is_some() {
            return Ok((made, unmeasured));
        }
    }
    let folds = outermost(&found);
    Ok(match folds.is_empty() {
        true => (None, unmeasured),
        false => (
            Some(folded(body, unread, &folds, tables, of, m, held)?),
            unmeasured,
        ),
    })
}

/// Whether one of `found` is a branch of a group operation that no measurement decides.
fn unknown(found: &BTreeMap<BlockId, Fold>) -> bool {
    (found.values()).any(|f| f.decision == Decision::Unknown && f.content.groups > 0)
}

/// The speculated branches of `found` whose arms hold a group operation, those alone whose block no
/// other's arms hold.
fn outermost(found: &BTreeMap<BlockId, Fold>) -> Vec<&Fold> {
    let speculated =
        || (found.values()).filter(|f| f.decision == Decision::Speculated && f.content.groups > 0);
    let holds =
        |o: &Fold, f: &Fold| o.head != f.head && o.arms.iter().any(|a| a.blocks.contains(&f.head));
    speculated()
        .filter(|f| !speculated().any(|o| holds(o, f)))
        .collect()
}

/// `body` with the arms of `folds` run by every thread of their branches' blocks, and without the
/// values `unread` names: an arm's unread load would run in every lane.
fn folded(
    body: &Body,
    unread: &[bool],
    folds: &[&Fold],
    (_, consts): (&TypeTable, &ConstTable),
    of: Of<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Body, Error> {
    let value_ty = |v: Value| body.value_ty(consts, of.param_tys, v);
    let mut edit = BodyEdit::keep_all(body, m, held)?;
    edit.delete.copy_from_slice(unread);
    for f in folds {
        flatten(body, f, &mut edit, &value_ty);
    }
    rebuilt(body, &edit, &|c| c, m)
}
