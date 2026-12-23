//! Sparse conditional constant propagation.
//!
//! One standard algorithm (Wegman–Zadeck) per function: an SSA worklist and a flow worklist over
//! executable edges, a lattice per instruction, and folding by [`Folder`]. Three facts are
//! added:
//!
//! - `air.is_function_constant_defined(@g)` folds to whether `@g`'s constant was supplied, and a
//!   load from a bound (supplied) function constant folds to its value, like any load from a
//!   constant global with a known initializer.
//! - A value computed from an **unsupplied** function constant alone (with constants) is
//!   [`Lat::Fc`]: the constant is undefined, and so is every pure operation on it but these: an
//!   `and` with zero, an `or` with all ones and a `mul` by zero are that constant, a `select` on
//!   an undefined condition is its false arm, and `air.normalize_function_constant_predicate`
//!   makes it 0. An `insertelement`, `insertvalue` or `shufflevector` of one and of constants leaves
//!   only the lanes or members it fills undefined, so it is the constant with zero there
//!   ([`Folder::parts`]). A branch on an undefined condition takes its false way (its zero case or
//!   default), and a pure instruction computing one is replaced by its type's zero (a pointer is
//!   kept), so a use that survives (a store of it, a call argument, a return value) reads zero.
//!   An operation that also reads a value only the run knows, and a PHI, keep what the run
//!   computes, with that zero for the undefined operand.
//!   Plain Metal makes such a function's pipeline, and its own
//!   reads of an undefined constant vary from read to read, zero and the false way among them; its
//!   predicate gates nothing, whether negated or not (Metal probes). A global that a static
//!   initializer computed by an integer division or remainder by zero, which the IR leaves
//!   undefined, is undefined the same way ([`Undefined::Ir`]), but names no constant.
//! - A float operation a constant operand decides, whatever the run computes for the others, is
//!   that constant, as Metal's compiler decides it once the constants are bound
//!   ([`Solver::float_fold`]): an `fadd`, `fsub`, `fmul`, `fdiv` or `air.fma` with a NaN operand
//!   (every lane a NaN or `poison`) is the first such operand, as it is beside a value only the
//!   run knows and quieted where every operand is a constant, and an `fmul` under `nnan` and
//!   `nsz` with an operand every lane of which is a zero is `+0`. SCCP computes no float
//!   arithmetic: these are the answers no operand the run computes can change. Under `nnan` such a
//!   NaN makes the AIR's value `poison`, which any answer refines; the NaN is Metal's answer for
//!   a fragment's output (the Apple M3 Max, the AMD Radeon Pro 5300M and the Intel UHD Graphics
//!   630, macOS 27.0.1), where a device given the operation answers otherwise (MoltenVK 1.4.2 `0`
//!   for a quotient by a NaN, MoltenVK and RADV a NaN for an infinity or a NaN times a zero).
//! - A value may be **one of a few constants** ([`Lat::Set`], at most [`SET`]): a PHI whose every
//!   entry is a literal constant merges them as such a set (a `switch`'s cases each giving one),
//!   and so does a `select` between two constants on a condition only the run knows. A pure
//!   operation over such values folds each choice of their members and is the set of the
//!   answers; where they all agree it is that constant, so a branch on it is decided (a GL
//!   shader's bit test of the texture unit a `switch` picked, true for every unit it can pick). A
//!   PHI with an entry an instruction gives meets flat as before, and takes a set entry as
//!   overdefined: two values of a loop's counter meet as overdefined, so the deeper lattice adds
//!   no turn to a loop.
//!
//! Afterwards unreachable blocks are deleted, branches on constants become unconditional, PHIs
//! keep one entry per remaining edge, and instructions with a constant value are replaced by it.
//! A reachable branch on a literal `undef`/`poison` is refused (`CanonError::UndefCondition`).
//!
//! A PHI's value is met incrementally: each PHI keeps the meet of its entries' values over the
//! executable edges so far, and an entry's value is met into it once when its edge becomes
//! executable and once each time that value changes, so a visit reads the PHI's value instead of
//! meeting all its entries again. The lattice values only move down and the meet is
//! commutative, associative, and idempotent, so the kept meet is, at every visit, the meet a full
//! pass over the executable entries computes: the worklists see the same values in the same
//! order, and the fixed point, the folds, and the dead blocks are the same. Every meet, the
//! index, and both worklists are metered.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::budget::{vec_bytes, Meter};
use crate::error::{AbiError, CanonError, DiagName, Error, InputError, InputErrorKind};
use crate::error::{IntrinsicError, Location};
use crate::intrinsics::MathFn;
use crate::intrinsics::{AirIntrinsic, Bound, FunctionConstant, LlvmIntOp, LlvmIntrinsic, Math};
use crate::ir::{Arena, BlockId, Body, Call, Callee, Const, ConstId, ConstTable, Constant, Global};
use crate::ir::{
    ArgIdx, BinOp, FastMath, FuncId, Function, GlobalId, Idx, InstId, InstKind, Type, TypeId, Value,
};

use super::const_loads;
use super::fold::{FloatClass, Folder, Parts};
use super::rewrite::{apply, filled, invariant, scoped, BodyEdit};

/// What an undefined value is undefined by: the unsupplied function constant of this index, or
/// an operation the IR leaves undefined (a static initializer's integer division or remainder by
/// zero), which no constant names. A value undefined by both is the constant's: the lowest
/// constant orders first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Undefined {
    Constant(u32),
    Ir,
}

/// A function constant as SCCP sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FcState {
    pub index: Undefined,
    pub supplied: bool,
    /// A declared function constant (its `air.fc_initializer` global), as opposed to a global a
    /// static initializer derived from an unsupplied one, whose reads are tainted the same way but
    /// which `air.is_function_constant_defined` may not name.
    pub decl: bool,
    /// A global a static initializer left undefined in part: its other parts hold values and its
    /// undefined ones zero, so it is read as any constant global, and a read of it names `index`.
    pub partial: bool,
}

impl FcState {
    /// Whether the global has no value at all, so that every read of it is undefined.
    pub(super) fn undefined(&self) -> bool {
        !self.supplied && !self.partial
    }
}

/// The SCCP lattice: `Top`, then each constant and the undefined value (`Fc`, one more value, of
/// an unsupplied constant or of the IR), then each set of 2 to [`SET`] constants (`Set`, an
/// index into the solver's [`Sets`]), then `Bottom`. The flat meet ([`meet`]) meets two
/// different values as `Bottom`; the meet that keeps a few constants ([`union`]) meets
/// constants and sets as their union while it holds at most [`SET`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Lat {
    Top,
    Const(ConstId),
    Set(u32),
    Fc(Undefined),
    Bottom,
}

/// The most constants a [`Lat::Set`] holds. A value is one of a few constants where a PHI merges
/// a `switch`'s cases or a `select` picks between two; eight covers such a handful, keeps an
/// operation over two such values at 64 folds, and deepens the lattice by seven levels, each a
/// visit more of the few instructions such a value reaches.
const SET: usize = 8;

/// The most folds of one operation over sets: each choice of two full sets' members.
const CHOICES: usize = SET * SET;

/// Up to [`SET`] constants, ascending; the slots past `len` hold `ConstId::new(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Members {
    len: u8,
    ids: [ConstId; SET],
}

impl Members {
    const NONE: Members = Members {
        len: 0,
        ids: [ConstId::new(0); SET],
    };

    fn as_slice(&self) -> &[ConstId] {
        self.ids.get(..usize::from(self.len)).unwrap_or(&[])
    }
}

/// The sets [`Lat::Set`] names, interned in the order they are made, each charged to the ledger
/// when made.
#[derive(Default)]
struct Sets {
    list: Vec<Members>,
    index: HashMap<Members, u32>,
}

impl Sets {
    /// The constants `lat` is one of: a constant's one, a set's members, none for another value.
    fn of(&self, lat: Lat) -> Members {
        match lat {
            Lat::Const(c) => {
                let mut one = Members::NONE;
                if let Some(slot) = one.ids.first_mut() {
                    *slot = c;
                    one.len = 1;
                }
                one
            }
            Lat::Set(k) => self.list.get(k as usize).copied().unwrap_or(Members::NONE),
            _ => Members::NONE,
        }
    }

    /// The value that is one of `ids` (some, repeats allowed): a constant, the set of them, or
    /// `Bottom` past [`SET`].
    fn make(&mut self, ids: &mut [ConstId], m: &mut Meter, held: &mut usize) -> Result<Lat, Error> {
        ids.sort_unstable();
        let mut set = Members::NONE;
        let mut last = None;
        for &c in ids.iter() {
            if last == Some(c) {
                continue;
            }
            last = Some(c);
            let Some(slot) = set.ids.get_mut(usize::from(set.len)) else {
                return Ok(Lat::Bottom);
            };
            *slot = c;
            set.len += 1;
        }
        match (set.len, last) {
            (_, None) => Err(invariant("a set of no constants")),
            (1, Some(c)) => Ok(Lat::Const(c)),
            _ => {
                if let Some(&k) = self.index.get(&set) {
                    return Ok(Lat::Set(k));
                }
                let bytes = std::mem::size_of::<(Members, Members, u32)>() * 2;
                m.charge(bytes)?;
                *held = held.saturating_add(bytes);
                let k = u32::try_from(self.list.len()).map_err(|_| invariant("sets past u32"))?;
                self.list.push(set);
                self.index.insert(set, k);
                Ok(Lat::Set(k))
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: the meets this thread has made, whoever made them (the boundedness test counts
    /// the real work with it, metered or not).
    static MEETS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn meet(a: Lat, b: Lat) -> Lat {
    #[cfg(test)]
    MEETS.with(|n| n.set(n.get().saturating_add(1)));
    match (a, b) {
        (Lat::Top, x) | (x, Lat::Top) => x,
        (Lat::Fc(i), Lat::Fc(j)) => Lat::Fc(i.min(j)),
        (Lat::Const(x), Lat::Const(y)) if x == y => Lat::Const(x),
        (Lat::Set(x), Lat::Set(y)) if x == y => Lat::Set(x),
        _ => Lat::Bottom,
    }
}

/// The meet that keeps a few constants: two different constants or sets meet as the set of their
/// members while it holds at most [`SET`], everything else as [`meet`] meets it.
fn union(a: Lat, b: Lat, sets: &mut Sets, m: &mut Meter, held: &mut usize) -> Result<Lat, Error> {
    let few = |l: Lat| matches!(l, Lat::Const(_) | Lat::Set(_));
    if a == b || !few(a) || !few(b) {
        return Ok(meet(a, b));
    }
    #[cfg(test)]
    MEETS.with(|n| n.set(n.get().saturating_add(1)));
    let (x, y) = (sets.of(a), sets.of(b));
    let mut buf = [ConstId::new(0); 2 * SET];
    for (slot, &c) in buf.iter_mut().zip(x.as_slice().iter().chain(y.as_slice())) {
        *slot = c;
    }
    let n = x.as_slice().len() + y.as_slice().len();
    sets.make(buf.get_mut(..n).unwrap_or(&mut []), m, held)
}

/// Record that the body reads the value `k` leaves undefined: an unsupplied constant's index. A
/// value the IR leaves undefined names no constant.
fn read(reads: &mut BTreeSet<u32>, k: Undefined, m: &mut Meter) -> Result<(), Error> {
    if let Undefined::Constant(k) = k {
        if reads.insert(k) {
            m.charge(std::mem::size_of::<u32>() * 4)?;
        }
    }
    Ok(())
}

/// What a PHI merges an entry as: an undefined value as `Bottom`. The rewrite makes the entry its
/// type's zero on its own way, and a value a loop carries is each turn's from the last, not
/// undefined again, so it must not settle on the undefined value. A set as `Bottom` too: only a
/// PHI of literal constants, none of them a set, merges a few constants; any other PHI meets flat,
/// and an entry that went from a constant to a set must meet as below that constant.
fn merged(l: Lat) -> Lat {
    match l {
        Lat::Fc(_) | Lat::Set(_) => Lat::Bottom,
        l => l,
    }
}

/// What SCCP needs from the module around the function.
pub(super) struct Context<'a> {
    pub folder: Folder<'a>,
    pub globals: &'a Arena<GlobalId, Global>,
    pub fcs: &'a HashMap<GlobalId, FcState>,
    pub name: DiagName,
}

/// SCCP's rebuilt body, and the unsupplied constants (by index) whose undefined values it reads:
/// an instruction it keeps uses one, or a branch or `select` was decided on one.
#[derive(Debug, PartialEq)]
pub(super) struct Rebuilt {
    pub body: Body,
    pub reads: BTreeSet<u32>,
}

/// Run SCCP over `body` and rebuild it. The solver's scope ends with its edit, so its tables are
/// back in the ledger before the new body is built: the rebuild holds only the body it reads,
/// the edit, and the body it builds (with the solver held too, a 1.9M-instruction body that folds
/// nothing passed the ledger here).
pub(super) fn run(body: &Body, cx: &mut Context<'_>, m: &mut Meter) -> Result<Rebuilt, Error> {
    let out = scoped(m, |m, edit_held| {
        let (edit, reads) = scoped(m, |m, held| {
            let mut s = Solver::new(body, cx, m, held)?;
            s.solve(cx, m, held)?;
            s.check(cx)?;
            s.edit(cx, m, edit_held)
        })?;
        Ok(Rebuilt {
            body: apply(body, &edit, &|c| c, m)?,
            reads,
        })
    });
    // Every SCCP a unit test runs is also solved by meeting each PHI's entries in full at every
    // visit, as before, and must agree.
    #[cfg(test)]
    tests::agrees_with_the_full_meet(body, cx, &out);
    out
}

/// What SCCP's fixpoint says of an instruction before the body is devirtualized: the function
/// constants bound so far settle it, or make it one constant, or leave it to run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fact {
    /// It is computed from an unsupplied constant alone: undefined.
    Settled,
    /// It is this constant on every run that reaches it.
    Const(ConstId),
    /// It varies from run to run, or SCCP has nothing to say of it.
    Varies,
}

/// Each instruction's [`Fact`] in a body.
pub(super) struct Facts {
    of: Vec<Fact>,
}

impl Facts {
    /// The fact of `v`: an argument or a constant varies, as far as this is concerned.
    pub(super) fn of(&self, v: Value) -> Fact {
        match v {
            Value::Inst(i) => self.of.get(i.index()).copied().unwrap_or(Fact::Varies),
            Value::Arg(_) | Value::Const(_) => Fact::Varies,
        }
    }
}

/// Each instruction's [`Fact`] in `body` as it stands: SCCP's fixpoint, without its rewrite. The
/// facts are charged to `held`, the fixpoint only while it runs.
///
/// The fixpoint treats the result of each call the body still makes as varying, so a call that
/// is inlined later can only refine the values its result reaches. A value it reaches computed
/// from an unsupplied constant alone is settled. A value it does not reach varies: a block no edge
/// reaches yet (a recursive function's copy, before its machine is assembled) or one only a branch
/// it cannot decide leads to can run once the body is refined. A constant it finds is a fact only
/// where its check passes: a branch on `undef` runs neither way in the fixpoint, so where the
/// check would refuse one, a refinement that unties it can run a block the fixpoint found not
/// running, and a constant met there can vary.
pub(super) fn facts(
    body: &Body,
    cx: &mut Context<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Facts, Error> {
    let mut of = filled(m, held, body.insts.len(), Fact::Varies)?;
    scoped(m, |m, scratch| {
        let mut s = Solver::new(body, cx, m, scratch)?;
        s.solve(cx, m, scratch)?;
        let checked = s.check(cx).is_ok();
        for (i, slot) in of.iter_mut().enumerate() {
            m.tick(1)?;
            let live = s
                .block_of
                .get(i)
                .and_then(|b| s.exec.get(b.index()))
                .copied()
                .unwrap_or(false);
            *slot = match (live, s.val.get(i).copied().unwrap_or(Lat::Bottom)) {
                (true, Lat::Fc(_)) => Fact::Settled,
                (true, Lat::Const(k)) if checked => Fact::Const(k),
                _ => Fact::Varies,
            };
        }
        Ok(())
    })?;
    Ok(Facts { of })
}

/// Per constant of the module, what leaves it undefined, for [`Demand`]: one table for every
/// body, charged to `held`. Empty where every function constant is supplied.
pub(super) fn undefined_constants(
    consts: &ConstTable,
    fcs: &HashMap<GlobalId, FcState>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<Option<Undefined>>, Error> {
    match fcs.values().any(FcState::undefined) {
        true => const_taints(consts, fcs, FcState::undefined, m, held),
        false => Ok(Vec::new()),
    }
}

/// SCCP's answers about single values of a function not inlined yet, each computed when it is
/// asked for with what it depends on and nothing else ([`super::live`]).
///
/// An answer never says more than SCCP over the inlined body will: an argument holds what
/// every call was found to pass, a call's result varies unless its function is one block, and a
/// PHI whose value depends on itself varies. Two answers that a value still unknown here could
/// change are not given: that of a float operation one constant operand decides (another operand
/// that turns out a NaN decides it instead), and that of a branch on `undef`, left to the inlined
/// body's check.
pub(super) struct Demand<'b> {
    solver: Solver<'b>,
    funcs: &'b Arena<FuncId, Function>,
    /// The calls whose results were asked for already.
    returns: &'b mut Returns,
    /// How many calls deep in the body asked about first this one is.
    depth: usize,
    /// The values being computed, each with how many of its operands were asked for.
    work: Vec<(InstId, usize)>,
}

/// What each call of a one-block function returns, by the function and what its arguments hold: a
/// flag's accessor, or a field's of a word of flags. One table serves every body of a module.
#[derive(Default)]
pub(super) struct Returns {
    of: HashMap<(FuncId, Vec<Lat>), Lat>,
    /// What the ledger was charged for them.
    pub(super) bytes: usize,
}

/// The most calls deep an answer is looked for; the result of a deeper call varies.
const CALLS: usize = 8;

impl<'b> Demand<'b> {
    /// Over `body`, whose arguments hold `args` (those past its end vary), one of the module's
    /// functions `funcs`, with its [`undefined_constants`].
    pub(super) fn new(
        (body, args): (&'b Body, &'b [Lat]),
        funcs: &'b Arena<FuncId, Function>,
        taint: &'b [Option<Undefined>],
        returns: &'b mut Returns,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Demand<'b>, Error> {
        let solver = Solver {
            body,
            block_of: Vec::new(),
            user_start: Vec::new(),
            users: Vec::new(),
            args,
            taint: Cow::Borrowed(taint),
            part: Vec::new(),
            val: filled(m, held, body.insts.len(), Lat::Top)?,
            sets: Sets::default(),
            exec: Vec::new(),
            edges: HashSet::new(),
            phis: Phis::default(),
            flow: Vec::new(),
            ssa: Vec::new(),
            called: true,
            #[cfg(test)]
            full_meet: false,
            #[cfg(test)]
            check_slots: false,
        };
        Ok(Demand {
            solver,
            funcs,
            returns,
            depth: 0,
            work: Vec::new(),
        })
    }

    /// The one successor of terminator `kind` its condition decides on, `None` where more than
    /// one can follow. `open` tells whether a PHI's entry from a block can be the one it takes.
    pub(super) fn taken(
        &mut self,
        kind: &InstKind,
        cx: &mut Context<'_>,
        open: impl Fn(InstId, BlockId) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<BlockId>, Error> {
        let cond = match kind {
            InstKind::Br { dest, .. } => return Ok(Some(*dest)),
            InstKind::CondBr { c, .. } => *c,
            InstKind::Switch { v, .. } => *v,
            _ => return Ok(None),
        };
        self.value(cond, cx, open, m, held)?;
        let Decision::Taken(x) = self.solver.decide(cond, cx) else {
            return Ok(None);
        };
        Ok(match kind {
            InstKind::CondBr { t, f, .. } => Some(if x == 0 { *f } else { *t }),
            InstKind::Switch { default, cases, .. } => {
                let case = cases.iter().find(|&&(case, _)| case == x);
                Some(case.map_or(*default, |&(_, d)| d))
            }
            _ => None,
        })
    }

    /// What an argument passed `v` holds: a constant or an undefined value, or else it varies.
    pub(super) fn passed(
        &mut self,
        v: Value,
        cx: &mut Context<'_>,
        open: impl Fn(InstId, BlockId) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Lat, Error> {
        self.value(v, cx, open, m, held).map(outside)
    }

    /// The value of `v`.
    fn value(
        &mut self,
        v: Value,
        cx: &mut Context<'_>,
        open: impl Fn(InstId, BlockId) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Lat, Error> {
        self.ask(v, m, held)?;
        while let Some((i, asked)) = self.work.pop() {
            m.tick(1)?;
            let kind = match self.solver.body.insts.get(i) {
                Some(inst) => &inst.kind,
                None => return Err(invariant("instruction out of range")),
            };
            // The operand to compute first, and how many are asked for with it.
            let next = match kind {
                InstKind::Phi { incoming, .. } => {
                    let mut rest = incoming.iter().enumerate().skip(asked);
                    let entry = |&(_, &(_, from)): &(usize, &(Value, BlockId))| open(i, from);
                    let varies = asked
                        .checked_sub(1)
                        .and_then(|k| incoming.get(k))
                        .is_some_and(|&(v, _)| merged(self.solver.lat(v)) == Lat::Bottom);
                    let next = rest.find(entry).filter(|_| !varies);
                    // Until it is computed, a PHI asked for by its own operands varies.
                    let lat = match (next, varies) {
                        (Some(_), _) | (None, true) => Lat::Bottom,
                        (None, false) => self.phi(i, incoming, &open, m, held)?,
                    };
                    if let Some(slot) = self.solver.val.get_mut(i.index()) {
                        *slot = lat;
                    }
                    next.map(|(k, &(v, _))| (v, k + 1))
                }
                InstKind::Call(call) if self.one_block(call).is_some() => {
                    match call.args.get(asked) {
                        Some(&v) => Some((v, asked + 1)),
                        None => {
                            let lat = self.returned(call, cx, m)?;
                            self.solver.set(i, lat, m, held)?;
                            None
                        }
                    }
                }
                _ => {
                    let mut operands = (None, None);
                    let mut k = 0;
                    kind.for_each_value(|v| {
                        match k {
                            _ if k + 1 == asked => operands.0 = Some(v),
                            _ if k == asked => operands.1 = Some(v),
                            _ => {}
                        }
                        k += 1;
                    });
                    let last = operands.0.map(|v| self.solver.lat(v));
                    // [`Solver::visit`] gives the answer once the operands it needs are computed: one
                    // that varies leaves any operation but a `select` varying, and an address in an
                    // unsupplied constant's global is that whatever its indices.
                    let varies = last == Some(Lat::Bottom);
                    let varies = varies && !matches!(kind, InstKind::Select { .. });
                    let based = asked == 1 && matches!(last, Some(Lat::Fc(_)));
                    let based = based && matches!(kind, InstKind::Gep { .. });
                    match operands.1 {
                        _ if varies => {
                            self.solver.set(i, Lat::Bottom, m, held)?;
                            None
                        }
                        Some(v) if !based => Some((v, asked + 1)),
                        _ => {
                            self.solver.visit(i, cx, m, held)?;
                            None
                        }
                    }
                }
            };
            if let Some((v, asked)) = next {
                room(&mut self.work, 1, m, held)?;
                self.work.push((i, asked));
                self.ask(v, m, held)?;
            } else if self.solver.lat(Value::Inst(i)) == Lat::Top {
                // An operand not asked for leaves no answer: the value varies.
                self.solver.set(i, Lat::Bottom, m, held)?;
            }
        }
        Ok(self.solver.lat(v))
    }

    /// Put `v` on the work list where it is an instruction not asked for yet.
    fn ask(&mut self, v: Value, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        if let (Value::Inst(i), Lat::Top) = (v, self.solver.lat(v)) {
            room(&mut self.work, 1, m, held)?;
            self.work.push((i, 0));
        }
        Ok(())
    }

    /// The function of one block `call` calls and what it returns, where its result is looked for.
    fn one_block(&self, call: &Call) -> Option<(FuncId, &'b Body, Value)> {
        let Callee::Direct(f) = call.callee else {
            return None;
        };
        let body = self.funcs.get(f)?.body.as_ref()?;
        let last = body.insts.ids().last()?;
        match body.insts.get(last).map(|i| &i.kind) {
            Some(InstKind::Ret(Some(v))) if body.blocks.len() == 1 && self.depth < CALLS => {
                Some((f, body, *v))
            }
            _ => None,
        }
    }

    /// What `call` of a one-block function returns, its arguments' values computed.
    fn returned(&mut self, call: &Call, cx: &mut Context<'_>, m: &mut Meter) -> Result<Lat, Error> {
        let Some((f, body, v)) = self.one_block(call) else {
            return Ok(Lat::Bottom);
        };
        let args = call.args.iter().map(|&v| outside(self.solver.lat(v)));
        let key = (f, args.collect::<Vec<_>>());
        if let Some(&lat) = self.returns.of.get(&key) {
            return Ok(lat);
        }
        let lat = scoped(m, |m, held| {
            let (funcs, taint) = (self.funcs, &*self.solver.taint);
            let mut inner = Demand::new((body, &key.1), funcs, taint, self.returns, m, held)?;
            inner.depth = self.depth + 1;
            inner.value(v, cx, no_phi, m, held)
        })?;
        // Its one return is an entry of the PHI that takes the call's place.
        let lat = merged(lat);
        let bytes = (std::mem::size_of::<((FuncId, Vec<Lat>), Lat)>() + vec_bytes(&key.1)) * 2;
        m.charge(bytes)?;
        self.returns.bytes += bytes;
        self.returns.of.insert(key, lat);
        Ok(lat)
    }

    /// The value of PHI `i`, whose `open` entries' values are computed.
    fn phi(
        &mut self,
        i: InstId,
        incoming: &[(Value, BlockId)],
        open: &impl Fn(InstId, BlockId) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Lat, Error> {
        m.tick(units(incoming.len()))?;
        // As [`Phis`] merges them: literal constants as a set, every other entry flat.
        let few = incoming.iter().all(|&(v, _)| matches!(v, Value::Const(_)));
        let mut lat = Lat::Top;
        for &(v, _) in incoming.iter().filter(|&&(_, from)| open(i, from)) {
            let entry = merged(self.solver.lat(v));
            lat = match few {
                true => union(lat, entry, &mut self.solver.sets, m, held)?,
                false => meet(lat, entry),
            };
        }
        Ok(match lat {
            Lat::Top => Lat::Bottom,
            lat => lat,
        })
    }
}

/// The entries of a one-block body's PHIs: it has none.
fn no_phi(_: InstId, _: BlockId) -> bool {
    false
}

/// `lat` as another body names it: a set is the solver's own.
fn outside(lat: Lat) -> Lat {
    match lat {
        Lat::Const(_) | Lat::Fc(_) => lat,
        Lat::Top | Lat::Set(_) | Lat::Bottom => Lat::Bottom,
    }
}

/// Make room for `extra` more items on a worklist, charging the capacity the growth adds to the
/// ledger and to `held`.
fn room<T>(list: &mut Vec<T>, extra: usize, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let before = vec_bytes(list);
    m.grow(list, extra)?;
    *held = held.saturating_add(vec_bytes(list).saturating_sub(before));
    Ok(())
}

/// Whether `kind` computes a value from its operands alone (no memory, no side effects): its
/// uses of an unsupplied constant only taint its result.
pub(super) fn is_pure(kind: &InstKind) -> bool {
    match kind {
        InstKind::BinOp { .. }
        | InstKind::FNeg { .. }
        | InstKind::Cast { .. }
        | InstKind::ICmp { .. }
        | InstKind::FCmp { .. }
        | InstKind::Select { .. }
        | InstKind::Freeze(_)
        | InstKind::ExtractElement { .. }
        | InstKind::InsertElement { .. }
        | InstKind::ShuffleVector { .. }
        | InstKind::ExtractValue { .. }
        | InstKind::InsertValue { .. }
        | InstKind::Gep { .. }
        | InstKind::Phi { .. } => true,
        InstKind::Load {
            volatile, atomic, ..
        } => !volatile && atomic.is_none(),
        _ => false,
    }
}

/// The function-constant global a call to `air.is_function_constant_defined` names.
fn is_defined_arg(
    kind: &InstKind,
    consts: &ConstTable,
    fcs: &HashMap<GlobalId, FcState>,
) -> Option<Option<GlobalId>> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    let Callee::Air {
        op: AirIntrinsic::FunctionConstant(FunctionConstant::IsDefined),
        ..
    } = call.callee
    else {
        return None;
    };
    let g = match call.args.first() {
        Some(Value::Const(c)) => match consts.get(*c).map(|k| &k.value) {
            Some(Const::GlobalAddr(g)) if fcs.get(g).is_some_and(|f| f.decl) => Some(*g),
            _ => None,
        },
        _ => None,
    };
    Some(g)
}

/// Per constant, the [`Undefined`] of the global of `fcs` it is the address of where `named` takes
/// that global's state, otherwise the lowest among its operands'.
fn const_taints(
    consts: &ConstTable,
    fcs: &HashMap<GlobalId, FcState>,
    named: impl Fn(&FcState) -> bool,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<Option<Undefined>>, Error> {
    let mut taint = filled(m, held, consts.len(), None)?;
    for (c, k) in consts.iter() {
        m.tick(1)?;
        let t = match &k.value {
            Const::GlobalAddr(g) => fcs.get(g).filter(|f| named(f)).map(|f| f.index),
            v => {
                let operands = v.children().iter();
                operands
                    .filter_map(|ch| taint.get(ch.index()).copied().flatten())
                    .min()
            }
        };
        if let Some(slot) = taint.get_mut(c.index()) {
            *slot = t;
        }
    }
    Ok(taint)
}

/// Whether `kind` is `air.normalize_function_constant_predicate`, which SCCP folds, an undefined
/// operand to 0.
fn is_normalize(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Call(call) if matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::FunctionConstant(FunctionConstant::NormalizePredicate(_)),
                ..
            }
        )
    )
}

/// The integer `llvm.*` operation `kind` calls that SCCP folds over constant operands: a bit
/// operation (`ctpop`, `bitreverse`, `bswap`), or a scalar minimum or maximum (`umin`, `umax`,
/// `smin`, `smax`), whose one answer a loop's trip count computed from the constants may need. The
/// other integer operations (the funnel shifts, saturating arithmetic) are computed where they
/// run.
fn int_op(kind: &InstKind) -> Option<LlvmIntOp> {
    match kind {
        InstKind::Call(call) => match call.callee {
            Callee::Llvm {
                op: LlvmIntrinsic::Int { op, .. } | LlvmIntrinsic::NarrowInt { op, .. },
                ..
            } if matches!(
                op,
                LlvmIntOp::Ctpop
                    | LlvmIntOp::BitReverse
                    | LlvmIntOp::Bswap
                    | LlvmIntOp::UMin
                    | LlvmIntOp::UMax
                    | LlvmIntOp::SMin
                    | LlvmIntOp::SMax
            ) =>
            {
                Some(op)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Whether `kind` calls `air.fma`, the fused multiply-add SCCP's float folds read
/// ([`Solver::float_fold`]).
fn is_fma(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Call(call) if matches!(
            call.callee,
            Callee::Air { op: AirIntrinsic::Math(Math { f: MathFn::Fma, .. }), .. }
        )
    )
}

/// What the lattice value of a branch condition decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    /// Not known yet (`Top`): no edge is executable yet.
    Wait,
    /// A known integer, or 0 for an undefined one (the false way): exactly one successor.
    Taken(u64),
    /// A literal `undef`/`poison`: no edge; `check` refuses it if the branch is reachable.
    Undef,
    /// Overdefined, or a constant SCCP cannot read as an integer (a constant expression such as
    /// `ptrtoint (ptr @g to i64)`): every successor.
    All,
}

/// The lattice value of `v` given the instructions' values `val` and the constants' `taint`.
fn lat_of(val: &[Lat], taint: &[Option<Undefined>], v: Value) -> Lat {
    match v {
        Value::Arg(_) => Lat::Bottom,
        Value::Inst(i) => val.get(i.index()).copied().unwrap_or(Lat::Bottom),
        Value::Const(c) => match taint.get(c.index()).copied().flatten() {
            Some(fc) => Lat::Fc(fc),
            None => Lat::Const(c),
        },
    }
}

/// The PHIs' entries, indexed for the incremental meet: by the edge each names and by the
/// instruction whose value it carries.
///
/// A block's PHIs lead it (a verified body's layout), so PHI `i` of block `b` has slot
/// `first[b] + (i - start(b))`. Each slot keeps the meet of its entries' values over the
/// executable edges so far. An entry is met into its PHI when its edge becomes executable
/// ([`Phis::open`]) and again each time its value changes on an executable edge
/// ([`Phis::changed`]), one work unit an entry each time.
#[derive(Default)]
struct Phis {
    /// Per block, then one past the last: the slot of the block's first PHI.
    first: Vec<u32>,
    /// Per PHI slot: the meet of its entries' values over the executable edges.
    acc: Vec<Lat>,
    /// Per PHI slot: whether every entry is a literal constant, whose values it merges as a set
    /// ([`union`]); every other PHI meets flat ([`meet`]).
    constant: Vec<bool>,
    /// The index of each edge `(pred, block)` some PHI entry names, in first-named order.
    edge_of: HashMap<(BlockId, BlockId), u32>,
    /// Per edge index: whether the edge is executable.
    open: Vec<bool>,
    /// Per edge index, then one past the last: its first entry in `by_edge`.
    edge_start: Vec<u32>,
    /// Every entry as (PHI slot, value), grouped by edge.
    by_edge: Vec<(u32, Value)>,
    /// Per instruction, then one past the last: the first entry carrying its value in `by_def`.
    def_start: Vec<u32>,
    /// Every entry whose value is an instruction as (PHI slot, edge index), grouped by that
    /// instruction.
    by_def: Vec<(u32, u32)>,
}

/// The half-open range `start[k]..start[k + 1]` of a CSR table.
fn span(start: &[u32], k: usize) -> std::ops::Range<usize> {
    let lo = start.get(k).copied().unwrap_or(0) as usize;
    let hi = start.get(k + 1).copied().unwrap_or(0) as usize;
    lo..hi.max(lo)
}

/// Work units for `n` items, saturating.
fn units(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

impl Phis {
    /// Index the PHIs of `body`, whose blocks' PHI slots `first` gives. A work unit per PHI and
    /// per entry for each of the two passes; every table is charged to `held`.
    fn new(body: &Body, first: Vec<u32>, m: &mut Meter, held: &mut usize) -> Result<Phis, Error> {
        let n = body.insts.len();
        let phis = first.last().copied().unwrap_or(0) as usize;
        // Each PHI's entries, in slot order, with its block.
        let each = || {
            body.blocks.iter().flat_map(move |(b, block)| {
                block
                    .inst_ids()
                    .map_while(move |i| match body.insts.get(i).map(|x| &x.kind) {
                        Some(InstKind::Phi { incoming, .. }) => Some((b, &**incoming)),
                        _ => None,
                    })
            })
        };
        let total: usize = each().map(|(_, incoming)| incoming.len()).sum();
        let mut edge_of: HashMap<(BlockId, BlockId), u32> = HashMap::new();
        if total == 0 {
            // No entry to index: a function without PHIs holds no table but its slots.
            return Ok(Phis {
                first,
                acc: filled(m, held, phis, Lat::Top)?,
                constant: filled(m, held, phis, false)?,
                edge_of,
                open: Vec::new(),
                edge_start: Vec::new(),
                by_edge: Vec::new(),
                def_start: Vec::new(),
                by_def: Vec::new(),
            });
        }
        // Counts first, then (inclusive prefix sums) each group's end, then (filling downwards)
        // its start.
        let mut edge_start = filled(m, held, total + 1, 0u32)?;
        let mut def_start = filled(m, held, n + 1, 0u32)?;
        let mut edges = 0u32;
        let mut defs = 0usize;
        for (b, incoming) in each() {
            m.tick(units(incoming.len() + 1))?;
            for &(v, pred) in incoming {
                let e = match edge_of.get(&(pred, b)) {
                    Some(&e) => e,
                    None => {
                        let bytes = std::mem::size_of::<((BlockId, BlockId), u32)>() * 2;
                        m.charge(bytes)?;
                        *held = held.saturating_add(bytes);
                        edge_of.insert((pred, b), edges);
                        edges += 1;
                        edges - 1
                    }
                };
                if let Some(c) = edge_start.get_mut(e as usize) {
                    *c += 1;
                }
                if let Value::Inst(d) = v {
                    if let Some(c) = def_start.get_mut(d.index()).filter(|_| d.index() < n) {
                        *c += 1;
                        defs += 1;
                    }
                }
            }
        }
        let edges = edges as usize;
        for k in 1..edges {
            let prev = edge_start.get(k - 1).copied().unwrap_or(0);
            if let Some(c) = edge_start.get_mut(k) {
                *c += prev;
            }
        }
        for k in 1..n {
            let prev = def_start.get(k - 1).copied().unwrap_or(0);
            if let Some(c) = def_start.get_mut(k) {
                *c += prev;
            }
        }
        let mut by_edge = filled(m, held, total, (0u32, Value::Arg(ArgIdx::new(0))))?;
        let mut by_def = filled(m, held, defs, (0u32, 0u32))?;
        let mut constant = filled(m, held, phis, false)?;
        for ((b, incoming), slot) in each().zip(0u32..) {
            m.tick(units(incoming.len() + 1))?;
            if let Some(c) = constant.get_mut(slot as usize) {
                *c = incoming.iter().all(|&(v, _)| matches!(v, Value::Const(_)));
            }
            for &(v, pred) in incoming {
                let e = edge_of
                    .get(&(pred, b))
                    .copied()
                    .ok_or_else(|| invariant("a PHI edge left unindexed"))?;
                if let Some(at) = edge_start.get_mut(e as usize) {
                    *at -= 1;
                    if let Some(x) = by_edge.get_mut(*at as usize) {
                        *x = (slot, v);
                    }
                }
                if let Value::Inst(d) = v {
                    if let Some(at) = def_start.get_mut(d.index()).filter(|_| d.index() < n) {
                        *at -= 1;
                        if let Some(x) = by_def.get_mut(*at as usize) {
                            *x = (slot, e);
                        }
                    }
                }
            }
        }
        if let Some(end) = edge_start.get_mut(edges) {
            *end = u32::try_from(total).map_err(|_| invariant("PHI entries past u32"))?;
        }
        if let Some(end) = def_start.get_mut(n) {
            *end = u32::try_from(defs).map_err(|_| invariant("PHI entries past u32"))?;
        }
        Ok(Phis {
            first,
            acc: filled(m, held, phis, Lat::Top)?,
            constant,
            edge_of,
            open: filled(m, held, edges, false)?,
            edge_start,
            by_edge,
            def_start,
            by_def,
        })
    }

    /// The slot of PHI `i`, which leads block `b` of `body`.
    fn slot(&self, body: &Body, b: BlockId, i: InstId) -> Option<usize> {
        let start = body.blocks.get(b)?.start;
        let k = i.index().checked_sub(start.index())?;
        let lo = *self.first.get(b.index())? as usize;
        let hi = *self.first.get(b.index() + 1)? as usize;
        (lo + k < hi).then_some(lo + k)
    }

    /// Edge `(from, to)` became executable: meet each entry naming it into its PHI.
    fn open(
        &mut self,
        (from, to): (BlockId, BlockId),
        (val, taint): (&[Lat], &[Option<Undefined>]),
        sets: &mut Sets,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let Some(&e) = self.edge_of.get(&(from, to)) else {
            return Ok(());
        };
        if let Some(o) = self.open.get_mut(e as usize) {
            *o = true;
        }
        let entries = self
            .by_edge
            .get(span(&self.edge_start, e as usize))
            .unwrap_or(&[]);
        m.tick(units(entries.len()))?;
        for &(s, v) in entries {
            let few = self.constant.get(s as usize).copied().unwrap_or(false);
            if let Some(a) = self.acc.get_mut(s as usize) {
                let entry = merged(lat_of(val, taint, v));
                *a = match few {
                    true => union(*a, entry, sets, m, held)?,
                    false => meet(*a, entry),
                };
            }
        }
        Ok(())
    }

    /// Instruction `d`'s value changed to `now`: meet it into each PHI entry carrying it on an
    /// executable edge.
    fn changed(&mut self, d: InstId, now: Lat, m: &mut Meter) -> Result<(), Error> {
        let entries = self
            .by_def
            .get(span(&self.def_start, d.index()))
            .unwrap_or(&[]);
        if entries.is_empty() {
            return Ok(());
        }
        m.tick(units(entries.len()))?;
        for &(s, e) in entries {
            if self.open.get(e as usize).copied().unwrap_or(false) {
                if let Some(a) = self.acc.get_mut(s as usize) {
                    *a = meet(*a, merged(now));
                }
            }
        }
        Ok(())
    }
}

struct Solver<'b> {
    body: &'b Body,
    block_of: Vec<BlockId>,
    /// Users of each instruction (CSR: `user_start[i]..user_start[i+1]` in `users`).
    user_start: Vec<u32>,
    users: Vec<InstId>,
    /// What the first arguments hold; every other one varies.
    args: &'b [Lat],
    /// Per constant present when SCCP started: the unsupplied function constant it depends on.
    taint: Cow<'b, [Option<Undefined>]>,
    /// Per constant present when SCCP started: what leaves the global it addresses undefined in
    /// part ([`FcState::partial`]). Empty where no global is.
    part: Vec<Option<Undefined>>,
    val: Vec<Lat>,
    /// The sets of constants `val` and the PHIs' slots name.
    sets: Sets,
    exec: Vec<bool>,
    edges: HashSet<(BlockId, BlockId)>,
    phis: Phis,
    /// The two worklists, their capacity charged as they grow.
    flow: Vec<(BlockId, BlockId)>,
    ssa: Vec<InstId>,
    /// The body is a function's before it is inlined ([`Demand`]).
    called: bool,
    /// Tests only: meet every executable entry of a PHI at each visit, as SCCP once did.
    #[cfg(test)]
    full_meet: bool,
    /// Tests only: at each visit of a PHI, check its slot against the full meet.
    #[cfg(test)]
    check_slots: bool,
}

impl<'b> Solver<'b> {
    fn new(
        body: &'b Body,
        cx: &Context<'_>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Solver<'b>, Error> {
        let n = body.insts.len();
        let mut block_of = filled(m, held, n, BlockId::new(0))?;
        // Per block: the slot of its first PHI; a PHI after a block's first other instruction is
        // not a verified body's.
        let mut first = filled(m, held, body.blocks.len() + 1, 0u32)?;
        let mut phis = 0u32;
        for (b, block) in body.blocks.iter() {
            if let Some(slot) = first.get_mut(b.index()) {
                *slot = phis;
            }
            let mut leading = true;
            for i in block.inst_ids() {
                if let Some(slot) = block_of.get_mut(i.index()) {
                    *slot = b;
                }
                let phi = matches!(
                    body.insts.get(i).map(|x| &x.kind),
                    Some(InstKind::Phi { .. })
                );
                if phi && !leading {
                    return Err(invariant("a PHI after its block's first other instruction"));
                }
                leading &= phi;
                phis = phis.saturating_add(u32::from(phi));
            }
        }
        if let Some(slot) = first.last_mut() {
            *slot = phis;
        }
        let mut user_start = filled(m, held, n + 1, 0u32)?;
        let mut total = 0usize;
        for inst in body.insts.values() {
            m.tick(1)?;
            inst.kind.for_each_value(|v| {
                if let Value::Inst(d) = v {
                    if let Some(c) = user_start.get_mut(d.index() + 1) {
                        *c += 1;
                        total += 1;
                    }
                }
            });
        }
        for i in 1..=n {
            let prev = user_start.get(i - 1).copied().unwrap_or(0);
            if let Some(c) = user_start.get_mut(i) {
                *c += prev;
            }
        }
        let mut users = filled(m, held, total, InstId::new(0))?;
        let mut next = user_start.clone();
        *held = held.saturating_add(next.len() * std::mem::size_of::<u32>());
        m.charge(next.len() * std::mem::size_of::<u32>())?;
        for (i, inst) in body.insts.iter() {
            inst.kind.for_each_value(|v| {
                if let Value::Inst(d) = v {
                    if let Some(at) = next.get_mut(d.index()) {
                        if let Some(slot) = users.get_mut(*at as usize) {
                            *slot = i;
                        }
                        *at += 1;
                    }
                }
            });
        }
        let consts = &*cx.folder.consts;
        let taint = const_taints(consts, cx.fcs, FcState::undefined, m, held)?;
        let part = match cx.fcs.values().any(|f| f.partial) {
            true => const_taints(consts, cx.fcs, |f| f.partial, m, held)?,
            false => Vec::new(),
        };
        Ok(Solver {
            body,
            block_of,
            user_start,
            users,
            args: &[],
            taint: Cow::Owned(taint),
            part,
            val: filled(m, held, n, Lat::Top)?,
            sets: Sets::default(),
            exec: filled(m, held, body.blocks.len(), false)?,
            edges: HashSet::new(),
            phis: Phis::new(body, first, m, held)?,
            flow: Vec::new(),
            ssa: Vec::new(),
            called: false,
            #[cfg(test)]
            full_meet: false,
            #[cfg(test)]
            check_slots: false,
        })
    }

    fn lat(&self, v: Value) -> Lat {
        if let Value::Arg(a) = v {
            return self.args.get(a.index()).copied().unwrap_or(Lat::Bottom);
        }
        lat_of(&self.val, &self.taint, v)
    }

    /// What branching on `v` decides.
    fn decide(&self, v: Value, cx: &Context<'_>) -> Decision {
        match self.lat(v) {
            Lat::Top => Decision::Wait,
            Lat::Fc(_) => Decision::Taken(0),
            Lat::Bottom | Lat::Set(_) => Decision::All,
            Lat::Const(k) => match cx.folder.int(k) {
                Some(x) => Decision::Taken(x),
                None => match cx.folder.consts.get(k).map(|c| &c.value) {
                    Some(Const::Undef | Const::Poison) if !self.called => Decision::Undef,
                    _ => Decision::All,
                },
            },
        }
    }

    fn solve(
        &mut self,
        cx: &mut Context<'_>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        self.exec_block(BlockId::new(0), m, held)?;
        loop {
            if let Some((from, to)) = self.flow.pop() {
                m.tick(1)?;
                if !self.edges.insert((from, to)) {
                    continue;
                }
                let bytes = std::mem::size_of::<(BlockId, BlockId)>() * 2;
                m.charge(bytes)?;
                *held = held.saturating_add(bytes);
                // The PHIs of `to` meet the values the edge brings before any of them is visited.
                self.phis.open(
                    (from, to),
                    (&self.val, &self.taint),
                    &mut self.sets,
                    m,
                    held,
                )?;
                if self.exec.get(to.index()).copied().unwrap_or(true) {
                    // Newly executable edge into a live block: its PHIs see one more input.
                    let phis = span(&self.phis.first, to.index());
                    if let Some(block) = self.body.blocks.get(to) {
                        room(&mut self.ssa, phis.len(), m, held)?;
                        let start = block.start.raw();
                        for k in 0..units(phis.len()) {
                            self.ssa.push(InstId::new(start.saturating_add(k)));
                        }
                    }
                } else {
                    self.exec_block(to, m, held)?;
                }
                continue;
            }
            if let Some(i) = self.ssa.pop() {
                m.tick(1)?;
                let live = self
                    .block_of
                    .get(i.index())
                    .and_then(|b| self.exec.get(b.index()))
                    .copied()
                    .unwrap_or(false);
                if live {
                    self.visit(i, cx, m, held)?;
                }
                continue;
            }
            return Ok(());
        }
    }

    fn exec_block(&mut self, b: BlockId, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        if let Some(e) = self.exec.get_mut(b.index()) {
            *e = true;
        }
        let block = self
            .body
            .blocks
            .get(b)
            .ok_or_else(|| invariant("block out of range"))?;
        room(&mut self.ssa, block.len(), m, held)?;
        self.ssa.extend(block.inst_ids().rev());
        Ok(())
    }

    /// Push a CFG edge onto the flow worklist.
    fn flow_to(
        &mut self,
        edge: (BlockId, BlockId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        room(&mut self.flow, 1, m, held)?;
        self.flow.push(edge);
        Ok(())
    }

    /// Lower instruction `i`'s value to its meet with `new`; when that changes it, its users are
    /// visited again and the PHI entries carrying it meet the new value.
    fn set(&mut self, i: InstId, new: Lat, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        let Some(&old) = self.val.get(i.index()) else {
            return Ok(());
        };
        let merged = union(old, new, &mut self.sets, m, held)?;
        if merged == old {
            return Ok(());
        }
        if let Some(slot) = self.val.get_mut(i.index()) {
            *slot = merged;
        }
        if let Some(us) = self.users.get(span(&self.user_start, i.index())) {
            room(&mut self.ssa, us.len(), m, held)?;
            self.ssa.extend_from_slice(us);
        }
        self.phis.changed(i, merged, m)
    }

    /// The value of PHI `i` of block `b`: the meet its slot keeps.
    fn phi(&mut self, i: InstId, b: BlockId) -> Result<Lat, Error> {
        let slot = self
            .phis
            .slot(self.body, b, i)
            .ok_or_else(|| invariant("a PHI without a slot"))?;
        let value = self
            .phis
            .acc
            .get(slot)
            .copied()
            .ok_or_else(|| invariant("PHI slot out of range"))?;
        #[cfg(test)]
        self.check_slot(i, b, value);
        Ok(value)
    }

    /// The lattice value of a pure operation over `ops`: tainted if any operand is, unknown while
    /// any is unknown, `fold` over constants, the set of `fold`'s answers over each choice of the
    /// members of operands that are sets (at most [`CHOICES`] folds, every one an answer),
    /// otherwise overdefined.
    fn pure(
        &mut self,
        ops: &[Value],
        cx: &mut Context<'_>,
        m: &mut Meter,
        held: &mut usize,
        fold: impl Fn(&mut Folder<'_>, &[ConstId], &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<Lat, Error> {
        let mut members = Vec::with_capacity(ops.len());
        let mut any_top = false;
        let mut any_bottom = false;
        let mut choices = 1usize;
        let mut fc: Option<Undefined> = None;
        for &v in ops {
            match self.lat(v) {
                Lat::Fc(i) => fc = Some(fc.map_or(i, |j| j.min(i))),
                Lat::Top => any_top = true,
                Lat::Bottom => any_bottom = true,
                lat @ (Lat::Const(_) | Lat::Set(_)) => {
                    let set = self.sets.of(lat);
                    choices = choices.saturating_mul(set.as_slice().len());
                    members.push(set);
                }
            }
        }
        if let Some(i) = fc {
            // A value the run knows beside an undefined one: what the run computes.
            return Ok(match any_bottom || choices > 1 {
                true => Lat::Bottom,
                false => Lat::Fc(i),
            });
        }
        if any_top {
            return Ok(Lat::Top);
        }
        if any_bottom || choices > CHOICES {
            return Ok(Lat::Bottom);
        }
        let mut consts = Vec::with_capacity(members.len());
        if choices == 1 {
            consts.extend(
                members
                    .iter()
                    .filter_map(|set| set.as_slice().first().copied()),
            );
            return Ok(fold(&mut cx.folder, &consts, m)?.map_or(Lat::Bottom, Lat::Const));
        }
        m.tick(units(choices))?;
        let mut answers = [ConstId::new(0); CHOICES];
        for (k, slot) in answers.iter_mut().take(choices).enumerate() {
            // Choice `k` in mixed radix over the operands' member counts.
            consts.clear();
            let mut rest = k;
            for set in &members {
                let ids = set.as_slice();
                let len = ids.len().max(1);
                consts.push(ids.get(rest % len).copied().unwrap_or(ConstId::new(0)));
                rest /= len;
            }
            match fold(&mut cx.folder, &consts, m)? {
                Some(c) => *slot = c,
                None => return Ok(Lat::Bottom),
            }
        }
        self.sets
            .make(answers.get_mut(..choices).unwrap_or(&mut []), m, held)
    }

    /// The lattice value of an `insertelement`, `insertvalue` or `shufflevector` over `ops`: an
    /// undefined operand beside constants leaves undefined only the lanes or members it fills
    /// ([`Folder::parts`]); every other one is [`Solver::pure`]'s.
    fn placed(
        &mut self,
        ops: &[Value],
        cx: &mut Context<'_>,
        m: &mut Meter,
        held: &mut usize,
        fold: impl Fn(&mut Folder<'_>, &[ConstId], &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<Lat, Error> {
        let mut by: Option<Undefined> = None;
        let mut top = false;
        let mut parts = Vec::with_capacity(ops.len());
        for &v in ops {
            match self.lat(v) {
                Lat::Const(c) => parts.push(Ok(c)),
                Lat::Fc(i) => {
                    by = Some(by.map_or(i, |j| j.min(i)));
                    parts.push(Err(self.value_ty(v, cx)?));
                }
                Lat::Top => top = true,
                Lat::Set(_) | Lat::Bottom => return self.pure(ops, cx, m, held, fold),
            }
        }
        match by {
            _ if top => Ok(Lat::Top),
            None => self.pure(ops, cx, m, held, fold),
            Some(by) => Ok(match cx.folder.parts(&parts, m, fold)? {
                Parts::Known(c) => Lat::Const(c),
                Parts::Undefined | Parts::Unfolded => Lat::Fc(by),
            }),
        }
    }

    /// The type of `v`, an instruction's value or a constant.
    fn value_ty(&self, v: Value, cx: &Context<'_>) -> Result<TypeId, Error> {
        match v {
            Value::Inst(i) => self.body.insts.get(i).map(|inst| inst.ty),
            Value::Const(c) => cx.folder.consts.ty(c),
            Value::Arg(_) => None,
        }
        .ok_or_else(|| invariant("an undefined value without a type"))
    }

    /// `a op b` with one operand undefined, where the other can decide it: that operand when it
    /// does ([`Folder::absorbs`]), and unknown while it is. `None` for every other pair.
    fn absorbed(&self, op: BinOp, a: Value, b: Value, cx: &Context<'_>) -> Option<Lat> {
        if !matches!(op, BinOp::And | BinOp::Or | BinOp::Mul) {
            return None;
        }
        match (self.lat(a), self.lat(b)) {
            (Lat::Fc(_), Lat::Top) | (Lat::Top, Lat::Fc(_)) => Some(Lat::Top),
            (Lat::Fc(_), Lat::Const(k)) | (Lat::Const(k), Lat::Fc(_))
                if cx.folder.absorbs(op, k) =>
            {
                Some(Lat::Const(k))
            }
            _ => None,
        }
    }

    /// A float operation over `ops` (`fadd`, `fsub`, `fmul`, `fdiv`, or `air.fma`; `product` for
    /// `fmul`) with the fast-math flags `fmf`, typed `ty`, decided by its constant operands
    /// whatever the others hold, as Metal's compiler decides it once the constants are bound. A NaN
    /// operand, the first in operand order, is the result: as it is beside an operand only the run
    /// knows (LLVM's `propagateNaN` as Metal's compiler has it, with no poison step for `nnan`),
    /// and quieted where every operand is a constant (constant folding). Otherwise a product under
    /// `nnan` and `nsz` with an operand each lane of which is a zero of either sign is `+0`. `Top`
    /// while an operand is unknown. `None` where no operand decides it, and wherever one is an
    /// unsupplied constant's undefined value, which keeps its own reading.
    fn float_fold(
        &self,
        (product, fmf): (bool, FastMath),
        ops: &[Value],
        ty: TypeId,
        cx: &mut Context<'_>,
        m: &mut Meter,
    ) -> Result<Option<Lat>, Error> {
        if self.called {
            return Ok(None);
        }
        let (mut nan, mut zero, mut run) = (None, false, false);
        for &v in ops {
            match self.lat(v) {
                Lat::Fc(_) => return Ok(None),
                Lat::Top => return Ok(Some(Lat::Top)),
                Lat::Bottom | Lat::Set(_) => run = true,
                Lat::Const(k) => match cx.folder.float_class(k, m)? {
                    FloatClass::Nan => {
                        nan.get_or_insert(k);
                    }
                    FloatClass::Zero => zero = true,
                    FloatClass::Other => {}
                },
            }
        }
        if let Some(k) = nan {
            if run {
                return Ok(Some(Lat::Const(k)));
            }
            return Ok(cx.folder.quiet_nan(k, m)?.map(Lat::Const));
        }
        if product && zero && fmf.contains(FastMath::NNAN) && fmf.contains(FastMath::NSZ) {
            return Ok(Some(Lat::Const(cx.folder.float_zero(ty, m)?)));
        }
        Ok(None)
    }

    fn visit(
        &mut self,
        i: InstId,
        cx: &mut Context<'_>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let body = self.body;
        let inst = body
            .insts
            .get(i)
            .ok_or_else(|| invariant("instruction out of range"))?;
        let b = self
            .block_of
            .get(i.index())
            .copied()
            .unwrap_or(BlockId::new(0));
        let ty = inst.ty;
        let never = |_: &mut Folder<'_>, _: &[ConstId], _: &mut Meter| Ok(None);
        let new = match &inst.kind {
            InstKind::BinOp { op, fmf, a, b, .. } => {
                let op = *op;
                let float = matches!(op, BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv);
                let folded = if float {
                    self.float_fold((op == BinOp::FMul, *fmf), &[*a, *b], ty, cx, m)?
                } else {
                    self.absorbed(op, *a, *b, cx)
                };
                match folded {
                    Some(lat) => lat,
                    None => self.pure(&[*a, *b], cx, m, held, |f, c, m| match c {
                        [x, y] => f.binop(op, ty, *x, *y, m),
                        _ => Ok(None),
                    })?,
                }
            }
            InstKind::ICmp { pred, a, b } => {
                let pred = *pred;
                self.pure(&[*a, *b], cx, m, held, |f, c, m| match c {
                    [x, y] => f.icmp(pred, ty, *x, *y, m),
                    _ => Ok(None),
                })?
            }
            InstKind::FCmp { pred, a, b, .. } => {
                let pred = *pred;
                self.pure(&[*a, *b], cx, m, held, |f, c, m| match c {
                    [x, y] => f.fcmp(pred, ty, *x, *y, m),
                    _ => Ok(None),
                })?
            }
            InstKind::Cast { op, v } => {
                let op = *op;
                self.pure(&[*v], cx, m, held, |f, c, m| match c {
                    [x] => f.cast(op, *x, ty, m),
                    _ => Ok(None),
                })?
            }
            InstKind::Freeze(v) => self.pure(&[*v], cx, m, held, |f, c, m| match c {
                [x] => f.freeze(*x, m),
                _ => Ok(None),
            })?,
            InstKind::ExtractElement { vec, idx } => {
                self.pure(&[*vec, *idx], cx, m, held, |f, c, m| match c {
                    [v, x] => f.extract_element(*v, *x, m),
                    _ => Ok(None),
                })?
            }
            InstKind::InsertElement { vec, elt, idx } => {
                self.placed(&[*vec, *elt, *idx], cx, m, held, |f, c, m| match c {
                    [v, e, x] => f.insert_element(ty, *v, *e, *x, m),
                    _ => Ok(None),
                })?
            }
            InstKind::ExtractValue { agg, indices } => {
                self.pure(&[*agg], cx, m, held, |f, c, m| match c {
                    [a] => f.extract_value(*a, indices, m),
                    _ => Ok(None),
                })?
            }
            InstKind::InsertValue { agg, val, indices } => {
                self.placed(&[*agg, *val], cx, m, held, |f, c, m| match c {
                    [a, v] => f.insert_value(*a, *v, indices, m),
                    _ => Ok(None),
                })?
            }
            InstKind::FNeg { v, .. } => self.pure(&[*v], cx, m, held, never)?,
            InstKind::ShuffleVector { a, b, mask } => {
                self.placed(&[*a, *b], cx, m, held, |f, c, m| match c {
                    [x, y] => f.shuffle(ty, *x, *y, mask, m),
                    _ => Ok(None),
                })?
            }
            InstKind::Gep {
                src_ty,
                base,
                indices,
                inbounds,
            } => match self.lat(*base) {
                // An address in an unsupplied constant's global, whatever its indices.
                Lat::Fc(i) => Lat::Fc(i),
                _ => {
                    let mut ops = Vec::with_capacity(indices.len() + 1);
                    ops.push(*base);
                    ops.extend_from_slice(indices);
                    // A field of a constant global SCCP reads is its address constant.
                    let (gep, globals) = ((*src_ty, *inbounds, ty), cx.globals);
                    self.pure(&ops, cx, m, held, |f, c, m| {
                        const_loads::constant_field_address(f, globals, gep, c, m)
                    })?
                }
            },
            InstKind::Select { c, t, f, .. } => {
                let (t, f) = (self.lat(*t), self.lat(*f));
                match self.lat(*c) {
                    Lat::Top => Lat::Top,
                    Lat::Fc(_) => f,
                    Lat::Const(k) => match cx.folder.int(k) {
                        Some(1) => t,
                        Some(0) => f,
                        _ => union(t, f, &mut self.sets, m, held)?,
                    },
                    Lat::Set(_) | Lat::Bottom => union(t, f, &mut self.sets, m, held)?,
                }
            }
            #[cfg(test)]
            InstKind::Phi { incoming, .. } if self.full_meet => {
                self.full_phi(incoming, b, m, held)?
            }
            InstKind::Phi { .. } => self.phi(i, b)?,
            InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => match self.lat(*ptr) {
                Lat::Top => Lat::Top,
                Lat::Fc(i) => Lat::Fc(i),
                Lat::Bottom | Lat::Set(_) => Lat::Bottom,
                Lat::Const(k) => match cx.folder.consts.get(k).map(|c| &c.value) {
                    Some(Const::GlobalAddr(g))
                        if cx.globals.get(*g).is_some_and(|g| {
                            g.constant
                                && !g.externally_initialized
                                && g.value_ty == ty
                                && g.init.is_some()
                        }) =>
                    {
                        cx.globals
                            .get(*g)
                            .and_then(|g| g.init)
                            .map_or(Lat::Bottom, Lat::Const)
                    }
                    // An integer field of a constant global: the initializer's constant there.
                    _ => const_loads::constant_field_load(&mut cx.folder, cx.globals, k, ty, m)?
                        .map_or(Lat::Bottom, Lat::Const),
                },
            },
            InstKind::Call(call) if is_normalize(&inst.kind) => match call.args.first() {
                Some(&x) => match self.lat(x) {
                    Lat::Top => Lat::Top,
                    Lat::Bottom | Lat::Set(_) => Lat::Bottom,
                    Lat::Fc(_) => cx
                        .folder
                        .normalize_predicate(ty, None, m)?
                        .map_or(Lat::Bottom, Lat::Const),
                    Lat::Const(k) => cx
                        .folder
                        .normalize_predicate(ty, Some(k), m)?
                        .map_or(Lat::Bottom, Lat::Const),
                },
                None => Lat::Bottom,
            },
            // An integer bit operation, minimum or maximum of constants is its constant; of an
            // undefined value, what the run computes, as any call's.
            InstKind::Call(call) if int_op(&inst.kind).is_some() => {
                let op = int_op(&inst.kind).ok_or_else(|| invariant("an integer operation"))?;
                match self.pure(&call.args, cx, m, held, |f, c, m| match c {
                    [x] => f.int_unary(op, ty, *x, m),
                    [x, y] => f.int_minmax(op, ty, *x, *y, m),
                    _ => Ok(None),
                })? {
                    Lat::Fc(_) => Lat::Bottom,
                    lat => lat,
                }
            }
            InstKind::Call(call) if is_fma(&inst.kind) => self
                .float_fold((false, call.fmf), &call.args, ty, cx, m)?
                .unwrap_or(Lat::Bottom),
            kind @ InstKind::Call(_) => match is_defined_arg(kind, cx.folder.consts, cx.fcs) {
                Some(Some(g)) => {
                    let supplied = cx.fcs.get(&g).is_some_and(|f| f.supplied);
                    let c = cx.folder.consts.intern(
                        Constant {
                            ty,
                            value: Const::Int(u64::from(supplied)),
                        },
                        m,
                    )?;
                    Lat::Const(c)
                }
                _ => Lat::Bottom,
            },
            InstKind::Br { dest, .. } => return self.flow_to((b, *dest), m, held),
            InstKind::CondBr { c, t, f, .. } => {
                match self.decide(*c, cx) {
                    Decision::Taken(x) => {
                        self.flow_to((b, if x == 0 { *f } else { *t }), m, held)?
                    }
                    Decision::All => {
                        self.flow_to((b, *t), m, held)?;
                        self.flow_to((b, *f), m, held)?;
                    }
                    Decision::Wait | Decision::Undef => {}
                }
                return Ok(());
            }
            InstKind::Switch {
                v, default, cases, ..
            } => {
                match self.decide(*v, cx) {
                    Decision::Taken(x) => {
                        let dest = cases
                            .iter()
                            .find(|&&(case, _)| case == x)
                            .map_or(*default, |&(_, d)| d);
                        self.flow_to((b, dest), m, held)?;
                    }
                    Decision::All => {
                        room(&mut self.flow, cases.len() + 1, m, held)?;
                        self.flow.push((b, *default));
                        self.flow.extend(cases.iter().map(|&(_, d)| (b, d)));
                    }
                    Decision::Wait | Decision::Undef => {}
                }
                return Ok(());
            }
            _ => Lat::Bottom,
        };
        self.set(i, new, m, held)
    }

    /// After the fixpoint: a reachable `air.is_function_constant_defined` of anything but a
    /// declared constant is refused (`BadValue`), and so is a reachable branch on a literal
    /// `undef`/`poison`.
    fn check(&self, cx: &Context<'_>) -> Result<(), Error> {
        let at = |b: BlockId, i: InstId| {
            Location::function(cx.name.clone(), Some(b.raw()), Some(i.raw()))
        };
        for b in self.body.blocks.ids() {
            if !self.exec.get(b.index()).copied().unwrap_or(false) {
                continue;
            }
            for (i, inst) in self.body.block_insts(b) {
                if let Some(g) = is_defined_arg(&inst.kind, cx.folder.consts, cx.fcs) {
                    if g.is_none() {
                        return Err(Error::InvalidInput(InputError::new(
                            InputErrorKind::Abi(AbiError::BadValue),
                            at(b, i),
                        )));
                    }
                    continue;
                }
                if is_pure(&inst.kind) || is_normalize(&inst.kind) {
                    continue;
                }
                let cond = match &inst.kind {
                    InstKind::CondBr { c, .. } => Some(*c),
                    InstKind::Switch { v, .. } => Some(*v),
                    _ => None,
                };
                if let Some(c) = cond {
                    if self.decide(c, cx) == Decision::Undef {
                        return Err(Error::InvalidInput(InputError::new(
                            InputErrorKind::Canon(CanonError::UndefCondition),
                            at(b, i),
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `b`'s edge to `dest` is its only executable one among `succs`. A condition that
    /// was a constant and then undefined opened its first way too; that branch stays.
    fn only_edge(
        &self,
        b: BlockId,
        dest: BlockId,
        succs: impl IntoIterator<Item = BlockId>,
    ) -> bool {
        succs
            .into_iter()
            .all(|s| s == dest || !self.edges.contains(&(b, s)))
    }

    /// Record in `reads` each unsupplied constant whose undefined value a kept instruction of
    /// block `b` uses (a PHI, only over an executable edge).
    fn reads_of(
        &self,
        b: BlockId,
        kind: &InstKind,
        reads: &mut BTreeSet<u32>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let mut found = Vec::new();
        match kind {
            InstKind::Phi { incoming, .. } => {
                for &(v, p) in incoming.iter() {
                    if let (true, Lat::Fc(k)) = (self.edges.contains(&(p, b)), self.lat(v)) {
                        found.push(k);
                    }
                }
            }
            _ => kind.for_each_value(|v| {
                if let Lat::Fc(k) = self.lat(v) {
                    found.push(k);
                }
            }),
        }
        found.into_iter().try_for_each(|k| read(reads, k, m))
    }

    /// The call `call` (at block and instruction `at`) bound, when it is `Callee::Unbound` and
    /// its immediates are constants now: its constant operands are written in, and the
    /// intrinsic binds as decode binds it. `None` for any other call, and for one whose
    /// immediates are still not all constants (the post-check refuses it).
    fn bound(
        &self,
        call: &Call,
        cx: &Context<'_>,
        (b, i): (BlockId, InstId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<InstKind>, Error> {
        let Callee::Unbound { decl, template } = call.callee else {
            return Ok(None);
        };
        // The rewritten call is the edit's until the body is rebuilt.
        let bytes = std::mem::size_of::<Call>().saturating_add(call.heap_bytes());
        m.charge(bytes)?;
        *held = held.saturating_add(bytes);
        let mut args = call.args.clone();
        for a in args.iter_mut() {
            if let Lat::Const(c) = self.lat(*a) {
                *a = Value::Const(c);
            }
        }
        let callee = match template.bind(&args, cx.folder.consts) {
            Ok(Bound::Air(op)) => Callee::Air { decl, op },
            Ok(Bound::Llvm(op)) => Callee::Llvm { decl, op },
            Ok(Bound::Unknown) => Callee::UnknownIntrinsic(decl),
            Err(IntrinsicError::ImmediateNotConstant) => return Ok(None),
            Err(e) => {
                let at = Location::function(cx.name.clone(), Some(b.raw()), Some(i.raw()));
                return Err(InputError::new(InputErrorKind::Intrinsic(e), at).into());
            }
        };
        Ok(Some(InstKind::Call(Box::new(Call {
            callee,
            args,
            fmf: call.fmf,
            tail: call.tail,
            attrs: call.attrs.clone(),
            range: call.range.clone(),
        }))))
    }

    fn edit(
        &self,
        cx: &mut Context<'_>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(BodyEdit, BTreeSet<u32>), Error> {
        let mut edit = BodyEdit::keep_all(self.body, m, held)?;
        let mut reads = BTreeSet::new();
        for (slot, &e) in edit.keep.iter_mut().zip(&self.exec) {
            *slot = e;
        }
        for (b, block) in self.body.blocks.iter() {
            if !self.exec.get(b.index()).copied().unwrap_or(false) {
                continue;
            }
            for i in block.inst_ids() {
                m.tick(1)?;
                let inst = self
                    .body
                    .insts
                    .get(i)
                    .ok_or_else(|| invariant("instruction out of range"))?;
                let lat = self.val.get(i.index()).copied().unwrap_or(Lat::Bottom);
                let deletable = is_pure(&inst.kind)
                    || is_normalize(&inst.kind)
                    || int_op(&inst.kind).is_some()
                    || is_fma(&inst.kind)
                    || is_defined_arg(&inst.kind, cx.folder.consts, cx.fcs).is_some();
                match (&inst.kind, lat) {
                    // A field's address constant serves the loads it folds; the instruction stays,
                    // and goes when nothing uses it.
                    (InstKind::Gep { .. }, Lat::Const(_)) => {}
                    (_, Lat::Const(c)) if deletable => edit.replace(i, Value::Const(c)),
                    // An undefined value is its type's zero; an address computed from a constant's
                    // global still names the global.
                    (_, Lat::Fc(_))
                        if deletable
                            && !matches!(cx.folder.types.get(inst.ty), Some(Type::Ptr { .. })) =>
                    {
                        let zero = cx.folder.consts.intern(
                            Constant {
                                ty: inst.ty,
                                value: Const::Null,
                            },
                            m,
                        )?;
                        edit.replace(i, Value::Const(zero));
                    }
                    (InstKind::Select { c, t, f, .. }, _) => match self.lat(*c) {
                        Lat::Const(k) => match cx.folder.int(k) {
                            Some(1) => edit.replace(i, *t),
                            Some(0) => edit.replace(i, *f),
                            _ => {}
                        },
                        Lat::Fc(_) => edit.replace(i, *f),
                        Lat::Top | Lat::Set(_) | Lat::Bottom => {}
                    },
                    (InstKind::CondBr { c, t, f, hints }, _) => {
                        if let Decision::Taken(x) = self.decide(*c, cx) {
                            let dest = if x == 0 { *f } else { *t };
                            if !self.only_edge(b, dest, [*t, *f]) {
                                continue;
                            }
                            edit.rewrite.insert(
                                i,
                                InstKind::Br {
                                    dest,
                                    hints: *hints,
                                },
                            );
                        }
                    }
                    (
                        InstKind::Switch {
                            v,
                            default,
                            cases,
                            hints,
                        },
                        _,
                    ) => {
                        if let Decision::Taken(x) = self.decide(*v, cx) {
                            let dest = cases
                                .iter()
                                .find(|&&(case, _)| case == x)
                                .map_or(*default, |&(_, d)| d);
                            let all =
                                std::iter::once(*default).chain(cases.iter().map(|&(_, d)| d));
                            if !self.only_edge(b, dest, all) {
                                continue;
                            }
                            edit.rewrite.insert(
                                i,
                                InstKind::Br {
                                    dest,
                                    hints: *hints,
                                },
                            );
                        }
                    }
                    (InstKind::Call(call), _) => {
                        if let Some(bound) = self.bound(call, cx, (b, i), m, held)? {
                            edit.rewrite.insert(i, bound);
                        }
                    }
                    _ => {}
                }
                if !self.part.is_empty() {
                    // A global undefined in part folds as any constant one: the use of its address
                    // names what leaves it so.
                    let mut found = Vec::new();
                    inst.kind.for_each_value(|v| {
                        if let Value::Const(c) = v {
                            found.extend(self.part.get(c.index()).copied().flatten());
                        }
                    });
                    for k in found {
                        read(&mut reads, k, m)?;
                    }
                }
                let replaced = edit.replace.get(i.index()).is_some_and(Option::is_some);
                match (&inst.kind, replaced) {
                    // A `select` decided on an undefined condition reads it.
                    (InstKind::Select { c, .. }, true) => {
                        if let Lat::Fc(k) = self.lat(*c) {
                            read(&mut reads, k, m)?;
                        }
                    }
                    // A constant with a lane or member read as zero from an undefined operand.
                    (
                        InstKind::InsertElement { .. }
                        | InstKind::InsertValue { .. }
                        | InstKind::ShuffleVector { .. },
                        true,
                    ) if matches!(lat, Lat::Const(_)) => {
                        self.reads_of(b, &inst.kind, &mut reads, m)?;
                    }
                    // An undefined value kept as itself (an address) reads nothing until its own
                    // kept uses do.
                    (_, false) if !matches!(lat, Lat::Fc(_)) => {
                        self.reads_of(b, &inst.kind, &mut reads, m)?;
                    }
                    _ => {}
                }
            }
        }
        Ok((edit, reads))
    }
}

#[cfg(test)]
#[path = "sccp_tests.rs"]
mod tests;
