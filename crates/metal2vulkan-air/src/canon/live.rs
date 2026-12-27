//! The code the bound constants leave alive, before inlining.
//!
//! A shader written for many variants gates most of its calls on function constants, and one
//! pipeline keeps few of them. Inlining copies a callee whole at each call, and SCCP then deletes
//! what the constants decide, so a variant would pay for the whole call tree each time. [`narrow`]
//! asks SCCP, of each function the entry reaches and before any of them is copied, which way each
//! branch goes ([`Demand`]), and cuts the blocks no run takes: a dead block a live branch still
//! names is left as a lone branch on `undef`, and every other is dropped. Callers come before their
//! callees, so a parameter every live call passes the same constant to is that constant.
//!
//! A function is cut only where that saves more than rebuilding it costs ([`Run::pays`]); any other
//! keeps its dead blocks for SCCP, and either way a call in a dead block reaches nothing.
//!
//! Only what a branch or a call's argument depends on is computed, by SCCP's own step
//! ([`Demand`]): the rest of a function costs a look at each of its live instructions. The branches
//! stay as they were, with their conditions, so SCCP over the inlined body decides each one again,
//! refuses what it refused, and records what it recorded of the unsupplied constants it read. The
//! blocks cut here are ones it finds dead there too, but where the condition lies in memory by then
//! (a large kernel's merged or shared calls, or a recursion, came between it and its branch): there
//! the lone branch itself says that its block never runs ([`lone`]). SCCP refuses a branch on
//! `undef` that can run and one it decides for such a block, so were one of them ever to run after
//! all by what the constants say, the entry would be refused, not translated without it.

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::{DiagName, Error};
use crate::graph::Cfg;
use crate::ir::{Arena, BlockId, Body, Callee, Const, ConstId, ConstTable, Constant, FuncId};
use crate::ir::{Function, GlobalId, Idx, InstId, InstKind, ModuleParts, Type, TypeId, Value};

use super::erase;
use super::fold::Folder;
use super::recursion::Calls;
use super::rewrite::{filled, hold, invariant, rebuilt, scoped, BodyEdit};
use super::sccp::{self, Demand, FcState, Lat, Returns};

/// The function `kind` calls directly.
fn callee(kind: &InstKind) -> Option<FuncId> {
    match kind {
        InstKind::Call(call) => match call.callee {
            Callee::Direct(f) => Some(f),
            _ => None,
        },
        _ => None,
    }
}

/// What the live calls found so far say of the functions they call.
struct Found {
    /// Per function: whether one reaches it.
    reached: Vec<bool>,
    /// Per function: how many copies of it inlining makes.
    copies: Vec<usize>,
    /// Per function: what each of its parameters holds in every call; past its end they vary.
    args: Vec<Vec<Lat>>,
}

impl Found {
    /// Record a call of `f` that passes `args`, in a function inlining makes `copies` copies of.
    fn call(&mut self, f: FuncId, args: Vec<Lat>, copies: usize) {
        let (Some(reached), Some(count), Some(held)) = (
            self.reached.get_mut(f.index()),
            self.copies.get_mut(f.index()),
            self.args.get_mut(f.index()),
        ) else {
            return;
        };
        *count = count.saturating_add(copies);
        match *reached {
            false => *held = args,
            true => {
                held.truncate(args.len());
                for (a, b) in held.iter_mut().zip(args) {
                    *a = sccp::meet(*a, b);
                }
            }
        }
        *reached = true;
    }
}

/// Cut the code no run of the bound constants takes from each function the entry can reach
/// (`calls`): through a direct call the cut leaves, or through a pointer, which leaves its
/// parameters varying. `fcs` is what is known of the function constants, `name` the entry's; a
/// function cut is erased by `emap` too. Returns, per function, whether the entry can reach it,
/// charged to `held`.
pub(super) fn narrow(
    parts: &mut ModuleParts,
    calls: &Calls,
    (fcs, name): (&HashMap<GlobalId, FcState>, &DiagName),
    emap: &[ConstId],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let count = parts.funcs.len();
    let reached = filled(m, held, count, false)?;
    let found = scoped(m, |m, scratch| {
        let mut found = Found {
            reached,
            copies: filled(m, scratch, count, 0)?,
            args: filled(m, scratch, count, Vec::new())?,
        };
        for &f in &calls.roots {
            m.tick(1)?;
            found.call(f, Vec::new(), 1);
        }
        if calls.edges.iter().all(Vec::is_empty) {
            // Inlining copies nothing: SCCP over the entry alone decides as much.
            return Ok(found);
        }
        let order = Cfg::build(calls, m)?;
        *scratch += order.ledger_bytes();
        let func = |n: u32| calls.funcs.get(n as usize).copied();
        // Callers come first, but where a call closes a cycle, which inlining refuses: what such a
        // caller passes says nothing.
        let calling = |n: &u32| order.successors(*n).any(|to| order.is_retreating(*n, to));
        let cyclic = order.rpo().filter(calling);
        for f in cyclic.flat_map(|n| order.successors(n)).filter_map(func) {
            m.tick(1)?;
            found.call(f, Vec::new(), 1);
        }
        let ty = parts.types.intern(Type::Int(1), m)?;
        let value = Const::Undef;
        let undef = parts.consts.intern(Constant { ty, value }, m)?;
        let mut returns = Returns::default();
        let taint = sccp::undefined_constants(&parts.consts, fcs, m, scratch)?;
        for f in order.rpo().filter_map(func) {
            m.tick(1)?;
            let Some((of, body)) =
                (parts.funcs.get(f)).and_then(|f| Some((f.ty, f.body.as_deref()?)))
            else {
                continue;
            };
            if !found.reached.get(f.index()).copied().unwrap_or(false) {
                continue;
            }
            let copies = found.copies.get(f.index()).copied().unwrap_or(1);
            let args = found.args.get(f.index()).cloned().unwrap_or_default();
            let mut cx = sccp::Context {
                folder: Folder::new((&parts.types, &parts.data_layout), &mut parts.consts),
                globals: &parts.globals,
                fcs,
                name: name.clone(),
            };
            let cut = scoped(m, |m, held| {
                let order = Cfg::build(body, m)?;
                *held += order.ledger_bytes();
                let mut run = Run {
                    body,
                    order: &order,
                    ways: filled(m, held, body.blocks.len(), Way::None)?,
                    copies,
                };
                let ours = (of, body, args.as_slice());
                let demand = Demand::new(ours, &parts.funcs, &taint, &mut returns, m, held)?;
                match run.follow(demand, &mut cx, &mut found, m, held)? {
                    true if run.pays(&parts.funcs, m)? => {
                        let params = match parts.funcs.get(f).map(|f| parts.types.get(f.ty)) {
                            Some(Some(Type::Function { params, .. })) => &**params,
                            _ => &[],
                        };
                        let casts = (emap, &*cx.folder.consts, params);
                        run.cut(casts, undef, m, held)
                    }
                    _ => Ok(None),
                }
            })?;
            if let Some(cut) = cut {
                let function = parts
                    .funcs
                    .get_mut(f)
                    .ok_or_else(|| invariant("function out of range"))?;
                function.set_body(cut, m);
            }
        }
        *scratch += returns.bytes;
        Ok(found)
    })?;
    Ok(found.reached)
}

/// Where a run can go from a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// No run is known to reach the block.
    None,
    /// Any of its successors.
    Any,
    /// This one only.
    To(BlockId),
}

/// Whether block `b` of `body` is one [`narrow`] leaves of a block no run takes: a lone branch on
/// `undef` to itself.
pub(super) fn lone(body: &Body, b: BlockId, consts: &ConstTable) -> bool {
    let Some(InstKind::CondBr { c, t, f, .. }) = body.terminator(b).map(|i| &i.kind) else {
        return false;
    };
    let undef = |c| matches!(consts.get(c).map(|c| &c.value), Some(Const::Undef));
    (*t, *f) == (b, b)
        && body.blocks.get(b).is_some_and(|block| block.len() == 1)
        && matches!(*c, Value::Const(c) if undef(c))
}

/// Which blocks of a function run.
struct Run<'b> {
    body: &'b Body,
    order: &'b Cfg<BlockId>,
    ways: Vec<Way>,
    /// How many copies of the function inlining makes.
    copies: usize,
}

impl Run<'_> {
    fn way(&self, b: BlockId) -> Way {
        self.ways.get(b.index()).copied().unwrap_or(Way::None)
    }

    /// Whether a run at block `at` or before it can have come to the block of PHI `i` from block
    /// `from`: a block not visited yet may still turn out to run.
    fn open(&self, i: InstId, from: BlockId, at: BlockId) -> bool {
        match self.way(from) {
            Way::Any => true,
            Way::To(to) => self
                .body
                .blocks
                .get(to)
                .is_some_and(|b| b.start <= i && i < b.end),
            Way::None => {
                let number = |b| self.order.rpo_number(b);
                number(from).is_some_and(|n| Some(n) > number(at))
            }
        }
    }

    /// Visit the blocks that run, each before those it alone leads to, recording the calls they
    /// make in `found`. `false` where a block found not to run is reached from a later one that
    /// does (an irreducible loop): then every call of the body is recorded, and nothing may be
    /// cut.
    fn follow(
        &mut self,
        mut demand: Demand<'_>,
        cx: &mut sccp::Context<'_>,
        found: &mut Found,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        let body = self.body;
        if let Some(entry) = self.ways.first_mut() {
            *entry = Way::Any;
        }
        for b in self.order.rpo() {
            m.tick(1)?;
            if self.way(b) == Way::None {
                continue;
            }
            for (_, inst) in body.block_insts(b) {
                m.tick(1)?;
                let Some(g) = callee(&inst.kind) else {
                    continue;
                };
                let mut args = Vec::new();
                if let InstKind::Call(call) = &inst.kind {
                    m.reserve(&mut args, call.args.len())?;
                    *held += call.args.len() * std::mem::size_of::<Lat>();
                    for &v in &call.args {
                        let open = |i, from| self.open(i, from, b);
                        args.push(demand.passed(v, cx, open, m, held)?);
                    }
                }
                found.call(g, args, self.copies);
            }
            let Some((_, last)) = body.block_insts(b).last() else {
                return Err(invariant("a block without instructions"));
            };
            let taken = demand.taken(&last.kind, cx, |i, from| self.open(i, from, b), m, held)?;
            if let Some(slot) = self.ways.get_mut(b.index()) {
                *slot = taken.map_or(Way::Any, Way::To);
            }
            for to in last.kind.successors() {
                if taken.is_some_and(|t| t != to) || self.way(to) != Way::None {
                    continue;
                }
                if self.order.is_retreating(b, to) {
                    for inst in body.insts.values() {
                        m.tick(1)?;
                        if let Some(g) = callee(&inst.kind) {
                            found.call(g, Vec::new(), self.copies);
                        }
                    }
                    return Ok(false);
                }
                if let Some(slot) = self.ways.get_mut(to.index()) {
                    *slot = Way::Any;
                }
            }
        }
        Ok(true)
    }

    /// Whether cutting the function saves more than it costs, the function's rebuild: the dead
    /// blocks call a function inlining would copy, or their copies hold as many instructions as
    /// the live ones do.
    fn pays(&self, funcs: &Arena<FuncId, Function>, m: &mut Meter) -> Result<bool, Error> {
        let (mut dead, mut live) = (0usize, 0usize);
        for (b, block) in self.body.blocks.iter() {
            m.tick(1)?;
            if self.way(b) != Way::None {
                live = live.saturating_add(block.len());
                continue;
            }
            dead = dead.saturating_add(block.len());
            for (_, inst) in self.body.block_insts(b) {
                m.tick(1)?;
                let g = callee(&inst.kind).and_then(|g| funcs.get(g));
                if g.is_some_and(|g| g.body.is_some()) {
                    return Ok(true);
                }
            }
        }
        Ok(dead > 0 && dead.saturating_mul(self.copies) >= live)
    }

    /// The body without the blocks no run reaches: one a live branch names is a lone branch on
    /// the constant `undef`, and a PHI keeps the entries of its live predecessors. `None` when
    /// there is nothing to cut. What is left is erased too (`emap`: [`erase::erase_body`]), so the
    /// function is rebuilt once.
    fn cut(
        &self,
        (emap, consts, params): (&[ConstId], &ConstTable, &[TypeId]),
        undef: ConstId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Body>, Error> {
        let body = self.body;
        let value_ty = |v: Value| body.value_ty(consts, params, v);
        let runs = |b: BlockId| self.way(b) != Way::None;
        if body.blocks.ids().all(runs) {
            return Ok(None);
        }
        let mut edit = BodyEdit::keep_all(body, m, held)?;
        for (slot, way) in edit.keep.iter_mut().zip(&self.ways) {
            *slot = *way != Way::None;
        }
        // The dead blocks a live one's terminator names stay, as stubs.
        for b in body.blocks.ids().filter(|&b| runs(b)) {
            m.tick(1)?;
            for to in self.order.successors(b) {
                if let Some(slot) = edit.keep.get_mut(to.index()) {
                    *slot = true;
                }
            }
        }
        let stub = |b| InstKind::CondBr {
            c: Value::Const(undef),
            t: b,
            f: b,
            hints: None,
        };
        let mut cuts = false;
        for (b, block) in body.blocks.iter() {
            let kept = edit.keep.get(b.index()).copied().unwrap_or(false);
            if !runs(b) {
                let last = block.inst_ids().last();
                cuts |= !kept || block.len() > 1;
                for i in block.inst_ids().filter(|_| kept) {
                    m.tick(1)?;
                    match Some(i) == last {
                        true => rewrite(&mut edit, i, stub(b), m, held)?,
                        false => edit.delete(i),
                    }
                }
                continue;
            }
            for (i, inst) in body.block_insts(b) {
                m.tick(1)?;
                if let Some(v) = erase::cast_of(inst, emap, consts, &value_ty) {
                    edit.replace(i, v);
                }
                let InstKind::Phi { incoming, fmf } = &inst.kind else {
                    continue;
                };
                if incoming.iter().any(|&(_, from)| !runs(from)) {
                    let incoming = incoming.iter().copied().filter(|&(_, from)| runs(from));
                    let phi = InstKind::Phi {
                        incoming: incoming.collect(),
                        fmf: *fmf,
                    };
                    rewrite(&mut edit, i, phi, m, held)?;
                }
            }
        }
        match cuts {
            true => rebuilt(body, &edit, &|c| erase::renamed(emap, c), m).map(Some),
            false => Ok(None),
        }
    }
}

/// Make instruction `i` a `kind`, the edit's until the body is rebuilt.
fn rewrite(
    edit: &mut BodyEdit,
    i: InstId,
    kind: InstKind,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    hold(
        m,
        held,
        std::mem::size_of::<(InstId, InstKind)>() + kind.heap_bytes(),
    )?;
    edit.rewrite.insert(i, kind);
    Ok(())
}
