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
//! blocks cut here are ones it finds dead there too. It refuses a branch on `undef` that can run, so
//! were one of them ever to run after all, the entry would be refused, not translated without it.

use std::collections::HashMap;

use crate::budget::Meter;
use crate::error::{DiagName, Error};
use crate::graph::{Cfg, Graph};
use crate::ir::{Arena, BlockId, Body, Callee, Const, ConstId, ConstTable, Constant, FuncId};
use crate::ir::{Function, GlobalId, Idx, InstId, InstKind, ModuleParts, Type, TypeId, Value};

use super::erase;
use super::fold::Folder;
use super::link::{Candidate, Stubs};
use super::rewrite::{apply, filled, hold, invariant, scoped, BodyEdit};
use super::sccp::{self, Demand, FcState, Lat, Returns};

/// The functions' direct calls, and the entry and every function whose address is taken as the
/// calls of a node of their own, the last.
struct Calls {
    /// Per node, then one past the last: its first callee in `to`.
    start: Vec<u32>,
    to: Vec<FuncId>,
}

impl Calls {
    /// The calls of `parts`, one of a stub being one of what the stub calls, and the roots:
    /// `roots`, and each function a pointer may name, in an operand or a global's initializer.
    fn of(
        parts: &ModuleParts,
        stubs: &Stubs,
        roots: Vec<FuncId>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Calls, Error> {
        let mut calls = Calls {
            start: Vec::new(),
            to: Vec::new(),
        };
        let mut named = Named::new(parts, m, held)?;
        named.funcs = roots;
        for g in parts.globals.values() {
            m.tick(1)?;
            g.init.iter().for_each(|&c| named.name(c));
        }
        m.reserve(&mut calls.start, parts.funcs.len() + 2)?;
        for f in parts.funcs.values() {
            calls.start.push(ids(calls.to.len())?);
            for inst in f.body.iter().flat_map(|b| b.insts.values()) {
                m.tick(1)?;
                inst.kind.for_each_value(|v| {
                    if let Value::Const(c) = v {
                        named.name(c);
                    }
                });
                if let Some((g, _)) = callee(stubs, &inst.kind) {
                    m.grow(&mut calls.to, 1)?;
                    calls.to.push(g);
                }
            }
        }
        calls.start.push(ids(calls.to.len())?);
        named.read(parts, stubs, m)?;
        named.charge(m, held)?;
        let roots = named.funcs;
        m.grow(&mut calls.to, roots.len())?;
        calls.to.extend(roots);
        calls.start.push(ids(calls.to.len())?);
        *held += calls.start.capacity() * std::mem::size_of::<u32>()
            + calls.to.capacity() * std::mem::size_of::<FuncId>();
        Ok(calls)
    }

    /// The entry and every function whose address is taken.
    fn roots(&self) -> impl Iterator<Item = FuncId> + '_ {
        let roots = self.successors(self.entry());
        roots.filter_map(|n| FuncId::from_index(n as usize))
    }
}

/// The functions constants name.
pub(super) struct Named {
    /// Per constant: whether it was named.
    seen: Vec<bool>,
    /// The named constants not read yet.
    work: Vec<ConstId>,
    /// The functions the constants read so far hold the address of: of a stub's or a
    /// dynamic-library import's, what a call to it calls ([`Stubs::target`]).
    pub funcs: Vec<FuncId>,
}

impl Named {
    pub fn new(parts: &ModuleParts, m: &mut Meter, held: &mut usize) -> Result<Named, Error> {
        Ok(Named {
            seen: filled(m, held, parts.consts.len(), false)?,
            work: Vec::new(),
            funcs: Vec::new(),
        })
    }

    /// Name constant `c`: read once, however often it is named.
    pub fn name(&mut self, c: ConstId) {
        if let Some(slot) = self.seen.get_mut(c.index()).filter(|s| !**s) {
            *slot = true;
            self.work.push(c);
        }
    }

    /// Read the constants named since the last read, with their elements and operands: each
    /// function one holds the address of joins `funcs`.
    pub fn read(&mut self, parts: &ModuleParts, stubs: &Stubs, m: &mut Meter) -> Result<(), Error> {
        while let Some(c) = self.work.pop() {
            m.tick(1)?;
            let Some(k) = parts.consts.get(c) else {
                return Err(invariant("constant out of range"));
            };
            if let Const::FuncAddr(f) = k.value {
                self.funcs.push(stubs.target(f));
            }
            k.value.children().iter().for_each(|&c| self.name(c));
        }
        Ok(())
    }

    /// Charge what the lists take: each constant is listed once at most, each function by one
    /// constant.
    pub fn charge(&self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        hold(
            m,
            held,
            self.work.capacity() * std::mem::size_of::<ConstId>()
                + self.funcs.capacity() * std::mem::size_of::<FuncId>(),
        )
    }
}

impl Graph for Calls {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.start.len().saturating_sub(1)
    }

    fn entry(&self) -> u32 {
        u32::try_from(self.start.len().saturating_sub(2)).unwrap_or(u32::MAX)
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        let at = |n: u32| self.start.get(n as usize).copied().unwrap_or(0) as usize;
        let to = self.to.get(at(node)..at(node.saturating_add(1)));
        to.unwrap_or(&[]).iter().map(|f| f.raw())
    }
}

fn ids(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| invariant("ids"))
}

/// The function `kind` calls directly, and whether as named: a stub's is what the stub calls.
fn callee(stubs: &Stubs, kind: &InstKind) -> Option<(FuncId, bool)> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    let Callee::Direct(f) = call.callee else {
        return None;
    };
    let g = stubs.target(f);
    Some((g, g == f))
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

/// Cut the code no run of the bound constants takes from each function the entry `func` can
/// reach: through a direct call the cut leaves, or, as any call through a pointer may, through a
/// linked function's word (`candidates`) or its address, which leaves its parameters varying.
/// `fcs` is what is known of the function constants, `name` the entry's; a function cut is erased
/// by `emap` too. Returns, per function, whether the entry can reach it, charged to `held`.
pub(super) fn narrow(
    parts: &mut ModuleParts,
    (func, candidates, stubs): (FuncId, &[Candidate], &Stubs),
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
        let mut roots = vec![func];
        roots.extend(candidates.iter().filter_map(|c| c.def.as_ref().ok()));
        let calls = Calls::of(parts, stubs, roots, m, scratch)?;
        let order = Cfg::build(&calls, m)?;
        *scratch += order.ledger_bytes();
        // Callers come first, but where a call closes a cycle, which inlining refuses: what such a
        // caller passes says nothing.
        let calling = |n: &u32| order.successors(*n).any(|to| order.is_retreating(*n, to));
        let cyclic = order.rpo().filter(calling);
        let cyclic = cyclic.flat_map(|n| order.successors(n));
        let cyclic = cyclic.filter_map(|n| FuncId::from_index(n as usize));
        for f in cyclic.chain(calls.roots()) {
            m.tick(1)?;
            found.call(f, Vec::new(), 1);
        }
        let called = |n: u32| n != calls.entry() && order.successors(n).len() > 0;
        if !order.rpo().any(called) {
            // Inlining copies nothing: SCCP over the entry alone decides as much.
            return Ok(found);
        }
        let ty = parts.types.intern(Type::Int(1), m)?;
        let value = Const::Undef;
        let undef = parts.consts.intern(Constant { ty, value }, m)?;
        let mut returns = Returns::default();
        let taint = sccp::undefined_constants(&parts.consts, fcs, m, scratch)?;
        for f in order.rpo().filter_map(|n| FuncId::from_index(n as usize)) {
            m.tick(1)?;
            let Some(body) = parts.funcs.get(f).and_then(|f| f.body.as_deref()) else {
                continue;
            };
            if !found.reached.get(f.index()).copied().unwrap_or(false) {
                continue;
            }
            let copies = found.copies.get(f.index()).copied().unwrap_or(1);
            let args = found.args.get(f.index()).cloned().unwrap_or_default();
            let mut cx = sccp::Context {
                folder: Folder {
                    types: &parts.types,
                    consts: &mut parts.consts,
                    held: 0,
                },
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
                let ours = (body, args.as_slice());
                let demand = Demand::new(ours, &parts.funcs, &taint, &mut returns, m, held)?;
                match run.follow(demand, &mut cx, (stubs, &mut found), m, held)? {
                    true if run.pays((&parts.funcs, stubs), m)? => {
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
        (stubs, found): (&Stubs, &mut Found),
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
                let Some((g, named)) = callee(stubs, &inst.kind) else {
                    continue;
                };
                let mut args = Vec::new();
                if let (InstKind::Call(call), true) = (&inst.kind, named) {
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
                        if let Some((g, _)) = callee(stubs, &inst.kind) {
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
    fn pays(
        &self,
        (funcs, stubs): (&Arena<FuncId, Function>, &Stubs),
        m: &mut Meter,
    ) -> Result<bool, Error> {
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
                let g = callee(stubs, &inst.kind).and_then(|(g, _)| funcs.get(g));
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
        let value_ty = |v: Value| match v {
            Value::Arg(a) => params.get(a.index()).copied(),
            Value::Inst(i) => body.insts.get(i).map(|i| i.ty),
            Value::Const(c) => consts.ty(c),
        };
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
            true => apply(body, &edit, &|c| erase::renamed(emap, c), m).map(Some),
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
