//! Program-scope constants the shader computes.
//!
//! Metal runs a module's `air.static_init` functions before a pipeline's first thread, and
//! [`super::static_init`] folds what they store wherever it evaluates the values. A constant
//! computed from a function constant by an operation it does not evaluate
//! (`constant float s = sin(scale)`) has no bytes to fold. [`expand`] has the shader compute it:
//! each function that loads such a constant computes it once, where the function starts, with the
//! initializer's own instructions, so the constant is what the same expression is in that function.
//! A function that loads none is as it was.
//!
//! A constant is computed so where one initializer stores it, whole and once, in a block that every
//! way to the initializer's end passes, and where the initializers do nothing but arithmetic over
//! constants, function constants and what earlier initializers stored. Every other one is left as it
//! is, and an entry that still reads it is refused (`Unsupported{StaticInitializer}`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::{Cfg, DomTree};
use crate::intrinsics::{AirIntrinsic, LlvmIntrinsic};
use crate::ir::{
    Arena, BlockId, Body, Call, Callee, CastOp, Const, ConstExpr, ConstId, ConstTable,
};
use crate::ir::{FuncId, Function, Global, GlobalId, Idx, Inst, InstId, InstKind, ModuleParts};
use crate::ir::{Type, TypeId, TypeTable, Value};

use super::rewrite::{apply, copied, invariant, keep_read, scoped, BodyEdit};
use super::sccp::is_pure;

/// A module's functions and what their operands name.
#[derive(Clone, Copy)]
pub(super) struct Code<'a> {
    pub types: &'a TypeTable,
    pub consts: &'a ConstTable,
    pub globals: &'a Arena<GlobalId, Global>,
    pub funcs: &'a Arena<FuncId, Function>,
}

impl<'a> Code<'a> {
    fn of(parts: &'a ModuleParts) -> Code<'a> {
        Code {
            types: &parts.types,
            consts: &parts.consts,
            globals: &parts.globals,
            funcs: &parts.funcs,
        }
    }

    fn body(&self, f: FuncId) -> Option<&'a Body> {
        self.funcs.get(f)?.body.as_deref()
    }

    /// The global constant `c` is an address in.
    fn root(&self, mut c: ConstId) -> Option<GlobalId> {
        loop {
            c = match &self.consts.get(c)?.value {
                Const::GlobalAddr(g) => return Some(*g),
                Const::Expr(ConstExpr::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    ops: [v],
                }) => *v,
                Const::Expr(ConstExpr::Gep { ops, .. }) => *ops.first()?,
                _ => return None,
            };
        }
    }

    /// The global `v` is the address of.
    fn whole(&self, v: Value) -> Option<GlobalId> {
        match v {
            Value::Const(c) => match self.consts.get(c)?.value {
                Const::GlobalAddr(g) => Some(g),
                _ => None,
            },
            _ => None,
        }
    }

    /// The type of `v`, a value of function `f`.
    fn ty(&self, f: FuncId, v: Value) -> Option<TypeId> {
        match v {
            Value::Const(c) => self.consts.ty(c),
            Value::Inst(i) => Some(self.body(f)?.insts.get(i)?.ty),
            Value::Arg(a) => match self.types.get(self.funcs.get(f)?.ty)? {
                Type::Function { params, .. } => params.get(a.index()).copied(),
                _ => None,
            },
        }
    }

    /// Whether a call of function `f` is arithmetic: its value is its arguments' alone, no address
    /// among them.
    pub fn arithmetic(&self, f: FuncId, call: &Call) -> bool {
        let op = matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::Math(_)
                    | AirIntrinsic::Convert(_)
                    | AirIntrinsic::Pack(_)
                    | AirIntrinsic::Interleave(_)
                    | AirIntrinsic::BoolReduce(_),
                ..
            } | Callee::Llvm {
                op: LlvmIntrinsic::Float { .. }
                    | LlvmIntrinsic::Int { .. }
                    | LlvmIntrinsic::NarrowInt { .. }
                    | LlvmIntrinsic::Abs { .. }
                    | LlvmIntrinsic::Cttz { .. }
                    | LlvmIntrinsic::Ctlz { .. },
                ..
            }
        );
        let value = |v| {
            let ty = self.ty(f, v);
            ty.is_some_and(|t| self.types.ptr_space(t).is_none())
        };
        op && call.args.iter().all(|&a| value(a))
    }

    /// The globals initializer `f` stores to, itself or through the functions it calls. `None`
    /// where the initializer does anything but arithmetic, loads and stores to addresses the
    /// module's constants state.
    pub fn stored(&self, f: FuncId, m: &mut Meter) -> Result<Option<BTreeSet<GlobalId>>, Error> {
        let mut stored = BTreeSet::new();
        let mut seen = BTreeSet::from([f]);
        let mut work = vec![f];
        while let Some(f) = work.pop() {
            let Some(body) = self.body(f) else {
                return Ok(None);
            };
            for inst in body.insts.values() {
                m.tick(1)?;
                match &inst.kind {
                    InstKind::Store {
                        ptr: Value::Const(p),
                        volatile: false,
                        atomic: None,
                        ..
                    } => match self.root(*p) {
                        Some(g) => stored.insert(g),
                        None => return Ok(None),
                    },
                    InstKind::Call(call) => match call.callee {
                        Callee::Direct(callee) => {
                            if seen.insert(callee) {
                                work.push(callee);
                            }
                            true
                        }
                        Callee::Air {
                            op: AirIntrinsic::FunctionConstant(_),
                            ..
                        } => true,
                        _ if self.arithmetic(f, call) => true,
                        _ => return Ok(None),
                    },
                    kind if is_pure(kind) || kind.is_terminator() => true,
                    _ => return Ok(None),
                };
            }
        }
        Ok(Some(stored))
    }

    /// The store of global `g` in `body`, `f`'s, where that is the only one, stores `g` whole, and
    /// stands in a block every way to `f`'s end passes.
    fn only_store(
        &self,
        f: FuncId,
        body: &Body,
        g: GlobalId,
        m: &mut Meter,
    ) -> Result<Option<Value>, Error> {
        let Some(ty) = self.globals.get(g).map(|g| g.value_ty) else {
            return Ok(None);
        };
        let mut stores = Vec::new();
        for (b, block) in body.blocks.iter() {
            for i in block.inst_ids() {
                if let Some(InstKind::Store { val, ptr, .. }) = body.insts.get(i).map(|i| &i.kind) {
                    let to = match ptr {
                        Value::Const(p) => self.root(*p),
                        _ => None,
                    };
                    if to == Some(g) {
                        stores.push((b, *val, *ptr));
                    }
                }
            }
        }
        let [(at, val, ptr)] = stores[..] else {
            return Ok(None);
        };
        if self.whole(ptr) != Some(g) || self.ty(f, val) != Some(ty) {
            return Ok(None);
        }
        let cfg = Cfg::build(body, m)?;
        let dom = DomTree::compute(&cfg, m)?;
        let passed = body.blocks.iter().all(|(b, block)| {
            let last = block.inst_ids().last().and_then(|i| body.insts.get(i));
            !matches!(last.map(|i| &i.kind), Some(InstKind::Ret(_)))
                || !dom.is_reachable(b)
                || dom.dominates(at, b)
        });
        m.release(dom.ledger_bytes() + cfg.ledger_bytes());
        Ok(passed.then_some(val))
    }

    /// Whether every global of `stored` (each with the initializer that stores it) that
    /// initializer `at` of `order`, or a function it calls, names holds what it holds at the
    /// module's start once `at` runs: `at` itself only stores its own, and only loads what an
    /// earlier one stored. Each global is loaded whole.
    fn reads_what_is_stored(
        &self,
        (at, f): (usize, FuncId),
        stored: &BTreeMap<GlobalId, usize>,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        let mut seen = BTreeSet::from([f]);
        let mut work = vec![f];
        while let Some(g) = work.pop() {
            let Some(body) = self.body(g) else {
                return Ok(false);
            };
            for inst in body.insts.values() {
                m.tick(1)?;
                if let InstKind::Call(Call {
                    callee: Callee::Direct(callee),
                    ..
                }) = &inst.kind
                {
                    if seen.insert(*callee) {
                        work.push(*callee);
                    }
                }
                let load = matches!(inst.kind, InstKind::Load { .. });
                if load && self.whole_load(inst).is_none() {
                    return Ok(false);
                }
                let own = match &inst.kind {
                    InstKind::Store { ptr, .. } if g == f => Some(*ptr),
                    _ => None,
                };
                let mut fits = true;
                inst.kind.for_each_value(|v| {
                    let Value::Const(c) = v else { return };
                    if own == Some(v) {
                        return;
                    }
                    let Some(writer) = self.names(c, stored) else {
                        return;
                    };
                    fits &= writer < at && g == f && load;
                });
                if !fits {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// The last of the initializers that store a global constant `c` names.
    fn names(&self, c: ConstId, stored: &BTreeMap<GlobalId, usize>) -> Option<usize> {
        let mut last = None;
        let mut work = vec![c];
        while let Some(c) = work.pop() {
            let Some(k) = self.consts.get(c) else {
                continue;
            };
            if let Const::GlobalAddr(g) = &k.value {
                last = last.max(stored.get(g).copied());
            }
            work.extend_from_slice(k.value.children());
        }
        last
    }

    /// The loads of `body` of a whole global of `of`.
    fn loads(&self, body: &Body, of: &BTreeSet<GlobalId>) -> Vec<(InstId, GlobalId)> {
        let load = |(i, inst)| Some((i, self.whole_load(inst).filter(|g| of.contains(g))?));
        body.insts.iter().filter_map(load).collect()
    }

    /// The global whose whole value `inst` plainly loads.
    fn whole_load(&self, inst: &Inst) -> Option<GlobalId> {
        let InstKind::Load {
            ptr,
            volatile: false,
            atomic: None,
            ..
        } = inst.kind
        else {
            return None;
        };
        let whole = |g: &GlobalId| self.globals.get(*g).is_some_and(|g| g.value_ty == inst.ty);
        self.whole(ptr).filter(whole)
    }
}

/// Have each function of `parts` that loads a global of `unknown`, whose bytes the initializers
/// `order` (in the order they run) leave unknown, compute it. A global no function can compute is
/// left as it is.
pub(super) fn expand(
    parts: &mut ModuleParts,
    order: &[FuncId],
    unknown: &[GlobalId],
    m: &mut Meter,
) -> Result<(), Error> {
    let code = Code::of(parts);
    // The initializer that stores each global, the last where several do.
    let mut stored = BTreeMap::new();
    let mut several = BTreeSet::new();
    for (at, &f) in order.iter().enumerate() {
        let Some(globals) = code.stored(f, m)? else {
            return Ok(());
        };
        for g in globals {
            if stored.insert(g, at).is_some() {
                several.insert(g);
            }
        }
    }
    let unknown: BTreeSet<GlobalId> = unknown
        .iter()
        .copied()
        .filter(|g| !several.contains(g))
        .collect();
    // What the shader's functions load, then what computing that loads.
    let mut loads: BTreeMap<FuncId, Vec<(InstId, GlobalId)>> = BTreeMap::new();
    let mut work: Vec<GlobalId> = Vec::new();
    for (f, func) in parts.funcs.iter() {
        let Some(body) = func.body.as_deref().filter(|_| !order.contains(&f)) else {
            continue;
        };
        m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
        let found = Code::of(parts).loads(body, &unknown);
        if !found.is_empty() {
            work.extend(found.iter().map(|&(_, g)| g));
            loads.insert(f, found);
        }
    }
    let mut computed: BTreeMap<GlobalId, Option<FuncId>> = BTreeMap::new();
    while let Some(g) = work.pop() {
        if computed.contains_key(&g) {
            continue;
        }
        let value = match stored.get(&g) {
            Some(&at) => value_of(parts, (at, order), g, &stored, m)?,
            None => None,
        };
        computed.insert(g, value);
        if let Some(f) = value {
            let code = Code::of(parts);
            let found = code
                .body(f)
                .map(|body| code.loads(body, &unknown))
                .unwrap_or_default();
            work.extend(found.iter().map(|&(_, g)| g));
            loads.insert(f, found);
        }
    }
    for (f, found) in loads {
        let calls = |&(i, g): &(InstId, GlobalId)| Some((i, computed.get(&g).copied()??));
        let calls: Vec<(InstId, FuncId)> = found.iter().filter_map(calls).collect();
        if calls.is_empty() {
            continue;
        }
        let Some(body) = parts.funcs.get_mut(f).and_then(|f| f.body.as_mut()) else {
            return Err(invariant("a loading function without a body"));
        };
        m.charge(body.footprint())?;
        let body = Arc::make_mut(body);
        scoped(m, |m, held| {
            let mut edit = BodyEdit::keep_all(body, m, held)?;
            // The first load of each becomes the call, where the function starts.
            let mut first: BTreeMap<FuncId, InstId> = BTreeMap::new();
            for (i, value) in calls {
                match first.get(&value) {
                    Some(&call) => edit.replace(i, Value::Inst(call)),
                    None => {
                        first.insert(value, i);
                        let call = Call::plain(Callee::Direct(value), []);
                        edit.rewrite.insert(i, InstKind::Call(Box::new(call)));
                        edit.moved.insert(i, BlockId::new(0));
                    }
                }
            }
            apply(body, &edit, &|c| c, m)
        })?;
    }
    Ok(())
}

/// The instructions of `body` that `value` is computed with, itself included, where none is a PHI
/// and each stands after those it reads: every one then runs wherever `value` is computed.
fn straight(
    body: &Body,
    value: Value,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<BTreeSet<InstId>>, Error> {
    let mut needed = BTreeSet::new();
    let mut work = vec![value];
    let mut before = true;
    while let Some(v) = work.pop() {
        let Value::Inst(i) = v else { continue };
        if !needed.insert(i) {
            continue;
        }
        m.tick(1)?;
        m.hold::<InstId>(held, 3)?;
        let kind = body.insts.get(i).map(|i| &i.kind);
        let Some(kind) = kind.filter(|k| !matches!(k, InstKind::Phi { .. })) else {
            return Ok(None);
        };
        kind.for_each_value(|v| {
            before &= !matches!(v, Value::Inst(j) if j >= i);
            work.push(v);
        });
    }
    Ok(before.then_some(needed))
}

/// A function that answers what initializer `at` of `order` stores to `g`: the initializer's own
/// instructions, less what `g` does not need. `None` where the initializer is not one this pass
/// takes (the module docs).
fn value_of(
    parts: &mut ModuleParts,
    (at, order): (usize, &[FuncId]),
    g: GlobalId,
    stored: &BTreeMap<GlobalId, usize>,
    m: &mut Meter,
) -> Result<Option<FuncId>, Error> {
    let init = *order.get(at).ok_or_else(|| invariant("no initializer"))?;
    let code = Code::of(parts);
    let Some(body) = code.body(init) else {
        return Ok(None);
    };
    let Some(value) = code.only_store(init, body, g, m)? else {
        return Ok(None);
    };
    if !code.reads_what_is_stored((at, init), stored, m)? {
        return Ok(None);
    }
    let mut out = copied(body, m)?;
    scoped(m, |m, held| {
        let mut edit = BodyEdit::keep_all(&out, m, held)?;
        match straight(&out, value, m, held)? {
            // The value takes no turn: its instructions are a function of one block.
            Some(needed) => {
                let first = BlockId::new(0);
                let last = out.blocks.get(first).and_then(|b| b.inst_ids().last());
                let last = last.ok_or_else(|| invariant("a body without blocks"))?;
                edit.keep = out.blocks.ids().map(|b| b == first).collect();
                edit.delete = out.insts.ids().map(|i| i != last).collect();
                edit.rewrite.insert(last, InstKind::Ret(Some(value)));
                for (i, goes) in out.insts.ids().zip(&mut edit.delete) {
                    if needed.contains(&i) {
                        *goes = false;
                        edit.moved.insert(i, first);
                    }
                }
            }
            None => {
                let goes = |i: &Inst| !i.kind.is_terminator();
                edit.delete = out.insts.values().map(goes).collect();
                for (i, inst) in out.insts.iter() {
                    if matches!(inst.kind, InstKind::Ret(_)) {
                        edit.rewrite.insert(i, InstKind::Ret(Some(value)));
                    }
                }
                let rewrite = &edit.rewrite;
                let reads = |i: InstId, kind: &InstKind, read: &mut dyn FnMut(Value)| {
                    rewrite.get(&i).unwrap_or(kind).for_each_value(read)
                };
                keep_read(&out, &mut edit.delete, reads, m)?;
            }
        }
        apply(&mut out, &edit, &|c| c, m)
    })?;
    let ret = parts
        .globals
        .get(g)
        .ok_or_else(|| invariant("global out of range"))?
        .value_ty;
    let ty = parts.types.intern(
        Type::Function {
            ret,
            params: Box::new([]),
            vararg: false,
        },
        m,
    )?;
    let mut f = parts
        .funcs
        .get(init)
        .ok_or_else(|| invariant("function out of range"))?
        .clone();
    (f.ty, f.section, f.body) = (ty, None, Some(Arc::new(out)));
    parts.funcs.push(f, m).map(Some)
}
