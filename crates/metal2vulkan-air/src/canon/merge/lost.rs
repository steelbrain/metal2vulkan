//! Values that no longer dominate their readers, once calls have merged.
//!
//! An address computed from others (a `getelementptr` or a cast) is computed again in the reader's
//! block, so it stays an address of its own object and not a choice among some. A number, a vector
//! of numbers or a condition is stored in a variable where it is made and loaded by the blocks that
//! read it, and values no thread needs at once share one ([`Kept::of`]). Any other value comes
//! through PHIs, undefined where the way never passed its definition. An allocation of a constant
//! count moves to the entry's first block: a thread's memory lasts as long as the thread, whatever
//! block allocates it.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::canon::draft::{int, Draft};
use crate::canon::merge::own::holds;
use crate::canon::rewrite::{filled, hold, invariant};
use crate::error::Error;
use crate::graph::{Cfg, DomTree, Graph};
use crate::ir::{
    AddrSpace, BlockId, Body, CastOp, Const, Constant, FastMath, Idx, Inst, InstId, InstKind,
};
use crate::ir::{ModuleParts, Type, TypeId, Value};

/// The draft's blocks and the branches between them.
struct Branches(Vec<Vec<u32>>);

impl Graph for Branches {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.0.len()
    }

    fn entry(&self) -> u32 {
        0
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        self.0.get(node as usize).into_iter().flatten().copied()
    }
}

/// Where each value of the draft is made, and what its blocks dominate.
struct Homes {
    cfg: Cfg<u32>,
    doms: DomTree<u32>,
    /// Per instruction, its block.
    home: Vec<u32>,
}

impl Homes {
    /// The instruction `v` names, where its block does not dominate block `b`.
    fn lost(&self, v: Value, b: u32) -> Option<u32> {
        let Value::Inst(i) = v else {
            return None;
        };
        let home = self.home.get(i.index()).copied()?;
        (home != u32::MAX && !self.doms.dominates(home, b)).then_some(i.raw())
    }
}

/// Call `f` with each value `inst` reads and the block that must hold it: `inst`'s own, `b`, or for
/// a PHI's value the one it comes from. Of a PHI, only blocks a thread reaches.
fn reads(kind: &InstKind, b: u32, cfg: &Cfg<u32>, mut f: impl FnMut(Value, u32)) {
    match kind {
        InstKind::Phi { incoming, .. } => {
            for &(v, from) in incoming.iter() {
                if cfg.is_reachable(from.raw()) {
                    f(v, from.raw());
                }
            }
        }
        kind => kind.for_each_value(|v| f(v, b)),
    }
}

/// Give each reader in `d` the value it reads, where that value no longer dominates it. `old` is the
/// body `d` began as, whose instructions keep their numbers, and `onward` says of each block that goes
/// to a merged call where a thread went on in it, the call made.
pub(super) fn repair(
    d: &mut Draft,
    (old, onward): (&Body, &BTreeMap<u32, u32>),
    parts: &mut ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    raise_allocations(d, m, held)?;
    let homes = homes(d, m, held)?;
    // Each lost value, with the blocks that must start with it.
    let mut wanted: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut work: Vec<(u32, u32)> = Vec::new();
    for (b, block) in (0u32..).zip(&d.blocks) {
        if !homes.cfg.is_reachable(b) {
            continue;
        }
        for inst in block.iter().filter_map(|&i| d.insts.get(i as usize)) {
            m.tick(1)?;
            reads(&inst.kind, b, &homes.cfg, |v, at| {
                if let Some(i) = homes.lost(v, at) {
                    if wanted.entry(i).or_default().insert(at) {
                        work.push((i, at));
                    }
                }
            });
        }
    }
    if wanted.is_empty() {
        return Ok(());
    }
    let address: Vec<u32> = addresses(old, parts, m, held)?;
    let steps = |i: u32| address.get(i as usize).copied().unwrap_or(0);
    // An address computed again reads its operands there.
    while let Some((i, at)) = work.pop() {
        m.tick(1)?;
        let inst = d.insts.get(i as usize).filter(|_| steps(i) > 0);
        if let Some(inst) = inst {
            inst.kind.for_each_value(|v| {
                if let Some(of) = homes.lost(v, at) {
                    if wanted.entry(of).or_default().insert(at) {
                        work.push((of, at));
                    }
                }
            });
        }
    }
    let blocks: usize = wanted.values().map(BTreeSet::len).sum();
    hold(
        m,
        held,
        (wanted.len() + blocks) * std::mem::size_of::<[u32; 12]>(),
    )?;
    let mut starts: BTreeMap<(u32, u32), Value> = BTreeMap::new();
    let plain = wanted.iter().filter(|&(&i, _)| steps(i) == 0);
    let mut kept = Kept::of(plain, d, (&homes, onward), parts, m, held)?;
    // Per block, its new PHIs, and its addresses computed again, by their steps.
    let mut phis: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut again: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    for (&i, at) in &wanted {
        if steps(i) == 0 && kept.takes(i, at, d, parts, &mut starts, m, held)? {
            continue;
        }
        if steps(i) == 0 {
            through_phis(i, at, d, &homes, parts, (&mut starts, &mut phis), m, held)?;
            continue;
        }
        let inst = d.insts.get(i as usize).cloned();
        let Inst { ty, kind } = inst.ok_or_else(|| invariant("an address out of range"))?;
        for &at in at {
            let copy = d.make(ty, kind.clone(), m, held)?;
            starts.insert((i, at), Value::Inst(InstId::new(copy)));
            again.entry(at).or_default().push((steps(i), copy));
        }
    }
    let read = |v: &mut Value, at: u32| {
        if let Some(&start) = (homes.lost(*v, at)).and_then(|i| starts.get(&(i, at))) {
            *v = start;
        }
    };
    for (b, block) in (0u32..).zip(&d.blocks) {
        for &i in block {
            m.tick(1)?;
            let Some(inst) = d.insts.get_mut(i as usize) else {
                continue;
            };
            match &mut inst.kind {
                InstKind::Phi { incoming, .. } => {
                    for (v, from) in incoming.iter_mut() {
                        read(v, from.raw());
                    }
                }
                kind => kind.for_each_value_mut(|v| read(v, b)),
            }
        }
    }
    for (&at, copies) in &mut again {
        copies.sort_unstable();
        for &(_, copy) in copies.iter() {
            m.tick(1)?;
            if let Some(inst) = d.insts.get_mut(copy as usize) {
                inst.kind.for_each_value_mut(|v| read(v, at));
            }
        }
    }
    for (b, block) in (0u32..).zip(&mut d.blocks) {
        let (phis, again) = (phis.get(&b), again.get(&b));
        if phis.is_none() && again.is_none() {
            continue;
        }
        let is_phi = |&i: &u32| {
            let kind = d.insts.get(i as usize).map(|i| &i.kind);
            matches!(kind, Some(InstKind::Phi { .. }))
        };
        let old = block.iter().take_while(|i| is_phi(i)).count();
        let copies = again.into_iter().flatten().map(|&(_, copy)| copy);
        let new: Vec<u32> = (phis.into_iter().flatten().copied())
            .chain(copies)
            .collect();
        hold(m, held, new.len() * std::mem::size_of::<u32>())?;
        block.splice(old..old, new);
    }
    kept.placed(d, &homes, m, held)
}

/// Values kept in variables of the thread's own: each stored where it is made, and loaded by the
/// blocks that read it.
#[derive(Default)]
struct Kept {
    /// Per value, its variable.
    variables: BTreeMap<u32, u32>,
    /// Per value, what stores it.
    stores: BTreeMap<u32, Vec<u32>>,
    /// Per block, what loads its values.
    loads: BTreeMap<u32, Vec<u32>>,
}

impl Kept {
    /// A variable for each of the values `wanted` lists with the blocks that start with it, where
    /// memory can hold it.
    ///
    /// Two values share a variable where no thread needs both at once. What a thread needs follows
    /// from the body before the calls merged, whose paths are the ones it still takes: a value is
    /// alive from where it is made to the last block that starts with it, and two values are apart
    /// where one is made while the other is alive. In the merged body every value kept over any of
    /// the calls would seem alive over all of them.
    fn of<'a>(
        wanted: impl Iterator<Item = (&'a u32, &'a BTreeSet<u32>)>,
        d: &mut Draft,
        (homes, onward): (&Homes, &BTreeMap<u32, u32>),
        parts: &mut ModuleParts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Kept, Error> {
        let mut values: Vec<(u32, u32, TypeId, &BTreeSet<u32>)> = Vec::new();
        for (&i, at) in wanted {
            let ty = d.insts.get(i as usize).map(|i| i.ty);
            let ty = ty.ok_or_else(|| invariant("a value out of range"))?;
            let home = homes.home.get(i as usize).copied();
            let home = home.ok_or_else(|| invariant("a value without its block"))?;
            if holds(ty, parts) || parts.types.get(ty) == Some(&Type::Int(1)) {
                values.push((home, i, ty, at));
            }
        }
        values.sort_unstable_by_key(|&(home, i, ..)| (homes.cfg.rpo_number(home), i));
        let mut before: Vec<Vec<u32>> = vec![Vec::new(); d.blocks.len()];
        hold(m, held, d.blocks.len() * std::mem::size_of::<[u64; 4]>())?;
        for b in homes.cfg.rpo() {
            m.tick(1)?;
            let mut leads = |to: u32| {
                if let Some(before) = before.get_mut(to as usize) {
                    before.push(b);
                }
            };
            match onward.get(&b) {
                Some(&to) => leads(to),
                None => homes.cfg.successors(b).for_each(leads),
            }
        }
        // Per block that makes a value, the values alive at its end, one bit each.
        let words = values.len().div_ceil(64);
        let mut alive: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        for &(home, ..) in &values {
            if let std::collections::btree_map::Entry::Vacant(row) = alive.entry(home) {
                hold(m, held, (words + 6) * std::mem::size_of::<u64>())?;
                row.insert(vec![0; words]);
            }
        }
        let mut seen = filled(m, held, d.blocks.len(), usize::MAX)?;
        for (n, &(home, _, _, at)) in values.iter().enumerate() {
            let mut open: Vec<u32> = at.iter().copied().collect();
            while let Some(b) = open.pop() {
                for &from in before.get(b as usize).into_iter().flatten() {
                    m.tick(1)?;
                    if let Some(word) = alive.get_mut(&from).and_then(|row| row.get_mut(n / 64)) {
                        *word |= 1 << (n % 64);
                    }
                    let seen = seen.get_mut(from as usize);
                    let new = seen.is_some_and(|seen| {
                        let new = *seen != n;
                        *seen = n;
                        new
                    });
                    if new && from != home && !at.contains(&from) {
                        open.push(from);
                    }
                }
            }
        }
        let with = |a: usize, b: usize| {
            let home = values.get(a).map(|&(home, ..)| home);
            let row = home.and_then(|home| alive.get(&home));
            row.and_then(|row| row.get(b / 64))
                .is_some_and(|word| word >> (b % 64) & 1 == 1)
        };
        let space = AddrSpace::Thread;
        let ptr = parts.types.intern(Type::Ptr { space }, m)?;
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let one = int(parts, i32t, 1, m)?;
        let mut kept = Kept::default();
        // Per type, its variables, each with the values it keeps.
        let mut made: BTreeMap<TypeId, Vec<(u32, Vec<usize>)>> = BTreeMap::new();
        for (n, &(_, i, ty, _)) in values.iter().enumerate() {
            let ty = match holds(ty, parts) {
                true => ty,
                false => i32t,
            };
            let made = made.entry(ty).or_default();
            let mut free = None;
            for (at, (_, others)) in made.iter().enumerate() {
                m.tick(u32::try_from(others.len()).unwrap_or(u32::MAX))?;
                if !others.iter().any(|&other| with(n, other) || with(other, n)) {
                    free = Some(at);
                    break;
                }
            }
            hold(m, held, std::mem::size_of::<[u64; 8]>())?;
            let variable = match free.and_then(|at| made.get_mut(at)) {
                Some((variable, others)) => {
                    others.push(n);
                    *variable
                }
                None => {
                    let variable = d.make(ptr, InstKind::alloca(ty, one, None), m, held)?;
                    made.push((variable, vec![n]));
                    variable
                }
            };
            kept.variables.insert(i, variable);
        }
        Ok(kept)
    }

    /// Keep value `i` for the blocks `at`, where it has a variable.
    fn takes(
        &mut self,
        i: u32,
        at: &BTreeSet<u32>,
        d: &mut Draft,
        parts: &mut ModuleParts,
        starts: &mut BTreeMap<(u32, u32), Value>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        let Some(&variable) = self.variables.get(&i) else {
            return Ok(false);
        };
        let ty = d.insts.get(i as usize).map(|i| i.ty);
        let ty = ty.ok_or_else(|| invariant("a value out of range"))?;
        let void = parts.types.intern(Type::Void, m)?;
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let place = Value::Inst(InstId::new(variable));
        let as_is = holds(ty, parts);
        let mut value = Value::Inst(InstId::new(i));
        let mut stores = Vec::with_capacity(2);
        if !as_is {
            let wide = d.make(i32t, InstKind::cast(CastOp::ZExt, value), m, held)?;
            stores.push(wide);
            value = Value::Inst(InstId::new(wide));
        }
        stores.push(d.make(void, InstKind::store(value, place, None), m, held)?);
        hold(m, held, (at.len() + 2) * std::mem::size_of::<[u32; 12]>())?;
        self.stores.insert(i, stores);
        for &b in at {
            let of = if as_is { ty } else { i32t };
            let mut load = d.make(of, InstKind::load(place, None), m, held)?;
            let loads = self.loads.entry(b).or_default();
            loads.push(load);
            if !as_is {
                let wide = Value::Inst(InstId::new(load));
                load = d.make(ty, InstKind::cast(CastOp::Trunc, wide), m, held)?;
                loads.push(load);
            }
            starts.insert((i, b), Value::Inst(InstId::new(load)));
        }
        Ok(true)
    }

    /// Place what keeps the values: the variables in the entry's first block, each load at its
    /// block's start, and each store after what it stores.
    fn placed(
        self,
        d: &mut Draft,
        homes: &Homes,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let phis = |d: &Draft, block: &[u32]| {
            let phi = |&&i: &&u32| {
                let kind = d.insts.get(i as usize).map(|i| &i.kind);
                matches!(kind, Some(InstKind::Phi { .. }))
            };
            block.iter().take_while(phi).count()
        };
        let made = self
            .stores
            .keys()
            .filter_map(|&i| homes.home.get(i as usize));
        let blocks: BTreeSet<u32> = made.chain(self.loads.keys()).copied().collect();
        for b in blocks {
            let block = (d.blocks.get(b as usize)).ok_or_else(|| invariant("a block"))?;
            let first = phis(d, block);
            let of = |i: &u32| self.stores.get(i).into_iter().flatten().copied();
            let mut new = Vec::with_capacity(block.len());
            let (starts, rest) = block.split_at(first);
            new.extend_from_slice(starts);
            // A PHI may be stored where a value was that this block still loads.
            new.extend(self.loads.get(&b).into_iter().flatten().copied());
            new.extend(starts.iter().flat_map(of));
            for i in rest {
                m.tick(1)?;
                new.push(*i);
                new.extend(of(i));
            }
            hold(m, held, new.len() * std::mem::size_of::<u32>())?;
            if let Some(block) = d.blocks.get_mut(b as usize) {
                *block = new;
            }
        }
        if let Some(block) = d.blocks.first_mut() {
            let all: BTreeSet<u32> = self.variables.values().copied().collect();
            block.splice(0..0, all);
        }
        Ok(())
    }
}

/// Move each allocation of a constant count to the first block.
fn raise_allocations(d: &mut Draft, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let Draft { insts, blocks, .. } = d;
    let raised = |&i: &u32| {
        let kind = insts.get(i as usize).map(|i| &i.kind);
        matches!(
            kind,
            Some(InstKind::Alloca {
                count: Value::Const(_),
                ..
            })
        )
    };
    let Some((first, rest)) = blocks.split_first_mut() else {
        return Ok(());
    };
    let mut all: Vec<u32> = Vec::new();
    for block in rest {
        m.tick(u32::try_from(block.len()).unwrap_or(u32::MAX))?;
        all.extend(block.iter().copied().filter(raised));
        block.retain(|i| !raised(i));
    }
    hold(m, held, all.len() * std::mem::size_of::<u32>())?;
    first.splice(0..0, all);
    Ok(())
}

/// Where each value of `d` is made.
fn homes(d: &Draft, m: &mut Meter, held: &mut usize) -> Result<Homes, Error> {
    let mut next = Vec::with_capacity(d.blocks.len());
    let mut home = filled(m, held, d.insts.len(), u32::MAX)?;
    for (b, block) in (0u32..).zip(&d.blocks) {
        let end = block.last().and_then(|&i| d.insts.get(i as usize));
        let end = end.ok_or_else(|| invariant("a block without an end"))?;
        let to: Vec<u32> = end.kind.successors().map(|b| b.raw()).collect();
        hold(m, held, std::mem::size_of_val::<[u32]>(&to) + 24)?;
        next.push(to);
        for &i in block {
            m.tick(1)?;
            if let Some(slot) = home.get_mut(i as usize) {
                *slot = b;
            }
        }
    }
    let cfg = Cfg::build(&Branches(next), m)?;
    let doms = DomTree::compute(&cfg, m)?;
    *held += cfg.ledger_bytes() + doms.ledger_bytes();
    Ok(Homes { cfg, doms, home })
}

/// Per instruction of `body`, 0, or of an address computed from others how many such addresses in a
/// row it takes, itself included.
fn addresses(
    body: &Body,
    parts: &ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<u32>, Error> {
    let cfg = Cfg::build(body, m)?;
    let mut steps = filled(m, held, body.insts.len(), 0u32)?;
    let pointer = |ty: TypeId| matches!(parts.types.get(ty), Some(Type::Ptr { .. }));
    // In an order that has each value before its readers.
    for b in cfg.rpo() {
        for (i, inst) in body.block_insts(b) {
            m.tick(1)?;
            let computed = matches!(inst.kind, InstKind::Gep { .. } | InstKind::Cast { .. });
            if !computed || !pointer(inst.ty) {
                continue;
            }
            let mut most = 0;
            inst.kind.for_each_value(|v| {
                if let Value::Inst(of) = v {
                    most = steps.get(of.index()).copied().unwrap_or(0).max(most);
                }
            });
            if let Some(slot) = steps.get_mut(i.index()) {
                *slot = most + 1;
            }
        }
    }
    m.release(cfg.ledger_bytes());
    Ok(steps)
}

/// What the blocks `at` start with of value `i`, which reaches them through PHIs.
fn through_phis(
    i: u32,
    at: &BTreeSet<u32>,
    d: &mut Draft,
    homes: &Homes,
    parts: &mut ModuleParts,
    (starts, phis): (
        &mut BTreeMap<(u32, u32), Value>,
        &mut BTreeMap<u32, Vec<u32>>,
    ),
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let cfg = &homes.cfg;
    let made = homes.home.get(i as usize).copied();
    let ty = d.insts.get(i as usize).map(|i| i.ty);
    let (Some(made), Some(ty)) = (made, ty) else {
        return Err(invariant("a value out of range"));
    };
    let value = Const::Undef;
    let undefined = Value::Const(parts.consts.intern(Constant { ty, value }, m)?);
    // The blocks that need it at their start, in reverse postorder: a block after what leads to it
    // but for the edges back.
    let mut need: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut work: Vec<u32> = at.iter().copied().collect();
    while let Some(b) = work.pop() {
        m.tick(1)?;
        let Some(order) = cfg.rpo_number(b).filter(|_| b != made) else {
            continue;
        };
        if need.insert((order, b)) {
            work.extend(cfg.predecessors(b));
        }
    }
    let mut start: BTreeMap<u32, Value> = BTreeMap::new();
    let end = |start: &BTreeMap<u32, Value>, b: u32| match b == made {
        true => Some(Value::Inst(InstId::new(i))),
        false => start.get(&b).copied(),
    };
    let mut open: Vec<(u32, u32)> = Vec::new();
    for &(_, b) in &need {
        let mut from = cfg.predecessors(b).filter(|&p| cfg.is_reachable(p));
        let one = from.next().and_then(|p| end(&start, p));
        let v = match one.filter(|&v| from.all(|p| end(&start, p) == Some(v))) {
            Some(v) => v,
            None if b == cfg.entry() => undefined,
            None => {
                let (incoming, fmf) = (Box::default(), FastMath::NONE);
                let phi = d.make(ty, InstKind::Phi { incoming, fmf }, m, held)?;
                phis.entry(b).or_default().push(phi);
                open.push((b, phi));
                Value::Inst(InstId::new(phi))
            }
        };
        start.insert(b, v);
    }
    for (b, phi) in open {
        let of = |p: u32| (end(&start, p).unwrap_or(undefined), BlockId::new(p));
        let list: Box<[(Value, BlockId)]> = cfg.predecessors(b).map(of).collect();
        m.tick(u32::try_from(list.len()).unwrap_or(u32::MAX))?;
        hold(m, held, std::mem::size_of_val::<[(Value, BlockId)]>(&list))?;
        if let Some(InstKind::Phi { incoming, .. }) =
            (d.insts.get_mut(phi as usize)).map(|i| &mut i.kind)
        {
            *incoming = list;
        }
    }
    for &b in at {
        let v = start.get(&b).copied();
        starts.insert(
            (i, b),
            v.ok_or_else(|| invariant("a block without its start"))?,
        );
    }
    Ok(())
}
