//! Thread-memory fields several stores write, read as values.
//!
//! A `?:` over structs, a variable an `if` or a loop writes, and every local of a function its
//! compiler did not optimize are stack allocations with a store on each way to a load. After
//! [`forward`](super::forward) has read what one store wrote, this pass reads each field that is
//! left as LLVM's promotion to registers does: a load is the value of the store the run passed
//! last, which is a PHI where ways with different stores meet. A field is the bytes several
//! accesses of an object ([`Object`]) share, and it is read as a value when
//!
//! - no memory call reads the object, nor a load that may read any byte of it, no memory call writes
//!   the field's bytes, and they lie in no array of it that the run indexes;
//! - each of its accesses covers exactly the field, and all are of one type; and
//! - that type is a scalar or a vector of numbers, and no store writes a pointer's bits, or a
//!   pointer to memory that is no thread's (a buffer's, a payload's, or a texture or sampler
//!   handle). A pointer picked by the run between thread objects would leave them no typed form,
//!   so a field of those stays in memory; one a function's address is stored in holds functions
//!   alone, and is read.
//!
//! A load that a way reaches without a store reads bytes no store wrote, which Metal leaves
//! undefined: it reads zero there.
//!
//! A PHI is a move on each way and a read, and a field live through many meeting ways may need more
//! of them than it has accesses. Such a field stays in memory: what reads as values is never more
//! than it was. A payload's pointer is read whatever it needs, as thread memory holds none.
//!
//! The PHIs are those of the pruned form, for a graph every loop of which has one entry: a block
//! gets one for a field only where two of its predecessors end with different values and a load may
//! still read the field. The walk goes back from the loads to the stores that reach them, so its
//! work is the blocks a field is live through; past [`MAX_WALKED`] such blocks a function's other
//! fields stay in memory.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::Cfg;
use crate::ir::{
    AddrSpace, BlockId, Body, CastOp, Const, Constant, FastMath, Inst, InstId, InstKind,
};
use crate::ir::{Idx, ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::devirt::is_fn_ptr;
use super::forward::{objects_of, past_index, Cx, Object};
use super::rewrite::{filled, grown, invariant, push, scoped, Growth};

/// The most predecessor edges the walks of a function's fields cross.
const MAX_WALKED: usize = 1 << 22;

/// The number of no field.
const NONE: u32 = u32::MAX;

/// One access of a field: a load, or a store with its value.
#[derive(Clone, Copy, Debug)]
struct Access {
    at: u64,
    len: u64,
    ty: Option<TypeId>,
    inst: InstId,
    store: Option<Value>,
}

/// What a block is to the field at hand; of a field before it where `field` is not its number.
#[derive(Clone, Copy, Debug)]
struct Block {
    field: u32,
    /// A load of it, or a way to one, reads what the field holds where the block starts.
    live: bool,
    /// The block's own PHI is what the field holds where it starts.
    phi: bool,
    /// What its last store of the field leaves.
    leaves: Option<Value>,
    /// What the field holds where it starts, once known.
    starts: Option<Value>,
}

/// Whether `body` has thread memory of its own.
pub(super) fn has_memory(body: &Body) -> bool {
    let alloca = |i: &Inst| matches!(i.kind, InstKind::Alloca { .. });
    body.insts.values().any(alloca)
}

/// The body with every load of a field the module docs name read as a value, and the stores and
/// objects that leaves unread removed, or `None` where that changes nothing; `layouts` are its
/// types' and `params` type its arguments.
pub(super) fn promoted(
    body: &Body,
    parts: &mut ModuleParts,
    (layouts, params): (&TypeLayouts, &[TypeId]),
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    scoped(m, |m, held| {
        let cx = Cx {
            body,
            parts,
            layouts,
            params,
        };
        let (objects, _) = objects_of(cx, m, held)?;
        read(body, parts, (layouts, params), objects, m, held)
    })
}

/// [`promoted`] of a body whose objects are `objects`, its tables charged to `held`.
pub(super) fn read(
    body: &Body,
    parts: &mut ModuleParts,
    (layouts, params): (&TypeLayouts, &[TypeId]),
    mut objects: Vec<Object>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    // A load that may read any byte needs every store there is.
    objects.retain(|o| {
        !(o.out || o.copied || o.read_somewhere) && o.bytes.is_some() && !o.writes.is_empty()
    });
    // What a load no store comes before reads, of each type a field may have.
    let mut zeros: BTreeMap<TypeId, Value> = BTreeMap::new();
    for &(_, _, ty) in objects.iter().flat_map(|o| &o.loads) {
        m.tick(1)?;
        if (is_read(parts, ty) || is_fn_ptr(parts, ty)) && !zeros.contains_key(&ty) {
            let value = Const::Null;
            let zero = parts.consts.intern(Constant { ty, value }, m)?;
            zeros.insert(ty, Value::Const(zero));
        }
    }
    if zeros.is_empty() {
        return Ok(None);
    }
    let cx = Cx {
        body,
        parts,
        layouts,
        params,
    };
    match plan(cx, &objects, &zeros, m, held)? {
        Some(growth) => grown(body, &growth, m).map(Some),
        None => Ok(None),
    }
}

/// Decide every field of `objects`; `None` when none is read as a value.
fn plan(
    cx: Cx<'_>,
    objects: &[Object],
    zeros: &BTreeMap<TypeId, Value>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Growth>, Error> {
    let cfg = Cfg::build(cx.body, m)?;
    *held += cfg.ledger_bytes();
    let never = Block {
        field: NONE,
        live: false,
        phi: false,
        leaves: None,
        starts: None,
    };
    let mut walk = Walk {
        cx,
        at: Blocks {
            blocks: filled(m, held, cx.body.blocks.len(), never)?,
            field: 0,
        },
        cfg,
        live: Vec::new(),
        exposed: Vec::new(),
        answers: Vec::new(),
        walked: 0,
        out: Growth::of(cx.body, m, held)?,
    };
    let mut accesses: Vec<Access> = Vec::new();
    let mut changed = false;
    for o in objects {
        m.tick(1)?;
        accesses.clear();
        for w in &o.writes {
            let (inst, store) = w.store.map_or((o.inst, None), |(i, v)| (i, Some(v)));
            let a = Access {
                at: w.at,
                len: w.len,
                ty: store.and_then(|v| cx.ty_of(v)),
                inst,
                store,
            };
            push(&mut accesses, a, m, held)?;
        }
        for &(inst, at, ty) in &o.loads {
            let a = Access {
                at,
                len: cx.layouts.store_size(ty).unwrap_or(u64::MAX),
                ty: Some(ty),
                inst,
                store: None,
            };
            push(&mut accesses, a, m, held)?;
        }
        changed |= object(o, &mut accesses, &mut walk, zeros, m, held)?;
    }
    Ok(changed.then_some(walk.out))
}

/// Decide the fields of object `o`, whose accesses are `accesses`. Says whether one is read as a
/// value.
fn object(
    o: &Object,
    accesses: &mut [Access],
    walk: &mut Walk<'_>,
    zeros: &BTreeMap<TypeId, Value>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let n = u32::try_from(accesses.len()).unwrap_or(u32::MAX);
    m.tick(n.saturating_mul(u32::BITS - n.leading_zeros()))?;
    accesses.sort_unstable_by_key(|a| (a.at, a.inst));
    // An access of a member names it by an address of its own.
    let member = !matches!(walk.cx.body.insts.get(o.inst).map(|i| &i.kind),
        Some(&InstKind::Alloca { ty, .. }) if is_read(walk.cx.parts, ty));
    let each = if member { 2 } else { 1 };
    let (mut start, mut changed, mut all) = (0usize, false, o.indexed.is_empty());
    while let Some(first) = accesses.get(start) {
        // The accesses that share bytes with the first, or with one that does.
        let (mut end, mut last) = (start, first.at.saturating_add(first.len));
        while let Some(a) = accesses.get(end).filter(|a| end == start || a.at < last) {
            last = last.max(a.at.saturating_add(a.len));
            end += 1;
        }
        let field = accesses.get(start..end).unwrap_or(&[]);
        if o.indexes(first.at, last.saturating_sub(first.at)) {
            (start, all) = (end, false);
            continue;
        }
        // A field no load reads needs no type: its stores go with the object, or stay.
        let ty = value_type(walk.cx, field);
        let each = match ty.and_then(|ty| walk.cx.parts.types.get(ty)) {
            Some(Type::Ptr {
                space: AddrSpace::ObjectData,
            }) => usize::MAX,
            _ => each,
        };
        match ty.and_then(|ty| Some((ty, *zeros.get(&ty)?))) {
            Some(ty) if walk.walked < MAX_WALKED => match walk.read(field, ty, each, m, held)? {
                true => changed = true,
                false => all = false,
            },
            _ => all &= field.iter().all(|a| a.store.is_some()),
        }
        start = end;
    }
    if all && changed {
        for &i in o.owned.iter().chain([&o.inst]) {
            walk.out.delete(i);
        }
    }
    Ok(changed)
}

/// Whether type `ty` is a scalar or a vector of numbers.
pub(super) fn is_value(parts: &ModuleParts, ty: TypeId) -> bool {
    let number = |t| {
        use Type::{BFloat, Double, Float, Half, Int};
        matches!(
            parts.types.get(t),
            Some(Int(_) | Half | BFloat | Float | Double)
        )
    };
    number(ty) || matches!(parts.types.get(ty), Some(&Type::Vector { elem, .. }) if number(elem))
}

/// Whether a field of type `ty` may be read as a value: numbers, and pointers to memory that is no
/// thread's (the module docs).
fn is_read(parts: &ModuleParts, ty: TypeId) -> bool {
    use AddrSpace::{Constant, Device, ObjectData, Threadgroup};
    is_value(parts, ty)
        || matches!(parts.types.get(ty), Some(Type::Ptr { space })
            if matches!(space, Constant | Device | ObjectData | Threadgroup))
}

/// The type `field`, the accesses that share its bytes, is read as a value of (module docs).
fn value_type(cx: Cx<'_>, field: &[Access]) -> Option<TypeId> {
    let first = field.first()?;
    let ty = first.ty.filter(|&ty| {
        is_read(cx.parts, ty)
            || is_fn_ptr(cx.parts, ty)
                && field
                    .iter()
                    .filter_map(|a| a.store)
                    .any(|v| is_function((cx.body, cx.parts, cx.params), v))
    })?;
    let bits = |a: &Access| match a.store {
        Some(Value::Inst(i)) => matches!(
            cx.body.insts.get(i).map(|i| &i.kind),
            Some(InstKind::Cast {
                op: CastOp::PtrToInt,
                ..
            })
        ),
        _ => false,
    };
    let same = |a: &Access| a.at == first.at && a.len == first.len && a.ty == Some(ty);
    field.iter().all(|a| same(a) && !bits(a)).then_some(ty)
}

/// The most values [`is_function`] looks at.
const LOOKED_AT: usize = 32;

/// Whether thread pointer `v` is a function's: its address, a choice of one, or a pointer that a
/// program's constant holds, as such a constant holds no other thread pointer. A choice of choices
/// is looked through as far as [`LOOKED_AT`] values.
pub(super) fn is_function(
    (body, parts, params): (&Body, &ModuleParts, &[TypeId]),
    v: Value,
) -> bool {
    let mut seen = [v; LOOKED_AT];
    let (mut at, mut end) = (0, 1);
    while let Some(&v) = seen.get(at).filter(|_| at < end) {
        at += 1;
        let mut look = |v: Value| {
            let known = seen.get(..end).is_some_and(|s| s.contains(&v));
            if let (false, Some(next)) = (known, seen.get_mut(end)) {
                *next = v;
                end += 1;
            }
        };
        match v {
            Value::Const(c) => {
                if matches!(
                    parts.consts.get(c).map(|k| &k.value),
                    Some(Const::FuncAddr(_))
                ) {
                    return true;
                }
            }
            Value::Arg(_) => {}
            Value::Inst(i) => match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Phi { incoming, .. }) => incoming.iter().for_each(|(v, _)| look(*v)),
                Some(InstKind::Select { t, f, .. }) => {
                    look(*t);
                    look(*f);
                }
                Some(InstKind::Load { ptr, .. }) => {
                    let space = body.value_ty(&parts.consts, params, *ptr);
                    let space = space.and_then(|t| parts.types.ptr_space(t));
                    if space == Some(AddrSpace::Constant) {
                        return true;
                    }
                }
                _ => {}
            },
        }
    }
    false
}

/// The walk of one field after another over the body's blocks.
struct Walk<'a> {
    cx: Cx<'a>,
    cfg: Cfg<BlockId>,
    at: Blocks,
    /// The blocks the field at hand is live into.
    live: Vec<BlockId>,
    /// Its loads that no store of their block comes before, with their block.
    exposed: Vec<(InstId, BlockId)>,
    /// What each of its loads is read as, where it is read as a value.
    answers: Vec<(InstId, Value)>,
    /// The predecessor edges crossed so far.
    walked: usize,
    /// What is decided.
    out: Growth,
}

/// What each block is to the field at hand.
struct Blocks {
    blocks: Vec<Block>,
    /// The number of the field at hand.
    field: u32,
}

impl Blocks {
    /// What block `b` is to the field at hand.
    fn block(&mut self, b: BlockId) -> Result<&mut Block, Error> {
        let field = self.field;
        let block = self.blocks.get_mut(b.index()).ok_or_else(past_index)?;
        if block.field != field {
            *block = Block {
                field,
                live: false,
                phi: false,
                leaves: None,
                starts: None,
            };
        }
        Ok(block)
    }

    /// What the field at hand holds at the end of `b`, as far as known.
    fn end(&mut self, b: BlockId) -> Result<Option<Value>, Error> {
        let block = *self.block(b)?;
        Ok(block.leaves.or(block.starts))
    }

    /// The field at hand is live into `b`, one of `live` from here on.
    fn lives(
        &mut self,
        b: BlockId,
        live: &mut Vec<BlockId>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let block = self.block(b)?;
        if !block.live {
            block.live = true;
            push(live, b, m, held)?;
        }
        Ok(())
    }
}

impl Walk<'_> {
    /// Read each load of `field`, of type `ty` with zero `zero`, as the value that reaches it, and
    /// remove its stores, where its PHIs are no more than its accesses, each counted `each` times.
    /// Says whether it did.
    fn read(
        &mut self,
        field: &[Access],
        (ty, zero): (TypeId, Value),
        each: usize,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        self.live.clear();
        self.exposed.clear();
        self.answers.clear();
        // Within a block, a load reads the store before it.
        let mut at: Option<(BlockId, InstId, Option<Value>)> = None;
        for a in field {
            m.tick(1)?;
            let (b, end, now) = match at {
                Some((b, end, now)) if a.inst < end => (b, end, now),
                _ => {
                    let b = (self.cx.body.block_of(a.inst))
                        .ok_or_else(|| invariant("an access in no block"))?;
                    let end = self.cx.body.blocks.get(b).map(|b| b.end);
                    (b, end.ok_or_else(past_index)?, None)
                }
            };
            let now = match (a.store, now) {
                (Some(v), _) => {
                    self.at.block(b)?.leaves = Some(v);
                    Some(v)
                }
                (None, Some(now)) => {
                    push(&mut self.answers, (a.inst, now), m, held)?;
                    Some(now)
                }
                (None, None) => {
                    push(&mut self.exposed, (a.inst, b), m, held)?;
                    self.at.lives(b, &mut self.live, m, held)?;
                    None
                }
            };
            at = Some((b, end, now));
        }
        self.walk_back(m, held)?;
        let before = self.out.all_made().end;
        self.settle((ty, zero), m, held)?;
        let kept = self.enter(before, zero, m, held)?;
        let read = kept <= field.len().saturating_mul(each);
        if read {
            for a in field.iter().filter(|a| a.store.is_some()) {
                self.out.delete(a.inst);
            }
            for &(load, v) in &self.answers {
                self.out.replace(load, v);
            }
            for &(load, b) in &self.exposed {
                m.tick(1)?;
                let starts = self.at.block(b)?.starts;
                self.out.replace(load, starts.unwrap_or(zero));
            }
        } else {
            self.out.unmake(before);
        }
        self.at.field = (self.at.field.checked_add(1)).ok_or_else(past_index)?;
        Ok(read)
    }

    /// Find every block the field at hand is live into: from those of its exposed loads back to
    /// the stores.
    fn walk_back(&mut self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        let mut next = 0usize;
        while let Some(&b) = self.live.get(next) {
            next += 1;
            for p in self.cfg.predecessors(b) {
                m.tick(1)?;
                self.walked += 1;
                if self.cfg.is_reachable(p) && self.at.block(p)?.leaves.is_none() {
                    self.at.lives(p, &mut self.live, m, held)?;
                }
            }
        }
        Ok(())
    }

    /// Find what the field at hand holds where each block it is live into starts. A block whose
    /// predecessors end with different values gets a PHI, of type `ty`; the entry starts with
    /// `zero`.
    fn settle(
        &mut self,
        (ty, zero): (TypeId, Value),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let cfg = &self.cfg;
        (self.live).sort_unstable_by_key(|&b| cfg.rpo_number(b).unwrap_or(NONE));
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &self.live {
                m.tick(1)?;
                let block = *self.at.block(b)?;
                if block.phi {
                    continue;
                }
                let mut one = (b == cfg.entry()).then_some(zero);
                let mut differ = false;
                for p in cfg.predecessors(b).filter(|&p| cfg.is_reachable(p)) {
                    m.tick(1)?;
                    if let Some(ends) = self.at.end(p)? {
                        differ |= *one.get_or_insert(ends) != ends;
                    }
                }
                if differ {
                    let kind = InstKind::Phi {
                        incoming: Box::new([]),
                        fmf: FastMath::default(),
                    };
                    let phi = self.out.make(b, Inst { ty, kind }, m, held)?;
                    one = Some(Value::Inst(phi));
                }
                if one != block.starts {
                    let block = self.at.block(b)?;
                    (block.starts, block.phi) = (one, differ);
                    changed = true;
                }
            }
        }
        Ok(())
    }

    /// Give the PHIs made from number `before` on their entries, and read as its value each that
    /// one value alone reaches. Says how many moves the others are: one an entry, and one to read
    /// it.
    fn enter(
        &mut self,
        before: usize,
        zero: Value,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<usize, Error> {
        let made = before..self.out.all_made().end;
        for n in made.clone() {
            let phi = InstId::from_index(n).ok_or_else(past_index)?;
            let b = self.out.made(phi).ok_or_else(past_index)?.0;
            let mut entries = Vec::with_capacity(self.cfg.predecessors(b).len());
            for from in self.cfg.predecessors(b) {
                m.tick(1)?;
                entries.push((self.at.end(from)?.unwrap_or(zero), from));
            }
            self.out.enter(phi, entries, m, held)?;
        }
        // A loop's PHI that only itself and one value reach is that value, and may leave another
        // PHI with one.
        let mut changed = true;
        while changed {
            changed = false;
            for n in made.clone() {
                let phi = InstId::from_index(n).ok_or_else(past_index)?;
                let me = Value::Inst(phi);
                let Some((_, inst)) = self.out.made(phi) else {
                    return Err(past_index());
                };
                let InstKind::Phi { incoming, .. } = &inst.kind else {
                    return Err(invariant("a new PHI that is none"));
                };
                if self.out.follow(me, m)? != me {
                    continue;
                }
                let mut one: Option<Value> = None;
                let mut differ = false;
                for &(v, _) in incoming {
                    let v = self.out.follow(v, m)?;
                    differ |= v != me && *one.get_or_insert(v) != v;
                }
                if !differ {
                    self.out.replace(phi, one.unwrap_or(zero));
                    changed = true;
                }
            }
        }
        let mut kept = 0usize;
        for n in made {
            m.tick(1)?;
            let phi = InstId::from_index(n).ok_or_else(past_index)?;
            if self.out.stays(phi) {
                let b = self.out.made(phi).ok_or_else(past_index)?.0;
                kept += self.cfg.predecessors(b).len() + 1;
            }
        }
        Ok(kept)
    }
}
