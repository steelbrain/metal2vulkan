//! A generic pointer into one of two or three spaces as the run decides, taken apart: which space
//! it is in, and a pointer of each space it may be in, each then a group of one space for
//! [`plan()`].
//!
//! The spaces a pointer may be in come forward from the casts that make pointers generic, through
//! `getelementptr`, casts, `phi` and `select`, and through the slots of thread memory that generic
//! pointers pass through ([`cells`]). One of a single space, or null, stays what it
//! is.
//! One of several (a *mixed* pointer) becomes a tag, an `i32` holding 0 for null and 1, 2 or 3 for
//! device, thread and threadgroup, and one *part* a space, whose value counts only where the tag
//! names its space:
//!
//! - a `phi` or `select` chooses the tag, and each part from the sides that have one (a side
//!   without one gives a constant of that space, or null, which nothing reads);
//! - a `getelementptr` steps each part;
//! - a load, a store or an atomic branches on the tag to one access of the part it names, never
//!   both;
//! - a query asks the tag, and whether the part it names is null; `==` asks whether both tags name
//!   one space and its parts are equal, or both pointers are null;
//! - a cast to a named space is that space's part, and one to an integer the integer that the part
//!   the tag names makes, zero for null; `<` and the other orders compare those integers;
//! - a slot that holds pointers of several spaces is taken apart as they are: beside its `alloca`
//!   is one like it for the tags, and one for each space's parts, and a store or a load of such a
//!   slot is that of the tag and of each part, at the same place of each. A copy of such slots'
//!   bytes to another `alloca` ([`cells`]) is that copy between each two of them too. Where such a
//!   slot is read as bytes, a store writes the pointer's address to the `alloca` itself as well, the
//!   integer its part makes, and zero for null.
//!
//! A mixed pointer met anywhere else (stored in other memory, in an aggregate, passed to a call)
//! leaves the body as it was, refused as it was.
//!
//! [`plan()`]: super::plan::plan

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{DiagName, Error};
use crate::graph::Cfg;
use crate::intrinsics::AirIntrinsic;
use crate::ir::{AddrSpace, BinOp, BlockId, Body, Callee, CastOp, Const, Constant, FastMath, Idx};
use crate::ir::{Inst, InstId, InstKind, IntPredicate, ModuleParts, Type, TypeId, Value};

use super::super::out::Blocks;
use super::super::rewrite::{filled, invariant, Renamed, UNBUILT};
use super::cells::{self, Cells};
use super::plan::{linked, Shared};
use super::{atomic, Cx, Space, DEPTH};

/// The spaces a part may have, by its number; the tag of the part numbered `k` is `k + 1`.
const SPACES: [AddrSpace; 3] = [AddrSpace::Device, AddrSpace::Thread, AddrSpace::Threadgroup];
/// In a set of spaces (bit `k` is `SPACES[k]`): a space only the run knows.
const OTHER: u8 = 1 << SPACES.len();

/// The number of space `s`'s part.
fn part_of(s: AddrSpace) -> Option<usize> {
    SPACES.iter().position(|&x| x == s)
}

fn set_of(s: AddrSpace) -> u8 {
    part_of(s).map_or(OTHER, |k| 1 << k)
}

/// The spaces generic operand `v` may be in, of `sets`, the instructions'.
fn spaces(cx: &Cx<'_>, sets: &[u8], v: Value) -> Result<u8, Error> {
    Ok(match v {
        Value::Inst(i) => sets.get(i.index()).copied().unwrap_or(OTHER),
        Value::Const(c) => match cx.constant(c, 0)?.0 {
            Space::Unseen => 0,
            Space::One(s) => set_of(s),
            Space::Many(..) => OTHER,
        },
        Value::Arg(_) => OTHER,
    })
}

/// The slots of thread memory generic pointers pass through, and the spaces each may hold.
struct Slots {
    cells: Option<Cells>,
    sets: Vec<u8>,
    /// Whether each slot, or one a slot copy moves its bytes to, is read as bytes.
    bytes: Vec<bool>,
}

impl Slots {
    fn new(cx: &Cx<'_>, m: &mut Meter, held: &mut usize) -> Result<Slots, Error> {
        let cells = cells::find(cx, m, held)?;
        let slots = cells.as_ref().map_or(0, |c| c.slots);
        let sets = filled(m, held, slots, 0u8)?;
        let mut bytes = filled(m, held, slots, false)?;
        if let Some(cells) = &cells {
            let mut mark = |s: u32| match bytes.get_mut(s as usize) {
                Some(slot) => !std::mem::replace(slot, true),
                None => false,
            };
            let mut work = Vec::new();
            for &s in &cells.bytes {
                m.tick(1)?;
                if mark(s) {
                    m.hold::<u32>(held, 1)?;
                    work.push(s);
                }
            }
            while let Some(s) = work.pop() {
                for &(to, from) in &cells.moves {
                    m.tick(1)?;
                    if to == s && mark(from) {
                        m.hold::<u32>(held, 1)?;
                        work.push(from);
                    }
                }
            }
        }
        Ok(Slots { cells, sets, bytes })
    }

    /// The slot that generic load or store `i` reaches.
    fn of(&self, i: InstId) -> Option<usize> {
        self.cells.as_ref()?.reach(i)?.map(|s| s as usize)
    }

    /// The spaces slot `s` may hold.
    fn set(&self, s: usize) -> u8 {
        self.sets.get(s).copied().unwrap_or(OTHER)
    }

    /// Add `set` to slot `s`; whether it grew.
    fn add(&mut self, s: usize, set: u8) -> bool {
        let Some(slot) = self.sets.get_mut(s) else {
            return false;
        };
        let grew = *slot | set != *slot;
        *slot |= set;
        grew
    }

    /// Carry the sets between the slots of one group, and from a copy's source to its destination,
    /// and back where the destination holds pointers of several spaces, as the source is then taken
    /// apart too; whether one grew.
    fn carry(&mut self, m: &mut Meter) -> Result<bool, Error> {
        let mut grew = false;
        for moves in [false, true] {
            for k in 0.. {
                let pairs = self
                    .cells
                    .as_ref()
                    .map(|c| if moves { &c.moves } else { &c.links });
                let Some(&(a, b)) = pairs.and_then(|p| p.get(k)) else {
                    break;
                };
                m.tick(1)?;
                let (a, b) = (a as usize, b as usize);
                grew |= self.add(a, self.set(b));
                if !moves || self.mixed(a) {
                    grew |= self.add(b, self.set(a));
                }
            }
        }
        Ok(grew)
    }

    /// Whether slot `s` holds pointers of several spaces.
    fn mixed(&self, s: usize) -> bool {
        self.set(s).count_ones() > 1
    }

    /// Whether `i` is a copy of slots' bytes.
    fn copies(&self, i: InstId) -> bool {
        let cells = self.cells.as_ref();
        cells.is_some_and(|c| c.copies.binary_search(&i).is_ok())
    }
}

/// The spaces each generic instruction may be in, to a fixpoint, and each slot of thread memory:
/// sets only grow.
fn flow(cx: &Cx<'_>, m: &mut Meter, held: &mut usize) -> Result<(Vec<u8>, Slots), Error> {
    let mut slots = Slots::new(cx, m, held)?;
    let mut sets = filled(m, held, cx.body.insts.len(), 0u8)?;
    let mut grew = true;
    while grew {
        grew = false;
        for (i, inst) in cx.body.insts.iter() {
            m.tick(1)?;
            if let (InstKind::Store { val, .. }, Some(s)) = (&inst.kind, slots.of(i)) {
                let set = spaces(cx, &sets, *val)?;
                grew |= slots.add(s, set);
            }
            if !cx.generic(inst.ty) {
                continue;
            }
            let mut set = 0;
            match (&inst.kind, linked(&inst.kind).as_slice()) {
                (InstKind::Load { ptr, .. }, _) => {
                    set = match (slots.of(i), Shared::of(cx, *ptr)) {
                        (Some(s), _) => slots.set(s),
                        // A buffer holds device pointers ([`Shared`]).
                        (None, Some(Shared::Buffers)) => set_of(AddrSpace::Device),
                        _ => OTHER,
                    }
                }
                (_, []) => set = OTHER,
                (InstKind::Cast { .. }, &[v]) if !cx.is_generic(v) => {
                    set = match cx.ty(v).and_then(|t| cx.parts.types.get(t)) {
                        Some(Type::Ptr { space }) => set_of(*space),
                        _ => OTHER,
                    }
                }
                (_, from) => {
                    for &v in from {
                        set |= spaces(cx, &sets, v)?;
                    }
                }
            }
            if let Some(slot) = sets.get_mut(i.index()).filter(|s| **s != set) {
                *slot = set;
                grew = true;
            }
        }
        grew |= slots.carry(m)?;
    }
    Ok((sets, slots))
}

/// A generic pointer taken apart: its tag, and its part in each space it may be in.
#[derive(Clone, Copy)]
struct Pointer {
    tag: Value,
    parts: [Option<Value>; SPACES.len()],
}

impl Pointer {
    fn part(&self, k: usize) -> Option<Value> {
        self.parts.get(k).copied().flatten()
    }

    fn set(&mut self, k: usize, part: Value) {
        if let Some(slot) = self.parts.get_mut(k) {
            *slot = Some(part);
        }
    }
}

/// The types and constants the split names.
struct Words {
    i1: TypeId,
    i32: TypeId,
    i64: TypeId,
    void: TypeId,
    generic: TypeId,
    /// The integer of a null pointer.
    zero: Value,
    /// The tag of null, and each part's.
    none: Value,
    tags: [Value; SPACES.len()],
    no: Value,
    yes: Value,
    null: Value,
}

impl Words {
    fn new(parts: &mut ModuleParts, m: &mut Meter) -> Result<Words, Error> {
        let i1 = parts.types.intern(Type::Int(1), m)?;
        let i32 = parts.types.intern(Type::Int(32), m)?;
        let i64 = parts.types.intern(Type::Int(64), m)?;
        let void = parts.types.intern(Type::Void, m)?;
        let space = AddrSpace::Generic;
        let generic = parts.types.intern(Type::Ptr { space }, m)?;
        let mut constant = |ty, value| {
            let k = parts.consts.intern(Constant { ty, value }, m)?;
            Ok::<_, Error>(Value::Const(k))
        };
        let mut tag = |k| constant(i32, Const::Int(k));
        Ok(Words {
            none: tag(0)?,
            tags: [tag(1)?, tag(2)?, tag(3)?],
            no: constant(i1, Const::Int(0))?,
            yes: constant(i1, Const::Int(1))?,
            null: constant(generic, Const::Null)?,
            zero: constant(i64, Const::Int(0))?,
            i1,
            i32,
            i64,
            void,
            generic,
        })
    }
}

/// A threadgroup pointer the whole body can name, a global's address or an argument: what a side
/// with no threadgroup part gives where no constant enters a mixed pointer, so that no pointer of
/// it may be null and each one's value is its offset (`memory::plan`'s `null_below`).
fn threadgroup(cx: &Cx<'_>, m: &mut Meter) -> Result<Option<Value>, Error> {
    let mut found = None;
    for inst in cx.body.insts.values() {
        m.tick(1)?;
        inst.kind.for_each_value(|v| {
            let named = match v {
                Value::Inst(_) => false,
                Value::Arg(_) => true,
                Value::Const(c) => matches!(
                    cx.parts.consts.get(c).map(|k| &k.value),
                    Some(Const::GlobalAddr(_))
                ),
            };
            let space = cx.ty(v).and_then(|t| cx.parts.types.get(t));
            if let (
                None,
                true,
                Some(Type::Ptr {
                    space: AddrSpace::Threadgroup,
                }),
            ) = (found, named, space)
            {
                found = Some(v);
            }
        });
    }
    Ok(found)
}

/// The body under construction.
struct Split<'a> {
    cx: Cx<'a>,
    words: Words,
    sets: Vec<u8>,
    slots: Slots,
    /// The `alloca`s beside each one that has a slot of several spaces: the tags', and each part's.
    beside: BTreeMap<InstId, (Value, [Value; SPACES.len()])>,
    out: Blocks,
    renamed: Renamed,
    /// The mixed pointers built.
    pointers: BTreeMap<InstId, Pointer>,
    /// The `phi`s built for a mixed `phi`: the new one, the old one, and the part it chooses (its
    /// tag where none).
    phis: Vec<(InstId, InstId, Option<usize>)>,
    /// What a side without a part of each space gives: a constant that enters a mixed pointer, a
    /// threadgroup pointer the body names ([`threadgroup`]), or null.
    missing: [Value; SPACES.len()],
}

impl Split<'_> {
    fn mixed(&self, v: Value) -> bool {
        matches!(v, Value::Inst(i) if self.sets.get(i.index()).is_some_and(|s| s.count_ones() > 1))
    }

    /// Generic operand `v` taken apart; `None` where it is a mixed pointer not built yet, or in a
    /// space only the run knows.
    fn pointer(&self, v: Value) -> Result<Option<Pointer>, Error> {
        if let (true, Value::Inst(i)) = (self.mixed(v), v) {
            return Ok(self.pointers.get(&i).copied());
        }
        let set = spaces(&self.cx, &self.sets, v)?;
        if set & OTHER != 0 {
            return Ok(None);
        }
        let mut p = self.nowhere();
        for (k, (part, &tag)) in p.parts.iter_mut().zip(&self.words.tags).enumerate() {
            if set == 1 << k {
                (*part, p.tag) = (Some(self.renamed.value(v)), tag);
            }
        }
        Ok(Some(p))
    }

    /// The null pointer.
    fn nowhere(&self) -> Pointer {
        Pointer {
            tag: self.words.none,
            parts: [None; SPACES.len()],
        }
    }

    /// The tag of `p`, or its part numbered `k`.
    fn of(&self, p: &Pointer, which: Option<usize>) -> Value {
        let missing = |k: usize| self.missing.get(k).copied().unwrap_or(self.words.null);
        which.map_or(p.tag, |k| p.part(k).unwrap_or_else(|| missing(k)))
    }

    fn bit(&mut self, kind: InstKind, m: &mut Meter) -> Result<Value, Error> {
        self.out.push(self.words.i1, kind, m)
    }

    /// `a & b`, or `a | b` where `or`, of bits: a constant one is folded.
    fn join(&mut self, or: bool, a: Value, b: Value, m: &mut Meter) -> Result<Value, Error> {
        let (decides, passes, op) = match or {
            true => (self.words.yes, self.words.no, BinOp::Or),
            false => (self.words.no, self.words.yes, BinOp::And),
        };
        match (a, b) {
            _ if a == decides || b == decides => Ok(decides),
            (x, y) | (y, x) if x == passes => Ok(y),
            _ => self.bit(InstKind::bin(op, a, b), m),
        }
    }

    /// Whether `p` is in the space of the part numbered `k`.
    fn within(&mut self, p: &Pointer, k: usize, m: &mut Meter) -> Result<Value, Error> {
        let tag = (self.words.tags.get(k)).ok_or_else(|| invariant("a part's number"))?;
        match p.tag {
            t if t == *tag => Ok(self.words.yes),
            Value::Const(_) => Ok(self.words.no),
            t => self.bit(InstKind::icmp(IntPredicate::Eq, t, *tag), m),
        }
    }

    /// Whether `p` is null: in no space, or its part there null.
    fn null(&mut self, p: &Pointer, m: &mut Meter) -> Result<Value, Error> {
        let none = self.words.none;
        let mut is = match p.tag {
            t if t == none => return Ok(self.words.yes),
            Value::Const(_) => self.words.no,
            t => self.bit(InstKind::icmp(IntPredicate::Eq, t, none), m)?,
        };
        for (k, part) in p.parts.iter().enumerate() {
            if let Some(part) = *part {
                let here = self.within(p, k, m)?;
                let null = InstKind::icmp(IntPredicate::Eq, part, self.words.null);
                let null = self.bit(null, m)?;
                let null = self.join(false, here, null, m)?;
                is = self.join(true, is, null, m)?;
            }
        }
        Ok(is)
    }

    /// The integer `p` makes: its part's, or zero where it is in no space.
    fn address(&mut self, p: &Pointer, m: &mut Meter) -> Result<Value, Error> {
        let mut address = self.words.zero;
        for (k, part) in p.parts.iter().enumerate() {
            if let Some(part) = *part {
                let here = self.within(p, k, m)?;
                let cast = InstKind::cast(CastOp::PtrToInt, part);
                let own = self.out.push(self.words.i64, cast, m)?;
                address = match here {
                    h if h == self.words.yes => own,
                    h if h == self.words.no => address,
                    h => {
                        let either = InstKind::select(h, own, address);
                        self.out.push(self.words.i64, either, m)?
                    }
                };
            }
        }
        Ok(address)
    }

    /// Whether `a` and `b` are equal.
    fn equal(&mut self, a: &Pointer, b: &Pointer, m: &mut Meter) -> Result<Value, Error> {
        let (x, y) = (self.null(a, m)?, self.null(b, m)?);
        let mut is = self.join(false, x, y, m)?;
        for (k, sides) in a.parts.iter().zip(&b.parts).enumerate() {
            if let (Some(x), Some(y)) = sides {
                let (here, there) = (self.within(a, k, m)?, self.within(b, k, m)?);
                let both = self.join(false, here, there, m)?;
                let same = self.bit(InstKind::icmp(IntPredicate::Eq, *x, *y), m)?;
                let same = self.join(false, both, same, m)?;
                is = self.join(true, is, same, m)?;
            }
        }
        Ok(is)
    }

    /// The `alloca` that `ptr` steps from, through address arithmetic alone.
    fn alloca(&self, ptr: Value) -> Option<InstId> {
        let mut v = ptr;
        for _ in 0..=DEPTH {
            let Value::Inst(i) = v else { return None };
            v = match &self.cx.body.insts.get(i)?.kind {
                InstKind::Alloca { .. } => return Some(i),
                InstKind::Gep { base, .. } => *base,
                InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                }
                | InstKind::Freeze(v) => *v,
                _ => return None,
            };
        }
        None
    }

    /// The place of `ptr`, an address in an `alloca`, in the one at `base` that is like it.
    fn place(
        &mut self,
        ptr: Value,
        base: Value,
        depth: u32,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let lost = || invariant("an address of an alloca");
        let Value::Inst(i) = ptr else {
            return Err(lost());
        };
        let inst = self.cx.body.insts.get(i).ok_or_else(lost)?;
        let from = match &inst.kind {
            InstKind::Alloca { .. } => return Ok(base),
            InstKind::Gep { base, .. } => *base,
            InstKind::Cast { v, .. } | InstKind::Freeze(v) => *v,
            _ => return Err(lost()),
        };
        if depth > DEPTH {
            return Err(lost());
        }
        let from = self.place(from, base, depth + 1, m)?;
        let mut kind = self.renamed.kind(&inst.kind);
        match &mut kind {
            InstKind::Gep { base: v, .. } | InstKind::Cast { v, .. } | InstKind::Freeze(v) => {
                *v = from;
            }
            _ => return Err(lost()),
        }
        self.out.push(inst.ty, kind, m)
    }

    /// The `alloca`s beside the one that load or store `i` through `ptr` accesses, where the slot it
    /// reaches holds pointers of several spaces.
    fn held(&self, i: InstId, ptr: Value) -> Option<(Value, [Value; SPACES.len()])> {
        self.beside.get(&self.alloca(ptr)?).copied().filter(|_| {
            let slot = self.slots.of(i);
            slot.is_some_and(|s| self.slots.mixed(s))
        })
    }

    /// Whether generic load or store `i` reaches a slot of several spaces.
    fn slotted(&self, i: InstId) -> bool {
        self.slots.of(i).is_some_and(|s| self.slots.mixed(s))
    }

    /// The store or load `kind` of one word of a pointer, of `value` where a store, at the place of
    /// `ptr` in the `alloca` at `base`.
    fn word(
        &mut self,
        (kind, ty): (&InstKind, TypeId),
        (ptr, base): (Value, Value),
        value: Option<Value>,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let at = self.place(ptr, base, 0, m)?;
        let mut kind = kind.clone();
        match (&mut kind, value) {
            (InstKind::Load { ptr, .. }, None) => *ptr = at,
            (InstKind::Store { ptr, val, .. }, Some(v)) => (*ptr, *val) = (at, v),
            _ => return Err(invariant("a load or a store of a pointer")),
        }
        self.out.push(ty, kind, m)
    }

    /// The access `inst` through `p`, one branch of the tag for each space but the last, which is
    /// the arm of a null pointer too; its value, where it has one.
    fn access(&mut self, inst: &Inst, p: &Pointer, m: &mut Meter) -> Result<Value, Error> {
        let parts: Vec<(usize, Value)> = (p.parts.iter().enumerate())
            .filter_map(|(k, part)| part.map(|part| (k, part)))
            .collect();
        let first = self.out.current()?.raw();
        let join = BlockId::new(first + 2 * parts.len() as u32 - 1);
        let hints = None;
        let mut incoming = Vec::new();
        for (n, &(k, part)) in parts.iter().enumerate() {
            let head = self.out.current()?.raw();
            if n + 1 < parts.len() {
                let c = self.within(p, k, m)?;
                let (t, f) = (BlockId::new(head + 1), BlockId::new(head + 2));
                let branch = InstKind::CondBr { c, t, f, hints };
                self.out.push(self.words.void, branch, m)?;
                self.out.close(m)?;
                self.out.open(None)?;
            }
            let mut kind = self.renamed.kind(&inst.kind);
            if let InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } = &mut kind {
                *ptr = part;
            }
            if let (InstKind::Call(call), Some(_)) = (&mut kind, atomic(&inst.kind)) {
                if let Some(ptr) = call.args.first_mut() {
                    *ptr = part;
                }
            }
            let value = self.out.push(inst.ty, kind, m)?;
            let jump = InstKind::Br { dest: join, hints };
            self.out.push(self.words.void, jump, m)?;
            incoming.push((value, self.out.close(m)?));
            self.out.open(None)?;
        }
        if inst.ty == self.words.void {
            return Ok(self.words.null);
        }
        let phi = InstKind::Phi {
            incoming: incoming.into_boxed_slice(),
            fmf: FastMath::NONE,
        };
        self.out.push(inst.ty, phi, m)
    }

    /// The `phi` of the tags of what mixed `phi` `i` takes along `incoming`, or of their parts
    /// numbered `which`; its values come once every block is built.
    fn phi(
        &mut self,
        i: InstId,
        incoming: &[(Value, BlockId)],
        which: Option<usize>,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let edges = incoming.iter().map(|&(_, b)| (self.words.null, old(b)));
        let phi = InstKind::Phi {
            incoming: edges.collect(),
            fmf: FastMath::NONE,
        };
        let ty = which.map_or(self.words.i32, |_| self.words.generic);
        let new = self.out.push(ty, phi, m)?;
        if let Value::Inst(new) = new {
            self.phis.push((new, i, which));
        }
        Ok(new)
    }

    /// Build the mixed pointer instruction `i` makes; whether it can be.
    fn make(&mut self, i: InstId, inst: &Inst, m: &mut Meter) -> Result<bool, Error> {
        let set = self.sets.get(i.index()).copied().unwrap_or(OTHER);
        let has: Vec<usize> = (0..SPACES.len()).filter(|k| set & (1 << k) != 0).collect();
        let mut made = self.nowhere();
        match &inst.kind {
            InstKind::Phi { incoming, .. } => {
                made.tag = self.phi(i, incoming, None, m)?;
                for k in has {
                    let part = self.phi(i, incoming, Some(k), m)?;
                    made.set(k, part);
                }
            }
            InstKind::Select { c, t, f, .. } => {
                let (Some(t), Some(f)) = (self.pointer(*t)?, self.pointer(*f)?) else {
                    return Ok(false);
                };
                let c = self.renamed.value(*c);
                let tag = InstKind::select(c, t.tag, f.tag);
                made.tag = self.out.push(self.words.i32, tag, m)?;
                for k in has {
                    let part = InstKind::select(c, self.of(&t, Some(k)), self.of(&f, Some(k)));
                    let part = self.out.push(self.words.generic, part, m)?;
                    made.set(k, part);
                }
            }
            InstKind::Gep { base, .. } => {
                let Some(p) = self.pointer(*base)? else {
                    return Ok(false);
                };
                made = p;
                for part in made.parts.iter_mut().flatten() {
                    let mut step = self.renamed.kind(&inst.kind);
                    if let InstKind::Gep { base, .. } = &mut step {
                        *base = *part;
                    }
                    *part = self.out.push(self.words.generic, step, m)?;
                }
            }
            InstKind::Cast { v, .. } => match self.pointer(*v)? {
                Some(p) => made = p,
                None => return Ok(false),
            },
            InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => {
                let Some((tags, parts)) = self.held(i, *ptr) else {
                    return Ok(false);
                };
                made.tag = self.word((&inst.kind, self.words.i32), (*ptr, tags), None, m)?;
                for k in has {
                    let base = (parts.get(k)).ok_or_else(|| invariant("a part's number"))?;
                    let ty = self.words.generic;
                    let part = self.word((&inst.kind, ty), (*ptr, *base), None, m)?;
                    made.set(k, part);
                }
            }
            _ => return Ok(false),
        }
        self.pointers.insert(i, made);
        Ok(true)
    }

    /// Build what instruction `i`, no mixed pointer, becomes; whether it can be.
    fn read(&mut self, i: InstId, inst: &Inst, m: &mut Meter) -> Result<bool, Error> {
        let mut mixed = 0u32;
        inst.kind
            .for_each_value(|v| mixed += u32::from(self.mixed(v)));
        let value = match &inst.kind {
            InstKind::Store {
                val,
                ptr,
                volatile: false,
                atomic: None,
                ..
            } if self.slotted(i) => {
                let (Some(p), Some((tags, parts))) = (self.pointer(*val)?, self.held(i, *ptr))
                else {
                    return Ok(false);
                };
                self.word((&inst.kind, inst.ty), (*ptr, tags), Some(p.tag), m)?;
                for (part, base) in p.parts.iter().zip(parts) {
                    if let Some(part) = *part {
                        self.word((&inst.kind, inst.ty), (*ptr, base), Some(part), m)?;
                    }
                }
                let slot = self.slots.of(i).and_then(|s| self.slots.bytes.get(s));
                if let (Some(true), Some(own)) = (slot, self.alloca(*ptr)) {
                    let own = self.renamed.value(Value::Inst(own));
                    let address = self.address(&p, m)?;
                    self.word((&inst.kind, inst.ty), (*ptr, own), Some(address), m)?;
                }
                self.words.null
            }
            InstKind::Store { .. } if self.slotted(i) => return Ok(false),
            InstKind::Call(call) if self.slots.copies(i) => {
                let &[to, from, ..] = &*call.args else {
                    return Err(invariant("a copy's addresses"));
                };
                self.copied(inst, (to, from), m)?
            }
            InstKind::Alloca { .. } if self.beside.contains_key(&i) => {
                let kind = self.renamed.kind(&inst.kind);
                let mut like = || self.out.push(inst.ty, kind.clone(), m);
                let (own, beside) = (like()?, (like()?, [like()?, like()?, like()?]));
                self.beside.insert(i, beside);
                own
            }
            InstKind::ICmp { pred, a, b } if self.compares(*a, *b)? => {
                let (Some(a), Some(b)) = (self.pointer(*a)?, self.pointer(*b)?) else {
                    return Ok(false);
                };
                match pred {
                    IntPredicate::Eq => self.equal(&a, &b, m)?,
                    IntPredicate::Ne => {
                        let equal = self.equal(&a, &b, m)?;
                        let differ = InstKind::select(equal, self.words.no, self.words.yes);
                        self.bit(differ, m)?
                    }
                    _ => {
                        let (a, b) = (self.address(&a, m)?, self.address(&b, m)?);
                        self.bit(InstKind::icmp(*pred, a, b), m)?
                    }
                }
            }
            _ if mixed == 0 => {
                let mut kind = self.renamed.kind(&inst.kind);
                kind.try_map_successors(|b| Ok::<_, Error>(old(b)))?;
                if let InstKind::Phi { incoming, .. } = &mut kind {
                    incoming.iter_mut().for_each(|(_, b)| *b = old(*b));
                }
                self.out.push(inst.ty, kind, m)?
            }
            InstKind::Load { ptr: v, atomic: None, .. } | InstKind::Store { ptr: v, atomic: None, .. }
                // One: a store of the pointer it goes through is of a mixed pointer.
                if mixed == 1 && self.mixed(*v) && !self.cx.generic(inst.ty) =>
            {
                match self.pointer(*v)? {
                    Some(p) => self.access(inst, &p, m)?,
                    None => return Ok(false),
                }
            }
            InstKind::Cast { op: CastOp::AddrSpaceCast, v } => {
                let to = match self.cx.parts.types.get(inst.ty) {
                    Some(Type::Ptr { space }) => part_of(*space),
                    _ => None,
                };
                match (self.pointer(*v)?, to) {
                    (Some(p), Some(k)) => {
                        let part = self.of(&p, Some(k));
                        let cast = InstKind::cast(CastOp::AddrSpaceCast, part);
                        self.out.push(inst.ty, cast, m)?
                    }
                    _ => return Ok(false),
                }
            }
            // The integer of a pointer is 64 bits, as every pointer is.
            InstKind::Cast { op: CastOp::PtrToInt, v } if inst.ty == self.words.i64 => {
                match self.pointer(*v)? {
                    Some(p) => self.address(&p, m)?,
                    None => return Ok(false),
                }
            }
            InstKind::Call(_) if atomic(&inst.kind).is_some() => {
                let p = atomic(&inst.kind).map(|(_, _, p)| self.pointer(p));
                match p.transpose()?.flatten() {
                    Some(p) if mixed == 1 => self.access(inst, &p, m)?,
                    _ => return Ok(false),
                }
            }
            InstKind::Call(call) => match (&call.callee, &*call.args) {
                (Callee::Air { op: AirIntrinsic::PointerSpace(q), .. }, &[v]) => {
                    let (Some(p), Some(k)) = (self.pointer(v)?, part_of(q.space)) else {
                        return Ok(false);
                    };
                    match p.part(k) {
                        None => self.words.no,
                        Some(part) => {
                            let here = self.within(&p, k, m)?;
                            let some = InstKind::icmp(IntPredicate::Ne, part, self.words.null);
                            let some = self.bit(some, m)?;
                            self.join(false, here, some, m)?
                        }
                    }
                }
                _ => return Ok(false),
            },
            _ => return Ok(false),
        };
        self.renamed.set(i, value);
        Ok(true)
    }

    /// The copy `inst` of slots' bytes from `from` to `to`, and as many between the `alloca`s beside
    /// the two they are in.
    fn copied(
        &mut self,
        inst: &Inst,
        (to, from): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let beside = |s: &Self, v| s.alloca(v).and_then(|a| s.beside.get(&a).copied());
        let pairs = beside(self, to).zip(beside(self, from));
        let own = self.renamed.kind(&inst.kind);
        let own = self.out.push(inst.ty, own, m)?;
        if let Some(((a, x), (b, y))) = pairs {
            for (a, b) in [(a, b)].into_iter().chain(x.into_iter().zip(y)) {
                let (to, from) = (self.place(to, a, 0, m)?, self.place(from, b, 0, m)?);
                let mut kind = self.renamed.kind(&inst.kind);
                if let InstKind::Call(call) = &mut kind {
                    if let [x, y, ..] = &mut *call.args {
                        (*x, *y) = (to, from);
                    }
                }
                self.out.push(inst.ty, kind, m)?;
            }
        }
        Ok(own)
    }

    /// Whether `a` and `b`, compared, are generic pointers of more than one space between them.
    fn compares(&self, a: Value, b: Value) -> Result<bool, Error> {
        if !(self.cx.is_generic(a) && self.cx.is_generic(b)) {
            return Ok(false);
        }
        let of = |v| spaces(&self.cx, &self.sets, v);
        Ok((of(a)? | of(b)?).count_ones() > 1)
    }
}

/// Old block `b`, marked, until every block is built.
fn old(b: BlockId) -> BlockId {
    BlockId::new(b.raw() | UNBUILT)
}

/// `body` with each mixed pointer taken apart (module docs); `None` where it holds none, or one
/// that something else reads.
pub(super) fn split(
    (name, body, params): (&DiagName, &Body, &[TypeId]),
    parts: &mut ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    let words = Words::new(parts, m)?;
    let cx = Cx {
        name,
        body,
        parts,
        params,
    };
    let (sets, slots) = flow(&cx, m, held)?;
    let mut missing = [words.null; SPACES.len()];
    let mut met = 0;
    for (inst, set) in body.insts.values().zip(&sets) {
        m.tick(1)?;
        if set.count_ones() < 2 {
            continue;
        }
        if set & OTHER != 0 {
            return Ok(None);
        }
        met |= set;
        for v in linked(&inst.kind) {
            let own = spaces(&cx, &sets, v)?;
            for (k, slot) in missing.iter_mut().enumerate() {
                if matches!(v, Value::Const(_)) && own == 1 << k {
                    *slot = v;
                }
            }
        }
    }
    let mut shared = match missing {
        [.., given] if given == words.null && met & set_of(AddrSpace::Threadgroup) != 0 => {
            threadgroup(&cx, m)?
        }
        _ => None,
    };
    let mut s = Split {
        renamed: Renamed::new(body, m, held)?,
        cx,
        words,
        sets,
        slots,
        beside: BTreeMap::new(),
        out: Blocks::default(),
        pointers: BTreeMap::new(),
        phis: Vec::new(),
        missing,
    };
    for (i, inst) in body.insts.iter() {
        if let InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } = &inst.kind {
            if s.slotted(i) {
                let Some(a) = s.alloca(*ptr) else {
                    return Ok(None);
                };
                let none = s.words.null;
                s.beside.insert(a, (none, [none; SPACES.len()]));
            }
        }
    }
    // A copy of slots taken apart, at either end, takes both ends apart.
    let mut grew = !s.beside.is_empty();
    while grew {
        grew = false;
        for (i, inst) in body.insts.iter() {
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let (true, &[to, from, ..]) = (s.slots.copies(i), &*call.args) else {
                continue;
            };
            m.tick(1)?;
            let (Some(a), Some(b)) = (s.alloca(to), s.alloca(from)) else {
                return Ok(None);
            };
            let none = s.words.null;
            if s.beside.contains_key(&a) != s.beside.contains_key(&b) {
                for end in [a, b] {
                    s.beside.insert(end, (none, [none; SPACES.len()]));
                }
                grew = true;
            }
        }
    }
    // Per old block: its first new block and the one that holds its terminator. What a block reads
    // is built before it, in the order that puts a block after each that dominates it.
    let mut ends: Vec<Option<(BlockId, BlockId)>> = filled(m, held, body.blocks.len(), None)?;
    let cfg = Cfg::build(body, m)?;
    *held = held.saturating_add(cfg.ledger_bytes());
    for b in cfg.rpo() {
        let block = (body.blocks.get(b)).ok_or_else(|| invariant("block out of range"))?;
        let first = s.out.open(block.name)?;
        // In the entry block, which is the first.
        if let (Some(v), [.., given]) = (shared.take(), &mut s.missing) {
            let cast = InstKind::cast(CastOp::AddrSpaceCast, v);
            *given = s.out.push(s.words.generic, cast, m)?;
        }
        for i in block.inst_ids() {
            m.tick(1)?;
            let inst = (body.insts.get(i)).ok_or_else(|| invariant("instruction out of range"))?;
            let built = match s.mixed(Value::Inst(i)) {
                true => s.make(i, inst, m)?,
                false => s.read(i, inst, m)?,
            };
            if !built {
                return Ok(None);
            }
        }
        let last = s.out.close(m)?;
        if let Some(slot) = ends.get_mut(b.index()) {
            *slot = Some((first, last));
        }
    }
    // The values of the mixed pointers' `phi`s, each edge's side now built.
    for &(new, from, which) in &s.phis {
        let Some(InstKind::Phi { incoming, .. }) = body.insts.get(from).map(|i| &i.kind) else {
            return Err(invariant("a phi out of range"));
        };
        let mut values = Vec::with_capacity(incoming.len());
        for &(v, _) in incoming.iter() {
            m.tick(1)?;
            let p = (s.pointer(v)?).ok_or_else(|| invariant("a mixed pointer not built"))?;
            values.push(s.of(&p, which));
        }
        let Some(phi) = s.out.body.insts.get_mut(new) else {
            return Err(invariant("a phi out of range"));
        };
        let mut values = values.into_iter();
        phi.kind
            .for_each_value_mut(|v| *v = values.next().unwrap_or(*v));
    }
    let end = |b: BlockId| match b.raw() & UNBUILT {
        0 => Ok((b, b)),
        _ => (ends.get(BlockId::new(b.raw() ^ UNBUILT).index()).copied())
            .flatten()
            .ok_or_else(|| invariant("block out of range")),
    };
    let blocks = |kind: &mut InstKind| {
        kind.try_map_successors(|b| end(b).map(|(first, _)| first))?;
        if let InstKind::Phi { incoming, .. } = kind {
            for (_, p) in incoming.iter_mut() {
                *p = end(*p)?.1;
            }
        }
        Ok(())
    };
    s.renamed.fill(&mut s.out.body, blocks, m)?;
    Ok(Some(s.out.body))
}
