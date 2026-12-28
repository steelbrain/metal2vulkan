//! Unions of pointers into different memories.
//!
//! `union { thread A *a; device B *b; constant C *c; }` is one slot of eight bytes that holds
//! whichever pointer was put there, and a tag beside it says which. The front end types the slot by
//! one member. Where the union stays in thread memory, a pointer of one memory is stored there and
//! one of another loaded; where the optimizer made it a value, the other pointer is an integer made
//! one of the member's memory (`inttoptr (ptrtoint p)`), chosen among pointers of that memory, and
//! an integer again before it is used. The translator holds a pointer into thread or threadgroup
//! memory as a place there, in fewer bits than a buffer's address, so neither is a pointer it can
//! follow.
//!
//! [`expand`] holds each such pointer as the 64-bit integer it is until it is used:
//!
//! - A **mixed object** is thread memory whose pointer accesses at one place are of more than one
//!   memory, with what its addresses are chosen among and what is copied into or out of it; or
//!   one a mixed pointer is stored in. Two objects one address may be in are told apart place by
//!   place: they are mixed only where an access may be at a place of each and the two hold pointers
//!   of different memories, or where one of them is by itself. Each pointer stored there is stored
//!   as its integer, and each loaded is the integer's load.
//! - A **mixed pointer** is one of thread or threadgroup memory loaded from a mixed object, or made
//!   of an integer that a pointer of another memory was made; and each PHI, `select`, `freeze` or
//!   cast of one. Its value is the integer, a PHI's or a `select`'s other entries made integers.
//!   Where it is used as an address it is a pointer made of the integer there, or null where no
//!   pointer into its memory was ever made that integer (a function takes every kind of view and
//!   is handed two), and no access is made through that one. Where it is made an integer it is
//!   that integer, and where it is compared the integers are.
//!
//! A structure's value that holds such a pointer is read as what was put there. One of two values a
//! run chooses between is refused, and so is one moved whole into or out of a mixed object that
//! [`super::aggregates`] has not split (`DereferenceLoadedPointer`).
//!
//! The memory analysis knows what such a pointer may be, as it does for any made of an integer. A
//! body with neither is as it was.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::{Error, Feature, Unsupported};
use crate::graph::Cfg;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::gep::{self, Step};
use crate::ir::{
    AddrSpace, BlockId, Body, Callee, CastOp, Const, Constant, Idx, Inst, InstId, InstKind,
    ModuleParts, Type, TypeId, TypeLayouts, Users, Value,
};

use super::recursion::zero_of;
use super::rewrite::{self, filled, push, scoped, Becomes, Renamed};

/// The memory a pointer is of, as the translator holds one: buffers' addresses are alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    Thread,
    Threadgroup,
    Buffer,
}

impl Of {
    /// Its bit in a set of memories.
    fn bit(self) -> u8 {
        match self {
            Of::Thread => 1,
            Of::Threadgroup => 2,
            Of::Buffer => 4,
        }
    }
}

/// The set of every memory ([`Of::bit`]).
const ANY: u8 = 7;

/// The bit of an address that is not followed to the pointer it was made of.
const OTHER: u8 = 8;

/// A body, and what [`expand`] finds out about it.
struct Found<'b> {
    body: &'b Body,
    params: &'b [TypeId],
    /// Per instruction, whether it is a load or store of a pointer in a mixed object.
    held: Vec<bool>,
    /// The loads and stores that move a pointer in thread memory, each with the set of objects it
    /// may be in, and the loads of each set.
    sets: BTreeMap<InstId, usize>,
    loads: BTreeMap<usize, Vec<InstId>>,
    /// The loads and stores that move a structure's value with a pointer in it, each with its set.
    whole: BTreeMap<InstId, usize>,
    /// The sets that something is copied into from other memory.
    filled: BTreeSet<usize>,
    /// Per instruction, whether it is a mixed pointer.
    mixed: Vec<bool>,
    /// Per instruction, where there is a mixed pointer, the memories whose pointers it may be the
    /// integer of ([`Of::bit`]), and [`OTHER`] for what is not followed.
    may: Vec<u8>,
}

/// Whether what `kind` gives is one of its operands.
fn chooses(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Phi { .. }
            | InstKind::Select { .. }
            | InstKind::Freeze(_)
            | InstKind::Cast {
                op: CastOp::Bitcast,
                ..
            }
    )
}

/// What `may` says of the values `kind` chooses among, together.
fn every(kind: &InstKind, may: impl Fn(Value) -> u8) -> u8 {
    let mut all = 0;
    match kind {
        InstKind::Select { t, f, .. } => all = may(*t) | may(*f),
        _ => kind.for_each_value(|v| all |= may(v)),
    }
    all
}

/// The memory a value of type `ty` points into.
fn of(parts: &ModuleParts, ty: Option<TypeId>) -> Option<Of> {
    match parts.types.get(ty?)? {
        Type::Ptr { space } => match space {
            AddrSpace::Thread => Some(Of::Thread),
            AddrSpace::Threadgroup => Some(Of::Threadgroup),
            AddrSpace::Device | AddrSpace::Constant => Some(Of::Buffer),
            _ => None,
        },
        _ => None,
    }
}

/// `body` with each mixed object and pointer held as integers (the module docs). `params` are the
/// types of the function's parameters.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let members = members_read(&body, parts, m)?;
    let new = scoped(m, |m, held| {
        let body = members.as_ref().unwrap_or(&body);
        let mut found = Found {
            body,
            params,
            held: filled(m, held, body.insts.len(), false)?,
            mixed: filled(m, held, body.insts.len(), false)?,
            sets: BTreeMap::new(),
            loads: BTreeMap::new(),
            whole: BTreeMap::new(),
            filled: BTreeSet::new(),
            may: Vec::new(),
        };
        let mixed = found.objects(parts, m, held)?;
        found.pointers(parts, mixed, m, held)?;
        if found.held.contains(&true) || found.mixed.contains(&true) {
            return found.integers(parts, m, held).map(Some);
        }
        Ok(None)
    })?;
    if let Some(members) = members {
        members.release(m);
    }
    Ok(match new {
        Some(new) => {
            body.release(m);
            new
        }
        None => body,
    })
}

/// What was put into the structure's value `agg` where `indices` name, where that is known.
fn put(
    body: &Body,
    mut agg: Value,
    indices: &[u32],
    m: &mut Meter,
) -> Result<Option<Value>, Error> {
    let mut path = indices.to_vec();
    for _ in 0..body.insts.len() {
        m.tick(1)?;
        let inst = match agg {
            Value::Inst(i) => body.insts.get(i),
            _ => None,
        };
        match inst.map(|inst| &inst.kind) {
            Some(InstKind::InsertValue {
                agg: of,
                val,
                indices: at,
            }) => match path.strip_prefix(&**at).map(<[u32]>::to_vec) {
                Some(rest) if rest.is_empty() => return Ok(Some(*val)),
                Some(rest) => (agg, path) = (*val, rest),
                None => agg = *of,
            },
            Some(InstKind::ExtractValue {
                agg: of,
                indices: at,
            }) => (agg, path) = (*of, [&**at, &path].concat()),
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// `body` with each thread or threadgroup pointer read from a structure's value read as what was
/// put there, where that is known: a slot is handed to a function as such a value.
fn members_read(body: &Body, parts: &ModuleParts, m: &mut Meter) -> Result<Option<Body>, Error> {
    let read = |inst: &Inst, m: &mut Meter| match &inst.kind {
        InstKind::ExtractValue { agg, indices }
            if of(parts, Some(inst.ty)).is_some_and(|own| own != Of::Buffer) =>
        {
            put(body, *agg, indices, m)
        }
        _ => Ok(None),
    };
    let mut any = false;
    for inst in body.insts.values() {
        m.tick(1)?;
        any = any || read(inst, m)?.is_some();
    }
    if !any {
        return Ok(None);
    }
    let new = rewrite::expand(
        body,
        &mut (),
        |(), _, (_, inst), renamed, m| {
            Ok(match read(inst, m)? {
                Some(v) => Becomes::Value(renamed.value(v)),
                None => Becomes::Itself,
            })
        },
        m,
    )?;
    Ok(Some(new))
}

/// The first of what `at` is one with, in `sets`.
fn first(sets: &mut [usize], mut at: usize) -> usize {
    while let Some(&next) = sets.get(at).filter(|&&next| next != at) {
        let after = sets.get(next).copied().unwrap_or(next);
        if let Some(slot) = sets.get_mut(at) {
            *slot = after;
        }
        at = after;
    }
    at
}

/// Make `a` and `b` one in `sets`.
fn join(sets: &mut [usize], a: usize, b: usize) {
    let (a, b) = (first(sets, a), first(sets, b));
    if let Some(slot) = sets.get_mut(a.max(b)) {
        *slot = a.min(b);
    }
}

/// A place of an object: the object by one of its addresses, and how far past its start, where that
/// is known.
type At = (usize, Option<u64>);

/// The most places a run may choose between that are told apart.
const MOST: usize = 4;

/// Where each address in thread memory may be. An address is named by its instruction, and what is
/// not followed by one name more ([`Places::unknown`]).
struct Places {
    /// The object an address is in, as sets of the addresses in one object.
    objects: Vec<usize>,
    /// Per instruction, how far past its object's start it is, every element of an array taken as
    /// the first.
    place: Vec<Option<u64>>,
    /// The addresses a run chooses between places of one object or more, each with those places:
    /// such an address is in no set of `objects` but its own.
    either: BTreeMap<usize, Vec<At>>,
    /// Per instruction, whether what it is has been told ([`Places::past`], [`Places::chosen`]).
    told: Vec<bool>,
    unknown: usize,
}

impl Places {
    fn new(insts: usize, m: &mut Meter, held: &mut usize) -> Result<Places, Error> {
        let mut objects = filled(m, held, insts.saturating_add(1), 0usize)?;
        for (at, slot) in objects.iter_mut().enumerate() {
            *slot = at;
        }
        Ok(Places {
            objects,
            place: filled(m, held, insts, None)?,
            either: BTreeMap::new(),
            told: filled(m, held, insts, false)?,
            unknown: insts,
        })
    }

    /// The name of address `v`; a constant is in no object.
    fn name(&self, v: Value) -> Option<usize> {
        match v {
            Value::Inst(i) => Some(i.index()),
            Value::Arg(_) => Some(self.unknown),
            Value::Const(_) => None,
        }
    }

    /// Whether where address `v` may be has been told.
    fn is_told(&self, v: Value) -> bool {
        match v {
            Value::Inst(i) => self.told.get(i.index()).copied().unwrap_or(false),
            _ => true,
        }
    }

    /// The places the address `name` may be.
    fn named(&self, name: usize) -> impl Iterator<Item = At> + '_ {
        let either = self.either.get(&name);
        let one = match either {
            Some(_) => None,
            None => Some((name, self.place.get(name).copied().unwrap_or(Some(0)))),
        };
        either.into_iter().flatten().copied().chain(one)
    }

    /// The places address `v` may be.
    fn of(&self, v: Value) -> impl Iterator<Item = At> + '_ {
        self.name(v).into_iter().flat_map(|n| self.named(n))
    }

    /// Address `me` is `by` bytes past `base`, which is not followed where it was not told before.
    fn past(
        &mut self,
        me: usize,
        base: Value,
        by: Option<u64>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        if !self.is_told(base) {
            join(&mut self.objects, me, self.unknown);
            self.put(me, None);
            return Ok(());
        }
        let on = |at: Option<u64>| at.zip(by).map(|(at, by)| at.wrapping_add(by));
        let name = self.name(base);
        if let Some(either) = name.and_then(|n| self.either.get(&n)) {
            let either = either.iter().map(|&(n, at)| (n, on(at))).collect();
            m.hold::<(usize, Vec<At>, [At; MOST])>(held, 1)?;
            self.either.insert(me, either);
            self.tell(me);
            return Ok(());
        }
        let at = match name {
            Some(n) => self.place.get(n).copied().unwrap_or(Some(0)),
            None => Some(0),
        };
        if let Some(n) = name {
            join(&mut self.objects, me, n);
        }
        self.put(me, on(at));
        Ok(())
    }

    /// Address `me` is `at` bytes past its object's start.
    fn put(&mut self, me: usize, at: Option<u64>) {
        if let Some(slot) = self.place.get_mut(me) {
            *slot = at;
        }
        self.tell(me);
    }

    fn tell(&mut self, me: usize) {
        if let Some(slot) = self.told.get_mut(me) {
            *slot = true;
        }
    }

    /// Address `me` is one of `among`: each of their places where they are few and all known, else
    /// in one object with every one of them.
    fn chosen(
        &mut self,
        me: usize,
        among: &[Value],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let mut all: Vec<At> = Vec::new();
        // Whether each was told before `me`: one a loop hands on was not.
        let mut known = true;
        for &v in among {
            m.tick(1)?;
            known &= self.is_told(v);
            let places: Vec<At> = self.of(v).collect();
            for (n, at) in places {
                let one = (first(&mut self.objects, n), at);
                if !all.contains(&one) && all.len() <= MOST {
                    all.push(one);
                }
            }
        }
        if known && (2..=MOST).contains(&all.len()) {
            m.hold::<(usize, Vec<At>, [At; MOST])>(held, 1)?;
            self.either.insert(me, all);
            self.tell(me);
            return Ok(());
        }
        for &v in among {
            self.one(v, me);
        }
        self.put(me, all.iter().find_map(|&(_, at)| at));
        Ok(())
    }

    /// Every object address `v` may be in is one with that of address `to`, which is in one.
    fn one(&mut self, v: Value, to: usize) {
        if let Some(name) = self.name(v) {
            self.one_named(name, to);
        }
    }

    fn one_named(&mut self, name: usize, to: usize) {
        let objects: Vec<usize> = self.named(name).map(|(n, _)| n).collect();
        for n in objects {
            join(&mut self.objects, n, to);
        }
    }

    /// Of each of `moved`, whether a place it may move its pointer at holds pointers of two
    /// memories: that place of its object, or those of others that one access may be at too.
    fn two_memories(
        &mut self,
        moved: &[(InstId, Value, Of)],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<bool>, Error> {
        // The places as sets, with what is moved at each.
        let mut known: BTreeMap<At, usize> = BTreeMap::new();
        let mut sets: Vec<usize> = Vec::new();
        let mut holds: Vec<u8> = Vec::new();
        let mut own: Vec<usize> = Vec::new();
        for &(_, ptr, what) in moved {
            let nowhere = self.name(ptr).is_none();
            let nowhere = nowhere.then_some((self.unknown, Some(0)));
            let places: Vec<At> = self.of(ptr).chain(nowhere).collect();
            let mut one = None;
            for (n, at) in places {
                m.tick(1)?;
                let place = (first(&mut self.objects, n), at);
                let set = match known.get(&place) {
                    Some(&set) => set,
                    None => {
                        m.hold::<(At, usize)>(held, 1)?;
                        known.insert(place, sets.len());
                        let set = sets.len();
                        push(&mut sets, set, m, held)?;
                        push(&mut holds, 0, m, held)?;
                        set
                    }
                };
                join(&mut sets, set, *one.get_or_insert(set));
            }
            let one = one.unwrap_or(0);
            if let Some(slot) = holds.get_mut(one) {
                *slot |= what.bit();
            }
            push(&mut own, one, m, held)?;
        }
        for set in 0..sets.len() {
            let all = holds.get(set).copied().unwrap_or(0);
            if let Some(slot) = holds.get_mut(first(&mut sets, set)) {
                *slot |= all;
            }
        }
        let two = |set: usize| {
            let all = holds.get(first(&mut sets, set)).copied().unwrap_or(0);
            all.count_ones() > 1
        };
        Ok(own.into_iter().map(two).collect())
    }

    /// The objects as sets that each address chosen between some makes one set of them.
    fn together(&mut self, m: &mut Meter) -> Result<(), Error> {
        for (&me, places) in &self.either {
            for &(n, _) in places {
                m.tick(1)?;
                join(&mut self.objects, me, n);
            }
        }
        Ok(())
    }
}

impl Found<'_> {
    fn of(&self, parts: &ModuleParts, v: Value) -> Option<Of> {
        of(parts, self.body.value_ty(&parts.consts, self.params, v))
    }

    fn is_mixed(&self, v: Value) -> bool {
        matches!(v, Value::Inst(i) if self.mixed.get(i.index()).copied().unwrap_or(false))
    }

    /// The accesses of thread memory that move a pointer (`sets`, `loads`), and the sets that are
    /// mixed by the types of these alone: a place holds pointers of two memories, that place of one
    /// object or places of two that one access may be at. The objects an address may be in are one
    /// set; so are those a copy joins, and those whose address goes where it is not followed, where
    /// a pointer is moved through one that comes from there. A place is counted from the object's
    /// start, every element of an array at the first.
    fn objects(
        &mut self,
        parts: &ModuleParts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BTreeSet<usize>, Error> {
        let body = self.body;
        let thread = |v: Value| self.of(parts, v) == Some(Of::Thread);
        let pointer = |v: Value| self.of(parts, v).is_some();
        // The pointers the accesses move, each with its address; two memories among them at least.
        let mut moved: Vec<(InstId, Value, Of)> = Vec::new();
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let (what, ptr) = match inst.kind {
                InstKind::Load {
                    ptr, atomic: None, ..
                } => (of(parts, Some(inst.ty)), ptr),
                InstKind::Store {
                    val,
                    ptr,
                    atomic: None,
                    ..
                } => (self.of(parts, val), ptr),
                _ => continue,
            };
            if let Some(what) = what.filter(|_| thread(ptr)) {
                push(&mut moved, (i, ptr, what), m, held)?;
            }
        }
        let mut mixed = BTreeSet::new();
        let one = moved.first().map(|&(_, _, what)| what);
        if moved.iter().all(|&(_, _, what)| Some(what) == one) && !self.makes(parts) {
            return Ok(mixed);
        }
        let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
        let mut places = Places::new(body.insts.len(), m, held)?;
        let unknown = places.unknown;
        // The objects whose address goes where it is not followed.
        let mut gone: Vec<usize> = Vec::new();
        let mut whole: Vec<(InstId, usize)> = Vec::new();
        let mut copied: Vec<usize> = Vec::new();
        // Each instruction after those that dominate it, and what no run reaches last.
        let cfg = Cfg::build(body, m)?;
        *held += cfg.ledger_bytes();
        let unreached = body.blocks.ids().filter(|&b| cfg.rpo_number(b).is_none());
        let insts = (cfg.rpo().chain(unreached)).flat_map(|b| body.block_insts(b));
        for (i, inst) in insts {
            m.tick(1)?;
            let me = i.index();
            if of(parts, Some(inst.ty)) == Some(Of::Thread) {
                match &inst.kind {
                    InstKind::Alloca { .. } => places.put(me, Some(0)),
                    InstKind::Gep {
                        src_ty,
                        base,
                        indices,
                        ..
                    } => {
                        let by = past(parts, &layouts, *src_ty, indices);
                        places.past(me, *base, by, m, held)?;
                    }
                    InstKind::Cast {
                        op: CastOp::Bitcast,
                        v,
                    }
                    | InstKind::Freeze(v) => places.past(me, *v, Some(0), m, held)?,
                    InstKind::Phi { .. } | InstKind::Select { .. } => {
                        let mut among = Vec::new();
                        inst.kind.for_each_value(|v| {
                            if thread(v) {
                                among.push(v);
                            }
                        });
                        places.chosen(me, &among, m, held)?;
                    }
                    _ => {
                        join(&mut places.objects, me, unknown);
                        places.put(me, Some(0));
                    }
                }
            }
            let moves = match &inst.kind {
                InstKind::Load { ptr, .. } => Some((Some(inst.ty), *ptr)),
                InstKind::Store { val, ptr, .. } => {
                    Some((body.value_ty(&parts.consts, self.params, *val), *ptr))
                }
                _ => None,
            };
            if let Some((Some(ty), ptr)) = moves {
                if thread(ptr) && of(parts, Some(ty)).is_none() && parts.types.holds_pointer(ty) {
                    push(
                        &mut whole,
                        (i, places.name(ptr).unwrap_or(unknown)),
                        m,
                        held,
                    )?;
                }
            }
            match &inst.kind {
                InstKind::Store { val, .. } if thread(*val) => {
                    push(&mut gone, places.name(*val).unwrap_or(unknown), m, held)?;
                }
                InstKind::Cast { v, .. } if thread(*v) && !pointer(Value::Inst(i)) => {
                    push(&mut gone, places.name(*v).unwrap_or(unknown), m, held)?;
                }
                InstKind::Call(call) => {
                    let mut of_call = call.args.iter().filter(|&&v| thread(v));
                    let goes = match call.callee {
                        Callee::Llvm { op, .. } => !matches!(
                            op,
                            LlvmIntrinsic::Memcpy { .. } | LlvmIntrinsic::Memset { .. }
                        ),
                        _ => true,
                    };
                    let fills = matches!(
                        call.callee,
                        Callee::Llvm {
                            op: LlvmIntrinsic::Memset { .. },
                            ..
                        }
                    );
                    if goes {
                        for &v in of_call {
                            push(&mut gone, places.name(v).unwrap_or(unknown), m, held)?;
                        }
                    } else if let (Some(&a), Some(&b)) = (of_call.next(), of_call.next()) {
                        let Some((to, _)) = places.of(a).next() else {
                            continue;
                        };
                        places.one(a, to);
                        places.one(b, to);
                    } else if let (Some(&to), false) = (call.args.first(), fills) {
                        push(&mut copied, places.name(to).unwrap_or(unknown), m, held)?;
                    }
                }
                _ => {}
            }
        }
        m.release(layouts.retained_bytes());
        // Where a pointer is moved through one that is not followed, that may be into any of them.
        let blind = first(&mut places.objects, unknown);
        let mut through = false;
        for &(_, ptr, _) in &moved {
            m.tick(1)?;
            through |= places.name(ptr).is_none();
            for (n, _) in places.of(ptr).collect::<Vec<_>>() {
                through |= first(&mut places.objects, n) == blind;
            }
        }
        if through {
            for &n in &gone {
                places.one_named(n, unknown);
            }
        }
        let two = places.two_memories(&moved, m, held)?;
        places.together(m)?;
        let mut sets = places.objects;
        m.hold::<(InstId, usize, InstId)>(held, moved.len())?;
        for ((i, ptr, _), two) in moved.into_iter().zip(two) {
            m.tick(1)?;
            let name = match ptr {
                Value::Inst(i) => i.index(),
                _ => unknown,
            };
            let set = first(&mut sets, name);
            if two {
                mixed.insert(set);
            }
            self.sets.insert(i, set);
            if self.of(parts, Value::Inst(i)).is_some() {
                self.loads.entry(set).or_default().push(i);
            }
        }
        for (i, n) in whole {
            self.whole.insert(i, first(&mut sets, n));
        }
        for n in copied {
            self.filled.insert(first(&mut sets, n));
        }
        Ok(mixed)
    }

    /// Whether the body makes a thread or threadgroup pointer of an integer.
    fn makes(&self, parts: &ModuleParts) -> bool {
        self.body.insts.values().any(|inst| {
            let cast = CastOp::IntToPtr;
            let is = matches!(inst.kind, InstKind::Cast { op, .. } if op == cast);
            is && of(parts, Some(inst.ty)).is_some_and(|of| of != Of::Buffer)
        })
    }

    /// The mixed pointers (`mixed`), what each may be an address in (`may`) and the accesses of
    /// mixed objects (`held`): those of `sets`, and of each other set a mixed pointer is stored in.
    fn pointers(
        &mut self,
        parts: &ModuleParts,
        mut sets: BTreeSet<usize>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let body = self.body;
        m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
        if sets.is_empty() && !self.makes(parts) {
            return Ok(());
        }
        let users = Users::of(body, m)?;
        *held = held.saturating_add(users.ledger_bytes());
        let found = self.along(&users, m, held, |may, i, inst| {
            let own = self.of(parts, Value::Inst(i));
            let now = match &inst.kind {
                // A buffer's address is held whole.
                _ if own == Some(Of::Buffer) => 0,
                InstKind::Load { .. } => match self.sets.get(&i) {
                    Some(set) if sets.contains(set) => ANY,
                    _ => 0,
                },
                InstKind::Store { val, .. } => {
                    let whole = matches!(self.of(parts, *val), None | Some(Of::Buffer));
                    let set = self.sets.get(&i).copied();
                    let set = set.filter(|_| !whole && may(*val) != 0);
                    return (0, set.filter(|&set| sets.insert(set)));
                }
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                } => match may(*v) {
                    0 => self.of(parts, *v).map_or(0, Of::bit),
                    all => all,
                },
                InstKind::Cast {
                    op: CastOp::IntToPtr,
                    v,
                } if own.is_some_and(|own| may(*v) & !own.bit() != 0) => ANY,
                InstKind::InsertValue { agg, val, .. } => may(*agg) | may(*val),
                InstKind::ExtractValue { agg, .. } => may(*agg),
                kind if chooses(kind) => every(kind, may),
                _ => 0,
            };
            (now, None)
        })?;
        for (i, set) in &self.sets {
            if let Some(slot) = self.held.get_mut(i.index()) {
                *slot = sets.contains(set);
            }
        }
        let known = |v: Value| match v {
            Value::Inst(i) => found.get(i.index()).copied().unwrap_or(0),
            _ => 0,
        };
        for (i, inst) in body.insts.iter() {
            let own = of(parts, Some(inst.ty)).filter(|&own| own != Of::Buffer);
            let is = own.is_some() && known(Value::Inst(i)) != 0;
            // A structure's value holds a pointer as one of its member's memory, so none that a run
            // chooses, or that is moved into or out of a mixed object whole, holds a mixed one.
            let whole = match (&inst.kind, self.whole.get(&i)) {
                (InstKind::ExtractValue { .. }, _) => is,
                (InstKind::Store { val, .. }, Some(set)) => known(*val) != 0 || sets.contains(set),
                (_, Some(set)) => sets.contains(set),
                _ => false,
            };
            if whole {
                let feature = Feature::DereferenceLoadedPointer;
                return Err(Unsupported::not_implemented(feature).into());
            }
            if let Some(slot) = self.mixed.get_mut(i.index()).filter(|_| is) {
                *slot = true;
            }
        }
        if !self.mixed.contains(&true) {
            return Ok(());
        }
        // A mixed object holds what the body makes an integer or stores in one, or, where a
        // function called may write there or other memory is copied in, anything.
        let mut kept = 0;
        if !self.filled.is_disjoint(&sets) {
            kept = OTHER;
        }
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let v = match &inst.kind {
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                } => *v,
                InstKind::Store { val, .. } if self.is_held(i) => *val,
                InstKind::Call(call) => {
                    if !matches!(call.callee, Callee::Air { .. } | Callee::Llvm { .. }) {
                        kept |= OTHER;
                    }
                    continue;
                }
                _ => continue,
            };
            if !self.is_mixed(v) && !self.is_null(parts, v) {
                kept |= self.of(parts, v).map_or(0, Of::bit);
            }
        }
        let all = self.along(&users, m, held, |may, i, inst| {
            let of_one = |v: Value| match v {
                v if self.is_null(parts, v) => 0,
                v if self.is_mixed(v) => may(v),
                Value::Inst(i) if self.of(parts, v).is_none() => may(Value::Inst(i)),
                v => self.of(parts, v).map_or(OTHER, Of::bit),
            };
            let now = match &inst.kind {
                InstKind::Load { .. } if self.is_held(i) => kept,
                InstKind::Cast {
                    op: CastOp::PtrToInt | CastOp::IntToPtr,
                    v,
                } => of_one(*v),
                kind if chooses(kind) => every(kind, of_one),
                _ => OTHER,
            };
            (now, None)
        })?;
        self.may = all;
        Ok(())
    }

    /// What `eval` says of each instruction, from what it says of its operands: said again of the
    /// users of each it says more of and of the loads of the set it names, and of no other.
    fn along(
        &self,
        users: &Users,
        m: &mut Meter,
        held: &mut usize,
        mut eval: impl FnMut(&dyn Fn(Value) -> u8, InstId, &Inst) -> (u8, Option<usize>),
    ) -> Result<Vec<u8>, Error> {
        let mut all: Vec<u8> = filled(m, held, self.body.insts.len(), 0)?;
        let mut work: Vec<InstId> = Vec::new();
        for (first, inst) in self.body.insts.iter() {
            let mut next = Some((first, inst));
            while let Some((i, inst)) = next {
                m.tick(1)?;
                let may = |v: Value| match v {
                    Value::Inst(i) => all.get(i.index()).copied().unwrap_or(0),
                    _ => 0,
                };
                let (now, set) = eval(&may, i, inst);
                for &load in set
                    .and_then(|set| self.loads.get(&set))
                    .into_iter()
                    .flatten()
                {
                    m.tick(1)?;
                    push(&mut work, load, m, held)?;
                }
                if let Some(slot) = all.get_mut(i.index()).filter(|slot| **slot | now != **slot) {
                    *slot |= now;
                    for &user in users.get(i) {
                        m.tick(1)?;
                        push(&mut work, user, m, held)?;
                    }
                }
                next = work.pop().and_then(|i| Some((i, self.body.insts.get(i)?)));
            }
        }
        Ok(all)
    }

    /// Whether instruction `i` moves a pointer in a mixed object.
    fn is_held(&self, i: InstId) -> bool {
        self.held.get(i.index()).copied().unwrap_or(false)
    }

    /// Whether `v` is null, zero or undefined.
    fn is_null(&self, parts: &ModuleParts, v: Value) -> bool {
        let Value::Const(c) = v else { return false };
        matches!(
            parts.consts.get(c).map(|c| &c.value),
            Some(Const::Null | Const::Undef | Const::Poison | Const::Int(0))
        )
    }

    /// Whether mixed pointer `v`, of type `ty`, is null wherever it is an address in its own
    /// memory: no pointer into that memory was ever made the integer it is.
    fn is_none(&self, parts: &ModuleParts, v: Value, ty: TypeId) -> bool {
        let Value::Inst(i) = v else { return false };
        let may = self.may.get(i.index()).copied().unwrap_or(OTHER);
        of(parts, Some(ty)).is_some_and(|own| may & (own.bit() | OTHER) == 0)
    }

    /// The body with what was found held as integers.
    fn integers(
        &self,
        parts: &mut ModuleParts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        let body = self.body;
        // The entries of mixed PHIs that are none themselves, by the end of the block each comes
        // from, where the pointer is made an integer.
        let mut last: BTreeMap<BlockId, InstId> = BTreeMap::new();
        for (b, block) in body.blocks.iter() {
            m.tick(1)?;
            last.extend(block.inst_ids().last().map(|i| (b, i)));
        }
        let mut ends: BTreeMap<InstId, Vec<(InstId, usize, Value)>> = BTreeMap::new();
        for (i, inst) in body.insts.iter() {
            let InstKind::Phi { incoming, .. } = &inst.kind else {
                continue;
            };
            if !self.is_mixed(Value::Inst(i)) {
                continue;
            }
            for (n, (v, b)) in incoming.iter().enumerate() {
                m.tick(1)?;
                if let Some(&end) = last.get(b).filter(|_| !self.is_mixed(*v)) {
                    ends.entry(end).or_default().push((i, n, *v));
                }
            }
        }
        m.hold::<(InstId, usize, Value)>(held, body.insts.len())?;
        let word = parts.types.intern(Type::Int(64), m)?;
        let mut made = Made {
            parts,
            word,
            phis: BTreeMap::new(),
            entries: Vec::new(),
            nulls: BTreeSet::new(),
        };
        let mut new = rewrite::expand(
            body,
            &mut made,
            |made, out, (i, inst), renamed, m| {
                for &(phi, n, v) in ends.get(&i).into_iter().flatten() {
                    let v = made.integer(self, out, renamed, v, m)?;
                    made.entries.push((phi, n, v));
                }
                self.instruction(made, out, (i, inst), renamed, m)
            },
            m,
        )?;
        for (phi, n, v) in &made.entries {
            let inst = made.phis.get(phi).and_then(|&i| new.insts.get_mut(i));
            if let Some(InstKind::Phi { incoming, .. }) = inst.map(|inst| &mut inst.kind) {
                if let Some((slot, _)) = incoming.get_mut(*n) {
                    *slot = *v;
                }
            }
        }
        Ok(new)
    }

    /// What instruction `i` becomes where it is an address made of a null one, or an access through
    /// one: null, zero, or nothing. No run that Metal defines reaches such an access.
    fn through_null(
        &self,
        made: &mut Made<'_>,
        (i, inst): (InstId, &Inst),
        m: &mut Meter,
    ) -> Result<Option<Becomes>, Error> {
        let mut null = false;
        match &inst.kind {
            InstKind::Gep { base: v, .. }
            | InstKind::Freeze(v)
            | InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            } => {
                null = made.is_null(self, *v);
                if null {
                    made.nulls.insert(i);
                }
            }
            InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } => {
                null = made.is_null(self, *ptr);
            }
            InstKind::Call(call)
                if matches!(call.callee, Callee::Air { .. } | Callee::Llvm { .. }) =>
            {
                null = call.args.iter().any(|&v| made.is_null(self, v));
            }
            _ => {}
        }
        if !null {
            return Ok(None);
        }
        if matches!(made.parts.types.get(inst.ty), Some(Type::Void)) {
            return Ok(Some(Becomes::Nothing));
        }
        let zero = zero_of(made.parts, inst.ty, m)?;
        Ok(Some(Becomes::Value(zero)))
    }

    /// What instruction `i` becomes, built at the end of `out`.
    fn instruction(
        &self,
        made: &mut Made<'_>,
        out: &mut Body,
        (i, inst): (InstId, &Inst),
        renamed: &Renamed,
        m: &mut Meter,
    ) -> Result<Becomes, Error> {
        let word = made.word;
        let mixed = self.is_mixed(Value::Inst(i));
        let moved = self.is_held(i);
        let new = |out: &mut Body, ty: TypeId, kind: InstKind, m: &mut Meter| {
            out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
        };
        match &inst.kind {
            InstKind::Phi { incoming, fmf } if mixed => {
                // Each entry that is not mixed gets its integer once its block is built.
                let null = made.constant(Const::Int(0), m)?;
                let entry = |&(v, b): &(Value, BlockId)| match self.is_mixed(v) {
                    true => (renamed.value(v), b),
                    false => (null, b),
                };
                let kind = InstKind::Phi {
                    incoming: incoming.iter().map(entry).collect(),
                    fmf: *fmf,
                };
                let phi = out.push_inst(Inst { ty: word, kind }, m)?;
                made.phis.insert(i, phi);
                return Ok(Becomes::Value(Value::Inst(phi)));
            }
            InstKind::Select { c, t, f, .. } if mixed => {
                let t = made.integer(self, out, renamed, *t, m)?;
                let f = made.integer(self, out, renamed, *f, m)?;
                let kind = InstKind::select(renamed.value(*c), t, f);
                return new(out, word, kind, m).map(Becomes::Value);
            }
            InstKind::Freeze(v) if mixed => {
                let v = made.integer(self, out, renamed, *v, m)?;
                return new(out, word, InstKind::Freeze(v), m).map(Becomes::Value);
            }
            InstKind::Cast { op, v } if mixed => {
                return Ok(Becomes::Value(match op {
                    CastOp::IntToPtr => {
                        let ty = self.body.value_ty(&made.parts.consts, self.params, *v);
                        resized(made.parts, out, renamed.value(*v), (ty, word), m)?
                    }
                    _ => made.integer(self, out, renamed, *v, m)?,
                }));
            }
            InstKind::Load { ptr, .. } if moved => {
                let mut kind = inst.kind.clone();
                let from = made.address(self, out, renamed, *ptr, m)?;
                if let InstKind::Load { ptr, .. } = &mut kind {
                    *ptr = from;
                }
                let read = new(out, word, kind, m)?;
                return Ok(Becomes::Value(match mixed {
                    true => read,
                    false => new(out, inst.ty, InstKind::cast(CastOp::IntToPtr, read), m)?,
                }));
            }
            InstKind::Store { val, ptr, .. } if moved => {
                let mut kind = inst.kind.clone();
                let what = made.integer(self, out, renamed, *val, m)?;
                let to = made.address(self, out, renamed, *ptr, m)?;
                if let InstKind::Store { val, ptr, .. } = &mut kind {
                    (*val, *ptr) = (what, to);
                }
                new(out, inst.ty, kind, m)?;
                return Ok(Becomes::Nothing);
            }
            InstKind::Cast {
                op: CastOp::PtrToInt,
                v,
            } if self.is_mixed(*v) => {
                let v = renamed.value(*v);
                let v = resized(made.parts, out, v, (Some(word), inst.ty), m)?;
                return Ok(Becomes::Value(v));
            }
            InstKind::ICmp { pred, a, b } if self.is_mixed(*a) || self.is_mixed(*b) => {
                let a = made.integer(self, out, renamed, *a, m)?;
                let b = made.integer(self, out, renamed, *b, m)?;
                return new(out, inst.ty, InstKind::icmp(*pred, a, b), m).map(Becomes::Value);
            }
            _ => {}
        }
        if let Some(becomes) = self.through_null(made, (i, inst), m)? {
            return Ok(becomes);
        }
        let mut any = false;
        inst.kind.for_each_value(|v| any |= self.is_mixed(v));
        if !any {
            return Ok(Becomes::Itself);
        }
        let mut kind = inst.kind.clone();
        let mut failed = Ok(());
        kind.for_each_value_mut(|v| match made.address(self, out, renamed, *v, m) {
            Ok(new) => *v = new,
            Err(e) => failed = Err(e),
        });
        failed?;
        let ends = !matches!(made.parts.types.get(inst.ty), Some(Type::Void));
        let new = new(out, inst.ty, kind, m)?;
        Ok(if ends {
            Becomes::Value(new)
        } else {
            Becomes::Nothing
        })
    }
}

/// How far past its base an element `indices` reach lies, every element of an array taken as the
/// first; `None` of a type with no layout. An offset in bytes is one.
fn past(
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    src_ty: TypeId,
    indices: &[Value],
) -> Option<u64> {
    let bytes = matches!(parts.types.get(src_ty), Some(Type::Int(8)));
    let mut at = 0u64;
    for step in gep::steps((&parts.types, &parts.consts), layouts, src_ty, indices) {
        match step? {
            Step::Field(offset) => at = at.checked_add(offset)?,
            Step::Elements { konst, .. } if bytes => {
                at = at.wrapping_add(konst.unwrap_or(0).cast_unsigned());
            }
            Step::Elements { .. } => {}
        }
    }
    Some(at)
}

/// The integer `v` of type `from` as one of type `to`, as a cast to or from a pointer sizes it.
fn resized(
    parts: &ModuleParts,
    out: &mut Body,
    v: Value,
    (from, to): (Option<TypeId>, TypeId),
    m: &mut Meter,
) -> Result<Value, Error> {
    let bits = |ty: Option<TypeId>| ty.and_then(|ty| parts.types.int_bits(ty));
    let op = match (bits(from), bits(Some(to))) {
        (Some(from), Some(to)) if from < to => CastOp::ZExt,
        (Some(from), Some(to)) if from > to => CastOp::Trunc,
        _ => return Ok(v),
    };
    let kind = InstKind::cast(op, v);
    out.push_inst(Inst { ty: to, kind }, m).map(Value::Inst)
}

/// What the new body is built with.
struct Made<'p> {
    parts: &'p mut ModuleParts,
    /// `i64`.
    word: TypeId,
    /// The mixed PHIs, each by the old one's name.
    phis: BTreeMap<InstId, InstId>,
    /// The integers of their entries that are not mixed: the old PHI, which entry, its integer.
    entries: Vec<(InstId, usize, Value)>,
    /// The old addresses that are not mixed and are made of a null one.
    nulls: BTreeSet<InstId>,
}

impl Made<'_> {
    /// Whether old pointer `v` is null wherever it is an address.
    fn is_null(&self, found: &Found<'_>, v: Value) -> bool {
        let Value::Inst(i) = v else { return false };
        let ty = found.body.insts.get(i).map(|inst| inst.ty);
        self.nulls.contains(&i)
            || found.is_mixed(v) && ty.is_some_and(|ty| found.is_none(self.parts, v, ty))
    }

    fn constant(&mut self, value: Const, m: &mut Meter) -> Result<Value, Error> {
        let ty = self.word;
        let c = self.parts.consts.intern(Constant { ty, value }, m)?;
        Ok(Value::Const(c))
    }

    /// The integer of old pointer `v`, built at the end of `out` where it is not mixed.
    fn integer(
        &mut self,
        found: &Found<'_>,
        out: &mut Body,
        renamed: &Renamed,
        v: Value,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        if found.is_mixed(v) {
            return Ok(renamed.value(v));
        }
        if self.is_null(found, v) {
            return self.constant(Const::Int(0), m);
        }
        if let Value::Const(c) = v {
            match self.parts.consts.get(c).map(|c| &c.value) {
                Some(Const::Null) => return self.constant(Const::Int(0), m),
                Some(Const::Undef | Const::Poison) => return self.constant(Const::Undef, m),
                _ => {}
            }
        }
        let kind = InstKind::cast(CastOp::PtrToInt, renamed.value(v));
        let ty = self.word;
        out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
    }

    /// Old operand `v` as an instruction that is none of the above reads it: a mixed pointer made
    /// of its integer.
    fn address(
        &mut self,
        found: &Found<'_>,
        out: &mut Body,
        renamed: &Renamed,
        v: Value,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let ty = found.body.value_ty(&self.parts.consts, found.params, v);
        match ty.filter(|_| found.is_mixed(v)) {
            Some(ty) if found.is_none(self.parts, v, ty) => zero_of(self.parts, ty, m),
            Some(ty) => {
                let kind = InstKind::cast(CastOp::IntToPtr, renamed.value(v));
                out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
            }
            None => Ok(renamed.value(v)),
        }
    }
}
