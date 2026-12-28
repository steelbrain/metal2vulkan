//! Thread-memory fields one store writes, read as the value it stored.
//!
//! A C++ lambda that captures by reference, or a struct passed to a function by pointer, leaves
//! pointers in thread memory: a closure is an `alloca` of pointers to the captured locals, each
//! stored once where the closure is made and loaded back in its call operator's body. Once
//! inlining has made the entry one body, each such load reads a field of an `alloca` that one
//! store wrote, earlier on every path. Lowering keeps an object whose address is stored, or that
//! holds pointers, in the private arena, and reaches memory through a pointer loaded back from it
//! at an offset only the run knows, which a driver backs with scratch memory. This pass reads each
//! such load as the value its store stored, as LLVM's single-store promotion does, so an access
//! through it is an access at a constant offset of the object it points into, and removes an
//! object no read is left of, with its stores.
//!
//! An `alloca` is an **object** here when it allocates a constant count of a sized type, at most
//! [`MAX_BYTES`], and every use of its address, and of every address derived from it by
//! `getelementptr`s at constant indices and by bitcasts, is one of those derivations, the address
//! of a plain (non-volatile, non-atomic) load or store, or the destination or source of a plain
//! `llvm.memset`, `llvm.memcpy` or `llvm.memmove`. Its address is never stored, passed to another
//! call, merged by a `phi` or `select`, compared or made an integer, so no other pointer reaches
//! its bytes: they are written by those stores and calls alone. A load of an object at a constant
//! offset is read as the value of a store when:
//!
//! - that store is the one write of the object (a store or a memory call) that covers any of the
//!   load's bytes, and it writes exactly them, a value of the load's type, which is no aggregate
//!   holding a pointer, and not the null pointer of a space other than device or constant; and
//! - the store dominates the load (it is earlier in the load's block, or its block dominates the
//!   load's).
//!
//! Every path to the load runs the store, and no other write reaches those bytes, so the load
//! reads what the store's latest run stored: the value of its operand at that run. The operand
//! dominates the store, and no run of the operand's definition comes between the store's latest
//! run and the load (one would make a path from the definition to the load that avoids the store,
//! and the definition dominates the store), so that value is the one SSA names at the load. A load
//! the rule does not cover (a field two writes reach, a part of a field, a field no store wrote, a
//! load before its store) stays as it is.
//!
//! The null pointer of a thread or threadgroup space has no representation as a value in lowering:
//! its null is an arena offset the memory plan sets aside only for a pointer it holds in memory. So
//! a load that would read such a null stays a load, and its object stays. An aggregate that holds
//! a pointer is never a value in lowering either: each `extractvalue` of one is the pointer or value
//! its insertion chain inserted, or a member loaded from memory, and such a null is among the
//! members an insertion chain can carry. So a load of such an aggregate stays too.
//!
//! A load read as the bits of a pointer (`ptrtoint p` of an integer as wide as `p`) that an
//! `inttoptr` turns back into a pointer of `p`'s own type is the round trip through memory the
//! memory plan reads as the pointer the slot holds; the `inttoptr` is read as `p` itself, so the
//! round trip stays the pointer once its memory goes.
//!
//! An object that holds a pointer may also hold an array whose elements the run indexes (a struct of
//! textures and of numbers a loop writes). Where the index is below the array's length in every run
//! ([`Bounds`]), or the array's elements hold pointers, the access stays in the array, so nothing is
//! known of the array's bytes alone: the object stays, its other fields are read as ever, and a store
//! of one nothing reads any more goes. Any other index may run on past the array: the compiler walks
//! a struct's bytes as an index into its first array. A load by one reads any byte of the object, so
//! each of its stores stays; a store by one writes any byte, so nothing of the object is followed.
//!
//! An object that no load and no memory call reads after that is read by nothing: its stores, the
//! memory calls that write it, its derived addresses and the `alloca` go. A stored address that
//! was its own object's only use outside its accesses no longer escapes, so that object is an
//! object in the next round: the closure's fields are read as the captured locals' addresses in
//! one round, the closure goes, and the locals are plain objects of their own, which the memory
//! plan holds typed, at the offsets the accesses name. A round that finds neither loads as its bits a
//! pointer that is stored and read back so ([`super::pointer_words`]), or splits the accesses
//! of whole structs that hold a pointer into their members' ([`super::aggregates::of_objects`]), or,
//! with none of those, makes the copies
//! into the objects of the fields their loads read ([`super::copies`]), for the next to read. At most
//! [`ROUNDS`] rounds run, each over the body the last rebuilt.

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::{Cfg, DomTree};
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::bounds::Bounds;
use crate::ir::gep::{self, Over, Step};
use crate::ir::{AddrSpace, Const, Type, TypeId, TypeLayouts, Value};
use crate::ir::{BlockId, Body, Callee, CastOp, Idx, Inst, InstId, InstKind, Layout, ModuleParts};

use super::pieces::{gep_offset, int};
use super::rewrite::{apply, filled, invariant, push, scoped, BodyEdit};
use super::{aggregates, copies, pointer_words, promote};

/// The most rounds: a round removes the objects whose stores held the next round's addresses, one
/// for each function a front end that optimizes nothing passed an address through.
pub(super) const ROUNDS: usize = 24;

/// The largest object whose bytes are followed.
pub(super) const MAX_BYTES: u64 = 1 << 16;

/// No write covers the byte.
const NONE: u32 = u32::MAX;

/// More than one write covers the byte.
const MANY: u32 = u32::MAX - 1;

/// Where an address points: into which object, and at which byte offset (`None`: an offset only
/// the run knows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    object: u32,
    at: Option<u64>,
    /// With no offset: the array the run indexes, where the address stays in one.
    within: Option<Within>,
}

/// An address inside an array the run indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Within {
    /// The array's offset in its object, and its type.
    at: u64,
    array: TypeId,
    /// The bytes from the address to the end of the array that are left in every run.
    room: u64,
}

/// One write of an object.
#[derive(Clone, Copy, Debug)]
pub(super) struct Write {
    pub at: u64,
    pub len: u64,
    /// The store, with its value; `None` for a memory call.
    pub store: Option<(InstId, Value)>,
}

/// One `alloca` and what reaches it.
#[derive(Debug)]
pub(super) struct Object {
    pub inst: InstId,
    /// Its bytes; `None` when it is no object (module docs).
    pub bytes: Option<u64>,
    /// Its address escapes, or an access of it is at an offset only the run knows.
    pub out: bool,
    /// A memory call reads it.
    pub copied: bool,
    /// A memory call reads it from an offset only the run knows.
    pub copied_somewhere: bool,
    /// An access reads it at an offset only the run knows: any byte of it.
    pub read_somewhere: bool,
    /// Its type holds a pointer.
    pub pointers: bool,
    /// The arrays in it that accesses reach at an index only the run knows, of an object that holds
    /// a pointer: nothing is known of what their bytes hold, and the rest of it is as ever.
    pub indexed: Vec<Array>,
    pub writes: Vec<Write>,
    /// Its loads: the load, its offset and its type.
    pub loads: Vec<(InstId, u64, TypeId)>,
    /// Its derived addresses, its stores and the memory calls that write it.
    pub owned: Vec<InstId>,
}

/// An array in an object: its offset, its bytes and its type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Array {
    pub at: u64,
    pub len: u64,
    pub ty: TypeId,
}

impl Object {
    /// Whether the `len` bytes from `at` share one with an array the run indexes.
    pub fn indexes(&self, at: u64, len: u64) -> bool {
        let end = at.saturating_add(len);
        (self.indexed.iter()).any(|a| a.at < end && at < a.at.saturating_add(a.len))
    }

    /// Record an access of `len` bytes at an offset only the run knows, `within` an array of the
    /// object or anywhere in it: a load then reads any byte of it, and a store lets it out.
    fn reached(
        &mut self,
        cx: Cx<'_>,
        (within, len, reads): (Option<Within>, Option<u64>, bool),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let stays = |w: &Within| self.pointers && len.is_some_and(|len| len <= w.room);
        let array = within.filter(stays).and_then(|w| {
            let (at, ty) = (w.at, w.array);
            let len = cx.layouts.alloc_size(ty)?;
            let inside = at.checked_add(len)? <= self.bytes?;
            inside.then_some(Array { at, len, ty })
        });
        match array {
            Some(a) if self.indexed.contains(&a) => Ok(()),
            Some(a) if !self.indexes(a.at, a.len) => push(&mut self.indexed, a, m, held),
            _ => {
                self.read_somewhere |= reads && self.pointers;
                self.out |= !(reads && self.pointers);
                Ok(())
            }
        }
    }
}

/// One plain memory call that writes or copies an object.
#[derive(Clone, Copy, Debug)]
pub(super) struct Move {
    pub call: InstId,
    /// The address it writes, and the object and offset there.
    pub to: Value,
    pub dst: Option<(u32, u64)>,
    /// The address it copies, and the object and offset there; or what it fills with.
    pub from: Value,
    pub src: Option<(u32, u64)>,
    /// Whether it copies (`llvm.memcpy`, `llvm.memmove`) rather than fills (`llvm.memset`).
    pub copies: bool,
    /// Its bytes, `None` where only the run knows how many.
    pub len: Option<u64>,
    /// The alignment it states of every address it takes, in bytes.
    pub align: u64,
}

/// What [`forward`] did to a body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Read {
    /// It changed the body.
    pub changed: bool,
    /// Fields several stores write are read as values ([`promote`]).
    pub values: bool,
}

/// `body` with every load of thread memory that one store wrote read as its value, and every
/// object nothing reads removed (module docs), and once no such load is left, the fields several
/// stores write read as values ([`promote`]); `params` type its arguments. Says what
/// changed; returns `body` itself when nothing did.
pub(super) fn forward(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<(Body, Read), Error> {
    let mut body = body;
    let mut read = Read::default();
    let mut members = false;
    for _ in 0..ROUNDS {
        match round(&mut body, parts, params, m)? {
            Round::Nothing => break,
            Round::Forwarded => read.changed = true,
            Round::Split(split) => {
                body.release(m);
                body = split;
                read.changed = true;
            }
            Round::Members(split) => {
                body.release(m);
                body = split;
                read.changed = true;
                members = true;
            }
            Round::Values(values) => {
                body.release(m);
                body = values;
                read = Read {
                    changed: true,
                    values: true,
                };
                break;
            }
        }
    }
    if members {
        body = super::members::read_all(body, parts, params, m)?;
    }
    Ok((body, read))
}

/// What a round did.
enum Round {
    Nothing,
    /// It read loads as the values of one store, or removed objects.
    Forwarded,
    /// This is the body with the copies into its objects made of the fields that are read.
    Split(Body),
    /// This is the body with the accesses of whole structs that hold a pointer made of their members.
    Members(Body),
    /// It changed nothing itself, and this is the body with its fields read as values.
    Values(Body),
}

/// What a round reads: the body, the module's tables, the type layouts, and the entry's parameter
/// types.
#[derive(Clone, Copy)]
pub(super) struct Cx<'a> {
    pub body: &'a Body,
    pub parts: &'a ModuleParts,
    pub layouts: &'a TypeLayouts,
    pub params: &'a [TypeId],
}

impl Cx<'_> {
    /// The type of `v`.
    pub fn ty_of(&self, v: Value) -> Option<TypeId> {
        self.body.value_ty(&self.parts.consts, self.params, v)
    }
}

/// One round over `body`.
fn round(
    body: &mut Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Round, Error> {
    if !body
        .insts
        .iter()
        .any(|(_, i)| matches!(i.kind, InstKind::Alloca { .. }))
    {
        return Ok(Round::Nothing);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    // The plan's tables and the layouts are back in the ledger before the body is rewritten.
    scoped(m, |m, edit_held| {
        let found = scoped(m, |m, held| {
            let cx = Cx {
                body,
                parts,
                layouts: &layouts,
                params,
            };
            let (objects, moves) = objects_of(cx, m, held)?;
            if let Some(edit) = plan(cx, &objects, m, edit_held)? {
                return Ok(Err(edit));
            }
            if let Some(edit) = pointer_words::read(cx, &objects, m, edit_held)? {
                return Ok(Err(edit));
            }
            let typed = (&layouts, params);
            if let Some(split) = aggregates::of_objects(body, parts, typed, &objects, m, held)? {
                return Ok(Ok(Round::Members(split)));
            }
            if let Some(split) = copies::split(body, parts, typed, (&objects, &moves), m, held)? {
                return Ok(Ok(Round::Split(split)));
            }
            let values = promote::read(body, parts, typed, objects, m, held)?;
            Ok(Ok(values.map_or(Round::Nothing, Round::Values)))
        });
        m.release(layout_bytes(parts));
        match found? {
            Err(edit) => apply(body, &edit, &|c| c, m).map(|()| Round::Forwarded),
            Ok(done) => Ok(done),
        }
    })
}

/// What [`TypeLayouts::new`] charges for the types of `parts`.
pub(super) fn layout_bytes(parts: &ModuleParts) -> usize {
    parts.types.len() * std::mem::size_of::<Option<Layout>>()
}

/// Read the loads of `objects`, the body's, and remove what nothing reads: the edit that does so,
/// its tables charged to `edit_held`, or `None` when that changes nothing.
fn plan(
    cx: Cx<'_>,
    objects: &[Object],
    m: &mut Meter,
    edit_held: &mut usize,
) -> Result<Option<BodyEdit>, Error> {
    if objects.is_empty() {
        return Ok(None);
    }
    // The loads read as their store's value, and the objects nothing reads.
    let mut edit = BodyEdit::keep_all(cx.body, m, edit_held)?;
    let mut dom: Option<DomTree<BlockId>> = None;
    let mut changed = false;
    let r = (|| -> Result<(), Error> {
        for o in objects {
            m.tick(1)?;
            changed |= decide(cx, o, &mut dom, &mut edit, m)?;
        }
        Ok(())
    })();
    if let Some(d) = dom {
        m.release(d.ledger_bytes());
    }
    r?;
    if !changed {
        return Ok(None);
    }
    round_trips(cx, &mut edit, m)?;
    Ok(Some(edit))
}

/// Every `alloca` of the body with what reaches it (module docs), and the memory calls that write or
/// copy one, in the body's order, charged to `held`.
pub(super) fn objects_of(
    cx: Cx<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(Vec<Object>, Vec<Move>), Error> {
    let Cx {
        body,
        parts,
        layouts,
        ..
    } = cx;
    let n = body.insts.len();
    // Each instruction's place: an object's `alloca`, or an address derived from one.
    let mut objects: Vec<Object> = Vec::new();
    let mut places: Vec<Option<Place>> = filled(m, held, n, None)?;
    let mut done: Vec<bool> = filled(m, held, n, false)?;
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Alloca { ty, count, .. } = inst.kind {
            let bytes = int(parts, count)
                .and_then(|c| layouts.alloc_size(ty)?.checked_mul(c))
                .filter(|&b| b <= MAX_BYTES);
            let object = u32::try_from(objects.len()).map_err(|_| past_index())?;
            let o = Object {
                inst: i,
                bytes,
                out: bytes.is_none(),
                copied: false,
                copied_somewhere: false,
                read_somewhere: false,
                pointers: parts.types.holds_pointer(ty),
                indexed: Vec::new(),
                writes: Vec::new(),
                loads: Vec::new(),
                owned: Vec::new(),
            };
            push(&mut objects, o, m, held)?;
            if let Some(slot) = places.get_mut(i.index()) {
                *slot = Some(Place {
                    object,
                    at: Some(0),
                    within: None,
                });
            }
            if let Some(d) = done.get_mut(i.index()) {
                *d = true;
            }
        }
    }
    let mut moves: Vec<Move> = Vec::new();
    if objects.is_empty() {
        return Ok((objects, moves));
    }
    let mut chain: Vec<InstId> = Vec::new();
    let mut bounds = Bounds::new(&parts.types, &parts.consts, body);
    for (i, _) in body.insts.iter() {
        m.tick(1)?;
        let known = (&mut places[..], &mut done[..], &mut bounds);
        place_of(cx, i, known, (&mut chain, held), m)?;
    }

    // Each use of an object's address.
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        uses(cx, (i, inst), &places, (&mut objects, &mut moves), m, held)?;
    }
    Ok((objects, moves))
}

/// Read each `inttoptr` of a load `edit` reads as a pointer's bits, at the pointer's width and to
/// its type, as that pointer (module docs).
fn round_trips(cx: Cx<'_>, edit: &mut BodyEdit, m: &mut Meter) -> Result<(), Error> {
    for (i, inst) in cx.body.insts.iter() {
        m.tick(1)?;
        let InstKind::Cast {
            op: CastOp::IntToPtr,
            v: Value::Inst(load),
        } = inst.kind
        else {
            continue;
        };
        // What the load is read as, through loads read as other loads' values.
        let mut at = load;
        let mut steps = 0usize;
        while let Some(Some(Value::Inst(next))) = edit.replace.get(at.index()).copied() {
            m.tick(1)?;
            at = next;
            steps += 1;
            if steps > cx.body.insts.len() {
                return Err(past_index());
            }
        }
        if at == load {
            continue;
        }
        let Some(InstKind::Cast {
            op: CastOp::PtrToInt,
            v: ptr,
        }) = cx.body.insts.get(at).map(|n| &n.kind)
        else {
            continue;
        };
        let bits = cx.body.insts.get(load).map(|n| n.ty);
        let wide = bits.and_then(|t| cx.layouts.store_size(t));
        if cx.ty_of(*ptr) == Some(inst.ty)
            && wide.is_some()
            && wide == cx.layouts.store_size(inst.ty)
        {
            edit.replace(i, *ptr);
        }
    }
    Ok(())
}

/// Record the uses instruction `inst` (`i`) makes of the objects' addresses (module docs), and the
/// memory call it is of one.
fn uses(
    cx: Cx<'_>,
    (i, inst): (InstId, &Inst),
    places: &[Option<Place>],
    (objects, moves): (&mut [Object], &mut Vec<Move>),
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let place = |v: Value| match v {
        Value::Inst(i) => places.get(i.index()).copied().flatten(),
        _ => None,
    };
    let escape = |v: Value, objects: &mut [Object]| {
        if let Some(o) = place(v).and_then(|p| objects.get_mut(p.object as usize)) {
            o.out = true;
        }
    };
    let own = place(Value::Inst(i));
    match &inst.kind {
        // A derivation: its own uses are its object's.
        InstKind::Gep { base, .. } if own.is_some() => {
            if let Some(o) = place(*base).and_then(|p| objects.get_mut(p.object as usize)) {
                push(&mut o.owned, i, m, held)?;
            }
        }
        InstKind::Cast {
            op: CastOp::Bitcast,
            v,
        } if own.is_some() => {
            if let Some(o) = place(*v).and_then(|p| objects.get_mut(p.object as usize)) {
                push(&mut o.owned, i, m, held)?;
            }
        }
        InstKind::Load {
            ptr,
            volatile: false,
            atomic: None,
            ..
        } => {
            if let Some(p) = place(*ptr) {
                if let Some(o) = objects.get_mut(p.object as usize) {
                    match p.at {
                        Some(at) => push(&mut o.loads, (i, at, inst.ty), m, held)?,
                        None => {
                            let len = cx.layouts.store_size(inst.ty);
                            o.reached(cx, (p.within, len, true), m, held)?;
                        }
                    }
                }
            }
        }
        InstKind::Store {
            val,
            ptr,
            volatile: false,
            atomic: None,
            ..
        } => {
            escape(*val, objects);
            if let Some(p) = place(*ptr) {
                let len = cx.ty_of(*val).and_then(|t| cx.layouts.store_size(t));
                if let Some(o) = objects.get_mut(p.object as usize) {
                    match (p.at, len) {
                        (Some(at), Some(len)) => {
                            let w = Write {
                                at,
                                len,
                                store: Some((i, *val)),
                            };
                            push(&mut o.writes, w, m, held)?;
                            push(&mut o.owned, i, m, held)?;
                        }
                        (None, Some(_)) => o.reached(cx, (p.within, len, false), m, held)?,
                        _ => o.out = true,
                    }
                }
            }
        }
        InstKind::Call(c) => match (memory_call(&c.callee), &*c.args) {
            (Some(copies), &[dst, src, len, ..]) => {
                for &v in c.args.iter().skip(2) {
                    escape(v, objects);
                }
                let known = |v: Value| place(v).and_then(|p| Some((p.object, p.at?)));
                let (to, from) = (known(dst), known(src).filter(|_| copies));
                if place(dst).is_some() || copies && place(src).is_some() {
                    let ends = if copies { 2 } else { 1 };
                    let stated = |k: usize| {
                        let p = c.attrs.as_ref().and_then(|a| a.params.get(k));
                        p.and_then(|p| p.align).map_or(1, |a| a.bytes())
                    };
                    let call = Move {
                        call: i,
                        to: dst,
                        dst: to,
                        from: src,
                        src: from,
                        copies,
                        len: int(cx.parts, len),
                        align: (0..ends).map(stated).min().unwrap_or(1),
                    };
                    push(moves, call, m, held)?;
                }
                if let Some(p) = place(dst) {
                    if let Some(o) = objects.get_mut(p.object as usize) {
                        match p.at {
                            // A write of a length only the run knows covers every byte from its
                            // start.
                            Some(at) => {
                                let len = int(cx.parts, len)
                                    .unwrap_or_else(|| o.bytes.map_or(0, |b| b.saturating_sub(at)));
                                let w = Write {
                                    at,
                                    len,
                                    store: None,
                                };
                                push(&mut o.writes, w, m, held)?;
                                push(&mut o.owned, i, m, held)?;
                            }
                            None => o.out = true,
                        }
                    }
                }
                if copies {
                    if let Some(p) = place(src) {
                        let o = objects.get_mut(p.object as usize).ok_or_else(past_index)?;
                        o.copied = true;
                        o.copied_somewhere |= p.at.is_none();
                    }
                } else {
                    escape(src, objects);
                }
            }
            _ => inst.kind.for_each_value(|v| escape(v, objects)),
        },
        // Every other use of an address lets it out.
        other => other.for_each_value(|v| escape(v, objects)),
    }
    Ok(())
}

/// Read each load of object `o` that one dominating store wrote as its value, and remove `o`
/// when no read of it is left (module docs). The dominator tree is built the first time a store and
/// its load are in different blocks. Says whether `edit` changed.
fn decide(
    cx: Cx<'_>,
    o: &Object,
    dom: &mut Option<DomTree<BlockId>>,
    edit: &mut BodyEdit,
    m: &mut Meter,
) -> Result<bool, Error> {
    let (false, Some(bytes)) = (o.out, o.bytes) else {
        return Ok(false);
    };
    let len = usize::try_from(bytes).map_err(|_| past_index())?;
    // The one write covering each byte: `NONE` for none, `MANY` for more than one.
    let mut owner: Vec<u32> = Vec::new();
    m.reserve_exact(&mut owner, len)?;
    owner.resize(len, NONE);
    // The loads that stay, of an object that stays for an array the run indexes.
    let mut stay: Vec<(u64, u64)> = Vec::new();
    let r = (|| -> Result<bool, Error> {
        let mut read_left = o.copied || o.read_somewhere || !o.indexed.is_empty();
        if !o.indexed.is_empty() {
            m.reserve_exact(&mut stay, o.loads.len())?;
        }
        for (k, w) in o.writes.iter().enumerate() {
            m.tick(1 + u32::try_from(w.len >> 10).unwrap_or(u32::MAX))?;
            let k = u32::try_from(k).map_err(|_| past_index())?;
            let span =
                w.at.checked_add(w.len)
                    .filter(|&e| e <= bytes)
                    .and_then(|e| owner.get_mut(w.at as usize..e as usize));
            let Some(span) = span else {
                // A write past the object's end: its bytes are not followed.
                return Ok(false);
            };
            for b in span {
                *b = if *b == NONE { k } else { MANY };
            }
        }
        for a in &o.indexed {
            let span = owner.get_mut(a.at as usize..a.at.saturating_add(a.len) as usize);
            span.ok_or_else(past_index)?.fill(MANY);
        }
        let mut changed = false;
        for &(load, at, ty) in &o.loads {
            m.tick(1)?;
            let size = cx.layouts.store_size(ty).unwrap_or(u64::MAX);
            let store = cx.layouts.store_size(ty).and_then(|n| {
                let span = owner.get(at as usize..usize::try_from(at.checked_add(n)?).ok()?)?;
                let &k = span.first()?;
                if k == NONE || k == MANY || span.iter().any(|&x| x != k) {
                    return None;
                }
                let w = o.writes.get(k as usize)?;
                let (store, val) = w.store?;
                let value = (!cx.parts.types.holds_pointer(ty)
                    || matches!(cx.parts.types.get(ty), Some(Type::Ptr { .. })))
                    && !memory_null(cx, val);
                (value && w.at == at && w.len == n && cx.ty_of(val)? == ty).then_some((store, val))
            });
            let Some((store, val)) = store else {
                read_left = true;
                if !o.indexed.is_empty() {
                    stay.push((at, size));
                }
                continue;
            };
            let (Some(sb), Some(lb)) = (cx.body.block_of(store), cx.body.block_of(load)) else {
                return Err(invariant("an access in no block"));
            };
            let dominates = if sb == lb {
                store.raw() < load.raw()
            } else {
                if dom.is_none() {
                    let cfg = Cfg::build(cx.body, m)?;
                    let built = DomTree::compute(&cfg, m);
                    m.release(cfg.ledger_bytes());
                    *dom = Some(built?);
                }
                dom.as_ref().is_some_and(|d| d.dominates(sb, lb))
            };
            if dominates {
                edit.replace(load, val);
                changed = true;
            } else {
                read_left = true;
                if !o.indexed.is_empty() {
                    stay.push((at, size));
                }
            }
        }
        if !o.indexed.is_empty() && !o.copied && !o.read_somewhere {
            // The stores of bytes nothing reads go, as they would with the object.
            for w in &o.writes {
                m.tick(1 + u32::try_from(stay.len()).unwrap_or(u32::MAX))?;
                let end = w.at.saturating_add(w.len);
                let read = o.indexes(w.at, w.len)
                    || (stay.iter()).any(|&(at, len)| at < end && w.at < at.saturating_add(len));
                if let (Some((store, _)), false) = (w.store, read) {
                    edit.delete(store);
                    changed = true;
                }
            }
        }
        if !read_left {
            for &i in &o.owned {
                edit.delete(i);
            }
            edit.delete(o.inst);
            changed = true;
        }
        Ok(changed)
    })();
    m.release(len * std::mem::size_of::<u32>());
    m.release(stay.capacity() * std::mem::size_of::<(u64, u64)>());
    r
}

/// Whether `v` is the null pointer of a space other than device or constant, which lowering holds
/// only in memory (module docs).
fn memory_null(cx: Cx<'_>, v: Value) -> bool {
    let Value::Const(k) = v else {
        return false;
    };
    let space = match cx.parts.consts.ty(k).and_then(|t| cx.parts.types.get(t)) {
        Some(Type::Ptr { space }) => *space,
        _ => return false,
    };
    !matches!(space, AddrSpace::Device | AddrSpace::Constant)
        && matches!(cx.parts.consts.get(k).map(|c| &c.value), Some(Const::Null))
}

/// Whether `callee` is a plain memory call, and whether it reads its second argument: `memcpy`
/// and `memmove` copy from it, `memset` fills with it. `None` for any other call.
fn memory_call(callee: &Callee) -> Option<bool> {
    match callee {
        Callee::Llvm {
            op: LlvmIntrinsic::Memcpy {
                volatile: false, ..
            },
            ..
        } => Some(true),
        Callee::Llvm {
            op: LlvmIntrinsic::Memset {
                volatile: false, ..
            },
            ..
        } => Some(false),
        _ => None,
    }
}

/// Set the place of instruction `i` and of the derivations it is reached through: a
/// `getelementptr` or bitcast of a placed address is placed in its object, at the base's offset
/// plus its constant indices' (an offset only the run knows when one is not constant).
fn place_of<'a>(
    cx: Cx<'a>,
    i: InstId,
    (places, done, bounds): (&mut [Option<Place>], &mut [bool], &mut Bounds<'a>),
    (chain, held): (&mut Vec<InstId>, &mut usize),
    m: &mut Meter,
) -> Result<(), Error> {
    // Walk down to a decided instruction, then decide the chain back up.
    chain.clear();
    let mut at = i;
    loop {
        if done.get(at.index()).copied().unwrap_or(true) {
            break;
        }
        m.tick(1)?;
        push(chain, at, m, held)?;
        let base = match cx.body.insts.get(at).map(|n| &n.kind) {
            Some(InstKind::Gep { base, .. })
            | Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: base,
            }) => *base,
            _ => break,
        };
        match base {
            Value::Inst(b) => at = b,
            _ => break,
        }
    }
    while let Some(c) = chain.pop() {
        let place = match cx.body.insts.get(c).map(|n| &n.kind) {
            Some(InstKind::Gep {
                src_ty,
                base: Value::Inst(b),
                indices,
                ..
            }) => places.get(b.index()).copied().flatten().map(|p| {
                let gep = (c, *src_ty, &**indices);
                let Some(base) = p.at else {
                    let within = p.within.and_then(|w| {
                        let far = farthest(cx, bounds, gep, 0)?;
                        let room = w.room.checked_sub(far)?;
                        Some(Within { room, ..w })
                    });
                    return Place { within, ..p };
                };
                let by = gep_offset(cx.parts, cx.layouts, *src_ty, indices);
                let within = match by {
                    Some(_) => None,
                    None => array_of(cx, bounds, gep).and_then(|w| {
                        let at = base.checked_add(w.at)?;
                        Some(Within { at, ..w })
                    }),
                };
                Place {
                    object: p.object,
                    at: by.and_then(|by| base.checked_add(by)),
                    within,
                }
            }),
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: Value::Inst(b),
            }) => places.get(b.index()).copied().flatten(),
            _ => None,
        };
        if let Some(slot) = places.get_mut(c.index()) {
            *slot = place;
        }
        if let Some(d) = done.get_mut(c.index()) {
            *d = true;
        }
    }
    Ok(())
}

/// The array that the first index of `getelementptr` `id`, over `src_ty` by `indices`, which is no
/// constant indexes, where the address stays in it ([`farthest`]). `None` where that index steps over
/// the pointer or a vector's lanes, or the address may leave the array.
fn array_of<'a>(
    cx: Cx<'a>,
    bounds: &mut Bounds<'a>,
    (id, src_ty, indices): (InstId, TypeId, &[Value]),
) -> Option<Within> {
    let types = &cx.parts.types;
    let (mut at, mut into) = (0u64, None);
    let steps = gep::steps((types, &cx.parts.consts), cx.layouts, src_ty, indices);
    for (n, (step, &index)) in steps.zip(indices).enumerate() {
        let by = match (step?, into) {
            (
                Step::Elements {
                    konst: None, over, ..
                },
                Some(array),
            ) => {
                let Over::Array(_) = over else { return None };
                let far = farthest(cx, bounds, (id, src_ty, indices), n)?;
                let room = cx.layouts.alloc_size(array)?.checked_sub(far)?;
                return Some(Within { at, array, room });
            }
            (Step::Elements { konst, elem, .. }, _) => {
                into = Some(elem);
                let k = u64::try_from(konst?).ok()?;
                k.checked_mul(cx.layouts.alloc_size(elem)?)?
            }
            (Step::Field(offset), Some(of)) => {
                let Some(Type::Struct { fields, .. }) = types.get(of) else {
                    return None;
                };
                let k = usize::try_from(int(cx.parts, index)?).ok()?;
                into = Some(*fields.get(k)?);
                offset
            }
            (Step::Field(_), None) => return None,
        };
        at = at.checked_add(by)?;
    }
    None
}

/// The most bytes the indices of `getelementptr` `id` from the one at `from` on add to its address,
/// where they take none away. Each index that is no constant is one of its array's elements: its
/// bound says so ([`Bounds`]), or the elements hold a pointer, and no program walks other members
/// through such an array. `None` for any other index: the compiler walks a struct's bytes, or its
/// numbers of one type, as an index into its first array that runs on past that array's end.
fn farthest<'a>(
    cx: Cx<'a>,
    bounds: &mut Bounds<'a>,
    (id, src_ty, indices): (InstId, TypeId, &[Value]),
    from: usize,
) -> Option<u64> {
    let types = &cx.parts.types;
    let steps = gep::steps((types, &cx.parts.consts), cx.layouts, src_ty, indices);
    let mut far = 0u64;
    for step in steps.skip(from) {
        let by = match step? {
            Step::Field(offset) => offset,
            Step::Elements {
                index,
                konst,
                elem,
                over,
            } => {
                let most = match konst {
                    Some(k) => u64::try_from(k).ok()?,
                    None => {
                        let len = over.count()?;
                        match bounds.most(index, id).filter(|most| *most < len) {
                            Some(most) => most,
                            None if types.holds_pointer(elem) => len.checked_sub(1)?,
                            None => return None,
                        }
                    }
                };
                most.checked_mul(cx.layouts.alloc_size(elem)?)?
            }
        };
        far = far.checked_add(by)?;
    }
    Some(far)
}

/// An object or byte index past its type: the internal invariant's refusal.
pub(super) fn past_index() -> Error {
    crate::error::invariant("thread-memory forwarding: an index past its type")
}
