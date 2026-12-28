//! Copies into thread memory, made of the fields their object's loads read.
//!
//! A front end that optimizes nothing assigns a struct by `llvm.memcpy`, and an argument buffer's
//! struct reaches the function that uses it through a chain of such copies, from one stack
//! allocation to the next. The pointers it holds (an indirect command buffer's, a function table's,
//! a texture's) are then loaded from thread memory, where lowering cannot say which argument's
//! they are, and every other field is read back from memory the copy filled.
//!
//! [`split`] replaces each plain copy into an object of [`super::forward`] (a stack allocation
//! whose every access is at a constant offset) by a load and a store for each field of the object
//! that something reads, and nothing for the bytes nothing reads; a fill of zeros becomes a store
//! of the type's zero for each. `forward` then reads each load as the value the store stored,
//! and the object goes. The loads are where the copy was, so each reads what the copy read, and
//! they come before the stores, so a copy whose operands overlap (`llvm.memmove`) is exact.
//!
//! An object's **fields** are the places its loads read, each with its type, and those that a
//! copy out of it moves into fields of another such object. A copy stays, and with it every copy
//! into the object it reads, when
//!
//! - it copies the object by a length only the run knows or from an offset only the run knows, or to
//!   memory whose copies stay, unless stores alone wrote what it copies, a pointer among them, to
//!   thread memory (an element of an array the run indexes): the fields are then what those stores
//!   wrote ([`stored`]);
//! - two fields share bytes and are not the same bytes of one type, or the object has more than
//!   [`MAX_FIELDS`];
//! - a field is an aggregate that holds a pointer, or lies in part outside the bytes copied;
//! - the copy states an alignment below a field's own at either end, or
//! - it is a fill of anything but zeros, or of zeros over a pointer lowering holds no null of as a
//!   value (`forward`'s module docs).

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{AddrSpace, Align, Body, Const, ConstTable, Constant, Inst, InstId, InstKind};
use crate::ir::{ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::forward::{past_index, Array, Cx, Move, Object};
use super::pieces::{int, Bytes};
use super::rewrite::{expand, filled, invariant, push, Becomes};

/// The most fields of one object that copies are split into.
pub(super) const MAX_FIELDS: usize = 128;

/// One place an object is read at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Field {
    at: u64,
    len: u64,
    ty: TypeId,
}

/// What reads an object: the fields, sorted by place, or `None` when a copy into it stays.
type Fields = Option<Vec<Field>>;

/// One copy or fill that [`split`] replaces, with its pieces' range in the pass's list.
#[derive(Clone, Copy, Debug)]
struct Split {
    call: InstId,
    dst: Value,
    dst_ty: TypeId,
    /// The source and its type; `None` for a fill of zeros.
    src: Option<(Value, TypeId)>,
    pieces: (usize, usize),
}

/// One field a copy moves: its place in the copy.
#[derive(Clone, Copy, Debug)]
struct Piece {
    at: u64,
    ty: TypeId,
    align: Option<Align>,
}

/// `body` with the copies `moves` of its `objects` made of the fields that are read (module docs),
/// or `None` where none is; `layouts` are its types' and `params` type its arguments. The tables are
/// charged to `held`.
pub(super) fn split(
    body: &Body,
    parts: &mut ModuleParts,
    (layouts, params): (&TypeLayouts, &[TypeId]),
    (objects, moves): (&[Object], &[Move]),
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    if !moves.iter().any(|c| c.dst.is_some() || c.src.is_some()) {
        return Ok(None);
    }
    let cx = Cx {
        body,
        parts,
        layouts,
        params,
    };
    let fields = fields_of(cx, objects, moves, m, held)?;
    let mut splits: Vec<Split> = Vec::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for c in moves {
        m.tick(1)?;
        let written;
        let read = c
            .dst
            .and_then(|(to, at)| Some((fields.get(to as usize)?.as_ref()?, at)));
        let (read, at) = match read {
            Some(read) => read,
            None => {
                let from = c.src.map(|(from, _)| from as usize);
                if !from.is_some_and(|k| matches!(fields.get(k), Some(Some(_)))) {
                    continue;
                }
                let Some(all) = stored(cx, c, objects, m, held)? else {
                    continue;
                };
                written = all;
                (&written, 0)
            }
        };
        let start = pieces.len();
        for f in inside(read, at, c.len) {
            m.tick(1)?;
            let align = align_at(c, f.at - at);
            let ty = f.ty;
            let at = f.at - at;
            push(&mut pieces, Piece { at, ty, align }, m, held)?;
        }
        let typed = |v: Value| cx.ty_of(v).ok_or_else(|| invariant("a copy's operand"));
        let s = Split {
            call: c.call,
            dst: c.to,
            dst_ty: typed(c.to)?,
            src: match c.copies {
                true => Some((c.from, typed(c.from)?)),
                false => None,
            },
            pieces: (start, pieces.len()),
        };
        push(&mut splits, s, m, held)?;
    }
    if splits.is_empty() {
        return Ok(None);
    }
    let bytes = Bytes::new(&mut parts.types, m)?;
    let void = parts.types.intern(Type::Void, m)?;
    let of = |i: InstId| {
        let k = splits.binary_search_by_key(&i, |s| s.call).ok()?;
        splits.get(k)
    };
    expand(
        body,
        &mut parts.consts,
        |consts, out, (i, _), renamed, m| {
            let Some(s) = of(i) else {
                return Ok(Becomes::Itself);
            };
            let dst = (s.dst_ty, renamed.value(s.dst));
            let src = s.src.map(|(v, ty)| (ty, renamed.value(v)));
            let moved = pieces.get(s.pieces.0..s.pieces.1).unwrap_or(&[]);
            emit(out, consts, (dst, src), moved, (bytes, void), m)?;
            Ok(Becomes::Nothing)
        },
        m,
    )
    .map(Some)
}

/// The moves of `pieces` from `src` (zeros where it is none) to `dst`, each a type and address:
/// every load, then every store.
fn emit(
    out: &mut Body,
    consts: &mut ConstTable,
    (dst, src): ((TypeId, Value), Option<(TypeId, Value)>),
    pieces: &[Piece],
    (bytes, void): (Bytes, TypeId),
    m: &mut Meter,
) -> Result<(), Error> {
    let mut read: Vec<Value> = Vec::new();
    m.reserve_exact(&mut read, pieces.len())?;
    let r = (|| -> Result<(), Error> {
        for p in pieces {
            m.tick(1)?;
            read.push(match src {
                Some(src) => {
                    let from = bytes.past(out, consts, src, p.at, m)?;
                    let kind = InstKind::load(from, p.align);
                    Value::Inst(out.push_inst(Inst { ty: p.ty, kind }, m)?)
                }
                None => {
                    let value = Const::Null;
                    Value::Const(consts.intern(Constant { ty: p.ty, value }, m)?)
                }
            });
        }
        for (p, &val) in pieces.iter().zip(&read) {
            m.tick(1)?;
            let to = bytes.past(out, consts, dst, p.at, m)?;
            let kind = InstKind::store(val, to, p.align);
            out.push_inst(Inst { ty: void, kind }, m)?;
        }
        Ok(())
    })();
    m.release(read.capacity() * std::mem::size_of::<Value>());
    r
}

/// The fields of `read` in the `len` bytes from `at`, all of them where the length is not known.
fn inside(read: &[Field], at: u64, len: Option<u64>) -> impl Iterator<Item = &Field> {
    let end = len.map_or(u64::MAX, |n| at.saturating_add(n));
    (read.iter()).filter(move |f| f.at < end && f.at.saturating_add(f.len) > at)
}

/// The alignment both ends of copy `c` have `at` bytes past its operands.
fn align_at(c: &Move, at: u64) -> Option<Align> {
    let known = match at {
        0 => c.align,
        _ => c.align.min(1 << at.trailing_zeros().min(63)),
    };
    Align::from_bytes(known)
}

/// The fields of each of `objects`, with what the copies `moves` carry on; `None` for one a copy
/// into stays (module docs).
fn fields_of(
    cx: Cx<'_>,
    objects: &[Object],
    moves: &[Move],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<Fields>, Error> {
    let mut all: Vec<Fields> = filled(m, held, objects.len(), None)?;
    for (o, slot) in objects.iter().zip(&mut all) {
        m.tick(1)?;
        if o.out || o.copied_somewhere || o.read_somewhere || o.bytes.is_none() {
            continue;
        }
        let mut read = Some(Vec::new());
        // An array the run indexes is one field, which a load of an element of it is a part of.
        for a in &o.indexed {
            let Array { at, len, ty } = *a;
            if !field_read(cx, o, &mut read, Some(Field { at, len, ty }), m, held)? {
                break;
            }
        }
        for &(_, at, ty) in &o.loads {
            m.tick(1)?;
            let len = cx.layouts.store_size(ty).unwrap_or(u64::MAX);
            if o.indexes(at, len) {
                continue;
            }
            let field = cx.layouts.store_size(ty).map(|len| Field { at, len, ty });
            if !field_read(cx, o, &mut read, field, m, held)? {
                break;
            }
        }
        *slot = read;
    }
    // What a copy out of an object reads of it: later copies first, as a chain of them hands a
    // field back, until nothing changes. Each turn after the first adds a field or gives an object
    // up, so the turns are bounded; the meter bounds their work.
    loop {
        let mut changed = false;
        for c in moves.iter().rev() {
            m.tick(1)?;
            changed |= carry(cx, c, objects, &mut all, m, held)?;
        }
        if !changed {
            return Ok(all);
        }
    }
}

/// Add `field` to what is read of object `o`; `read` is `None`, and the answer `false`, once the
/// object's copies stay.
fn field_read(
    cx: Cx<'_>,
    o: &Object,
    read: &mut Fields,
    field: Option<Field>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let Some(fields) = read.as_mut() else {
        return Ok(false);
    };
    let whole = |f: &Field| {
        let end = f.at.checked_add(f.len);
        let aggregate = matches!(
            cx.parts.types.get(f.ty),
            Some(Type::Array { .. } | Type::Struct { .. })
        );
        end.is_some_and(|e| o.bytes.is_some_and(|b| e <= b))
            && !(aggregate && cx.parts.types.holds_pointer(f.ty))
    };
    let Some(f) = field.filter(whole) else {
        *read = None;
        return Ok(false);
    };
    let k = fields.partition_point(|x| x.at < f.at);
    if fields.get(k) == Some(&f) {
        return Ok(true);
    }
    let before = k.checked_sub(1).and_then(|k| fields.get(k));
    let apart = before.is_none_or(|x| x.at.saturating_add(x.len) <= f.at)
        && (fields.get(k)).is_none_or(|x| f.at.saturating_add(f.len) <= x.at);
    if !apart || fields.len() >= MAX_FIELDS {
        *read = None;
        return Ok(false);
    }
    push(fields, f, m, held)?;
    if let Some(tail) = fields.get_mut(k..) {
        tail.rotate_right(1);
    }
    Ok(true)
}

/// Read what copy or fill `c` does of the fields of the object it writes and the one it copies.
/// Says whether that changed what `all` holds.
fn carry(
    cx: Cx<'_>,
    c: &Move,
    objects: &[Object],
    all: &mut [Fields],
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let mut changed = false;
    // The fields it moves into the object it writes, at their places in the copy.
    let stays = |all: &[Fields]| match c.dst {
        Some((to, _)) => all.get(to as usize).is_none_or(Option::is_none),
        None => true,
    };
    let mut moved: Fields = match stays(all) {
        true => stored(cx, c, objects, m, held)?,
        false => None,
    };
    if let Some((to, at)) = c.dst {
        let slot = all.get_mut(to as usize).ok_or_else(past_index)?;
        if let Some(read) = slot {
            let fits = |f: &Field| {
                let within =
                    f.at >= at && c.len.is_some_and(|n| f.at + f.len <= at.saturating_add(n));
                let aligned = align_at(c, f.at.saturating_sub(at)).is_some_and(|a| {
                    cx.layouts
                        .abi_align(f.ty)
                        .is_some_and(|need| a.bytes() >= need)
                });
                within && aligned && (c.copies || zeroed(cx, c, f.ty))
            };
            m.tick(u32::try_from(read.len()).unwrap_or(u32::MAX))?;
            if inside(read, at, c.len).all(fits) {
                let mut at_copy = Vec::new();
                for f in inside(read, at, c.len) {
                    let f = Field {
                        at: f.at - at,
                        ..*f
                    };
                    push(&mut at_copy, f, m, held)?;
                }
                moved = Some(at_copy);
            } else {
                *slot = None;
                changed = true;
                moved = stored(cx, c, objects, m, held)?;
            }
        }
    }
    let Some((from, start)) = c.src else {
        return Ok(changed);
    };
    let o = objects.get(from as usize).ok_or_else(past_index)?;
    let slot = all.get_mut(from as usize).ok_or_else(past_index)?;
    let Some(known) = slot.as_ref().map(Vec::len) else {
        return Ok(changed);
    };
    match moved {
        None => *slot = None,
        Some(fields) => {
            for f in fields {
                m.tick(1)?;
                let field = f.at.checked_add(start).map(|at| Field { at, ..f });
                if !field_read(cx, o, slot, field, m, held)? {
                    break;
                }
            }
        }
    }
    Ok(changed || slot.as_ref().map(Vec::len) != Some(known))
}

/// The fields stores wrote of what copy `c` copies out of an object to thread memory whose copies stay,
/// at their places in the copy: `None` where another write reaches those bytes, two stores share
/// some, no field is a pointer, or the copy states a field too little alignment.
fn stored(
    cx: Cx<'_>,
    c: &Move,
    objects: &[Object],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Fields, Error> {
    let (Some((from, start)), true, Some(len)) = (c.src, c.copies, c.len) else {
        return Ok(None);
    };
    let space = cx.ty_of(c.to).and_then(|t| cx.parts.types.ptr_space(t));
    if space != Some(AddrSpace::Thread) {
        return Ok(None);
    }
    let o = objects.get(from as usize).ok_or_else(past_index)?;
    let end = start.saturating_add(len);
    if o.indexes(start, len) {
        return Ok(None);
    }
    let mut fields = Some(Vec::new());
    let mut pointer = false;
    for w in &o.writes {
        m.tick(1)?;
        if w.at >= end || w.at.saturating_add(w.len) <= start {
            continue;
        }
        let ty = w.store.and_then(|(_, v)| cx.ty_of(v));
        let field = ty.and_then(|ty| {
            let at = w.at.checked_sub(start)?;
            let need = cx.layouts.abi_align(ty)?;
            let fits =
                at.checked_add(w.len)? <= len && align_at(c, at).is_some_and(|a| a.bytes() >= need);
            fits.then_some(Field { at, len: w.len, ty })
        });
        pointer |= ty.is_some_and(|ty| cx.parts.types.ptr_space(ty).is_some());
        if !field_read(cx, o, &mut fields, field, m, held)? {
            return Ok(None);
        }
    }
    Ok(fields.filter(|_| pointer))
}

/// Whether fill `c` is of zeros that a value of type `ty` can be: not a pointer of a space whose
/// null lowering holds only in memory (`forward`'s module docs).
fn zeroed(cx: Cx<'_>, c: &Move, ty: TypeId) -> bool {
    let value = match cx.parts.types.get(ty) {
        Some(Type::Ptr { space }) => matches!(space, AddrSpace::Device | AddrSpace::Constant),
        _ => !cx.parts.types.holds_pointer(ty),
    };
    value && int(cx.parts, c.from) == Some(0)
}
