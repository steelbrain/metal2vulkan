//! The thread memory that may hold interpolant handles, taken apart by the member each lies in.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::{AddrSpace, Body, Call, Callee, Const, Idx, Inst, InstId, InstKind, ModuleParts};
use crate::ir::{Type, TypeId, TypeTable, Value};

use super::super::rewrite::filled;

/// The nesting of a memory's type past which it is not followed.
const DEPTH: u32 = 8;

/// No memory that may hold a handle.
const NONE: u32 = u32::MAX;

/// A member of a memory's type: the struct members on the way to it, an array's elements all one.
type Field = Vec<u32>;

/// One member of one memory, over every element of the arrays it lies in.
pub(super) type Slot = (u32, Field);

/// Where in its memory an address points, and the type there.
#[derive(Clone, PartialEq, Eq)]
struct Place {
    field: Field,
    ty: TypeId,
}

/// The stack allocations of a body whose type holds a handle, with the addresses made of theirs.
pub(super) struct Memories {
    /// Per instruction: the memory it is an address in, named by one instruction of it, or
    /// [`NONE`]. Memories an address chooses between, or that are copied into each other, are one.
    of: Vec<u32>,
    /// Each address's place.
    places: BTreeMap<InstId, Place>,
    /// The memories an address of which has no one place: every handle in them is taken as of one
    /// member.
    blended: BTreeSet<u32>,
}

/// Whether `ty` is an interpolant handle's: a pointer to device memory.
pub(super) fn is_handle(types: &TypeTable, ty: TypeId) -> bool {
    matches!(types.get(ty), Some(Type::Ptr { space }) if *space == AddrSpace::Device)
}

/// Whether a value or memory of type `ty` holds a handle.
pub(super) fn holds(types: &TypeTable, ty: TypeId, depth: u32) -> bool {
    match types.get(ty) {
        _ if depth > DEPTH => false,
        Some(Type::Array { elem, .. } | Type::Vector { elem, .. }) => {
            holds(types, *elem, depth + 1)
        }
        Some(Type::Struct { fields, .. }) => fields.iter().any(|&f| holds(types, f, depth + 1)),
        _ => is_handle(types, ty),
    }
}

/// The addresses `inst` joins: itself with those it is made of, or a copy's two.
fn linked(i: InstId, inst: &Inst) -> impl Iterator<Item = Value> + '_ {
    let mut links: [Option<Value>; 3] = [None; 3];
    let mut phi: &[_] = &[];
    match &inst.kind {
        InstKind::Gep { base, .. } => links = [Some(Value::Inst(i)), Some(*base), None],
        InstKind::Select { t, f, .. } => links = [Some(Value::Inst(i)), Some(*t), Some(*f)],
        InstKind::Phi { incoming, .. } => {
            links[0] = Some(Value::Inst(i));
            phi = incoming;
        }
        InstKind::Call(call) if copies(call) => {
            links = [call.args.first().copied(), call.args.get(1).copied(), None];
        }
        _ => {}
    }
    (links.into_iter().flatten()).chain(phi.iter().map(|&(v, _)| v))
}

/// Whether `call` copies memory.
fn copies(call: &Call) -> bool {
    matches!(
        call.callee,
        Callee::Llvm {
            op: LlvmIntrinsic::Memcpy { .. },
            ..
        }
    )
}

/// The place `indices` name from an address of `base`'s, through `src_ty`; `None` where that is
/// not the type there or an index names no member.
fn stepped(parts: &ModuleParts, base: &Place, src_ty: TypeId, indices: &[Value]) -> Option<Place> {
    if base.ty != src_ty {
        return None;
    }
    let mut to = base.clone();
    for &index in indices.get(1..)? {
        to.ty = match parts.types.get(to.ty)? {
            Type::Array { elem, .. } => *elem,
            Type::Struct { fields, .. } => {
                let Value::Const(c) = index else {
                    return None;
                };
                let Const::Int(member) = parts.consts.get(c)?.value else {
                    return None;
                };
                let member = u32::try_from(member).ok()?;
                to.field.push(member);
                *fields.get(member as usize)?
            }
            _ => return None,
        };
    }
    Some(to)
}

impl Memories {
    /// The memories of `body`, their tables charged to `held`.
    pub fn new(
        body: &Body,
        parts: &ModuleParts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Memories, Error> {
        let mut new = Memories {
            of: filled(m, held, body.insts.len(), NONE)?,
            places: BTreeMap::new(),
            blended: BTreeSet::new(),
        };
        for (i, inst) in body.insts.iter() {
            if let InstKind::Alloca { ty, .. } = inst.kind {
                if holds(&parts.types, ty, 0) {
                    if let Some(of) = new.of.get_mut(i.index()) {
                        *of = i.raw();
                    }
                    let field = Field::new();
                    new.places.insert(i, Place { field, ty });
                }
            }
        }
        if !new.places.is_empty() {
            while new.join(body, m)? {}
            while new.place(body, parts, m)? {}
        }
        Ok(new)
    }

    /// Give the addresses each instruction joins one memory, the least of theirs; whether one's
    /// changed.
    fn join(&mut self, body: &Body, m: &mut Meter) -> Result<bool, Error> {
        let mut more = false;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let least = (linked(i, inst).map(|v| self.of(v)).min()).unwrap_or(NONE);
            if least == NONE {
                continue;
            }
            for v in linked(i, inst) {
                let Value::Inst(i) = v else { continue };
                if let Some(of) = self.of.get_mut(i.index()).filter(|of| **of != least) {
                    *of = least;
                    more = true;
                }
            }
        }
        Ok(more)
    }

    /// Place each address made of placed ones, and blend a memory whose addresses disagree;
    /// whether anything changed.
    fn place(&mut self, body: &Body, parts: &ModuleParts, m: &mut Meter) -> Result<bool, Error> {
        let mut more = false;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let at = (linked(i, inst).map(|v| self.of(v)).min()).unwrap_or(NONE);
            if at == NONE || self.blended.contains(&at) {
                continue;
            }
            let known = |v: Value| match v {
                Value::Inst(i) => self.places.get(&i),
                _ => None,
            };
            let place = match &inst.kind {
                InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                } => match known(*base) {
                    Some(base) => stepped(parts, base, *src_ty, indices),
                    None => continue,
                },
                _ => {
                    let mut places = linked(i, inst).filter_map(known);
                    let Some(first) = places.next() else { continue };
                    places.all(|p| p == first).then(|| first.clone())
                }
            };
            more |= match place {
                None => self.blended.insert(at),
                Some(_) if matches!(inst.kind, InstKind::Call(_)) => false,
                Some(place) if self.places.get(&i) == Some(&place) => false,
                Some(place) => self.places.insert(i, place).is_none() || self.blended.insert(at),
            };
        }
        Ok(more)
    }

    /// The memory `v` is an address in, or [`NONE`].
    fn of(&self, v: Value) -> u32 {
        match v {
            Value::Inst(i) => self.of.get(i.index()).copied().unwrap_or(NONE),
            _ => NONE,
        }
    }

    /// Whether `v` is an address in memory `at`.
    pub fn within(&self, v: Value, at: u32) -> bool {
        at != NONE && self.of(v) == at
    }

    /// The member the 8 bytes at address `v` are, where `v` is one of a memory's.
    pub fn slot(&self, types: &TypeTable, v: Value) -> Option<Slot> {
        let at = Some(self.of(v)).filter(|&at| at != NONE)?;
        if self.blended.contains(&at) {
            return Some((at, Field::new()));
        }
        let Value::Inst(i) = v else { return None };
        let Place { mut field, mut ty } = self.places.get(&i)?.clone();
        // The first of the members that start there.
        loop {
            ty = match types.get(ty) {
                Some(Type::Array { elem, .. }) => *elem,
                Some(Type::Struct { fields, .. }) => {
                    field.push(0);
                    *fields.first()?
                }
                _ => return Some((at, field)),
            };
        }
    }

    /// `ty`, the type address `v` is made with, with a 64-bit integer, `word`, for each handle in a
    /// member of `slots`; `None` where `v` is no address in a memory of theirs.
    pub fn numbered(
        &self,
        parts: &mut ModuleParts,
        (v, ty, word): (Value, TypeId, TypeId),
        slots: &BTreeSet<Slot>,
        m: &mut Meter,
    ) -> Result<Option<TypeId>, Error> {
        let at = self.of(v);
        let mut fields = slots.iter().filter(|(of, _)| *of == at).map(|(_, f)| f);
        if at == NONE || fields.next().is_none() {
            return Ok(None);
        }
        let mut from = match v {
            Value::Inst(i) => (self.places.get(&i)).map_or_else(Field::new, |p| p.field.clone()),
            _ => return Ok(None),
        };
        let all = self.blended.contains(&at);
        let is = |field: &Field| all || slots.contains(&(at, field.clone()));
        numbers(parts, (ty, word), &mut from, &is, m).map(Some)
    }
}

/// Type `ty`, `from` a memory's member, with `word` for each handle in a member `is` tells.
fn numbers(
    parts: &mut ModuleParts,
    (ty, word): (TypeId, TypeId),
    from: &mut Field,
    is: &dyn Fn(&Field) -> bool,
    m: &mut Meter,
) -> Result<TypeId, Error> {
    m.tick(1)?;
    if !holds(&parts.types, ty, 0) {
        return Ok(ty);
    }
    let new = match parts.types.get(ty).cloned() {
        Some(Type::Array { elem, len }) => Type::Array {
            elem: numbers(parts, (elem, word), from, is, m)?,
            len,
        },
        Some(Type::Struct { fields, packed, .. }) => {
            let mut new = Vec::with_capacity(fields.len());
            for (member, &field) in (0u32..).zip(fields.iter()) {
                from.push(member);
                new.push(numbers(parts, (field, word), from, is, m)?);
                from.pop();
            }
            Type::Struct {
                fields: new.into(),
                packed,
                name: None,
            }
        }
        _ => return Ok(if is(from) { word } else { ty }),
    };
    parts.types.intern(new, m)
}

/// Whether `call` copies or sets bytes of the memory `within` tells, none of it into another.
pub(super) fn moves(call: &Call, within: impl Fn(Value) -> bool) -> bool {
    let plain = matches!(
        call.callee,
        Callee::Llvm {
            op: LlvmIntrinsic::Memcpy {
                volatile: false,
                ..
            } | LlvmIntrinsic::Memset {
                volatile: false,
                ..
            },
            ..
        }
    );
    plain && call.args.first().is_some_and(|&to| within(to))
}
