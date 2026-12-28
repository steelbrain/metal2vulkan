//! Which address of an argument buffer holds a texture or sampler, by the layout its metadata
//! states: a handle read there is one for certain, whatever is done with it.

use std::collections::BTreeMap;

use crate::abi::{AbiHandle, Member, MemberKind, ParamBinding, ParamRole, StructInfo, StructRef};
use crate::budget::{Meter, LAYOUT_NESTING};
use crate::error::Error;
use crate::ir::gep::{self, Step};
use crate::ir::{ArgIdx, Body, CastOp, InstId, InstKind, ModuleParts, TypeLayouts, Value};

use super::pieces::STEPS;
use super::rewrite::{filled, hold};

/// The entry's argument buffers.
pub(super) struct Fields<'a> {
    structs: &'a [StructInfo],
    /// Each argument that is one: its index, its layout and the size of one.
    buffers: Vec<(ArgIdx, StructRef, Option<u32>)>,
}

/// A place in an argument buffer.
#[derive(Clone, Copy)]
struct Place {
    layout: StructRef,
    /// The size of one, of which the argument may be an array.
    size: Option<u32>,
    /// How far into one, each run-time index over an array taken as its first element.
    at: i64,
}

impl Place {
    /// The place `bytes` past this one.
    fn ahead(self, bytes: i64) -> Option<Place> {
        let at = self.at.checked_add(bytes)?;
        Some(Place { at, ..self })
    }
}

/// The most sides of one `phi` looked at for a place.
const SIDES: usize = 4;

impl<'a> Fields<'a> {
    /// Those of `params`, whose layouts are in `structs`.
    pub(super) fn of(
        structs: &'a [StructInfo],
        params: impl Iterator<Item = &'a ParamBinding>,
        m: &mut Meter,
    ) -> Result<Fields<'a>, Error> {
        let mut buffers = Vec::new();
        for b in params {
            m.tick(1)?;
            if let ParamRole::ArgumentBuffer(arg) = &b.role {
                if let Some(layout) = arg.layout {
                    m.grow(&mut buffers, 1)?;
                    buffers.push((ArgIdx::new(b.param), layout, b.ty.size));
                }
            }
        }
        Ok(Fields { structs, buffers })
    }

    /// Whether there are none.
    pub(super) fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Whether argument `a` is one.
    pub(super) fn contains(&self, a: ArgIdx) -> bool {
        self.buffers.iter().any(|(b, _, _)| *b == a)
    }

    /// The ledger bytes it holds.
    pub(super) fn bytes(&self) -> usize {
        self.buffers.capacity() * std::mem::size_of::<(ArgIdx, StructRef, Option<u32>)>()
    }

    /// Per instruction of `body`, whether it is a load or store at a texture's or a sampler's
    /// address in an argument buffer, or in one that a member of an argument buffer points to.
    pub(super) fn handles(
        &self,
        body: &Body,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<bool>, Error> {
        let mut handles = filled(m, held, body.insts.len(), false)?;
        if self.is_empty() {
            return Ok(handles);
        }
        let mut known = Known::of(body, parts, layouts);
        for ((_, inst), handle) in body.insts.iter().zip(&mut handles) {
            m.tick(1)?;
            if let InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } = &inst.kind {
                let place = self.place(&mut known, *ptr, m, held)?;
                let read = place.and_then(|p| self.at(p)).and_then(Member::handle);
                *handle = matches!(read, Some(AbiHandle::Texture(_) | AbiHandle::Sampler));
            }
        }
        Ok(handles)
    }

    /// The place address `v` names, where a choice of addresses is one of any side whose place is known:
    /// the sides of one point to argument buffers of one layout.
    ///
    /// Each choice and each load on the way is worked out once, whatever ways lead to it. One met
    /// again while it is worked out adds nothing: what it can name, its other sides do.
    fn place(
        &self,
        known: &mut Known<'_>,
        v: Value,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Place>, Error> {
        let mut open: Vec<Open> = Vec::new();
        let mut next = Next::Ask(v);
        loop {
            m.tick(1)?;
            next = match next {
                Next::Ask(v) => match first_from(known.body, known.parts, known.layouts, v) {
                    None | Some((Value::Const(_), _)) => Next::Answer(None),
                    Some((Value::Arg(a), at)) => {
                        let buffer = self.buffers.iter().find(|(b, _, _)| *b == a);
                        let whole = |&(_, layout, size)| Place { layout, size, at };
                        Next::Answer(buffer.map(whole))
                    }
                    Some((Value::Inst(i), at)) => match known.places.get(&i) {
                        Some(place) => Next::Answer(place.and_then(|p| p.ahead(at))),
                        None => {
                            hold(m, held, 2 * std::mem::size_of::<(InstId, Option<Place>)>())?;
                            known.places.insert(i, None);
                            let none = known.none.len();
                            m.grow(&mut open, 1)?;
                            open.push(Open {
                                of: i,
                                at,
                                side: 0,
                                none,
                            });
                            Next::Side
                        }
                    },
                },
                Next::Side => {
                    let Some(top) = open.last_mut() else {
                        return Ok(None);
                    };
                    let side = top.side;
                    top.side += 1;
                    match known.side(top.of, side) {
                        Some(v) => Next::Ask(v),
                        None => known.answered(&mut open, None, m, held)?,
                    }
                }
                Next::Answer(place) => {
                    let Some(top) = open.last() else {
                        return Ok(place);
                    };
                    match (known.is_load(top.of), place) {
                        (true, place) => {
                            let pointed = place.and_then(|p| self.at(p)).and_then(pointed);
                            known.answered(&mut open, pointed, m, held)?
                        }
                        (false, None) => Next::Side,
                        (false, place) => known.answered(&mut open, place, m, held)?,
                    }
                }
            };
        }
    }

    /// The member at `place`.
    fn at(&self, place: Place) -> Option<&Member> {
        let at = match place.size.filter(|size| *size > 0) {
            Some(size) => place.at.rem_euclid(i64::from(size)),
            None => place.at,
        };
        let (mut layout, mut at) = (place.layout, u64::try_from(at).ok()?);
        for _ in 0..LAYOUT_NESTING {
            let members = &self.structs.get(layout.0 as usize)?.members;
            let member = members.iter().find(|m| {
                let start = u64::from(m.offset);
                let bytes = u64::from(m.size) * u64::from(m.array_len.max(1));
                (start..start.saturating_add(bytes)).contains(&at)
            })?;
            at = (at - u64::from(member.offset)) % u64::from(member.size);
            match (member.layout, &member.kind) {
                (Some(inner), MemberKind::Plain | MemberKind::IndirectStruct { .. }) => {
                    layout = inner;
                }
                _ => return Some(member),
            }
        }
        None
    }
}

/// The start of the argument buffer `member` points to.
fn pointed(member: &Member) -> Option<Place> {
    let MemberKind::Indirect(of) = &member.kind else {
        return None;
    };
    let ParamRole::ArgumentBuffer(arg) = &of.role else {
        return None;
    };
    Some(Place {
        layout: arg.layout?,
        size: of.ty.size,
        at: 0,
    })
}

/// The next step of [`Fields::place`].
enum Next {
    /// Ask for the place of this address.
    Ask(Value),
    /// The address last asked for has this place.
    Answer(Option<Place>),
    /// Ask for the next address the innermost open one may be.
    Side,
}

/// A choice or a load whose place [`Fields::place`] is working out.
struct Open {
    of: InstId,
    /// How far past it the address asked for is.
    at: i64,
    /// The sides asked for so far.
    side: usize,
    /// How many places were found to be none before it was asked for.
    none: usize,
}

/// The places worked out in one body.
struct Known<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    layouts: &'a TypeLayouts,
    /// Per choice and load, its place, `None` too while it is worked out.
    places: BTreeMap<InstId, Option<Place>>,
    /// Those found to have none, in the order they were.
    none: Vec<InstId>,
}

impl<'a> Known<'a> {
    fn of(body: &'a Body, parts: &'a ModuleParts, layouts: &'a TypeLayouts) -> Self {
        Known {
            body,
            parts,
            layouts,
            places: BTreeMap::new(),
            none: Vec::new(),
        }
    }

    /// The `n`th address that the place of `i` follows from: the one a load reads, or a side of a
    /// choice.
    fn side(&self, i: InstId, n: usize) -> Option<Value> {
        match &self.body.insts.get(i)?.kind {
            InstKind::Load { ptr, .. } => (n == 0).then_some(*ptr),
            InstKind::Select { t, f, .. } => [*t, *f].get(n).copied(),
            InstKind::Phi { incoming, .. } => {
                let sides = incoming.iter().map(|(v, _)| *v);
                let others = sides.filter(|v| *v != Value::Inst(i));
                others.take(SIDES).nth(n)
            }
            _ => None,
        }
    }

    fn is_load(&self, i: InstId) -> bool {
        let kind = self.body.insts.get(i).map(|i| &i.kind);
        matches!(kind, Some(InstKind::Load { .. }))
    }

    /// The innermost open one has `place`. Where it has one, those found to have none since it was
    /// asked for may have met it on their way, and are asked again.
    fn answered(
        &mut self,
        open: &mut Vec<Open>,
        place: Option<Place>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Next, Error> {
        let Some(Open { of, at, none, .. }) = open.pop() else {
            return Ok(Next::Answer(place));
        };
        self.places.insert(of, place);
        if place.is_some() {
            for i in self.none.drain(none..) {
                m.tick(1)?;
                self.places.remove(&i);
            }
        } else {
            hold(m, held, 2 * std::mem::size_of::<InstId>())?;
            self.none.push(of);
        }
        Ok(Next::Answer(place.and_then(|p| p.ahead(at))))
    }
}

/// What `v` is an address in, and how far past its start, a run-time index over the elements of an
/// array taken as its first: through `getelementptr`s and bitcasts, at most [`STEPS`] of them. `None`
/// for a run-time index over anything else.
fn first_from(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    mut v: Value,
) -> Option<(Value, i64)> {
    let mut at = 0i64;
    for _ in 0..STEPS {
        let Value::Inst(i) = v else {
            return Some((v, at));
        };
        v = match &body.insts.get(i)?.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let names = (&parts.types, &parts.consts);
                for step in gep::steps(names, layouts, *src_ty, indices) {
                    let past = match step? {
                        Step::Field(past) => i64::try_from(past).ok()?,
                        Step::Elements { konst, elem, .. } => {
                            let size = i64::try_from(layouts.alloc_size(elem)?).ok()?;
                            match konst {
                                Some(k) => k.checked_mul(size)?,
                                None if parts.types.holds_pointer(elem) => 0,
                                None => return None,
                            }
                        }
                    };
                    at = at.checked_add(past)?;
                }
                *base
            }
            InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            } => *v,
            _ => return Some((v, at)),
        };
    }
    None
}
