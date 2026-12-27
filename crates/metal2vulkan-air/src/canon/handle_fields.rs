//! Which address of an argument buffer holds a texture or sampler, by the layout its metadata
//! states: a handle read there is one for certain, whatever is done with it.

use crate::abi::{AbiHandle, Member, MemberKind, ParamBinding, ParamRole, StructInfo, StructRef};
use crate::budget::{Meter, LAYOUT_NESTING};
use crate::error::Error;
use crate::ir::gep::{self, Step};
use crate::ir::{ArgIdx, Body, CastOp, InstKind, ModuleParts, TypeLayouts, Value};

use super::pieces::STEPS;

/// The entry's argument buffers.
pub(super) struct Fields<'a> {
    structs: &'a [StructInfo],
    /// Each argument that is one: its index, its layout and the size of one.
    buffers: Vec<(ArgIdx, StructRef, Option<u32>)>,
}

/// A place in an argument buffer.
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

    /// Whether address `v` is a texture's or a sampler's in an argument buffer, or in one that a
    /// member of an argument buffer points to.
    pub(super) fn handle(
        &self,
        body: &Body,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        v: Value,
    ) -> bool {
        let member = self.member(body, parts, layouts, v, LAYOUT_NESTING);
        let handle = member.and_then(Member::handle);
        matches!(handle, Some(AbiHandle::Texture(_) | AbiHandle::Sampler))
    }

    /// The member at address `v`, at most `deep` argument buffers deep.
    fn member(
        &self,
        body: &Body,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        v: Value,
        deep: u64,
    ) -> Option<&Member> {
        self.at(self.place(body, parts, layouts, v, deep)?)
    }

    /// The place address `v` names, where a choice of addresses is one of any side whose place is known:
    /// the sides of one point to argument buffers of one layout.
    fn place(
        &self,
        body: &Body,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        v: Value,
        deep: u64,
    ) -> Option<Place> {
        let deep = deep.checked_sub(1)?;
        let (base, at) = first_from(body, parts, layouts, v)?;
        let place = |v| self.place(body, parts, layouts, v, deep);
        let (layout, size) = match base {
            Value::Arg(a) => {
                let (_, layout, size) = self.buffers.iter().find(|(b, _, _)| *b == a)?;
                (*layout, *size)
            }
            Value::Inst(i) => match &body.insts.get(i)?.kind {
                InstKind::Load { ptr, .. } => {
                    let member = self.member(body, parts, layouts, *ptr, deep)?;
                    let MemberKind::Indirect(of) = &member.kind else {
                        return None;
                    };
                    let ParamRole::ArgumentBuffer(arg) = &of.role else {
                        return None;
                    };
                    (arg.layout?, of.ty.size)
                }
                InstKind::Select { t, f, .. } => return place(*t).or_else(|| place(*f))?.ahead(at),
                InstKind::Phi { incoming, .. } => {
                    let sides = incoming.iter().map(|(v, _)| *v).filter(|v| *v != base);
                    return sides.take(SIDES).find_map(place)?.ahead(at);
                }
                _ => return None,
            },
            Value::Const(_) => return None,
        };
        Some(Place { layout, size, at })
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
