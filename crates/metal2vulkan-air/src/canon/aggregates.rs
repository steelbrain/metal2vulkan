//! Aggregate loads and stores as the accesses of their members.
//!
//! An LLVM `load` or `store` may move a whole array or struct (`load [4 x <4 x float>], ptr
//! addrspace(2) %p`): Metal's own linker emits one where it passes a field of a buffer's struct to
//! a function by value, and a converter-built vertex function's return value is one stored to and
//! loaded from a stack allocation. Lowering reads and writes buffer, threadgroup and stack memory a
//! scalar or vector at a time. After SCCP, [`expand`] replaces each such access, in its place, by
//! its members' (the scalars and vectors the type holds, in layout order): a `getelementptr i8` at
//! the member's constant byte distance from the access's pointer (none at distance 0), and a load
//! chained into the aggregate by `insertvalue`, starting from `undef`; a store's members are each
//! an `extractvalue` and a store. A member's alignment is the access's, lowered to the largest
//! power of two dividing its distance; an access that states none leaves its members' unstated
//! (each member's ABI alignment, which its offset in the layout honours).
//!
//! What is split: a non-volatile, non-atomic access in `device`, `constant`, `threadgroup` or
//! `thread` memory of an array or struct that holds no pointer, with at least one and at most
//! [`MAX_MEMBERS`] members, nested at most [`MAX_DEPTH`] deep. The rest stays whole: a pointer
//! member (a handle or a resource) is lowering's to follow, and lowering holds no larger
//! aggregate, so it refuses the access (`Lowering(Access)` `AccessType`). A stack allocation's
//! whole-aggregate access is split like the rest because lowering holds only scalars and vectors
//! there too.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::Value;
use crate::ir::{AddrSpace, Align, Body, Const, ConstTable, Constant, FuncId, Inst};
use crate::ir::{InstId, InstKind, Layout, ModuleParts, Type, TypeId, TypeLayouts, TypeTable};

use super::pieces::Bytes;
use super::rewrite::{self, entry_params, invariant, Becomes};

/// The most members an access is split into.
pub(super) const MAX_MEMBERS: usize = 256;
/// The deepest member an access is split to, counted in `insertvalue` indices.
pub(super) const MAX_DEPTH: usize = 8;

/// One scalar or vector of an aggregate: its byte distance from the aggregate's start, its type,
/// and the indices that name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member {
    at: u64,
    ty: TypeId,
    path: [u32; MAX_DEPTH],
    depth: u8,
}

impl Member {
    fn indices(&self) -> Box<[u32]> {
        self.path
            .get(..usize::from(self.depth))
            .unwrap_or_default()
            .into()
    }
}

/// An access [`expand`] splits: a load (`val` none) or a store of `val` through `ptr`, of type
/// `ty`, in `members` (a range of the pass's member list).
#[derive(Clone, Copy, Debug)]
struct Split {
    ptr: Value,
    val: Option<Value>,
    ty: TypeId,
    ptr_ty: TypeId,
    align: Option<Align>,
    members: (usize, usize),
    /// A speculative load's (`InstKind::Load`'s `speculative`): each member's load is too.
    speculative: bool,
}

impl Split {
    /// The instructions the split access becomes: per member a load and an `insertvalue` (a
    /// store: an `extractvalue` and a store), and an address at a distance other than 0.
    fn emitted(&self, members: &[Member]) -> u64 {
        members
            .get(self.members.0..self.members.1)
            .unwrap_or_default()
            .iter()
            .map(|p| 2 + u64::from(p.at != 0))
            .sum()
    }
}

/// Append `ty`'s members at distance `at` and indices `path` to `out`; `false` when `ty` is not
/// split (it holds a pointer or a type with no layout, or is too large or too deep).
fn walk(
    (types, layouts): (&TypeTable, &TypeLayouts),
    ty: TypeId,
    at: u64,
    path: ([u32; MAX_DEPTH], usize),
    out: &mut Vec<Member>,
    m: &mut Meter,
) -> Result<bool, Error> {
    m.tick(1)?;
    let (indices, depth) = path;
    let within = |k: u64, step: u64| -> Option<(u64, [u32; MAX_DEPTH])> {
        let mut p = indices;
        *p.get_mut(depth)? = u32::try_from(k).ok()?;
        Some((at.checked_add(step)?, p))
    };
    match types.get(ty) {
        Some(Type::Array { elem, len }) => {
            if depth == MAX_DEPTH || *len > MAX_MEMBERS as u64 {
                return Ok(false);
            }
            let Some(size) = layouts.alloc_size(*elem) else {
                return Ok(false);
            };
            for k in 0..*len {
                let Some((step, p)) = k.checked_mul(size).and_then(|s| within(k, s)) else {
                    return Ok(false);
                };
                if !walk((types, layouts), *elem, step, (p, depth + 1), out, m)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Some(Type::Struct { fields, .. }) => {
            let Some(offsets) = layouts.field_offsets(ty) else {
                return Ok(false);
            };
            if depth == MAX_DEPTH || fields.len() != offsets.len() {
                return Ok(false);
            }
            for (k, (f, off)) in fields.iter().zip(offsets.iter()).enumerate() {
                let Some((step, p)) = within(k as u64, *off) else {
                    return Ok(false);
                };
                if !walk((types, layouts), *f, step, (p, depth + 1), out, m)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Some(Type::Vector { elem, .. }) if !matches!(types.get(*elem), Some(Type::Ptr { .. })) => {
            push(out, ty, at, path, m)
        }
        Some(Type::Int(_) | Type::Half | Type::BFloat | Type::Float | Type::Double) => {
            push(out, ty, at, path, m)
        }
        _ => Ok(false),
    }
}

/// Push the member `ty` at `at`, `false` when the aggregate has [`MAX_MEMBERS`] already.
fn push(
    out: &mut Vec<Member>,
    ty: TypeId,
    at: u64,
    (path, depth): ([u32; MAX_DEPTH], usize),
    m: &mut Meter,
) -> Result<bool, Error> {
    if out.len() >= MAX_MEMBERS {
        return Ok(false);
    }
    m.reserve(out, 1)?;
    out.push(Member {
        at,
        ty,
        path,
        depth: u8::try_from(depth).map_err(|_| invariant("member depth"))?,
    });
    Ok(true)
}

/// The members of aggregate `ty`, appended to `out`: the range they take, or `None` when `ty` is
/// not split (`out` left as it was).
fn members_of(
    tl: (&TypeTable, &TypeLayouts),
    ty: TypeId,
    out: &mut Vec<Member>,
    m: &mut Meter,
) -> Result<Option<(usize, usize)>, Error> {
    if !matches!(tl.0.get(ty), Some(Type::Array { .. } | Type::Struct { .. })) {
        return Ok(None);
    }
    let start = out.len();
    if walk(tl, ty, 0, ([0; MAX_DEPTH], 0), out, m)? && out.len() > start {
        return Ok(Some((start, out.len())));
    }
    out.truncate(start);
    Ok(None)
}

/// The access `inst` is when [`expand`] splits it.
fn split_of(
    inst: &Inst,
    ty_of: &dyn Fn(Value) -> Option<TypeId>,
    tl: (&TypeTable, &TypeLayouts),
    members: &mut Vec<Member>,
    m: &mut Meter,
) -> Result<Option<Split>, Error> {
    let (ptr, val, ty, align, speculative) = match &inst.kind {
        InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            speculative,
            ..
        } => (*ptr, None, inst.ty, *align, *speculative),
        InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } => match ty_of(*val) {
            Some(ty) => (*ptr, Some(*val), ty, *align, false),
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let Some(ptr_ty) = ty_of(ptr) else {
        return Ok(None);
    };
    let split = matches!(
        tl.0.get(ptr_ty),
        Some(Type::Ptr {
            space: AddrSpace::Device
                | AddrSpace::Constant
                | AddrSpace::Threadgroup
                | AddrSpace::Thread,
        })
    );
    if !split {
        return Ok(None);
    }
    Ok(members_of(tl, ty, members, m)?.map(|members| Split {
        ptr,
        val,
        ty,
        ptr_ty,
        align,
        members,
        speculative,
    }))
}

/// Emit split access `s` into `out`, its operands `(ptr, val)` mapped to the output.
fn emit(
    out: &mut Body,
    s: &Split,
    members: &[Member],
    (ptr, val): (Value, Option<Value>),
    consts: &mut ConstTable,
    (bytes, void): (Bytes, TypeId),
    m: &mut Meter,
) -> Result<(), Error> {
    let members = members
        .get(s.members.0..s.members.1)
        .ok_or_else(|| invariant("a split's members"))?;
    let mut agg = match val {
        Some(_) => None,
        None => {
            let value = Const::Undef;
            Some(Value::Const(
                consts.intern(Constant { ty: s.ty, value }, m)?,
            ))
        }
    };
    for p in members {
        m.tick(1)?;
        let align = s.align.and_then(|a| {
            let dividing = if p.at == 0 {
                a.bytes()
            } else {
                a.bytes().min(1 << p.at.trailing_zeros())
            };
            Align::from_bytes(dividing)
        });
        let part = match val {
            Some(val) => Some(out.push_inst(
                Inst {
                    ty: p.ty,
                    kind: InstKind::ExtractValue {
                        agg: val,
                        indices: p.indices(),
                    },
                },
                m,
            )?),
            None => None,
        };
        let address = bytes.past(out, consts, (s.ptr_ty, ptr), p.at, m)?;
        match (part, agg) {
            (Some(part), _) => {
                out.push_inst(
                    Inst {
                        ty: void,
                        kind: InstKind::store(Value::Inst(part), address, align),
                    },
                    m,
                )?;
            }
            (None, Some(whole)) => {
                let loaded = out.push_inst(
                    Inst {
                        ty: p.ty,
                        kind: InstKind::Load {
                            ptr: address,
                            align,
                            volatile: false,
                            atomic: None,
                            range: None,
                            speculative: s.speculative,
                        },
                    },
                    m,
                )?;
                agg = Some(Value::Inst(out.push_inst(
                    Inst {
                        ty: s.ty,
                        kind: InstKind::InsertValue {
                            agg: whole,
                            val: Value::Inst(loaded),
                            indices: p.indices(),
                        },
                    },
                    m,
                )?));
            }
            (None, None) => return Err(invariant("a split load without its aggregate")),
        }
    }
    Ok(())
}

/// Split every aggregate access of `body`, the body of entry `func` (the module docs).
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    m: &mut Meter,
) -> Result<Body, Error> {
    let params = entry_params(parts, func)?.to_vec();
    let ty_of = |v: Value| body.value_ty(&parts.consts, &params, v);
    let aggregate = |t: Option<TypeId>| {
        matches!(
            t.and_then(|t| parts.types.get(t)),
            Some(Type::Array { .. } | Type::Struct { .. })
        )
    };
    let any = body.insts.iter().any(|(_, i)| match &i.kind {
        InstKind::Load { .. } => aggregate(Some(i.ty)),
        InstKind::Store { val, .. } => aggregate(ty_of(*val)),
        _ => false,
    });
    if !any {
        return Ok(body);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();
    let mut members = Vec::new();
    let mut splits: Vec<(InstId, Split)> = Vec::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let Some(s) = split_of(inst, &ty_of, (&parts.types, &layouts), &mut members, m)? {
            m.reserve(&mut splits, 1)?;
            splits.push((i, s));
        }
    }
    let charged = members.capacity() * std::mem::size_of::<Member>()
        + splits.capacity() * std::mem::size_of::<(InstId, Split)>()
        + layout_bytes;
    let out = if splits.is_empty() {
        Ok(body)
    } else {
        rebuild(body, parts, &splits, &members, m)
    };
    m.release(charged);
    out
}

/// `body` with each access of `splits` (sorted by instruction) replaced by its members' accesses,
/// in its place.
fn rebuild(
    body: Body,
    parts: &mut ModuleParts,
    splits: &[(InstId, Split)],
    members: &[Member],
    m: &mut Meter,
) -> Result<Body, Error> {
    let types = (
        Bytes::new(&mut parts.types, m)?,
        parts.types.intern(Type::Void, m)?,
    );
    let split = |i: InstId| {
        let k = splits.binary_search_by_key(&i, |(c, _)| *c).ok()?;
        splits.get(k).map(|(_, s)| s)
    };
    let becomes = |i| split(i).map_or(Becomes::Itself, |s| Becomes::Insts(s.emitted(members)));
    let built = rewrite::expand(
        &body,
        &mut parts.consts,
        |_, i, _, _| Ok(becomes(i)),
        |consts, out, (i, _), renamed, m| {
            let Some(s) = split(i) else {
                return Ok(false);
            };
            let stored = s.val.map(|v| renamed.value(v)).transpose()?;
            let operands = (renamed.value(s.ptr)?, stored);
            emit(out, s, members, operands, consts, types, m)?;
            Ok(true)
        },
        m,
    )?;
    // The body the splits replaced is freed.
    body.release(m);
    Ok(built)
}
