//! Aggregate loads and stores as the accesses of their members.
//!
//! An LLVM `load` or `store` may move a whole array or struct (`load [4 x <4 x float>], ptr
//! addrspace(2) %p`): Metal's own linker emits one where it passes a field of a buffer's struct to
//! a function by value, and a converter-built vertex function's return value is one stored to and
//! loaded from a stack allocation. Lowering reads and writes buffer, threadgroup, payload and stack
//! memory a scalar or vector at a time. After SCCP, [`expand`] replaces each such access, in its place, by
//! its members' (the scalars and vectors the type holds, in layout order): a `getelementptr i8` at
//! the member's constant byte distance from the access's pointer (none at distance 0), and a load
//! chained into the aggregate by `insertvalue`, starting from `undef`; a store's members are each
//! an `extractvalue` and a store. A member's alignment is the access's, lowered to the largest
//! power of two dividing its distance; an access that states none leaves its members' unstated
//! (each member's ABI alignment, which its offset in the layout honours).
//!
//! What is split: a non-volatile, non-atomic access in `device`, `constant`, `threadgroup`,
//! `object_data` or `thread` memory of an array or struct that holds no pointer, with at least one and at most
//! [`MAX_MEMBERS`] members, nested at most [`MAX_DEPTH`] deep. The rest stays whole: a pointer
//! member (a handle or a resource) is lowering's to follow, and lowering refuses an access of more
//! members (`Lowering(Access)` `AccessType`). A stack allocation's whole-aggregate access is split
//! like the rest because lowering holds only scalars and vectors there too. The members of a struct
//! too large for lowering to hold as one value are then values of their own
//! ([`super::members::chosen`]).
//!
//! A struct that holds a pointer is split where it is in a stack allocation ([`of_objects`], which
//! [`super::forward`] calls): a compiler that does not optimize keeps a struct of textures in a stack
//! allocation, stores a function's result there whole and loads it whole for a call's argument. Its
//! members' accesses are ones `forward` reads as the values they stored.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::Value;
use crate::ir::{AddrSpace, Align, Body, Const, ConstTable, Constant, FuncId, Inst};
use crate::ir::{InstId, InstKind, Layout, ModuleParts, Type, TypeId, TypeLayouts, TypeTable};

use super::forward::{Cx, Object};
use super::pieces::Bytes;
use super::rewrite::{self, entry_params, invariant, Becomes};

/// The most members an access is split into.
pub(super) const MAX_MEMBERS: usize = 2048;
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

/// The types of what is split, their layouts, whether a pointer is a member, and where the members
/// of the one access start in the pass's list.
#[derive(Clone, Copy)]
struct Within<'a> {
    types: &'a TypeTable,
    layouts: &'a TypeLayouts,
    pointers: bool,
    from: usize,
}

/// Append `ty`'s members at distance `at` and indices `path` to `out`; `false` when `ty` is not
/// split (it holds a pointer that is no member, or a type with no layout, or is too large or too
/// deep).
fn walk(
    of: Within<'_>,
    ty: TypeId,
    at: u64,
    path: ([u32; MAX_DEPTH], usize),
    out: &mut Vec<Member>,
    m: &mut Meter,
) -> Result<bool, Error> {
    m.tick(1)?;
    let Within { types, layouts, .. } = of;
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
                if !walk(of, *elem, step, (p, depth + 1), out, m)? {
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
                if !walk(of, *f, step, (p, depth + 1), out, m)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Some(Type::Vector { elem, .. }) if !matches!(types.get(*elem), Some(Type::Ptr { .. })) => {
            push((out, of.from), ty, at, path, m)
        }
        Some(Type::Int(_) | Type::Half | Type::BFloat | Type::Float | Type::Double) => {
            push((out, of.from), ty, at, path, m)
        }
        Some(Type::Ptr { .. }) if of.pointers => push((out, of.from), ty, at, path, m),
        _ => Ok(false),
    }
}

/// Push the member `ty` at `at`, `false` when the aggregate, whose members start at `from`, has
/// [`MAX_MEMBERS`] already.
fn push(
    (out, from): (&mut Vec<Member>, usize),
    ty: TypeId,
    at: u64,
    (path, depth): ([u32; MAX_DEPTH], usize),
    m: &mut Meter,
) -> Result<bool, Error> {
    if out.len() - from >= MAX_MEMBERS {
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

/// Whether `ty` is an array or a struct.
fn aggregate(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Some(Type::Array { .. } | Type::Struct { .. })
    )
}

/// The members of aggregate `ty`, appended to `out`: the range they take, or `None` when `ty` is
/// not split (`out` left as it was).
fn members_of(
    of: Within<'_>,
    ty: TypeId,
    out: &mut Vec<Member>,
    m: &mut Meter,
) -> Result<Option<(usize, usize)>, Error> {
    if !aggregate(of.types, ty) {
        return Ok(None);
    }
    let start = out.len();
    let of = Within { from: start, ..of };
    if walk(of, ty, 0, ([0; MAX_DEPTH], 0), out, m)? && out.len() > start {
        return Ok(Some((start, out.len())));
    }
    out.truncate(start);
    Ok(None)
}

/// The access `inst` is when [`expand`] splits it.
fn split_of(
    inst: &Inst,
    ty_of: &dyn Fn(Value) -> Option<TypeId>,
    of: Within<'_>,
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
        of.types.get(ptr_ty),
        Some(Type::Ptr {
            space: AddrSpace::Device
                | AddrSpace::Constant
                | AddrSpace::Threadgroup
                | AddrSpace::Thread
                | AddrSpace::ObjectData,
        })
    );
    if !split {
        return Ok(None);
    }
    Ok(members_of(of, ty, members, m)?.map(|members| Split {
        ptr,
        val,
        ty,
        ptr_ty,
        align,
        members,
        speculative,
    }))
}

/// Emit split access `s` into `out`, its operands `(ptr, val)` mapped to the output, and say what
/// it became: a load, the aggregate its last `insertvalue` makes.
fn emit(
    out: &mut Body,
    s: &Split,
    members: &[Member],
    (ptr, val): (Value, Option<Value>),
    consts: &mut ConstTable,
    (bytes, void): (Bytes, TypeId),
    m: &mut Meter,
) -> Result<Becomes, Error> {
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
    Ok(agg.map_or(Becomes::Nothing, Becomes::Value))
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
    let any = body.insts.iter().any(|(_, i)| match &i.kind {
        InstKind::Load { .. } => aggregate(&parts.types, i.ty),
        InstKind::Store { val, .. } => ty_of(*val).is_some_and(|t| aggregate(&parts.types, t)),
        _ => false,
    });
    if !any {
        return Ok(body);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();
    let of = Within {
        types: &parts.types,
        layouts: &layouts,
        pointers: false,
        from: 0,
    };
    let mut members = Vec::new();
    let mut splits: Vec<(InstId, Split)> = Vec::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let Some(s) = split_of(inst, &ty_of, of, &mut members, m)? {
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
        rebuild(&body, parts, &splits, &members, m).inspect(|_| body.release(m))
    };
    m.release(charged);
    out
}

/// `body` with the accesses of whole structs and arrays of each of its `objects` that such an access
/// moves a pointer to or from, split at every member, pointers too; `None` where there is none.
/// `layouts` are the module's types' and `params` type the body's arguments. The tables are charged to
/// `held`.
pub(super) fn of_objects(
    body: &Body,
    parts: &mut ModuleParts,
    (layouts, params): (&TypeLayouts, &[TypeId]),
    objects: &[Object],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Body>, Error> {
    let cx = Cx {
        body,
        parts,
        layouts,
        params,
    };
    let of = Within {
        types: &parts.types,
        layouts,
        pointers: true,
        from: 0,
    };
    let mut members = Vec::new();
    let mut splits: Vec<(InstId, Split)> = Vec::new();
    let r = (|| -> Result<(), Error> {
        for o in objects.iter().filter(|o| o.pointers) {
            m.tick(1)?;
            let loads = o.loads.iter().map(|&(i, _, ty)| (i, ty));
            let stores = (o.writes.iter()).filter_map(|w| {
                let (i, val) = w.store?;
                Some((i, cx.ty_of(val)?))
            });
            let whole = loads
                .chain(stores)
                .filter(|&(_, ty)| aggregate(of.types, ty));
            if !(whole.clone()).any(|(_, ty)| of.types.holds_pointer(ty)) {
                continue;
            }
            for (i, _) in whole {
                m.tick(1)?;
                let inst = (body.insts.get(i)).ok_or_else(|| invariant("an object's access"))?;
                if let Some(s) = split_of(inst, &|v| cx.ty_of(v), of, &mut members, m)? {
                    m.reserve(&mut splits, 1)?;
                    splits.push((i, s));
                }
            }
        }
        Ok(())
    })();
    *held = held.saturating_add(
        members.capacity() * std::mem::size_of::<Member>()
            + splits.capacity() * std::mem::size_of::<(InstId, Split)>(),
    );
    r?;
    if splits.is_empty() {
        return Ok(None);
    }
    splits.sort_unstable_by_key(|&(i, _)| i);
    rebuild(body, parts, &splits, &members, m).map(Some)
}

/// `body` with each access of `splits` (sorted by instruction) replaced by its members' accesses,
/// in its place.
fn rebuild(
    body: &Body,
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
    rewrite::expand(
        body,
        &mut parts.consts,
        |consts, out, (i, _), renamed, m| {
            let Some(s) = split(i) else {
                return Ok(Becomes::Itself);
            };
            let operands = (renamed.value(s.ptr), s.val.map(|v| renamed.value(v)));
            emit(out, s, members, operands, consts, types, m)
        },
        m,
    )
}
