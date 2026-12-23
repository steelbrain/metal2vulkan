//! SCCP's reads of a field of a constant global.
//!
//! A constant global whose initializer is known once function constants are bound and the static
//! initializers have run is never written: it is `constant`, only a static initializer writes it,
//! and its evaluation folds every store into the global's initializer. So no store or call of the
//! entry can change a field of it, and every run reads the initializer, whatever path the address
//! took: a `select` between two globals, or a global and a buffer, that SCCP decided, a copy of a
//! record's members into a callee's parameters, a place in thread memory that `forward` read back.
//!
//! SCCP reads such a field at constant indices as the initializer's constant there:
//! [`constant_field_address`] makes a `getelementptr` whose base and indices SCCP found constant
//! the address constant it computes, and [`constant_field_load`] reads the field it names, a load
//! that is neither volatile nor atomic, when its type is one of these:
//!
//! - only integers: an integer, a vector of integers, or an array or struct of those;
//! - a pointer. A program-scope `constexpr sampler` taken by value is a struct holding the address
//!   of its sampler state, in the thread address space where a function takes it by value; the
//!   constant is that address, which the sampler family reads as the sampler it names. The memory
//!   plan models no pointer read back from memory and no global outside the constant and threadgroup
//!   spaces, so a load left there is a refusal.
//!
//! An integer as wide as a pointer, read where the field holds a pointer, is the pointer's bits: the
//! `ptrtoint` of its constant, whose `inttoptr` SCCP folds back to the pointer, as a copy LLVM made
//! through an integer turns it ([`super::fold::Folder::cast`]).
//!
//! A field holding a floating-point value is not read: its constant would hand float comparisons
//! to SCCP's folder, and float answers are the device's.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{Arena, CastOp, Const, ConstExpr, ConstId, ConstTable, Constant};
use crate::ir::{Global, GlobalId, Type, TypeId, TypeTable, Value};

use super::fold::Folder;

/// The global constant address `c` points into, and the member indices of the field it names:
/// `@g`, a no-op pointer cast of such an address, or a `getelementptr` constant expression over
/// one ([`stepped`]). `None` for any other constant.
pub(super) fn const_field(
    types: &TypeTable,
    consts: &ConstTable,
    globals: &Arena<GlobalId, Global>,
    c: ConstId,
) -> Option<(GlobalId, Vec<u64>)> {
    match &consts.get(c)?.value {
        Const::GlobalAddr(g) => Some((*g, Vec::new())),
        Const::Expr(ConstExpr::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            ops: [k],
        }) => const_field(types, consts, globals, *k),
        Const::Expr(ConstExpr::Gep { src_ty, ops, .. }) => {
            let (base, rest) = ops.split_first()?;
            let outer = const_field(types, consts, globals, *base)?;
            stepped(types, consts, globals, outer, *src_ty, rest)
        }
        _ => None,
    }
}

/// The field a `getelementptr` over `src_ty` at constant `indices` reaches from the field
/// `(g, path)`: `g` at `path` followed by every index after the first, when `src_ty` is the field's own
/// type and the first index is 0 (an address inside the field, not past it). `None` for a
/// negative index or one past its aggregate.
fn stepped(
    types: &TypeTable,
    consts: &ConstTable,
    globals: &Arena<GlobalId, Global>,
    (g, mut path): (GlobalId, Vec<u64>),
    src_ty: TypeId,
    indices: &[ConstId],
) -> Option<(GlobalId, Vec<u64>)> {
    let mut t = member_type(types, globals.get(g)?.value_ty, &path)?;
    if t != src_ty {
        return None;
    }
    let (first, rest) = indices.split_first()?;
    if index(types, consts, *first)? != 0 {
        return None;
    }
    for &k in rest {
        let x = index(types, consts, k)?;
        t = member_type(types, t, &[x])?;
        path.push(x);
    }
    Some((g, path))
}

/// The value of the constant `getelementptr` index `k`. A negative index (its sign bit set)
/// addresses no field.
pub(super) fn index(types: &TypeTable, consts: &ConstTable, k: ConstId) -> Option<u64> {
    let x = consts.signed_int(types, Value::Const(k))?;
    u64::try_from(x).ok()
}

/// The type of the member at indices `path` below type `t`: a struct's field, an array's element.
pub(super) fn member_type(types: &TypeTable, mut t: TypeId, path: &[u64]) -> Option<TypeId> {
    for &i in path {
        t = match types.get(t)? {
            Type::Struct { fields, .. } => usize::try_from(i).ok().and_then(|i| fields.get(i))?,
            Type::Array { elem, len } if i < *len => elem,
            _ => return None,
        }
        .to_owned();
    }
    Some(t)
}

/// SCCP's address of a field ([module docs](self)): the `getelementptr` over `src_ty` whose base
/// and indices are the constants `ops`, typed `ty`, as a constant expression, when it names a
/// field of a global whose value is known ([`known`]). `None` for every other address.
pub(super) fn constant_field_address(
    folder: &mut Folder<'_>,
    globals: &Arena<GlobalId, Global>,
    (src_ty, inbounds, ty): (TypeId, bool, TypeId),
    ops: &[ConstId],
    m: &mut Meter,
) -> Result<Option<ConstId>, Error> {
    let Some((base, indices)) = ops.split_first() else {
        return Ok(None);
    };
    let (types, consts) = (folder.types, &*folder.consts);
    let Some(field) = const_field(types, consts, globals, *base) else {
        return Ok(None);
    };
    if !globals.get(field.0).is_some_and(known) {
        return Ok(None);
    }
    if stepped(types, consts, globals, field, src_ty, indices).is_none() {
        return Ok(None);
    }
    m.tick(1)?;
    let value = Const::Expr(ConstExpr::Gep {
        src_ty,
        inbounds,
        ops: ops.into(),
    });
    folder.consts.intern(Constant { ty, value }, m).map(Some)
}

/// SCCP's read of a field ([module docs](self)): the load of type `ty` from the constant address
/// `ptr` as the initializer's constant at the field it names, when that is a field of a global
/// whose value is known ([`known`]) and `ty` is a pointer or holds only integers
/// ([`integers_only`]). `None` for every other load.
pub(super) fn constant_field_load(
    folder: &mut Folder<'_>,
    globals: &Arena<GlobalId, Global>,
    ptr: ConstId,
    ty: TypeId,
    m: &mut Meter,
) -> Result<Option<ConstId>, Error> {
    let types = folder.types;
    let pointer = matches!(types.get(ty), Some(Type::Ptr { .. }));
    if !pointer && !integers_only(types, ty) {
        return Ok(None);
    }
    let Some((g, path)) = const_field(types, folder.consts, globals, ptr) else {
        return Ok(None);
    };
    // The pointer an integer of its width reads the bits of.
    let copied = match pointer {
        true => None,
        false => pointer_at(folder, globals, g, &path, ty),
    };
    let read = copied.unwrap_or(ty);
    match field_value((types, &mut *folder.consts, globals), g, &path, read, m)? {
        // A member the initializer leaves undefined is no constant: SCCP would refuse a branch on
        // it, where the device reads some value.
        Some(c) if !folder.fully_defined(c, m)? => Ok(None),
        Some(c) if copied.is_some() => {
            if let Some(bits) = folder.cast(CastOp::PtrToInt, c, ty, m)? {
                return Ok(Some(bits));
            }
            let value = Const::Expr(ConstExpr::Cast {
                op: CastOp::PtrToInt,
                ops: [c],
            });
            folder.consts.intern(Constant { ty, value }, m).map(Some)
        }
        c => Ok(c),
    }
}

/// The type of the pointer whose bits an integer of type `ty` reads at the field `path` of `g`:
/// that of the field, or of its first member, recursively, when `ty` is as wide as it.
fn pointer_at(
    folder: &Folder<'_>,
    globals: &Arena<GlobalId, Global>,
    g: GlobalId,
    path: &[u64],
    ty: TypeId,
) -> Option<TypeId> {
    let types = folder.types;
    let Some(&Type::Int(width)) = types.get(ty) else {
        return None;
    };
    let mut t = member_type(types, globals.get(g)?.value_ty, path)?;
    while let Type::Struct { .. } | Type::Array { .. } = types.get(t)? {
        t = member_type(types, t, &[0])?;
    }
    match types.get(t)? {
        Type::Ptr { space } => {
            let bits = folder.layout.pointer(space.raw()).size_bits;
            (u32::from(width) == bits).then_some(t)
        }
        _ => None,
    }
}

/// The most member types [`integers_only`] and [`numbers_only`] visit.
const MEMBERS: u32 = 1 << 12;

/// Whether `global` holds its initializer in every run: it is `constant`, and initialized by no one
/// else.
fn known(global: &Global) -> bool {
    global.constant && !global.externally_initialized && global.init.is_some()
}

/// Whether a value of type `ty` holds only integers: an integer, a vector of integers, or an array
/// or struct of such (no float, pointer or opaque member). A type of more than [`MEMBERS`] members
/// to visit is taken as not, which only leaves its loads unread.
pub(super) fn integers_only(types: &TypeTable, ty: TypeId) -> bool {
    every_scalar(types, ty, |t| matches!(t, Type::Int(_)))
}

/// Whether a value of type `ty` holds only integers and floats: no pointer or opaque member. A type
/// of more than [`MEMBERS`] members to visit is taken as not.
pub(super) fn numbers_only(types: &TypeTable, ty: TypeId) -> bool {
    every_scalar(types, ty, |t| matches!(t, Type::Int(_)) || t.is_float())
}

/// Whether `ty` is a type `scalar` accepts, or a vector, array or struct of such.
fn every_scalar(types: &TypeTable, ty: TypeId, scalar: impl Fn(&Type) -> bool) -> bool {
    // A walk with its own stack: nothing caps how deeply aggregate types nest, and a struct's
    // fields may share a type, so the visits are counted.
    let mut stack = vec![ty];
    let mut visits = 0u32;
    while let Some(t) = stack.pop() {
        visits += 1;
        if visits > MEMBERS {
            return false;
        }
        match types.get(t) {
            Some(Type::Vector { elem, .. } | Type::Array { elem, .. }) => stack.push(*elem),
            Some(Type::Struct { fields, .. }) => stack.extend_from_slice(fields),
            Some(t) if scalar(t) => {}
            _ => return false,
        }
    }
    true
}

/// The constant at member indices `path` of constant global `g`'s initializer, when the member's
/// type is `ty`, or when its first leaf at byte 0 (its first member, recursively) is of type `ty`:
/// an access at an aggregate's own address reads its first member's bytes. `None` for a global
/// that may be written or is initialized from outside (a function constant left unsupplied), an
/// index past its aggregate, a part the initializer leaves `undef` or `poison`, and a member of
/// another type.
pub(super) fn field_value(
    (types, consts, globals): (&TypeTable, &mut ConstTable, &Arena<GlobalId, Global>),
    g: GlobalId,
    path: &[u64],
    ty: TypeId,
    m: &mut Meter,
) -> Result<Option<ConstId>, Error> {
    let Some(global) = globals.get(g) else {
        return Ok(None);
    };
    let (true, false, Some(mut c)) = (global.constant, global.externally_initialized, global.init)
    else {
        return Ok(None);
    };
    let mut t = global.value_ty;
    let mut rest = path.iter();
    loop {
        m.tick(1)?;
        // The next member: the path's, then the first member while the type is not `ty`.
        let i = match rest.next() {
            Some(&i) => i,
            None if t == ty => break,
            None => 0,
        };
        let next = match types.get(t) {
            Some(Type::Struct { fields, .. }) => {
                usize::try_from(i).ok().and_then(|i| fields.get(i).copied())
            }
            Some(Type::Array { elem, len }) if i < *len => Some(*elem),
            _ => None,
        };
        let Some(next) = next else {
            return Ok(None);
        };
        c = match consts.get(c).map(|k| &k.value) {
            Some(Const::Aggregate(elems)) => {
                match usize::try_from(i).ok().and_then(|i| elems.get(i)) {
                    Some(&e) => e,
                    None => return Ok(None),
                }
            }
            Some(Const::Null) => consts.intern(
                Constant {
                    ty: next,
                    value: Const::Null,
                },
                m,
            )?,
            _ => return Ok(None),
        };
        t = next;
    }
    Ok(match consts.get(c).map(|k| &k.value) {
        Some(Const::Undef | Const::Poison) | None => None,
        Some(_) => Some(c),
    })
}
