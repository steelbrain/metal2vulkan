//! Program-scope bindings as parameters of the entry.
//!
//! MSL 3.2 lets a program bind a buffer, an argument buffer, a texture, a sampler, an array of
//! textures or samplers, or threadgroup memory at program scope (`constant T * constant p
//! [[buffer(n)]];`, `constant texture2d<float> t [[texture(n)]];`, `threadgroup T * constant p
//! [[threadgroup(n)]];`), which every function may read. `xcrun metal` makes each a constant-space
//! global, externally initialized and `undef`, that holds the pointer or handle, or the handles of
//! an array; makes each read of it (`&p` included) a load; and lists it in `!air.global_bindings`
//! ([`GlobalBinding`]). Metal fills it from the executing stage's own argument table: measured on
//! an Apple M3 Max under macOS 27.0.1, a kernel's global reads and writes the buffer bound at its
//! index, a vertex and a fragment function that read one global each read their own stage's buffer
//! there, and two globals of one type at one index, or a global and a parameter of one type, read
//! the one buffer bound there. So [`expand`] makes each such load a read of a parameter of the
//! entry: its own parameter of the binding's role and type where it takes one, else one `expand`
//! adds, shared by the bindings of one role and type. Lowering then binds an added parameter where
//! a parameter of its role binds.
//!
//! A pointer or a handle is the parameter itself. An array of handles is a parameter that points
//! to them in thread memory, as Apple's compiler passes one: the address each load reads is built
//! again from that parameter, with the same indices.
//!
//! A function linking imports ([`super::link`]) reads the bindings of its own module the same way:
//! the argument table is the calling stage's, whose reflection does not list a binding that such a
//! function alone reads.
//!
//! What stays refused, each where it is found: an added parameter whose slot another parameter of
//! the entry binds ([`shared_slot`]), and, through what pruning keeps, any read of a binding that
//! did not become a parameter ([`left`]): an array whose address goes elsewhere than to a load, a
//! read of a pointer's bits, or a binding of another role.

use crate::abi::{AbiInt, AirAbi, EntryPoint, GlobalBinding, ParamBinding, ParamRole, Slot};
use crate::budget::Meter;
use crate::error::{DiagName, Error, Feature, Location, Unsupported};
use crate::ir::{AddrSpace, ArgIdx, Body, CastOp, Const, ConstExpr, ConstId, GlobalId};
use crate::ir::{Idx, Inst, InstKind, Module, ModuleParts, Type, TypeId, Value};

use super::erase;
use super::interface;
use super::link::Item;
use super::renumber::reached;
use super::rewrite::{append_params, entry_params, expand as rebuild, invariant, Becomes, Renamed};

/// What the global of a binding that `expand` makes a parameter holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Holds {
    /// A pointer into this space: a buffer's, threadgroup memory's, or a texture or sampler handle.
    Pointer(AddrSpace),
    /// Several texture or sampler handles, each a pointer of this space.
    Handles(AddrSpace),
}

/// What binding `b`'s global holds, where its role and its stated slot are ones `expand` takes.
fn holds(b: &GlobalBinding) -> Option<Holds> {
    let (space, location, handle) = match &b.role {
        ParamRole::Buffer(arg) | ParamRole::ArgumentBuffer(arg)
            if matches!(arg.space, AddrSpace::Device | AddrSpace::Constant) =>
        {
            (arg.space, arg.location, false)
        }
        ParamRole::Threadgroup(arg) => (AddrSpace::Threadgroup, arg.location, false),
        ParamRole::Texture(arg) => (AddrSpace::Device, arg.location, true),
        ParamRole::Sampler { location } => (AddrSpace::Constant, *location, true),
        _ => return None,
    };
    let Slot {
        index: AbiInt::Const(_),
        count: AbiInt::Const(count),
    } = location
    else {
        return None;
    };
    match (count, handle) {
        (1, _) => Some(Holds::Pointer(space)),
        (_, true) => Some(Holds::Handles(space)),
        (_, false) => None,
    }
}

/// The address steps [`root`] follows.
const STEPS: usize = 64;

/// The global address `v` is computed from through `getelementptr`s and bitcasts, instructions or
/// constant expressions, and whether it is the global's own address: each step by zeros, as code
/// compiled without optimization takes the one member of the texture or sampler a global is.
fn root(body: &Body, parts: &ModuleParts, v: Value) -> Option<(GlobalId, bool)> {
    let zero = |c: ConstId| erase::is_zero(&parts.consts, c);
    let (mut v, mut whole) = (v, true);
    for _ in 0..STEPS {
        v = match v {
            Value::Inst(i) => match &body.insts.get(i)?.kind {
                InstKind::Gep { base, indices, .. } => {
                    whole &= (indices.iter()).all(|&k| matches!(k, Value::Const(c) if zero(c)));
                    *base
                }
                InstKind::Cast {
                    op: CastOp::Bitcast,
                    v,
                } => *v,
                _ => return None,
            },
            Value::Const(c) => match &parts.consts.get(c)?.value {
                Const::GlobalAddr(g) => return Some((*g, whole)),
                Const::Expr(ConstExpr::Gep { ops, .. }) => {
                    let (base, indices) = ops.split_first()?;
                    whole &= indices.iter().all(|&c| zero(c));
                    Value::Const(*base)
                }
                Const::Expr(ConstExpr::Cast {
                    op: CastOp::Bitcast,
                    ops: [c],
                }) => Value::Const(*c),
                _ => return None,
            },
            _ => return None,
        };
    }
    None
}

/// The binding of `bindings` whose global the load `inst` reads, when `expand` makes the load a
/// parameter's: a pointer or handle loaded from the global's own address, or a handle loaded from
/// an address in the global of an array.
fn bound<'b>(
    body: &Body,
    parts: &ModuleParts,
    bindings: &'b [GlobalBinding],
    inst: &Inst,
) -> Option<&'b GlobalBinding> {
    let InstKind::Load {
        ptr,
        volatile: false,
        atomic: None,
        ..
    } = inst.kind
    else {
        return None;
    };
    let (global, whole) = root(body, parts, ptr)?;
    let b = bindings.iter().find(|b| b.global == global)?;
    let space = parts.types.ptr_space(inst.ty)?;
    match holds(b)? {
        Holds::Pointer(held) => whole && held == space,
        Holds::Handles(held) => held == space,
    }
    .then_some(b)
}

/// Whether every use the body makes of an address in `b`'s global is a step to another or a load
/// [`bound`] takes, so that no instruction keeps an address `expand` gives another type.
fn followed(
    body: &Body,
    parts: &ModuleParts,
    bindings: &[GlobalBinding],
    b: &GlobalBinding,
    m: &mut Meter,
) -> Result<bool, Error> {
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let step = matches!(
            inst.kind,
            InstKind::Gep { .. }
                | InstKind::Cast {
                    op: CastOp::Bitcast,
                    ..
                }
        );
        if step || bound(body, parts, bindings, inst).is_some() {
            continue;
        }
        let mut other = false;
        inst.kind.for_each_value(|v| {
            other |= root(body, parts, v).is_some_and(|(g, _)| g == b.global);
        });
        if other {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The address `v`, in the global of an array of handles, as one in thread memory from the
/// parameter `param` that points to them. An instruction's is the one its own step became; a
/// constant's is built here.
fn address(
    parts: &mut ModuleParts,
    out: &mut Body,
    renamed: &Renamed,
    v: Value,
    (thread, param): (TypeId, Value),
    m: &mut Meter,
) -> Result<Value, Error> {
    let mut steps: Vec<ConstId> = Vec::new();
    let mut v = v;
    loop {
        m.tick(1)?;
        let Value::Const(c) = v else {
            return Ok(renamed.value(v));
        };
        match parts.consts.get(c).map(|c| &c.value) {
            Some(Const::GlobalAddr(_)) => break,
            Some(Const::Expr(ConstExpr::Gep { ops, .. })) => {
                steps.push(c);
                v = Value::Const(*ops.first().ok_or_else(|| invariant("a constant address"))?);
            }
            Some(Const::Expr(ConstExpr::Cast { ops: [c], .. })) => v = Value::Const(*c),
            _ => return Err(invariant("an address in no global")),
        }
    }
    let mut at = param;
    for c in steps.into_iter().rev() {
        let Some(Const::Expr(ConstExpr::Gep {
            src_ty,
            inbounds,
            ops,
        })) = parts.consts.get(c).map(|c| &c.value)
        else {
            return Err(invariant("a constant address"));
        };
        let kind = InstKind::Gep {
            src_ty: *src_ty,
            base: at,
            indices: ops.iter().skip(1).map(|&c| Value::Const(c)).collect(),
            inbounds: *inbounds,
        };
        at = Value::Inst(out.push_inst(Inst { ty: thread, kind }, m)?);
    }
    Ok(at)
}

/// Make each load of a binding's global in the entry `ep`'s `body` a read of a parameter (see the
/// module), returning the new body and the parameters added for them (none, and `body` unchanged,
/// when it loads none). The bindings are the entry's module's and then the `linked` functions'.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    ep: &EntryPoint,
    (own_bindings, linked): (&[GlobalBinding], &[GlobalBinding]),
    m: &mut Meter,
) -> Result<(Body, Vec<ParamBinding>), Error> {
    let bindings = [own_bindings, linked].concat();
    let bindings = &bindings[..];
    if bindings.is_empty() {
        return Ok((body, Vec::new()));
    }
    // An array is read through its parameter only where nothing else holds an address in it.
    let mut read: Vec<GlobalBinding> = Vec::new();
    for b in bindings {
        let whole = matches!(holds(b), Some(Holds::Pointer(_)));
        if whole || followed(&body, parts, bindings, b, m)? {
            m.reserve(&mut read, 1)?;
            read.push(b.clone());
        }
    }
    let space = AddrSpace::Thread;
    let thread = parts.types.intern(Type::Ptr { space }, m)?;
    // The parameters to add, in the order the body first loads them: one per role and type.
    let mut added: Vec<(&GlobalBinding, TypeId)> = Vec::new();
    let mut loads = false;
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let Some(b) = bound(&body, parts, &read, inst) else {
            continue;
        };
        loads = true;
        let ty = match holds(b) {
            Some(Holds::Handles(_)) => thread,
            _ => inst.ty,
        };
        if own(parts, ep, b, ty)?.is_some() {
            continue;
        }
        if !added.iter().any(|(a, _)| alike(a, b)) {
            m.reserve(&mut added, 1)?;
            added.push((b, ty));
        }
    }
    if !loads {
        return Ok((body, Vec::new()));
    }
    let first = if added.is_empty() {
        0
    } else {
        let tys: Vec<TypeId> = added.iter().map(|&(_, ty)| ty).collect();
        append_params(parts, ep.func, &tys, m)?
    };
    let param = |parts: &ModuleParts, b: &GlobalBinding, ty: TypeId| -> Result<Value, Error> {
        let at = match added.iter().position(|(a, _)| alike(a, b)) {
            Some(at) => u32::try_from(at).ok().and_then(|at| first.checked_add(at)),
            None => own(parts, ep, b, ty)?,
        };
        at.map(|p| Value::Arg(ArgIdx::new(p)))
            .ok_or_else(|| invariant("a binding without its parameter"))
    };
    let body = rebuild(
        &body,
        parts,
        |parts, out, (i, inst), renamed, m| {
            if let Some(b) = bound(&body, parts, &read, inst) {
                if matches!(holds(b), Some(Holds::Pointer(_))) {
                    return param(parts, b, inst.ty).map(Becomes::Value);
                }
            }
            let from = match &inst.kind {
                InstKind::Load { ptr, .. } => *ptr,
                InstKind::Gep { .. } | InstKind::Cast { .. } => Value::Inst(i),
                _ => return Ok(Becomes::Itself),
            };
            let table = root(&body, parts, from)
                .and_then(|(g, _)| read.iter().find(|b| b.global == g))
                .filter(|b| matches!(holds(b), Some(Holds::Handles(_))));
            let Some(b) = table else {
                return Ok(Becomes::Itself);
            };
            let to = (thread, param(parts, b, thread)?);
            let mut kind = renamed.kind(&inst.kind);
            let ty = match (&inst.kind, &mut kind) {
                (InstKind::Load { ptr: old, .. }, InstKind::Load { ptr, .. }) => {
                    *ptr = address(parts, out, renamed, *old, to, m)?;
                    inst.ty
                }
                (InstKind::Gep { base: old, .. }, InstKind::Gep { base, .. }) => {
                    *base = address(parts, out, renamed, *old, to, m)?;
                    thread
                }
                (InstKind::Cast { v, .. }, _) => {
                    return address(parts, out, renamed, *v, to, m).map(Becomes::Value);
                }
                _ => return Err(invariant("a step of an address")),
            };
            let new = out.push_inst(Inst { ty, kind }, m)?;
            Ok(Becomes::Value(Value::Inst(new)))
        },
        m,
    )?;
    let params = added
        .iter()
        .zip(first..)
        .map(|(&(b, _), param)| ParamBinding {
            param,
            role: b.role.clone(),
            unused: false,
            predicate: None,
            ty: b.ty.clone(),
            name: b.name.clone(),
        })
        .collect();
    Ok((body, params))
}

/// The program-scope bindings of `abi`, the ABI of `module`, that its entry `ep` reads: those whose
/// globals its code names, or that of a function it calls. They come by the symbols of their
/// globals, the order Apple's linker writes a function's in.
pub fn program_scope<'a>(
    module: &Module,
    abi: &'a AirAbi,
    ep: &EntryPoint,
    m: &mut Meter,
) -> Result<Vec<&'a GlobalBinding>, Error> {
    if abi.global_bindings.is_empty() {
        return Ok(Vec::new());
    }
    let ModuleParts {
        funcs,
        globals,
        consts,
        ..
    } = module.parts();
    let mut held = 0;
    let found = reached(
        (funcs, globals, consts),
        Item::Func(ep.func),
        true,
        m,
        &mut held,
    );
    m.release(held);
    let (_, read) = found?;
    let mut bound: Vec<&GlobalBinding> = (abi.global_bindings.iter())
        .filter(|b| read.keep.get(b.global.index()).copied().unwrap_or(false))
        .collect();
    bound.sort_by_key(|b| (globals.get(b.global)).and_then(|g| module.symbols().get(g.name)));
    Ok(bound)
}

/// Whether bindings `a` and `b` bind one argument: one role and one type.
fn alike(a: &GlobalBinding, b: &GlobalBinding) -> bool {
    a.role == b.role && a.ty == b.ty
}

/// The parameter of `ep`, of type `ty`, that binding `b`'s reads read: one of its role and type that
/// no predicate gates and that the entry uses.
fn own(
    parts: &ModuleParts,
    ep: &EntryPoint,
    b: &GlobalBinding,
    ty: TypeId,
) -> Result<Option<u32>, Error> {
    let types = entry_params(parts, ep.func)?;
    Ok(ep
        .params
        .iter()
        .find(|p| {
            let same = p.role == b.role && p.ty == b.ty && p.predicate.is_none() && !p.unused;
            same && types.get(p.param as usize) == Some(&ty)
        })
        .map(|p| p.param))
}

/// Refuse the first of the `added` parameters whose slot a present parameter of the entry
/// `params`, or an earlier added one, also binds: Metal reads the one argument bound there through
/// both, which two parameters do not model.
pub(super) fn shared_slot(
    name: &DiagName,
    params: &[ParamBinding],
    added: &[ParamBinding],
) -> Result<(), Error> {
    for (i, p) in added.iter().enumerate() {
        let mut earlier = params.iter().chain(added.get(..i).unwrap_or_default());
        if earlier.any(|q| interface::overlap(p, q)) {
            return Err(refused(
                Feature::ProgramScopeSharedSlot,
                name,
                p.name.clone(),
            ));
        }
    }
    Ok(())
}

/// Refuse the first of the `bindings` whose global `kept` (what pruning keeps of the entry's
/// globals) still holds: a read of it did not become a parameter.
pub(super) fn left(
    name: &DiagName,
    bindings: &[GlobalBinding],
    kept: impl Fn(GlobalId) -> bool,
) -> Result<(), Error> {
    let Some(b) = bindings.iter().find(|b| kept(b.global)) else {
        return Ok(());
    };
    Err(refused(Feature::ProgramScopeRead, name, b.name.clone()))
}
/// `feature`, refused in entry `name` at the binding named `binding`.
fn refused(feature: Feature, name: &DiagName, binding: Option<DiagName>) -> Error {
    let refusal = Unsupported::not_implemented(feature).at(Location::metadata(
        Some(name.clone()),
        None,
        Some("air.global_bindings"),
    ));
    match binding {
        Some(b) => refusal.naming(b).into(),
        None => refusal.into(),
    }
}
