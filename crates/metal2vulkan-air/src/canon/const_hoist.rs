//! A kernel's plain loads of its constant references, made in its entry block.
//!
//! A kernel often reads a `constant T&` parameter only behind its bounds branch (`if (gid >= n)
//! return; out[gid] = in[gid] * scale;`): the load of `scale` lies in a block the threads past the
//! end skip. [`expand`] moves each such load into the entry block, ahead of every branch, its value
//! reaching each use by dominance, where all of the following hold. Each is read from the body's
//! structure and the entry's ABI, never from a name.
//!
//! - **A plain load of a scalar or vector.** Neither volatile nor atomic, of an integer, a float or
//!   a vector of them. The load of a pointer or an aggregate stays.
//! - **The reference's own bytes, at an offset fixed at translation time.** Its address is a
//!   parameter the ABI binds as a buffer of the constant address space with a stated
//!   `air.buffer_size` (a `constant T&`; no function constant gates it), or that parameter plus
//!   `getelementptr`s at constant, non-negative indices and bitcasts, which move with the load. The
//!   bytes read lie inside the referenced object, `[0, air.buffer_size)`, one address for every
//!   thread of the dispatch. A pointer parameter (`constant T*`, no size), an offset outside the
//!   object, and an offset the run computes stay.
//! - **A pointer no other root shares.** Neither the parameter nor an address step from it (a
//!   `getelementptr`, a bitcast or address-space cast, a `freeze`) is an operand of a phi, a
//!   `select`, or a vector or aggregate insert, the value of a store, or the function's result.
//!   Such a pointer may meet one loaded from memory, and lowering then reaches the reference
//!   through a device address it checks nowhere; its loads stay.
//! - **No write before it.** No instruction on any path from the function's start to the load may
//!   write device memory or order another thread's writes before it: a store or memory intrinsic
//!   whose destination is not thread or threadgroup memory, an atomic or atomic load of any space,
//!   a fence or barrier, a texture write, or a call of any kind but arithmetic, conversions, group
//!   operations, built-in reads and texture reads and queries. A device buffer may cover the
//!   constant buffer's bytes, so such a write could change what the load reads.
//!
//! Anything else stays where it is. The moved load reads the bytes it read where it stood, and a
//! thread that skipped its block reads them too and uses nothing of them. That thread runs a load
//! the program did not run, so the moved load is marked speculative
//! ([`InstKind::Load`]'s `speculative`): Metal requires the reference's binding only where the
//! program reads it, and an app may leave it unbound, or bound shorter than the object, where the
//! branch is not taken. Lowering contains a speculative load whatever its offset: a bound storage
//! view's robust buffer access reads zero outside its range, and a slot reached by its device
//! address checks the load against its bounds and reads zero outside, as it checks an access at
//! an offset the run computes.

use std::collections::{BTreeMap, BTreeSet};

use crate::abi::{ParamBinding, ParamRole};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, LlvmIntrinsic, TexOp};
use crate::ir::{AddrSpace, BlockId, Body, Callee, CastOp, FuncId, Idx, InstId, InstKind};
use crate::ir::{Layout, ModuleParts, Type, TypeId, TypeLayouts, TypeTable, Value};

use super::pieces::gep_offset;
use super::rewrite::{apply, filled, invariant, scoped, BodyEdit};

/// The address steps a load's address is followed through to its parameter.
const STEPS: usize = 64;

/// Make in the entry block each load of `func`'s body that reads a constant reference the
/// entry's `bindings` bind, where nothing before it may write device memory, each marked
/// speculative (the module docs).
pub(super) fn expand(
    body: Body,
    parts: &ModuleParts,
    func: FuncId,
    bindings: &[ParamBinding],
    m: &mut Meter,
) -> Result<Body, Error> {
    let f = parts
        .funcs
        .get(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    let Some(Type::Function { params: tys, .. }) = parts.types.get(f.ty) else {
        return Err(invariant("the entry's type is not a function"));
    };
    let objects: BTreeMap<u32, u64> = bindings
        .iter()
        .filter_map(|b| reference(b, tys, &parts.types))
        .collect();
    if objects.is_empty() {
        return Ok(body);
    }
    m.charge(objects.len() * std::mem::size_of::<(u32, u64)>() * 2)?;
    let next = scoped(m, |m, held| {
        let cx = Cx {
            body: &body,
            parts,
            tys,
            objects: &objects,
        };
        let shared = cx.shared(m, held)?;
        let own: BTreeMap<u32, u64> = (objects.iter())
            .filter(|(p, _)| !shared.contains(p))
            .map(|(&p, &size)| (p, size))
            .collect();
        let bytes = own.len() * std::mem::size_of::<(u32, u64)>() * 2;
        m.charge(bytes)?;
        *held = held.saturating_add(bytes);
        let cx = Cx {
            objects: &own,
            ..cx
        };
        let moved = cx.moves(m, held)?;
        if moved.is_empty() {
            return Ok(None);
        }
        let mut edit = BodyEdit::keep_all(&body, m, held)?;
        // Each moved load runs where the program did not run it.
        for &id in moved.keys() {
            let Some(inst) = body.insts.get(id) else {
                continue;
            };
            let mut kind = inst.kind.clone();
            if let InstKind::Load { speculative, .. } = &mut kind {
                *speculative = true;
                let bytes = std::mem::size_of::<(InstId, InstKind)>() * 2;
                m.charge(bytes)?;
                *held = held.saturating_add(bytes);
                edit.rewrite.insert(id, kind);
            }
        }
        edit.moved = moved;
        apply(&body, &edit, &|c| c, m).map(Some)
    });
    m.release(objects.len() * std::mem::size_of::<(u32, u64)>() * 2);
    match next? {
        Some(next) => {
            body.release(m);
            Ok(next)
        }
        None => Ok(body),
    }
}

/// The parameter `b` binds and the bytes of the object it references, where it is a constant
/// reference: a buffer of the constant address space with a stated `air.buffer_size`, which no
/// function constant gates, of a constant-space pointer type in `tys`.
fn reference(b: &ParamBinding, tys: &[TypeId], types: &TypeTable) -> Option<(u32, u64)> {
    let ParamRole::Buffer(arg) = &b.role else {
        return None;
    };
    if b.unused || b.predicate.is_some() || arg.space != AddrSpace::Constant {
        return None;
    }
    let ty = types.get(*tys.get(usize::try_from(b.param).ok()?)?)?;
    let pointer = matches!(
        ty,
        Type::Ptr {
            space: AddrSpace::Constant
        }
    );
    pointer.then_some((b.param, u64::from(arg.buffer_size?)))
}

/// What the walk reads.
struct Cx<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    /// The entry's parameter types.
    tys: &'a [TypeId],
    /// The constant references: parameter, and the bytes of the object it references.
    objects: &'a BTreeMap<u32, u64>,
}

impl Cx<'_> {
    /// The constant references whose pointer another root may share: the parameter, or an address
    /// step from it (a `getelementptr`, a bitcast or address-space cast, a `freeze`), is an
    /// operand of a phi, a `select`, or a vector or aggregate insert, the value of a store, or the
    /// function's result (the module docs). Its table is charged to `held`.
    fn shared(&self, m: &mut Meter, held: &mut usize) -> Result<BTreeSet<u32>, Error> {
        let n = self.body.insts.len();
        // The reference each instruction's pointer steps from.
        let mut from: Vec<Option<u32>> = filled(m, held, n, None)?;
        let of = |from: &[Option<u32>], v: Value| match v {
            Value::Arg(a) => u32::try_from(a.index())
                .ok()
                .filter(|p| self.objects.contains_key(p)),
            Value::Inst(i) => from.get(i.index()).copied().flatten(),
            Value::Const(_) => None,
        };
        // To a fixed point: a step may lie before its base in the layout. Each pass that changes
        // anything adds a step, so at most `n` passes run.
        for _ in 0..=n {
            let mut changed = false;
            for (id, inst) in self.body.insts.iter() {
                m.tick(1)?;
                let base = match &inst.kind {
                    InstKind::Gep { base, .. } => *base,
                    InstKind::Cast {
                        op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                        v,
                    }
                    | InstKind::Freeze(v) => *v,
                    _ => continue,
                };
                let Some(p) = of(&from, base) else {
                    continue;
                };
                if let Some(slot) = from.get_mut(id.index()).filter(|s| s.is_none()) {
                    *slot = Some(p);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut shared = BTreeSet::new();
        for (_, inst) in self.body.insts.iter() {
            m.tick(1)?;
            let mut share = |v: Value| {
                if let Some(p) = of(&from, v) {
                    shared.insert(p);
                }
            };
            match &inst.kind {
                InstKind::Store { val, .. } => share(*val),
                InstKind::Select { t, f, .. } => {
                    share(*t);
                    share(*f);
                }
                InstKind::Phi { .. }
                | InstKind::InsertElement { .. }
                | InstKind::InsertValue { .. }
                | InstKind::Ret(_) => inst.kind.for_each_value(share),
                _ => {}
            }
        }
        Ok(shared)
    }

    /// The loads to make in the entry block, each with the address steps it moves with, mapped to
    /// the entry block. Its tables are charged to `held`.
    fn moves(&self, m: &mut Meter, held: &mut usize) -> Result<BTreeMap<InstId, BlockId>, Error> {
        let mut moved = BTreeMap::new();
        let n = self.body.blocks.len();
        let entry = BlockId::new(0);
        if n < 2 {
            return Ok(moved);
        }
        // The blocks the entry reaches, and those a write may precede: every block a block that
        // writes leads to.
        let mut reached = filled(m, held, n, false)?;
        let mut written = filled(m, held, n, false)?;
        let mut stack: Vec<BlockId> = filled(m, held, n, entry)?;
        stack.clear();
        if let Some(r) = reached.get_mut(entry.index()) {
            *r = true;
        }
        stack.push(entry);
        while let Some(b) = stack.pop() {
            m.tick(1)?;
            for s in self.body.successors(b) {
                // A branch back to the entry block: it is no place every path starts from.
                if s == entry {
                    return Ok(moved);
                }
                if let Some(r) = reached.get_mut(s.index()).filter(|r| !**r) {
                    *r = true;
                    stack.push(s);
                }
            }
        }
        for (b, _) in self.body.blocks.iter() {
            m.tick(1)?;
            if !self.body.block_insts(b).any(|(_, i)| self.writes(&i.kind)) {
                continue;
            }
            stack.push(b);
            while let Some(b) = stack.pop() {
                m.tick(1)?;
                for s in self.body.successors(b) {
                    if let Some(w) = written.get_mut(s.index()).filter(|w| !**w) {
                        *w = true;
                        stack.push(s);
                    }
                }
            }
        }
        let mut layouts = None;
        for (b, _) in self.body.blocks.iter().skip(1) {
            let mut clean = reached.get(b.index()).copied().unwrap_or(false)
                && !written.get(b.index()).copied().unwrap_or(true);
            for (id, inst) in self.body.block_insts(b) {
                m.tick(1)?;
                if !clean {
                    break;
                }
                if self.writes(&inst.kind) {
                    clean = false;
                    continue;
                }
                let InstKind::Load {
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } = inst.kind
                else {
                    continue;
                };
                if !self.plain_value(inst.ty) {
                    continue;
                }
                if layouts.is_none() {
                    let l = TypeLayouts::new(&self.parts.data_layout, &self.parts.types, m)?;
                    *held = held.saturating_add(
                        self.parts.types.len() * std::mem::size_of::<Option<Layout>>(),
                    );
                    layouts = Some(l);
                }
                let Some(tl) = layouts.as_ref() else {
                    continue;
                };
                let Some(steps) = self.steps(tl, ptr, inst.ty, m)? else {
                    continue;
                };
                // Each step is made before what uses it: the moved instructions arrive in the
                // entry block in their old order.
                let mut after = id;
                if steps.iter().any(|&s| {
                    let before = s < after;
                    after = s;
                    !before
                }) {
                    continue;
                }
                for s in steps.into_iter().chain([id]) {
                    if moved.insert(s, entry).is_none() {
                        let bytes = std::mem::size_of::<(InstId, BlockId)>() * 2;
                        m.charge(bytes)?;
                        *held = held.saturating_add(bytes);
                    }
                }
            }
        }
        Ok(moved)
    }

    /// Whether a load of type `ty` reads a plain value: an integer, a float, or a vector of them.
    fn plain_value(&self, ty: TypeId) -> bool {
        let scalar = |t: &Type| {
            matches!(
                t,
                Type::Int(_) | Type::Half | Type::BFloat | Type::Float | Type::Double
            )
        };
        match self.parts.types.get(ty) {
            Some(Type::Vector { elem, .. }) => self.parts.types.get(*elem).is_some_and(scalar),
            Some(t) => scalar(t),
            None => false,
        }
    }

    /// The address steps of a load of `ty` at `ptr`, the nearest first, where `ptr` is a constant
    /// reference plus a translation-time offset and the bytes read lie inside its object.
    fn steps(
        &self,
        layouts: &TypeLayouts,
        ptr: Value,
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Option<Vec<InstId>>, Error> {
        let mut steps = Vec::new();
        let mut at = 0u64;
        let mut v = ptr;
        for _ in 0..STEPS {
            m.tick(1)?;
            let i = match v {
                Value::Arg(a) => {
                    let Some(&size) = u32::try_from(a.index())
                        .ok()
                        .and_then(|p| self.objects.get(&p))
                    else {
                        return Ok(None);
                    };
                    let inside = layouts
                        .store_size(ty)
                        .and_then(|n| at.checked_add(n))
                        .is_some_and(|end| end <= size);
                    return Ok(inside.then_some(steps));
                }
                Value::Inst(i) => i,
                Value::Const(_) => return Ok(None),
            };
            let Some(inst) = self.body.insts.get(i) else {
                return Ok(None);
            };
            match &inst.kind {
                InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                } => {
                    let Some(next) = gep_offset(self.parts, layouts, *src_ty, indices)
                        .and_then(|o| at.checked_add(o))
                    else {
                        return Ok(None);
                    };
                    at = next;
                    v = *base;
                }
                InstKind::Cast {
                    op: CastOp::Bitcast,
                    v: inner,
                } => v = *inner,
                _ => return Ok(None),
            }
            steps.push(i);
        }
        Ok(None)
    }

    /// The type of value `v`.
    fn value_ty(&self, v: Value) -> Option<TypeId> {
        match v {
            Value::Inst(i) => self.body.insts.get(i).map(|n| n.ty),
            Value::Arg(a) => self.tys.get(a.index()).copied(),
            Value::Const(k) => self.parts.consts.ty(k),
        }
    }

    /// Whether pointer `v` points into memory of one thread or threadgroup, which no device
    /// buffer covers.
    fn local(&self, v: Value) -> bool {
        match self.value_ty(v).and_then(|t| self.parts.types.get(t)) {
            Some(Type::Ptr { space }) => local_space(*space),
            _ => false,
        }
    }

    /// Whether `kind` may write device memory, or order another thread's writes before what
    /// follows it (the module docs).
    fn writes(&self, kind: &InstKind) -> bool {
        match kind {
            InstKind::Store {
                ptr, atomic: None, ..
            } => !self.local(*ptr),
            InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence(_)
            | InstKind::Load {
                atomic: Some(_), ..
            } => true,
            InstKind::Call(c) => match &c.callee {
                Callee::Air { op, .. } => !reads_only(op),
                Callee::Llvm { op, .. } => match op {
                    LlvmIntrinsic::Float { .. }
                    | LlvmIntrinsic::Int { .. }
                    | LlvmIntrinsic::NarrowInt { .. }
                    | LlvmIntrinsic::Abs { .. }
                    | LlvmIntrinsic::Cttz { .. }
                    | LlvmIntrinsic::Ctlz { .. } => false,
                    LlvmIntrinsic::Memset { dst, .. }
                    | LlvmIntrinsic::Memcpy { dst, .. }
                    | LlvmIntrinsic::Memmove { dst, .. } => !local_space(*dst),
                    LlvmIntrinsic::Agx(_) => true,
                },
                _ => true,
            },
            _ => false,
        }
    }
}

/// Whether `space` is memory of one thread or threadgroup.
fn local_space(space: AddrSpace) -> bool {
    matches!(
        space,
        AddrSpace::Thread | AddrSpace::Threadgroup | AddrSpace::ThreadgroupImageblock
    )
}

/// Whether AIR intrinsic `op` neither writes memory nor orders another thread's writes:
/// arithmetic, conversions, group operations, built-in reads, and texture reads and queries.
fn reads_only(op: &AirIntrinsic) -> bool {
    match op {
        AirIntrinsic::Math(_)
        | AirIntrinsic::Convert(_)
        | AirIntrinsic::Pack(_)
        | AirIntrinsic::BoolReduce(_)
        | AirIntrinsic::Group(_)
        | AirIntrinsic::IsUniform(_)
        | AirIntrinsic::SimdgroupSize(_)
        | AirIntrinsic::GlobalBuiltin(_)
        | AirIntrinsic::WorkItem(_)
        | AirIntrinsic::Sampler(_) => true,
        AirIntrinsic::Texture(t) => matches!(
            t.op,
            TexOp::Read
                | TexOp::Sample { .. }
                | TexOp::SampleGrad { .. }
                | TexOp::Gather { .. }
                | TexOp::Query(_)
        ),
        _ => false,
    }
}
