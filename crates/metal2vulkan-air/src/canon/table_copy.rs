//! A texture or sampler table copied into other memory, as the handle copies it is.
//!
//! A texture or sampler table argument (`array<texture2d<T>, N>`, `array<sampler, N>`) is a
//! thread pointer to its `N` handles, each a pointer of the handle's address space (a texture's
//! `ptr addrspace(1)`, a sampler's `ptr addrspace(2)`, `intrinsics::HandleKind::space`). Metal's
//! compiler copies such a table, as any array member of a struct, into a stack object with
//! `llvm.memcpy`, and the stack object's handles are loaded back. Lowering follows a handle stored
//! into a stack slot and loaded back, but not through a byte copy, whose bytes are data: such a
//! module was refused `Lowering(Access)`.
//!
//! An unoptimized program copies an element so into an argument buffer it writes, too.
//!
//! [`expand`] makes each such copy the handle copies it is ([`super::pieces`]): for each handle it
//! covers, a load of the handle's type from the table at the handle's offset and a store of it
//! into the destination at the same distance from the copy's start, in the copy's place, in
//! order. A copy is rewritten when it is a non-volatile `llvm.memcpy` or `llvm.memmove` from a
//! thread pointer to a thread or device pointer whose source is the table argument itself or an
//! address derived from it by
//! `getelementptr`s at constant, non-negative indices and bitcasts, and whose length is a
//! constant: the copied bytes start at a handle, are whole handles, and end within the table (its
//! location's count, once the function constants resolved it). Both forms move the same bytes (a
//! source and destination that overlap cannot, the table being an argument the function only
//! reads), so every load and store afterwards reads and writes what it did. Any other copy stays
//! as it was.
//!
//! A copy of one element whose index only the run knows (an unoptimized `copy[k] = table[3 - k]`) is
//! rewritten too, where every step of its address is whole handles: Metal leaves an index outside
//! the table undefined, and lowering keeps it inside.

use crate::abi::{AbiInt, ParamBinding, ParamRole};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::{AddrSpace, Align, ArgIdx, Body, Call, Callee, FuncId};
use crate::ir::{InstId, InstKind, Layout, ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::handle_words::{aligned, whole_handles_from, Arguments, HANDLE_BYTES};
use super::pieces::{int, offset_from, replace, Piece, Replacement};
use super::rewrite::{entry_params, invariant};

/// Make each copy of a texture or sampler table into thread or device memory in the body of entry
/// `func` the handle copies it is (module docs). `tables` are the entry's parameters, those the function
/// constants removed included, and `arguments` say the same of each.
pub(super) fn expand<'a>(
    parts: &mut ModuleParts,
    func: FuncId,
    tables: impl Iterator<Item = &'a ParamBinding>,
    arguments: &Arguments,
    m: &mut Meter,
) -> Result<(), Error> {
    let params = entry_params(parts, func)?;
    // Each table: its parameter, its handle's address space, and its handles.
    let mut found: Vec<(ArgIdx, AddrSpace, u64)> = Vec::new();
    for b in tables {
        m.tick(1)?;
        let (space, location) = match &b.role {
            ParamRole::Texture(t) => (AddrSpace::Device, t.location),
            ParamRole::Sampler { location } => (AddrSpace::Constant, *location),
            _ => continue,
        };
        let thread = params
            .get(b.param as usize)
            .and_then(|&t| parts.types.ptr_space(t))
            == Some(AddrSpace::Thread);
        if let (true, AbiInt::Const(count)) = (thread, location.count) {
            m.reserve(&mut found, 1)?;
            found.push((ArgIdx::new(b.param), space, u64::from(count)));
        }
    }
    if found.is_empty() {
        return Ok(());
    }
    let mut handles = Vec::new();
    m.reserve_exact(&mut handles, found.len())?;
    for &(_, space, _) in &found {
        handles.push(parts.types.intern(Type::Ptr { space }, m)?);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let copies = {
        let body = parts
            .funcs
            .get(func)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("the entry has no body"))?;
        copies(body, parts, &layouts, (&found, &handles, arguments), m)
    };
    m.release(
        parts.types.len() * std::mem::size_of::<Option<Layout>>()
            + found.capacity() * std::mem::size_of::<(ArgIdx, AddrSpace, u64)>()
            + handles.capacity() * std::mem::size_of::<TypeId>(),
    );
    let copies = copies?;
    let r = replace(parts, func, &copies, m);
    m.release(
        copies.capacity() * std::mem::size_of::<(InstId, Replacement)>()
            + copies.iter().map(|(_, r)| r.bytes()).sum::<usize>(),
    );
    r
}

/// The tables (each its parameter, its handle's address space, and its handles), their handle types,
/// and the entry's arguments.
type Tables<'a> = (&'a [(ArgIdx, AddrSpace, u64)], &'a [TypeId], &'a Arguments);

/// The copies of `body` to rewrite (module docs), in body order, of the `tables`.
fn copies(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    tables: Tables<'_>,
    m: &mut Meter,
) -> Result<Vec<(InstId, Replacement)>, Error> {
    let mut out = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        let Some((mut copy, n, ty)) = table_copy(body, parts, layouts, call, tables) else {
            continue;
        };
        let mut pieces = Vec::new();
        m.reserve_exact(&mut pieces, usize::try_from(n).unwrap_or(usize::MAX))?;
        for k in 0..n {
            pieces.push(Piece {
                at: k * HANDLE_BYTES,
                ty,
            });
        }
        m.reserve(&mut out, 1)?;
        copy.pieces = pieces;
        out.push((id, copy));
    }
    Ok(out)
}

/// The replacement of `call`, its pieces left to make, with its number of handles and their type, when
/// it copies whole handles of one of `tables` into thread or device memory.
fn table_copy(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    call: &Call,
    (tables, handles, arguments): Tables<'_>,
) -> Option<(Replacement, u64, TypeId)> {
    let Callee::Llvm {
        op:
            LlvmIntrinsic::Memcpy {
                dst: to @ (AddrSpace::Thread | AddrSpace::Device),
                src: AddrSpace::Thread,
                ..
            },
        ..
    } = call.callee
    else {
        return None;
    };
    let [dst, src, len, volatile] = *call.args else {
        return None;
    };
    if int(parts, volatile)? != 0 {
        return None;
    }
    let len = int(parts, len)?;
    let n = len / HANDLE_BYTES;
    if n == 0 || len % HANDLE_BYTES != 0 {
        return None;
    }
    let ty = match offset_from(body, parts, layouts, src) {
        Some((Value::Arg(table), from)) => {
            let k = tables.iter().position(|(a, _, _)| *a == table)?;
            let &(_, _, count) = tables.get(k)?;
            let end = from.checked_add(len)?;
            if from % HANDLE_BYTES != 0 || end > count.checked_mul(HANDLE_BYTES)? {
                return None;
            }
            *handles.get(k)?
        }
        // One handle, and the run decides which.
        _ if n == 1 => {
            let space = arguments.element(body, parts, layouts, src)?;
            parts.types.lookup(&Type::Ptr { space })?
        }
        _ => return None,
    };
    let object = match whole_handles_from(body, parts, layouts, dst) {
        Some(Value::Inst(i)) => body.insts.get(i).map(|i| &i.kind),
        _ => None,
    };
    let whole = matches!(object, Some(InstKind::Alloca { align, .. }) if aligned(*align));
    let align = Align::from_bytes(if whole { HANDLE_BYTES } else { 1 });
    let copy = Replacement {
        src,
        dst,
        pieces: Vec::new(),
        // Every handle of a table lies at a whole number of them from its start.
        read: Align::from_bytes(HANDLE_BYTES),
        written: align,
        to,
    };
    Some((copy, n, ty))
}
