//! Where an address that thread memory keeps came from.
//!
//! `Scene own = scene; ... own.layers[k]->map` copies a structure of the addresses of other argument
//! buffers into thread memory and loads one of them back at an index of the run; without
//! optimization every structure passed by value is kept so, member by member. The metadata says
//! what an address in an argument buffer points to and nothing of one in thread memory, so
//! [`sources`] finds what may have put it there: the addresses stored, and the places in argument
//! buffers whose bytes a copy brought.

use std::collections::BTreeSet;

use crate::air::intrinsics::LlvmIntrinsic;
use crate::air::ir::{Body, Callee, CastOp, Const, InstKind, Value};
use crate::air::Entry;
use crate::budget::Meter;
use crate::error::{invariant, Error};

use super::moves::{places_of, units, Closeness, Place};
use super::{MemoryPlan, Repr, Root, HANDLE_BYTES};

/// The bytes of an address.
const ADDRESS: u64 = HANDLE_BYTES as u64;

/// The most places [`sources`] follows an address back to.
const PLACES: usize = 256;

/// What may have put an address in thread memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Source {
    /// This address, stored.
    Address(Value),
    /// The address so many bytes past this place in a buffer, by a copy.
    Copied(Value, i64),
}

/// What a write puts in thread memory.
enum Written {
    /// This address.
    Address(Value),
    /// The bytes this pointer points to.
    Bytes(Value),
    /// Null, or nothing defined.
    Null,
    /// Something else.
    Other,
}

/// The write instruction `inst` makes to thread memory: through which pointer, how many bytes (`None`
/// where that is not known), and what.
fn write(e: &Entry, body: &Body, mp: &MemoryPlan, inst: &InstKind) -> Option<Vec<Write>> {
    let bytes = |v: Value| (e.module.signed_int(v)).and_then(|n| u64::try_from(n).ok());
    let given = |v: Value| match v {
        Value::Inst(id) => body.insts.get(id).map(|inst| &inst.kind),
        _ => None,
    };
    let one = |dst, len, what| thread(mp, dst).then(|| vec![(dst, len, what)]);
    match inst {
        InstKind::Store { val, ptr, .. } => {
            let len = (e.module.value_ty(e.func, *val)).and_then(|ty| mp.layouts.store_size(ty));
            // An address stored as the integer of its bits.
            let val = match given(*val) {
                Some(InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                }) => *v,
                _ => *val,
            };
            let null = || {
                let Value::Const(c) = val else { return false };
                let known = e.module.consts().get(c).map(|c| &c.value);
                matches!(known, Some(Const::Null | Const::Undef | Const::Poison))
                    || e.module.signed_int(val) == Some(0)
            };
            let what = match given(val) {
                _ if buffer(mp, val) => Written::Address(val),
                _ if null() => Written::Null,
                Some(InstKind::Load { ptr, .. }) => Written::Bytes(*ptr),
                _ => Written::Other,
            };
            one(*ptr, len, what)
        }
        InstKind::Call(call) => match (&call.callee, &call.args[..]) {
            (
                Callee::Llvm {
                    op: LlvmIntrinsic::Memcpy { .. },
                    ..
                },
                &[dst, src, len, ..],
            ) => one(dst, bytes(len), Written::Bytes(src)),
            (
                Callee::Llvm {
                    op: LlvmIntrinsic::Memset { .. },
                    ..
                },
                &[dst, byte, len, ..],
            ) => {
                let what = match e.module.signed_int(byte) {
                    Some(0) => Written::Null,
                    _ => Written::Other,
                };
                one(dst, bytes(len), what)
            }
            // A call may write through any pointer it takes.
            (_, args) => {
                let to = args.iter().filter(|&&v| thread(mp, v));
                Some(to.map(|&v| (v, None, Written::Other)).collect())
            }
        },
        _ => None,
    }
}

/// The pointer a write goes through, how many bytes, and what it puts there.
type Write = (Value, Option<u64>, Written);

/// Whether `v` points into thread memory.
fn thread(mp: &MemoryPlan, v: Value) -> bool {
    matches!(mp.repr(v), Some(Repr::PrivPtr(_)))
}

/// Whether `v` points into a buffer.
fn buffer(mp: &MemoryPlan, v: Value) -> bool {
    matches!(mp.repr(v), Some(Repr::BufPtr { .. }))
}

/// Everything that may have put the address loaded through thread pointer `ptr` there, through
/// copies within thread memory too: `None` where something else may have, an integer the function
/// made or a call, or past [`PLACES`]. What is never written, or written as null, is no address. One
/// work unit per instruction for each copy on the longest way back, and per eight bytes of each copy.
pub(super) fn sources(
    e: &Entry,
    body: &Body,
    mp: &MemoryPlan,
    ptr: Value,
    m: &mut Meter,
) -> Result<Option<Vec<Source>>, Error> {
    let places = |v: Value, m: &mut Meter| places_of(e, body, mp, (v, Closeness::Elements), m);
    let mut found = BTreeSet::new();
    let mut seen: BTreeSet<Place> = BTreeSet::new();
    let mut pending: BTreeSet<Place> = places(ptr, m)?.into_iter().collect();
    while !pending.is_empty() {
        seen.extend(&pending);
        if seen.len() > PLACES {
            return Ok(None);
        }
        let mut before = BTreeSet::new();
        for inst in body.insts.values() {
            m.tick(1)?;
            for (dst, len, what) in write(e, body, mp, &inst.kind).into_iter().flatten() {
                // A write into one other object is told apart at once.
                if let Some(&[Root::Alloca(object)]) = mp.roots_of(dst) {
                    if !pending.iter().any(|at| at.may_lie_in(object)) {
                        continue;
                    }
                }
                for to in places(dst, m)? {
                    m.tick(units(pending.len()))?;
                    let read = |to: Place, len| pending.iter().any(|at| at.meets(ADDRESS, to, len));
                    if !read(to, len) {
                        continue;
                    }
                    let src = match what {
                        Written::Null => continue,
                        Written::Other => return Ok(None),
                        Written::Address(v) => {
                            found.insert(Source::Address(v));
                            continue;
                        }
                        Written::Bytes(src) => src,
                    };
                    let Some(len) = len else { return Ok(None) };
                    let from = match thread(mp, src) {
                        true => Some(places(src, m)?),
                        false if buffer(mp, src) => None,
                        false => return Ok(None),
                    };
                    for past in (0..len).step_by(HANDLE_BYTES as usize) {
                        m.tick(units(pending.len()))?;
                        let past = i64::try_from(past).map_err(|_| invariant("a copy past i64"))?;
                        if !(to.ahead(past)).is_some_and(|to| read(to, Some(ADDRESS))) {
                            continue;
                        }
                        let Some(from) = &from else {
                            found.insert(Source::Copied(src, past));
                            continue;
                        };
                        for from in from {
                            let Some(from) = from.ahead(past) else {
                                return Ok(None);
                            };
                            before.insert(from);
                        }
                    }
                }
            }
        }
        pending = before.difference(&seen).copied().collect();
    }
    Ok(Some(found.into_iter().collect()))
}
