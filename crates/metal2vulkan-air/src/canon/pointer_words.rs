//! A pointer kept in thread memory and read back as its bits, loaded as those bits.
//!
//! Devirtualization reads a function table as its resource ID ([`super::devirt`]): a table a program
//! copies out of an argument buffer into a variable, as every program compiled without optimization
//! does, is read there as an integer as wide as the pointer. What was copied is a pointer until its
//! memory is read, and a pointer load of a table is no value lowering has.
//!
//! [`read`] makes such a load one of the integer: a plain, aligned load of a pointer that nothing uses
//! but stores of it into stack allocations ([`Object`]) whose address does not escape, where every load
//! that reads those bytes reads all of them as an integer. The bytes stored and read are the same, and
//! [`super::forward`] then reads the integer as the value stored.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{Align, InstId, InstKind, Type, TypeId, Value};

use super::forward::{Cx, Object, Write};
use super::rewrite::{invariant, BodyEdit};

/// The bytes of a pointer (the AIR datalayout's `p:64` in every address space).
pub(super) const POINTER_BYTES: u64 = 8;

/// Whether an access that states `align` is aligned as a pointer's own.
pub(super) fn aligned(align: Option<Align>) -> bool {
    align.is_some_and(|a| a.bytes() >= POINTER_BYTES)
}

/// The loads of one object in the order of their places: where each starts, where it ends, and what it
/// reads.
struct Reads {
    at: Vec<(u64, u64, TypeId)>,
    /// The most bytes one reads.
    most: u64,
}

impl Reads {
    /// The loads of `o`, charged to `held`; `None` where one's size is not known.
    fn of(cx: Cx<'_>, o: &Object, m: &mut Meter, held: &mut usize) -> Result<Option<Self>, Error> {
        m.hold::<(u64, u64, TypeId)>(held, o.loads.len())?;
        m.tick(u32::try_from(o.loads.len()).unwrap_or(u32::MAX))?;
        let (mut at, mut most) = (Vec::with_capacity(o.loads.len()), 0);
        for &(_, from, ty) in &o.loads {
            let size = cx.layouts.store_size(ty);
            let Some((size, past)) = size.and_then(|s| Some((s, from.checked_add(s)?))) else {
                return Ok(None);
            };
            most = most.max(size);
            at.push((from, past, ty));
        }
        at.sort_unstable();
        Ok(Some(Self { at, most }))
    }

    /// The integer type the bytes write `w` stores are read as, where they are read as one and no other
    /// way.
    fn word(&self, cx: Cx<'_>, w: &Write, m: &mut Meter) -> Result<Option<TypeId>, Error> {
        let Some(end) = w.at.checked_add(w.len) else {
            return Ok(None);
        };
        let first = (self.at).partition_point(|&(from, ..)| from < w.at.saturating_sub(self.most));
        let mut word = None;
        for &(from, past, ty) in self.at.iter().skip(first).take_while(|r| r.0 < end) {
            m.tick(1)?;
            if past <= w.at {
                continue;
            }
            let whole = from == w.at && matches!(cx.parts.types.get(ty), Some(Type::Int(64)));
            word = whole.then_some(ty);
            if word.is_none() {
                break;
            }
        }
        Ok(word)
    }
}

/// The edit that loads each such pointer of `objects`, the body's, as its bits (module docs), its
/// tables charged to `held`; `None` where there is none.
pub(super) fn read(
    cx: Cx<'_>,
    objects: &[Object],
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<BodyEdit>, Error> {
    // Each pointer load stored so, the integer's type, and its uses that are not such stores.
    let mut found: BTreeMap<InstId, (TypeId, i64)> = BTreeMap::new();
    for o in objects {
        if o.out || o.copied || o.read_somewhere || !o.indexed.is_empty() {
            continue;
        }
        // Made at the first pointer load stored.
        let mut reads = None;
        for w in o.writes.iter() {
            m.tick(1)?;
            let Some((_, Value::Inst(p))) = w.store.filter(|_| w.len == POINTER_BYTES) else {
                continue;
            };
            let loaded = (cx.body.insts.get(p)).filter(|i| {
                let pointer = matches!(cx.parts.types.get(i.ty), Some(Type::Ptr { .. }));
                pointer
                    && matches!(i.kind, InstKind::Load { align, volatile: false, atomic: None, .. }
                        if aligned(align))
            });
            if loaded.is_none() {
                continue;
            }
            if reads.is_none() {
                reads = Some(Reads::of(cx, o, m, held)?);
            }
            let word = match &reads {
                Some(Some(reads)) => reads.word(cx, w, m)?,
                _ => None,
            };
            if let Some(word) = word {
                m.hold::<(InstId, TypeId, i64)>(held, 2)?;
                found.entry(p).or_insert((word, 0)).1 -= 1;
            }
        }
    }
    if found.is_empty() {
        return Ok(None);
    }
    for inst in cx.body.insts.values() {
        m.tick(1)?;
        inst.kind.for_each_value(|v| {
            let used = match v {
                Value::Inst(i) => found.get_mut(&i),
                _ => None,
            };
            if let Some((_, uses)) = used {
                *uses += 1;
            }
        });
    }
    found.retain(|_, (_, uses)| *uses == 0);
    if found.is_empty() {
        return Ok(None);
    }
    let mut edit = BodyEdit::keep_all(cx.body, m, held)?;
    for (p, (word, _)) in found {
        let load = (cx.body.insts.get(p)).ok_or_else(|| invariant("a load out of range"))?;
        edit.rewrite.insert(p, load.kind.clone());
        edit.retype.insert(p, word);
    }
    Ok(Some(edit))
}
