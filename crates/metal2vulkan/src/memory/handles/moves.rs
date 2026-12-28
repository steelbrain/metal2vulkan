//! Where the bytes of thread memory held as data go.
//!
//! A local array of structures that hold textures beside other data keeps each texture as the eight
//! bytes of its resource ID (`lower::access::cell`). A program sorts such an array, copies it and
//! pushes onto it, so a handle a store puts at one place is loaded from another. [`Moves`] follows a
//! stored handle's bytes through every copy within the memory: a load that may read them joins the
//! stored texture's group (`super::HeapGroups`), and a store whose bytes nothing reads writes nothing.
//! A place is an offset in one object, exact or up to a multiple, so an element's texture and its
//! neighbouring members stay apart at an index only the run knows.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::gep::{Over, Step};
use crate::air::ir::{Body, CastOp, InstId, InstKind, Value};
use crate::air::Entry;
use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::memory::provenance::gep_displacement;

use super::{heap_handle, map_entry_bytes, push_working, MemoryPlan, OffsetRange, Repr, Root};

/// Bytes of thread memory: the object they lie in, `None` for any, and where they start in it,
/// `(offset, multiple)`: at `offset` plus some multiple of `multiple` (at `offset` alone where that
/// is 0), `None` for anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Place {
    object: Option<InstId>,
    at: Option<(i64, u64)>,
}

/// Anywhere in thread memory.
const ANYWHERE: Place = Place {
    object: None,
    at: None,
};

/// How closely places are told apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Closeness {
    /// An index the run decides is any multiple of its step.
    Steps,
    /// One that stays in the array its own type names (`provenance::Indices::named`) gives one place
    /// for each element.
    Elements,
}

impl Closeness {
    /// The most places [`Moves::reached`] follows one handle's bytes to before it takes them to be
    /// anywhere.
    fn places(self) -> usize {
        match self {
            Closeness::Steps => 64,
            Closeness::Elements => 512,
        }
    }
}

/// The work units of a walk of `n` steps.
pub(super) fn units(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The greatest common divisor, 0 of two zeros.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Place {
    /// Whether `size` bytes here and `len` bytes (any number, for `None`) at `o` may share one.
    pub(super) fn meets(self, size: u64, o: Place, len: Option<u64>) -> bool {
        if matches!((self.object, o.object), (Some(a), Some(b)) if a != b) {
            return false;
        }
        let (Some((a, p)), Some((b, q)), Some(len)) = (self.at, o.at, len) else {
            return true;
        };
        let (a, b) = (i128::from(a), i128::from(b));
        match i128::from(gcd(p, q)) {
            0 => a < b + i128::from(len) && b < a + i128::from(size),
            every => {
                let ahead = (b - a).rem_euclid(every);
                ahead < i128::from(size) || every - ahead < i128::from(len)
            }
        }
    }

    /// Whether it may lie in `object`.
    pub(super) fn may_lie_in(self, object: InstId) -> bool {
        self.object.is_none_or(|own| own == object)
    }

    /// The place `bytes` past this one.
    pub(super) fn ahead(self, bytes: i64) -> Option<Place> {
        let at = match self.at {
            Some((at, every)) => Some((at.checked_add(bytes)?, every)),
            None => None,
        };
        Some(Place { at, ..self })
    }

    /// Where a copy from `src` to `dst` puts what lies here.
    fn copied(self, src: Place, dst: Place) -> Place {
        let at = (|| {
            let ((a, p), (s, q), (d, r)) = (self.at?, src.at?, dst.at?);
            let every = gcd(gcd(p, q), r);
            let to = i128::from(a) - i128::from(s) + i128::from(d);
            let to = match i128::from(every) {
                0 => to,
                every => to.rem_euclid(every),
            };
            Some((i64::try_from(to).ok()?, every))
        })();
        Place {
            object: dst.object,
            at,
        }
    }
}

/// The most values [`places_of`] walks.
const VALUES: usize = 64;

/// The places thread pointer `v` may point to, each exact, by [`Closeness::Elements`]; `None` where
/// they are not told apart so.
fn elements_of(
    e: &Entry,
    body: &Body,
    mp: &MemoryPlan,
    v: Value,
    m: &mut Meter,
) -> Result<Option<Vec<Place>>, Error> {
    let mut out: BTreeSet<Place> = BTreeSet::new();
    let mut seen: BTreeSet<(Value, i64)> = BTreeSet::new();
    let mut pending = vec![(v, 0i64)];
    while let Some((at, ahead)) = pending.pop() {
        m.tick(1)?;
        if !seen.insert((at, ahead)) {
            continue;
        }
        if seen.len() > 4 * VALUES {
            return Ok(None);
        }
        if let Some(base) = mp.offset(at).and_then(OffsetRange::exact) {
            let Some(base) = base.checked_add(ahead) else {
                return Ok(None);
            };
            for root in mp.roots_of(at).unwrap_or_default() {
                match root {
                    Root::Null => {}
                    Root::Alloca(object) => {
                        out.insert(Place {
                            object: Some(*object),
                            at: Some((base, 0)),
                        });
                    }
                    _ => return Ok(None),
                }
            }
            continue;
        }
        let Value::Inst(id) = at else {
            return Ok(None);
        };
        match body.insts.get(id).map(|inst| &inst.kind) {
            Some(InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            }) => {
                let named = mp.indices(id).named;
                let mut ahead = vec![ahead];
                for step in e.module.gep_steps(&mp.layouts, *src_ty, indices) {
                    let by = match step {
                        Some(Step::Field(offset)) => (offset, 1..2),
                        Some(Step::Elements {
                            konst, elem, over, ..
                        }) => match (mp.layouts.alloc_size(elem), konst, over) {
                            (Some(size), Some(k), _) => (size, k..k.saturating_add(1)),
                            (Some(size), None, Over::Array(len)) if named => {
                                (size, 0..i64::try_from(len).unwrap_or(i64::MAX))
                            }
                            _ => return Ok(None),
                        },
                        None => return Ok(None),
                    };
                    let mut next = Vec::new();
                    for k in by.1 {
                        for ahead in &ahead {
                            m.tick(1)?;
                            let moved = i64::try_from(by.0)
                                .ok()
                                .and_then(|size| size.checked_mul(k));
                            match moved.and_then(|d| ahead.checked_add(d)) {
                                Some(ahead) if next.len() < VALUES => next.push(ahead),
                                _ => return Ok(None),
                            }
                        }
                    }
                    ahead = next;
                }
                pending.extend(ahead.into_iter().map(|ahead| (*base, ahead)));
            }
            Some(
                InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                }
                | InstKind::Freeze(v),
            ) => pending.push((*v, ahead)),
            Some(InstKind::Select { t, f, .. }) => pending.extend([(*t, ahead), (*f, ahead)]),
            Some(InstKind::Phi { incoming, .. }) => {
                pending.extend(incoming.iter().map(|(v, _)| (*v, ahead)));
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(out.into_iter().collect()))
}

/// Where thread pointer `v` may point: the places of the pointers its `phi`s and `select`s choose
/// among, each displaced as its `getelementptr`s are, or anywhere in its objects.
pub(super) fn places_of(
    e: &Entry,
    body: &Body,
    mp: &MemoryPlan,
    (v, close): (Value, Closeness),
    m: &mut Meter,
) -> Result<Vec<Place>, Error> {
    if close == Closeness::Elements {
        if let Some(places) = elements_of(e, body, mp, v, m)? {
            return Ok(places);
        }
    }
    let place = |root: &Root, at| match root {
        Root::Alloca(object) => Place {
            object: Some(*object),
            at,
        },
        _ => ANYWHERE,
    };
    let objects = |v: Value| {
        let roots = mp.roots_of(v).unwrap_or_default();
        (roots.iter()).filter(|r| **r != Root::Null)
    };
    if mp.roots_of(v).unwrap_or_default().is_empty() {
        return Ok(vec![ANYWHERE]);
    }
    let anywhere = || objects(v).map(|r| place(r, None)).collect();
    let mut out: BTreeSet<Place> = BTreeSet::new();
    // How far, and up to what multiple, each value walked lies before `v`.
    let mut seen: BTreeMap<Value, (i64, u64)> = BTreeMap::new();
    let mut pending = vec![(v, 0i64, 0u64)];
    while let Some((at, ahead, every)) = pending.pop() {
        m.tick(1)?;
        let (ahead, every) = match seen.get(&at) {
            None if seen.len() == VALUES => return Ok(anywhere()),
            None => (ahead, every),
            Some(&(a, p)) => {
                let both = gcd(gcd(p, every), a.abs_diff(ahead));
                if both == p {
                    continue;
                }
                (a, both)
            }
        };
        seen.insert(at, (ahead, every));
        let own = match (mp.offset(at).and_then(OffsetRange::exact), mp.strided(at)) {
            (Some(base), _) => Some((base, 0)),
            (None, Some((base, strides))) => Some((base, strides.iter().fold(0, gcd))),
            (None, None) => None,
        };
        if let Some((base, step)) = own {
            let Some(base) = base.checked_add(ahead) else {
                return Ok(anywhere());
            };
            out.extend(objects(at).map(|r| place(r, Some((base, gcd(step, every))))));
            continue;
        }
        let Value::Inst(id) = at else {
            return Ok(anywhere());
        };
        match body.insts.get(id).map(|inst| &inst.kind) {
            Some(InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            }) => {
                let moved = gep_displacement(e, &mp.layouts, *src_ty, indices);
                let Ok((Some(delta), strides)) = moved else {
                    return Ok(anywhere());
                };
                let Some(ahead) = ahead.checked_add(delta) else {
                    return Ok(anywhere());
                };
                pending.push((*base, ahead, strides.into_iter().fold(every, gcd)));
            }
            Some(
                InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                }
                | InstKind::Freeze(v),
            ) => pending.push((*v, ahead, every)),
            Some(InstKind::Select { t, f, .. }) => {
                pending.extend([(*t, ahead, every), (*f, ahead, every)]);
            }
            Some(InstKind::Phi { incoming, .. }) => {
                pending.extend(incoming.iter().map(|(v, _)| (*v, ahead, every)));
            }
            _ => return Ok(anywhere()),
        }
    }
    Ok(out.into_iter().collect())
}

/// What uses a value loaded from thread memory, or a `phi`, `select` or `freeze` that may be one.
#[derive(Default)]
struct Uses {
    /// Where it is stored.
    stores: Vec<Value>,
    /// The `phi`s, `select`s and `freeze`s that may give it.
    choices: Vec<InstId>,
    /// Whether anything else uses it.
    other: bool,
}

/// How the bytes of thread memory held as data move and are read, other than as the handles
/// `super::Working::thread_loads` lists.
pub(super) struct Moves {
    /// The copies within thread memory: from one place to another, of so many bytes (`None` where
    /// the run decides).
    copies: Vec<(Place, Place, Option<u64>)>,
    /// The bytes read as numbers, or copied to other memory.
    reads: Vec<(Place, Option<u64>)>,
    /// The copies into it from buffers, each with its destination, its source and its bytes.
    filled: Vec<(Value, Value, u64)>,
    close: Closeness,
}

impl Moves {
    /// Those of `body`: each `memcpy` and `memmove` out of thread memory, and each load of anything
    /// but a handle. A load whose every use stores what it loaded, itself or as one of a choice, is a
    /// copy; eight bytes or more that something else uses may be put back anywhere. One work unit
    /// per instruction, twice, and per use of each loaded value.
    pub(super) fn of(
        e: &Entry,
        body: &Body,
        mp: &MemoryPlan,
        close: Closeness,
        charged: &mut usize,
        m: &mut Meter,
    ) -> Result<Moves, Error> {
        use crate::air::intrinsics::LlvmIntrinsic;
        use crate::air::ir::Callee;
        let thread = |v: Value| matches!(mp.repr(v), Some(Repr::PrivPtr(_)));
        let buffer = |v: Value| matches!(mp.repr(v), Some(Repr::BufPtr { .. }));
        // Each load's address and how many bytes, and what uses its value.
        let mut loads: BTreeMap<InstId, (Value, u64)> = BTreeMap::new();
        let mut uses: BTreeMap<InstId, Uses> = BTreeMap::new();
        let mut moves = Moves {
            copies: Vec::new(),
            reads: Vec::new(),
            filled: Vec::new(),
            close,
        };
        let mut found: Vec<(Value, Value, Option<u64>)> = Vec::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            match &inst.kind {
                InstKind::Load { ptr, .. }
                    if thread(*ptr)
                        && !matches!(mp.repr(Value::Inst(id)), Some(Repr::Handle { .. })) =>
                {
                    let size = mp.layouts.store_size(inst.ty).unwrap_or(u64::MAX);
                    let entry = map_entry_bytes::<InstId, (Value, u64)>()
                        .saturating_add(map_entry_bytes::<InstId, Uses>());
                    m.charge(entry)?;
                    *charged = charged.saturating_add(entry);
                    loads.insert(id, (*ptr, size));
                    uses.insert(id, Uses::default());
                }
                InstKind::Phi { .. } | InstKind::Select { .. } | InstKind::Freeze(_)
                    if !matches!(mp.repr(Value::Inst(id)), Some(Repr::Handle { .. })) =>
                {
                    let entry = map_entry_bytes::<InstId, Uses>();
                    m.charge(entry)?;
                    *charged = charged.saturating_add(entry);
                    uses.insert(id, Uses::default());
                }
                InstKind::Call(call) => {
                    let Callee::Llvm {
                        op: LlvmIntrinsic::Memcpy { .. },
                        ..
                    } = &call.callee
                    else {
                        continue;
                    };
                    let [dst, src, len, ..] = call.args[..] else {
                        return Err(invariant("a memory copy without its operands"));
                    };
                    let len = (e.module.signed_int(len)).and_then(|n| u64::try_from(n).ok());
                    if thread(src) {
                        push_working(&mut found, (dst, src, len), charged, m)?;
                    } else if let (Some(len), true) = (len, thread(dst) && buffer(src)) {
                        push_working(&mut moves.filled, (dst, src, len), charged, m)?;
                    }
                }
                _ => {}
            }
        }
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            // A number stored whole is a copy of the bytes it was loaded from.
            if let InstKind::Store {
                val: Value::Inst(l),
                ptr,
                ..
            } = &inst.kind
            {
                if let (true, Some(InstKind::Load { ptr: src, .. })) =
                    (thread(*ptr), body.insts.get(*l).map(|l| &l.kind))
                {
                    let size = (body.insts.get(*l)).and_then(|l| mp.layouts.store_size(l.ty));
                    if let (true, Some(size)) = (buffer(*src), size) {
                        push_working(&mut moves.filled, (*ptr, *src, size), charged, m)?;
                    }
                }
            }
            let stored = match &inst.kind {
                InstKind::Store { val, ptr, .. } => Some((*val, *ptr)),
                // A handle's integer, whose load is a handle's (`member_load`).
                InstKind::Cast { .. } if heap_handle(mp, Value::Inst(id)).is_some() => continue,
                _ => None,
            };
            let chosen = |v: Value| match &inst.kind {
                InstKind::Select { c, .. } => *c != v,
                InstKind::Phi { .. } | InstKind::Freeze(_) => true,
                _ => false,
            };
            inst.kind.for_each_value(|v| {
                if let Value::Inst(l) = v {
                    if let Some(uses) = uses.get_mut(&l) {
                        match stored {
                            Some((val, ptr)) if val == v && ptr != v => uses.stores.push(ptr),
                            _ if chosen(v) => uses.choices.push(id),
                            _ => uses.other = true,
                        }
                    }
                }
            });
        }
        for (load, (src, size)) in loads {
            let mut used = false;
            let mut seen = BTreeSet::from([load]);
            let mut pending = vec![load];
            while let Some(at) = pending.pop() {
                // One of handles, whose groups follow it, or a use that is no choice.
                let Some(uses) = uses.get(&at) else {
                    used = true;
                    continue;
                };
                m.tick(units(1 + uses.stores.len() + uses.choices.len()))?;
                used |= uses.other;
                for dst in &uses.stores {
                    push_working(&mut found, (*dst, src, Some(size)), charged, m)?;
                }
                for next in &uses.choices {
                    if seen.insert(*next) {
                        pending.push(*next);
                    }
                }
            }
            for from in places_of(e, body, mp, (src, close), m)? {
                if used {
                    push_working(&mut moves.reads, (from, Some(size)), charged, m)?;
                    if size >= 8 {
                        let anywhere = (from, ANYWHERE, Some(size));
                        push_working(&mut moves.copies, anywhere, charged, m)?;
                    }
                }
            }
        }
        for (dst, src, len) in found {
            for from in places_of(e, body, mp, (src, close), m)? {
                if !thread(dst) {
                    push_working(&mut moves.reads, (from, len), charged, m)?;
                    continue;
                }
                for to in places_of(e, body, mp, (dst, close), m)? {
                    m.tick(1)?;
                    push_working(&mut moves.copies, (from, to, len), charged, m)?;
                }
            }
        }
        Ok(moves)
    }

    /// The copies into thread memory from buffers, as `(destination, source, bytes)`.
    pub(super) fn filled(&self) -> &[(Value, Value, u64)] {
        &self.filled
    }

    /// How closely its places are told apart.
    pub(super) fn close(&self) -> Closeness {
        self.close
    }

    /// Every place the eight bytes at one of `places` may come to by the copies, and whether some
    /// read reaches one of them.
    pub(super) fn reached(
        &self,
        places: Vec<Place>,
        m: &mut Meter,
    ) -> Result<(BTreeSet<Place>, bool), Error> {
        let mut all: BTreeSet<Place> = BTreeSet::new();
        let mut pending = places;
        while let Some(p) = pending.pop() {
            m.tick(1)?;
            if all.contains(&ANYWHERE) {
                break;
            }
            if !all.insert(p) {
                continue;
            }
            if all.len() > self.close.places() {
                all = BTreeSet::from([ANYWHERE]);
                break;
            }
            for &(src, dst, len) in &self.copies {
                m.tick(1)?;
                if p.meets(8, src, len) {
                    pending.push(p.copied(src, dst));
                }
            }
        }
        m.tick(units(self.reads.len().saturating_mul(all.len())))?;
        let read =
            (self.reads.iter()).any(|(from, len)| all.iter().any(|p| p.meets(8, *from, *len)));
        Ok((all, read))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(offset: i64, multiple: u64) -> Place {
        Place {
            object: Some(InstId::new(3)),
            at: Some((offset, multiple)),
        }
    }

    /// Eight bytes meet others of one object where an offset both may be at shares a byte.
    #[test]
    fn places_meet_where_they_share_a_byte() {
        assert!(at(8, 0).meets(8, at(8, 0), Some(8)));
        assert!(at(8, 0).meets(8, at(12, 0), Some(4)));
        assert!(!at(8, 0).meets(8, at(16, 0), Some(8)));
        assert!(!at(8, 0).meets(8, at(0, 0), Some(8)));
        assert!(at(8, 0).meets(8, at(0, 0), Some(9)));
        // Members of the elements of one array of 24-byte structures.
        assert!(!at(0, 24).meets(8, at(8, 24), Some(8)));
        assert!(!at(16, 24).meets(8, at(0, 24), Some(16)));
        assert!(at(16, 24).meets(8, at(0, 24), Some(17)));
        assert!(at(0, 24).meets(8, at(48, 0), Some(8)));
        assert!(!at(0, 24).meets(8, at(-16, 0), Some(16)));
        // Steps of 24 and of 16 bytes meet every 8.
        assert!(at(0, 24).meets(8, at(8, 16), Some(8)));
        // An unknown offset or length, another object, any object.
        assert!(at(0, 24).meets(8, at(8, 24), None));
        assert!(at(0, 0).meets(8, ANYWHERE, Some(4)));
        let other = Place {
            object: Some(InstId::new(4)),
            at: None,
        };
        assert!(!at(0, 0).meets(8, other, None));
    }

    /// A copy moves what lies in it by the distance between its ends, up to the ends' multiples.
    #[test]
    fn a_copy_moves_a_place() {
        let to = |object| Place {
            object: Some(InstId::new(object)),
            at: Some((40, 0)),
        };
        let moved = at(24, 0).copied(at(16, 0), to(7));
        assert_eq!(
            (moved.object, moved.at),
            (Some(InstId::new(7)), Some((48, 0)))
        );
        let element = at(32, 0).copied(at(0, 24), to(7));
        assert_eq!(element.at, Some((0, 24)));
        assert_eq!(at(0, 24).copied(ANYWHERE, to(7)).at, None);
    }

    /// A handle's bytes are followed through one copy to the next, and a read of the last place is a
    /// read of the handle; a copy of the bytes beside them moves nothing.
    #[test]
    fn copies_carry_a_handle_to_its_reads() {
        let object = |n, offset, multiple| Place {
            object: Some(InstId::new(n)),
            at: Some((offset, multiple)),
        };
        let moves = Moves {
            copies: vec![
                (object(1, 0, 16), object(2, 0, 0), Some(16)),
                (object(2, 0, 0), object(3, 0, 16), Some(16)),
                (object(3, 8, 16), object(4, 0, 0), Some(8)),
            ],
            reads: vec![(object(3, 0, 16), Some(8)), (object(4, 0, 0), None)],
            filled: Vec::new(),
            close: Closeness::Steps,
        };
        let mut m = crate::pipeline::testing::meter();
        let (places, read) = moves.reached(vec![object(1, 0, 0)], &mut m).expect("walk");
        assert!(read);
        let all = [object(1, 0, 0), object(2, 0, 16), object(3, 0, 16)];
        assert_eq!(places, BTreeSet::from(all));
        let (places, read) = moves.reached(vec![object(2, 24, 0)], &mut m).expect("walk");
        assert!(!read);
        assert_eq!(places.len(), 1);
    }
}
