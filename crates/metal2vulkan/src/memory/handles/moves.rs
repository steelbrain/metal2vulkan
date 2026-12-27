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

use crate::air::ir::{Body, InstId, InstKind, Value};
use crate::air::Entry;
use crate::budget::Meter;
use crate::error::{invariant, Error};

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

/// The most places [`Moves::reached`] follows one handle's bytes to before it takes them to be
/// anywhere.
const PLACES: usize = 64;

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

/// Where thread pointer `v` may point, one place per object.
pub(super) fn places_of(mp: &MemoryPlan, v: Value) -> Vec<Place> {
    let at = match (mp.offset(v).and_then(OffsetRange::exact), mp.strided(v)) {
        (Some(at), _) => Some((at, 0)),
        (None, Some((base, strides))) => Some((base, strides.iter().fold(0, gcd))),
        (None, None) => None,
    };
    let roots = mp.roots_of(v).unwrap_or_default();
    match roots.is_empty() {
        true => vec![ANYWHERE],
        false => (roots.iter())
            .filter(|r| **r != Root::Null)
            .map(|r| match r {
                Root::Alloca(object) => Place {
                    object: Some(*object),
                    at,
                },
                _ => ANYWHERE,
            })
            .collect(),
    }
}

/// How the bytes of thread memory held as data move and are read, other than as the handles
/// `super::Working::thread_loads` lists.
pub(super) struct Moves {
    /// The copies within thread memory: from one place to another, of so many bytes (`None` where
    /// the run decides).
    copies: Vec<(Place, Place, Option<u64>)>,
    /// The bytes read as numbers, or copied to other memory.
    reads: Vec<(Place, Option<u64>)>,
}

impl Moves {
    /// Those of `body`: each `memcpy` and `memmove` out of thread memory, and each load of anything
    /// but a handle. A load whose every use stores what it loaded is a copy; eight bytes or more
    /// that something else uses may be put back anywhere. One work unit per instruction, twice.
    pub(super) fn of(
        e: &Entry,
        body: &Body,
        mp: &MemoryPlan,
        charged: &mut usize,
        m: &mut Meter,
    ) -> Result<Moves, Error> {
        use crate::air::intrinsics::LlvmIntrinsic;
        use crate::air::ir::Callee;
        let thread = |v: Value| matches!(mp.repr(v), Some(Repr::PrivPtr(_)));
        // Each load's bytes: how many, where its value is stored, and whether anything else uses it.
        let mut loads: BTreeMap<InstId, (Value, u64, Vec<Value>, bool)> = BTreeMap::new();
        let mut moves = Moves {
            copies: Vec::new(),
            reads: Vec::new(),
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
                    let entry = map_entry_bytes::<InstId, (Value, u64, Vec<Value>, bool)>();
                    m.charge(entry)?;
                    *charged = charged.saturating_add(entry);
                    loads.insert(id, (*ptr, size, Vec::new(), false));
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
                    }
                }
                _ => {}
            }
        }
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let stored = match &inst.kind {
                InstKind::Store { val, ptr, .. } => Some((*val, *ptr)),
                // A handle's integer, whose load is a handle's (`member_load`).
                InstKind::Cast { .. } if heap_handle(mp, Value::Inst(id)).is_some() => continue,
                _ => None,
            };
            inst.kind.for_each_value(|v| {
                if let Value::Inst(l) = v {
                    if let Some((_, _, to, used)) = loads.get_mut(&l) {
                        match stored {
                            Some((val, ptr)) if val == v && ptr != v => to.push(ptr),
                            _ => *used = true,
                        }
                    }
                }
            });
        }
        for (src, size, to, used) in loads.into_values() {
            m.tick(units(to.len()))?;
            for dst in to {
                push_working(&mut found, (dst, src, Some(size)), charged, m)?;
            }
            for from in places_of(mp, src) {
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
            for from in places_of(mp, src) {
                if !thread(dst) {
                    push_working(&mut moves.reads, (from, len), charged, m)?;
                    continue;
                }
                for to in places_of(mp, dst) {
                    m.tick(1)?;
                    push_working(&mut moves.copies, (from, to, len), charged, m)?;
                }
            }
        }
        Ok(moves)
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
            if all.len() > PLACES {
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
