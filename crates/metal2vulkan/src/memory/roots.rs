//! Dynamic roots: which roots are wide, and the root table's entries.
//!
//! **Wide roots.** A buffer pointer whose root set contains `Dynamic` (a pointer loaded from
//! memory or made from an integer) is a *wide* fat pointer `(root, at, host, size: u64)`, `at`
//! being the 64-bit Metal displacement from the allocation's start and `host` and `size` its root
//! entry's (`lower::access::dynamic`). Every value of a
//! phi, `select`, GEP, or cast has an operand whose root set shares a root with its own, so the
//! width is decided per **component**: two roots are connected when some buffer pointer's root
//! set holds both, and every root of a component that holds `Dynamic` is wide
//! ([`wide_roots`]). A pointer is wide exactly when one of its roots is (the null root joins no
//! component: every set may hold it). Operands and results of one pointer operation are
//! therefore always of one width, and a static slot reached by a wide pointer is only ever
//! reached by wide pointers, through the root table (`BufferForm::Psb`).
//!
//! **The root table** is read at the device address in `PushField::RootTableAddress`: 32-byte
//! entries `{host, guest, size, bind_offset}: u64` ([`ENTRY_BYTES`], [`GUEST`], [`BIND_OFFSET`]),
//! entry `2 + n` being `[[buffer(n)]]` ([`entry_field`]).

use std::collections::{BTreeMap, BTreeSet};

use super::provenance::{map_entry_bytes, Root};
use super::union_find::UnionFind;
use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{BinOp, ConstBits, Constant, MemAccess, Type};

/// Bytes of one root-table entry.
pub const ENTRY_BYTES: u64 = 32;
/// Byte offset of an entry's `guest` field (the allocation's Metal address).
pub const GUEST: u64 = 8;
/// Byte offset of an entry's `bind_offset` field (parameter slots only; 0 in the resident set).
pub const BIND_OFFSET: u64 = 24;
/// The wide roots (the module docs' rule): every root of a component, over the given buffer
/// pointer root sets, that holds `Dynamic`.
///
/// The components are a union-find over the roots the sets hold (`memory::union_find`: joined by
/// size, with path halving), so its work is near-linear in the roots it reads: one work unit per
/// set, per root read, and per step of every find. Its tables are charged to the ledger and
/// returned when it ends; the wide set it returns is not charged. Which roots are wide does not
/// depend on the order in which the sets are joined.
pub fn wide_roots<'s>(
    sets: impl Iterator<Item = &'s [Root]>,
    m: &mut Meter,
) -> Result<BTreeSet<Root>, Error> {
    let mut c = Components::default();
    let wide = c.wide(sets, m);
    m.release(c.charged.saturating_add(c.uf.charged()));
    wide
}

/// The components of [`wide_roots`]: each root's dense index in a union-find.
#[derive(Default)]
struct Components {
    index: BTreeMap<Root, u32>,
    uf: UnionFind,
    /// The ledger bytes the index holds.
    charged: usize,
}

impl Components {
    fn wide<'s>(
        &mut self,
        sets: impl Iterator<Item = &'s [Root]>,
        m: &mut Meter,
    ) -> Result<BTreeSet<Root>, Error> {
        let mut any_dynamic = false;
        for set in sets {
            m.tick(1)?;
            let mut first: Option<u32> = None;
            for r in set.iter().copied().filter(|r| *r != Root::Null) {
                m.tick(1)?;
                any_dynamic |= r == Root::Dynamic;
                let i = self.add(r, m)?;
                match first {
                    None => first = Some(i),
                    Some(f) => self.uf.union(f, i, m)?,
                }
            }
        }
        if !any_dynamic {
            return Ok(BTreeSet::new());
        }
        let dynamic = match self.index.get(&Root::Dynamic) {
            Some(&d) => self.uf.find(d, m)?,
            None => return Err(invariant("the dynamic root has no component")),
        };
        let mut wide = BTreeSet::new();
        for (r, &i) in &self.index {
            m.tick(1)?;
            if self.uf.find(i, m)? == dynamic {
                wide.insert(*r);
            }
        }
        Ok(wide)
    }

    /// The index of root `r`, which a root seen first starts as a component of its own.
    fn add(&mut self, r: Root, m: &mut Meter) -> Result<u32, Error> {
        if let Some(&i) = self.index.get(&r) {
            return Ok(i);
        }
        m.charge(map_entry_bytes::<Root, u32>())?;
        self.charged = self.charged.saturating_add(map_entry_bytes::<Root, u32>());
        let i = self.uf.push(m)?;
        self.index.insert(r, i);
        Ok(i)
    }
}

fn invariant(detail: &str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, detail))
}

fn u64_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(Type::Int {
        width: 64,
        signed: false,
    })
}

/// A `u64` constant.
pub fn k64(fb: &mut FunctionBuilder<'_>, v: u64) -> BResult<Value> {
    let ty = u64_ty(fb)?;
    let c = fb.module().constant(Constant::Scalar {
        ty,
        bits: ConstBits(v),
    })?;
    fb.module().const_value(c)
}

/// The `u64` field at byte `field` of entry `root` (a `u64`) of the root table at `table`.
pub fn entry_field(
    fb: &mut FunctionBuilder<'_>,
    table: Value,
    root: Value,
    field: u64,
) -> BResult<Value> {
    let stride = k64(fb, ENTRY_BYTES)?;
    let at = fb.binary(BinOp::IMul, root, stride)?;
    let at = if field == 0 {
        at
    } else {
        let f = k64(fb, field)?;
        fb.binary(BinOp::IAdd, at, f)?
    };
    let addr = fb.binary(BinOp::IAdd, table, at)?;
    let u64_ = u64_ty(fb)?;
    let p = fb.device_place(addr, u64_)?;
    fb.load(
        p,
        MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Meter;

    fn meter() -> Meter {
        crate::pipeline::testing::meter()
    }

    /// Roots connected through shared root sets form one component; the component of `Dynamic`
    /// is wide, others are not, and null joins nothing.
    #[test]
    fn the_component_of_the_dynamic_root_is_wide() {
        let sets: Vec<Vec<Root>> = vec![
            vec![Root::Param(0), Root::Param(1)],
            vec![Root::Param(1), Root::Null],
            vec![Root::Dynamic, Root::Null, Root::Param(2)],
            vec![Root::Param(2), Root::Param(3)],
            vec![Root::Param(4)],
            vec![Root::Null, Root::Param(5)],
        ];
        let wide = wide_roots(sets.iter().map(|s| s.as_slice()), &mut meter()).expect("wide");
        let want: BTreeSet<Root> = [Root::Dynamic, Root::Param(2), Root::Param(3)].into();
        assert_eq!(wide, want);
    }

    #[test]
    fn without_a_dynamic_root_nothing_is_wide() {
        let sets: Vec<Vec<Root>> = vec![vec![Root::Param(0), Root::Param(1)], vec![Root::Null]];
        let wide = wide_roots(sets.iter().map(|s| s.as_slice()), &mut meter()).expect("wide");
        assert!(wide.is_empty());
    }

    /// Joining in any order links every set: a later set bridging two components pulls the
    /// dynamic one's roots into the other.
    #[test]
    fn a_bridging_set_joins_two_components() {
        let sets: Vec<Vec<Root>> = vec![
            vec![Root::Param(0), Root::Param(1)],
            vec![Root::Param(2), Root::Dynamic],
            vec![Root::Param(1), Root::Param(2)],
        ];
        let wide = wide_roots(sets.iter().map(|s| s.as_slice()), &mut meter()).expect("wide");
        assert_eq!(wide.len(), 4);
    }

    /// `n` parameter roots joined pairwise from the last pair to the first, `Dynamic` with the
    /// last: unioned without ranks, each pair hangs the component built so far under its first
    /// root, a chain `n` deep, and every later find walks it.
    fn reversed_chain(n: u32) -> Vec<Vec<Root>> {
        let mut sets = vec![vec![Root::Param(n), Root::Dynamic]];
        sets.extend(
            (0..n)
                .rev()
                .map(|i| vec![Root::Param(i), Root::Param(i + 1)]),
        );
        sets
    }

    /// The union-find is joined by size with path halving, so a chain of sets costs work
    /// near-linear in its roots, and every step is a work unit: 2^16 pairs take under 8 units a
    /// root, and twice as many roots under 2.1 times the units. Unioned without ranks or
    /// compression (the earlier code), the 2^16-pair chain is 2^16 deep and the final finds walk
    /// about 2^31 steps; it gave no result within 60 s in a test build.
    #[test]
    fn a_chain_of_root_sets_is_joined_in_near_linear_work() {
        let units = |n: u32| {
            let sets = reversed_chain(n);
            let mut m = meter();
            let wide = wide_roots(sets.iter().map(|s| s.as_slice()), &mut m).expect("wide");
            assert_eq!(
                wide.len(),
                n as usize + 2,
                "every root is in the dynamic component"
            );
            assert_eq!(m.ledger(), 0, "the union-find returns its tables");
            m.work()
        };
        let (small, large) = (units(1 << 16), units(1 << 17));
        assert!(small < 8 << 16, "{small} units for 2^16 pairs");
        assert!(
            large * 10 < small * 21,
            "{large} units for 2^17 pairs, {small} for 2^16"
        );
    }

    /// Every root read and every find step is a work unit: a cap below the chain's work stops it
    /// with `LimitExceeded(WorkUnits)`. The code previously ticked once per set and per root of the
    /// final pass (2^12 + 1 and 2^12 + 2 here), so this cap admitted it.
    #[test]
    fn the_union_find_is_stopped_by_the_work_cap() {
        let n = 1 << 12;
        let sets = reversed_chain(n);
        let budget = crate::budget::Budget::default();
        let mut m = Meter::with_caps(&budget, 3 * u64::from(n), crate::budget::LEDGER_BYTES);
        assert_eq!(
            wide_roots(sets.iter().map(|s| s.as_slice()), &mut m),
            Err(Error::LimitExceeded(crate::error::Limit::WorkUnits))
        );
    }
}
