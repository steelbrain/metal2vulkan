//! What thread memory may give the loads of handles from it.
//!
//! A load there reads whatever a store put at one of the places it may be at ([`super::moves`], or a
//! slot group of memory that forwards handles, `provenance::CellFacts::groups`), and at an index only the run knows those are the places of several members: textures of one shape
//! beside textures of another, sampled ones beside written ones. The loaded handle is one of them,
//! so the load joins no group for it: the load's own operations say what its texture is, and what
//! was stored only what it may be, where they do not.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::memory::union_find::UnionFind;
use crate::pipeline::sym::ImageAccess;

use super::{Seed, Stated};

/// The stored handles and slots' textures each group's loads may read. A slot group stands between
/// the handles stored in it and those loaded from it, numbered after the groups.
#[derive(Default)]
pub(super) struct Held {
    /// Each `(from, to)`: a handle of group `from` is stored where a load of group `to` may read.
    pub(super) handles: BTreeSet<(u32, u32)>,
    /// The same into a slot group, or out of one.
    pub(super) cells: BTreeSet<(u32, u32)>,
    /// Each `(group, slot)`: the texture of `slot` is.
    pub(super) slots: BTreeSet<(u32, u32)>,
    /// Each `(group, storage, write)`: a texture of an argument buffer's member is copied there, which
    /// is declared a storage image, and `write` alone. Listed for the groups of queries.
    pub(super) members: BTreeSet<(u32, bool, bool)>,
    /// Whether what a slot group holds is told apart by place, so that `handles` lists it too.
    pub(super) told: bool,
}

/// What a texture declared `access`, and `write` alone or not, says.
fn declared(access: (ImageAccess, bool)) -> Seed {
    Seed {
        access: Some(access.0),
        write_only: access.1,
        ..Seed::default()
    }
}

/// The same of an argument buffer's member.
fn member((_, storage, write_only): (u32, bool, bool)) -> Seed {
    let access = match storage {
        true => ImageAccess::Storage,
        false => ImageAccess::Sampled,
    };
    declared((access, write_only))
}

impl Held {
    /// What is stored where which groups' loads may read it, as `handles`: through slot groups too,
    /// where their places are not told apart.
    fn moved(&self) -> impl Iterator<Item = &(u32, u32)> {
        let cells = (!self.told).then_some(&self.cells);
        self.handles.iter().chain(cells.into_iter().flatten())
    }

    /// Every `(group, slot)` for which a handle of the group may hold the slot's texture, through
    /// any number of loads and stores. One work unit per step.
    pub(super) fn reached(&self, m: &mut Meter) -> Result<BTreeSet<(u32, u32)>, Error> {
        let mut all: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut pending: Vec<(u32, u32)> = self.slots.iter().copied().collect();
        while let Some((group, slot)) = pending.pop() {
            m.tick(1)?;
            if all.insert((group, slot)) {
                let from = (group, 0)..=(group, u32::MAX);
                let cells = (!self.told).then(|| self.cells.range(from.clone()));
                for &(_, to) in self.handles.range(from).chain(cells.into_iter().flatten()) {
                    m.tick(1)?;
                    pending.push((to, slot));
                }
            }
        }
        Ok(all)
    }

    /// Whether a slot's texture is stored where loads of several accesses, shapes or texels may
    /// read it, by what the groups' own handles say (`seeds`), or textures of several accesses are
    /// where a query of the groups `asked` may read them.
    pub(super) fn vague(
        &self,
        (seeds, asked): (&[Seed], &BTreeSet<u32>),
        slot: impl Fn(u32) -> Option<(ImageAccess, bool)>,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        let mut said: BTreeMap<u32, Option<Seed>> = BTreeMap::new();
        for (group, slot) in self.reached(m)? {
            m.tick(1)?;
            let own = (seeds.get(group as usize).copied())
                .ok_or_else(|| invariant("a heap group out of range"))?;
            // What the operations state of an access is one the members declare.
            let access = own.access.or(own.stated.access().ok().flatten());
            let own = Seed {
                access: access.filter(|_| own.used),
                ..own
            };
            let held = said.entry(slot).or_insert(Some(Seed::default()));
            *held = (held.and_then(|held| held.join(own).ok())).filter(|s| !s.spelled.several);
        }
        for g in asked {
            if self.stored_access(*g, (seeds, &slot), m)?.is_none() {
                return Ok(true);
            }
        }
        Ok(said.values().any(Option::is_none))
    }

    /// The heap array access of each group, and whether it is declared `write` alone, from what
    /// its own handles say (`seeds`) and what the slots are declared (`slot`). The groups stores and
    /// loads connect say it together where they agree. Where they do not, a group says it itself,
    /// and one that says nothing has the access of all that was stored where it loads. Where that is
    /// of two accesses, its own operations state two, or nothing but its own operations says it at
    /// all, the group is one of those returned beside them, with whether its operations state two: its
    /// queries may be of a texture of either ([`HeapGroups::either`](super::HeapGroups::either)). A
    /// depth or a multisampled texture is a sampled one.
    pub(super) fn accesses(
        &self,
        seeds: &[Seed],
        slot: impl Fn(u32) -> Option<(ImageAccess, bool)>,
        m: &mut Meter,
    ) -> Result<(Vec<(ImageAccess, bool)>, BTreeMap<u32, bool>), Error> {
        let of_slot = |s: u32| {
            slot(s)
                .map(declared)
                .ok_or_else(|| invariant("a texture slot of no parameter"))
        };
        let seed = |g: u32| {
            (seeds.get(g as usize).copied()).ok_or_else(|| invariant("a heap group out of range"))
        };
        let mut connected = UnionFind::with_len(seeds.len(), m)?;
        for &(from, to) in self.moved() {
            m.tick(1)?;
            connected.union(from, to, m)?;
        }
        // What each connected set says, `None` where it disagrees.
        let mut said: BTreeMap<u32, Option<Seed>> = BTreeMap::new();
        let mut say = |root: u32, s: Seed| {
            let held = said.entry(root).or_insert(Some(Seed::default()));
            *held = held.and_then(|held| held.join(s).ok());
        };
        for g in 0..seeds.len() {
            m.tick(1)?;
            let g = u32::try_from(g).map_err(|_| invariant("more heap handle groups than u32"))?;
            say(connected.find(g, m)?, seed(g)?);
        }
        for &(g, s) in &self.slots {
            m.tick(1)?;
            say(connected.find(g, m)?, of_slot(s)?);
        }
        for &held in &self.members {
            m.tick(1)?;
            say(connected.find(held.0, m)?, member(held));
        }
        let mut out = Vec::with_capacity(seeds.len());
        let mut either = BTreeMap::new();
        let silent = |s: &Seed| s.access.is_none() && s.stated == Stated::default();
        for g in 0..seeds.len() {
            let g = u32::try_from(g).map_err(|_| invariant("more heap handle groups than u32"))?;
            let root = connected.find(g, m)?;
            let own = seed(g)?;
            let together = said.get(&root).copied().flatten();
            // Moved, or tested for null, alone.
            let told = match together
                .filter(|t| !own.used || !silent(t))
                .map(Seed::access)
            {
                Some(Ok(Some(access))) => Some(access),
                _ if !silent(&own) => own.access()?,
                _ if !own.used => Some((ImageAccess::Sampled, false)),
                _ => self.stored_access(g, (seeds, &slot), m)?,
            };
            let sampled =
                (own.spelled.shape).is_some_and(|shape| silent(&own) && (shape.depth || shape.ms));
            // A place no metadata describes is among those it was loaded from.
            let bare = own.bare || (own.access.is_none() && together.is_some_and(|t| t.bare));
            if (told.is_none() && !sampled) || (bare && own.used) {
                m.charge(crate::budget::tree_bytes(
                    1,
                    std::mem::size_of::<(u32, bool)>(),
                ))?;
                either.insert(g, told.is_none() && !silent(&own));
            }
            out.push(match told {
                Some(access) => access,
                None if sampled => (ImageAccess::Sampled, false),
                None => (ImageAccess::Storage, true),
            });
        }
        m.release(connected.charged());
        Ok((out, either))
    }

    /// A number for each of the `n` groups and slot groups, which those the slot groups connect
    /// share.
    pub(super) fn kept(&self, n: usize, m: &mut Meter) -> Result<Vec<u32>, Error> {
        let mut connected = UnionFind::with_len(n, m)?;
        for &(from, to) in &self.cells {
            m.tick(1)?;
            connected.union(from, to, m)?;
        }
        let mut out = Vec::with_capacity(n);
        for g in 0..n {
            m.tick(1)?;
            let g = u32::try_from(g).map_err(|_| invariant("more heap handle groups than u32"))?;
            out.push(connected.find(g, m)?);
        }
        m.release(connected.charged());
        Ok(out)
    }

    /// The access of everything stored where group `g` loads, `None` where it is of two, or of a
    /// place no metadata describes, or nothing says it.
    fn stored_access(
        &self,
        g: u32,
        (seeds, slot): (&[Seed], &impl Fn(u32) -> Option<(ImageAccess, bool)>),
        m: &mut Meter,
    ) -> Result<Option<(ImageAccess, bool)>, Error> {
        let mut found = Some(Seed::default());
        let mut join = |s: Seed| found = found.and_then(|f| f.join(s).ok());
        let mut seen = BTreeSet::from([g]);
        let mut pending = vec![g];
        while let Some(to) = pending.pop() {
            for &(_, s) in self.slots.range((to, 0)..=(to, u32::MAX)) {
                m.tick(1)?;
                let s = slot(s).ok_or_else(|| invariant("a texture slot of no parameter"))?;
                join(declared(s));
            }
            for &held in (self.members).range((to, false, false)..=(to, true, true)) {
                m.tick(1)?;
                join(member(held));
            }
            for &(from, _) in self.moved().filter(|(_, t)| *t == to) {
                m.tick(1)?;
                if seen.insert(from) {
                    let own = (seeds.get(from as usize))
                        .ok_or_else(|| invariant("a heap group out of range"))?;
                    // Its own operations say it where its loads do not.
                    let stated = (own.stated != Stated::default()).then(|| own.stated.access());
                    join(Seed {
                        access: own.access.or(stated.and_then(Result::ok).flatten()),
                        write_only: own.write_only,
                        bare: own.bare,
                        ..Seed::default()
                    });
                    pending.push(from);
                }
            }
        }
        // What is said of a place no metadata describes need not be of the texture a query asks of.
        Ok((found.filter(|f| !f.bare)).and_then(|f| f.access.map(|access| (access, f.write_only))))
    }
}
