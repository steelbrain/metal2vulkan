//! The lookup index of the IR's interners, and the hash it places values by.
//!
//! An interner's index answers one question — "is this type, constant or byte string already in
//! the table?" — about the values themselves: a `Type` with its children, a `Constant` with its
//! operands, a symbol's bytes. The table's arena holds each value once, and [`Index`] holds only
//! ids into it. Nothing iterates an index and no value comes from a hostile source that the table's
//! own structural caps do not already bound, so the standard library's SipHash-1-3, which is chosen
//! to make collisions unforgeable, buys nothing here and costs a round per eight bytes of every
//! lookup.
//!
//! [`FxHasher`] is the multiply-xor hash rustc uses for the same job: one rotate, one xor and one
//! multiply per eight bytes, and one rotate at the end. It is fixed, not seeded per process, so an
//! index is laid out the same on every host. No output depends on that layout.
//!
//! The translator's SPIR-V interners keep their own copy (`spirv::ir::intern`): the two crates
//! share no private module, and this one is not part of this crate's published surface.

use std::hash::{Hash, Hasher};

use super::id::Idx;
use crate::budget::Meter;
use crate::error::Error;

/// The multiplier: the odd 64-bit approximation of the golden ratio, as rustc's FxHash uses.
const K: u64 = 0x517c_c1b7_2722_0a95;

/// A fast, deterministic multiply-xor hasher. Not collision-resistant; for internal tables only.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    /// Fold one word in.
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut rest = bytes;
        while let Some((word, tail)) = rest.split_first_chunk::<8>() {
            self.add(u64::from_le_bytes(*word));
            rest = tail;
        }
        if !rest.is_empty() {
            // Fewer than eight bytes left, so every shift is under 64: the tail is the low bytes
            // of one word and the rest is zero.
            let mut word = 0u64;
            for (i, &b) in rest.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            self.add(word);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.add(u64::from(v));
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.add(u64::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.add(u64::from(v));
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }

    #[inline]
    fn write_u128(&mut self, v: u128) {
        self.add(v as u64);
        self.add((v >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }

    /// The state turned so that its high bits come low. A multiplication carries bits only
    /// upward, so the state's low bits hold nothing of the last word's high ones, and a table
    /// takes its bucket from the low bits: keys that end in a `float` constant's bits, whose low
    /// ones are mostly zero, would share one.
    #[inline]
    fn finish(&self) -> u64 {
        self.hash.rotate_left(26)
    }
}

/// The part of `value`'s hash an [`Index`] places it by.
pub(super) fn tag(value: &(impl Hash + ?Sized)) -> u32 {
    let mut h = FxHasher::default();
    value.hash(&mut h);
    h.finish() as u32
}

/// An interner's lookup index: the ids of its table's values, placed by their hash. It holds no
/// value: the table compares the ids a lookup offers it. Two indexes are equal whatever they hold,
/// since the table beside each decides it.
#[derive(Clone, Debug)]
pub(super) struct Index<I> {
    /// The tag and id of each value, at the slot its tag names or the first free one after it. A
    /// power of two of them, at most three quarters taken.
    slots: Vec<Option<(u32, I)>>,
    len: usize,
}

impl<I> Default for Index<I> {
    fn default() -> Index<I> {
        Index {
            slots: Vec::new(),
            len: 0,
        }
    }
}

impl<I> PartialEq for Index<I> {
    fn eq(&self, _: &Index<I>) -> bool {
        true
    }
}

impl<I> Eq for Index<I> {}

impl<I: Idx> Index<I> {
    /// The slots from the one `tag` names, in the order a lookup visits them, each with its place.
    fn probe(&self, tag: u32) -> impl Iterator<Item = (usize, Option<(u32, I)>)> + '_ {
        let n = self.slots.len();
        let first = tag as usize & n.saturating_sub(1);
        let (before, from) = self.slots.split_at(first);
        let places = (first..n).chain(0..first);
        places.zip(from.iter().chain(before).copied())
    }

    /// The place of the value of tag `tag` that `is` names, if the index holds it.
    fn place(&self, tag: u32, is: impl Fn(I) -> bool) -> Option<usize> {
        self.probe(tag)
            .take_while(|(_, slot)| slot.is_some())
            .find(|(_, slot)| slot.is_some_and(|(t, id)| t == tag && is(id)))
            .map(|(place, _)| place)
    }

    /// The id of the value of tag `tag` that `is` names, if the index holds it.
    pub(super) fn find(&self, tag: u32, is: impl Fn(I) -> bool) -> Option<I> {
        let place = self.place(tag, is)?;
        self.slots.get(place).copied().flatten().map(|(_, id)| id)
    }

    /// Hold `id`, whose value of tag `tag` the index does not hold, charging the slots it adds to
    /// `meter`.
    pub(super) fn insert(&mut self, tag: u32, id: I, meter: &mut Meter) -> Result<(), Error> {
        if (self.len + 1) * 4 > self.slots.len() * 3 {
            let mut grown = Index::default();
            let wider = (self.slots.len() * 2).max(16);
            meter.reserve_exact(&mut grown.slots, wider)?;
            meter.release(crate::budget::vec_bytes(&self.slots));
            grown.slots.resize(wider, None);
            for (tag, id) in self.slots.iter().copied().flatten() {
                grown.put(tag, id);
            }
            *self = grown;
        }
        self.put(tag, id);
        Ok(())
    }

    /// Hold `id` at the first free slot for `tag`; one is free.
    fn put(&mut self, tag: u32, id: I) {
        let free = self.probe(tag).find(|(_, slot)| slot.is_none());
        if let Some(slot) = free.and_then(|(place, _)| self.slots.get_mut(place)) {
            *slot = Some((tag, id));
            self.len += 1;
        }
    }

    /// Let go of the value of tag `tag` that `is` names, if the index holds it.
    pub(super) fn remove(&mut self, tag: u32, is: impl Fn(I) -> bool) {
        let Some(place) = self.place(tag, is) else {
            return;
        };
        // The values up to the next free slot may stand where they do because this one was there.
        let after: Vec<(u32, I)> = (self.probe(place as u32).skip(1))
            .map_while(|(_, slot)| slot)
            .collect();
        let n = self.slots.len();
        for i in 0..=after.len() {
            if let Some(slot) = self.slots.get_mut((place + i) & n.saturating_sub(1)) {
                *slot = None;
                self.len -= 1;
            }
        }
        for (tag, id) in after {
            self.put(tag, id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{tag, FxHasher, Index};
    use crate::budget::{Budget, Meter};
    use crate::ir::{Const, Constant, TypeId};
    use std::hash::{BuildHasher, BuildHasherDefault, Hasher};

    /// Equal keys hash equal, which is all a map requires of a hasher, at every length through a
    /// whole word and past it (the tail is padded, so the lengths 1..8 take the padding path).
    #[test]
    fn equal_keys_hash_equal() {
        let bytes: Vec<u8> = (0u32..40).map(|i| (i * 7 + 3) as u8).collect();
        let b: BuildHasherDefault<FxHasher> = BuildHasherDefault::default();
        for len in 0..=bytes.len() {
            let key = &bytes[..len];
            assert_eq!(b.hash_one(key), b.hash_one(&key.to_vec()[..]), "len {len}");
            let mut once = FxHasher::default();
            once.write(key);
            let mut again = FxHasher::default();
            again.write(key);
            assert_eq!(once.finish(), again.finish(), "len {len}");
        }
    }

    /// The hash of a value does not change between runs or builds: the state starts at zero and no
    /// seed enters it. A table keyed this way is therefore ordered the same everywhere.
    #[test]
    fn the_hash_is_fixed() {
        let b: BuildHasherDefault<FxHasher> = BuildHasherDefault::default();
        assert_eq!(b.hash_one(0u64), 0);
        assert_eq!(b.hash_one(1u64), super::K.rotate_left(26));
        let mut h = FxHasher::default();
        h.write(b"air.buffer");
        assert_eq!(h.finish(), 0xdbfc_6169_ee8f_148b);
    }

    /// A power of two apart from its neighbours, a value's low bits are all zero, and a table takes
    /// its bucket from the hash's low bits: the `float` constants `k / 256` still spread over a
    /// table of 512 buckets.
    #[test]
    fn constants_with_equal_low_bits_take_different_buckets() {
        let b: BuildHasherDefault<FxHasher> = BuildHasherDefault::default();
        let buckets: std::collections::BTreeSet<u64> = (0u16..256)
            .map(|k| {
                let bits = u64::from((f32::from(k) / 256.0).to_bits());
                b.hash_one(Constant {
                    ty: TypeId::new(1),
                    value: Const::Float(bits),
                }) & 511
            })
            .collect();
        assert!(buckets.len() > 100, "{} buckets", buckets.len());
    }

    /// The index finds each value it holds and no other, whatever slots they share, and finds the
    /// rest after one is let go: over tags that spread and tags of four values, whose values
    /// stand in one another's slots.
    #[test]
    fn the_index_finds_what_it_holds() {
        for shared in [false, true] {
            let tag = |i: u32| if shared { i % 4 } else { tag(&i) };
            let mut meter = Meter::new(&Budget::standard());
            let mut index: Index<TypeId> = Index::default();
            for i in 0u32..256 {
                assert_eq!(index.find(tag(i), |id| id.raw() == i), None, "{i}");
                index.insert(tag(i), TypeId::new(i), &mut meter).unwrap();
            }
            assert_eq!(index.len, 256);
            for i in 0u32..256 {
                let found = index.find(tag(i), |id| id.raw() == i);
                assert_eq!(found, Some(TypeId::new(i)));
            }
            for gone in (0u32..256).step_by(3) {
                index.remove(tag(gone), |id| id.raw() == gone);
                index.remove(tag(gone), |id| id.raw() == gone);
            }
            for i in 0u32..256 {
                let found = index.find(tag(i), |id| id.raw() == i);
                assert_eq!(found.is_some(), i % 3 != 0, "{i}");
            }
        }
    }
}
