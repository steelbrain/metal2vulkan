//! What a recording keeps (`crate::kept`): each object once, its first use the one reference
//! taken, of the object alone, never of the device; a later use and every borrow of it change no
//! count; clearing releases every object, and frees a list grown past the bound, and the set of
//! blocks a recording writes too. The address hasher spreads integer keys over a set's buckets.

use crate::kept::{empty, Handle, Kept, KEPT_BOUND};
use std::sync::Arc;

/// A handle of an object and of its device, as the runtime's buffers, textures and sampler
/// states are.
#[derive(Clone)]
struct Probe {
    inner: Arc<u32>,
    /// Its count of the device, which only its drop reads.
    _device: Arc<()>,
}

impl Handle for Probe {
    type Kept = Arc<u32>;

    fn object(&self) -> &Arc<u32> {
        &self.inner
    }

    fn address_of(object: &Arc<u32>) -> usize {
        Arc::as_ptr(object) as usize
    }
}

/// A probe of a new object on `device`.
fn probe(value: u32, device: &Arc<()>) -> Probe {
    Probe {
        inner: Arc::new(value),
        _device: Arc::clone(device),
    }
}

/// An object kept, then used again, held again and borrowed many times, has one reference of the
/// list's, and the device none; the borrows read it; clearing the list gives the reference back,
/// and the next recording keeps the object again.
#[test]
fn a_recording_keeps_an_object_once_and_its_borrows_change_no_count() {
    let device = Arc::new(());
    let (a, b) = (probe(1, &device), probe(2, &device));
    let mut kept = Kept::default();
    // SAFETY: every borrow ends before the list is cleared.
    let lent = unsafe { kept.keep(&a) };
    assert_eq!(
        Arc::strong_count(&a.inner),
        2,
        "the first use takes one reference"
    );
    let borrows: Vec<_> = (0..1_000)
        .map(|_| {
            // SAFETY: as above.
            unsafe { kept.keep(&a) }
        })
        .collect();
    assert!(!kept.hold(&a), "a kept object is not kept again");
    let copies: Vec<_> = (0..1_000).map(|_| lent.clone()).collect();
    assert_eq!(
        Arc::strong_count(&a.inner),
        2,
        "1,000 uses and 1,000 borrows' copies change no count"
    );
    assert!(borrows.iter().chain(&copies).all(|borrow| ***borrow == 1));
    assert!(kept.hold(&b), "another object is kept");
    assert_eq!(kept.iter().map(|kept| **kept).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(
        Arc::strong_count(&device),
        3,
        "nothing the list keeps, and no borrow, counts as a handle of the device"
    );
    drop((lent, borrows, copies));
    assert_eq!(
        Arc::strong_count(&a.inner),
        2,
        "dropping borrows releases nothing"
    );
    kept.clear();
    assert_eq!(
        (Arc::strong_count(&a.inner), Arc::strong_count(&b.inner)),
        (1, 1),
        "clearing releases each object's one reference"
    );
    assert!(kept.iter().next().is_none());
    assert!(kept.hold(&a), "a cleared list keeps the object again");
    assert_eq!(Arc::strong_count(&a.inner), 2);
}

/// A recording of the bound's objects keeps its list's room for the next; one of a single object
/// more grows it past the bound, and its clear frees it, releasing every object, so the next
/// recording starts with no room.
#[test]
fn a_list_grown_past_the_bound_is_freed_at_its_clear() {
    let device = Arc::new(());
    let probes: Vec<Probe> = (0..=KEPT_BOUND)
        .map(|index| probe(index as u32, &device))
        .collect();
    let mut kept = Kept::default();
    for probe in &probes[..KEPT_BOUND] {
        assert!(kept.hold(probe));
    }
    assert_eq!(kept.capacity(), KEPT_BOUND, "room for the bound's objects");
    kept.clear();
    assert_eq!(kept.capacity(), KEPT_BOUND, "kept within the bound");
    for probe in &probes {
        assert!(kept.hold(probe));
    }
    assert!(kept.capacity() > KEPT_BOUND, "grown past the bound");
    kept.clear();
    assert_eq!(kept.capacity(), 0, "freed past the bound");
    assert!(
        probes
            .iter()
            .all(|probe| Arc::strong_count(&probe.inner) == 1),
        "the freed list released every object"
    );
    for probe in &probes {
        assert!(kept.hold(probe), "the next recording keeps each object");
        assert!(!kept.hold(probe), "once");
    }
}

/// A record's plain list (`crate::command::Gpu`) emptied keeps its room up to its bound, for the next
/// command buffer, and gives it back past the bound.
#[test]
fn a_record_s_list_keeps_its_room_within_its_bound_alone() {
    let mut list = Vec::with_capacity(4);
    list.extend([1u32, 2, 3, 4]);
    empty(&mut list, 4);
    assert_eq!((list.len(), list.capacity()), (0, 4), "within the bound");
    list.extend([1, 2, 3, 4, 5]);
    empty(&mut list, 4);
    assert_eq!((list.len(), list.capacity()), (0, 0), "grown past it");
}

/// The set of blocks a recording writes (`ByKind::wrote_blocks`) holds each block once however
/// often it is written; a recording of the bound's blocks keeps the set's room for the next, and
/// one of a single block more frees it at its clear, as a list grown past the bound is freed.
#[test]
fn the_written_blocks_set_grown_past_the_bound_is_freed_at_its_clear() {
    use crate::kept::ByKind;
    let bound = u64::try_from(KEPT_BOUND).expect("a small bound");
    let mut kept = ByKind::default();
    for _ in 0..3 {
        for id in 1..=bound {
            kept.wrote_blocks.insert(id);
        }
    }
    assert_eq!(kept.wrote_blocks.len(), KEPT_BOUND, "each block once");
    let room = kept.wrote_blocks.capacity();
    kept.clear();
    assert_eq!(kept.wrote_blocks.len(), 0, "cleared");
    assert_eq!(
        kept.wrote_blocks.capacity(),
        room,
        "room kept within the bound"
    );
    for id in 1..=bound + 1 {
        kept.wrote_blocks.insert(id);
    }
    kept.clear();
    assert_eq!(kept.wrote_blocks.capacity(), 0, "freed past the bound");
}

/// A set of numbers (`kept::Numbers`) answers each insert as the standard library's set does, over
/// numbers that all pick one place of the least table, as a run of an allocator's addresses and as
/// blocks' numbers, through its growth and past a clear and past a clear that frees it: a number it
/// held before is new again, as an object made where a freed one was is.
#[test]
fn a_set_of_numbers_answers_as_the_standard_library_s() {
    use crate::kept::Numbers;
    use std::collections::HashSet;
    // Multiples of 2^60 share the low 28 bits of the product's upper half, which are 0.
    let one_place = (1..16u64).map(|n| n << 60);
    let addresses = (0..300u64).map(|n| 0x7f3a_1c00_0010 + n * 240);
    let numbers: Vec<u64> = one_place.chain(addresses).chain(1..300).collect();
    let mut set = Numbers::default();
    for (round, freed) in [(0, false), (1, false), (2, true), (3, false)] {
        let mut model = HashSet::new();
        assert!(!set.contains(numbers[0]), "round {round}: none held");
        for &number in numbers.iter().chain(numbers.iter().rev()) {
            assert_eq!(set.contains(number), model.contains(&number), "{number:#x}");
            assert_eq!(set.insert(number), model.insert(number), "{number:#x}");
            assert_eq!(set.len(), model.len());
        }
        assert!(set.capacity() >= set.len(), "at most half its places taken");
        match freed {
            true => set = Numbers::default(),
            false => set.clear(),
        }
    }
}

/// The address hasher (`kept::AddressHasher`) spreads integer keys over a set's buckets, which
/// a hash's low bits pick: 256 block numbers from 1, and 256 spans of 256 bytes each from byte 0
/// (a span's two ends, as `over::Written` keys a block's spans), each land in at least 128 of the
/// 256 buckets of a set of that many. A hasher that took each integer byte by byte leaves the
/// low bits to the last byte, each integer's highest, which is 0 for every one of them: one
/// bucket for all.
#[test]
fn the_address_hasher_spreads_integer_keys_over_a_set_s_buckets() {
    use crate::kept::AddressHasher;
    use crate::memory::BlockId;
    use std::collections::BTreeSet;
    use std::hash::{BuildHasher, BuildHasherDefault};
    let hasher = BuildHasherDefault::<AddressHasher>::default();
    let buckets = |hashes: &[u64]| (hashes.iter().map(|hash| hash & 255)).collect::<BTreeSet<_>>();
    let blocks: Vec<u64> = (1..=256).map(|n| hasher.hash_one(BlockId(n))).collect();
    let spans: Vec<u64> = (0..256u64)
        .map(|k| hasher.hash_one((k * 256, k * 256 + 256)))
        .collect();
    for (what, hashes) in [("block numbers", &blocks), ("spans", &spans)] {
        let used = buckets(hashes).len();
        assert!(used >= 128, "256 {what} in {used} of 256 buckets");
    }
}
