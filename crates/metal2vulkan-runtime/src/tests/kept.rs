//! What a recording keeps (`crate::kept`): each object once, its first use the one reference
//! taken, of the object alone, never of the device; a later use and every borrow of it change no
//! count; clearing releases every object, and frees a list grown past the bound, and the set of
//! blocks a recording writes too. The address hasher spreads integer keys over a set's buckets.

use crate::kept::{empty, Before, Handle, Kept, KeptBy, Noting, KEPT_BOUND};
use std::sync::{Arc, Barrier};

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

/// An object of a kind that notes the list keeping it.
struct Noted(KeptBy);

impl Noting for Noted {
    fn kept_by(&self) -> Option<&KeptBy> {
        Some(&self.0)
    }
}

/// An object that notes the list that keeps it is kept once by each of two lists that hold it in
/// turn, whichever it notes, and again by each after its clear, a list freed at its clear for
/// growing past the bound among them.
#[test]
fn an_object_that_notes_its_list_is_kept_once_by_each() {
    let object = Arc::new(Noted(KeptBy::default()));
    let mut lists = [Kept::default(), Kept::default()];
    for recording in 0..3 {
        for kept in &mut lists {
            assert!(kept.hold(&object), "recording {recording}: the first use");
        }
        for kept in &mut lists {
            assert!(!kept.hold(&object), "recording {recording}: a later use");
        }
        assert_eq!(Arc::strong_count(&object), 3, "one reference a list");
        let [first, _] = &mut lists;
        if recording == 1 {
            for _ in 0..KEPT_BOUND {
                assert!(first.hold(&Arc::new(Noted(KeptBy::default()))), "another");
            }
        }
        lists.iter_mut().for_each(Kept::clear);
        assert_eq!(Arc::strong_count(&object), 1, "none after the clear");
    }
}

/// An object a list holds apart is kept once, and each use after says that the list keeps it and it
/// does not note it, until it is noted; the next recording starts again.
#[test]
fn an_object_held_apart_is_told_apart_until_it_is_noted() {
    let object = Arc::new(Noted(KeptBy::default()));
    let mut kept = Kept::<Arc<Noted>>::default();
    for recording in 0..3 {
        assert!(
            kept.hold_apart(&object),
            "recording {recording}: the first use"
        );
        assert!(
            !kept.hold_apart(&object),
            "recording {recording}: a later use"
        );
        assert_eq!(kept.hold_asked(&object), Before::Kept, "{recording}: apart");
        assert_eq!(
            kept.hold_asked(&object),
            Before::Kept,
            "{recording}: still apart"
        );
        kept.note(&object);
        assert_eq!(
            kept.hold_asked(&object),
            Before::Noted,
            "{recording}: noted"
        );
        assert!(
            !kept.hold_apart(&object),
            "{recording}: apart after the note"
        );
        assert_eq!(
            kept.hold_asked(&object),
            Before::Noted,
            "{recording}: noted still"
        );
        assert_eq!(Arc::strong_count(&object), 2, "one reference");
        kept.clear();
        assert_eq!(
            kept.hold_asked(&object),
            Before::Not,
            "{recording}: the next recording"
        );
        kept.clear();
        assert_eq!(Arc::strong_count(&object), 1, "none after the clear");
    }
}

/// An object two lists keep recording after recording is kept once by each recording of each, where
/// the numbers a list took for its recordings end and it takes more too: a recording never finds
/// the number of one before it noted.
#[test]
fn a_list_keeps_an_object_again_past_the_end_of_its_numbers() {
    let object = Arc::new(Noted(KeptBy::default()));
    let mut lists = [Kept::default(), Kept::default()];
    for round in 0..3 {
        // One list alone takes more numbers in round 1, both in round 2.
        for kept in lists.iter_mut().take(round) {
            kept.last_number();
        }
        for recording in 0..3 {
            for kept in &mut lists {
                assert!(kept.hold(&object), "{round}, {recording}: the first use");
                assert!(!kept.hold(&object), "{round}, {recording}: a later use");
                assert_eq!(kept.iter().count(), 1);
            }
            assert_eq!(Arc::strong_count(&object), 3, "one reference a list");
            lists.iter_mut().for_each(Kept::clear);
            assert_eq!(Arc::strong_count(&object), 1, "none after the clear");
        }
    }
}

/// Four threads, each with a list of its own, hold the same objects at the same moment, so that each
/// writes the notes the others read: every recording of every list keeps each object once, whoever
/// noted it last, and no clear of another list's takes its reference.
#[test]
fn lists_of_several_threads_keep_the_same_objects_once_each() {
    const THREADS: usize = 4;
    let objects: Vec<_> = (0..3).map(|_| Arc::new(Noted(KeptBy::default()))).collect();
    let start = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (objects, start) = (&objects, &start);
            scope.spawn(move || {
                let mut kept = Kept::default();
                start.wait();
                for recording in 0..20_000 {
                    // Each thread in an order of its own, so that they meet at other objects.
                    for at in 0..objects.len() {
                        let object = &objects[(at + thread) % objects.len()];
                        assert!(kept.hold(object), "{thread}, {recording}: the first use");
                    }
                    for object in objects {
                        assert!(!kept.hold(object), "{thread}, {recording}: a later use");
                        assert!(Arc::strong_count(object) >= 2, "{thread}: a reference held");
                    }
                    assert_eq!(kept.len(), objects.len());
                    kept.clear();
                }
            });
        }
    });
    for object in &objects {
        assert_eq!(Arc::strong_count(object), 1, "none after the last clear");
    }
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

/// A set past the bound is freed at its clear, and the next recording's takes the places that one
/// needed as it passes the bound, once: up to the bound it grows as ever, so a small recording
/// behind a large one takes no more than it needs, and so does the one after a recording that passed
/// the bound by little.
#[test]
fn a_set_past_the_bound_takes_the_last_one_s_room_at_once() {
    use crate::kept::Numbers;
    let bound = u64::try_from(KEPT_BOUND).expect("a small bound");
    let mut set = Numbers::default();
    // The set's room after each number that changed it, for a recording of `count` numbers.
    let mut recording = |count: u64| {
        let mut rooms = Vec::new();
        for number in 1..=count {
            assert!(set.insert(number), "{number}: once");
            if rooms.last() != Some(&set.capacity()) {
                rooms.push(set.capacity());
            }
        }
        assert!((1..=count).all(|number| set.contains(number)), "each held");
        set.clear();
        assert!((1..=count).all(|number| !set.contains(number)), "none held");
        rooms
    };
    assert_eq!(recording(1000), [16, 32, 64, 128, 256, 512, 1024]);
    assert_eq!(recording(1000), [16, 32, 64, 128, 1024], "at once");
    assert_eq!(recording(bound), [16, 32, 64, 128], "a small one's own");
    assert_eq!(
        recording(bound + 1),
        [128, 1024],
        "the last past the bound's"
    );
    assert_eq!(recording(1000), [16, 32, 64, 128, 256, 512, 1024]);
    assert_eq!(
        recording(5000).last(),
        Some(&8192),
        "past the last one's room"
    );
}

/// A recording of a thousand objects keeps each for no more than a few instructions past what one
/// of a hundred spends on it: the list of the hundred kept its room from the recording before, and
/// the thousand's set takes the room of the one before it at once. Counted, and held, in an
/// optimised build where the kernel offers the counter (`crate::tests::budget`).
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn a_recording_keeps_a_thousand_objects_within_the_instruction_budget() {
    const HOST: &str = "the host";
    let Some(mut counter) = crate::tests::budget::counter(HOST) else {
        return;
    };
    let each = [100, 1000].map(|count| {
        let objects: Vec<_> = (0..count)
            .map(|_| Arc::new(Noted(KeptBy::default())))
            .collect();
        let mut kept = Kept::default();
        let mut least = u64::MAX;
        for _ in 0..16 {
            let ((), counted) = (counter.measure(|| {
                for object in &objects {
                    kept.hold(object);
                }
            }))
            .expect("a count");
            assert_eq!(kept.len(), count);
            kept.clear();
            least = least.min(counted / count as u64);
        }
        least
    });
    println!(
        "{HOST}: user-space instructions a recording keeps an object new to it: {} of 100 objects, \
         {} of 1000 (the bar 112)",
        each[0], each[1]
    );
    crate::tests::budget::measured(HOST);
    assert!(each[1] <= 112, "{} instructions an object", each[1]);
}

/// The address hasher (`kept::AddressHasher`) spreads integer keys over a set's buckets, which
/// a hash's low bits pick: 256 block numbers from 1 land in at least 128 of the 256 buckets of a
/// set of that many. A hasher that took each integer byte by byte leaves the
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
    let used = buckets(&blocks).len();
    assert!(used >= 128, "256 block numbers in {used} of 256 buckets");
}

/// What a segment wrote (`over::Written`) meets the spans a model of every one written meets, and
/// its list stays within its bound, over writes that come again beside others and joined lists.
#[test]
fn the_spans_written_are_all_held_within_the_bound() {
    use crate::memory::BlockId;
    use crate::over::{Span, Written, FEW};
    use std::collections::BTreeSet;
    let span = |block: u64, at: u64| Span {
        block: BlockId(1 + block),
        start: at * 64,
        end: at * 64 + 48,
    };
    for distinct in [5, 40, 3_000u64] {
        let mut model = BTreeSet::new();
        let mut written = Written::default();
        let mut joined = Written::default();
        let mut state = 7u64;
        for n in 0..20_000 {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            let (block, at) = ((state >> 40) % 3, (state >> 44) % distinct);
            written.insert(span(block, at));
            model.insert((block, at));
            let bound = FEW.max(2 * model.len());
            assert!(written.len() <= bound, "{} past {bound}", written.len());
            if n % 5_000 == 4_999 {
                joined.extend(&written);
                assert!(
                    joined.len() <= bound,
                    "{} joined past {bound}",
                    joined.len()
                );
            }
        }
        for block in 0..4 {
            for at in 0..distinct + 1 {
                // The bytes between two spans, which no write reaches, and the last byte of one.
                let gap = Span {
                    start: at * 64 + 48,
                    ..span(block, at + 1)
                };
                let gap = Span {
                    end: gap.start + 16,
                    ..gap
                };
                let last = Span {
                    start: at * 64 + 47,
                    ..span(block, at)
                };
                let wrote = model.contains(&(block, at));
                for held in [&written, &joined] {
                    assert!(!held.meets(gap), "{gap:?}");
                    assert_eq!(held.meets(last), wrote, "{last:?}");
                }
            }
        }
    }
}

/// A short write nested in a long one must not hide its end from a lookup in the sorted part.
/// A later write and a joined list are searched too, even before they have been sorted.
#[test]
fn nested_writes_and_unsorted_additions_meet_the_same_bytes_as_their_union() {
    use crate::memory::BlockId;
    use crate::over::{Span, Written, FEW};
    let span = |block, start, end| Span {
        block: BlockId(block),
        start,
        end,
    };
    let mut written = Written::default();
    written.insert(span(1, 10, 100));
    written.insert(span(1, 20, 30));
    for i in (0..FEW as u64).rev() {
        written.insert(span(2, 4 * i, 4 * i + 1));
    }
    written.insert(span(1, 5, 7));
    let mut later = Written::default();
    later.insert(span(1, 110, 130));
    written.extend(&later);
    assert!(written.meets(span(1, 99, 100)));
    assert!(written.meets(span(1, 4, 6)));
    assert!(written.meets(span(1, 129, 131)));
    assert!(!written.meets(span(1, 7, 10)));
    assert!(!written.meets(span(1, 100, 110)));
    assert!(!written.meets(span(2, 1, 4)));
    assert!(!written.meets(span(3, 10, 100)));
}

/// Spans that overlap, nest, touch or hold no byte: the list that joins them answers what a plain
/// list of every one written answers, while it is short, at its bound, just sorted and long after,
/// and joined onto an empty list, a short one, one at its bound and a sorted one. An empty list
/// takes the sorted spans as such.
#[test]
fn every_span_meets_the_joined_writes_as_it_meets_each_of_them() {
    use crate::memory::BlockId;
    use crate::over::{Span, Written, FEW};
    let mut state = 11u64;
    let mut below = |most: u64| {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (state >> 33) % most
    };
    // Short spans over many bytes, which seldom overlap, and long ones over few, which join to one.
    for (bytes, longest) in [(40_000, 4), (40_000, 60), (900, 40), (12, 5)] {
        let mut span = || {
            let start = below(bytes);
            Span {
                block: BlockId(1 + below(3)),
                start,
                end: start + below(longest + 1),
            }
        };
        // A list and every span written to it, until `done` of the list as it was and as it is.
        let mut wrote = |done: &dyn Fn(usize, &Written) -> bool| {
            let (mut written, mut every) = (Written::default(), Vec::new());
            loop {
                let (was, new) = (written.len(), span());
                written.insert(new);
                every.push(new);
                if done(was, &written) {
                    return (written, every);
                }
            }
        };
        let sorted = |written: &Written| written.unsorted() < written.len();
        let lists = [
            wrote(&|_, written| written.len() == FEW / 2),
            wrote(&|_, written| written.len() == FEW),
            wrote(&|was, written| was == FEW && sorted(written)),
            wrote(&|_, written| sorted(written) && written.unsorted() > FEW / 4),
        ];
        let mut held: Vec<(Written, Vec<Span>)> = Vec::new();
        for (written, every) in &lists {
            let mut onto_empty = Written::default();
            onto_empty.extend(written);
            assert_eq!(
                (onto_empty.len(), onto_empty.unsorted()),
                (written.len(), written.unsorted())
            );
            held.push((onto_empty, every.clone()));
            for (onto, before) in &lists {
                let mut joined = Written::default();
                joined.extend(onto);
                joined.extend(written);
                held.push((joined, [&before[..], every].concat()));
            }
        }
        for (written, every) in lists.iter().chain(&held) {
            for _ in 0..400 {
                let asked = span();
                let any = every.iter().any(|wrote| wrote.meets(asked));
                assert_eq!(written.meets(asked), any, "{asked:?}");
            }
        }
    }
}
