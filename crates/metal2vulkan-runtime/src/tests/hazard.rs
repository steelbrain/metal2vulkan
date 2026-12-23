//! The hazard sets: which accesses conflict, on what (a write, or a read alone), what a resource's
//! own id finds beside its shared one, and that a barrier starts them again.

use crate::hazard::{Access, Dependency, Hazards, SPANS};

#[test]
fn a_read_or_write_after_a_write_conflicts_and_a_write_after_a_read_too() {
    let mut sets = Hazards::default();
    sets.mark(3, Access::Write);
    for access in [Access::Read, Access::Write, Access::ReadWrite] {
        let found = sets.dependency(3, access);
        assert_eq!(found, Some(Dependency::Write), "{access:?} after a write");
    }
    assert_eq!(
        sets.dependency(4, Access::ReadWrite),
        None,
        "another resource"
    );

    let mut sets = Hazards::default();
    sets.mark(7, Access::Read);
    assert_eq!(
        sets.dependency(7, Access::Read),
        None,
        "a read after a read"
    );
    assert_eq!(
        sets.dependency(7, Access::Write),
        Some(Dependency::Read),
        "a write after a read"
    );
    assert_eq!(
        sets.dependency(7, Access::ReadWrite),
        Some(Dependency::Read),
        "a read-write after a read"
    );
}

#[test]
fn a_barrier_starts_the_sets_again() {
    let mut sets = Hazards::default();
    sets.mark(0, Access::ReadWrite);
    sets.mark(9, Access::Read);
    assert!(sets.wrote() && sets.touched());
    sets.clear();
    assert!(!sets.wrote() && !sets.touched());
    for (id, access) in [(0, Access::ReadWrite), (9, Access::Write)] {
        assert_eq!(
            sets.dependency(id, access),
            None,
            "{id} {access:?} after the barrier"
        );
    }
}

#[test]
fn own_ids_place_nothing_and_tell_a_resource_from_its_heap() {
    // Two buffers of heap 5, with own ids 1 and 2: the first written.
    let mut sets = Hazards::default();
    sets.mark(5, Access::Write);
    sets.mark_own(1, Access::Write);
    for (id, found) in [(1, Some(Dependency::Write)), (2, None)] {
        let shared = sets.dependency(5, Access::Read);
        assert_eq!(
            shared,
            Some(Dependency::Write),
            "own id {id}, by the heap's"
        );
        assert_eq!(sets.own_dependency(id, Access::Read), found, "own id {id}");
    }
    // The own marks are in no set of their own ids.
    assert_eq!(
        sets.dependency(1, Access::ReadWrite),
        None,
        "own id 1 as an id"
    );
    sets.mark_own(2, Access::Read);
    let read = sets.own_dependency(2, Access::Write);
    assert_eq!(
        read,
        Some(Dependency::Read),
        "a write after a read, by its own id"
    );
    sets.clear();
    assert_eq!(
        sets.own_dependency(1, Access::Read),
        None,
        "after the barrier"
    );
}

/// Two resources of a shared id conflict where their bytes meet and one of them writes; bytes not
/// known meet any; past the accesses the sets hold the bytes of, all meet; and a barrier, the one
/// that starts the generations over among them, leaves none.
#[test]
fn a_shared_id_s_resources_conflict_where_their_bytes_meet() {
    let (read, write) = (Access::Read, Access::Write);
    let mut sets = Hazards::default();
    sets.mark_bytes(5, Some([0, 256]), read);
    sets.mark_bytes(5, Some([512, 768]), write);
    for (bytes, access, meets) in [
        (Some([0, 256]), read, false),
        (Some([0, 256]), write, true),
        (Some([256, 512]), write, false),
        (Some([256, 513]), read, true),
        (Some([767, 1024]), read, true),
        (Some([768, 1024]), write, false),
        (None, read, true),
    ] {
        assert_eq!(sets.meets(5, bytes, access), meets, "{bytes:?} {access:?}");
        assert!(!sets.meets(6, bytes, access), "another id");
    }
    // A write over bytes only read before is held as one.
    sets.mark_bytes(5, Some([0, 256]), Access::ReadWrite);
    assert!(sets.meets(5, Some([128, 256]), read), "read, then written");
    sets.clear();
    assert!(!sets.meets(5, None, write), "after a barrier");
    sets.mark_bytes(5, None, read);
    assert!(sets.meets(5, Some([4096, 8192]), write), "bytes not known");

    let mut sets = Hazards::at_last_generation();
    for at in 0..SPANS as u64 {
        sets.mark_bytes(5, Some([at * 256, at * 256 + 256]), write);
    }
    let past = Some([1 << 20, 1 << 21]);
    assert!(!sets.meets(5, past, write), "each access's bytes held");
    sets.mark_bytes(5, Some([0, 256]), write);
    assert!(!sets.meets(5, past, write), "one marked again");
    sets.mark_bytes(5, past, read);
    assert!(sets.meets(5, Some([1 << 30, 1 << 31]), read), "past them");
    sets.clear();
    assert!(!sets.meets(5, past, write), "the generations over");
}

/// An indirect dispatch's arguments are unordered from their write to the first barrier that
/// reaches argument reads, past any that does not; no other resource's write counts, and a write
/// through an address outside every resource counts as theirs.
#[test]
fn arguments_stay_unordered_until_a_barrier_reaches_their_read() {
    let mut sets = Hazards::default();
    assert!(!sets.arguments_unordered(3), "never marked");
    sets.mark(3, Access::Write);
    sets.mark(4, Access::Read);
    sets.restart(false);
    sets.mark(5, Access::Write);
    for (id, unordered) in [(3, true), (4, false), (5, true), (6, false)] {
        assert_eq!(sets.arguments_unordered(id), unordered, "{id}");
    }
    sets.restart(true);
    for id in 3..6 {
        assert!(!sets.arguments_unordered(id), "{id} after the barrier");
    }
    sets.mark(5, Access::Write);
    sets.restart(false);
    assert!(sets.arguments_unordered(5) && !sets.arguments_unordered(3));

    sets.mark_wild_write();
    sets.restart(false);
    assert!(sets.arguments_unordered(6), "a write of any memory");
    sets.restart(true);
    assert!(!sets.arguments_unordered(6) && !sets.arguments_unordered(5));
}

/// A barrier owed to every write before it, paid without reaching argument reads, leaves any
/// arguments unordered, whatever resource the write named and however many barriers since; one
/// owed with nothing written since the last that reached them leaves none.
#[test]
fn any_arguments_are_unordered_past_a_paid_barrier_that_does_not_reach_their_read() {
    let mut sets = Hazards::default();
    sets.mark(4, Access::Read);
    sets.paid();
    sets.restart(false);
    assert!(!sets.arguments_unordered(3), "nothing was written");
    sets.mark(4, Access::Write);
    sets.restart(false);
    assert!(!sets.arguments_unordered(3), "a barrier the sets placed");
    sets.paid();
    sets.restart(false);
    assert!(sets.arguments_unordered(3) && sets.arguments_unordered(4));
    sets.restart(true);
    sets.paid();
    sets.restart(false);
    assert!(!sets.arguments_unordered(3) && !sets.arguments_unordered(4));
}

/// Where the generations start over the marks are gone, so any arguments may have been written,
/// until a barrier reaches their read.
#[test]
fn arguments_are_unordered_where_the_generations_start_over() {
    let mut sets = Hazards::at_last_generation();
    sets.mark(3, Access::Write);
    sets.restart(false);
    assert_eq!(sets.dependency(3, Access::Read), None);
    assert!(sets.arguments_unordered(3) && sets.arguments_unordered(4));
    sets.restart(true);
    assert!(!sets.arguments_unordered(3) && !sets.arguments_unordered(4));
    sets.mark(4, Access::Write);
    assert!(sets.arguments_unordered(4) && !sets.arguments_unordered(3));
}

#[test]
fn accesses_outside_every_resource_count_as_touched_and_writes_as_written() {
    let mut sets = Hazards::default();
    sets.mark_wild_read();
    assert!(sets.touched() && !sets.wrote());
    sets.mark_wild_write();
    assert!(sets.wrote());
}
