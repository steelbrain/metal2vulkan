//! The buffer slots past Metal's table a compute encoder binds (`crate::past`).

use crate::past::{Past, Slots};
use crate::ring::Placed;
use crate::tables::Bound;

/// A slot past the table holds what was bound there last until it is unbound, and a slot nothing is
/// bound at answers nothing, one whose number is another's modulo 32 among them.
#[test]
fn slots_past_the_table_hold_their_bindings() {
    let bytes = |address| {
        let placed = Placed {
            address,
            buffer: ash::vk::Buffer::null(),
            offset: 0,
        };
        Bound::Bytes(placed, 4, 0)
    };
    let mut past = Past::default();
    past.set(40, Bound::Empty);
    assert!(past.is_empty(), "nothing is made for a slot unbound");
    let at = |past: &Past, slot| match past.get(slot) {
        Some(Bound::Bytes(placed, ..)) => Some(placed.address),
        _ => None,
    };
    for slot in [1026, 31, 40, 32] {
        past.set(slot, bytes(u64::from(slot)));
    }
    past.set(31, bytes(7));
    for (slot, want) in [(31, 7), (32, 32), (40, 40), (1026, 1026)] {
        assert_eq!(at(&past, slot), Some(want), "slot {slot}");
    }
    for slot in [33, 63, 64, 1025] {
        assert_eq!(at(&past, slot), None, "slot {slot}");
    }
    assert_eq!(past.slots().map_or(0, Slots::len), 4);
    past.set(40, Bound::Empty);
    past.set(41, Bound::Empty);
    assert_eq!(
        (at(&past, 40), past.slots().map_or(0, Slots::len)),
        (None, 3)
    );
    for slot in [31, 32, 1026] {
        past.set(slot, Bound::Empty);
    }
    assert!(past.is_empty());
}
