//! The subresource ranges a barrier may move from `VK_IMAGE_LAYOUT_UNDEFINED` before a clear or
//! copy writes them (`crate::shadow`): a range a clear or a copy overwrites across its whole mip
//! extent may, a range a partial copy writes keeps its contents, two partial copies that together
//! span the level included.

use crate::shadow::{away_ranges, full_overwrite_ranges, mip_extent, ranges, Area};

fn box_area(level: u32, layers: [u32; 2], x: [u32; 2], y: [u32; 2]) -> Area {
    Area {
        level,
        layers,
        x,
        y,
    }
}

#[test]
fn full_clear_and_full_copies_transition_from_undefined_while_partials_preserve() {
    let base = [101, 55];
    assert_eq!(mip_extent(base, 0), [101, 55]);
    assert_eq!(mip_extent(base, 1), [50, 27]);

    // Full clear on layer 0 only -> single UNDEFINED range.
    let cleared = [box_area(0, [0, 1], [0, 32], [0, 32])];
    let full = full_overwrite_ranges(&[], base, Some((0, 0)));
    assert_eq!(
        away_ranges(&ranges(&cleared), &full),
        vec![(true, (0, [0, 1]))]
    );

    // Cleared layer 0 + partial copy on layer 1 -> split into UNDEFINED + preserved.
    let mixed = [
        box_area(0, [0, 1], [0, 32], [0, 32]),
        box_area(0, [1, 2], [4, 16], [4, 16]),
    ];
    let full_mixed = full_overwrite_ranges(&mixed[1..], base, Some((0, 0)));
    assert_eq!(
        away_ranges(&ranges(&mixed), &full_mixed),
        vec![(true, (0, [0, 1])), (false, (0, [1, 2]))]
    );

    // Full copy on middle layer 2 inside [0, 5) splits cleanly into false / true / false.
    let full_mid = full_overwrite_ranges(&[box_area(0, [2, 3], [0, 101], [0, 55])], base, None);
    assert_eq!(
        away_ranges(&[(0, [0, 5])], &full_mid),
        vec![
            (false, (0, [0, 2])),
            (true, (0, [2, 3])),
            (false, (0, [3, 5])),
        ]
    );

    // Odd mip level 1 full copy matches shifted extent [50, 27], while two disjoint partials
    // that together span [0, 50) stay conservative (false).
    let mip_full = box_area(1, [0, 3], [0, 50], [0, 27]);
    let two_halves = [
        box_area(1, [3, 4], [0, 25], [0, 27]),
        box_area(1, [3, 4], [25, 50], [0, 27]),
    ];
    let full_mip = full_overwrite_ranges(&[mip_full, two_halves[0], two_halves[1]], base, None);
    assert_eq!(
        away_ranges(&[(1, [0, 4])], &full_mip),
        vec![(true, (1, [0, 3])), (false, (1, [3, 4]))]
    );
}
