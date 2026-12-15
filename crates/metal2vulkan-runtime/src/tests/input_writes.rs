// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
use super::InPlace;
use crate::pass::MAX_COLOR_ATTACHMENTS;

#[test]
fn in_place_reads_keep_each_metal_colour_and_the_texture_slots() {
    for mask in 0..1u32 << MAX_COLOR_ATTACHMENTS {
        let mut reads = InPlace::default();
        for color in (0..MAX_COLOR_ATTACHMENTS as u32).rev() {
            if mask & (1 << color) != 0 {
                reads.read_color(color);
            }
        }
        assert_eq!(reads.reads(), mask != 0);
        for color in 0..MAX_COLOR_ATTACHMENTS as u32 {
            assert_eq!(reads.reads_color(color), mask & (1 << color) != 0);
        }
        assert!(!reads.reads_color(MAX_COLOR_ATTACHMENTS as u32));
        assert!(!reads.reads_color(u32::MAX));
    }
    let mut reads = InPlace::default();
    reads.slots.push((4, 1));
    assert!(reads.reads());
    assert!(!reads.reads_color(1));
}
