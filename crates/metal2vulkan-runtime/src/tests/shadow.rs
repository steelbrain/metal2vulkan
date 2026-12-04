//! The copy form's planning (`crate::shadow`), on the host: what a draw that reads an attachment
//! copies into its image's shadow first.
//!
//! - A slot read at the fragment's own pixel reads the scissor a pixel wider each way, clamped
//!   into its level; an empty scissor reads nothing; any other slot reads every level and layer
//!   of its texture.
//! - The pass's first read copies everything it reads; a read the shadow holds copies nothing; a
//!   wider read copies only the band that is new where that is one area, else all of it; after a
//!   memory barrier after draws, the same read copies again.
//! - A held area that covers another drops it, and past eight the oldest goes.
//! - A copy's barriers move each subresource once, the rendered level and layer apart from the
//!   rest.
//! - A clear of the level and layer its pass cleared stands for the copy where every read that
//!   reaches it lies in it alone and inside the render area, and one does.
//! - A draw's copies come at the pass's first, after a barrier, or beyond what the shadow holds.
//! - After a barrier, the narrower form copies what of a copy lies in the rectangle bounding the
//!   scissors of the draws since the shadow began to hold what it held, in the rendered level and
//!   layer, and what of it the shadow did not hold; all of it after a draw that may write memory.
//! - The copies' bytes part by read and by moment, each summing to all of them.

use crate::shadow::{clears, own_pixel, parted, ranges, whole, Area, Copied, Held, Moment};

/// An area of level 0, layer 0.
fn rect(x: [u32; 2], y: [u32; 2]) -> Area {
    Area {
        level: 0,
        layers: [0, 1],
        x,
        y,
    }
}

#[test]
fn an_own_pixel_read_is_the_scissor_a_pixel_wider_clamped_into_its_level() {
    // Inside the level: a pixel wider each way.
    assert_eq!(
        own_pixel(0, 0, [64, 64], [[8, 16], [4, 12]]),
        rect([7, 17], [3, 13])
    );
    // At the level's edges: clamped.
    assert_eq!(
        own_pixel(0, 0, [64, 64], [[0, 64], [0, 64]]),
        rect([0, 64], [0, 64])
    );
    // A level smaller than the scissor: the clamped coordinate reads its last texel.
    assert_eq!(
        own_pixel(2, 3, [16, 16], [[20, 40], [0, 8]]),
        Area {
            level: 2,
            layers: [3, 4],
            x: [15, 16],
            y: [0, 9],
        }
    );
    // An empty scissor draws no fragment, and reads nothing.
    assert!(own_pixel(0, 0, [64, 64], [[8, 8], [0, 64]]).is_empty());
    assert!(own_pixel(0, 0, [64, 64], [[0, 64], [9, 3]]).is_empty());
}

#[test]
fn any_other_read_is_every_level_and_layer_of_its_texture() {
    assert_eq!(
        whole(1, 2, 6, 6, [100, 30]),
        vec![
            Area {
                level: 1,
                layers: [6, 12],
                x: [0, 50],
                y: [0, 15],
            },
            Area {
                level: 2,
                layers: [6, 12],
                x: [0, 25],
                y: [0, 7],
            },
        ]
    );
    // A level of one texel on an axis stays one texel.
    assert_eq!(
        whole(3, 1, 0, 1, [8, 2]),
        vec![Area {
            level: 3,
            layers: [0, 1],
            x: [0, 1],
            y: [0, 1],
        }]
    );
}

#[test]
fn the_first_read_copies_it_and_a_held_read_copies_nothing() {
    let mut held = Held::default();
    let read = rect([0, 64], [0, 64]);
    assert_eq!(held.plan(&[read]), vec![read]);
    assert_eq!(held.plan(&[read]), Vec::<Area>::new());
    // A read inside what the shadow holds copies nothing either.
    assert_eq!(held.plan(&[rect([8, 16], [8, 16])]), Vec::<Area>::new());
    // An empty read copies nothing.
    assert_eq!(held.plan(&[rect([4, 4], [0, 64])]), Vec::<Area>::new());
}

#[test]
fn a_wider_read_copies_only_its_new_band_where_that_is_one_area() {
    let mut held = Held::default();
    assert_eq!(
        held.plan(&[rect([0, 64], [0, 32])]),
        vec![rect([0, 64], [0, 32])]
    );
    // Taller: the band below what is held.
    assert_eq!(
        held.plan(&[rect([0, 64], [0, 48])]),
        vec![rect([0, 64], [32, 48])]
    );
    // Wider on one side, within the held rows: the band to the right.
    assert_eq!(
        held.plan(&[rect([0, 80], [0, 48])]),
        vec![rect([64, 80], [0, 48])]
    );
    // What is new is two bands (an L): all of the read is copied.
    let corner = rect([0, 96], [0, 64]);
    assert_eq!(held.plan(&[corner]), vec![corner]);
    assert_eq!(held.plan(&[corner]), Vec::<Area>::new());
}

#[test]
fn a_read_of_another_level_or_layer_copies_all_of_it() {
    let mut held = Held::default();
    held.plan(&[rect([0, 64], [0, 64])]);
    let other_level = Area {
        level: 1,
        ..rect([0, 32], [0, 32])
    };
    assert_eq!(held.plan(&[other_level]), vec![other_level]);
    let other_layer = Area {
        layers: [1, 2],
        ..rect([0, 64], [0, 64])
    };
    assert_eq!(held.plan(&[other_layer]), vec![other_layer]);
    // Layers held whole hold a read of one of them.
    let mut held = Held::default();
    let layers = Area {
        layers: [0, 6],
        ..rect([0, 16], [0, 16])
    };
    held.plan(&[layers]);
    let one = Area {
        layers: [3, 4],
        ..rect([0, 16], [0, 16])
    };
    assert_eq!(held.plan(&[one]), Vec::<Area>::new());
}

#[test]
fn after_a_memory_barrier_the_same_read_copies_again() {
    let mut held = Held::default();
    let read = rect([7, 17], [3, 13]);
    assert_eq!(held.plan(&[read]), vec![read]);
    held.clear();
    assert_eq!(held.plan(&[read]), vec![read]);
}

#[test]
fn reads_of_one_draw_copy_what_an_earlier_one_did_not() {
    let mut held = Held::default();
    let left = rect([0, 32], [0, 64]);
    let both = rect([0, 64], [0, 64]);
    assert_eq!(
        held.plan(&[left, both]),
        vec![left, rect([32, 64], [0, 64])]
    );
    assert_eq!(held.plan(&[left, both]), Vec::<Area>::new());
}

#[test]
fn a_covering_area_drops_what_it_covers_and_past_eight_the_oldest_goes() {
    let mut held = Held::default();
    let strips: Vec<Area> = (0..9).map(|i| rect([i * 8, i * 8 + 8], [0, 8])).collect();
    for strip in &strips {
        assert_eq!(held.plan(&[*strip]), vec![*strip]);
    }
    // The first strip went past eight: read again, it is copied again.
    assert_eq!(held.plan(&[strips[0]]), vec![strips[0]]);
    // The last ones are still held.
    assert_eq!(held.plan(&[strips[8]]), Vec::<Area>::new());
    // One area over every strip copies what the held strip at its end leaves of it, one area,
    // then drops them all and holds it.
    let all = rect([0, 72], [0, 8]);
    assert_eq!(held.plan(&[all]), vec![rect([0, 64], [0, 8])]);
    for strip in &strips {
        assert_eq!(held.plan(&[*strip]), Vec::<Area>::new());
    }
}

#[test]
fn a_copys_barriers_move_each_subresource_once_the_rendered_one_apart() {
    let at = |level, layers| Area {
        level,
        layers,
        x: [0, 4],
        y: [0, 4],
    };
    let joined = ranges(&[at(0, [0, 2]), at(1, [0, 1]), at(0, [1, 4]), at(0, [6, 7])]);
    assert_eq!(joined, vec![(0, [0, 4]), (0, [6, 7]), (1, [0, 1])]);
    // Adjacent ranges of one level join; an empty area moves nothing.
    assert_eq!(
        ranges(&[at(2, [0, 1]), at(2, [1, 2]), at(3, [5, 5])]),
        vec![(2, [0, 2])]
    );
    // The rendered level and layer is parted from the rest, which is at home.
    assert_eq!(
        parted(&joined, (0, 2)),
        (
            true,
            vec![(0, [0, 2]), (0, [3, 4]), (0, [6, 7]), (1, [0, 1])]
        )
    );
    assert_eq!(parted(&[(0, [2, 3])], (0, 2)), (true, Vec::new()));
    assert_eq!(parted(&joined, (1, 1)), (false, joined.clone()));
}

#[test]
fn a_clear_stands_for_the_copy_of_reads_of_the_cleared_level_and_layer_inside_the_render_area() {
    let rendered = (0, 0);
    // Reads of the rendered level and layer inside the render area: a clear.
    assert!(clears(&[rect([0, 64], [0, 64])], rendered, [64, 64]));
    assert!(clears(&[rect([7, 17], [3, 13])], rendered, [32, 32]));
    // A read past the render area reads texels the pass did not clear.
    assert!(!clears(&[rect([0, 33], [0, 8])], rendered, [32, 32]));
    assert!(!clears(&[rect([0, 8], [0, 33])], rendered, [32, 32]));
    // No read of the rendered level and layer: nothing to clear.
    let other_level = Area {
        level: 1,
        ..rect([0, 32], [0, 32])
    };
    assert!(!clears(&[other_level], rendered, [64, 64]));
    assert!(!clears(&[rect([4, 4], [0, 64])], rendered, [64, 64]));
    // Beside a read of another level, which is copied, the rendered one's is still a clear.
    assert!(clears(
        &[other_level, rect([0, 64], [0, 64])],
        rendered,
        [64, 64]
    ));
    // A read of the rendered layer among others reaches layers the pass did not clear.
    let layers = Area {
        layers: [0, 6],
        ..rect([0, 16], [0, 16])
    };
    assert!(!clears(&[layers], rendered, [16, 16]));
    assert!(!clears(
        &[layers, rect([0, 16], [0, 16])],
        rendered,
        [16, 16]
    ));
    // Another layer of the level: the rendered layer 3 alone.
    let third = Area {
        layers: [3, 4],
        ..rect([0, 16], [0, 16])
    };
    assert!(clears(&[third], (0, 3), [16, 16]));
    assert!(!clears(&[third], rendered, [16, 16]));
}

#[test]
fn an_area_reaches_the_levels_and_layers_it_holds_a_texel_of() {
    let layers = Area {
        level: 2,
        layers: [1, 4],
        x: [0, 4],
        y: [0, 4],
    };
    assert!(layers.reaches((2, 1)) && layers.reaches((2, 3)));
    assert!(!layers.reaches((2, 4)) && !layers.reaches((2, 0)) && !layers.reaches((1, 1)));
    let empty = Area {
        x: [4, 4],
        ..layers
    };
    assert!(!empty.reaches((2, 1)));
}

#[test]
fn a_copy_comes_at_the_pass_first_after_a_barrier_or_beyond_what_is_held() {
    let read = rect([0, 8], [0, 8]);
    let mut held = Held::default();
    assert_eq!(held.moment(), Moment::FirstInPass);
    // A barrier over a shadow that holds nothing leaves the next copy the pass's first.
    held.clear();
    assert_eq!(held.moment(), Moment::FirstInPass);
    held.plan(&[read]);
    held.began();
    assert_eq!(held.moment(), Moment::BeyondHeld);
    held.clear();
    assert_eq!(held.moment(), Moment::AfterBarrier);
    // A second barrier before a copy keeps it after a barrier.
    held.clear();
    assert_eq!(held.moment(), Moment::AfterBarrier);
    held.plan(&[read]);
    held.began();
    assert_eq!(held.moment(), Moment::BeyondHeld);
}

#[test]
fn after_a_barrier_the_narrower_form_copies_what_the_draws_rendered_and_what_was_not_held() {
    let level = rect([0, 16], [0, 8]);
    // The whole level held, then draws under two small scissors and a barrier: the rectangle
    // bounding them, 10 × 6.
    let mut held = Held::default();
    held.plan(&[level]);
    held.began();
    held.drew([[2, 6], [1, 3]], false);
    held.drew([[10, 12], [5, 7]], false);
    // An empty scissor renders nothing.
    held.drew([[3, 3], [0, 8]], false);
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 60);
    // Part of the level: what of it lies in the rectangle.
    assert_eq!(held.narrowed(&rect([0, 4], [0, 8]), (0, 0)), 12);
    // Where the attachment renders another level or layer, the draws wrote none of this one.
    assert_eq!(held.narrowed(&level, (1, 0)), 0);
    assert_eq!(held.narrowed(&level, (0, 1)), 0);
    // A second barrier before a copy, after another draw, widens the rectangle.
    held.drew([[0, 1], [0, 1]], false);
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 12 * 7);

    // Held at the fragment's own pixel alone, `[1, 7) × [0, 4)`, rendered `[2, 6) × [1, 3)`: of a
    // whole read, what was held outside the rectangle is kept, 24 - 8 texels.
    let mut held = Held::default();
    held.plan(&[own_pixel(0, 0, [16, 8], [[2, 6], [1, 3]])]);
    held.began();
    held.drew([[2, 6], [1, 3]], false);
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 128 - 16);

    // Held areas that overlap keep their shared texels once: `[0, 12) × [0, 8)` held, as two
    // areas that share `[4, 8)`, no draw since.
    let mut held = Held::default();
    held.plan(&[rect([0, 8], [0, 8]), rect([4, 12], [0, 8])]);
    held.began();
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 128 - 96);

    // A draw that may write memory may write the image other than as its attachment: all of it.
    let mut held = Held::default();
    held.plan(&[level]);
    held.began();
    held.drew([[0, 1], [0, 1]], true);
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 128);
    // The shadow's next copy begins the count again.
    held.plan(&[level]);
    held.began();
    held.clear();
    assert_eq!(held.narrowed(&level, (0, 0)), 0);
}

#[test]
fn the_copies_bytes_part_by_read_and_by_moment() {
    let mut copied = Copied::default();
    copied.add(24, true, Moment::FirstInPass, 0);
    copied.add(128, false, Moment::BeyondHeld, 0);
    copied.add(128, false, Moment::AfterBarrier, 60);
    assert_eq!(
        copied,
        Copied {
            own_pixel: 24,
            whole_texture: 256,
            first_in_pass: 24,
            after_barrier: 128,
            beyond_held: 128,
            narrowed: 60,
        }
    );
    assert_eq!(copied.bytes(), 280);
}
