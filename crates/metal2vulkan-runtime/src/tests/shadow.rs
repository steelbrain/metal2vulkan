//! The copy form's planning (`crate::shadow`), on the host: what a draw that reads an attachment
//! copies into its image's shadow first.
//!
//! - A slot read at the fragment's own pixel reads the scissor a pixel wider each way, clamped
//!   into its level; an empty scissor reads nothing; any other slot reads every level and layer
//!   of its texture.
//! - The pass's first read copies everything it reads; a read the shadow holds copies nothing; a
//!   wider read copies only the band that is new where that is one area, else all of it.
//! - After a memory barrier, a read copies what it reads of what the draws before the barrier
//!   rendered after the shadow's copy there, the copy that is not the last included; a draw
//!   after the barrier leaves what it renders for the next one; a read inside what a copy since
//!   the barrier brought up to date copies nothing. Where a draw may have written the
//!   image other than as its attachment, the barrier leaves the shadow holding nothing.
//! - Past eight rendered areas, the one area bounding them stands for them; a level the draws do
//!   not render stays up to date.
//! - A draw's copies share no texel (one `vkCmdCopyImage`'s regions): where two would, the area
//!   bounding both stands for them.
//! - A frame recorded from a browser, windowed, copies what each barrier left out of date: its
//!   bytes, its reads whole and at the fragment's own pixel, each second read of a barrier's
//!   interval copying nothing.
//! - A held area that covers another drops it, and past eight the oldest goes.
//! - A copy's barriers move each subresource once, the rendered level and layer apart from the
//!   rest.
//! - A clear of the level and layer its pass cleared stands for the copy where every read that
//!   reaches it lies in it alone and inside the render area, and one does.
//! - A draw's copies come at the pass's first, after a barrier, or beyond what the shadow holds.
//! - The copies' bytes part by read and by moment, each summing to all of them.

use crate::shadow::{
    clears, own_pixel, parted, ranges, whole, Area, Copied, Held, Moment, Planned,
};

/// An area of level 0, layer 0.
fn rect(x: [u32; 2], y: [u32; 2]) -> Area {
    Area {
        level: 0,
        layers: [0, 1],
        x,
        y,
    }
}

/// The areas `held` copies first for a draw that reads `reads`, none at the fragment's own pixel.
fn plan(held: &mut Held, reads: &[Area]) -> Vec<Area> {
    let reads: Vec<(Area, bool)> = reads.iter().map(|&read| (read, false)).collect();
    held.plan(&reads)
        .into_iter()
        .map(|copy| copy.area)
        .collect()
}

/// A copy of a read not at the fragment's own pixel.
fn copy(area: Area, moment: Moment) -> Planned {
    Planned {
        area,
        own_pixel: false,
        moment,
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
    assert_eq!(plan(&mut held, &[read]), vec![read]);
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    // A read inside what the shadow holds copies nothing either.
    assert_eq!(
        plan(&mut held, &[rect([8, 16], [8, 16])]),
        Vec::<Area>::new()
    );
    // An empty read copies nothing.
    assert_eq!(
        plan(&mut held, &[rect([4, 4], [0, 64])]),
        Vec::<Area>::new()
    );
}

#[test]
fn a_wider_read_copies_only_its_new_band_where_that_is_one_area() {
    let mut held = Held::default();
    assert_eq!(
        plan(&mut held, &[rect([0, 64], [0, 32])]),
        vec![rect([0, 64], [0, 32])]
    );
    // Taller: the band below what is held.
    assert_eq!(
        plan(&mut held, &[rect([0, 64], [0, 48])]),
        vec![rect([0, 64], [32, 48])]
    );
    // Wider on one side, within the held rows: the band to the right.
    assert_eq!(
        plan(&mut held, &[rect([0, 80], [0, 48])]),
        vec![rect([64, 80], [0, 48])]
    );
    // What is new is two bands (an L): all of the read is copied.
    let corner = rect([0, 96], [0, 64]);
    assert_eq!(plan(&mut held, &[corner]), vec![corner]);
    assert_eq!(plan(&mut held, &[corner]), Vec::<Area>::new());
}

#[test]
fn a_read_of_another_level_or_layer_copies_all_of_it() {
    let mut held = Held::default();
    plan(&mut held, &[rect([0, 64], [0, 64])]);
    let other_level = Area {
        level: 1,
        ..rect([0, 32], [0, 32])
    };
    assert_eq!(plan(&mut held, &[other_level]), vec![other_level]);
    let other_layer = Area {
        layers: [1, 2],
        ..rect([0, 64], [0, 64])
    };
    assert_eq!(plan(&mut held, &[other_layer]), vec![other_layer]);
    // Layers held whole hold a read of one of them.
    let mut held = Held::default();
    let layers = Area {
        layers: [0, 6],
        ..rect([0, 16], [0, 16])
    };
    plan(&mut held, &[layers]);
    let one = Area {
        layers: [3, 4],
        ..rect([0, 16], [0, 16])
    };
    assert_eq!(plan(&mut held, &[one]), Vec::<Area>::new());
}

#[test]
fn after_a_memory_barrier_a_read_copies_what_the_draws_before_it_rendered() {
    let mut held = Held::default();
    let read = rect([0, 64], [0, 64]);
    assert_eq!(plan(&mut held, &[read]), vec![read]);
    // A barrier after no draw leaves what the shadow holds up to date.
    held.barrier();
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    // What a draw renders is out of date from the next barrier, not before it.
    let drawn = rect([8, 16], [4, 12]);
    held.drew(drawn);
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    held.barrier();
    assert_eq!(plan(&mut held, &[read]), vec![drawn]);
    // The copy brought it up to date.
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    // A read that reaches part of it copies that part alone, and the rest stays out of date.
    held.drew(drawn);
    held.barrier();
    assert_eq!(
        plan(&mut held, &[rect([12, 32], [0, 64])]),
        vec![rect([12, 16], [4, 12])]
    );
    assert_eq!(plan(&mut held, &[read]), vec![rect([8, 12], [4, 12])]);
    // A draw after the barrier leaves what it renders for the next one.
    held.drew(drawn);
    held.barrier();
    let later = rect([40, 48], [40, 48]);
    held.drew(later);
    assert_eq!(plan(&mut held, &[read]), vec![drawn]);
    held.barrier();
    assert_eq!(plan(&mut held, &[read]), vec![later]);
}

#[test]
fn a_barrier_leaves_out_of_date_what_was_rendered_after_each_copy_not_the_last_alone() {
    // The pass's first read copies A; a draw renders S inside it; a read of B, apart from A, is
    // the last copy; B's draw renders B. After a barrier, a read of A copies S: rendered after
    // A's copy, though before the last copy.
    let mut held = Held::default();
    let (a, s, b) = (
        rect([0, 5], [0, 5]),
        rect([1, 3], [1, 3]),
        rect([7, 13], [3, 8]),
    );
    assert_eq!(plan(&mut held, &[a]), vec![a]);
    held.drew(rect([0, 4], [0, 4]));
    held.drew(s);
    assert_eq!(plan(&mut held, &[b]), vec![b]);
    held.drew(rect([8, 12], [4, 8]));
    held.barrier();
    assert_eq!(plan(&mut held, &[a]), vec![rect([0, 4], [0, 4])]);
    // And a read of S alone, after another barrier with no draw, copies nothing more.
    held.barrier();
    assert_eq!(plan(&mut held, &[s]), Vec::<Area>::new());
    assert_eq!(plan(&mut held, &[b]), vec![rect([8, 12], [4, 8])]);
}

/// After a draw renders the whole level and a memory barrier, a read of part of it copies that
/// part, and a second read inside it, before the next barrier, copies nothing, a draw between
/// them notwithstanding: the copy brought that part up to date, though what is out of date, the
/// level less it, is no one area. A read of another part copies that part.
#[test]
fn after_a_barrier_a_read_inside_what_a_copy_brought_up_to_date_copies_nothing() {
    let mut held = Held::default();
    let level = rect([0, 64], [0, 64]);
    let (first, inside, other) = (
        rect([8, 24], [8, 24]),
        rect([10, 20], [10, 20]),
        rect([40, 56], [40, 56]),
    );
    assert_eq!(
        plan(&mut held, &[rect([0, 4], [0, 4])]),
        vec![rect([0, 4], [0, 4])]
    );
    held.drew(level);
    held.barrier();
    assert_eq!(plan(&mut held, &[first]), vec![first]);
    held.drew(inside);
    assert_eq!(plan(&mut held, &[first]), Vec::<Area>::new());
    assert_eq!(plan(&mut held, &[inside]), Vec::<Area>::new());
    assert_eq!(plan(&mut held, &[other]), vec![other]);
    assert_eq!(plan(&mut held, &[first, other]), Vec::<Area>::new());
}

#[test]
fn a_draw_that_may_write_the_image_leaves_the_shadow_holding_nothing_at_the_barrier() {
    let mut held = Held::default();
    let read = rect([0, 64], [0, 64]);
    assert_eq!(plan(&mut held, &[read]), vec![read]);
    held.drew(rect([0, 8], [0, 8]));
    held.written();
    // Not before the barrier.
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    held.barrier();
    assert_eq!(
        held.plan(&[(read, false)]),
        vec![copy(read, Moment::AfterBarrier)]
    );
    // It holds the read again; the barrier took the write with it.
    held.barrier();
    assert_eq!(plan(&mut held, &[read]), Vec::<Area>::new());
    // A shadow that held nothing: its next copy is still the pass's first.
    let mut held = Held::default();
    held.written();
    held.barrier();
    assert_eq!(
        held.plan(&[(read, false)]),
        vec![copy(read, Moment::FirstInPass)]
    );
}

#[test]
fn a_possible_write_outside_the_rendered_level_forgets_the_pyramid_until_the_pass_ends() {
    let mut held = Held::default();
    let levels = whole(0, 2, 0, 1, [32, 32]);
    assert_eq!(plan(&mut held, &levels), levels);
    held.pyramid = 1;
    held.drew(levels[1]);
    held.barrier();
    assert_eq!(held.pyramid, 1);
    assert_eq!(plan(&mut held, &levels), vec![levels[1]]);
    held.written();
    assert_eq!(held.pyramid, 0);
    held.barrier();
    assert_eq!(plan(&mut held, &levels), levels);
    assert_eq!(held.pyramid, 0);
}

#[test]
fn past_eight_rendered_areas_the_one_bounding_them_stands_for_them() {
    let mut held = Held::default();
    let level = rect([0, 64], [0, 64]);
    plan(&mut held, &[level]);
    for i in 0..9 {
        held.drew(rect([i * 4, i * 4 + 2], [0, 2]));
    }
    held.barrier();
    assert_eq!(plan(&mut held, &[level]), vec![rect([0, 34], [0, 2])]);
    // An area inside one already kept adds nothing; one over several takes their place.
    held.drew(rect([0, 8], [0, 8]));
    held.drew(rect([2, 4], [2, 4]));
    held.drew(rect([10, 12], [0, 2]));
    held.drew(rect([14, 16], [0, 2]));
    held.drew(rect([8, 16], [0, 4]));
    held.barrier();
    assert_eq!(
        plan(&mut held, &[level]),
        vec![rect([0, 8], [0, 8]), rect([8, 16], [0, 4])]
    );
}

#[test]
fn a_level_the_draws_do_not_render_stays_up_to_date() {
    let mut held = Held::default();
    let levels = whole(0, 2, 0, 1, [64, 64]);
    assert_eq!(plan(&mut held, &levels), levels);
    held.drew(rect([0, 8], [0, 8]));
    held.barrier();
    assert_eq!(plan(&mut held, &levels[1..]), Vec::<Area>::new());
    assert_eq!(plan(&mut held, &levels), vec![rect([0, 8], [0, 8])]);
}

/// A steady frame recorded from a browser, windowed, on a 2880 x 1620 target of 4-byte texels:
/// one pass, whose reading draws read twice after each memory barrier (the first copies, the
/// second reads what the first left), each under the scissor below, as (x, y, width, height). The
/// draws before the pass's first read render while the shadow holds nothing. Each reading draw
/// reads the whole level, or, where `own`, at the fragment's own pixel: its scissor a pixel wider
/// each way ([`own_pixel`]). The copies of each first read, and of each second.
fn recorded_frame(own: bool) -> (Vec<Vec<Planned>>, Vec<Vec<Planned>>) {
    let xywh = |x: u32, y: u32, width: u32, height: u32| rect([x, x + width], [y, y + height]);
    let level = xywh(0, 0, 2880, 1620);
    let read = |scissor: Area| match own {
        true => (own_pixel(0, 0, [2880, 1620], [scissor.x, scissor.y]), true),
        false => (level, false),
    };
    let mut held = Held::default();
    for drawn in [level, xywh(264, 182, 28, 28), xywh(503, 306, 1874, 1054)] {
        held.drew(drawn);
    }
    let scissors = [
        xywh(262, 180, 122, 32),
        xywh(310, 180, 76, 32),
        level,
        xywh(502, 306, 1876, 1054),
        xywh(240, 160, 2400, 64),
        xywh(502, 306, 1876, 1054),
        xywh(240, 160, 2400, 1200),
    ];
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for (at, &scissor) in scissors.iter().enumerate() {
        if at > 0 {
            held.barrier();
        }
        first.push(held.plan(&[read(scissor)]));
        held.drew(scissor);
        second.push(held.plan(&[read(scissor)]));
        held.drew(scissor);
    }
    (first, second)
}

/// Each copy's bytes, of 4-byte texels.
fn frame_bytes(copies: &[Vec<Planned>]) -> Vec<u64> {
    (copies.iter())
        .map(|each| each.iter().map(|c| c.area.texels() * 4).sum::<u64>())
        .collect()
}

/// The recorded frame ([`recorded_frame`]) read whole: the first copy is the pass's; each after a
/// barrier is what the reading draws before it rendered, and each second read copies nothing. The
/// form that forgot all at a barrier copied the whole level each time, 7 x 18,662,400 =
/// 130,636,800 bytes.
#[test]
fn a_recorded_frame_copies_what_each_barrier_left_out_of_date() {
    let (copies, second) = recorded_frame(false);
    assert_eq!(frame_bytes(&second), [0; 7], "the second reads");
    let level = rect([0, 2880], [0, 1620]);
    let mut want = vec![vec![copy(level, Moment::FirstInPass)]];
    want.extend(
        [
            rect([262, 384], [180, 212]),
            rect([310, 386], [180, 212]),
            level,
            rect([502, 2378], [306, 1360]),
            rect([240, 2640], [160, 224]),
            rect([502, 2378], [306, 1360]),
        ]
        .map(|s| vec![copy(s, Moment::AfterBarrier)]),
    );
    assert_eq!(copies, want);
    let bytes = frame_bytes(&copies);
    assert_eq!(
        bytes,
        [18_662_400, 15_616, 9_728, 18_662_400, 7_909_216, 614_400, 7_909_216]
    );
    assert_eq!(bytes.iter().sum::<u64>(), 53_782_976);
}

/// The recorded frame ([`recorded_frame`]) read at the fragment's own pixel, as its fragment
/// function reads it: the pass's first copy is the first scissor a pixel wider, and each after a
/// barrier what the read reaches of what the draws before it rendered, the third the whole level,
/// whose scissor it is. Each second read copies nothing, though the barrier before it left the
/// whole level out of date (draw 2 rendered it) and the first read refreshed only its part.
#[test]
fn a_recorded_frame_read_at_the_fragments_own_pixel_copies_each_read_once() {
    let (copies, second) = recorded_frame(true);
    assert_eq!(frame_bytes(&second), [0; 7], "the second reads");
    assert!(
        copies.iter().flatten().all(|c| c.own_pixel),
        "every copy at the fragment's own pixel: {copies:?}"
    );
    let bytes = frame_bytes(&copies);
    assert_eq!(
        bytes,
        [16_864, 9_872, 18_662_400, 7_932_672, 634_128, 7_932_672, 11_548_816]
    );
    assert_eq!(bytes.iter().sum::<u64>(), 46_737_424);
}

#[test]
fn reads_of_one_draw_copy_what_an_earlier_one_did_not() {
    let mut held = Held::default();
    let left = rect([0, 32], [0, 64]);
    let both = rect([0, 64], [0, 64]);
    assert_eq!(
        plan(&mut held, &[left, both]),
        vec![left, rect([32, 64], [0, 64])]
    );
    assert_eq!(plan(&mut held, &[left, both]), Vec::<Area>::new());
}

#[test]
fn reads_of_one_draw_copy_each_new_texel_once() {
    // One vkCmdCopyImage takes a draw's copies into a shadow, and no texel may be in two of its
    // destination regions (VUID-vkCmdCopyImage-pRegions-12484). The shadow holds the left of a
    // 16 x 8 level; the draw reads, at its own pixel under the right half's scissor, the right
    // a pixel wider, and, through another slot, the whole level. The texels new to the shadow
    // are the right past what it held, [9, 16) x [0, 8): each copied once.
    // The one copy serves a read through the other slot too, so it is not at the fragment's own
    // pixel alone.
    let mut held = Held::default();
    plan(&mut held, &[rect([0, 9], [0, 8])]);
    let planned = held.plan(&[
        (rect([7, 16], [0, 8]), true),
        (rect([0, 16], [0, 8]), false),
    ]);
    let copies: Vec<Area> = planned.iter().map(|copy| copy.area).collect();
    for (i, a) in copies.iter().enumerate() {
        for b in &copies[i + 1..] {
            assert!(
                a.meet(b).is_empty(),
                "two copies share a texel: {a:?} and {b:?} of {copies:?}"
            );
        }
    }
    let new = rect([9, 16], [0, 8]);
    assert_eq!(
        copies.iter().map(Area::texels).sum::<u64>(),
        new.texels(),
        "the new texels, each once: {copies:?}"
    );
    assert_eq!(planned, vec![copy(new, Moment::BeyondHeld)]);
    // What is out of date and what is new, where they would share a texel: the area bounding
    // both, after the barrier.
    held.drew(rect([12, 16], [0, 8]));
    held.barrier();
    let mut narrower = Held::default();
    plan(&mut narrower, &[rect([0, 14], [0, 8])]);
    narrower.drew(rect([10, 15], [0, 8]));
    narrower.barrier();
    assert_eq!(
        narrower.plan(&[(rect([0, 16], [0, 8]), true)]),
        vec![Planned {
            area: rect([10, 16], [0, 8]),
            own_pixel: true,
            moment: Moment::AfterBarrier,
        }]
    );
    // Apart, each its own, at its own moment.
    assert_eq!(
        held.plan(&[(rect([0, 24], [0, 8]), false)]),
        vec![
            copy(rect([16, 24], [0, 8]), Moment::BeyondHeld),
            copy(rect([12, 16], [0, 8]), Moment::AfterBarrier),
        ]
    );
}

#[test]
fn a_covering_area_drops_what_it_covers_and_past_eight_the_oldest_goes() {
    let mut held = Held::default();
    let strips: Vec<Area> = (0..9).map(|i| rect([i * 8, i * 8 + 8], [0, 8])).collect();
    for strip in &strips {
        assert_eq!(plan(&mut held, &[*strip]), vec![*strip]);
    }
    // The first strip went past eight: read again, it is copied again.
    assert_eq!(plan(&mut held, &[strips[0]]), vec![strips[0]]);
    // The last ones are still held.
    assert_eq!(plan(&mut held, &[strips[8]]), Vec::<Area>::new());
    // One area over every strip copies what the held strip at its end leaves of it, one area,
    // then drops them all and holds it.
    let all = rect([0, 72], [0, 8]);
    assert_eq!(plan(&mut held, &[all]), vec![rect([0, 64], [0, 8])]);
    for strip in &strips {
        assert_eq!(plan(&mut held, &[*strip]), Vec::<Area>::new());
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
    let wider = rect([0, 16], [0, 8]);
    let mut held = Held::default();
    // A barrier over a shadow that holds nothing leaves the next copy the pass's first.
    held.barrier();
    assert_eq!(
        held.plan(&[(read, false)]),
        vec![copy(read, Moment::FirstInPass)]
    );
    assert_eq!(
        held.plan(&[(wider, false)]),
        vec![copy(rect([8, 16], [0, 8]), Moment::BeyondHeld)]
    );
    // A barrier after a draw that may have written the image left it holding nothing, and a
    // second barrier before a copy keeps the copy after a barrier.
    held.written();
    held.barrier();
    held.barrier();
    assert_eq!(
        held.plan(&[(read, false)]),
        vec![copy(read, Moment::AfterBarrier)]
    );
    assert_eq!(
        held.plan(&[(wider, false)]),
        vec![copy(rect([8, 16], [0, 8]), Moment::BeyondHeld)]
    );
}

#[test]
fn the_copies_bytes_part_by_read_and_by_moment() {
    let mut copied = Copied::default();
    copied.add(24, true, Moment::FirstInPass);
    copied.add(128, false, Moment::BeyondHeld);
    copied.add(128, false, Moment::AfterBarrier);
    assert_eq!(
        copied,
        Copied {
            own_pixel: 24,
            whole_texture: 256,
            first_in_pass: 24,
            after_barrier: 128,
            beyond_held: 128,
        }
    );
    assert_eq!(copied.bytes(), 280);
}
