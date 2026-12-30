//! What the barrier after a render pass names (`crate::unordered`).
//!
//! The images alone that a pass rendered into or resolved into where nothing else reaches their
//! memory; every write of memory after any other: a draw that wrote memory, a target placed in a
//! heap or in place over a buffer. Read off the barrier commands the device's table saw
//! (`crate::tests::layouts`). And between two commands with nothing unordered, none: a run of
//! copies records one barrier between two.
//!
//! Every function that records a write outside a pass's rendering is a row of a table that says how
//! the next barrier learns of it, held against the sources, so a new one cannot be left out; so is
//! every function that ends a pass's rendering. Each kind whose write no barrier of its own closes
//! is held where it is made too (`CommandBuffer::orders_memory`): visibility results here, a
//! resolve into a buffer's bytes in `resolve`, a surface's planes in `linear_planes` and
//! `ycbcr_render`, an execution in `indirect`.
//!
//! The values each order needs are read back on every device: a fresh target read by the next
//! pass's vertex function, at its first draw and at a later one; a target's bytes read through the
//! buffer it lies over; a buffer that a fragment function wrote, as the next pass's indices; a
//! target placed in a heap whose bytes a buffer then writes, and the reverse; a pass's visibility
//! results, which a blit copies.
//!
//! A copy into an image, which ends on a barrier of its own, names its images alone too where
//! nothing else reaches the written one's memory, and all memory where a heap's resources or a
//! buffer's readers may.

use crate::render_encoder::{InlineBarriers, INLINE_BARRIERS};
use crate::unordered::{Unordered, IMAGE_WRITES};
use ash::vk;
use ash::vk::Handle;

/// Level `level` of layers `first..first + count`, the colour aspect.
fn range(level: u32, first: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: level,
        level_count: 1,
        base_array_layer: first,
        layer_count: count,
    }
}

/// `range` of the depth aspect.
fn depths(range: vk::ImageSubresourceRange) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        ..range
    }
}

/// A barrier's image, the layout it leaves it in and the writes it waits for, as words.
fn seen(image: vk::Image, to: vk::ImageLayout, writes: vk::AccessFlags2) -> (u64, i32, u64) {
    (image.as_raw(), to.as_raw(), writes.as_raw())
}

/// What `fill` pushes onto a new list, where it answers that the list is enough.
fn list(fill: impl FnOnce(&mut InlineBarriers) -> bool) -> Option<InlineBarriers> {
    let mut list = InlineBarriers::new();
    fill(&mut list).then_some(list)
}

/// A rendering that writes nothing loads a level and slice beside the writes of the others, and
/// behind a barrier those of its own.
#[test]
fn a_load_waits_for_the_writes_of_its_own_level_and_slice() {
    let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
    let mut unordered = Unordered::default();
    assert!(unordered.may_load(a, &range(0, 0, 1)), "nothing written");
    unordered.image(a, range(0, 1, 2), 1);
    unordered.image(a, range(1, 0, 3), 1);
    assert!(unordered.may_load(a, &range(0, 0, 1)), "another slice");
    assert!(unordered.may_load(b, &range(0, 1, 1)), "another image");
    assert!(
        !unordered.may_load(a, &range(0, 2, 1)),
        "one of the slices written"
    );
    assert!(!unordered.may_load(a, &range(1, 0, 1)), "its level");
    let mut named = InlineBarriers::new();
    assert!(unordered.fragment_barriers(&[], &mut named));
    assert!(
        unordered.may_load(a, &range(1, 0, 1)),
        "ordered before the fragment stages"
    );
    unordered.memory();
    assert!(!unordered.may_load(a, &range(0, 0, 1)), "memory written");
    unordered.clear();
    assert!(unordered.may_load(a, &range(0, 0, 1)), "all ordered");
}

/// What the next barrier names, by what was written and what moves.
#[test]
fn a_barrier_names_the_images_written_or_every_write() {
    let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
    let general = vk::ImageLayout::GENERAL;
    let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let color = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    let move_of = |image, range, to| crate::pass::layout_barrier(image, range, general, to);
    let named = |unordered: &Unordered, moves: &[_]| {
        list(|list| unordered.barriers(moves, list)).map(|barriers| {
            (barriers.as_slice().iter())
                .map(|m| seen(m.image, m.new_layout, m.src_access_mask))
                .collect::<Vec<_>>()
        })
    };
    let mut unordered = Unordered::default();
    assert_eq!(named(&unordered, &[]), Some(vec![]), "nothing written");
    let still = [move_of(b, range(0, 0, 1), general)];
    assert_eq!(named(&unordered, &still), Some(vec![]), "nothing moves");
    let away = [move_of(b, range(0, 0, 1), sampled)];
    let moved = seen(b, sampled, color);
    assert_eq!(named(&unordered, &away), Some(vec![moved]), "a move alone");
    unordered.image(a, range(1, 0, 2), 1);
    unordered.image(a, range(1, 1, 1), 1);
    let written = seen(a, general, color);
    assert_eq!(named(&unordered, &[]), Some(vec![written]), "one image");
    assert_eq!(
        named(&unordered, &away),
        Some(vec![written, moved]),
        "an image written, another moved"
    );
    let whole = [move_of(a, range(1, 0, 2), sampled)];
    assert_eq!(
        named(&unordered, &whole),
        Some(vec![seen(a, sampled, color)]),
        "the image written moved whole"
    );
    let part = [move_of(a, range(1, 0, 1), sampled)];
    assert_eq!(named(&unordered, &part), None, "a part of it moved");
    unordered.memory();
    assert_eq!(named(&unordered, &[]), None, "memory written");
    unordered.clear();
    assert_eq!(named(&unordered, &[]), Some(vec![]), "all ordered");
    for image in 0..=INLINE_BARRIERS as u64 {
        assert!(!unordered.is_memory(), "{image} images held");
        unordered.image(vk::Image::from_raw(image + 1), range(0, 0, 1), 1);
    }
    assert!(unordered.is_memory(), "more images than it holds");
}

/// What may be written in turn through two textures over the same bytes waits for a barrier of every
/// write of memory: none of images or of the fragment stages alone takes its place.
#[test]
fn a_turn_stands_until_every_write_of_memory_is_ordered() {
    let mut unordered = Unordered::default();
    unordered.memory();
    assert!(!unordered.turned(), "a write that is no turn's");
    unordered.turn();
    let mut named = InlineBarriers::new();
    assert!(!unordered.barriers(&[], &mut named), "images named alone");
    assert!(!unordered.fragment_barriers(&[], &mut named));
    assert!(unordered.turned() && unordered.is_memory(), "none recorded");
    unordered.clear();
    assert!(!unordered.turned() && !unordered.is_memory(), "all ordered");
    unordered.turn();
    unordered.begin();
    assert!(!unordered.turned(), "behind the end of a command buffer");
}

/// Of a depth or stencil image the level after the last one written is named with it, by a barrier
/// that moves nothing, and a write of the last of several levels is ordered as one of memory
/// (`crate::unordered`). What was written is kept to the level: a load of the next one waits for
/// nothing. A colour's barrier names what was written alone, whichever level that is.
#[test]
fn a_barrier_names_the_level_after_the_one_written() {
    let a = vk::Image::from_raw(1);
    let (general, sampled) = (
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let range = |level, first, count| depths(range(level, first, count));
    let move_of = |range, to| crate::pass::layout_barrier(a, range, general, to);
    let seen = |list: InlineBarriers| {
        (list.as_slice().iter())
            .map(|m| {
                let r = m.subresource_range;
                let writes = m.src_access_mask.intersects(IMAGE_WRITES);
                assert!(writes, "a barrier names no write");
                let moves = m.old_layout != m.new_layout;
                ([r.base_mip_level, r.level_count, r.base_array_layer], moves)
            })
            .collect::<Vec<_>>()
    };
    let named =
        |unordered: &Unordered, moves: &[_]| list(|list| unordered.barriers(moves, list)).map(seen);
    let wrote = |level, levels| {
        let mut unordered = Unordered::default();
        unordered.image(a, range(level, 2, 1), levels);
        unordered
    };
    let unordered = wrote(1, 4);
    assert_eq!(named(&unordered, &[]), Some(vec![([1, 2, 2], false)]));
    assert!(unordered.may_load(a, &range(2, 2, 1)), "the next level");
    assert!(!unordered.may_load(a, &range(1, 2, 1)), "the one written");
    assert_eq!(
        named(&unordered, &[move_of(range(1, 2, 1), sampled)]),
        Some(vec![([1, 1, 2], true), ([2, 1, 2], false)]),
        "one that moves keeps to its level"
    );
    let both = [
        move_of(range(1, 2, 1), sampled),
        move_of(range(2, 2, 1), sampled),
    ];
    assert_eq!(named(&unordered, &both), None, "the next one moves too");
    let still = [
        move_of(range(1, 2, 1), general),
        move_of(range(2, 2, 1), sampled),
    ];
    assert_eq!(named(&unordered, &still), None, "it alone moves");
    let mut whole = range(0, 0, 3);
    whole.level_count = 4;
    assert_eq!(
        named(&unordered, &[move_of(whole, sampled)]),
        Some(vec![([0, 4, 0], true)]),
        "every level moves"
    );
    assert_eq!(named(&wrote(3, 4), &[]), None, "the last level");
    assert!(!wrote(3, 4).is_memory(), "but known for what it is");
    assert_eq!(
        named(&wrote(0, 1), &[]),
        Some(vec![([0, 1, 2], false)]),
        "an image of one level"
    );
    for level in [1, 3] {
        let mut unordered = Unordered::default();
        unordered.image(a, super::pass_barriers::range(level, 2, 1), 4);
        let own = Some(vec![([level, 1, 2], false)]);
        assert_eq!(named(&unordered, &[]), own, "a colour's level {level}");
        let first = list(|list| unordered.fragment_barriers(&[], list));
        assert_eq!(first.map(seen), own, "before a rendering");
        assert_eq!(named(&unordered, &[]), own, "and behind that one");
    }
    // Before a rendering the same, and behind that one every stage waits for the same two levels.
    let mut unordered = wrote(1, 4);
    let first = list(|list| unordered.fragment_barriers(&[], list));
    assert_eq!(first.map(seen), Some(vec![([1, 2, 2], false)]));
    assert_eq!(named(&unordered, &[]), Some(vec![([1, 2, 2], false)]));
    let mut last = wrote(3, 4);
    assert!(list(|list| last.fragment_barriers(&[], list)).is_none());
    assert!(
        last.beside() && !last.waits(),
        "it changes nothing where a barrier of every stage goes in its place"
    );
}

/// The barriers after copies: of depths the level after the last one written of each image that
/// was, and not of one read, and whether all memory goes beside them; of colours what was written
/// alone, as after an upload of a whole mipmapped texture. They are made anew only where a depth of
/// several levels was written: else the caller's own go to Vulkan.
#[test]
fn copies_name_the_level_after_the_last_one_they_wrote() {
    let general = vk::ImageLayout::GENERAL;
    let barrier = |image, level, access| {
        crate::pass::layout_barrier(
            vk::Image::from_raw(image),
            depths(range(level, 0, 1)),
            general,
            general,
        )
        .src_access_mask(access)
    };
    let (read, write) = (vk::AccessFlags2::NONE, vk::AccessFlags2::TRANSFER_WRITE);
    let named = |back: &[_], levels: u32| {
        let mut anew = None;
        let (named, enough) = crate::blit::written(back, |_| levels, &mut anew);
        let counts = (named.iter())
            .map(|b| b.subresource_range.level_count)
            .collect::<Vec<_>>();
        (counts, enough, anew.is_some())
    };
    let copy = [barrier(1, 1, read), barrier(2, 1, write)];
    assert_eq!(named(&copy, 3), (vec![1, 2], true, true));
    let last = (vec![1, 1], false, true);
    assert_eq!(named(&copy, 2), last, "the last level");
    let same = |levels| (vec![1; levels], true, false);
    assert_eq!(named(&copy, 1), same(2), "of one level");
    // Within one image the level read may be the next one.
    let within = [barrier(1, 1, read), barrier(1, 0, write)];
    assert_eq!(named(&within, 3), (vec![1, 2], true, true));
    assert_eq!(named(&copy[..1], 2), same(1), "nothing written");
    assert_eq!(named(&[], 1), same(0), "a copy between buffers");
    let upload = [0, 1, 2, 3].map(|level| {
        let of = |b: vk::ImageMemoryBarrier2<'static>| b.subresource_range(range(level, 0, 1));
        of(barrier(1, level, write))
    });
    assert_eq!(named(&upload, 4), same(4), "a colour's levels");
}

/// Before a rendering the fragment stages alone wait: what that barrier names waits from there for
/// a barrier of every stage, which names it once more, and the next one before a rendering does
/// not. Behind commands all ordered already, an image that barrier moves gives a stage before the
/// fragments something to wait for only where one may read it in its new layout, which is not the
/// general one of an input attachment.
#[test]
fn a_barrier_before_a_rendering_leaves_its_images_waiting() {
    type S = vk::PipelineStageFlags2;
    let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
    let general = vk::ImageLayout::GENERAL;
    let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let named = |barriers: Option<InlineBarriers>| {
        barriers.map(|barriers| {
            (barriers.as_slice().iter())
                .map(|m| {
                    let fragments = !(m.dst_stage_mask).intersects(
                        S::ALL_COMMANDS | S::VERTEX_SHADER | S::COMPUTE_SHADER | S::TRANSFER,
                    );
                    (m.image.as_raw(), m.new_layout.as_raw(), fragments)
                })
                .collect::<Vec<_>>()
        })
    };
    let (at_home, away) = (general.as_raw(), sampled.as_raw());
    let mut unordered = Unordered::default();
    assert_eq!(
        named(list(|list| unordered.fragment_barriers(&[], list))),
        Some(vec![])
    );
    assert!(!unordered.waits(), "nothing written");
    let undefined = vk::ImageLayout::UNDEFINED;
    let attachment = vk::ImageLayout::ATTACHMENT_OPTIMAL;
    let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
    let still = vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
    for (from, to, waits) in [
        (sampled, attachment, false),
        (undefined, attachment, false),
        (undefined, general, false),
        (sampled, looped, true),
        (attachment, looped, true),
        (sampled, general, false),
        (attachment, still, true),
    ] {
        let mut unordered = Unordered::default();
        let own = [crate::pass::layout_barrier(a, range(0, 0, 1), from, to)];
        let what = format!("from layout {} to {}", from.as_raw(), to.as_raw());
        assert_eq!(
            named(list(|list| unordered.fragment_barriers(&own, list))),
            Some(vec![(1, to.as_raw(), true)]),
            "{what}"
        );
        assert_eq!(unordered.waits(), waits, "{what}");
    }
    unordered.image(a, range(0, 0, 1), 1);
    assert_eq!(
        named(list(|list| unordered.fragment_barriers(&[], list))),
        Some(vec![(1, at_home, true)])
    );
    assert!(unordered.waits(), "one image");
    assert_eq!(
        named(list(|list| unordered.fragment_barriers(&[], list))),
        Some(vec![])
    );
    let moved = [crate::pass::layout_barrier(
        b,
        range(0, 0, 1),
        general,
        sampled,
    )];
    assert_eq!(
        named(list(|list| unordered.fragment_barriers(&moved, list))),
        Some(vec![(2, away, true)]),
        "a move"
    );
    unordered.image(a, range(0, 0, 1), 1);
    assert_eq!(
        named(list(|list| unordered.barriers(&[], list))),
        Some(vec![(1, at_home, false), (2, at_home, false)]),
        "every stage: each image once"
    );
    unordered.clear();
    assert!(!unordered.waits(), "all ordered");
    for image in 1..=INLINE_BARRIERS as u64 {
        unordered.image(vk::Image::from_raw(image), range(0, 0, 1), 1);
        assert!(
            list(|list| unordered.fragment_barriers(&[], list)).is_some(),
            "{image} wait"
        );
    }
    unordered.image(vk::Image::from_raw(99), range(0, 0, 1), 1);
    assert!(
        list(|list| unordered.fragment_barriers(&[], list)).is_none(),
        "no more wait"
    );
    let all = named(list(|list| unordered.barriers(&[], list))).expect("images alone");
    assert_eq!(all.len(), INLINE_BARRIERS + 1);
    unordered.memory();
    assert!(
        list(|list| unordered.fragment_barriers(&[], list)).is_none(),
        "memory written"
    );
}

/// Which renderings may run beside the earlier ones: those whose attachments no such one wrote or
/// read since the last barrier. What the pass being encoded reads counts for the passes after it,
/// also behind a barrier in its middle; what it cannot name, or more than is held, for every image.
#[test]
fn a_rendering_is_apart_from_the_earlier_ones_that_touched_none_of_its_images() {
    let image = vk::Image::from_raw;
    let apart = |unordered: &Unordered, of: u64| unordered.apart([image(of)].into_iter());
    // Of a texture whose id is the image's number.
    let reads = |unordered: &mut Unordered, of: u64| unordered.reads(of as u32, image(of));
    let mut unordered = Unordered::default();
    assert!(!unordered.beside(), "nothing before");
    unordered.image(image(1), range(0, 0, 1), 1);
    assert!(unordered.beside() && reads(&mut unordered, 1));
    assert!(!apart(&unordered, 1), "written");
    assert!(!reads(&mut unordered, 2), "not written");
    assert!(apart(&unordered, 2), "read by the pass itself");
    unordered.pass_ended();
    assert!(!apart(&unordered, 2), "read by an earlier one");
    assert!(list(|list| unordered.fragment_barriers(&[], list)).is_some());
    assert!(!unordered.beside(), "ordered");
    assert!(
        apart(&unordered, 1) && apart(&unordered, 2),
        "behind a barrier of the fragment stages"
    );
    reads(&mut unordered, 3);
    unordered.clear();
    unordered.pass_ended();
    assert!(!apart(&unordered, 3), "read by a pass with a barrier in it");
    unordered.clear();
    assert!(apart(&unordered, 3), "behind a barrier of every stage");
    for held in 1..=32 {
        reads(&mut unordered, held);
        reads(&mut unordered, held);
    }
    unordered.pass_ended();
    assert!(
        !apart(&unordered, 32) && apart(&unordered, 33),
        "32 images read"
    );
    reads(&mut unordered, 33);
    assert!(apart(&unordered, 34), "one more, by the pass itself");
    unordered.pass_ended();
    assert!(!apart(&unordered, 34), "one more, by an earlier one");
    unordered.clear();
    unordered.read_any();
    unordered.clear();
    unordered.pass_ended();
    assert!(
        !apart(&unordered, 34),
        "any image, by a pass with a barrier in it"
    );
    unordered.clear();
    assert!(apart(&unordered, 34));
    unordered.memory();
    assert!(!apart(&unordered, 34), "memory written");
    // One asked before is asked again once a rendering wrote it, and is noted for each pass that
    // reads it; two of one place in turn are noted once.
    unordered.clear();
    unordered.pass_ended();
    unordered.clear();
    assert!(!reads(&mut unordered, 4) && !reads(&mut unordered, 4));
    unordered.image(image(4), range(0, 0, 1), 1);
    assert!(reads(&mut unordered, 4), "written since it was asked");
    unordered.clear();
    unordered.pass_ended();
    unordered.clear();
    for _ in 0..20 {
        assert!(!reads(&mut unordered, 5) && !reads(&mut unordered, 5 + 8));
    }
    unordered.pass_ended();
    assert!(
        !apart(&unordered, 5) && !apart(&unordered, 13) && apart(&unordered, 6),
        "two of one place"
    );
    unordered.clear();
    reads(&mut unordered, 5);
    unordered.pass_ended();
    assert!(!apart(&unordered, 5), "read again behind a barrier");
}

/// How a write recorded outside the pass's rendering is ordered before what comes after it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ordered {
    /// `Building::wrote_memory` after each such write, before the function's next one or its end.
    Marked,
    /// Noted before the function's first such write: its command buffer is `Building::command`'s,
    /// `indirect_command`'s, which takes that, or `ordered_command`'s, which note it, or it calls
    /// `Building::wrote_memory`.
    Taken,
    /// The function's own barrier after it orders it, and `Unordered::clear` says so.
    Closed,
    /// It ends its writes with blit.rs's `close`, whose barrier orders them and which says so: the
    /// test holds `close` to its `Unordered::clear` once.
    Ended,
    /// Its caller's: named beside it.
    Caller,
}

/// Every function of the runtime that records a write outside a pass's rendering, by its file.
const WRITES: &[(&str, &str, Ordered)] = &[
    ("blit.rs", "record_texture_copies", Ordered::Ended),
    ("blit.rs", "copy_through_a_block", Ordered::Ended),
    // A rendering that stores nothing: the copy behind it orders its load.
    ("blit.rs", "attach_copied", Ordered::Caller),
    // A run of copies between buffers, which the encoder closes with its barrier.
    ("blit.rs", "copy_beside", Ordered::Marked),
    ("blit.rs", "copy_into", Ordered::Marked),
    // Ahead of the segment, whose copies there end in a barrier (`crate::joined`).
    ("blit.rs", "copy_ahead", Ordered::Caller),
    ("blit.rs", "record_buffer_copy", Ordered::Ended),
    ("blit.rs", "write_commands", Ordered::Ended),
    ("blit.rs", "generate_mipmaps", Ordered::Ended),
    // A synchronize's copy, between two barriers of the caller's (`crate::agreed`).
    ("buffer.rs", "copy_back", Ordered::Caller),
    ("samples.rs", "record_samples", Ordered::Taken),
    // A run of fills: the blit encoder notes it as it opens and closes it with its barrier.
    ("fill.rs", "record", Ordered::Caller),
    // The copies into and out of a texture's blocks: a blit's, whose run of them or own barrier
    // orders them, or an upload's, whose end does.
    ("blocks.rs", "copy", Ordered::Caller),
    // A new texture's first contents, ahead of its image's move home (`texture::Zeroing`).
    ("blocks.rs", "fill", Ordered::Caller),
    ("blocks.rs", "record", Ordered::Closed),
    ("command_dispatch.rs", "record_range", Ordered::Taken),
    ("deferred.rs", "copied", Ordered::Marked),
    ("encoder.rs", "record_dispatch", Ordered::Taken),
    ("encoder.rs", "record_either", Ordered::Taken),
    ("render_encoder.rs", "begin", Ordered::Marked),
    ("render_encoder.rs", "end", Ordered::Marked),
    ("render_encoder.rs", "counts_ahead", Ordered::Taken),
    (
        "render_encoder.rs",
        "record_ycbcr_rendering",
        Ordered::Marked,
    ),
    ("render_encoder.rs", "resolve_loaded", Ordered::Marked),
    ("render_encoder.rs", "resolve_behind", Ordered::Marked),
    ("render_encoder.rs", "shadow_copies", Ordered::Closed),
    ("render_encoder.rs", "store_converted", Ordered::Marked),
    ("visibility.rs", "copy", Ordered::Marked),
    ("visibility.rs", "write", Ordered::Marked),
    ("stencil_values.rs", "store", Ordered::Marked),
    // The pass's own rendering: each function that ends one is a row of `ENDS`.
    ("pass.rs", "begin", Ordered::Caller),
    // Its depth and stencil clears alone, whose images the end of its own rendering notes.
    ("pass.rs", "clear_apart", Ordered::Caller),
    // Copies of textures over buffers, between two barriers of `over::record`.
    ("over.rs", "record_side", Ordered::Caller),
    // Command buffers of the runtime's own, each ended by a barrier of every write.
    ("capture.rs", "record_in", Ordered::Caller),
    ("encoded.rs", "record", Ordered::Caller),
    ("indirect.rs", "command_buffer", Ordered::Caller),
    ("indirect.rs", "template", Ordered::Caller),
    ("submit.rs", "restore", Ordered::Caller),
    ("texture.rs", "copy", Ordered::Caller),
    ("replaces.rs", "record", Ordered::Caller),
    ("texture.rs", "record", Ordered::Caller),
    // The CPU's accesses of a surface's plane in the copy form: `replace_region`'s bytes go into the
    // block in the uploads' command buffer (`Work::write`), ahead of the next submission's command
    // buffers, and the last upload of a submission ends with that barrier; `read`'s copy goes out to
    // staging in the same command buffer, ends with the host's barrier, and the call waits for it.
    ("texture.rs", "replace_region", Ordered::Caller),
    ("texture.rs", "read", Ordered::Caller),
    ("contents.rs", "export_samples", Ordered::Caller),
    ("contents.rs", "import_samples", Ordered::Caller),
    ("contents.rs", "record_contents", Ordered::Caller),
    ("tiled.rs", "record", Ordered::Caller),
];

/// Every function of the runtime that ends a pass's rendering, by its file, and what its body
/// notes the rendering's writes with, for the next barrier: its attachments' and resolves' images,
/// and memory where a draw wrote some.
const ENDS: &[(&str, &str, &[&str])] = &[
    (
        "render_encoder.rs",
        "interrupt_inner",
        &["rendered(building,"],
    ),
    (
        "render_encoder.rs",
        "end",
        &[
            "rendered_into(building.unordered(),",
            "resolved_into(building.unordered(),",
            "if begun && (self.wrote || !any)",
        ],
    ),
    // One left open, whose draws wrote its attachments alone (`crate::joined`).
    (
        "render_encoder.rs",
        "end_open",
        &["rendered_into(building.unordered(),"],
    ),
];

/// The function a source line declares.
fn declared(line: &str) -> Option<&str> {
    let (before, after) = line.split_once("fn ")?;
    let words = ["pub", "pub(crate)", "pub(super)", "const", "unsafe"];
    if !before.split_whitespace().all(|word| words.contains(&word)) {
        return None;
    }
    let end = after.find(|c: char| !c.is_alphanumeric() && c != '_')?;
    Some(&after[..end])
}

/// Whether a source line records a write of memory outside a pass's rendering, or a rendering.
fn writes(line: &str) -> bool {
    [
        ".cmd_copy_",
        ".cmd_fill_",
        ".cmd_update_buffer(",
        ".cmd_dispatch",
        ".cmd_clear_color_image(",
        ".cmd_clear_depth_stencil_image(",
        ".cmd_blit_",
        ".cmd_resolve_",
        ".cmd_begin_rendering(",
    ]
    .iter()
    .any(|command| line.contains(command))
}

/// Each function that records a write outside a pass's rendering is one of [`WRITES`], ordered as
/// its row says, and each that ends a pass's rendering one of [`ENDS`], with its notes: one more,
/// or one whose mark went, fails here.
#[test]
fn every_write_outside_a_rendering_is_noted_for_the_next_barrier() {
    let mut found = Vec::new();
    let mut ends = Vec::new();
    let mut wrong = Vec::new();
    let mut closes = false;
    let mut indirect = [false; 2];
    for (path, text) in crate::tests::product_sources() {
        // Windows parts a path's names with a backslash.
        let file = (path.rsplit(['/', '\\']).next())
            .expect("a file's name")
            .to_owned();
        let lines: Vec<&str> = (text.lines())
            .map(|line| line.split("//").next().unwrap_or_default())
            .collect();
        let starts: Vec<(usize, &str)> = (lines.iter().enumerate())
            .filter_map(|(at, line)| Some((at, declared(line)?)))
            .collect();
        for (n, &(start, name)) in starts.iter().enumerate() {
            let end = starts.get(n + 1).map_or(lines.len(), |next| next.0);
            let body = &lines[start..end];
            if body.iter().any(|line| line.contains("pass.end(")) {
                ends.push((file.clone(), name.to_owned()));
                let row = (ENDS.iter()).find(|(of, function, _)| *of == file && *function == name);
                match row {
                    None => wrong.push(format!("{file}: {name} ends a rendering and is no row")),
                    Some((.., notes)) => {
                        for note in *notes {
                            if !body.iter().any(|line| line.contains(note)) {
                                wrong.push(format!("{file}: {name} has no `{note}`"));
                            }
                        }
                    }
                }
            }
            if (file.as_str(), name) == ("blit.rs", "close") {
                closes = body
                    .iter()
                    .any(|line| line.contains(".unordered().clear()"));
            }
            // The command buffer an indirect dispatch takes comes of `command`, and one gone on in
            // for want of room keeps the writes the one before it noted.
            match (file.as_str(), name) {
                ("command.rs", "indirect_command") => {
                    indirect[0] = body.iter().any(|line| line.contains("self.command("));
                }
                ("command.rs", "go_on") => {
                    let forgets = ["unordered", "start_primary("];
                    let mut lines = body.iter();
                    indirect[1] = !lines.any(|line| forgets.iter().any(|call| line.contains(call)));
                }
                _ => {}
            }
            let at: Vec<usize> = (0..body.len()).filter(|&at| writes(body[at])).collect();
            let (Some(&first), Some(&last)) = (at.first(), at.last()) else {
                continue;
            };
            let Some(&(.., ordered)) =
                (WRITES.iter()).find(|(of, function, _)| *of == file && *function == name)
            else {
                wrong.push(format!("{file}: {name} records a write and is no row"));
                continue;
            };
            found.push((file.clone(), name.to_owned()));
            let has = |lines: &[&str], what: &str| lines.iter().any(|line| line.contains(what));
            let holds = match ordered {
                Ordered::Marked => (at.iter().enumerate()).all(|(n, &from)| {
                    let to = at.get(n + 1).copied().unwrap_or(body.len());
                    has(&body[from..to], ".wrote_memory()")
                }),
                Ordered::Taken => {
                    let calls = [
                        "ordered_command()",
                        ".indirect_command()",
                        ".command(",
                        ".wrote_memory()",
                    ];
                    calls.iter().any(|call| has(&body[..first], call))
                }
                Ordered::Closed => has(&body[last..], ".unordered().clear()"),
                Ordered::Ended => has(&body[last..], " close("),
                Ordered::Caller => true,
            };
            if !holds {
                wrong.push(format!("{file}: {name} is not {ordered:?}"));
            }
        }
    }
    if !closes {
        wrong.push("blit.rs: close leaves the writes before it unordered".to_owned());
    }
    if !indirect[0] {
        wrong.push("command.rs: indirect_command does not take its command of `command`".into());
    }
    if !indirect[1] {
        wrong.push("command.rs: go_on is missing, or drops the writes before it".into());
    }
    for (file, name, _) in WRITES {
        if !found.iter().any(|(f, n)| f == file && n == name) {
            wrong.push(format!("{file}: {name} records no write"));
        }
    }
    for (file, name, _) in ENDS {
        if !ends.iter().any(|(f, n)| f == file && n == name) {
            wrong.push(format!("{file}: {name} ends no rendering"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use ash::vk;

    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, private_heap, ran,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, readable, stage, state, target, texels,
        vertices, Buffers, BLUE, GREEN, SIDE,
    };
    use crate::tests::layouts::{global_barriers, image_barriers, Recording};
    use crate::tests::managed::on_device::new_managed;
    use crate::{
        ColorAttachmentDescriptor, CommandBuffer, CullMode, DispatchType, Error, IndexBuffer,
        IndexClass, IndexType, LoadAction, MemoryClass, PixelFormat, PrimitiveType,
        RenderPassDescriptor, RenderPipelineDescriptor, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureType, TextureUsage, VisibilityResultMode, VisibilityResultType,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    fn done(name: &str, result: Result<(), Error>) {
        result.unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// An encoder of nothing, which ends the rendering the encoder before it left open: a copy
    /// between buffers behind it stays in its place (`crate::joined`).
    fn settled(cb: &CommandBuffer) {
        let encoder = cb.compute_command_encoder(DispatchType::Serial);
        encoder.expect("a compute encoder").end_encoding();
    }

    /// Records a pass that clears `color` to `to` and draws nothing.
    fn cleared(name: &str, cb: &CommandBuffer, color: &Texture, to: [f32; 4]) {
        let mut d = pass(color, None);
        d.color_attachments[0].store_action = StoreAction::Store;
        let [red, green, blue, alpha] = to.map(f64::from);
        d.color_attachments[0].clear_color = crate::ClearColor {
            red,
            green,
            blue,
            alpha,
        };
        (cb.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
    }

    /// One command buffer of two passes, the second sampling what the first cleared green: the
    /// barriers between them name images alone, on every device, whether they move them or not, and
    /// so does its end's: it has no global barrier. The texel read is the first pass's.
    #[test]
    fn every_device_names_the_images_a_pass_wrote_in_the_barrier_after_it() {
        let examples = examples();
        let sampling = descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampling = state(name, &device, &sampling);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let first = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let usage = TextureUsage::RENDER_TARGET;
            let second = target(&device, PixelFormat::RGBA8Unorm, usage);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &first, GREEN);
            let mut encoder = (cb.render_command_encoder(&pass(&second, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(name, encoder.set_render_pipeline_state(&sampling));
            done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            done(name, encoder.set_fragment_texture(Some(&first), 0));
            done(
                name,
                encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
            );
            encoder.end_encoding();
            ran(name, &cb);
            let globals = global_barriers(handle) - before;
            println!("pass barriers: {name}: two passes, {globals} global barriers");
            assert_eq!(
                read(&second, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: the first pass's green plus the draw's blue"
            );
            assert_eq!(globals, 0, "{name}: global barriers");
        });
    }

    /// The barrier that ends a command buffer of one pass names the image the pass wrote, whose
    /// texels a later command buffer's copy reads. With a buffer filled behind the pass, or with a
    /// Shared buffer filled, which the host reads, the end's is a global one.
    #[test]
    fn every_device_ends_a_command_buffer_of_a_pass_with_its_image() {
        let format = PixelFormat::RGBA8Unorm;
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let color = target(&device, format, TextureUsage::RENDER_TARGET);
            let mut buffers = Buffers::new(&device);
            let shared = buffers.of(&device, &[0; 256]);
            let len = MemoryClass::Private.block_len();
            let block = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let private = (device.new_buffer(block.id, 0, 256, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut globals = Vec::new();
            for (filled, to) in [
                (None, GREEN),
                (Some(&private), BLUE),
                (Some(&shared), GREEN),
            ] {
                let (before, images) = (global_barriers(handle), image_barriers(handle).len());
                let cb = queue.command_buffer().expect("a command buffer");
                cleared(name, &cb, &color, to);
                if let Some(buffer) = filled {
                    let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                    done(name, blit.fill_buffer(buffer, 0..256, 0x5a));
                    blit.end_encoding();
                }
                ran(name, &cb);
                globals.push(global_barriers(handle) - before);
                // Among them the zeroing of a new texture, which the commit may record.
                let named: Vec<_> = (image_barriers(handle)[images..].iter())
                    .map(|b| b.writes)
                    .collect();
                assert_eq!(read(&color, 4), texels(|_, _| to), "{name}: the clear's");
                assert!(
                    filled.is_some() || named.contains(&vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                    "{name}: the image's barrier at the end: {:x?}",
                    named.iter().map(|w| w.as_raw()).collect::<Vec<_>>()
                );
            }
            println!(
                "pass barriers: {name}: with no fill, a private, a Shared: {globals:?} globals"
            );
            // A fill records one between the pass and it, and the end's follows it.
            assert_eq!(globals, [0, 2, 2], "{name}: global barriers");
        });
    }

    /// Three copies between separate buffers in one encoder record four barriers: one before the
    /// first, and one after each, which the next needs no other beside. The bytes are the source's.
    #[test]
    fn every_device_records_one_barrier_between_two_copies() {
        each_device(|name, _, device| {
            let mut buffers = Buffers::new(&device);
            let chain: Vec<_> = (0..4u8)
                .map(|n| buffers.of(&device, &[7 * n + 1; 64]))
                .collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics().blit_barriers;
            let cb = queue.command_buffer().expect("a command buffer");
            // Something unordered before the first copy.
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            cleared(name, &cb, &color, GREEN);
            settled(&cb);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            for pair in chain.windows(2) {
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(&pair[0], 0, &pair[1], 0, 64),
                );
            }
            blit.end_encoding();
            ran(name, &cb);
            let recorded = counters.metrics().blit_barriers - before;
            println!("pass barriers: {name}: three copies, {recorded} blit barriers");
            let last = chain[3].contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, 64 bytes long, and no pending command reaches it.
            let bytes = unsafe { std::slice::from_raw_parts(last.as_ptr(), 64) };
            assert_eq!(
                bytes, [1; 64],
                "{name}: the first buffer's bytes in the last"
            );
            assert_eq!(recorded, 4, "{name}: blit barriers");
        });
    }

    /// Copies in a row that write no byte another of them reads or writes share one pair of
    /// barriers, and one that meets another waits for it: by the bytes, in one buffer and in two
    /// over the same bytes, not by the buffer. Each buffer holds what the copies leave in their
    /// order.
    #[test]
    fn every_device_orders_the_copies_between_buffers_that_meet() {
        // Buffers of `LEN` bytes: 0 to 3 Shared, 4 over the bytes of 1, and 5 Managed.
        const LEN: usize = 8192;
        const MANAGED: usize = 5;
        type Copies = Vec<(usize, u64, usize, u64, u64)>;
        let scattered = |gap: u64, count: u64| -> Copies {
            (0..count).map(|n| (0, 64 * n, 1, gap * n, 64)).collect()
        };
        let cases: Vec<(&str, Copies, u64)> = vec![
            (
                "three from one",
                vec![(0, 0, 1, 0, 64), (0, 0, 2, 0, 64), (0, 0, 3, 0, 64)],
                2,
            ),
            ("a chain", vec![(0, 0, 1, 0, 64), (1, 0, 2, 0, 64)], 3),
            (
                "bytes written after their read",
                vec![(0, 0, 1, 0, 64), (2, 0, 0, 32, 64)],
                3,
            ),
            (
                "bytes written twice",
                vec![(0, 0, 2, 0, 64), (1, 0, 2, 60, 64)],
                3,
            ),
            (
                "ranges of one buffer apart",
                vec![(0, 0, 0, 128, 64), (0, 64, 0, 192, 64), (0, 32, 0, 512, 64)],
                2,
            ),
            (
                "a range of one buffer read behind its write",
                vec![(0, 0, 0, 128, 64), (0, 64, 0, 192, 64), (0, 188, 0, 512, 8)],
                3,
            ),
            (
                "two buffers over the same bytes",
                vec![(0, 0, 1, 0, 64), (4, 32, 2, 0, 64)],
                3,
            ),
            ("a hundred that go on", scattered(64, 100), 2),
            ("forty with gaps", scattered(128, 40), 3),
            (
                "a Managed buffer written twice, then read",
                vec![
                    (0, 0, MANAGED, 0, 64),
                    (1, 0, MANAGED, 64, 64),
                    (MANAGED, 32, 2, 0, 64),
                ],
                3,
            ),
        ];
        each_device_in_both_forms(|name, _, device| {
            let mut buffers = Buffers::sized(&device, 1 << 20);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            for (what, copies, barriers) in &cases {
                let mut want: Vec<Vec<u8>> = (0..4u8)
                    .map(|n| (0..LEN).map(|at| (at / 4) as u8 ^ (n * 67 + 1)).collect())
                    .collect();
                let mut held: Vec<_> = (want.iter())
                    .map(|bytes| buffers.of(&device, bytes))
                    .collect();
                // SAFETY: both contents lie in the block, which is alive.
                let over = unsafe {
                    let start = buffers.block().contents.expect("a Shared block");
                    let at = held[1].contents().expect("a Shared buffer");
                    at.as_ptr().offset_from(start.as_ptr()) as u64
                };
                let block = buffers.block().id;
                held.push((device.new_buffer(block, over, LEN as u64, None)).expect("a buffer"));
                let bytes = (device.take_block(MemoryClass::Shared, LEN as u64)).expect("a block");
                let managed = new_managed(&device, bytes.id, 0, LEN as u64, 0);
                held.push(managed.unwrap_or_else(|error| panic!("{name}: {error}")));
                let copy = |list: &[(usize, u64, usize, u64, u64)]| {
                    let cb = queue.command_buffer().expect("a command buffer");
                    // Something unordered before the first copy.
                    cleared(name, &cb, &color, GREEN);
                    settled(&cb);
                    let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                    for &(from, at, to, into, size) in list {
                        let (from, to) = (&held[from], &held[to]);
                        done(
                            name,
                            blit.copy_from_buffer_to_buffer(from, at, to, into, size),
                        );
                    }
                    blit.end_encoding();
                    ran(name, &cb);
                };
                copy(&[(3, 0, MANAGED, 0, LEN as u64)]);
                want.extend([want[1].clone(), want[3].clone()]);
                for &(from, at, to, into, size) in copies {
                    let (at, into, size) = (at as usize, into as usize, size as usize);
                    let moved = want[from][at..at + size].to_vec();
                    for to in [Some(to), (to == 1).then_some(4)].into_iter().flatten() {
                        want[to][into..into + size].copy_from_slice(&moved);
                    }
                }
                let before = counters.metrics().blit_barriers;
                copy(copies);
                let recorded = counters.metrics().blit_barriers - before;
                println!("pass barriers: {name}: {what}: {recorded} blit barriers");
                let read = |buffer: &crate::Buffer| {
                    let contents = buffer.contents().expect("a Shared buffer");
                    // SAFETY: the buffer is alive, `LEN` bytes long, and no pending command
                    // reaches it.
                    unsafe { std::slice::from_raw_parts(contents.as_ptr(), LEN) }.to_vec()
                };
                let mut left: Vec<_> = held[..MANAGED].iter().map(read).collect();
                copy(&[(MANAGED, 0, 3, 0, LEN as u64)]);
                left.push(read(&held[3]));
                for (n, (left, want)) in left.iter().zip(&want).enumerate() {
                    assert!(left == want, "{name}: {what}: the bytes of buffer {n}");
                }
                assert_eq!(recorded, *barriers, "{name}: {what}: blit barriers");
                held.clear();
                (device.release_block(bytes)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A pass clears a texture, and the next pass's vertex function reads it, at the pass's first
    /// draw and at one behind a draw that does not: each sees the clear's colour. The barrier
    /// between the passes names images alone and reaches the vertex stage all the same.
    #[test]
    fn every_device_reads_a_fresh_target_from_the_next_pass_s_vertex_function() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let color = |d: &mut RenderPipelineDescriptor| {
            for c in d.color_attachments.iter_mut().take(3) {
                *c = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            }
        };
        let mut reading = RenderPipelineDescriptor::new(stage(&library, "var_probe_read"));
        reading.fragment = Some(stage(&library, "var_seen_own"));
        color(&mut reading);
        let mut solid = RenderPipelineDescriptor::new(stage(&library, "var_rect"));
        solid.fragment = Some(stage(&library, "var_solid"));
        color(&mut solid);
        for c in solid.color_attachments.iter_mut().take(3).skip(1).flatten() {
            c.write_mask = ColorWriteMask::NONE;
        }
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reading = state(name, &device, &reading);
            let solid = state(name, &device, &solid);
            let fresh = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let usage = TextureUsage::RENDER_TARGET;
            let seen = [0; 3].map(|_: i32| target(&device, PixelFormat::RGBA8Unorm, usage));
            let queue = device.new_command_queue(4).expect("a queue");
            for later in [false, true] {
                let before = global_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                cleared(name, &cb, &fresh, if later { BLUE } else { GREEN });
                let mut d = RenderPassDescriptor::default();
                for (c, texture) in d.color_attachments.iter_mut().zip(&seen) {
                    c.texture = Some(texture.clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                }
                let mut encoder = (cb.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let whole = [-1.0, -1.0, 1.0, 1.0];
                if later {
                    done(name, encoder.set_render_pipeline_state(&solid));
                    done(name, encoder.set_vertex_bytes(&floats(&whole), 0));
                    done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                    done(
                        name,
                        encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
                    );
                }
                let mut probe = floats(&whole);
                probe.extend([1u32, 1, 0, 0].iter().flat_map(|word| word.to_le_bytes()));
                done(name, encoder.set_render_pipeline_state(&reading));
                done(name, encoder.set_vertex_bytes(&probe, 0));
                done(name, encoder.set_vertex_texture(Some(&fresh), 0));
                done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
                done(name, encoder.set_fragment_texture(Some(&fresh), 0));
                done(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
                );
                encoder.end_encoding();
                ran(name, &cb);
                let globals = global_barriers(handle) - before;
                let want = if later { BLUE } else { GREEN };
                assert_eq!(
                    read(&seen[1], 4),
                    texels(|_, _| want),
                    "{name}: behind a draw {later}: what the vertex function read"
                );
                assert_eq!(globals, 0, "{name}: behind a draw {later}: global barriers");
            }
        });
    }

    /// The writes a barrier of images would not reach, each ordered by a global one: a target in
    /// place over a buffer, whose bytes a blit then copies through the buffer; and a buffer a
    /// fragment function wrote, whose words the next pass draws by as its indices.
    #[test]
    fn every_device_orders_a_pass_s_writes_of_memory_other_resources_reach() {
        let (writes, examples) = (
            library(&fixtures_dir().join("examples/lost_writes.ll")),
            examples(),
        );
        let format = PixelFormat::RGBA8Unorm;
        let mut counting = RenderPipelineDescriptor::new(stage(&writes, "lw_cover"));
        counting.fragment = Some(stage(&writes, "lw_late_write"));
        counting.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        let colored = descriptor(&examples, "colored_fragment", format);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::new(&device);
            let usage = TextureUsage::RENDER_TARGET;

            let row = 256;
            let bytes = row * u64::from(SIDE);
            let (under, copied) = (
                buffers.of(&device, &vec![0; bytes as usize]),
                buffers.of(&device, &vec![0; bytes as usize]),
            );
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = usage;
            d.storage_mode = StorageMode::Shared;
            let over = (under.new_texture(&d, Some(4097), 0, row))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &over, GREEN);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(
                name,
                blit.copy_from_buffer_to_buffer(&under, 0, &copied, 0, bytes),
            );
            blit.end_encoding();
            ran(name, &cb);
            let globals = global_barriers(handle) - before;
            let held = copied.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `bytes` long, and no pending command reaches it.
            let held = unsafe { std::slice::from_raw_parts(held.as_ptr(), bytes as usize) };
            for y in 0..SIDE as usize {
                assert_eq!(
                    held[y * row as usize..][..4 * SIDE as usize],
                    [0, 255, 0, 255].repeat(SIDE as usize),
                    "{name}: row {y} through the buffer the target lies over"
                );
            }
            assert!(globals >= 3, "{name}: over a buffer: {globals} globals");

            // The fragment function adds 1 to the first index for each of its runs, one a pixel.
            let first = 3u32.wrapping_sub(SIDE * SIDE);
            let words: Vec<u8> = ([first, 4, 5].iter().flat_map(|w| w.to_le_bytes())).collect();
            let indices = buffers.of(&device, &words);
            let (positions, colors) = vertices(&device, &mut buffers);
            let counting = state(name, &device, &counting);
            let colored = state(name, &device, &colored);
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let [counted, drawn] = [0; 2].map(|_: i32| target(&device, format, usage));
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            let mut encoder = (cb.render_command_encoder(&pass(&counted, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.set_cull_mode(CullMode::None);
            done(name, encoder.set_render_pipeline_state(&counting));
            done(name, encoder.set_fragment_texture(Some(&stored), 0));
            done(name, encoder.set_fragment_buffer(Some(&indices), 0, 0));
            let triangle = PrimitiveType::Triangle;
            done(name, encoder.draw_primitives(triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut encoder = (cb.render_command_encoder(&pass(&drawn, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(name, encoder.set_render_pipeline_state(&colored));
            done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let index = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt32,
            };
            done(
                name,
                encoder.draw_indexed_primitives(triangle, 3, index, 1, 0, 0),
            );
            encoder.end_encoding();
            ran(name, &cb);
            let globals = global_barriers(handle) - before;
            assert_eq!(
                read(&drawn, 4),
                texels(|_, _| BLUE),
                "{name}: the triangle of the indices the fragment function left"
            );
            assert_eq!(globals, 2, "{name}: a draw that wrote memory: globals");
        });
    }

    /// A pass's visibility results, copied into their buffer in place or added up there by the sum
    /// kernel, are a write of memory after its rendering: a blit of the same command buffer copies
    /// the count.
    #[test]
    fn every_device_orders_a_pass_s_visibility_results_before_a_copy_of_them() {
        let examples = examples();
        let colored = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let colored = state(name, &device, &colored);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let usage = TextureUsage::RENDER_TARGET;
            let color = target(&device, PixelFormat::RGBA8Unorm, usage);
            let queue = device.new_command_queue(4).expect("a queue");
            for kind in [
                VisibilityResultType::Reset,
                VisibilityResultType::Accumulate,
            ] {
                let results = buffers.of(&device, &[0; 8]);
                let copied = buffers.of(&device, &[0xaa; 8]);
                let cb = queue.command_buffer().expect("a command buffer");
                let mut d = pass(&color, None);
                d.visibility_result_buffer = Some(results.clone());
                d.visibility_result_type = kind;
                let mut encoder = (cb.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                done(name, encoder.set_render_pipeline_state(&colored));
                done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                done(
                    name,
                    encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0),
                );
                done(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
                );
                encoder.end_encoding();
                assert!(cb.orders_memory(), "{name}: {kind:?}: the results");
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(&results, 0, &copied, 0, 8),
                );
                blit.end_encoding();
                ran(name, &cb);
                let count = copied.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, 8 bytes long, and no pending command reaches it.
                let count = unsafe { std::slice::from_raw_parts(count.as_ptr(), 4) };
                let whole = (SIDE * SIDE).to_le_bytes();
                assert_eq!(
                    count, whole,
                    "{name}: {kind:?}: the samples of a whole target"
                );
            }
        });
    }

    /// Texels copied from a buffer into an image, on into another, on into one placed in a heap, on
    /// into a third, and out into a buffer: the barriers after the three copies into images with
    /// memory of their own name images alone, the other two all memory, and the texels arrive.
    #[test]
    fn every_device_ends_a_copy_into_an_image_with_a_barrier_of_images() {
        each_device(|name, _, device| {
            let (block, heap) = private_heap(name, &device);
            const WIDE: u32 = 64;
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDE, WIDE);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let own = [4097, 4098, 4099].map(|index| {
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let placed = (device.new_heap_texture(&d, Some(4096), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes = u64::from(WIDE * WIDE * 4);
            let given: Vec<u8> = (0..bytes).map(|i| (i * 7 + i / 256) as u8).collect();
            let mut buffers = Buffers::sized(&device, MemoryClass::Shared.block_len());
            let from = buffers.of(&device, &given);
            let out = buffers.of(&device, &vec![0; bytes as usize]);
            let layout = crate::BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(WIDE * 4),
                bytes_per_image: bytes,
            };
            let (at, size) = (crate::TexturePlace::default(), [WIDE, WIDE, 1]);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            let mut globals = Vec::new();
            let mut ended = |result| {
                done(name, result);
                globals.push(device.counters().closings());
            };
            ended(Ok(()));
            ended(blit.copy_from_buffer(&from, layout, size, &own[0], at));
            ended(blit.copy_from_texture(&own[0], at, size, &own[1], at));
            ended(blit.copy_from_texture(&own[1], at, size, &placed, at));
            ended(blit.copy_from_texture(&placed, at, size, &own[2], at));
            ended(blit.copy_from_texture_to_buffer(&own[2], at, size, &out, layout));
            blit.end_encoding();
            ran(name, &cb);
            let each: Vec<_> = (globals.windows(2))
                .map(|pair| (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1))
                .collect();
            assert_eq!(
                each,
                [(1, 0), (1, 0), (1, 1), (1, 0), (1, 1)],
                "{name}: each copy's last barrier, and the global memory barriers it holds"
            );
            let held = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `bytes` long, and no pending command reaches it.
            let held = unsafe { std::slice::from_raw_parts(held.as_ptr(), bytes as usize) };
            assert!(held == given, "{name}: the texels, through four images");
            drop((placed, own, from, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A target placed in a heap, and a buffer over its bytes: a pass renders the target, another
    /// pass renders elsewhere, and a blit fills the buffer, whose bytes are then the fill's; and
    /// the reverse, whose texels are the pass's. The barrier after the pass is a global one, as is
    /// the one ahead of the buffer's write.
    #[test]
    fn every_device_orders_a_heap_target_and_a_buffer_over_its_bytes() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let (block, heap) = private_heap(name, &device);
            const WIDE: u32 = 256;
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDE, WIDE);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let placed = (device.new_heap_texture(&d, Some(4096), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes = u64::from(WIDE * WIDE * 4);
            let over = (device.new_heap_buffer(heap, 0, bytes))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::sized(&device, MemoryClass::Shared.block_len());
            let out = buffers.of(&device, &vec![0; bytes as usize]);
            let usage = TextureUsage::RENDER_TARGET;
            let elsewhere = target(&device, PixelFormat::RGBA8Unorm, usage);
            let held = || {
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, `bytes` long, and no pending command reaches it.
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), bytes as usize) }.to_vec()
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &placed, GREEN);
            cleared(name, &cb, &elsewhere, BLUE);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(name, blit.fill_buffer(&over, 0..bytes, 0x5a));
            done(
                name,
                blit.copy_from_buffer_to_buffer(&over, 0, &out, 0, bytes),
            );
            blit.end_encoding();
            ran(name, &cb);
            let globals = global_barriers(handle) - before;
            assert!(
                held().iter().all(|&byte| byte == 0x5a),
                "{name}: the buffer's bytes, written over the target's"
            );
            println!("pass barriers: {name}: a buffer over a heap target: {globals} globals");
            // After the placed target's pass, after the fill, after the copy, and the end's.
            assert!(globals >= 4, "{name}: {globals} global barriers");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(name, blit.fill_buffer(&over, 0..bytes, 0x33));
            blit.end_encoding();
            cleared(name, &cb, &placed, GREEN);
            cleared(name, &cb, &elsewhere, BLUE);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            let layout = crate::BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(WIDE * 4),
                bytes_per_image: bytes,
            };
            done(
                name,
                blit.copy_from_texture_to_buffer(
                    &placed,
                    crate::TexturePlace::default(),
                    [WIDE, WIDE, 1],
                    &out,
                    layout,
                ),
            );
            blit.end_encoding();
            ran(name, &cb);
            assert_eq!(
                held(),
                [0, 255, 0, 255].repeat((WIDE * WIDE) as usize),
                "{name}: the target's texels, rendered over the buffer's bytes"
            );
            drop((placed, over, elsewhere, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
