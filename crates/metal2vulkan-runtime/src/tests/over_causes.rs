//! The over-copies by cause: each counted copy of a texture over a buffer counts in the `Metrics`
//! pair of the cause the texture's making decided, and in no other, and the counters name each
//! kind of copied texture (cause, pixel format, size, usage, pitch) once, up to their 256 kinds.
//! Device-free, each cause's copy moves its own pair alone, each memory class's its own bytes
//! alone, a kind at another pitch is another kind, and the kinds fill past their bound. Under a device cfg, on every device of the cfg's
//! kind, six RGBA8Unorm textures over a buffer, each read once by a blit in a command buffer of
//! its own: one whose rows lie one linear rounding past the device's own pitch, one of the same
//! size two roundings past it, the first again over a Private buffer, one a texel off its linear
//! image's memory alignment, a render target of 3 rows whose subresource the device may advertise
//! past them, and one over host memory's import (where the device imports host memory). A copied
//! one moves the totals by its one copy in, its texels' bytes, its cause's pair and its buffer's
//! memory class's bytes alike, every other cause's pair and the other class's bytes still; one in
//! place moves nothing. The two of one size at two pitches, both copied for their pitch, are two
//! kinds. On lavapipe each is copied for the cause it was made for: pitch (three times),
//! alignment and render reach. The one over host memory's import is in place there, a CPU device
//! whose external image query offers its linear image: its move home's save and write-back, which
//! its make runs, move the restore pair (`OverCause::HostMemoryRestore`) by two copies and no
//! other.
//! lavapipe's linear tiling has its optimal tiling's features for every color format (Mesa's
//! `lvp_formats.c`), so no texture here is copied for a format or usage.

use crate::counters::{Counters, OverCause, OverCopyKind, PlaneLayoutCause, OVER_COPY_KINDS};
use crate::{MemoryClass, Metrics, PixelFormat, TextureUsage};

/// Every cause.
const CAUSES: [OverCause; 16] = [
    OverCause::HostMemory,
    OverCause::HostMemoryRestore,
    OverCause::DmaBuf,
    OverCause::DmaBufs,
    OverCause::Dedicated,
    OverCause::Surface,
    OverCause::Spilled,
    OverCause::Linear,
    OverCause::LinearFeatures,
    OverCause::ViewStorage,
    OverCause::Pitch,
    OverCause::RenderReach,
    OverCause::Alignment,
    OverCause::ImageMemory,
    OverCause::PlaneLayout(PlaneLayoutCause::Moved),
    OverCause::Allocations,
];

/// `cause`'s pair of `metrics`: its copies and their bytes.
fn pair(metrics: &Metrics, cause: OverCause) -> (u64, u64) {
    let m = metrics;
    match cause {
        OverCause::HostMemory => (m.over_copies_host_memory, m.over_copy_bytes_host_memory),
        OverCause::HostMemoryRestore => (
            m.over_copies_host_memory_restore,
            m.over_copy_bytes_host_memory_restore,
        ),
        OverCause::DmaBuf => (m.over_copies_dma_buf, m.over_copy_bytes_dma_buf),
        OverCause::DmaBufs => (m.over_copies_dma_bufs, m.over_copy_bytes_dma_bufs),
        OverCause::Dedicated => (m.over_copies_dedicated, m.over_copy_bytes_dedicated),
        OverCause::Surface => (m.over_copies_surface, m.over_copy_bytes_surface),
        OverCause::Spilled => (m.over_copies_spilled, m.over_copy_bytes_spilled),
        OverCause::Linear => (m.over_copies_linear, m.over_copy_bytes_linear),
        OverCause::LinearFeatures => (
            m.over_copies_linear_features,
            m.over_copy_bytes_linear_features,
        ),
        OverCause::ViewStorage => (m.over_copies_view_storage, m.over_copy_bytes_view_storage),
        OverCause::Pitch => (m.over_copies_pitch, m.over_copy_bytes_pitch),
        OverCause::RenderReach => (m.over_copies_render_reach, m.over_copy_bytes_render_reach),
        OverCause::Alignment => (m.over_copies_alignment, m.over_copy_bytes_alignment),
        OverCause::ImageMemory => (m.over_copies_image_memory, m.over_copy_bytes_image_memory),
        OverCause::PlaneLayout(_) => (m.over_copies_plane_layout, m.over_copy_bytes_plane_layout),
        OverCause::Allocations => (m.over_copies_allocations, m.over_copy_bytes_allocations),
    }
}

/// `cause`'s copies of a kind the counters did not keep, of `metrics`.
fn unkept(metrics: &Metrics, cause: OverCause) -> u64 {
    let m = metrics;
    match cause {
        OverCause::HostMemory => m.over_copies_unkept_kind_host_memory,
        OverCause::HostMemoryRestore => m.over_copies_unkept_kind_host_memory_restore,
        OverCause::DmaBuf => m.over_copies_unkept_kind_dma_buf,
        OverCause::DmaBufs => m.over_copies_unkept_kind_dma_bufs,
        OverCause::Dedicated => m.over_copies_unkept_kind_dedicated,
        OverCause::Surface => m.over_copies_unkept_kind_surface,
        OverCause::Spilled => m.over_copies_unkept_kind_spilled,
        OverCause::Linear => m.over_copies_unkept_kind_linear,
        OverCause::LinearFeatures => m.over_copies_unkept_kind_linear_features,
        OverCause::ViewStorage => m.over_copies_unkept_kind_view_storage,
        OverCause::Pitch => m.over_copies_unkept_kind_pitch,
        OverCause::RenderReach => m.over_copies_unkept_kind_render_reach,
        OverCause::Alignment => m.over_copies_unkept_kind_alignment,
        OverCause::ImageMemory => m.over_copies_unkept_kind_image_memory,
        OverCause::PlaneLayout(_) => m.over_copies_unkept_kind_plane_layout,
        OverCause::Allocations => m.over_copies_unkept_kind_allocations,
    }
}

/// Each cause's pair moved from `before` to `after`, in [`CAUSES`] order.
fn moved(before: &Metrics, after: &Metrics) -> Vec<(OverCause, (u64, u64))> {
    CAUSES
        .iter()
        .map(|&cause| {
            let (from, to) = (pair(before, cause), pair(after, cause));
            (cause, (to.0 - from.0, to.1 - from.1))
        })
        .collect()
}

/// A kind of `cause`: an RGBA8Unorm texture of `width` by 4, read by shaders, its rows packed.
fn kind(cause: OverCause, width: u32) -> OverCopyKind {
    OverCopyKind {
        cause,
        pixel_format: PixelFormat::RGBA8Unorm,
        width,
        height: 4,
        usage: TextureUsage::SHADER_READ,
        bytes_per_row: u64::from(width) * 4,
    }
}

/// One copy of each cause, of a cause's own byte count, moves that cause's pair alone, and the
/// totals by all of them.
#[test]
fn each_cause_counts_in_its_own_pair_alone() {
    for (at, &cause) in CAUSES.iter().enumerate() {
        let counters = Counters::new();
        let before = counters.metrics();
        let bytes = 64 * (at as u64 + 1);
        counters.over_copied(None, bytes, false, None, kind(cause, 16));
        let after = counters.metrics();
        for (other, pair) in moved(&before, &after) {
            let expected = match other == cause {
                true => (1, bytes),
                false => (0, 0),
            };
            assert_eq!(pair, expected, "{cause:?}'s copy in {other:?}'s pair");
        }
        assert_eq!(
            (after.over_copies, after.over_copy_bytes, after.bytes_copied),
            (1, bytes, bytes),
            "{cause:?}"
        );
        assert_eq!(after.over_copies_imported, 0, "{cause:?}");
    }
}

/// A copy of each plane layout cause (`PlaneLayoutCause`) counts in the one plane layout pair, and
/// the counters name the four kinds apart, each with the cause that took its copy.
#[test]
fn each_plane_layout_cause_counts_in_the_plane_layout_pair_and_names_its_kind() {
    let counters = Counters::new();
    let causes = [
        PlaneLayoutCause::PastDmaBuf,
        PlaneLayoutCause::Refused,
        PlaneLayoutCause::Moved,
        PlaneLayoutCause::Misread,
    ];
    let kinds = causes.map(|cause| kind(OverCause::PlaneLayout(cause), 16));
    for (at, &kind) in kinds.iter().enumerate() {
        let before = counters.metrics();
        counters.over_copied(None, 64, false, None, kind);
        let after = counters.metrics();
        for (other, pair) in moved(&before, &after) {
            let expected = match other {
                OverCause::PlaneLayout(_) => (1, 64),
                _ => (0, 0),
            };
            assert_eq!(
                pair, expected,
                "{:?}'s copy in {other:?}'s pair",
                causes[at]
            );
        }
    }
    assert_eq!(counters.over_copy_kinds(0), kinds);
}

/// A copy over Private memory moves the Private bytes alone, one over Shared memory the Shared
/// bytes alone, and one over a Managed buffer's device copy neither; each moves the totals.
#[test]
fn each_memory_class_counts_its_copies_bytes_alone() {
    for (class, bytes) in [
        (Some(MemoryClass::Private), 64),
        (Some(MemoryClass::Shared), 128),
        (None, 256),
    ] {
        let counters = Counters::new();
        counters.over_copied(None, bytes, false, class, kind(OverCause::Pitch, 16));
        let after = counters.metrics();
        let of = |c| match class == Some(c) {
            true => bytes,
            false => 0,
        };
        assert_eq!(
            (after.over_copy_bytes_private, after.over_copy_bytes_shared),
            (of(MemoryClass::Private), of(MemoryClass::Shared)),
            "{class:?}"
        );
        assert_eq!(after.over_copy_bytes, bytes, "{class:?}");
    }
}

/// A copy of a kind that differs from one named only by its pitch names a kind of its own, after
/// it, and a second copy at either pitch names none.
#[test]
fn a_kind_at_another_pitch_is_another_kind() {
    let counters = Counters::new();
    let packed = kind(OverCause::Pitch, 16);
    let wider = OverCopyKind {
        bytes_per_row: packed.bytes_per_row + 256,
        ..packed
    };
    for kind in [packed, wider, packed, wider] {
        counters.over_copied(None, 256, false, None, kind);
    }
    assert_eq!(counters.over_copy_kinds(0), [packed, wider]);
    assert_eq!(counters.metrics().over_copies_unkept_kind, 0);
}

/// The counters name each kind once, at its first copy, in that order, up to 256 kinds; a read
/// from a number answers the kinds from it on. Filled past the bound, a copy of a kind first
/// copied after the 256th counts as unkept, each time, under its cause too, and a copy of a kept
/// kind never does.
#[test]
fn the_counters_name_each_copied_kind_once_up_to_their_bound() {
    let counters = Counters::new();
    let kinds: Vec<OverCopyKind> = (0..OVER_COPY_KINDS as u32 + 3)
        .map(|at| kind(CAUSES[at as usize % CAUSES.len()], 1 + at))
        .collect();
    counters.over_copied(None, 64, false, None, kinds[0]);
    counters.over_copied(None, 64, true, None, kinds[1]);
    counters.over_copied(None, 64, false, None, kinds[0]);
    assert_eq!(counters.over_copy_kinds(0), kinds[..2]);
    assert_eq!(counters.over_copy_kinds(1), kinds[1..2]);
    assert!(counters.over_copy_kinds(2).is_empty());
    assert!(counters.over_copy_kinds(3).is_empty());
    for &kind in &kinds {
        counters.over_copied(None, 64, false, None, kind);
    }
    assert_eq!(counters.over_copy_kinds(0), kinds[..OVER_COPY_KINDS]);
    assert_eq!(counters.metrics().over_copies_unkept_kind, 3);
    counters.over_copied(None, 64, false, None, kinds[OVER_COPY_KINDS]);
    counters.over_copied(None, 64, false, None, kinds[OVER_COPY_KINDS - 1]);
    let m = counters.metrics();
    assert_eq!(m.over_copies_unkept_kind, 4);
    assert_eq!(m.over_copies, kinds.len() as u64 + 5);
    // The three unkept kinds' causes, the first of them copied twice.
    let causes: Vec<(OverCause, u64)> = (CAUSES.iter())
        .map(|&cause| (cause, unkept(&m, cause)))
        .filter(|&(_, copies)| copies > 0)
        .collect();
    let cause = |at: usize| kinds[at].cause;
    let expected: [(OverCause, u64); 3] = [
        (cause(OVER_COPY_KINDS), 2),
        (cause(OVER_COPY_KINDS + 1), 1),
        (cause(OVER_COPY_KINDS + 2), 1),
    ];
    assert_eq!(causes, expected);
    let sum: u64 = CAUSES.iter().map(|&cause| unkept(&m, cause)).sum();
    assert_eq!(sum, m.over_copies_unkept_kind);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::moved;
    use crate::counters::{OverCause, OverCopyKind};
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, Device, IndexClass, MemoryClass, PixelFormat, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use std::sync::atomic::Ordering;

    const WIDTH: u32 = 16;
    const ROW: u64 = WIDTH as u64 * 4;
    /// The buffers' offset in their blocks: a multiple of every linear image's memory alignment.
    const AT: u64 = 65_536;

    /// A texture of `height` rows of `usage` over `buffer` at `offset`, rows `pitch` apart, at
    /// texture index `index`.
    fn over(
        name: &str,
        buffer: &Buffer,
        (height, usage): (u32, TextureUsage),
        index: u32,
        (offset, pitch): (u64, u64),
    ) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, height);
        d.usage = usage;
        (buffer.new_texture(&d, Some(index), offset, pitch))
            .unwrap_or_else(|error| panic!("{name}: a texture over a buffer: {error}"))
    }

    /// Reads `texture` (`height` rows) by a blit into a Shared buffer, in a command buffer of its
    /// own, and checks the copies it counted: a copied texture moves the totals by its one copy
    /// in, of its texels' bytes, and its cause's pair (and the imported pair, where `imported`)
    /// alike, and the bytes of its buffer's memory class (`class`) alike, every other cause's
    /// pair and the other class's bytes still, and the counters name its kind (its cause,
    /// RGBA8Unorm, its size, usage and `pitch`, the one it was made at) once, where no texture
    /// before named it; one in place moves nothing and names none. Returns the texture's cause,
    /// `None` in place.
    fn read_once(
        (name, what): (&str, &str),
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        (height, pitch, imported, class): (u32, u64, bool, MemoryClass),
    ) -> Option<OverCause> {
        let kind = texture.copied_over().map(|(_, copy)| copy.kind);
        let cause = kind.map(|kind| kind.cause);
        let bytes = ROW * u64::from(height);
        let out_block = (device.take_block(MemoryClass::Shared, bytes))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let out = (device.new_buffer(out_block.id, 0, bytes, None)).expect("a buffer");
        let counters = device.counters();
        let before = counters.metrics();
        let known = counters.over_copy_kinds(0);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [WIDTH, height, 1],
            &out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: {what}");
        let after = counters.metrics();
        let (copies, copy_bytes) = match cause {
            Some(_) => (1, bytes),
            None => (0, 0),
        };
        assert_eq!(
            (
                after.over_copies - before.over_copies,
                after.over_copy_bytes - before.over_copy_bytes,
            ),
            (copies, copy_bytes),
            "{name}: {what} ({cause:?}): the totals"
        );
        let imported_moved = (
            after.over_copies_imported - before.over_copies_imported,
            after.over_copy_bytes_imported - before.over_copy_bytes_imported,
        );
        let imported_expected = match imported {
            true => (copies, copy_bytes),
            false => (0, 0),
        };
        assert_eq!(
            imported_moved, imported_expected,
            "{name}: {what}: the imported pair"
        );
        let of = |c| match c == class {
            true => copy_bytes,
            false => 0,
        };
        assert_eq!(
            (
                after.over_copy_bytes_private - before.over_copy_bytes_private,
                after.over_copy_bytes_shared - before.over_copy_bytes_shared,
            ),
            (of(MemoryClass::Private), of(MemoryClass::Shared)),
            "{name}: {what}: the bytes by memory class"
        );
        for (other, pair) in moved(&before, &after) {
            let expected = match Some(other) == cause {
                true => (copies, copy_bytes),
                false => (0, 0),
            };
            assert_eq!(
                pair, expected,
                "{name}: {what} ({cause:?}): {other:?}'s pair"
            );
        }
        if let Some(kind) = kind {
            let shape = (
                kind.pixel_format,
                kind.width,
                kind.height,
                kind.bytes_per_row,
            );
            assert_eq!(
                shape,
                (PixelFormat::RGBA8Unorm, WIDTH, height, pitch),
                "{name}: {what}: the kind"
            );
        }
        let named: Vec<OverCopyKind> = kind
            .filter(|kind| !known.contains(kind))
            .into_iter()
            .collect();
        assert_eq!(
            counters.over_copy_kinds(known.len()),
            named,
            "{name}: {what}: the kinds named"
        );
        drop((command_buffer, out));
        (device.release_block(out_block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        cause
    }

    #[test]
    fn every_device_counts_each_textures_copies_under_its_cause() {
        each_device(Label::OverCauses, |name, _, device| {
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let queue = device.new_command_queue(4).expect("a queue");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 6)).expect("a grant");
            let lavapipe = cfg!(m2v_cpu_icd);
            let mut found = Vec::new();

            // Rows one and two roundings past the device's pitch, and a place a texel off the
            // linear image's memory alignment: each over a Shared buffer.
            let height = 4;
            let len = u64::from(height) * (pitch + 2 * answer) + 4;
            let block = (device.take_block(MemoryClass::Shared, AT + len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let usage = TextureUsage::SHADER_READ;
            for (what, index, place, made_for) in [
                ("pitch", first, (0, pitch + answer), OverCause::Pitch),
                (
                    "wider pitch",
                    first + 5,
                    (0, pitch + 2 * answer),
                    OverCause::Pitch,
                ),
                ("alignment", first + 1, (4, pitch), OverCause::Alignment),
            ] {
                let texture = over(name, &buffer, (height, usage), index, place);
                let shared = (height, place.1, false, MemoryClass::Shared);
                let cause = read_once((name, what), &device, &queue, &texture, shared);
                if lavapipe {
                    assert_eq!(cause, Some(made_for), "{name}: {what}");
                }
                found.push((what, cause));
            }
            // Copied for their pitches, the two of one size are two kinds, each named once.
            let pitches = [found[0].1, found[1].1];
            if pitches == [Some(OverCause::Pitch); 2] {
                let kinds = (device.counters().over_copy_kinds(0).into_iter())
                    .filter(|kind| kind.cause == OverCause::Pitch)
                    .count();
                assert_eq!(kinds, 2, "{name}: the kinds of one size at two pitches");
            }

            // Rows past the device's pitch over a Private buffer: its copies count as Private.
            let private_block = (device.take_block(MemoryClass::Private, AT + len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let private = (device.new_buffer(private_block.id, AT, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = over(
                name,
                &private,
                (height, usage),
                first + 4,
                (0, pitch + answer),
            );
            let cause = read_once(
                (name, "private pitch"),
                &device,
                &queue,
                &texture,
                (height, pitch + answer, false, MemoryClass::Private),
            );
            if lavapipe {
                assert_eq!(cause, Some(OverCause::Pitch), "{name}: private pitch");
            }
            found.push(("private pitch", cause));

            // A render target of 3 rows over a buffer of its rows alone.
            let height = 3;
            let rows = u64::from(height) * pitch;
            let target_block = (device.take_block(MemoryClass::Shared, AT + rows))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let target_buffer = (device.new_buffer(target_block.id, AT, rows, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let usage = TextureUsage::RENDER_TARGET;
            let target = over(name, &target_buffer, (height, usage), first + 2, (0, pitch));
            let cause = read_once(
                (name, "render reach"),
                &device,
                &queue,
                &target,
                (height, pitch, false, MemoryClass::Shared),
            );
            if lavapipe {
                assert_eq!(cause, Some(OverCause::RenderReach), "{name}: render reach");
            }
            found.push(("render reach", cause));

            // Over host memory's import, where the device imports it.
            if let Some((_, alignment)) = device.core().imports.host.as_ref() {
                let height = 4;
                let len = (u64::from(height) * pitch).next_multiple_of(*alignment);
                let (pointer, mapping) = host_memory(len, *alignment);
                let (release, released) = releasing();
                // SAFETY: the memory is the test's, allocated until it frees it after the
                // import's release.
                let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                    .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
                let imported = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
                let usage = TextureUsage::SHADER_READ;
                let counters = device.counters();
                let before = counters.metrics();
                let texture = over(name, &imported, (height, usage), first + 3, (0, pitch));
                let after = counters.metrics();
                // In place, its make runs its move home's save and write-back, so that the read
                // counts none.
                if texture.copied_over().is_none() {
                    for (other, (copies, _)) in moved(&before, &after) {
                        let expected = match other {
                            OverCause::HostMemoryRestore => 2,
                            _ => 0,
                        };
                        assert_eq!(
                            copies, expected,
                            "{name}: host memory's move home: {other:?}"
                        );
                    }
                }
                let cause = read_once(
                    (name, "host memory"),
                    &device,
                    &queue,
                    &texture,
                    (height, pitch, true, MemoryClass::Shared),
                );
                if lavapipe {
                    assert_eq!(cause, None, "{name}: host memory, in place");
                }
                found.push(("host memory", cause));
                drop((texture, imported, import));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                free(mapping);
            }
            println!("over causes: {name}: {found:?}");
        });
    }
}
