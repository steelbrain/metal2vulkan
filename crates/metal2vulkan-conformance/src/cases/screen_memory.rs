//! The memory a target of a screen's size lies in: a place of a heap that another target takes over, a
//! surface's rows, a picture the host writes too, a view that names its channels in another order, and a
//! clear nothing was drawn over. `screen_sized` says why the size matters, and how a picture is folded into
//! words.
//!
//! - `large-targets-in-one-place-of-a-heap`: a colour, a wider colour, a depth and four samples a pixel
//!   by turns in one place of an untracked heap, in the order of the program's fence.
//! - `large-surface-written-by-each-in-turn`: `large-target-written-by-each-in-turn` over a surface.
//! - `large-picture-the-host-writes-too`: parts replaced by the host between passes that draw.
//! - `large-target-drawn-through-a-view`: a target drawn, copied and read by turns as itself and as a view
//!   whose first channel is its third.
//! - `large-clears-read-by-each-reader`: colours cleared to, each read by a kernel, a draw and a copy with
//!   nothing drawn over it, and then drawn over in a corner.
//!
//! Each colour is a code of an 8-bit channel, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! It is `screen_sized`'s. Every encoder that touches the heap's place waits for the one before it.

use super::frame_steps::depth_state;
use super::frame_targets::{loaded, pass};
use super::heap_places::InOrder;
use super::screen_sized::{
    codes, cut, laid, written_by_turns, Boxes, Large, FIXTURE, FORMAT, SCREEN,
};
use crate::case::{Abort, Handle};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, OverBuffer, PassColor, PassDepth, PlaneTexels, RenderPipelineSpec, RenderStep,
    RenderWork, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::values::{HazardTrackingMode, StoreAction};
use metal2vulkan::metal::{CompareFunction, PixelFormat, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("large-targets-in-one-place-of-a-heap", one_place),
        Scene::new("large-surface-written-by-each-in-turn", surface),
        Scene::new("large-picture-the-host-writes-too", host),
        Scene::new("large-target-drawn-through-a-view", viewed),
        Scene::new("large-clears-read-by-each-reader", clears),
    ]
}

/// The pipeline that draws boxes over `format` and `depth`, of `samples`.
pub(super) fn boxes_over(
    b: &mut Bench<'_>,
    format: PixelFormat,
    depth: Option<PixelFormat>,
    samples: u32,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(format))];
    let spec = RenderPipelineSpec::new("scd_box", "scd_color", &colors)
        .depth_stencil(depth, None)
        .multisampled(samples);
    b.pipeline(FIXTURE, &spec)
}

/// What lies in the heap's place.
#[derive(Clone, Copy)]
enum Kind {
    Color,
    Wide,
    Depth,
    Samples,
}

fn one_place(b: &mut Bench<'_>) {
    use Kind::{Color, Depth, Samples, Wide};
    const WIDE: PixelFormat = PixelFormat::RGBA16Float;
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const HEAP: u64 = 1 << 26;
    /// A multiple of every size Metal aligns a texture to.
    const PLACE: u64 = 1 << 22;
    /// Each kind behind each other one.
    const TURNS: [Kind; 13] = [
        Color, Wide, Depth, Samples, Color, Depth, Color, Samples, Wide, Samples, Depth, Wide,
        Color,
    ];
    for (name, apart) in [
        ("one-command-buffer", false),
        ("a-command-buffer-each", true),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let spec = HeapSpec::placement(HEAP, Storage::Private);
            let heap = b.heap(&spec.tracked(HazardTrackingMode::Untracked))?;
            let mut fence = InOrder::new(b)?;
            let color = b.target(&TargetSpec::read(FORMAT, SCREEN).placed(heap, PLACE))?;
            let wide = b.target(&TargetSpec::read(WIDE, SCREEN).placed(heap, PLACE))?;
            let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN).placed(heap, PLACE))?;
            let samples = TargetSpec::plain(FORMAT, SCREEN).multisampled(4);
            let samples = b.target(&samples.placed(heap, PLACE))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let onto_wide = boxes_over(b, WIDE, None, 1)?;
            let onto_depth = boxes_over(b, FORMAT, Some(DEPTH), 1)?;
            let onto_samples = boxes_over(b, FORMAT, None, 4)?;
            let nearer = depth_state(b, CompareFunction::Less, true)?;
            let alike = depth_state(b, CompareFunction::Equal, false)?;
            let mut queued = Vec::new();
            for (turn, kind) in (0u32..).zip(TURNS) {
                let seen = Boxes::of(140 + turn, 70);
                let clear = codes(19 * turn, 255 - 19 * turn, 100);
                let look = match kind {
                    Color | Wide => {
                        let (target, pipeline) = match kind {
                            Color => (color, large.boxes),
                            _ => (wide, onto_wide),
                        };
                        let steps = fence.within(seen.steps(b, pipeline)?.into());
                        let onto = PassColor::cleared(target, clear);
                        large.work.push(pass(vec![onto], None, steps));
                        target
                    }
                    Samples => {
                        let steps = fence.within(seen.steps(b, onto_samples)?.into());
                        let onto = PassColor::cleared(samples, clear)
                            .resolving(screen)
                            .stored(StoreAction::StoreAndMultisampleResolve);
                        large.work.push(pass(vec![onto], None, steps));
                        screen
                    }
                    Depth => {
                        // The boxes that lie nearest, and then each box's part that does.
                        let kept = PassDepth::cleared(depth, 1.0).stored(StoreAction::Store);
                        for (state, boxes, held) in
                            [(nearer, seen, kept), (alike, seen.turned(), loaded(depth))]
                        {
                            let mut steps = vec![RenderStep::DepthStencilState(state)];
                            steps.extend(boxes.steps(b, onto_depth)?);
                            let onto = PassColor::cleared(screen, clear);
                            let steps = fence.within(steps);
                            large.work.push(pass(vec![onto], Some(held), steps));
                        }
                        screen
                    }
                };
                large.look(b, format!("turn-{turn}"), look)?;
                if let Some(folded) = large.work.pop() {
                    large.work.push(fence.around(folded));
                }
                if apart {
                    large = large.commit(&mut queued);
                }
            }
            if !apart {
                large = large.commit(&mut queued);
            }
            large.shows(b, &queued)
        });
    }
}

fn surface(b: &mut Bench<'_>) {
    const ROW: u32 = 4 * SCREEN[0];
    b.row("three-rounds", |b| {
        written_by_turns(b, FORMAT, |b| {
            let bytes = b.zeroed((ROW * SCREEN[1]) as usize)?;
            let plane = PlaneTexels {
                size: SCREEN,
                texel: 4,
            };
            let over = OverBuffer::new(bytes, 0, ROW.into(), ROW.into()).of_a_surface(plane);
            let spec = TargetSpec::read(FORMAT, SCREEN);
            b.target(&spec.written().over_buffer(over))
        })
    });
}

fn host(b: &mut Bench<'_>) {
    const PART: [u32; 2] = [401, 203];
    for (name, spec) in [
        ("managed", TargetSpec::read(FORMAT, SCREEN).managed()),
        ("shared", TargetSpec::read(FORMAT, SCREEN).shared()),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let target = b.target(&spec)?;
            let mut queued = Vec::new();
            let steps = Boxes::of(160, 50).steps(b, large.boxes)?;
            let onto = PassColor::cleared(target, codes(3, 141, 59));
            large.work.push(pass(vec![onto], None, steps.into()));
            large.look(b, "drawn".to_owned(), target)?;
            b.render(&large.work)?;
            large.work.clear();
            for round in 0..3u32 {
                let texels: Vec<u8> = (0..PART[0] * PART[1])
                    .flat_map(|n| (0xff00_0000 | n.wrapping_mul(9_301 + round)).to_le_bytes())
                    .collect();
                // The command buffer before has completed, so the host may write.
                large.work.push(RenderWork::ReplaceRegion {
                    texture: target,
                    origin: [97 + 511 * round, 31 + 300 * round],
                    size: PART,
                    row_pitch: 4 * PART[0],
                    bytes: texels,
                });
                large.look(b, format!("round-{round}/replaced"), target)?;
                let at = [207 + 400 * round, 100 + 250 * round];
                let mut steps = vec![cut(at, [500, 210])];
                steps.extend(Boxes::of(161 + round, 60).steps(b, large.boxes)?);
                let onto = PassColor::loaded(target);
                large.work.push(pass(vec![onto], None, steps));
                large.look(b, format!("round-{round}/drawn"), target)?;
                if round < 2 {
                    b.render(&large.work)?;
                    large.work.clear();
                } else {
                    large = large.commit(&mut queued);
                }
            }
            large.shows(b, &queued)
        });
    }
}

fn viewed(b: &mut Bench<'_>) {
    const OTHER: PixelFormat = PixelFormat::RGBA8Unorm;
    b.row("three-rounds", |b| {
        let mut large = Large::new(b)?;
        let through = boxes_over(b, OTHER, None, 1)?;
        let target = b.target(&TargetSpec::read(FORMAT, SCREEN).viewed())?;
        let view = b.view(
            target,
            &ViewRequest {
                call: ViewCall::LevelsSlices,
                format: OTHER,
                texture_type: TextureType::Type2D,
                first_level: 0,
                level_count: 1,
                first_slice: 0,
                slice_count: 1,
                swizzle: TextureSwizzleChannels::DEFAULT,
            },
        )?;
        let copied = b.target(&TargetSpec::read(OTHER, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut queued = Vec::new();
        for round in 0..3u32 {
            let steps = Boxes::of(170 + round, 50).steps(b, large.boxes)?;
            let onto = PassColor::cleared(target, codes(200, 40 * round, 17));
            large.work.push(pass(vec![onto], None, steps.into()));
            large.look(b, format!("round-{round}/drawn-seen-as-the-view"), view)?;
            let mut steps = vec![cut([111 * round, 222], [901, 444])];
            steps.extend(Boxes::of(180 + round, 30).steps(b, through)?);
            let onto = PassColor::loaded(view);
            large.work.push(pass(vec![onto], None, steps));
            large.look(b, format!("round-{round}/drawn-through-the-view"), target)?;
            let shown = laid(large.reads, view, [0, 0], SCREEN);
            let onto = PassColor::cleared(screen, [0.0; 4]);
            large.work.push(pass(vec![onto], None, shown.into()));
            large.look(b, format!("round-{round}/shown"), screen)?;
            large.work.push(RenderWork::CopyTexture {
                from: view,
                from_origin: [0, 0],
                size: SCREEN,
                into: copied,
                into_origin: [0, 0],
            });
            large.look(b, format!("round-{round}/copied"), copied)?;
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

fn clears(b: &mut Bench<'_>) {
    for (name, format) in [
        ("bgra8unorm", FORMAT),
        ("rgba16float", PixelFormat::RGBA16Float),
        ("bgr10a2unorm", PixelFormat::BGR10A2Unorm),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let boxes = boxes_over(b, format, None, 1)?;
            let target = b.target(&TargetSpec::read(format, SCREEN))?;
            let copied = b.target(&TargetSpec::read(format, SCREEN))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut queued = Vec::new();
            for (color_name, clear) in [
                ("nothing", [0.0; 4]),
                ("black", [0.0, 0.0, 0.0, 1.0]),
                ("a-code", codes(12, 34, 56)),
                ("white", [1.0; 4]),
                ("another-code", codes(254, 1, 128)),
                ("clear-white", [1.0, 1.0, 1.0, 0.0]),
            ] {
                let onto = PassColor::cleared(target, clear);
                large.work.push(pass(vec![onto], None, Vec::new()));
                large.look(b, format!("{color_name}/kernel"), target)?;
                let shown = laid(large.reads, target, [0, 0], SCREEN);
                let onto = PassColor::cleared(screen, codes(77, 77, 77));
                large.work.push(pass(vec![onto], None, shown.into()));
                large.look(b, format!("{color_name}/draw"), screen)?;
                large.work.push(RenderWork::CopyTexture {
                    from: target,
                    from_origin: [0, 0],
                    size: SCREEN,
                    into: copied,
                    into_origin: [0, 0],
                });
                large.look(b, format!("{color_name}/copy"), copied)?;
                // Cleared again to the same and drawn over in a corner, with no reader between.
                let mut steps = vec![cut([1300, 750], [123, 77])];
                steps.extend(Boxes::of(190, 200).steps(b, boxes)?);
                for (onto, steps) in [
                    (PassColor::cleared(target, clear), Vec::new()),
                    (PassColor::loaded(target), steps),
                ] {
                    large.work.push(pass(vec![onto], None, steps));
                }
                large.look(b, format!("{color_name}/drawn-over"), target)?;
                large = large.commit(&mut queued);
            }
            large.shows(b, &queued)
        });
    }
}
