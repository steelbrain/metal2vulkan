//! Targets of a screen's size of other kinds than an 8-bit colour or a depth alone: the formats a screen
//! of more than eight bits is drawn in, a texture of slices and levels, a stencil, and a count of the
//! samples a depth let pass. `screen_sized` says why the size matters, and how a picture is folded into
//! words.
//!
//! - `large-targets-of-each-screen-format`: a target of each such format cleared, drawn into, copied into
//!   and drawn over.
//! - `large-slices-and-levels-drawn-and-copied`: the slices and levels of one texture drawn a part at a
//!   time, one copied into another, and one read while another is drawn.
//! - `large-stencil-counted-up`: boxes that count up a stencil, and a colour where the count is each
//!   number.
//! - `large-draws-counted-behind-a-depth`: how many samples of each of a hundred boxes a depth lets pass.
//!
//! Each colour is a code of an 8-bit channel, which every format here holds closely enough to give back,
//! so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! It is `screen_sized`'s.

use super::frame_steps::depth_state;
use super::frame_targets::{loaded, pass};
use super::gpu_frames::rectangles;
use super::screen_sized::{codes, cut, laid, Boxes, Large, FIXTURE, FORMAT, SCREEN};
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, PassColor, PassDepth, PassStencil, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::{LoadAction, StoreAction, VisibilityResultMode};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, StencilOperation, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("large-targets-of-each-screen-format", formats),
        Scene::new("large-slices-and-levels-drawn-and-copied", parts),
        Scene::new("large-stencil-counted-up", marked),
        Scene::new("large-draws-counted-behind-a-depth", counted),
    ]
}

/// The pipeline of two of the fixture's functions over `format`, `depth` and `stencil`.
fn over(
    b: &mut Bench<'_>,
    (vertex, fragment): (&str, &str),
    format: PixelFormat,
    depth: Option<PixelFormat>,
    stencil: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(format))];
    let spec = RenderPipelineSpec::new(vertex, fragment, &colors).depth_stencil(depth, stencil);
    b.pipeline(FIXTURE, &spec)
}

fn formats(b: &mut Bench<'_>) {
    for (name, format) in [
        ("rgba16float", PixelFormat::RGBA16Float),
        ("bgr10a2unorm", PixelFormat::BGR10A2Unorm),
        ("rgb10a2unorm", PixelFormat::RGB10A2Unorm),
        ("rgba16unorm", PixelFormat::RGBA16Unorm),
        ("rgba32float", PixelFormat::RGBA32Float),
        ("rgba8unorm", PixelFormat::RGBA8Unorm),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let boxes = over(b, ("scd_box", "scd_color"), format, None, None)?;
            let target = b.target(&TargetSpec::read(format, SCREEN))?;
            let other = b.target(&TargetSpec::read(format, SCREEN))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut queued = Vec::new();
            for (texture, clear, seed) in [
                (target, codes(12, 34, 56), 80),
                (other, codes(255, 0, 129), 81),
            ] {
                let steps = Boxes::of(seed, 60).steps(b, boxes)?.into();
                let onto = PassColor::cleared(texture, clear);
                large.work.push(pass(vec![onto], None, steps));
            }
            large.look(b, "drawn".to_owned(), target)?;
            large = large.commit(&mut queued);
            large.work.push(RenderWork::CopyTexture {
                from: other,
                from_origin: [64, 129],
                size: [801, 600],
                into: target,
                into_origin: [333, 47],
            });
            let mut steps = vec![cut([500, 300], [900, 500])];
            steps.extend(Boxes::of(82, 40).steps(b, boxes)?);
            let onto = PassColor::loaded(target);
            large.work.push(pass(vec![onto], None, steps));
            let shown = laid(large.reads, target, [0, 0], SCREEN);
            let onto = PassColor::cleared(screen, [0.0; 4]);
            large.work.push(pass(vec![onto], None, shown.into()));
            large.look(b, "copied-into-and-drawn-over".to_owned(), target)?;
            large.look(b, "shown".to_owned(), screen)?;
            large = large.commit(&mut queued);
            large.shows(b, &queued)
        });
    }
}

fn parts(b: &mut Bench<'_>) {
    const SLICES: u32 = 3;
    const LEVELS: u32 = 3;
    b.row("three-slices-of-three-levels", |b| {
        let mut large = Large::new(b)?;
        let texture = b.target(
            &TargetSpec::read(FORMAT, SCREEN).shaped(TargetShape::array(SLICES).leveled(LEVELS)),
        )?;
        let view = |b: &mut Bench<'_>, level: u32, slice: u32| {
            let request = ViewRequest {
                call: ViewCall::LevelsSlices,
                format: FORMAT,
                texture_type: TextureType::Type2D,
                first_level: level.into(),
                level_count: 1,
                first_slice: slice.into(),
                slice_count: 1,
                swizzle: TextureSwizzleChannels::DEFAULT,
            };
            b.view(texture, &request)
        };
        let size = |level| TargetShape::level_size(SCREEN, level);
        let boxes = large.boxes;
        let mut queued = Vec::new();
        for level in 0..LEVELS {
            for slice in 0..SLICES {
                let seed = 90 + SLICES * level + slice;
                let steps = Boxes::of(seed, 50).steps_over(b, boxes, size(level))?;
                let mut place = AttachmentPlace::level(level);
                place.slice = slice;
                let clear = codes(30 * slice, 60 * level, 77);
                let onto = PassColor::cleared(texture, clear).placed(place);
                large.work.push(pass(vec![onto], None, steps.into()));
            }
        }
        large = large.commit(&mut queued);
        // The second slice's largest level into the third's, and then the first's drawn over from it.
        let (first, second) = (view(b, 0, 0)?, view(b, 0, 1)?);
        let third = view(b, 0, 2)?;
        large.work.push(RenderWork::CopyTexture {
            from: second,
            from_origin: [10, 20],
            size: [1111, 444],
            into: third,
            into_origin: [401, 333],
        });
        let mut place = AttachmentPlace::level(0);
        place.slice = 0;
        let mut steps: Vec<RenderStep> = laid(large.reads, third, [222, 111], [1000, 700]).into();
        steps.extend(Boxes::of(99, 5).steps(b, boxes)?);
        let onto = PassColor::loaded(texture).placed(place);
        large.work.push(pass(vec![onto], None, steps));
        for (name, seen) in [("first", first), ("second", second), ("third", third)] {
            large.look(b, format!("slice-{name}"), seen)?;
        }
        for level in 1..LEVELS {
            for slice in 0..SLICES {
                let seen = view(b, level, slice)?;
                let name = format!("level-{level}-of-slice-{slice}");
                large.look_at(b, name, seen, size(level))?;
            }
        }
        large = large.commit(&mut queued);
        large.shows(b, &queued)
    });
}

fn marked(b: &mut Bench<'_>) {
    for (name, format, depth) in [
        ("stencil8", PixelFormat::Stencil8, None),
        (
            "depth32float-stencil8",
            PixelFormat::Depth32FloatStencil8,
            Some(PixelFormat::Depth32FloatStencil8),
        ),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let boxes = over(b, ("scd_box", "scd_color"), FORMAT, depth, Some(format))?;
            let held = b.target(&TargetSpec::plain(format, SCREEN))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut asks = |compare, leaves| {
                let mut state = DepthStencilDescriptor::default();
                for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                    face.stencil_compare_function = compare;
                    face.depth_stencil_pass_operation = leaves;
                }
                b.depth_state(&state)
            };
            let counts = asks(CompareFunction::Always, StencilOperation::IncrementClamp)?;
            let alike = asks(CompareFunction::Equal, StencilOperation::Keep)?;
            let over = |color, first: bool, steps| {
                let mut stencil = PassStencil::cleared(held, 0).stored(StoreAction::Store);
                if !first {
                    stencil.load = LoadAction::Load;
                }
                let mut pass = RenderPass::clearing(vec![color]).with_stencil(stencil);
                if depth.is_some() {
                    pass = pass.with_depth(PassDepth::cleared(held, 1.0));
                }
                RenderWork::Pass(pass.drawing(steps))
            };
            let mut queued = Vec::new();
            for round in 0..2u32 {
                // The second round counts on, inside a part.
                let mut steps = vec![RenderStep::DepthStencilState(counts)];
                if round > 0 {
                    steps.push(cut([155, 99], [1201, 603]));
                }
                steps.extend(Boxes::of(110 + round, 90).steps(b, boxes)?);
                let color = PassColor::cleared(screen, [0.0; 4]);
                large.work.push(over(color, round == 0, steps));
                // Boxes for each count, which show where the stencil holds it.
                let mut steps = vec![RenderStep::DepthStencilState(alike)];
                for count in 0..8u32 {
                    steps.push(RenderStep::StencilReference(count));
                    steps.extend(Boxes::of(120 + count, 200).steps(b, boxes)?);
                }
                let color = PassColor::cleared(screen, codes(1, 2, 3));
                large.work.push(over(color, false, steps));
                large.look(b, format!("round-{round}"), screen)?;
                large = large.commit(&mut queued);
            }
            large.shows(b, &queued)
        });
    }
}

fn counted(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const ASKED: u32 = 100;
    b.row("a-hundred-boxes", |b| {
        let mut large = Large::new(b)?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let boxes = over(b, ("scd_box", "scd_color"), FORMAT, Some(DEPTH), None)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let tests = depth_state(b, CompareFunction::Less, false)?;
        let counts = b.zeroed(8 * ASKED as usize)?;
        let mut steps = vec![RenderStep::DepthStencilState(nearer)];
        steps.extend(Boxes::of(130, 200).steps(b, boxes)?);
        let mut queued = Vec::new();
        large.work.push(pass(
            vec![PassColor::cleared(screen, codes(5, 5, 5))],
            Some(PassDepth::cleared(depth, 1.0).stored(StoreAction::Store)),
            steps,
        ));
        large = large.commit(&mut queued);
        let mut steps = vec![
            RenderStep::Pipeline(boxes),
            RenderStep::DepthStencilState(tests),
        ];
        let [width, height] = SCREEN;
        for n in 0..ASKED {
            let look = b.words(&[131, n, ASKED, 0, width, height, 400, 300])?;
            steps.extend([
                RenderStep::VisibilityResultMode {
                    mode: VisibilityResultMode::Counting,
                    offset: 8 * u64::from(n),
                },
                RenderStep::vertex_buffer(look, 0),
                rectangles(1),
            ]);
        }
        let asks = RenderPass::clearing(vec![PassColor::loaded(screen)])
            .with_depth(loaded(depth))
            .counting_into(counts)
            .drawing(steps);
        large.work.push(RenderWork::Pass(asks));
        large.look(b, "drawn".to_owned(), screen)?;
        large = large.commit(&mut queued);
        large.shows(b, &queued)?;
        let bytes = b.read(counts, 8 * ASKED as usize)?;
        b.shows("counts", bytes, Element::U64, 10);
        Ok(())
    });
}
