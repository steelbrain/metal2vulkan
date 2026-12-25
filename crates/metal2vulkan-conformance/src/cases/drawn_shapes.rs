//! The shapes a program draws that no rectangle of one colour is: a path filled by the count its
//! outline leaves in the stencil, a window bent row by row on its way to a corner of the screen, and
//! letters whose red, green and blue cover a pixel each by a share of its own.
//!
//! - `path-filled-by-its-outline-s-count`: a fan of triangles over each loop of a path counts in the
//!   stencil, up for one winding and down for the other or turning the bits over, and a rectangle fills
//!   where the count is not 0 and puts it back.
//! - `window-bent-row-by-row`: an instance a row, each at a place of its own and some over the last.
//! - `letters-from-an-atlas-that-grows`: letters uploaded beside those already drawn, blended through a
//!   second source colour.
//!
//! Every colour is a code of its format, and no outline passes through a pixel's centre, so no answer
//! rests on how a GPU rounds. Two triangles of a fan share the edges that may, and a pixel on such an edge
//! is in one of them or, where the fan folds, in both or none, so its count is the same.
//!
//! # Why this family is safe
//!
//! Each command is a blit or fewer than thirty triangles over a screen of 32 by 16 pixels.

use super::compositor_frames::run;
use super::frame_steps::{filled, CORNERS};
use super::frame_targets::pass;
use super::gpu_frames::{bytes_of, drawn_by, rectangles, shown};
use super::surface_composites::{picture, read, FIXTURE, FORMAT, LENGTH, SIZE, WHOLE};
use crate::case::Handle;
use crate::render::{
    Blend, ColorState, PassColor, PassStencil, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, PixelFormat, PrimitiveType, StencilOperation,
};
use metal2vulkan_runtime::DepthStencilDescriptor;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("path-filled-by-its-outline-s-count", path),
        Scene::new("window-bent-row-by-row", bent),
        Scene::new("letters-from-an-atlas-that-grows", letters),
    ]
}

/// The loops of a path, in pixels: a diamond, a smaller one inside it that winds the same way, a
/// rectangle over the first's corner that winds so too, and one inside that winds the other way. A
/// slanted edge's pixels have centres half a pixel or more from it.
const LOOPS: [[[f32; 2]; 4]; 4] = [
    [[10.0, 0.5], [17.5, 8.0], [10.0, 15.5], [2.5, 8.0]],
    [[10.0, 4.5], [13.5, 8.0], [10.0, 11.5], [6.5, 8.0]],
    [[15.0, 3.0], [29.0, 3.0], [29.0, 13.0], [15.0, 13.0]],
    [[20.0, 5.0], [20.0, 11.0], [26.0, 11.0], [26.0, 5.0]],
];

/// The corners of the triangles that fan out from the path's first point to each edge of its loops,
/// the path moved by `by`, in clip space.
fn fanned(by: [f32; 2]) -> Vec<f32> {
    let place = |[x, y]: [f32; 2]| {
        [
            (x + by[0]) / (SIZE[0] as f32 / 2.0) - 1.0,
            1.0 - (y + by[1]) / (SIZE[1] as f32 / 2.0),
        ]
    };
    let mut corners = Vec::new();
    for points in LOOPS {
        for (at, point) in points.into_iter().enumerate() {
            let next = points[(at + 1) % points.len()];
            corners.extend([LOOPS[0][0], point, next].into_iter().flat_map(place));
        }
    }
    corners
}

/// How a fan counts: by its sides, or by turning the bits over.
#[derive(Clone, Copy)]
enum Rule {
    Winding,
    Parity,
}

fn path(b: &mut Bench<'_>) {
    const COUNTS: PixelFormat = PixelFormat::Stencil8;
    for (name, rule) in [("winding", Rule::Winding), ("parity", Rule::Parity)] {
        b.row(name, |b| {
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let counts = b.target(&TargetSpec::plain(COUNTS, SIZE))?;
            let mut pipelines = Vec::new();
            for (vertex, mask) in [
                ("tob_triangle", ColorWriteMask::NONE),
                ("tob_rect", ColorWriteMask::ALL),
            ] {
                let colors = [Some(ColorState::new(FORMAT).masked(mask))];
                let spec = RenderPipelineSpec::new(vertex, "tob_solid", &colors)
                    .depth_stencil(None, Some(COUNTS));
                pipelines.push(b.pipeline(FIXTURE, &spec)?);
            }
            let mut state = DepthStencilDescriptor::default();
            let (front, back) = match rule {
                Rule::Winding => (
                    StencilOperation::IncrementWrap,
                    StencilOperation::DecrementWrap,
                ),
                Rule::Parity => (StencilOperation::Invert, StencilOperation::Invert),
            };
            state.front_face_stencil.depth_stencil_pass_operation = front;
            state.back_face_stencil.depth_stencil_pass_operation = back;
            let counting = b.depth_state(&state)?;
            let mut state = DepthStencilDescriptor::default();
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::NotEqual;
                face.depth_stencil_pass_operation = StencilOperation::Zero;
            }
            let filling = b.depth_state(&state)?;
            let whole = b.floats(&CORNERS)?;
            let mut steps = vec![RenderStep::StencilReference(0)];
            // The path three times over, each fill leaving the count at 0 for the next.
            for (by, color) in [
                ([0.0, 0.0], [1.0, 0.0, 0.0, 1.0]),
                ([3.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
                ([-9.0, -2.0], [1.0, 1.0, 0.0, 1.0]),
            ] {
                let fan = fanned(by);
                let corners = fan.len() as u32 / 2;
                steps.extend([
                    RenderStep::Pipeline(pipelines[0]),
                    RenderStep::DepthStencilState(counting),
                    RenderStep::Scissor(WHOLE),
                    RenderStep::vertex_buffer(b.floats(&fan)?, 0),
                    RenderStep::fragment_buffer(whole, 0),
                    draw(PrimitiveType::Triangle, corners),
                    RenderStep::Pipeline(pipelines[1]),
                    RenderStep::DepthStencilState(filling),
                    RenderStep::vertex_buffer(whole, 0),
                ]);
                steps.extend(filled(b, color, WHOLE)?);
            }
            let color = PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]);
            let pass = RenderPass::clearing(vec![color])
                .with_stencil(PassStencil::cleared(counts, 0))
                .drawing(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)
        });
    }
}

fn bent(b: &mut Bench<'_>) {
    /// The window's first texels, drawn a row at a time.
    const EXTENT: [i32; 2] = [20, 14];
    b.row("six-frames", |b| {
        let rows = drawn_by(b, ("ffd_row", "ffd_row_texel"), ColorState::new(FORMAT))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let window = picture(b, 21)?;
        let [width, height] = SIZE.map(|side| side as i32);
        let extent = b.buffer(&bytes_of(&[EXTENT[0], EXTENT[1], width, height]))?;
        let mut frames = Vec::new();
        for frame in 0..6i32 {
            // Each row moves right by the square of its place and up by a share of it, so that the
            // later rows come to lie over the earlier ones, and at last all in one.
            let places: Vec<i32> = (0..EXTENT[1])
                .flat_map(|row| [2 + row * row * frame / 40, 1 + row * (5 - frame) / 5])
                .collect();
            let steps = vec![
                RenderStep::Pipeline(rows),
                RenderStep::vertex_buffer(b.buffer(&bytes_of(&places))?, 0),
                RenderStep::vertex_buffer(extent, 1),
                RenderStep::FragmentTexture {
                    texture: window,
                    index: 0,
                },
                rectangles(EXTENT[1] as u32),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            frames.push((drawn.into(), left));
        }
        run(b, frames)
    });
}

/// The bytes of a letter's coverage, `size` texels: a stroke of its own along both diagonals, whose
/// edges cover a part of a pixel's channels.
fn letter(n: u32, [width, height]: [u32; 2]) -> Vec<u8> {
    let mut texels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                // A place in thirds of a pixel, and how far it lies from the stroke.
                let third = 3 * x + channel;
                let stroke = (3 * (y + n)) % (3 * width);
                let other = (3 * width).saturating_sub(stroke + 3);
                let off = third.abs_diff(stroke).min(third.abs_diff(other));
                texels.push([255, 170, 68, 0][off.min(3) as usize]);
            }
            texels.push(255);
        }
    }
    texels
}

fn letters(b: &mut Bench<'_>) {
    const COVERAGE: PixelFormat = PixelFormat::RGBA8Unorm;
    const LETTER: [u32; 2] = [6, 7];
    const FRAMES: u32 = 5;
    b.row("five-letters", |b| {
        let blend = Blend::added(BlendFactor::Source1Color, BlendFactor::OneMinusSource1Color);
        let state = ColorState::new(FORMAT).blended(blend);
        let inks = drawn_by(b, ("ffd_letter", "ffd_ink"), state)?;
        let solid = {
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
            b.pipeline(FIXTURE, &spec)?
        };
        let whole = b.floats(&CORNERS)?;
        let size = b.words(&SIZE)?;
        let atlas = b.target(&TargetSpec::read(COVERAGE, SIZE))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let mut frames: Vec<(Vec<RenderWork>, Handle)> = Vec::new();
        for frame in 0..FRAMES {
            // The atlas has five letters to a row, the next one put in as the frame first needs it.
            let place = |n: u32| [n * LETTER[0], 2 + n % 3];
            let mut work = vec![RenderWork::WriteTextureAt {
                from: b.buffer(&letter(frame, LETTER))?,
                offset: 0,
                row_pitch: 4 * LETTER[0],
                size: LETTER,
                texture: atlas,
                origin: place(frame),
            }];
            // Each letter in the atlas twice, in two rows, no two over one another.
            let mut laid = Vec::new();
            for n in 0..2 * (frame + 1) {
                let of = n % (frame + 1);
                let [x, y] = [1 + 6 * (n % 5), 1 + 7 * (n / 5)];
                let [from_x, from_y] = place(of);
                let color =
                    [0xff00_00ff_u32, 0xffff_ffff, 0xff00_0000, 0xffff_ff00][n as usize % 4];
                laid.extend(
                    [x, y, from_x, from_y, LETTER[0], LETTER[1], color, 0].map(|v| v as i32),
                );
            }
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(whole, 0),
            ];
            // White paper, and a band of another colour under some of the letters.
            steps.extend(filled(b, [1.0; 4], WHOLE)?);
            let band = ScissorBox::new(4, 3, 18, 9);
            steps.extend(filled(b, [0.0, 0.0, 1.0, 1.0], band)?);
            steps.extend([
                RenderStep::Scissor(WHOLE),
                RenderStep::Pipeline(inks),
                RenderStep::vertex_buffer(b.buffer(&bytes_of(&laid))?, 0),
                RenderStep::vertex_buffer(size, 1),
                RenderStep::FragmentTexture {
                    texture: atlas,
                    index: 0,
                },
                rectangles(2 * (frame + 1)),
            ]);
            let left = b.zeroed(LENGTH)?;
            let color = PassColor::cleared(screen, [0.0; 4]);
            work.extend([pass(vec![color], None, steps), read(screen, left)]);
            frames.push((work, left));
        }
        run(b, frames)
    });
}
