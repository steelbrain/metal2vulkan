//! Copies of a part of a texture, and uploads into parts of one, among the draws of one command buffer.
//!
//! - `target-copied-then-drawn-over`: a pass draws a picture, a blit copies a part of it aside, and a
//!   later pass adds the copy back somewhere else in the same target: over a private target and over a
//!   surface's texture.
//! - `texture-regions-copied-within`: a texture's rows and columns copied from one place of it to
//!   another, as a scroll does. Metal leaves a copy between overlapping regions of one texture
//!   undefined, so each copy's two regions share no texel, and a copy reads what the one before wrote.
//! - `atlas-written-in-parts-between-draws`: an atlas of one byte a texel, whose slots a command buffer
//!   uploads into between the passes that draw them. A slot written again behind a draw leaves what
//!   that draw read. The uploads begin at odd bytes of their buffer and are of odd widths.
//!
//! Every channel is a code of its format and every sum stays one, so no answer rests on how a GPU
//! rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 32 by 16 texels, and waits for none but
//! the one before it.

use super::surface_composites::{
    picture, read, shows, surface, upload, window, FIXTURE, FORMAT, LENGTH, SIZE, WHOLE,
};
use crate::case::{Abort, Handle};
use crate::render::{
    Blend, ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("target-copied-then-drawn-over", drawn_over),
        Scene::new("texture-regions-copied-within", copied_within),
        Scene::new("atlas-written-in-parts-between-draws", atlas),
    ]
}

/// The pass that draws `texture` with `pipeline` inside `box_`.
fn pass(
    color: PassColor,
    pipeline: Handle,
    corners: Handle,
    texture: Handle,
    box_: ScissorBox,
) -> RenderWork {
    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(corners, 0),
        RenderStep::FragmentTexture { texture, index: 0 },
        RenderStep::Scissor(box_),
        draw(PrimitiveType::Triangle, 6),
    ]))
}

/// The pipeline that draws a whole texture's texels over a target of [`FORMAT`], and its corners.
fn draws(b: &mut Bench<'_>, state: ColorState) -> Result<(Handle, Handle), Abort> {
    let colors = [Some(state)];
    let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    Ok((pipeline, b.floats(&[-1.0, -1.0, 1.0, 1.0])?))
}

fn drawn_over(b: &mut Bench<'_>) {
    for (name, over_a_surface) in [("private", false), ("surface", true)] {
        b.row(name, |b| {
            let target = match over_a_surface {
                true => surface(b, 1)?,
                false => b.target(&TargetSpec::read(FORMAT, SIZE))?,
            };
            let content = picture(b, 4)?;
            let aside = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let empty = b.zeroed(LENGTH)?;
            let (alone, corners) = draws(b, ColorState::new(FORMAT))?;
            let added = Blend::added(BlendFactor::One, BlendFactor::One);
            let (adding, _) = draws(b, ColorState::new(FORMAT).blended(added))?;
            let between = b.zeroed(LENGTH)?;
            let clear = PassColor::cleared(target, [0.0, 0.0, 0.0, 1.0]);
            b.render(&[
                upload(empty, [0, 0], SIZE, aside),
                pass(clear, alone, corners, content, WHOLE),
                RenderWork::CopyTexture {
                    from: target,
                    from_origin: [3, 2],
                    size: [17, 9],
                    into: aside,
                    into_origin: [14, 6],
                },
                pass(PassColor::loaded(target), adding, corners, aside, WHOLE),
                read(target, between),
                // The copy again, of what the sum left, and over a part alone.
                RenderWork::CopyTexture {
                    from: target,
                    from_origin: [0, 0],
                    size: [8, 16],
                    into: aside,
                    into_origin: [24, 0],
                },
                pass(
                    PassColor::loaded(target),
                    alone,
                    corners,
                    aside,
                    ScissorBox::new(22, 3, 10, 11),
                ),
            ])?;
            shows(b, "added", between)?;
            b.shows_texels("after", target, SIZE, Element::U8, 4)?;
            b.shows_texels("aside", aside, SIZE, Element::U8, 4)
        });
    }
}

/// A copy within a texture: a region's origin, its size, and the origin it goes to.
type Moved = ([u32; 2], [u32; 2], [u32; 2]);

fn copied_within(b: &mut Bench<'_>) {
    // Each a source, its size and where it goes, in one command buffer.
    let scrolls: [(&str, &[Moved]); 3] = [
        ("rows-up", &[([0, 8], [32, 8], [0, 0])]),
        (
            "rows-down-by-parts",
            &[
                ([0, 11], [32, 5], [0, 0]),
                ([0, 6], [32, 5], [0, 11]),
                ([0, 1], [32, 5], [0, 6]),
            ],
        ),
        (
            "columns",
            &[
                ([17, 0], [15, 16], [0, 0]),
                ([1, 3], [7, 5], [23, 10]),
                ([23, 11], [5, 3], [9, 1]),
            ],
        ),
    ];
    for (kind, over_a_surface) in [("private", false), ("surface", true)] {
        for (name, copies) in &scrolls {
            b.row(&format!("{kind}/{name}"), |b| {
                let texture = match over_a_surface {
                    true => surface(b, 1)?,
                    false => b.target(&TargetSpec::read(FORMAT, SIZE))?,
                };
                let contents = b.buffer(&window(7))?;
                let mut work = vec![upload(contents, [0, 0], SIZE, texture)];
                work.extend(copies.iter().map(|&(from_origin, size, into_origin)| {
                    RenderWork::CopyTexture {
                        from: texture,
                        from_origin,
                        size,
                        into: texture,
                        into_origin,
                    }
                }));
                b.render(&work)?;
                b.shows_texels("after", texture, SIZE, Element::U8, 4)
            });
        }
    }
}

fn atlas(b: &mut Bench<'_>) {
    b.row("three-passes", |b| {
        let format = PixelFormat::R8Unorm;
        let atlas = b.target(&TargetSpec::read(format, SIZE))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let texels = SIZE[0] * SIZE[1];
        let zeros = b.zeroed(texels as usize)?;
        // The bytes of the uploads, a ring one after another.
        let ring: Vec<u8> = (0..1024u32).map(|at| (at * 37 % 251) as u8).collect();
        let ring = b.buffer(&ring)?;
        let (alone, corners) = draws(b, ColorState::new(FORMAT))?;
        let write = |offset, row_pitch, size, origin| RenderWork::WriteTextureAt {
            from: ring,
            offset,
            row_pitch,
            size,
            texture: atlas,
            origin,
        };
        let draws = |color, box_| pass(color, alone, corners, atlas, box_);
        let load = PassColor::loaded(target);
        b.render(&[
            RenderWork::WriteTextureAt {
                from: zeros,
                offset: 0,
                row_pitch: SIZE[0],
                size: SIZE,
                texture: atlas,
                origin: [0, 0],
            },
            write(1, 7, [7, 9], [1, 1]),
            write(67, 5, [5, 5], [9, 1]),
            draws(
                PassColor::cleared(target, [0.0, 0.0, 1.0, 1.0]),
                ScissorBox::new(0, 0, 16, 12),
            ),
            // A new slot beside the drawn ones, and one of the drawn ones again.
            write(131, 16, [11, 6], [17, 2]),
            write(255, 9, [7, 9], [1, 1]),
            draws(load, ScissorBox::new(16, 0, 16, 9)),
            write(513, 32, [31, 3], [1, 13]),
            draws(load, ScissorBox::new(0, 11, 32, 5)),
        ])?;
        b.shows_texels("target", target, SIZE, Element::U8, 4)?;
        b.shows_texels("atlas", atlas, SIZE, Element::U8, 1)
    });
}
