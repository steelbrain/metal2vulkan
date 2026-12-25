//! `depth-written-in-one-level-or-slice-then-tested`: the levels of a chain and the slices of an
//! array hold a depth, one of them is written again, and each is then loaded and tested.
//!
//! The one in the middle is written by a blit, a clear, a draw over the whole of it or a draw over a
//! part, and the passes behind it load each level or slice, the two untouched ones first, draw where
//! the draw is nearer and write its depth. Every level or slice is copied out at the end, the stencil
//! of a texture that has one too. A depth of 16 bits, one of 32 and one beside a stencil.
//!
//! The depths are 0.75, 0.25 and the 0.375 the passes draw at: exact in 32 bits, and in 16 not
//! halfway between two codes. No edge passes through a pixel's centre.
//!
//! # Why this family is safe
//!
//! Each command is a blit whose rows lie inside its buffer, or a triangle over a level or slice of
//! at most 32 by 16 texels.

use super::frame_steps::depth_state;
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::LoadAction;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        "depth-written-in-one-level-or-slice-then-tested",
        one_of_three,
    )]
}

const DRAWS: &str = "smw_writers";
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
const SIZE: [u32; 2] = [32, 16];
/// The depth of each at first, what the middle one is written with, and what the passes draw at.
const FAR: f32 = 0.75;
/// Exact as 16 bits.
const NEAR: f32 = 0.2;
const DRAWN: f32 = 0.375;
const PLACES: u32 = 3;

/// What writes the middle one again.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    Blit,
    Clear,
    Draw,
    DrawInPart,
}

/// A depth texture's format, with its stencil's where it has one, and the element of its depth.
#[derive(Clone, Copy)]
struct Form {
    name: &'static str,
    format: PixelFormat,
    stencil: bool,
    element: Element,
}

/// One level or slice of a depth texture.
#[derive(Clone, Copy)]
struct Held {
    form: Form,
    texture: Handle,
    place: AttachmentPlace,
    size: [u32; 2],
}

/// The bytes a depth of `element` holds `depth` as.
fn code(element: Element, depth: f32) -> Vec<u8> {
    match element {
        Element::U16 => ((depth * 65535.0).round() as u16).to_le_bytes().to_vec(),
        _ => depth.to_le_bytes().to_vec(),
    }
}

impl Held {
    /// A pass over the level or slice, its depth loaded or cleared to `clear`, its stencil to 7.
    fn pass(
        &self,
        colors: Vec<PassColor>,
        clear: Option<f32>,
        steps: Vec<RenderStep>,
    ) -> RenderWork {
        let load = match clear {
            Some(_) => LoadAction::Clear,
            None => LoadAction::Load,
        };
        let mut depth =
            PassDepth::cleared(self.texture, clear.unwrap_or(0.0).into()).placed(self.place);
        depth.load = load;
        let mut pass = RenderPass::clearing(colors).with_depth(depth);
        if self.form.stencil {
            let mut stencil = PassStencil::cleared(self.texture, 7).placed(self.place);
            stencil.load = load;
            pass = pass.with_stencil(stencil);
        }
        RenderWork::Pass(pass.drawing(steps))
    }

    /// The steps that draw at `depth` where `compare` passes, and write it, inside `over`.
    fn draws(
        &self,
        b: &mut Bench<'_>,
        colors: &[Option<ColorState>],
        (compare, depth): (CompareFunction, f32),
        over: ScissorBox,
    ) -> Result<Vec<RenderStep>, Abort> {
        let stencil = self.form.stencil.then_some(self.form.format);
        let spec = RenderPipelineSpec::new("smw_full", "smw_plain", colors)
            .depth_stencil(Some(self.form.format), stencil);
        let green: Vec<u8> = [0u16, 0x3c00, 0, 0x3c00].map(u16::to_le_bytes).concat();
        Ok(vec![
            RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?),
            RenderStep::DepthStencilState(depth_state(b, compare, true)?),
            RenderStep::vertex_buffer(b.floats(&[depth])?, 0),
            RenderStep::fragment_buffer(b.buffer(&green)?, 0),
            RenderStep::Scissor(over),
            draw(PrimitiveType::Triangle, 3),
        ])
    }

    fn whole(&self) -> ScissorBox {
        ScissorBox::new(0, 0, self.size[0].into(), self.size[1].into())
    }

    fn at(&self) -> ReadAt {
        ReadAt {
            level: self.place.level,
            slice: self.place.slice,
            depth_plane: 0,
        }
    }

    fn plane(&self) -> Plane {
        match self.form.stencil {
            true => Plane::Depth,
            false => Plane::Whole,
        }
    }

    /// `writer`'s work over the level or slice.
    fn written(&self, b: &mut Bench<'_>, writer: Writer) -> Result<RenderWork, Abort> {
        let [width, height] = self.size;
        let always = (CompareFunction::Always, NEAR);
        Ok(match writer {
            Writer::Blit => {
                let texels: Vec<u8> = (0..width * height)
                    .flat_map(|at| code(self.form.element, [FAR, NEAR][(at % width % 2) as usize]))
                    .collect();
                RenderWork::WriteTexturePlane {
                    from: b.buffer(&texels)?,
                    offset: 0,
                    row_pitch: width * self.form.element.size(),
                    size: self.size,
                    texture: self.texture,
                    plane: self.plane(),
                    at: self.at(),
                }
            }
            Writer::Clear => self.pass(Vec::new(), Some(NEAR), Vec::new()),
            Writer::Draw => {
                let steps = self.draws(b, &[], always, self.whole())?;
                self.pass(Vec::new(), None, steps)
            }
            Writer::DrawInPart => {
                let half = ScissorBox::new(1, 1, (width / 2).into(), (height / 2).into());
                let steps = self.draws(b, &[], always, half)?;
                self.pass(Vec::new(), None, steps)
            }
        })
    }

    /// A pass that loads the depth and draws where it is nearer, into a new target.
    fn tested(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        let into = b.target(&TargetSpec::read(COLOR, self.size))?;
        let colors = [Some(ColorState::new(COLOR))];
        let nearer = (CompareFunction::Less, DRAWN);
        let steps = self.draws(b, &colors, nearer, self.whole())?;
        let color = PassColor::cleared(into, [1.0, 0.0, 0.0, 1.0]);
        Ok((self.pass(vec![color], None, steps), into))
    }
}

fn one_of_three(b: &mut Bench<'_>) {
    let form = |name, format, stencil, element| Form {
        name,
        format,
        stencil,
        element,
    };
    let (depth16, depth32) = (PixelFormat::Depth16Unorm, PixelFormat::Depth32Float);
    let both = PixelFormat::Depth32FloatStencil8;
    for form in [
        form("depth16unorm", depth16, false, Element::U16),
        form("depth32float", depth32, false, Element::F32),
        form("depth32float-stencil8", both, true, Element::F32),
    ] {
        for (shape_name, sliced) in [("level", false), ("slice", true)] {
            for (name, writer) in [
                ("a-blit", Writer::Blit),
                ("a-clear", Writer::Clear),
                ("a-draw", Writer::Draw),
                ("a-draw-in-part", Writer::DrawInPart),
            ] {
                b.row(&format!("{}/{shape_name}/{name}", form.name), |b| {
                    row(b, form, sliced, writer)
                });
            }
        }
    }
}

fn row(b: &mut Bench<'_>, form: Form, sliced: bool, writer: Writer) -> Result<(), Abort> {
    let (shape, placed): (_, fn(u32) -> AttachmentPlace) = match sliced {
        true => (TargetShape::array(PLACES), AttachmentPlace::slice),
        false => (TargetShape::chain(PLACES), AttachmentPlace::level),
    };
    let texture = b.target(&TargetSpec::read(form.format, SIZE).shaped(shape))?;
    let every = [0, 1, 2].map(|at| Held {
        form,
        texture,
        place: placed(at),
        size: match sliced {
            true => SIZE,
            false => TargetShape::level_size(SIZE, at),
        },
    });
    let mut work: Vec<RenderWork> = (every.iter())
        .map(|held| held.pass(Vec::new(), Some(FAR), Vec::new()))
        .collect();
    work.push(every[1].written(b, writer)?);
    let mut shown = Vec::new();
    for (name, held) in [
        ("first", every[0]),
        ("third", every[2]),
        ("second", every[1]),
    ] {
        let (tests, into) = held.tested(b)?;
        work.push(tests);
        shown.push((name, held, into));
    }
    b.render(&work)?;
    for (name, held, into) in shown {
        b.shows_texels(&format!("{name}/drawn"), into, held.size, Element::U8, 4)?;
        let at = (held.at(), held.plane());
        let depths = b.texels_at(texture, at, held.size, form.element, 1)?;
        b.shows(&format!("{name}/depth"), depths, form.element, held.size[0]);
        if form.stencil {
            let at = (held.at(), Plane::Stencil);
            let stencils = b.texels_at(texture, at, held.size, Element::U8, 1)?;
            b.shows(
                &format!("{name}/stencil"),
                stencils,
                Element::U8,
                held.size[0],
            );
        }
    }
    Ok(())
}
