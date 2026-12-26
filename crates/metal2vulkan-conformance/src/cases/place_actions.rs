//! A pass's load and store actions at each place a texture has for an attachment: a slice of an
//! array, a plane of a 3D texture, a face of a cube, a level, and a level of a slice.
//! [`super::pass_sequence_actions`] crosses the actions over a flat texture.
//!
//! - `pass-actions-at-each-place`: every place cleared to a colour of its own, then two passes in a
//!   row over one of them, what the first stores and what the second loads crossed; every place is
//!   copied out, so an action given to a neighbour shows there.
//! - `pass-actions-of-samples-at-each-place`: two passes over four samples, each resolving into another
//!   place of one texture, the second loading what the first kept or clearing again.
//! - `samples-resolved-into-planes`: the same over a 3D texture, into two of its planes.
//! - `memoryless-samples-resolved-into-planes`: its passes that clear, over samples of memoryless
//!   storage, which nothing but the pass itself can resolve.
//! - `samples-resolved-into-planes-of-a-view`: `_sRGB` samples, resolved into two planes through an
//!   `_sRGB` view of a texture without the curve. Each channel is 0 or 1, exact in both.
//!
//! Each target holds whole codes and each edge lies between texels, and the samples of a texel are
//! alike, so a resolve is exact. What a pass does not store is not compared.
//!
//! # Why this family is safe
//!
//! Each command is a blit or at most two rectangles over textures of 16 by 16 texels at most.

use super::pass_company::{at_once, boxes, Drawn, FIXTURE};
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::{LoadAction, StoreAction};
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("pass-actions-at-each-place", at_each_place),
        Scene::new("pass-actions-of-samples-at-each-place", of_samples),
        Scene::new("samples-resolved-into-planes", of_planes),
        Scene::new("memoryless-samples-resolved-into-planes", of_memoryless),
        Scene::new("samples-resolved-into-planes-of-a-view", of_a_view),
    ]
}

/// The format of every target.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// A texture and the two places the passes of a row take: the level, the slice and the plane of each.
struct Shape {
    name: &'static str,
    /// The sides of level 0.
    size: [u32; 2],
    shape: TargetShape,
    places: [[u32; 3]; 2],
}

/// A texture of `texture_type` with `levels`, `slices` and `planes`.
const fn shape(
    texture_type: TextureType,
    levels: u32,
    array_length: u32,
    depth: u32,
) -> TargetShape {
    TargetShape {
        texture_type,
        levels,
        array_length,
        depth,
    }
}

const SHAPES: [Shape; 6] = [
    Shape {
        name: "slice",
        size: [16, 8],
        shape: shape(TextureType::Type2DArray, 1, 3, 1),
        places: [[0, 1, 0], [0, 2, 0]],
    },
    Shape {
        name: "plane",
        size: [16, 8],
        shape: shape(TextureType::Type3D, 1, 1, 3),
        places: [[0, 0, 1], [0, 0, 2]],
    },
    Shape {
        name: "face",
        size: [8, 8],
        shape: shape(TextureType::Cube, 1, 1, 1),
        places: [[0, 3, 0], [0, 5, 0]],
    },
    Shape {
        name: "level",
        size: [16, 16],
        shape: shape(TextureType::Type2D, 3, 1, 1),
        places: [[1, 0, 0], [1, 0, 0]],
    },
    Shape {
        name: "level-of-a-slice",
        size: [16, 16],
        shape: shape(TextureType::Type2DArray, 2, 3, 1),
        places: [[1, 2, 0], [1, 1, 0]],
    },
    Shape {
        name: "level-of-a-face",
        size: [16, 16],
        shape: shape(TextureType::Cube, 2, 1, 1),
        places: [[1, 4, 0], [1, 1, 0]],
    },
];

impl Shape {
    /// Every place of the texture: its level, its slice and its plane.
    fn places(&self) -> Vec<[u32; 3]> {
        let slices = match self.shape.texture_type {
            TextureType::Cube => 6,
            _ => self.shape.array_length,
        };
        let mut places = Vec::new();
        for level in 0..self.shape.levels {
            for slice in 0..slices {
                places.extend((0..self.shape.depth).map(|plane| [level, slice, plane]));
            }
        }
        places
    }

    /// The texture, every place of it cleared to codes of its own.
    fn made(&self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        let texture = b.target(&TargetSpec::read(FORMAT, self.size).shaped(self.shape))?;
        self.cleared(b, texture)?;
        Ok(texture)
    }

    /// Clears every place of `texture` to codes of its own.
    fn cleared(&self, b: &mut Bench<'_>, texture: Handle) -> Result<(), Abort> {
        let clears: Vec<_> = (1u32..)
            .zip(self.places())
            .map(|(at, place)| {
                let color = PassColor::cleared(texture, codes(at)).placed(attached(place));
                RenderWork::Pass(RenderPass::clearing(vec![color]))
            })
            .collect();
        b.render(&clears)
    }

    /// The sides of `place`.
    fn sides(&self, place: [u32; 3]) -> [u32; 2] {
        TargetShape::level_size(self.size, place[0])
    }

    /// Emit every place of `texture` but `without`.
    fn shows(
        &self,
        b: &mut Bench<'_>,
        texture: Handle,
        without: Option<[u32; 3]>,
    ) -> Result<(), Abort> {
        for place in self.places() {
            if without == Some(place) {
                continue;
            }
            let [level, slice, depth_plane] = place;
            let at = ReadAt {
                level,
                slice,
                depth_plane,
            };
            let size = self.sides(place);
            let bytes = b.texels_at(texture, (at, Plane::Whole), size, Element::U8, 4)?;
            let name = format!("level-{level}-slice-{slice}-plane-{depth_plane}");
            b.shows(&name, bytes, Element::U8, 4 * size[0]);
        }
        Ok(())
    }
}

/// The colour of place `at`, in codes.
fn codes(at: u32) -> [f64; 4] {
    [8 * at, 255 - 8 * at, 3 * at, 255].map(|code| f64::from(code) / 255.0)
}

/// An attachment at `place`.
fn attached([level, slice, depth_plane]: [u32; 3]) -> AttachmentPlace {
    AttachmentPlace {
        level,
        slice,
        depth_plane,
        ..AttachmentPlace::BASE
    }
}

/// An attachment of samples that resolves into `place`.
fn resolved_into([level, slice, plane]: [u32; 3]) -> AttachmentPlace {
    let mut place = AttachmentPlace::BASE.resolving_into(level, slice);
    place.resolve_depth_plane = plane;
    place
}

/// The steps that fill `at`, of a target of `size`, with the codes of `word`.
fn filled(
    b: &mut Bench<'_>,
    pipeline: Handle,
    size: [u32; 2],
    at: [u32; 4],
    word: u32,
) -> Result<Vec<RenderStep>, Abort> {
    let held = boxes(b, size, &[Drawn::new(at, 0.0, word)])?;
    let mut steps = vec![RenderStep::Pipeline(pipeline)];
    steps.extend(at_once(held, 1));
    Ok(steps)
}

fn at_each_place(b: &mut Bench<'_>) {
    use {LoadAction as L, StoreAction as S};
    /// The first pass's load and store and the second's load, and whether the second pass runs.
    const ACTIONS: [(&str, LoadAction, StoreAction, Option<LoadAction>); 6] = [
        ("load-store-load", L::Load, S::Store, Some(L::Load)),
        ("clear-store-load", L::Clear, S::Store, Some(L::Load)),
        ("load-store-clear", L::Load, S::Store, Some(L::Clear)),
        ("clear-drop-clear", L::Clear, S::DontCare, Some(L::Clear)),
        ("drop-store-load", L::DontCare, S::Store, Some(L::Load)),
        ("load-drop", L::Load, S::DontCare, None),
    ];
    for shape in &SHAPES {
        for (name, load, store, second) in ACTIONS {
            b.row(&format!("{}/{name}", shape.name), |b| {
                let texture = shape.made(b)?;
                let colors = [Some(ColorState::new(FORMAT))];
                let spec = RenderPipelineSpec::new("pc_boxes", "pc_solid", &colors);
                let solid = b.pipeline(FIXTURE, &spec)?;
                let place = shape.places[0];
                let size = shape.sides(place);
                // A target whose old texels are dropped is covered whole.
                let first_box = match load {
                    L::DontCare => [0, 0, size[0], size[1]],
                    _ => [1, 1, size[0] / 2, size[1] / 2],
                };
                let mut passes = vec![(load, store, first_box, 100)];
                passes.extend(second.map(|load| (load, S::Store, [3, 2, 4, size[1] / 2], 200)));
                let mut work = Vec::new();
                for (load, store, at, word) in passes {
                    let mut color = PassColor::cleared(texture, codes(20)).placed(attached(place));
                    (color.load, color.store) = (load, store);
                    let steps = filled(b, solid, size, at, word)?;
                    let pass = RenderPass::clearing(vec![color]).drawing(steps);
                    work.push(RenderWork::Pass(pass));
                }
                b.render(&work)?;
                shape.shows(b, texture, second.is_none().then_some(place))
            });
        }
    }
}

fn of_samples(b: &mut Bench<'_>) {
    let planes = |shape: &&Shape| shape.shape.texture_type == TextureType::Type3D;
    for shape in SHAPES.iter().filter(|shape| !planes(shape)) {
        resolved(b, shape);
    }
}

fn of_planes(b: &mut Bench<'_>) {
    let planes = |shape: &&Shape| shape.shape.texture_type == TextureType::Type3D;
    for shape in SHAPES.iter().filter(planes) {
        resolved(b, shape);
    }
}

fn of_memoryless(b: &mut Bench<'_>) {
    let planes = |shape: &&Shape| shape.shape.texture_type == TextureType::Type3D;
    for shape in SHAPES.iter().filter(planes) {
        resolves(b, shape, "resolved", false, |size| {
            TargetSpec::plain(FORMAT, size).multisampled(4).memoryless()
        });
    }
}

fn of_a_view(b: &mut Bench<'_>) {
    const ENCODED: PixelFormat = PixelFormat::RGBA8UnormSRGB;
    /// The codes of each pass, 0 or 1 a channel.
    const COLORS: [[f64; 4]; 2] = [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]];
    let planes = |shape: &&Shape| shape.shape.texture_type == TextureType::Type3D;
    for shape in SHAPES.iter().filter(planes) {
        b.row(shape.name, |b| {
            let made = TargetSpec::read(FORMAT, shape.size).shaped(shape.shape);
            let texture = b.target(&made.viewed())?;
            shape.cleared(b, texture)?;
            let view = b.view(
                texture,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: ENCODED,
                    texture_type: TextureType::Type3D,
                    first_level: 0,
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?;
            let mut work = Vec::new();
            for (place, codes) in shape.places.into_iter().zip(COLORS) {
                let size = shape.sides(place);
                let samples = b.target(&TargetSpec::plain(ENCODED, size).multisampled(4))?;
                let color = PassColor::cleared(samples, codes)
                    .resolving(view)
                    .placed(resolved_into(place))
                    .stored(StoreAction::MultisampleResolve);
                work.push(RenderWork::Pass(RenderPass::clearing(vec![color])));
            }
            b.render(&work)?;
            shape.shows(b, texture, None)
        });
    }
}

/// The two rows of `shape`, whose passes resolve into its places.
fn resolved(b: &mut Bench<'_>, shape: &Shape) {
    let samples = |size| TargetSpec::plain(FORMAT, size).multisampled(4);
    for (name, kept) in [("resolved", false), ("resolved-and-kept", true)] {
        resolves(b, shape, name, kept, samples);
    }
}

/// The row `name` of `shape`: two passes over the target `samples` gives, each resolving into
/// another of its places, the second loading what the first stored where they are `kept`.
fn resolves(
    b: &mut Bench<'_>,
    shape: &Shape,
    name: &str,
    kept: bool,
    samples: impl Fn([u32; 2]) -> TargetSpec,
) {
    b.row(&format!("{}/{name}", shape.name), |b| {
        let texture = shape.made(b)?;
        let size = shape.sides(shape.places[0]);
        let held = b.target(&samples(size))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("pc_boxes", "pc_solid", &colors).multisampled(4);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let mut work = Vec::new();
        for (turn, place) in shape.places.into_iter().enumerate() {
            let mut color = PassColor::cleared(held, codes(20 + turn as u32))
                .resolving(texture)
                .placed(resolved_into(place));
            color.store = match kept {
                true => StoreAction::StoreAndMultisampleResolve,
                false => StoreAction::MultisampleResolve,
            };
            if kept && turn > 0 {
                color.load = LoadAction::Load;
            }
            let (at, word) = match turn {
                0 => ([1, 1, size[0] / 2, size[1] / 2], 100),
                _ => ([3, 2, 4, size[1] / 2], 200),
            };
            let steps = filled(b, solid, size, at, word)?;
            let pass = RenderPass::clearing(vec![color]).drawing(steps);
            work.push(RenderWork::Pass(pass));
        }
        b.render(&work)?;
        shape.shows(b, texture, None)
    });
}
