//! Sampler states over textures of other shapes than the flat one: a 3D texture, an array, a cube and
//! an array of cubes. [`super::sampler_crossings`] and [`super::sampler_filtering`] cross the states
//! over 2D textures.
//!
//! - `sampler-modes-of-a-volume`: each address mode and border on the third axis, and three at once.
//! - `sampler-modes-of-an-array`: each mode past the edges of one slice, and layers past the last.
//! - `sampler-modes-of-a-cube`: the same modes, which a cube has no edge for, next to a face's edges,
//!   and a cube of an array.
//! - `sampler-gradients`: anisotropy beside clamps of the level, each level one value.
//! - `gathers-of-shapes`: a gather's four texels of a slice and of a face.
//! - `comparisons-of-shapes`: a comparison of each function over a slice's and a face's depths,
//!   filtered between texels, and the four comparisons of a gather.
//!
//! The texels are whole numbers and the samples lie at quarters between them, so every answer is
//! exact.
//!
//! # Why this family is safe
//!
//! Each command is one rectangle over a target of at most 32 by 1 texels, whose fragment function takes
//! one sample at a place of a buffer as long as the target.

use super::pass_company::{at_once, boxes, Drawn, FIXTURE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
    SamplerMipFilter, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    let scene =
        |name, build| Scene::new(name, build).announcing(&[Degradation::PixelSamplerScaling]);
    // Each view's components are its image's own, so a border's texel is Metal's.
    let bordered = |name, build| {
        Scene::new(name, build).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::SwizzledOpaqueBlackBorder,
        ])
    };
    vec![
        bordered("sampler-modes-of-a-volume", volumes),
        bordered("sampler-modes-of-an-array", arrays),
        Scene::new("sampler-modes-of-a-cube", cubes),
        scene("sampler-gradients", gradients),
        scene("gathers-of-shapes", gathers),
        Scene::new("comparisons-of-shapes", comparisons).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::RestrictedDepthRange,
            Degradation::RestrictedDepthUpload,
        ]),
    ]
}

/// The side of every level 0.
const SIDE: u32 = 4;
const LINEAR: SamplerMinMagFilter = SamplerMinMagFilter::Linear;
const NEAREST: SamplerMinMagFilter = SamplerMinMagFilter::Nearest;
const MODES: [(&str, SamplerAddressMode); 6] = [
    ("clamp-to-edge", SamplerAddressMode::ClampToEdge),
    (
        "mirror-clamp-to-edge",
        SamplerAddressMode::MirrorClampToEdge,
    ),
    ("repeat", SamplerAddressMode::Repeat),
    ("mirror-repeat", SamplerAddressMode::MirrorRepeat),
    ("clamp-to-zero", SamplerAddressMode::ClampToZero),
    (
        "clamp-to-border-color",
        SamplerAddressMode::ClampToBorderColor,
    ),
];

/// A place a texture is sampled at.
#[derive(Clone, Copy, Default)]
pub(super) struct Place {
    at: [f32; 4],
    layer: f32,
    lod: f32,
    reference: f32,
}

impl Place {
    pub(super) fn at(at: [f32; 3]) -> Self {
        Self {
            at: [at[0], at[1], at[2], 0.0],
            ..Self::default()
        }
    }

    pub(super) fn of_layer(mut self, layer: u32) -> Self {
        self.layer = layer as f32;
        self
    }

    pub(super) fn of_level(mut self, level: u32) -> Self {
        self.lod = level as f32;
        self
    }

    fn against(mut self, reference: f32) -> Self {
        self.reference = reference;
        self
    }
}

/// The texture `texture_type` of `format`, `slices` of [`SIDE`] by [`SIDE`] by `planes` texels, texel
/// `n` of it `texel(n)`.
fn texture(
    b: &mut Bench<'_>,
    texture_type: TextureType,
    format: PixelFormat,
    slices: u32,
    planes: u32,
    texel: impl Fn(u32) -> f32,
) -> Result<Handle, Abort> {
    let area = SIDE * SIDE;
    let bytes: Vec<Vec<u8>> = (0..slices * planes)
        .map(|at| {
            (at * area..(at + 1) * area)
                .flat_map(|n| texel(n).to_le_bytes())
                .collect()
        })
        .collect();
    let uploads: Vec<Upload<'_>> = (0u32..)
        .zip(&bytes)
        .map(|(at, bytes)| {
            let mut upload = Upload::level_0([SIDE, SIDE], 4 * SIDE, SIDE, bytes);
            match planes {
                1 => upload.slice = at,
                _ => upload.origin[2] = at,
            }
            upload
        })
        .collect();
    let mut request = TextureRequest::read_2d(format.as_raw(), SIDE, SIDE).loaded(&uploads);
    request.texture_type = texture_type;
    request.size[2] = planes;
    request.slices = match texture_type {
        TextureType::Cube => 1,
        TextureType::CubeArray => slices / 6,
        _ => slices,
    };
    b.texture(&request)
}

/// Emit at `name` what `fragment` returns of `texture` through `sampler` at each of `places`.
pub(super) fn shows(
    b: &mut Bench<'_>,
    name: &str,
    fragment: &str,
    sampled: (Handle, &SamplerSpec),
    places: &[Place],
) -> Result<(), Abort> {
    let floats = (PixelFormat::RGBA32Float, Element::F32);
    shows_as(b, name, fragment, sampled, places, floats)
}

/// [`shows`] by way of a target of another `format` of four channels, each an `element`.
pub(super) fn shows_as(
    b: &mut Bench<'_>,
    name: &str,
    fragment: &str,
    (texture, sampler): (Handle, &SamplerSpec),
    places: &[Place],
    (format, element): (PixelFormat, Element),
) -> Result<(), Abort> {
    let size = [places.len() as u32, 1];
    let target = b.target(&TargetSpec::read(format, size))?;
    let colors = [Some(ColorState::new(format))];
    let spec = RenderPipelineSpec::new("pc_boxes", fragment, &colors);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let sampler = b.sampler(sampler)?;
    let words: Vec<f32> = places
        .iter()
        .flat_map(|place| {
            let [x, y, z, w] = place.at;
            [x, y, z, w, place.layer, place.lod, place.reference, 0.0]
        })
        .collect();
    let held = boxes(b, size, &[Drawn::whole(size, 0)])?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::FragmentTexture { texture, index: 0 },
        RenderStep::FragmentSampler { sampler, index: 0 },
        RenderStep::fragment_buffer(b.floats(&words)?, 0),
    ];
    steps.extend(at_once(held, 1));
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps);
    b.render(&[RenderWork::Pass(pass)])?;
    b.shows_texels(name, target, size, element, 4)
}

/// The coordinate `quarters` quarters of a texel from the texture's edge.
fn along(quarters: i32) -> f32 {
    quarters as f32 / (4 * SIDE) as f32
}

/// The coordinates the modes are put to on an axis: inside, beside each edge and far past it.
const ACROSS: [i32; 10] = [6, 1, -1, -3, -6, 15, 17, 19, 22, -21];

fn volumes(b: &mut Bench<'_>) {
    let made = |b: &mut Bench<'_>| {
        texture(
            b,
            TextureType::Type3D,
            PixelFormat::R32Float,
            1,
            SIDE,
            |n| (n + 1) as f32,
        )
    };
    let along_r: Vec<Place> = (ACROSS.iter())
        .map(|&at| Place::at([along(6), along(10), along(at)]))
        .collect();
    let every: Vec<Place> = (ACROSS.iter().enumerate())
        .map(|(at, &x)| {
            let (y, z) = (
                ACROSS[(at + 3) % ACROSS.len()],
                ACROSS[(at + 7) % ACROSS.len()],
            );
            Place::at([along(x), along(y), along(z)])
        })
        .collect();
    for (at, (name, mode)) in MODES.into_iter().enumerate() {
        b.row(name, |b| {
            let texture = made(b)?;
            for (filter_name, filter) in [("nearest", NEAREST), ("linear", LINEAR)] {
                let mut sampler = SamplerSpec::filtered(filter);
                sampler.r_address_mode = mode;
                let site = format!("{filter_name}-r");
                shows(b, &site, "pc_at_volume", (texture, &sampler), &along_r)?;
                sampler.s_address_mode = MODES[(at + 1) % MODES.len()].1;
                sampler.t_address_mode = MODES[(at + 3) % MODES.len()].1;
                let site = format!("{filter_name}-three");
                shows(b, &site, "pc_at_volume", (texture, &sampler), &every)?;
            }
            Ok(())
        });
    }
    for (name, color) in BORDERS {
        b.row(name, |b| {
            let texture = made(b)?;
            let mut sampler = SamplerSpec::filtered(LINEAR);
            sampler.r_address_mode = SamplerAddressMode::ClampToBorderColor;
            sampler.border_color = color;
            shows(b, "linear-r", "pc_at_volume", (texture, &sampler), &along_r)
        });
    }
}

const BORDERS: [(&str, SamplerBorderColor); 2] = [
    ("opaque-black", SamplerBorderColor::OpaqueBlack),
    ("opaque-white", SamplerBorderColor::OpaqueWhite),
];

fn arrays(b: &mut Bench<'_>) {
    const SLICES: u32 = 3;
    let made = |b: &mut Bench<'_>| {
        let kind = TextureType::Type2DArray;
        texture(b, kind, PixelFormat::R32Float, SLICES, 1, |n| {
            (n + 1) as f32
        })
    };
    let places: Vec<Place> = (0u32..)
        .zip(ACROSS)
        .flat_map(|(at, x)| {
            let y = ACROSS[(at as usize + 4) % ACROSS.len()];
            // The layers past the last are the last's.
            [at % SLICES, at].map(|layer| Place::at([along(x), along(y), 0.0]).of_layer(layer))
        })
        .collect();
    let borders = (BORDERS.iter())
        .map(|&(name, color)| (name, SamplerAddressMode::ClampToBorderColor, color));
    let modes =
        (MODES.iter()).map(|&(name, mode)| (name, mode, SamplerBorderColor::TransparentBlack));
    for (name, mode, color) in modes.chain(borders) {
        b.row(name, |b| {
            let texture = made(b)?;
            for (site, filter) in [("nearest", NEAREST), ("linear", LINEAR)] {
                let mut sampler = SamplerSpec::filtered(filter).addressed(mode);
                sampler.border_color = color;
                // The third mode is no layer's.
                sampler.r_address_mode = SamplerAddressMode::Repeat;
                shows(b, site, "pc_at_array", (texture, &sampler), &places)?;
            }
            Ok(())
        });
    }
}

/// The directions into a cube: for each face, its middle and quarters beside three of its edges.
fn directions() -> Vec<[f32; 3]> {
    // Across and down a face, from -1 to 1.
    const ON: [[f32; 2]; 4] = [
        [0.125, -0.375],
        [0.9375, 0.25],
        [-0.25, -0.9375],
        [-0.9375, 0.375],
    ];
    (0..6)
        .flat_map(|face| {
            ON.map(|[u, v]| match face {
                0 => [1.0, -v, -u],
                1 => [-1.0, -v, u],
                2 => [u, 1.0, v],
                3 => [u, -1.0, -v],
                4 => [u, -v, 1.0],
                _ => [-u, -v, -1.0],
            })
        })
        .collect()
}

fn cubes(b: &mut Bench<'_>) {
    for (name, mode) in MODES {
        b.row(name, |b| {
            let kind = TextureType::Cube;
            let one = texture(b, kind, PixelFormat::R32Float, 6, 1, |n| (n + 1) as f32)?;
            let kind = TextureType::CubeArray;
            let two = texture(b, kind, PixelFormat::R32Float, 12, 1, |n| (n + 1) as f32)?;
            let places: Vec<Place> = directions().into_iter().map(Place::at).collect();
            let layered: Vec<Place> = (0u32..)
                .zip(&places)
                .map(|(at, place)| place.of_layer(at % 3))
                .collect();
            for (filter_name, filter) in [("nearest", NEAREST), ("linear", LINEAR)] {
                let mut sampler = SamplerSpec::filtered(filter).addressed(mode);
                sampler.r_address_mode = mode;
                sampler.border_color = SamplerBorderColor::OpaqueWhite;
                shows(b, filter_name, "pc_at_cube", (one, &sampler), &places)?;
                let site = format!("{filter_name}-of-an-array");
                shows(b, &site, "pc_at_cubes", (two, &sampler), &layered)?;
            }
            Ok(())
        });
    }
}

fn gradients(b: &mut Bench<'_>) {
    const SIDES: u32 = 16;
    const LEVELS: u32 = 5;
    /// The gradients along x and along y, in texels.
    const ASKED: [[f32; 4]; 8] = [
        [1.0, 0.0, 0.0, 1.0],
        [4.0, 0.0, 0.0, 4.0],
        [8.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 8.0, 0.0],
        [8.0, 0.0, 0.0, 2.0],
        [0.0, 16.0, 1.0, 0.0],
        [16.0, 0.0, 0.0, 16.0],
        [4.0, 0.0, 0.0, 1.0],
    ];
    for anisotropy in [1, 2, 4, 16] {
        for (name, min, max) in [
            ("open", 0.0, f32::MAX),
            ("from-1-to-2", 1.0, 2.0),
            ("at-3", 3.0, 3.0),
        ] {
            b.row(&format!("{anisotropy}/{name}"), |b| {
                let bytes: Vec<Vec<u8>> = (0..LEVELS)
                    .map(|level| {
                        let side = SIDES >> level;
                        let texel = (level as f32 + 1.0).to_le_bytes();
                        texel.repeat((side * side) as usize)
                    })
                    .collect();
                let uploads: Vec<Upload<'_>> = (0u32..)
                    .zip(&bytes)
                    .map(|(level, bytes)| {
                        let side = SIDES >> level;
                        let mut upload = Upload::level_0([side, side], 4 * side, side, bytes);
                        upload.level = level;
                        upload
                    })
                    .collect();
                let format = PixelFormat::R32Float.as_raw();
                let request = TextureRequest::read_2d(format, SIDES, SIDES)
                    .levels(LEVELS)
                    .loaded(&uploads);
                let texture = b.texture(&request)?;
                let mut sampler = SamplerSpec::filtered(LINEAR);
                sampler.mip_filter = SamplerMipFilter::Nearest;
                sampler.max_anisotropy = anisotropy;
                (sampler.lod_min_clamp, sampler.lod_max_clamp) = (min, max);
                let places = ASKED.map(|at| Place {
                    at,
                    ..Place::default()
                });
                let what = (texture, &sampler);
                shows(b, "levels", "pc_with_gradients", what, &places)
            });
        }
    }
}

/// Places of a slice whose four texels lie inside it, and beside its edges.
fn between(slices: u32) -> Vec<Place> {
    const BETWEEN: [[i32; 2]; 6] = [[7, 9], [5, 5], [11, 6], [1, 7], [15, 14], [8 + 1, 1]];
    (0..slices)
        .flat_map(|layer| {
            BETWEEN.map(|[x, y]| Place::at([along(x), along(y), 0.0]).of_layer(layer))
        })
        .collect()
}

/// Directions between four texels of one face.
fn inside_faces() -> Vec<Place> {
    let place = |[x, y, z]: [f32; 3]| Place::at([x, y, z]);
    (0..6)
        .flat_map(|face| {
            [[0.125, -0.375], [-0.25, 0.25]].map(|[u, v]: [f32; 2]| {
                place(match face {
                    0 => [1.0, -v, -u],
                    1 => [-1.0, -v, u],
                    2 => [u, 1.0, v],
                    3 => [u, -1.0, -v],
                    4 => [u, -v, 1.0],
                    _ => [-u, -v, -1.0],
                })
            })
        })
        .collect()
}

fn gathers(b: &mut Bench<'_>) {
    b.row("array", |b| {
        let kind = TextureType::Type2DArray;
        let texture = texture(b, kind, PixelFormat::R32Float, 3, 1, |n| (n + 1) as f32)?;
        for (name, mode) in [MODES[0], MODES[2], MODES[3]] {
            let sampler = SamplerSpec::filtered(LINEAR).addressed(mode);
            let what = (texture, &sampler);
            shows(b, name, "pc_gather_array", what, &between(3))?;
        }
        Ok(())
    });
    b.row("cube", |b| {
        let kind = TextureType::Cube;
        let texture = texture(b, kind, PixelFormat::R32Float, 6, 1, |n| (n + 1) as f32)?;
        let sampler = SamplerSpec::filtered(LINEAR);
        let what = (texture, &sampler);
        shows(b, "texels", "pc_gather_cube", what, &inside_faces())
    });
}

fn comparisons(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::Depth32Float;
    /// The reference: a depth some texels hold, with some below and some above.
    const AGAINST: f32 = 0.375;
    let depth = |n: u32| ((n * 5 + n / 4) % 8) as f32 / 8.0;
    for (name, compare) in [
        ("never", CompareFunction::Never),
        ("less", CompareFunction::Less),
        ("equal", CompareFunction::Equal),
        ("less-equal", CompareFunction::LessEqual),
        ("greater", CompareFunction::Greater),
        ("not-equal", CompareFunction::NotEqual),
        ("greater-equal", CompareFunction::GreaterEqual),
        ("always", CompareFunction::Always),
    ] {
        b.row(name, |b| {
            let flat = texture(b, TextureType::Type2D, FORMAT, 1, 1, depth)?;
            let array = texture(b, TextureType::Type2DArray, FORMAT, 3, 1, depth)?;
            let cube = texture(b, TextureType::Cube, FORMAT, 6, 1, depth)?;
            let on = |places: Vec<Place>| -> Vec<Place> {
                (places.into_iter())
                    .map(|place| place.against(AGAINST))
                    .collect()
            };
            let (one, three, faces) = (on(between(1)), on(between(3)), on(inside_faces()));
            for (filter_name, filter) in [("nearest", NEAREST), ("linear", LINEAR)] {
                let mut sampler = SamplerSpec::filtered(filter);
                sampler.compare_function = compare;
                for (site, fragment, texture, places) in [
                    ("array", "pc_compare_array", array, &three),
                    ("cube", "pc_compare_cube", cube, &faces),
                    ("gather", "pc_gather_compare", flat, &one),
                    ("gather-array", "pc_gather_compare_array", array, &three),
                    ("gather-cube", "pc_gather_compare_cube", cube, &faces),
                ] {
                    let site = format!("{filter_name}-{site}");
                    shows(b, &site, fragment, (texture, &sampler), places)?;
                }
            }
            Ok(())
        });
    }
}
