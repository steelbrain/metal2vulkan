//! ASTC blocks in the faces of cubes and the planes of 3D textures.
//!
//! `astc_textures` reads each format's decode and `astc_pictures` how a program's 2D pictures follow
//! their blocks. Here the same is asked of the other types Metal makes a texture of blocks in, on a
//! device that samples the blocks and on one whose runtime keeps an unpacked image beside them.
//!
//! - `astc-cubes`: a cube of two levels and an array of two cubes, every face loaded by the host, two
//!   faces written over in part from a buffer and one from another face; the faces sampled along
//!   directions into each, nearest and at the corner four texels share, by way of a view of the second
//!   cube of the array in the sibling format too; and their blocks copied out.
//! - `astc-volumes`: a 3D texture of three levels, each loaded by the host in one call, two planes
//!   written over in part from a buffer and one from another plane, and a second one filled plane by
//!   plane from the first; texels of every plane sampled, nearest and halfway between two planes; and
//!   the blocks copied out.
//!
//! The formats are `astc_pictures`' three.
//!
//! **Tolerances.** A texel is a `float`, at most half a step of the eight bits an unpacked texel keeps
//! from Metal's, and a mean of texels as far and a step of each weight more; through the sibling format
//! a step, as the two profiles widen a block's endpoints differently. Blocks compare exactly.
//!
//! # Why this family is safe
//!
//! Each command is a blit inside its texture or one rectangle of at most 48 pixels, whose fragment
//! function takes one sample each.

use super::astc_pictures::{pool, read_and_viewed, read_within, within, Kind, KINDS};
use super::sampled_shapes::{shows, Place};
use crate::allowance::Allowance;
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{BlitPass, BlitStep, BufferRows, Plane, ReadAt, RenderWork, TexelPlace};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{SamplerMinMagFilter, SamplerMipFilter, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const NOTES: &[Degradation] = &[
        Degradation::PixelSamplerScaling,
        Degradation::CompressedTexelDecode,
    ];
    vec![
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-cubes", cubes)
            .announcing(NOTES)
            .or(cubes_bounds),
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-volumes", volumes)
            .announcing(NOTES)
            .or(volumes_bounds),
    ]
}

/// A texture of the family: its type, the size of its first level, its levels and its cubes.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    texture_type: TextureType,
    size: [u32; 3],
    levels: u32,
    cubes: u32,
}

const CUBE: Shape = Shape {
    name: "cube",
    texture_type: TextureType::Cube,
    size: [24, 24, 1],
    levels: 2,
    cubes: 1,
};
const TWO_CUBES: Shape = Shape {
    name: "two-cubes",
    texture_type: TextureType::CubeArray,
    size: [17, 17, 1],
    levels: 1,
    cubes: 2,
};
const VOLUME: Shape = Shape {
    name: "volume",
    texture_type: TextureType::Type3D,
    size: [20, 18, 6],
    levels: 3,
    cubes: 1,
};

impl Shape {
    fn deep(&self) -> bool {
        self.texture_type == TextureType::Type3D
    }

    fn level_size(&self, level: u32) -> [u32; 2] {
        [0, 1].map(|axis| (self.size[axis] >> level).max(1))
    }

    /// The faces or the planes of a level.
    fn sheets(&self, level: u32) -> u32 {
        match self.deep() {
            true => (self.size[2] >> level).max(1),
            false => 6 * self.cubes,
        }
    }

    /// Where a copy finds sheet `sheet` of `level`.
    fn at(&self, level: u32, sheet: u32) -> ReadAt {
        match self.deep() {
            true => ReadAt {
                level,
                ..ReadAt::depth_plane(sheet)
            },
            false => ReadAt::new(level, sheet),
        }
    }

    /// Every sheet of every level.
    fn each(&self) -> Vec<(ReadAt, [u32; 2])> {
        (0..self.levels)
            .flat_map(|level| (0..self.sheets(level)).map(move |sheet| (level, sheet)))
            .map(|(level, sheet)| (self.at(level, sheet), self.level_size(level)))
            .collect()
    }

    fn request(&self, kind: &Kind) -> TextureRequest<'static> {
        TextureRequest {
            texture_type: self.texture_type,
            size: self.size,
            levels: self.levels,
            slices: self.cubes,
            usage: read_and_viewed(kind.format),
            ..TextureRequest::read_2d(kind.format.as_raw(), 1, 1)
        }
    }

    /// The texture with blocks drawn by `seed` loaded by the host: a cube face by face, a volume a
    /// level a call. A row of a call's bytes is a block longer than the level's, and an image a row.
    fn loaded(
        &self,
        b: &mut Bench<'_>,
        kind: &Kind,
        pool: &[[u8; 16]],
        seed: u32,
    ) -> Result<Handle, Abort> {
        let mut parts = Vec::new();
        for level in 0..self.levels {
            let size = self.level_size(level);
            let rows = kind.across_and_down(size)[1];
            let sheets: Vec<(u32, Vec<u8>)> = (0..self.sheets(level))
                .map(|sheet| {
                    let (pitch, mut bytes) = kind.level(pool, seed + 16 * level + sheet, size, 1);
                    bytes.resize((pitch * (rows + 1)) as usize, 0);
                    (pitch, bytes)
                })
                .collect();
            let pitch = sheets[0].0;
            let sheets: Vec<Vec<u8>> = sheets.into_iter().map(|(_, bytes)| bytes).collect();
            match self.deep() {
                true => parts.push((level, 0, sheets.len() as u32, pitch, rows, sheets.concat())),
                false => parts.extend(
                    (0u32..)
                        .zip(sheets)
                        .map(|(slice, bytes)| (level, slice, 1, pitch, rows, bytes)),
                ),
            }
        }
        let uploads: Vec<Upload<'_>> = (parts.iter())
            .map(|&(level, slice, planes, pitch, rows, ref bytes)| {
                let [width, height] = self.level_size(level);
                Upload {
                    level,
                    slice,
                    size: [width, height, planes],
                    image_pitch: if self.deep() { pitch * (rows + 1) } else { 0 },
                    ..Upload::level_0([width, height], pitch, rows, bytes)
                }
            })
            .collect();
        b.texture(&self.request(kind).loaded(&uploads))
    }

    /// The copies over parts of `texture`: of blocks from a buffer over all but the first row and
    /// column of blocks of two sheets, and of a block of one sheet over another's.
    fn written_over(
        &self,
        b: &mut Bench<'_>,
        kind: &Kind,
        pool: &[[u8; 16]],
        texture: Handle,
    ) -> Result<(), Abort> {
        let size = self.level_size(0);
        let inner = [0, 1].map(|axis| size[axis] - kind.block[axis]);
        let mut steps = Vec::new();
        for (seed, sheet) in [(300, 2), (301, self.sheets(0) - 1)] {
            let (row_pitch, bytes) = kind.level(pool, seed, inner, 1);
            steps.push(BlitStep::In {
                from: BufferRows {
                    buffer: b.buffer(&bytes)?,
                    offset: 0,
                    row_pitch,
                },
                size: inner,
                into: texture,
                into_place: TexelPlace {
                    at: self.at(0, sheet),
                    origin: kind.block,
                },
                plane: Plane::Whole,
            });
        }
        steps.push(BlitStep::Across {
            from: texture,
            from_place: TexelPlace {
                at: self.at(0, 2),
                origin: kind.block,
            },
            size: kind.block,
            into: texture,
            into_place: TexelPlace::first(self.at(0, 1)),
        });
        b.render(&[RenderWork::Blit(BlitPass::new(steps))])
    }

    /// Emit at `name` the blocks of every sheet of `texture`, as a blit writes them to a buffer.
    fn shows_blocks(
        &self,
        b: &mut Bench<'_>,
        name: &str,
        texture: Handle,
        kind: &Kind,
    ) -> Result<(), Abort> {
        let each = self.each();
        let bytes_of = |size: [u32; 2]| {
            let [across, down] = kind.across_and_down(size);
            (across * kind.bytes(), across * down * kind.bytes())
        };
        let length: u32 = each.iter().map(|&(_, size)| bytes_of(size).1).sum();
        let buffer = b.zeroed(length as usize)?;
        let mut offset = 0;
        let mut steps = Vec::new();
        for (at, size) in each {
            let (row_pitch, bytes) = bytes_of(size);
            steps.push(BlitStep::Out {
                from: texture,
                from_place: TexelPlace::first(at),
                size,
                into: BufferRows {
                    buffer,
                    offset,
                    row_pitch,
                },
                plane: Plane::Whole,
            });
            offset += u64::from(bytes);
        }
        b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
        let bytes = b.read(buffer, length as usize)?;
        b.shows(name, bytes, Element::U8, kind.bytes());
        Ok(())
    }
}

/// A sampler that reads the level it is asked for, through `filter`.
fn through(filter: SamplerMinMagFilter) -> SamplerSpec {
    let mut sampler = SamplerSpec::filtered(filter);
    sampler.mip_filter = SamplerMipFilter::Nearest;
    sampler
}

const NEAREST: SamplerMinMagFilter = SamplerMinMagFilter::Nearest;
const LINEAR: SamplerMinMagFilter = SamplerMinMagFilter::Linear;

/// Texels across and down a sheet of `size` that show its blocks: of eight, one in a corner block
/// each and others between, the last on the sheet's edge.
fn texels(size: [u32; 2]) -> [[u32; 2]; 8] {
    let [width, height] = size;
    std::array::from_fn(|n| {
        let n = n as u32;
        [
            (n * 5 + n / 4) * (width - 1) / 36,
            (n * 3 % 8) * (height - 1) / 7,
        ]
    })
}

/// How many of the texels a linear sample is taken beside, a sheet.
const BESIDE: usize = 4;

// ---- Cubes ------------------------------------------------------------------------------------------

/// The direction from a cube's centre to the point `[x, y]` texels into face `face` of `side` texels.
fn toward(face: u32, [x, y]: [f32; 2], side: u32) -> [f32; 3] {
    let [u, v] = [x, y].map(|at| at * 2.0 / side as f32 - 1.0);
    match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    }
}

/// The places of the texels' centres in every face of `level` of `shape`'s cube `cube`; `beside`: of
/// the corners they share with the next ones, [`BESIDE`] of a face.
fn into_faces(shape: &Shape, level: u32, cube: u32, beside: bool) -> Vec<Place> {
    let size = shape.level_size(level);
    let (each, past) = match beside {
        true => (BESIDE, 1.0),
        false => (8, 0.5),
    };
    (0..6)
        .flat_map(|face| {
            texels(size)
                .into_iter()
                .take(each)
                .map(move |at| (face, at))
        })
        .map(|(face, at)| {
            // A corner inside the face.
            let at = at.map(|n| if beside { n.min(size[0] - 2) } else { n });
            let point = at.map(|n| n as f32 + past);
            Place::at(toward(face, point, size[0]))
                .of_layer(cube)
                .of_level(level)
        })
        .collect()
}

/// The sites of a shape's rows that hold texels: read nearest, filtered, and through a view in the
/// sibling format.
type Sites = [&'static [&'static str]; 3];

const SIBLING: &str = "cube-1-as-its-sibling";

const CUBE_SITES: Sites = [
    &["level-0", "level-1"],
    &["level-0-between", "level-1-between"],
    &[],
];
const TWO_CUBES_SITES: Sites = [&["cube-0", "cube-1"], &["cube-1-between"], &[SIBLING]];

fn cubes_bounds() -> Vec<Allowance> {
    cubes_bounds_of(&KINDS)
}

/// The bounds of [`cubes_of`]'s rows.
pub(super) fn cubes_bounds_of(kinds: &[Kind]) -> Vec<Allowance> {
    [
        bounds(kinds, CUBE_SITES, &CUBE),
        bounds(kinds, TWO_CUBES_SITES, &TWO_CUBES),
    ]
    .concat()
}

fn bounds(kinds: &[Kind], sites: Sites, shape: &Shape) -> Vec<Allowance> {
    let mut held = Vec::new();
    for kind in kinds {
        let near = kind.near();
        // A mean of texels, each axis's weight a step of 1/256 off.
        let mean = near + 2.0 / 256.0;
        let row = row(kind, shape);
        let [read, filtered, seen] = sites
            .map(|sites| -> Vec<String> { sites.iter().map(|&site| site.to_owned()).collect() });
        held.extend(read_within(&row, &read, kind.format, near));
        held.extend(within(&row, &filtered, mean));
        held.extend(read_within(&row, &seen, kind.sibling, 2.0 * near));
    }
    held
}

fn row(kind: &Kind, shape: &Shape) -> String {
    format!("{}-{}", kind.name, shape.name)
}

fn cubes(b: &mut Bench<'_>) {
    cubes_of(b, &KINDS);
}

/// The rows of `astc-cubes`, of `kinds`.
pub(super) fn cubes_of(b: &mut Bench<'_>, kinds: &[Kind]) {
    for kind in kinds {
        let pool = pool(kind.format);
        b.row(&row(kind, &CUBE), |b| {
            let cube = CUBE.loaded(b, kind, &pool, 100)?;
            CUBE.written_over(b, kind, &pool, cube)?;
            for level in 0..CUBE.levels {
                let of = |filter| (cube, through(filter));
                let (texture, sampler) = of(NEAREST);
                let places = into_faces(&CUBE, level, 0, false);
                let name = format!("level-{level}");
                shows(b, &name, "pc_at_cube", (texture, &sampler), &places)?;
                let (texture, sampler) = of(LINEAR);
                let places = into_faces(&CUBE, level, 0, true);
                let name = format!("level-{level}-between");
                shows(b, &name, "pc_at_cube", (texture, &sampler), &places)?;
            }
            CUBE.shows_blocks(b, "blocks", cube, kind)
        });
        b.row(&row(kind, &TWO_CUBES), |b| {
            let cubes = TWO_CUBES.loaded(b, kind, &pool, 200)?;
            let parent = ParentShape {
                texture_type: TextureType::CubeArray,
                slices: 12,
                ..ParentShape::texture_2d(kind.format, 1)
            };
            // Made before the copies, as a program makes its views once.
            let view = ViewRequest::whole(ViewCall::LevelsSlices, &parent, kind.sibling).slices(
                TextureType::Cube,
                6,
                6,
            );
            let sibling = b.view(cubes, &view)?;
            TWO_CUBES.written_over(b, kind, &pool, cubes)?;
            let nearest = through(NEAREST);
            for cube in 0..TWO_CUBES.cubes {
                let places = into_faces(&TWO_CUBES, 0, cube, false);
                let name = format!("cube-{cube}");
                shows(b, &name, "pc_at_cubes", (cubes, &nearest), &places)?;
            }
            let places = into_faces(&TWO_CUBES, 0, 1, true);
            let linear = through(LINEAR);
            shows(
                b,
                "cube-1-between",
                "pc_at_cubes",
                (cubes, &linear),
                &places,
            )?;
            let places = into_faces(&TWO_CUBES, 0, 0, false);
            shows(b, SIBLING, "pc_at_cube", (sibling, &nearest), &places)?;
            TWO_CUBES.shows_blocks(b, "blocks", cubes, kind)
        });
    }
}

// ---- Volumes ----------------------------------------------------------------------------------------

/// The places of the texels' centres in every plane of `level` of [`VOLUME`]; `beside`: halfway
/// between each plane and the next, [`BESIDE`] of a plane.
fn into_planes(level: u32, beside: bool) -> Vec<Place> {
    let [width, height] = VOLUME.level_size(level);
    let planes = VOLUME.sheets(level);
    let (each, past, last) = match beside {
        true => (BESIDE, 1.0, planes - 1),
        false => (8, 0.5, planes),
    };
    (0..last)
        .flat_map(|plane| {
            let texels = texels([width, height]).into_iter().take(each);
            texels.map(move |at| (plane, at))
        })
        .map(|(plane, [x, y])| {
            let at = [
                (x as f32 + 0.5) / width as f32,
                (y as f32 + 0.5) / height as f32,
                (plane as f32 + past) / planes as f32,
            ];
            Place::at(at).of_level(level)
        })
        .collect()
}

const VOLUME_SITES: Sites = [
    &[
        "level-0",
        "level-1",
        "level-2",
        "second-level-0",
        "second-level-1",
    ],
    &["level-0-between", "level-1-between"],
    &[],
];

fn volumes_bounds() -> Vec<Allowance> {
    bounds(&KINDS, VOLUME_SITES, &VOLUME)
}

fn volumes(b: &mut Bench<'_>) {
    for kind in &KINDS {
        let pool = pool(kind.format);
        b.row(&row(kind, &VOLUME), |b| {
            let volume = VOLUME.loaded(b, kind, &pool, 400)?;
            VOLUME.written_over(b, kind, &pool, volume)?;
            let (nearest, linear) = (through(NEAREST), through(LINEAR));
            for level in 0..VOLUME.levels {
                let places = into_planes(level, false);
                let name = format!("level-{level}");
                shows(b, &name, "pc_at_volume", (volume, &nearest), &places)?;
                let places = into_planes(level, true);
                // The last level has one plane.
                if !places.is_empty() {
                    let name = format!("level-{level}-between");
                    shows(b, &name, "pc_at_volume", (volume, &linear), &places)?;
                }
            }
            VOLUME.shows_blocks(b, "blocks", volume, kind)?;

            // Every plane into another texture, in the order opposite to the first's.
            let second = b.texture(&VOLUME.request(kind).private())?;
            let steps = (VOLUME.each().into_iter())
                .map(|(from, size)| {
                    let last = VOLUME.sheets(from.level) - 1;
                    let into = VOLUME.at(from.level, last - from.depth_plane);
                    BlitStep::Across {
                        from: volume,
                        from_place: TexelPlace::first(from),
                        size,
                        into: second,
                        into_place: TexelPlace::first(into),
                    }
                })
                .collect();
            b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
            for level in 0..2 {
                let places = into_planes(level, false);
                let name = format!("second-level-{level}");
                shows(b, &name, "pc_at_volume", (second, &nearest), &places)?;
            }
            VOLUME.shows_blocks(b, "second-blocks", second, kind)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The texels a sheet shows lie in several of its blocks, a corner one among them, for every kind
    /// and every first level, and each in the sheet.
    #[test]
    fn the_texels_lie_in_several_blocks() {
        for kind in &KINDS {
            for shape in [CUBE, TWO_CUBES, VOLUME] {
                let [width, height] = shape.level_size(0);
                let at = texels([width, height]);
                assert!(at.iter().all(|&[x, y]| x < width && y < height));
                let blocks: BTreeSet<[u32; 2]> = (at.iter())
                    .map(|&[x, y]| [x / kind.block[0], y / kind.block[1]])
                    .collect();
                assert!(blocks.contains(&[0, 0]), "{} {}", kind.name, shape.name);
                assert!(blocks.len() >= 5, "{} {}", kind.name, shape.name);
            }
        }
    }

    /// Each shape holds a block past the first row and column of each kind, which the copies over its
    /// parts write, and one of its levels ends inside a block.
    #[test]
    fn the_shapes_hold_what_is_written_over() {
        for kind in &KINDS {
            for shape in [CUBE, TWO_CUBES, VOLUME] {
                let what = format!("{} {}", kind.name, shape.name);
                let whole = (0..2).all(|axis| shape.size[axis] >= 2 * kind.block[axis]);
                assert!(whole && shape.sheets(0) > 3, "{what}");
            }
            for shape in [TWO_CUBES, VOLUME] {
                let ragged = (0..shape.levels).any(|level| {
                    let size = shape.level_size(level);
                    (0..2).any(|axis| !size[axis].is_multiple_of(kind.block[axis]))
                });
                assert!(ragged, "{} {}", kind.name, shape.name);
            }
        }
    }
}
