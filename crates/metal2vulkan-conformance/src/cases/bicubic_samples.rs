//! `bicubic-samples-*`: Metal's bicubic filter by the forms of a sample and by the stages that take
//! one.
//!
//! - `bicubic-samples-by-form`: a kernel samples one point of a one-level 2D texture implicitly, at
//!   two levels of detail, with a bias to either side, with gradients and with a texel offset, and
//!   samples a 2D array's second slice and a 1D texture.
//! - `bicubic-samples-in-a-draw`: a fragment function's implicit sample, a quarter texel a pixel and
//!   two texels a pixel, and a vertex function's.
//! - `bicubic-samples-mirrored-and-held`: a 1D texture through a mirroring sampler, a sample with a
//!   texel offset on a mirrored axis, a gather through one, and a texture an argument buffer holds,
//!   each a kernel of `bicubic_asked`.
//! - `bicubic-samples-of-other-forms`: a 3D texture, a texel offset each thread computes, and a
//!   texture at a computed place of an argument buffer's array, each a kernel of
//!   `bicubic_other_forms`.
//! - `bicubic-samples-of-chroma-pairs`: a 4:2:2 texture through constexpr samplers that hold
//!   the edge and that repeat.
//!
//! `bicubic-texel-classes` compares the filter's own arithmetic over many points and formats. Here
//! every texel is an integer below 4, and every point lies at a texel's center, half a texel from it
//! on either axis, or a quarter on one. Each sum is then a number a `half` holds, which is what
//! Metal rounds a sum of an `RGBA16Float` texture's texels to. The functions are the owned fixtures
//! `bcu_forms`, `bcu_fragment`, `bcu_vertex`, `bicubic_asked` and `bicubic_other_forms`.

use crate::case::{Abort, ArgumentSlot, Case, Handle};
use crate::cases::half_storage_writes::half_toward_zero;
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    // The runtime computes the filter in the shader and announces that its arithmetic is its own.
    const NOTICE: &[Degradation] = &[Degradation::BicubicFilterArithmetic];
    // A view of a buffer or a texture may keep the offset Metal drops at its base level.
    const ASKED: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::ViewBaseTexelOffset,
    ];
    const DRAWN: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::DeviceInterpolation,
    ];
    vec![
        Box::new(Scene::new("bicubic-samples-by-form", by_form).announcing(NOTICE)),
        Box::new(Scene::new("bicubic-samples-in-a-draw", in_a_draw).announcing(DRAWN)),
        Box::new(Scene::new("bicubic-samples-mirrored-and-held", asked).announcing(ASKED)),
        Box::new(Scene::new("bicubic-samples-of-other-forms", other_forms).announcing(ASKED)),
        Box::new(Scene::new("bicubic-samples-of-chroma-pairs", pairs).announcing(NOTICE)),
    ]
}

/// The textures' width and height: powers of two, so that a normalized coordinate is exact.
const SIZE: [u32; 2] = [8, 4];
const FORMATS: [PixelFormat; 2] = [PixelFormat::RGBA16Float, PixelFormat::RGBA32Float];

/// `size` texels of `format`, whose values differ by `from`.
fn texels(format: PixelFormat, size: [u32; 2], from: u32) -> Vec<u8> {
    (0..size[0] * size[1])
        .flat_map(|at| {
            let (x, y) = (at % size[0], at / size[0]);
            [
                x * x + y + from,
                (x ^ y) + from,
                3 * y + from,
                5 * x + 2 * y + from,
            ]
        })
        .flat_map(|value| {
            let value = (value % 4) as f32;
            match format {
                PixelFormat::RGBA16Float => half_toward_zero(value).to_le_bytes().to_vec(),
                _ => value.to_le_bytes().to_vec(),
            }
        })
        .collect()
}

/// A texture of `format` and `texture_type`, `size` texels a slice, its slice `n` of
/// [`texels`]`(n + from)`.
fn texture(
    b: &mut Bench<'_>,
    format: PixelFormat,
    (texture_type, slices): (TextureType, u32),
    size: [u32; 2],
    from: u32,
) -> Result<Handle, Abort> {
    let bytes: Vec<Vec<u8>> = (0..slices)
        .map(|slice| texels(format, size, slice + from))
        .collect();
    let uploads: Vec<Upload<'_>> = (0..)
        .zip(&bytes)
        .map(|(slice, bytes)| {
            let row_pitch = bytes.len() as u32 / size[1];
            let upload = Upload::level_0(size, row_pitch, size[1], bytes);
            Upload { slice, ..upload }
        })
        .collect();
    b.texture(&TextureRequest {
        texture_type,
        slices,
        uploads: &uploads,
        ..TextureRequest::read_2d(format.as_raw(), size[0], size[1])
    })
}

// ---- The forms of a sample -----------------------------------------------------------------------

/// The points in texels: inside the texture, by its corners and past its edges.
const POINTS: [[f32; 2]; 8] = [
    [2.5, 1.5],
    [3.0, 2.0],
    [4.75, 1.5],
    [5.5, 2.75],
    [0.25, 0.5],
    [7.0, 3.0],
    [-1.0, 2.0],
    [9.0, 5.0],
];

/// [`POINTS`] as the normalized coordinates of a texture of [`SIZE`].
fn coordinates(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let [width, height] = SIZE.map(|side| side as f32);
    b.floats(&POINTS.map(|[x, y]| [x / width, y / height]).concat())
}

fn by_form(b: &mut Bench<'_>) {
    /// The samples a thread stores.
    const FORMS: u32 = 10;
    for format in FORMATS {
        b.row(&format!("{format:?}"), |b| {
            let kernel = b.kernel("bcu_forms", "bcu_forms")?;
            let plane = texture(b, format, (TextureType::Type2D, 1), SIZE, 0)?;
            let array = texture(b, format, (TextureType::Type2DArray, 2), SIZE, 1)?;
            let line = texture(b, format, (TextureType::Type1D, 1), [SIZE[0], 1], 3)?;
            let coordinates = coordinates(b)?;
            let length = POINTS.len() * (FORMS * 16) as usize;
            let into = b.zeroed(length)?;
            b.render(&[RenderWork::Dispatch(Dispatch {
                pipeline: kernel,
                buffers: vec![(coordinates, 0), (into, 0)],
                textures: vec![plane, array, line],
                grid: [POINTS.len() as u32, 1, 1],
                threads: [1, 1, 1],
            })])?;
            let bytes = b.read(into, length)?;
            b.shows("forms", bytes, Element::F32, 4);
            Ok(())
        });
    }
}

fn asked(b: &mut Bench<'_>) {
    for format in FORMATS {
        for entry in ["ba_line", "ba_offset", "ba_gather", "ba_held"] {
            b.row(&format!("{}/{format:?}", &entry[3..]), |b| {
                let kernel = b.kernel("shader_programs/bicubic_asked", entry)?;
                let sampled = match entry {
                    "ba_line" => texture(b, format, (TextureType::Type1D, 1), [SIZE[0], 1], 3)?,
                    _ => texture(b, format, (TextureType::Type2D, 1), SIZE, 0)?,
                };
                let length = 16 * POINTS.len();
                let into = b.zeroed(length)?;
                let mut buffers = vec![(coordinates(b)?, 0), (into, 0)];
                let mut textures = vec![sampled];
                if entry == "ba_held" {
                    textures.clear();
                    buffers.push((b.arguments(&[ArgumentSlot::Texture(sampled)])?, 0));
                }
                b.render(&[RenderWork::Dispatch(Dispatch {
                    pipeline: kernel,
                    buffers,
                    textures,
                    grid: [POINTS.len() as u32, 1, 1],
                    threads: [1, 1, 1],
                })])?;
                let bytes = b.read(into, length)?;
                b.shows("points", bytes, Element::F32, 4);
                Ok(())
            });
        }
    }
}

fn other_forms(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
    const SLICES: u32 = 4;
    for entry in ["bo_volume", "bo_offset", "bo_loaded"] {
        b.row(&entry[3..], |b| {
            let kernel = b.kernel("shader_programs/bicubic_other_forms", entry)?;
            let length = 16 * POINTS.len();
            let into = b.zeroed(length)?;
            let mut buffers = vec![(coordinates(b)?, 0), (into, 0)];
            let plane = (TextureType::Type2D, 1);
            let mut textures = Vec::new();
            match entry {
                "bo_volume" => {
                    let bytes: Vec<u8> = (0..SLICES)
                        .flat_map(|slice| texels(FORMAT, SIZE, slice))
                        .collect();
                    let slice = bytes.len() as u32 / SLICES;
                    let upload = Upload::level_0(SIZE, slice / SIZE[1], SIZE[1], &bytes);
                    textures.push(b.texture(&TextureRequest {
                        texture_type: TextureType::Type3D,
                        size: [SIZE[0], SIZE[1], SLICES],
                        uploads: &[Upload {
                            size: [SIZE[0], SIZE[1], SLICES],
                            rows: SIZE[1] * SLICES,
                            image_pitch: slice,
                            ..upload
                        }],
                        ..TextureRequest::read_2d(FORMAT.as_raw(), SIZE[0], SIZE[1])
                    })?);
                }
                "bo_offset" => textures.push(texture(b, FORMAT, plane, SIZE, 0)?),
                _ => {
                    let held = [0, 1].map(|from| texture(b, FORMAT, plane, SIZE, from));
                    let [first, second] = held;
                    let held = [first?, second?].map(ArgumentSlot::Texture);
                    buffers.push((b.arguments(&held)?, 0));
                }
            }
            b.render(&[RenderWork::Dispatch(Dispatch {
                pipeline: kernel,
                buffers,
                textures,
                grid: [POINTS.len() as u32, 1, 1],
                threads: [1, 1, 1],
            })])?;
            let bytes = b.read(into, length)?;
            b.shows("points", bytes, Element::F32, 4);
            Ok(())
        });
    }
}

// ---- The stages of a draw ------------------------------------------------------------------------

fn in_a_draw(b: &mut Bench<'_>) {
    const SIDE: u32 = 8;
    const TARGET: PixelFormat = PixelFormat::RGBA32Float;
    /// The rectangle `tob_rect` draws.
    const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
    /// Each draw's `uv = position * xy + zw`: a quarter of a texel a pixel across, from a quarter
    /// past the first edge, and a texel a pixel down; and two texels a pixel both ways, from before
    /// the first edges.
    const PLACES: [(&str, [f32; 4]); 2] = [
        ("magnified", [1.0 / 32.0, 1.0 / 4.0, 1.0 / 64.0, 0.0]),
        ("minified", [1.0 / 4.0, 1.0 / 2.0, -0.5, -1.0]),
    ];
    for format in FORMATS {
        b.row(&format!("fragment-{format:?}"), |b| {
            let vertices = b.library("tob_renders")?;
            let colors = [Some(ColorState::new(TARGET))];
            let mut spec = RenderPipelineSpec::new("tob_rect", "bcu_fragment", &colors);
            spec.vertex = StageFunction {
                library: Some(vertices),
                ..spec.vertex
            };
            let pipeline = b.pipeline("bcu_fragment", &spec)?;
            let sampled = texture(b, format, (TextureType::Type2D, 1), SIZE, 0)?;
            let corners = b.floats(&WHOLE)?;
            for (name, place) in PLACES {
                let place = b.floats(&place)?;
                let target = b.target(&TargetSpec::plain(TARGET, [SIDE; 2]))?;
                let color = PassColor::cleared(target, [0.0; 4]);
                b.render(
                    &[RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                        vec![
                            RenderStep::Pipeline(pipeline),
                            RenderStep::vertex_buffer(corners, 0),
                            RenderStep::FragmentTexture {
                                texture: sampled,
                                index: 0,
                            },
                            RenderStep::fragment_buffer(place, 0),
                            draw(PrimitiveType::Triangle, 6),
                        ],
                    ))],
                )?;
                b.shows_texels(name, target, [SIDE; 2], Element::F32, 4)?;
            }
            Ok(())
        });
    }
    // One value at the three vertices, so that no interpolation shows; the target's 16-bit floats
    // hold it.
    b.row("vertex", |b| {
        const POINTS: [[f32; 2]; 3] = [[2.5, 1.5], [3.0, 1.5], [6.5, 2.0]];
        let colors = [Some(ColorState::new(PixelFormat::RGBA16Float))];
        let spec = RenderPipelineSpec::new("bcu_vertex", "bcu_vertex_color", &colors);
        let pipeline = b.pipeline("bcu_vertex", &spec)?;
        let sampled = texture(
            b,
            PixelFormat::RGBA32Float,
            (TextureType::Type2D, 1),
            SIZE,
            0,
        )?;
        for (at, [x, y]) in POINTS.into_iter().enumerate() {
            let uv = [x / SIZE[0] as f32, y / SIZE[1] as f32];
            let points = b.floats(&[uv; 3].concat())?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA16Float, [2, 2]))?;
            let color = PassColor::cleared(target, [0.0; 4]);
            b.render(
                &[RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                    vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(points, 0),
                        RenderStep::VertexTexture {
                            texture: sampled,
                            index: 0,
                        },
                        draw(PrimitiveType::Triangle, 3),
                    ],
                ))],
            )?;
            b.shows_texels(&format!("point-{at}"), target, [2, 2], Element::F16, 4)?;
        }
        Ok(())
    });
}

// ---- Chroma pairs --------------------------------------------------------------------------------

/// Every byte is 0 or 255, so that each sum is one a `half` holds whatever codes it is made of.
fn pairs(b: &mut Bench<'_>) {
    for format in [PixelFormat::GBGR422, PixelFormat::BGRG422] {
        b.row(&format!("{format:?}"), |b| {
            let row_pitch = 2 * SIZE[0];
            let bytes: Vec<u8> = (0..row_pitch * SIZE[1])
                .map(|at| match (at * at + at / 5) % 3 {
                    0 => 255,
                    _ => 0,
                })
                .collect();
            let uploads = [Upload::level_0(SIZE, row_pitch, SIZE[1], &bytes)];
            let plane = b.texture(&TextureRequest {
                uploads: &uploads,
                ..TextureRequest::read_2d(format.as_raw(), SIZE[0], SIZE[1])
            })?;
            let points = coordinates(b)?;
            let length = 32 * POINTS.len();
            let into = b.zeroed(length)?;
            let mut steps = vec![
                ComputeStep::Pipeline(b.kernel("shader_programs/bicubic_pairs", "bp_sampled")?),
                ComputeStep::Texture {
                    texture: plane,
                    index: 0,
                },
            ];
            for (index, buffer) in (0..).zip([points, into]) {
                steps.push(ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
            steps.push(ComputeStep::DispatchThreads {
                grid: [POINTS.len() as u32, 1, 1],
                threads: [1, 1, 1],
            });
            b.compute(&steps)?;
            let bytes = b.read(into, length)?;
            b.shows("samples", bytes, Element::F32, 4);
            Ok(())
        });
    }
}
