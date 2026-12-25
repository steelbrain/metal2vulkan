//! What render passes and shaders' writes leave in textures over a surface's planes, in each format a
//! window or a video frame is kept in.
//!
//! - `surface-targets-of-each-format`: a texture over a surface of one plane, in each format a
//!   compositor draws into. A pass that loads it keeps the surface's texels around its draw, one that
//!   clears it leaves the clear's, and the next command buffer loads what the last one stored.
//! - `surface-planes-of-a-video-frame`: a texture over each plane of a 4:2:0 surface, `R8Unorm` and
//!   `RG8Unorm` or `R16Unorm` and `RG16Unorm`. A pass into one plane leaves the other's codes, and one
//!   command buffer draws both from pictures.
//! - `surface-writes-from-shaders`: a kernel's writes of a surface's every texel and of a part, and a
//!   fragment function's inside a scissor, over surfaces of one plane and over the planes of a 4:2:0
//!   one.
//!
//! On the runtime's side a buffer stands for the surface, and each texture lies over the buffer
//! ([`PlaneTexels`], [`VideoPlane`]). No row shows a byte past a plane's own texels or the
//! two bits of a `BGR10_XR` word that no channel holds: what lies there is each GPU's own.
//!
//! Every value drawn is a code of its format or lies well inside the step around one, so no answer
//! rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel or a rectangle of at most 32 by 16 pixels,
//! over surfaces of 6 KiB at most, and each pass has one attachment.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, OverBuffer, PassColor, PlaneTexels, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetSpec, VideoPlane,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("surface-targets-of-each-format", each_format),
        Scene::new("surface-planes-of-a-video-frame", video_frame),
        Scene::new("surface-writes-from-shaders", shader_writes),
    ]
}

/// The fixture whose rectangle every draw is.
const FIXTURE: &str = "tob_renders";
/// The corners of the whole target.
const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
/// The bytes from one row of a surface to the next.
const PITCH: u32 = 256;

/// The `length` bytes a surface or a picture holds: each below 0x40, so that every half is finite and
/// the two bits an extended-range word leaves unused are 0.
pub(super) fn pattern(length: u32, seed: u32) -> Vec<u8> {
    (0..length)
        .map(|at| ((at * (2 * seed + 1) + at / 61 + seed) & 0x3f) as u8)
        .collect()
}

/// A pass over `target` that draws `box_` of it: a pipeline, a vertex buffer of corners, and what
/// `with` binds.
fn drawn(
    color: PassColor,
    pipeline: Handle,
    corners: Handle,
    with: RenderStep,
    box_: ScissorBox,
) -> RenderWork {
    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(corners, 0),
        with,
        RenderStep::Scissor(box_),
        draw(PrimitiveType::Triangle, 6),
    ]))
}

// ---- Each format a compositor draws into ---------------------------------------------------------

/// The sides of the surface.
const SIZE: [u32; 2] = [24, 10];

/// A format, the elements of a texel and the two colours drawn into it.
struct Kept {
    name: &'static str,
    format: PixelFormat,
    element: Element,
    lanes: u32,
    colors: [[f32; 4]; 2],
}

/// Quarters: no half code of 8 or of 10 bits, by the sRGB curve neither.
const QUARTERS: [[f32; 4]; 2] = [[0.25, 0.75, 1.0, 1.0], [1.0, 0.25, 0.0, 0.0]];
/// Fifths: codes of an extended-range word, whose quarters fall between two.
const FIFTHS: [[f32; 4]; 2] = [[0.2, 0.6, 1.0, 1.0], [1.0, 0.4, 0.0, 1.0]];

const KEPT: [Kept; 6] = [
    kept("bgra8", PixelFormat::BGRA8Unorm, Element::U8, 4, QUARTERS),
    kept(
        "bgra8-srgb",
        PixelFormat::BGRA8UnormSRGB,
        Element::U8,
        4,
        QUARTERS,
    ),
    kept(
        "bgr10a2",
        PixelFormat::BGR10A2Unorm,
        Element::U32,
        1,
        QUARTERS,
    ),
    kept(
        "rgb10a2",
        PixelFormat::RGB10A2Unorm,
        Element::U32,
        1,
        QUARTERS,
    ),
    kept(
        "rgba16f",
        PixelFormat::RGBA16Float,
        Element::U16,
        4,
        QUARTERS,
    ),
    kept("bgr10xr", PixelFormat::BGR10XR, Element::U32, 1, FIFTHS),
];

const fn kept(
    name: &'static str,
    format: PixelFormat,
    element: Element,
    lanes: u32,
    colors: [[f32; 4]; 2],
) -> Kept {
    Kept {
        name,
        format,
        element,
        lanes,
        colors,
    }
}

fn each_format(b: &mut Bench<'_>) {
    for kept in &KEPT {
        for (load, loads) in [("loaded", true), ("cleared", false)] {
            b.row(&format!("{}/{load}", kept.name), |b| {
                let texel = kept.lanes * kept.element.size();
                let surface = b.buffer(&pattern(PITCH * SIZE[1], 1))?;
                let row = u64::from(texel * SIZE[0]);
                let over = OverBuffer::new(surface, 0, u64::from(PITCH), row)
                    .of_a_surface(PlaneTexels { size: SIZE, texel });
                let target = b.target(&TargetSpec::read(kept.format, SIZE).over_buffer(over))?;
                let colors = [Some(ColorState::new(kept.format))];
                let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let corners = b.floats(&WHOLE)?;
                let first = b.floats(&kept.colors[0])?;
                let second = b.floats(&kept.colors[1])?;
                let shows = |b: &mut Bench<'_>, name: &str| -> Result<(), Abort> {
                    let mut texels = b.texels(target, SIZE, kept.element, kept.lanes)?;
                    if kept.format == PixelFormat::BGR10XR {
                        // The word's two bits of no channel, the top ones.
                        let (words, _) = texels.as_chunks_mut::<4>();
                        words.iter_mut().for_each(|word| word[3] &= 0x3f);
                    }
                    b.shows(name, texels, kept.element, SIZE[0] * kept.lanes);
                    Ok(())
                };
                shows(b, "as-made")?;
                let color = match loads {
                    true => PassColor::loaded(target),
                    false => PassColor::cleared(target, [0.0, 1.0, 0.0, 1.0]),
                };
                let step = RenderStep::fragment_buffer(first, 0);
                let box_ = ScissorBox::new(3, 2, 13, 5);
                b.render(&[drawn(color, pipeline, corners, step, box_)])?;
                shows(b, "drawn")?;
                let step = RenderStep::fragment_buffer(second, 0);
                let box_ = ScissorBox::new(11, 4, 13, 6);
                let color = PassColor::loaded(target);
                b.render(&[drawn(color, pipeline, corners, step, box_)])?;
                shows(b, "drawn-again")
            });
        }
    }
}

// ---- The two planes of a video frame -------------------------------------------------------------

/// The picture's sides.
const PICTURE: [u32; 2] = [32, 16];
/// Where chroma begins: behind luma's rows.
const CHROMA_AT: u32 = PITCH * PICTURE[1];

/// A 4:2:0 surface: its name, its OSType, its bytes a code, the format of a texture over each plane,
/// and the elements of a texel.
type Surface = (&'static str, [u8; 4], u32, [PixelFormat; 2], Element);

const SURFACES: [Surface; 2] = [
    (
        "8-bit",
        *b"420v",
        1,
        [PixelFormat::R8Unorm, PixelFormat::RG8Unorm],
        Element::U8,
    ),
    (
        "10-bit",
        *b"x420",
        2,
        [PixelFormat::R16Unorm, PixelFormat::RG16Unorm],
        Element::U16,
    ),
];

/// The sides of plane `at`.
const fn sides(at: usize) -> [u32; 2] {
    [PICTURE[0] >> at, PICTURE[1] >> at]
}

fn video_frame(b: &mut Bench<'_>) {
    for (name, ostype, code, formats, element) in SURFACES {
        let planes = |b: &mut Bench<'_>| -> Result<[Handle; 2], Abort> {
            let surface = b.buffer(&pattern(CHROMA_AT + PITCH * sides(1)[1], 2))?;
            let mut made = [Handle(0); 2];
            for (at, made) in made.iter_mut().enumerate() {
                let video = VideoPlane {
                    ostype,
                    size: PICTURE,
                    code,
                    planes: [
                        (0, u64::from(PITCH)),
                        (u64::from(CHROMA_AT), u64::from(PITCH)),
                    ],
                    plane: at as u32,
                };
                let over = OverBuffer::of_a_video_surface(surface, video);
                *made = b.target(&TargetSpec::read(formats[at], sides(at)).over_buffer(over))?;
            }
            Ok(made)
        };
        let shows = |b: &mut Bench<'_>, name: &str, made: [Handle; 2]| -> Result<(), Abort> {
            for (at, plane) in ["luma", "chroma"].into_iter().enumerate() {
                let lanes = 1 + at as u32;
                b.shows_texels(
                    &format!("{name}/{plane}"),
                    made[at],
                    sides(at),
                    element,
                    lanes,
                )?;
            }
            Ok(())
        };
        // One pass into plane `at`, of the texels of a picture of the plane's sides.
        let from_a_picture = |b: &mut Bench<'_>,
                              made: [Handle; 2],
                              at: usize,
                              loads: bool|
         -> Result<RenderWork, Abort> {
            let [width, height] = sides(at);
            let picture = b.target(&TargetSpec::read(PixelFormat::RGBA8Unorm, sides(at)))?;
            let texels = b.buffer(&pattern(4 * width * height, 3 + at as u32))?;
            b.render(&[RenderWork::WriteTexture {
                from: texels,
                offset: 0,
                row_pitch: 4 * width,
                size: sides(at),
                texture: picture,
            }])?;
            let colors = [Some(ColorState::new(formats[at]))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let corners = b.floats(&WHOLE)?;
            let color = match loads {
                true => PassColor::loaded(made[at]),
                false => PassColor::cleared(made[at], [1.0, 1.0, 0.0, 0.0]),
            };
            let (x, y) = (u64::from(width / 4), u64::from(height / 4));
            Ok(drawn(
                color,
                pipeline,
                corners,
                RenderStep::FragmentTexture {
                    texture: picture,
                    index: 0,
                },
                ScissorBox::new(x, y, 2 * x, 3 * y),
            ))
        };
        for (which, plane, at) in [("into-luma", "loaded", 0), ("into-chroma", "loaded", 1)] {
            b.row(&format!("{name}/{which}/{plane}"), |b| {
                let made = planes(b)?;
                let work = from_a_picture(b, made, at, true)?;
                b.render(&[work])?;
                shows(b, "after", made)
            });
        }
        for (load, loads) in [("loaded", true), ("cleared", false)] {
            b.row(&format!("{name}/into-both/{load}"), |b| {
                let made = planes(b)?;
                let luma = from_a_picture(b, made, 0, loads)?;
                let chroma = from_a_picture(b, made, 1, loads)?;
                b.render(&[luma, chroma])?;
                shows(b, "after", made)
            });
        }
    }
}

// ---- Writes from shaders -------------------------------------------------------------------------

/// A texture shaders write: its name, its format, its sides, the elements of a texel, and the value
/// one step of a channel is.
struct Written {
    name: &'static str,
    format: PixelFormat,
    element: Element,
    lanes: u32,
    step: f32,
    /// The plane of a 4:2:0 surface it lies over, with the surface's OSType and its bytes a code;
    /// none for a surface of one plane.
    plane: Option<(u32, [u8; 4], u32)>,
}

const WRITTEN: [Written; 8] = [
    one_plane(
        "bgra8",
        PixelFormat::BGRA8Unorm,
        Element::U8,
        4,
        1.0 / 255.0,
    ),
    one_plane(
        "rgb10a2",
        PixelFormat::RGB10A2Unorm,
        Element::U32,
        1,
        1.0 / 1023.0,
    ),
    one_plane(
        "rgba16f",
        PixelFormat::RGBA16Float,
        Element::U16,
        4,
        1.0 / 64.0,
    ),
    one_plane("r32f", PixelFormat::R32Float, Element::U32, 1, 1.0 / 64.0),
    Written {
        plane: Some((0, *b"420v", 1)),
        ..one_plane("luma-8", PixelFormat::R8Unorm, Element::U8, 1, 1.0 / 255.0)
    },
    Written {
        plane: Some((1, *b"420v", 1)),
        ..one_plane(
            "chroma-8",
            PixelFormat::RG8Unorm,
            Element::U8,
            2,
            1.0 / 255.0,
        )
    },
    Written {
        plane: Some((0, *b"x420", 2)),
        ..one_plane(
            "luma-10",
            PixelFormat::R16Unorm,
            Element::U16,
            1,
            64.0 / 65535.0,
        )
    },
    Written {
        plane: Some((1, *b"x420", 2)),
        ..one_plane(
            "chroma-10",
            PixelFormat::RG16Unorm,
            Element::U16,
            2,
            64.0 / 65535.0,
        )
    },
];

const fn one_plane(
    name: &'static str,
    format: PixelFormat,
    element: Element,
    lanes: u32,
    step: f32,
) -> Written {
    Written {
        name,
        format,
        element,
        lanes,
        step,
        plane: None,
    }
}

impl Written {
    /// The sides of the texture.
    fn size(&self) -> [u32; 2] {
        self.plane.map_or(SIZE, |(at, ..)| sides(at as usize))
    }

    /// The texture over a new surface.
    fn made(&self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        let size = self.size();
        let pitch = u64::from(PITCH);
        let over = match self.plane {
            None => {
                let texel = self.lanes * self.element.size();
                let surface = b.buffer(&pattern(PITCH * size[1], 5))?;
                let row = u64::from(texel * size[0]);
                OverBuffer::new(surface, 0, pitch, row).of_a_surface(PlaneTexels { size, texel })
            }
            Some((plane, ostype, code)) => {
                let surface = b.buffer(&pattern(CHROMA_AT + PITCH * sides(1)[1], 5))?;
                let video = VideoPlane {
                    ostype,
                    size: PICTURE,
                    code,
                    planes: [(0, pitch), (u64::from(CHROMA_AT), pitch)],
                    plane,
                };
                OverBuffer::of_a_video_surface(surface, video)
            }
        };
        b.target(
            &TargetSpec::read(self.format, size)
                .written()
                .over_buffer(over),
        )
    }

    /// Four channels a texel, each a whole number of steps, and alpha 0 or 1.
    fn values(&self) -> Vec<f32> {
        let [width, height] = self.size();
        (0..width * height)
            .flat_map(|at| {
                let step = |times: u32| (at * times % 251) as f32 * self.step;
                [step(3), step(7), step(11), (at % 3).min(1) as f32]
            })
            .collect()
    }
}

fn shader_writes(b: &mut Bench<'_>) {
    for written in &WRITTEN {
        let size = written.size();
        for (part, grid) in [("whole", size), ("part", [size[0] / 2 + 1, size[1] / 2])] {
            b.row(&format!("{}/kernel/{part}", written.name), |b| {
                let texture = written.made(b)?;
                let pipeline = b.kernel("hsw_storage_writes", "hsw_write")?;
                let values = b.floats(&written.values())?;
                let width = b.words(&[size[0]])?;
                b.render(&[RenderWork::Dispatch(Dispatch {
                    pipeline,
                    buffers: vec![(values, 0), (width, 0)],
                    textures: vec![texture],
                    grid: [grid[0], grid[1], 1],
                    threads: [4, 2, 1],
                })])?;
                b.shows_texels("after", texture, size, written.element, written.lanes)
            });
        }
        b.row(&format!("{}/fragment", written.name), |b| {
            let texture = written.made(b)?;
            let spare = b.target(&TargetSpec::plain(PixelFormat::R8Unorm, size))?;
            let colors = [Some(ColorState::new(PixelFormat::R8Unorm))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_write", &colors);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let corners = b.floats(&WHOLE)?;
            // Pixel (x, y) writes eighths of x and y; x and y are never 4, whose half is a tie.
            b.render(&[drawn(
                PassColor::cleared(spare, [0.0; 4]),
                pipeline,
                corners,
                RenderStep::FragmentTexture { texture, index: 0 },
                ScissorBox::new(5, 1, 8, 3),
            )])?;
            b.shows_texels("after", texture, size, written.element, written.lanes)
        });
    }
}
