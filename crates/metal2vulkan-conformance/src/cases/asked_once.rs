//! Questions the suite's probes asked Metal once, each as a program whose answer is replayed.
//!
//! - `words-of-16-bits-filled-read-and-blended`: colour formats of 16 bits, `R8Unorm_sRGB` and
//!   `RGB9E5Float` as targets: what a fragment function reads of the colour a draw of the same pass
//!   wrote, as `float4` and as `half4`, and what the next pass reads of it, loaded; what a blend
//!   adds; and what four samples resolve to.
//! - `rows-read-across-behind-a-barrier`: a kernel whose threads read, behind a threadgroup barrier,
//!   a word that a thread of the next row wrote, in whole and in partial threadgroups.
//! - `color-outputs-a-pipeline-takes`: whether Metal makes a render pipeline of a `float4`, `half4`,
//!   `uint4`, `int4` or `short4` output for each of twelve attachment formats.
//! - `gaps-between-rows-behind-each-writer`: a texture over a buffer whose rows lie apart, drawn
//!   into, written by a kernel, uploaded to and copied to: the buffer whole, its gaps included.
//! - `swizzled-view-drawn-into-then-read`: a target that a view of another swizzle reads, drawn into
//!   by turns.
//! - `integer-samples-drawn-then-read`: a value of its own drawn into every sample of a target of
//!   unsigned integers, in seven formats, copied to another and read a sample at a time from both.
//!
//! Every colour drawn is a code of its format.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch inside its buffers, or a draw over the target. A pipeline Metal
//! does not make is answered with an error, not with the process's end, for each pair here.

use super::frame_steps::{adding, filled, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::FIXTURE;
use crate::case::Handle;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, Dispatch, OverBuffer, PassColor, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, TextureSwizzle, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("words-of-16-bits-filled-read-and-blended", words_of_16).announcing(&[
            Degradation::UnorderedFetchWithinDraw,
            Degradation::SharedExponentKept,
        ]),
        Scene::new("rows-read-across-behind-a-barrier", rows_across),
        Scene::new("color-outputs-a-pipeline-takes", outputs),
        Scene::new("gaps-between-rows-behind-each-writer", gaps),
        Scene::new("swizzled-view-drawn-into-then-read", swizzled),
        Scene::new("integer-samples-drawn-then-read", integer_samples),
    ]
}

/// The fixture that fills colour 0 from a buffer and reads it into colour 1.
const FETCHES: &str = "pfx_fetch";
const KERNELS: &str = "examples/texel_rows";
/// What the reads are shown in: halves, which every GPU's conversion of a code rounds to alike.
const WIDE: PixelFormat = PixelFormat::RGBA16Float;
const SIZE: [u32; 2] = [16, 8];

/// A colour format of narrow channels: each channel's largest code, red first.
struct Narrow {
    name: &'static str,
    format: PixelFormat,
    bytes: u32,
    largest: [u32; 4],
}

const NARROW: [Narrow; 6] = [
    Narrow {
        name: "b5g6r5unorm",
        format: PixelFormat::B5G6R5Unorm,
        bytes: 2,
        largest: [31, 63, 31, 0],
    },
    Narrow {
        name: "a1bgr5unorm",
        format: PixelFormat::A1BGR5Unorm,
        bytes: 2,
        largest: [31, 31, 31, 1],
    },
    Narrow {
        name: "bgr5a1unorm",
        format: PixelFormat::BGR5A1Unorm,
        bytes: 2,
        largest: [31, 31, 31, 1],
    },
    Narrow {
        name: "abgr4unorm",
        format: PixelFormat::ABGR4Unorm,
        bytes: 2,
        largest: [15, 15, 15, 15],
    },
    // The two that hold no codes of a line: whole channels alone.
    Narrow {
        name: "r8unorm-srgb",
        format: PixelFormat::R8UnormSRGB,
        bytes: 1,
        largest: [1, 0, 0, 0],
    },
    Narrow {
        name: "rgb9e5float",
        format: PixelFormat::RGB9E5Float,
        bytes: 4,
        largest: [1, 1, 1, 0],
    },
];

impl Narrow {
    /// The colour of texel `at`: a code of each channel over its largest, and 1 where there is none.
    fn color(&self, at: u32) -> [f32; 4] {
        let mut lane = 0;
        self.largest.map(|largest| {
            lane += 1;
            match largest {
                0 => 1.0,
                _ => ((at * (2 * lane + 1) + lane) % (largest + 1)) as f32 / largest as f32,
            }
        })
    }

    fn element(&self) -> (Element, u32) {
        match self.bytes {
            1 => (Element::U8, 1),
            2 => (Element::U16, 1),
            _ => (Element::U32, 1),
        }
    }
}

fn words_of_16(b: &mut Bench<'_>) {
    for form in &NARROW {
        let texels: Vec<f32> = (0..SIZE[0] * SIZE[1])
            .flat_map(|at| form.color(at))
            .collect();
        for (name, reads) in [("float", "pfx_fetch_read"), ("half", "pfx_fetch_read_half")] {
            b.row(&format!("{}/read-as-{name}", form.name), |b| {
                let target = b.target(&TargetSpec::read(form.format, SIZE))?;
                let colors = [form.format, WIDE].map(|format| Some(ColorState::new(format)));
                let fill = RenderPipelineSpec::new("pfx_fetch_vertex", "pfx_fetch_fill", &colors);
                let fill = b.pipeline(FETCHES, &fill)?;
                let read = RenderPipelineSpec::new("pfx_fetch_vertex", reads, &colors);
                let read = b.pipeline(FETCHES, &read)?;
                let values = b.floats(&texels)?;
                let width = b.words(&[SIZE[0]])?;
                let mut seen = Vec::new();
                let mut work = Vec::new();
                for turn in 0..2 {
                    let into = b.target(&TargetSpec::plain(WIDE, SIZE))?;
                    let mut steps = Vec::new();
                    if turn == 0 {
                        steps.extend([
                            RenderStep::Pipeline(fill),
                            RenderStep::fragment_buffer(values, 0),
                            RenderStep::fragment_buffer(width, 1),
                            draw(PrimitiveType::Triangle, 3),
                        ]);
                    }
                    steps.extend([RenderStep::Pipeline(read), draw(PrimitiveType::Triangle, 3)]);
                    let held = match turn {
                        0 => PassColor::cleared(target, [0.0; 4]),
                        _ => PassColor::loaded(target),
                    };
                    let colors = vec![held, PassColor::cleared(into, [9.0; 4])];
                    work.push(pass(colors, None, steps));
                    seen.push(into);
                }
                b.render(&work)?;
                for (name, into) in ["in-the-pass", "loaded"].into_iter().zip(seen) {
                    b.shows_texels(name, into, SIZE, Element::F16, 4)?;
                }
                let (element, lanes) = form.element();
                b.shows_texels("stored", target, SIZE, element, lanes)
            });
        }
        for (name, samples, blends) in [
            ("blended", 1, true),
            ("resolved", 4, false),
            ("blended-and-resolved", 4, true),
        ] {
            b.row(&format!("{}/{name}", form.name), |b| {
                let target = b.target(&TargetSpec::read(form.format, SIZE))?;
                let state = ColorState::new(form.format);
                let colors = [Some(if blends { adding(state) } else { state })];
                let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let spec = match samples {
                    1 => spec,
                    _ => spec.multisampled(samples),
                };
                let mut steps = vec![
                    RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                    RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                ];
                for (color, over) in [
                    ([1.0, 0.0, 0.0, 0.0], ScissorBox::new(1, 1, 8, 5)),
                    ([0.0, 1.0, 1.0, 1.0], ScissorBox::new(5, 3, 9, 4)),
                ] {
                    steps.extend(filled(b, color, over)?);
                }
                let color = match samples {
                    1 => PassColor::cleared(target, [0.0; 4]),
                    _ => {
                        let spec = TargetSpec::plain(form.format, SIZE).multisampled(samples);
                        PassColor::cleared(b.target(&spec)?, [0.0; 4])
                            .resolving(target)
                            .stored(StoreAction::MultisampleResolve)
                    }
                };
                b.render(&[pass(vec![color], None, steps)])?;
                let (element, lanes) = form.element();
                b.shows_texels("stored", target, SIZE, element, lanes)
            });
        }
    }
}

fn rows_across(b: &mut Bench<'_>) {
    for (grid, threads) in [
        ([64, 4], [32, 2]),
        ([64, 3], [32, 2]),
        ([48, 5], [32, 4]),
        ([33, 2], [8, 2]),
    ] {
        let [width, height] = grid;
        let [across, down] = threads;
        b.row(&format!("{width}x{height}-in-{across}x{down}"), |b| {
            let length = (4 * width * height) as usize;
            let cells = b.zeroed(length)?;
            let seen = b.buffer(&vec![0xee; length])?;
            let work = RenderWork::Dispatch(Dispatch {
                pipeline: b.kernel("harness/workloads", "row_barrier")?,
                buffers: vec![(cells, 0), (seen, 0)],
                textures: Vec::new(),
                grid: [width, height, 1],
                threads: [across, down, 1],
            });
            b.render(&[work])?;
            for (name, buffer) in [("cells", cells), ("seen", seen)] {
                let bytes = b.read(buffer, length)?;
                b.shows(name, bytes, Element::U32, width);
            }
            Ok(())
        });
    }
}

fn outputs(b: &mut Bench<'_>) {
    const OUTPUTS: [(&str, &str, &str, &str); 5] = [
        ("float4", FIXTURE, "tob_rect", "tob_solid"),
        ("half4", "smw_writers", "smw_full", "smw_plain"),
        (
            "uint4",
            "integer_channel_writes",
            "icw_vertex",
            "icw_color_uint",
        ),
        (
            "int4",
            "integer_channel_writes",
            "icw_vertex",
            "icw_color_int",
        ),
        (
            "short4",
            "signed_color",
            "signed_color_v",
            "narrow_signed_color_f",
        ),
    ];
    const FORMATS: [(&str, PixelFormat); 12] = [
        ("rgba8unorm", PixelFormat::RGBA8Unorm),
        ("rgba8snorm", PixelFormat::RGBA8Snorm),
        ("rgba8uint", PixelFormat::RGBA8Uint),
        ("rgba8sint", PixelFormat::RGBA8Sint),
        ("rgba16float", PixelFormat::RGBA16Float),
        ("rgba16uint", PixelFormat::RGBA16Uint),
        ("rgba16sint", PixelFormat::RGBA16Sint),
        ("rgba32float", PixelFormat::RGBA32Float),
        ("rgba32uint", PixelFormat::RGBA32Uint),
        ("rgba32sint", PixelFormat::RGBA32Sint),
        ("r8unorm", PixelFormat::R8Unorm),
        ("rgb10a2uint", PixelFormat::RGB10A2Uint),
    ];
    for (output, fixture, vertex, fragment) in OUTPUTS {
        b.row(output, |b| {
            for (name, format) in FORMATS {
                let colors = [Some(ColorState::new(format))];
                let spec = RenderPipelineSpec::new(vertex, fragment, &colors);
                b.whether_made(name, fixture, &spec)?;
            }
            Ok(())
        });
    }
}

fn gaps(b: &mut Bench<'_>) {
    const PITCH: u32 = 256;
    let forms = [
        ("rgba8unorm", PixelFormat::RGBA8Unorm, 4),
        ("rgba16float", PixelFormat::RGBA16Float, 8),
        ("r32float", PixelFormat::R32Float, 4),
        ("r8unorm", PixelFormat::R8Unorm, 1),
    ];
    for (form, format, texel) in forms {
        for writer in ["a-draw", "a-clear", "a-kernel", "a-blit", "a-copy"] {
            b.row(&format!("{form}/{writer}"), |b| {
                let row = texel * SIZE[0];
                let length = (PITCH * SIZE[1]) as usize;
                let backing = b.buffer(&vec![0xa5; length])?;
                let over = OverBuffer::new(backing, 0, PITCH.into(), row.into());
                let spec = TargetSpec::read(format, SIZE).over_buffer(over);
                let texture = b.target(&match writer {
                    "a-kernel" => spec.written(),
                    _ => spec,
                })?;
                // Every byte of the texels 0, or those of 1.0.
                let ones: Vec<f32> = vec![1.0; (4 * SIZE[0] * SIZE[1]) as usize];
                let zeros = b.zeroed((row * SIZE[1]) as usize)?;
                let upload = |texture| RenderWork::WriteTexture {
                    from: zeros,
                    offset: 0,
                    row_pitch: row,
                    size: SIZE,
                    texture,
                };
                let work = match writer {
                    "a-draw" => {
                        let colors = [Some(ColorState::new(format))];
                        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                        let mut steps = vec![
                            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                            RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                        ];
                        steps.extend(filled(b, [1.0; 4], ScissorBox::new(3, 2, 13, 5))?);
                        vec![pass(vec![PassColor::loaded(texture)], None, steps)]
                    }
                    "a-clear" => {
                        let color = PassColor::cleared(texture, [1.0; 4]);
                        vec![pass(vec![color], None, Vec::new())]
                    }
                    "a-kernel" => vec![RenderWork::Dispatch(Dispatch {
                        pipeline: b.kernel(KERNELS, "rows_write")?,
                        buffers: vec![(b.floats(&ones)?, 0), (b.words(&[SIZE[0]])?, 0)],
                        textures: vec![texture],
                        grid: [SIZE[0], SIZE[1], 1],
                        threads: [4, 4, 1],
                    })],
                    "a-blit" => vec![upload(texture)],
                    _ => {
                        let from = b.target(&TargetSpec::read(format, SIZE))?;
                        vec![
                            upload(from),
                            RenderWork::CopyTexture {
                                from,
                                from_origin: [0, 0],
                                size: SIZE,
                                into: texture,
                                into_origin: [0, 0],
                            },
                        ]
                    }
                };
                b.render(&work)?;
                let bytes = b.read(backing, length)?;
                b.shows("buffer", bytes, Element::U8, PITCH);
                Ok(())
            });
        }
    }
}

fn swizzled(b: &mut Bench<'_>) {
    for (form, format, element) in [
        ("rgba8unorm", PixelFormat::RGBA8Unorm, Element::U8),
        ("bgra8unorm", PixelFormat::BGRA8Unorm, Element::U8),
        ("rgba16float", PixelFormat::RGBA16Float, Element::F16),
    ] {
        for (name, swizzle) in [
            (
                "red-and-blue-exchanged",
                TextureSwizzleChannels {
                    red: TextureSwizzle::Blue,
                    green: TextureSwizzle::Green,
                    blue: TextureSwizzle::Red,
                    alpha: TextureSwizzle::Alpha,
                },
            ),
            (
                "alpha-everywhere",
                TextureSwizzleChannels {
                    red: TextureSwizzle::Alpha,
                    green: TextureSwizzle::Alpha,
                    blue: TextureSwizzle::Zero,
                    alpha: TextureSwizzle::One,
                },
            ),
        ] {
            b.row(&format!("{form}/{name}"), |b| {
                let target = b.target(&TargetSpec::read(format, SIZE))?;
                let request = ViewRequest {
                    call: ViewCall::Swizzled,
                    format,
                    texture_type: TextureType::Type2D,
                    first_level: 0,
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle,
                };
                let view = b.view(target, &request)?;
                let colors = [Some(ColorState::new(format))];
                let solid = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let solid = b.pipeline(FIXTURE, &solid)?;
                let reads = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
                let reads = b.pipeline(FIXTURE, &reads)?;
                let corners = b.floats(&CORNERS)?;
                let whole = ScissorBox::new(0, 0, SIZE[0].into(), SIZE[1].into());
                let mut work = Vec::new();
                let mut seen: Vec<Handle> = Vec::new();
                for (turn, color, over) in [
                    (0, [1.0, 0.0, 0.0, 1.0], ScissorBox::new(1, 1, 8, 5)),
                    (1, [0.0, 1.0, 1.0, 0.0], ScissorBox::new(5, 3, 9, 4)),
                ] {
                    let mut steps = vec![
                        RenderStep::Pipeline(solid),
                        RenderStep::vertex_buffer(corners, 0),
                    ];
                    steps.extend(filled(b, color, over)?);
                    let held = match turn {
                        0 => PassColor::cleared(target, [0.0, 0.0, 1.0, 1.0]),
                        _ => PassColor::loaded(target),
                    };
                    work.push(pass(vec![held], None, steps));
                    let into = b.target(&TargetSpec::plain(format, SIZE))?;
                    let draws = drawing((reads, corners), view, whole);
                    let color = PassColor::cleared(into, [0.0; 4]);
                    work.push(pass(vec![color], None, draws));
                    seen.push(into);
                }
                b.render(&work)?;
                for (name, into) in ["first", "second"].into_iter().zip(seen) {
                    b.shows_texels(name, into, SIZE, element, 4)?;
                }
                b.shows_texels("target", target, SIZE, element, 4)
            });
        }
    }
}

fn integer_samples(b: &mut Bench<'_>) {
    const SAMPLES: &str = "sample_fill";
    let samples = 4;
    for (form, format, words, bits) in [
        ("r8uint", PixelFormat::R8Uint, 1, 8),
        ("rg16uint", PixelFormat::RG16Uint, 2, 16),
        ("rgba8uint", PixelFormat::RGBA8Uint, 4, 8),
        ("rgba16uint", PixelFormat::RGBA16Uint, 4, 16),
        ("r32uint", PixelFormat::R32Uint, 1, 32),
        ("rg32uint", PixelFormat::RG32Uint, 2, 32),
        ("rgba32uint", PixelFormat::RGBA32Uint, 4, 32),
    ] {
        b.row(form, |b| {
            let count = SIZE[0] * SIZE[1] * samples;
            let largest = u32::MAX >> (32 - bits);
            let texels: Vec<u32> = (0..4 * count)
                .map(|at| at.wrapping_mul(0x9e37_79b1) & largest)
                .collect();
            let texels = b.words(&texels)?;
            let shape = b.words(&[SIZE[0], samples, words])?;
            let spec = TargetSpec::read(format, SIZE).multisampled(samples);
            let targets = [b.target(&spec)?, b.target(&spec)?];
            let colors = [Some(ColorState::new(format))];
            let fill = RenderPipelineSpec::new("sample_fill_vertex", "sample_fill_color", &colors)
                .multisampled(samples);
            let steps = vec![
                RenderStep::Pipeline(b.pipeline(SAMPLES, &fill)?),
                RenderStep::fragment_buffer(texels, 0),
                RenderStep::fragment_buffer(shape, 1),
                draw(PrimitiveType::Triangle, 3),
            ];
            let color = PassColor::cleared(targets[0], [0.0; 4]);
            let mut work = vec![
                pass(vec![color], None, steps),
                RenderWork::CopyTexture {
                    from: targets[0],
                    from_origin: [0, 0],
                    size: SIZE,
                    into: targets[1],
                    into_origin: [0, 0],
                },
            ];
            let length = (4 * words * count) as usize;
            let mut seen = Vec::new();
            for target in targets {
                let into = b.zeroed(length)?;
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel(SAMPLES, "sample_read_color")?,
                    buffers: vec![(into, 0), (shape, 0)],
                    textures: vec![target],
                    grid: [SIZE[0], SIZE[1], samples],
                    threads: [1, 1, 1],
                }));
                seen.push(into);
            }
            b.render(&work)?;
            for (name, into) in ["drawn", "copied"].into_iter().zip(seen) {
                let bytes = b.read(into, length)?;
                b.shows(name, bytes, Element::U32, words * samples * SIZE[0]);
            }
            Ok(())
        });
    }
}
