//! The border of an extended-range texture: what a sample or a gather past its edge reads through a
//! sampler of `ClampToBorderColor` or `ClampToZero`.
//!
//! A texel of `BGR10_XR`, `BGRA10_XR` or an sRGB form of either is a code, and Metal's border is
//! none: it is 0 or 1 a channel, alpha 1 where the format has none, and a linear sample across the
//! edge blends toward it. A device that holds the texture as unsigned normalized codes blends its
//! own 0 and 1 in as codes, which read `-0.7529` and `1.2529`; `tests` holds each recording to
//! Metal's border and shows that the codes' would differ in every row.
//!
//! Every texel's channel is the code of 0 or of 1, so a filter's sum is a whole number of quarters
//! or sixteenths: what a row shows is rounded to `1 / 4096`, past which the sum's bits are the
//! device's own. The sRGB forms' transfer keeps 0 and 1; a linear sample of theirs mixes decoded
//! texels, which is asked only of a texture at a slot.
//!
//! - **`extended-range-borders-through-slots`** and **`-through-handles`**: the accesses of the
//!   owned fixture `pph_accesses`, by one function: samples at the base level, at a level and at a
//!   gradient, two gathers and a `half` sample, through a texture and a sampler bound at slots
//!   (`pph_slot`) or held by an argument buffer (`pph_handle`).
//! - **`extended-range-borders-of-constexpr-samplers`**: `a2_clamp_to_zero`'s two samplers of the
//!   source, and a bound one beside them.
//! - **`extended-range-borders-in-draws`**: samples at the fragment's own level: of a texture and a
//!   sampler at slots (`mip_implicit_fragment`, whose quads read levels 0 to 3), through an
//!   argument buffer's sampler (`sas_fragment`), and of an argument buffer's texture and sampler
//!   (`pph_fragment`, at level 1).
//! - **`extended-range-borders-in-turn`**: one encoder that binds a sampler of the edge, one of a
//!   border and one of the edge again beside one texture, and a texture of another format between.
//!
//! Nothing here can fault a GPU: a few threads or a triangle over a small target a pass, no loop,
//! read-only textures. The coordinates reach outside the texture, which is what the modes are for.

use super::padded_plane_handles::ACCESSES;
use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    StepResource, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, ResourceUsage, SamplerAddressMode, SamplerBorderColor,
    SamplerMinMagFilter, SamplerMipFilter,
};

const SLOTS: &str = "extended-range-borders-through-slots";
const HANDLES: &str = "extended-range-borders-through-handles";

/// A format of the family.
#[derive(Clone, Copy)]
struct Format {
    name: &'static str,
    format: PixelFormat,
    /// Its colors go through the sRGB transfer.
    srgb: bool,
    /// It has an alpha channel, and fields of 16 bits, of which the low 6 are not the code's.
    alpha: bool,
}

const FORMATS: [Format; 4] = [
    Format {
        name: "bgr10-xr",
        format: PixelFormat::BGR10XR,
        srgb: false,
        alpha: false,
    },
    Format {
        name: "bgr10-xr-srgb",
        format: PixelFormat::BGR10XRSRGB,
        srgb: true,
        alpha: false,
    },
    Format {
        name: "bgra10-xr",
        format: PixelFormat::BGRA10XR,
        srgb: false,
        alpha: true,
    },
    Format {
        name: "bgra10-xr-srgb",
        format: PixelFormat::BGRA10XRSRGB,
        srgb: true,
        alpha: true,
    },
];

const BORDERS: [(&str, SamplerBorderColor); 3] = [
    ("transparent-black", SamplerBorderColor::TransparentBlack),
    ("opaque-black", SamplerBorderColor::OpaqueBlack),
    ("opaque-white", SamplerBorderColor::OpaqueWhite),
];

const FILTERS: [(&str, SamplerMinMagFilter); 2] = [
    ("nearest", SamplerMinMagFilter::Nearest),
    ("linear", SamplerMinMagFilter::Linear),
];

/// Whether channel `c` (red first) of texel `(x, y)` of level `level` reads 1, not 0.
fn one(level: u32, x: u32, y: u32, c: u32) -> bool {
    0x6b2d_95c3 >> ((x + 3 * y + 7 * level + 5 * c) % 32) & 1 == 1
}

impl Format {
    /// The texels of a level of `side` texels a side, row by row.
    fn texels(self, level: u32, side: u32) -> Vec<u8> {
        (0..side * side)
            .flat_map(|at| {
                let (x, y) = (at % side, at / side);
                // A component of ten bits holds `510 x + 384`.
                let code = |c| if one(level, x, y, c) { 894u32 } else { 384 };
                let [r, g, b, a] = [0, 1, 2, 3].map(code);
                match self.alpha {
                    true => [b, g, r, a]
                        .into_iter()
                        .flat_map(|code| ((code << 6) as u16).to_le_bytes())
                        .collect::<Vec<u8>>(),
                    false => (b | g << 10 | r << 20).to_le_bytes().to_vec(),
                }
            })
            .collect()
    }

    /// The texture of `levels` levels, its first of `side` texels a side.
    fn texture(self, b: &mut Bench<'_>, side: u32, levels: u32) -> Result<Handle, Abort> {
        let chain: Vec<Vec<u8>> = (0..levels)
            .map(|level| self.texels(level, side >> level))
            .collect();
        let bytes = if self.alpha { 8 } else { 4 };
        let uploads: Vec<Upload<'_>> = (0..levels)
            .zip(&chain)
            .map(|(level, texels)| {
                let side = side >> level;
                Upload {
                    level,
                    ..Upload::level_0([side, side], side * bytes, side, texels)
                }
            })
            .collect();
        let request = TextureRequest::read_2d(self.format.as_raw(), side, side)
            .levels(levels)
            .loaded(&uploads);
        b.texture(&request)
    }
}

/// The sampler of `filter` whose axes read `border`.
fn sampler(filter: SamplerMinMagFilter, border: SamplerBorderColor) -> SamplerSpec {
    SamplerSpec::filtered(filter)
        .addressed(SamplerAddressMode::ClampToBorderColor)
        .bordered(border)
        .for_argument_buffer()
}

/// The accesses' texture's side.
const SIDE: u32 = 4;

/// Where the threads read, in texels: inside, across each edge at a quarter and at three quarters,
/// across a corner, and past the edges whole. No filter is at a tie.
const AT: [[f32; 2]; 16] = [
    [1.75, 1.75],
    [2.25, 1.25],
    [0.25, 1.75],
    [-0.25, 1.75],
    [3.75, 2.25],
    [4.25, 2.25],
    [1.25, 0.25],
    [2.75, -0.25],
    [1.75, 3.75],
    [1.25, 4.25],
    [0.25, 0.25],
    [-0.25, 4.25],
    [4.25, -0.25],
    [-0.75, 1.25],
    [9.75, 1.25],
    [2.25, -7.75],
];

/// What the kernel `entry` of [`ACCESSES`] writes of `texture` through `sampler` at [`AT`].
fn accesses(
    b: &mut Bench<'_>,
    handles: bool,
    (texture, sampler): (Handle, Handle),
) -> Result<Vec<u8>, Abort> {
    let gradient = 1.0 / SIDE as f32;
    let at: Vec<f32> = (AT.iter())
        .flat_map(|at| [at[0] / SIDE as f32, at[1] / SIDE as f32, 0.0, gradient])
        .collect();
    let length = 16 * AT.len() * ACCESSES.len();
    let (at, out) = (b.floats(&at)?, b.zeroed(length)?);
    let entry = if handles { "pph_handle" } else { "pph_slot" };
    let mut steps = vec![ComputeStep::Pipeline(b.kernel("pph_accesses", entry)?)];
    if handles {
        let slots = [
            ArgumentSlot::Texture(texture),
            ArgumentSlot::Texture(texture),
            ArgumentSlot::Sampler(sampler),
        ];
        steps.push(ComputeStep::Buffer {
            buffer: b.arguments(&slots)?,
            offset: 0,
            index: 0,
        });
        steps.push(ComputeStep::UseResource {
            resource: PassResource::Texture(texture),
            usage: USAGE_READ,
        });
    } else {
        steps.extend([0, 1].map(|index| ComputeStep::Texture { texture, index }));
        steps.push(ComputeStep::Sampler { sampler, index: 0 });
    }
    for (index, buffer) in [(1, at), (2, out)] {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [AT.len() as u32, 1, 1],
        threads: [AT.len() as u32, 1, 1],
    });
    b.compute(&steps)?;
    b.read(out, length)
}

/// The accesses of [`ACCESSES`] through the sampler a row gives; the others have the edge's or none.
const THROUGH_THE_SAMPLER: [&str; 6] = [
    "sample",
    "sample-level",
    "sample-gradient",
    "gather-red",
    "gather-green",
    "sample-half",
];

/// The bytes of the access `name` of every thread.
fn of_access(read: &[u8], name: &str) -> Vec<u8> {
    let at = (ACCESSES.iter().position(|access| *access == name)).unwrap_or_default();
    (read
        .as_chunks::<16>()
        .0
        .iter()
        .skip(at)
        .step_by(ACCESSES.len()))
    .flatten()
    .copied()
    .collect()
}

/// The numbers of `read`, each at the nearest multiple of `1 / 4096`, a zero without its sign: a
/// filter's sum here is a multiple of `1 / 16`, and the last bits of its arithmetic are the device's
/// own, a nearest filter's of a draw too.
fn whole_steps(read: Vec<u8>) -> Vec<u8> {
    (read.as_chunks::<4>().0.iter())
        .flat_map(|word| {
            let value = f32::from_le_bytes(*word);
            ((value * 4096.0).round() / 4096.0 + 0.0).to_le_bytes()
        })
        .collect()
}

fn accessed(b: &mut Bench<'_>, handles: bool) {
    for format in FORMATS {
        for (filter_name, filter) in FILTERS {
            // A handle's texture mixes codes before the transfer, on every device.
            if handles && format.srgb && filter == SamplerMinMagFilter::Linear {
                continue;
            }
            for (border_name, border) in BORDERS {
                b.row(
                    &format!("{}/{filter_name}/{border_name}", format.name),
                    |b| {
                        let texture = format.texture(b, SIDE, 1)?;
                        let sampler = b.sampler(&sampler(filter, border))?;
                        let read = accesses(b, handles, (texture, sampler))?;
                        for name in THROUGH_THE_SAMPLER {
                            let read = of_access(&read, name);
                            b.shows(name, whole_steps(read), Element::F32, 4);
                        }
                        Ok(())
                    },
                );
            }
        }
    }
}

fn through_slots(b: &mut Bench<'_>) {
    accessed(b, false);
}

fn through_handles(b: &mut Bench<'_>) {
    accessed(b, true);
}

/// The samples of `a2_clamp_to_zero` that read its `float` texture, by their places among the five
/// a thread writes.
const CONSTEXPRS: [&str; 3] = ["constexpr-nearest", "constexpr-linear", "bound"];
const RESULTS: usize = 5;

fn of_constexpr_samplers(b: &mut Bench<'_>) {
    for format in FORMATS {
        b.row(format.name, |b| {
            let texture = format.texture(b, SIDE, 1)?;
            // The kernel samples two integer textures beside it.
            let whole = |b: &mut Bench<'_>, format: PixelFormat| {
                let texel = 7u32.to_le_bytes();
                let uploads = [Upload::level_0([1, 1], 4, 1, &texel)];
                b.texture(&TextureRequest::read_2d(format.as_raw(), 1, 1).loaded(&uploads))
            };
            let textures = [
                texture,
                whole(b, PixelFormat::R32Uint)?,
                whole(b, PixelFormat::R32Sint)?,
            ];
            let border = sampler(
                SamplerMinMagFilter::Nearest,
                SamplerBorderColor::OpaqueWhite,
            );
            let at: Vec<f32> = (AT.iter().flatten())
                .map(|texels| texels / SIDE as f32)
                .collect();
            let length = 16 * AT.len() * RESULTS;
            let (at, out) = (b.floats(&at)?, b.zeroed(length)?);
            let mut steps = vec![
                ComputeStep::Pipeline(b.kernel("a2_clamp_to_zero", "a2_clamp_to_zero")?),
                ComputeStep::Sampler {
                    sampler: b.sampler(&border)?,
                    index: 0,
                },
            ];
            for (index, texture) in (0..).zip(textures) {
                steps.push(ComputeStep::Texture { texture, index });
            }
            for (index, buffer) in (0..).zip([at, out]) {
                steps.push(ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
            steps.push(ComputeStep::DispatchThreads {
                grid: [AT.len() as u32, 1, 1],
                threads: [AT.len() as u32, 1, 1],
            });
            b.compute(&steps)?;
            let read = b.read(out, length)?;
            for (at, name) in CONSTEXPRS.iter().enumerate() {
                let words = (read.as_chunks::<16>().0.iter().skip(at).step_by(RESULTS)).flatten();
                let words = whole_steps(words.copied().collect());
                b.shows(name, words, Element::F32, 4);
            }
            Ok(())
        });
    }
}

/// How a fragment reaches its texture and its sampler.
#[derive(Clone, Copy)]
enum By {
    Slots,
    ArgumentSampler,
    Arguments,
}

impl By {
    /// The target's size, and the texture's side and levels: at slots a quad of the target reads
    /// each of four levels; through an argument buffer's sampler the coordinate's square a side of
    /// one level; and an argument buffer's texture two texels of level 0 a pixel, one of level 1.
    fn sizes(self) -> ([u32; 2], u32, u32) {
        match self {
            By::Slots => ([8, 4], 16, 4),
            By::ArgumentSampler => ([8, 8], 4, 1),
            By::Arguments => ([10, 10], 16, 2),
        }
    }

    /// The target after one triangle over it.
    fn drawn(
        self,
        b: &mut Bench<'_>,
        texture: Handle,
        spec: &SamplerSpec,
    ) -> Result<(Handle, [u32; 2]), Abort> {
        let format = PixelFormat::RGBA32Float;
        let (size, side, _) = self.sizes();
        let target = b.target(&TargetSpec::read(format, size))?;
        let colors = [Some(ColorState::new(format))];
        let sampler = b.sampler(spec)?;
        let at_slot = RenderStep::FragmentTexture { texture, index: 0 };
        let steps = match self {
            By::Slots | By::ArgumentSampler => {
                let vertices = b.library("offset_samples")?;
                let (fixture, entry) = match self {
                    By::ArgumentSampler => ("sas_slot_argument_sampler", "sas_fragment"),
                    _ => ("mip_level_sampling", "mip_implicit_fragment"),
                };
                let mut spec = RenderPipelineSpec::new("os_vertex", entry, &colors);
                spec.vertex = StageFunction::of(vertices, "os_vertex");
                let pipeline = b.pipeline(fixture, &spec)?;
                let sampler = match self {
                    By::ArgumentSampler => RenderStep::fragment_buffer(
                        b.arguments(&[ArgumentSlot::Sampler(sampler)])?,
                        0,
                    ),
                    _ => RenderStep::FragmentSampler { sampler, index: 0 },
                };
                vec![RenderStep::Pipeline(pipeline), at_slot, sampler]
            }
            By::Arguments => {
                let spec = RenderPipelineSpec::new("pph_vertex", "pph_fragment", &colors);
                let slots = [
                    ArgumentSlot::Texture(texture),
                    ArgumentSlot::Texture(texture),
                    ArgumentSlot::Sampler(sampler),
                ];
                let step = [2.0 / side as f32; 2];
                vec![
                    RenderStep::Pipeline(b.pipeline("pph_accesses", &spec)?),
                    RenderStep::UseResource {
                        resource: StepResource::Texture(texture),
                        usage: ResourceUsage::READ,
                    },
                    RenderStep::vertex_buffer(b.floats(&step)?, 0),
                    RenderStep::fragment_buffer(b.arguments(&slots)?, 0),
                ]
            }
        };
        let steps = (steps.into_iter())
            .chain([draw(PrimitiveType::Triangle, 3)])
            .collect();
        let color = PassColor::cleared(target, [0.5; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        Ok((target, size))
    }
}

const WAYS: [(&str, By); 3] = [
    ("at-slots", By::Slots),
    ("an-argument-buffers-sampler", By::ArgumentSampler),
    ("an-argument-buffer", By::Arguments),
];

fn in_draws(b: &mut Bench<'_>) {
    for (way, by) in WAYS {
        for format in FORMATS {
            b.row(&format!("{way}/{}", format.name), |b| {
                let (_, side, levels) = by.sizes();
                let texture = format.texture(b, side, levels)?;
                for (name, border) in BORDERS {
                    // The levels are whole, so a nearest filter reads one texel of one level.
                    let spec = sampler(SamplerMinMagFilter::Nearest, border)
                        .mipped(SamplerMipFilter::Nearest);
                    let (target, size) = by.drawn(b, texture, &spec)?;
                    let drawn = whole_steps(b.texels(target, size, Element::F32, 4)?);
                    b.shows(name, drawn, Element::F32, 4 * size[0]);
                }
                Ok(())
            });
        }
    }
}

/// The turns of one encoder: what each dispatch samples, and through which sampler.
fn in_turn(b: &mut Bench<'_>) {
    b.row("turns", |b| {
        let [linear, _, wide, _] = FORMATS;
        let textures = [linear.texture(b, SIDE, 1)?, wide.texture(b, SIDE, 1)?];
        let plain = {
            let bytes: Vec<u8> = (0..SIDE * SIDE * 4)
                .map(|at| {
                    let (x, y) = (at / 4 % SIDE, at / 4 / SIDE);
                    // The codes of 0 and 1 again, which every device converts alike.
                    u8::from(one(0, x, y, at % 4)) * 255
                })
                .collect();
            let uploads = [Upload::level_0([SIDE; 2], SIDE * 4, SIDE, &bytes)];
            let format = PixelFormat::RGBA8Unorm.as_raw();
            b.texture(&TextureRequest::read_2d(format, SIDE, SIDE).loaded(&uploads))?
        };
        let edge = SamplerSpec::filtered(SamplerMinMagFilter::Nearest).for_argument_buffer();
        let samplers = [
            b.sampler(&edge)?,
            b.sampler(&sampler(
                SamplerMinMagFilter::Nearest,
                SamplerBorderColor::OpaqueWhite,
            ))?,
        ];
        // A texture and a sampler a dispatch.
        let turns = [
            ("the-edge", textures[0], samplers[0]),
            ("a-border", textures[0], samplers[1]),
            ("the-edge-again", textures[0], samplers[0]),
            ("a-plain-texture", plain, samplers[1]),
            ("another-format", textures[1], samplers[1]),
        ];
        let at: Vec<f32> = (AT.iter())
            .flat_map(|at| [at[0] / SIDE as f32, at[1] / SIDE as f32, 0.0, 0.0])
            .collect();
        let bytes = 16 * AT.len() * ACCESSES.len();
        let (at, out) = (b.floats(&at)?, b.zeroed(bytes * turns.len())?);
        let mut steps = vec![
            ComputeStep::Pipeline(b.kernel("pph_accesses", "pph_slot")?),
            ComputeStep::Buffer {
                buffer: at,
                offset: 0,
                index: 1,
            },
        ];
        for (turn, (_, texture, sampler)) in turns.iter().enumerate() {
            // Only what changed is bound: a state the last dispatch left still counts.
            let last = turn.checked_sub(1).map(|last| turns[last]);
            if last.is_none_or(|(_, last, _)| last != *texture) {
                steps.extend([0, 1].map(|index| ComputeStep::Texture {
                    texture: *texture,
                    index,
                }));
            }
            if last.is_none_or(|(.., last)| last != *sampler) {
                steps.push(ComputeStep::Sampler {
                    sampler: *sampler,
                    index: 0,
                });
            }
            steps.extend([
                ComputeStep::Buffer {
                    buffer: out,
                    offset: (turn * bytes) as u64,
                    index: 2,
                },
                ComputeStep::DispatchThreads {
                    grid: [AT.len() as u32, 1, 1],
                    threads: [AT.len() as u32, 1, 1],
                },
            ]);
        }
        b.compute(&steps)?;
        let read = b.read(out, bytes * turns.len())?;
        for ((name, ..), read) in turns.iter().zip(read.chunks_exact(bytes)) {
            for access in ["sample", "gather-red"] {
                b.shows(
                    &format!("{name}/{access}"),
                    of_access(read, access),
                    Element::F32,
                    4,
                );
            }
        }
        Ok(())
    });
}

/// Every case of this module.
pub fn all() -> Vec<Scene> {
    const SAMPLERS: &[Degradation] = &[
        Degradation::PixelSamplerScaling,
        Degradation::SwizzledOpaqueBlackBorder,
    ];
    const ARGUMENTS: &[Degradation] = &[
        Degradation::PixelSamplerScaling,
        Degradation::SwizzledOpaqueBlackBorder,
        Degradation::ArgumentPixelSamplerScaling,
    ];
    vec![
        Scene::new(SLOTS, through_slots).announcing(SAMPLERS),
        Scene::new(HANDLES, through_handles).announcing(ARGUMENTS),
        Scene::new(
            "extended-range-borders-of-constexpr-samplers",
            of_constexpr_samplers,
        )
        .announcing(SAMPLERS),
        Scene::new("extended-range-borders-in-draws", in_draws).announcing(ARGUMENTS),
        Scene::new("extended-range-borders-in-turn", in_turn).announcing(SAMPLERS),
    ]
}

#[cfg(test)]
mod tests {
    //! Metal's recordings held to the border by hand: a model of a nearest and of a linear sample
    //! and of a gather, whose texels past the edge are the sampler's border colour.

    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::{Transcript, Value};

    /// The numbers the site `site` of the row `row` holds.
    fn numbers(transcript: &Transcript, row: &str, site: &str) -> Vec<f32> {
        let of = transcript.root.child(row).and_then(|row| row.child(site));
        let of = of.unwrap_or_else(|| panic!("no site {row}/{site}"));
        let Value::Bytes(found) = &of.observed.value else {
            panic!("{row}/{site} holds no bytes");
        };
        (found.as_chunks::<4>().0.iter())
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }

    /// The texel `(x, y)` of level 0, `border` past the edges. A format without an alpha channel
    /// reads 1 there, of a texel and of the border.
    fn texel(format: Format, border: [f32; 4], [x, y]: [f32; 2]) -> [f32; 4] {
        let inside = |at: f32| (0.0..SIDE as f32).contains(&at);
        let held = match inside(x) && inside(y) {
            true => [0, 1, 2, 3].map(|c| f32::from(u8::from(one(0, x as u32, y as u32, c)))),
            false => border,
        };
        match format.alpha {
            true => held,
            false => [held[0], held[1], held[2], 1.0],
        }
    }

    /// The four texels a linear filter mixes at `at`, first those of the smaller `y`, and the
    /// weights of the greater `x` and `y`.
    fn footprint(format: Format, border: [f32; 4], at: [f32; 2]) -> ([[f32; 4]; 4], [f32; 2]) {
        let [x, y] = at.map(|at| (at - 0.5).floor());
        let texels = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            .map(|[i, j]| texel(format, border, [x + i, y + j]));
        (texels, [at[0] - 0.5 - x, at[1] - 0.5 - y])
    }

    /// What the access `name` reads at `at`.
    fn wanted(
        format: Format,
        filter: SamplerMinMagFilter,
        border: [f32; 4],
        name: &str,
        at: [f32; 2],
    ) -> [f32; 4] {
        let ([a, b, c, d], [right, below]) = footprint(format, border, at);
        match (name, filter) {
            // A gather answers the footprint's texels from the lower left one, counterclockwise.
            ("gather-red", _) => [c, d, b, a].map(|texel| texel[0]),
            ("gather-green", _) => [c, d, b, a].map(|texel| texel[1]),
            (_, SamplerMinMagFilter::Linear) => [0, 1, 2, 3].map(|channel| {
                (a[channel] * (1.0 - right) + b[channel] * right) * (1.0 - below)
                    + (c[channel] * (1.0 - right) + d[channel] * right) * below
            }),
            _ => texel(format, border, at.map(f32::floor)),
        }
    }

    /// The colours of [`BORDERS`], in its order.
    const COLORS: [[f32; 4]; 3] = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0; 4]];

    fn holds_the_border(case: &str, handles: bool) {
        let transcript = only_outcome(case);
        for format in FORMATS {
            for (filter_name, filter) in FILTERS {
                if handles && format.srgb && filter == SamplerMinMagFilter::Linear {
                    continue;
                }
                for ((border_name, _), border) in BORDERS.into_iter().zip(COLORS) {
                    let row = format!("{}/{filter_name}/{border_name}", format.name);
                    for name in THROUGH_THE_SAMPLER {
                        let found = numbers(&transcript, &row, name);
                        let model: Vec<f32> = (AT.iter())
                            .flat_map(|at| wanted(format, filter, border, name, *at))
                            .collect();
                        assert_eq!(found, model, "{case}: {row}/{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn metal_reads_the_border_colour_past_the_edge_through_slots() {
        holds_the_border(SLOTS, false);
    }

    #[test]
    fn metal_reads_the_border_colour_past_the_edge_through_handles() {
        holds_the_border(HANDLES, true);
    }

    /// Every number a draw reads is 0 or 1, which no border read as a code is, and each border
    /// colour shows in a draw of each way.
    #[test]
    fn metals_draws_read_the_border_colour() {
        let transcript = only_outcome("extended-range-borders-in-draws");
        for (way, _) in WAYS {
            for format in FORMATS {
                let drawn = BORDERS.map(|(border, _)| {
                    let row = format!("{way}/{}", format.name);
                    let found = numbers(&transcript, &row, border);
                    assert!(
                        found.iter().all(|n| [0.0, 1.0].contains(n)),
                        "{row}/{border}"
                    );
                    found
                });
                assert_ne!(drawn[1], drawn[2], "{way}/{}: black, white", format.name);
                assert_eq!(
                    drawn[0] == drawn[1],
                    !format.alpha,
                    "{way}: {}",
                    format.name
                );
            }
        }
    }
}
