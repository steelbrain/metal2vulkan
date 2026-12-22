//! Every access of a padded 10-bit plane (`R10Unorm_X6`, `RG10Unorm_X12`), through an argument
//! buffer and through slots.
//!
//! No Vulkan format holds these formats' ten significant bits, so the runtime keeps the plane's
//! words in an unsigned image and a function decodes and filters them itself. Through an argument
//! buffer the function learns that a texture is such a plane from its resource ID alone, among
//! every other texture the same member may name. The two cases put the same accesses, points and
//! sampler states to Metal through each route, so a route that takes the other filter, border or
//! level answers another value at a named site.
//!
//! **The texture** of each format is 4 by 4 of one level, each channel's codes 0 and 1023 in a
//! pattern of its own, every padding bit a one, which Metal does not read. A texel is 0 or 1 and a
//! linear weight a whole number of quarters, so every result is too: Metal rounds a filtered value
//! to a quarter of a code, which holds these exactly, and so does `f32` arithmetic. The case
//! compares which texels, filter, border and level each access takes, and nothing of a filter's
//! rounding. **The kernels** are the owned fixture `pph_accesses`'
//! `pph_handle` and `pph_slot`, which run one function: a read, a sample, a sample at a level, a
//! sample at a gradient, a gather of red and one of green, a sample through a constexpr linear
//! sampler, a `half` sample at the level and a nearest and a linear sample through constexpr
//! samplers of pixel coordinates, a site each. **The points** lie half a
//! texel apart on one axis, a quarter off every texel's edge and centre, and on texel centres on
//! the other, from past one edge to past the other, then the two axes change places; the levels and
//! gradients cross 0, where Metal changes from the magnifying filter to the minifying one on a
//! texture of one level (`one_level_filters`). **The sampler states** are both filters under each
//! edge the shader forms itself (clamped, repeated, clamped to zero and to each opaque border), a
//! linear mip filter, and the two pairs whose filters differ.
//!
//! **The draws** (`padded-plane-draws-handles`) ask the same of a sample whose level is the
//! derivatives' own: `pph_fragment` samples the plane an argument buffer holds, repeated, at a
//! coordinate that moves `DRAWS`' texels a pixel over a 4 by 4 target, half a texel or less and
//! more than one, through the two states whose filters differ. Each draw's texels land where the
//! filter Metal's rule names is exact as above.
//!
//! Nothing here can fault a GPU: one dispatch of 144 threads a row or one triangle, a 4 by 4
//! read-only texture, no loop.

use crate::allowance::Allowance;
use crate::case::{
    made, Abort, ArgumentSlot, Bindings, Case, Failure, Input, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StepResource, TargetSpec,
};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{
    PixelFormat, ResourceUsage, SamplerAddressMode as Edge, SamplerBorderColor as Border,
    SamplerMinMagFilter as Filter, SamplerMipFilter,
};

use super::extended_range_targets::{fixture_inputs, program, shader_refs};

/// The plane's width and height.
const N: u32 = 4;
/// The points in a row of them, along the axis of quarters, and the rows, one a texel centre of
/// the other axis from past one edge to past the other, each axis in turn.
const ALONG: u32 = 12;
const CENTRES: u32 = 6;
const ROWS: u32 = 2 * CENTRES;
/// The threads of a dispatch, one a point, and a group of them.
const THREADS: u32 = ALONG * ROWS;
const GROUP: u32 = 48;
/// The byte an output buffer holds before a row runs.
const FILL: u8 = 0xab;

/// The formats, and the channels a texel holds.
const FORMATS: [(PixelFormat, usize); 2] =
    [(PixelFormat::R10UnormX6, 1), (PixelFormat::RG10UnormX12, 2)];

/// The accesses a thread writes, in order, four floats each.
const ACCESSES: [&str; 10] = [
    "read",
    "sample",
    "sample-level",
    "sample-gradient",
    "gather-red",
    "gather-green",
    "sample-constexpr",
    "sample-half",
    "sample-pixel-nearest",
    "sample-pixel-linear",
];

/// The levels and the gradients, in texture widths, the points take in turn.
const LEVELS: [f32; 6] = [-1.0, 0.0, 0.015_625, 0.25, 1.0, 3.0];
const GRADIENTS: [f32; 5] = [0.0625, 0.5, 0.125, 2.0, 0.1875];

/// How the kernel reaches the texture and the sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Slots,
    Handles,
}

/// One case of this module.
pub struct PaddedPlaneHandles {
    name: &'static str,
    route: Route,
}

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    [
        ("padded-plane-accesses-slots", Route::Slots),
        ("padded-plane-accesses-handles", Route::Handles),
    ]
    .into_iter()
    .map(|(name, route)| Box::new(PaddedPlaneHandles { name, route }) as Box<dyn Case>)
    .chain([Box::new(PaddedPlaneDraws) as Box<dyn Case>])
    .collect()
}

/// The sampler states, by the name of their sites.
fn rows() -> Vec<(&'static str, SamplerSpec)> {
    let filtered = |filter, edge| {
        SamplerSpec::filtered(filter)
            .addressed(edge)
            .for_argument_buffer()
    };
    let mixed = |min, mag| {
        let mut spec = filtered(min, Edge::ClampToEdge);
        spec.mag_filter = mag;
        spec
    };
    let border = |color| filtered(Filter::Linear, Edge::ClampToBorderColor).bordered(color);
    vec![
        (
            "nearest-clamped",
            filtered(Filter::Nearest, Edge::ClampToEdge),
        ),
        ("nearest-zero", filtered(Filter::Nearest, Edge::ClampToZero)),
        (
            "linear-clamped",
            filtered(Filter::Linear, Edge::ClampToEdge),
        ),
        ("linear-repeated", filtered(Filter::Linear, Edge::Repeat)),
        ("linear-zero", filtered(Filter::Linear, Edge::ClampToZero)),
        ("linear-transparent", border(Border::TransparentBlack)),
        ("linear-black", border(Border::OpaqueBlack)),
        ("linear-white", border(Border::OpaqueWhite)),
        (
            "linear-mip-linear",
            filtered(Filter::Linear, Edge::ClampToEdge).mipped(SamplerMipFilter::Linear),
        ),
        (
            "min-linear-mag-nearest",
            mixed(Filter::Linear, Filter::Nearest),
        ),
        (
            "min-nearest-mag-linear",
            mixed(Filter::Nearest, Filter::Linear),
        ),
    ]
}

/// The texels of each channel that hold the top code, a bit each, row by row; the rest hold code 0.
const TOPS: [u16; 2] = [0x69c5, 0xa359];

/// The plane's bytes: each code in the high ten bits of its word, the low six ones.
fn plane(channels: usize) -> Vec<u8> {
    (0..N * N)
        .flat_map(|i| {
            TOPS.into_iter()
                .take(channels)
                .map(move |tops| tops >> i & 1)
        })
        .flat_map(|top| ((top * 1023) << 6 | 63).to_le_bytes())
        .collect()
}

/// `(u, v, level, gradient)` a thread.
fn points() -> Vec<u8> {
    (0..THREADS)
        .flat_map(|i| {
            let (along, row) = (i % ALONG, i / ALONG);
            let quarter = (0.5 * along as f32 - 0.75) / N as f32;
            let centre = ((row % CENTRES) as f32 - 0.5) / N as f32;
            let [u, v] = match row < CENTRES {
                true => [quarter, centre],
                false => [centre, quarter],
            };
            let (level, gradient) = (i as usize % LEVELS.len(), i as usize % GRADIENTS.len());
            [u, v, LEVELS[level], GRADIENTS[gradient]]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The bytes a row's output buffer takes, and those of one access.
const ACCESS_BYTES: usize = THREADS as usize * 16;
const OUTPUT_BYTES: usize = ACCESS_BYTES * ACCESSES.len();

/// The layout an access's results are read under: a row of results a row of points.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: ACCESS_BYTES as u64,
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: ALONG * 4,
        row_pitch: ALONG * 16,
        rows: ROWS,
        image_pitch: ACCESS_BYTES as u32,
        images: 1,
        gaps: Gaps::Compared,
    }
}

impl PaddedPlaneHandles {
    fn fixture(&self) -> Fixture {
        Fixture {
            name: FIXTURE,
            entry: match self.route {
                Route::Slots => "pph_slot",
                Route::Handles => "pph_handle",
            },
        }
    }
}

/// What the accesses announce: the taps' sum is the device's arithmetic, and a runtime sampler may
/// state pixel coordinates or an opaque-black border.
const NOTICES: [Degradation; 3] = [
    Degradation::BicubicFilterArithmetic,
    Degradation::PixelSamplerScaling,
    Degradation::SwizzledOpaqueBlackBorder,
];

/// [`NOTICES`], and that a sampler a function finds in an argument buffer may state them too.
const HANDLE_NOTICES: [Degradation; 4] = [
    NOTICES[0],
    NOTICES[1],
    NOTICES[2],
    Degradation::ArgumentPixelSamplerScaling,
];

/// `kinds` declared at the notices site alone: every value still compares exactly.
fn declared(kinds: &[Degradation]) -> Vec<Allowance> {
    (kinds.iter())
        .map(|kind| crate::replay::notice_allowance(kind.code()))
        .collect()
}

impl Case for PaddedPlaneHandles {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        match self.route {
            Route::Slots => declared(&NOTICES),
            Route::Handles => declared(&HANDLE_NOTICES),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = self.fixture();
        [RUNTIME_TEXT, METAL_TEXT]
            .into_iter()
            .map(|extension| {
                Ok(ShaderRef {
                    fixture: format!("{}{extension}", fixture.name),
                    entry: fixture.entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.fixture();
        let mut inputs = vec![
            Input {
                name: "air:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("entry", fixture.entry.as_bytes()),
            Input::bytes("points", &points()),
            Input::bytes("buffer:fill", &[FILL]),
        ];
        for (format, channels) in FORMATS {
            inputs.push(Input::bytes(format!("plane:{format:?}"), &plane(channels)));
        }
        for (name, spec) in rows() {
            inputs.push(Input::bytes(format!("sampler:{name}"), &spec.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fixture = self.fixture();
        let source = fixture.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&source.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, fixture.entry),
        )?;
        let at = made(sites, "points", side.buffer(&points()))?;
        for (format, channels) in FORMATS {
            let bytes = plane(channels);
            let uploads = [Upload::level_0([N, N], N * 2 * channels as u32, N, &bytes)];
            let request = TextureRequest::read_2d(format.as_raw(), N, N).loaded(&uploads);
            let texture = made(
                sites,
                &format!("texture/{format:?}"),
                side.texture(&request),
            )?;
            for (name, spec) in rows() {
                let row = format!("{format:?}-{name}");
                let site = |site: &str| format!("{row}/{site}");
                let sampler = made(sites, &site("sampler"), side.sampler(&spec))?;
                let blank = vec![FILL; OUTPUT_BYTES];
                let output = made(sites, &site("output"), side.buffer(&blank))?;
                // The points stand at buffer 0 too where the kernel takes no argument buffer.
                let first = match self.route {
                    Route::Slots => at,
                    Route::Handles => made(
                        sites,
                        &site("argument-buffer"),
                        side.argument_buffer(&[
                            ArgumentSlot::Texture(texture),
                            ArgumentSlot::Texture(texture),
                            ArgumentSlot::Sampler(sampler),
                        ]),
                    )?,
                };
                let buffers = [first, at, output];
                let (textures, samplers) = ([texture, texture], [sampler]);
                let bound = match self.route {
                    Route::Slots => Bindings::new(&textures, &buffers).sampled(&samplers),
                    Route::Handles => Bindings::new(&[], &buffers),
                };
                let grid = [THREADS, 1, 1];
                let command_buffer = made(
                    sites,
                    &site("dispatch"),
                    side.dispatch_threads(pipeline, &bound, &[], grid, [GROUP, 1, 1]),
                )?;
                let status = made(sites, &site("status"), side.wait(command_buffer))?;
                if status != Value::unit_variant("Completed") {
                    return Err(Abort {
                        at: site("status"),
                        failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                    });
                }
                let read = made(
                    sites,
                    &site("read-back"),
                    side.read_buffer(output, 0, OUTPUT_BYTES),
                )?;
                let mut node = Node::branch(row.clone(), Vec::new());
                for (i, access) in ACCESSES.into_iter().enumerate() {
                    let results: Vec<u8> = (read.as_chunks::<16>().0.iter())
                        .skip(i)
                        .step_by(ACCESSES.len())
                        .flatten()
                        .copied()
                        .collect();
                    node = node.with(Node::leaf(access, Observed::bytes(results, layout())));
                }
                sites.push(node);
            }
        }
        Ok(())
    }
}

/// The owned fixture and the draws' functions.
const FIXTURE: &str = "pph_accesses";
const VERTEX: &str = "pph_vertex";
const FRAGMENT: &str = "pph_fragment";

/// The draws' target: 4 by 4 `RGBA32Float`, cleared to a value no sample answers.
const SIDE: u32 = 4;
const UNDRAWN: [f64; 4] = [-7.0; 4];

/// Each draw: its name, the minifying and the magnifying filter, and the texels its coordinate
/// moves a pixel along each axis. At the first pixel's centre the coordinate is half of that.
const DRAWS: [(&str, Filter, Filter, [f32; 2]); 4] = [
    (
        "minified-linear",
        Filter::Linear,
        Filter::Nearest,
        [2.0, 2.0],
    ),
    (
        "minified-nearest",
        Filter::Nearest,
        Filter::Linear,
        [1.5, 1.5],
    ),
    (
        "magnified-nearest",
        Filter::Linear,
        Filter::Nearest,
        [0.5, 0.5],
    ),
    (
        "magnified-linear",
        Filter::Nearest,
        Filter::Linear,
        [0.5, 1.0],
    ),
];

/// A plane's samples at a draw's own derivatives, through an argument buffer.
struct PaddedPlaneDraws;

impl PaddedPlaneDraws {
    fn sampler(min: Filter, mag: Filter) -> SamplerSpec {
        let mut spec = SamplerSpec::filtered(min)
            .addressed(Edge::Repeat)
            .for_argument_buffer();
        spec.mag_filter = mag;
        spec
    }

    /// The coordinate's step a pixel, in texture widths.
    fn step(texels: [f32; 2]) -> Vec<u8> {
        texels
            .into_iter()
            .flat_map(|t| (t / N as f32).to_le_bytes())
            .collect()
    }

    fn target() -> TargetSpec {
        TargetSpec::read(PixelFormat::RGBA32Float, [SIDE, SIDE])
    }

    fn colors() -> [Option<ColorState>; 1] {
        [Some(ColorState::new(PixelFormat::RGBA32Float))]
    }
}

impl Case for PaddedPlaneDraws {
    fn name(&self) -> &'static str {
        "padded-plane-draws-handles"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        declared(&HANDLE_NOTICES)
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[VERTEX, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("program", FIXTURE)?;
        let colors = Self::colors();
        inputs.extend([
            Input::bytes(
                "pipeline",
                &RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors).words(),
            ),
            Input::bytes("target", &Self::target().words()),
        ]);
        for (format, channels) in FORMATS {
            inputs.push(Input::bytes(format!("plane:{format:?}"), &plane(channels)));
        }
        for (name, min, mag, texels) in DRAWS {
            let sampler = Self::sampler(min, mag).words();
            inputs.push(Input::bytes(format!("sampler:{name}"), &sampler));
            inputs.push(Input::bytes(format!("step:{name}"), &Self::step(texels)));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: FRAGMENT,
        };
        let source = fixture.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&source.source()))?;
        let colors = Self::colors();
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors)),
        )?;
        let pitch = SIDE * 16;
        let length = (pitch * SIDE) as usize;
        for (format, channels) in FORMATS {
            let bytes = plane(channels);
            let uploads = [Upload::level_0([N, N], N * 2 * channels as u32, N, &bytes)];
            let request = TextureRequest::read_2d(format.as_raw(), N, N).loaded(&uploads);
            let texture = made(
                sites,
                &format!("texture/{format:?}"),
                side.texture(&request),
            )?;
            for (name, min, mag, texels) in DRAWS {
                let row = format!("{format:?}-{name}");
                let site = |site: &str| format!("{row}/{site}");
                let sampler = side.sampler(&Self::sampler(min, mag));
                let sampler = made(sites, &site("sampler"), sampler)?;
                let arguments = made(
                    sites,
                    &site("argument-buffer"),
                    side.argument_buffer(&[
                        ArgumentSlot::Texture(texture),
                        ArgumentSlot::Texture(texture),
                        ArgumentSlot::Sampler(sampler),
                    ]),
                )?;
                let step = made(sites, &site("step"), side.buffer(&Self::step(texels)))?;
                let target = made(sites, &site("target"), side.target(&Self::target()))?;
                let read = made(sites, &site("output"), side.zeroed_buffer(length))?;
                let work = vec![
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::cleared(target, UNDRAWN)]).drawing(
                            vec![
                                RenderStep::Pipeline(pipeline),
                                RenderStep::UseResource {
                                    resource: StepResource::Texture(texture),
                                    usage: ResourceUsage::READ,
                                },
                                RenderStep::VertexBuffer {
                                    buffer: step,
                                    offset: 0,
                                    index: 0,
                                },
                                RenderStep::FragmentBuffer {
                                    buffer: arguments,
                                    offset: 0,
                                    index: 0,
                                },
                                RenderStep::triangle(),
                            ],
                        ),
                    ),
                    RenderWork::ReadTexture {
                        texture: target,
                        into: read,
                        offset: 0,
                        row_pitch: pitch,
                        size: [SIDE, SIDE],
                        plane: Plane::Whole,
                        at: ReadAt::BASE,
                    },
                ];
                let outcome = made(sites, &site("render"), side.render(&work))?;
                program(sites, &site("program"), &outcome, &work);
                let texels = made(sites, &site("read-back"), side.read_buffer(read, 0, length))?;
                let layout = ByteLayout {
                    region: Region::Buffer {
                        offset: 0,
                        length: length as u64,
                    },
                    element: Element::F32,
                    row_offset: 0,
                    row_elements: SIDE * 4,
                    row_pitch: pitch,
                    rows: SIDE,
                    image_pitch: length as u32,
                    images: 1,
                    gaps: Gaps::Compared,
                };
                sites.push(Node::leaf(site("texels"), Observed::bytes(texels, layout)));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes the committed recording of `case` holds at `row`'s `access`.
    fn recorded(case: &str, row: &str, access: &str) -> Option<Vec<u8>> {
        let recording = crate::recording::read(case).ok()?;
        let outcome = recording.answers.first()?.outcomes.first()?;
        let node = (outcome.transcript.root.child(row)?.child(access))
            .unwrap_or_else(|| panic!("{case}: no {row}/{access}"));
        match &node.observed.value {
            Value::Bytes(bytes) => Some(bytes.clone()),
            other => panic!("{case}: {row}/{access} holds {other:?}"),
        }
    }

    /// Metal answers a plane in an argument buffer as it answers it at a slot, bit for bit.
    #[test]
    fn metal_answers_the_two_routes_alike() {
        for (format, _) in FORMATS {
            for (name, _) in rows() {
                for access in ACCESSES {
                    let row = format!("{format:?}-{name}");
                    let by = |route: &str| {
                        recorded(&format!("padded-plane-accesses-{route}"), &row, access)
                    };
                    let (Some(slots), Some(handles)) = (by("slots"), by("handles")) else {
                        return;
                    };
                    assert_eq!(slots, handles, "{row}/{access}");
                }
            }
        }
    }
}
