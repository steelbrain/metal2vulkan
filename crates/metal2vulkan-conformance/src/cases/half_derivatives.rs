//! The derivatives of a `half` that two neighbours' difference does not fit: what Metal gives, whose
//! library declares each of `dfdx`, `dfdy` and `fwidth` to return the type it takes (MSL 4.1, 6.11.1.1).
//!
//! One case over the owned fixture `fragment_half_derivatives`: every pixel of an 8 by 8 target reads
//! its own `half` of a table and writes the three derivatives, widened to `float`, and whether
//! `fwidth` compares at or above one, whose first quad's halves, 1 and the one nearest 0.0001,
//! differ by a `float` below one that rounds to one as a `half`.
//!
//! Nothing here can fault a GPU: one draw of one triangle, one 8 by 8 target, no loop.

use crate::case::{call, drawn_or_refused, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

const FIXTURE: Fixture = Fixture {
    name: "fragment_half_derivatives",
    entry: "hd_differences",
};

const VERTEX: &str = "hd_triangle";

/// The target's side in pixels.
const SIDE: u32 = 8;

/// The target's format: four floats a pixel.
const FORMAT: PixelFormat = PixelFormat::RGBA32Float;

/// Bytes one texel takes.
const TEXEL: u32 = 16;

/// The bytes the target's texels take.
const BYTES: usize = (SIDE * SIDE * TEXEL) as usize;

/// Every channel of the clear value.
const CLEAR: f64 = -1.0;

/// The one colour attachment the pipeline writes.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The table's halves by their bits, a row of the target after another. The first quad's columns
/// are 1 and the half nearest 0.0001. Every other value is a hash's, its magnitude from 2^-4 to
/// 2^10, so no difference of two is below the smallest normal half.
fn table() -> [u16; (SIDE * SIDE) as usize] {
    let mut table = [0; (SIDE * SIDE) as usize];
    for (at, bits) in (0u32..).zip(&mut table) {
        let (x, y) = (at % SIDE, at / SIDE);
        let mut hash = at.wrapping_add(1).wrapping_mul(0x9E37_79B1);
        hash = (hash ^ (hash >> 15)).wrapping_mul(0x85EB_CA6B);
        hash ^= hash >> 13;
        let exponent = 11 + (hash >> 16) % 14;
        *bits = match (x, y) {
            (0, 0 | 1) => 0x3C00,
            (1, 0 | 1) => 0x068E,
            _ => ((hash & 0x83FF) | exponent << 10) as u16,
        };
    }
    table
}

/// The table's bytes.
fn table_bytes() -> Vec<u8> {
    table().into_iter().flat_map(u16::to_le_bytes).collect()
}

fn target_spec() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE, SIDE])
}

fn pipeline_spec() -> RenderPipelineSpec<'static> {
    let fragment = StageFunction::named(FIXTURE.entry);
    RenderPipelineSpec::of(StageFunction::named(VERTEX), Some(fragment), &COLORS)
}

/// The layout of the target's texels, a row of the layout a row of pixels and its element 4x + c
/// channel c of pixel x.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: SIDE * 4,
        row_pitch: SIDE * TEXEL,
        rows: SIDE,
        image_pitch: SIDE * SIDE * TEXEL,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The case.
pub struct HalfDerivatives;

/// The case of the family.
pub fn case() -> HalfDerivatives {
    HalfDerivatives
}

impl Case for HalfDerivatives {
    fn name(&self) -> &'static str {
        "half-derivatives"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for entry in [VERTEX, FIXTURE.entry] {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", FIXTURE.name),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(FIXTURE.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let text = |name: &str, extension| {
            Ok::<_, String>(Input {
                name: name.to_owned(),
                digest: Digest::sha256(FIXTURE.text(extension)?.as_bytes()),
            })
        };
        Ok(vec![
            text("air", RUNTIME_TEXT)?,
            text("air-typed", METAL_TEXT)?,
            Input::bytes("target", &target_spec().words()),
            Input::bytes("pipeline", &pipeline_spec().words()),
            Input::bytes("buffer:0", &table_bytes()),
            Input::bytes("clear", &CLEAR.to_le_bytes()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let target = made(sites, "target", side.target(&target_spec()))?;
        let table = made(sites, "buffer/0", side.buffer(&table_bytes()))?;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(BYTES))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &pipeline_spec()),
        )?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::FragmentBuffer {
                buffer: table,
                offset: 0,
                index: 0,
            },
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
        ];
        let work = [
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [CLEAR; 4])]).drawing(steps),
            ),
            RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: 0,
                row_pitch: SIDE * TEXEL,
                size: [SIDE, SIDE],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, BYTES),
            |_| Value::Absent,
        )?;
        let texels = Node::leaf("texels", Observed::bytes(bytes, layout()));
        let refused = outcome.refusal(0).or_else(|| outcome.refusal(1));
        sites.push(drawn_or_refused(texels, refused));
        Ok(())
    }
}
