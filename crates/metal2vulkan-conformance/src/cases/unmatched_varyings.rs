//! Whether Metal links a render pipeline whose fragment input differs from what its vertex function
//! writes, and what such an input reads where it does.
//!
//! The translator's link refuses a fragment input whose key no vertex output writes, or whose
//! output of its key differs in type, as `Unsupported{UnmatchedVarying}` naming how
//! (`VaryingCause`): `NotRepresentable` for each shape this case draws, as Metal's link error. This
//! case asks Metal the question that refusal rests on, one row a shape, over the owned fixture
//! `unmatched_varyings/unmatched_varyings`:
//!
//! - `float4`: the input read as the `float4` the vertex function writes, the control;
//! - `int4`: read as an `int4`, another numeric class (`NumericClass`);
//! - `half4`: read as a `half4`, another bit width (`BitWidth`);
//! - `float2`: read as a `float2`, another component count alone, behind a vertex function whose
//!   module does not state `agx.allow_mismatched_component_counts` (`ComponentCount`);
//! - `unwritten`: `user(locn1)`, which no vertex output writes (`KeyUnwritten`).
//!
//! `uv_vertex` draws Metal's fullscreen triangle and writes `user(locn0)` as (0.25, 0.5, 0.75, 1.0)
//! at every vertex. Every input is read flat, so the value is the provoking vertex's and no
//! interpolation enters the answer. Each fragment function returns the bits it read as a `uint4`
//! into a 4 by 4 `RGBA32Uint` target cleared to 7, read back whole: a row whose pipeline links
//! answers sixteen texels, which say whether the input reads the written bits, zero, or bits that
//! differ from pixel to pixel. A row whose pipeline either side refuses answers that refusal at its
//! pipeline's site and at its own.
//!
//! The mesh form of the same shapes (a fragment input behind a mesh function) is not asked: it needs
//! an object and mesh pipeline of its own, which this question does not.
//!
//! Nothing here can fault a GPU: one triangle a row into one 4 by 4 target, no buffer the
//! functions read, no loop.

use crate::case::{
    call, drawn_or_refused, made, pipeline_or_refused, refused_leg, Abort, Case, Failure, Handle,
    Input, MetalSource, Side,
};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::PixelFormat;

/// The fixture every function of the case lives in.
const FIXTURE: &str = "unmatched_varyings/unmatched_varyings";

/// The vertex function: Metal's fullscreen triangle, writing `user(locn0)` as a `float4`.
const VERTEX: &str = "uv_vertex";

/// The rows: each row's site and its fragment function.
const SHAPES: [(&str, &str); 5] = [
    ("float4", "uv_float4"),
    ("int4", "uv_int4"),
    ("half4", "uv_half4"),
    ("float2", "uv_float2"),
    ("unwritten", "uv_unwritten"),
];

/// The target's extent in texels.
const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;

/// The target's format: four 32-bit unsigned words a texel, the bits each function returns.
const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;

/// Bytes one row of texels takes.
const ROW_PITCH: u32 = WIDTH * 16;

/// Bytes one target takes, which is its row's slice of the read-back buffer.
const TARGET_BYTES: u32 = HEIGHT * ROW_PITCH;

/// Every channel of the clear value, so a texel the draw did not write reads as no answer of an
/// input's.
const CLEAR: u32 = 7;

/// The one colour attachment every pipeline writes.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The target every row draws into: private, since the blit reads it back.
fn target_spec() -> TargetSpec {
    TargetSpec::read(FORMAT, [WIDTH, HEIGHT])
}

/// The pipeline of the row whose fragment function is `fragment`.
fn pipeline_spec(fragment: &str) -> RenderPipelineSpec<'_> {
    RenderPipelineSpec::of(
        StageFunction::named(VERTEX),
        Some(StageFunction::named(fragment)),
        &COLORS,
    )
}

/// The layout a row's target is read under: one row of the layout per row of texels, one element
/// per channel, so a diff names the pixel and the channel.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [WIDTH, HEIGHT, 1],
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: WIDTH * 4,
        row_pitch: ROW_PITCH,
        rows: HEIGHT,
        image_pitch: HEIGHT * ROW_PITCH,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The case.
pub struct UnmatchedVaryings;

/// The case the suite holds.
pub fn all() -> Vec<UnmatchedVaryings> {
    vec![UnmatchedVaryings]
}

impl UnmatchedVaryings {
    /// The fixture under the entry point `entry`.
    fn fixture(entry: &'static str) -> Fixture {
        Fixture {
            name: FIXTURE,
            entry,
        }
    }
}

impl Case for UnmatchedVaryings {
    fn name(&self) -> &'static str {
        "unmatched-varyings"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        let entries = std::iter::once(VERTEX).chain(SHAPES.iter().map(|(_, entry)| *entry));
        for entry in entries {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(
                        Self::fixture(VERTEX).text(extension)?.as_bytes(),
                    ),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Self::fixture(VERTEX);
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("target", &target_spec().words()),
            Input::bytes(
                "pipelines",
                &SHAPES
                    .iter()
                    .flat_map(|(_, entry)| pipeline_spec(entry).words())
                    .collect::<Vec<u8>>(),
            ),
            // The clear value is part of the answer: a texel the draw did not write holds it.
            Input::bytes("clear", &CLEAR.to_le_bytes()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Self::fixture(VERTEX).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        // One target for every row: each pass clears it, and the pieces of one command buffer run
        // in the order the case lists them, so a row reads only its own draw.
        let target = made(sites, "target", side.target(&target_spec()))?;
        let read_back = made(
            sites,
            "buffer/read-back",
            side.zeroed_buffer(SHAPES.len() * TARGET_BYTES as usize),
        )?;

        // A pipeline Metal or we refuse is recorded at its own site and the case carries on, so
        // each shape answers at its own row whatever the others do.
        let pipelines: Vec<Result<Handle, Failure>> = SHAPES
            .iter()
            .map(|(shape, entry)| {
                pipeline_or_refused(
                    sites,
                    &format!("{shape}/pipeline"),
                    side.render_pipeline(library, &pipeline_spec(entry)),
                )
            })
            .collect();

        // One command buffer: a pass and a blit for each pipeline made, each blit writing its
        // row's slice of the read-back buffer.
        let mut drawn = Vec::new();
        let mut work = Vec::new();
        for (at, pipeline) in pipelines.iter().enumerate() {
            let Ok(pipeline) = pipeline else { continue };
            drawn.push(at);
            let steps = vec![RenderStep::Pipeline(*pipeline), RenderStep::triangle()];
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [f64::from(CLEAR); 4])])
                    .drawing(steps),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: at as u64 * u64::from(TARGET_BYTES),
                row_pitch: ROW_PITCH,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, SHAPES.len() * TARGET_BYTES as usize),
            |_| Value::Absent,
        )?;

        for (at, (shape, _)) in SHAPES.iter().enumerate() {
            let first = at * TARGET_BYTES as usize;
            let texels = bytes[first..first + TARGET_BYTES as usize].to_vec();
            let row = Node::branch(*shape, Vec::new())
                .with(Node::leaf("texels", Observed::bytes(texels, layout())));
            // A row whose pipeline, pass or read a side refused has no texels: its slice holds the
            // buffer's zeros, which no site records, so the refusal is the row's answer.
            let pass = drawn.iter().position(|held| *held == at).map(|k| 2 * k);
            let refused = refused_leg(&pipelines[at], &outcome, pass)
                .or_else(|| pass.and_then(|piece| outcome.refusal(piece + 1)));
            sites.push(drawn_or_refused(row, refused));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row's fragment function is an entry of the fixture's text, under its own name, and no
    /// two rows share one.
    #[test]
    fn every_row_names_its_own_fragment_function() {
        let text = UnmatchedVaryings::fixture(VERTEX)
            .text(RUNTIME_TEXT)
            .expect("fixture");
        let mut seen = std::collections::BTreeSet::new();
        for (shape, entry) in SHAPES {
            assert!(text.contains(&format!("@{entry}(")), "{shape}: {entry}");
            assert!(seen.insert(entry), "{shape}: {entry} twice");
        }
        assert!(text.contains(&format!("@{VERTEX}(")));
    }
}
