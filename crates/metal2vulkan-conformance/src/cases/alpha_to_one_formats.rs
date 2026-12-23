//! `alphaToOneEnabled` at color attachment 0, over the formats whose image does not hold Metal's
//! alpha as its own alpha.
//!
//! Metal replaces the alpha a fragment function returns to color 0 by one before anything reads it:
//! the blend's factors, then the store (`alpha_coverage_pairs`' `a2one-on-1-*` hold that on
//! `RGBA8Unorm`). Vulkan replaces the alpha lane of the function's output after the function has run.
//! The two are the same where that lane is Metal's alpha. They are not where the function stores an
//! extended-range format's codes, computed with its own alpha, nor where the image holds Metal's
//! alpha in another channel (`ARGB8Unorm`; `A8Unorm`, where the device has no alpha-only format).
//!
//! One case per format and sample count, each three draws into targets of their own, cleared, of a
//! full-screen fill whose alpha is below one at every pixel (`rt6_samples`' `float4` fill):
//!
//! - `plain`, unblended: the stored alpha is one, and the colors are the source's;
//! - `over`, premultiplied source-over (one, and one minus the source's alpha): the destination's
//!   factor is zero;
//! - `kept`, one minus the source's alpha, and the source's alpha: the source's factor is zero and
//!   the destination's one, so the target keeps the clear's color and alpha.
//!
//! At one sample the target is read back, and at four, every sample of a pixel holding the same
//! value, the texture the pass resolves into is. `RGB10A8_2P_XR10` takes one sample alone (the
//! runtime refuses its multisampled target), and its alpha plane, which the blit leaves out, is read
//! by a kernel and recorded as the byte of each `float` read (`alpha`). `BGRA8Unorm` is the format whose image does hold Metal's alpha.
//!
//! Every drawn value is a code of the format's (a multiple of 1/255, which is two codes of an
//! extended-range format), as is the clear, so no store rounds.
//!
//! Nothing here can fault a GPU: small targets of the case's own extent, full-screen triangles, no
//! loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Element, Node, Observed, Sites, Value};
use crate::values::StoreAction;
use metal2vulkan::metal::{BlendFactor as F, PixelFormat};

use super::extended_range_targets::{
    blend_notices, fixture, fixture_inputs, not_read, padding_layout, program, shader_refs, shape,
    texel_layout, Format, FILLS, FILL_FLOAT, FORMATS, PLANES, READ_FLOAT, VERTEX,
};

/// The target's side.
const SIDE: u32 = 16;

/// The pixels of a target.
const COUNT: usize = (SIDE * SIDE) as usize;

/// The bytes a `float4` read-back takes a texel.
const READ_BYTES: u32 = 16;

/// The clear color, each a multiple of 1/255.
const CLEAR: [f64; 4] = [0.2, 0.4, 0.6, 0.4];

/// The draws, by name, with each one's blend.
const DRAWS: [(&str, Option<Blend>); 3] = [
    ("plain", None),
    ("over", Some(Blend::added(F::One, F::OneMinusSourceAlpha))),
    (
        "kept",
        Some(Blend::added(F::OneMinusSourceAlpha, F::SourceAlpha)),
    ),
];

/// An 8-bit format of `texel` channels, one byte each.
const fn bytes(slug: &'static str, format: PixelFormat, texel: u32) -> Format {
    Format {
        slug,
        format,
        texel,
        word: Element::U8,
        words: texel,
        copies: true,
    }
}

/// The formats, with each one's case names at one sample and at four.
const CASES: [(Format, &str, Option<&str>); 6] = [
    (
        bytes("bgra8", PixelFormat::BGRA8Unorm, 4),
        "a2one-bgra8-x1",
        Some("a2one-bgra8-x4"),
    ),
    (
        bytes("argb8", PixelFormat::ARGB8Unorm, 4),
        "a2one-argb8-x1",
        Some("a2one-argb8-x4"),
    ),
    (
        bytes("a8", PixelFormat::A8Unorm, 1),
        "a2one-a8-x1",
        Some("a2one-a8-x4"),
    ),
    (FORMATS[0], "a2one-bgra10xr-x1", Some("a2one-bgra10xr-x4")),
    (FORMATS[2], "a2one-bgr10xr-x1", Some("a2one-bgr10xr-x4")),
    (FORMATS[4], "a2one-planes-x1", None),
];

/// One case: the draws of one format at one sample count, under alpha to one.
pub struct AlphaToOne {
    name: &'static str,
    format: Format,
    samples: u32,
}

/// Every case, in a fixed order.
pub fn all() -> Vec<AlphaToOne> {
    let mut cases = Vec::new();
    for (format, one, four) in CASES {
        cases.push(AlphaToOne {
            name: one,
            format,
            samples: 1,
        });
        if let Some(name) = four {
            cases.push(AlphaToOne {
                name,
                format,
                samples: 4,
            });
        }
    }
    cases
}

/// The value the fill writes at pixel `at`: a color each side of the unit range and in it, and an
/// alpha from 0 to 254 of 255.
fn value(at: usize) -> [f32; 4] {
    let color = |step: usize| ((at * step) % 316) as f32 / 255.0 - 32.0 / 255.0;
    let alpha = ((at * 37) % 255) as f32 / 255.0;
    [color(7), color(61), color(143), alpha]
}

impl AlphaToOne {
    /// The fill's buffer: each pixel's value, once a sample.
    fn values(&self) -> Vec<u8> {
        (0..COUNT)
            .flat_map(|at| std::iter::repeat_n(value(at), self.samples as usize))
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    fn colors(&self, blend: Option<Blend>) -> [Option<ColorState>; 1] {
        let color = ColorState::new(self.format.format);
        [Some(match blend {
            Some(blend) => color.blended(blend),
            None => color,
        })]
    }

    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FILL_FLOAT, colors)
            .multisampled(self.samples)
            .alpha_to_one()
    }

    /// The texture read back: the target itself at one sample, else what it resolves into.
    fn read(&self) -> TargetSpec {
        TargetSpec::read(self.format.format, [SIDE, SIDE])
    }

    fn multisampled(&self) -> TargetSpec {
        TargetSpec::plain(self.format.format, [SIDE, SIDE]).multisampled(self.samples)
    }
}

impl Case for AlphaToOne {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// The notices of `kept`'s blend of an extended-range target's codes (`blend_notices`), whose
    /// factors are zero and one: every texel compares exactly.
    fn allowances(&self) -> Vec<Allowance> {
        blend_notices(self.format.format, Some(&Blend::added(F::Zero, F::One)))
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = shader_refs(FILLS, &[VERTEX, FILL_FLOAT])?;
        if !self.format.copies {
            shaders.extend(shader_refs(PLANES, &[READ_FLOAT])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("fills", FILLS)?;
        if !self.format.copies {
            inputs.extend(fixture_inputs("planes", PLANES)?);
        }
        for (draw, blend) in DRAWS {
            let colors = self.colors(blend);
            inputs.push(Input::bytes(
                format!("pipeline:{draw}"),
                &self.pipeline(&colors).words(),
            ));
        }
        inputs.extend([
            Input::bytes("format", &self.format.format.as_raw().to_le_bytes()),
            Input::bytes("read", &self.read().words()),
            Input::bytes(
                "clear",
                &CLEAR
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            Input::bytes("buffer:values", &self.values()),
            Input::bytes("buffer:shape", &shape(SIDE, self.samples)),
        ]);
        if self.samples > 1 {
            inputs.push(Input::bytes("target", &self.multisampled().words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fills = fixture(FILLS, VERTEX)
            .loaded()
            .map_err(|why| not_read("library/fills", why))?;
        let library = made(sites, "library/fills", side.library(&fills.source()))?;
        let values = made(sites, "buffer/values", side.buffer(&self.values()))?;
        let extent = made(
            sites,
            "buffer/shape",
            side.buffer(&shape(SIDE, self.samples)),
        )?;
        let reader = match self.format.copies {
            true => None,
            false => {
                let planes = fixture(PLANES, READ_FLOAT)
                    .loaded()
                    .map_err(|why| not_read("library/planes", why))?;
                let held = made(sites, "library/planes", side.library(&planes.source()))?;
                let read = side.compute_pipeline(held, READ_FLOAT);
                Some(made(sites, "pipeline/read", read)?)
            }
        };
        let row = SIDE * self.format.texel;
        let texel_bytes = (row * SIDE) as usize;
        let read_bytes = (SIDE * SIDE * READ_BYTES) as usize;
        for (draw, blend) in DRAWS {
            let colors = self.colors(blend);
            let pipeline = made(
                sites,
                &format!("pipeline/{draw}"),
                side.render_pipeline(library, &self.pipeline(&colors)),
            )?;
            let stored = made(sites, &format!("target/{draw}"), side.target(&self.read()))?;
            let color = match self.samples {
                1 => PassColor::cleared(stored, CLEAR),
                _ => {
                    let samples = side.target(&self.multisampled());
                    let samples = made(sites, &format!("samples/{draw}"), samples)?;
                    PassColor::cleared(samples, CLEAR)
                        .resolving(stored)
                        .stored(StoreAction::MultisampleResolve)
                }
            };
            let steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::FragmentBuffer {
                    buffer: values,
                    offset: 0,
                    index: 0,
                },
                RenderStep::FragmentBuffer {
                    buffer: extent,
                    offset: 0,
                    index: 1,
                },
                RenderStep::triangle(),
            ];
            let texels = side.zeroed_buffer(texel_bytes);
            let texels = made(sites, &format!("buffer/{draw}"), texels)?;
            let mut work = vec![
                RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps)),
                RenderWork::ReadTexture {
                    texture: stored,
                    into: texels,
                    offset: 0,
                    row_pitch: row,
                    size: [SIDE, SIDE],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                },
            ];
            // The blit leaves out a two-plane target's alpha, which a kernel reads.
            let reads = match reader {
                Some(reader) => {
                    let reads = side.zeroed_buffer(read_bytes);
                    let reads = made(sites, &format!("buffer/{draw}-read"), reads)?;
                    work.push(RenderWork::Dispatch(Dispatch {
                        pipeline: reader,
                        buffers: vec![(reads, 0), (extent, 0)],
                        textures: vec![stored],
                        grid: [SIDE, SIDE, 1],
                        threads: [16, 16, 1],
                    }));
                    Some(reads)
                }
                None => None,
            };
            let at = format!("render/{draw}");
            let outcome = call(sites, &at, side.render(&work), |_| Value::Absent)?;
            program(sites, &format!("program/{draw}"), &outcome, &work);
            let at = format!("read-back/{draw}");
            let held = side.read_buffer(texels, 0, texel_bytes);
            let held = call(sites, &at, held, |_| Value::Absent)?;
            sites.push(Node::leaf(
                format!("texels/{draw}"),
                Observed::bytes(held, texel_layout(&self.format, [SIDE, SIDE])),
            ));
            if let Some(reads) = reads {
                let at = format!("read-back/{draw}-read");
                let held = side.read_buffer(reads, 0, read_bytes);
                let held = call(sites, &at, held, |_| Value::Absent)?;
                let alpha = (held.as_chunks::<16>().0.iter())
                    .map(|&[.., a, b, c, d]| f32::from_le_bytes([a, b, c, d]))
                    .map(|alpha| (alpha * 255.0).round() as u8)
                    .collect();
                sites.push(Node::leaf(
                    format!("alpha/{draw}"),
                    Observed::bytes(alpha, padding_layout([SIDE, SIDE])),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each pixel's alpha is below one, so a store that ignored alpha to one would show; and the
    /// colors reach past the unit range on both sides.
    #[test]
    fn every_drawn_alpha_is_below_one() {
        let values: Vec<_> = (0..COUNT).map(value).collect();
        assert!(values.iter().all(|v| (0.0..1.0).contains(&v[3])));
        let colors = || values.iter().flat_map(|v| &v[..3]);
        assert!(colors().any(|&c| c < 0.0) && colors().any(|&c| c > 1.0));
    }
}
