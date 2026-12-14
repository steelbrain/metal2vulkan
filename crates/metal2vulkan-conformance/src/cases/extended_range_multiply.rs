//! A multiply blend into an `RGB10A8_2P_XR10` target: the destination's colour times the source's
//! (`DestinationColor` and `Zero`, added), the mask a draw multiplies a picture by.
//!
//! Each case clears a 64 by 16 target and draws one full-screen triangle of the owned fixture
//! `rt6_samples`' `half4` fill over it, each output a mask: each colour channel one of [`MASKS`]
//! (zero of either sign, one, fractions, and values below zero and past one) and alpha one of
//! [`ALPHAS`], so every mask meets the cleared colour in every channel. The target's colour words
//! are blitted out, the two top bits of each included, and its alpha plane is recorded as the
//! `float4` the owned `xr_two_planes`' `xr2p_read_float` reads back, which is Metal's own answer
//! rather than a model.
//!
//! - `xr-multiply-planes-clear-a`, `-b` and `-c` multiply the alpha too (`DestinationColor` and
//!   `Zero` for alpha, which reads the destination's alpha) over three clears whose channels lie
//!   below the code of zero, inside the unit range and past the code of one.
//! - `xr-multiply-planes-keep-alpha` keeps the destination's alpha (`Zero` and `One`).
//! - `xr-multiply-planes-masked` writes red and blue alone.
//!
//! Nothing here can fault a GPU: a single-sampled target of the case's own extent, one
//! full-screen triangle, no loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat};

use super::extended_range_targets::{
    blend_notices, fixture, fixture_inputs, half_bits, not_read, program, read_layout, shader_refs,
    shape, texel_layout, Format, FILLS, FILL_HALF, FORMATS, PLANES, READ_FLOAT, VERTEX,
};

/// The target's extent in texels, one output each.
const WIDTH: u32 = 64;
const HEIGHT: u32 = 16;

/// The bytes a `float4` read-back takes.
const READ_BYTES: u32 = 16;

/// The colour masks: zero of either sign, one, fractions of the unit range (code steps among
/// them), and values below zero and past one.
const MASKS: [f32; 20] = [
    0.0,
    -0.0,
    1.0,
    0.5,
    0.25,
    0.75,
    0.125,
    0.875,
    1.0 / 3.0,
    2.0 / 3.0,
    0.1,
    0.9,
    1.0 / 1024.0,
    1023.0 / 1024.0,
    -0.25,
    -1.0,
    1.25,
    2.0,
    4.0,
    -4.0,
];

/// The alpha masks: the unit range's ends, fractions and byte steps, and values outside it.
const ALPHAS: [f32; 10] = [
    0.0,
    1.0,
    0.5,
    0.25,
    0.75,
    1.0 / 255.0,
    254.0 / 255.0,
    0.3,
    -0.5,
    1.5,
];

/// The three clears: channels below the code of zero (384), inside the unit range, and past the
/// code of one (894), none of them a tie between two codes once through `half`.
const CLEARS: [[f64; 4]; 3] = [
    [0.5, -0.5, 1.2, 1.0],
    [0.2, 0.9, -0.7, 0.6],
    [1.0, 0.0, 0.7, 0.2],
];

/// The colour multiply: the destination's colour times the source's, added to nothing.
const MULTIPLY: (BlendFactor, BlendFactor, BlendOperation) = (
    BlendFactor::DestinationColor,
    BlendFactor::Zero,
    BlendOperation::Add,
);

/// One case: a clear, the alpha's blend, and the write mask.
pub struct XrMultiply {
    name: &'static str,
    clear: [f64; 4],
    blend: Blend,
    mask: ColorWriteMask,
}

/// The cases, in a fixed order.
pub fn all() -> Vec<XrMultiply> {
    let multiplied = Blend::separate(MULTIPLY, MULTIPLY);
    let kept = Blend::separate(
        MULTIPLY,
        (BlendFactor::Zero, BlendFactor::One, BlendOperation::Add),
    );
    vec![
        XrMultiply {
            name: "xr-multiply-planes-clear-a",
            clear: CLEARS[0],
            blend: multiplied,
            mask: ColorWriteMask::ALL,
        },
        XrMultiply {
            name: "xr-multiply-planes-clear-b",
            clear: CLEARS[1],
            blend: multiplied,
            mask: ColorWriteMask::ALL,
        },
        XrMultiply {
            name: "xr-multiply-planes-clear-c",
            clear: CLEARS[2],
            blend: multiplied,
            mask: ColorWriteMask::ALL,
        },
        XrMultiply {
            name: "xr-multiply-planes-keep-alpha",
            clear: CLEARS[0],
            blend: kept,
            mask: ColorWriteMask::ALL,
        },
        XrMultiply {
            name: "xr-multiply-planes-masked",
            clear: CLEARS[1],
            blend: multiplied,
            mask: ColorWriteMask::RED.union(ColorWriteMask::BLUE),
        },
    ]
}

/// The format every case targets: `RGB10A8_2P_XR10`, whose colour words a blit moves.
fn format() -> &'static Format {
    (FORMATS.iter())
        .find(|f| f.format == PixelFormat::RGB10A82PXR10)
        .expect("the two-plane format is one of the extended-range formats")
}

/// The fill's `half4` of each output: colour channels from [`MASKS`] at strides of one, of
/// [`MASKS`]' length and of three outputs, so each channel meets every mask, and alpha from
/// [`ALPHAS`] at a stride of seven.
fn masks() -> Vec<u8> {
    let n = MASKS.len();
    (0..(WIDTH * HEIGHT) as usize)
        .flat_map(|i| {
            [
                MASKS[i % n],
                MASKS[(i / n) % n],
                MASKS[(i / 3) % n],
                ALPHAS[(i / 7) % ALPHAS.len()],
            ]
        })
        .map(half_bits)
        .flat_map(u16::to_le_bytes)
        .collect()
}

impl XrMultiply {
    fn target(&self) -> TargetSpec {
        TargetSpec::read(PixelFormat::RGB10A82PXR10, [WIDTH, HEIGHT])
    }

    fn colors(&self) -> [Option<ColorState>; 1] {
        [Some(
            ColorState::new(PixelFormat::RGB10A82PXR10)
                .masked(self.mask)
                .blended(self.blend),
        )]
    }

    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FILL_HALF, colors)
    }
}

impl Case for XrMultiply {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // `rt6_samples` is a fast-math module, so a pipeline that stores its `half4` fill into a
        // colour attachment announces that the half output's rounding may not be Metal's; and the
        // two-plane target's blend of its codes announces its own notes (`blend_notices`). Only
        // the notice set is loosened: every word and read still compares exactly.
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::HalfOutputFastMathBlend.code(),
        )];
        allowances.extend(blend_notices(PixelFormat::RGB10A82PXR10, Some(&self.blend)));
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = shader_refs(FILLS, &[VERTEX, FILL_HALF])?;
        shaders.extend(shader_refs(PLANES, &[READ_FLOAT])?);
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("fills", FILLS)?;
        inputs.extend(fixture_inputs("planes", PLANES)?);
        let colors = self.colors();
        inputs.extend([
            Input::bytes("pipeline", &self.pipeline(&colors).words()),
            Input::bytes("target", &self.target().words()),
            Input::bytes(
                "clear",
                &self
                    .clear
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            Input::bytes("buffer:values", &masks()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fills = fixture(FILLS, VERTEX)
            .loaded()
            .map_err(|why| not_read("library/fills", why))?;
        let library = made(sites, "library/fills", side.library(&fills.source()))?;
        let colors = self.colors();
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &self.pipeline(&colors)),
        )?;
        let planes = fixture(PLANES, READ_FLOAT)
            .loaded()
            .map_err(|why| not_read("library/planes", why))?;
        let planes = made(sites, "library/planes", side.library(&planes.source()))?;
        let read = made(
            sites,
            "pipeline/read",
            side.compute_pipeline(planes, READ_FLOAT),
        )?;
        let values = made(sites, "buffer/values", side.buffer(&masks()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?;
        let target = made(sites, "target", side.target(&self.target()))?;
        let format = format();
        let texel_bytes = (WIDTH * HEIGHT * format.texel) as usize;
        let texels = made(sites, "buffer/texels", side.zeroed_buffer(texel_bytes))?;
        let read_bytes = (WIDTH * HEIGHT * READ_BYTES) as usize;
        let reads = made(sites, "buffer/reads", side.zeroed_buffer(read_bytes))?;

        let work = vec![
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, self.clear)]).drawing(vec![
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
                ]),
            ),
            RenderWork::ReadTexture {
                texture: target,
                into: texels,
                offset: 0,
                row_pitch: WIDTH * format.texel,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
            RenderWork::Dispatch(Dispatch {
                pipeline: read,
                buffers: vec![(reads, 0), (extent, 0)],
                textures: vec![target],
                grid: [WIDTH, HEIGHT, 1],
                threads: [32, 16, 1],
            }),
        ];
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);
        let stored = call(
            sites,
            "read-back/texels",
            side.read_buffer(texels, 0, texel_bytes),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf(
            "texels",
            Observed::bytes(stored, texel_layout(format, [WIDTH, HEIGHT])),
        ));
        let got = call(
            sites,
            "read-back/reads",
            side.read_buffer(reads, 0, read_bytes),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf(
            "reads",
            Observed::bytes(got, read_layout(WIDTH, HEIGHT)),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every case has a name of its own and multiplies the colour.
    #[test]
    fn the_cases_multiply_the_colour() {
        let cases = all();
        let names: BTreeSet<_> = cases.iter().map(|case| case.name).collect();
        assert_eq!(names.len(), cases.len());
        for case in &cases {
            let b = case.blend;
            assert_eq!(
                (b.source_rgb, b.destination_rgb, b.rgb),
                MULTIPLY,
                "{}",
                case.name
            );
        }
    }

    /// Each colour channel meets every mask, and alpha every alpha mask, in one draw.
    #[test]
    fn every_mask_reaches_every_channel() {
        let bytes = masks();
        let halves: Vec<u16> = (bytes.chunks_exact(2))
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        for channel in 0..4 {
            let got: BTreeSet<u16> = halves.iter().skip(channel).step_by(4).copied().collect();
            let want: BTreeSet<u16> = match channel {
                3 => ALPHAS.iter().map(|&x| half_bits(x)).collect(),
                _ => MASKS.iter().map(|&x| half_bits(x)).collect(),
            };
            assert_eq!(got, want, "channel {channel}");
        }
    }

    /// No clear channel lies on a tie between two codes once through `half`: the clear's codes
    /// are a question of the blend's destination, not of the clear's rounding.
    #[test]
    fn no_clear_is_a_tie() {
        for clear in CLEARS {
            for value in &clear[..3] {
                let half = f64::from(crate::cases::shared_exponent_storage::half_value(
                    half_bits(*value as f32),
                ));
                let code = 384.0 + 510.0 * half;
                assert!(
                    (code - code.floor() - 0.5).abs() > 0.01,
                    "{value}: code {code}"
                );
            }
        }
    }
}
