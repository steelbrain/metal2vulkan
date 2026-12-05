//! Two two-plane extended-range targets (`RGB10A8_2P_XR10`) at colour attachments 0 and 2 of one
//! pass, an `RGBA8Unorm` attachment between them, both blended under premultiplied source-over
//! (one and one minus the source's alpha, added, for color and alpha alike).
//!
//! Where the format's alpha plane renders is the question: beside its color plane, a second image
//! of each texel Metal holds, so a pass of two such targets and another attachment holds five
//! images, and each blend reads its own target's destination alpha byte. The single-target blends
//! of [`super::extended_range_blends`] ask the blend itself at attachment 0.
//!
//! One case: two 128 x 64 targets, each cleared to `CLEAR` in a first pass and then given random
//! color words through `replaceRegion:` (which moves a two-plane texture's color words alone, so
//! the alpha plane keeps the clear's byte), and one full-screen draw of the owned fixture
//! `xr_plane_pair`'s `xpp_pair` in a second pass that loads them: colour 0 from the probe's 8,192
//! `half4` outputs of [`super::extended_range_targets`], colour 2 from the same outputs in reverse
//! order, colour 1 a constant. Each target's color words are blitted out, and its whole texels are
//! recorded as the `float4` Metal's own `xr_two_planes`'s `xr2p_read_float` reads back, the alpha
//! plane's byte among them, and as the gathers of red and of alpha `xr_plane_pair`'s `xpp_gather`
//! takes at the corner each texel shares with the texels right of and below it (two `float4`s a
//! texel), a gather of each plane.
//!
//! Nothing here can fault a GPU: single-sampled targets of the case's own extent, one full-screen
//! triangle a pass, no loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::{BlendFactor, PixelFormat};

use super::extended_range_targets::{
    blend_notices, fixture, fixture_inputs, half_bytes, not_read, program, read_layout,
    shader_refs, shape, texel_layout, FORMATS, HEIGHT, PLANES, READ_FLOAT, WIDTH,
};

/// The owned fixture whose fragment function writes colours 0 and 2 from two buffers.
const PAIR: &str = "xr_plane_pair";

/// Its vertex function, the full-screen triangle, and its fragment function.
const VERTEX: &str = "xpp_vertex";
const FRAGMENT: &str = "xpp_pair";

/// Its kernel that gathers red and alpha.
const GATHER: &str = "xpp_gather";

/// The format of the two targets.
const TWO: PixelFormat = PixelFormat::RGB10A82PXR10;

/// The format of the attachment between them.
const BETWEEN: PixelFormat = PixelFormat::RGBA8Unorm;

/// The clear of the two targets: color values across the codes' range, one past 1, and an alpha
/// whose byte is not one of the outputs' common ones.
const CLEAR: [f64; 4] = [0.25, -0.25, 1.175_490_196_078_431_4, 0.6];

/// The outputs one draw covers.
const COUNT: usize = (WIDTH * HEIGHT) as usize;

/// The bytes a `float4` read-back takes.
const READ_BYTES: u32 = 16;

/// The case's color words of target `n` (0 or 2): a random code in each of three 10-bit fields and
/// two random top bits, which Metal neither reads nor keeps, from an xorshift64* seeded by `n`.
fn words(n: u64) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n + 1);
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(2_685_821_657_736_338_717)
    };
    (0..COUNT)
        .flat_map(|_| {
            let word = next();
            let fields = (word >> 16) as u32 & 0x3fff_ffff;
            let top = ((word >> 50) as u32 & 3) << 30;
            (top | fields).to_le_bytes()
        })
        .collect()
}

/// The `half4` outputs colour 2 takes: colour 0's, texel by texel in reverse order.
fn reversed_half_bytes() -> Vec<u8> {
    let forward = half_bytes();
    forward
        .as_chunks::<8>()
        .0
        .iter()
        .rev()
        .flatten()
        .copied()
        .collect()
}

/// The case.
pub struct PlanePair {
    blend: Blend,
}

/// The family's one case.
pub fn all() -> Vec<PlanePair> {
    vec![PlanePair {
        blend: Blend::added(BlendFactor::One, BlendFactor::OneMinusSourceAlpha),
    }]
}

impl PlanePair {
    /// A target of the format: shared, because its color words go in through `replaceRegion:`, and
    /// read, because a kernel reads its texels back.
    fn target(&self) -> TargetSpec {
        TargetSpec::read(TWO, [WIDTH, HEIGHT]).shared()
    }

    /// The attachment between the two targets.
    fn between(&self) -> TargetSpec {
        TargetSpec::read(BETWEEN, [WIDTH, HEIGHT])
    }

    /// The attachments' states: the two targets blended, the one between them not.
    fn colors(&self) -> [Option<ColorState>; 3] {
        [
            Some(ColorState::new(TWO).blended(self.blend)),
            Some(ColorState::new(BETWEEN)),
            Some(ColorState::new(TWO).blended(self.blend)),
        ]
    }

    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FRAGMENT, colors)
    }
}

impl Case for PlanePair {
    fn name(&self) -> &'static str {
        "xr-planes-pair-premul"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // `xr_plane_pair` is a fast-math module whose `half4` outputs a pipeline blends, as
        // `rt6_samples`' fill is in `extended_range_blends`.
        // And a declaration, which loosens no value: `xpp_gather` stores at `2 i` and `2 i + 1` of
        // an index of the texture's width, which the translator does not find disjoint between two
        // threads of one SIMD-group, so the runtime's pipeline notes SIMD-group access pairs on
        // every device (`crate::replay::simdgroup_access_order_notice`).
        let mut allowances = vec![
            crate::replay::notice_allowance(Degradation::HalfOutputFastMathBlend.code()),
            crate::replay::simdgroup_access_order_notice(),
        ];
        allowances.extend(blend_notices(TWO, Some(&self.blend)));
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = shader_refs(PAIR, &[VERTEX, FRAGMENT, GATHER])?;
        shaders.extend(shader_refs(PLANES, &[READ_FLOAT])?);
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("pair", PAIR)?;
        inputs.extend(fixture_inputs("planes", PLANES)?);
        let colors = self.colors();
        inputs.extend([
            Input::bytes("blend", &self.blend.words()),
            Input::bytes("pipeline", &self.pipeline(&colors).words()),
            Input::bytes("target", &self.target().words()),
            Input::bytes("between", &self.between().words()),
            Input::bytes(
                "clear",
                &CLEAR
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            Input::bytes("texture:words0", &words(0)),
            Input::bytes("texture:words2", &words(2)),
            Input::bytes("buffer:zeros", &half_bytes()),
            Input::bytes("buffer:twos", &reversed_half_bytes()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let pair = fixture(PAIR, VERTEX)
            .loaded()
            .map_err(|why| not_read("library/pair", why))?;
        let library = made(sites, "library/pair", side.library(&pair.source()))?;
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
        let gather = made(
            sites,
            "pipeline/gather",
            side.compute_pipeline(library, GATHER),
        )?;
        let zeros = made(sites, "buffer/zeros", side.buffer(&half_bytes()))?;
        let twos = made(sites, "buffer/twos", side.buffer(&reversed_half_bytes()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?;
        let targets = [
            made(sites, "target/0", side.target(&self.target()))?,
            made(sites, "target/2", side.target(&self.target()))?,
        ];
        let between = made(sites, "target/1", side.target(&self.between()))?;

        // The clear first, which sets each alpha plane's byte, then the color words.
        let clear = vec![RenderWork::Pass(RenderPass::clearing(vec![
            PassColor::cleared(targets[0], CLEAR),
            PassColor::cleared(between, [0.0; 4]),
            PassColor::cleared(targets[1], CLEAR),
        ]))];
        let outcome = call(sites, "clear", side.render(&clear), |_| Value::Absent)?;
        program(sites, "program/clear", &outcome, &clear);
        for (n, (target, words)) in targets.iter().zip([words(0), words(2)]).enumerate() {
            call(
                sites,
                &format!("replace-region/{}", 2 * n),
                side.replace_region(*target, [WIDTH, HEIGHT], WIDTH * 4, &words),
                |_| Value::Absent,
            )?;
        }

        let pass = RenderWork::Pass(
            RenderPass::clearing(vec![
                PassColor::loaded(targets[0]),
                PassColor::loaded(between),
                PassColor::loaded(targets[1]),
            ])
            .drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::FragmentBuffer {
                    buffer: zeros,
                    offset: 0,
                    index: 0,
                },
                RenderStep::FragmentBuffer {
                    buffer: extent,
                    offset: 0,
                    index: 1,
                },
                RenderStep::FragmentBuffer {
                    buffer: twos,
                    offset: 0,
                    index: 2,
                },
                RenderStep::triangle(),
            ]),
        );
        let texel_bytes = COUNT * 4;
        let read_bytes = (WIDTH * HEIGHT * READ_BYTES) as usize;
        let mut work = vec![pass];
        let mut outs = Vec::new();
        for (n, target) in targets.iter().enumerate() {
            let at = 2 * n;
            let texels = made(
                sites,
                &format!("buffer/texels{at}"),
                side.zeroed_buffer(texel_bytes),
            )?;
            let reads = made(
                sites,
                &format!("buffer/reads{at}"),
                side.zeroed_buffer(read_bytes),
            )?;
            work.push(RenderWork::ReadTexture {
                texture: *target,
                into: texels,
                offset: 0,
                row_pitch: WIDTH * 4,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: read,
                buffers: vec![(reads, 0), (extent, 0)],
                textures: vec![*target],
                grid: [WIDTH, HEIGHT, 1],
                threads: [32, 32, 1],
            }));
            let gathers = made(
                sites,
                &format!("buffer/gathers{at}"),
                side.zeroed_buffer(2 * read_bytes),
            )?;
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: gather,
                buffers: vec![(gathers, 0)],
                textures: vec![*target],
                grid: [WIDTH, HEIGHT, 1],
                threads: [32, 32, 1],
            }));
            outs.push((at, texels, reads, gathers));
        }
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);

        let format = FORMATS
            .iter()
            .find(|f| f.format == TWO)
            .expect("the format's row");
        for (at, texels, reads, gathers) in outs {
            let stored = call(
                sites,
                &format!("read-back/texels{at}"),
                side.read_buffer(texels, 0, texel_bytes),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                format!("texels{at}"),
                Observed::bytes(stored, texel_layout(format, [WIDTH, HEIGHT])),
            ));
            let got = call(
                sites,
                &format!("read-back/reads{at}"),
                side.read_buffer(reads, 0, read_bytes),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                format!("reads{at}"),
                Observed::bytes(got, read_layout(WIDTH, HEIGHT)),
            ));
            let got = call(
                sites,
                &format!("read-back/gathers{at}"),
                side.read_buffer(gathers, 0, 2 * read_bytes),
                |_| Value::Absent,
            )?;
            // Two `float4`s a texel, red's gather then alpha's.
            sites.push(Node::leaf(
                format!("gathers{at}"),
                Observed::bytes(got, read_layout(2 * WIDTH, HEIGHT)),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each target's color words cover its texels, and the two targets' differ: a case whose
    /// targets held the same words could not tell one attachment's blend from the other's.
    #[test]
    fn the_targets_words_cover_them_and_differ() {
        let (zero, two) = (words(0), words(2));
        assert_eq!(zero.len(), COUNT * 4);
        assert_eq!(two.len(), COUNT * 4);
        assert_ne!(zero, two);
    }

    /// Colour 2's outputs are colour 0's in reverse texel order, so the two colours differ at
    /// every texel but where the probe's outputs repeat.
    #[test]
    fn colour_two_takes_colour_zero_s_outputs_reversed() {
        let (forward, reversed) = (half_bytes(), reversed_half_bytes());
        assert_eq!(forward.len(), COUNT * 8);
        assert_eq!(reversed.len(), forward.len());
        assert_eq!(&reversed[..8], &forward[forward.len() - 8..]);
        assert_ne!(forward, reversed);
    }

    /// The read-back layouts cover their buffers.
    #[test]
    fn the_layouts_cover_their_buffers() {
        assert_eq!(
            read_layout(WIDTH, HEIGHT).extent(),
            (WIDTH * HEIGHT * READ_BYTES) as usize
        );
        assert_eq!(
            read_layout(2 * WIDTH, HEIGHT).extent(),
            (2 * WIDTH * HEIGHT * READ_BYTES) as usize
        );
        let format = FORMATS.iter().find(|f| f.format == TWO).expect("the row");
        assert_eq!(texel_layout(format, [WIDTH, HEIGHT]).extent(), COUNT * 4);
    }
}
