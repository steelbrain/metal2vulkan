//! Blending into render targets of Apple's extended-range formats: the codes a blend stores.
//!
//! The destination of these blends is the thing that makes them worth recording: the probe filled
//! each target with **random raw codes**, including the low bits a format's conversion is supposed
//! to drop and the two top bits a 10:10:10 word does not read, so a blend that reads a bit it should
//! not shows up as a code rather than as a rounding. That is also why the target is of shared
//! storage: an arbitrary code reaches a texture only through `replaceRegion:`, since neither a clear
//! nor a kernel write can set one.
//!
//! One case per format and blend — 18 of them — each a 128 x 64 target holding the probe's codes,
//! one full-screen draw of the owned fixture `rt6_samples`'s `half4` fill over the probe's 8,192
//! outputs under a `Load` load action, and a blend of source factor one, added, for color and alpha
//! alike, with destination factor:
//!
//! - zero (`one-zero`), which writes the source through the attachment's own conversion;
//! - one (`add`), which adds the destination's decoded value, so what the format decoded matters;
//! - one minus the source's alpha (`premul`), the consumer's own blend.
//!
//! A single-plane target's codes are blitted out. A `BGR10_XR` target under premultiplied
//! source-over records its words' three codes (`texels`, the two top bits cleared) and those two
//! bits apart (`padding`, a byte a texel): the runtime's blend reads the source's alpha from the
//! first output and writes them as zeros, the padding's value Apple's documentation gives, where
//! Metal's store on the measured device writes ones
//! (`PrecisionNote::ExtendedRangeDocumentedPadding`), so the codes compare alone and the padding
//! beside them. A two-plane target's plane 0 is blitted as its
//! words, and its alpha plane is recorded as the `float4` Metal's own `xr_two_planes`'s
//! `xr2p_read_float` reads back — the whole read rather than a rounded alpha byte, since the read
//! is Metal's answer.
//!
//! Two more cases draw the same sources into the `BGR10_XR` target under a blend whose color's
//! destination factor is the source's color or one minus it (`SOURCE_COLOR_BLENDS`): screen
//! (`xr-blend-bgr10xr-screen`, one and one minus the source's color) and modulate
//! (`xr-blend-bgr10xr-modulate`, zero and the source's color), each added for color and alpha
//! alike. A device with `dualSrcBlend` blends their codes reading that factor from a second output,
//! and one without it in the fragment function (`pipeline::extended_blend::takes_shader_blend`).
//!
//! Seven more draw the same sources into the `BGRA10_XR` target under a blend that reads the
//! destination's alpha or color in a factor, or subtracts the source from the destination
//! (`DESTINATION_BLENDS`): no Vulkan blend of the codes gives those, so the fragment function
//! computes Metal's over the destination it reads
//! (`pipeline::extended_blend::takes_shader_blend`), on a device that orders that read.
//!
//! Four more draw them into the `BGR10_XR` target under a blend that no Vulkan blend of its codes
//! gives either (`DECODED_BLENDS`): a destination color factor, a reverse subtraction, and the
//! saturated source alpha as the destination's factor, which is zero where the destination's alpha
//! is one, so the target stores the source.
//!
//! Four more cases ([`raw_masked`]) draw the same sources into the `BGR10_XR` target's same
//! destination under a write mask of some of its channels, and record what Metal's store leaves in
//! the two top bits under a mask ([`RawMaskedDraw`]).
//!
//! The target generator is the probe's own, rebuilt here, and `the_targets_are_the_probes` checks it
//! against all eight digests the probe printed. Note that it is a **different** xorshift from the
//! one in [`super::extended_range_targets`]: this one stores the shifted state and multiplies
//! without storing the product. Both are the probe's; they are two generators, not one.
//!
//! Nothing here can fault a GPU: single-sampled targets of the case's own extent, one full-screen
//! triangle a pass, no loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Bindings, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::{BlendFactor, BlendOperation, ColorWriteMask};

use super::extended_range_targets::{
    blend_notices, codes_and_padding, fixture, fixture_inputs, half_bytes, not_read, padding_apart,
    padding_layout, program, read_layout, shader_refs, shape, texel_layout, Format, FILLS,
    FILL_HALF, FORMATS, HEIGHT, PLANES, READ_FLOAT, VERTEX, WIDTH,
};

/// The kernel that writes a `float4` into a two-plane extended-range texture, which is how the
/// probe put the alpha plane's bytes there before the draw.
const WRITE_FLOAT: &str = "xr2p_write_float";

/// The outputs one draw covers.
const COUNT: usize = (WIDTH * HEIGHT) as usize;

/// The bytes a `float4` read-back takes.
const READ_BYTES: u32 = 16;

/// The probe's xorshift64* for the destination codes.
///
/// It is not the generator in [`super::extended_range_targets`]: that one stores the multiplied
/// word, this one stores the shifted state and multiplies without storing. Keeping both exactly as
/// the probe wrote them is what lets the digests below hold.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut state = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x632B_E59B_D9B4_E019);
        if state == 0 {
            state = 1;
        }
        let mut generator = Rng(state);
        for _ in 0..8 {
            generator.next();
        }
        generator
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(2_685_821_657_736_338_717)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The probe's random raw destination texels of `format`, from the seed `1000 +` the format's Metal
/// number: plane 0's bytes, and a two-plane format's alpha bytes.
///
/// A `BGRA10_XR` texel is four 16-bit fields, each a code shifted up six with six random low bits —
/// bits the format does not read, so a blend that reads them shows. Alpha's code sits mostly in
/// `[384, 894]`, the range a unit alpha covers. Every other format's texel is one word of three
/// codes with two random top bits.
fn destination(format: &Format) -> (Vec<u8>, Vec<u8>) {
    let mut generator = Rng::new(1000 + u64::from(format.format.as_raw()));
    let code = |generator: &mut Rng, alpha: bool| -> u64 {
        if alpha && generator.below(10) < 8 {
            return 384 + generator.below(511);
        }
        generator.below(1024)
    };
    let (mut plane, mut alpha) = (Vec::new(), Vec::new());
    for _ in 0..COUNT {
        if format.texel == 8 {
            for channel in 0..4 {
                let field = (code(&mut generator, channel == 3) << 6 | generator.below(64)) as u16;
                plane.extend(field.to_le_bytes());
            }
            continue;
        }
        let top = generator.below(4) << 30;
        let (red, green) = (code(&mut generator, false), code(&mut generator, false));
        let word = (top | red << 20 | green << 10 | code(&mut generator, false)) as u32;
        plane.extend(word.to_le_bytes());
        if !format.copies {
            alpha.push(generator.below(256) as u8);
        }
    }
    (plane, alpha)
}

/// The `float4`s the alpha-plane write feeds: `(0, 0, 0, byte / 255)` a texel, as the probe wrote
/// them.
fn alpha_values(alpha: &[u8]) -> Vec<u8> {
    alpha
        .iter()
        .flat_map(|&byte| [0.0, 0.0, 0.0, f32::from(byte) / 255.0])
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// One blend the family sweeps: its name and the destination factor, under source factor one,
/// added, for color and alpha alike.
const BLENDS: [(&str, BlendFactor); 3] = [
    ("one-zero", BlendFactor::Zero),
    ("add", BlendFactor::One),
    ("premul", BlendFactor::OneMinusSourceAlpha),
];

/// The `BGR10_XR` blends whose color's destination factor is the source's color or one minus it:
/// a case's name, and its source and destination factors, added for color and alpha alike.
const SOURCE_COLOR_BLENDS: [(&str, &str, BlendFactor, BlendFactor); 2] = [
    (
        "xr-blend-bgr10xr-screen",
        "screen",
        BlendFactor::One,
        BlendFactor::OneMinusSourceColor,
    ),
    (
        "xr-blend-bgr10xr-modulate",
        "modulate",
        BlendFactor::Zero,
        BlendFactor::SourceColor,
    ),
];

/// A blend of one equation for color and alpha alike.
const fn both(source: BlendFactor, destination: BlendFactor, operation: BlendOperation) -> Blend {
    let equation = (source, destination, operation);
    Blend::separate(equation, equation)
}

/// The `BGR10_XR` blends whose equation needs the destination's decoded color or the difference
/// from it: a case's name, its blend's name, and the blend.
const DECODED_BLENDS: [(&str, &str, Blend); 4] = {
    use BlendFactor as F;
    const ADD: BlendOperation = BlendOperation::Add;
    [
        (
            "xr-blend-bgr10xr-multiply",
            "multiply",
            both(F::DestinationColor, F::Zero, ADD),
        ),
        (
            "xr-blend-bgr10xr-exclusion",
            "exclusion",
            both(F::OneMinusDestinationColor, F::OneMinusSourceColor, ADD),
        ),
        (
            "xr-blend-bgr10xr-reverse",
            "reverse",
            both(F::One, F::One, BlendOperation::ReverseSubtract),
        ),
        (
            "xr-blend-bgr10xr-saturated-destination",
            "saturated-destination",
            both(F::One, F::SourceAlphaSaturated, ADD),
        ),
    ]
};

/// The `BGRA10_XR` blends of the destination's own alpha and color: a case's name, its blend's
/// name, and the blend.
const DESTINATION_BLENDS: [(&str, &str, Blend); 7] = {
    use BlendFactor as F;
    const ADD: BlendOperation = BlendOperation::Add;
    [
        (
            "xr-blend-bgra10xr-dest-over",
            "dest-over",
            both(F::OneMinusDestinationAlpha, F::One, ADD),
        ),
        (
            "xr-blend-bgra10xr-source-in",
            "source-in",
            both(F::DestinationAlpha, F::Zero, ADD),
        ),
        (
            "xr-blend-bgra10xr-source-atop",
            "source-atop",
            both(F::DestinationAlpha, F::OneMinusSourceAlpha, ADD),
        ),
        (
            "xr-blend-bgra10xr-multiply",
            "multiply",
            both(F::DestinationColor, F::Zero, ADD),
        ),
        (
            "xr-blend-bgra10xr-exclusion",
            "exclusion",
            both(F::OneMinusDestinationColor, F::OneMinusSourceColor, ADD),
        ),
        (
            "xr-blend-bgra10xr-saturated",
            "saturated",
            both(F::SourceAlphaSaturated, F::One, ADD),
        ),
        (
            "xr-blend-bgra10xr-reverse",
            "reverse",
            both(F::One, F::One, BlendOperation::ReverseSubtract),
        ),
    ]
};

/// A case: one format blended under one of the three blends, `BGR10_XR` under one of
/// `SOURCE_COLOR_BLENDS` or `DECODED_BLENDS`, or `BGRA10_XR` under one of `DESTINATION_BLENDS`.
pub struct ExtendedRangeBlend {
    name: &'static str,
    format: Format,
    blend: Blend,
    /// The blend's name, for the input fingerprint's label.
    blend_name: &'static str,
}

/// Every pairing of a format with a blend, in a fixed order.
pub fn all() -> Vec<ExtendedRangeBlend> {
    // The names are written out rather than built, so a case's recording file is named by something
    // a reader can grep for.
    const NAMES: [[&str; 3]; 6] = [
        [
            "xr-blend-bgra10xr-one-zero",
            "xr-blend-bgra10xr-add",
            "xr-blend-bgra10xr-premul",
        ],
        [
            "xr-blend-bgra10xr-srgb-one-zero",
            "xr-blend-bgra10xr-srgb-add",
            "xr-blend-bgra10xr-srgb-premul",
        ],
        [
            "xr-blend-bgr10xr-one-zero",
            "xr-blend-bgr10xr-add",
            "xr-blend-bgr10xr-premul",
        ],
        [
            "xr-blend-bgr10xr-srgb-one-zero",
            "xr-blend-bgr10xr-srgb-add",
            "xr-blend-bgr10xr-srgb-premul",
        ],
        [
            "xr-blend-planes-one-zero",
            "xr-blend-planes-add",
            "xr-blend-planes-premul",
        ],
        [
            "xr-blend-planes-srgb-one-zero",
            "xr-blend-planes-srgb-add",
            "xr-blend-planes-srgb-premul",
        ],
    ];
    let mut cases = Vec::new();
    for (format, names) in FORMATS.iter().zip(NAMES) {
        for ((blend_name, factor), name) in BLENDS.iter().zip(names) {
            cases.push(ExtendedRangeBlend {
                name,
                format: *format,
                blend: Blend::added(BlendFactor::One, *factor),
                blend_name,
            });
        }
    }
    for (name, blend_name, source, destination) in SOURCE_COLOR_BLENDS {
        cases.push(ExtendedRangeBlend {
            name,
            format: bgr10(),
            blend: Blend::added(source, destination),
            blend_name,
        });
    }
    for (blends, format) in [
        (&DECODED_BLENDS[..], bgr10()),
        (&DESTINATION_BLENDS[..], FORMATS[0]),
    ] {
        for &(name, blend_name, blend) in blends {
            cases.push(ExtendedRangeBlend {
                name,
                format,
                blend,
                blend_name,
            });
        }
    }
    cases
}

impl ExtendedRangeBlend {
    /// The target the case blends into: shared, because its destination codes go in through
    /// `replaceRegion:`, and shader-written because a two-plane target's alpha plane is written by
    /// a kernel first.
    fn target(&self) -> TargetSpec {
        TargetSpec::read(self.format.format, [WIDTH, HEIGHT])
            .written()
            .shared()
    }

    /// The pipeline: the `half4` fill into one blended attachment of the target's format.
    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FILL_HALF, colors)
    }

    /// The attachment state the pipeline blends with.
    fn colors(&self) -> [Option<ColorState>; 1] {
        [Some(
            ColorState::new(self.format.format).blended(self.blend),
        )]
    }
}

impl Case for ExtendedRangeBlend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // `rt6_samples` is a fast-math module, so a pipeline that stores its `half4` fill into a
        // color attachment announces that the half output's rounding into the attachment may not be
        // Metal's. Only the notice set is loosened, so every stored code still compares exactly: a
        // device that blends as Metal does shows as announced with nothing differing -- which is
        // what this M3 Max and lavapipe both show -- and one that does not shows the code. The
        // allowance fails the case if the notice stops firing, so it cannot outlive its reason.
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::HalfOutputFastMathBlend.code(),
        )];
        // An extended-range target's blend, of its codes or, into `BGR10_XR_sRGB`, in linear light
        // (`blend_notices`).
        allowances.extend(blend_notices(self.format.format, Some(&self.blend)));
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = shader_refs(FILLS, &[VERTEX, FILL_HALF])?;
        if !self.format.copies {
            shaders.extend(shader_refs(PLANES, &[WRITE_FLOAT, READ_FLOAT])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("fills", FILLS)?;
        if !self.format.copies {
            inputs.extend(fixture_inputs("planes", PLANES)?);
        }
        let (plane, alpha) = destination(&self.format);
        let colors = self.colors();
        inputs.extend([
            Input::bytes("format", &self.format.format.as_raw().to_le_bytes()),
            // The blend is the question the case asks, so its six fields and its name are inputs.
            Input::bytes("blend", &self.blend.words()),
            Input::bytes("blend-name", self.blend_name.as_bytes()),
            Input::bytes("pipeline", &self.pipeline(&colors).words()),
            Input::bytes("target", &self.target().words()),
            // The destination the blend reads, which is the point of the family.
            Input::bytes("texture:plane0", &plane),
            Input::bytes("buffer:values", &half_bytes()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
        ]);
        if !alpha.is_empty() {
            inputs.push(Input::bytes("texture:alpha", &alpha));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let (plane, alpha) = destination(&self.format);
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
        let values = made(sites, "buffer/values", side.buffer(&half_bytes()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?;
        let target = made(sites, "target", side.target(&self.target()))?;

        // The two-plane formats' alpha plane goes in first, by a kernel write of `b / 255`, and
        // plane 0's codes after it: that is the order the probe wrote them, and plane 0's words
        // would otherwise be rewritten by the kernel's own conversion.
        let mut planes_library = None;
        if !alpha.is_empty() {
            let planes = fixture(PLANES, WRITE_FLOAT)
                .loaded()
                .map_err(|why| not_read("library/planes", why))?;
            let held = made(sites, "library/planes", side.library(&planes.source()))?;
            planes_library = Some(held);
            let write = made(
                sites,
                "pipeline/write",
                side.compute_pipeline(held, WRITE_FLOAT),
            )?;
            let feed = made(sites, "buffer/alpha", side.buffer(&alpha_values(&alpha)))?;
            let command_buffer = made(
                sites,
                "dispatch/alpha",
                side.dispatch_threads(
                    write,
                    &Bindings::new(&[target], &[feed, extent]),
                    &[],
                    [WIDTH, HEIGHT, 1],
                    [32, 32, 1],
                ),
            )?;
            call(
                sites,
                "status/alpha",
                side.wait(command_buffer),
                Clone::clone,
            )?;
        }
        call(
            sites,
            "replace-region",
            side.replace_region(target, [WIDTH, HEIGHT], WIDTH * self.format.texel, &plane),
            |_| Value::Absent,
        )?;

        let pass = RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(vec![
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
        );
        let texel_bytes = (WIDTH * HEIGHT * self.format.texel) as usize;
        let texels_buffer = made(sites, "buffer/texels", side.zeroed_buffer(texel_bytes))?;
        let mut work = vec![
            pass,
            RenderWork::ReadTexture {
                texture: target,
                into: texels_buffer,
                offset: 0,
                row_pitch: WIDTH * self.format.texel,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        // A two-plane target's alpha plane is not in the blit, so the case also records what
        // Metal's own kernel reads back from the whole texel.
        let reads_buffer = match planes_library {
            Some(held) => {
                let read = made(
                    sites,
                    "pipeline/read",
                    side.compute_pipeline(held, READ_FLOAT),
                )?;
                let bytes = (WIDTH * HEIGHT * READ_BYTES) as usize;
                let buffer = made(sites, "buffer/reads", side.zeroed_buffer(bytes))?;
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: read,
                    buffers: vec![(buffer, 0), (extent, 0)],
                    textures: vec![target],
                    grid: [WIDTH, HEIGHT, 1],
                    threads: [32, 32, 1],
                }));
                Some((buffer, bytes))
            }
            None => None,
        };
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);

        let stored = call(
            sites,
            "read-back/texels",
            side.read_buffer(texels_buffer, 0, texel_bytes),
            |_| Value::Absent,
        )?;
        let (stored, padding) = match padding_apart(self.format.format, Some(&self.blend)) {
            true => {
                let (codes, tops) = codes_and_padding(&stored);
                (codes, Some(tops))
            }
            false => (stored, None),
        };
        sites.push(Node::leaf(
            "texels",
            Observed::bytes(stored, texel_layout(&self.format, [WIDTH, HEIGHT])),
        ));
        if let Some(tops) = padding {
            sites.push(Node::leaf(
                "padding",
                Observed::bytes(tops, padding_layout([WIDTH, HEIGHT])),
            ));
        }
        if let Some((buffer, bytes)) = reads_buffer {
            let got = call(
                sites,
                "read-back/reads",
                side.read_buffer(buffer, 0, bytes),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                "reads",
                Observed::bytes(got, read_layout(WIDTH, HEIGHT)),
            ));
        }
        Ok(())
    }
}

// ---- The masked writes over raw padding ---------------------------------------------------------

/// The `BGR10_XR` format, whose destination words are `xr-blend-bgr10xr-premul`'s.
fn bgr10() -> Format {
    FORMATS[2]
}

/// One case: the `BGR10_XR` target `xr-blend-bgr10xr-premul` blends into, holding the same
/// destination words, and one draw of the same sources under a write mask of some of its channels,
/// under premultiplied source-over or unblended.
///
/// The question is what Metal's store leaves in the format's two top bits, its padding, under a
/// mask. `xr-masked-bgr10xr-red-over` draws over a target whose first, unmasked draw stored ones
/// there, so its record reads 3 whether Metal's masked store writes the padding as ones or keeps
/// the destination's. Here the destination's top bits are 0, 1, 2 and 3 alike
/// (`the_raw_destination_holds_every_padding`), so the record tells the two apart, and the masks
/// tell which of the mask's bits decides: red alone, blended and unblended; the three color
/// channels without alpha; red with alpha. `xr-blend-bgr10xr-premul` is the same draw under the
/// full mask. Each case records its words' codes (`texels`) and their top bits (`padding`) apart.
pub struct RawMaskedDraw {
    name: &'static str,
    mask: ColorWriteMask,
    /// The draw's blend, where it blends.
    blend: Option<Blend>,
}

/// The four masked draws over the raw destination.
pub fn raw_masked() -> Vec<RawMaskedDraw> {
    use ColorWriteMask as M;
    let over = Blend::added(BlendFactor::One, BlendFactor::OneMinusSourceAlpha);
    let rgb = M::RED.union(M::GREEN).union(M::BLUE);
    vec![
        RawMaskedDraw {
            name: "xr-masked-bgr10xr-raw-red-over",
            mask: M::RED,
            blend: Some(over),
        },
        RawMaskedDraw {
            name: "xr-masked-bgr10xr-raw-red",
            mask: M::RED,
            blend: None,
        },
        RawMaskedDraw {
            name: "xr-masked-bgr10xr-raw-rgb-over",
            mask: rgb,
            blend: Some(over),
        },
        RawMaskedDraw {
            name: "xr-masked-bgr10xr-raw-red-alpha-over",
            mask: M::RED.union(M::ALPHA),
            blend: Some(over),
        },
    ]
}

impl RawMaskedDraw {
    /// `xr-blend-bgr10xr-premul`'s target: shared, because its destination words go in through
    /// `replaceRegion:`, and shader-written as that case's is.
    fn target() -> TargetSpec {
        TargetSpec::read(bgr10().format, [WIDTH, HEIGHT])
            .written()
            .shared()
    }

    /// The attachment: the target's format under the case's mask and blend.
    fn colors(&self) -> [Option<ColorState>; 1] {
        let state = ColorState::new(bgr10().format).masked(self.mask);
        [Some(match self.blend {
            Some(blend) => state.blended(blend),
            None => state,
        })]
    }

    /// The pipeline: the `half4` fill into the one attachment.
    fn pipeline<'a>(colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FILL_HALF, colors)
    }
}

impl Case for RawMaskedDraw {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// `xr-blend-bgr10xr-premul`'s notices: the fast-math fill's store, and the blend of the codes
    /// where the draw blends (`blend_notices`).
    fn allowances(&self) -> Vec<Allowance> {
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::HalfOutputFastMathBlend.code(),
        )];
        allowances.extend(blend_notices(bgr10().format, self.blend.as_ref()));
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FILLS, &[VERTEX, FILL_HALF])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("fills", FILLS)?;
        let (plane, _) = destination(&bgr10());
        let colors = self.colors();
        inputs.extend([
            Input::bytes("format", &bgr10().format.as_raw().to_le_bytes()),
            Input::bytes("pipeline", &Self::pipeline(&colors).words()),
            Input::bytes("target", &Self::target().words()),
            Input::bytes("texture:plane0", &plane),
            Input::bytes("buffer:values", &half_bytes()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let format = bgr10();
        let (plane, _) = destination(&format);
        let fills = fixture(FILLS, VERTEX)
            .loaded()
            .map_err(|why| not_read("library/fills", why))?;
        let library = made(sites, "library/fills", side.library(&fills.source()))?;
        let colors = self.colors();
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &Self::pipeline(&colors)),
        )?;
        let values = made(sites, "buffer/values", side.buffer(&half_bytes()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?;
        let target = made(sites, "target", side.target(&Self::target()))?;
        call(
            sites,
            "replace-region",
            side.replace_region(target, [WIDTH, HEIGHT], WIDTH * format.texel, &plane),
            |_| Value::Absent,
        )?;
        let pass = RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(vec![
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
        );
        let texel_bytes = (WIDTH * HEIGHT * format.texel) as usize;
        let texels_buffer = made(sites, "buffer/texels", side.zeroed_buffer(texel_bytes))?;
        let work = vec![
            pass,
            RenderWork::ReadTexture {
                texture: target,
                into: texels_buffer,
                offset: 0,
                row_pitch: WIDTH * format.texel,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);
        let stored = call(
            sites,
            "read-back/texels",
            side.read_buffer(texels_buffer, 0, texel_bytes),
            |_| Value::Absent,
        )?;
        let (codes, tops) = codes_and_padding(&stored);
        sites.push(Node::leaf(
            "texels",
            Observed::bytes(codes, texel_layout(&format, [WIDTH, HEIGHT])),
        ));
        sites.push(Node::leaf(
            "padding",
            Observed::bytes(tops, padding_layout([WIDTH, HEIGHT])),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::metal::PixelFormat;
    use std::collections::BTreeSet;

    /// The probe's digests of each format's destination texels before the draw (its `.dst0` and
    /// `.dsta` files), in the order [`FORMATS`] lists the formats.
    const TARGETS: [(&str, Option<&str>); 6] = [
        (
            "5500646f25136cb1ee712c537bf52bd652692caf5ac75bfec166ad054851391c",
            None,
        ),
        (
            "ec04259f2cf0abd058a45a43d2ae42eee1d2b69f9a75380a6e220f2b80ee3885",
            None,
        ),
        (
            "86f240ed1326042e075dfb6b630025040e7d0900516125a06e202d05dd59b4ea",
            None,
        ),
        (
            "10d671ec19741d21a6cd2d5684458fff5cb4bfcfdf9a6f7656497ad057874073",
            None,
        ),
        (
            "3a4d452aaf8e6c1ac7f54f37d6ae19ea7d9fff3ac8092124734437f6a21ec62f",
            Some("773162c1efa6ad307364ff468da6540c4e991d2f70a7aed787dc303d77870d7b"),
        ),
        (
            "5f100cc206d94f512a8a0e72c14685adb2de0bf1d22333bc7f6fc767dd55fbf1",
            Some("9629c65d83e460c4a303776ab33ca4fe0a35ae89f9f69356792fa49bd82c183e"),
        ),
    ];

    /// The rebuilt generator gives the probe's destination texels: all eight digests the probe
    /// printed. Without this the cases would compare Metal's answer against other destination
    /// codes the moment the generator drifted, which is the one thing the blend's answer depends
    /// on most.
    #[test]
    fn the_targets_are_the_probes() {
        for (format, (plane_digest, alpha_digest)) in FORMATS.iter().zip(TARGETS) {
            let (plane, alpha) = destination(format);
            assert_eq!(
                plane.len(),
                COUNT * format.texel as usize,
                "{}",
                format.slug
            );
            assert_eq!(
                crate::sha256_hex(&plane),
                plane_digest,
                "{}: plane 0",
                format.slug
            );
            match alpha_digest {
                Some(digest) => {
                    assert_eq!(alpha.len(), COUNT, "{}", format.slug);
                    assert_eq!(
                        crate::sha256_hex(&alpha),
                        digest,
                        "{}: the alpha plane",
                        format.slug
                    );
                }
                None => assert!(alpha.is_empty(), "{}", format.slug),
            }
        }
    }

    /// Every case names a distinct row and a distinct question, so no two share a recording.
    #[test]
    fn the_cases_name_distinct_rows() {
        let cases = all();
        let named: BTreeSet<&str> = cases.iter().map(|case| case.name).collect();
        assert_eq!(named.len(), cases.len());
        let asked: BTreeSet<(u32, Vec<u8>)> = cases
            .iter()
            .map(|case| (case.format.format.as_raw(), case.blend.words()))
            .collect();
        assert_eq!(asked.len(), cases.len());
        assert_eq!(
            cases.len(),
            FORMATS.len() * BLENDS.len()
                + SOURCE_COLOR_BLENDS.len()
                + DECODED_BLENDS.len()
                + DESTINATION_BLENDS.len()
        );
    }

    /// The three blends differ in the one field they are meant to: the destination factor, on the
    /// color channels and the alpha channel alike, with the source factor one and the operation
    /// add throughout.
    #[test]
    fn the_blends_differ_only_in_the_destination_factor() {
        for (_, factor) in BLENDS {
            let blend = Blend::added(BlendFactor::One, factor);
            assert_eq!(blend.source_rgb, BlendFactor::One);
            assert_eq!(blend.source_alpha, BlendFactor::One);
            assert_eq!(blend.destination_rgb, factor);
            assert_eq!(blend.destination_alpha, factor);
        }
        let factors: BTreeSet<u32> = BLENDS.iter().map(|(_, factor)| factor.as_raw()).collect();
        assert_eq!(factors.len(), BLENDS.len());
    }

    /// The alpha feed is one `float4` a texel whose alpha is the probe's byte over 255, and the
    /// other three channels are zero: a feed that wrote a colour would rewrite plane 0 before the
    /// host's codes went in.
    #[test]
    fn the_alpha_feed_writes_the_alpha_alone() {
        let bytes = alpha_values(&[0, 128, 255]);
        assert_eq!(bytes.len(), 3 * 16);
        let word = |at: usize| f32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap());
        assert_eq!(word(0), 0.0);
        assert_eq!(word(1), 0.0);
        assert_eq!(word(2), 0.0);
        assert_eq!(word(3), 0.0);
        assert_eq!(word(7), 128.0 / 255.0);
        assert_eq!(word(11), 1.0);
    }

    /// The read-back layout covers the whole `float4` read of the draws' extent, the texel layout
    /// the whole blitted level, and the padding layout a byte a texel: a layout that reached
    /// further would read past its buffer.
    #[test]
    fn the_layouts_cover_their_buffers() {
        assert_eq!(
            read_layout(WIDTH, HEIGHT).extent(),
            (WIDTH * HEIGHT * READ_BYTES) as usize
        );
        for format in &FORMATS {
            assert_eq!(
                texel_layout(format, [WIDTH, HEIGHT]).extent(),
                (WIDTH * HEIGHT * format.texel) as usize,
                "{}",
                format.slug
            );
        }
        assert_eq!(padding_layout([WIDTH, HEIGHT]).extent(), COUNT);
    }

    /// The raw masked draws' destination is `BGR10_XR`'s, and its words' top bits take all four
    /// values, each in about a quarter of the words: what lets the record tell a padding the
    /// draw writes from one it keeps.
    #[test]
    fn the_raw_destination_holds_every_padding() {
        assert_eq!(bgr10().format, PixelFormat::BGR10XR);
        let (plane, alpha) = destination(&bgr10());
        assert!(alpha.is_empty());
        let mut tops = [0; 4];
        for word in plane.as_chunks::<4>().0 {
            tops[(u32::from_le_bytes(*word) >> 30) as usize] += 1;
        }
        assert_eq!(tops, [2118, 2095, 1959, 2020]);
    }

    /// The raw masked draws ask four distinct questions, none under the full mask (that is
    /// `xr-blend-bgr10xr-premul`), each writing red, and each blend premultiplied source-over, the
    /// blend of `xr-blend-bgr10xr-premul`.
    #[test]
    fn the_raw_masked_draws_ask_distinct_masks() {
        let cases = raw_masked();
        let named: BTreeSet<&str> = cases.iter().map(|case| case.name).collect();
        assert_eq!(named.len(), cases.len());
        let asked: BTreeSet<Vec<u8>> = cases
            .iter()
            .map(|case| case.colors()[0].unwrap().words())
            .collect();
        assert_eq!(asked.len(), cases.len());
        let premul = (all().into_iter())
            .find(|case| case.name == "xr-blend-bgr10xr-premul")
            .unwrap();
        for case in &cases {
            assert_ne!(case.mask, ColorWriteMask::ALL, "{}", case.name);
            assert!(case.mask.contains(ColorWriteMask::RED), "{}", case.name);
            if let Some(blend) = case.blend {
                assert_eq!(blend, premul.blend, "{}", case.name);
            }
        }
    }
}

/// On `metal2vulkan-runtime`, on the first device of the cfg's kind: `BGR10_XR`'s source-over
/// blends against `RGB10A8_2P_XR10`'s color plane, which blends as `BGR10_XR` does. Both read the
/// source's alpha from the first output's alpha lane, with alpha factors of zero
/// (`pipeline::extended_blend`).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod lane_alpha {
    use super::*;
    use crate::case::Answer;
    use crate::cases::extended_range_targets::outputs;
    use crate::device::Venues;
    use crate::rt_side::{RtDevice, RtSide};
    use metal2vulkan::metal::PixelFormat;

    const VENUE: Venues = if cfg!(m2v_gpu) {
        Venues::Gpu
    } else {
        Venues::Cpu
    };

    /// A word's three 10-bit codes, below its two top bits.
    const CODES: u32 = 0x3fff_ffff;

    /// The blends asked: premultiplied source-over (the `premul` cases') and straight source-over.
    const OVERS: [(&str, Blend); 2] = [
        (
            "premul",
            Blend::added(BlendFactor::One, BlendFactor::OneMinusSourceAlpha),
        ),
        (
            "straight",
            Blend::added(BlendFactor::SourceAlpha, BlendFactor::OneMinusSourceAlpha),
        ),
    ];

    /// `answer`'s value, or a panic naming the format and the call.
    fn ok<T>(format: PixelFormat, at: &str, answer: Answer<T>) -> T {
        answer.unwrap_or_else(|failure| panic!("{format:?}: {at}: {failure:?}"))
    }

    /// The red, green and blue codes of a word of `A2R10G10B10`.
    fn codes(word: u32) -> [u32; 3] {
        [(word >> 20) & 0x3ff, (word >> 10) & 0x3ff, word & 0x3ff]
    }

    /// The words a shared target of `format` holds after the cases' draw under `blend` over the
    /// color words `words`: the cases' fill of the probe's outputs, in one pass that loads the
    /// target, and the blit of its words.
    fn stored(side: &mut RtSide<'_>, format: PixelFormat, blend: Blend, words: &[u8]) -> Vec<u32> {
        let fills =
            (fixture(FILLS, VERTEX).loaded()).unwrap_or_else(|why| panic!("library/fills: {why}"));
        let library = ok(format, "library", side.library(&fills.source()));
        let colors = [Some(ColorState::new(format).blended(blend))];
        let spec = RenderPipelineSpec::new(VERTEX, FILL_HALF, &colors);
        let pipeline = ok(format, "pipeline", side.render_pipeline(library, &spec));
        let values = ok(format, "buffer/values", side.buffer(&half_bytes()));
        let extent = ok(format, "buffer/shape", side.buffer(&shape(WIDTH, 1)));
        let asked = side.target(&TargetSpec::read(format, [WIDTH, HEIGHT]).shared());
        let target = ok(format, "target", asked);
        let replaced = side.replace_region(target, [WIDTH, HEIGHT], WIDTH * 4, words);
        ok(format, "replace-region", replaced);
        let bytes = COUNT * 4;
        let texels = ok(format, "buffer/texels", side.zeroed_buffer(bytes));
        let work = [
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(vec![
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
                row_pitch: WIDTH * 4,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        let outcome = ok(format, "render", side.render(&work));
        assert!(
            outcome.refused.iter().all(Option::is_none)
                && outcome.error.is_none()
                && format!("{:?}", outcome.status).contains("Completed"),
            "{format:?}: the pass: {outcome:?}"
        );
        let read = ok(format, "read-back", side.read_buffer(texels, 0, bytes));
        (read.as_chunks::<4>().0.iter())
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// Under premultiplied and straight source-over of the probe's 8,192 outputs over the
    /// `BGR10_XR` cases' color words, a `BGR10_XR` target and an `RGB10A8_2P_XR10` target store the
    /// same three codes in every word, and both write every word's two top bits as zeros, the
    /// padding's value Apple's documentation of `BGR10_XR` gives. Each texel whose codes differ
    /// prints a `LANEDIFF` line (its
    /// output, as `f32` and as the `half` bits the fill reads, the destination's codes, each
    /// target's codes and their difference), and each blend a `LANECODES` line with its count, the
    /// largest difference and each target's top bits.
    #[test]
    fn bgr10_xr_and_the_color_plane_store_the_same_codes_under_source_over() {
        let device = RtDevice::open(VENUE).unwrap_or_else(|why| panic!("{why}"));
        let bgr10 = (FORMATS.iter())
            .find(|format| format.format == PixelFormat::BGR10XR)
            .copied()
            .expect("BGR10_XR is one of the formats");
        let (words, _) = destination(&bgr10);
        let sources = outputs();
        let halves = half_bytes();
        let mut moved = 0;
        let mut padding = Vec::new();
        for (name, blend) in OVERS {
            let mut side = RtSide::new(&device);
            let dual = stored(&mut side, PixelFormat::BGR10XR, blend, &words);
            let single = stored(&mut side, PixelFormat::RGB10A82PXR10, blend, &words);
            assert_eq!(dual.len(), COUNT, "{name}: BGR10_XR's words");
            assert_eq!(single.len(), COUNT, "{name}: the color plane's words");
            let (mut differing, mut largest) = (0, 0);
            let mut tops = [[0usize; 4]; 2];
            for (at, (&ours, &plane)) in dual.iter().zip(&single).enumerate() {
                tops[0][(ours >> 30) as usize] += 1;
                tops[1][(plane >> 30) as usize] += 1;
                if ours & CODES == plane & CODES {
                    continue;
                }
                differing += 1;
                let (a, b) = (codes(ours), codes(plane));
                let difference: [i64; 3] =
                    std::array::from_fn(|c| i64::from(b[c]) - i64::from(a[c]));
                let most = difference.iter().map(|d| d.unsigned_abs()).max();
                largest = largest.max(most.unwrap_or(0));
                let half: [u16; 4] = std::array::from_fn(|c| {
                    let i = at * 8 + c * 2;
                    u16::from_le_bytes([halves[i], halves[i + 1]])
                });
                let held = u32::from_le_bytes(
                    words[at * 4..at * 4 + 4]
                        .try_into()
                        .expect("a destination word"),
                );
                let width = WIDTH as usize;
                println!(
                    "LANEDIFF {name} texel {at} (x {}, y {}) output {:?} half {half:x?} \
                     destination {:?} BGR10_XR {a:?} plane {b:?} plane-BGR10_XR {difference:?}",
                    at % width,
                    at / width,
                    sources[at],
                    codes(held),
                );
            }
            println!(
                "LANECODES {name} on {}: {} texels, {differing} whose codes differ, the largest by \
                 {largest} codes; top bits 0/1/2/3: BGR10_XR {:?}, plane {:?}",
                device.venue().device,
                dual.len(),
                tops[0],
                tops[1],
            );
            moved += differing;
            padding.push((name, tops));
        }
        assert_eq!(
            moved, 0,
            "texels whose codes differ between BGR10_XR and the color plane (the LANEDIFF lines)"
        );
        for (name, tops) in padding {
            assert_eq!(
                tops,
                [[COUNT, 0, 0, 0]; 2],
                "{name}: the top bits, BGR10_XR's then the plane's"
            );
        }
    }
}
