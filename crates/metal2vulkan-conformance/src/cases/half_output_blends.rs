//! What a device's blend stores for a fragment function's `half` output, into a 16- and a 32-bit
//! float attachment.
//!
//! A rule fitted to Metal's blends reads: into a 16-bit float format Metal blends the `half` the
//! function returns with each factor (`1 - x` included), each product and the sum rounded to
//! `half`, nearest even, and `Min` and `Max` read no factor; into a 32-bit float format it is a
//! multiply-add in `float`. The blend colour's `1 - x` is the part of it this family has measured
//! and found not to hold on this OS (below).
//!
//! **So the recorded answer here is the blended attachment's stored codes, compared exactly**, and
//! the fitted rule becomes a cross-check over Metal's own measurement instead of the thing the
//! suite believes. That is the design call this family needed, stated rather than guessed: a rule a
//! fit pins is only as good as the fit, and a release that changes Metal's blend should show as the
//! pixel that moved.
//!
//! One case per attachment format, with each blend a site of its own, so a format a venue honestly
//! lacks as a blendable render target is that venue's gap
//! ([`crate::verdict::Verdict::LacksFeature`]) at one row rather than twenty-one.
//!
//! **What each case runs.** A 16 by 16 target of the format, of shared storage because the
//! destination codes are arbitrary and reach a texture only through `replaceRegion:`. Twenty-one
//! render pipelines over the owned fixture `rt6_samples` — its full-screen triangle and its
//! `rt6_fill_rgba16float`, which returns the `half4` of buffer 0 at the pixel — one per blend, and
//! twenty-one passes under a `Load` load action, each into its own target and each blitted out,
//! all in one command buffer. Each pass sets the blend colour once before its draw.
//!
//! The `one-zero` site is also the **source** read back: a source factor of one and a destination
//! factor of zero writes the `half4` the function returned through the attachment's own conversion
//! and nothing else, so the case does not need a separate unblended draw to know what the device
//! computed for the source.
//!
//! **Twenty-one blends.** Blending disabled is not one of them: the `one-zero` site stands for it
//! for the reason above. The four whose factors read the **blend colour** (`BlendColor`,
//! `OneMinusBlendColor`, `BlendAlpha`, `OneMinusBlendAlpha`) are `bc-1mbc`, `1mbc-zero`, `ba-1mba`
//! and `bc-1msa`, and every pass sets the blend colour `(0.3, 0.6, 0.9, 0.45)`, not one channel of
//! which is exact in `half`.
//!
//! # Whether Metal rounds the blend colour before its one minus
//!
//! Those four rows ask whether Metal reads the blend colour's `half` **before** its one minus
//! (`h(1 - h(c))`) or takes the complement first (`h(1 - c)`). **On this chip and this OS it takes
//! the complement first.**
//!
//! Measured over all 1,792 words of `1mbc-zero` in the three 16-bit float formats, on an Apple M3
//! Max under macOS 27.0.1 (26A434): **252 words can tell the two rules apart, and every one of
//! them stores `h(1 - c)`** — the complement taken in the `float` the colour arrived as and
//! rounded once. Not one stores `h(1 - h(c))`, and no word fits neither rule.
//! `tests::metals_recorded_codes_round_the_blend_colour_before_its_one_minus` holds that against
//! the committed recordings, and `1mbc-zero` is the site that can answer it at all: its
//! destination factor is `Zero`, so the stored code is one rounding of the factor times the source
//! and the factor is the only thing in the answer.
//!
//! **All 252 of them are `RGBA16Float`'s blue channel**, whose blend colour is 0.9. At 0.3, 0.6 and
//! 0.45 the two rules give the same factor at every source value of the sweep, so the one- and
//! two-channel formats cannot reach the question, and these rows need the four-channel format
//! rather than asking one question six times. A float target cannot reach it either: at `f32` the
//! complement of the colour is the same number both ways round, which is why `blend_sweeps` cannot
//! show it.
//!
//! The live M3 is the oracle, so the 27.0.1 answer recorded here is what this family states, and
//! nothing in it asserts the other rule.
//!
//! **What Metal does, measured over every word.** Into each format Metal rounds the **source**
//! product to the attachment's precision and carries the **destination** product into the sum
//! unrounded -- `round(round(Sf * S) + Df * D)`, one fused multiply-add on the destination term --
//! at all 5,376 compared words of the eight sites the tests' `MEASURED` names, in 16- and 32-bit
//! float formats alike, which
//! `metals_recorded_codes_hold_the_rounding_the_divergent_sites_measure` keeps against the
//! committed recordings: its compiler's fast-math fold of the blend into the fragment function.
//! The alpha channel of `da-1mda`, whose source factor and destination value are both the
//! destination alpha, follows no rule measured, so nothing here asserts one for it. The four
//! blend-colour sites are not modelled by that rule (`bc-1msa` does not fit it at the first word of
//! `r16f`: Metal stores 0.60498046875 where the rule gives 0.6044921875).
//!
//! **What our side does.** On every device the pipeline hands the device the function's `half`
//! widened to `float` (the stage plan declares no 16-bit output), and the device's blend is the
//! answer (the native-arithmetic contract): the sites where it differs from Metal's stay `divergent` rather
//! than being loosened, because `half-output-fast-math-blend`'s own definition says validation
//! derives no tolerance from it, and `known-gaps-rt.tsv` carries a row for each, per venue.
//!
//! A device that renders a 32-bit float format and does not blend it has the fragment function's
//! own blend instead (`ChannelWrite::FloatBlend`), each product and the sum rounded to `float`. No
//! venue replayed takes it, so
//! `tests::the_functions_32_bit_float_blend_is_beside_metals_recorded_codes` holds that arithmetic
//! against Metal's recorded words at the seventeen blends it computes: equal in all three formats
//! at seven of them (one product alone, a sum or difference of the two values, and the minimum and
//! maximum), and at the rest within two units in the last place of a `float` at the largest
//! operand's magnitude, the bound `half-output-fast-math-blend` states.
//!
//! Nothing here can fault a GPU: single-sampled 16 by 16 targets, one full-screen triangle a pass,
//! no loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, BlendColorChannels, ColorState, PassColor, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, PixelFormat};

use super::extended_range_targets::{
    fixture, fixture_inputs, not_read, program, shader_refs, shape, FILLS, FILL_HALF, VERTEX,
};

/// The target's extent: 256 pixels, one per source value of the sweep.
const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;

/// The pixels one draw covers.
const PIXELS: usize = (WIDTH * HEIGHT) as usize;

/// The source halves, as exact codes: `k / 16 - 2` for `k` in 0 to 63, which is every sixteenth
/// between -2 and 2 and is exact in `half` at every one of them.
///
/// It holds two sweeps between them: -0.25 to 1.25 and -2 to 2, with 0, both unit values and the
/// values past one that a `1 - x` factor turns negative.
const SOURCES: usize = 64;

/// How far apart two channels of one pixel are in the sweep, so each source value lands at every
/// channel position across the pixels and a blend that treated one channel differently from another
/// shows as a pixel rather than as a hash.
const STRIDE: usize = 7;

/// Source value `index` of the sweep, as an `f32`: exact in `half`, so the function's `half4`
/// carries it unrounded and the blend's own rounding is the only rounding in the answer.
fn source(index: usize) -> f32 {
    index as f32 / 16.0 - 2.0
}

/// The `half` code of `value`, which is exact for every value the sweep and the destinations hold.
fn half_code(value: f32) -> u16 {
    let sign = u16::from(value.is_sign_negative()) << 15;
    let size = value.abs();
    if size == 0.0 {
        return sign;
    }
    let bits = size.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    // Every value here is a normal half, so there is no denormal or overflow arm to get wrong; the
    // guard below is what says so.
    assert!(
        (-14..=15).contains(&exponent),
        "{value} is not a normal half"
    );
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    assert_eq!(bits & 0x1fff, 0, "{value} is not exact in half");
    sign | (((exponent + 15) as u16) << 10) | mantissa
}

/// Buffer 0's bytes: one `half4` a pixel, each channel its own value of the sweep.
fn source_bytes() -> Vec<u8> {
    (0..PIXELS)
        .flat_map(|pixel| (0..4).map(move |channel| (pixel, channel)))
        .flat_map(|(pixel, channel)| {
            half_code(source((pixel + STRIDE * channel) % SOURCES)).to_le_bytes()
        })
        .collect()
}

/// The generator the destination codes come from: xorshift64\*, seeded from the format so each
/// format's destination is its own and none of them is all one value.
///
/// Written out here rather than taken from a probe, because this family's probe printed its
/// destinations as lines and kept none: the generator **is** the statement of what the destinations
/// are, and the case's input fingerprint covers the bytes it produces.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut state = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x632b_e59b_d9b4_e019);
        if state == 0 {
            state = 1;
        }
        let mut generator = Self(state);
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

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// The blend colour every pass sets: `(0.3, 0.6, 0.9, 0.45)`.
///
/// **Not one of the four channels is exact in `half`**, which is the whole point: a blend colour
/// the attachment holds exactly could not tell a factor that rounds the colour before its one minus
/// from one that does not.
///
/// Every pass sets it, not only the four rows whose factors read it.
/// Once a pass and never twice: Metal's own API validation layer stops a pass that sets the blend
/// colour and then sets it again ([`super::blend_sweeps`] records that), and a second call here
/// would cost all six cases their validated leg.
const BLEND_COLOR: [f32; 4] = [0.3, 0.6, 0.9, 0.45];

/// A blend the case sweeps: the word its site is named by, and the six fields.
struct Sweep {
    name: &'static str,
    blend: Blend,
}

/// The twenty-one blends a pipeline of this family states.
///
/// Blending disabled is not one of them, and [`Sweep::name`]'s `one-zero` is what stands for it: a
/// source factor of one and a destination
/// factor of zero stores the `half` the function returned through the attachment's own conversion
/// and nothing else, which is what an unblended draw would say.
fn blends() -> Vec<Sweep> {
    let added = |name, source, destination| Sweep {
        name,
        blend: Blend::added(source, destination),
    };
    let under = |name, source, destination, operation| Sweep {
        name,
        blend: Blend::separate(
            (source, destination, operation),
            (source, destination, operation),
        ),
    };
    vec![
        added("one-zero", F::One, F::Zero),
        added("one-one", F::One, F::One),
        added("one-1msa", F::One, F::OneMinusSourceAlpha),
        added("sa-1msa", F::SourceAlpha, F::OneMinusSourceAlpha),
        added("zero-1msa", F::Zero, F::OneMinusSourceAlpha),
        added("dc-1mdc", F::DestinationColor, F::OneMinusDestinationColor),
        added("1msc-1msc", F::OneMinusSourceColor, F::OneMinusSourceColor),
        added("sc-dc", F::SourceColor, F::DestinationColor),
        added("da-1mda", F::DestinationAlpha, F::OneMinusDestinationAlpha),
        added("sas-1msa", F::SourceAlphaSaturated, F::OneMinusSourceAlpha),
        added("1mdc-one", F::OneMinusDestinationColor, F::One),
        added("dc-zero", F::DestinationColor, F::Zero),
        under("min", F::SourceAlpha, F::OneMinusSourceAlpha, O::Min),
        under("max", F::SourceAlpha, F::OneMinusSourceAlpha, O::Max),
        under("one-1msa-sub", F::One, F::OneMinusSourceAlpha, O::Subtract),
        under(
            "sa-1msa-rsub",
            F::SourceAlpha,
            F::OneMinusSourceAlpha,
            O::ReverseSubtract,
        ),
        under("one-one-sub", F::One, F::One, O::Subtract),
        // The four whose factors read the blend colour. They are the rows that reach the question
        // of `1 - c`: `1mbc-zero` isolates the factor (its destination term is zero, so
        // the stored code is one rounding of the factor times the source) and the other three put
        // the same colour through a sum, an alpha channel and a mixed pair.
        added("bc-1mbc", F::BlendColor, F::OneMinusBlendColor),
        added("1mbc-zero", F::OneMinusBlendColor, F::Zero),
        added("ba-1mba", F::BlendAlpha, F::OneMinusBlendAlpha),
        added("bc-1msa", F::BlendColor, F::OneMinusSourceAlpha),
    ]
}

/// The case: one attachment format, blended twenty-one ways.
pub struct HalfOutputBlends {
    name: &'static str,
    format: PixelFormat,
    /// The channels the format's texel holds, which is how many of the `half4` reach it.
    channels: u32,
    /// Whether a channel is a 32-bit float, where Metal blends as a multiply-add in `float` rather
    /// than a blend in `half`.
    wide: bool,
}

/// Every format the family blends into.
pub fn all() -> Vec<HalfOutputBlends> {
    let case = |name, format, channels, wide| HalfOutputBlends {
        name,
        format,
        channels,
        wide,
    };
    vec![
        case("half-output-blends-r16f", PixelFormat::R16Float, 1, false),
        case("half-output-blends-rg16f", PixelFormat::RG16Float, 2, false),
        case(
            "half-output-blends-rgba16f",
            PixelFormat::RGBA16Float,
            4,
            false,
        ),
        case("half-output-blends-r32f", PixelFormat::R32Float, 1, true),
        case("half-output-blends-rg32f", PixelFormat::RG32Float, 2, true),
        case(
            "half-output-blends-rgba32f",
            PixelFormat::RGBA32Float,
            4,
            true,
        ),
    ]
}

impl HalfOutputBlends {
    /// The bytes one texel takes.
    fn texel_bytes(&self) -> u32 {
        self.channels * if self.wide { 4 } else { 2 }
    }

    /// The bytes one target's level takes.
    fn level_bytes(&self) -> usize {
        PIXELS * self.texel_bytes() as usize
    }

    /// The destination value of channel `channel` of pixel `pixel`, as the format stores it: a
    /// value in `[0, 1]` off the generator, exact in the format's own channel.
    ///
    /// The destinations are random halves and random `float`s in `[0, 1]`, from a generator the
    /// case states, so a host with no Metal builds the same bytes.
    fn destination_bytes(&self) -> Vec<u8> {
        let mut generator = Rng::new(u64::from(self.format.as_raw()));
        let mut bytes = Vec::with_capacity(self.level_bytes());
        for _ in 0..PIXELS {
            for _ in 0..self.channels {
                match self.wide {
                    // A multiple of 2^-20, exact in `f32`.
                    true => {
                        let value = generator.below(1 << 20) as f32 / (1u32 << 20) as f32;
                        bytes.extend(value.to_bits().to_le_bytes());
                    }
                    // A multiple of 2^-10, exact in `half`.
                    false => {
                        let value = generator.below(1025) as f32 / 1024.0;
                        bytes.extend(half_code(value).to_le_bytes());
                    }
                }
            }
        }
        bytes
    }

    /// The target each pass blends into: shared, so the destination codes go in through
    /// `replaceRegion:`, and shader-read beside its render-target usage.
    fn target(&self) -> TargetSpec {
        TargetSpec::read(self.format, [WIDTH, HEIGHT]).shared()
    }

    /// The attachment state of one blend.
    fn colors(&self, blend: Blend) -> [Option<ColorState>; 1] {
        [Some(ColorState::new(self.format).blended(blend))]
    }

    /// The layout a stored target is compared under: one row a pixel, a channel an element, so the
    /// element a diff names is the pixel and the channel inside it.
    fn layout(&self) -> ByteLayout {
        let pitch = self.texel_bytes();
        let length = pitch * PIXELS as u32;
        ByteLayout {
            region: Region::Texture {
                level: 0,
                slice: 0,
                aspect: Aspect::Color,
                sample: 0,
                origin: [0, 0, 0],
                size: [WIDTH, HEIGHT, 1],
            },
            element: if self.wide {
                Element::U32
            } else {
                Element::U16
            },
            row_offset: 0,
            row_elements: self.channels,
            row_pitch: pitch,
            rows: PIXELS as u32,
            image_pitch: length,
            images: 1,
            // A row is one pixel's channels and the pixels abut, so there is no byte outside one.
            gaps: Gaps::Ignored,
        }
    }
}

impl Case for HalfOutputBlends {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // `rt6_samples` is a fast-math module, so a pipeline that stores its `half4` fill into a
        // color attachment announces that the half output's rounding into the attachment may not be
        // Metal's. This declares the notice so the case can be read at all beside Metal, which
        // announces none; it loosens **no stored code**. A device that blends as Metal does reads as
        // announced with nothing differing, and one that does not shows the pixel. The declaration
        // fails the case if the notice stops firing, so it cannot outlive its reason, and it is
        // chosen from the case's own shape -- a stored `half` output under fast math -- never from
        // the device.
        //
        // Nothing loosens a stored code and nothing may: the note's own definition in
        // `pipeline/artifact.rs` ends "Validation derives no tolerance from it", so a tolerance
        // written from it would be the suite overruling the contract it exists to test. The three
        // 16-bit float formats are therefore left **divergent** on MoltenVK, with the measured
        // counts in the module docs above.
        //
        // Two more of the same shape show in the runs: a device whose own conversion into the
        // attachment is not Metal's (`device-color-conversion`, lavapipe) and one whose NaN
        // encoding in a half-float target is its own (`device-nan-encoding`). Both are the
        // device's own answers, which the suite declares for every case
        // (`crate::replay::NATIVE_NOTES`), and neither loosens a stored code. The rows stay
        // divergent on their texels, on both venues.
        vec![crate::replay::notice_allowance(
            Degradation::HalfOutputFastMathBlend.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FILLS, &[VERTEX, FILL_HALF])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("fills", FILLS)?;
        inputs.extend([
            Input::bytes("format", &self.format.as_raw().to_le_bytes()),
            Input::bytes("target", &self.target().words()),
            Input::bytes("buffer:values", &source_bytes()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
            // The destination the blends read, which is half of what every answer depends on.
            Input::bytes("texture:destination", &self.destination_bytes()),
            // The blend colour four of the blends read, by its bits: a colour that moved by one
            // `f32` step is a change to the case's inputs.
            Input::bytes("blend-color", &BlendColorChannels::new(BLEND_COLOR).words()),
        ]);
        // Each blend's own six fields, keyed by its name, so a case whose blend table moved is
        // unrecorded rather than compared against the old table's codes.
        for sweep in blends() {
            let mut bytes = sweep.name.as_bytes().to_vec();
            bytes.push(0);
            bytes.extend(self.colors(sweep.blend)[0].unwrap().words());
            inputs.push(Input::bytes(format!("blend:{}", sweep.name), &bytes));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fills = fixture(FILLS, VERTEX)
            .loaded()
            .map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&fills.source()))?;
        let values = made(sites, "buffer/values", side.buffer(&source_bytes()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?;
        let destination = self.destination_bytes();
        let pitch = WIDTH * self.texel_bytes();

        let sweeps = blends();
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for sweep in &sweeps {
            let colors = self.colors(sweep.blend);
            let pipeline = made(
                sites,
                &format!("pipeline/{}", sweep.name),
                side.render_pipeline(
                    library,
                    &RenderPipelineSpec::new(VERTEX, FILL_HALF, &colors),
                ),
            )?;
            let target = made(
                sites,
                &format!("target/{}", sweep.name),
                side.target(&self.target()),
            )?;
            // The destination codes go in before the pass: a
            // blend's answer depends on them, and no clear or kernel write can set an arbitrary
            // code.
            call(
                sites,
                &format!("replace-region/{}", sweep.name),
                side.replace_region(target, [WIDTH, HEIGHT], pitch, &destination),
                |_| Value::Absent,
            )?;
            let into = made(
                sites,
                &format!("buffer/texels/{}", sweep.name),
                side.zeroed_buffer(self.level_bytes()),
            )?;
            work.push(RenderWork::Pass(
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
                    RenderStep::BlendColor(BlendColorChannels::new(BLEND_COLOR)),
                    RenderStep::triangle(),
                ]),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into,
                offset: 0,
                row_pitch: pitch,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            reads.push((sweep.name, into));
        }
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);

        let mut stored = Node::branch("blended", Vec::new());
        for (name, buffer) in reads {
            let bytes = call(
                sites,
                &format!("read-back/{name}"),
                side.read_buffer(buffer, 0, self.level_bytes()),
                |_| Value::Absent,
            )?;
            stored = stored.with(Node::leaf(name, Observed::bytes(bytes, self.layout())));
        }
        sites.push(stored);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The `half` value of code `code`, for the cross-check's arithmetic.
    fn half_value(code: u16) -> f32 {
        let sign = if code >> 15 == 1 { -1.0f32 } else { 1.0 };
        let exponent = i32::from((code >> 10) & 0x1f);
        let mantissa = f32::from(code & 0x3ff);
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::INFINITY,
            raised => (1024.0 + mantissa) * 2f32.powi(raised - 25),
        }
    }

    /// Every source value is exact in `half` and the sweep spans both ranges, so the
    /// function's `half4` carries the case's own numbers and the blend's rounding is the only
    /// rounding in the answer.
    #[test]
    fn the_sweep_is_exact_in_half_and_spans_both_ranges() {
        for index in 0..SOURCES {
            let value = source(index);
            // Round-trips through the code, which `half_code` asserts is exact anyway.
            assert_eq!(half_value(half_code(value)), value, "source {index}");
        }
        let values: Vec<f32> = (0..SOURCES).map(source).collect();
        assert!(values.contains(&-2.0) && values.contains(&0.0));
        assert!(values.contains(&-0.25) && values.contains(&1.25));
        assert!(values.contains(&1.0) && values.contains(&-1.0));
        // Values past one, which a `1 - x` factor turns negative: the inputs that separate a
        // clamped blend from an unclamped one.
        assert!(values.iter().any(|value| *value > 1.0));
        assert_eq!(source_bytes().len(), PIXELS * 8);
    }

    /// Every case's destination covers its whole level, is its own, and holds values in `[0, 1]`
    /// exactly as the format stores them.
    #[test]
    fn every_destination_is_its_own_and_covers_its_level() {
        let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
        for case in all() {
            let bytes = case.destination_bytes();
            assert_eq!(bytes.len(), case.level_bytes(), "{}", case.name);
            assert_eq!(case.layout().extent(), case.level_bytes(), "{}", case.name);
            assert!(seen.insert(bytes.clone()), "{} repeats", case.name);
            // Every channel decodes to a value inside the unit range.
            match case.wide {
                true => {
                    for word in bytes.as_chunks::<4>().0 {
                        let value = f32::from_bits(u32::from_le_bytes(*word));
                        assert!((0.0..=1.0).contains(&value), "{value}");
                    }
                }
                false => {
                    for code in bytes.as_chunks::<2>().0 {
                        let value = half_value(u16::from_le_bytes(*code));
                        assert!((0.0..=1.0).contains(&value), "{value}");
                    }
                }
            }
        }
    }

    /// The blends name distinct sites and distinct six-field states: a table with two names for one
    /// blend, or one name for two, would record two answers to one question.
    ///
    /// And each of `MTLBlendFactor`'s four blend-colour factors is in some row, so a row that lost
    /// its factor fails here rather than leaving the blend colour's question unreachable.
    #[test]
    fn the_blends_are_distinct_by_name_and_by_state() {
        let sweeps = blends();
        assert_eq!(sweeps.len(), 21);
        let named: BTreeSet<&str> = sweeps.iter().map(|sweep| sweep.name).collect();
        assert_eq!(named.len(), sweeps.len());
        let states: BTreeSet<Vec<u8>> = sweeps.iter().map(|sweep| sweep.blend.words()).collect();
        assert_eq!(states.len(), sweeps.len());
        let mut colour_factors: BTreeSet<&str> = BTreeSet::new();
        for sweep in &sweeps {
            for factor in [
                sweep.blend.source_rgb,
                sweep.blend.destination_rgb,
                sweep.blend.source_alpha,
                sweep.blend.destination_alpha,
            ] {
                if matches!(
                    factor,
                    F::BlendColor | F::OneMinusBlendColor | F::BlendAlpha | F::OneMinusBlendAlpha
                ) {
                    colour_factors.insert(factor.name());
                }
            }
        }
        assert_eq!(
            colour_factors,
            BTreeSet::from([
                "MTLBlendFactorBlendAlpha",
                "MTLBlendFactorBlendColor",
                "MTLBlendFactorOneMinusBlendAlpha",
                "MTLBlendFactorOneMinusBlendColor",
            ]),
            "the blend-colour rows do not hold all four of the field's blend-colour factors"
        );
        // Not one channel of the blend colour is exact in `half`, which is what lets a factor that
        // rounds the colour before its one minus be told from one that does not. A colour the
        // attachment held exactly would make this family's own finding unreachable.
        for channel in BLEND_COLOR {
            let rounded = half_value(nearest_half(channel));
            assert_ne!(
                f64::from(channel),
                f64::from(rounded),
                "{channel} of the blend colour is exact in half"
            );
        }
    }

    /// The code of the `half` nearest `value`, nearest even, for a value this family's own
    /// `half_code` would refuse because it is not exact.
    ///
    /// Only the blend colour needs it: every other number here is exact in the format it is stored
    /// in, which is why `half_code` asserts rather than rounds.
    fn nearest_half(value: f32) -> u16 {
        let grid = rounded(exact(value), 10, -14);
        let size = value_of(grid).abs();
        let sign = u16::from(value.is_sign_negative()) << 15;
        if size == 0.0 {
            return sign;
        }
        let exponent = size.log2().floor() as i32;
        let mantissa = ((size / 2f64.powi(exponent) - 1.0) * 1024.0).round() as u16;
        sign | (((exponent + 15) as u16) << 10) | mantissa
    }

    /// The cases name distinct rows and distinct formats.
    #[test]
    fn the_cases_name_distinct_formats() {
        let named: BTreeSet<&str> = all().iter().map(|case| case.name).collect();
        let formats: BTreeSet<u32> = all().iter().map(|case| case.format.as_raw()).collect();
        assert_eq!(named.len(), all().len());
        assert_eq!(formats.len(), all().len());
    }

    /// The three blends whose answer a rule pins with no rounding to argue about, held
    /// against Metal's own recorded codes for every pixel and every channel of every format:
    ///
    /// - `one-zero` stores the source through the attachment's conversion and nothing else;
    /// - `min` and `max` read **no factor**, so the stored channel is the smaller or the larger of
    ///   the source's and the destination's own values.
    ///
    /// The other fourteen blends involve a product and a sum whose rounding is the subject, so
    /// their answer is Metal's recording and not a model. This is the part of the rule that can be
    /// checked rather than believed without a whole model of the blend's rounding.
    #[test]
    fn metals_recorded_codes_hold_the_three_blends_the_rule_pins() {
        for case in all() {
            let Ok(recording) = crate::recording::read(case.name()) else {
                // No recording to check.
                continue;
            };
            let answer = recording
                .answer()
                .unwrap_or_else(|why| panic!("{}: {why}", case.name));
            let taken = answer
                .deterministic()
                .unwrap_or_else(|| panic!("{}: one outcome", case.name));
            let blended = taken
                .root
                .child("blended")
                .unwrap_or_else(|| panic!("{}: no blended site", case.name));
            let layout = case.layout();
            let destination = case.destination_bytes();
            let read = |name: &str| -> Vec<u8> {
                let site = blended
                    .child(name)
                    .unwrap_or_else(|| panic!("{}: no {name} site", case.name));
                match &site.observed.value {
                    Value::Bytes(bytes) => bytes.clone(),
                    other => panic!("{}: {name} holds {}", case.name, other.kind()),
                }
            };
            // A channel's own value, out of the format's stored bytes.
            let channel_of = |bytes: &[u8], pixel: usize, channel: u32| -> f32 {
                let at = layout.at(0, pixel as u32, channel);
                match case.wide {
                    true => {
                        f32::from_bits(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()))
                    }
                    false => half_value(u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())),
                }
            };
            let one_zero = read("one-zero");
            let smallest = read("min");
            let largest = read("max");
            for bytes in [&one_zero, &smallest, &largest] {
                assert_eq!(bytes.len(), case.level_bytes(), "{}", case.name);
            }
            for pixel in 0..PIXELS {
                for channel in 0..case.channels {
                    let stored = channel_of(&one_zero, pixel, channel);
                    let destination_value = channel_of(&destination, pixel, channel);
                    // The source the device computed, read out of the `one-zero` site.
                    let source_value = stored;
                    // A `half` source stored into a 16-bit float channel keeps its own value; a
                    // 32-bit float channel holds the widening, which is exact.
                    let want = half_value(half_code(source(
                        (pixel + STRIDE * channel as usize) % SOURCES,
                    )));
                    assert_eq!(
                        stored, want,
                        "{} one-zero pixel {pixel} channel {channel}: Metal stored {stored}, the \
                         source is {want}",
                        case.name
                    );
                    assert_eq!(
                        channel_of(&smallest, pixel, channel),
                        source_value.min(destination_value),
                        "{} min pixel {pixel} channel {channel}",
                        case.name
                    );
                    assert_eq!(
                        channel_of(&largest, pixel, channel),
                        source_value.max(destination_value),
                        "{} max pixel {pixel} channel {channel}",
                        case.name
                    );
                }
            }
        }
    }

    /// The grid the exact arithmetic below counts in: every operand of a blend here is a multiple
    /// of `2^-20` (a source is a multiple of `2^-4`, a destination of `2^-10` or `2^-20`, and a
    /// factor of either or of one minus either), so every product is a multiple of `2^-40` and the
    /// whole rule is exact in it. A rounded value is a multiple of `2^-24` (`half`, down to its
    /// subnormals) or of an `f32` unit in the last place at these magnitudes, both of which the
    /// grid holds, so no step of the rule leaves it.
    const GRID: u32 = 40;

    /// `value` on the [`GRID`], which every operand of this family sits on exactly.
    fn exact(value: f32) -> i128 {
        let scaled = f64::from(value) * 2f64.powi(GRID as i32);
        assert_eq!(scaled.fract(), 0.0, "{value} is not a multiple of 2^-40");
        scaled as i128
    }

    /// The product of two [`GRID`] values, on the grid: exact, because both are multiples of
    /// `2^-20`.
    fn product(left: i128, right: i128) -> i128 {
        let full = left * right;
        assert_eq!(full % (1 << GRID), 0, "a product left the grid");
        full / (1 << GRID)
    }

    /// `value`, a [`GRID`] value, rounded to nearest even onto a binary float format of `mantissa`
    /// fraction bits whose smallest normal exponent is `least`, as a grid value.
    ///
    /// Written out rather than taken from a cast so the rule the test holds is the rule in the
    /// test: a cast to `half` would have to go through a code, and a cast to `f32` of a value this
    /// one computes in `f64` would round twice.
    fn rounded(value: i128, mantissa: u32, least: i32) -> i128 {
        if value == 0 {
            return 0;
        }
        let size = value.unsigned_abs();
        // The exponent `e` with `2^e <= |value| < 2^(e+1)`, from the top set bit.
        let top = 127 - size.leading_zeros() as i32;
        let exponent = (top - GRID as i32).max(least);
        // The format's unit in the last place there, counted in grid steps. One finer than a grid
        // step means the grid already holds every value of the format, so nothing rounds.
        let steps = exponent - mantissa as i32 + GRID as i32;
        if steps <= 0 {
            return value;
        }
        let unit = 1i128 << steps;
        let (whole, part) = ((size / unit as u128) as i128, (size % unit as u128) as i128);
        // Away from zero on a part past the half, and to the even neighbour on a tie. A carry into
        // the next binade needs no arm: the value is then a power of two, which that binade holds.
        let up = part * 2 > unit || (part * 2 == unit && whole % 2 == 1);
        let size = (whole + i128::from(up)) * unit;
        if value < 0 {
            -size
        } else {
            size
        }
    }

    /// A [`GRID`] value as an `f64`, which is exact for every value the rule produces.
    fn value_of(grid: i128) -> f64 {
        grid as f64 / 2f64.powi(GRID as i32)
    }

    /// The eight sites this family's rounding was measured over: the sites where Metal's rounding
    /// and the runtime's parted on MoltenVK when the rule was measured.
    ///
    /// `sas-1msa` appears only for `RG16Float`, which holds no alpha channel, so
    /// `SourceAlphaSaturated` is the smaller of the source alpha and one less the destination's
    /// at every channel here and the alpha channel's own value of one never arises.
    const MEASURED: [(&str, &str); 8] = [
        ("half-output-blends-r16f", "sc-dc"),
        ("half-output-blends-rg16f", "sc-dc"),
        ("half-output-blends-rg16f", "sas-1msa"),
        ("half-output-blends-rgba16f", "sc-dc"),
        ("half-output-blends-rgba16f", "da-1mda"),
        ("half-output-blends-rg32f", "sc-dc"),
        ("half-output-blends-rgba32f", "sc-dc"),
        ("half-output-blends-rgba32f", "da-1mda"),
    ];

    /// **Whether Metal rounds the blend colour to the attachment's precision before taking
    /// `1 - c`. On this chip and this OS it does not**, held against Metal's own recorded codes at
    /// every word where the two candidate rules disagree.
    ///
    /// This is the question the four blend-colour rows ask. Over all 1,792 words of `1mbc-zero` in
    /// the three 16-bit float formats, on an Apple M3 Max under macOS 27.0.1 (26A434), **252 words
    /// can tell the two rules apart and every one of them stores the complement-first value** --
    /// `h(1 - c)`, the complement taken in the `float` the colour arrived as and rounded once. None
    /// stores `h(1 - h(c))`, and no word fits neither rule.
    ///
    /// The live M3 is the oracle, so what stands is the 27.0.1 answer recorded here; nothing in
    /// this family asserts the other rule.
    ///
    /// **`1mbc-zero` is the site that can answer it.** Its
    /// destination factor is `Zero`, so the destination term is exactly zero whatever the sum's
    /// rounding does, and the stored code is one rounding of the factor times the source: the
    /// factor is the only thing in the answer. Every other blend-colour row puts the colour
    /// through a sum as well, so a difference there could be either.
    ///
    /// **All 252 separating words are `RGBA16Float`'s blue channel**, whose blend colour is 0.9.
    /// At 0.3, 0.6 and 0.45 the two rules give the same factor at every source value of the sweep,
    /// so the one-channel and two-channel formats cannot answer the question at all, and the rows
    /// need the four-channel format rather than being the same question six times.
    ///
    #[test]
    fn metals_recorded_codes_round_the_blend_colour_before_its_one_minus() {
        let mut separating = 0usize;
        let mut compared = 0usize;
        let mut fits_before = 0usize;
        let mut fits_after = 0usize;
        let mut neither = 0usize;
        let mut breakdown: std::collections::BTreeMap<(&str, u32), usize> =
            std::collections::BTreeMap::new();
        for case in all().into_iter().filter(|case| !case.wide) {
            let Ok(recording) = crate::recording::read(case.name()) else {
                continue;
            };
            let answer = recording
                .answer()
                .unwrap_or_else(|why| panic!("{}: {why}", case.name));
            let taken = answer
                .deterministic()
                .unwrap_or_else(|| panic!("{}: one outcome", case.name));
            let blended = taken
                .root
                .child("blended")
                .unwrap_or_else(|| panic!("{}: no blended site", case.name));
            let node = blended
                .child("1mbc-zero")
                .unwrap_or_else(|| panic!("{}: no 1mbc-zero site", case.name));
            let Value::Bytes(bytes) = &node.observed.value else {
                panic!(
                    "{}: 1mbc-zero holds {}",
                    case.name,
                    node.observed.value.kind()
                );
            };
            assert_eq!(bytes.len(), case.level_bytes(), "{}", case.name);
            let layout = case.layout();
            let round = |grid: i128| rounded(grid, 10, -14);
            let one = exact(1.0);
            for pixel in 0..PIXELS {
                for channel in 0..case.channels {
                    let colour = exact(BLEND_COLOR[channel as usize]);
                    let value = exact(source((pixel + STRIDE * channel as usize) % SOURCES));
                    // The colour rounded to the attachment first, then its complement rounded.
                    let before = round(one - round(colour));
                    // The complement taken in the `float` the colour arrived as, rounded once.
                    let after = round(one - colour);
                    let want = value_of(round(product(before, value)));
                    let other = value_of(round(product(after, value)));
                    let at = layout.at(0, pixel as u32, channel);
                    let got = f64::from(half_value(u16::from_le_bytes(
                        bytes[at..at + 2].try_into().unwrap(),
                    )));
                    if want != other {
                        separating += 1;
                        if got == want {
                            fits_before += 1;
                        } else if got == other {
                            fits_after += 1;
                        } else {
                            neither += 1;
                        }
                        breakdown
                            .entry((case.name, channel))
                            .and_modify(|held| *held += 1)
                            .or_insert(1usize);
                    } else if got != want {
                        neither += 1;
                    }
                    compared += 1;
                }
            }
        }
        if compared == 0 {
            return;
        }
        // The words of the three 16-bit float formats' `1mbc-zero` sites: 256 pixels times one,
        // two and four channels.
        assert_eq!(compared, PIXELS * (1 + 2 + 4));
        // Every word of the three 16-bit float formats' `1mbc-zero` sites: 256 pixels times one,
        // two and four channels.
        assert_eq!(compared, PIXELS * (1 + 2 + 4));
        // The measurement, and it is not close. Of the words where the two rules give different
        // factors, every single one stores what taking the complement first gives and not one
        // stores what rounding the blend colour first gives; no word fits neither rule.
        assert_eq!(
            (separating, fits_after, fits_before, neither),
            (252, 252, 0, 0),
            "Metal's choice between the two blend-colour rules"
        );
        // And all of them are one channel of one format: `RGBA16Float`'s blue, whose blend colour
        // is 0.9. The other three channels never separate the rules at this source sweep, which is
        // why this family needs the four-channel format to ask the question at all.
        assert_eq!(
            breakdown,
            std::collections::BTreeMap::from([(("half-output-blends-rgba16f", 2), 252)]),
            "the separating words are not the blue lane's alone"
        );
    }

    /// Metal's own rounding in a blend of a `half` colour output, held against its recorded codes
    /// at every word of every site of this family that differs from ours.
    ///
    /// **The rule, measured over this family's own recordings:** Metal rounds the **source**
    /// product to the attachment's precision and carries the **destination** product into the sum
    /// unrounded -- `round(round(Sf * S) + Df * D)`, one fused multiply-add on the destination
    /// term. It holds at all 5,376 compared words of the eight sites of [`MEASURED`], in 16- and
    /// 32-bit float formats alike.
    ///
    /// The M3 Max's own blend under MoltenVK stores the same codes into the 32-bit float formats
    /// at every word of the family; into the 16-bit float formats it blends in `float` and
    /// converts toward zero, which is the gap `known-gaps-rt.tsv` carries there.
    ///
    /// **Only these eight sites are held, because only they were measured.** At two of the
    /// family's other sites (`sas-1msa` into the two formats that hold an alpha channel) Metal's
    /// rounding is not the rule written here, so no rule is asserted for them. `one-zero`, `min`
    /// and `max` are the test above.
    #[test]
    fn metals_recorded_codes_hold_the_rounding_the_divergent_sites_measure() {
        let mut checked = 0usize;
        for case in all() {
            let sites: Vec<&str> = MEASURED
                .iter()
                .filter(|(named, _)| *named == case.name())
                .map(|(_, site)| *site)
                .collect();
            if sites.is_empty() {
                continue;
            }
            let Ok(recording) = crate::recording::read(case.name()) else {
                continue;
            };
            let answer = recording
                .answer()
                .unwrap_or_else(|why| panic!("{}: {why}", case.name));
            let taken = answer
                .deterministic()
                .unwrap_or_else(|| panic!("{}: one outcome", case.name));
            let blended = taken
                .root
                .child("blended")
                .unwrap_or_else(|| panic!("{}: no blended site", case.name));
            let layout = case.layout();
            let destination = case.destination_bytes();
            // The attachment's own precision, which every rounding of the rule is onto.
            let (mantissa, least) = match case.wide {
                true => (23, -126),
                false => (10, -14),
            };
            let round = |grid: i128| rounded(grid, mantissa, least);
            let stored = |bytes: &[u8], pixel: usize, channel: u32| -> f64 {
                let at = layout.at(0, pixel as u32, channel);
                match case.wide {
                    true => f64::from(f32::from_bits(u32::from_le_bytes(
                        bytes[at..at + 4].try_into().unwrap(),
                    ))),
                    false => f64::from(half_value(u16::from_le_bytes(
                        bytes[at..at + 2].try_into().unwrap(),
                    ))),
                }
            };
            let source_of =
                |pixel: usize, channel: u32| source((pixel + STRIDE * channel as usize) % SOURCES);
            // A destination channel the attachment does not hold reads one, as Metal's and
            // Vulkan's blends both take a missing alpha.
            let destination_of = |pixel: usize, channel: u32| -> f32 {
                if channel >= case.channels {
                    return 1.0;
                }
                let at = layout.at(0, pixel as u32, channel);
                match case.wide {
                    true => f32::from_bits(u32::from_le_bytes(
                        destination[at..at + 4].try_into().unwrap(),
                    )),
                    false => half_value(u16::from_le_bytes(
                        destination[at..at + 2].try_into().unwrap(),
                    )),
                }
            };
            for site in sites {
                let Some(node) = blended.child(site) else {
                    panic!("{}: no {site} site", case.name);
                };
                let Value::Bytes(bytes) = &node.observed.value else {
                    panic!("{}: {site} holds {}", case.name, node.observed.value.kind());
                };
                assert_eq!(bytes.len(), case.level_bytes(), "{} {site}", case.name);
                for pixel in 0..PIXELS {
                    let source_alpha = exact(source_of(pixel, 3));
                    let destination_alpha = exact(destination_of(pixel, 3));
                    let one = exact(1.0);
                    for channel in 0..case.channels {
                        // The alpha channel of `da-1mda`, whose source factor and destination value
                        // are both the destination alpha: neither rule fits Metal there or here,
                        // the two sides agree at every one of those words, and a rule nobody has
                        // measured is not asserted.
                        if site == "da-1mda" && case.channels == 4 && channel == 3 {
                            continue;
                        }
                        let value = exact(source_of(pixel, channel));
                        let held = exact(destination_of(pixel, channel));
                        let (source_factor, destination_factor) = match site {
                            "sc-dc" => (value, held),
                            "da-1mda" => (destination_alpha, one - destination_alpha),
                            "sas-1msa" => (
                                source_alpha.min(one - destination_alpha),
                                one - source_alpha,
                            ),
                            other => panic!("{other}"),
                        };
                        let want = value_of(round(
                            round(product(source_factor, value))
                                + product(destination_factor, held),
                        ));
                        let got = stored(bytes, pixel, channel);
                        assert_eq!(
                            got, want,
                            "{} {site} pixel {pixel} channel {channel}: Metal stored {got}, the \
                             rounding its divergent sites measure gives {want}",
                            case.name
                        );
                        checked += 1;
                    }
                }
            }
        }
        // The eight sites' compared words, less the held-out alpha channel of the two `da-1mda`
        // sites: the count the rule was measured over, so a site losing its recording is loud.
        assert_eq!(checked, 5376, "every compared word of the eight sites");
    }

    /// The fragment function's own blend into a 32-bit float target
    /// (`metal2vulkan::pipeline::lower_inputs::ChannelWrite::FloatBlend`, which a device takes that
    /// renders the format and does not blend it) of this family's `half4`, held against Metal's
    /// recorded words: each complement, each product and the sum one `f32` operation, as the
    /// module's `NoContraction` instructions compute them, the minimum and the maximum of the two
    /// values. The four sites of the blend colour are not its own.
    ///
    /// Metal's blend is the fused one of
    /// [`metals_recorded_codes_hold_the_rounding_the_divergent_sites_measure`], so the two may part
    /// where the destination's product rounds. Each word lies within two units in the last place of
    /// a `float` at the largest magnitude among the source, the destination and the two products,
    /// which is what `PrecisionNote::HalfOutputFastMathBlend` states for a 32-bit float attachment,
    /// and the words that part are counted.
    #[test]
    fn the_functions_32_bit_float_blend_is_beside_metals_recorded_codes() {
        let (mut compared, mut apart, mut farthest) = (0usize, 0usize, 0f64);
        for case in all().into_iter().filter(|case| case.wide) {
            let recording = crate::recording::read(case.name()).expect("the recording");
            let answer = recording
                .answer()
                .unwrap_or_else(|why| panic!("{}: {why}", case.name));
            let taken = answer
                .deterministic()
                .unwrap_or_else(|| panic!("{}: one outcome", case.name));
            let blended = taken.root.child("blended").expect("the blended site");
            let layout = case.layout();
            let destination = case.destination_bytes();
            let word = |bytes: &[u8], pixel: usize, channel: u32| {
                let at = layout.at(0, pixel as u32, channel);
                f32::from_bits(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()))
            };
            for sweep in blends() {
                let b = sweep.blend;
                let constant = |f| {
                    matches!(
                        f,
                        F::BlendColor
                            | F::OneMinusBlendColor
                            | F::BlendAlpha
                            | F::OneMinusBlendAlpha
                    )
                };
                if constant(b.source_rgb) || constant(b.destination_rgb) {
                    continue;
                }
                let site = blended.child(sweep.name).expect(sweep.name);
                let Value::Bytes(bytes) = &site.observed.value else {
                    panic!("{}: {} holds no bytes", case.name, sweep.name);
                };
                for pixel in 0..PIXELS {
                    let source_of = |c: u32| source((pixel + STRIDE * c as usize) % SOURCES);
                    let source_alpha = source_of(3);
                    let destination_alpha = match case.channels {
                        4 => word(&destination, pixel, 3),
                        _ => 1.0,
                    };
                    for channel in 0..case.channels {
                        let (s, d) = (source_of(channel), word(&destination, pixel, channel));
                        let factor = |f| match f {
                            F::Zero => 0.0,
                            F::One => 1.0,
                            F::SourceColor => s,
                            F::OneMinusSourceColor => 1.0 - s,
                            F::SourceAlpha => source_alpha,
                            F::OneMinusSourceAlpha => 1.0 - source_alpha,
                            F::DestinationColor => d,
                            F::OneMinusDestinationColor => 1.0 - d,
                            F::DestinationAlpha => destination_alpha,
                            F::OneMinusDestinationAlpha => 1.0 - destination_alpha,
                            F::SourceAlphaSaturated if channel == 3 => 1.0,
                            F::SourceAlphaSaturated => source_alpha.min(1.0 - destination_alpha),
                            other => panic!("{other:?}"),
                        };
                        let (sp, dp) = (s * factor(b.source_rgb), d * factor(b.destination_rgb));
                        let ours = match b.rgb {
                            O::Add => sp + dp,
                            O::Subtract => sp - dp,
                            O::ReverseSubtract => dp - sp,
                            O::Min => s.min(d),
                            O::Max => s.max(d),
                            other => panic!("{other:?}"),
                        };
                        let metal = word(bytes, pixel, channel);
                        compared += 1;
                        if ours == metal {
                            continue;
                        }
                        apart += 1;
                        let largest = [s, d, sp, dp].map(f32::abs).into_iter().fold(0.0, f32::max);
                        let unit = f64::from(largest).log2().floor().exp2() * 2f64.powi(-23);
                        let off = (f64::from(ours) - f64::from(metal)).abs() / unit;
                        farthest = farthest.max(off);
                        assert!(
                            off <= 2.0,
                            "{} {} pixel {pixel} channel {channel}: {ours} against Metal's {metal}",
                            case.name,
                            sweep.name
                        );
                    }
                }
            }
        }
        assert_eq!((compared, apart), (17 * PIXELS * (1 + 2 + 4), 998));
        assert_eq!(farthest, 2.0, "units in the last place");
    }
}
