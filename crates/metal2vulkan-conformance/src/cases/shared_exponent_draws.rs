//! The `RGB9E5Float` word Metal stores for a fragment function's color output: a `half4` that
//! converts a `float4` the function holds, a `half4` the function loads, and a `float4`.
//!
//! Metal's word for a `float` channel truncates each mantissa under the largest channel's exponent
//! (the rule of its kernel writes, `shared_exponent_storage`). Its word for a `half` output is
//! the question here: whether the mantissas are rounded, and from which value, the `half` the
//! function returns or the `float` that `half` was converted from. A device that renders the format
//! only through an `R32_UINT` view of its words (`metal::format::WordAttachment::Rgb9e5`) has the
//! fragment function encode the word itself, so the rule is the translator's to state.
//!
//! Each case draws Metal's fullscreen triangle into a 256 by 256 `RGB9E5Float` target cleared to
//! zero, each pixel's fragment returning the value of buffer 0 at its index `y * 256 + x`, and
//! reads every word back. The fixtures are `half_word_outputs/half_word_outputs`, compiled with the
//! compiler's default fast math, and `half_word_outputs/half_word_outputs_safe`, the same functions
//! without it:
//!
//! - `shared-exponent-draw-converted` (and `-safe`): a `float4` a pixel, returned as the `half4`
//!   it converts to (AIR's `air.convert` of `float` to `half` feeding the return), from
//!   [`converted_values`];
//! - `shared-exponent-draw-loaded` (and `-safe`): a `half4` a pixel, returned as it is, every one
//!   of the 65,536 bit patterns in red ([`super::shared_exponent_storage::halves`]);
//! - `shared-exponent-draw-float`: [`converted_values`] returned as `float4`s, the control.
//!
//! **What a case declares**: the notices its structure makes certain, at the notices site alone
//! (`DRAW_NOTICES`, `FAST_HALF_NOTICES`); every word still compares with Metal's. On a device
//! that renders the format itself the `half` output's word is the device's conversion of the
//! `half` widened to `float`, its mantissas truncated (`device-color-conversion`, a native note the
//! suite declares for every case), where Metal rounds them half up: `known-gaps-rt.tsv` holds those
//! words' rows per venue, whose answers the tests here derive from the recordings.
//!
//! **One case a target**: a target's words are 256 KiB, and two in one recording would pass the
//! recording ceiling (as the storage family's `half` sweeps). The `half` sweep is exhaustive over a
//! complete small space; the `float` sweep is [`converted_values`]'s generator, whose values sit
//! where the rules part: a word's mantissa ties under each shared exponent, each with the offsets at
//! which the `half` of the value rounds onto, past or short of the tie.
//!
//! Nothing here can fault a GPU: one triangle a case into one target, no loop.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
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

/// The target's side in texels, and the row the fragment functions index by.
pub const SIDE: u32 = 256;

/// The texels a target holds.
pub const TEXELS: usize = (SIDE * SIDE) as usize;

/// Bytes one row of the target takes: one 32-bit word a texel.
const ROW_PITCH: u32 = SIDE * 4;

/// The target's format.
const FORMAT: PixelFormat = PixelFormat::RGB9E5Float;

/// The one colour attachment every pipeline writes.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// What buffer 0 holds for a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Values {
    /// [`converted_values`]: four `float`s a pixel.
    Floats,
    /// [`super::shared_exponent_storage::halves`]: four `half`s a pixel.
    Halves,
}

/// One case of the family.
#[derive(Clone, Copy, Debug)]
pub struct SharedExponentDraw {
    name: &'static str,
    fixture: &'static str,
    vertex: &'static str,
    fragment: &'static str,
    values: Values,
    notices: &'static [Degradation],
}

/// The fixture compiled with the compiler's default fast math.
const FAST: &str = "half_word_outputs/half_word_outputs";

/// The same functions without fast math.
const SAFE: &str = "half_word_outputs/half_word_outputs_safe";

/// The notices a draw of a `float` output, or of a `half` output of the fixture without fast
/// math, announces on every venue that makes the target: `shared-exponent-kept`, the static note of
/// every single-sampled render pipeline that draws into an `RGB9E5Float` attachment
/// (`PrecisionNote::SharedExponentKept`).
const DRAW_NOTICES: &[Degradation] = &[Degradation::SharedExponentKept];

/// The notices a draw of a `half` output of the fast-math fixture announces: [`DRAW_NOTICES`] and
/// `half-output-fast-math-blend`, the note of a `half` output of a module compiled with fast math
/// into an attachment that stores a channel (`PrecisionNote::HalfOutputFastMathBlend`). A device
/// that renders the format through its word stores Metal's word of such an output and records
/// no such note (`metal::format::WordAttachment`), so there the declaration fires on no run, which
/// the report counts and never fails.
const FAST_HALF_NOTICES: &[Degradation] = &[
    Degradation::SharedExponentKept,
    Degradation::HalfOutputFastMathBlend,
];

/// Every case of the family.
pub fn all() -> Vec<SharedExponentDraw> {
    let case = |name, fixture, vertex, fragment, values, notices| SharedExponentDraw {
        name,
        fixture,
        vertex,
        fragment,
        values,
        notices,
    };
    vec![
        case(
            "shared-exponent-draw-converted",
            FAST,
            "hwo_vertex",
            "hwo_converted",
            Values::Floats,
            FAST_HALF_NOTICES,
        ),
        case(
            "shared-exponent-draw-loaded",
            FAST,
            "hwo_vertex",
            "hwo_loaded",
            Values::Halves,
            FAST_HALF_NOTICES,
        ),
        case(
            "shared-exponent-draw-float",
            FAST,
            "hwo_vertex",
            "hwo_float",
            Values::Floats,
            DRAW_NOTICES,
        ),
        case(
            "shared-exponent-draw-converted-safe",
            SAFE,
            "hws_vertex",
            "hws_converted",
            Values::Floats,
            DRAW_NOTICES,
        ),
        case(
            "shared-exponent-draw-loaded-safe",
            SAFE,
            "hws_vertex",
            "hws_loaded",
            Values::Halves,
            DRAW_NOTICES,
        ),
    ]
}

/// The `half` spacing at positive `v`: `2^(floor(log2 v) - 10)`, and `2^-24` below `half`'s
/// smallest normal.
fn half_step(v: f32) -> f32 {
    let exponent = ((v.to_bits() >> 23) & 0xff) as i32 - 127;
    2f32.powi((exponent - 10).max(-24))
}

/// A value at or beside the tie `t` of a word's mantissas, `step` being the `half` spacing there:
/// the tie itself, the `half`'s own tie below it (which `half` rounds to the even neighbour), the
/// `float`s either side of that, a quarter step below, and the `float`s either side of the tie
/// (below a zero, the zero).
fn near_tie(t: f32, step: f32, pick: u64) -> f32 {
    let below = t - step / 2.0;
    match pick % 8 {
        0 => t,
        1 => below,
        2 => f32::from_bits(below.to_bits() + 1),
        3 => f32::from_bits(below.to_bits().saturating_sub(1)),
        4 => t - step / 4.0,
        5 => f32::from_bits(t.to_bits().saturating_sub(1)),
        6 => f32::from_bits(t.to_bits() + 1),
        _ => t + step / 2.0,
    }
}

/// The `float4`s the converted and `float` cases write, one a pixel in row order, alpha 1. Four
/// shapes in turn, from one generator:
///
/// - a spread: a magnitude `2^e` times a mantissa, `e` in `[-27, 14]`, with two smaller channels
///   (green negative one time in sixteen);
/// - the largest channel beside a tie of its mantissa under a shared exponent of 2 to 31 (a
///   mantissa of 256 to 511, plus one half), the other two beside ties under the same exponent;
/// - every channel beside a tie of mantissas 0 to 510 under the shared exponent 0, where the
///   word's step is `half`'s smallest, `2^-24` (every value below `2^-15`);
/// - the largest channel beside the tie at 511.5, whose rounding up carries into the exponent.
pub fn converted_values() -> Vec<[f32; 4]> {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let mut out = Vec::with_capacity(TEXELS);
    while out.len() < TEXELS {
        let shape = out.len() % 4;
        let texel = match shape {
            0 => {
                // At most `2^15` times a mantissa below 2: every value a finite `half`.
                let exponent = (next() % 42) as i32 - 27;
                let big = 2f32.powi(exponent) * (1.0 + (next() % 4096) as f32 / 4096.0);
                let fraction = |random: u64| (random % 65536) as f32 / 65536.0;
                let green = big * fraction(next());
                let green = if next() % 16 == 0 { -green } else { green };
                [big, green, big * fraction(next()) * fraction(next()), 1.0]
            }
            1 | 3 => {
                // The shared exponent `e` and its mantissa step `2^(e - 24)`.
                let e = 2 + (next() % 30) as i32;
                let unit = 2f32.powi(e - 24);
                let k = if shape == 3 { 511 } else { 256 + next() % 256 };
                let t = (k as f32 + 0.5) * unit;
                let red = near_tie(t, half_step(t), next());
                let smaller = |k: u64, pick: u64| {
                    let t = (k as f32 + 0.5) * unit;
                    near_tie(t, half_step(t), pick)
                };
                let green = smaller(next() % 256, next());
                let blue = smaller(next() % 256, next());
                [red, green, blue, 1.0]
            }
            _ => {
                let unit = 2f32.powi(-24);
                let tie = |k: u64, pick: u64| near_tie((k as f32 + 0.5) * unit, unit, pick);
                let red = tie(next() % 511, next());
                let green = tie(next() % 511, next());
                [red, green, tie(next() % 511, next()), 1.0]
            }
        };
        out.push(texel);
    }
    out
}

/// The target every case draws into: private, since the blit reads it back.
fn target_spec() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE, SIDE])
}

/// The layout the target's words are read under: one row of the layout a row of texels, one
/// unsigned word a texel, so a diff names the pixel and prints the word.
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
        element: Element::U32,
        row_offset: 0,
        row_elements: SIDE,
        row_pitch: ROW_PITCH,
        rows: SIDE,
        image_pitch: SIDE * ROW_PITCH,
        images: 1,
        // One word a texel covers every byte of a row.
        gaps: Gaps::Ignored,
    }
}

impl SharedExponentDraw {
    /// The fixture under the vertex function's entry.
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: self.vertex,
        }
    }

    /// The case's pipeline: the fullscreen triangle and the case's fragment function.
    fn pipeline_spec(&self) -> RenderPipelineSpec<'static> {
        RenderPipelineSpec::of(
            StageFunction::named(self.vertex),
            Some(StageFunction::named(self.fragment)),
            &COLORS,
        )
    }

    /// Buffer 0's bytes.
    pub fn buffer_bytes(&self) -> Vec<u8> {
        match self.values {
            Values::Floats => converted_values()
                .iter()
                .flatten()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect(),
            Values::Halves => super::shared_exponent_storage::halves()
                .iter()
                .flatten()
                .flat_map(|bits| bits.to_le_bytes())
                .collect(),
        }
    }
}

impl Case for SharedExponentDraw {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every word compares with Metal's.
        self.notices
            .iter()
            .map(|kind| crate::replay::notice_allowance(kind.code()))
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = self.fixture();
        [RUNTIME_TEXT, METAL_TEXT]
            .into_iter()
            .map(|extension| {
                Ok(ShaderRef {
                    fixture: format!("{}{extension}", fixture.name),
                    entry: format!("{}+{}", self.vertex, self.fragment),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.fixture();
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("render-pipeline", &self.pipeline_spec().words()),
            Input::bytes("target", &target_spec().words()),
            Input::bytes("buffer:0", &self.buffer_bytes()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = self.fixture().loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "render-pipeline",
            side.render_pipeline(library, &self.pipeline_spec()),
        )?;
        let target = made(sites, "target", side.target(&target_spec()))?;
        let values = made(sites, "buffer:0", side.buffer(&self.buffer_bytes()))?;
        let words = TEXELS * 4;
        let read_back = made(sites, "buffer:read-back", side.zeroed_buffer(words))?;
        let work = vec![
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::FragmentBuffer {
                        buffer: values,
                        offset: 0,
                        index: 0,
                    },
                    RenderStep::triangle(),
                ]),
            ),
            RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: 0,
                row_pitch: ROW_PITCH,
                size: [SIDE, SIDE],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        // A piece we refused leaves no words: the refusal is the site's answer.
        if let Some(failure) = outcome.refused.iter().flatten().next() {
            sites.push(Node::leaf("words", Observed::value(failure.recorded())));
            return Err(Abort {
                at: "words".to_owned(),
                failure: failure.clone(),
            });
        }
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, words),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf("words", Observed::bytes(bytes, layout())));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! The cross-check: the words Metal's draws stored, as the recordings hold them, against the
    //! rules the translator states for them (`metal::format::word`). The rules are the claim under
    //! test: a word that disagrees means Apple's store moved or the rule was never Metal's.

    use super::*;
    use crate::recording::Recording;
    use crate::transcript::Transcript;

    /// The one outcome of `name`'s recorded Metal answer.
    fn only_outcome(name: &str) -> Transcript {
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = recording
            .answers
            .first()
            .unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        answer.outcomes[0].transcript.clone()
    }

    /// The words the case `name` read back.
    fn words(name: &str) -> Vec<u32> {
        let transcript = only_outcome(name);
        let node = transcript
            .root
            .child("words")
            .unwrap_or_else(|| panic!("{name}: no words"));
        let Value::Bytes(bytes) = &node.observed.value else {
            panic!("{name}: the words hold no bytes");
        };
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().copied().map(u32::from_le_bytes).collect()
    }

    /// The `RGB9E5Float` word of `rgb`, each channel clamped to `[0, 65408]` (a NaN, a negative
    /// value and `-0` 0), the exponent `max(floor(log2 m), -16) + 16` of the largest `m`, each
    /// mantissa the channel times `2^(24 - e)`: truncated, or where `rounded`, plus one half and
    /// truncated, the exponent raised by one where the largest's mantissa reaches 512.
    fn word(rgb: [f32; 3], rounded: bool) -> u32 {
        let clamped = rgb.map(|x| match x.is_nan() || x.is_sign_negative() {
            true => 0.0,
            false => f64::from(x.min(65408.0)),
        });
        let largest = clamped.iter().copied().fold(0.0, f64::max);
        let e = ((largest as f32).to_bits() >> 23).max(111) - 111;
        let half = if rounded { 0.5 } else { 0.0 };
        let mantissa = |x: f64, e: u32| (x * 2f64.powi(24 - e as i32) + half).floor() as u32;
        let e = e + u32::from(rounded && mantissa(largest, e) >= 512);
        clamped
            .iter()
            .enumerate()
            .map(|(c, &x)| mantissa(x, e).min(511) << (9 * c))
            .fold(e << 27, |w, m| w | m)
    }

    /// `x` rounded to `half`, ties to even, as an `f32` (an infinity past `half`'s range).
    fn half_of(x: f32) -> f32 {
        if !x.is_finite() || x == 0.0 {
            return x;
        }
        let a = f64::from(x.abs());
        let e = (((x.abs().to_bits() >> 23) & 0xff) as i32 - 127).max(-14);
        let step = 2f64.powi(e - 10);
        let r = (a / step).round_ties_even() * step;
        let r = if r > 65504.0 { f64::INFINITY } else { r };
        (r as f32).copysign(x)
    }

    /// The draws of a `half` converted from a `float` store, with fast math and without it, the
    /// word of the `float` with its mantissas rounded half up: every one of 65,536. The word of the
    /// `half` the `float` converts to differs at 29,601 of them, so the recording tells the two
    /// apart; a truncated word differs at more.
    #[test]
    fn a_converted_half_outputs_word_rounds_the_float_it_converts() {
        let values = converted_values();
        for name in [
            "shared-exponent-draw-converted",
            "shared-exponent-draw-converted-safe",
        ] {
            let metal = words(name);
            assert_eq!(metal.len(), TEXELS, "{name}");
            let mut of_the_half = 0;
            for (at, (texel, &stored)) in values.iter().zip(&metal).enumerate() {
                let rgb = [texel[0], texel[1], texel[2]];
                assert_eq!(stored, word(rgb, true), "{name}: texel {at}: {rgb:?}");
                if word(rgb.map(half_of), true) != stored {
                    of_the_half += 1;
                }
            }
            assert_eq!(of_the_half, 29_601, "{name}");
        }
    }

    /// The draws of a `half` the function loads store its word with the mantissas rounded half
    /// up, with fast math and without it, at every one of the 65,536 bit patterns; the draws of a
    /// `float` store its word truncated.
    #[test]
    fn a_loaded_half_rounds_and_a_float_truncates() {
        let halves = super::super::shared_exponent_storage::halves();
        for name in [
            "shared-exponent-draw-loaded",
            "shared-exponent-draw-loaded-safe",
        ] {
            let metal = words(name);
            for (at, (h, &stored)) in halves.iter().zip(&metal).enumerate() {
                let rgb =
                    [0, 1, 2].map(|c| super::super::shared_exponent_storage::half_value(h[c]));
                assert_eq!(stored, word(rgb, true), "{name}: texel {at}: {h:?}");
            }
        }
        let metal = words("shared-exponent-draw-float");
        for (at, (texel, &stored)) in converted_values().iter().zip(&metal).enumerate() {
            let rgb = [texel[0], texel[1], texel[2]];
            assert_eq!(stored, word(rgb, false), "float: texel {at}: {rgb:?}");
        }
    }

    /// The rows `known-gaps-rt.tsv` holds for the words of a device that renders the format
    /// itself, held to the recordings: such a device is handed a `half` output widened to `float`
    /// and stores its word truncated, Metal's rule for a `float`, where Metal rounds a `half`
    /// output's mantissas half up. The truncated word of the `half` (for a converted output, of
    /// the `float` rounded to `half`, ties to even) differs from Metal's recorded word at 36,884 of
    /// 65,536 converted outputs and 31,621 loaded ones, and that count and the largest difference
    /// are each native venue's row; a `float` output stores Metal's word, and has none. Each word
    /// apart is below Metal's as an unsigned integer, as is its largest channel's value; another
    /// channel's value lies above Metal's only in a word whose exponent Metal raised, by one
    /// mantissa step of the truncated word's exponent (docs/API.md, `device-color-conversion`):
    /// 5,956 converted words and 103 loaded ones apart in the exponent, a channel above Metal's in
    /// 2 and none of them.
    #[test]
    fn a_native_targets_rows_are_the_truncated_half_words_difference() {
        use crate::known_gaps::Expects;
        let venues = ["780M", "Apple M3 Max", "RX 7900 XTX"];
        let ledger = crate::known_gaps::ledger().expect("the ledger");
        let converted: Vec<u32> = (converted_values().iter())
            .map(|t| word([t[0], t[1], t[2]].map(half_of), false))
            .collect();
        let loaded: Vec<u32> = (super::super::shared_exponent_storage::halves().iter())
            .map(|h| {
                let rgb =
                    [0, 1, 2].map(|c| super::super::shared_exponent_storage::half_value(h[c]));
                word(rgb, false)
            })
            .collect();
        // A channel's value in a word: its mantissa under the word's exponent.
        let value =
            |w: u32, c: u32| f64::from((w >> (9 * c)) & 511) * 2f64.powi((w >> 27) as i32 - 24);
        for (name, truncated, apart, raised_above) in [
            (
                "shared-exponent-draw-converted",
                &converted,
                36_884,
                (5_956, 2),
            ),
            (
                "shared-exponent-draw-converted-safe",
                &converted,
                36_884,
                (5_956, 2),
            ),
            ("shared-exponent-draw-loaded", &loaded, 31_621, (103, 0)),
            (
                "shared-exponent-draw-loaded-safe",
                &loaded,
                31_621,
                (103, 0),
            ),
            ("shared-exponent-draw-float", &Vec::new(), 0, (0, 0)),
        ] {
            let rows: Vec<_> = (ledger.iter())
                .filter(|row| row.case == name && row.site == "case/words")
                .collect();
            if apart == 0 {
                assert!(rows.is_empty(), "{name}: a words row");
                continue;
            }
            let differences: Vec<u32> = (words(name).iter().zip(truncated))
                .filter(|(metal, ours)| metal != ours)
                .map(|(metal, ours)| metal.abs_diff(*ours))
                .collect();
            assert_eq!(differences.len(), apart, "{name}");
            let (mut raised, mut above) = (0, 0);
            for (&metal, &ours) in words(name).iter().zip(truncated) {
                if metal == ours {
                    continue;
                }
                assert!(ours < metal, "{name}: {ours:#x} above Metal's {metal:#x}");
                let largest = (0..3)
                    .max_by(|&a, &b| value(metal, a).total_cmp(&value(metal, b)))
                    .expect("a channel");
                assert!(
                    value(ours, largest) <= value(metal, largest),
                    "{name}: {ours:#x}'s largest channel above Metal's {metal:#x}"
                );
                raised += u32::from(metal >> 27 != ours >> 27);
                if (0..3).any(|c| value(ours, c) > value(metal, c)) {
                    assert_eq!(
                        metal >> 27,
                        (ours >> 27) + 1,
                        "{name}: {ours:#x}, {metal:#x}"
                    );
                    // One mantissa step of the truncated word's exponent.
                    let step = 2f64.powi((ours >> 27) as i32 - 24);
                    for c in 0..3 {
                        assert!(
                            value(ours, c) <= value(metal, c) + step,
                            "{name}: {ours:#x}'s channel {c}, {metal:#x}"
                        );
                    }
                    above += 1;
                }
            }
            assert_eq!((raised, above), raised_above, "{name}");
            let largest = differences.iter().max().copied().unwrap_or(0);
            let answer = format!("{apart} elements differ (U32), the largest difference {largest}");
            let mut at: Vec<&str> = rows.iter().map(|row| row.venue.as_str()).collect();
            at.sort_unstable();
            assert_eq!(at, venues, "{name}");
            for row in rows {
                assert_eq!(row.expects, Expects::Divergent, "{name} on {}", row.venue);
                assert_eq!(row.answer, answer, "{name} on {}", row.venue);
            }
        }
    }

    /// Every case declares the notices its structure makes certain, at the notices site alone:
    /// `shared-exponent-kept` (its pipeline draws into an `RGB9E5Float` attachment), and
    /// `half-output-fast-math-blend` where its fragment function returns a `half4` from a module
    /// compiled with fast math.
    #[test]
    fn every_case_declares_its_structural_notices_at_the_notices_site_alone() {
        use crate::allowance::Justification;
        for case in all() {
            let text = case.fixture().text(RUNTIME_TEXT).expect("fixture");
            let fast = text.contains("air.compile.fast_math_enable");
            let half = text.contains(&format!("define <4 x half> @{}(", case.fragment));
            let mut wanted = vec![Degradation::SharedExponentKept.code()];
            if fast && half {
                wanted.push(Degradation::HalfOutputFastMathBlend.code());
            }
            let codes: Vec<String> = (case.allowances().iter())
                .map(|allowance| {
                    assert_eq!(
                        allowance.path,
                        format!("case/{}/*", crate::replay::NOTICES_SITE),
                        "{}",
                        case.name
                    );
                    match &allowance.justified_by {
                        Justification::Degradation(code) => code.clone(),
                        other => panic!("{}: {other:?}", case.name),
                    }
                })
                .collect();
            assert_eq!(codes, wanted, "{}", case.name);
        }
    }

    /// Every case's functions are entries of its fixture's text, and the buffer holds one value a
    /// pixel.
    #[test]
    fn every_case_names_its_fixtures_functions_and_fills_its_target() {
        for case in all() {
            let text = case.fixture().text(RUNTIME_TEXT).expect("fixture");
            for entry in [case.vertex, case.fragment] {
                assert!(
                    text.contains(&format!("@{entry}(")),
                    "{}: {entry}",
                    case.name
                );
            }
            let per_pixel = match case.values {
                Values::Floats => 16,
                Values::Halves => 8,
            };
            assert_eq!(
                case.buffer_bytes().len(),
                TEXELS * per_pixel,
                "{}",
                case.name
            );
        }
    }

    /// The generator's values are finite, and every shape lands where its doc says: the tie
    /// shapes' largest channel under its exponent, the low shape under exponent 0.
    #[test]
    fn the_converted_values_sit_where_their_shapes_say() {
        let values = converted_values();
        assert_eq!(values.len(), TEXELS);
        for (at, texel) in values.iter().enumerate() {
            assert!(texel.iter().all(|v| v.is_finite()), "{at}: {texel:?}");
            if at % 4 == 2 {
                assert!(texel[..3].iter().all(|&v| v < 2f32.powi(-15)), "{at}");
            }
        }
    }
}
