//! A float rounded to the code Metal stores in a color channel (`color_write::round`), on the
//! interpreter, against the rules probes measured on an Apple M3 Max and an M4.
//!
//! Each case writes one value to every lane of a four-lane output whose lanes take different
//! rules, so every rule runs beside the others. The reference is the value each rule writes: the
//! small float Metal stores, widened, or the value as computed. A unorm channel is the device's
//! conversion's, which `round` does not take.

use super::*;
use crate::lower::arith::color_write;
use crate::pipeline::lower_inputs::ChannelWrite;

/// Metal's code of `x` in a float channel of a five-bit exponent (bias 15) and `man` fraction
/// bits (a sign bit above where `signed`): rounded toward zero, a finite value past the largest
/// to the largest, an infinity kept, a NaN the quiet NaN, a negative value 0 where unsigned.
/// Computed in `f64` on the value's grid, apart from the emission's bit operations.
fn small_float_code(x: f32, man: u32, signed: bool) -> u32 {
    let infinity = 0x1F << man;
    if x.is_nan() {
        return infinity | (1 << (man - 1));
    }
    if x.is_sign_negative() && !signed {
        return 0;
    }
    let sign = if x.is_sign_negative() {
        1 << (man + 5)
    } else {
        0
    };
    let a = f64::from(x.abs());
    if a.is_infinite() {
        return sign | infinity;
    }
    if a >= (2.0 - 2f64.powi(-(man as i32))) * 32768.0 {
        return sign | (infinity - 1);
    }
    let man = man as i32;
    if a < 2f64.powi(-14) {
        return sign | (a / 2f64.powi(-14 - man)).floor() as u32;
    }
    let e = ((x.abs().to_bits() >> 23) & 0xFF) as i32 - 127;
    let k = (a / 2f64.powi(e - man)).floor() as u32;
    sign | (((e + 15) as u32) << man) | (k - (1 << man))
}

/// Metal's code of `x` in such a float channel rounded to nearest even (a render state's
/// half-float channel under `textureWriteRoundingMode` 2): [`small_float_code`] of `x` rounded to
/// nearest with ties to even on its grid, computed in `f64`, a finite value whose rounding reaches
/// 2^16 infinity.
fn small_float_nearest_code(x: f32, man: u32, signed: bool) -> u32 {
    if x.is_nan() || x.is_infinite() || (x.is_sign_negative() && !signed) {
        return small_float_code(x, man, signed);
    }
    let a = f64::from(x.abs());
    let e = if a < 2f64.powi(-14) {
        -14
    } else {
        ((x.abs().to_bits() >> 23) & 0xFF) as i32 - 127
    };
    let q = 2f64.powi(e - man as i32);
    let r = (a / q).round_ties_even() * q;
    let r = if r >= 65536.0 { f64::INFINITY } else { r };
    let v = (if x.is_sign_negative() { -r } else { r }) as f32;
    small_float_code(v, man, signed)
}

/// The value of code `c` of a float channel as [`small_float_code`] describes it (not a NaN).
fn small_float_value(c: u32, man: u32, signed: bool) -> f64 {
    let negative = signed && (c >> (man + 5)) & 1 == 1;
    let e = (c >> man) & 0x1F;
    let f = f64::from(c & ((1 << man) - 1));
    let man = man as i32;
    let a = match e {
        0 => f * 2f64.powi(-14 - man),
        0x1F => f64::INFINITY,
        _ => (1.0 + f * 2f64.powi(-man)) * 2f64.powi(e as i32 - 15),
    };
    if negative {
        -a
    } else {
        a
    }
}

/// The value `rule` writes for `x`, as `f32` bits.
fn written(rule: Option<ChannelWrite>, x: f32) -> u64 {
    let bits = match rule {
        None | Some(ChannelWrite::Device | ChannelWrite::BlendedNearestEven { .. }) => x.to_bits(),
        Some(ChannelWrite::HalfTowardZero) => {
            return written(Some(crate::pipeline::color_writes::HALF), x);
        }
        Some(
            rule @ (ChannelWrite::FloatTowardZero { mantissa, signed }
            | ChannelWrite::FloatNearestEven { mantissa, signed }),
        ) => {
            let man = u32::from(mantissa);
            let c = match rule {
                ChannelWrite::FloatNearestEven { .. } => small_float_nearest_code(x, man, signed),
                _ => small_float_code(x, man, signed),
            };
            if (c >> man) & 0x1F == 0x1F && c & ((1 << man) - 1) != 0 {
                0x7FC0_0000
            } else {
                (small_float_value(c, man, signed) as f32).to_bits()
            }
        }
        Some(rule) => unreachable!("no reference of {rule:?}: `round` takes none"),
    };
    u64::from(bits)
}

/// The values beside each code and each tie of a channel of maximum `m` (every `step`-th),
/// `n` `f32` steps either side, over `[0, 1]`.
fn around_codes(m: u32, step: usize, n: u32) -> Vec<f32> {
    let mut out = Vec::new();
    for k in (0..=m).step_by(step) {
        for c in [k as f64, k as f64 + 0.5] {
            let x = (c / f64::from(m)) as f32;
            for d in 0..=n {
                out.push(f32::from_bits(x.to_bits().wrapping_add(d)));
                out.push(f32::from_bits(x.to_bits().wrapping_sub(d)));
            }
        }
    }
    out
}

fn specials() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.0,
        -2.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-10,
        -1e-10,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xFFC0_0000),
        f32::from_bits(0x7F80_0001),
        65504.0,
        65519.0,
        65520.0,
        -65520.0,
        1e10,
        -1e10,
    ]
}

/// The half grid: every 7th finite half and the ties beside it, one `f32` step either side,
/// of either sign.
fn half_values() -> Vec<f32> {
    let mut out = Vec::new();
    for h in (0u16..0x7C00)
        .step_by(7)
        .chain([0x03FF, 0x0400, 0x7BFE, 0x7BFF])
    {
        let a = f16_to_f64(h);
        let b = if h == 0x7BFF {
            65536.0
        } else {
            f16_to_f64(h + 1)
        };
        let t = ((a + b) / 2.0) as f32;
        for v in [
            a as f32,
            t,
            f32::from_bits(t.to_bits() + 1),
            f32::from_bits(t.to_bits() - 1),
        ] {
            out.extend([v, -v]);
        }
    }
    out
}

/// An unsigned float grid of `man` fraction bits: every finite code's value and the ties beside
/// it, one `f32` step either side, and their negations.
fn small_float_values(man: u32) -> Vec<f32> {
    let mut out = Vec::new();
    let largest = (0x1F << man) - 1;
    for c in 0..=largest {
        let a = small_float_value(c, man, false);
        let b = if c == largest {
            65536.0
        } else {
            small_float_value(c + 1, man, false)
        };
        let t = ((a + b) / 2.0) as f32;
        for v in [
            a as f32,
            t,
            f32::from_bits(t.to_bits() + 1),
            f32::from_bits(t.to_bits() - 1),
        ] {
            out.extend([v, -v]);
        }
    }
    out
}

fn run_rules(what: &str, rules: [Option<ChannelWrite>; 4], values: &[f32]) {
    let f = vec(float(32), 4);
    let cases: Vec<Case> = values
        .iter()
        .map(|x| vec![vec![u64::from(x.to_bits()); 4]])
        .collect();
    check_accept(
        what,
        &[f],
        f,
        &|fb, x| color_write::round(fb, f, x[0], &rules),
        &cases,
        &|c| {
            let x = f32::from_bits(c[0][0] as u32);
            Some(rules.iter().map(|r| written(*r, x)).collect())
        },
        &|g, w| g == w,
    );
}

/// A render state's half-float channel under `textureWriteRoundingMode` 2 rounds to nearest even
/// (`color_writes::HALF_NEAREST`): the consumer's spot values on an M3 Max and our probe's
/// on an M4 (1 + 3 * 2^-12 to `0x3C01`, the tie 1 + 3 * 2^-11 to `0x3C02`, 65519 to `0x7BFF`, from
/// 65520 infinity), and on the interpreter every 7th half and the ties beside it, the unsigned
/// 11- and 10-bit grids under the same rule, and the specials: each lane of an output beside
/// lanes of the other rules, and every lane of a vector by one rule's instructions on the whole
/// vector (`color_write::small_float`, a storage write's), both rules.
#[test]
fn nearest_even_halves_round_to_mode_twos_codes() {
    let code = |x: f32| small_float_nearest_code(x, 10, true);
    assert_eq!(code(1.0 + 3.0 * 2f32.powi(-12)), 0x3C01);
    assert_eq!(code(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    assert_eq!(code(65519.0), 0x7BFF);
    assert_eq!(code(65520.0), 0x7C00);
    assert_eq!(code(-65520.0), 0xFC00);
    assert_eq!(code(f32::NAN), 0x7E00);
    let mut values = half_values();
    values.extend(small_float_values(6));
    values.extend(small_float_values(5));
    values.extend(specials());
    let nearest = |mantissa, signed| Some(ChannelWrite::FloatNearestEven { mantissa, signed });
    run_rules(
        "nearest-even half, half, 11-bit, 10-bit",
        [
            Some(crate::pipeline::color_writes::HALF_NEAREST),
            nearest(10, true),
            nearest(6, false),
            nearest(5, false),
        ],
        &values,
    );
    let f = vec(float(32), 4);
    for rule in [
        crate::pipeline::color_writes::HALF_NEAREST,
        crate::pipeline::color_writes::HALF,
        ChannelWrite::FloatNearestEven {
            mantissa: 6,
            signed: false,
        },
    ] {
        let cases: Vec<Case> = values
            .iter()
            .map(|x| vec![vec![u64::from(x.to_bits()); 4]])
            .collect();
        check_accept(
            &format!("{rule:?} on the whole vector"),
            &[f],
            f,
            &|fb, x| color_write::small_float(fb, f, x[0], rule),
            &cases,
            &|c| Some(vec![written(Some(rule), f32::from_bits(c[0][0] as u32)); 4]),
            &|g, w| g == w,
        );
    }
}

/// A two-plane YCbCr attachment a pass renders takes its red, green and blue rounded to the
/// nearest-even half, or of 10-bit codes to the half toward zero, and its alpha as computed
/// (`metal::format::write_conversion`), on the interpreter: every 7th half and the ties beside it,
/// every 8-bit code's value and the value halfway between two codes with an `f32` step either side,
/// and the specials.
#[test]
fn ycbcr_attachments_round_red_green_and_blue_to_halves() {
    use crate::metal::format::{write_conversion, WriteConversion};
    use crate::metal::PixelFormat as P;
    let mut values = half_values();
    values.extend(around_codes(255, 1, 1));
    values.extend(specials());
    for (pf, half) in [
        (P::RGB84202P, crate::pipeline::color_writes::HALF_NEAREST),
        (P::YCBCR104442P, ChannelWrite::HalfTowardZero),
    ] {
        let half = Some(half);
        let rules = [half, half, half, None];
        let taken = write_conversion(pf);
        assert_eq!(taken, Some(WriteConversion::Rules(rules)), "{pf:?}");
        run_rules(&format!("{pf:?}"), rules, &values);
    }
}

/// A unorm channel is the device's conversion's: `round` takes no unorm rule (it is malformed
/// there), and a lane of `ChannelWrite::Device` beside a lane of no rule is written as computed.
#[test]
fn unorm_channels_are_the_device_s_to_convert() {
    let f = vec(float(32), 4);
    for bits in [8u8, 10, 16] {
        let rules = [Some(ChannelWrite::Unorm { bits }), None, None, None];
        let built = kernel_with(
            &[f],
            f,
            &|fb, x| color_write::round(fb, f, x[0], &rules),
            true,
            false,
        );
        assert!(
            built.is_err(),
            "a {bits}-bit unorm rule is rounded in the shader"
        );
    }
    let mut values = specials();
    values.extend(half_values().into_iter().step_by(9));
    run_rules(
        "device, none, device, none",
        [
            Some(ChannelWrite::Device),
            None,
            Some(ChannelWrite::Device),
            None,
        ],
        &values,
    );
}

/// `RG11B10Float`'s unsigned 11- and 10-bit floats, beside a half.
#[test]
fn packed_float_channels_round_toward_zero() {
    let mut values = small_float_values(6);
    values.extend(small_float_values(5));
    values.extend(half_values());
    values.extend(specials());
    let f = |mantissa, signed| Some(ChannelWrite::FloatTowardZero { mantissa, signed });
    run_rules(
        "float11, float11, float10, half",
        [f(6, false), f(6, false), f(5, false), f(10, true)],
        &values,
    );
}

/// The reference rounding agrees with the half one Metal's probes gave (`0x7E00` for NaN,
/// `0x7BFF` past 65504) and with `RG11B10Float`'s spot answers.
#[test]
fn small_float_codes_give_metals_spot_answers() {
    assert_eq!(small_float_code(f32::NAN, 10, true), 0x7E00);
    assert_eq!(small_float_code(65520.0, 10, true), 0x7BFF);
    assert_eq!(small_float_code(-1.0, 10, true), 0xBC00);
    assert_eq!(small_float_code(8.940_697e-8, 10, true), 1);
    assert_eq!(small_float_code(f32::NAN, 6, false), 0x7E0);
    assert_eq!(small_float_code(f32::NAN, 5, false), 0x3F0);
    assert_eq!(small_float_code(f32::NEG_INFINITY, 6, false), 0);
    assert_eq!(small_float_code(-1.0, 5, false), 0);
    assert_eq!(small_float_code(f32::INFINITY, 6, false), 0x7C0);
    assert_eq!(small_float_code(1e10, 6, false), 0x7BF);
    assert_eq!(small_float_code(1e10, 5, false), 0x3DF);
    assert_eq!(small_float_code(1.0, 6, false), 15 << 6);
    assert_eq!(small_float_code(1.0 + 1.0 / 64.0 - 1e-7, 6, false), 15 << 6);
    for h in (0u16..0x7C00).step_by(5) {
        let x = f16_to_f64(h) as f32;
        assert_eq!(small_float_code(x, 10, true), u32::from(h), "{h:#06x}");
        assert_eq!(
            small_float_code(-x, 10, true),
            u32::from(h | 0x8000),
            "-{h:#06x}"
        );
    }
}

/// A scalar output and a half output (held widened) round as their lanes do.
#[test]
fn scalar_and_half_outputs_round() {
    let values: Vec<f32> = half_values().into_iter().chain(specials()).collect();
    let s = float(32);
    let cases: Vec<Case> = values
        .iter()
        .map(|x| vec![vec![u64::from(x.to_bits())]])
        .collect();
    let nearest = Some(crate::pipeline::color_writes::HALF_NEAREST);
    let rules = [nearest, None, None, None];
    check_accept(
        "scalar nearest-even half",
        &[s],
        s,
        &|fb, x| color_write::round(fb, s, x[0], &rules),
        &cases,
        &|c| Some(vec![written(rules[0], f32::from_bits(c[0][0] as u32))]),
        &|g, w| g == w,
    );
    let h = vec(float(16), 2);
    let halves: Vec<u64> = (0u64..0x10000).step_by(3).collect();
    let cases: Vec<Case> = halves.iter().map(|b| vec![vec![*b, *b]]).collect();
    let toward = Some(ChannelWrite::FloatTowardZero {
        mantissa: 6,
        signed: false,
    });
    let rules = [nearest, toward, None, None];
    let out = vec(float(32), 2);
    check_accept(
        "half nearest-even half, 11-bit",
        &[h],
        out,
        &|fb, x| color_write::round(fb, h, x[0], &rules),
        &cases,
        &|c| {
            let x = f16_to_f64(c[0][0] as u16) as f32;
            Some(vec![written(rules[0], x), written(rules[1], x)])
        },
        &|g, w| (is_nan(out, g) && is_nan(out, w)) || g == w,
    );
}

/// A word attachment's encode (`stage_io::word_color::encode`) stores Metal's word for every
/// packed 16-bit layout: each lane rounded to `half`, then its code rounded to even
/// (`WordAttachment::output_word`, which the M3 Max's draws and clears matched on every texel),
/// over the values beside each code and tie of the 1-, 4-, 5- and 6-bit channels, the half grid
/// and the specials, each lane of a case a different value, and a three-lane output's alpha 1;
/// and `RGB9E5Float`'s word of a `float` output, its mantissas truncated, over those and values
/// across its range.
#[test]
fn word_attachments_store_metals_words() {
    use crate::metal::format::WordAttachment;
    use crate::metal::PixelFormat;
    let mut values = Vec::new();
    for m in [1, 15, 31, 63] {
        values.extend(around_codes(m, 1, 2));
    }
    values.extend(half_values().into_iter().step_by(5));
    values.extend(specials());
    // `RGB9E5Float`'s range: past its largest, its smallest step, and between.
    values.extend([
        70000.0,
        65408.0,
        65409.0,
        1e-7,
        2f32.powi(-24),
        3e-5,
        1000.3,
        2.5,
        0.375,
    ]);
    let n = values.len();
    let quad = |i: usize| [0, 1, 2, 3].map(|l| values[(i + l * 7919) % n]);
    for pf in [
        PixelFormat::B5G6R5Unorm,
        PixelFormat::A1BGR5Unorm,
        PixelFormat::ABGR4Unorm,
        PixelFormat::BGR5A1Unorm,
        PixelFormat::RGB9E5Float,
    ] {
        let word = WordAttachment::layout(pf).expect("a word layout");
        for lanes in [4u8, 3] {
            let f = vec(float(32), lanes);
            let cases: Vec<Case> = (0..n)
                .map(|i| {
                    let q = quad(i);
                    vec![q[..usize::from(lanes)]
                        .iter()
                        .map(|x| u64::from(x.to_bits()))
                        .collect()]
                })
                .collect();
            check_accept(
                &format!("{pf:?} word of {lanes} lanes"),
                &[f],
                int(32),
                &|fb, x| crate::lower::stage_io::word_color::encode(fb, word, (f, x[0])),
                &cases,
                &|c| {
                    let mut rgba = [0.0, 0.0, 0.0, 1.0];
                    for (out, b) in rgba.iter_mut().zip(&c[0]) {
                        *out = f32::from_bits(*b as u32);
                    }
                    word.output_word(rgba).map(|w| vec![u64::from(w)])
                },
                &|g, w| g == w,
            );
        }
    }
}

/// The `RGB9E5Float` word of `rgb` with each mantissa rounded half up, computed in `f64`: each
/// channel clamped to `[0, 65408]` (a NaN, a negative value and `-0` 0), the exponent
/// `max(floor(log2 m), -16) + 16` of the largest clamped channel `m`, raised by one where `m`'s
/// mantissa rounds to 512, and each mantissa the channel times `2^(24 - e)` plus one half, toward
/// zero.
fn rgb9e5_rounded_word(rgb: [f32; 3]) -> u32 {
    let clamped = rgb.map(|x| match x.is_nan() || x.is_sign_negative() {
        true => 0.0,
        false => f64::from(x.min(65408.0)),
    });
    let largest = clamped.iter().copied().fold(0.0, f64::max);
    let e = ((largest as f32).to_bits() >> 23).max(111) - 111;
    let mantissa = |x: f64, e: u32| (x * 2f64.powi(24 - e as i32) + 0.5).floor() as u32;
    let e = e + u32::from(mantissa(largest, e) >= 512);
    clamped
        .iter()
        .enumerate()
        .map(|(c, &x)| mantissa(x, e).min(511) << (9 * c))
        .fold(e << 27, |w, m| w | m)
}

/// `RGB9E5Float`'s word of a `half` output (`stage_io::word_color::encode`), its lanes the
/// `half`s held widened: each mantissa rounded half up from the lane's value, the exponent raised
/// where the largest reaches 512 ([`rgb9e5_rounded_word`]), Metal's store of a `half` the function
/// loads (the conformance cases `shared-exponent-draw-loaded` and `-safe`: every word of 65,536
/// draws on an Apple M3 Max under macOS 27.0.1). Every `half` in red, with two other `half`s
/// beside it, at four lanes and three.
#[test]
fn rgb9e5_words_of_half_outputs_round_half_up() {
    use crate::metal::format::WordAttachment;
    let lane = |r: u64, l: u64| match l {
        0 => r,
        1 => (r * 7 + 3) & 0xffff,
        2 => (r * 13 + 5) & 0xffff,
        _ => 0x3c00,
    };
    for lanes in [4u8, 3] {
        let h = vec(float(16), lanes);
        let cases: Vec<Case> = (0u64..0x10000)
            .map(|r| vec![(0..u64::from(lanes)).map(|l| lane(r, l)).collect()])
            .collect();
        check_accept(
            &format!("RGB9E5Float word of a half output of {lanes} lanes"),
            &[h],
            int(32),
            &|fb, x| {
                crate::lower::stage_io::word_color::encode(fb, WordAttachment::Rgb9e5, (h, x[0]))
            },
            &cases,
            &|c| {
                let rgb = [0, 1, 2].map(|l| f16_to_f64(c[0][l] as u16) as f32);
                Some(vec![u64::from(rgb9e5_rounded_word(rgb))])
            },
            &|g, w| g == w,
        );
    }
}

/// SplitMix64, the generator of the conformance crate's probe `texture_write_rounding_storage`.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = self.0;
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn r32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }
}

/// FNV-1a over `bytes`, from `h`.
fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// The 65,536 texels of the conformance crate's probe `texture_write_rounding_storage`, as it
/// builds them from SplitMix64 seeded 7: its list of 12,000 values (specials, the largest finite
/// values of the half and small floats and the values past them, every tie of a 10-, 9-, 8-, 6-
/// and 5-bit mantissa at exponents -26 to 16 with one `f32` step either side, and random values),
/// each in all four channels, then random texels whose green and blue are the red scaled by a
/// random factor in (0, 1].
fn probe_texels() -> Vec<[f32; 4]> {
    let mut r = SplitMix(7);
    let mut vals: Vec<f32> = Vec::new();
    let p = |e: i32| 2f64.powi(e);
    let specials = [
        0.0,
        -0.0,
        -1.0,
        -65504.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        65504.0,
        65505.0,
        65519.0,
        65519.99,
        65520.0,
        65521.0,
        65536.0,
        1e5,
        1e9,
        65024.0,
        65040.0,
        65055.99,
        65056.0,
        65057.0,
        64512.0,
        64528.0,
        64543.99,
        64544.0,
        64545.0,
        65408.0,
        65407.0,
        65409.0,
        65416.0,
        65424.0,
        65471.0,
        65472.0,
        65473.0,
        1e-10,
        1e-40,
        p(-24),
        p(-25),
        3.0 * p(-26),
        p(-20),
        p(-21),
        3.0 * p(-22),
        p(-24) * 1.5,
        p(-14),
        p(-15),
        p(-16),
        p(-17),
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
    ];
    vals.extend(specials.iter().map(|&v| v as f32));
    for mb in [10u32, 9, 8, 6, 5] {
        for e in -26..=16 {
            let top = 1u32 << mb;
            let mut ks = [0, 1, 2, 3, top - 2, top - 1, 0, 0];
            ks[6] = r.r32() % top;
            ks[7] = r.r32() % top;
            for k in ks {
                let t = ((1.0 + (f64::from(k) + 0.5) / f64::from(top)) * p(e)) as f32;
                vals.extend([
                    t,
                    f32::from_bits(t.to_bits() + 1),
                    f32::from_bits(t.to_bits() - 1),
                ]);
            }
        }
    }
    while vals.len() < 12_000 {
        let e = (r.r32() % 44) as i32 - 27;
        let mantissa = r.r32() & 0x7f_ffff;
        let v = (1.0 + f64::from(mantissa) / 8_388_608.0) * p(e);
        let negative = r.r32() % 16 == 0;
        let v = if negative { -v } else { v };
        vals.push(v as f32);
    }
    let n = vals.len() as u32;
    let unit = |r: &mut SplitMix| f64::from((r.r32() & 0xff_ffff) + 1) / 16_777_216.0;
    (0..65_536usize)
        .map(|i| match vals.get(i) {
            Some(&v) => [v; 4],
            None => {
                let red = vals[(r.r32() % n) as usize];
                let green = (f64::from(red) * unit(&mut r)) as f32;
                let blue = match r.r32() % 4 {
                    0 => vals[(r.r32() % n) as usize],
                    _ => (f64::from(red) * unit(&mut r)) as f32,
                };
                [red, green, blue, vals[(r.r32() % n) as usize]]
            }
        })
        .collect()
}

/// A storage texture's `RGB9E5Float` word (`texture::rgb9e5_word`) is Metal's at either
/// `textureWriteRoundingMode`, bit for bit: over the 65,536 texels of the conformance crate's
/// probe `texture_write_rounding_storage` (`probe_texels`), as `float` texels and rounded to
/// `half`, the FNV-1a hash of the words (each word's bytes, texel by texel) is the hash of the
/// texture Metal wrote for the same texels (an Apple M3 Max under macOS 27.0.1): toward zero at the
/// default mode, and at mode 2 (`half_up`, a fragment function's write) each mantissa rounded half
/// up, the exponent moved up where the largest rounds to 512. The probe's hashes of its inputs hold
/// the texels to its own.
#[test]
fn rgb9e5_words_are_metals_at_either_mode() {
    use crate::float16::{f16_bits_to_f32, f32_to_f16_bits};
    let texels = probe_texels();
    let floats: Vec<u8> = texels
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(
        fnv(FNV0, &floats),
        0x11f3_dbf0_ced1_71d5,
        "the probe's inputs"
    );
    let halves: Vec<[u16; 4]> = texels.iter().map(|t| t.map(f32_to_f16_bits)).collect();
    let bytes: Vec<u8> = halves
        .iter()
        .flatten()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    assert_eq!(
        fnv(FNV0, &bytes),
        0x2856_b76a_7020_9910,
        "the probe's halves"
    );
    let f3 = vec(float(32), 3);
    for (what, half, metal) in [
        (
            "float",
            false,
            [0xfdd9_7f40_de77_d6cb, 0x8b88_58e5_7845_7bcb],
        ),
        ("half", true, [0x105d_d34e_b111_a95c, 0xddfa_a90e_1935_1c42]),
    ] {
        let cases: Vec<Case> = texels
            .iter()
            .zip(&halves)
            .map(|(t, h)| {
                let rgb: [f32; 3] = match half {
                    true => [0, 1, 2].map(|c| f16_bits_to_f32(h[c])),
                    false => [t[0], t[1], t[2]],
                };
                vec![rgb.iter().map(|x| u64::from(x.to_bits())).collect()]
            })
            .collect();
        for (half_up, want) in [false, true].into_iter().zip(metal) {
            let what = format!("{what} texels, half_up {half_up}");
            let m = kernel_with(
                &[f3],
                int(32),
                &|fb, x| crate::lower::texture::rgb9e5_word(fb, x[0], half_up),
                true,
                false,
            )
            .unwrap_or_else(|e| panic!("{what}: build: {e:?}"));
            let words: Vec<u8> = run_module(&what, m, &[f3], int(32), &cases)
                .iter()
                .flat_map(|w| (w[0] as u32).to_le_bytes())
                .collect();
            assert_eq!(fnv(FNV0, &words), want, "{what}");
        }
    }
}

/// A store to a buffer's `rg11b10f<T>` or `rgb9e5<T>` (`pack::pack`, MSL 2.7) is Metal's word on
/// every `float` and `half` pixel of [`probe_texels`]: an `rg11b10f` channel the nearest 11-bit or
/// 10-bit float, ties to even, a denormal kept, a finite value past the largest held there, an
/// infinity the infinity, a negative value 0 and a NaN the quiet NaN, and an `rgb9e5` word the
/// shared exponent of the largest clamped channel with each mantissa rounded half up (MSL 8.7.5).
/// The FNV-1a hash of each kind's words is the hash of those Metal stored for the same pixels, with
/// safe and with fast math (the conformance crate's probe `packed_float_stores`, an Apple M3 Max
/// under macOS 27.0.1).
#[test]
fn packed_float_stores_are_metals() {
    use crate::air::intrinsics::PackFormat;
    use crate::float16::{f16_bits_to_f32, f32_to_f16_bits};
    use crate::lower::arith::pack;
    let channel = |x: f32, mantissa: u32| {
        let code = small_float_nearest_code(x, mantissa, false);
        code - u32::from(x.is_finite() && code == 31 << mantissa)
    };
    let small =
        |rgb: [f32; 3]| channel(rgb[0], 6) | channel(rgb[1], 6) << 11 | channel(rgb[2], 5) << 22;
    type Reference<'a> = &'a dyn Fn([f32; 3]) -> u32;
    let stores: [(PackFormat, Reference<'_>, [u64; 2]); 2] = [
        (
            PackFormat::UnormRg11b10f,
            &small,
            [0x34b4_4c03_740e_f405, 0xa8ca_cdd0_49ef_9b26],
        ),
        (
            PackFormat::UnormRgb9e5,
            &rgb9e5_rounded_word,
            [0x8b88_58e5_7845_7bcb, 0xddfa_a90e_1935_1c42],
        ),
    ];
    let texels = probe_texels();
    for (format, reference, metal) in stores {
        for (half, metal) in [false, true].into_iter().zip(metal) {
            let f = vec(float(if half { 16 } else { 32 }), 3);
            let pixel = |c: &Case| {
                [0, 1, 2].map(|l| match half {
                    true => f16_bits_to_f32(c[0][l] as u16),
                    false => f32::from_bits(c[0][l] as u32),
                })
            };
            let cases: Vec<Case> = texels
                .iter()
                .map(|t| {
                    let lanes = t[..3].iter().map(|x| match half {
                        true => u64::from(f32_to_f16_bits(*x)),
                        false => u64::from(x.to_bits()),
                    });
                    vec![lanes.collect()]
                })
                .collect();
            let what = format!("{format:?} of {f:?}");
            let words: Vec<u8> = cases
                .iter()
                .flat_map(|c| reference(pixel(c)).to_le_bytes())
                .collect();
            assert_eq!(fnv(FNV0, &words), metal, "{what}: the reference's words");
            check_accept(
                &what,
                &[f],
                int(32),
                &|fb, x| pack::pack(fb, format, f, x[0]),
                &cases,
                &|c| Some(vec![u64::from(reference(pixel(c)))]),
                &|g, w| g == w,
            );
        }
    }
}

/// A half-float or `RG11B10Float` texel held as words (`texture::written_words`) converts only
/// values in range. A lane's denormal code is its value times `2^(14 + m)` converted to an integer
/// (`words::small_float_bits`), which a normal lane of `2^(18 - m)` or more (256 for a half float,
/// 4096 for an 11-bit float, 8192 for a 10-bit one) takes past `u32` before the select drops it,
/// and `OpConvertFToU` of a value its result type cannot hold is undefined. On the interpreter,
/// which traps such a conversion, the words of normal, past-largest, infinite and denormal lanes
/// are the format's codes: a half float's bits from bit 0 and 16, `RG11B10Float`'s 11-bit floats
/// from bit 0 and 11 and its 10-bit float from bit 22.
#[test]
fn half_and_small_float_words_convert_only_values_in_range() {
    use crate::metal::PixelFormat;
    let f4 = vec(float(32), 4);
    let out = vec(int(32), 2);
    let two = |e: i32| 2f32.powi(e);
    // Red and green of RG16Float: 256 and -65504; past the largest, rounded toward zero to the
    // largest; the infinities; the denormals 16 * 2^-24 and -2^-24.
    let half: &[([f32; 4], u32)] = &[
        ([256.0, -65504.0, 0.0, 0.0], 0xfbff_5c00),
        ([70000.0, -1.0e9, 0.0, 0.0], 0xfbff_7bff),
        ([f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0], 0xfc00_7c00),
        ([two(-20), -two(-24), 0.0, 0.0], 0x8001_0010),
    ];
    // RG11B10Float: 4096 and each channel's largest (0x6c0, 0x7bf, 0x3df); past the largest, and
    // the denormals 32 * 2^-20 and 8 * 2^-19 (0x7bf, 0x020, 0x008).
    let small: &[([f32; 4], u32)] = &[
        ([4096.0, 65024.0, 64512.0, 0.0], 0xf7fd_fec0),
        ([1.0e6, two(-15), two(-16), 0.0], 0x0201_07bf),
    ];
    for (pf, texels) in [
        (PixelFormat::RG16Float, half),
        (PixelFormat::RG11B10Float, small),
    ] {
        let what = format!("{pf:?}");
        let m = kernel_with(
            &[f4],
            out,
            &|fb, x| {
                let (lo, hi) = crate::lower::texture::written_words(fb, pf, false, x[0])?;
                let t = crate::lower::arith::ops::ty(fb, out)?;
                fb.composite_construct(t, &[lo, hi])
            },
            true,
            false,
        )
        .unwrap_or_else(|e| panic!("{what}: build: {e:?}"));
        let cases: Vec<Case> = texels
            .iter()
            .map(|(t, _)| vec![t.iter().map(|x| u64::from(x.to_bits())).collect()])
            .collect();
        let words = run_module(&what, m, &[f4], out, &cases);
        for ((t, want), w) in texels.iter().zip(&words) {
            assert_eq!(
                (w[0] as u32, w[1] as u32),
                (*want, 0),
                "{what} {t:?}: {:#010x}",
                w[0] as u32
            );
        }
    }
}

/// A texture buffer's half-float and `RG11B10Float` words (`texture::written_words`) are Metal's
/// at either `textureWriteRoundingMode`, bit for bit: over the 65,536 texels of the conformance
/// crate's probe `texture_buffer_write_rounding` (`probe_texels`, the texels of
/// `texture_write_rounding_storage`), the FNV-1a hash of the words of each texel (its bytes, texel
/// by texel) is the hash of the texture buffer Metal wrote for the same texels (an Apple M3 Max
/// under macOS 27.0.1): toward zero at the default mode, and at mode 2 (`half_up`, a fragment
/// function's write) to nearest even, a half-float channel past the largest finite value to the
/// infinity, an `RG11B10Float` one held at the largest finite value. Metal's texture buffer was
/// `RGBA16Float`, which no device holds as words: its texel is the words of `RG16Float`, the
/// half-float format held as words, of red and green and then of blue and alpha. `RG11B10Float` is
/// held to Metal's words for `float` texels and for texels rounded to `half`; a `half` texel into a
/// half-float format is exact at either mode.
#[test]
fn half_and_small_float_words_are_metals_at_either_mode() {
    use crate::float16::{f16_bits_to_f32, f32_to_f16_bits};
    use crate::metal::PixelFormat;
    let texels = probe_texels();
    let f4 = vec(float(32), 4);
    let out = vec(int(32), 2);
    for (pf, bytes, half, metal) in [
        (
            PixelFormat::RG16Float,
            8,
            false,
            [0x993d_c604_31a5_6c12, 0x2856_b76a_7020_9910],
        ),
        (
            PixelFormat::RG11B10Float,
            4,
            false,
            [0x80dd_f177_f2da_baa4, 0x34b4_4c03_740e_f405],
        ),
        (
            PixelFormat::RG11B10Float,
            4,
            true,
            [0xf4cf_b84d_0e1a_d021, 0xa8ca_cdd0_49ef_9b26],
        ),
    ] {
        let cases: Vec<Case> = texels
            .iter()
            .map(|t| {
                let t = match half {
                    true => t.map(|x| f16_bits_to_f32(f32_to_f16_bits(x))),
                    false => *t,
                };
                vec![t.iter().map(|x| u64::from(x.to_bits())).collect()]
            })
            .collect();
        for (half_up, want) in [false, true].into_iter().zip(metal) {
            let texel = if half { "half" } else { "float" };
            let what = format!("{pf:?} {texel} texels, half_up {half_up}");
            let m = kernel_with(
                &[f4],
                out,
                &|fb, x| {
                    let words = crate::lower::texture::written_words;
                    let (lo, hi) = match pf {
                        // RGBA16Float's texel: RG16Float's word of red and green, then of blue
                        // and alpha.
                        PixelFormat::RG16Float => {
                            let ba = fb.vector_shuffle(x[0], x[0], &[2, 3, 0, 1])?;
                            let (rg, _) = words(fb, pf, half_up, x[0])?;
                            let (ba, _) = words(fb, pf, half_up, ba)?;
                            (rg, ba)
                        }
                        _ => words(fb, pf, half_up, x[0])?,
                    };
                    let t = crate::lower::arith::ops::ty(fb, out)?;
                    fb.composite_construct(t, &[lo, hi])
                },
                true,
                false,
            )
            .unwrap_or_else(|e| panic!("{what}: build: {e:?}"));
            let words: Vec<u8> = run_module(&what, m, &[f4], out, &cases)
                .iter()
                .flat_map(|w| {
                    let pair = (w[0] as u32 as u64) | ((w[1] as u32 as u64) << 32);
                    pair.to_le_bytes().into_iter().take(bytes)
                })
                .collect();
            assert_eq!(fnv(FNV0, &words), want, "{what}");
        }
    }
}
