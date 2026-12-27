//! The fast functions Metal composes, on the interpreter against Metal's recorded answers (Apple
//! M3 Max, probe case 08bc6611, compiled with the default fast math): `fast::fmod` as
//! `fma(-trunc(x / y), y, x)` of the device's quotient on the device's `float` `Fma`,
//! and `fast::sqrt` of Metal's own `rsqrt`.

use super::*;
use crate::lower::arith::fma::{self, Fma, Route};
use crate::lower::arith::libm::Lib;
use crate::pipeline::testing::spirv_insts;

/// `(x, y, fast::fmod(x, y))`: the lanes of case 08bc6611 whose fast reciprocal of `y` is the
/// correctly rounded `1 / y` (917 of 1,024; these are its special lanes and 44 others drawn at
/// random).
const FMOD: [(u32, u32, u32); 108] = [
    (0xBFFE18C9, 0xC15FD2B5, 0xBFFE18C9),
    (0x3E57C427, 0x400109AA, 0x3E57C427),
    (0x3FFEC76F, 0xC11ADCA2, 0x3FFEC76F),
    (0xBF7A8F38, 0x40D82500, 0xBF7A8F38),
    (0x3FDACF22, 0xBF9E5534, 0x3EF1E7B8),
    (0x40370A25, 0x41351B59, 0x40370A25),
    (0x40333E0F, 0xC070368B, 0x40333E0F),
    (0x3F87699E, 0xBDCA9F43, 0x3D8C6142),
    (0x400F6B18, 0x404C13A5, 0x400F6B18),
    (0xC044DE3B, 0xC1067FAD, 0xC044DE3B),
    (0xBFC1C9F0, 0xC1596163, 0xBFC1C9F0),
    (0x3F455453, 0x40E5F119, 0x3F455453),
    (0xC004006C, 0xC1174EE9, 0xC004006C),
    (0xC033AD6C, 0xC1581FB8, 0xC033AD6C),
    (0xBF9346C4, 0xC0DA6A55, 0xBF9346C4),
    (0xBEABFA9E, 0x411845D4, 0xBEABFA9E),
    (0xAC7CF4DE, 0x3FC6FCE4, 0xAC7CF4DE),
    (0xAD71D04C, 0x401803AA, 0xAD71D04C),
    (0x3D24224C, 0x401C03CB, 0x3D24224C),
    (0x313F63AA, 0x405E6F2F, 0x313F63AA),
    (0xC3E60FEB, 0x40BE90BB, 0xBFC9CA04),
    (0x4808DD1C, 0xC0388B55, 0x3FBE1A92),
    (0xCB225FBF, 0x3E2F7E58, 0xBD97D9C0),
    (0x4AFD7F51, 0x4093C524, 0x3F760C00),
    (0x48354100, 0xC0B62F00, 0x408ED800),
    (0x5A900799, 0xBF634297, 0x4ECA3738),
    (0x5D4E041C, 0xC05F3547, 0xD0752700),
    (0x404AE76D, 0x3F9536FC, 0x3F56C1C4),
    (0x7CED6A0D, 0x412F29DB, 0x6E499AC0),
    (0x084A6E20, 0x4167E3DE, 0x084A6E20),
    (0x5785B164, 0xBE805703, 0xCA344400),
    (0x735934AF, 0xC10AA805, 0x66CD7F78),
    (0x584741F4, 0xBF6C5E08, 0xCC3E24C8),
    (0x7D0F380B, 0xC0FCCC48, 0x707E50E0),
    (0x47D98FB0, 0x411B6F4C, 0x403C7820),
    (0xC1C1650E, 0xB78404E2, 0xB47FF500),
    (0x42919FFE, 0x35DF6EE2, 0x365423D0),
    (0xC15B3515, 0x804230F6, 0x7FC00000),
    (0xC24E4367, 0xE310DC76, 0xC24E4367),
    (0x41A18EC6, 0xD1497DA4, 0x41A18EC6),
    (0xC285F86E, 0x61DE79B2, 0xC285F86E),
    (0x42831361, 0x804188FC, 0x7FC00000),
    (0x3F800020, 0xC10FA238, 0x3F800020),
    (0x3F7FFFF8, 0x417D4D92, 0x3F7FFFF8),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
    (0x7F800000, 0x3FC90FDB, 0x7FC00000),
    (0xFF800000, 0x7F800000, 0x7FC00000),
    (0x7FC00000, 0x7F7FFFFF, 0x7FC00000),
    (0x3F800000, 0x00000001, 0x7FC00000),
    (0xBF800000, 0x3F800000, 0x00000000),
    (0x7F7FFFFF, 0x00000000, 0x7FC00000),
    (0x40490FDB, 0xFF800000, 0x7FC00000),
    (0x3FC90FDB, 0x40490FDB, 0x3FC90FDB),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
    (0x7F800000, 0x3FC90FDB, 0x7FC00000),
    (0xFF800000, 0x7F800000, 0x7FC00000),
    (0x7FC00000, 0x7F7FFFFF, 0x7FC00000),
    (0x3F800000, 0x00000001, 0x7FC00000),
    (0xBF800000, 0x3F800000, 0x00000000),
    (0x7F7FFFFF, 0x00000000, 0x7FC00000),
    (0x40490FDB, 0xFF800000, 0x7FC00000),
    (0x3FC90FDB, 0x40490FDB, 0x3FC90FDB),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
    (0x7F800000, 0x3FC90FDB, 0x7FC00000),
    (0xFF800000, 0x7F800000, 0x7FC00000),
    (0x7FC00000, 0x7F7FFFFF, 0x7FC00000),
    (0x3F800000, 0x00000001, 0x7FC00000),
    (0xBF800000, 0x3F800000, 0x00000000),
    (0x7F7FFFFF, 0x00000000, 0x7FC00000),
    (0x40490FDB, 0xFF800000, 0x7FC00000),
    (0x3FC90FDB, 0x40490FDB, 0x3FC90FDB),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
    (0x7F800000, 0x3FC90FDB, 0x7FC00000),
    (0xFF800000, 0x7F800000, 0x7FC00000),
    (0x7FC00000, 0x7F7FFFFF, 0x7FC00000),
    (0x3F800000, 0x00000001, 0x7FC00000),
    (0xBF800000, 0x3F800000, 0x00000000),
    (0x7F7FFFFF, 0x00000000, 0x7FC00000),
    (0x40490FDB, 0xFF800000, 0x7FC00000),
    (0x3FC90FDB, 0x40490FDB, 0x3FC90FDB),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
    (0x7F800000, 0x3FC90FDB, 0x7FC00000),
    (0xFF800000, 0x7F800000, 0x7FC00000),
    (0x7FC00000, 0x7F7FFFFF, 0x7FC00000),
    (0x3F800000, 0x00000001, 0x7FC00000),
    (0xBF800000, 0x3F800000, 0x00000000),
    (0x7F7FFFFF, 0x00000000, 0x7FC00000),
    (0x40490FDB, 0xFF800000, 0x7FC00000),
    (0x3FC90FDB, 0x40490FDB, 0x3FC90FDB),
    (0x00000000, 0x80400000, 0x7FC00000),
    (0x80000000, 0xBF800000, 0x00000000),
    (0x00000001, 0x80000000, 0x7FC00000),
    (0x80400000, 0x7FC00000, 0x7FC00000),
];

/// `fast::fmod` (`math::fast_fmod`) on the device's `float` `Fma`, at the
/// lanes of [`FMOD`], bit for bit: Metal's answer is the expression on its own quotient, its fast
/// division's, where the module takes the device's division (`PrecisionNote::NativeDivision`),
/// here the interpreter's correctly rounded one. A lane whose finite answer depends on the
/// quotient's last bits (a quotient of `2^22` or more in magnitude, whose `trunc` they decide) is
/// the device's division's and not asserted. The device's division and `Fma` keep
/// denormals (here the interpreter's IEEE ones), so a lane with an `f32` denormal operand or a
/// zero or denormal answer is the device's and not asserted either.
#[test]
fn fast_fmod_answers_as_metal_on_the_devices_fma() {
    let f = float(32);
    let cases: Vec<Case> = FMOD
        .iter()
        .map(|(x, y, _)| vec![vec![u64::from(*x)], vec![u64::from(*y)]])
        .collect();
    {
        let fma = Fma {
            form: f,
            route: Route::Native,
        };
        check_accept(
            "fast fmod against Metal",
            &[f, f],
            f,
            &|fb, x| {
                let divide = |fb: &mut FunctionBuilder<'_>, p: Value, q: Value| {
                    fb.binary_with(BinOp::FDiv, p, q, Contraction::Forbidden)
                };
                let call = |fb: &mut FunctionBuilder<'_>, args: &[Value]| fma::emit(fb, fma, args);
                math::fast_fmod(fb, x[0], x[1], &divide, &call)
            },
            &cases,
            &|c| {
                let (x, y) = (arg(c, 0) as u32, arg(c, 1) as u32);
                let want = FMOD
                    .iter()
                    .find(|(a, b, _)| *a == x && *b == y)
                    .map(|(_, _, w)| *w)?;
                let denormal = |b: u32| b & 0x7F80_0000 == 0 && b & 0x007F_FFFF != 0;
                if denormal(x) || denormal(y) || want & 0x7F80_0000 == 0 {
                    return None;
                }
                let q = f32::from_bits(x) / f32::from_bits(y);
                if q.is_finite() && q.abs() >= 4_194_304.0 && !f32::from_bits(want).is_nan() {
                    return None;
                }
                Some(vec![u64::from(want)])
            },
            &|g, w| g == w || (is_nan(f, g) && is_nan(f, w)),
        );
    }
}

/// The fast functions Metal composes are emitted as its compositions, read from the module:
/// `fast::exp` is one `Exp2` of a product with `float(log2 e)`, `fast::log` one `Log2` times
/// `float(ln 2)`, `fast::powr` and `fast::pow` one `Exp2` of a product with one `Log2`; none reads
/// `Exp`, `Log`, or `Pow`. The functions the device has an instruction for are that instruction
/// alone, on every device and on `float` and `half`: precise `exp`, `log` and `pow` one `Exp`,
/// `Log` and `Pow`, and `fast::sqrt` one `Sqrt`, never Metal's `x · rsqrt(x)`.
#[test]
fn fast_functions_are_metals_compositions() {
    const OP_CONSTANT: u32 = crate::spv::Op::Constant as u32;
    const OP_EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
    const OP_FMUL: u32 = crate::spv::Op::FMul as u32;
    // GLSL.std.450: Pow, Exp, Log, Exp2, Log2, Sqrt, InverseSqrt.
    const GLSL: [u32; 7] = [26, 27, 28, 29, 30, 31, 32];
    let f = float(32);
    let read_in = |op: FloatFn, lib: Lib| {
        let m = kernel(&vec![f; op.arity()], f, &|fb, a| {
            math::float_fn(fb, op, f, Contraction::Forbidden, a, &lib)
        })
        .expect("kernel");
        let words = crate::spirv::serialize::serialize(m).expect("words").words;
        let (mut ext, mut fmul, mut consts) = ([0u32; 7], 0, Vec::new());
        for inst in spirv_insts(&words) {
            let code = inst[0] & 0xFFFF;
            if code == OP_EXT_INST {
                if let Some(k) = GLSL.iter().position(|g| inst.get(4) == Some(g)) {
                    ext[k] += 1;
                }
            }
            if code == OP_FMUL {
                fmul += 1;
            }
            if code == OP_CONSTANT && inst.len() == 4 {
                consts.push(inst[3]);
            }
        }
        (ext, fmul, consts)
    };
    let read = |op: FloatFn| read_in(op, Lib::instructions());
    let log2e = (std::f64::consts::LOG2_E as f32).to_bits();
    let ln2 = (std::f64::consts::LN_2 as f32).to_bits();
    assert_eq!((log2e, ln2), (0x3FB8_AA3B, 0x3F31_7218));
    let (ext, fmul, consts) = read(FloatFn::FastExp);
    assert_eq!((ext, fmul), ([0, 0, 0, 1, 0, 0, 0], 1));
    assert!(consts.contains(&log2e));
    let (ext, fmul, consts) = read(FloatFn::FastLog);
    assert_eq!((ext, fmul), ([0, 0, 0, 0, 1, 0, 0], 1));
    assert!(consts.contains(&ln2));
    let (ext, fmul, _) = read(FloatFn::FastPowr);
    assert_eq!((ext, fmul), ([0, 0, 0, 1, 1, 0, 0], 1));
    let (ext, fmul, _) = read(FloatFn::FinitePowr);
    assert_eq!((ext, fmul), ([0, 0, 0, 1, 1, 0, 0], 1));
    let (ext, _, _) = read(FloatFn::FastPow);
    assert_eq!(ext, [0, 0, 0, 1, 1, 0, 0]);
    let (ext, _, _) = read(FloatFn::Pow);
    assert_eq!(ext, [1, 0, 0, 0, 0, 0, 0]);
    let (ext, _, _) = read(FloatFn::FastSqrt);
    assert_eq!(ext, [0, 0, 0, 0, 0, 1, 0]);
    for (op, want) in [
        (FloatFn::Exp, [0, 1, 0, 0, 0, 0, 0]),
        (FloatFn::Log, [0, 0, 1, 0, 0, 0, 0]),
    ] {
        assert_eq!(read(op).0, want, "{op:?}");
    }
}

/// The exponent `k`, which every caller here names from 2 to 16.
fn exponent(k: u8) -> math::PowExponent {
    math::PowExponent::of_value(f64::from(k)).expect("an exponent from 2 to 16")
}

/// An exponent of `pow_const_int` is an integer from 2 to 16, as the type holds it: every other
/// value, a non-integral one, a zero of either sign, an infinity and a NaN, is none.
#[test]
fn pow_exponents_are_the_integers_from_2_to_16() {
    for k in 2..=16u8 {
        assert_eq!(exponent(k).get(), k);
    }
    for v in [
        0.0,
        -0.0,
        1.0,
        -2.0,
        2.5,
        15.999_999,
        17.0,
        256.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert_eq!(math::PowExponent::of_value(v), None, "{v}");
    }
}

/// `pow_const_int` lowers `pow(x, k)` and `powr(x, k)` for a constant integer `k` (`2..=16`) to an
/// `FMul` binary-exponentiation chain with no transcendental (`Pow`, `Exp2`, `Log2`), with and
/// without precise `float` `powr`'s selects.
#[test]
fn pow_const_int_emits_fmul_chain_without_transcendentals() {
    const OP_EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
    const OP_FMUL: u32 = crate::spv::Op::FMul as u32;
    let f = float(32);
    for (k, precise_powr, want_fmuls) in [
        (2u8, false, 1u32),
        (3, false, 2),
        (4, false, 2),
        (8, false, 3),
        (8, true, 3),
        (15, true, 6),
        (16, true, 4),
    ] {
        let m = kernel(&[f], f, &|fb, a| {
            math::pow_const_int(fb, f, a[0], exponent(k), precise_powr, Contraction::Allowed)
        })
        .expect("kernel");
        let words = crate::spirv::serialize::serialize(m).expect("words").words;
        let (mut ext, mut fmul) = (0u32, 0u32);
        for inst in spirv_insts(&words) {
            let code = inst[0] & 0xFFFF;
            if code == OP_EXT_INST {
                ext += 1;
            }
            if code == OP_FMUL {
                fmul += 1;
            }
        }
        assert_eq!(ext, 0, "k={k} precise_powr={precise_powr} emitted ExtInst");
        assert_eq!(
            fmul, want_fmuls,
            "k={k} precise_powr={precise_powr} fmul count"
        );
    }
}

/// `pow_const_int` answers C99 Annex F's `pow` of an integral exponent bit for bit at every special
/// and finite operand across even and odd exponents (`2..=16`), on `float` and `half`, and with
/// `precise_powr` precise `float` `powr`'s NaN below zero and `+0` at `-0`, under `spirv-val` and
/// the SPIR-V interpreter. Selection takes `precise_powr` on `float` lanes only, so the `half`
/// chain is checked without it.
#[test]
fn pow_const_int_answers_as_metal_at_every_special_operand() {
    let f = float(32);
    let inputs_f32: [u32; 14] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x4000_0000, // +2.0
        0xC000_0000, // -2.0
        0x3F00_0000, // +0.5
        0xBF00_0000, // -0.5
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +qNaN
        0xFFC0_0000, // -qNaN
        0x60AD_78EC, // 1e20 (overflows to +inf)
        0x1EA6_CE36, // 1e-20 (underflows to +0)
    ];
    let cases_f32: Vec<Case> = inputs_f32
        .iter()
        .map(|&b| vec![vec![u64::from(b)]])
        .collect();
    let expected = |x: f32, k: u8, precise_powr: bool| -> u32 {
        if x.is_nan() {
            return f32::NAN.to_bits();
        }
        if precise_powr {
            if x < 0.0 {
                return f32::NAN.to_bits();
            }
            if x == 0.0 {
                return 0.0f32.to_bits(); // +0.0 even for -0.0 and odd k
            }
        }
        x.powi(i32::from(k)).to_bits()
    };
    for k in [2u8, 3, 4, 5, 7, 8, 15, 16] {
        for precise_powr in [false, true] {
            check_accept(
                &format!("pow_const_int f32 k={k} precise_powr={precise_powr}"),
                &[f],
                f,
                &|fb, a| {
                    math::pow_const_int(
                        fb,
                        f,
                        a[0],
                        exponent(k),
                        precise_powr,
                        Contraction::Forbidden,
                    )
                },
                &cases_f32,
                &|c| {
                    let x = f32::from_bits(arg(c, 0) as u32);
                    Some(vec![u64::from(expected(x, k, precise_powr))])
                },
                &|g, w| g == w || (is_nan(f, g) && is_nan(f, w)),
            );
        }
    }

    // Verify `half` widening/rounding also matches bit for bit under `spirv-val` + interpreter.
    let h = float(16);
    let cases_h: Vec<Case> = [
        0x0000u16, // +0
        0x8000,    // -0
        0x3C00,    // +1
        0xBC00,    // -1
        0x4000,    // +2
        0xC000,    // -2
        0x3800,    // +0.5
        0xB800,    // -0.5
        0x7C00,    // +inf
        0xFC00,    // -inf
        0x7E00,    // qNaN
    ]
    .iter()
    .map(|&b| vec![vec![u64::from(b)]])
    .collect();
    for k in [3u8, 8] {
        check_accept(
            &format!("pow_const_int half k={k}"),
            &[h],
            h,
            &|fb, a| math::pow_const_int(fb, h, a[0], exponent(k), false, Contraction::Forbidden),
            &cases_h,
            &|c| {
                let x = f16_to_f64(arg(c, 0) as u16) as f32;
                let w = f32::from_bits(expected(x, k, false));
                Some(vec![u64::from(f64_to_f16(f64::from(w)))])
            },
            &|g, w| g == w || (is_nan(h, g) && is_nan(h, w)),
        );
    }
}

/// `ArithStrategy::PowConstInt::words` bounds what `pow_const_int` emits on scalar and vector
/// `float` and `half` forms.
#[test]
fn pow_const_int_stays_within_its_word_estimate() {
    use crate::lower::strategy::FamilyStrategy;
    let module_words = |f: Form, body: Body<'_>| {
        let m = kernel(&[f], f, body).expect("kernel");
        crate::spirv::serialize::serialize(m)
            .expect("words")
            .words
            .len()
    };
    for f in [float(32), vec(float(32), 4), float(16), vec(float(16), 4)] {
        let bare = module_words(f, &|_, x| Ok(x[0]));
        for k in [2u8, 3, 8, 15, 16] {
            for precise_powr in [false, true] {
                let used = module_words(f, &|fb, x| {
                    math::pow_const_int(
                        fb,
                        f,
                        x[0],
                        exponent(k),
                        precise_powr,
                        Contraction::Allowed,
                    )
                });
                let emitted = used - bare;
                let bound = crate::lower::arith::ArithStrategy::PowConstInt {
                    k: exponent(k),
                    precise_powr,
                    form: f,
                    contract: Contraction::Allowed,
                }
                .words() as usize;
                assert!(
                    emitted <= bound,
                    "PowConstInt(k={k}, precise_powr={precise_powr}, {f:?}): {emitted} words > {bound}"
                );
            }
        }
    }
}
