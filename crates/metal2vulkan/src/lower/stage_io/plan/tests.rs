//! The stage interface's checks of a builtin's form, of a barycentric read and of one key's
//! declarations, each refusing with the cause it names (`StageIoCause`).

use super::*;
use crate::lower::arith::FloatFmt;

fn refused(cause: StageIoCause) -> Error {
    Unsupported::stage_io(cause).into()
}

fn int(bits: u8, lanes: u8) -> Form {
    Form {
        held: Held::Int {
            bits,
            container: 32,
        },
        lanes,
    }
}

fn float(fmt: FloatFmt, lanes: u8) -> Form {
    Form {
        held: Held::Float(fmt),
        lanes,
    }
}

/// An integer builtin takes an integer scalar of at most 32 bits, and a `float` builtin a 32-bit
/// held float of its lane count; any other form is `BuiltinType`.
#[test]
fn a_builtin_of_another_form_is_builtin_type() {
    for f in [int(32, 1), int(16, 1), int(8, 1)] {
        assert_eq!(int_scalar(f), Ok(()), "{f:?}");
    }
    for f in [
        int(32, 2),
        float(FloatFmt::F32, 1),
        Form {
            held: Held::Bool,
            lanes: 1,
        },
    ] {
        assert_eq!(
            int_scalar(f),
            Err(refused(StageIoCause::BuiltinType)),
            "{f:?}"
        );
    }
    assert_eq!(float_lanes(float(FloatFmt::F32, 4), 4), Ok(()));
    assert_eq!(float_lanes(float(FloatFmt::Half, 1), 1), Ok(()));
    for (f, lanes) in [
        (float(FloatFmt::F32, 3), 4),
        (float(FloatFmt::F64, 1), 1),
        (int(32, 4), 4),
    ] {
        assert_eq!(
            float_lanes(f, lanes),
            Err(refused(StageIoCause::BuiltinType)),
            "{f:?} for {lanes}"
        );
    }
}

/// `[[barycentric_coord]]` reads under a smooth qualifier into a `float` of 1 to 3 lanes; under
/// `flat` it is `BuiltinInterpolation`, and into another form `BuiltinType`.
#[test]
fn a_barycentric_read_names_what_it_does_not_take() {
    let smooth = AirInterp::Smooth {
        sampling: AirSampling::Center,
        perspective: true,
    };
    for lanes in 1..=3 {
        let got = barycentric_read(smooth, float(FloatFmt::F32, lanes), false);
        assert_eq!(
            got,
            Ok((
                true,
                Place::Weights {
                    lanes,
                    rotated: false
                }
            )),
            "{lanes}"
        );
    }
    assert_eq!(
        barycentric_read(AirInterp::Flat, float(FloatFmt::F32, 3), false),
        Err(refused(StageIoCause::BuiltinInterpolation))
    );
    for f in [float(FloatFmt::F32, 4), int(32, 3)] {
        assert_eq!(
            barycentric_read(smooth, f, false),
            Err(refused(StageIoCause::BuiltinType)),
            "{f:?}"
        );
    }
}

/// One key declared twice in one direction is one object where the two agree, and
/// `DuplicateKey` where they differ; the other direction is its own object.
#[test]
fn a_key_declared_twice_differently_is_duplicate_key() {
    let mut sp = StageIoPlan::default();
    let key = VaryingKey::user(b"user(locn0)");
    let ty = |numeric, components| IoType {
        numeric,
        components,
        source_bits: 32,
        bfloat: false,
    };
    let deco = IoDecor::default();
    let first = user(
        &mut sp,
        key.clone(),
        IoDir::Output,
        ty(IoNumeric::Float, 4),
        deco,
    );
    assert!(first.is_ok(), "{first:?}");
    let again = user(
        &mut sp,
        key.clone(),
        IoDir::Output,
        ty(IoNumeric::Float, 4),
        deco,
    );
    assert_eq!(again, first);
    for other in [ty(IoNumeric::Uint, 4), ty(IoNumeric::Float, 2)] {
        assert_eq!(
            user(&mut sp, key.clone(), IoDir::Output, other, deco),
            Err(refused(StageIoCause::DuplicateKey)),
            "{other:?}"
        );
    }
    let input = user(&mut sp, key, IoDir::Input, ty(IoNumeric::Uint, 4), deco);
    assert!(input.is_ok(), "{input:?}");
}
