//! MSL 4.1's packed numbers (`packed_numeric_type<Format, N>`): `N` numbers of 4 or of 8 bits each
//! in a vector of bytes, the first number in the lowest bits.
//!
//! `pack` and `unpack` compile to `air.pack.<kind>.<packed>.f.v<N><T>` and
//! `air.unpack.<kind>.<packed>.f.v<N><T>`, `T` one of `f32`, `f16` and `bf16`, and
//! `packed_numeric_type::extract` to `air.extract.<kind>.<packed>.<longer packed>`. The kind and the
//! packed type name the format: `f.pn<N>e4m3`, `f.pn<N>e5m2`, `f.pn<N>e2m1`, `s.pn<N>i4`,
//! `u.pn<N>i4`, `s.v<N>i8` and `u.v<N>i8`. A pack takes the numbers and, as constants, its
//! rounding and its saturation. Canonicalization makes each call integer arithmetic on its lanes
//! (`canon::packed_numbers`).

use super::sig::{Operand, Signature};
use super::ty::{lanes, Elem, NumTy, Sign};

/// The format of a packed number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NumberFormat {
    /// `metal_fp8_e4m3_format`: 4 exponent and 3 mantissa bits, `S.1111.111` its one NaN.
    E4M3,
    /// `metal_fp8_e5m2_format`: 5 exponent and 2 mantissa bits, with infinities and NaNs.
    E5M2,
    /// `metal_fp4_e2m1_format`: 2 exponent bits and 1 mantissa bit, every code a finite number.
    E2M1,
    /// `int4b_format` and `uint4b_format`.
    Int4(Sign),
    /// `char` and `uchar`.
    Int8(Sign),
}

impl NumberFormat {
    /// The bits of one number.
    pub const fn bits(self) -> u32 {
        match self {
            NumberFormat::E2M1 | NumberFormat::Int4(_) => 4,
            NumberFormat::E4M3 | NumberFormat::E5M2 | NumberFormat::Int8(_) => 8,
        }
    }

    /// The format and count of the packed type `token` of kind `kind`: at least two bytes of it.
    fn parse(kind: &str, token: &str) -> Option<(NumberFormat, u32)> {
        let (count, format) = if let Some(rest) = token.strip_prefix("pn") {
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            let (count, format) = rest.split_at_checked(digits)?;
            let format = match (kind, format) {
                ("f", "e4m3") => NumberFormat::E4M3,
                ("f", "e5m2") => NumberFormat::E5M2,
                ("f", "e2m1") => NumberFormat::E2M1,
                (sign, "i4") => NumberFormat::Int4(Sign::parse(sign)?),
                _ => return None,
            };
            if count.starts_with('0') {
                return None;
            }
            (count.parse().ok()?, format)
        } else {
            match lanes(token)? {
                (count, "i8") => (count, NumberFormat::Int8(Sign::parse(kind)?)),
                _ => return None,
            }
        };
        // The counts a `packed_numeric_type` may have, a vector of its bytes.
        let bits = format.bits();
        let whole = count <= 32 && count % (8 / bits) == 0 && count * bits / 8 >= 2;
        whole.then_some((format, count))
    }
}

/// What a packed numbers' function does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PackedNumbersOp {
    /// `pack`: numbers of this element to packed ones, by the rounding and saturation of its two
    /// constants.
    Pack(Elem),
    /// `unpack`: packed numbers to ones of this element.
    Unpack(Elem),
    /// `extract`: the packed numbers of a longer packed value of so many, from the one the second
    /// operand counts to on.
    Extract(u32),
}

/// A decoded function of packed numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedNumbers {
    /// The operation.
    pub op: PackedNumbersOp,
    /// The packed numbers' format.
    pub format: NumberFormat,
    /// How many numbers are packed, unpacked or extracted.
    pub count: u32,
}

impl PackedNumbers {
    /// Parse the part of a name after `air.`. `None` is no function of packed numbers.
    pub(super) fn parse(rest: &str) -> Option<PackedNumbers> {
        let (verb, rest) = rest.split_once('.')?;
        let mut t = rest.split('.');
        let kind = t.next()?;
        let (format, count) = NumberFormat::parse(kind, t.next()?)?;
        let op = match verb {
            "pack" | "unpack" => {
                let ty = t.next().filter(|&k| k == "f").and_then(|_| t.next())?;
                let ty = NumTy::parse(ty)?;
                if ty.lanes != count || !ty.elem.is_float() {
                    return None;
                }
                match verb {
                    "pack" => PackedNumbersOp::Pack(ty.elem),
                    _ => PackedNumbersOp::Unpack(ty.elem),
                }
            }
            "extract" => match NumberFormat::parse(kind, t.next()?)? {
                (of, from) if of == format && from >= count => PackedNumbersOp::Extract(from),
                _ => return None,
            },
            _ => return None,
        };
        let parsed = PackedNumbers { op, format, count };
        t.next().is_none().then_some(parsed)
    }

    /// The vector of bytes `count` numbers of the format are.
    fn bytes(&self, count: u32) -> Operand {
        Operand::Num(NumTy {
            elem: Elem::I8,
            lanes: count * self.format.bits() / 8,
        })
    }

    /// `bytes (numbers, i8, i8)`, `numbers (bytes)` or `bytes (longer bytes, i16)`.
    pub fn signature(&self) -> Signature {
        let packed = self.bytes(self.count);
        let numbers = |elem| {
            Operand::Num(NumTy {
                elem,
                lanes: self.count,
            })
        };
        let constant = Operand::Num(NumTy::scalar(Elem::I8));
        match self.op {
            PackedNumbersOp::Pack(e) => Signature::new(packed, &[numbers(e), constant, constant]),
            PackedNumbersOp::Unpack(e) => Signature::new(numbers(e), &[packed]),
            PackedNumbersOp::Extract(from) => {
                let first = Operand::Num(NumTy::scalar(Elem::I16));
                Signature::new(packed, &[self.bytes(from), first])
            }
        }
    }
}
