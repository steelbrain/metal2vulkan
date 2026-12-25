//! The 32-bit words [`super::functions`] computes with, as values that read like arithmetic: a
//! [`Real`] is a word's `float`, a [`Whole`] its 32 bits, a [`Truth`] a comparison's answer.
//! A [`Machine`] does each operation: [`super::emit::Emit`] writes it as AIR, lane by lane of a
//! vector alike, and the tests' machine does it here.

use crate::ir::{BinOp, CastOp, IntPredicate};
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub};

pub(super) trait Machine {
    type Word: Copy;
    type Flag: Copy;

    fn real(&self, v: f32) -> Self::Word;
    fn whole(&self, v: u32) -> Self::Word;
    fn bin(&self, op: BinOp, a: Self::Word, b: Self::Word) -> Self::Word;
    /// One of the four conversions between `float` and a 32-bit integer.
    fn convert(&self, op: CastOp, v: Self::Word) -> Self::Word;
    /// The bits of a `float`, or the `float` of them.
    fn bits(&self, v: Self::Word) -> Self::Word;
    fn as_real(&self, v: Self::Word) -> Self::Word;
    fn sqrt(&self, v: Self::Word) -> Self::Word;
    fn compare(&self, p: IntPredicate, a: Self::Word, b: Self::Word) -> Self::Flag;
    /// `a < b` of two `float`s, neither a NaN.
    fn below(&self, a: Self::Word, b: Self::Word) -> Self::Flag;
    fn logic(&self, op: BinOp, a: Self::Flag, b: Self::Flag) -> Self::Flag;
    fn pick(&self, c: Self::Flag, t: Self::Word, f: Self::Word, real: bool) -> Self::Word;
    /// The integers `carried` after `step(i, ..)` for each `i` below `times`, a lane's own count.
    fn repeat(
        &self,
        times: Self::Word,
        carried: &[Self::Word],
        step: &mut dyn FnMut(Self::Word, &[Self::Word]) -> Vec<Self::Word>,
    ) -> Vec<Self::Word>;
}

macro_rules! word {
    ($(#[$doc:meta])* $name:ident, $field:ident) => {
        $(#[$doc])*
        pub(super) struct $name<'m, M: Machine> {
            pub on: &'m M,
            pub v: M::$field,
        }
        impl<M: Machine> Clone for $name<'_, M> {
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<M: Machine> Copy for $name<'_, M> {}
    };
}
word!(
    /// A word's `float`.
    Real,
    Word
);
word!(
    /// A word's 32 bits, unsigned.
    Whole,
    Word
);
word!(
    /// A comparison's answer.
    Truth,
    Flag
);

macro_rules! binary {
    ($of:ident, $number:ty, $constant:ident: $($op:ident $f:ident $bin:ident),+) => {$(
        impl<'m, M: Machine> $op for $of<'m, M> {
            type Output = $of<'m, M>;
            fn $f(self, b: Self) -> Self {
                $of { on: self.on, v: self.on.bin(BinOp::$bin, self.v, b.v) }
            }
        }
        impl<'m, M: Machine> $op<$number> for $of<'m, M> {
            type Output = $of<'m, M>;
            fn $f(self, b: $number) -> Self {
                self.$f($of { on: self.on, v: self.on.$constant(b) })
            }
        }
    )+};
}
binary!(Real, f32, real: Add add FAdd, Sub sub FSub, Mul mul FMul, Div div FDiv);
binary!(Whole, u32, whole: Add add Add, Sub sub Sub, Mul mul Mul, Div div UDiv, Rem rem URem,
    BitAnd bitand And, BitOr bitor Or, BitXor bitxor Xor, Shl shl Shl, Shr shr LShr);

/// 1.5 times 2^23: a `float` added to it is rounded to an integer.
const SHIFT: f32 = 12_582_912.0;

impl<'m, M: Machine> Real<'m, M> {
    pub fn bits(self) -> Whole<'m, M> {
        let (on, v) = (self.on, self.on.bits(self.v));
        Whole { on, v }
    }

    /// Its magnitude's bits, which order as the magnitudes do, a NaN's past infinity's.
    pub fn magnitude(self) -> Whole<'m, M> {
        self.bits() & 0x7fff_ffff
    }

    /// Its sign bit alone.
    pub fn sign(self) -> Whole<'m, M> {
        self.bits() & 0x8000_0000
    }

    /// Its high 12 bits of significand, so a product of two such is exact.
    pub fn head(self) -> Real<'m, M> {
        (self.bits() & 0xffff_f000).real()
    }

    /// The device's square root, one step of Newton's method on.
    pub fn sqrt(self) -> Real<'m, M> {
        let on = self.on;
        let s = Real {
            on,
            v: on.sqrt(self.v),
        };
        let better = s - (s * s - self) / (s + s);
        self.magnitude().eq(0).pick(self, better)
    }

    pub fn below(self, b: Real<'m, M>) -> Truth<'m, M> {
        let (on, v) = (self.on, self.on.below(self.v, b.v));
        Truth { on, v }
    }

    /// The nearest integer, for a magnitude below 2^22: as a `float`, and in two's complement.
    pub fn nearest(self) -> (Real<'m, M>, Whole<'m, M>) {
        let moved = self + SHIFT;
        (moved - SHIFT, moved.bits() - SHIFT.to_bits())
    }

    /// [`nearest`](Self::nearest) with the `float` negated, to be added where that would be
    /// subtracted ([`super::functions`] subtracts no such difference).
    pub fn less_nearest(self) -> (Real<'m, M>, Whole<'m, M>) {
        let moved = self + SHIFT;
        (self.constant(SHIFT) - moved, moved.bits() - SHIFT.to_bits())
    }

    pub fn truncated(self) -> Whole<'m, M> {
        let (on, v) = (self.on, self.on.convert(CastOp::FPToUI, self.v));
        Whole { on, v }
    }

    /// `c[0] + self * (c[1] + self * ...)`.
    pub fn polynomial(self, c: &[f32]) -> Real<'m, M> {
        let (last, rest) = c.split_last().unwrap_or((&0.0, &[]));
        let last = self.constant(*last);
        rest.iter().rev().fold(last, |sum, &c| sum * self + c)
    }

    pub fn constant(self, v: f32) -> Real<'m, M> {
        let (on, v) = (self.on, self.on.real(v));
        Real { on, v }
    }
}

impl<'m, M: Machine> Neg for Real<'m, M> {
    type Output = Real<'m, M>;
    fn neg(self) -> Real<'m, M> {
        (self.bits() ^ 0x8000_0000).real()
    }
}

impl<'m, M: Machine> Whole<'m, M> {
    /// The `float` of these bits.
    pub fn real(self) -> Real<'m, M> {
        let (on, v) = (self.on, self.on.as_real(self.v));
        Real { on, v }
    }

    /// The `float` nearest the unsigned value.
    pub fn unsigned(self) -> Real<'m, M> {
        let (on, v) = (self.on, self.on.convert(CastOp::UIToFP, self.v));
        Real { on, v }
    }

    /// The `float` nearest the value in two's complement.
    pub fn signed(self) -> Real<'m, M> {
        let (on, v) = (self.on, self.on.convert(CastOp::SIToFP, self.v));
        Real { on, v }
    }

    pub fn constant(self, v: u32) -> Whole<'m, M> {
        let (on, v) = (self.on, self.on.whole(v));
        Whole { on, v }
    }

    fn compare(self, p: IntPredicate, b: Whole<'m, M>) -> Truth<'m, M> {
        let (on, v) = (self.on, self.on.compare(p, self.v, b.v));
        Truth { on, v }
    }

    pub fn eq(self, b: u32) -> Truth<'m, M> {
        self.compare(IntPredicate::Eq, self.constant(b))
    }

    pub fn same(self, b: Whole<'m, M>) -> Truth<'m, M> {
        self.compare(IntPredicate::Eq, b)
    }

    /// `self > b`, unsigned.
    pub fn over(self, b: u32) -> Truth<'m, M> {
        self.compare(IntPredicate::Ugt, self.constant(b))
    }

    /// `self > b`, unsigned.
    pub fn exceeds(self, b: Whole<'m, M>) -> Truth<'m, M> {
        self.compare(IntPredicate::Ugt, b)
    }

    /// `self < b`, unsigned.
    pub fn under(self, b: u32) -> Truth<'m, M> {
        self.compare(IntPredicate::Ult, self.constant(b))
    }

    /// `self < 0` in two's complement.
    pub fn negative(self) -> Truth<'m, M> {
        self.compare(IntPredicate::Slt, self.constant(0))
    }

    /// Whether bit 0 is set.
    pub fn odd(self) -> Truth<'m, M> {
        (self & 1).eq(1)
    }

    /// The `carried` words after `step(i, ..)` for each `i` below this count.
    pub fn times<const N: usize>(
        self,
        carried: [Whole<'m, M>; N],
        step: impl Fn(Whole<'m, M>, [Whole<'m, M>; N]) -> [Whole<'m, M>; N],
    ) -> [Whole<'m, M>; N] {
        let on = self.on;
        let after = on.repeat(self.v, &carried.map(|w| w.v), &mut |i, held| {
            let mut words = carried;
            for (word, &v) in words.iter_mut().zip(held) {
                word.v = v;
            }
            step(Whole { on, v: i }, words).map(|w| w.v).to_vec()
        });
        let mut words = carried;
        for (word, &v) in words.iter_mut().zip(&after) {
            word.v = v;
        }
        words
    }
}

impl<'m, M: Machine> Truth<'m, M> {
    pub fn pick(self, t: Real<'m, M>, f: Real<'m, M>) -> Real<'m, M> {
        let (on, v) = (self.on, self.on.pick(self.v, t.v, f.v, true));
        Real { on, v }
    }

    pub fn choose(self, t: Whole<'m, M>, f: Whole<'m, M>) -> Whole<'m, M> {
        let (on, v) = (self.on, self.on.pick(self.v, t.v, f.v, false));
        Whole { on, v }
    }
}

macro_rules! logic {
    ($($op:ident $f:ident $bin:ident),+) => {$(
        impl<'m, M: Machine> $op for Truth<'m, M> {
            type Output = Truth<'m, M>;
            fn $f(self, b: Self) -> Self {
                let (on, v) = (self.on, self.on.logic(BinOp::$bin, self.v, b.v));
                Truth { on, v }
            }
        }
    )+};
}
logic!(BitAnd bitand And, BitOr bitor Or, BitXor bitxor Xor);

impl<'m, M: Machine> Not for Whole<'m, M> {
    type Output = Whole<'m, M>;
    fn not(self) -> Whole<'m, M> {
        self ^ u32::MAX
    }
}
