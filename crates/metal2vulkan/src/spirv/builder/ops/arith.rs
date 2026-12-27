//! Arithmetic, bitwise, logical, comparison, linear-algebra, select, and bit-field constructors.

use crate::spirv::builder::function::FunctionBuilder;
use crate::spirv::builder::ops::{err, Num};
use crate::spirv::error::{BResult, OperandRule};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, ConstKind, Constant, Contraction, ConvOp, Inst, Type, UnOp, ValueOrigin,
};

/// Whose sign a signed remainder takes ([`FunctionBuilder::signed_remainder`]): the dividend's, as
/// LLVM's `srem` and Metal's `%` (SPIR-V's `OpSRem`), or the divisor's (`OpSMod`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemainderSign {
    Dividend,
    Divisor,
}

/// The 64-bit constants a 32-bit immediate holds and a driver may read as negative there
/// ([`FunctionBuilder::sum_by_words`]).
const MISREAD: std::ops::Range<u64> = 1 << 31..1 << 32;

impl FunctionBuilder<'_> {
    /// A unary operation. Result types: `IsNan`/`IsInf` give `bool` of the operand's component
    /// count, `Any`/`All` a `bool`, everything else the operand's type.
    pub fn unary(&mut self, op: UnOp, a: Value) -> BResult<Value> {
        let o = op.to_spirv();
        let ty = match op {
            UnOp::SNegate | UnOp::Not => self.want(o, 0, a, Num::is_int)?.ty,
            UnOp::FNegate => self.want(o, 0, a, Num::is_float)?.ty,
            UnOp::LogicalNot => self.want(o, 0, a, Num::is_bool)?.ty,
            UnOp::BitReverse | UnOp::BitCount => {
                // Vulkan: the base must be 32-bit (VUID-StandaloneSpirv-Base-04781).
                let x = self.want(o, 0, a, Num::is_int)?;
                if x.width != 32 {
                    return Err(err(o, OperandRule::Width(0)));
                }
                x.ty
            }
            UnOp::QuantizeToF16 => {
                let x = self.want(o, 0, a, Num::is_float)?;
                if x.width != 32 {
                    return Err(err(o, OperandRule::Width(0)));
                }
                x.ty
            }
            UnOp::IsNan | UnOp::IsInf => {
                let x = self.want(o, 0, a, Num::is_float)?;
                self.bool_ty(x.n)?
            }
            UnOp::Any | UnOp::All => {
                self.want(o, 0, a, |n| n.is_bool() && n.is_vector())?;
                self.bool_ty(1)?
            }
            UnOp::CopyObject => {
                let ty = self.value_ty(a)?;
                let f = *self.mb().types().facts(ty)?;
                if !f.whole_data() {
                    return Err(err(o, OperandRule::Category(0)));
                }
                ty
            }
        };
        self.emit(Inst::Unary { op, a }, ty)
    }

    /// A binary operation. Integer arithmetic and bitwise operations take integers of equal width
    /// and component count (signedness may differ) and give the first operand's type; float
    /// arithmetic takes two operands of one float type; shifts take integer operands of equal
    /// component count and give the base's type; comparisons give `bool` of the operands'
    /// component count; extended arithmetic gives `struct { T, T }`; `VectorTimesScalar` gives the
    /// vector's type and `Dot` the component type.
    pub fn binary(&mut self, op: BinOp, a: Value, b: Value) -> BResult<Value> {
        self.binary_with(op, a, b, Contraction::Allowed)
    }

    /// [`binary`](Self::binary) of float arithmetic decorated `NoContraction`: the device rounds
    /// the operation on its own and never fuses it with another. `op` must allow the decoration
    /// ([`BinOp::allows_no_contraction`]).
    ///
    /// A multiply (`FMul`) is an `OpFMul` decorated `NoContraction`, which the device rounds once.
    pub fn binary_no_contraction(&mut self, op: BinOp, a: Value, b: Value) -> BResult<Value> {
        self.binary_with(op, a, b, Contraction::Forbidden)
    }

    /// A binary operation with contraction `contract` (see [`binary`](Self::binary)).
    pub fn binary_with(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        contract: Contraction,
    ) -> BResult<Value> {
        let o = op.to_spirv();
        if contract == Contraction::Forbidden && !op.allows_no_contraction() {
            return Err(err(o, OperandRule::NoContraction));
        }
        let mismatch = err(o, OperandRule::Mismatch(1));
        let ty = match op {
            BinOp::IAdd
            | BinOp::ISub
            | BinOp::IMul
            | BinOp::UDiv
            | BinOp::SDiv
            | BinOp::UMod
            | BinOp::BitwiseOr
            | BinOp::BitwiseXor
            | BinOp::BitwiseAnd => {
                // The result has the first operand's type; `OpUDiv`/`OpUMod` require an unsigned
                // result type (found by the P9a spirv-val sweep).
                let unsigned = matches!(op, BinOp::UDiv | BinOp::UMod);
                let x = self.want(o, 0, a, |n| n.is_int() && (n.is_uint() || !unsigned))?;
                let y = self.want(o, 1, b, Num::is_int)?;
                if !x.same_shape(&y) {
                    return Err(mismatch);
                }
                x.ty
            }
            BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv | BinOp::FRem => {
                let x = self.want(o, 0, a, Num::is_float)?;
                if self.value_ty(b)? != x.ty {
                    return Err(mismatch);
                }
                x.ty
            }
            BinOp::ShiftRightLogical | BinOp::ShiftRightArithmetic | BinOp::ShiftLeftLogical => {
                let x = self.want(o, 0, a, Num::is_int)?;
                let y = self.want(o, 1, b, Num::is_int)?;
                if x.n != y.n {
                    return Err(mismatch);
                }
                x.ty
            }
            BinOp::LogicalEqual | BinOp::LogicalNotEqual | BinOp::LogicalOr | BinOp::LogicalAnd => {
                let x = self.want(o, 0, a, Num::is_bool)?;
                if self.value_ty(b)? != x.ty {
                    return Err(mismatch);
                }
                x.ty
            }
            BinOp::IEqual
            | BinOp::INotEqual
            | BinOp::UGreaterThan
            | BinOp::SGreaterThan
            | BinOp::UGreaterThanEqual
            | BinOp::SGreaterThanEqual
            | BinOp::ULessThan
            | BinOp::SLessThan
            | BinOp::ULessThanEqual
            | BinOp::SLessThanEqual => {
                let x = self.want(o, 0, a, Num::is_int)?;
                let y = self.want(o, 1, b, Num::is_int)?;
                if !x.same_shape(&y) {
                    return Err(mismatch);
                }
                self.bool_ty(x.n)?
            }
            BinOp::FOrdEqual
            | BinOp::FUnordEqual
            | BinOp::FOrdNotEqual
            | BinOp::FUnordNotEqual
            | BinOp::FOrdLessThan
            | BinOp::FUnordLessThan
            | BinOp::FOrdGreaterThan
            | BinOp::FUnordGreaterThan
            | BinOp::FOrdLessThanEqual
            | BinOp::FUnordLessThanEqual
            | BinOp::FOrdGreaterThanEqual
            | BinOp::FUnordGreaterThanEqual => {
                let x = self.want(o, 0, a, Num::is_float)?;
                if self.value_ty(b)? != x.ty {
                    return Err(mismatch);
                }
                self.bool_ty(x.n)?
            }
            BinOp::IAddCarry | BinOp::UMulExtended | BinOp::SMulExtended => {
                // The struct members, and so both operands, share one type; all but
                // `SMulExtended` require it unsigned.
                let unsigned = op != BinOp::SMulExtended;
                let x = self.want(o, 0, a, |n| n.is_int() && (n.is_uint() || !unsigned))?;
                if self.value_ty(b)? != x.ty {
                    return Err(mismatch);
                }
                self.module().ty(Type::Struct {
                    members: [x.ty, x.ty].into(),
                    layout: None,
                })?
            }
            BinOp::VectorTimesScalar => {
                let x = self.want(o, 0, a, |n| n.is_float() && n.is_vector())?;
                if self.value_ty(b)? != x.elem {
                    return Err(mismatch);
                }
                x.ty
            }
            BinOp::Dot => {
                let x = self.want(o, 0, a, |n| n.is_float() && n.is_vector())?;
                if self.value_ty(b)? != x.ty {
                    return Err(mismatch);
                }
                x.elem
            }
        };
        if let Some(r) = self.fold_binary(op, a, b, ty)? {
            return Ok(r);
        }
        if matches!(op, BinOp::UMulExtended | BinOp::SMulExtended)
            && self.num(a)?.is_some_and(|n| n.width == 64)
        {
            return self.long_product(op, a, b, ty);
        }
        if matches!(op, BinOp::IAdd | BinOp::ISub) {
            if let Some(r) = self.sum_by_words(op, a, b)? {
                return Ok(r);
            }
        }
        if matches!(op, BinOp::FMul | BinOp::VectorTimesScalar) {
            if let Some(r) = self.product_by_positive_zeros(op, a, b, contract)? {
                return Ok(r);
            }
        }
        self.emit(Inst::Binary { op, a, b, contract }, ty)
    }

    /// The sum or difference `op` of 64-bit integers `a` and `b` where a lane adds a constant in
    /// `[2^31, 2^32)`, or subtracts one or its negative: each lane by its words
    /// ([`add_words`](Self::add_words)), on every device. `None` for any other operands.
    ///
    /// Such a constant fits in 32 bits, and AMD's driver for Windows reads the 32-bit immediate of a
    /// 64-bit add as signed, so an address it added 2^31 to was 4 GiB low.
    fn sum_by_words(&mut self, op: BinOp, a: Value, b: Value) -> BResult<Option<Value>> {
        let x = self.want(op.to_spirv(), 0, a, Num::is_int)?;
        if x.width != 64 {
            return Ok(None);
        }
        let (v, mut lanes) = match (self.const_lanes(b)?, self.const_lanes(a)?) {
            (Some(lanes), _) => (a, lanes),
            (None, Some(lanes)) if op == BinOp::IAdd => (b, lanes),
            _ => return Ok(None),
        };
        let mut misread = lanes.iter().any(|k| MISREAD.contains(k));
        if op == BinOp::ISub {
            lanes.iter_mut().for_each(|k| *k = k.wrapping_neg());
            misread |= lanes.iter().any(|k| MISREAD.contains(k));
        }
        if !misread {
            return Ok(None);
        }
        let u32_ = self.uint_ty(32)?;
        let uvec2 = self.vec_of(u32_, 2)?;
        let mut sums = Vec::with_capacity(lanes.len());
        for (i, k) in (0u32..).zip(&lanes) {
            let lane = match x.is_vector() {
                true => self.composite_extract(v, &[i])?,
                false => v,
            };
            let words = self.convert(ConvOp::Bitcast, lane, uvec2)?;
            let lo = self.composite_extract(words, &[0])?;
            let hi = self.composite_extract(words, &[1])?;
            let hi = match (k >> 32) as u32 {
                0 => hi,
                high => {
                    let high = self.u32_value(high)?;
                    self.binary(BinOp::IAdd, hi, high)?
                }
            };
            let low = self.u32_value(*k as u32)?;
            let sum = self.add_words([lo, hi], low)?;
            sums.push(self.convert(ConvOp::Bitcast, sum, x.elem)?);
        }
        match x.is_vector() {
            true => self.composite_construct(x.ty, &sums).map(Some),
            false => Ok(sums.pop()),
        }
    }

    /// The words (a `uvec2`, low word first) of the 64-bit integer whose words are the `u32`s `lo`
    /// and `hi` plus the `u32` `offset` read as unsigned: the offset added to the low word and the
    /// carry to the high word, so no 64-bit add takes a constant. One `OpIAddCarry`, its two
    /// words, one add of the carry, and the words joined.
    pub(crate) fn add_words(&mut self, [lo, hi]: [Value; 2], offset: Value) -> BResult<Value> {
        let sum = self.binary(BinOp::IAddCarry, lo, offset)?;
        let lo = self.composite_extract(sum, &[0])?;
        let carry = self.composite_extract(sum, &[1])?;
        let hi = self.binary(BinOp::IAdd, hi, carry)?;
        let u32_ = self.uint_ty(32)?;
        let uvec2 = self.vec_of(u32_, 2)?;
        self.composite_construct(uvec2, &[lo, hi])
    }

    /// The bits of each lane of `v`, when it is a plain integer scalar or vector constant.
    fn const_lanes(&self, v: Value) -> BResult<Option<Vec<u64>>> {
        let ValueOrigin::Const(c) = self.origin(v)? else {
            return Ok(None);
        };
        let consts = self.mb().consts();
        Ok(match &consts.get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => Some(vec![bits.0]),
            ConstKind::Plain(Constant::Composite { parts, .. }) => (parts.iter())
                .map(|p| consts.scalar_bits(*p).map(|b| b.0))
                .collect(),
            _ => None,
        })
    }

    /// `OpUMulExtended` or `OpSMulExtended` (`op`) of the 64-bit lanes `a` and `b`, of the struct type
    /// `ty`: the exact product of each lane of two constants as two constants, and of every other lane
    /// from its halves ([`mul_extended_from_halves`](Self::mul_extended_from_halves)).
    ///
    /// NVIDIA's Linux driver (615.71.09 on an RTX 5080) computes the sums and shifts of the halves of
    /// two constants wrongly, beside a computed lane too: 0x7ffffffdfffffffe for the high word of the
    /// most `u64` squared.
    fn long_product(&mut self, op: BinOp, a: Value, b: Value, ty: TypeId) -> BResult<Value> {
        let x = self.want(op.to_spirv(), 0, a, Num::is_int)?;
        let (xs, ys) = (self.long_lanes(a)?, self.long_lanes(b)?);
        let products: Vec<Option<u128>> = (xs.into_iter().zip(ys))
            .take(usize::from(x.n))
            .map(|(x, y)| {
                let (x, y) = (x?, y?);
                Some(match op {
                    BinOp::SMulExtended => (i128::from(x as i64) * i128::from(y as i64)) as u128,
                    _ => u128::from(x) * u128::from(y),
                })
            })
            .collect();
        if products.iter().all(Option::is_none) {
            return self.mul_extended_from_halves(op, a, b, ty);
        }
        let word = |product: u128, half: u32| ConstBits((product >> (64 * half)) as u64);
        let mut words = Vec::with_capacity(2);
        if let Some(products) = products.iter().copied().collect::<Option<Vec<u128>>>() {
            for half in 0..2 {
                let mut lanes = Vec::with_capacity(products.len());
                for &product in &products {
                    let (ty, bits) = (x.elem, word(product, half));
                    lanes.push(self.module().constant(Constant::Scalar { ty, bits })?);
                }
                let all = match lanes[..] {
                    [one] if !x.is_vector() => one,
                    _ => {
                        let (ty, parts) = (x.ty, lanes.into());
                        self.module().constant(Constant::Composite { ty, parts })?
                    }
                };
                words.push(self.module().const_value(all)?);
            }
            return self.composite_construct(ty, &words);
        }
        let computed = self.mul_extended_from_halves(op, a, b, ty)?;
        for half in 0..2 {
            let mut all = self.composite_extract(computed, &[half])?;
            for (lane, product) in (0u32..).zip(&products) {
                let Some(product) = *product else { continue };
                let (ty, bits) = (x.elem, word(product, half));
                let k = self.module().constant(Constant::Scalar { ty, bits })?;
                let k = self.module().const_value(k)?;
                all = self.composite_insert(k, all, &[lane])?;
            }
            words.push(all);
        }
        self.composite_construct(ty, &words)
    }

    /// `OpUMulExtended` or `OpSMulExtended` (`op`) of the 64-bit lanes `a` and `b`, of the struct
    /// type `ty`: the exact 128-bit product of each lane from four 32-bit `OpUMulExtended` of the
    /// operands' halves, summed in 64-bit adds and shifts, its low and high words put together as
    /// the instruction's struct. Signed, the high word is then corrected by subtracting each
    /// operand where the other is negative (the product of the two's complement patterns read
    /// unsigned exceeds the signed product's by `2^64` times each such operand).
    ///
    /// No 64-bit `MulExtended` is emitted: Intel's Windows driver
    /// (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS` 101.2145 on the UHD Graphics 630) answers garbage
    /// high words for both, different from run to run, while its 32-bit forms and its 64-bit
    /// divisions are exact there.
    fn mul_extended_from_halves(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        ty: TypeId,
    ) -> BResult<Value> {
        let x = self.want(op.to_spirv(), 0, a, Num::is_int)?;
        let u64_ = self.uint_ty(64)?;
        let u32_ = self.uint_ty(32)?;
        let (wide, narrow) = (self.vec_of(u64_, x.n)?, self.vec_of(u32_, x.n)?);
        let splat = |fb: &mut Self, bits: u64| -> BResult<Value> {
            let s = fb.module().constant(Constant::Scalar {
                ty: u64_,
                bits: ConstBits(bits),
            })?;
            let c = match x.n {
                1 => s,
                n => fb.module().constant(Constant::Composite {
                    ty: wide,
                    parts: vec![s; usize::from(n)].into(),
                })?,
            };
            fb.module().const_value(c)
        };
        let as_wide = |fb: &mut Self, v: Value| -> BResult<Value> {
            match fb.value_ty(v)? == wide {
                true => Ok(v),
                false => fb.convert(ConvOp::Bitcast, v, wide),
            }
        };
        let (a, b) = (as_wide(self, a)?, as_wide(self, b)?);
        let k32 = splat(self, 32)?;
        let halves = |fb: &mut Self, v: Value| -> BResult<(Value, Value)> {
            let low = fb.convert(ConvOp::UConvert, v, narrow)?;
            let top = fb.binary(BinOp::ShiftRightLogical, v, k32)?;
            let high = fb.convert(ConvOp::UConvert, top, narrow)?;
            Ok((low, high))
        };
        let (a0, a1) = halves(self, a)?;
        let (b0, b1) = halves(self, b)?;
        // Each 32-bit product's words, widened to 64 bits.
        let product = |fb: &mut Self, l: Value, r: Value| -> BResult<(Value, Value)> {
            let p = fb.binary(BinOp::UMulExtended, l, r)?;
            let low = fb.composite_extract(p, &[0])?;
            let high = fb.composite_extract(p, &[1])?;
            Ok((
                fb.convert(ConvOp::UConvert, low, wide)?,
                fb.convert(ConvOp::UConvert, high, wide)?,
            ))
        };
        let (lo00, hi00) = product(self, a0, b0)?;
        let (lo01, hi01) = product(self, a0, b1)?;
        let (lo10, hi10) = product(self, a1, b0)?;
        let (lo11, hi11) = product(self, a1, b1)?;
        // Bits 32 to 63 of the product and their carry (below `3 * 2^32`, so no wrap).
        let mid = self.binary(BinOp::IAdd, hi00, lo01)?;
        let mid = self.binary(BinOp::IAdd, mid, lo10)?;
        let mid_up = self.binary(BinOp::ShiftLeftLogical, mid, k32)?;
        let low = self.binary(BinOp::BitwiseOr, lo00, mid_up)?;
        let carry = self.binary(BinOp::ShiftRightLogical, mid, k32)?;
        let top = self.binary(BinOp::ShiftLeftLogical, hi11, k32)?;
        let high = self.binary(BinOp::IAdd, hi01, hi10)?;
        let high = self.binary(BinOp::IAdd, high, lo11)?;
        let high = self.binary(BinOp::IAdd, high, carry)?;
        let mut high = self.binary(BinOp::IAdd, high, top)?;
        if op == BinOp::SMulExtended {
            let k63 = splat(self, 63)?;
            let zero = splat(self, 0)?;
            for (sign_of, other) in [(a, b), (b, a)] {
                let sign = self.binary(BinOp::ShiftRightLogical, sign_of, k63)?;
                let negative = self.binary(BinOp::INotEqual, sign, zero)?;
                let less = self.select(negative, other, zero)?;
                high = self.binary(BinOp::ISub, high, less)?;
            }
        }
        let back = |fb: &mut Self, v: Value| -> BResult<Value> {
            match x.ty == wide {
                true => Ok(v),
                false => fb.convert(ConvOp::Bitcast, v, x.ty),
            }
        };
        let (low, high) = (back(self, low)?, back(self, high)?);
        self.composite_construct(ty, &[low, high])
    }

    /// The product `op` of `a` and `b` where one of them is an `f32` constant with a `-0.0`
    /// component, on every device: the product by that constant with each such component `+0.0`
    /// (an `OpFMul`), negated in those components of the result
    /// (`OpFNegate`, and an `OpVectorShuffle` of the product and its negation where only some
    /// components are). `-(x · +0)` is `x · (−0)` for every `x`; a NaN's sign is the device's
    /// either way. So no product the module emits has a `-0.0` factor beside a `+0.0` one, which a
    /// driver may compile as one multiply (ANV's `brw` backend, Mesa 26.2.6, kept the first of two
    /// products of one value by `+0.0` and `-0.0` and stored its result for both). `None` where
    /// neither factor is such a constant.
    fn product_by_positive_zeros(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        contract: Contraction,
    ) -> BResult<Option<Value>> {
        for (index, factor) in [(1, b), (0, a)] {
            let Some(negative) = self.negative_zero_components(factor)? else {
                continue;
            };
            let positive = self.positive_zeros(factor, &negative)?;
            let (x, y) = if index == 1 {
                (a, positive)
            } else {
                (positive, b)
            };
            // The positive factor has no `-0.0` component, so this takes the module's form.
            let product = self.binary_with(op, x, y, contract)?;
            let negated = self.unary(UnOp::FNegate, product)?;
            // A scalar factor of `OpVectorTimesScalar` scales every component.
            if negative.iter().all(|n| *n) {
                return Ok(Some(negated));
            }
            // A vector's components, at most four: the negation's are numbered after them.
            let len = negative.len() as u32;
            let pick: Vec<u32> = (0..len)
                .zip(&negative)
                .map(|(i, n)| if *n { len + i } else { i })
                .collect();
            return self.vector_shuffle(product, negated, &pick).map(Some);
        }
        Ok(None)
    }

    /// Which components of `v` are `-0.0`, when `v` is a plain `f32` scalar or vector constant
    /// with at least one; `None` otherwise.
    fn negative_zero_components(&self, v: Value) -> BResult<Option<Vec<bool>>> {
        const NEGATIVE_ZERO: u64 = 0x8000_0000;
        let ValueOrigin::Const(c) = self.origin(v)? else {
            return Ok(None);
        };
        let Some(n) = self.num(v)? else {
            return Ok(None);
        };
        if !n.is_float() || n.width != 32 {
            return Ok(None);
        }
        let consts = self.mb().consts();
        let negative = match &consts.get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => vec![bits.0 == NEGATIVE_ZERO],
            ConstKind::Plain(Constant::Composite { parts, .. }) => parts
                .iter()
                .map(|p| consts.scalar_bits(*p).is_some_and(|b| b.0 == NEGATIVE_ZERO))
                .collect(),
            _ => return Ok(None),
        };
        Ok(negative.contains(&true).then_some(negative))
    }

    /// The constant `v` (a plain `f32` scalar or vector constant) with its components where
    /// `negative` holds made `+0.0`.
    fn positive_zeros(&mut self, v: Value, negative: &[bool]) -> BResult<Value> {
        let ValueOrigin::Const(c) = self.origin(v)? else {
            return Ok(v);
        };
        let def = self.mb().consts().get(c)?.clone();
        let positive = match def.kind {
            ConstKind::Plain(Constant::Scalar { ty, .. }) => Constant::Scalar {
                ty,
                bits: ConstBits(0),
            },
            ConstKind::Plain(Constant::Composite { ty, parts }) => {
                let elem = self.want(crate::spv::Op::FMul, 0, v, Num::is_float)?.elem;
                let zero = self.module().constant(Constant::Scalar {
                    ty: elem,
                    bits: ConstBits(0),
                })?;
                let parts = parts
                    .iter()
                    .zip(negative)
                    .map(|(p, n)| if *n { zero } else { *p })
                    .collect();
                Constant::Composite { ty, parts }
            }
            _ => return Ok(v),
        };
        let id = self.module().constant(positive)?;
        self.module().const_value(id)
    }

    /// The value of `v` when it is a plain `bool` constant.
    pub fn const_bool(&self, v: Value) -> BResult<Option<bool>> {
        Ok(match self.scalar_const(v)? {
            Some((b, 1, _)) => Some(b != 0),
            _ => None,
        })
    }

    /// The plain scalar constant bits and width of `v` (a `bool` is width 1), if it is one.
    fn scalar_const(&self, v: Value) -> BResult<Option<(u64, u8, bool)>> {
        let ValueOrigin::Const(c) = self.origin(v)? else {
            return Ok(None);
        };
        let def = self.mb().consts().get(c)?;
        let bits = match &def.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => bits.0,
            ConstKind::Plain(Constant::Null { .. }) => 0,
            _ => return Ok(None),
        };
        Ok(match self.mb().types().get(def.ty)? {
            Type::Bool => Some((bits, 1, false)),
            Type::Int { width, signed } => Some((bits, *width, *signed)),
            _ => None,
        })
    }

    /// `op` on scalar integer or `bool` constants `a` and `b`, computed at translation time as
    /// the device computes it: integer arithmetic wraps at the operands' width, a shift folds only
    /// by less than the width (a wider shift's result is undefined, so it is left to the device),
    /// and divisions are not folded. `None` when either operand is not such a constant or `op` does
    /// not fold.
    fn fold_binary(&mut self, op: BinOp, a: Value, b: Value, ty: TypeId) -> BResult<Option<Value>> {
        let (Some((x, w, _)), Some((y, _, _))) = (self.scalar_const(a)?, self.scalar_const(b)?)
        else {
            return Ok(None);
        };
        let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let sx = |v: u64| -> i64 {
            if w >= 64 {
                v as i64
            } else {
                ((v << (64 - u32::from(w))) as i64) >> (64 - u32::from(w))
            }
        };
        let flag = |c: bool| Some(u64::from(c));
        let r = match op {
            BinOp::IAdd => Some(x.wrapping_add(y) & mask),
            BinOp::ISub => Some(x.wrapping_sub(y) & mask),
            BinOp::IMul => Some(x.wrapping_mul(y) & mask),
            BinOp::BitwiseAnd => Some(x & y),
            BinOp::BitwiseOr => Some(x | y),
            BinOp::BitwiseXor => Some(x ^ y),
            BinOp::ShiftLeftLogical if y < u64::from(w) => Some((x << y) & mask),
            BinOp::ShiftRightLogical if y < u64::from(w) => Some(x >> y),
            BinOp::ShiftRightArithmetic if y < u64::from(w) => Some((sx(x) >> y) as u64 & mask),
            BinOp::IEqual | BinOp::LogicalEqual => flag(x == y),
            BinOp::INotEqual | BinOp::LogicalNotEqual => flag(x != y),
            BinOp::UGreaterThan => flag(x > y),
            BinOp::UGreaterThanEqual => flag(x >= y),
            BinOp::ULessThan => flag(x < y),
            BinOp::ULessThanEqual => flag(x <= y),
            BinOp::SGreaterThan => flag(sx(x) > sx(y)),
            BinOp::SGreaterThanEqual => flag(sx(x) >= sx(y)),
            BinOp::SLessThan => flag(sx(x) < sx(y)),
            BinOp::SLessThanEqual => flag(sx(x) <= sx(y)),
            BinOp::LogicalAnd => flag(x != 0 && y != 0),
            BinOp::LogicalOr => flag(x != 0 || y != 0),
            _ => None,
        };
        let Some(r) = r else {
            return Ok(None);
        };
        let c = self.module().constant(Constant::Scalar {
            ty,
            bits: ConstBits(r),
        })?;
        self.module().const_value(c).map(Some)
    }

    /// The signed remainder of integer `a` by `b` (scalars or vectors of one shape; the result has
    /// `a`'s type) with the sign of `sign`'s operand, defined for operands of every sign on every
    /// device: the unsigned remainder (`OpUMod`) of the operands' magnitudes, negated where the
    /// dividend is negative, and for [`RemainderSign::Divisor`] then moved by the divisor where it
    /// is not zero and the operands' signs differ. Vulkan makes `OpSRem` and `OpSMod` poison for a
    /// negative operand unless the device enables `maintenance8`, so the builder emits neither. A
    /// magnitude is the operand negated where it is negative, read unsigned, so the most negative
    /// value's is `2^(w-1)` and its remainder by -1 is 0; a scalar constant's is computed here. A
    /// zero divisor gives the device's `OpUMod` by zero; Metal leaves that undefined too.
    pub fn signed_remainder(&mut self, a: Value, b: Value, sign: RemainderSign) -> BResult<Value> {
        const OP: crate::spv::Op = crate::spv::Op::UMod;
        let x = self.want(OP, 0, a, Num::is_int)?;
        let y = self.want(OP, 1, b, Num::is_int)?;
        if !x.same_shape(&y) {
            return Err(err(OP, OperandRule::Mismatch(1)));
        }
        let u = self.uint_ty(x.width)?;
        let u = self.vec_of(u, x.n)?;
        let unsigned = |fb: &mut Self, v: Value| -> BResult<Value> {
            match fb.value_ty(v)? == u {
                true => Ok(v),
                false => fb.convert(ConvOp::Bitcast, v, u),
            }
        };
        let (a, b) = (unsigned(self, a)?, unsigned(self, b)?);
        let zero = self.module().constant(Constant::Null { ty: u })?;
        let zero = self.module().const_value(zero)?;
        let (ma, na) = self.magnitude(a, zero)?;
        let (mb, nb) = self.magnitude(b, zero)?;
        let r = self.binary(BinOp::UMod, ma, mb)?;
        let negated = self.unary(UnOp::SNegate, r)?;
        let mut out = self.select(na, negated, r)?;
        if sign == RemainderSign::Divisor {
            let nonzero = self.binary(BinOp::INotEqual, r, zero)?;
            let differ = match self.const_bool(nb)? {
                Some(false) => na,
                Some(true) => self.unary(UnOp::LogicalNot, na)?,
                None => self.binary(BinOp::LogicalNotEqual, na, nb)?,
            };
            let moved = self.binary(BinOp::LogicalAnd, nonzero, differ)?;
            let sum = self.binary(BinOp::IAdd, out, b)?;
            out = self.select(moved, sum, out)?;
        }
        match x.ty == u {
            true => Ok(out),
            false => self.convert(ConvOp::Bitcast, out, x.ty),
        }
    }

    /// The magnitude of integer `v` (of an unsigned type), read unsigned, and whether `v` is
    /// negative read signed (`zero` is `v`'s type's zero); computed here where `v` is a scalar
    /// constant.
    fn magnitude(&mut self, v: Value, zero: Value) -> BResult<(Value, Value)> {
        if let Some((bits, width, _)) = self.scalar_const(v)? {
            let mask = if width >= 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let negative = (bits >> (width - 1)) & 1 == 1;
            let m = match negative {
                true => bits.wrapping_neg() & mask,
                false => bits,
            };
            let ty = self.value_ty(v)?;
            let m = self.module().constant(Constant::Scalar {
                ty,
                bits: ConstBits(m),
            })?;
            let bool_ = self.bool_ty(1)?;
            let n = self.module().constant(Constant::Scalar {
                ty: bool_,
                bits: ConstBits(u64::from(negative)),
            })?;
            return Ok((self.module().const_value(m)?, self.module().const_value(n)?));
        }
        let negative = self.binary(BinOp::SLessThan, v, zero)?;
        let negated = self.unary(UnOp::SNegate, v)?;
        Ok((self.select(negative, negated, v)?, negative))
    }

    /// `OpSelect`: `cond` is a `bool` or a `bool` vector with the objects' component count; the
    /// objects share one data type (no opaque value or logical pointer). Result: that type.
    pub fn select(&mut self, cond: Value, t: Value, f: Value) -> BResult<Value> {
        const OP: crate::spv::Op = crate::spv::Op::Select;
        let c = self.want(OP, 0, cond, Num::is_bool)?;
        let ty = self.value_ty(t)?;
        let facts = *self.mb().types().facts(ty)?;
        if !facts.whole_data() {
            return Err(err(OP, OperandRule::Category(1)));
        }
        if self.value_ty(f)? != ty {
            return Err(err(OP, OperandRule::Mismatch(2)));
        }
        if c.is_vector() {
            match self.num_of(ty)? {
                Some(x) if x.n == c.n => {}
                _ => return Err(err(OP, OperandRule::Mismatch(0))),
            }
        }
        // A constant condition selects at translation time.
        if let Some((b, 1, _)) = self.scalar_const(cond)? {
            return Ok(if b != 0 { t } else { f });
        }
        self.emit(Inst::Select { cond, t, f }, ty)
    }

    /// `OpBitFieldInsert`: `base` and `insert` share one 32-bit integer type (Vulkan), `offset`
    /// and `count` are integer scalars. Result: the base's type.
    pub fn bit_field_insert(
        &mut self,
        base: Value,
        insert: Value,
        offset: Value,
        count: Value,
    ) -> BResult<Value> {
        const OP: crate::spv::Op = crate::spv::Op::BitFieldInsert;
        let ty = self.bit_field_base(OP, base)?;
        if self.value_ty(insert)? != ty {
            return Err(err(OP, OperandRule::Mismatch(1)));
        }
        self.want(OP, 2, offset, |n| n.is_int() && n.is_scalar())?;
        self.want(OP, 3, count, |n| n.is_int() && n.is_scalar())?;
        self.emit(
            Inst::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            },
            ty,
        )
    }

    /// `OpBitFieldSExtract` (`signed`) or `OpBitFieldUExtract`: `base` is a 32-bit integer scalar
    /// or vector (Vulkan), `offset` and `count` integer scalars. Result: the base's type.
    pub fn bit_field_extract(
        &mut self,
        signed: bool,
        base: Value,
        offset: Value,
        count: Value,
    ) -> BResult<Value> {
        let op = if signed {
            crate::spv::Op::BitFieldSExtract
        } else {
            crate::spv::Op::BitFieldUExtract
        };
        let ty = self.bit_field_base(op, base)?;
        self.want(op, 1, offset, |n| n.is_int() && n.is_scalar())?;
        self.want(op, 2, count, |n| n.is_int() && n.is_scalar())?;
        self.emit(
            Inst::BitFieldExtract {
                signed,
                base,
                offset,
                count,
            },
            ty,
        )
    }

    fn bit_field_base(&self, op: crate::spv::Op, base: Value) -> BResult<TypeId> {
        let x = self.want(op, 0, base, Num::is_int)?;
        if x.width != 32 {
            return Err(err(op, OperandRule::Width(0)));
        }
        Ok(x.ty)
    }
}
