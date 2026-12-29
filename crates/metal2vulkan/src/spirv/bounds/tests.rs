//! Which integers the pass takes for ones whose bound the compiler misreads, and that what it writes
//! holds to the verifier.

use super::*;
use crate::budget::Budget;
use crate::memory::views::{declare_at, read_word};
use crate::pipeline::testing::buffer_slot;
use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ir::{ExecMode, ExecModel, MemAccess};
use crate::spirv::verify::verify;

/// A hash's constant: 2^32 over the golden ratio, odd.
const GOLDEN: u32 = 0x9E37_79B1;

/// What a kernel of one number `x` computes. `top(n)` is `n >> 28 < 12`: a bound of `n` below
/// `0xD0000000` decides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// `top(x * c)`.
    Shifted(u32),
    /// `x * c >> 28`, which nothing reads.
    Unread(u32),
    /// `x * c & 15`.
    Masked(u32),
    /// `(x * c >> by) + 1 & mask`.
    Place(u32, u32, u32),
    /// `top(x * c + 3)`.
    BehindASum(u32),
    /// `(x * c + 3) & 15`.
    SumMasked(u32),
    /// `x * c < k`.
    Below(u32, u32),
    /// `top(x * c * 5)`, whose second product is the one shifted.
    TwoProducts(u32),
    /// `1 << (x * c >> 28) < k`.
    ShiftedBy(u32, u32),
    /// `(x * c >> 28) * by`.
    ShiftedTimes(u32, u32),
    /// A variable holds `x * c`, and `top` reads it.
    Kept(u32),
    /// A variable holds `x * c`, and nothing reads it.
    KeptUnread(u32),
    /// `array[x * c >> 28]` of so many elements.
    Element(u32, u32),
    /// The buffer's word `x * c + add`.
    Address(u32, u32),
    /// Two lanes of `Shifted`, by 8 and by `c`.
    Lanes(u32),
    /// `top(x * c << 3)`.
    ShiftedUp(u32),
    /// `top((x + c) * 24)`.
    SumTimes(u32),
    /// `top(x * y)`, neither a constant.
    TwoNumbers,
    /// `top(x * y)` with `c` in the variable of `y`.
    ByAVariable(u32),
    /// `for (i = 0; i != 4; ++i) top(x * (i * c))`.
    ByACounter(u32),
    /// `top(uint(ulong(x) * c))`.
    LowWord(u64),
}

/// `v >> 28 < 12`.
fn top(f: &mut FunctionBuilder<'_>, v: Value) -> BResult<()> {
    let (by, k) = (f.u32_const(28)?, f.u32_const(12)?);
    let (by, k) = (f.module().const_value(by)?, f.module().const_value(k)?);
    let high = f.binary(BinOp::ShiftRightLogical, v, by)?;
    f.binary(BinOp::ULessThan, high, k)?;
    Ok(())
}

/// `for (i = 0; i != 4; ++i) top(x * (i * by))`.
fn counted(f: &mut FunctionBuilder<'_>, x: Value, by: u32) -> BResult<()> {
    let word = f.module().uint_ty(32)?;
    let zero = f.u32_const(0)?;
    let i = f.local_var(word, Some(zero))?;
    let i = f.var_ptr(i)?;
    f.loop_(
        &mut (),
        LoopSpec::default(),
        Box::new(move |f, _, lc| {
            let mut c = |bits| {
                let c = f.u32_const(bits)?;
                f.module().const_value(c)
            };
            let (one, four, by) = (c(1)?, c(4)?, c(by)?);
            let trip = f.load(i, MemAccess::default())?;
            let done = f.binary(BinOp::IEqual, trip, four)?;
            f.if_(
                &mut (),
                done,
                Box::new(|f, _| {
                    lc.break_(f)?;
                    Ok(ArmEnd::Exits)
                }),
                None,
            )?;
            let by = f.binary(BinOp::IMul, trip, by)?;
            let p = f.binary(BinOp::IMul, x, by)?;
            top(f, p)?;
            let next = f.binary(BinOp::IAdd, trip, one)?;
            f.store(i, next, MemAccess::default())
        }),
    )
}

/// A module of a kernel that computes `way`.
fn kernel(way: Way) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let given = declare_at(&mut b, buffer_slot(0)).expect("given");
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let word = f.module().uint_ty(32)?;
        let zero = f.u32_const(0)?;
        let zero = f.module().const_value(zero)?;
        let var = f.local_var(word, None)?;
        let var = f.var_ptr(var)?;
        let x = read_word(f, given, zero)?;
        let c = |f: &mut FunctionBuilder<'_>, ty, bits: u32| {
            let bits = ConstBits(u64::from(bits));
            let c = f.module().constant(Constant::Scalar { ty, bits })?;
            f.module().const_value(c)
        };
        let product = |f: &mut FunctionBuilder<'_>, by: u32| {
            let by = c(f, word, by)?;
            f.binary(BinOp::IMul, x, by)
        };
        let (three, fifteen, high) = (c(f, word, 3)?, c(f, word, 15)?, c(f, word, 28)?);
        match way {
            Way::Shifted(by) => {
                let p = product(f, by)?;
                top(f, p)?;
            }
            Way::Unread(by) => {
                let p = product(f, by)?;
                f.binary(BinOp::ShiftRightLogical, p, high)?;
            }
            Way::Place(by, down, mask) => {
                let (p, one) = (product(f, by)?, c(f, word, 1)?);
                let (down, mask) = (c(f, word, down)?, c(f, word, mask)?);
                let p = f.binary(BinOp::ShiftRightLogical, p, down)?;
                let p = f.binary(BinOp::IAdd, p, one)?;
                f.binary(BinOp::BitwiseAnd, p, mask)?;
            }
            Way::ShiftedBy(by, k) => {
                let (p, one, k) = (product(f, by)?, c(f, word, 1)?, c(f, word, k)?);
                let p = f.binary(BinOp::ShiftRightLogical, p, high)?;
                let p = f.binary(BinOp::ShiftLeftLogical, one, p)?;
                f.binary(BinOp::ULessThan, p, k)?;
            }
            Way::ShiftedTimes(by, times) => {
                let (p, times) = (product(f, by)?, c(f, word, times)?);
                let p = f.binary(BinOp::ShiftRightLogical, p, high)?;
                f.binary(BinOp::IMul, p, times)?;
            }
            Way::Element(by, len) => {
                let len = f.u32_const(len)?;
                let array = f.module().ty(Type::Array {
                    elem: word,
                    len,
                    stride: None,
                })?;
                let array = f.local_var(array, None)?;
                let array = f.var_ptr(array)?;
                let p = product(f, by)?;
                let p = f.binary(BinOp::ShiftRightLogical, p, high)?;
                let place = f.access_chain(array, &[p])?;
                f.load(place, MemAccess::default())?;
            }
            Way::Address(by, add) => {
                let (p, add) = (product(f, by)?, c(f, word, add)?);
                let at = f.binary(BinOp::IAdd, p, add)?;
                read_word(f, given, at)?;
            }
            Way::Masked(by) => {
                let p = product(f, by)?;
                f.binary(BinOp::BitwiseAnd, p, fifteen)?;
            }
            Way::BehindASum(by) | Way::SumMasked(by) => {
                let p = product(f, by)?;
                let sum = f.binary(BinOp::IAdd, p, three)?;
                match way {
                    Way::SumMasked(_) => f.binary(BinOp::BitwiseAnd, sum, fifteen)?,
                    _ => return top(f, sum).and_then(|()| f.ret(None)),
                };
            }
            Way::Below(by, k) => {
                let (p, k) = (product(f, by)?, c(f, word, k)?);
                f.binary(BinOp::ULessThan, p, k)?;
            }
            Way::TwoProducts(by) => {
                let (p, five) = (product(f, by)?, c(f, word, 5)?);
                let p = f.binary(BinOp::IMul, five, p)?;
                top(f, p)?;
            }
            Way::Kept(by) | Way::KeptUnread(by) => {
                let p = product(f, by)?;
                f.store(var, p, MemAccess::default())?;
                if way == Way::Kept(by) {
                    let p = f.load(var, MemAccess::default())?;
                    top(f, p)?;
                }
            }
            Way::Lanes(by) => {
                let ty = f.module().ty(Type::Vector { elem: word, len: 2 })?;
                let mut both = |parts: [u32; 2]| -> BResult<Value> {
                    let mut ids = Vec::new();
                    for bits in parts {
                        let bits = ConstBits(u64::from(bits));
                        ids.push(f.module().constant(Constant::Scalar { ty: word, bits })?);
                    }
                    let parts = ids.into();
                    let c = f.module().constant(Constant::Composite { ty, parts })?;
                    f.module().const_value(c)
                };
                let (by, high, k) = (both([8, by])?, both([28, 28])?, both([12, 12])?);
                let xs = f.composite_construct(ty, &[x, x])?;
                let p = f.binary(BinOp::IMul, xs, by)?;
                let p = f.binary(BinOp::ShiftRightLogical, p, high)?;
                f.binary(BinOp::ULessThan, p, k)?;
            }
            Way::ShiftedUp(by) => {
                let p = product(f, by)?;
                let p = f.binary(BinOp::ShiftLeftLogical, p, three)?;
                top(f, p)?;
            }
            Way::SumTimes(by) => {
                let (by, times) = (c(f, word, by)?, c(f, word, 24)?);
                let sum = f.binary(BinOp::IAdd, x, by)?;
                let p = f.binary(BinOp::IMul, sum, times)?;
                top(f, p)?;
            }
            Way::TwoNumbers => {
                let y = f.unary(UnOp::Not, x)?;
                let p = f.binary(BinOp::IMul, x, y)?;
                top(f, p)?;
            }
            Way::ByAVariable(by) => {
                let by = c(f, word, by)?;
                f.store(var, by, MemAccess::default())?;
                let y = f.load(var, MemAccess::default())?;
                let p = f.binary(BinOp::IMul, x, y)?;
                top(f, p)?;
            }
            Way::ByACounter(by) => counted(f, x, by)?,
            Way::LowWord(by) => {
                let long = f.module().uint_ty(64)?;
                let bits = ConstBits(by);
                let by = f.module().constant(Constant::Scalar { ty: long, bits })?;
                let by = f.module().const_value(by)?;
                let x = f.convert(ConvOp::UConvert, x, long)?;
                let p = f.binary(BinOp::IMul, x, by)?;
                let p = f.convert(ConvOp::UConvert, p, word)?;
                top(f, p)?;
            }
        }
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    b.finalize().expect("finalize")
}

/// A product by a constant is changed where the largest multiple of it below 2^32 is 2^16 or more
/// below the largest such product, and a bound as low as that decides something wrongly. One by what
/// the compiler may find to be such a constant is changed, and of two products in a row the last one.
#[test]
fn a_product_whose_bound_is_misread_and_read_is_written_without_one() {
    let p = crate::pipeline::testing::profile("intel-irisxe-rplp-anv").expect("profile");
    for (way, wanted) in [
        (Way::Shifted(GOLDEN), 1),
        (Way::Shifted(12), 0),
        // The largest multiple of 24 is less than 2^16 below the largest such product.
        (Way::Shifted(24), 0),
        (Way::Shifted(65_535), 0),
        (Way::Shifted(65_539), 0),
        (Way::Shifted(1 << 20), 0),
        (Way::Shifted(5 << 29), 1),
        // The largest multiple is `0xFF000000`, and `0xFF << 20` is no less than `12 << 28`.
        (Way::Shifted(24 << 20), 0),
        (Way::Shifted(u32::MAX), 0),
        (Way::Unread(GOLDEN), 0),
        (Way::Masked(GOLDEN), 0),
        (Way::Place(GOLDEN, 28, 15), 1),
        // With a bound of 20 the sum has no bit 32.
        (Way::Place(GOLDEN, 27, 32), 1),
        (Way::Place(GOLDEN, 28, 31), 0),
        (Way::Place(GOLDEN, 28, 7), 0),
        (Way::Place(GOLDEN, 16, 255), 0),
        (Way::Place(GOLDEN, 16, 0xFFFF), 1),
        (Way::BehindASum(GOLDEN), 1),
        (Way::SumMasked(GOLDEN), 0),
        (Way::Below(GOLDEN, 195), 0),
        (Way::Below(GOLDEN, 1 << 31), 0),
        (Way::Below(GOLDEN, 0xA000_0000), 1),
        (Way::TwoProducts(GOLDEN), 1),
        (Way::TwoProducts(20_000), 1),
        (Way::TwoProducts(24), 0),
        (Way::ShiftedBy(GOLDEN, 4096), 1),
        // A bound of 16 bits, or a product of them.
        (Way::ShiftedTimes(GOLDEN, 5), 0),
        (Way::ShiftedTimes(GOLDEN, 5000), 1),
        (Way::Kept(GOLDEN), 1),
        (Way::KeptUnread(GOLDEN), 0),
        (Way::Element(GOLDEN, 16), 1),
        (Way::Element(GOLDEN, 8), 0),
        (Way::Address(GOLDEN, 3), 1),
        (Way::Address(24, 3), 0),
        (Way::Lanes(GOLDEN), 1),
        (Way::Lanes(4), 0),
        (Way::ShiftedUp(GOLDEN), 1),
        (Way::ShiftedUp(20_000), 1),
        (Way::ShiftedUp(1 << 20), 0),
        (Way::ShiftedUp(5), 0),
        (Way::SumTimes(4), 0),
        (Way::TwoNumbers, 0),
        (Way::ByAVariable(GOLDEN), 1),
        (Way::ByAVariable(24), 0),
        (Way::ByACounter(GOLDEN), 1),
        (Way::ByACounter(24), 0),
        (Way::LowWord(0xFF51_AFD7_9E37_79B1), 1),
        (Way::LowWord(0xFF51_AFD7_ED55_8CCD), 0),
        (Way::LowWord(0xFF51_AFD7_0000_0000), 0),
    ] {
        let mut m = kernel(way);
        let before = format!("{m:?}");
        let mut meter = Meter::new(&Budget::default());
        let kept = meter.ledger();
        let changed = hide_misread(&mut m, &mut meter).expect("pass");
        assert_eq!(changed, wanted, "{way:?}");
        assert_eq!(
            meter.ledger(),
            kept,
            "{way:?}: what the pass held is released"
        );
        if wanted == 0 {
            assert_eq!(format!("{m:?}"), before, "{way:?}");
            continue;
        }
        m.rederive().expect("rederive");
        verify(&m, &p, &mut meter).unwrap_or_else(|e| panic!("{way:?}: {e}"));
    }
}

/// The largest multiple of `c` that 32 bits hold is the largest product by `c`, or it is not: held
/// against a search of the products nearest 2^32.
#[test]
fn the_products_whose_bound_is_misread_are_those_a_search_finds() {
    let hashes = [
        GOLDEN,
        0x9E37_79B8,
        16_777_619,
        1_103_515_245,
        1 << 31,
        u32::MAX,
    ];
    for c in (0..200).chain(hashes) {
        // The products by `c` are the multiples of its lowest bit.
        let most = match c.isolate_lowest_one() {
            0 => 0,
            step => u32::MAX - (step - 1),
        };
        let bound = u32::MAX.checked_div(c).map_or(0, |n| n * c);
        assert_eq!(too_low(c), most - bound >= SMALL, "{c:#x}");
    }
}
