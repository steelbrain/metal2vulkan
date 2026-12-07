//! The authored kernels (inline AIR text, for `llvm-as`) of Metal's `half` simdgroup sums and
//! products, and what Metal answers: the product's CPU-interpreter tests and the runtime's device
//! test both run them ([`module`]).
//!
//! Metal's `simd_sum` and `simd_product` of `half` operands are a tree of `half` operations: in
//! round `d` (1, 2, 4, 8, 16) each aligned block of `2d` lanes holds its lower and upper halves'
//! results combined and rounded to `half`, and a lane that takes no part counts as the operation's
//! identity. Measured on an M3 Max (macOS 27.0.1), fast math on and off alike, with our own MSL:
//! [`SUMS`] (potluck job m3-max-80839), [`PRODUCTS`] (m3-max-80879), and [`MASKED_SUMS`] and
//! [`MASKED_PRODUCTS`] (m3-max-80890). Each answer is that tree's on every vector; the `float`
//! result rounded once differs on five of the sums (`0x3c10` for `0x3c0f` on the first), four of
//! the products and ten of the 48 masked results, and the tree over the active lanes packed
//! together differs on three masked sums.
//!
//! - [`FULL`] (`half_simd_reductions`): one threadgroup of [`THREADS`] threads, eight
//!   simdgroups. Thread `t` takes [`SUM_OPERANDS`] and [`PRODUCT_OPERANDS`] of its simdgroup
//!   `t / 32` at its lane `t % 32` and writes `simd_sum`'s bits in the low half of its word and
//!   `simd_product`'s in the high half ([`full`]).
//! - [`MASKED`] (`half_simd_reductions_masked`): one threadgroup of `3 * THREADS` threads. Thread
//!   `t` takes [`SUM_OPERANDS`]'s value of thread `t % 256` and, where bit `lane` of
//!   [`MASKS`]`[t / 256]` is set, writes the sum and the product of that operand over those lanes
//!   as [`FULL`] does; every other thread writes `0xffff_ffff` ([`masked`]).
//! - [`QUADS`] (`half_quad_reductions`): one threadgroup of [`THREADS`] threads. Thread `t` takes
//!   entry `t` of [`SUM_OPERANDS`] and of [`PRODUCT_OPERANDS`] and writes [`QUAD_WORDS`] words
//!   ([`quads`]): its `quad_sum` and `quad_product`, its quad's inclusive and exclusive prefix sums,
//!   its quad's inclusive and exclusive prefix products, and the same four prefix operations over
//!   its simdgroup, each word a pair of `half` bits, low then high. Metal's quad answers are
//!   `(x0 op x1) op (x2 op x3)` and the lane-order chain over the quad's lanes, each operation
//!   rounded to `half`, the empty exclusive sum `-0` and product 1 (measured on all 256 threads,
//!   fast math on and off: m3-max-81130; the `float` result rounded once differs on 48 of the quad
//!   sums and 64 of the products). Metal's simdgroup prefix order is none this crate models (the
//!   lane-order chain, the Hillis and Steele scan and the `float` result rounded once each differ
//!   on 60 to 137 of the 256 threads), so [`quads`] does not answer those two words: they make
//!   the kernel a simdgroup user, which a device whose subgroups are narrower than a simdgroup
//!   runs on its emulated tier, quad operations included.

/// The full kernel.
pub const FULL: &str = "half_simd_reductions";
/// The masked kernel.
pub const MASKED: &str = "half_simd_reductions_masked";
/// The threads of [`FULL`]'s threadgroup: eight simdgroups.
pub const THREADS: u32 = 256;
/// The quad kernel.
pub const QUADS: &str = "half_quad_reductions";
/// The words each thread of [`QUADS`] writes.
pub const QUAD_WORDS: u32 = 5;

/// The `half` bits each simdgroup sums: a 1 among `2^-11`s (first and last lane), a cancellation,
/// `2048` and `-2048` among ones, and four vectors of mixed signs and exponents.
pub const SUM_OPERANDS: [[u16; 32]; 8] = [
    [
        0x3c00, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000,
        0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000,
        0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000,
    ],
    [
        0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000,
        0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000,
        0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000, 0x3c00,
    ],
    [
        0x63d0, 0xe3d0, 0x63d0, 0xe3d0, 0x63d0, 0xe3d0, 0x63d1, 0xe3d0, 0x63d1, 0xe3d0, 0x63d1,
        0xe3d0, 0x63d2, 0xe3d0, 0x63d2, 0xe3d0, 0x63d2, 0xe3d0, 0x63d2, 0xe3d0, 0x63d2, 0xe3d0,
        0x63d3, 0xe3d0, 0x63d3, 0xe3d0, 0x63d3, 0xe3d0, 0x63d4, 0xe3d0, 0x63d4, 0xe3d0,
    ],
    [
        0x6800, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00,
        0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0xe800, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00,
        0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00,
    ],
    [
        0x4f70, 0xc411, 0x3994, 0xceaa, 0x307c, 0xceb6, 0x3477, 0xcd6b, 0x476a, 0xc795, 0x42b3,
        0xb86f, 0x487b, 0xcd7d, 0x3c4e, 0xb9c2, 0x39e4, 0xc1b3, 0x47f8, 0xc841, 0x3fff, 0xc864,
        0x42bd, 0xc983, 0x3076, 0xc013, 0x4eb4, 0xb6d3, 0x3476, 0xc80b, 0x48ae, 0xb519,
    ],
    [
        0x45e3, 0xbdcc, 0x30e8, 0xc7cb, 0x4b7f, 0xc580, 0x4ebb, 0xc6df, 0x3c21, 0xbd66, 0x3b48,
        0xb3ba, 0x40e5, 0xc444, 0x372d, 0xb120, 0x3257, 0xbad7, 0x3f33, 0xc225, 0x34a7, 0xc045,
        0x3bfe, 0xc019, 0x4ad9, 0xb989, 0x44bc, 0xcf7f, 0x4cf3, 0xc3e4, 0x40d7, 0xcff5,
    ],
    [
        0x3d2e, 0xb651, 0x48a3, 0xbf2b, 0x4026, 0xbdf0, 0x4511, 0xbecf, 0x340a, 0xb578, 0x325b,
        0xc97d, 0x3acc, 0xbfa8, 0x4db7, 0xcab2, 0x4b53, 0xb0b5, 0x3605, 0xb9b9, 0x4da5, 0xbabc,
        0x3382, 0xbb9b, 0x421e, 0xb130, 0x3e73, 0xc412, 0x479d, 0xbb4c, 0x38da, 0xc575,
    ],
    [
        0x40b2, 0xd980, 0x4f25, 0xc3ab, 0x47d1, 0xc1e6, 0x4bda, 0xc21a, 0x5a83, 0xdbad, 0x564e,
        0xcc98, 0x3f90, 0xc18b, 0x504c, 0xcf58, 0x4c37, 0xd72d, 0x5ace, 0xbddd, 0x5057, 0xbda9,
        0x55a8, 0xbce9, 0x45a3, 0xd6e9, 0x4238, 0xcb6c, 0x49d3, 0xbc21, 0x3d18, 0xca78,
    ],
];

/// Metal's `simd_sum` of each vector of [`SUM_OPERANDS`].
pub const SUMS: [u16; 8] = [
    0x3c0f, 0x3c0f, 0x4b80, 0x4f40, 0xd238, 0xc57c, 0x51eb, 0x5124,
];

/// The `half` bits each simdgroup multiplies: `1 + 2^-10` in every lane, that and `1 - 2^-11` in
/// turn, three vectors of `1 + k 2^-10`, and three of magnitudes in `[0.75, 1.5)` of mixed signs.
pub const PRODUCT_OPERANDS: [[u16; 32]; 8] = [
    [
        0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01,
        0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01,
        0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01, 0x3c01,
    ],
    [
        0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01,
        0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff,
        0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff, 0x3c01, 0x3bff,
    ],
    [
        0x3c01, 0x3bfa, 0x3bf2, 0x3bf4, 0x3bf6, 0x3bfa, 0x3bf8, 0x3bf2, 0x3bf2, 0x3bfa, 0x3bf2,
        0x3c05, 0x3bf4, 0x3c03, 0x3bf0, 0x3bf2, 0x3bf8, 0x3c01, 0x3c02, 0x3bf4, 0x3c06, 0x3c01,
        0x3c07, 0x3c01, 0x3c08, 0x3c02, 0x3bf0, 0x3c04, 0x3bf6, 0x3c04, 0x3bf4, 0x3bfe,
    ],
    [
        0x3c06, 0x3c08, 0x3c04, 0x3c06, 0x3c07, 0x3c02, 0x3bfa, 0x3bfa, 0x3bf4, 0x3c06, 0x3c05,
        0x3bf6, 0x3bf8, 0x3c04, 0x3bf6, 0x3bfe, 0x3c02, 0x3bfc, 0x3bf4, 0x3c07, 0x3bf6, 0x3c05,
        0x3bfa, 0x3c05, 0x3c01, 0x3bf0, 0x3bf6, 0x3bf2, 0x3bf6, 0x3c07, 0x3c05, 0x3c05,
    ],
    [
        0x3c07, 0x3bf8, 0x3bfa, 0x3bf8, 0x3c00, 0x3c06, 0x3bf2, 0x3c06, 0x3bf6, 0x3bf0, 0x3c00,
        0x3bfc, 0x3bf2, 0x3bf0, 0x3c07, 0x3c05, 0x3bf0, 0x3c02, 0x3c00, 0x3bfa, 0x3bf8, 0x3bf4,
        0x3c06, 0x3bf2, 0x3c08, 0x3c06, 0x3bfa, 0x3bf6, 0x3c00, 0x3bfc, 0x3c08, 0x3c03,
    ],
    [
        0x3bb8, 0x3bd0, 0xbd43, 0xbccd, 0xba35, 0x3de2, 0xbc89, 0x3a23, 0xbaab, 0xbcbb, 0xba56,
        0xbaf0, 0xbdcb, 0x3b88, 0x3ae4, 0x3c3a, 0xbcfd, 0xba91, 0x3c90, 0x3b0d, 0x3cc9, 0xbc15,
        0x3ccf, 0xbda9, 0x3b6e, 0x3c3a, 0x3a1a, 0x3d68, 0x3b24, 0xbc11, 0xbd67, 0xbcb0,
    ],
    [
        0x3d3a, 0x3c7f, 0xbc34, 0xbc71, 0xbb70, 0x3c79, 0xbc35, 0x3cc6, 0xbb25, 0xbb95, 0xba13,
        0xbc58, 0xbac1, 0x3d14, 0x3bcc, 0x3d04, 0xbb3f, 0xba28, 0x3b0b, 0x3b76, 0x3cc5, 0xba53,
        0x3abc, 0xbca9, 0x3c95, 0x3a2d, 0x3d15, 0x3b33, 0x3b67, 0xbc07, 0xbd33, 0xbc98,
    ],
    [
        0x3c7b, 0x3dd1, 0xbc18, 0xbdd7, 0xba1b, 0x3c7e, 0xbd30, 0x3dd5, 0xbcac, 0xbc07, 0xbc65,
        0xbdbd, 0xbd48, 0x3ac6, 0x3dd4, 0x3d0c, 0xbd58, 0xbb80, 0x3b84, 0x3d76, 0x3ced, 0xba1f,
        0x3dd0, 0xbd0a, 0x3c04, 0x3cc6, 0x3c6d, 0x3b26, 0x3d1a, 0xbce0, 0xbc8d, 0xbc41,
    ],
];

/// Metal's `simd_product` of each vector of [`PRODUCT_OPERANDS`].
pub const PRODUCTS: [u16; 8] = [
    0x3c20, 0x3c00, 0x3b8e, 0x3c11, 0x3bd3, 0x43b1, 0x3e11, 0x55cb,
];

/// The active lanes of [`MASKED`]'s three cases: the odd lanes, lanes 5 to 27 but 16, and lanes 0,
/// 15, 16 and 31.
pub const MASKS: [u32; 3] = [0xaaaa_aaaa, 0x0ffe_ffe0, 0x8001_8001];

/// Metal's `simd_sum` of each vector of [`SUM_OPERANDS`] over the lanes of each of [`MASKS`].
pub const MASKED_SUMS: [[u16; 8]; 3] = [
    [
        0x2000, 0x3c07, 0xf3d0, 0x4c00, 0xd8c1, 0xd663, 0xd1a8, 0xe1c8,
    ],
    [
        0x2180, 0x2180, 0xe7c6, 0x4d80, 0xd272, 0xc3d4, 0x4d19, 0x5933,
    ],
    [
        0x3c01, 0x3c01, 0x3c00, 0x3c00, 0x4f5d, 0xce7a, 0xc1d0, 0xcdc7,
    ],
];

/// Metal's `simd_product` of each vector of [`SUM_OPERANDS`] over the lanes of each of [`MASKS`].
pub const MASKED_PRODUCTS: [[u16; 8]; 3] = [
    [
        0x0000, 0x0000, 0x7c00, 0x3c00, 0x7c00, 0x7c00, 0x51f1, 0x7c00,
    ],
    [
        0x0000, 0x0000, 0x7c00, 0x3c00, 0x7c00, 0x7c00, 0x611c, 0x7c00,
    ],
    [
        0x0000, 0x0000, 0x7c00, 0xfc00, 0x4506, 0x45f2, 0x656a, 0x7358,
    ],
];

/// What thread `t` of [`FULL`] writes.
pub fn full(t: u32) -> u32 {
    let v = (t / 32) as usize;
    u32::from(SUMS[v]) | (u32::from(PRODUCTS[v]) << 16)
}

/// What thread `t` of [`MASKED`] writes.
pub fn masked(t: u32) -> u32 {
    let (case, v, lane) = (
        (t / THREADS) as usize,
        ((t % THREADS) / 32) as usize,
        t % 32,
    );
    if (MASKS[case] >> lane) & 1 == 0 {
        return 0xffff_ffff;
    }
    u32::from(MASKED_SUMS[case][v]) | (u32::from(MASKED_PRODUCTS[case][v]) << 16)
}

/// Metal's word `w` of [`QUADS`]' output (thread `w / QUAD_WORDS`), where this crate models it:
/// the quad's reductions and prefix operations, each `half` operation rounded; `None` for the
/// simdgroup prefix operations' two words.
pub fn quads(w: u32) -> Option<u32> {
    let (t, k) = (w / QUAD_WORDS, w % QUAD_WORDS);
    let operand = |table: &[[u16; 32]; 8], u: u32| table[(u / 32) as usize][(u % 32) as usize];
    let base = t & !3;
    let lanes = |table| (base..base + 4).map(move |u| value(operand(table, u)));
    let tree = |table, op: Operation| {
        let x: Vec<f64> = lanes(table).collect();
        let (low, high) = (round(op(x[0], x[1])), round(op(x[2], x[3])));
        round(op(value(low), value(high)))
    };
    // The lane-order chain over the quad's lanes below the thread's (and its own when
    // `inclusive`), from the empty answer `empty`.
    let chain = |table, op: Operation, empty: u16, inclusive: bool| {
        let upto = (t - base) + u32::from(inclusive);
        lanes(table)
            .take(upto as usize)
            .fold(empty, |acc, x| round(op(value(acc), x)))
    };
    let (add, mul): (Operation, Operation) = (|a, b| a + b, |a, b| a * b);
    let pair = |low: u16, high: u16| u32::from(low) | (u32::from(high) << 16);
    match k {
        0 => Some(pair(tree(&SUM_OPERANDS, add), tree(&PRODUCT_OPERANDS, mul))),
        1 => Some(pair(
            chain(&SUM_OPERANDS, add, 0x8000, true),
            chain(&SUM_OPERANDS, add, 0x8000, false),
        )),
        2 => Some(pair(
            chain(&PRODUCT_OPERANDS, mul, 0x3c00, true),
            chain(&PRODUCT_OPERANDS, mul, 0x3c00, false),
        )),
        _ => None,
    }
}

/// [`QUADS`]' word `w` as `float` arithmetic rounded to `half` once gives it, where this crate
/// models it: each operation of [`quads`]' tree or lane-order chain in `f32` (the empty answers
/// `-0` and 1), and the result rounded to `half` at the end. The answer
/// `PrecisionNote::NativeHalfConversion` admits for a word fed by `half` arithmetic where a driver
/// computes the device's 16-bit operations in `float` (Intel's Windows driver 101.2145 on a UHD
/// Graphics 630: every half of these words Metal's or this one).
pub fn quads_once(w: u32) -> Option<u32> {
    let (t, k) = (w / QUAD_WORDS, w % QUAD_WORDS);
    let operand = |table: &[[u16; 32]; 8], u: u32| table[(u / 32) as usize][(u % 32) as usize];
    let base = t & !3;
    // A `half` is exact in `f32`.
    let lanes = |table| (base..base + 4).map(move |u| value(operand(table, u)) as f32);
    let tree = |table, op: FloatOperation| {
        let x: Vec<f32> = lanes(table).collect();
        round(f64::from(op(op(x[0], x[1]), op(x[2], x[3]))))
    };
    let chain = |table, op: FloatOperation, empty: f32, inclusive: bool| {
        let upto = (t - base) + u32::from(inclusive);
        round(f64::from(lanes(table).take(upto as usize).fold(empty, op)))
    };
    let (add, mul): (FloatOperation, FloatOperation) = (|a, b| a + b, |a, b| a * b);
    let pair = |low: u16, high: u16| u32::from(low) | (u32::from(high) << 16);
    match k {
        0 => Some(pair(tree(&SUM_OPERANDS, add), tree(&PRODUCT_OPERANDS, mul))),
        1 => Some(pair(
            chain(&SUM_OPERANDS, add, -0.0, true),
            chain(&SUM_OPERANDS, add, -0.0, false),
        )),
        2 => Some(pair(
            chain(&PRODUCT_OPERANDS, mul, 1.0, true),
            chain(&PRODUCT_OPERANDS, mul, 1.0, false),
        )),
        _ => None,
    }
}

/// A `half` operation of the model, on the operands' exact values.
type Operation = fn(f64, f64) -> f64;

/// A `float` operation of [`quads_once`], rounded to `f32`.
type FloatOperation = fn(f32, f32) -> f32;

/// The value of the `half` bits `h`.
pub fn value(h: u16) -> f64 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((h >> 10) & 0x1f), f64::from(h & 0x3ff));
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1024.0 + m) * 2f64.powi(e - 25),
    }
}

/// The bits of the `half` nearest `x`, ties to even, where `x` is exact in `f64` (a sum or product
/// of two `half` values is): a magnitude from 65520 up is the infinity of its sign.
pub fn round(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7e00;
    }
    if a == 0.0 {
        return sign;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    // The binade's exponent, no lower than the smallest normal's: a `half` there is a multiple of
    // `2^(e - 10)`.
    let binade = i32::try_from((a.to_bits() >> 52) & 0x7ff).unwrap_or(0) - 1023;
    let e = binade.max(-14);
    let units = (a * 2f64.powi(10 - e)).round_ties_even();
    let (e, units) = if units >= 2048.0 {
        (e + 1, units / 2.0)
    } else {
        (e, units)
    };
    let units = units as u16;
    if units < 1024 {
        // A denormal (or zero): the units are its bits.
        return sign | units;
    }
    let biased = u16::try_from(e + 15).unwrap_or(31);
    if biased >= 31 {
        return sign | 0x7c00;
    }
    sign | (biased << 10) | (units - 1024)
}

/// A table of `half` bits as an AIR constant array.
fn halves(table: &[[u16; 32]; 8]) -> String {
    let cells: Vec<String> = table
        .iter()
        .flatten()
        .map(|h| format!("half 0xH{h:04X}"))
        .collect();
    format!("[256 x half] [{}]", cells.join(", "))
}

/// [`QUADS`]' definition: ten operations on the thread's two operands, packed two to a word.
fn quads_function() -> String {
    const CALLS: [(&str, &str); 10] = [
        ("quad_sum", "x"),
        ("quad_product", "y"),
        ("quad_prefix_inclusive_sum", "x"),
        ("quad_prefix_exclusive_sum", "x"),
        ("quad_prefix_inclusive_product", "y"),
        ("quad_prefix_exclusive_product", "y"),
        ("simd_prefix_inclusive_sum", "x"),
        ("simd_prefix_exclusive_sum", "x"),
        ("simd_prefix_inclusive_product", "y"),
        ("simd_prefix_exclusive_product", "y"),
    ];
    let mut body = format!(
        "define void @{QUADS}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %out, i32 noundef %t) #0 {{\n\
  %i = zext i32 %t to i64\n\
  %px = getelementptr inbounds [256 x half], ptr addrspace(2) @sum_operands, i64 0, i64 %i\n\
  %x = load half, ptr addrspace(2) %px, align 2\n\
  %py = getelementptr inbounds [256 x half], ptr addrspace(2) @product_operands, i64 0, i64 %i\n\
  %y = load half, ptr addrspace(2) %py, align 2\n\
  %base = mul i64 %i, {QUAD_WORDS}\n"
    );
    for (n, (op, operand)) in CALLS.iter().enumerate() {
        body.push_str(&format!(
            "  %r{n} = tail call half @air.{op}.f16(half %{operand}) #1\n\
  %b{n} = bitcast half %r{n} to i16\n\
  %z{n} = zext i16 %b{n} to i32\n"
        ));
    }
    for k in 0..CALLS.len() / 2 {
        let (low, high) = (2 * k, 2 * k + 1);
        body.push_str(&format!(
            "  %h{k} = shl i32 %z{high}, 16\n\
  %w{k} = or i32 %z{low}, %h{k}\n\
  %at{k} = add i64 %base, {k}\n\
  %o{k} = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %at{k}\n\
  store i32 %w{k}, ptr addrspace(1) %o{k}, align 4\n"
        ));
    }
    body.push_str("  ret void\n}\n\n");
    for (op, _) in CALLS {
        body.push_str(&format!("declare half @air.{op}.f16(half) #1\n"));
    }
    body
}

/// The module holding [`FULL`], [`MASKED`] and [`QUADS`].
pub fn module() -> String {
    let masks: Vec<String> = MASKS.iter().map(|m| format!("i32 {}", *m as i32)).collect();
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@sum_operands = internal addrspace(2) constant {sums}, align 2
@product_operands = internal addrspace(2) constant {products}, align 2
@masks = internal addrspace(2) constant [3 x i32] [{masks}], align 4

define void @{FULL}(ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %t) #0 {{
  %i = zext i32 %t to i64
  %px = getelementptr inbounds [256 x half], ptr addrspace(2) @sum_operands, i64 0, i64 %i
  %x = load half, ptr addrspace(2) %px, align 2
  %py = getelementptr inbounds [256 x half], ptr addrspace(2) @product_operands, i64 0, i64 %i
  %y = load half, ptr addrspace(2) %py, align 2
  %s = tail call half @air.simd_sum.f16(half %x) #1
  %p = tail call half @air.simd_product.f16(half %y) #1
  %sb = bitcast half %s to i16
  %pb = bitcast half %p to i16
  %sw = zext i16 %sb to i32
  %pw = zext i16 %pb to i32
  %ph = shl i32 %pw, 16
  %w = or i32 %sw, %ph
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %w, ptr addrspace(1) %o, align 4
  ret void
}}

define void @{MASKED}(ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %t, i32 noundef %lane) #0 {{
entry:
  %i = zext i32 %t to i64
  %v = and i32 %t, 255
  %vi = zext i32 %v to i64
  %px = getelementptr inbounds [256 x half], ptr addrspace(2) @sum_operands, i64 0, i64 %vi
  %x = load half, ptr addrspace(2) %px, align 2
  %case = lshr i32 %t, 8
  %ci = zext i32 %case to i64
  %pm = getelementptr inbounds [3 x i32], ptr addrspace(2) @masks, i64 0, i64 %ci
  %m = load i32, ptr addrspace(2) %pm, align 4
  %shifted = lshr i32 %m, %lane
  %bit = and i32 %shifted, 1
  %on = icmp ne i32 %bit, 0
  br i1 %on, label %active, label %done

active:
  %s = tail call half @air.simd_sum.f16(half %x) #1
  %p = tail call half @air.simd_product.f16(half %x) #1
  %sb = bitcast half %s to i16
  %pb = bitcast half %p to i16
  %sw = zext i16 %sb to i32
  %pw = zext i16 %pb to i32
  %ph = shl i32 %pw, 16
  %w = or i32 %sw, %ph
  br label %done

done:
  %r = phi i32 [ %w, %active ], [ -1, %entry ]
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %r, ptr addrspace(1) %o, align 4
  ret void
}}

declare half @air.simd_sum.f16(half) #1
declare half @air.simd_product.f16(half) #1

{quads}
attributes #0 = {{ convergent mustprogress nounwind willreturn }}
attributes #1 = {{ convergent mustprogress nounwind willreturn }}

!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}
!air.kernel = !{{!9, !21, !23}}
!air.version = !{{!19}}
!air.language_version = !{{!20}}

!0 = !{{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}}
!1 = !{{i32 1, !"wchar_size", i32 4}}
!2 = !{{i32 7, !"frame-pointer", i32 2}}
!3 = !{{i32 7, !"air.max_device_buffers", i32 31}}
!4 = !{{i32 7, !"air.max_constant_buffers", i32 31}}
!5 = !{{i32 7, !"air.max_threadgroup_buffers", i32 31}}
!6 = !{{i32 7, !"air.max_textures", i32 128}}
!7 = !{{i32 7, !"air.max_read_write_textures", i32 8}}
!8 = !{{i32 7, !"air.max_samplers", i32 16}}
!9 = !{{ptr @{FULL}, !10, !11}}
!10 = !{{}}
!11 = !{{!12, !13}}
!12 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!13 = !{{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!14 = !{{i32 2, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}}
!19 = !{{i32 2, i32 8, i32 0}}
!20 = !{{!"Metal", i32 4, i32 0, i32 0}}
!21 = !{{ptr @{MASKED}, !10, !22}}
!22 = !{{!12, !13, !14}}
!23 = !{{ptr @{QUADS}, !10, !11}}
"#,
        sums = halves(&SUM_OPERANDS),
        products = halves(&PRODUCT_OPERANDS),
        masks = masks.join(", "),
        quads = quads_function(),
    )
}
