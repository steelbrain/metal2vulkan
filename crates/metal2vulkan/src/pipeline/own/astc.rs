//! The kernel that unpacks ASTC blocks into plain texels
//! ([`OwnKernel::AstcUnpack`](super::OwnKernel::AstcUnpack)), for a consumer that keeps a texture
//! of an LDR or `_sRGB` ASTC format on a device without the format: the blocks in a buffer, and
//! beside them the image shaders read, which a copy fills from the texels.
//!
//! The decode is `bind::astc_decode`'s, which Metal's recorded texels hold, worked in 32-bit
//! integers; one invocation decodes one block and writes its texels. The dispatch's parameters
//! ([`UnpackBlock`](super::UnpackBlock)) say the footprint and the profile, so one pipeline serves every format.
//! A texel is four bytes, the codes of its red, green, blue and alpha over 255:
//!
//! - of an `_sRGB` format the code Metal takes through its sRGB table, `C >> 8` of the 16-bit
//!   interpolation result `C`, to be read as an `_SRGB` image's;
//! - of an LDR one the code nearest Metal's 12-bit value `(C >> 4) / 4095`, at most `1 / 510` from
//!   it.
//!
//! **An error block and a void-extent one** take no way of their own: they are a block of one
//! partition whose two endpoints are the one colour, with a weight grid of one weight and no
//! encoded value to read. Every number worked out of an error block's bits stays inside its array
//! all the same: indices are clamped, and each loop's count is one the block's checks bound.

use super::unpack::{
    self, bin, bits, both, each_while, either, eq, four, lanes, le_signed, least, lt, ne, pick,
    put, vec4, Array, Place, Var, E, V,
};
use crate::bind::astc_decode::{Range, COLOR_RANGES, WEIGHT_RANGES};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, TypedModule, UnOp};

// ---------------------------------------------------------------------------------------------
// The integer sequence encoding.

/// What the kernel takes of a range of values, as one word: how a value's low bits spread
/// (`multiplier` and `shift`), what a trit or a quint adds (`digit`), its low bits, and whether a
/// trit (1), a quint (2) or neither is on top. `bind::astc_decode`'s bit patterns are all
/// `x * multiplier | x >> shift`, of all the low bits `x` where they stand alone, else of those
/// above the lowest.
const fn ranged(range: Range, [multiplier, shift, digit]: [u32; 3]) -> u32 {
    let base = match range.base {
        3 => 1,
        5 => 2,
        _ => 0,
    };
    multiplier | shift << 9 | digit << 14 | range.bits << 22 | base << 26
}

/// No bit of the value is left by it.
const NONE: u32 = 31;

/// The word of a colour endpoint's range of 6 levels or more.
const fn color_word(range: Range) -> u32 {
    let how = match (range.base, range.bits) {
        (3, 1) => [0, NONE, 204],
        (3, 2) => [0b1_0001_0110, NONE, 93],
        (3, 3) => [0b1000_0101, NONE, 44],
        (3, 4) => [0b100_0001, NONE, 22],
        (3, 5) => [1 << 5, 2, 11],
        (3, _) => [1 << 4, 4, 5],
        (5, 1) => [0, NONE, 113],
        (5, 2) => [0b1_0000_1100, NONE, 54],
        (5, 3) => [0b1000_0010, 1, 26],
        (5, 4) => [1 << 6, 1, 13],
        (5, _) => [1 << 5, 3, 6],
        (_, 3) => [0b10_0100, 1, 0],
        (_, 4) => [0b1_0001, NONE, 0],
        (_, 5) => [1 << 3, 2, 0],
        (_, 6) => [1 << 2, 4, 0],
        (_, 7) => [1 << 1, 6, 0],
        _ => [1, NONE, 0],
    };
    ranged(range, how)
}

/// The word of a weight's range.
const fn weight_word(range: Range) -> u32 {
    let how = match (range.base, range.bits) {
        (3, 0) => [0, NONE, 126],
        (3, 1) => [0, NONE, 50],
        (3, 2) => [0b100_0101, NONE, 23],
        (3, _) => [0b10_0001, NONE, 11],
        (5, 0) => [0, NONE, 63],
        (5, 1) => [0, NONE, 28],
        (5, _) => [0b100_0010, NONE, 13],
        (_, 1) => [0b11_1111, NONE, 0],
        (_, 2) => [0b1_0101, NONE, 0],
        (_, 3) => [0b1001, NONE, 0],
        (_, 4) => [1 << 2, 2, 0],
        _ => [1 << 1, 4, 0],
    };
    ranged(range, how)
}

/// The parts of a range's word.
#[derive(Clone, Copy)]
struct Ranged {
    multiplier: V,
    shift: V,
    digit: V,
    bits: V,
    trits: V,
    quints: V,
    /// Neither.
    plain: V,
}

impl Ranged {
    fn of(fb: &mut FunctionBuilder<'_>, word: V) -> BResult<Ranged> {
        let base = put(fb, bits(word, 26, 2))?;
        Ok(Ranged {
            multiplier: put(fb, bits(word, 0, 9))?,
            shift: put(fb, bits(word, 9, 5))?,
            digit: put(fb, bits(word, 14, 8))?,
            bits: put(fb, bits(word, 22, 4))?,
            trits: put(fb, eq(base, 1))?,
            quints: put(fb, eq(base, 2))?,
            plain: put(fb, eq(base, 0))?,
        })
    }

    /// The bits the trits and quints of `count` values take, `count` 64 at most.
    fn digits(fb: &mut FunctionBuilder<'_>, count: V) -> BResult<[V; 2]> {
        // ceil(8 count / 5) and ceil(7 count / 3).
        Ok([
            put(fb, ((count * 8 + 4) * 205) >> 10)?,
            put(fb, ((count * 7 + 2) * 171) >> 9)?,
        ])
    }

    /// The value of low bits `m` under the digit `d` (0 where the range has none), unquantized: a
    /// colour's of 0 to 255, a weight's of 0 to 64.
    fn unquantized(self, fb: &mut FunctionBuilder<'_>, [m, d]: [V; 2], weight: bool) -> BResult<V> {
        // The bits kept of a value of low bits alone, the xor of an odd value, and the bit of it
        // that stays on top.
        let (kept, odd, top) = match weight {
            true => (0x3F, 0x7F, 0x20),
            false => (0xFF, 0x1FF, 0x80),
        };
        let x = put(fb, pick(self.plain, m, m >> 1))?;
        let spread = put(fb, (x * self.multiplier) | (x >> self.shift))?;
        let a = put(fb, (m & 1) * odd)?;
        let sum = d * self.digit + spread;
        let sum = match weight {
            // A lone trit or quint rounds.
            true => sum + pick(eq(self.bits, 0), 2, 0),
            false => sum,
        };
        let t = put(
            fb,
            pick(self.plain, spread & kept, a & top | (sum ^ a) >> 2),
        )?;
        match weight {
            true => put(fb, t + pick(lt(32, t), 1, 0)),
            false => Ok(t),
        }
    }
}

/// The five trits of a trit block's 8 bits `t`, four bits apart, the first lowest.
fn trits(fb: &mut FunctionBuilder<'_>, t: V) -> BResult<V> {
    let high = put(fb, eq(bits(t, 2, 3), 7))?;
    let two = put(fb, eq(bits(t, 5, 2), 3))?;
    let c = put(fb, pick(high, bits(t, 5, 3) << 2 | t & 3, t & 0x1F))?;
    let t4 = put(fb, pick(either(high, two), 2, bits(t, 7, 1)))?;
    let t3 = pick(two, bits(t, 7, 1), bits(t, 5, 2));
    let t3 = put(fb, pick(high, 2, t3))?;
    let low = put(fb, eq(c & 3, 3))?;
    let mid = put(fb, eq(bits(c, 2, 2), 3))?;
    // `t2` with `t1`, and the two bits `t0` is made of.
    let t2 = put(fb, pick(either(low, mid), 2, bits(c, 4, 1)))?;
    let t1 = pick(mid, 2, bits(c, 2, 2));
    let t1 = put(fb, pick(low, bits(c, 4, 1), t1))?;
    let pair = put(fb, pick(low, bits(c, 2, 2), c & 3))?;
    // Its low bit counts only without its high one.
    let t0 = put(fb, pair & (pair >> 1 ^ 3))?;
    put(fb, t0 | t1 << 4 | t2 << 8 | t3 << 12 | t4 << 16)
}

/// The three quints of a quint block's 7 bits `q`, four bits apart, the first lowest.
fn quints(fb: &mut FunctionBuilder<'_>, q: V) -> BResult<V> {
    let ones = put(fb, eq(bits(q, 1, 2), 3))?;
    let fours = put(fb, both(ones, eq(bits(q, 5, 2), 0)))?;
    let odd = put(fb, q & 1)?;
    // Two fours: the third is `q0 : q4 & !q0 : q3 & !q0`.
    let third = pick(eq(odd, 1), 4, bits(q, 3, 2));
    let both_fours = put(fb, third << 8 | 0x44)?;
    let c = pick(
        ones,
        bits(q, 3, 2) << 3 | (bits(q, 5, 2) ^ 3) << 1 | odd,
        q & 0x1F,
    );
    let c = put(fb, c)?;
    let q2 = put(fb, pick(ones, 4, bits(q, 5, 2)))?;
    let five = put(fb, eq(c & 7, 5))?;
    let q1 = put(fb, pick(five, 4, bits(c, 3, 2)))?;
    let q0 = put(fb, pick(five, bits(c, 3, 2), c & 7))?;
    put(fb, pick(fours, both_fours, q0 | q1 << 4 | q2 << 8))
}

/// The 128 bits `v`, its lowest word first, shifted down by `by`, 1 to 31.
fn shifted(fb: &mut FunctionBuilder<'_>, v: V, by: V) -> BResult<V> {
    let zeros = put(fb, four(0))?;
    let above = V(fb.vector_shuffle(v.0, zeros.0, &[1, 2, 3, 4])?);
    let back = put(fb, E::K(32) - by)?;
    put(fb, v >> four(by) | above << four(back))
}

/// The lowest `n` bits of the 128 bits `v`, the others 0.
fn lowest(fb: &mut FunctionBuilder<'_>, v: V, n: V) -> BResult<V> {
    let mut masks = Vec::with_capacity(4);
    for word in 0..4 {
        let (from, to) = (32 * word, 32 * word + 32);
        let part = pick(lt(from, n), (E::K(1) << (n & 31)) - 1, 0);
        masks.push(pick(lt(n, to), part, u32::MAX));
    }
    let mut lanes = masks.into_iter();
    let mut lane = || lanes.next().unwrap_or(E::K(0));
    let mask = vec4(fb, [lane(), lane(), lane(), lane()])?;
    put(fb, v & mask)
}

/// The `count` values of `range` the 128 bits `stream` encode from its lowest on (its bits past the
/// encoding's are zeros), unquantized into `out`, which has room for four more.
fn sequence(
    fb: &mut FunctionBuilder<'_>,
    (stream, range, count): (V, Ranged, V),
    weight: bool,
    out: Array,
) -> BResult<()> {
    // Five values share the 8 bits of a trit block, three the 7 of a quint block: after each
    // value's own bits come some of the block's. A block of quints is read with two more values,
    // which the next block's take the place of.
    let mut widths = Vec::with_capacity(5);
    let mut steps = Vec::with_capacity(5);
    for (trits, quints) in [(2, 3), (2, 2), (1, 2), (2, 1), (1, 1)] {
        let width = put(fb, pick(range.trits, trits, pick(range.quints, quints, 0)))?;
        steps.push(put(fb, range.bits + width)?);
        widths.push(width);
    }
    let mask = put(fb, (E::K(1) << range.bits) - 1)?;
    let taken = put(fb, pick(range.quints, 3, 5))?;
    let rest = Var::of(fb, stream)?;
    let at = Var::of(fb, 0)?;
    each_while(
        fb,
        move |fb| {
            let at = at.get(fb)?;
            put(fb, lt(at, count))
        },
        move |fb| {
            let mut from = rest.get(fb)?;
            let first = at.get(fb)?;
            let mut low = Vec::with_capacity(5);
            let mut shared = put(fb, 0)?;
            let mut held = put(fb, 0)?;
            for (k, (width, step)) in widths.into_iter().zip(steps).enumerate() {
                let word = V(fb.composite_extract(from.0, &[0])?);
                low.push(put(fb, word & mask)?);
                let digits = word >> range.bits & ((E::K(1) << width) - 1);
                shared = put(fb, shared | digits << held)?;
                held = put(fb, held + width)?;
                // The two values past a quint block's take no bits of the stream.
                let next = shifted(fb, from, step)?;
                from = match k {
                    0..=2 => next,
                    _ => put(fb, pick(range.quints, from, next))?,
                };
            }
            rest.set(fb, from)?;
            let of_trits = trits(fb, shared)?;
            let q = put(fb, shared & 0x7F)?;
            let of_quints = quints(fb, q)?;
            let digits = pick(range.trits, of_trits, pick(range.quints, of_quints, 0));
            let digits = put(fb, digits)?;
            for (k, m) in (0..).zip(low) {
                let d = put(fb, bits(digits, 4 * k, 4))?;
                let value = range.unquantized(fb, [m, d], weight)?;
                out.set(fb, first + k, value)?;
            }
            at.set(fb, first + taken)
        },
    )
}

// ---------------------------------------------------------------------------------------------
// The block's configuration.

/// What a block's bits say of it.
struct Config {
    /// It is not a block of weights: an error block, or a void-extent one.
    flat: V,
    /// The flat block's colour, 16 bits a channel.
    color: V,
    /// The weight grid's columns and rows, 1 each of a flat block.
    grid: [V; 2],
    dual: V,
    /// The channel the second plane of weights is of, 4 for none.
    second: V,
    weights: Ranged,
    weight_count: V,
    weight_bits: V,
    partitions: V,
    /// The partition function's seed.
    seed: V,
    /// The partitions' endpoint modes: `shared` for all of them, or by `modes`.
    shared: V,
    each: V,
    modes: V,
    color_start: V,
    colors: Ranged,
    color_count: V,
    color_bits: V,
}

/// The `n` bits, at most 32, of the block `words` from bit `from`, below 128.
fn bits_at(fb: &mut FunctionBuilder<'_>, words: V, from: V, n: impl Into<E>) -> BResult<V> {
    let n: E = n.into();
    let i = put(fb, bits(from, 5, 2))?;
    let next = put(fb, (i + 1) & 3)?;
    let low = V(fb.vector_extract_dynamic(words.0, i.0)?);
    let high = V(fb.vector_extract_dynamic(words.0, next.0)?);
    let by = put(fb, from & 31)?;
    // The word above's bits, none where the first word holds them all.
    let whole = low >> by | (high << 1) << (E::K(31) - by);
    let mask = (E::K(1) << n) - 1;
    put(fb, whole & mask)
}

/// The weight grid of block mode `mode`, 11 bits, its range's place in [`WEIGHT_RANGES`], whether
/// it has two planes, and whether the mode is a reserved one.
fn block_mode(fb: &mut FunctionBuilder<'_>, mode: V) -> BResult<([V; 2], V, V, V)> {
    let a = put(fb, bits(mode, 5, 2))?;
    let b = put(fb, bits(mode, 7, 2))?;
    let form = put(fb, bits(mode, 2, 2))?;
    let one = put(fb, ne(mode & 3, 0))?;
    let a2 = put(fb, a + 2)?;
    // The first layout, by bits 2 and 3; the last of its forms by bit 8 too.
    let tall = put(fb, eq(bits(mode, 8, 1), 0))?;
    let low = put(fb, b & 1)?;
    let last_w = put(fb, pick(tall, a2, low + 2))?;
    let last_h = put(fb, pick(tall, low + 6, a2))?;
    let first = |k: u32| eq(form, k);
    let w1 = pick(
        first(0),
        b + 4,
        pick(first(1), b + 8, pick(first(2), a2, last_w)),
    );
    let h1 = pick(
        either(first(0), first(1)),
        a2,
        pick(first(2), b + 8, last_h),
    );
    // The second, by bits 7 and 8.
    let by = |k: u32| eq(b, k);
    let w2 = pick(
        by(0),
        12,
        pick(by(1), a2, pick(by(2), a + 6, pick(eq(a, 0), 6, 10))),
    );
    let h2 = bits(mode, 9, 2) + 6;
    let h2 = pick(
        by(0),
        a2,
        pick(by(1), 12, pick(by(2), h2, pick(eq(a, 0), 10, 6))),
    );
    let w = put(fb, pick(one, w1, w2))?;
    let h = put(fb, pick(one, h1, h2))?;
    let range = pick(one, (mode & 3) << 1, form << 1) | bits(mode, 4, 1);
    let range = put(fb, range)?;
    // The second layout's third form has neither a high precision nor a second plane.
    let plain = put(fb, both(eq(mode & 3, 0), eq(b, 2)))?;
    let high = put(fb, pick(plain, 0, bits(mode, 9, 1)))?;
    let dual = put(fb, pick(plain, 0, bits(mode, 10, 1)))?;
    let reserved = both(eq(b, 3), lt(1, a));
    let reserved = both(eq(mode & 3, 0), either(eq(form, 0), reserved));
    let reserved = put(fb, either(reserved, lt(range, 2)))?;
    let place = put(fb, range - 2 + high * 6)?;
    Ok(([w, h], place, dual, reserved))
}

/// A void-extent block's words `w`: whether it is an LDR one whose extent holds, and its colour.
fn void_extent(fb: &mut FunctionBuilder<'_>, w: [V; 4]) -> BResult<[V; 2]> {
    let [w0, w1, w2, w3] = w;
    // Four 13-bit coordinates from bit 12.
    let s0 = put(fb, bits(w0, 12, 13))?;
    let s1 = put(fb, w0 >> 25 | (w1 & 0x3F) << 7)?;
    let t0 = put(fb, bits(w1, 6, 13))?;
    let t1 = put(fb, w1 >> 19)?;
    let ones = put(fb, eq(s0 & s1 & t0 & t1, 0x1FFF))?;
    let extent = put(fb, either(ones, both(lt(s0, s1), lt(t0, t1))))?;
    // Bit 9 says HDR, and bits 10 and 11 are both set.
    let holds = put(fb, both(extent, eq(bits(w0, 9, 3), 0b110)))?;
    let color = vec4(fb, [w2 & 0xFFFF, w2 >> 16, w3 & 0xFFFF, w3 >> 16])?;
    Ok([holds, color])
}

/// The configuration of the block `words`, of a footprint of `size` texels.
fn configuration(fb: &mut FunctionBuilder<'_>, words: V, size: [V; 2]) -> BResult<Config> {
    let w = lanes(fb, words)?;
    let [w0, ..] = w;
    let mode = put(fb, w0 & 0x7FF)?;
    let void = put(fb, eq(mode & 0x1FF, 0x1FC))?;
    let ([gw, gh], place, dual, reserved) = block_mode(fb, mode)?;
    let mut word = put(fb, 0)?;
    for (k, &range) in (0..).zip(&WEIGHT_RANGES) {
        word = put(fb, pick(eq(place, k), weight_word(range), word))?;
    }
    let weights = Ranged::of(fb, word)?;
    let weight_count = put(fb, (gw * gh) << dual)?;
    let [with_trits, with_quints] = Ranged::digits(fb, weight_count)?;
    let digits = pick(
        weights.trits,
        with_trits,
        pick(weights.quints, with_quints, 0),
    );
    let weight_bits = put(fb, weight_count * weights.bits + digits)?;
    let partitions = put(fb, bits(w0, 11, 2) + 1)?;
    let [bw, bh] = size;
    let grid_past = either(lt(bw, gw), lt(bh, gh));
    let weights_past = either(
        lt(64, weight_count),
        either(lt(weight_bits, 24), lt(96, weight_bits)),
    );
    let planes_past = both(eq(dual, 1), eq(partitions, 4));
    let bad = either(
        reserved,
        either(grid_past, either(weights_past, planes_past)),
    );
    let bad = put(fb, bad)?;
    let below = put(fb, E::K(128) - weight_bits)?;
    let one = put(fb, eq(partitions, 1))?;
    // Bits 23 to 28: the endpoint modes' class and the first of what each partition adds to it.
    let selector = put(fb, bits(w0, 23, 6))?;
    let each = put(fb, both(ne(partitions, 1), ne(selector & 3, 0)))?;
    let extra = put(fb, pick(each, partitions * 3 - 4, 0))?;
    let shared = put(fb, pick(one, bits(w0, 13, 4), selector >> 2))?;
    let from = put(fb, (below - extra) & 127)?;
    let high = bits_at(fb, words, from, extra)?;
    let modes = put(fb, selector | high << 6)?;
    let seed = put(fb, bits(w0, 13, 10))?;
    let color_start = put(fb, pick(one, 17, 29))?;
    // The second plane's channel, just below those.
    let color_end = put(fb, below - extra - (dual << 1))?;
    let from = put(fb, color_end & 127)?;
    let channel = bits_at(fb, words, from, 2)?;
    let second = put(fb, pick(eq(dual, 1), channel, 4))?;
    // Two values for each step of a mode's class: the partitions' classes are the selector's, and
    // one more where a partition's bit says so.
    let classes = put(fb, bits(modes, 2, 4) & ((E::K(1) << partitions) - 1))?;
    let more = V(fb.unary(UnOp::BitCount, classes.0)?);
    let apart = partitions * (modes & 3) + more;
    let alike = partitions * ((shared >> 2) + 1);
    let color_count = put(fb, pick(each, apart, alike) << 1)?;
    let color_room = put(fb, color_end - color_start)?;
    let [with_trits, with_quints] = Ranged::digits(fb, color_count)?;
    let taken = |range: Range| {
        let low = color_count * range.bits;
        match range.base {
            3 => low + with_trits,
            5 => low + with_quints,
            _ => low,
        }
    };
    // The largest range the values fit in, 0 where none does.
    let mut word = put(fb, 0)?;
    for &range in &COLOR_RANGES {
        let fits = le_signed(taken(range), color_room);
        word = put(fb, pick(fits, color_word(range), word))?;
    }
    let colors = Ranged::of(fb, word)?;
    let digits = pick(
        colors.trits,
        with_trits,
        pick(colors.quints, with_quints, 0),
    );
    let color_bits = put(fb, color_count * colors.bits + digits)?;
    let bad = put(fb, either(bad, either(lt(18, color_count), eq(word, 0))))?;
    let [holds, void_color] = void_extent(fb, w)?;
    let magenta = vec4(fb, [0xFFFF, 0, 0xFFFF, 0xFFFF].map(E::K))?;
    let color = put(fb, pick(both(void, holds), void_color, magenta))?;
    let flat = put(fb, either(void, bad))?;
    let of = |fb: &mut FunctionBuilder<'_>, v: V, else_: u32| put(fb, pick(flat, else_, v));
    Ok(Config {
        flat,
        color,
        grid: [of(fb, gw, 1)?, of(fb, gh, 1)?],
        dual: of(fb, dual, 0)?,
        second: of(fb, second, 4)?,
        weights,
        weight_count: of(fb, weight_count, 0)?,
        weight_bits: of(fb, weight_bits, 0)?,
        partitions: of(fb, partitions, 0)?,
        seed,
        shared,
        each,
        modes,
        color_start,
        colors,
        color_count: of(fb, color_count, 0)?,
        color_bits: of(fb, color_bits, 0)?,
    })
}

// ---------------------------------------------------------------------------------------------
// Colour endpoints.

/// `x`, a two's complement number of -256 to 511, clamped to 0 to 255.
fn clamped(fb: &mut FunctionBuilder<'_>, x: E) -> BResult<E> {
    let x = put(fb, x)?;
    let low = put(fb, least(x, 255))?;
    Ok(pick(eq(x >> 31, 1), 0, low))
}

/// `a / 2` rounded down, of a two's complement number.
fn halved(a: E) -> E {
    bin(BinOp::ShiftRightArithmetic, a, 1)
}

/// An endpoint's channels with their blue contracted.
fn contracted([r, g, b, a]: [V; 4]) -> [E; 4] {
    [halved(r + b), halved(g + b), b.into(), a.into()]
}

/// The two endpoints `[e0, e1]`, or both contracted and swapped where `swap` holds, clamped.
fn ordered(fb: &mut FunctionBuilder<'_>, swap: V, [e0, e1]: [[V; 4]; 2]) -> BResult<Vec<Value>> {
    let mut ends = Vec::with_capacity(2);
    for (kept, other) in [(e0, e1), (e1, e0)] {
        let mut parts = Vec::with_capacity(4);
        for (kept, other) in kept.into_iter().zip(contracted(other)) {
            parts.push(clamped(fb, pick(swap, other, kept))?);
        }
        let mut parts = parts.into_iter();
        let mut part = || parts.next().unwrap_or(E::K(0));
        ends.push(vec4(fb, [part(), part(), part(), part()])?.0);
    }
    Ok(ends)
}

/// The base and the offset the values `[b, o]` give, a bit of the offset the base's top one.
fn transferred(fb: &mut FunctionBuilder<'_>, [b, o]: [V; 2]) -> BResult<[V; 2]> {
    Ok([
        put(fb, b >> 1 | o & 0x80)?,
        put(fb, (bits(o, 1, 6) ^ 0x20) - 0x20)?,
    ])
}

/// The two endpoints of colour endpoint mode `mode` from its unquantized values `v`, 8 bits a
/// channel: `bind::astc_decode`'s `ldr_endpoints`, and magenta for an HDR mode.
fn endpoints(fb: &mut FunctionBuilder<'_>, mode: V, v: [V; 8]) -> BResult<[V; 2]> {
    let [v0, v1, v2, v3, v4, v5, v6, v7] = v;
    let full = put(fb, 255)?;
    let luminance: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let with_alpha = put(fb, eq(mode, 4))?;
        let mut ends = Vec::with_capacity(2);
        for (l, a) in [(v0, v2), (v1, v3)] {
            let a = pick(with_alpha, a, full);
            ends.push(vec4(fb, [l.into(), l.into(), l.into(), a])?.0);
        }
        Ok(ArmEnd::FallThrough(ends))
    });
    let luminance_offset: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let l0 = put(fb, v0 >> 2 | v1 & 0xC0)?;
        let l1 = put(fb, l0 + (v1 & 0x3F))?;
        let l1 = put(fb, least(l1, 255))?;
        let mut ends = Vec::with_capacity(2);
        for l in [l0, l1] {
            ends.push(vec4(fb, [l.into(), l.into(), l.into(), full.into()])?.0);
        }
        Ok(ArmEnd::FallThrough(ends))
    });
    let luminance_delta: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let [l, dl] = transferred(fb, [v0, v1])?;
        let [a, da] = transferred(fb, [v2, v3])?;
        let l1 = clamped(fb, l + dl)?;
        let l1 = put(fb, l1)?;
        let a1 = clamped(fb, a + da)?;
        Ok(ArmEnd::FallThrough(vec![
            vec4(fb, [l.into(), l.into(), l.into(), a.into()])?.0,
            vec4(fb, [l1.into(), l1.into(), l1.into(), a1])?.0,
        ]))
    });
    let scaled: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let with_alpha = put(fb, eq(mode, 10))?;
        let by = |v: V| (v * v3) >> 8;
        Ok(ArmEnd::FallThrough(vec![
            vec4(fb, [by(v0), by(v1), by(v2), pick(with_alpha, v4, full)])?.0,
            vec4(
                fb,
                [v0.into(), v1.into(), v2.into(), pick(with_alpha, v5, full)],
            )?
            .0,
        ]))
    });
    let direct: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let with_alpha = put(fb, eq(mode, 12))?;
        let a0 = put(fb, pick(with_alpha, v6, full))?;
        let a1 = put(fb, pick(with_alpha, v7, full))?;
        let swap = put(fb, lt(v1 + v3 + v5, v0 + v2 + v4))?;
        ordered(fb, swap, [[v0, v2, v4, a0], [v1, v3, v5, a1]]).map(ArmEnd::FallThrough)
    });
    let delta: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let with_alpha = put(fb, eq(mode, 13))?;
        let [r, dr] = transferred(fb, [v0, v1])?;
        let [g, dg] = transferred(fb, [v2, v3])?;
        let [b, db] = transferred(fb, [v4, v5])?;
        let [a, da] = transferred(fb, [v6, v7])?;
        let a0 = put(fb, pick(with_alpha, a, full))?;
        let a1 = put(fb, a0 + pick(with_alpha, da, 0))?;
        let swap = put(fb, eq((dr + dg + db) >> 31, 1))?;
        let e1 = [put(fb, r + dr)?, put(fb, g + dg)?, put(fb, b + db)?, a1];
        ordered(fb, swap, [[r, g, b, a0], e1]).map(ArmEnd::FallThrough)
    });
    // 2, 3, 7, 11, 14 and 15: HDR modes.
    let magenta: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let magenta = vec4(fb, [255, 0, 255, 255].map(E::K))?.0;
        Ok(ArmEnd::FallThrough(vec![magenta; 2]))
    });
    let arms = vec![
        (vec![0, 4], luminance),
        (vec![1], luminance_offset),
        (vec![5], luminance_delta),
        (vec![6, 10], scaled),
        (vec![8, 12], direct),
        (vec![9, 13], delta),
    ];
    let merged = fb.switch_(&mut (), mode.0, arms, magenta)?;
    let mut ends = merged.0.into_iter().map(V);
    let mut end = || ends.next().unwrap_or(full);
    Ok([end(), end()])
}

/// The endpoints of the block's partitions, their channels widened to 16 bits, from the colour
/// values `values`: a flat block's both its colour.
fn partitions_ends(
    fb: &mut FunctionBuilder<'_>,
    config: &Config,
    values: Array,
    srgb: V,
) -> BResult<[Array; 2]> {
    let ty = fb.value_ty(config.color.0)?;
    let ends = [Array::new(fb, ty, 4)?, Array::new(fb, ty, 4)?];
    let first = put(fb, 0)?;
    for end in ends {
        end.set(fb, first, config.color)?;
    }
    let (partitions, each, modes) = (config.partitions, config.each, config.modes);
    let shared = config.shared;
    let at = Var::of(fb, 0)?;
    let p = Var::of(fb, 0)?;
    each_while(
        fb,
        move |fb| {
            let p = p.get(fb)?;
            put(fb, lt(p, partitions))
        },
        move |fb| {
            let part = p.get(fb)?;
            let from = at.get(fb)?;
            let class = put(fb, (modes & 3) - 1 + (modes >> (part + 2) & 1))?;
            let own = modes >> (partitions + 2 + (part << 1)) & 3 | class << 2;
            let mode = put(fb, pick(each, own, shared))?;
            let mut v = [from; 8];
            for (k, slot) in (0..).zip(v.iter_mut()) {
                *slot = values.get(fb, from + k)?;
            }
            for (end, e) in ends.into_iter().zip(endpoints(fb, mode, v)?) {
                let low = pick(srgb, four(0x80), e);
                let wide = put(fb, e << four(8) | low)?;
                end.set(fb, part, wide)?;
            }
            at.set(fb, from + ((mode >> 2) + 1) * 2)?;
            p.set(fb, part + 1)
        },
    )?;
    Ok(ends)
}

// ---------------------------------------------------------------------------------------------
// Partitions.

/// The partition function of a block, worked out once for its texels.
#[derive(Clone, Copy)]
struct Parts {
    /// The seeds of x and y of the four sums.
    s: [V; 8],
    hash: V,
    count: V,
    /// 1 for a block of fewer than 31 texels, whose texels lie twice as far apart.
    small: V,
}

impl Parts {
    fn of(fb: &mut FunctionBuilder<'_>, config: &Config, size: [V; 2]) -> BResult<Parts> {
        let [bw, bh] = size;
        // A flat block has no partition to choose from.
        let count = put(fb, pick(config.flat, 1, config.partitions))?;
        let seed = put(fb, config.seed + (count - 1) * 1024)?;
        let mut p = put(fb, seed ^ seed >> 15)?;
        p = put(fb, p - (p << 17))?;
        p = put(fb, p + (p << 7))?;
        p = put(fb, p + (p << 4))?;
        p = put(fb, p ^ p >> 5)?;
        p = put(fb, p + (p << 16))?;
        p = put(fb, p ^ p >> 7)?;
        p = put(fb, p ^ p >> 3)?;
        p = put(fb, p ^ p << 6)?;
        let hash = put(fb, p ^ p >> 17)?;
        let five = put(fb, pick(eq(seed & 2, 0), 5, 4))?;
        let six = put(fb, pick(eq(count, 3), 6, 5))?;
        let odd = put(fb, eq(seed & 1, 1))?;
        let x = put(fb, pick(odd, five, six))?;
        let y = put(fb, pick(odd, six, five))?;
        let mut s = [hash; 8];
        for (k, (slot, shift)) in (0..).zip(s.iter_mut().zip([x, y, x, y, x, y, x, y])) {
            let v = put(fb, bits(hash, 4 * k, 4))?;
            *slot = put(fb, (v * v) >> shift)?;
        }
        let small = put(fb, pick(lt(bw * bh, 31), 1, 0))?;
        Ok(Parts {
            s,
            hash,
            count,
            small,
        })
    }

    /// The partition of the texel `[x, y]`.
    fn at(self, fb: &mut FunctionBuilder<'_>, [x, y]: [V; 2]) -> BResult<V> {
        let x = put(fb, x << self.small)?;
        let y = put(fb, y << self.small)?;
        let [s0, s1, s2, s3, s4, s5, s6, s7] = self.s;
        let sum = |sx: V, sy: V, from: u32| (sx * x + sy * y + (self.hash >> from)) & 0x3F;
        let a = put(fb, sum(s0, s1, 14))?;
        let b = put(fb, sum(s2, s3, 10))?;
        let c = put(fb, pick(lt(self.count, 3), 0, sum(s4, s5, 6)))?;
        let d = put(fb, pick(lt(self.count, 4), 0, sum(s6, s7, 2)))?;
        // The first of the greatest.
        let ab = put(fb, pick(lt(a, b), b, a))?;
        let cd = put(fb, pick(lt(c, d), d, c))?;
        let one = pick(lt(a, b), 1, 0);
        let other = pick(lt(c, d), 3, 2);
        let of = pick(lt(ab, cd), other, one);
        put(fb, pick(eq(self.count, 1), 0, of))
    }
}

// ---------------------------------------------------------------------------------------------
// The kernel.

/// The weights of a block at one texel: the weight grid's infill.
#[derive(Clone, Copy)]
struct Infill {
    weights: Array,
    /// The grid's columns.
    columns: V,
    /// 1 where the weights of two planes lie in pairs, else 0.
    dual: V,
    /// The first weight's place, and what it, the next one, the one below and the one below that
    /// weigh, of 16.
    at: V,
    by: [V; 4],
}

impl Infill {
    /// The weight of plane `plane`, 0 to 64.
    fn of(self, fb: &mut FunctionBuilder<'_>, plane: u32) -> BResult<V> {
        let mut sum = put(fb, 8)?;
        let below = put(fb, self.at + self.columns)?;
        let places = [self.at.into(), self.at + 1, below.into(), below + 1];
        for (place, by) in places.into_iter().zip(self.by) {
            // A place past the grid weighs 0.
            let weight = self.weights.get(fb, (place << self.dual) + plane)?;
            sum = put(fb, sum + weight * by)?;
        }
        put(fb, sum >> 4)
    }
}

/// Decodes the block `words` and writes its texels.
fn unpack_block(fb: &mut FunctionBuilder<'_>, words: V, of: Place) -> BResult<()> {
    let u32_ = fb.uint_ty(32)?;
    let [bw, bh] = of.size;
    let config = configuration(fb, words, of.size)?;
    let values = Array::new(fb, u32_, 20)?;
    let stream = shifted(fb, words, config.color_start)?;
    let stream = lowest(fb, stream, config.color_bits)?;
    sequence(
        fb,
        (stream, config.colors, config.color_count),
        false,
        values,
    )?;
    let ends = partitions_ends(fb, &config, values, of.srgb)?;
    // The weights are read from bit 127 down.
    let weights = Array::new(fb, u32_, 68)?;
    let [w0, w1, w2, w3] = lanes(fb, words)?;
    let turned = [w3, w2, w1, w0].map(|w| E::Reversed(Box::new(w.into())));
    let stream = vec4(fb, turned)?;
    let stream = lowest(fb, stream, config.weight_bits)?;
    sequence(
        fb,
        (stream, config.weights, config.weight_count),
        true,
        weights,
    )?;
    let parts = Parts::of(fb, &config, of.size)?;
    // A texel's step across and down, in 1/1024ths of the block, and the grid's.
    let steps = [bw, bh].map(|n| bin(BinOp::UDiv, (n >> 1) + 1024, n - 1));
    let [ds, dt] = steps;
    let (ds, dt) = (put(fb, ds)?, put(fb, dt)?);
    let [gw, gh] = config.grid;
    let (across, down) = (put(fb, gw - 1)?, put(fb, gh - 1)?);
    let channels = vec4(fb, [0, 1, 2, 3].map(E::K))?;
    let second = put(fb, eq(channels, four(config.second)))?;
    let dual = config.dual;
    let two = put(fb, eq(dual, 1))?;
    of.each_texel(fb, 4, move |fb, [s, t]| {
        let gs = put(fb, (ds * s * across + 32) >> 6)?;
        let gt = put(fb, (dt * t * down + 32) >> 6)?;
        let (fs, ft) = (put(fb, gs & 0xF)?, put(fb, gt & 0xF)?);
        let w11 = put(fb, (fs * ft + 8) >> 4)?;
        let infill = Infill {
            weights,
            columns: gw,
            dual,
            at: put(fb, (gs >> 4) + (gt >> 4) * gw)?,
            by: [
                put(fb, w11 + 16 - fs - ft)?,
                put(fb, fs - w11)?,
                put(fb, ft - w11)?,
                w11,
            ],
        };
        let first = infill.of(fb, 0)?;
        let other: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let other = infill.of(fb, 1)?;
            Ok(ArmEnd::FallThrough(vec![other.0]))
        });
        // No channel of a block of one plane takes the second plane's weight: `second` holds
        // nowhere there. The arm gives 0 and not `first`, which the choice below ends in too, as a
        // driver compiles `a ? (b ? y : x) : x` into a wrong value.
        let none = put(fb, 0)?;
        let none: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![none.0])));
        let merged = fb.if_(&mut (), two.0, other, Some(none))?;
        let other = merged.0.into_iter().next().map_or(first, V);
        let weight = put(fb, pick(second, four(other), four(first)))?;
        let part = parts.at(fb, [s, t])?;
        let [e0, e1] = ends;
        let (e0, e1) = (e0.get(fb, part)?, e1.get(fb, part)?);
        let c = (e0 * four(64) + (e1 - e0) * weight + four(32)) >> four(6);
        let c = put(fb, c)?;
        // The nearest code of 255 to the top 12 bits: `floor((255 k + 2047) / 4095)`.
        let x = put(fb, (c >> four(4)) * four(255) + four(2047))?;
        let nearest = (x + four(1) + (x >> four(12))) >> four(12);
        let code = put(fb, pick(of.srgb, c >> four(8), nearest))?;
        let [r, g, b, a] = lanes(fb, code)?;
        put(fb, r | g << 8 | b << 16 | a << 24)
    })
}

/// [`OwnKernel::AstcUnpack`](super::OwnKernel::AstcUnpack).
pub(super) fn unpack_blocks() -> BResult<TypedModule> {
    unpack::kernel([16, 4], unpack_block)
}

#[cfg(test)]
mod tests;
