//! The kernels that unpack ETC2 and EAC blocks into plain texels
//! ([`OwnKernel::EtcUnpack`](super::OwnKernel::EtcUnpack)), for a consumer that keeps a texture of
//! one of these formats on a device without it, as `own/astc.rs`'s does an ASTC one.
//!
//! The decode is `bind::etc_decode`'s, which Metal's recorded texels hold, in 32-bit integers; one
//! invocation decodes one block and writes its texels. There is a kernel for each
//! [`EtcDecode`], the sRGB forms' their unorm forms': an 8-bit format's texels are its four codes,
//! and an 11-bit format's channels the 16-bit normalized codes nearest what Metal reads, which is at
//! most `1 / 131070` from an unsigned one and `1 / 65534` from a signed one.
//!
//! **The modes.** An individual or differential block's texel is one of eight colours, four a
//! subblock, and a T or H block's one of four, so each of these modes fills one table of eight
//! ([`Colors`]'s `paints`) before the texels are written, each texel the entry its subblock and its
//! index name. A planar block's texels are worked out one by one.

use super::unpack::{
    self, bin, bits, both, eq, four, lanes, lt, ne, pick, put, vec4, Array, Place, E, V,
};
use crate::bind::etc_decode::{DISTANCES, EAC_MODIFIERS, MODIFIERS};
use crate::bind::EtcDecode;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ir::{BinOp, TypedModule};

/// A texel's alpha of 255.
const OPAQUE: u32 = 0xFF00_0000;

/// The 64 bits of a block's half `half` of `words`, whose bytes go from the most significant to the
/// least: its high word, then its low one.
fn halves(fb: &mut FunctionBuilder<'_>, words: V, half: u32) -> BResult<[V; 2]> {
    let mut word = |lane| {
        let w = V(fb.composite_extract(words.0, &[lane])?);
        put(fb, w << 24 | (w & 0xFF00) << 8 | w >> 8 & 0xFF00 | w >> 24)
    };
    Ok([word(2 * half)?, word(2 * half + 1)?])
}

/// A colour: its red, green and blue, and a lane that says nothing.
fn rgb(fb: &mut FunctionBuilder<'_>, [r, g, b]: [E; 3]) -> BResult<V> {
    vec4(fb, [r, g, b, E::K(0)])
}

/// The two's complement channels of `color`, each clamped to a byte, as a texel's word over the
/// alpha `top`.
fn packed(fb: &mut FunctionBuilder<'_>, color: E, top: u32) -> BResult<V> {
    let color = put(fb, color)?;
    let low = pick(lt(color, four(255)), color, four(255));
    let low = put(fb, low)?;
    let color = pick(ne(color >> four(31), four(0)), four(0), low);
    let color = put(fb, color)?;
    let [r, g, b, _] = lanes(fb, color)?;
    put(fb, r | g << 8 | b << 16 | top)
}

/// What the texels of a block of colours are taken from.
#[derive(Clone, Copy)]
struct Colors {
    /// The colours of the first subblock by their index, then those of the second.
    paints: Array,
    /// The subblocks lie one below the other.
    flipped: V,
    /// The texels' indices: bit `p` the low one of texel `p`, counted down each column, and bit
    /// `16 + p` its high one.
    indices: V,
    /// A planar block, whose channels are `(x across + y down + start) >> 2`.
    planar: V,
    across: V,
    down: V,
    start: V,
    /// The alpha of a texel that is not transparent.
    top: u32,
}

impl Colors {
    /// Those of the block `[hi, lo]`, its texels' alpha `top`; `punch`: of the punch-through
    /// format, whose flag says opaque where the others' says differential.
    fn of(
        fb: &mut FunctionBuilder<'_>,
        [hi, lo]: [V; 2],
        punch: bool,
        top: u32,
    ) -> BResult<Colors> {
        let flag = put(fb, ne(hi & 2, 0))?;
        // The differential mode's first colour, of five bits a channel, and the second's: a sum
        // past them in red, green or blue says the T, the H or the planar mode.
        let five = rgb(fb, [bits(hi, 27, 5), bits(hi, 19, 5), bits(hi, 11, 5)])?;
        let delta = rgb(fb, [bits(hi, 24, 3), bits(hi, 16, 3), bits(hi, 8, 3)])?;
        let sum = put(fb, five + ((delta ^ four(4)) - four(4)))?;
        let past = put(fb, lt(four(31), sum))?;
        let [red, green, blue, _] = lanes(fb, past)?;
        let mut past = [red, green, blue];
        if !punch {
            for past in &mut past {
                *past = put(fb, both(flag, *past))?;
            }
        }
        let [red, green, blue] = past;
        let mode = pick(red, 1, pick(green, 2, pick(blue, 3, 0)));
        let mode = put(fb, mode)?;
        let normal: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let wide = |v: V| v << four(3) | v >> four(2);
            let second = put(fb, sum & four(31))?;
            let mut bases = [put(fb, wide(five))?, put(fb, wide(second))?];
            if !punch {
                for (base, low) in bases.iter_mut().zip([4, 0]) {
                    let of = [24, 16, 8].map(|at| bits(hi, at + low, 4));
                    let individual = rgb(fb, of)?;
                    *base = put(fb, pick(flag, *base, individual * four(17)))?;
                }
            }
            let modifiers = Array::of(fb, &MODIFIERS.map(|(a, b)| (a | b << 8) as u32))?;
            let mut paints = Vec::with_capacity(8);
            for (base, table) in bases.into_iter().zip([bits(hi, 5, 3), bits(hi, 2, 3)]) {
                let pair = modifiers.get(fb, table)?;
                let b = put(fb, pair >> 8)?;
                let a = match punch {
                    true => pick(flag, pair & 0xFF, 0),
                    false => pair & 0xFF,
                };
                let a = put(fb, a)?;
                for by in [a.into(), b.into(), E::K(0) - a, E::K(0) - b] {
                    paints.push(packed(fb, base + four(by), top)?.0);
                }
            }
            Ok(ArmEnd::FallThrough(paints))
        });
        // The distance a T or H block's three bits name.
        let distance = |fb: &mut FunctionBuilder<'_>, which: E| {
            Array::of(fb, &DISTANCES.map(|d| d as u32))?.get(fb, which)
        };
        let t_mode: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let red = bits(hi, 27, 2) << 2 | bits(hi, 24, 2);
            let first = rgb(fb, [red, bits(hi, 20, 4), bits(hi, 16, 4)])?;
            let second = rgb(fb, [bits(hi, 12, 4), bits(hi, 8, 4), bits(hi, 4, 4)])?;
            let d = distance(fb, bits(hi, 2, 2) << 1 | hi & 1)?;
            let second = put(fb, second * four(17))?;
            let paints = [
                packed(fb, first * four(17), top)?.0,
                packed(fb, second + four(d), top)?.0,
                packed(fb, second.into(), top)?.0,
                packed(fb, second - four(d), top)?.0,
            ];
            Ok(ArmEnd::FallThrough([paints, paints].concat()))
        });
        let h_mode: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let first = [
                bits(hi, 27, 4),
                bits(hi, 24, 3) << 1 | bits(hi, 20, 1),
                bits(hi, 19, 1) << 3 | bits(hi, 15, 3),
            ];
            let first = rgb(fb, first)?;
            let second = rgb(fb, [bits(hi, 11, 4), bits(hi, 7, 4), bits(hi, 3, 4)])?;
            // The distance's low bit is the order of the two colours.
            let mut orders = [first; 2];
            for (order, color) in orders.iter_mut().zip([first, second]) {
                let [r, g, b, _] = lanes(fb, color)?;
                *order = put(fb, r << 8 | g << 4 | b)?;
            }
            let low = pick(lt(orders[0], orders[1]), 0, 1);
            let d = distance(fb, bits(hi, 2, 1) << 2 | (hi & 1) << 1 | low)?;
            let mut paints = Vec::with_capacity(8);
            for color in [first, second] {
                let color = put(fb, color * four(17))?;
                paints.push(packed(fb, color + four(d), top)?.0);
                paints.push(packed(fb, color - four(d), top)?.0);
            }
            Ok(ArmEnd::FallThrough([&paints[..], &paints[..]].concat()))
        });
        let arms = vec![(vec![1], t_mode), (vec![2], h_mode)];
        let merged = fb.switch_(&mut (), mode.0, arms, normal)?;
        let u32_ = fb.uint_ty(32)?;
        let paints = Array::new(fb, u32_, 8)?;
        for (k, paint) in (0..).zip(merged.0) {
            let paint = match punch && k % 4 == 2 {
                // The index a block that is not opaque makes transparent black.
                true => put(fb, pick(flag, V(paint), 0))?,
                false => V(paint),
            };
            paints.set(fb, k, paint)?;
        }
        // The planar mode's colours at the block's first texel and four past it each way: six
        // bits of red and blue, seven of green.
        let corners = [
            [
                bits(hi, 25, 6),
                bits(hi, 24, 1) << 6 | bits(hi, 17, 6),
                bits(hi, 16, 1) << 5 | bits(hi, 11, 2) << 3 | bits(hi, 7, 3),
            ],
            [
                bits(hi, 2, 5) << 1 | hi & 1,
                bits(lo, 25, 7),
                bits(lo, 19, 6),
            ],
            [bits(lo, 13, 6), bits(lo, 6, 7), bits(lo, 0, 6)],
        ];
        let up = rgb(fb, [2, 1, 2].map(E::K))?;
        let back = rgb(fb, [4, 6, 4].map(E::K))?;
        let mut corner = |channels| {
            let color = rgb(fb, channels)?;
            put(fb, color << up | color >> back)
        };
        let [first, right, below] = corners;
        let (first, right, below) = (corner(first)?, corner(right)?, corner(below)?);
        Ok(Colors {
            paints,
            flipped: put(fb, eq(hi & 1, 1))?,
            indices: lo,
            planar: put(fb, eq(mode, 3))?,
            across: put(fb, right - first)?,
            down: put(fb, below - first)?,
            start: put(fb, first * four(4) + four(2))?,
            top,
        })
    }

    /// The word of the texel `[x, y]`, `p` of them counted down each column.
    fn texel(self, fb: &mut FunctionBuilder<'_>, [x, y]: [V; 2], p: V) -> BResult<V> {
        let planar: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let sum = self.across * four(x) + self.down * four(y) + self.start;
            let color = bin(BinOp::ShiftRightArithmetic, sum, four(2));
            Ok(ArmEnd::FallThrough(vec![packed(fb, color, self.top)?.0]))
        });
        let painted: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let low = self.indices >> p & 1;
            let high = self.indices >> (p + 16) & 1;
            let second = pick(self.flipped, y >> 1, x >> 1);
            let paint = self.paints.get(fb, second << 2 | high << 1 | low)?;
            Ok(ArmEnd::FallThrough(vec![paint.0]))
        });
        let merged = fb.if_(&mut (), self.planar.0, planar, Some(painted))?;
        Ok(merged.0.into_iter().next().map_or(p, V))
    }
}

/// What the values of an EAC block are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    /// The alpha of `EAC_RGBA8`: codes of 8 bits.
    Alpha,
    /// An unsigned channel of 11 bits, 0 to 2047.
    Unsigned,
    /// A signed one, -1023 to 1023.
    Signed,
}

/// A table of EAC modifiers as a word: the sizes of its first four, which are below zero, four bits
/// each. Each of the last four is one less than the size of the one four before it.
const fn modifiers(table: [i32; 8]) -> u32 {
    (-table[0] | -table[1] << 4 | -table[2] << 8 | -table[3] << 12) as u32
}

/// What the values of an EAC block are taken from.
#[derive(Clone, Copy)]
struct Steps {
    channel: Channel,
    /// The value of a modifier of 0, and a modifier's step: for a signed channel 1023 above it, so
    /// that none the channel holds is below zero.
    base: V,
    step: V,
    /// The block's [`modifiers`].
    sizes: V,
    /// The texels' three-bit indices, eight a word, the first highest.
    indices: [V; 2],
}

impl Steps {
    fn of(fb: &mut FunctionBuilder<'_>, [hi, lo]: [V; 2], channel: Channel) -> BResult<Steps> {
        let byte = put(fb, hi >> 24)?;
        let multiplier = put(fb, bits(hi, 20, 4))?;
        // An 11-bit channel counts eighths, and a multiplier of 0 is one of them.
        let eighths = pick(eq(multiplier, 0), 1, multiplier << 3);
        let (base, step) = match channel {
            Channel::Alpha => (byte.into(), multiplier.into()),
            Channel::Unsigned => ((byte << 3) + 4, eighths),
            Channel::Signed => {
                // -128 is -127.
                let signed = pick(
                    eq(byte, 0x80),
                    0_u32.wrapping_sub(127),
                    (byte ^ 0x80) - 0x80,
                );
                ((signed << 3) + 1023, eighths)
            }
        };
        let (base, step) = (put(fb, base)?, put(fb, step)?);
        let tables = Array::of(fb, &EAC_MODIFIERS.map(modifiers))?;
        let sizes = tables.get(fb, bits(hi, 16, 4))?;
        let first = put(fb, (hi & 0xFFFF) << 8 | lo >> 24)?;
        let second = put(fb, lo & 0xFF_FFFF)?;
        Ok(Steps {
            channel,
            base,
            step,
            sizes,
            indices: [first, second],
        })
    }

    /// The bits of texel `p`'s channel, counted down each column: an 8-bit code, or a 16-bit one.
    fn code(self, fb: &mut FunctionBuilder<'_>, p: V) -> BResult<V> {
        let [first, second] = self.indices;
        let word = put(fb, pick(lt(p, 8), first, second))?;
        let index = put(fb, word >> (E::K(21) - (p & 7) * 3) & 7)?;
        let size = put(fb, self.sizes >> ((index & 3) << 2) & 15)?;
        let modifier = pick(lt(index, 4), E::K(0) - size, size - 1);
        let value = put(fb, self.base + modifier * self.step)?;
        let most = match self.channel {
            Channel::Alpha => 255,
            Channel::Unsigned => 2047,
            Channel::Signed => 2046,
        };
        let low = put(fb, pick(lt(value, most), value, most))?;
        let value = put(fb, pick(eq(value >> 31, 1), 0, low))?;
        // The nearest code: no value lies midway between two, as the divisors are odd.
        let nearest = |value: E, most: u32, of: u32| bin(BinOp::UDiv, value * most + of / 2, of);
        match self.channel {
            Channel::Alpha => Ok(value),
            Channel::Unsigned => put(fb, nearest(value.into(), 65535, 2047)),
            Channel::Signed => {
                let below = put(fb, lt(value, 1023))?;
                let size = pick(below, E::K(1023) - value, value - 1023);
                let code = put(fb, nearest(size, 32767, 1023))?;
                put(fb, pick(below, E::K(0) - code, code) & 0xFFFF)
            }
        }
    }
}

/// [`OwnKernel::EtcUnpack`](super::OwnKernel::EtcUnpack).
pub(super) fn unpack_blocks(decode: EtcDecode) -> BResult<TypedModule> {
    let sizes = [decode.block_bytes(), decode.unpacked_bytes()].map(|bytes| bytes as u8);
    let [_, bytes] = sizes;
    let counted = |fb: &mut FunctionBuilder<'_>, [x, y]: [V; 2]| put(fb, x << 2 | y);
    let channels = move |channel: Channel| {
        unpack::kernel(sizes, move |fb, words, of: Place| {
            let hold = halves(fb, words, 0)?;
            let red = Steps::of(fb, hold, channel)?;
            let green = match bytes {
                4 => {
                    let hold = halves(fb, words, 1)?;
                    Some(Steps::of(fb, hold, channel)?)
                }
                _ => None,
            };
            of.each_texel(fb, bytes, move |fb, at| {
                let p = counted(fb, at)?;
                let red = red.code(fb, p)?;
                let Some(green) = green else {
                    return Ok(red);
                };
                let green = green.code(fb, p)?;
                put(fb, red | green << 16)
            })
        })
    };
    let colors = move |punch: bool| {
        unpack::kernel(sizes, move |fb, words, of: Place| {
            let block = halves(fb, words, 0)?;
            let colors = Colors::of(fb, block, punch, OPAQUE)?;
            of.each_texel(fb, bytes, move |fb, at| {
                let p = counted(fb, at)?;
                colors.texel(fb, at, p)
            })
        })
    };
    match decode {
        EtcDecode::Rgb8 => colors(false),
        EtcDecode::Rgb8A1 => colors(true),
        EtcDecode::Rgba8 => unpack::kernel(sizes, move |fb, words, of: Place| {
            let block = halves(fb, words, 0)?;
            let alpha = Steps::of(fb, block, Channel::Alpha)?;
            let block = halves(fb, words, 1)?;
            let colors = Colors::of(fb, block, false, 0)?;
            of.each_texel(fb, bytes, move |fb, at| {
                let p = counted(fb, at)?;
                let color = colors.texel(fb, at, p)?;
                let alpha = alpha.code(fb, p)?;
                put(fb, color | alpha << 24)
            })
        }),
        EtcDecode::R11Unorm | EtcDecode::Rg11Unorm => channels(Channel::Unsigned),
        EtcDecode::R11Snorm | EtcDecode::Rg11Snorm => channels(Channel::Signed),
    }
}

#[cfg(test)]
mod tests;
