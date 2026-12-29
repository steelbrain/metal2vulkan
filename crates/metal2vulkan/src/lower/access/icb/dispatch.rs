//! What a kernel encodes of an indirect command buffer's dispatches (`compute_command`): the words
//! of a dispatch, its stage-in region and its reset in the command's record
//! (`pipeline::IndirectDispatchLayout`), and, as facts of the kernel ([`RuntimeFact`]), what the
//! pipeline that runs the command is made for and no record holds.
//!
//! - `concurrent_dispatch_threadgroups` and `concurrent_dispatch_threads` write the dispatch in
//!   both forms a command's kernel may run in, as an encoding by the CPU does: the counts and the
//!   region of its threadgroups, and those of the tiles of [`GRID_TILE_THREADS`] threads that cover
//!   its grid. The tile is one of a few shapes ([`TILES`]), the one that launches the fewest
//!   threads: a kernel that runs in tiles does not observe their shape. A dispatch with a count of
//!   0, or with a threadgroup side of 0 or past Metal's 1024, dispatches nothing. Its threadgroup's
//!   size is in the region, and each one the kernel names as a constant, through selects and phis
//!   too, is a fact ([`RuntimeFact::EncodedDispatch`]).
//! - `set_stage_in_region` writes the region. `set_threadgroup_memory_length` writes the length, where
//!   the buffer's commands hold one at the index, and each length and index the kernel names as a
//!   constant is a fact ([`RuntimeFact::EncodedThreadgroupMemory`]). `set_barrier` is a fact alone.
//!   `clear_barrier` is nothing: a consumer that orders a command no program ordered runs it right.
//! - `set_compute_pipeline_state` writes the low 32 bits of the state's word beside the counts of
//!   both forms ([`Records::state`]), where a consumer that runs commands of several states reads
//!   which one a command has, and is a fact ([`RuntimeFact::EncodedDispatchState`]).
//! - `copy_command` writes the dispatch over the command's, and the words of the slots and the
//!   threadgroup memory lengths both buffers' commands hold. What no record holds of the copied
//!   command the consumer gives the other ([`RuntimeFact::DispatchCopies`]).
//! - `reset` writes counts of 0, no pipeline state's word, a stage-in region of zeros and lengths of
//!   0; the command's slot words stay.

use super::{command_at, copy_bytes, headers, put_words, value, wide, Bytes};
use crate::air::ir::{InstKind, Value, ValueId};
use crate::error::Error;
use crate::lower::arith::LoweredConst;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::{IndirectDispatchLayout as Records, GRID_TILE_THREADS, NONUNIFORM};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, Type as SType};

/// SPIR-V words of a dispatch's encoding, an upper estimate past the header's reads.
pub const WORDS: u32 = 2_400;

/// The most values one operand's constants are looked for through.
const LOOKED: usize = 64;

/// The most threads of a threadgroup along an axis: Metal's, and what a region's nominal size
/// holds.
pub(super) const MOST_SIDE: u32 = 1024;

/// The tiles a function's dispatch may run in, by the powers of two of their sides, each of
/// [`GRID_TILE_THREADS`] threads: of those that launch as few, the first.
const TILES: [[u32; 3]; 6] = [
    [7, 1, 0],
    [8, 0, 0],
    [4, 4, 0],
    [3, 3, 2],
    [0, 8, 0],
    [0, 0, 8],
];

const _: () = {
    let mut rest: &[[u32; 3]] = &TILES;
    while let [[x, y, z], others @ ..] = rest {
        assert!(1 << (*x + *y + *z) == GRID_TILE_THREADS);
        rest = others;
    }
};

/// The constants that reach `v` through selects and phis; `None` where another value does.
fn constants(cx: &SelectCx<'_>, v: Value) -> Option<Vec<LoweredConst>> {
    let mut reached = vec![v];
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(&v) = reached.get(at) {
        at += 1;
        if let Some(constant) = cx.constant(v) {
            found.push(constant);
            continue;
        }
        let Value::Inst(id) = v else {
            return None;
        };
        let next: Vec<Value> = match &cx.body.insts.get(id)?.kind {
            // A vector condition mixes the lanes of the two.
            InstKind::Select { c, t, f, .. }
                if matches!(
                    cx.entry.module.types().get(cx.value_ty(*c)?)?,
                    crate::air::ir::Type::Int(1)
                ) =>
            {
                vec![*t, *f]
            }
            InstKind::Phi { incoming, .. } => incoming.iter().map(|&(v, _)| v).collect(),
            _ => return None,
        };
        for v in next {
            if !reached.contains(&v) {
                reached.push(v);
            }
        }
        if reached.len() > LOOKED {
            return None;
        }
    }
    Some(found)
}

/// The integers that reach `v`, each once; `[None]` where it is no constant.
pub(super) fn integers(cx: &SelectCx<'_>, v: Value) -> Vec<Option<u32>> {
    let of = |constant: LoweredConst| match constant {
        LoweredConst::Scalar { bits, .. } => u32::try_from(bits).ok(),
        _ => None,
    };
    let found = constants(cx, v).and_then(|all| all.into_iter().map(of).collect());
    match found {
        Some(all) => {
            let all: Vec<u32> = all;
            all.into_iter().map(Some).collect()
        }
        None => vec![None],
    }
}

/// The threadgroup sizes that reach `size` (a `uint3`), each once; `[None]` where one is no
/// constant.
pub(super) fn sizes(cx: &SelectCx<'_>, size: Value) -> Vec<Option<[u32; 3]>> {
    let of = |constant: LoweredConst| match constant {
        LoweredConst::Vector { lanes, .. } => {
            let sides = lanes.iter().map(|&n| u32::try_from(n).ok());
            <[u32; 3]>::try_from(sides.collect::<Option<Vec<u32>>>()?).ok()
        }
        _ => None,
    };
    let found: Option<Vec<[u32; 3]>> =
        constants(cx, size).and_then(|all| all.into_iter().map(of).collect());
    match found {
        Some(all) => all.into_iter().map(Some).collect(),
        None => vec![None],
    }
}

/// States the threadgroup sizes that reach `size`, a dispatch's, of threads where `threads`.
pub(super) fn state_sizes(cx: &mut SelectCx<'_>, size: Value, threads: bool) {
    for size in sizes(cx, size) {
        cx.facts
            .insert(RuntimeFact::EncodedDispatch { size, threads });
    }
}

/// States the threadgroup memory a command is given: the lengths that reach `length` at the
/// indices that reach `index`.
pub(super) fn state_lengths(cx: &mut SelectCx<'_>, length: Value, index: Value) {
    let (lengths, indices) = (integers(cx, length), integers(cx, index));
    for &index in &indices {
        for &length in &lengths {
            cx.facts
                .insert(RuntimeFact::EncodedThreadgroupMemory { index, length });
        }
    }
}

/// The two `uint3` operands of a dispatch or a stage-in region.
pub(super) fn pair(cx: &SelectCx<'_>, a: Value, b: Value) -> Result<[ValueId; 2], Error> {
    Ok([value(cx, a)?, value(cx, b)?])
}

/// The three lanes of `v`.
pub(super) fn lanes(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
) -> BResult<[SValue; 3]> {
    let v = cx.operand(fb, v)?;
    Ok([
        fb.composite_extract(v, &[0])?,
        fb.composite_extract(v, &[1])?,
        fb.composite_extract(v, &[2])?,
    ])
}

/// Whether a region holds a threadgroup of `size` threads along an axis, at most `most`
/// ([`MOST_SIDE`]), and that side, 1 where it does not.
pub(super) fn side_of(
    fb: &mut FunctionBuilder<'_>,
    size: SValue,
    most: SValue,
) -> BResult<(SValue, SValue)> {
    let one = fb.u32_value(1)?;
    let less = fb.binary(BinOp::ISub, size, one)?;
    let held = fb.binary(BinOp::ULessThan, less, most)?;
    Ok((held, fb.select(held, size, one)?))
}

/// `nominal`, a region's packed size, with `side` as its axis from bit `shift` on.
pub(super) fn packed(
    fb: &mut FunctionBuilder<'_>,
    nominal: SValue,
    side: SValue,
    shift: u32,
) -> BResult<SValue> {
    let one = fb.u32_value(1)?;
    let side = fb.binary(BinOp::ISub, side, one)?;
    let at = fb.u32_value(shift)?;
    let side = fb.binary(BinOp::ShiftLeftLogical, side, at)?;
    fb.binary(BinOp::BitwiseOr, nominal, side)
}

/// `n / 2^k` rounded up, and whether `2^k` does not divide `n`.
fn covering(fb: &mut FunctionBuilder<'_>, n: SValue, k: u32) -> BResult<(SValue, SValue)> {
    let (zero, one) = (fb.u32_value(0)?, fb.u32_value(1)?);
    let mask = fb.u32_value((1 << k) - 1)?;
    let left = fb.binary(BinOp::BitwiseAnd, n, mask)?;
    let part = fb.binary(BinOp::INotEqual, left, zero)?;
    let k = fb.u32_value(k)?;
    let whole = fb.binary(BinOp::ShiftRightLogical, n, k)?;
    let more = fb.select(part, one, zero)?;
    Ok((fb.binary(BinOp::IAdd, whole, more)?, part))
}

/// A cover of a grid by tiles.
#[derive(Clone, Copy)]
struct Cover {
    /// The tiles along each axis.
    counts: [SValue; 3],
    /// Their size, as a region packs it.
    nominal: SValue,
    /// Whether some lie partly past the grid.
    past: SValue,
    /// How many they are, a `u64`.
    all: SValue,
}

/// The tiles of sides `2^k` that cover a grid of `threads`.
fn cover(fb: &mut FunctionBuilder<'_>, threads: [SValue; 3], k: [u32; 3]) -> BResult<Cover> {
    let (x, across) = covering(fb, threads[0], k[0])?;
    let (y, down) = covering(fb, threads[1], k[1])?;
    let (z, deep) = covering(fb, threads[2], k[2])?;
    let past = fb.binary(BinOp::LogicalOr, across, down)?;
    let past = fb.binary(BinOp::LogicalOr, past, deep)?;
    let u64_ = fb.uint_ty(64)?;
    let mut all = fb.convert(ConvOp::UConvert, x, u64_)?;
    for count in [y, z] {
        let count = fb.convert(ConvOp::UConvert, count, u64_)?;
        all = fb.binary(BinOp::IMul, all, count)?;
    }
    let [nx, ny, nz] = k.map(|k| (1u32 << k) - 1);
    Ok(Cover {
        counts: [x, y, z],
        nominal: fb.u32_value(nx | ny << 10 | nz << 20)?,
        past,
        all,
    })
}

/// The cover of a grid of `threads` of the fewest tiles.
fn tiles(fb: &mut FunctionBuilder<'_>, threads: [SValue; 3]) -> BResult<Cover> {
    let [first, others @ ..] = TILES;
    let mut best = cover(fb, threads, first)?;
    for k in others {
        let next = cover(fb, threads, k)?;
        let fewer = fb.binary(BinOp::ULessThan, next.all, best.all)?;
        for (held, count) in best.counts.iter_mut().zip(next.counts) {
            *held = fb.select(fewer, count, *held)?;
        }
        best.nominal = fb.select(fewer, next.nominal, best.nominal)?;
        best.past = fb.select(fewer, next.past, best.past)?;
        best.all = fb.select(fewer, next.all, best.all)?;
    }
    Ok(best)
}

/// Puts in `stores` the words of a dispatch of `grid` at threadgroup size `size` (each a `uint3`),
/// `grid` in threads where `threads`, past a command's slot words at `past_slots`.
pub(super) fn put_dispatch(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    ([grid, size], threads): ([ValueId; 2], bool),
    stores: &mut Vec<(SValue, SValue, u8)>,
) -> BResult<()> {
    let (grid, size) = (lanes(cx, fb, grid)?, lanes(cx, fb, size)?);
    let (zero, one) = (fb.u32_value(0)?, fb.u32_value(1)?);
    let most = fb.u32_value(MOST_SIDE)?;
    // By axis, the grid in threads and in threadgroups.
    let (mut in_threads, mut groups) = (grid, grid);
    let mut nominal = zero;
    let bool_ = fb.module().ty(SType::Bool)?;
    let mut runs = fb.scalar_value(bool_, 1)?;
    let mut ragged = zero;
    let axes = in_threads.iter_mut().zip(&mut groups);
    for ((axis_threads, axis_groups), (size, shift)) in axes.zip(size.into_iter().zip([0, 10, 20]))
    {
        let (held, side) = side_of(fb, size, most)?;
        match threads {
            false => *axis_threads = fb.binary(BinOp::IMul, *axis_groups, side)?,
            true => {
                let whole = fb.binary(BinOp::UDiv, *axis_threads, side)?;
                let left = fb.binary(BinOp::UMod, *axis_threads, side)?;
                let part = fb.binary(BinOp::INotEqual, left, zero)?;
                let part = fb.select(part, one, zero)?;
                *axis_groups = fb.binary(BinOp::IAdd, whole, part)?;
                ragged = fb.binary(BinOp::BitwiseOr, ragged, part)?;
            }
        }
        let any = fb.binary(BinOp::INotEqual, *axis_groups, zero)?;
        runs = fb.binary(BinOp::LogicalAnd, runs, held)?;
        runs = fb.binary(BinOp::LogicalAnd, runs, any)?;
        nominal = packed(fb, nominal, side, shift)?;
    }
    let mut tiled = tiles(fb, in_threads)?;
    for count in tiled.counts.iter_mut().chain(&mut groups) {
        *count = fb.select(runs, *count, zero)?;
    }
    let flag = fb.u32_value(NONUNIFORM)?;
    let past = fb.select(tiled.past, flag, zero)?;
    let ragged = fb.binary(BinOp::IMul, ragged, flag)?;
    // The word past either's counts is the command's pipeline state's ([`put_state`]).
    for (at, counts) in [
        (Records::TILES_PAST_SLOTS, tiled.counts),
        (Records::GROUPS_PAST_SLOTS, groups),
    ] {
        put_words(fb, stores, (past_slots, at), &counts)?;
    }
    let [x, y, z] = in_threads;
    let words = [
        (
            Records::TILE_REGION_PAST_SLOTS,
            [zero, zero, zero, tiled.nominal],
        ),
        (Records::TILE_REGION_PAST_SLOTS + 16, [x, y, z, past]),
        (Records::REGION_PAST_SLOTS, [zero, zero, zero, nominal]),
        (Records::REGION_PAST_SLOTS + 16, [x, y, z, ragged]),
    ];
    for (at, words) in words {
        put_words(fb, stores, (past_slots, at), &words)?;
    }
    Ok(())
}

/// Puts in `stores` the words of the stage-in region from `origin` of `size`.
pub(super) fn put_stage_in(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    [origin, size]: [ValueId; 2],
    stores: &mut Vec<(SValue, SValue, u8)>,
) -> BResult<()> {
    let ([x, y, z], [w, h, d]) = (lanes(cx, fb, origin)?, lanes(cx, fb, size)?);
    let at = (past_slots, Records::STAGE_IN_REGION_PAST_SLOTS);
    put_words(fb, stores, at, &[x, y, z, w, h, d])
}

/// Puts in `stores` the pipeline state's word `state` (a `u32`), beside the counts of each form.
pub(super) fn put_state(
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    state: SValue,
    stores: &mut Vec<(SValue, SValue, u8)>,
) -> BResult<()> {
    for counts in [Records::TILES_PAST_SLOTS, Records::GROUPS_PAST_SLOTS] {
        let at = (past_slots, counts + Records::STATE_PAST_COUNTS);
        put_words(fb, stores, at, &[state])?;
    }
    Ok(())
}

/// Puts in `stores` the words of a reset.
pub(super) fn put_reset(
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    stores: &mut Vec<(SValue, SValue, u8)>,
) -> BResult<()> {
    let none = [fb.u32_value(0)?; 8];
    let counts = (past_slots, Records::TILES_PAST_SLOTS);
    put_words(fb, stores, counts, &none)?;
    let region = (past_slots, Records::STAGE_IN_REGION_PAST_SLOTS);
    put_words(fb, stores, region, &none[..6])
}

/// The address of the threadgroup memory length at `index` (a `u32`) of the command whose bytes past
/// its slots' words start at `past_slots`.
pub(super) fn length_at(
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    index: SValue,
) -> BResult<SValue> {
    let four = fb.u32_value(4)?;
    let at = fb.binary(BinOp::IMul, index, four)?;
    let past = fb.u32_value(Records::PAST_SLOTS)?;
    let at = fb.binary(BinOp::IAdd, at, past)?;
    let at = wide(fb, at)?;
    fb.binary(BinOp::IAdd, past_slots, at)
}

/// Emit zeros over the `lengths` (a `u32`) threadgroup memory lengths of the command whose bytes past
/// its slots' words start at `past_slots`.
pub(super) fn reset_lengths(
    fb: &mut FunctionBuilder<'_>,
    past_slots: SValue,
    lengths: SValue,
) -> BResult<()> {
    let at = fb.u64_value(u64::from(Records::PAST_SLOTS))?;
    let first = fb.binary(BinOp::IAdd, past_slots, at)?;
    let bytes = length_bytes(fb, lengths)?;
    copy_bytes(fb, Bytes::Zeros, first, bytes)
}

/// The bytes `lengths` (a `u32`) threadgroup memory lengths take of a command.
fn length_bytes(fb: &mut FunctionBuilder<'_>, lengths: SValue) -> BResult<SValue> {
    let one = fb.u32_value(1)?;
    let pairs = fb.binary(BinOp::IAdd, lengths, one)?;
    let pairs = fb.binary(BinOp::ShiftRightLogical, pairs, one)?;
    let three = fb.u32_value(3)?;
    fb.binary(BinOp::ShiftLeftLogical, pairs, three)
}

/// Emit the copy of command `source` over command `target` (each a buffer's word and a command's
/// index), where both indices lie below their buffer's capacity.
pub(super) fn emit_copy(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    target: (SValue, SValue),
    source: (SValue, SValue),
) -> BResult<()> {
    let to = headers(fb, target.0, &[])?;
    let from = headers(fb, source.0, &[])?;
    let (
        &[written, to_slots, to_lengths, to_stride],
        &[read, from_slots, from_lengths, from_stride],
    ) = (to.as_slice(), from.as_slice())
    else {
        return Err(cx.fail("an indirect command buffer's header without its words"));
    };
    let writes = fb.binary(BinOp::ULessThan, target.1, written)?;
    let reads = fb.binary(BinOp::ULessThan, source.1, read)?;
    let valid = fb.binary(BinOp::LogicalAnd, writes, reads)?;
    let copy: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let to = command_at(fb, target.0, target.1, to_stride)?;
        let from = command_at(fb, source.0, source.1, from_stride)?;
        let each = fb.u32_value(Records::SLOT_BYTES)?;
        let to_bytes = fb.binary(BinOp::IMul, to_slots, each)?;
        let from_bytes = fb.binary(BinOp::IMul, from_slots, each)?;
        let fewer = fb.binary(BinOp::ULessThan, to_bytes, from_bytes)?;
        let bytes = fb.select(fewer, to_bytes, from_bytes)?;
        copy_bytes(fb, Bytes::At(from), to, bytes)?;
        let past = wide(fb, to_bytes)?;
        let to = fb.binary(BinOp::IAdd, to, past)?;
        let past = wide(fb, from_bytes)?;
        let from = fb.binary(BinOp::IAdd, from, past)?;
        // The lengths lie past the dispatch, at the same place in both.
        let fewer = fb.binary(BinOp::ULessThan, to_lengths, from_lengths)?;
        let lengths = fb.select(fewer, to_lengths, from_lengths)?;
        let lengths = length_bytes(fb, lengths)?;
        let bytes = fb.u32_value(Records::PAST_SLOTS)?;
        let bytes = fb.binary(BinOp::IAdd, bytes, lengths)?;
        copy_bytes(fb, Bytes::At(from), to, bytes)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, copy, None)?;
    Ok(())
}
