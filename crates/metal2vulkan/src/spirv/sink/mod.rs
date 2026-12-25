//! Loads of the parameter block, and what is computed from them, moved down to their first use.
//!
//! The entry hooks load every field of the parameter block (`lower::access::table`) in the
//! function's first block, where each dominates every use. A kernel of hundreds of buffer
//! arguments then holds each one's address and limit, four words, from its first instruction to
//! the argument's own access. A driver's compiler keeps a load where it stands, so it spills:
//! 2,221 scalar registers for a kernel that reads 499 buffers in turn on a Radeon 780M (RADV),
//! whose code was 88,888 bytes. With each load at its first use it spills none, and its code is
//! 37,016 bytes.
//!
//! [`sink_block_loads`] moves, out of the function's first block:
//!
//! - each load of the parameter block, which nothing writes while the module runs;
//! - each instruction that computes its result from its operands alone ([`Inst::is_computation`])
//!   and takes a moved value;
//! - the address of a moved load: each computation or access chain that moved instructions alone
//!   take.
//!
//! Each goes to just before its first use where that stands in the first block or in a later block
//! of the function's spine: the blocks every path through the function passes once, in order, from the
//! first block over each construct to its merge ([`spine`]). Where the first use stands inside a
//! construct, it goes to the end of the spine's block that heads it. So nothing goes into a loop or
//! a branch, and each load runs once, as it did. The moved values are the same values, computed
//! later: nothing an invocation computes changes.

#[cfg(test)]
mod tests;

use crate::budget::Meter;
use crate::error::Error;
use crate::spirv::ids::{BlockId, FuncId, Value};
use crate::spirv::ir::{Inst, InstNode, Merge, Terminator, TypedModule, ValueOrigin};

/// A place in the function: a block of its spine by its number, and an instruction of the block by
/// its index, `END` for the block's end. Ordered as the function runs them.
type Place = (u32, u32);

/// The end of a block, past its last instruction.
const END: u32 = u32::MAX;

/// Move `lines`, the loads of the parameter block in their function's first block, and what is
/// computed from them down to their first use (the module docs). Returns the loads moved.
pub fn sink_block_loads(
    m: &mut TypedModule,
    lines: &[Value],
    meter: &mut Meter,
) -> Result<u32, Error> {
    // One that nothing read has left the module (`spirv::dead`).
    let stands = |line: &Value| match m.values.get(line.index())?.origin {
        ValueOrigin::Inst(b) => {
            let func = m.functions.get(m.blocks.get(b.index())?.func.index())?;
            (func.blocks.first() == Some(&b)).then_some(b)
        }
        _ => None,
    };
    let Some(first) = lines.iter().find_map(stands) else {
        return Ok(0);
    };
    let Some(block) = m.blocks.get(first.index()) else {
        return Ok(0);
    };
    let (func, count) = (block.func, block.insts.len());
    let bytes = (m.values.len())
        .saturating_mul(size_of::<Option<Place>>() + 2)
        .saturating_add(
            m.blocks
                .len()
                .saturating_mul(size_of::<Option<(u32, bool)>>()),
        )
        .saturating_add(count.saturating_mul(size_of::<(Place, InstNode)>()));
    meter.charge(bytes)?;
    let moved = sink(m, (func, first), lines, meter);
    meter.release(bytes);
    moved
}

fn sink(
    m: &mut TypedModule,
    (func, first): (FuncId, BlockId),
    lines: &[Value],
    meter: &mut Meter,
) -> Result<u32, Error> {
    let spine = spine(m, first);
    let region = regions(m, &spine, meter)?;
    let uses = later_uses(m, (func, first), &region, meter)?;
    let targets = targets(m, first, lines, uses);
    let Some(block) = m.blocks.get(first.index()) else {
        return Ok(0);
    };
    // Each moved instruction with its place, in the block's order: a definition before its uses,
    // which the stable sort keeps among those of one place.
    let mut moving: Vec<(Place, InstNode)> = (block.insts.iter().zip(&targets))
        .filter_map(|(node, to)| Some(((*to)?, node.clone())))
        .collect();
    moving.sort_by_key(|&(to, _)| to);
    let loads = moving
        .iter()
        .filter(|(_, n)| n.result.is_some_and(|v| lines.contains(&v)));
    let loads = u32::try_from(loads.count()).unwrap_or(u32::MAX);
    let mut moving = moving.into_iter().peekable();
    for (number, &b) in (0u32..).zip(&spine) {
        let Some(block) = m.blocks.get(b.index()) else {
            continue;
        };
        if moving.peek().is_none_or(|&((to, _), _)| to > number) && b != first {
            continue;
        }
        meter.tick(u32::try_from(block.insts.len()).unwrap_or(u32::MAX))?;
        let mut insts = Vec::with_capacity(block.insts.len());
        for (at, node) in (0u32..).zip(&block.insts) {
            while let Some((_, moved)) = moving.next_if(|&(to, _)| to <= (number, at)) {
                insts.push(moved);
            }
            if b != first || targets.get(at as usize).is_none_or(Option::is_none) {
                insts.push(node.clone());
            }
        }
        while let Some((_, moved)) = moving.next_if(|&(to, _)| to <= (number, END)) {
            insts.push(moved);
        }
        for v in insts.iter().filter_map(|n| n.result) {
            if let Some(def) = m.values.get_mut(v.index()) {
                def.origin = ValueOrigin::Inst(b);
            }
        }
        if let Some(block) = m.blocks.get_mut(b.index()) {
            block.insts = insts;
        }
    }
    Ok(loads)
}

/// The function's spine from `first`: each block every path passes once, in order. The next of one
/// that heads a construct is the construct's merge, of one that enters a loop the loop's merge, and
/// of one that branches to a block no other does, that block.
fn spine(m: &TypedModule, first: BlockId) -> Vec<BlockId> {
    let mut entered = vec![0u32; m.blocks.len()];
    for b in &m.blocks {
        for t in b.term.targets() {
            if let Some(n) = entered.get_mut(t.index()) {
                *n = n.saturating_add(1);
            }
        }
    }
    let mut spine = vec![first];
    let mut at = first;
    while let Some(block) = m.blocks.get(at.index()) {
        let next = match (block.merge, &block.term) {
            (Some(Merge::Selection { merge }), _) => merge,
            (None, Terminator::Branch(to)) => match m.blocks.get(to.index()).map(|b| b.merge) {
                Some(Some(Merge::Loop { merge, .. })) => merge,
                Some(_) if entered.get(to.index()) == Some(&1) => *to,
                _ => break,
            },
            _ => break,
        };
        if spine.contains(&next) {
            break;
        }
        spine.push(next);
        at = next;
    }
    spine
}

/// The number of the last block of `spine` that every path to each block passes, by [`BlockId`],
/// and whether the block is that one: a block of the spine's own number, one inside a construct its
/// head's. `None` for a block no path from the spine reaches.
fn regions(
    m: &TypedModule,
    spine: &[BlockId],
    meter: &mut Meter,
) -> Result<Vec<Option<(u32, bool)>>, Error> {
    let mut region = vec![None; m.blocks.len()];
    for (number, b) in (0u32..).zip(spine) {
        if let Some(r) = region.get_mut(b.index()) {
            *r = Some((number, true));
        }
    }
    for (number, b) in (0u32..).zip(spine) {
        let mut stack = vec![*b];
        while let Some(b) = stack.pop() {
            meter.tick(1)?;
            let Some(block) = m.blocks.get(b.index()) else {
                continue;
            };
            for t in block.term.targets() {
                if let Some(r @ None) = region.get_mut(t.index()) {
                    *r = Some((number, false));
                    stack.push(t);
                }
            }
        }
    }
    Ok(region)
}

/// Where each value is first used past the instructions of `first`, by [`Value`]: the least
/// [`Place`] of an instruction of another block, a phi (at the end of the block it takes the value
/// from) or a terminator that takes it.
fn later_uses(
    m: &TypedModule,
    (func, first): (FuncId, BlockId),
    region: &[Option<(u32, bool)>],
    meter: &mut Meter,
) -> Result<Vec<Option<Place>>, Error> {
    let mut uses: Vec<Option<Place>> = vec![None; m.values.len()];
    // A block no path reaches holds its uses at the first block's top, so what it takes stays.
    let place = |b: BlockId, at: u32| match region.get(b.index()).copied().flatten() {
        Some((number, true)) => (number, at),
        Some((number, false)) => (number, END),
        None => (0, 0),
    };
    for &b in (m.functions.get(func.index()).iter()).flat_map(|f| &f.blocks) {
        let Some(block) = m.blocks.get(b.index()) else {
            continue;
        };
        meter.tick(u32::try_from(block.insts.len()).unwrap_or(u32::MAX))?;
        for &(v, from) in block.phis.iter().flat_map(|phi| &phi.incoming) {
            add_use(&mut uses, v, place(from, END));
        }
        let others = if b == first {
            &[][..]
        } else {
            &block.insts[..]
        };
        for (at, node) in (0u32..).zip(others) {
            (node.inst).for_each_value(|v| add_use(&mut uses, v, place(b, at)));
        }
        (block.term).for_each_value(|v| add_use(&mut uses, v, place(b, END)));
    }
    Ok(uses)
}

/// Adds a use of `v` at `at` to `uses`, which keep each value's first.
fn add_use(uses: &mut [Option<Place>], v: Value, at: Place) {
    if let Some(first) = uses.get_mut(v.index()) {
        *first = Some(first.map_or(at, |first| first.min(at)));
    }
}

/// Where each instruction of block `first` moves, by its index, `None` for one that stays, of
/// `uses`, each value's first use past the block's instructions.
fn targets(
    m: &TypedModule,
    first: BlockId,
    lines: &[Value],
    mut uses: Vec<Option<Place>>,
) -> Vec<Option<Place>> {
    let Some(block) = m.blocks.get(first.index()) else {
        return Vec::new();
    };
    let marked = |marks: &[bool], v: Value| marks.get(v.index()).copied().unwrap_or(false);
    let set = |marks: &mut [bool], v: Value| {
        if let Some(mark) = marks.get_mut(v.index()) {
            *mark = true;
        }
    };
    // The loads of the parameter block, and what is computed of them.
    let mut given = vec![false; m.values.len()];
    lines.iter().for_each(|&line| set(&mut given, line));
    for node in &block.insts {
        let mut takes = false;
        node.inst.for_each_value(|v| takes |= marked(&given, v));
        if takes && node.inst.is_computation() {
            node.result.into_iter().for_each(|v| set(&mut given, v));
        }
    }
    // What anything that stays takes: from here, what the blocks past this one do.
    let mut held: Vec<bool> = uses.iter().map(Option::is_some).collect();
    // Last to first, so each comes after every use of it: it goes where the first of them went.
    let mut to = vec![None; block.insts.len()];
    for ((at, node), to) in block.insts.iter().enumerate().zip(&mut to).rev() {
        let at = u32::try_from(at).unwrap_or(END);
        let addresses = node.inst.is_computation() || matches!(node.inst, Inst::AccessChain { .. });
        *to = node
            .result
            .filter(|&v| marked(&given, v) || (addresses && !marked(&held, v)))
            .and_then(|v| uses.get(v.index()).copied().flatten());
        let place = to.unwrap_or((0, at));
        node.inst.for_each_value(|v| {
            add_use(&mut uses, v, place);
            if to.is_none() {
                set(&mut held, v);
            }
        });
    }
    to
}
