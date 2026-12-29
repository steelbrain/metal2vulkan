//! Variables that some path reads before it stored them start at 0.
//!
//! The structurizer joins values through `Function` variables (`structurize::demote`). Where it
//! leads several paths through one join, a path that has no value for a variable leaves it unset,
//! and the read behind the join stands behind a flag on that path. No execution uses such a value,
//! so the module is right without one. NVIDIA's driver 620.85.02 answers it wrong on an RTX 2080,
//! with its optimizer on and off: a place two kinds of paths keep in a variable each, unset on the
//! other's, came out undefined behind the join, and the store there was lost.
//!
//! [`start_at_zero`] gives each such variable an initializer of 0, on every device: one of which
//! some load is reached from the function's start by a path with no store before it, as the
//! function's blocks say. A variable that is stored before its every read has none, and one written
//! by parts or whose pointer goes elsewhere is left as it is.
//!
//! Loops were tried on that card too, kernels of one store after a loop and of one in each trip.
//! Where the path stays the same from trip to trip and each trip's own values are left unset, it
//! lost each trip's store; where the path changes, none. An initializer reaches the first trip
//! alone, so what ends a value at each trip's top, `spirv::carry`, stores a null there and never an
//! undefined value.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::spirv::ids::{BlockId, Value, VarId};
use crate::spirv::ir::{Constant, Function, Inst, TypedModule};

/// No variable the pass reads: the sentinel of [`Own`].
pub(super) const NONE: u32 = u32::MAX;

/// How many words of a row one work unit reads.
pub(super) const ROW: usize = 16;

/// The place of each variable of a function among those the pass reads, by the variable's value. One
/// table serves a module's functions in turn: every operand of every instruction is looked up.
pub(super) struct Own(Vec<u32>);

impl Own {
    /// No variable, for a module of `values` values.
    pub(super) fn new(values: usize) -> Own {
        Own(vec![NONE; values])
    }

    pub(super) fn get(&self, v: Value) -> Option<usize> {
        (self.0.get(v.index()).copied())
            .filter(|&k| k != NONE)
            .and_then(|k| usize::try_from(k).ok())
    }

    pub(super) fn set(&mut self, v: Value, k: u32) {
        if let Some(held) = self.0.get_mut(v.index()) {
            *held = k;
        }
    }
}

/// Give each variable that needs one an initializer of 0. Returns how many it gave one.
pub fn start_at_zero(m: &mut TypedModule, meter: &mut Meter) -> Result<u32, Error> {
    let mut given = 0u32;
    let mut table = 0usize;
    meter.hold::<u32>(&mut table, m.values.len())?;
    let mut own = Own::new(m.values.len());
    for f in 0..m.functions.len() {
        let mut held = 0usize;
        let func = (m.functions.get(f)).ok_or_else(|| invariant("function"))?;
        let unset = unset(m, func, &mut own, meter, &mut held);
        meter.release(held);
        for var in &func.vars {
            if let Some(var) = m.vars.get(var.index()) {
                own.set(var.value, NONE);
            }
        }
        for var in unset? {
            let ty = m.vars.get(var.index()).map(|v| v.pointee);
            let ty = ty.ok_or_else(|| invariant("a function's variable"))?;
            let zero = m.constant(Constant::Null { ty })?;
            if let Some(v) = m.vars.get_mut(var.index()) {
                v.init = Some(zero);
            }
            given = given.saturating_add(1);
        }
    }
    meter.release(table);
    Ok(given)
}

/// The rows of a table of bits, one row a block and one bit a variable.
pub(super) struct Rows {
    bits: Vec<u64>,
    width: usize,
}

impl Rows {
    pub(super) fn new(rows: usize, width: usize, bits: u64) -> Rows {
        Rows {
            bits: vec![bits; rows.saturating_mul(width)],
            width,
        }
    }

    pub(super) fn row(&self, at: usize) -> &[u64] {
        (self.bits.get(at * self.width..(at + 1) * self.width)).unwrap_or_default()
    }

    pub(super) fn row_mut(&mut self, at: usize) -> &mut [u64] {
        let row = at * self.width..(at + 1) * self.width;
        self.bits.get_mut(row).unwrap_or_default()
    }
}

/// The variables of `func` that hold plain data, have no initializer and are read and stored whole,
/// of which some load is reached with no store before it.
fn unset(
    m: &TypedModule,
    func: &Function,
    own: &mut Own,
    meter: &mut Meter,
    held: &mut usize,
) -> Result<Vec<VarId>, Error> {
    let mut vars = Vec::new();
    meter.hold::<u8>(held, func.vars.len().saturating_mul(5))?;
    for id in &func.vars {
        let var = (m.vars.get(id.index())).ok_or_else(|| invariant("a function's variable"))?;
        if var.init.is_none() && m.types.facts(var.pointee)?.whole_data() {
            let k = u32::try_from(vars.len()).map_err(|_| invariant("a function's variables"))?;
            own.set(var.value, k);
            vars.push(*id);
        }
    }
    if vars.is_empty() {
        return Ok(Vec::new());
    }
    let block = |i: usize| {
        (func.blocks.get(i))
            .and_then(|b| m.blocks.get(b.index()))
            .ok_or_else(|| invariant("block"))
    };
    let n = func.blocks.len();
    let width = vars.len().div_ceil(64);
    let mut edges = 0usize;
    for i in 0..n {
        edges += block(i)?.term.targets().count();
    }
    let tables = (n.saturating_mul(width)).saturating_mul(2 * 8);
    let lists = (n.saturating_mul(24 + 8 + 1)).saturating_add(edges.saturating_mul(8));
    meter.hold::<u8>(held, tables.saturating_add(lists))?;

    // Each block's predecessors, and the variables it stores.
    let places: BTreeMap<BlockId, usize> = (func.blocks.iter().copied().zip(0..)).collect();
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stored = Rows::new(n, width, 0);
    let mut whole = vec![true; vars.len()];
    for i in 0..n {
        let b = block(i)?;
        tick(meter, 1 + b.insts.len())?;
        for t in b.term.targets() {
            if let Some(list) = places.get(&t).and_then(|&t| before.get_mut(t)) {
                list.push(i);
            }
        }
        let mut elsewhere = |v: Value| {
            if let Some(w) = own.get(v).and_then(|k| whole.get_mut(k)) {
                *w = false;
            }
        };
        for phi in &b.phis {
            phi.incoming.iter().for_each(|&(v, _)| elsewhere(v));
        }
        b.term.for_each_value(&mut elsewhere);
        for node in &b.insts {
            match &node.inst {
                Inst::Load { .. } => {}
                Inst::Store { ptr, value, .. } => {
                    elsewhere(*value);
                    if let Some(k) = own.get(*ptr) {
                        set(stored.row_mut(i), k);
                    }
                }
                other => other.for_each_value(&mut elsewhere),
            }
        }
    }

    // The variables stored on every path into each block: every one until a path shows otherwise.
    // A block is looked at again only where one before it has changed.
    let mut into = Rows::new(n, width, u64::MAX);
    into.row_mut(0).fill(0);
    let mut meet = vec![0u64; width];
    let mut stale = vec![true; n];
    loop {
        let mut changed = false;
        for (i, before) in before.iter().enumerate().skip(1) {
            tick(meter, 1)?;
            let Some(look) = stale.get_mut(i).filter(|stale| **stale) else {
                continue;
            };
            *look = false;
            tick(meter, (1 + before.len()).saturating_mul(width / ROW + 1))?;
            meet.copy_from_slice(into.row(i));
            for &p in before {
                let on_leaving = into.row(p).iter().zip(stored.row(p));
                for (bits, (into, stored)) in meet.iter_mut().zip(on_leaving) {
                    *bits &= into | stored;
                }
            }
            if meet != into.row(i) {
                into.row_mut(i).copy_from_slice(&meet);
                changed = true;
                for t in block(i)?.term.targets() {
                    if let Some(stale) = places.get(&t).and_then(|&t| stale.get_mut(t)) {
                        *stale = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut unset = vec![false; vars.len()];
    for i in 0..n {
        meet.copy_from_slice(into.row(i));
        let b = block(i)?;
        tick(meter, b.insts.len())?;
        for node in &b.insts {
            match &node.inst {
                Inst::Load { ptr, .. } => {
                    if let Some(k) = own.get(*ptr) {
                        let held = meet
                            .get(k / 64)
                            .is_some_and(|bits| bits >> (k % 64) & 1 == 1);
                        if let (false, Some(u)) = (held, unset.get_mut(k)) {
                            *u = true;
                        }
                    }
                }
                Inst::Store { ptr, .. } => {
                    if let Some(k) = own.get(*ptr) {
                        set(&mut meet, k);
                    }
                }
                _ => {}
            }
        }
    }
    let kept = unset
        .iter()
        .zip(&whole)
        .map(|(&unset, &whole)| unset && whole);
    Ok((vars.into_iter().zip(kept))
        .filter_map(|(var, kept)| kept.then_some(var))
        .collect())
}

/// Set bit `k` of `row`.
pub(super) fn set(row: &mut [u64], k: usize) {
    if let Some(bits) = row.get_mut(k / 64) {
        *bits |= 1 << (k % 64);
    }
}

pub(super) fn tick(meter: &mut Meter, units: usize) -> Result<(), Error> {
    meter.tick(u32::try_from(units).unwrap_or(u32::MAX))?;
    Ok(())
}

#[cfg(test)]
mod tests;
