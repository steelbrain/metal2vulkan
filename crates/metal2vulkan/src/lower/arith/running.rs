//! Running sums of 64-bit numbers whose steps count up themselves.
//!
//! `for (ulong i = 0; i < n; ++i) s += i;` has a sum that needs no loop, and NVIDIA's compiler puts
//! it there where nothing else is left of the loop. The product in it takes more than 64 bits, for
//! which that compiler has no code: it ends the process that makes the pipeline (driver 615.71.09
//! on an RTX 5080, the conformance case `sums-of-a-counter-in-64-bits`). A sum of 32-bit numbers it
//! closes, and one whose halves are added apart it leaves a loop.
//!
//! Metal's own compiler closes most such loops itself, and canonicalization computes what it puts
//! there in words. What it leaves is a loop whose sum it takes for too long, and a library built
//! without optimization. No Vulkan query tells a driver with the fault, so the forms here are for
//! the profile whose description states it
//! ([`counter_sums_unusable`](crate::device::DeviceDescription::counter_sums_unusable), which the
//! runtime sets by its driver-bug table) and no other profile. There each addition or subtraction
//! that [`plan`] finds is computed in two parts ([`super::math::sum_in_parts`]): what is added and
//! the low half of what the place held as a 64-bit sum, whose high half then takes the other half.
//! It costs one 32-bit addition more. The halves of what is added are not taken apart instead: where the
//! high one is known to be zero nothing would stand between that compiler and the sum, and it dies.
//!
//! What is marked:
//!
//! - it changes a place, a phi or a variable of the thread's own that stayed in memory: the place
//!   reads it back through sums, differences and steps of a pointer alone, so it adds to what the
//!   place held; and
//! - what it adds is worked out, by anything but a read of memory, from a place that is changed so.
//!
//! The counter itself steps by what does not count and stays the device's addition, as does a sum
//! of numbers read from memory, both of which that compiler takes. A sum that some turns leave as it
//! was is found where the loop's header takes the old value from another of its blocks, and not where
//! a phi or a choice inside the loop does; the driver closes neither. A missed sum ends a process and
//! a mark too many costs an addition, for the parts make the same number: so no mark waits for
//! a proof that a loop goes round or that the sum would be closed.
//!
//! A pointer a loop walks, `p += i`, is such a sum where it is held as its 64-bit address: one read
//! from memory or made of an integer (`access::dynamic`). One that names its buffer is held as a
//! 32-bit offset, whose sum the driver closes.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::{BinOp as AirBin, Body, CastOp, InstId, InstKind, Value};
use crate::budget::Meter;
use crate::error::Error;
use crate::lower::select::SelectCx;

/// The values one value is worked out from that are looked at, at most.
const REACH: usize = 64;

/// The additions and subtractions of `cx`'s body, and the steps of its pointers, to compute in
/// two parts, each with what it adds: none on a profile whose driver takes such a sum.
pub fn plan(cx: &SelectCx<'_>, m: &mut Meter) -> Result<BTreeMap<InstId, Value>, Error> {
    if !cx.profile.counter_sums_unusable() {
        return Ok(BTreeMap::new());
    }
    let body = cx.body;
    let mut stepped = BTreeSet::new();
    let mut steps = Vec::new();
    for (at, inst) in body.insts.iter() {
        m.tick(1)?;
        let mut taken = |place: InstId, v: Value| -> Result<(), Error> {
            let found = chain(body, v, place, m)?;
            if !found.is_empty() {
                stepped.insert(place);
            }
            steps.extend(found);
            Ok(())
        };
        match &inst.kind {
            InstKind::Phi { incoming, .. } => {
                for &(v, _) in incoming.iter() {
                    taken(at, v)?;
                }
            }
            &InstKind::Store { val, ptr, .. } => {
                if let Some(place) = own(body, ptr) {
                    taken(place, val)?;
                }
            }
            _ => {}
        }
    }
    let mut running = BTreeMap::new();
    for (at, by) in steps {
        if counts(body, by, &stepped, m)? {
            running.insert(at, by);
        }
    }
    Ok(running)
}

/// The variable of the thread's own that `ptr` points into, if it is one.
fn own(body: &Body, mut ptr: Value) -> Option<InstId> {
    for _ in 0..REACH {
        let Value::Inst(at) = ptr else { return None };
        match body.insts.get(at).map(|i| &i.kind)? {
            InstKind::Alloca { .. } => return Some(at),
            InstKind::Gep { base, .. } => ptr = *base,
            InstKind::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                v,
            } => ptr = *v,
            _ => return None,
        }
    }
    None
}

/// The place whose value `at` is: the phi itself, or the variable it loads from.
fn place(body: &Body, at: InstId) -> Option<InstId> {
    match body.insts.get(at).map(|i| &i.kind)? {
        InstKind::Phi { .. } => Some(at),
        InstKind::Load { ptr, .. } => own(body, *ptr),
        _ => None,
    }
}

/// The additions, subtractions and pointer steps between what `held` holds and `v`, a value it
/// takes, each with what it adds: none where `v` is not what it holds and something more.
fn chain(
    body: &Body,
    v: Value,
    held: InstId,
    m: &mut Meter,
) -> Result<Vec<(InstId, Value)>, Error> {
    // Each value reached, with the additions on the way to it.
    let mut left = vec![(v, Vec::new())];
    let mut seen = BTreeSet::new();
    while let Some((v, way)) = left.pop() {
        m.tick(1)?;
        let Value::Inst(at) = v else { continue };
        if place(body, at) == Some(held) {
            return Ok(way);
        }
        if seen.len() == REACH || !seen.insert(at) {
            continue;
        }
        let mut step = |on: Value, by: &[Value]| {
            let mut way = way.clone();
            way.extend(by.iter().map(|&by| (at, by)));
            left.push((on, way));
        };
        match body.insts.get(at).map(|i| &i.kind) {
            Some(&InstKind::BinOp { op, a, b, .. }) => match op {
                AirBin::Add => {
                    step(a, &[b]);
                    step(b, &[a]);
                }
                AirBin::Sub => step(a, &[b]),
                _ => {}
            },
            Some(InstKind::Gep { base, indices, .. }) => step(*base, indices),
            Some(&InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            }) => step(v, &[]),
            _ => {}
        }
    }
    Ok(Vec::new())
}

/// Whether `v` is worked out, by anything but a read of memory, from what one of the places
/// `stepped` holds; it is taken to be where it is worked out from more than [`REACH`] values.
fn counts(body: &Body, v: Value, stepped: &BTreeSet<InstId>, m: &mut Meter) -> Result<bool, Error> {
    let mut left = vec![v];
    let mut seen = BTreeSet::new();
    while let Some(v) = left.pop() {
        m.tick(1)?;
        let Value::Inst(at) = v else { continue };
        if !seen.insert(at) {
            continue;
        }
        if seen.len() > REACH || place(body, at).is_some_and(|p| stepped.contains(&p)) {
            return Ok(true);
        }
        match body.insts.get(at).map(|i| &i.kind) {
            None
            | Some(
                InstKind::Phi { .. }
                | InstKind::Load { .. }
                | InstKind::AtomicRmw { .. }
                | InstKind::CmpXchg { .. }
                | InstKind::Alloca { .. },
            ) => {}
            Some(kind) => kind.for_each_value(|v| left.push(v)),
        }
    }
    Ok(false)
}
