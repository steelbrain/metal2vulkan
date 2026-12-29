//! `bool`s a loop carries, kept as numbers for a compiler that reads them wrong.
//!
//! The structurizer joins values through `Function` variables (`structurize::demote`), so a `bool`
//! that one trip of a loop leaves for a later one lies in a variable of the entry: the shader's
//! own, and the flags of a predicated walk (`structurize::emit`). Mesa's compiler for Intel GPUs
//! keeps such a variable in one register the whole loop long and reads that register wrong in two
//! ways:
//!
//! - it drops a comparison as a repeat of the last one though the register was written between, so
//!   a flag that is a condition, is worked out anew and is a condition again goes by its old value;
//! - for the `not` of an `and`, `or` or `xor` it reads the inner instruction's operands again at
//!   the place of the `not`: of `c = !a && b; b = a && b; a = !c` the last reads the new `b`.
//!
//! [`keep_as_numbers`] gives each such variable a 32-bit number instead, a lane of a vector its
//! own: [`ON`] for true and 0 for false, chosen where it is stored, and compared where it is
//! loaded. What the module computes from the `bool` is as it was, but the operand is then a
//! comparison of its own and no register. No two loads compare with the same number, so no
//! comparison repeats another. It runs where the profile says that the compiler has the fault
//! ([`DeviceProfile::loop_bools_misread`](crate::device::DeviceProfile)) and nowhere else: a Radeon
//! keeps a `bool` in a scalar register for all lanes at once, and a number costs it a vector
//! register's instructions.
//!
//! A loop carries a variable that some path from the loop's header loads before it stores it, and
//! that a block between the header and a branch back to it stores. A variable of another type, one
//! read or written by parts, one accessed as volatile and one whose pointer goes elsewhere are left
//! as they are. AIR keeps a `bool` in memory as a byte, so no structure or array of the thread's
//! own holds a `bool` here.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::spirv::ids::{BlockId, ConstId, TypeId, Value, VarId};
use crate::spirv::ir::{
    BinOp, ConstBits, ConstKind, Constant, Contraction, Function, Inst, InstNode, StorageClass,
    Type, TypedModule, ValueOrigin,
};
use crate::spirv::unset::{set, tick, Own, Rows, NONE, ROW};

/// A true `bool` as a number: above the number of every load, and none a compiler may take for a
/// `bool` of its own (1, all bits set, the bits of 1.0).
const ON: u32 = 1 << 30;

/// Keep each `bool`, or vector of them, that a loop carries as a number. Returns how many variables
/// it changed.
pub fn keep_as_numbers(m: &mut TypedModule, meter: &mut Meter) -> Result<u32, Error> {
    let mut kept = 0u32;
    let mut loads = 0u32;
    let mut table = 0usize;
    meter.hold::<u32>(&mut table, m.values.len())?;
    let mut own = Own::new(m.values.len());
    for f in 0..m.functions.len() {
        let mut held = 0usize;
        let func = (m.functions.get(f)).ok_or_else(|| invariant("function"))?;
        let found = carried(m, func, &mut own, meter, &mut held);
        meter.release(held);
        for var in &func.vars {
            if let Some(var) = m.vars.get(var.index()) {
                own.set(var.value, NONE);
            }
        }
        let found = found?;
        if found.is_empty() {
            continue;
        }
        let mut forms = BTreeMap::new();
        for var in found {
            let (value, form) = retype(m, var)?;
            forms.insert(value, form);
            kept = kept.saturating_add(1);
        }
        let blocks = (m.functions.get(f)).ok_or_else(|| invariant("function"))?;
        for block in blocks.blocks.clone() {
            rewrite(m, block, &forms, &mut loads, meter)?;
        }
    }
    meter.release(table);
    Ok(kept)
}

/// How a variable's `bool`s are held: the number's type and lanes, and its true and false.
#[derive(Clone, Copy)]
struct Form {
    ty: TypeId,
    lanes: u32,
    on: Value,
    off: Value,
}

/// The number `bits` in each lane of `ty`, a `u32` or a vector of `lanes` of them.
fn number(m: &mut TypedModule, ty: TypeId, lanes: u32, bits: u32) -> Result<ConstId, Error> {
    let word = m.ty(U32)?;
    let bits = ConstBits(u64::from(bits));
    let one = m.constant(Constant::Scalar { ty: word, bits })?;
    if lanes == 1 {
        return Ok(one);
    }
    let parts = (0..lanes).map(|_| one).collect();
    Ok(m.constant(Constant::Composite { ty, parts })?)
}

const U32: Type = Type::Int {
    width: 32,
    signed: false,
};

/// Give `var` its number's type and initializer; its pointer and its form.
fn retype(m: &mut TypedModule, var: VarId) -> Result<(Value, Form), Error> {
    let gone = || invariant("a function's variable");
    let v = m.vars.get(var.index()).ok_or_else(gone)?;
    let (value, bools, init) = (v.value, v.pointee, v.init);
    let lanes = match m.types.get(bools)? {
        Type::Vector { len, .. } => u32::from(*len),
        _ => 1,
    };
    let word = m.ty(U32)?;
    let ty = match lanes {
        1 => word,
        _ => m.ty(Type::Vector {
            elem: word,
            len: u8::try_from(lanes).map_err(|_| invariant("a vector's lanes"))?,
        })?,
    };
    let ptr_ty = m.ty(Type::Pointer {
        class: StorageClass::Function,
        pointee: ty,
    })?;
    let init = match init {
        Some(init) => Some(match truth(m, init)? {
            Some(true) => number(m, ty, lanes, ON)?,
            _ => number(m, ty, lanes, 0)?,
        }),
        None => None,
    };
    let v = m.vars.get_mut(var.index()).ok_or_else(gone)?;
    (v.pointee, v.ptr_ty, v.init) = (ty, ptr_ty, init);
    (m.values.get_mut(value.index()).ok_or_else(gone)?).ty = ptr_ty;
    let (on, off) = (number(m, ty, lanes, ON)?, number(m, ty, lanes, 0)?);
    let (on, off) = (m.const_value(on)?, m.const_value(off)?);
    let form = Form { ty, lanes, on, off };
    Ok((value, form))
}

/// What a `bool` constant is; none where its lanes may differ.
fn truth(m: &TypedModule, c: ConstId) -> Result<Option<bool>, Error> {
    Ok(match &m.consts.get(c)?.kind {
        ConstKind::Plain(Constant::Null { .. }) => Some(false),
        ConstKind::Plain(Constant::Scalar { bits, .. }) => Some(bits.0 != 0),
        _ => None,
    })
}

/// Choose a number at each store in `block` through a variable of `forms`, and compare it at each
/// load. `loads` counts the loads of the module so far.
fn rewrite(
    m: &mut TypedModule,
    block: BlockId,
    forms: &BTreeMap<Value, Form>,
    loads: &mut u32,
    meter: &mut Meter,
) -> Result<(), Error> {
    let gone = || invariant("block");
    let insts = &m.blocks.get(block.index()).ok_or_else(gone)?.insts;
    tick(meter, 1 + insts.len())?;
    let mut places = Vec::new();
    for (at, node) in insts.iter().enumerate() {
        match (&node.inst, node.result) {
            (Inst::Load { ptr, .. }, Some(result)) => {
                if let Some(form) = forms.get(ptr) {
                    places.push((at, *form, result, false));
                }
            }
            (Inst::Store { ptr, value, .. }, _) => {
                if let Some(form) = forms.get(ptr) {
                    places.push((at, *form, *value, true));
                }
            }
            _ => {}
        }
    }
    // From the last on, so no place moves before its turn.
    for (at, form, bools, stores) in places.into_iter().rev() {
        let held = m.new_value(form.ty, ValueOrigin::Inst(block))?;
        let beside = match stores {
            true => InstNode {
                result: Some(held),
                inst: Inst::Select {
                    cond: bools,
                    t: form.on,
                    f: form.off,
                },
            },
            false => {
                let below = number(m, form.ty, form.lanes, *loads)?;
                *loads = loads.saturating_add(1);
                InstNode {
                    result: Some(bools),
                    inst: Inst::Binary {
                        op: BinOp::UGreaterThan,
                        a: held,
                        b: m.const_value(below)?,
                        contract: Contraction::Allowed,
                    },
                }
            }
        };
        let insts = &mut m.blocks.get_mut(block.index()).ok_or_else(gone)?.insts;
        tick(meter, 1 + insts.len().saturating_sub(at) / ROW)?;
        let node = insts.get_mut(at).ok_or_else(gone)?;
        match &mut node.inst {
            Inst::Store { value, .. } => *value = held,
            _ => node.result = Some(held),
        }
        insts.insert(if stores { at } else { at + 1 }, beside);
    }
    Ok(())
}

/// The variables of `func` that hold a `bool` or a vector of them, are read and written whole, and
/// are carried by a loop.
fn carried(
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
        let bools = match m.types.get(var.pointee)? {
            Type::Bool => true,
            Type::Vector { elem, .. } => matches!(m.types.get(*elem)?, Type::Bool),
            _ => false,
        };
        let known = match var.init {
            Some(init) => truth(m, init)?.is_some(),
            None => true,
        };
        if bools && known {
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
    let tables = n.saturating_mul(width).saturating_mul(3 * 8);
    meter.hold::<u8>(held, tables.saturating_add(n.saturating_mul(24)))?;
    let places: BTreeMap<BlockId, usize> = (func.blocks.iter().copied().zip(0..)).collect();

    // What each block stores, and loads before it stores.
    let mut stored = Rows::new(n, width, 0);
    let mut into = Rows::new(n, width, 0);
    let mut whole = vec![true; vars.len()];
    for i in 0..n {
        let b = block(i)?;
        tick(meter, 1 + b.insts.len())?;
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
                Inst::Load { ptr, access } => {
                    if access.volatile {
                        elsewhere(*ptr);
                    }
                    if let Some(k) = own.get(*ptr) {
                        if !bit(stored.row(i), k) {
                            set(into.row_mut(i), k);
                        }
                    }
                }
                Inst::Store { ptr, value, access } => {
                    elsewhere(*value);
                    if access.volatile {
                        elsewhere(*ptr);
                    }
                    if let Some(k) = own.get(*ptr) {
                        set(stored.row_mut(i), k);
                    }
                }
                other => other.for_each_value(&mut elsewhere),
            }
        }
    }

    // The variables some path from the top of each block loads before it stores them.
    let mut after = vec![0u64; width];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            after.fill(0);
            let mut ways = 1;
            for t in block(i)?.term.targets() {
                ways += 1;
                if let Some(&t) = places.get(&t) {
                    for (bits, into) in after.iter_mut().zip(into.row(t)) {
                        *bits |= into;
                    }
                }
            }
            tick(meter, usize::saturating_mul(ways, width / ROW + 1))?;
            for (bits, stored) in after.iter_mut().zip(stored.row(i)) {
                *bits &= !stored;
            }
            for (into, bits) in into.row_mut(i).iter_mut().zip(&after) {
                changed |= bits & !*into != 0;
                *into |= bits;
            }
        }
        if !changed {
            break;
        }
    }

    // A branch back to a header closes a loop, whose blocks lie between the two.
    let mut carried = vec![0u64; width];
    for i in 0..n {
        for t in block(i)?.term.targets() {
            let Some(&head) = places.get(&t).filter(|&&head| head <= i) else {
                continue;
            };
            tick(meter, (1 + i - head).saturating_mul(width / ROW + 1))?;
            for at in head..=i {
                let row = into.row(head).iter().zip(stored.row(at));
                for (bits, (into, stored)) in carried.iter_mut().zip(row) {
                    *bits |= into & stored;
                }
            }
        }
    }
    let kept = (0..vars.len()).map(|k| bit(&carried, k) && whole.get(k) == Some(&true));
    Ok((vars.iter().zip(kept))
        .filter_map(|(var, kept)| kept.then_some(*var))
        .collect())
}

/// Bit `k` of `row`.
fn bit(row: &[u64], k: usize) -> bool {
    (row.get(k / 64)).is_some_and(|bits| bits >> (k % 64) & 1 == 1)
}

#[cfg(test)]
mod tests;
