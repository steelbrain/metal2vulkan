//! A shared word loaded again behind the invocation's own atomic has a memory barrier before it.
//!
//! An invocation reads what it wrote itself, whatever the order of the others: a load of a
//! `Workgroup` word behind an atomic of the same invocation on that word needs no barrier. NVIDIA's
//! driver 615.71.09 answers it wrong on an RTX 5080: where the word was loaded once before the
//! atomic, the load behind it gives the first load's value, with the optimizer on and off, the
//! loads atomic or not; an RTX 2080 at 620.85.02 answers right. Every byte or 16-bit number a
//! kernel stores in threadgroup memory is such an atomic (`memory::arena`: its neighbours in the
//! word are other threads').
//!
//! [`fence_rereads`] puts an `OpMemoryBarrier` before each such load, on every device: a load some
//! path reaches from an earlier load of the same variable through an atomic that changes it, with
//! no barrier of `Workgroup` memory between the atomic and the load. Its scope is `Subgroup`, the
//! narrowest at which Vulkan lets a barrier order anything (VUID-StandaloneSpirv-None-04641). It
//! stands before the load and not behind the atomic, so a run of atomics takes one, and a kernel
//! that never loads the word again none.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::spirv::ids::{BlockId, Value};
use crate::spirv::ir::{
    ConstBits, Constant, Function, Inst, InstNode, MemoryOrder, Scope, ScopeId, Semantics,
    SemanticsId, StorageClass, Type, TypedModule,
};

/// The bytes one entry of a `BTreeMap` is charged.
const MAP_ENTRY: usize = 32;

/// The order the barrier gives: this invocation's accesses of `Workgroup` memory before it, then
/// those behind it.
const ORDER: Semantics = Semantics {
    order: MemoryOrder::AcquireRelease,
    workgroup_memory: true,
    ..Semantics::RELAXED
};

/// What an invocation did since the last barrier on some path here, one bit a `Workgroup` variable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Since {
    /// The variables it loaded.
    loaded: u64,
    /// Those of them an atomic of its own changed behind the load.
    changed: u64,
}

impl Since {
    /// What either path leaves.
    fn joined(self, other: Since) -> Since {
        Since {
            loaded: self.loaded | other.loaded,
            changed: self.changed | other.changed,
        }
    }
}

/// Put a memory barrier before each load that needs one. Returns how many it put.
pub fn fence_rereads(m: &mut TypedModule, meter: &mut Meter) -> Result<u32, Error> {
    let shared = shared(m);
    if shared.is_empty() || !changes_shared(m, meter)? {
        return Ok(0);
    }
    let mut put = 0u32;
    for f in 0..m.functions.len() {
        let mut held = 0usize;
        let func = (m.functions.get(f)).ok_or_else(|| invariant("function"))?;
        let entry = match f == m.entry.func.index() {
            true => Since::default(),
            // What the caller did.
            false => Since {
                loaded: u64::MAX,
                changed: u64::MAX,
            },
        };
        let at = rereads(m, func, &shared, entry, meter, &mut held);
        meter.release(held);
        for (block, places) in at? {
            let barrier = barrier(m)?;
            let insts = &mut (m.blocks.get_mut(block.index()))
                .ok_or_else(|| invariant("block"))?
                .insts;
            tick(meter, insts.len())?;
            for &place in places.iter().rev() {
                insts.insert(place, barrier.clone());
                put = put.saturating_add(1);
            }
        }
    }
    Ok(put)
}

/// `OpMemoryBarrier` of `Subgroup` scope in [`ORDER`].
fn barrier(m: &mut TypedModule) -> Result<InstNode, Error> {
    let scope = Scope::Subgroup;
    let ty = m.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let mut word = |bits: u32| {
        let bits = ConstBits(u64::from(bits));
        m.constant(Constant::Scalar { ty, bits })
    };
    let mem = ScopeId {
        scope,
        id: word(scope.to_spirv() as u32)?,
    };
    let sem = SemanticsId {
        sem: ORDER,
        id: word(ORDER.bits())?,
    };
    Ok(InstNode {
        result: None,
        inst: Inst::MemoryBarrier { mem, sem },
    })
}

/// The bit of each `Workgroup` variable, those past the 63rd sharing the last.
fn shared(m: &TypedModule) -> BTreeMap<Value, u64> {
    (m.globals.iter())
        .filter(|g| g.class == StorageClass::Workgroup)
        .enumerate()
        .map(|(k, g)| (g.value, 1 << k.min(63)))
        .collect()
}

/// Whether some atomic of the module changes `Workgroup` memory.
fn changes_shared(m: &TypedModule, meter: &mut Meter) -> Result<bool, Error> {
    for b in &m.blocks {
        tick(meter, 1 + b.insts.len())?;
        for node in &b.insts {
            if let Some(ptr) = changed(&node.inst) {
                if m.pointer(ptr)?.0 == StorageClass::Workgroup {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// The pointer an atomic changes memory through: a read-modify-write's.
fn changed(inst: &Inst) -> Option<Value> {
    match inst {
        Inst::Atomic { ptr, .. } | Inst::AtomicCompareExchange { ptr, .. } => Some(*ptr),
        _ => None,
    }
}

/// The blocks of `func` that need a barrier, each with the places of its instructions before which
/// one goes.
fn rereads(
    m: &TypedModule,
    func: &Function,
    shared: &BTreeMap<Value, u64>,
    entry: Since,
    meter: &mut Meter,
    held: &mut usize,
) -> Result<Vec<(BlockId, Vec<usize>)>, Error> {
    let n = func.blocks.len();
    meter.hold::<u8>(held, n.saturating_mul(MAP_ENTRY + 2 * size_of::<Since>()))?;
    let places: BTreeMap<BlockId, usize> = (func.blocks.iter().copied().zip(0..)).collect();
    // The variable each pointer into one leads to.
    let mut roots = shared.clone();
    for id in &func.blocks {
        let b = (m.blocks.get(id.index())).ok_or_else(|| invariant("block"))?;
        tick(meter, 1 + b.insts.len())?;
        for node in &b.insts {
            if let (Some(result), Inst::AccessChain { base, .. }) = (node.result, &node.inst) {
                if let Some(&root) = roots.get(base) {
                    meter.hold::<u8>(held, MAP_ENTRY)?;
                    roots.insert(result, root);
                }
            }
        }
    }
    // A shared pointer that leads to no known variable may lead to any.
    let root = |ptr: Value| -> Result<u64, Error> {
        Ok(match roots.get(&ptr) {
            Some(&root) => root,
            None if m.pointer(ptr)?.0 == StorageClass::Workgroup => u64::MAX,
            None => 0,
        })
    };

    let mut into: Vec<Option<Since>> = vec![None; n];
    if let Some(first) = into.first_mut() {
        *first = Some(entry);
    }
    loop {
        let mut moved = false;
        for (i, id) in func.blocks.iter().enumerate() {
            let Some(mut since) = into.get(i).copied().flatten() else {
                continue;
            };
            let b = (m.blocks.get(id.index())).ok_or_else(|| invariant("block"))?;
            tick(meter, 1 + b.insts.len())?;
            for node in &b.insts {
                step(&node.inst, &mut since, &root)?;
            }
            for t in b.term.targets() {
                let Some(slot) = places.get(&t).and_then(|&t| into.get_mut(t)) else {
                    continue;
                };
                let joined = slot.map_or(since, |before| before.joined(since));
                if *slot != Some(joined) {
                    *slot = Some(joined);
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }

    let mut out = Vec::new();
    for (i, id) in func.blocks.iter().enumerate() {
        let Some(mut since) = into.get(i).copied().flatten() else {
            continue;
        };
        let b = (m.blocks.get(id.index())).ok_or_else(|| invariant("block"))?;
        tick(meter, b.insts.len())?;
        let mut at = Vec::new();
        for (place, node) in b.insts.iter().enumerate() {
            if step(&node.inst, &mut since, &root)? {
                at.push(place);
            }
        }
        if !at.is_empty() {
            out.push((*id, at));
        }
    }
    Ok(out)
}

/// What `inst` leaves of `since`, and whether it is a load that needs a barrier before it, which it
/// is then taken to have.
fn step(
    inst: &Inst,
    since: &mut Since,
    root: &impl Fn(Value) -> Result<u64, Error>,
) -> Result<bool, Error> {
    let mut fenced = false;
    match inst {
        Inst::Load { ptr, .. } | Inst::AtomicLoad { ptr, .. } => {
            let root = root(*ptr)?;
            if since.changed & root != 0 {
                *since = Since::default();
                fenced = true;
            }
            since.loaded |= root;
        }
        Inst::ControlBarrier { sem, .. } | Inst::MemoryBarrier { sem, .. } => {
            if sem.sem.workgroup_memory && sem.sem.order != MemoryOrder::Relaxed {
                *since = Since::default();
            }
        }
        Inst::Call { .. } => {
            // What the function it calls does.
            since.loaded = u64::MAX;
            since.changed = u64::MAX;
        }
        other => {
            if let Some(ptr) = changed(other) {
                since.changed |= since.loaded & root(ptr)?;
            }
        }
    }
    Ok(fenced)
}

fn tick(meter: &mut Meter, units: usize) -> Result<(), Error> {
    meter.tick(u32::try_from(units).unwrap_or(u32::MAX))?;
    Ok(())
}

#[cfg(test)]
mod tests;
