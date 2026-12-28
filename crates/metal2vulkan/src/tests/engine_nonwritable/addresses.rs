//! The walk over the buffer slots a module reaches at their device addresses: which of them it
//! writes through.
//!
//! A slot's address comes from the push window (`PushField::SlotGuestBase`). The walk follows it
//! by value: through integer arithmetic, conversions, composites, choices, calls and the module's
//! own variables, to each store, copy and atomic whose pointer is made of it. It reads nothing of
//! the translator's own analysis. An address read back from memory is no slot's to it, and neither
//! is one a parameter block holds, so what it finds is a part of what the module does.

use std::collections::{BTreeMap, BTreeSet};

use super::{instructions, OP_ATOMIC_FLOAT, OP_ATOMIC_READ_MODIFY_WRITE};
use crate::pipeline::{PushField, PushLoc, PushPlacement, SlotClass};
use crate::spv::{Op, StorageClass};

/// `Decoration` `Offset`.
const OFFSET: u32 = 35;

/// The buffer slots, by index, a module reaches at their pushed addresses.
#[derive(Debug, Default)]
pub(super) struct Reached {
    /// The slots whose address the module pushes.
    pub(super) pushed: BTreeSet<u32>,
    /// Those a store, a copy or an atomic may write.
    pub(super) written: BTreeSet<u32>,
}

/// Whether memory of `class` is the invocation's own.
fn own(class: u32) -> bool {
    class == StorageClass::Function as u32 || class == StorageClass::Private as u32
}

/// The operands, among `ops` (`[type, result, ..]`), whose address the result of `opcode` is made
/// of. A comparison's result is made of none, and a shift's of what is shifted alone.
fn made_of(opcode: u32, ops: &[u32]) -> Vec<u32> {
    const BASE: [Op; 13] = [
        Op::AccessChain,
        Op::InBoundsAccessChain,
        Op::PtrAccessChain,
        Op::InBoundsPtrAccessChain,
        Op::CopyObject,
        Op::CopyLogical,
        Op::Bitcast,
        Op::UConvert,
        Op::ConvertUToPtr,
        Op::ConvertPtrToU,
        Op::CompositeExtract,
        Op::ShiftLeftLogical,
        Op::ShiftRightLogical,
    ];
    const PAIR: [Op; 8] = [
        Op::IAdd,
        Op::ISub,
        Op::IAddCarry,
        Op::BitwiseOr,
        Op::BitwiseXor,
        Op::BitwiseAnd,
        Op::VectorShuffle,
        Op::CompositeInsert,
    ];
    let is = |of: &[Op]| of.iter().any(|&op| op as u32 == opcode);
    if is(&BASE) {
        ops[2..3].to_vec()
    } else if is(&PAIR) {
        ops[2..4].to_vec()
    } else if is(&[Op::Select]) {
        ops[3..5].to_vec()
    } else if is(&[Op::CompositeConstruct]) {
        ops[2..].to_vec()
    } else if is(&[Op::Phi]) {
        ops[2..].iter().step_by(2).copied().collect()
    } else {
        Vec::new()
    }
}

/// Add the slots `of` to those `id` has in `slots`; whether one is new.
fn join(slots: &mut BTreeMap<u32, u64>, id: u32, of: u64) -> bool {
    if of == 0 {
        return false;
    }
    let into = slots.entry(id).or_default();
    let grew = *into | of != *into;
    *into |= of;
    grew
}

/// Walk `words`, whose stage's push window is laid out as `push`.
pub(super) fn reached(words: &[u32], push: &PushPlacement) -> Reached {
    // The slots' fields, by byte offset.
    let mut out = Reached::default();
    let fields: Vec<(u32, u32, u32)> = (push.fields.iter())
        .filter_map(|placed| match (placed.field, placed.loc) {
            (PushField::SlotGuestBase(slot), PushLoc::Push { offset })
                if slot.class == SlotClass::Buffer && slot.index < u64::BITS =>
            {
                Some((offset, placed.size, slot.index))
            }
            _ => None,
        })
        .collect();
    out.pushed.extend(fields.iter().map(|&(_, _, slot)| slot));
    if fields.is_empty() {
        return out;
    }
    let instructions = instructions(words);
    let op = |op: Op| op as u32;
    let mut constant: BTreeMap<u32, u32> = BTreeMap::new();
    let mut offsets: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut pointer: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut type_of: BTreeMap<u32, u32> = BTreeMap::new();
    let mut variables: BTreeMap<u32, u32> = BTreeMap::new();
    let mut parameters: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut returned: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut chains: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
    let mut from: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut loads: BTreeMap<u32, u32> = BTreeMap::new();
    let mut calls = Vec::new();
    let mut function = 0;
    for &(opcode, ops) in &instructions {
        match opcode {
            o if o == op(Op::Constant) => {
                constant.insert(ops[1], ops[2]);
            }
            o if o == op(Op::MemberDecorate) && ops[2] == OFFSET => {
                offsets.insert((ops[0], ops[1]), ops[3]);
            }
            o if o == op(Op::TypePointer) => {
                pointer.insert(ops[0], (ops[1], ops[2]));
            }
            o if o == op(Op::Function) => function = ops[1],
            o if o == op(Op::FunctionParameter) => {
                type_of.insert(ops[1], ops[0]);
                parameters.entry(function).or_default().push(ops[1]);
            }
            o if o == op(Op::ReturnValue) => returned.entry(function).or_default().push(ops[0]),
            o if o == op(Op::FunctionCall) => calls.push((ops[1], ops[2], &ops[3..])),
            o if o == op(Op::Variable) => {
                type_of.insert(ops[1], ops[0]);
                variables.insert(ops[1], ops[2]);
            }
            o if o == op(Op::Load) => {
                type_of.insert(ops[1], ops[0]);
                loads.insert(ops[1], ops[2]);
            }
            _ => {
                let sources = made_of(opcode, ops);
                if !sources.is_empty() {
                    type_of.insert(ops[1], ops[0]);
                    from.insert(ops[1], sources);
                }
                if opcode == op(Op::AccessChain) || opcode == op(Op::InBoundsAccessChain) {
                    chains.insert(ops[1], (ops[2], ops[3..].to_vec()));
                }
            }
        }
    }
    for (result, callee, args) in calls {
        for (parameter, arg) in parameters.get(&callee).into_iter().flatten().zip(args) {
            from.entry(*parameter).or_default().push(*arg);
        }
        let values = returned.get(&callee).cloned().unwrap_or_default();
        from.entry(result).or_default().extend(values);
    }
    let class_of =
        |id: u32| (type_of.get(&id).and_then(|ty| pointer.get(ty))).map(|&(class, _)| class);
    // What each value is made of: the addresses of the slots of a mask's bits. A pointer to a
    // field of the push window has the field's slot, which its load takes on.
    let mut slots: BTreeMap<u32, u64> = BTreeMap::new();
    for (&id, (base, indices)) in &chains {
        if variables.get(base) != Some(&(StorageClass::PushConstant as u32)) {
            continue;
        }
        let block = (type_of.get(base).and_then(|ty| pointer.get(ty)))
            .expect("a block")
            .1;
        let index = |at: usize| indices.get(at).map(|id| constant.get(id).copied());
        let member = index(0).flatten().expect("a constant member");
        let start = offsets[&(block, member)];
        // A component of a word vector or array, or the whole member.
        let at = start + index(1).flatten().map_or(0, |component| 4 * component);
        for &(offset, size, slot) in &fields {
            if (offset..offset + size).contains(&at) {
                *slots.entry(id).or_default() |= 1 << slot;
            }
        }
    }
    // The variable of the invocation's own memory a pointer is into.
    let variable = |mut id: u32| loop {
        // A pointer into such memory is chained from its variable; one of another class may loop.
        if !class_of(id).is_some_and(own) {
            return None;
        }
        if variables.contains_key(&id) {
            return Some(id);
        }
        id = *(from.get(&id)?.first()?);
    };
    // What each such variable holds, and what every value is made of, to a fixpoint.
    let mut held: BTreeMap<u32, u64> = BTreeMap::new();
    let stores: Vec<(u32, u32)> = (instructions.iter())
        .filter(|(opcode, _)| *opcode == op(Op::Store))
        .map(|(_, ops)| (ops[0], ops[1]))
        .collect();
    loop {
        let mut grew = false;
        for (&id, sources) in &from {
            let of = (sources.iter()).fold(0, |of, source| of | slots.get(source).unwrap_or(&0));
            grew |= join(&mut slots, id, of);
        }
        for (&id, &source) in &loads {
            // A load through a slot's address reads the slot's memory, not its address.
            let of = match class_of(source) {
                Some(class) if class == StorageClass::PushConstant as u32 => slots.get(&source),
                _ => variable(source).and_then(|var| held.get(&var)),
            };
            let of = of.copied().unwrap_or(0);
            grew |= join(&mut slots, id, of);
        }
        for &(target, value) in &stores {
            let of = slots.get(&value).copied().unwrap_or(0);
            if let Some(var) = variable(target) {
                grew |= join(&mut held, var, of);
            }
        }
        if !grew {
            break;
        }
    }
    for &(opcode, ops) in &instructions {
        let target = match opcode {
            o if o == op(Op::Store)
                || o == op(Op::CopyMemory)
                || o == op(Op::CopyMemorySized)
                || o == op(Op::AtomicStore) =>
            {
                ops[0]
            }
            o if OP_ATOMIC_READ_MODIFY_WRITE.contains(&o) || OP_ATOMIC_FLOAT.contains(&o) => ops[2],
            _ => continue,
        };
        if class_of(target) == Some(StorageClass::PhysicalStorageBuffer as u32) {
            let of = slots.get(&target).copied().unwrap_or(0);
            (out.written).extend((0..u64::BITS).filter(|slot| of >> slot & 1 == 1));
        }
    }
    out
}
