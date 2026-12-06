//! Sequentially consistent fences: a `seq_cst` `air.atomic.fence` (at simdgroup, threadgroup or
//! device scope), a `seq_cst` barrier of the MSL 4.1 form whose memory scope is the device, and an
//! LLVM `fence seq_cst` keep the acquire-release barrier their order maps to, at their own scope,
//! and add one acquire-release atomic add of 1, with the barrier's semantics, on the device's
//! fence word past `PushField::ZeroAddress` ([`SEQ_CST_FENCE_WORD`]), at `Device` scope, which
//! every such fence shares (`lower::sync::barrier`'s total order). An `acq_rel`, `acquire` or
//! `release` fence is the barrier alone.
//!
//! The kernel is the store-buffering litmus of our probe
//! (`metal2vulkan_devtools::litmus::store_buffering`).

use std::collections::{BTreeMap, BTreeSet};

use crate::lower::access::psb::ZERO_RANGE_READ;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_kept, link_and_validate};
use crate::pipeline::SEQ_CST_FENCE_WORD;
use crate::spirv::testing::committed_profiles;
use metal2vulkan_devtools::litmus::store_buffering;
use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

const OP_VARIABLE: u32 = 59;
const OP_CONSTANT: u32 = 43;
const OP_TYPE_POINTER: u32 = 32;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_ATOMIC_IADD: u32 = 234;

/// SPIR-V's `Device` scope and `PhysicalStorageBuffer` storage class.
const DEVICE: u32 = 1;
const CLASS_PSB: u32 = 5349;

/// Bitcode of `text` through `llvm-as`, or `None` (printing why) where it is missing.
fn assemble(text: &str) -> Option<Vec<u8>> {
    match llvm_assemble_text(text) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernel: {why}"),
    }
}

/// One `OpAtomicIAdd`: its scope, its semantics, the value it adds and its pointer's storage
/// class.
#[derive(Debug, PartialEq, Eq)]
struct Add {
    scope: u32,
    sem: u32,
    value: u32,
    class: u32,
}

/// The adds of `words`, and the semantics of each barrier (`OpMemoryBarrier` and
/// `OpControlBarrier`).
fn adds_and_barriers(words: &[u32]) -> (Vec<Add>, Vec<u32>) {
    let mut constants = BTreeMap::new();
    let mut pointer_class = BTreeMap::new();
    let mut result_type = BTreeMap::new();
    let (mut adds, mut barriers) = (Vec::new(), Vec::new());
    let mut raw = Vec::new();
    let mut i = 5;
    while let Some(&w) = words.get(i) {
        let (len, op) = ((w >> 16) as usize, w & 0xFFFF);
        let operand = |k: usize| words.get(i + k).copied();
        match op {
            OP_CONSTANT if len == 4 => {
                if let (Some(id), Some(v)) = (operand(2), operand(3)) {
                    constants.insert(id, v);
                }
            }
            OP_TYPE_POINTER => {
                if let (Some(id), Some(class)) = (operand(1), operand(2)) {
                    pointer_class.insert(id, class);
                }
            }
            OP_VARIABLE | OP_ACCESS_CHAIN | OP_CONVERT_U_TO_PTR => {
                if let (Some(ty), Some(id)) = (operand(1), operand(2)) {
                    result_type.insert(id, ty);
                }
            }
            OP_ATOMIC_IADD => raw.push((operand(3), operand(4), operand(5), operand(6))),
            OP_MEMORY_BARRIER => barriers.push(operand(2)),
            OP_CONTROL_BARRIER => barriers.push(operand(3)),
            _ => {}
        }
        if len == 0 {
            break;
        }
        i += len;
    }
    let constant = |id: Option<u32>| id.and_then(|id| constants.get(&id).copied());
    for (ptr, scope, sem, value) in raw {
        let class = ptr
            .and_then(|p| result_type.get(&p))
            .and_then(|ty| pointer_class.get(ty))
            .copied();
        adds.push(Add {
            scope: constant(scope).expect("an add's scope is a constant"),
            sem: constant(sem).expect("an add's semantics are a constant"),
            value: constant(value).expect("an add's value is a constant"),
            class: class.expect("an add's pointer has a pointer type"),
        });
    }
    let barriers = (barriers.into_iter())
        .map(|s| constant(s).expect("a barrier's semantics are a constant"))
        .collect();
    (adds, barriers)
}

/// On every committed profile, each `seq_cst` fence of the store-buffering kernel keeps its
/// barrier and adds 1 to the device's fence word at `Device` scope through a
/// `PhysicalStorageBuffer` pointer, with the barrier's semantics, the function reading
/// `PushField::ZeroAddress`: an `air.atomic.fence` at device, threadgroup and simdgroup scope, an
/// LLVM `fence seq_cst`, and a `seq_cst` barrier whose memory scope is the device. An `acq_rel`,
/// `acquire` or `release` fence is its barrier alone, with no add and no zero range. Every module
/// passes the validator.
#[test]
fn a_seq_cst_fence_adds_to_its_scope_s_word_and_no_other_fence_does() {
    // (fence, the adds' scope and pointer class, or none)
    let cases: [(&str, Option<(u32, u32)>); 8] = [
        (
            "  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)",
            Some((DEVICE, CLASS_PSB)),
        ),
        ("  fence seq_cst", Some((DEVICE, CLASS_PSB))),
        (
            "  tail call void @air.wg.barrier(i32 1, i32 5, i32 2)",
            Some((DEVICE, CLASS_PSB)),
        ),
        (
            "  tail call void @air.atomic.fence(i32 1, i32 5, i32 1)",
            Some((DEVICE, CLASS_PSB)),
        ),
        (
            "  tail call void @air.atomic.fence(i32 1, i32 5, i32 4)",
            Some((DEVICE, CLASS_PSB)),
        ),
        (
            "  tail call void @air.atomic.fence(i32 1, i32 4, i32 2)",
            None,
        ),
        (
            "  tail call void @air.atomic.fence(i32 1, i32 2, i32 2)",
            None,
        ),
        (
            "  tail call void @air.atomic.fence(i32 1, i32 3, i32 2)",
            None,
        ),
    ];
    let mut kernels = Vec::new();
    for (fence, want) in cases {
        // The litmus declares the fence; the MSL 4.1 barrier's declaration is the test's.
        let mut text = store_buffering(fence);
        if fence.contains("@air.wg.barrier") {
            text.push_str("\ndeclare void @air.wg.barrier(i32, i32, i32)\n");
        }
        let Some(bc) = assemble(&text) else {
            return;
        };
        kernels.push((fence, want, bc));
    }
    for (stem, p) in committed_profiles().expect("committed profiles") {
        for (fence, want, bc) in &kernels {
            let what = format!("{stem}, {}", fence.trim());
            let (a, plan, _) = compile_kept(bc, "sb", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (adds, barriers) = adds_and_barriers(&a.module.words);
            assert_eq!(barriers.len(), 2, "{what}: one barrier a side");
            let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
            match want {
                Some((scope, class)) => {
                    assert_eq!(adds.len(), 2, "{what}: one add a side: {adds:?}");
                    for (add, &sem) in adds.iter().zip(&barriers) {
                        let expected = Add {
                            scope: *scope,
                            sem,
                            value: 1,
                            class: *class,
                        };
                        assert_eq!(add, &expected, "{what}");
                    }
                    assert!(
                        fields.contains(&PushField::ZeroAddress),
                        "{what}: {fields:?}"
                    );
                }
                None => {
                    assert!(adds.is_empty(), "{what}: {adds:?}");
                    assert!(!fields.contains(&PushField::ZeroAddress), "{what}");
                }
            }
        }
    }
}

/// On every committed profile, a barrier whose memory scope stops at its threadgroup or simdgroup
/// keeps its barrier and adds nothing to the device's fence word, its function reading no
/// `PushField::ZeroAddress`, though its order is `seq_cst`: the AIR 2.8 `threadgroup_barrier`
/// (its two-operand form, `seq_cst` by Metal's headers) of `mem_threadgroup` and of
/// `mem_device | mem_threadgroup`, the MSL 4.1 form of `mem_device` at threadgroup scope, and an
/// AIR 2.8 `simdgroup_barrier` of `mem_device`. Within its execution scope the barrier itself
/// orders every participant (`lower::sync::barrier`'s total order).
#[test]
fn a_barrier_within_its_threadgroup_adds_nothing_to_the_fence_word() {
    // (the barrier, its declaration)
    let cases = [
        (
            "  tail call void @air.wg.barrier(i32 2, i32 1)",
            "declare void @air.wg.barrier(i32, i32)",
        ),
        (
            "  tail call void @air.wg.barrier(i32 3, i32 1)",
            "declare void @air.wg.barrier(i32, i32)",
        ),
        (
            "  tail call void @air.wg.barrier(i32 1, i32 5, i32 1)",
            "declare void @air.wg.barrier(i32, i32, i32)",
        ),
        (
            "  tail call void @air.simdgroup.barrier(i32 1, i32 4)",
            "declare void @air.simdgroup.barrier(i32, i32)",
        ),
    ];
    let mut kernels = Vec::new();
    for (barrier, declaration) in cases {
        let text = format!("{}\n{declaration}\n", store_buffering(barrier));
        let Some(bc) = assemble(&text) else {
            return;
        };
        kernels.push((barrier, bc));
    }
    for (stem, p) in committed_profiles().expect("committed profiles") {
        for (barrier, bc) in &kernels {
            let what = format!("{stem}, {}", barrier.trim());
            let (a, plan, _) = compile_kept(bc, "sb", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (adds, barriers) = adds_and_barriers(&a.module.words);
            assert_eq!(barriers.len(), 2, "{what}: one barrier a side");
            assert!(adds.is_empty(), "{what}: adds {adds:?}");
            assert!(
                !(plan.push.fields.iter()).any(|f| f.field == PushField::ZeroAddress),
                "{what}: the zero range's address pushed"
            );
        }
    }
}

/// The device's fence word lies past every byte a reader of the zero range reads: a checked
/// load's unit, at most [`ZERO_RANGE_READ`] bytes at the range's first byte, and an indirect
/// command buffer's reset command, whose index token binds the range with no bytes.
#[test]
fn the_fence_word_lies_past_the_zero_range_s_reads() {
    const { assert!(ZERO_RANGE_READ <= SEQ_CST_FENCE_WORD) };
    const { assert!(SEQ_CST_FENCE_WORD.is_multiple_of(4)) };
    let layout = crate::pipeline::IndirectDrawLayout::new(2, 2).expect("a layout");
    let zero = 0x1000_u64;
    let command = layout.reset_command(0, zero);
    let at = layout.index() as usize;
    assert_eq!(
        command[at..at + 8],
        zero.to_le_bytes(),
        "the index token's address"
    );
    assert_eq!(command[at + 8..at + 12], [0; 4], "the index token's bytes");
}

const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_EXCHANGE: u32 = 229;

/// One memory operation or barrier of a module, in the order its words hold them.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Load,
    Store,
    Exchange,
    /// A barrier: its memory scope and semantics.
    Barrier(u32, u32),
    /// An add: its scope, semantics and value.
    Add(u32, u32, u32),
}

/// The loads, stores, exchanges, adds and memory barriers of `words`, in order, their scopes,
/// semantics and values resolved from the module's constants.
fn events(words: &[u32]) -> Vec<Event> {
    let mut constants = BTreeMap::new();
    let mut raw = Vec::new();
    let mut i = 5;
    while let Some(&w) = words.get(i) {
        let (len, op) = ((w >> 16) as usize, w & 0xFFFF);
        let operand = |k: usize| words.get(i + k).copied().unwrap_or(u32::MAX);
        match op {
            OP_CONSTANT if len == 4 => {
                constants.insert(operand(2), operand(3));
            }
            OP_ATOMIC_LOAD => raw.push((op, [0; 3])),
            OP_ATOMIC_STORE => raw.push((op, [0; 3])),
            OP_ATOMIC_EXCHANGE => raw.push((op, [0; 3])),
            OP_MEMORY_BARRIER => raw.push((op, [operand(1), operand(2), 0])),
            OP_ATOMIC_IADD => raw.push((op, [operand(4), operand(5), operand(6)])),
            _ => {}
        }
        if len == 0 {
            break;
        }
        i += len;
    }
    let c = |id: u32| *constants.get(&id).expect("a constant operand");
    raw.into_iter()
        .map(|(op, o)| match op {
            OP_ATOMIC_LOAD => Event::Load,
            OP_ATOMIC_STORE => Event::Store,
            OP_ATOMIC_EXCHANGE => Event::Exchange,
            OP_MEMORY_BARRIER => Event::Barrier(c(o[0]), c(o[1])),
            _ => Event::Add(c(o[0]), c(o[1]), c(o[2])),
        })
        .collect()
}

/// The store-buffering litmus with no fence, its store an AIR 2.9 atomic store of order `store`
/// (or, with `exchange`, an exchange of that order) and its load an AIR 2.9 atomic load of order
/// `load`, each naming device memory.
fn ordered_litmus(store: u32, load: u32, exchange: bool) -> String {
    let mut text = store_buffering("");
    let mut swap = |old: &str, new: &str| {
        assert_eq!(text.matches(old).count(), 1, "the litmus's {old}");
        text = text.replace(old, new);
    };
    let (op, ty) = match exchange {
        false => ("store", "void"),
        true => ("xchg", "i32"),
    };
    for me in ["x", "y"] {
        let result = match exchange {
            false => String::new(),
            true => format!("%o{me} = "),
        };
        let store_at = format!("@air.atomic.global.store.i32(ptr addrspace(1) %p{me}, i32 1");
        swap(
            &format!("tail call void {store_at}, i32 0, i32 2, i1 true)"),
            &format!(
                "{result}tail call {ty} @air.atomic.global.{op}.i32(ptr addrspace(1) %p{me}, \
                 i32 1, i32 {store}, i32 2, i32 1, i1 true)"
            ),
        );
        let load_at = format!("@air.atomic.global.load.i32(ptr addrspace(1) %q{me}");
        swap(
            &format!("{load_at}, i32 0, i32 2, i1 true)"),
            &format!("{load_at}, i32 {load}, i32 2, i32 1, i1 true)"),
        );
    }
    swap(
        "declare void @air.atomic.global.store.i32(ptr addrspace(1), i32, i32, i32, i1)",
        &format!(
            "declare {ty} @air.atomic.global.{op}.i32(ptr addrspace(1), i32, i32, i32, i32, i1)"
        ),
    );
    swap(
        "declare i32 @air.atomic.global.load.i32(ptr addrspace(1), i32, i32, i1)",
        "declare i32 @air.atomic.global.load.i32(ptr addrspace(1), i32, i32, i32, i1)",
    );
    text
}

/// On every committed profile, a `seq_cst` atomic operation takes the sequentially consistent
/// fence (its barrier, then its add on the device's fence word): a store and an exchange are
/// followed by it, and a load is preceded by it, MSL's single total order of every thread's
/// observations of the stores being one that two loads may not invert (independent reads of
/// independent writes). The store-buffering litmus kernel with its store (or exchange) and its
/// load of AIR 2.9's orders: each fence is a device-scope memory barrier of acquire-release
/// semantics over the operation's memory and a `Device`-scope add of 1 with those semantics, the
/// function reading `PushField::ZeroAddress`. A relaxed, acquire, release or acquire-release
/// operation takes none. Every module passes the validator.
#[test]
fn a_seq_cst_atomic_operation_takes_the_fence() {
    // (store or exchange order, load order, exchange)
    let cases = [
        (5, 5, false),
        (5, 0, false),
        (0, 5, false),
        (5, 2, true),
        (3, 2, false),
        (0, 0, false),
        (4, 2, true),
    ];
    let mut kernels = Vec::new();
    for (store, load, exchange) in cases {
        let Some(bc) = assemble(&ordered_litmus(store, load, exchange)) else {
            return;
        };
        kernels.push((store, load, exchange, bc));
    }
    for (stem, p) in committed_profiles().expect("committed profiles") {
        for (store, load, exchange, bc) in &kernels {
            let what = format!("{stem}, store {store} load {load} exchange {exchange}");
            let (a, plan, _) = compile_kept(bc, "sb", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let got = events(&a.module.words);
            // The fence's barrier semantics, read from the first barrier, which each fence's add
            // repeats; a device-scope barrier.
            let sem = got.iter().find_map(|e| match e {
                Event::Barrier(_, sem) => Some(*sem),
                _ => None,
            });
            let fence = |sem: Option<u32>| {
                let sem = sem.expect("a fence's barrier");
                [Event::Barrier(DEVICE, sem), Event::Add(DEVICE, sem, 1)]
            };
            let mut side = Vec::new();
            side.push(match exchange {
                true => Event::Exchange,
                false => Event::Store,
            });
            if *store == 5 {
                side.extend(fence(sem));
            }
            if *load == 5 {
                side.extend(fence(sem));
            }
            side.push(Event::Load);
            // The litmus's two sides, each its own store (or exchange) then load.
            assert_eq!(got, [side.clone(), side].concat(), "{what}");
            let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
            assert_eq!(
                fields.contains(&PushField::ZeroAddress),
                *store == 5 || *load == 5,
                "{what}: {fields:?}"
            );
        }
    }
}
