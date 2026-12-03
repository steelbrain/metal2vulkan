//! Sequentially consistent fences: a `seq_cst` `air.atomic.fence` (at device or threadgroup scope)
//! and an LLVM `fence seq_cst` are refused as `Unsupported{IdentityDomains}` naming
//! `IdentityCause::SeqCstFence`: Vulkan's `SequentiallyConsistent` is `AcquireRelease`, which lets
//! a store-buffering pair both read the old values, as Metal's `seq_cst` fence forbids. An
//! `acq_rel` fence is the barrier alone.
//!
//! The kernel is the store-buffering litmus of our probe
//! (`metal2vulkan_devtools::litmus::store_buffering`).

use crate::error::{Cause, Error, Feature, IdentityCause};
use crate::pipeline::testing::{compile, link_and_validate};
use crate::spirv::testing::committed_profiles;
use metal2vulkan_devtools::litmus::store_buffering;
use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

const OP_CONSTANT: u32 = 43;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_ATOMIC_IADD: u32 = 234;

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

/// The scope constant of every `OpAtomicIAdd` of `words`, and the count of `OpMemoryBarrier`s.
fn increments_and_fences(words: &[u32]) -> (Vec<u32>, usize) {
    let mut constants = std::collections::BTreeMap::new();
    let (mut scopes, mut fences) = (Vec::new(), 0);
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
            OP_ATOMIC_IADD => {
                let scope = operand(4).and_then(|id| constants.get(&id).copied());
                scopes.push(scope.expect("an atomic's scope is a constant"));
            }
            OP_MEMORY_BARRIER => fences += 1,
            _ => {}
        }
        if len == 0 {
            break;
        }
        i += len;
    }
    (scopes, fences)
}

/// On every committed profile, each `seq_cst` fence of the store-buffering kernel
/// (`air.atomic.fence` at device and at threadgroup scope, and an LLVM `fence seq_cst`) is refused
/// naming its cause, and an `acq_rel` fence is an `OpMemoryBarrier` a side with no atomic.
#[test]
fn a_seq_cst_fence_is_refused_and_an_acq_rel_fence_is_a_barrier() {
    let device = "  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)";
    let threadgroup = "  tail call void @air.atomic.fence(i32 1, i32 5, i32 1)";
    let llvm = "  fence seq_cst";
    let acq_rel = "  tail call void @air.atomic.fence(i32 1, i32 4, i32 2)";
    let mut kernels = Vec::new();
    for (fence, seq_cst) in [
        (device, true),
        (threadgroup, true),
        (llvm, true),
        (acq_rel, false),
    ] {
        let Some(bc) = assemble(&store_buffering(fence)) else {
            return;
        };
        kernels.push((fence, seq_cst, bc));
    }
    for (stem, p) in committed_profiles().expect("committed profiles") {
        for (fence, seq_cst, bc) in &kernels {
            let what = format!("{stem}, {}", fence.trim());
            match (compile(bc, "sb", &p), seq_cst) {
                (Err(Error::Unsupported(u)), true) => {
                    assert_eq!(u.feature, Feature::IdentityDomains, "{what}");
                    assert_eq!(
                        u.cause,
                        Some(Cause::Identity(IdentityCause::SeqCstFence)),
                        "{what}"
                    );
                }
                (Ok(a), false) => {
                    let (scopes, fences) = increments_and_fences(&a.module.words);
                    assert_eq!(fences, 2, "{what}: one barrier a side");
                    assert!(scopes.is_empty(), "{what}: {scopes:?}");
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
                (other, _) => panic!("{what}: {:?}", other.map(|_| ())),
            }
        }
    }
}
