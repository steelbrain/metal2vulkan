//! Whether a module writes memory of its own.
//!
//! A multisampled fragment function that writes memory another invocation or a later command can
//! read runs as many times per pixel as the device runs it, which its pipeline's compile records
//! (`StageInterface::writes_memory`, `PrecisionNote::DeviceFragmentRuns`). The writes that count
//! are the function's: a store, a copy, or an atomic other than a load into a storage buffer, a
//! physical storage buffer, or an image, and an image write.
//!
//! A sequentially consistent fence's add to the device's fence word is the product's
//! (`lower::sync::barrier`'s total order): no Metal memory holds the word, and nothing reads what
//! the add leaves there. The emission names the places of those adds.

#[cfg(test)]
mod tests;

use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::Value;
use crate::spirv::ir::{Inst, StorageClass, Type, TypedModule};

/// Whether module `m` writes memory that another invocation or a later command can read: the
/// stage's stores and atomics of [`super::derive`] without its atomic loads, which write nothing,
/// and without the adds at `fence_words` (`lower::emit::Emitted::fence_words`), which are the
/// product's (see the module docs).
pub fn writes_memory(m: &TypedModule, fence_words: &[Value]) -> BResult<bool> {
    for b in m.blocks() {
        for n in &b.insts {
            let ptr = match &n.inst {
                Inst::ImageWrite { .. } => return Ok(true),
                Inst::Store { ptr, .. }
                | Inst::AtomicStore { ptr, .. }
                | Inst::Atomic { ptr, .. }
                | Inst::AtomicCompareExchange { ptr, .. } => *ptr,
                _ => continue,
            };
            let shared = matches!(
                class(m, ptr)?,
                StorageClass::StorageBuffer
                    | StorageClass::PhysicalStorageBuffer
                    | StorageClass::Image
            );
            if shared && !fence_words.contains(&ptr) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The storage class of pointer `ptr`.
fn class(m: &TypedModule, ptr: Value) -> BResult<StorageClass> {
    match m.types().get(m.value(ptr)?.ty)? {
        Type::Pointer { class, .. } => Ok(*class),
        _ => Err(BuildError::Dangling(Dangling::Value(ptr))),
    }
}
