//! Barriers and fences: `air.wg.barrier`, `air.simdgroup.barrier`, `air.atomic.fence`.
//!
//! A barrier is `void (i32 mem_flags, i32 scope)` in AIR 2.8 and `void (i32 mem_flags, i32 order,
//! i32 scope)` in AIR 2.9 (deployment target macOS 27); a fence is `void (i32 mem_flags, i32 order,
//! i32 scope)`; every operand is an immediate. `mem_flags` is Metal's `mem_flags` mask
//! (`mem_device` 1, `mem_threadgroup` 2, `mem_texture` 4, `mem_threadgroup_imageblock` 8,
//! `mem_object_data` 16). A barrier's order is the `memory_order` MSL 4.1's barriers take (MSL
//! §6.10.1); Metal's headers pass `memory_order_seq_cst` to the barrier builtin in every earlier
//! language version, and AIR 2.8 drops the operand, so the 2-operand form is a `seq_cst` barrier.
//! Which form a declaration has is read from its type.
//!
//! In both forms the name is the **execution** scope and the scope operand the **memory** scope
//! alone (the threads that observe the ordered accesses: MSL §6.10.1): `threadgroup_barrier`
//! (`air.wg.barrier`) synchronizes the threadgroup and `simdgroup_barrier`
//! (`air.simdgroup.barrier`) the simdgroup, whatever scope they are given. Metal's `metal_compute`
//! header calls each name's builtin with the scope as its last argument, and which scope it passes
//! depends on the language: before MSL 3.2 `simdgroup_barrier(flags)` passes the threadgroup's
//! (`__METAL_MEMORY_SCOPE_THREADGROUP__`, 1), so its AIR 2.8 form is `air.simdgroup.barrier(flags,
//! 1)`, a simdgroup barrier whose ordering the threadgroup observes; from MSL 3.2 both barriers
//! take a `thread_scope` argument, defaulting to the name's own, and pass any of its four values
//! (thread 0, threadgroup 1, device 2, simdgroup 4: Apple's compiler writes
//! `threadgroup_barrier(..., thread_scope_simdgroup)` as `air.wg.barrier` with scope 4, in AIR 2.8
//! and 2.9 alike). An AIR 2.8 scope outside those four, or any value outside the modeled
//! enumerations, leaves the call unknown.
//!
//! In a kernel of Metal's OpenCL mode an `air.wg.barrier`'s flags are OpenCL C's
//! `cl_mem_fence_flags`, not Metal's mask ([`MemFlags::from_cl_mem_fence_flags`]): decode reads
//! every barrier as Metal's, and specialization reads such a kernel's again (`canon::opencl`).

use super::atomic::{MemoryOrder, ThreadScope};
use super::sig::{ImmKind, Immediates, Operand, Signature};
use crate::error::IntrinsicError;

/// Metal's `mem_flags`: which memories a barrier, fence, or AIR 2.9 atomic orders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemFlags {
    /// `mem_device` (1): device memory.
    pub device: bool,
    /// `mem_threadgroup` (2): threadgroup memory.
    pub threadgroup: bool,
    /// `mem_texture` (4): texture memory.
    pub texture: bool,
    /// `mem_threadgroup_imageblock` (8): threadgroup imageblock memory.
    pub threadgroup_imageblock: bool,
    /// `mem_object_data`: an object function's payload (MSL §6.10.1, §6.16.3). No stage this
    /// translation compiles has that memory; `mem_flags`' every-flag value (31), which MSL 4.1's
    /// non-explicit atomics pass, includes it.
    pub object_data: bool,
}

impl MemFlags {
    /// The flags of mask `v`; `None` when a bit outside the five is set.
    pub fn from_raw(v: u64) -> Option<MemFlags> {
        (v & !0x1f == 0).then_some(MemFlags {
            device: v & 1 != 0,
            threadgroup: v & 2 != 0,
            texture: v & 4 != 0,
            threadgroup_imageblock: v & 8 != 0,
            object_data: v & 16 != 0,
        })
    }

    /// The flags of OpenCL C's `cl_mem_fence_flags` mask `v`, which a threadgroup barrier of a
    /// kernel of Metal's OpenCL mode takes in place of Metal's mask (`canon::opencl`):
    /// `CLK_LOCAL_MEM_FENCE` (1) is `mem_threadgroup` and `CLK_GLOBAL_MEM_FENCE` (2) is
    /// `mem_device`. `None` when a bit outside the two is set: Apple's `cl_kernel.h` names no
    /// other.
    pub(crate) fn from_cl_mem_fence_flags(v: u64) -> Option<MemFlags> {
        (v & !0x3 == 0).then_some(MemFlags {
            device: v & 2 != 0,
            threadgroup: v & 1 != 0,
            ..MemFlags::default()
        })
    }
}

/// Which intrinsic a barrier was spelled with: its execution scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BarrierName {
    /// `air.wg.barrier`.
    Threadgroup,
    /// `air.simdgroup.barrier`.
    Simdgroup,
}

impl BarrierName {
    /// The execution scope of a barrier of this name.
    fn scope(self) -> ThreadScope {
        match self {
            BarrierName::Threadgroup => ThreadScope::Threadgroup,
            BarrierName::Simdgroup => ThreadScope::Simdgroup,
        }
    }
}

/// A decoded barrier or fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sync {
    /// An execution barrier over `scope` (threadgroup or simdgroup) that orders `flags`' memories
    /// among the threads of `memory`.
    Barrier {
        /// The intrinsic the barrier was spelled with.
        name: BarrierName,
        /// The `mem_flags` immediate: the memories the barrier orders.
        flags: MemFlags,
        /// The AIR 2.9 form's `memory_order` immediate; `None` for the AIR 2.8 form, which has
        /// no such operand and orders as `seq_cst` ([`Sync::barrier_order`]).
        order: Option<MemoryOrder>,
        /// The execution scope: the name's.
        scope: ThreadScope,
        /// The memory scope: the scope operand.
        memory: ThreadScope,
    },
    /// A memory fence (`atomic_thread_fence`).
    Fence {
        /// The `mem_flags` immediate: the memories the fence orders.
        flags: MemFlags,
        /// The `memory_order` immediate.
        order: MemoryOrder,
        /// The `thread_scope` immediate: the threads that observe the ordering.
        scope: ThreadScope,
    },
}

impl Sync {
    pub(super) fn parse(rest: &str) -> Option<Sync> {
        let placeholder = (MemFlags::default(), ThreadScope::Threadgroup);
        let name = match rest {
            "wg.barrier" => BarrierName::Threadgroup,
            "simdgroup.barrier" => BarrierName::Simdgroup,
            "atomic.fence" => {
                return Some(Sync::Fence {
                    flags: placeholder.0,
                    order: MemoryOrder::Relaxed,
                    scope: placeholder.1,
                })
            }
            _ => return None,
        };
        Some(Sync::Barrier {
            name,
            flags: placeholder.0,
            order: None,
            scope: placeholder.1,
            memory: placeholder.1,
        })
    }

    /// The AIR 2.9 form of an AIR 2.8 barrier, the other declaration its name may have.
    pub(super) fn alternative(self) -> Option<Sync> {
        match self {
            Sync::Barrier {
                name,
                flags,
                order: None,
                scope,
                memory,
            } => Some(Sync::Barrier {
                name,
                flags,
                order: Some(MemoryOrder::SeqCst),
                scope,
                memory,
            }),
            _ => None,
        }
    }

    /// The order of a barrier: its `memory_order` operand, or `seq_cst` for the AIR 2.8 form
    /// (Metal's headers pass `memory_order_seq_cst` there). `None` for a fence.
    pub fn barrier_order(&self) -> Option<MemoryOrder> {
        match self {
            Sync::Barrier { order, .. } => Some(order.unwrap_or(MemoryOrder::SeqCst)),
            Sync::Fence { .. } => None,
        }
    }

    /// The typed signature.
    pub fn signature(&self) -> Signature {
        let i32s = Operand::Imm(ImmKind::I32);
        match self {
            Sync::Barrier { order: None, .. } => Signature::new(Operand::Void, &[i32s, i32s]),
            Sync::Barrier { order: Some(_), .. } | Sync::Fence { .. } => {
                Signature::new(Operand::Void, &[i32s, i32s, i32s])
            }
        }
    }

    /// Read the flags, order, and scopes. `Ok(None)`: a value outside the enumerations, or an AIR
    /// 2.8 barrier's scope outside `thread_scope`'s four (the module docs).
    pub(super) fn bind(self, imm: &Immediates<'_>) -> Result<Option<Sync>, IntrinsicError> {
        let Some(flags) = MemFlags::from_raw(imm.get(0)?) else {
            return Ok(None);
        };
        Ok(match self {
            // The AIR 2.8 form: the memory scope follows the flags.
            Sync::Barrier {
                name, order: None, ..
            } => match ThreadScope::from_raw(imm.get(1)?) {
                Some(
                    memory @ (ThreadScope::Thread
                    | ThreadScope::Threadgroup
                    | ThreadScope::Device
                    | ThreadScope::Simdgroup),
                ) => Some(Sync::Barrier {
                    name,
                    flags,
                    order: None,
                    scope: name.scope(),
                    memory,
                }),
                _ => None,
            },
            // The AIR 2.9 form: the order sits between the flags and the memory scope.
            Sync::Barrier {
                name,
                order: Some(_),
                ..
            } => match (
                MemoryOrder::from_raw(imm.get(1)?),
                ThreadScope::from_raw(imm.get(2)?),
            ) {
                (Some(order), Some(memory)) => Some(Sync::Barrier {
                    name,
                    flags,
                    order: Some(order),
                    scope: name.scope(),
                    memory,
                }),
                _ => None,
            },
            Sync::Fence { .. } => {
                let (order, scope) = (imm.get(1)?, imm.get(2)?);
                match (MemoryOrder::from_raw(order), ThreadScope::from_raw(scope)) {
                    (Some(order), Some(scope)) => Some(Sync::Fence {
                        flags,
                        order,
                        scope,
                    }),
                    _ => None,
                }
            }
        })
    }
}
