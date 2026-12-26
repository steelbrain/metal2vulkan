//! How a kernel uses the buffers of its slots, decided from the specialized entry's AIR and its
//! memory plan: `KernelFacts::buffers`, which its pipeline states as `ComputePipeline::buffers`.
//!
//! A load, a store, an atomic, and the coherent, simdgroup-matrix, asynchronous-copy and
//! `llvm.mem*` forms of them use each buffer slot their pointer may point into
//! (`MemoryPlan::roots_of`): one through a pointer chosen between two buffers uses both. A function
//! the entry cannot see into reads and writes every buffer it is given. A use through a pointer
//! that may come from memory or an integer is of no slot (`KernelBuffers::loaded_pointers`).
//!
//! A buffer is loaded again after a store where some load of it can run after some store to it in
//! one invocation: later in the store's block, or in a block control reaches from it, the store's
//! own through a loop among them. That is a statement about control flow, not about addresses:
//! the load may read other bytes of the buffer than the store wrote.

use crate::air;
use crate::air::abi::Stage as AbiStage;
use crate::air::intrinsics::{
    AccessKind, AirIntrinsic, AsyncCopy, AtomicOp, LlvmIntrinsic, SimdMatrix,
};
use crate::air::ir::{AddrSpace, BlockId, Callee, InstKind, Type, Value};
use crate::memory::plan::MemoryPlan;
use crate::memory::provenance::Root;
use crate::pipeline::artifact::KernelBuffers;

/// One use of buffer slot `slot` in block `block`, in the order the block makes them.
struct Use {
    block: usize,
    slot: usize,
    reads: bool,
    writes: bool,
}

/// The mask word of slot `slot` and its bit there.
fn bit(slot: usize) -> (usize, u64) {
    (slot / 64, 1 << (slot % 64))
}

/// How kernel `e` uses the buffers of its slots (see the module). None of any other stage, and of
/// an entry without a body.
pub(super) fn buffers(e: &air::Entry, memory: &MemoryPlan) -> KernelBuffers {
    let mut out = KernelBuffers::default();
    let body = e.module.func(e.func).and_then(|f| f.body.as_ref());
    let Some(body) = body.filter(|_| matches!(e.ep.stage, AbiStage::Kernel { .. })) else {
        return out;
    };
    let buffer = |v: Value| {
        let ty = e.module.value_ty(e.func, v);
        matches!(
            ty.and_then(|t| e.module.types().get(t)),
            Some(Type::Ptr {
                space: AddrSpace::Device | AddrSpace::Constant
            })
        )
    };
    let words = memory.slots.len().div_ceil(64);
    let (mut read, mut written) = (vec![0u64; words], vec![0u64; words]);
    let mut uses: Vec<Use> = Vec::new();
    for (block, run) in body.blocks.values().enumerate() {
        let mut used = |v: Value, (reads, writes): (bool, bool)| {
            if !(reads || writes) || !buffer(v) {
                return;
            }
            // An entry parameter the plan holds no roots for is its own slot.
            let own = match v {
                Value::Arg(n) => [Root::Param(n.raw())],
                _ => [Root::Null],
            };
            for &root in memory.roots_of(v).unwrap_or(&own) {
                out.loaded_pointers |= root == Root::Dynamic;
                let Some(slot) = memory.slot_of_root(root) else {
                    continue;
                };
                let (word, bit) = bit(slot);
                read[word] |= if reads { bit } else { 0 };
                written[word] |= if writes { bit } else { 0 };
                uses.push(Use {
                    block,
                    slot,
                    reads,
                    writes,
                });
            }
        };
        for inst in run.inst_ids().filter_map(|id| body.insts.get(id)) {
            match &inst.kind {
                InstKind::Load { ptr, .. } => used(*ptr, (true, false)),
                InstKind::Store { ptr, .. } => used(*ptr, (false, true)),
                InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                    used(*ptr, (true, true))
                }
                InstKind::Call(call) => {
                    for (n, &argument) in call.args.iter().enumerate() {
                        used(argument, argument_use(&call.callee, n));
                    }
                }
                _ => {}
            }
        }
    }
    let count = |mask: &dyn Fn(usize) -> u64| -> u32 {
        (0..words).map(|word| mask(word).count_ones()).sum()
    };
    out.read_only = count(&|w| read[w] & !written[w]);
    out.written = count(&|w| written[w]);
    let both = |slot: usize| {
        let (word, bit) = bit(slot);
        read[word] & written[word] & bit != 0
    };
    uses.retain(|used| both(used.slot));
    if uses.is_empty() {
        return out;
    }

    // Of each block, the buffers stored to in it, and those that may be stored to before it: what
    // control brings from each block it comes from, until nothing is added. A block is looked at
    // again only for a buffer it did not have, so at most once for each buffer and edge.
    let mut stored = vec![0u64; body.blocks.len() * words];
    for used in uses.iter().filter(|used| used.writes) {
        let (word, bit) = bit(used.slot);
        stored[used.block * words + word] |= bit;
    }
    let mut before = vec![0u64; stored.len()];
    let mut next: Vec<usize> = (0..body.blocks.len())
        .filter(|&block| stored[block * words..][..words].iter().any(|&w| w != 0))
        .collect();
    while let Some(block) = next.pop() {
        let Ok(id) = u32::try_from(block) else { break };
        for to in body.successors(BlockId::new(id)) {
            let to = to.raw() as usize;
            let mut added = false;
            for word in 0..words {
                let from = before[block * words + word] | stored[block * words + word];
                let Some(at) = before.get_mut(to * words + word) else {
                    continue;
                };
                added |= from & !*at != 0;
                *at |= from;
            }
            if added {
                next.push(to);
            }
        }
    }
    // The uses in their order, each block's store counting from the use after it.
    let mut again = vec![0u64; words];
    for used in &uses {
        let (word, bit) = bit(used.slot);
        let at = &mut before[used.block * words + word];
        again[word] |= if used.reads { *at & bit } else { 0 };
        *at |= if used.writes { bit } else { 0 };
    }
    out.reloaded = count(&|w| again[w]);
    out
}

/// Whether a call of `callee` reads and writes the buffer its argument `n` points into.
fn argument_use(callee: &Callee, n: usize) -> (bool, bool) {
    let one = |store: bool| (!store, store);
    match callee {
        Callee::Air { op, .. } => match op {
            AirIntrinsic::Atomic(a) => (a.op != AtomicOp::Store, a.op != AtomicOp::Load),
            AirIntrinsic::Coherent(c) => one(c.kind == AccessKind::Store),
            AirIntrinsic::SimdMatrix(m) => one(matches!(
                m,
                SimdMatrix::Store8x8 { .. } | SimdMatrix::Store8x8Legacy { .. }
            )),
            // Of the two sides one alone is a buffer.
            AirIntrinsic::AsyncCopy(AsyncCopy::Copy2d { dst, .. }) => {
                one(*dst == AddrSpace::Device)
            }
            // A texture's or a sampler's pointer is its handle.
            AirIntrinsic::Texture(_) | AirIntrinsic::Sampler(_) => (false, false),
            _ => (true, false),
        },
        Callee::Llvm { op, .. } => match op {
            LlvmIntrinsic::Memcpy { .. } => (n == 1, n == 0),
            LlvmIntrinsic::Memset { .. } => (false, n == 0),
            _ => (false, false),
        },
        _ => (true, true),
    }
}

#[cfg(test)]
mod tests {
    use crate::pipeline::testing::{compile, llvm_assemble_text, profile};
    use crate::pipeline::KernelBuffers;

    /// A kernel `k` of `constant ulong &c [[buffer(0)]]`, `device uint *a [[buffer(1)]]`,
    /// `device uint *b [[buffer(2)]]` and the thread's place `%i`, `%z` as an `i64`, of the blocks
    /// `body`, the first of them entered after `%z`.
    fn kernel(body: &str) -> Vec<u8> {
        let head = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
declare void @llvm.memcpy.p1.p2.i64(ptr addrspace(1), ptr addrspace(2), i64, i1)

define void @k(ptr addrspace(2) %c, ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %i) {
entry:
  %z = zext i32 %i to i64
  %at = getelementptr inbounds i32, ptr addrspace(1) %a, i64 %z
  %far = getelementptr inbounds i32, ptr addrspace(1) %at, i64 64
  %bt = getelementptr inbounds i32, ptr addrspace(1) %b, i64 %z
  %odd = trunc i32 %i to i1
"#;
        let metadata = r#"  ret void
}

!air.kernel = !{!0}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"c"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        llvm_assemble_text(&format!("{head}{body}{metadata}"))
    }

    /// The counts of each kernel: a load after a store of the same buffer, in the store's block, in
    /// one after it and through a loop, is one of a buffer loaded again; one before it, in the
    /// other arm of a branch, or of another buffer is not.
    #[test]
    fn a_kernel_s_buffers_are_counted_by_the_order_of_their_uses() {
        let p = profile("lavapipe").unwrap_or_else(|e| panic!("{e}"));
        // The buffers read alone, written, loaded again, and whether it uses loaded pointers.
        for (name, body, want) in [
            (
                "a load before the store",
                "  %x = load i32, ptr addrspace(1) %at, align 4
  store i32 %i, ptr addrspace(1) %far, align 4
  store i32 %x, ptr addrspace(1) %bt, align 4
",
                (0, 2, 0, false),
            ),
            (
                "a load after the store",
                "  store i32 %i, ptr addrspace(1) %at, align 4
  %x = load i32, ptr addrspace(1) %far, align 4
  store i32 %x, ptr addrspace(1) %bt, align 4
",
                (0, 2, 1, false),
            ),
            (
                "a store to another buffer",
                "  store i32 %i, ptr addrspace(1) %at, align 4
  %x = load i32, ptr addrspace(1) %bt, align 4
  %y = load i32, ptr addrspace(2) %c, align 4
  %s = add i32 %x, %y
  store i32 %s, ptr addrspace(1) %far, align 4
",
                (2, 1, 0, false),
            ),
            (
                "the two arms of a branch",
                "  br i1 %odd, label %stores, label %loads
stores:
  store i32 %i, ptr addrspace(1) %at, align 4
  br label %end
loads:
  %x = load i32, ptr addrspace(1) %far, align 4
  store i32 %x, ptr addrspace(1) %bt, align 4
  br label %end
end:
",
                (0, 2, 0, false),
            ),
            (
                "a load behind a branch's arm",
                "  br i1 %odd, label %stores, label %end
stores:
  store i32 %i, ptr addrspace(1) %at, align 4
  br label %end
end:
  %x = load i32, ptr addrspace(1) %far, align 4
  store i32 %x, ptr addrspace(1) %bt, align 4
",
                (0, 2, 1, false),
            ),
            (
                "a loop's next turn",
                "  br label %turn
turn:
  %n = phi i32 [ 0, %entry ], [ %m, %turn ]
  %w = zext i32 %n to i64
  %from = getelementptr inbounds i32, ptr addrspace(1) %at, i64 %w
  %x = load i32, ptr addrspace(1) %from, align 4
  %y = add i32 %x, %n
  %to = getelementptr inbounds i32, ptr addrspace(1) %far, i64 %w
  store i32 %y, ptr addrspace(1) %to, align 4
  %m = add i32 %n, 1
  %more = icmp ult i32 %m, %i
  br i1 %more, label %turn, label %end
end:
",
                (0, 1, 1, false),
            ),
            (
                "a store through one of two buffers",
                "  %one = select i1 %odd, ptr addrspace(1) %at, ptr addrspace(1) %bt
  store i32 %i, ptr addrspace(1) %one, align 4
  %x = load i32, ptr addrspace(1) %far, align 4
  store i32 %x, ptr addrspace(1) %bt, align 4
",
                (0, 2, 1, false),
            ),
            (
                "a store through a loaded pointer",
                "  %p = load ptr addrspace(1), ptr addrspace(2) %c, align 8
  store i32 %i, ptr addrspace(1) %p, align 4
",
                (1, 0, 0, true),
            ),
            (
                "one atomic",
                "  %x = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %a, i32 1, i32 0, i32 2, i1 true)
  store i32 %x, ptr addrspace(1) %bt, align 4
",
                (0, 2, 0, false),
            ),
            (
                "two atomics",
                "  %x = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %a, i32 1, i32 0, i32 2, i1 true)
  %y = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %a, i32 %x, i32 0, i32 2, i1 true)
  store i32 %y, ptr addrspace(1) %bt, align 4
",
                (0, 2, 1, false),
            ),
            (
                "a copy",
                "  call void @llvm.memcpy.p1.p2.i64(ptr addrspace(1) align 4 %at, ptr addrspace(2) align 4 %c, i64 8, i1 false)
",
                (1, 1, 0, false),
            ),
        ] {
            let artifact = compile(&kernel(body), "k", &p).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (read_only, written, reloaded, loaded_pointers) = want;
            let want = KernelBuffers {
                read_only,
                written,
                reloaded,
                loaded_pointers,
            };
            assert_eq!(artifact.kernel.buffers, want, "{name}");
        }
    }
}
