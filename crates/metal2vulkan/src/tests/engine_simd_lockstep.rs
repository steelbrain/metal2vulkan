//! Lockstep made explicit.
//!
//! Apple GPUs run a simdgroup's 32 threads in lockstep, so a kernel may let one thread read a
//! threadgroup word another thread of its simdgroup overwrites one instruction later, with no
//! barrier between them, and still read the old word. Vulkan orders nothing there: lavapipe runs
//! a workgroup in chunks of invocations, each up to the next barrier, and the CPU interpreter
//! models that schedule with 8-lane subgroups that each run to their next barrier
//! (`SubgroupSize::W8`), in both orders. Each kernel below is written from scratch so that the
//! chunked schedule reads a word another chunk already overwrote; the translation inserts the
//! barrier lockstep stood for (`lower::simd::lockstep`), and every schedule then reads what
//! lockstep reads:
//!
//! - a conflict in workgroup-uniform control flow takes a threadgroup barrier and raises no
//!   simd class (`barrier.lockstep.threadgroup`);
//! - a conflict in one block of a divergent region takes a simdgroup barrier, a subgroup barrier
//!   on a 32-lane subgroup and a predicated workgroup barrier on emulated simdgroups
//!   (`barrier.lockstep.simdgroup`), also where only Metal's barrier contract makes the region's
//!   simdgroups run together;
//! - a conflict across the iterations of a loop whose only simdgroup-uniform position is the
//!   loop's header takes a simdgroup barrier there;
//! - a conflict no barrier position orders on a subgroup (an arm then a divergent loop) takes a
//!   simdgroup barrier that only emulated simdgroups make exact, and the kernel takes the
//!   `Emulated` tier (`barrier.lockstep.emulated.simdgroup`).
//!
//! Accesses the IR proves disjoint between the threads of a simdgroup (each thread's own word,
//! two objects, two constant words, words further apart than a simdgroup spans, words a loop
//! counter's bounds keep apart, each thread's own word of whichever row an iteration picks, a
//! counter stepping by more than its threads' starts differ, a tree reduction's halves under
//! its guard (also where the guard tests the index widened once), a guarded word below the bytes the others touch, a tile's rows further apart than
//! its columns span and its blocks further apart than its rows) take nothing, and so do stores
//! of one value every thread stores alike and accesses one thread of a simdgroup at most runs
//! (`if (t == 0)`). No GPU is used; `llvm-as` assembles the kernels and a missing tool skips
//! visibly.

use std::collections::BTreeMap;

use crate::budget::{Budget, Meter, SPIRV_WORDS};
use crate::device::subgroup::{SimdClass, Tier};
use crate::error::Error;
use crate::library::FunctionConstantValues;
use crate::lower::select::{LowerInputs, Plan};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{llvm_assemble, profile, typed_module, AssembleError, Scratch};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources, SubgroupSize};
use crate::spirv::ir::TypedModule;

const HEADER: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@tg = internal unnamed_addr addrspace(3) global [64 x i32] undef, align 4
@other = internal unnamed_addr addrspace(3) global [64 x i32] undef, align 4
@src = internal unnamed_addr addrspace(3) global [64 x i32] undef, align 4
@wide = internal unnamed_addr addrspace(3) global [128 x i32] undef, align 4
@tile = internal unnamed_addr addrspace(3) global [4 x [32 x i32]] undef, align 4
@grid = internal unnamed_addr addrspace(3) global [512 x i32] undef, align 4
"#;

/// The metadata of kernel `name(device uint *out [[buffer(0)]], uint t
/// [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])`.
fn footer(name: &str) -> String {
    format!(
        r#"
declare void @air.wg.barrier(i32, i32) #1
declare i32 @air.simd_sum.u.i32(i32) #1

attributes #0 = {{ convergent mustprogress nounwind willreturn }}
attributes #1 = {{ convergent mustprogress nounwind willreturn }}

!air.kernel = !{{!9}}
!air.version = !{{!18}}
!air.language_version = !{{!19}}

!9 = !{{ptr @{name}, !10, !11}}
!10 = !{{}}
!11 = !{{!12, !13, !14}}
!12 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!13 = !{{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!14 = !{{i32 2, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"sg"}}
!18 = !{{i32 2, i32 8, i32 0}}
!19 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// `body` (the definition of kernel `name`) assembled with the module's header and metadata.
fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    assemble_text(name, &format!("{HEADER}\n{body}\n{}", footer(name)))
}

/// Module `text` (kernel `name`) assembled.
fn assemble_text(name: &str, text: &str) -> Option<Vec<u8>> {
    let scratch = Scratch::new(&format!("m2v-lockstep-{name}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let bc = match llvm_assemble(&path) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    };
    bc
}

/// Each thread reads and rewrites its own word between barriers, reads two constant words of a
/// second object and writes a third, and moves the word of thread `t ^ 8` of a third object into
/// its own word: no two threads touch one byte in one interval, so nothing is inserted.
/// `out[t] = t + 1 + 7 + (t ^ 8)`.
const DISJOINT: &str = r#"
define void @disjoint(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %3
  store i32 %1, ptr addrspace(3) %4, align 4
  %5 = getelementptr inbounds [64 x i32], ptr addrspace(3) @src, i64 0, i64 %3
  store i32 %1, ptr addrspace(3) %5, align 4
  %6 = icmp eq i32 %1, 0
  br i1 %6, label %seed, label %go

seed:
  store i32 3, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 40), align 4
  store i32 4, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 41), align 4
  br label %go

go:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %7 = load i32, ptr addrspace(3) %4, align 4
  %8 = add i32 %7, 1
  store i32 %8, ptr addrspace(3) %4, align 4
  %9 = load i32, ptr addrspace(3) %4, align 4
  %10 = load i32, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 40), align 4
  %11 = load i32, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 41), align 4
  %12 = add i32 %10, %11
  store i32 %12, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 42), align 4
  %13 = xor i32 %1, 8
  %14 = zext i32 %13 to i64
  %15 = getelementptr inbounds [64 x i32], ptr addrspace(3) @src, i64 0, i64 %14
  %16 = load i32, ptr addrspace(3) %15, align 4
  store i32 %16, ptr addrspace(3) %4, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %17 = add i32 %9, %12
  %18 = load i32, ptr addrspace(3) %4, align 4
  %19 = add i32 %17, %18
  %20 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %19, ptr addrspace(1) %20, align 4
  ret void
}
"#;

/// Thread `t` writes words `t` and `t + 64` of one object (the index of the second adds a
/// constant to the thread's index, which cannot wrap: a threadgroup has at most 1024 threads),
/// then reads word `t + 64` and overwrites word `t`: two threads of a simdgroup are at most 31
/// words apart, so they never touch one word. Every thread then stores 7 to one word, twice, and
/// reads it back: whichever thread's store lands last, the word holds 7. Nothing is inserted.
/// `out[t] = t + 64 + 7`.
const OFFSETS: &str = r#"
define void @offsets(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %hi = add i32 %1, 64
  %4 = zext i32 %hi to i64
  %5 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %3
  %6 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %4
  store i32 %1, ptr addrspace(3) %5, align 4
  store i32 %hi, ptr addrspace(3) %6, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %7 = load i32, ptr addrspace(3) %6, align 4
  store i32 %7, ptr addrspace(3) %5, align 4
  store i32 7, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 5), align 4
  store i32 7, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 5), align 4
  %8 = load i32, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @other, i64 0, i64 5), align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %9 = load i32, ptr addrspace(3) %5, align 4
  %10 = add i32 %9, %8
  %11 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %10, ptr addrspace(1) %11, align 4
  ret void
}
"#;

/// Thread `t` stores `t + 1` to word `t`; after a barrier, a counted loop reads words 0 to 2
/// (the counter's exit bound keeps them there) and thread `t` then writes word `t + 64`: the
/// bytes the loop may read lie before any the write may touch, so nothing is inserted.
/// `out[t] = 1 + 2 + 3`.
const FIELDS: &str = r#"
define void @fields(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %3
  %5 = add i32 %1, 1
  store i32 %5, ptr addrspace(3) %4, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  br label %loop

loop:
  %a = phi i32 [ 0, %2 ], [ %next, %loop ]
  %s = phi i32 [ 0, %2 ], [ %sum, %loop ]
  %6 = zext i32 %a to i64
  %7 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %6
  %8 = load i32, ptr addrspace(3) %7, align 4
  %sum = add i32 %s, %8
  %next = add nuw nsw i32 %a, 1
  %9 = icmp eq i32 %next, 3
  br i1 %9, label %done, label %loop

done:
  %hi = add i32 %1, 64
  %10 = zext i32 %hi to i64
  %11 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %10
  store i32 %sum, ptr addrspace(3) %11, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %12 = load i32, ptr addrspace(3) %11, align 4
  %13 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %12, ptr addrspace(1) %13, align 4
  ret void
}
"#;

/// Each of four iterations writes thread `t`'s word `t & 31` of row `i` (through a loop that
/// starts at that word and steps by 32 while below 0, so it never repeats): across iterations
/// the row changes, but the offset into it stays each thread's own, so nothing is inserted.
/// `out[t] = t + 3`.
const ROWS: &str = r#"
define void @rows(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %lane = and i32 %1, 31
  br label %outer

outer:
  %i = phi i32 [ 0, %2 ], [ %inext, %latch ]
  %4 = zext i32 %i to i64
  %v = add i32 %1, %i
  br label %inner

inner:
  %j = phi i32 [ %lane, %outer ], [ %jnext, %inner ]
  %5 = sext i32 %j to i64
  %6 = getelementptr inbounds [4 x [32 x i32]], ptr addrspace(3) @tile, i64 0, i64 %4, i64 %5
  store i32 %v, ptr addrspace(3) %6, align 4
  %jnext = add nsw i32 %j, 32
  %7 = icmp slt i32 %j, 0
  br i1 %7, label %inner, label %latch

latch:
  %inext = add nuw nsw i32 %i, 1
  %8 = icmp eq i32 %inext, 4
  br i1 %8, label %end, label %outer

end:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %9 = getelementptr inbounds [4 x [32 x i32]], ptr addrspace(3) @tile, i64 0, i64 3, i64 %3
  %10 = load i32, ptr addrspace(3) %9, align 4
  %11 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %10, ptr addrspace(1) %11, align 4
  ret void
}
"#;

/// Thread `t` writes words `t`, `t + 32`, `t + 64`, and `t + 96` in a loop stepping by 32 from
/// `t`: every value the counter takes is its start plus a multiple of 32, and two threads of a
/// simdgroup start fewer than 32 apart, so at whatever iterations they never write one word and
/// nothing is inserted. `out[t] = t + 96`.
const STRIDED: &str = r#"
define void @strided(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = icmp ult i32 %1, 128
  br i1 %4, label %loop, label %done

loop:
  %i = phi i32 [ %1, %2 ], [ %next, %loop ]
  %5 = zext i32 %i to i64
  %6 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %5
  store i32 %i, ptr addrspace(3) %6, align 4
  %next = add nuw nsw i32 %i, 32
  %7 = icmp ult i32 %i, 96
  br i1 %7, label %loop, label %done

done:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %8 = add i32 %1, 96
  %9 = zext i32 %8 to i64
  %10 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %9
  %11 = load i32, ptr addrspace(3) %10, align 4
  %12 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %11, ptr addrspace(1) %12, align 4
  ret void
}
"#;

/// In simdgroup 0, threads below 4 (`t < 4`) store two 16-byte words each into the first 128
/// bytes of `@wide` (vector words `2t` and `2t | 1`); then every thread of the simdgroup stores
/// its own word at byte `128 + 4 lane` and again 128 bytes on, in the same barrier interval and
/// through other address shapes. Only the guard keeps the vector words below byte 128, so the
/// pairs are apart by the bytes each access may touch where it runs; and `2t | 1` sets a bit
/// `2t` has clear, so two threads' vector words never meet either. After a barrier thread `t`
/// adds word `t` (its group of eight's `100 + t / 8`) to word `32 + t` (`t`): `out[t] = 100 +
/// t / 8 + t`.
const GUARDED_TILE: &str = r#"
define void @guarded_tile(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %first = icmp eq i32 %sg, 0
  br i1 %first, label %work, label %done

work:
  %low = icmp ult i32 %1, 4
  br i1 %low, label %head, label %tile

head:
  %h0 = shl nuw nsw i32 %1, 1
  %h1 = or i32 %h0, 1
  %i0 = zext i32 %h0 to i64
  %i1 = zext i32 %h1 to i64
  %p0 = getelementptr inbounds <4 x i32>, ptr addrspace(3) @wide, i64 %i0
  %p1 = getelementptr inbounds <4 x i32>, ptr addrspace(3) @wide, i64 %i1
  %v = add i32 %1, 100
  %one = insertelement <4 x i32> poison, i32 %v, i64 0
  %all = shufflevector <4 x i32> %one, <4 x i32> poison, <4 x i32> zeroinitializer
  store <4 x i32> %all, ptr addrspace(3) %p0, align 4
  store <4 x i32> %all, ptr addrspace(3) %p1, align 4
  br label %tile

tile:
  %base = getelementptr inbounds i32, ptr addrspace(3) @wide, i64 32
  %lane = and i32 %1, 31
  %l = zext i32 %lane to i64
  %q = getelementptr inbounds i32, ptr addrspace(3) %base, i64 %l
  store i32 %lane, ptr addrspace(3) %q, align 4
  %r = getelementptr inbounds i32, ptr addrspace(3) %q, i64 32
  store i32 %lane, ptr addrspace(3) %r, align 4
  br label %done

done:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %4 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %3
  %5 = load i32, ptr addrspace(3) %4, align 4
  %6 = add nuw nsw i64 %3, 32
  %7 = getelementptr inbounds [128 x i32], ptr addrspace(3) @wide, i64 0, i64 %6
  %8 = load i32, ptr addrspace(3) %7, align 4
  %9 = add i32 %5, %8
  %10 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %9, ptr addrspace(1) %10, align 4
  ret void
}
"#;

/// A tree reduction with a barrier per step: under `h > t`, thread `t` adds word `t + h` into
/// word `t`. The words written lie below `h` and the words read at or above it, so no pair
/// within a step meets and nothing is inserted. `out[t] = 0 + 1 + ... + 31`.
const GUARD: &str = r#"
define void @guard(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %3
  store i32 %1, ptr addrspace(3) %4, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  br label %loop

loop:
  %s = phi i32 [ 32, %2 ], [ %h, %latch ]
  %h = lshr i32 %s, 1
  %5 = icmp ugt i32 %h, %1
  br i1 %5, label %arm, label %latch

arm:
  %6 = load i32, ptr addrspace(3) %4, align 4
  %7 = add i32 %h, %1
  %8 = zext i32 %7 to i64
  %9 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %8
  %10 = load i32, ptr addrspace(3) %9, align 4
  %11 = add i32 %6, %10
  store i32 %11, ptr addrspace(3) %4, align 4
  br label %latch

latch:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %12 = icmp ult i32 %s, 4
  br i1 %12, label %done, label %loop

done:
  %13 = load i32, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @tg, i64 0, i64 0), align 4
  %14 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %13, ptr addrspace(1) %14, align 4
  ret void
}
"#;

/// [`GUARD`] in signed arithmetic, as `int` indices compile: halving by `sdiv`, the test
/// `h > t` signed, and the words `t` and `t + h` (without signed wrap) sign-extended. The
/// thread index is not negative, so `t + h` is at least `h` and the words read lie at or above
/// it. `out[t] = 0 + 1 + ... + 31`.
const SIGNED_GUARD: &str = r#"
define void @signed_guard(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = sext i32 %1 to i64
  %4 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %3
  store i32 %1, ptr addrspace(3) %4, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  br label %loop

loop:
  %s = phi i32 [ 32, %2 ], [ %h, %latch ]
  %h = sdiv i32 %s, 2
  %5 = icmp sgt i32 %h, %1
  br i1 %5, label %arm, label %latch

arm:
  %6 = load i32, ptr addrspace(3) %4, align 4
  %7 = add nsw i32 %h, %1
  %8 = sext i32 %7 to i64
  %9 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %8
  %10 = load i32, ptr addrspace(3) %9, align 4
  %11 = add i32 %6, %10
  store i32 %11, ptr addrspace(3) %4, align 4
  br label %latch

latch:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %12 = icmp sgt i32 %s, 3
  br i1 %12, label %loop, label %done

done:
  %13 = load i32, ptr addrspace(3) getelementptr inbounds ([64 x i32], ptr addrspace(3) @tg, i64 0, i64 0), align 4
  %14 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %13, ptr addrspace(1) %14, align 4
  ret void
}
"#;

/// Each thread stores to its own word of `out`, reads it back and overwrites it, with no barrier:
/// no two threads touch one byte, so the device pass inserts nothing. `out[t] = t + 1`.
const DEVICE_OWN: &str = r#"
define void @device_own(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  store i32 %1, ptr addrspace(1) %4, align 4
  %5 = load i32, ptr addrspace(1) %4, align 4
  %6 = add i32 %5, 1
  store i32 %6, ptr addrspace(1) %4, align 4
  ret void
}
"#;

/// `arms` through device memory, the shape Apple's front end gives the M3 probe's `arm` kernel: the
/// odd lanes store to their own word of `out` in one arm of a branch, and the even lanes read their
/// odd neighbour's word in the other and keep it in another object (the probe's second buffer; here
/// `@tg`). Program order does not order the two arms, and lockstep does not either: the M3 ran this
/// branch's true arm first (every even lane read the word as it was before), so a barrier ordering
/// the store first would answer what Metal does not.
const DEVICE_ARMS: &str = r#"
define void @device_arms(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = zext i32 %1 to i64
  %4 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %3
  %5 = and i32 %1, 1
  %6 = icmp eq i32 %5, 0
  br i1 %6, label %even, label %odd

even:
  %7 = xor i32 %1, 1
  %8 = zext i32 %7 to i64
  %9 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %8
  %10 = load i32, ptr addrspace(1) %9, align 4
  %11 = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %3
  store i32 %10, ptr addrspace(3) %11, align 4
  br label %done

odd:
  %12 = mul i32 %1, 3
  store i32 %12, ptr addrspace(1) %4, align 4
  br label %done

done:
  ret void
}
"#;

/// A kernel that writes texel `(t, 0)` and then texel `(t ^ 1, 0)` of one texture: a texture is a
/// handle in the device address space, not a buffer word, so the device pass orders nothing
/// there.
const DEVICE_TEXTURE: &str = r#"
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

define void @device_texture(ptr addrspace(1) %tex, i32 %t) #0 {
  %c = insertelement <2 x i32> zeroinitializer, i32 %t, i64 0
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %c, <4 x float> zeroinitializer, i32 0, i32 2)
  %u = xor i32 %t, 1
  %d = insertelement <2 x i32> zeroinitializer, i32 %u, i64 0
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %d, <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, i32 0, i32 2)
  ret void
}

attributes #0 = { convergent mustprogress nounwind willreturn }

!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}

!0 = !{ptr @device_texture, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Thread 0 alone walks a chain through device memory, `out[k + 1] = out[k] + 1` for `k` in
/// `0..4`, behind `if (t == 0)`: one thread of a simdgroup at most runs the accesses, so no two
/// threads of one meet there, and the device pass inserts nothing. `out[t] = t` up to 4.
const DEVICE_LONE: &str = r#"
define void @device_lone(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %3 = icmp eq i32 %1, 0
  br i1 %3, label %first, label %done

first:
  br label %loop

loop:
  %k = phi i32 [ 0, %first ], [ %n, %loop ]
  %4 = zext i32 %k to i64
  %5 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %4
  %6 = load i32, ptr addrspace(1) %5, align 4
  %7 = add i32 %6, 1
  %n = add nuw i32 %k, 1
  %8 = zext i32 %n to i64
  %9 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %8
  store i32 %7, ptr addrspace(1) %9, align 4
  %10 = icmp ult i32 %n, 4
  br i1 %10, label %loop, label %done

done:
  ret void
}
"#;

/// A store loop over a word two threads of a simdgroup share: threads `2k` and `2k + 1` store
/// `4k + i` to word `k` in each of four iterations of a loop every thread runs alike, at one
/// address through the loop (`t >> 1`, which the analysis cannot tell apart between threads). Each
/// thread's last store is the last to its word whatever order the threads' iterations take, as
/// under lockstep, so the store against itself in a later iteration takes no barrier.
/// `out[k] = 4k + 3` for `k < 16`.
const DEVICE_SHARED_SLOT: &str = r#"
define void @device_shared_slot(ptr addrspace(1) %0, i32 %1, i32 %sg) #0 {
  %h = lshr i32 %1, 1
  %x = zext i32 %h to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %x
  %b = shl i32 %h, 2
  br label %loop

loop:
  %i = phi i32 [ 0, %2 ], [ %n, %loop ]
  %v = add i32 %b, %i
  store i32 %v, ptr addrspace(1) %p, align 4
  %n = add nuw i32 %i, 1
  %c = icmp ult i32 %n, 4
  br i1 %c, label %loop, label %done

done:
  ret void
}
"#;

/// The words of `out` after one workgroup of `threads` threads ran `m`, in both scheduling
/// orders (which must agree) at subgroup width `lanes`.
fn run_words(plan: &Plan, m: &TypedModule, threads: u32, lanes: SubgroupSize) -> Vec<u32> {
    run_shape(plan, m, [threads, 1, 1], lanes)
}

/// [`run_words`] for one workgroup of local size `local`.
fn run_shape(plan: &Plan, m: &TypedModule, local: [u32; 3], lanes: SubgroupSize) -> Vec<u32> {
    let threads = local.iter().product::<u32>();
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants(local));
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; threads as usize * 4],
        }],
        push: vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
        spec,
    };
    let res = super::identity_harness::bind(m, res, &Default::default());
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [1, 1, 1],
            subgroup: lanes,
            order,
            ..Config::default()
        };
        let out = run(m, &cfg, res.clone()).expect("run").buffers;
        outs.push(
            out[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<u32>>(),
        );
    }
    assert_eq!(outs[0], outs[1], "order independent");
    outs.swap_remove(0)
}

/// The census count of strategy `name` in `plan`.
fn uses(plan: &Plan, name: &str) -> u32 {
    plan.census().get(name).map_or(0, |&(n, _)| n)
}

/// Kernel `name` planned on `profile`, run at each width in `lanes` with `threads` threads, read
/// as lockstep reads (`expect`). Returns the plan.
fn check(
    name: &str,
    body: &str,
    profile_name: &str,
    threads: u32,
    lanes: &[SubgroupSize],
    expect: impl Fn(u32) -> u32,
) -> Option<Plan> {
    let bc = assemble(name, body)?;
    let p = profile(profile_name).expect("profile");
    let (plan, m) = typed_module(&bc, name, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
    let want: Vec<u32> = (0..threads).map(&expect).collect();
    for &w in lanes {
        assert_eq!(
            run_words(&plan, &m, threads, w),
            want,
            "{name} on {profile_name} at {w:?}"
        );
    }
    Some(plan)
}

const CHUNKED: [SubgroupSize; 3] = [SubgroupSize::W8, SubgroupSize::W16, SubgroupSize::W32];

#[test]
fn disjoint_accesses_take_no_barrier() {
    let disjoint = |t: u32| t + 1 + 7 + (t ^ 8);
    let offsets = |t: u32| t + 64 + 7;
    for (name, body, expect) in [
        ("disjoint", DISJOINT, &disjoint as &dyn Fn(u32) -> u32),
        ("offsets", OFFSETS, &offsets),
    ] {
        for profile_name in ["lavapipe", "moltenvk-m3"] {
            let Some(plan) = check(name, body, profile_name, 64, &CHUNKED, expect) else {
                return;
            };
            let census = plan.census();
            assert!(
                !census.keys().any(|k| k.starts_with("barrier.lockstep")),
                "{name} on {profile_name}: {census:?}"
            );
        }
    }
}

#[test]
fn bounded_rowed_strided_and_guarded_accesses_take_no_barrier() {
    let fields = |_: u32| 1u32 + 2 + 3;
    let rows = |t: u32| t + 3;
    let guard = |_: u32| (0..32u32).sum();
    let strided = |t: u32| t + 96;
    for (name, body, threads, expect) in [
        ("fields", FIELDS, 64, &fields as &dyn Fn(u32) -> u32),
        ("rows", ROWS, 32, &rows),
        ("strided", STRIDED, 32, &strided),
        ("guard", GUARD, 32, &guard),
        ("signed_guard", SIGNED_GUARD, 32, &guard),
    ] {
        for profile_name in ["lavapipe", "moltenvk-m3"] {
            let Some(plan) = check(name, body, profile_name, threads, &CHUNKED, expect) else {
                return;
            };
            let census = plan.census();
            assert!(
                !census.keys().any(|k| k.starts_with("barrier.lockstep")),
                "{name} on {profile_name}: {census:?}"
            );
        }
    }
}

/// A guarded store and the stores after it in its barrier interval, apart only by the bytes
/// the guard leaves the guarded one ([`GUARDED_TILE`]): no barrier, so no cross-lane class and
/// no pinned subgroup (the simdgroup index alone puts the kernel on the linear tier), on the
/// Iris profile (whose tangle barriers would pin 32 lanes) and on lavapipe (whose simdgroups
/// would be emulated).
#[test]
fn a_guarded_access_apart_by_its_bytes_takes_no_barrier() {
    let expect = |t: u32| 100 + t / 8 + t;
    for profile_name in ["intel-irisxe-rplp-anv", "lavapipe"] {
        let Some(plan) = check(
            "guarded_tile",
            GUARDED_TILE,
            profile_name,
            32,
            &CHUNKED,
            expect,
        ) else {
            return;
        };
        let census = plan.census();
        assert!(
            !census.keys().any(|k| k.starts_with("barrier.lockstep")),
            "{profile_name}: {census:?} {:?}",
            plan.simd
        );
        assert_eq!(
            plan.simd,
            (SimdClass::LaneArithmetic, Tier::Linear),
            "{profile_name}"
        );
    }
}

/// Each thread's own device word takes no barrier.
#[test]
fn a_threads_own_device_word_takes_no_barrier() {
    for profile_name in ["lavapipe", "moltenvk-m3", "runtime-floor"] {
        let Some(plan) = check("device_own", DEVICE_OWN, profile_name, 32, &CHUNKED, |t| {
            t + 1
        }) else {
            return;
        };
        for name in [
            "barrier.lockstep.threadgroup",
            "barrier.lockstep.simdgroup",
            "barrier.lockstep.emulated.simdgroup",
        ] {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
    }
}

/// The two arms of a branch take no device barrier between them: neither reaches the other, and
/// Metal's own answer is the arm order its GPU chose, not lockstep's program order.
#[test]
fn a_branchs_two_arms_take_no_device_barrier() {
    for profile_name in ["lavapipe", "moltenvk-m3", "runtime-floor"] {
        let Some(bc) = assemble("device_arms", DEVICE_ARMS) else {
            return;
        };
        let p = profile(profile_name).expect("profile");
        let (plan, _) = typed_module(&bc, "device_arms", &p)
            .unwrap_or_else(|e| panic!("device_arms on {profile_name}: {e}"));
        for name in [
            "barrier.lockstep.threadgroup",
            "barrier.lockstep.simdgroup",
            "barrier.lockstep.emulated.simdgroup",
        ] {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
    }
}

/// The lockstep census names of the inserted barriers.
const LOCKSTEP_NAMES: [&str; 4] = [
    "barrier.lockstep.threadgroup",
    "barrier.lockstep.threadgroup.rows",
    "barrier.lockstep.simdgroup",
    "barrier.lockstep.emulated.simdgroup",
];

/// Texture calls take no device barrier: their pointer is the texture's handle.
#[test]
fn texture_calls_take_no_device_barrier() {
    let text = format!("{HEADER}\n{DEVICE_TEXTURE}");
    let Some(bc) = assemble_text("device_texture", &text) else {
        return;
    };
    for profile_name in ["lavapipe", "moltenvk-m3", "nvidia-rtx5080-laptop"] {
        let p = profile(profile_name).expect("profile");
        let (plan, _) = typed_module(&bc, "device_texture", &p)
            .unwrap_or_else(|e| panic!("device_texture on {profile_name}: {e}"));
        for name in LOCKSTEP_NAMES {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
    }
}

/// The profiles the one-thread guard is checked on: emulated simdgroups (lavapipe's 8-lane
/// subgroups, the floor), the tangle barrier (the RTX 5080's maximal reconvergence), and MoltenVK's
/// 32-lane subgroups.
const LONE_PROFILES: [&str; 4] = [
    "lavapipe",
    "runtime-floor",
    "nvidia-rtx5080-laptop",
    "moltenvk-m3",
];

/// The lanes `profile_name`'s kernels run on here: 32 where its subgroups are 32 wide, else the
/// chunked widths.
fn lanes_of(profile_name: &str) -> &'static [SubgroupSize] {
    match profile_name {
        "nvidia-rtx5080-laptop" | "moltenvk-m3" => &[SubgroupSize::W32],
        _ => &CHUNKED,
    }
}

/// Accesses one thread of a simdgroup at most runs take no barrier: behind `if (t == 0)` thread 0
/// alone walks its chain, so the kernel keeps no simd class and the `NoSubgroup` tier, where a
/// simdgroup barrier would have raised its class (on the RTX 5080, a pinned 32-lane subgroup whose
/// dispatch of fewer threads is a partial simdgroup).
#[test]
fn accesses_one_thread_of_a_simdgroup_runs_take_no_barrier() {
    let chain = |t: u32| if t <= 4 { t } else { 0 };
    for profile_name in LONE_PROFILES {
        let Some(plan) = check(
            "device_lone",
            DEVICE_LONE,
            profile_name,
            32,
            lanes_of(profile_name),
            chain,
        ) else {
            return;
        };
        for name in LOCKSTEP_NAMES {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
        assert_eq!(plan.simd.1, Tier::NoSubgroup, "{profile_name}");
    }
}

/// The owned fixture `rfs_agx_yield`'s `agx_yield_lookback`, the runtime lanes' busy kernel:
/// its ticket, spin and publish run behind `if (lid == 0)` and use no simdgroup operation, so
/// it takes no lockstep barrier and the `NoSubgroup` tier on every profile here, and a dispatch
/// of one thread runs no emulated simdgroups (the first-use lane on the RTX 3080 saw it announce
/// `EmulatedSimdgroups` when a tangle barrier pinned it 32 lanes wide).
#[test]
fn the_busy_kernel_takes_no_lockstep_barrier() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/engine/rfs_agx_yield.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected rfs_agx_yield: {why}"),
    };
    for profile_name in LONE_PROFILES {
        let p = profile(profile_name).expect("profile");
        let (plan, _) = typed_module(&bc, "agx_yield_lookback", &p)
            .unwrap_or_else(|e| panic!("agx_yield_lookback on {profile_name}: {e}"));
        for name in LOCKSTEP_NAMES {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
        assert_eq!(plan.simd.1, Tier::NoSubgroup, "{profile_name}");
    }
}

/// A store loop at an address each thread keeps through the loop, run alike by every thread of the
/// simdgroup, takes no barrier between its iterations, even where two threads share the word:
/// every schedule leaves a thread's last store there, as lockstep does.
#[test]
fn a_store_loop_at_one_address_takes_no_barrier() {
    let last = |t: u32| if t < 16 { 4 * t + 3 } else { 0 };
    for profile_name in LONE_PROFILES {
        let Some(plan) = check(
            "device_shared_slot",
            DEVICE_SHARED_SLOT,
            profile_name,
            32,
            lanes_of(profile_name),
            last,
        ) else {
            return;
        };
        for name in LOCKSTEP_NAMES {
            assert_eq!(uses(&plan, name), 0, "{name} on {profile_name}");
        }
    }
}

/// Kernel `grow(device float *data [[buffer(0)]], device ulong *args [[buffer(1)]], device uint
/// *idx [[buffer(2)]], uint t [[thread_position_in_grid]])`, a module of its own: `steps` steps,
/// each a branch on one of `accs` live accumulators whose arm stores a device word and loads the
/// next (a lockstep pair in divergent flow, in no loop and behind no barrier), through a pointer
/// the arm loads from `args` where `pointers`, then every accumulator updated. Three blocks a
/// step, every one reaching every later one on barrier-free paths.
fn barrier_free_steps(steps: usize, accs: usize, pointers: bool) -> String {
    let hex = |x: f32| format!("0x{:016X}", f64::from(x).to_bits());
    let (half, quarter) = (hex(0.5), hex(0.25));
    let mut b = String::new();
    let mut line = |s: String| {
        b.push_str(&s);
        b.push('\n');
    };
    line("define void @grow(ptr addrspace(1) noundef %data, ptr addrspace(1) noundef %args, ptr addrspace(1) noundef %idx, i32 %t) {\nentry:".into());
    line("  %ip = getelementptr inbounds i32, ptr addrspace(1) %idx, i32 %t".into());
    line("  %si = load i32, ptr addrspace(1) %ip, align 4".into());
    line("  %s = zext i32 %si to i64".into());
    line("  %xp = getelementptr inbounds float, ptr addrspace(1) %data, i64 %s".into());
    line("  %x = load float, ptr addrspace(1) %xp, align 4".into());
    for k in 0..accs {
        let c = hex((k as f32 + 1.0) / accs as f32);
        line(format!("  %a{k}_0 = fmul float %x, {c}"));
    }
    line("  br label %step0".into());
    for j in 0..steps {
        let c = j % accs;
        line(format!(
            "step{j}:\n  %c{j} = fcmp ogt float %a{c}_{j}, {half}"
        ));
        line(format!(
            "  br i1 %c{j}, label %then{j}, label %join{j}\nthen{j}:"
        ));
        let base = if pointers {
            line(format!(
                "  %pp{j} = getelementptr inbounds i8, ptr addrspace(1) %args, i64 {}",
                8 * (j % 8)
            ));
            line(format!(
                "  %d{j} = load ptr addrspace(1), ptr addrspace(1) %pp{j}, align 8"
            ));
            format!("%d{j}")
        } else {
            "%data".to_owned()
        };
        let off = (j + 1) * 2 * 12288;
        line(format!("  %o{j} = add i64 %s, {off}"));
        line(format!(
            "  %q{j} = getelementptr inbounds float, ptr addrspace(1) {base}, i64 %o{j}"
        ));
        line(format!(
            "  store float %a{c}_{j}, ptr addrspace(1) %q{j}, align 4"
        ));
        line(format!("  %e{j} = add i64 %o{j}, 1"));
        line(format!(
            "  %r{j} = getelementptr inbounds float, ptr addrspace(1) {base}, i64 %e{j}"
        ));
        line(format!(
            "  %v{j} = load float, ptr addrspace(1) %r{j}, align 4"
        ));
        line(format!("  br label %join{j}\njoin{j}:"));
        line(format!(
            "  %w{j} = phi float [ %v{j}, %then{j} ], [ {quarter}, %step{j} ]"
        ));
        for k in 0..accs {
            let next = (k + 1) % accs;
            line(format!("  %m{k}_{j} = fmul float %a{k}_{j}, %w{j}"));
            line(format!("  %n{k}_{j} = fadd float %m{k}_{j}, %a{next}_{j}"));
            line(format!("  %a{k}_{} = fmul float %n{k}_{j}, {half}", j + 1));
        }
        line(format!("  br label %step{}", j + 1));
    }
    line(format!("step{steps}:"));
    let mut sum = format!("%a0_{steps}");
    for k in 1..accs {
        line(format!("  %z{k} = fadd float {sum}, %a{k}_{steps}"));
        sum = format!("%z{k}");
    }
    line("  %op = getelementptr inbounds float, ptr addrspace(1) %data, i64 %s".into());
    line(format!(
        "  store float {sum}, ptr addrspace(1) %op, align 4\n  ret void\n}}"
    ));
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

{b}
!air.kernel = !{{!2}}
!air.version = !{{!8}}
!air.language_version = !{{!9}}
!2 = !{{ptr @grow, !3, !4}}
!3 = !{{}}
!4 = !{{!5, !6, !7, !10}}
!5 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"data"}}
!6 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"args"}}
!7 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"idx"}}
!10 = !{{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!8 = !{{i32 2, i32 8, i32 0}}
!9 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// What compiling `grow` of [`barrier_free_steps`] for the RTX 5080 laptop profile spent under
/// the standard work and ledger caps: its work units and ledger peak, and whether it compiled.
/// `None` where `llvm-as` is missing. The meter has no deadline: these tests judge the work and
/// the ledger, which stand for the 20 s and 500 MiB ceilings, and the clock of a suite that runs
/// beside other jobs says nothing of the first (a loaded debug run took more than 20 s).
fn steps_cost(steps: usize, accs: usize, pointers: bool) -> Option<(u64, u64, Result<(), Error>)> {
    let bc = assemble_text("grow", &barrier_free_steps(steps, accs, pointers))?;
    let p = profile("nvidia-rtx5080-laptop").expect("profile");
    let mut m = Meter::new(&Budget::default());
    let compiled = compile_bitcode(
        &bc,
        EntryRef::Name("grow"),
        &FunctionConstantValues::defaults(),
        &p,
        &LowerInputs::new(),
        &mut m,
        SPIRV_WORDS,
    )
    .map(|_| ());
    Some((m.work(), m.ledger_peak(), compiled))
}

/// A long barrier-free kernel's lockstep tables grow with its blocks, not with their square: the
/// pair search keeps no block's reachable blocks beyond its walk. Four times the steps (and
/// blocks) takes at most five times the ledger peak; the search that kept every block's list took
/// sixteen times its share.
#[test]
fn a_long_barrier_free_kernel_s_ledger_grows_with_its_blocks() {
    let Some((_, short, compiled)) = steps_cost(256, 1, false) else {
        return;
    };
    compiled.expect("256 steps");
    let Some((_, long, compiled)) = steps_cost(1024, 1, false) else {
        return;
    };
    compiled.expect("1024 steps");
    eprintln!("BARRIER-FREE-STEPS: ledger peak {short} at 256 steps, {long} at 1024");
    assert!(
        long <= 5 * short,
        "the ledger peak grew {long} / {short} for four times the blocks"
    );
}

/// A long barrier-free kernel's lockstep work grows with its blocks, not with their square: a
/// pair whose barrier is already wanted is not tried, and a walk stops where every pair beyond it
/// has its barrier. Each written block of `grow` conflicts with every later one, so trying each
/// reached pair took about fourteen times the whole compilation's work for four times the steps,
/// and refused 4,096 steps past the work cap; the search takes at most six times.
#[test]
fn a_long_barrier_free_kernel_s_work_grows_with_its_blocks() {
    let Some((short, _, compiled)) = steps_cost(1024, 1, false) else {
        return;
    };
    compiled.expect("1024 steps");
    let Some((long, _, compiled)) = steps_cost(4096, 1, false) else {
        return;
    };
    compiled.expect("4096 steps inside the standard caps");
    eprintln!("BARRIER-FREE-STEPS: work {short} at 1024 steps, {long} at 4096");
    assert!(
        long <= 6 * short,
        "the work grew {long} / {short} for four times the blocks"
    );
}

/// The authored kernel of 4,096 steps through loaded pointers, 16 accumulators (about 258,000
/// instructions and 12,000 blocks), compiles inside the standard work and ledger caps, which
/// stand for the 20 s and 500 MiB ceilings. The search that tried every reached pair
/// refused it past the work cap, and the one before refused 2,048 steps past the ledger's bound.
///
/// Its work stands for its time: it takes 2.4 s in a release build on the slowest CPU measured,
/// where the cap stands for about 16 s (`pipeline::compile::weights`), so it counts at most a
/// fifth of the cap. Counted a whole unit a tick in every stage, it took 28% of the cap.
#[test]
fn the_authored_4096_step_kernel_compiles_inside_the_budget() {
    let Some((work, peak, compiled)) = steps_cost(4096, 16, true) else {
        return;
    };
    eprintln!("BARRIER-FREE-STEPS: 4096 steps: {work} work units, ledger peak {peak}");
    compiled.expect("4096 steps inside the standard caps");
    assert!(
        work.saturating_mul(5) <= crate::budget::WORK_UNITS,
        "{work} work units for 2.4 s of the slowest CPU's lowering"
    );
}
