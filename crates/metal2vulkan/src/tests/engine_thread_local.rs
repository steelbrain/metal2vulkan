//! A thread-local global of the thread address space: each thread has its own object, which
//! starts at the global's initializer in every dispatch and which the functions the thread calls
//! reach, as Metal runs it (an Apple M3 Max, Metal toolchain 32023.922, macOS 27: a kernel that
//! reads the global, stores `3t + 1`, crosses a threadgroup barrier and reads it again through a
//! helper function read the initializer first and its own `3t + 1` second, in all 128 threads, in
//! each of two dispatches of one pipeline). The translator gives it a `Private` variable with its
//! initializer.

use std::collections::BTreeMap;

use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{llvm_assemble, typed_module, AssembleError, Scratch};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources, SubgroupSize};
use crate::spirv::testing::committed_profiles;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// The threads of the one threadgroup the tests dispatch.
const THREADS: u32 = 64;

/// The kernel: thread `t` (its index in the one threadgroup, which is its position in the grid)
/// reads the thread-local global `@g` (initializer `init`) into `out[2t]`,
/// stores `3t + 1` in it, crosses a threadgroup barrier, and reads it again through the helper
/// `@readg` into `out[2t + 1]`.
fn kernel(init: u32) -> String {
    format!(
        "{HEADER}@g = internal thread_local unnamed_addr global i32 {init}, align 4\n\n\
         define void @k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, i32 noundef %1) {{\n\
         entry:\n\
         \x20 %first = load volatile i32, ptr @g, align 4\n\
         \x20 %t2 = shl i32 %1, 1\n\
         \x20 %i0 = zext i32 %t2 to i64\n\
         \x20 %p0 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %i0\n\
         \x20 store i32 %first, ptr addrspace(1) %p0, align 4\n\
         \x20 %v = mul i32 %1, 3\n\
         \x20 %v1 = add i32 %v, 1\n\
         \x20 store volatile i32 %v1, ptr @g, align 4\n\
         \x20 call void @air.wg.barrier(i32 2, i32 1)\n\
         \x20 %again = call i32 @readg()\n\
         \x20 %t3 = or i32 %t2, 1\n\
         \x20 %i1 = zext i32 %t3 to i64\n\
         \x20 %p1 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %i1\n\
         \x20 store i32 %again, ptr addrspace(1) %p1, align 4\n\
         \x20 ret void\n\
         }}\n\n\
         define internal i32 @readg() #1 {{\n\
         \x20 %r = load volatile i32, ptr @g, align 4\n\
         \x20 ret i32 %r\n\
         }}\n\n\
         declare void @air.wg.barrier(i32, i32) #0\n\n\
         attributes #0 = {{ convergent nounwind }}\n\
         attributes #1 = {{ noinline nounwind }}\n\n\
         !air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @k, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
         !13 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"tid\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// `text` assembled from a scratch file, or `None` (a skip) without `llvm-as`.
fn assemble(tag: &str, text: &str) -> Option<Vec<u8>> {
    let scratch = Scratch::new(&format!("m2v-engine-thread-local-{tag}"));
    let path = scratch.path().join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    match llvm_assemble(&path) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {tag}: {why}\n{text}"),
    }
}

/// The words the kernel leaves in its buffer, from one threadgroup of [`THREADS`] threads on
/// `profile`, the same in either order the interpreter runs the threads in.
fn dispatch(bc: &[u8], profile: &crate::device::DeviceProfile) -> Vec<u32> {
    let (plan, m) = typed_module(bc, "k", profile).expect("plan");
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([THREADS, 1, 1]));
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        assert!(matches!(f.loc, PushLoc::Push { .. }), "{f:?}");
        assert!(
            matches!(f.field, PushField::SlotBindOffset(_)),
            "unexpected push field {f:?}"
        );
    }
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0xab; THREADS as usize * 8],
        }],
        push,
        spec,
    };
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [1, 1, 1],
            subgroup: SubgroupSize::W32,
            order,
            ..Config::default()
        };
        let out = run(&m, &cfg, res.clone()).expect("run");
        outs.push(
            out.buffers[0]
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

/// Metal's answer (the module docs): each thread reads the initializer, then its own `3t + 1`,
/// in each of two dispatches, for an initializer of 0 and of 7, on every committed profile.
#[test]
fn a_thread_local_global_is_each_thread_s_own_from_its_initializer() {
    for init in [0u32, 7] {
        let Some(bc) = assemble(&format!("init-{init}"), &kernel(init)) else {
            return;
        };
        let want: Vec<u32> = (0..THREADS).flat_map(|t| [init, 3 * t + 1]).collect();
        for (name, profile) in committed_profiles().expect("profiles") {
            for dispatch_number in 1..=2 {
                assert_eq!(
                    dispatch(&bc, &profile),
                    want,
                    "{name}, initializer {init}, dispatch {dispatch_number}"
                );
            }
        }
    }
}
