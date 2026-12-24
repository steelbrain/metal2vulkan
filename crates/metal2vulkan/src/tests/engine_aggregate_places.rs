//! A pointer member of an aggregate that is a global's address.
//!
//! A program that passes references to its program-scope constants in a struct by value
//! (`struct Features { constant int &mode; constant int &blend; }`, each chosen by a function
//! constant) leaves an insertion chain whose pointer members are such addresses once the constants
//! are set. An extraction of one is the place it names (`lower::arith::aggregate`): an offset into
//! the global, into the constant blob where several can reach it, or into the threadgroup arena.
//! One kernel of our own per structure, in LLVM text below, each reading element `raw[0]` through
//! the extracted pointer:
//!
//! - `k_one`: two members, each the address of a constant global of its own;
//! - `k_place`: a member at the global's third element (a constant `getelementptr`);
//! - `k_phi`: a member-wise phi that joins two globals' addresses, chosen by `raw[1]`;
//! - `k_phi_same`: one that joins the same global's address with itself;
//! - `k_phi_buffer`: one that joins a global's address, in a constant aggregate, with a buffer's;
//! - `k_threadgroup`: a member that is a threadgroup global's address, written then read.
//!
//! They translate on the tested profiles and run on the CPU interpreter.

use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{compile_kept, llvm_assemble_text, profile};
use crate::spirv::interp::{run, Buffer, Config, Resources};

const KERNELS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@a = internal addrspace(2) constant [4 x float] [float 1.0, float 2.0, float 3.0, float 4.0], align 4
@b = internal addrspace(2) constant [4 x float] [float 10.0, float 20.0, float 30.0, float 40.0], align 4
@t = internal addrspace(3) global [4 x float] undef, align 4

%refs = type { ptr addrspace(2), ptr addrspace(2) }

define void @k_one(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
  %i = load i32, ptr addrspace(2) %raw, align 4
  %r0 = insertvalue %refs poison, ptr addrspace(2) @a, 0
  %r = insertvalue %refs %r0, ptr addrspace(2) @b, 1
  %p = extractvalue %refs %r, 0
  %q = extractvalue %refs %r, 1
  %pi = getelementptr float, ptr addrspace(2) %p, i32 %i
  %qi = getelementptr float, ptr addrspace(2) %q, i32 %i
  %x = load float, ptr addrspace(2) %pi, align 4
  %y = load float, ptr addrspace(2) %qi, align 4
  %s = fadd float %x, %y
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

define void @k_place(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
  %i = load i32, ptr addrspace(2) %raw, align 4
  %r = insertvalue { ptr addrspace(2), i32 } poison, ptr addrspace(2) getelementptr inbounds ([4 x float], ptr addrspace(2) @a, i64 0, i64 2), 0
  %p = extractvalue { ptr addrspace(2), i32 } %r, 0
  %pi = getelementptr float, ptr addrspace(2) %p, i32 %i
  %s = load float, ptr addrspace(2) %pi, align 4
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

define void @k_phi(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
entry:
  %i = load i32, ptr addrspace(2) %raw, align 4
  %c = getelementptr i32, ptr addrspace(2) %raw, i64 1
  %n = load i32, ptr addrspace(2) %c, align 4
  %odd = trunc i32 %n to i1
  %ra = insertvalue { ptr addrspace(2), i32 } poison, ptr addrspace(2) @a, 0
  br i1 %odd, label %other, label %join
other:
  %rb = insertvalue { ptr addrspace(2), i32 } poison, ptr addrspace(2) @b, 0
  br label %join
join:
  %m = phi { ptr addrspace(2), i32 } [ %ra, %entry ], [ %rb, %other ]
  %p = extractvalue { ptr addrspace(2), i32 } %m, 0
  %pi = getelementptr float, ptr addrspace(2) %p, i32 %i
  %s = load float, ptr addrspace(2) %pi, align 4
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

define void @k_phi_same(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
entry:
  %i = load i32, ptr addrspace(2) %raw, align 4
  %c = getelementptr i32, ptr addrspace(2) %raw, i64 1
  %n = load i32, ptr addrspace(2) %c, align 4
  %odd = trunc i32 %n to i1
  %ra0 = insertvalue { ptr addrspace(2), float } poison, ptr addrspace(2) @a, 0
  %ra = insertvalue { ptr addrspace(2), float } %ra0, float 100.0, 1
  br i1 %odd, label %other, label %join
other:
  %rb0 = insertvalue { ptr addrspace(2), float } poison, ptr addrspace(2) @a, 0
  %rb = insertvalue { ptr addrspace(2), float } %rb0, float 200.0, 1
  br label %join
join:
  %m = phi { ptr addrspace(2), float } [ %ra, %entry ], [ %rb, %other ]
  %p = extractvalue { ptr addrspace(2), float } %m, 0
  %f = extractvalue { ptr addrspace(2), float } %m, 1
  %pi = getelementptr float, ptr addrspace(2) %p, i32 %i
  %x = load float, ptr addrspace(2) %pi, align 4
  %s = fadd float %x, %f
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

define void @k_phi_buffer(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
entry:
  %i = load i32, ptr addrspace(2) %raw, align 4
  %c = getelementptr i32, ptr addrspace(2) %raw, i64 1
  %n = load i32, ptr addrspace(2) %c, align 4
  %odd = trunc i32 %n to i1
  %ra0 = insertvalue { ptr addrspace(2), float } poison, ptr addrspace(2) %raw, 0
  %ra = insertvalue { ptr addrspace(2), float } %ra0, float 100.0, 1
  br i1 %odd, label %other, label %join
other:
  br label %join
join:
  %m = phi { ptr addrspace(2), float } [ %ra, %entry ], [ { ptr addrspace(2) @b, float 200.0 }, %other ]
  %p = extractvalue { ptr addrspace(2), float } %m, 0
  %f = extractvalue { ptr addrspace(2), float } %m, 1
  %pi = getelementptr float, ptr addrspace(2) %p, i32 %i
  %x = load float, ptr addrspace(2) %pi, align 4
  %s = fadd float %x, %f
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

define void @k_threadgroup(ptr addrspace(2) %raw, ptr addrspace(1) %out) {
  %i = load i32, ptr addrspace(2) %raw, align 4
  %r = insertvalue { ptr addrspace(3), i32 } poison, ptr addrspace(3) @t, 0
  %p = extractvalue { ptr addrspace(3), i32 } %r, 0
  %pi = getelementptr float, ptr addrspace(3) %p, i32 %i
  store float 7.0, ptr addrspace(3) %pi, align 4
  %ti = getelementptr [4 x float], ptr addrspace(3) @t, i64 0, i32 %i
  %s = load float, ptr addrspace(3) %ti, align 4
  store float %s, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0, !1, !2, !3, !4, !5}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @k_one, !6, !9}
!1 = !{ptr @k_place, !6, !9}
!2 = !{ptr @k_phi, !6, !9}
!3 = !{ptr @k_phi_same, !6, !9}
!4 = !{ptr @k_phi_buffer, !6, !9}
!5 = !{ptr @k_threadgroup, !6, !9}
!6 = !{}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{!10, !11}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!11 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
"#;

fn buffer(index: u32, bytes: Vec<u8>) -> Buffer {
    Buffer {
        slot: Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        }),
        address: None,
        bytes,
    }
}

/// An extraction, a member-wise phi or a constant aggregate whose pointer member is a global's
/// address reads the global there, on each profile and for either way of the phi's branch.
#[test]
fn a_global_s_address_in_an_aggregate_is_read_through() {
    let bitcode = llvm_assemble_text(KERNELS);
    // `raw`: the element read, the branch taken, and two floats, the third element 50.
    let cases = [
        ("k_one", 2, [33.0f32, 33.0]),
        ("k_place", 1, [4.0, 4.0]),
        ("k_phi", 2, [3.0, 30.0]),
        ("k_phi_same", 2, [103.0, 203.0]),
        ("k_phi_buffer", 2, [150.0, 230.0]),
        ("k_threadgroup", 3, [7.0, 7.0]),
    ];
    let mut failed = Vec::new();
    for stem in ["moltenvk-m3", "lavapipe", "runtime-floor"] {
        let profile = profile(stem).expect("profile");
        for (entry, element, want) in cases {
            let module = match compile_kept(&bitcode, entry, &profile) {
                Ok((_, _, module)) => module,
                Err(e) => {
                    failed.push(format!("{entry} on {stem}: {e}"));
                    continue;
                }
            };
            for (odd, want) in (0u32..).zip(want) {
                let words = [element, odd, 50.0f32.to_bits(), 60.0f32.to_bits()];
                let raw = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let res = Resources {
                    buffers: vec![buffer(0, raw), buffer(1, vec![0; 4])],
                    push: vec![0; 128],
                    spec: Default::default(),
                };
                let res = super::identity_harness::bind(&module, res, &Default::default());
                let cfg = Config {
                    workgroups: [1, 1, 1],
                    ..Config::default()
                };
                let got = run(&module, &cfg, res).map(|out| out.buffers[1].clone());
                if got.as_deref().ok() != Some(&want.to_le_bytes()[..]) {
                    failed.push(format!("{entry} on {stem}, {odd}: {got:?}, want {want}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
