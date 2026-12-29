//! `bool`s of the kernel's own that a loop carries (`spirv::carried_bools`).
//!
//! `two_flags_k` steps two of them each trip, each of both, and tells what they were before and
//! after: the form that Mesa's compiler for Intel GPUs reads wrong. `two_lanes_k` does the same
//! with vectors of them. Where the description says that the driver's compiler has the fault, no
//! variable holds a `bool` that a loop carries, and no two loads compare with the same number.
//! Either way the module passes `spirv-val` and gives the words the source computes on the CPU
//! interpreter. No GPU is used.

use std::collections::BTreeSet;

use super::engine_divergent_barriers::{both_ways, carried_bools, kernel, run_case, Case};
use crate::pipeline::testing::{compile, link_and_validate, typed_module};
use crate::spirv::ids::Value;
use crate::spirv::interp::SubgroupSize;
use crate::spirv::ir::{BinOp, Inst, TypedModule};

/// Profiles of every vendor, and the emulating ones.
const PROFILES: [&str; 6] = [
    "moltenvk-m3",
    "intel-irisxe-rplp-anv",
    "amd-780m-radv",
    "nvidia-rtx50-linux",
    "lavapipe",
    "runtime-floor",
];

/// `a = t & 1; b = t & 2; for (i = 0; i < min(limits[0], 9); i++) { x = 3x + (a ? 1 : 2); c = !a &&
/// b; b = a && b; a = !c; x = 3x + (b ? 1 : 2); } out[t] = x;`.
const TWO_FLAGS: &str = r#"entry:
  %n = load i32, ptr addrspace(1) %limits, align 4
  %few = icmp ult i32 %n, 9
  %m = select i1 %few, i32 %n, i32 9
  %t1 = and i32 %t, 1
  %a0 = icmp ne i32 %t1, 0
  %t2 = and i32 %t, 2
  %b0 = icmp ne i32 %t2, 0
  %tz = zext i32 %t to i64
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tz
  br label %header
header:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %x = phi i32 [ 0, %entry ], [ %x4, %body ]
  %a = phi i1 [ %a0, %entry ], [ %a1, %body ]
  %b = phi i1 [ %b0, %entry ], [ %b1, %body ]
  %more = icmp ult i32 %i, %m
  br i1 %more, label %body, label %done
body:
  %x1 = mul i32 %x, 3
  %before = select i1 %a, i32 1, i32 2
  %x2 = add i32 %x1, %before
  %na = xor i1 %a, true
  %c = and i1 %na, %b
  %b1 = and i1 %a, %b
  %a1 = xor i1 %c, true
  %x3 = mul i32 %x2, 3
  %after = select i1 %b1, i32 1, i32 2
  %x4 = add i32 %x3, %after
  %i1 = add i32 %i, 1
  br label %header
done:
  store i32 %x, ptr addrspace(1) %po, align 4
  ret void"#;

/// [`TWO_FLAGS`] of two pairs of flags, the second pair the first's of thread `t + 1`: `out[t]` is
/// the sum of both words.
const TWO_LANES: &str = r#"entry:
  %n = load i32, ptr addrspace(1) %limits, align 4
  %few = icmp ult i32 %n, 9
  %m = select i1 %few, i32 %n, i32 9
  %u = add i32 %t, 1
  %w0 = insertelement <2 x i32> undef, i32 %t, i32 0
  %w = insertelement <2 x i32> %w0, i32 %u, i32 1
  %w1 = and <2 x i32> %w, <i32 1, i32 1>
  %a0 = icmp ne <2 x i32> %w1, zeroinitializer
  %w2 = and <2 x i32> %w, <i32 2, i32 2>
  %b0 = icmp ne <2 x i32> %w2, zeroinitializer
  %tz = zext i32 %t to i64
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tz
  br label %header
header:
  %i = phi i32 [ 0, %entry ], [ %i1, %body ]
  %x = phi <2 x i32> [ zeroinitializer, %entry ], [ %x4, %body ]
  %a = phi <2 x i1> [ %a0, %entry ], [ %a1, %body ]
  %b = phi <2 x i1> [ %b0, %entry ], [ %b1, %body ]
  %more = icmp ult i32 %i, %m
  br i1 %more, label %body, label %done
body:
  %x1 = mul <2 x i32> %x, <i32 3, i32 3>
  %before = select <2 x i1> %a, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 2, i32 2>
  %x2 = add <2 x i32> %x1, %before
  %na = xor <2 x i1> %a, <i1 true, i1 true>
  %c = and <2 x i1> %na, %b
  %b1 = and <2 x i1> %a, %b
  %a1 = xor <2 x i1> %c, <i1 true, i1 true>
  %x3 = mul <2 x i32> %x2, <i32 3, i32 3>
  %after = select <2 x i1> %b1, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 2, i32 2>
  %x4 = add <2 x i32> %x3, %after
  %i1 = add i32 %i, 1
  br label %header
done:
  %y0 = extractelement <2 x i32> %x, i32 0
  %y1 = extractelement <2 x i32> %x, i32 1
  %y = add i32 %y0, %y1
  store i32 %y, ptr addrspace(1) %po, align 4
  ret void"#;

/// Thread `t`'s word of [`TWO_FLAGS`].
fn two_flags(n: u32, t: u32) -> u32 {
    let (mut a, mut b, mut x) = (t & 1 != 0, t & 2 != 0, 0u32);
    let digit = |flag: bool| if flag { 1 } else { 2 };
    for _ in 0..n.min(9) {
        x = x.wrapping_mul(3) + digit(a);
        let c = !a && b;
        b = a && b;
        a = !c;
        x = x.wrapping_mul(3) + digit(b);
    }
    x
}

/// The second operand of each comparison `>` of `m` whose first is a load.
fn compared(m: &TypedModule) -> Vec<Value> {
    let insts = || m.blocks().iter().flat_map(|b| b.insts.iter());
    let loads: BTreeSet<_> = insts()
        .filter(|node| matches!(node.inst, Inst::Load { .. }))
        .filter_map(|node| node.result)
        .collect();
    insts()
        .filter_map(|node| match node.inst {
            Inst::Binary {
                op: BinOp::UGreaterThan,
                a,
                b,
                ..
            } if loads.contains(&a) => Some(b),
            _ => None,
        })
        .collect()
}

#[test]
fn bools_a_loop_carries_are_numbers_where_the_compiler_misreads_them() {
    let kernels: [(&str, &str, fn(u32, u32) -> u32); 2] = [
        ("two_flags_k", TWO_FLAGS, two_flags),
        ("two_lanes_k", TWO_LANES, |n, t| {
            two_flags(n, t).wrapping_add(two_flags(n, t + 1))
        }),
    ];
    for (name, body, answer) in kernels {
        let bc = kernel(name, body);
        for stem in PROFILES {
            for (p, misread) in both_ways(stem).iter().zip([false, true]) {
                let what = format!("{stem} {name}, misread {misread}");
                let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(
                    carried_bools(&bc, name, p),
                    if misread { 0 } else { 2 },
                    "{what}"
                );
                let (plan, m) =
                    typed_module(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let numbers = compared(&m);
                let apart: BTreeSet<_> = numbers.iter().collect();
                assert_eq!(apart.len(), numbers.len(), "{what}: {numbers:?}");
                assert!(!misread || numbers.len() >= 2, "{what}: {numbers:?}");
                for limits in [[0, 0], [1, 0], [2, 0], [7, 0], [40, 0]] {
                    let c = Case { n: 32, limits };
                    let out = run_case(&plan, &m, c, SubgroupSize::W32);
                    for (t, got) in out.iter().enumerate() {
                        let right = answer(limits[0], t as u32);
                        assert_eq!(*got, right, "{what} {c:?} thread {t}");
                    }
                }
            }
        }
    }
}
