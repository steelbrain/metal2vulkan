//! Buffer pointers made of numbers, `(device Node *)~0ul`: the end of a list, or a place that holds
//! nothing. Each is the 64-bit address the number is, so it is compared, chosen, passed on and
//! stored as one (`canon::addresses`).
//!
//! The owned fixture `shader_programs/end_marks` builds lists that end at one, tells a node from
//! null and two marks, reads a mark's bits back, and keeps marks in thread memory and in a
//! structure. Each `em_` kernel passes L3 and runs on the CPU interpreter on each profile, over the
//! words a model of it here gives, which the conformance case `pointers-made-of-numbers` compares
//! with Metal's. A module in AIR's text holds the forms unoptimized code leaves: a mark that enters
//! a PHI, one an element past another, and one each instruction names anew.

use std::collections::BTreeMap;

use crate::pipeline::testing::{
    compile, engine_dir, interp_buffer, kernel_meta, le_words, link_and_validate, llvm_assemble,
    llvm_assemble_text, profile, typed_module, HEADER,
};
use crate::spirv::interp::{run, Config, Order, Resources, SubgroupSize};

/// Device addresses alone (`moltenvk-m3`, `runtime-floor`) and with bound buffers (`lavapipe`).
const PROFILES: [&str; 3] = ["moltenvk-m3", "lavapipe", "runtime-floor"];

const THREADS: usize = 8;

/// The words the kernels are given, one of which leaves its thread's list empty.
fn given() -> Vec<u32> {
    let mut given: Vec<u32> = (0..32u32)
        .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
        .collect();
    given[6] &= !15;
    given
}

/// Kernel `name` over `given` and 32 nodes of 16 bytes on every profile, in both orders of the
/// threads: `out`'s words, one a thread.
fn answers(bc: &[u8], name: &str, given: &[u32]) -> Vec<(String, Vec<u32>)> {
    let mut all = Vec::new();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let a = compile(bc, name, &p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        let (plan, m) = typed_module(bc, name, &p).expect("module");
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let res = Resources {
            buffers: vec![
                interp_buffer(0, vec![0; 4 * THREADS]),
                interp_buffer(1, bytes(given)),
                interp_buffer(2, vec![0; 16 * 4 * THREADS]),
            ],
            push: super::identity_harness::push_block(&plan, super::identity_harness::no_region),
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([
                THREADS as u32,
                1,
                1,
            ])),
        };
        let res = super::identity_harness::bind(&m, res, &BTreeMap::new());
        for order in [Order::Forward, Order::Reverse] {
            let cfg = Config {
                subgroup: SubgroupSize::W32,
                order,
                ..Config::default()
            };
            let ran = run(&m, &cfg, res.clone());
            let ran = ran.unwrap_or_else(|e| panic!("{stem} {name}: {e:?}"));
            all.push((format!("{stem} {order:?}"), le_words(&ran.buffers[0])));
        }
    }
    all
}

/// `sum` with `word` behind it.
fn add(sum: u32, word: u32) -> u32 {
    sum.wrapping_mul(31).wrapping_add(word)
}

fn walked(w: u32, _: &[u32], _: u32) -> u32 {
    (0..=w & 3).fold(0, |sum, i| add(sum, w.wrapping_add(i)))
}

fn pushed(w: u32, _: &[u32], _: u32) -> u32 {
    let own = (0..4u32).rev().filter(|i| w >> i & 1 != 0);
    own.fold(if w & 15 == 0 { 5 } else { 9 }, |sum, i| add(sum, w ^ i))
}

fn kinds(w: u32, _: &[u32], _: u32) -> u32 {
    (0..4u32).fold(0, |sum, i| {
        let kind = w >> (2 * i) & 3;
        let node = w.wrapping_add(3 * (i ^ 1));
        add(sum, if kind == 3 { node } else { kind + 1 })
    })
}

fn bits(w: u32, _: &[u32], _: u32) -> u32 {
    let mark: u64 = match w & 3 {
        1 | 3 => !0,
        2 => 1,
        _ => 0x0123_4567_89ab_cdef,
    };
    let words = add(mark as u32, (mark >> 32) as u32);
    // The kernel asks for the order of the first and the last mark alone.
    let before = if mark == !0 { 3 } else { 0 };
    add(words, ((mark >> 20) as u32).wrapping_add(before))
}

fn listed(w: u32, given: &[u32], t: u32) -> u32 {
    let mut places = [Some(1), None, Some(4), None];
    places[(w >> 2 & 3) as usize] = Some(t);
    match places[(w & 3) as usize] {
        Some(at) => given[(at + (w >> 4 & 1 ^ 1)) as usize].wrapping_add(1),
        None => 7,
    }
}

fn viewed(w: u32, given: &[u32], t: u32) -> u32 {
    let count = 1 + (w & 7) / 2;
    match w & 1 {
        0 => 100 + t,
        _ => given[count as usize].wrapping_add(count),
    }
}

/// A kernel's words, of the thread's own word, those given and its number.
type Model = fn(u32, &[u32], u32) -> u32;

#[test]
fn a_mark_is_the_address_its_number_is() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/end_marks.ll"));
    let models: [(&str, Model); 6] = [
        ("em_walked", walked),
        ("em_pushed", pushed),
        ("em_kinds", kinds),
        ("em_bits", bits),
        ("em_listed", listed),
        ("em_viewed", viewed),
    ];
    let given = given();
    for (name, model) in models {
        let want: Vec<u32> = (0..THREADS as u32)
            .map(|t| model(given[t as usize], &given, t))
            .collect();
        for (at, got) in answers(&bc, name, &given) {
            assert_eq!(got, want, "{name} on {at}");
        }
    }
}

/// `if (w & 1) p = in; else p = mark;`, whose PHI names the mark; the mark an element on is another
/// number, and each `icmp` names its own.
#[test]
fn marks_enter_phis_and_are_counted_from() {
    let body = "\
define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %t) {
entry:
  %tid = zext i32 %t to i64
  %a = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %tid
  %w = load i32, ptr addrspace(1) %a, align 4
  %odd = and i32 %w, 1
  %one = icmp ne i32 %odd, 0
  br i1 %one, label %own, label %all
own:
  br label %all
all:
  %p = phi ptr addrspace(1) [ %1, %own ], [ inttoptr (i64 -8 to ptr addrspace(1)), %entry ]
  %q = getelementptr i32, ptr addrspace(1) %p, i64 1
  %end = icmp eq ptr addrspace(1) %q, getelementptr (i32, ptr addrspace(1) inttoptr (i64 -8 to ptr addrspace(1)), i64 1)
  br i1 %end, label %none, label %read
read:
  %v = load i32, ptr addrspace(1) %q, align 4
  br label %done
none:
  %last = ptrtoint ptr addrspace(1) %q to i64
  %low = trunc i64 %last to i32
  br label %done
done:
  %r = phi i32 [ %v, %read ], [ %low, %none ]
  %o = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %tid
  store i32 %r, ptr addrspace(1) %o, align 4
  ret void
}
";
    let meta = kernel_meta("k", 2);
    let bc = llvm_assemble_text(&format!("{HEADER}\n{body}\n{meta}"));
    let given = given();
    let want: Vec<u32> = (0..THREADS)
        .map(|t| {
            if given[t] & 1 != 0 {
                given[1]
            } else {
                0xffff_fffc
            }
        })
        .collect();
    assert!(want.contains(&given[1]) && want.contains(&0xffff_fffc));
    for (at, got) in answers(&bc, "k", &given) {
        assert_eq!(got, want, "{at}");
    }
}
