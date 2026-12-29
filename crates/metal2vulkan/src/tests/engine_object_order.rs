//! Pointers into threadgroup arrays and program-scope constants, ordered and compared, where the
//! compiler makes the comparison, or the choice made by it, a constant of the module.
//!
//! The canonical entry works each such constant out in its first block (`canon::addresses`), so it
//! answers as the comparison of the same pointers does where only the run knows them. Within one
//! array the order is that of the bytes. Two arrays never hold one address; Metal does not define
//! which comes first, and here one order holds of them all.
//!
//! Each `oo_` kernel of the owned fixture `shader_programs/object_order` passes L3 and runs on the
//! CPU interpreter on each profile, over the words a model of it here gives, whichever array comes
//! first; the conformance case `objects-in-order` compares them with Metal's.

use std::collections::BTreeMap;

use crate::pipeline::testing::{
    compile, engine_dir, interp_buffer, le_words, link_and_validate, llvm_assemble, profile,
    typed_module,
};
use crate::spirv::interp::{run, Config, Order, Resources, SubgroupSize};
use crate::spirv::testing::refuses_threadgroup_memory;

const PROFILES: [&str; 3] = ["moltenvk-m3", "lavapipe", "runtime-floor"];

const THREADS: usize = 8;

const LOW: [u32; 4] = [3, 5, 7, 11];
const HIGH: [u32; 4] = [130, 170, 190, 230];
const MORE: [u32; 4] = [1009, 1013, 1019, 1021];

/// The words the kernels are given.
fn given() -> Vec<u32> {
    (0..8u32)
        .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
        .collect()
}

/// Kernel `name` over [`given`] on every profile that takes threadgroup memory, in both orders of
/// the threads: `out`'s words, one a thread.
fn answers(bc: &[u8], name: &str) -> Vec<(String, Vec<u32>)> {
    let mut all = Vec::new();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let a = match compile(bc, name, &p) {
            Err(e) if refuses_threadgroup_memory(&e, &p) => continue,
            a => a.unwrap_or_else(|e| panic!("{stem} {name}: {e}")),
        };
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        let (plan, m) = typed_module(bc, name, &p).expect("module");
        let words = given().iter().flat_map(|w| w.to_le_bytes()).collect();
        let res = Resources {
            buffers: vec![
                interp_buffer(0, vec![0; 4 * THREADS]),
                interp_buffer(1, words),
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
    assert!(!all.is_empty(), "{name}: no profile took it");
    all
}

/// The place `at` of one of two arrays, its first or not (`one`), compared with places of both, as
/// `oo_places` (`marks` 3, 4, 2, 2) and `oo_rows` compare it: the six answers in one number.
fn compared(one: bool, at: u32, [same, below, from, past]: [u32; 4]) -> u32 {
    let found = [
        one && at == same,
        !one && at == same,
        at < below,
        if one { at >= from } else { at > past },
        true,
        true,
    ];
    found.iter().fold(0, |sum, &f| sum * 2 + u32::from(f))
}

/// What a kernel writes for thread `t`.
fn want(name: &str, t: usize) -> u32 {
    let given = given();
    let w = given[t];
    let row = (w & 3) as usize;
    let both = |a: u32, b: u32| a.wrapping_add(b).wrapping_mul(32);
    let one = w & 1 != 0;
    match name {
        "oo_groups" => {
            let next = given[(t + 1) & 7];
            both(next, next ^ 0x5555_5555)
        }
        "oo_tables" => both(LOW[row], HIGH[row]),
        "oo_places" => {
            let at = w >> 1 & 7;
            let read = given[at as usize].wrapping_add(u32::from(!one));
            compared(one, at, [3, 4, 2, 2]) * 65536 + (read & 0xffff)
        }
        "oo_rows" => {
            let at = w >> 1 & 3;
            let read = if one { LOW } else { HIGH }[at as usize];
            compared(one, at, [1, 2, 1, 1]) * 65536 + read
        }
        _ => LOW[row] + HIGH[row] + MORE[row] + 100_000,
    }
}

#[test]
fn objects_keep_one_order_and_never_share_an_address() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/object_order.ll"));
    for name in [
        "oo_groups",
        "oo_tables",
        "oo_places",
        "oo_rows",
        "oo_sorted",
    ] {
        let want: Vec<u32> = (0..THREADS).map(|t| want(name, t)).collect();
        for (at, got) in answers(&bc, name) {
            assert_eq!(got, want, "{name} on {at}");
        }
    }
}
