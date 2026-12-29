//! Loops that add up 64-bit numbers which count up themselves (`lower::arith::running`): on a device
//! whose description says that its driver takes none (`counter_sums_unusable`, NVIDIA's), each step
//! of such a sum is computed in two parts. On any other it is the device's 64-bit
//! addition, as a sum of numbers read from memory is on every device.
//!
//! Each `ks_` kernel of the owned fixture `shader_programs/counter_sums`, as the compiler leaves it
//! with its optimizations and without, passes L3 and runs on the CPU interpreter over the words a
//! model of it here gives; the conformance case `sums-of-a-counter-in-64-bits` compares them with
//! Metal's, and a runtime test makes each kernel's pipeline on the device.

use std::collections::BTreeMap;

use crate::device::{Device, DeviceProfile};
use crate::pipeline::testing::{
    compile, description, engine_dir, interp_buffer, le_words, link_and_validate, llvm_assemble,
    typed_module,
};
use crate::spirv::interp::{run, Config, Resources};

const PROFILES: [&str; 3] = ["nvidia-rtx5080-laptop", "lavapipe", "runtime-floor"];

const THREADS: usize = 8;

/// The words the kernels are given: counts from none to the most, below bits that are no part of
/// one.
const GIVEN: [u32; THREADS] = [
    0,
    1,
    0x3000_0002,
    0x9e37_0007,
    0x0001_0064,
    0x7fff_1235,
    0x0000_0bfe,
    0xffff_ffff,
];

/// The profile `stem`, and it with a driver that takes no 64-bit sum of a counter.
fn both(stem: &str) -> [DeviceProfile; 2] {
    let stated = description(stem).expect("description");
    assert!(!stated.counter_sums_unusable, "{stem}");
    let mut unusable = stated.clone();
    unusable.counter_sums_unusable = true;
    [stated, unusable].map(|d| Device::from_queries(d).expect("a device").profile().clone())
}

/// The words kernel `name` of `bc` writes on the profile `p`, and its module's.
fn answers(bc: &[u8], p: &DeviceProfile, name: &str) -> (Vec<u32>, Vec<u32>) {
    let a = compile(bc, name, p).unwrap_or_else(|e| panic!("{name}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{name}: L3: {e}"));
    let (plan, m) = typed_module(bc, name, p).expect("module");
    let given = GIVEN.iter().flat_map(|w| w.to_le_bytes()).collect();
    let res = Resources {
        buffers: vec![
            interp_buffer(0, given),
            interp_buffer(1, vec![0; 4 * THREADS]),
        ],
        push: super::identity_harness::push_block(&plan, super::identity_harness::no_region),
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([
            THREADS as u32,
            1,
            1,
        ])),
    };
    let res = super::identity_harness::bind(&m, res, &BTreeMap::new());
    let ran = run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (le_words(&ran.buffers[1]), a.module.words.clone())
}

/// What a kernel writes for thread `t`.
fn want(name: &str, t: usize) -> u32 {
    let word = |t: usize| u64::from(GIVEN[t & 7]);
    let n = word(t)
        & if name == "ks_counted" || name == "ks_nested" {
            0x3f
        } else {
            0x3ff
        };
    let part = |s: u64| (s >> 5) as u32;
    let sum = |f: &dyn Fn(u64) -> u64| (0..n).map(f).fold(0, u64::wrapping_add);
    match name {
        "ks_up" => part(sum(&|i| i)),
        "ks_started" => {
            let first = word(t) >> 28;
            part((word(t + 1) << 9) + (first..n).step_by(3).sum::<u64>())
        }
        "ks_squares" => part(sum(&|i| i * i)),
        "ks_signed" => part(sum(&|i| i * (i + 7)).wrapping_neg()),
        "ks_twice" => part(sum(&|i| (0..i).sum())),
        "ks_lanes" => {
            let down = part(sum(&|i| n - i));
            part(sum(&|i| i)).wrapping_mul(31).wrapping_add(down)
        }
        "ks_counted" => part(sum(&|i| n - i)),
        "ks_walked" => {
            let n = u64::from(GIVEN[t] & 7);
            let at = u64::from(GIVEN[t] >> 30) + n * n.saturating_sub(1) / 2;
            let byte = GIVEN[at as usize / 4].to_le_bytes()[at as usize % 4];
            at as u32 * 256 + u32::from(byte)
        }
        "ks_nested" => part(sum(&|i| (0..i).map(|j| i * j).sum())),
        _ => part(sum(&|i| word(i as usize))),
    }
}

/// The words of kernel `name` by its model.
fn model(name: &str) -> Vec<u32> {
    (0..THREADS).map(|t| want(name, t)).collect()
}

const KERNELS: [&str; 10] = [
    "ks_up",
    "ks_started",
    "ks_squares",
    "ks_signed",
    "ks_twice",
    "ks_lanes",
    "ks_counted",
    "ks_nested",
    "ks_loaded",
    "ks_walked",
];

/// Each of `kernels` in fixture `stem` gives its model's words on each profile, and its module is
/// another one where the driver takes no 64-bit sum of a counter, but for those of `plain`, whose
/// module is the same.
fn in_parts(stem: &str, kernels: &[&str], plain: &[&str]) {
    let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{stem}.ll")));
    for profile in PROFILES {
        let [usable, unusable] = both(profile);
        for name in kernels {
            let what = format!("{stem} {name} on {profile}");
            let (got, without) = answers(&bc, &usable, name);
            assert_eq!(got, model(name), "{what}");
            let (got, with) = answers(&bc, &unusable, name);
            assert_eq!(got, model(name), "{what}, in parts");
            assert_eq!(without == with, plain.contains(name), "{what}: the module");
        }
    }
}

/// Without the compiler's optimizations every loop is left. What `ks_loaded` adds is read from
/// memory, and what `ks_counted` adds is one number each turn. The sum of `ks_nested` is no phi but a
/// variable that stays in memory.
#[test]
fn a_sum_of_a_counter_is_in_parts_where_the_driver_takes_no_other() {
    in_parts("counter_sums_o0", &KERNELS, &["ks_counted", "ks_loaded"]);
}

/// The loops the compiler keeps with its optimizations.
#[test]
fn a_loop_the_optimizer_keeps_holds_its_sum_in_parts() {
    let kernels = ["ks_lanes", "ks_counted", "ks_loaded"];
    in_parts("counter_sums", &kernels, &["ks_loaded"]);
}

/// Two devices that differ in the driver's fault alone share no artifact: their profiles' fields are
/// one, and their fingerprints, which every key and every artifact holds, are not.
#[test]
fn a_device_whose_driver_takes_no_sum_of_a_counter_shares_no_artifact() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/counter_sums_o0.ll"));
    for stem in PROFILES {
        let [usable, unusable] = both(stem);
        assert_eq!(usable.fields(), unusable.fields(), "{stem}");
        assert_ne!(usable.fingerprint(), unusable.fingerprint(), "{stem}");
        let [a, b] = [&usable, &unusable].map(|p| compile(&bc, "ks_up", p).expect("a module"));
        assert_ne!(a.module.words, b.module.words, "{stem}");
        assert_eq!(
            [a.profile, b.profile],
            [&usable, &unusable].map(|p| p.fingerprint()),
            "{stem}"
        );
    }
}
