//! Products whose upper bound a driver's compiler takes too low (`spirv::bounds`): on a device whose
//! description says so (`integer_bounds_misread`, Mesa's Intel and Radeon drivers from 26.2.0 to
//! 26.2.6 and at 26.3.0), a product by a constant is computed in a form without one, to the same
//! bits, where the wrong bound decides something wrongly; on any other a module is as it was. The
//! kernels of 8 and 16-bit numbers are the same in both: a module computes those in 32 bits, where no
//! product of two wraps and no shift is misread.
//!
//! Each `ib_` kernel of the owned fixture `shader_programs/integer_bounds`, as the compiler leaves it
//! with its optimizations and without, passes L3 and runs on the CPU interpreter, and gives the same
//! words in both forms. The conformance case `integers-held-by-their-bounds` compares them with
//! Metal's.

use std::collections::BTreeMap;

use crate::device::{Device, DeviceProfile};
use crate::pipeline::testing::{
    compile, count_op, description, engine_dir, interp_buffer, le_words, link_and_validate,
    llvm_assemble, typed_module,
};
use crate::spirv::interp::{run, Config, Resources};
use crate::spv::Op;

const PROFILES: [&str; 3] = ["intel-irisxe-rplp-anv", "amd-780m-radv", "runtime-floor"];

const THREADS: usize = 32;

const KERNELS: [&str; 15] = [
    "ib_golden",
    "ib_golden_even",
    "ib_prime",
    "ib_congruent",
    "ib_mixed",
    "ib_rounds",
    "ib_carried",
    "ib_table",
    "ib_twice",
    "ib_long",
    "ib_lanes",
    "ib_short_products",
    "ib_shorts",
    "ib_chars",
    "ib_short_lanes",
];

/// The kernels whose module is one and the same: `ib_prime`, for the largest multiple of its constant
/// is `0xFF01_916D` and decides nothing its readers ask wrongly, and those of 8 and 16-bit numbers.
const SAME: [&str; 5] = [
    "ib_prime",
    "ib_short_products",
    "ib_shorts",
    "ib_chars",
    "ib_short_lanes",
];

/// The profile `stem`, and it with a driver that takes such bounds too low.
fn both(stem: &str) -> [DeviceProfile; 2] {
    let stated = description(stem).expect("description");
    assert!(!stated.integer_bounds_misread, "{stem}");
    let mut misread = stated.clone();
    misread.integer_bounds_misread = true;
    [stated, misread].map(|d| Device::from_queries(d).expect("a device").profile().clone())
}

/// Word `at` of the input.
fn word(at: u32) -> u32 {
    let word = at.wrapping_mul(0x9e37_79b9).wrapping_add(0x0123_4567);
    let word = (word ^ word >> 15).wrapping_mul(0x85eb_ca6b);
    word ^ word >> 13
}

/// The words kernel `name` of `bc` writes on the profile `p`, and its module's.
fn answers(bc: &[u8], p: &DeviceProfile, name: &str) -> (Vec<u32>, Vec<u32>) {
    let a = compile(bc, name, p).unwrap_or_else(|e| panic!("{name}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{name}: L3: {e}"));
    let (plan, m) = typed_module(bc, name, p).expect("module");
    let given = (0..64).flat_map(|at| word(at).to_le_bytes()).collect();
    let res = Resources {
        buffers: vec![
            interp_buffer(0, vec![0; 16 * THREADS]),
            interp_buffer(1, given),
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
    (le_words(&ran.buffers[0]), a.module.words.clone())
}

/// Each kernel of `stem` gives the same words in both forms, and its module is another one where the
/// driver has the fault, but for [`SAME`].
fn alike(stem: &str) {
    let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{stem}.ll")));
    for profile in PROFILES {
        let [right, misread] = both(profile);
        let mut alike = Vec::new();
        for name in KERNELS {
            let what = format!("{stem} {name} on {profile}");
            let (want, without) = answers(&bc, &right, name);
            let (got, with) = answers(&bc, &misread, name);
            assert_eq!(got, want, "{what}");
            assert!(want.iter().any(|&w| w != 0), "{what}: no word");
            // The form alone complements a number.
            assert_eq!(count_op(&without, Op::Not), 0, "{what} without the fault");
            if without == with {
                alike.push(name);
            } else {
                assert_ne!(count_op(&with, Op::Not), 0, "{what}");
            }
        }
        assert_eq!(alike, SAME, "{stem} on {profile}: modules as they were");
    }
}

#[test]
fn an_optimized_kernel_gives_the_same_words_without_bounds() {
    alike("integer_bounds");
}

#[test]
fn a_kernel_without_optimization_gives_the_same_words_without_bounds() {
    alike("integer_bounds_o0");
}

/// Two devices that differ in the driver's fault alone share no artifact.
#[test]
fn a_device_whose_driver_misreads_bounds_shares_no_artifact() {
    for stem in PROFILES {
        let [right, misread] = both(stem);
        assert_eq!(right.fields(), misread.fields(), "{stem}");
        assert_ne!(right.fingerprint(), misread.fingerprint(), "{stem}");
    }
}
