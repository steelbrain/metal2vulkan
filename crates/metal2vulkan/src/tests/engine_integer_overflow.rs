//! Arithmetic that says whether it overflowed: `llvm.{s,u}{add,sub,mul}.with.overflow`, which
//! Metal's compiler makes of `__builtin_*_overflow` and of a test whether a product's high half is
//! 0.
//!
//! The owned fixture `shader_programs/integers_that_overflow` takes each pair of eight edges of
//! `i8`, `i16`, `i32` and `i64`, signed and unsigned. It translates here on every committed profile;
//! the runtime's test `overflows` compares its answers with the exact ones on a device. `llvm-as`
//! assembles; no GPU is used.

use crate::pipeline::testing::{compile, engine_dir, link_and_validate, llvm_assemble};
use crate::spirv::testing::committed_profiles;

/// The fixture's kernels.
const KERNELS: [&str; 11] = [
    "io_char",
    "io_uchar",
    "io_short",
    "io_ushort",
    "io_int",
    "io_uint",
    "io_long",
    "io_ulong",
    "io_long_sums",
    "io_ulong_sums",
    "io_tests",
];

fn bitcode() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("../shader_programs/integers_that_overflow.ll"))
}

#[test]
fn arithmetic_with_its_overflow_translates_everywhere() {
    let bc = bitcode();
    for (stem, p) in committed_profiles().expect("profiles") {
        for name in KERNELS {
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e:?}"));
            assert_eq!(a.precision, [], "{name} on {stem}");
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e}"));
        }
    }
}
