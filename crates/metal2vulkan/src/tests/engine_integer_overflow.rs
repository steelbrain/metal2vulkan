//! Arithmetic that says whether it overflowed: `llvm.{s,u}{add,sub,mul}.with.overflow`, which
//! Metal's compiler makes of `__builtin_*_overflow` and of a test whether a product's high half is
//! 0.
//!
//! The owned fixture `shader_programs/integers_that_overflow` takes each pair of eight edges of
//! `i8`, `i16`, `i32` and `i64`, signed and unsigned. It translates on every committed profile, and
//! runs on the CPU interpreter against the exact answers in 128 bits. `llvm-as` assembles; no GPU is
//! used.

use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, moltenvk, typed_module,
};
use crate::spirv::testing::committed_profiles;

use super::engine_integer_median3::run_kernel;

/// The threads, and the words each writes.
const THREADS: usize = 64;
const WORDS: usize = 8;

/// The kernels of one width: its name, its bits and whether it is signed.
const WIDTHS: [(&str, u32, bool); 8] = [
    ("io_char", 8, true),
    ("io_uchar", 8, false),
    ("io_short", 16, true),
    ("io_ushort", 16, false),
    ("io_int", 32, true),
    ("io_uint", 32, false),
    ("io_long", 64, true),
    ("io_ulong", 64, false),
];

fn bitcode() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("../shader_programs/integers_that_overflow.ll"))
}

/// The number the low `bits` of `x` are.
fn read(x: u64, bits: u32, signed: bool) -> i128 {
    let up = x << (64 - bits);
    match signed {
        true => i128::from((up as i64) >> (64 - bits)),
        false => i128::from(up >> (64 - bits)),
    }
}

/// Edge `k` of a type of `bits` bits, as the fixture's `edge`.
fn edge(k: usize, bits: u32, signed: bool) -> i128 {
    let top = 1u64 << (bits - 1);
    let all = [0, 1, u64::MAX, top, top - 1, top - 2, 3, 1 << (bits / 2)];
    read(all[k], bits, signed)
}

/// What thread `i` of the kernel of that width writes.
fn told(i: usize, bits: u32, signed: bool) -> [u32; WORDS] {
    let (a, b) = (edge(i & 7, bits, signed), edge(i >> 3, bits, signed));
    let mut out = [0; WORDS];
    for (k, exact) in [a + b, a - b, a * b].into_iter().enumerate() {
        let wrapped = read(exact as u64, bits, signed);
        out[2 * k] = wrapped as u32;
        out[2 * k + 1] = (wrapped >> 32) as u32;
        out[6] |= u32::from(wrapped != exact) << k;
    }
    out[7] = i as u32;
    out
}

#[test]
fn arithmetic_with_its_overflow_translates_everywhere() {
    let bc = bitcode();
    for (stem, p) in committed_profiles().expect("profiles") {
        for name in
            (WIDTHS.iter().map(|w| w.0)).chain(["io_long_sums", "io_ulong_sums", "io_tests"])
        {
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e:?}"));
            assert_eq!(a.precision, [], "{name} on {stem}");
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name} on {stem}: {e}"));
        }
    }
}

#[test]
fn arithmetic_with_its_overflow_answers_the_exact_one_s() {
    let (bc, p) = (bitcode(), moltenvk());
    for (name, bits, signed) in WIDTHS {
        let (plan, m) = typed_module(&bc, name, &p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let blank = vec![0xAB; THREADS * WORDS * 4];
        let out = run_kernel(name, &plan, &m, THREADS as u32, &[blank]);
        for (i, words) in out[0].as_chunks::<{ 4 * WORDS }>().0.iter().enumerate() {
            let mut got = [0; WORDS];
            for (got, word) in got.iter_mut().zip(words.as_chunks::<4>().0) {
                *got = u32::from_le_bytes(*word);
            }
            assert_eq!(got, told(i, bits, signed), "{name}: thread {i}");
        }
    }
}
