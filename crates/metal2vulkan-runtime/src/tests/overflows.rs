//! Integer sums, differences and products with whether each overflowed, under a device cfg on every
//! device of the cfg's kind: `shader_programs/integers_that_overflow`'s kernels take each pair of
//! eight edges of `i8`, `i16`, `i32` and `i64`, signed and unsigned, and each answer is compared with
//! the exact number, worked out here in 128 bits. The 64-bit products have no recording of Metal's:
//! its compiler for the GPU ends on them.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The threads, one a pair of edges, and the words each writes.
const THREADS: usize = 64;
const WORDS: usize = 8;

/// The kernels: each one's name, its type's bits and whether that is signed.
const KERNELS: [(&str, u32, bool); 10] = [
    ("io_char", 8, true),
    ("io_uchar", 8, false),
    ("io_short", 16, true),
    ("io_ushort", 16, false),
    ("io_int", 32, true),
    ("io_uint", 32, false),
    ("io_long", 64, true),
    ("io_ulong", 64, false),
    ("io_long_sums", 64, true),
    ("io_ulong_sums", 64, false),
];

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
    // A product of two 64-bit words can pass 127 bits; no such one fits its type.
    for (k, exact) in [Some(a + b), Some(a - b), a.checked_mul(b)]
        .into_iter()
        .enumerate()
    {
        let wrapped = read(exact.unwrap_or(a.wrapping_mul(b)) as u64, bits, signed);
        out[2 * k] = wrapped as u32;
        out[2 * k + 1] = (wrapped >> 32) as u32;
        out[6] |= u32::from(exact != Some(wrapped)) << k;
    }
    out[7] = i as u32;
    out
}

#[test]
fn arithmetic_with_its_overflow_answers_the_exact_numbers() {
    let fixture = fixtures_dir().join("shader_programs/integers_that_overflow.ll");
    let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
    each_device(|name, _, device| {
        for (entry, bits, signed) in KERNELS {
            let what = format!("{name}: {entry}");
            let function = library.function(entry).expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let output = words_buffer(&device, &[0xDDDD_DDDD; THREADS * WORDS]);
            dispatched(&what, &device, &state, |encoder| {
                encoder.set_buffer(Some(&output), 0, 0)?;
                encoder.dispatch_threads([THREADS as u32, 1, 1], [32, 1, 1])
            });
            // These two leave the product's overflow out.
            let asked = if entry.ends_with("_sums") { 3 } else { 7 };
            for (i, held) in words(&output).chunks(WORDS).enumerate() {
                let mut want = told(i, bits, signed);
                want[6] &= asked;
                assert_eq!(held, want, "{what}: thread {i}");
            }
        }
        println!("{name}: 10 kernels of arithmetic that overflows");
    });
}
