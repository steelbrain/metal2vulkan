//! 64-bit shifts of words widened from 32 and 16 bits and of a constant 1, under a device cfg on
//! every device of the cfg's kind: `shader_programs/shifts_of_widened_words`' kernel shifts by
//! amounts with bits set above the low six, which the shader masks away or the Metal Shading
//! Language does, and each answer is compared with the number worked out here.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The threads, and the 64-bit words each writes.
const THREADS: usize = 64;
const WORDS: usize = 7;

/// Each thread's word and amount: sixteen amounts beside four sets of higher bits.
fn given() -> Vec<u32> {
    let low = [0, 1, 7, 16, 31, 32, 33, 34, 40, 47, 48, 50, 56, 61, 62, 63];
    let high = [0, 0x8000_0000, 0xFFFF_FFC0, 0x40];
    let words = [1, u32::MAX, 0x8000_0001, 0x9E37_79B9];
    (0..THREADS)
        .flat_map(|i| [words[(i + i / 16) % 4], low[i % 16] | high[i / 16]])
        .collect()
}

/// What a thread writes for the word `x` and the amount `k`.
fn told(x: u32, k: u32) -> [u64; WORDS] {
    let (n, wide) = (k & 63, u64::from(x));
    let field = (u64::MAX >> (64 - 9.min(64 - n))) << n;
    let base = u64::from(k).wrapping_mul(0x1_0000_0001);
    [
        wide << n,
        (i64::from(x as i32) << n) as u64,
        u64::from(x as u16) << n,
        wide << n,
        1 << n,
        wide.rotate_left(n),
        (base & !field) | ((wide << n) & field),
    ]
}

#[test]
fn a_widened_word_shifts_by_the_low_six_bits_of_its_amount() {
    let fixture = fixtures_dir().join("shader_programs/shifts_of_widened_words.ll");
    let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
    let given = given();
    let want: Vec<[u64; WORDS]> = given.chunks(2).map(|g| told(g[0], g[1])).collect();
    each_device(|name, _, device| {
        let function = library.function("shifts").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let input = words_buffer(&device, &given);
        let output = words_buffer(&device, &[0xDDDD_DDDD; THREADS * WORDS * 2]);
        dispatched(name, &device, &state, |encoder| {
            encoder.set_buffer(Some(&input), 0, 0)?;
            encoder.set_buffer(Some(&output), 0, 1)?;
            encoder.dispatch_threads([THREADS as u32, 1, 1], [32, 1, 1])
        });
        let held = words(&output);
        for (i, (held, want)) in held.chunks(WORDS * 2).zip(&want).enumerate() {
            let held: Vec<u64> = (held.chunks(2))
                .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
                .collect();
            let (x, k) = (given[2 * i], given[2 * i + 1]);
            assert_eq!(held, want, "{name}: thread {i}, {x:#x} by {k:#x}");
        }
        println!("{name}: {WORDS} shifts of {THREADS} widened words");
    });
}
