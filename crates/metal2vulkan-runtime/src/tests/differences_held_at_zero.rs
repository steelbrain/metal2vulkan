//! Unsigned differences held at 0 between a condition and its reader, under a device cfg on every
//! device of the cfg's kind: the kernel of `shader_programs/differences_held_at_zero`, built with
//! and without optimization, chooses and branches by a condition it worked out before each
//! difference, and each answer is compared with the number worked out here.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The threads, and the words each writes.
const THREADS: usize = 64;
const WORDS: usize = 10;

/// Each thread's operands and the two numbers of its conditions: sixteen pairs, the first larger,
/// the second and neither, beside each way the conditions come out.
fn given() -> Vec<u32> {
    let pairs: [[u32; 2]; 16] = [
        [0, 0],
        [7, 3],
        [3, 7],
        [99, 100],
        [100, 99],
        [0x1_0005, 6],
        [5, 0x1_0006],
        [0x8000_0000, 0x7FFF_FFFF],
        [0x7FFF_FFFF, 0x8000_0000],
        [u32::MAX, 0],
        [0, u32::MAX],
        [u32::MAX, 1],
        [1, u32::MAX],
        [0xFFFF, 0xFFFE],
        [0x1_FFFE, 0xFFFF],
        [0x9E37_79B9, 0x3C6E_F372],
    ];
    let numbers = [[3, 0], [9, 5], [6, 7], [4, 2]];
    (0..THREADS)
        .flat_map(|i| {
            let ([a, b], [x, y]) = (pairs[i % 16], numbers[(i + i / 16) % 4]);
            [a, b, x, y]
        })
        .collect()
}

/// What a thread writes for its four numbers, `more` the third number of the thread its last one
/// names.
fn told([a, b, x, y]: [u32; 4], more: u32) -> [u32; WORDS] {
    let (c, e) = (x == 3 || y == 5, x > 4 && y > 4);
    let pick = |by: bool, one: u32, other: u32| if by { one } else { other };
    let (over, under) = (a.saturating_sub(b), b.saturating_sub(a));
    let shorts = u32::from((a as u16).saturating_sub(b as u16));
    let turned = (0..(y & 3) + 1).fold(x, |r, _| r.wrapping_mul(5).wrapping_add(under));
    [
        pick(c, over, y),
        pick(e, over, x),
        pick(c, shorts, y),
        pick(e, shorts, x),
        pick(c, over.wrapping_add(under.wrapping_mul(3)), y),
        pick(c, turned, x),
        pick(e, under, y),
        pick(c, a.saturating_sub(100), x),
        over,
        pick(e, over, pick(a >= b, more, x)),
    ]
}

#[test]
fn a_condition_holds_across_a_difference_held_at_zero() {
    let programs = fixtures_dir().join("shader_programs");
    let libraries = ["differences_held_at_zero", "differences_held_at_zero_o0"].map(|name| {
        let air = llvm_assemble(&programs.join(format!("{name}.ll")));
        (name, Library::from_air(&air).expect("the library"))
    });
    let given = given();
    let want: Vec<[u32; WORDS]> = (given.as_chunks::<4>().0.iter())
        .map(|&own| told(own, given[4 * (own[3] as usize & 3) + 2]))
        .collect();
    each_device(|name, _, device| {
        for (of, library) in &libraries {
            let function = library.function("differences").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {of}: {error}"));
            let input = words_buffer(&device, &given);
            let output = words_buffer(&device, &[0xDDDD_DDDD; THREADS * WORDS]);
            dispatched(name, &device, &state, |encoder| {
                encoder.set_buffer(Some(&input), 0, 0)?;
                encoder.set_buffer(Some(&output), 0, 1)?;
                encoder.dispatch_threads([THREADS as u32, 1, 1], [32, 1, 1])
            });
            let held = words(&output);
            for (i, (held, want)) in held.chunks(WORDS).zip(&want).enumerate() {
                let given = &given[4 * i..4 * i + 4];
                assert_eq!(held, want, "{name}: {of}: thread {i}, {given:x?}");
            }
        }
        println!("{name}: {WORDS} words of {THREADS} threads, twice");
    });
}
