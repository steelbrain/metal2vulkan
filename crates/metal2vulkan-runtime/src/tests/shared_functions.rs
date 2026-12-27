//! Kernels whose few functions are called from many places, under a device cfg on every device of
//! the cfg's kind: `shader_programs/shared_functions`' kernels, which call down through one to four
//! functions of ten calls each to one they all end at. A body with every call's function copied into
//! it has from ten thousand to ten million instructions, ten times more for each function; past a
//! bound the translator keeps one body of a function instead, which its calls enter and return
//! from. Each answer is compared with the same functions run here. So are those of `calls_endless`'
//! functions, of which one may never return.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
use metal2vulkan::metal::DataType;
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

const THREADS: u32 = 256;

/// The words a thread stores, two of its eight left as they were.
const STORED: usize = 6;

type Words = [u32; 4];

/// The fixture's `MIX`, a macro: its second operand `b` reads the product.
fn mix(x: &mut u32, a: u32, b: impl Fn(u32) -> u32) {
    *x = (*x ^ a).wrapping_mul(0x0100_0193);
    *x ^= (*x >> 15).wrapping_add(b(*x));
}

fn mix4(x: &mut u32, a: u32, b: u32) {
    mix(x, a, |_| b);
    mix(x, a.wrapping_add(1), |x| x);
    mix(x, a ^ 5, |_| b.wrapping_add(7));
    mix(x, a.wrapping_mul(3), |x| b ^ x);
}

fn mix16(x: &mut u32, a: u32, b: u32) {
    mix4(x, a, b);
    mix4(x, a.wrapping_add(9), b);
    mix4(x, a, b.wrapping_add(11));
    mix4(x, a ^ 13, b ^ 17);
}

fn leaf(mut x: u32, words: &mut Words, n: u32) -> u32 {
    let at = |i: u32| (i & 3) as usize;
    if x & 7 == 3 {
        words[at(n)] = words[at(n)].wrapping_add(1);
        return x ^ 0x5bd1_e995;
    }
    for i in 0..n & 3 {
        words[at(i)] = (words[at(i)] ^ x).wrapping_mul(31);
        x = x.wrapping_add(words[at(i + 1)]);
    }
    mix16(&mut x, n, words[0]);
    mix16(&mut x, n.wrapping_add(1), words[1]);
    words[at(n)] = words[at(n)].wrapping_add(x);
    mix16(&mut x, n.wrapping_add(2), words[2]);
    mix16(&mut x, n.wrapping_add(3), words[3]);
    x
}

/// The function `levels` above [`leaf`].
fn call(levels: u32, mut x: u32, words: &mut Words, n: u32) -> u32 {
    let Some(levels) = levels.checked_sub(1) else {
        return leaf(x, words, n);
    };
    let below = |x: u32, words: &mut Words, n: u32| call(levels, x, words, n);
    let mut own = [x, n, x ^ n, x.wrapping_add(n)];
    let mut live = x.wrapping_mul(3).wrapping_add(n);
    match (x >> 3) & 7 {
        0 => x = below(x.wrapping_add(1), words, n).wrapping_mul(5),
        1 => {
            x = below(x, &mut own, n.wrapping_add(1));
            x ^= own[(n & 3) as usize];
        }
        2 => {
            for i in 0..(n & 1) + 1 {
                let answer = below(x.wrapping_add(i), &mut own, n.wrapping_add(i));
                x = x.wrapping_add(answer ^ live);
                live = (live << 5).wrapping_add(x);
            }
        }
        3 => return below(x ^ live, words, n).wrapping_add(live),
        4 => {
            x = below(x, &mut own, n);
            x = below(x | 1, words, live & 3).wrapping_sub(own[1]);
        }
        5 if live & 4 != 0 => {
            x = below(live, words, 2);
            words[2] ^= x;
        }
        5 => {
            x = below(live.wrapping_add(2), &mut own, 3);
            own[3] = own[3].wrapping_sub(x);
        }
        6 => x = below(x.wrapping_mul(9), &mut own, x & 3).wrapping_add(live >> 3),
        _ => live ^= below(live.wrapping_mul(7), words, n ^ 1) >> 1,
    }
    words[(n.wrapping_add(1) & 3) as usize] ^= own[0].wrapping_add(own[3]);
    x ^ live
}

/// What thread `id` of the kernel that calls down through `levels` functions stores for `given`.
fn answer(levels: u32, id: u32, given: u32) -> [u32; STORED] {
    let mut words = [id, 1, 2, 3];
    let (mut x, mut sum) = (given, given);
    for i in 0..6 {
        x = call(levels, x.wrapping_add(i), &mut words, i);
        sum = sum.wrapping_add(x ^ words[(i & 3) as usize]);
    }
    if sum & 1 == 1 {
        sum ^= call(levels, sum, &mut words, 1);
    } else {
        x = call(levels, sum >> 1, &mut words, 2);
        words[0] = words[0].wrapping_add(x);
    }
    [x, sum, words[0], words[1], words[2], words[3]]
}

#[test]
fn a_kernel_of_functions_called_from_many_places_answers_as_its_calls() {
    let fixture = fixtures_dir().join("shader_programs/shared_functions.ll");
    let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
    let given: Vec<u32> = (0..THREADS)
        .map(|id| id.wrapping_mul(0x9e37_79b9))
        .collect();
    each_device(|name, _, device| {
        let input = words_buffer(&device, &given);
        for (levels, entry) in [
            (1, "sf_one_level"),
            (2, "sf_two_levels"),
            (3, "sf_three_levels"),
            (4, "sf_four_levels"),
        ] {
            let what = format!("{name}: {entry}");
            let function = library.function(entry).expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let output = words_buffer(&device, &[0xDDDD_DDDD; THREADS as usize * 8]);
            dispatched(&what, &device, &state, |encoder| {
                encoder.set_buffer(Some(&input), 0, 0)?;
                encoder.set_buffer(Some(&output), 0, 1)?;
                encoder.dispatch_threads([THREADS, 1, 1], [32, 1, 1])
            });
            for ((id, &given), held) in (0..).zip(&given).zip(words(&output).chunks(8)) {
                let mut want = [0xDDDD_DDDD; 8];
                want[..STORED].copy_from_slice(&answer(levels, id, given));
                assert_eq!(held, want, "{what}: thread {id}");
            }
        }
        println!("{name}: 4 kernels of functions called from many places");
    });
}

/// What `rung<levels>` of `shader_programs/calls_endless` returns for `x`.
fn rung(levels: u32, mut x: u32) -> u32 {
    if levels == 0 {
        x ^= x << 13;
        x ^= x >> 17;
        return x ^ (x << 5);
    }
    let first = rung(levels - 1, x.wrapping_mul(3).wrapping_add(levels));
    first ^ rung(levels - 1, first.wrapping_add(0x9e37))
}

/// The functions of `ce_rung` may each call one that a function constant leaves without an end, and
/// go on after it. No thread does: the call lies behind the comparison of a word with 0xffffffff.
/// No recorded case holds this: a loop without an end is undefined in C++, so what Metal's compiler
/// makes of the comparison before it is no answer to hold.
#[test]
fn a_kernel_whose_functions_may_call_one_without_an_end_answers_as_its_calls() {
    let fixture = fixtures_dir().join("shader_programs/calls_endless.ll");
    let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
    let given = [1, 2, 3, 40, 500, 6_000, 70_000, 800_000];
    let want = given.map(|x| rung(14, x));
    each_device(|name, _, device| {
        for endless in [false, true] {
            let what = format!("{name}: endless {endless}");
            let mut function = FunctionDescriptor::new(library.function("ce_rung").unwrap());
            let value = FunctionConstantValue::new(DataType::Bool, [u8::from(endless)]);
            function.constants = FunctionConstantValues::defaults().with_index(0, value);
            function.specialized = true;
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let output = words_buffer(&device, &given);
            let (most, bell) = (
                words_buffer(&device, &[u32::MAX]),
                words_buffer(&device, &[0]),
            );
            dispatched(&what, &device, &state, |encoder| {
                encoder.set_buffer(Some(&output), 0, 0)?;
                encoder.set_buffer(Some(&most), 0, 1)?;
                encoder.set_buffer(Some(&bell), 0, 2)?;
                encoder.dispatch_threads([8, 1, 1], [8, 1, 1])
            });
            assert_eq!(words(&output), want, "{what}");
            assert_eq!(words(&bell), [0], "{what}");
        }
        println!("{name}: 2 kernels whose functions may call one without an end");
    });
}
