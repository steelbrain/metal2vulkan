//! The widest-pin rule's integer kernels on the GPU the cfg selects: the owned shuffle kernels of
//! `engine/wps_shuffles`, each run through the runtime under the validation layer, give the CPU's
//! answer exactly. Whether the rule fires for a kernel on this device is read from the module the
//! translator compiles for the opened device's queried description (its strategy census), and
//! printed. A small kernel whose only exchanges are matrix products, which the rule emulates
//! whatever its size, gives its exact products alike. They time nothing.

use super::engine_compute::case;
use super::*;
use crate::candidate::engine::{ComputeOutput, ComputeRun};
use crate::check::admission::ExecutorError;
use metal2vulkan::bind::Dispatch;
use metal2vulkan_devtools::{engine_dir, llvm_assemble};

/// The strategy census name of a kernel the rule emulates (`lower::simd`'s `WIDEST_PIN`).
const WIDEST_PIN: &str = "simd.emulated.widest-pin";

/// The integer kernels over the rule's bounds: `wps_uint_k{K}_s{S}`, `K` live accumulators over `S`
/// steps.
const KERNELS: [(u32, u32); 4] = [(32, 64), (48, 16), (40, 32), (24, 32)];

/// The grid's threads, in threadgroups of [`GROUP`]: whole simdgroups of 32, so thread `t` is lane
/// `t % 32` of its simdgroup.
const THREADS: u32 = 1024;
const GROUP: u32 = 64;

/// Input word `i`: a multiplicative hash of `i`.
fn input(words: u32) -> Vec<u32> {
    (0..words)
        .map(|i| (i ^ 0x5bd1_e995).wrapping_mul(0x9e37_79b9).rotate_left(13))
        .collect()
}

/// What `wps_uint_k{k}_s{s}` writes for `input`, as the MSL states it: each step adds lane
/// `lane ^ (1 << (step % 5))`'s accumulator `step % k` to accumulator `(step + 1) % k`, then sets
/// each accumulator `i` in turn to `a[i] * 2654435761 + (a[(i + 1) % k] >> 3)`.
fn expected(k: u32, s: u32, input: &[u32]) -> Vec<u32> {
    let k = k as usize;
    let mut a: Vec<Vec<u32>> = input.chunks(k).map(<[u32]>::to_vec).collect();
    for step in 0..s as usize {
        let (p, q, mask) = (step % k, (step + 1) % k, 1usize << (step % 5));
        let shuffled: Vec<u32> = (0..a.len())
            .map(|t| a[(t & !31) | ((t & 31) ^ mask)][p])
            .collect();
        for (t, value) in shuffled.into_iter().enumerate() {
            a[t][q] = a[t][q].wrapping_add(value);
        }
        for thread in &mut a {
            for i in 0..k {
                thread[i] = thread[i]
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(thread[(i + 1) % k] >> 3);
            }
        }
    }
    a.concat()
}

/// Run `entry` over `input` through the runtime.
fn run(entry: &str, bitcode: &[u8], input: &[u32]) -> Result<ComputeRun, ExecutorError> {
    let bytes: Vec<u8> = input.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut kernel = case(
        entry,
        bytes.clone(),
        Dispatch::Threads {
            threads: [THREADS, 1, 1],
            threads_per_group: [GROUP, 1, 1],
        },
    );
    kernel.buffers.insert(1, vec![0; bytes.len()]);
    kernel.output = ComputeOutput::Buffer {
        binding: 1,
        offset: 0,
        length: bytes.len() as u64,
    };
    super::engine_compute::run_through_runtime(&kernel, bitcode)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// Whether the translator lowers `entry` of `bitcode` in the rule's emulated form for the opened
/// device's queried description.
fn fires(entry: &str, bitcode: &[u8]) -> bool {
    use metal2vulkan::library::Library;
    use metal2vulkan::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
    let opened = platform::opened_worker_device(crate::gpu::TEST_DEVICE).unwrap();
    let function = Library::from_air(bitcode)
        .and_then(|library| library.function(entry))
        .unwrap();
    let descriptor =
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
    let compiled = opened
        .device()
        .compile_compute_pipeline(&descriptor, &metal2vulkan::Budget::standard())
        .unwrap();
    compiled.stage.strategies.entries.contains_key(WIDEST_PIN)
}

#[test]
fn the_widest_pin_rule_s_integer_kernels_give_their_exact_answers_through_the_runtime() {
    let bitcode = llvm_assemble(&engine_dir().join("wps_shuffles.ll")).unwrap();
    for (k, s) in KERNELS {
        let entry = format!("wps_uint_k{k}_s{s}");
        let input = input(THREADS * k);
        let answer = expected(k, s, &input);
        eprintln!(
            "{entry}: the widest-pin rule fires on this device: {}",
            fires(&entry, &bitcode)
        );
        let ran = run(&entry, &bitcode, &input).unwrap();
        assert!(
            words(&ran.output) == answer,
            "{entry}: the runtime's output"
        );
    }
}

/// The 8x8 product `a * b + c` of the small integers at 0, 64 and 128 of `input`.
fn product(input: &[u8]) -> Vec<f32> {
    let at = |matrix: usize, r: usize, c: usize| f32::from(input[64 * matrix + 8 * r + c]);
    (0..64)
        .map(|i| {
            let (r, c) = (i / 8, i % 8);
            at(2, r, c) + (0..8).map(|k| at(0, r, k) * at(1, k, c)).sum::<f32>()
        })
        .collect()
}

/// `dsm_uniform`'s `float` and `half` products, whose cells are integers a `half` holds, in
/// threadgroups of one simdgroup to sixteen: each lane writes its two cells of either.
#[test]
fn a_small_kernel_of_matrix_products_gives_its_exact_answers_through_the_runtime() {
    let entry = "dsm_uniform";
    let bitcode = llvm_assemble(&engine_dir().join("dsm_uniform.ll")).unwrap();
    eprintln!(
        "{entry}: the widest-pin rule fires on this device: {}",
        fires(entry, &bitcode)
    );
    let cells: Vec<u8> = (0..192u32).map(|i| (i * 7 % 11) as u8).collect();
    let floats: Vec<u8> = (cells.iter())
        .flat_map(|&x| f32::from(x).to_le_bytes())
        .collect();
    let halves: Vec<u8> = (cells.iter())
        .flat_map(|&x| half_bits(x).to_le_bytes())
        .collect();
    let answer = product(&cells);
    let threads = 1024usize;
    // Lane `l` holds cells `(row, col)` and `(row, col + 1)`.
    let want: Vec<u32> = (0..2 * threads)
        .map(|i| {
            let l = i / 2 % 32;
            let row = (l >> 1 & 3) | (l >> 4 << 2);
            let col = (l >> 3 & 1) * 4 + (l & 1) * 2;
            answer[8 * row + col + i % 2].to_bits()
        })
        .collect();
    for group in [32, 64, 512] {
        let mut kernel = case(
            entry,
            floats.clone(),
            Dispatch::Threads {
                threads: [threads as u32, 1, 1],
                threads_per_group: [group, 1, 1],
            },
        );
        kernel.buffers.insert(1, halves.clone());
        let length = 16 * threads;
        kernel.buffers.insert(2, vec![0; length]);
        kernel.output = ComputeOutput::Buffer {
            binding: 2,
            offset: 0,
            length: length as u64,
        };
        let ran = super::engine_compute::run_through_runtime(&kernel, &bitcode).unwrap();
        let got = words(&ran.output);
        assert!(
            got[..want.len()] == want,
            "{entry}, {group}: the float cells"
        );
        assert!(
            got[want.len()..] == want,
            "{entry}, {group}: the half cells"
        );
    }
}

/// The `half` of `x`, below 16.
fn half_bits(x: u8) -> u16 {
    match x.checked_ilog2() {
        Some(e) => ((15 + e as u16) << 10) | ((u16::from(x) << (10 - e)) & 0x3FF),
        None => 0,
    }
}
