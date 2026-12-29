//! Loops that add up 64-bit numbers which count up themselves, under a device cfg on every device of
//! the cfg's kind: the pipeline of each kernel of `shader_programs/counter_sums` is made, as the
//! compiler leaves the kernel with its optimizations and without, and its words are those worked
//! out here.
//!
//! NVIDIA's compiler (driver 615.71.09 on an RTX 5080) ends the process on such a sum of 64-bit
//! additions, so on its driver the sums are in two parts (the driver-bug row
//! `floor::DriverBug::CounterSums`), and a second test has every device make them so. The runner
//! gives each test a process of its own, and the kernel is named before its pipeline is made: all
//! pipelines first, then the dispatches.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{dispatched, each_device_with};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{
    ComputePipelineDescriptor, Device, DeviceOptions, FunctionDescriptor, Library, StageSource,
};
use metal2vulkan::Budget;
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The words the kernels are given, one a thread: counts from none to the most, below bits that
/// are no part of one.
const GIVEN: [u32; 8] = [
    0,
    1,
    0x3000_0002,
    0x9e37_0007,
    0x0001_0064,
    0x7fff_1235,
    0x0000_0bfe,
    0xffff_ffff,
];

/// All threads in one threadgroup.
const SIZE: [u32; 3] = [GIVEN.len() as u32, 1, 1];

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

/// What kernel `name` writes for thread `t`: five bits below the sum's 32.
fn told(name: &str, t: usize) -> u32 {
    let word = |t: usize| u64::from(GIVEN[t & 7]);
    let within = matches!(name, "ks_counted" | "ks_nested");
    let n = word(t) & if within { 0x3f } else { 0x3ff };
    let sum = |f: &dyn Fn(u64) -> u64| (0..n).map(f).sum::<u64>();
    let part = |s: u64| (s >> 5) as u32;
    match name {
        "ks_up" => part(sum(&|i| i)),
        "ks_started" => {
            let steps = (word(t) >> 28..n).step_by(3);
            part((word(t + 1) << 9) + steps.sum::<u64>())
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

/// The module of kernel `kernel` of `library` on `device`.
fn module(name: &str, device: &Device, library: &Library, kernel: &str) -> Vec<u32> {
    let compiled = (device.translator())
        .compile_compute_pipeline(&described(library, kernel), &Budget::standard())
        .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
    compiled.stage.spirv.to_vec()
}

/// `kernel` at the one threadgroup size it runs at, so its pipeline is made ahead of a dispatch.
fn described(library: &Library, kernel: &str) -> ComputePipelineDescriptor {
    let function = library.function(kernel).expect("the kernel");
    let function = StageSource::Function(FunctionDescriptor::new(function));
    let mut descriptor = ComputePipelineDescriptor::new(function);
    descriptor.required_threads_per_threadgroup = Some(SIZE);
    descriptor
}

/// Makes the pipeline of each kernel of both libraries on each device, opened with `rows` as
/// driver-bug rows beside its own, then runs each. `ks_up`'s module is another one than without the
/// row exactly where the device has it.
fn sums(rows: &'static [DriverBug]) {
    let libraries = ["counter_sums", "counter_sums_o0"].map(|stem| {
        let fixture = fixtures_dir().join(format!("shader_programs/{stem}.ll"));
        let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
        (stem, library)
    });
    let [_, (_, unoptimized)] = &libraries;
    // Translated and never handed to the driver.
    let mut without = Vec::new();
    let lifted = || DeviceOptions {
        lifted_bugs: &[DriverBug::CounterSums],
        ..DeviceOptions::default()
    };
    each_device_with(lifted, |name, _, device| {
        without.push(module(name, &device, unoptimized, "ks_up"));
    });
    let mut without = without.into_iter();
    let options = || DeviceOptions {
        driver_bugs: rows,
        ..DeviceOptions::default()
    };
    each_device_with(options, |name, _, device| {
        let row = device.core().has_bug(DriverBug::CounterSums);
        assert!(row || rows.is_empty(), "{name}: the row");
        let mut made = Vec::new();
        for (stem, library) in &libraries {
            for kernel in KERNELS {
                println!("{name}: {stem} {kernel}");
                let state = (device.new_compute_pipeline_state(
                    &described(library, kernel),
                    crate::tests::no_constexpr_samplers,
                ))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                (state.finish_pipeline())
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                made.push((stem, kernel, state));
            }
        }
        let other = Some(module(name, &device, unoptimized, "ks_up")) != without.next();
        assert_eq!(other, row, "{name}: the sum in parts, by the row");
        println!("{name}: sums of a counter in parts: {row}");
        let counters = device.counters();
        let waited = counters.metrics().first_use_waits;
        for (stem, kernel, state) in &made {
            let given = words_buffer(&device, &GIVEN);
            let out = words_buffer(&device, &[0xDDDD_DDDD; GIVEN.len()]);
            dispatched(name, &device, state, |encoder| {
                encoder.set_buffer(Some(&given), 0, 0)?;
                encoder.set_buffer(Some(&out), 0, 1)?;
                encoder.dispatch_threads(SIZE, SIZE)
            });
            let want: Vec<u32> = (0..GIVEN.len()).map(|t| told(kernel, t)).collect();
            assert_eq!(words(&out), want, "{name}: {stem} {kernel}");
        }
        let waits = counters.metrics().first_use_waits - waited;
        assert_eq!(waits, 0, "{name}: the pipelines a dispatch made");
    });
}

#[test]
fn a_pipeline_that_sums_a_64_bit_counter_is_made() {
    sums(&[]);
}

#[test]
fn a_pipeline_that_sums_a_64_bit_counter_in_parts_is_made() {
    sums(&[DriverBug::CounterSums]);
}
