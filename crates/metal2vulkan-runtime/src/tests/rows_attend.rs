//! A SIMD-group reduce in a nest of loops whose outer trip count differs by SIMD group: the owned
//! fixture `engine/rows_attend.ll` (its MSL beside it), a one-query attention over blocks of 8
//! rows. SIMD group `s` of a threadgroup of 64 threads takes the row blocks that start at `8 s` and
//! step by `8 step` while below `KEYS`; in each block every lane loops over the vector by 32, holds 8
//! rows of `k` in a private array, and adds `simd_sum` of each times `q` to that row's score in a
//! loop of 8 (`simd_max` in `rows_attend_max`). An online softmax weights 8 rows of `v` into the
//! SIMD group's output in threadgroup memory, and after one threadgroup barrier SIMD group 0 joins
//! the SIMD groups' outputs. `q`, `k`, `v` and the bias are picked from six buffers by indices in
//! the shape. `fixed_loop_sum` and `lone_sum` hold the same `simd_sum` in one loop of 8 and outside
//! every loop.
//!
//! The subgroup tiers lower each `simd_sum` to the device's subgroup addition (an
//! `OpGroupNonUniformFAdd` reduction), so these tests hold that such a reduction in a nest of loops
//! completes on each device, with the right values. Under a device cfg, on every device of the
//! cfg's kind, each test dispatches one kernel over (128, 1, 2) threadgroups, waits at most `BOUND`
//! for the command buffer, and compares `out` with the CPU's. The inputs are multiples of 1/32
//! that `half` holds exactly, so every sum of their products is exact in any order: the sums
//! alone (`fixed_loop_sum`, `lone_sum`) equal the CPU's bit for bit, and the attention, whose
//! softmax takes the device's `exp`, equals it within a tolerance. Each run prints a digest of
//! `out` (`ROWS-ATTEND-OUT`) for a comparison across devices. A command buffer still running past
//! the bound prints `HANG` and fails the test.
//!
//! - `rows_differ_by_simd_group`: `step` 1, so SIMD group 0 runs 16 blocks and SIMD group 1 runs 15;
//! - `rows_equal_by_simd_group`: `step` 2, 8 blocks each;
//! - `one_simd_group`: threadgroups of 32 threads, `step` 1;
//! - `max_rows_differ_by_simd_group`: `rows_attend_max`, `step` 1;
//! - `sum_in_a_fixed_loop` and `sum_outside_every_loop`.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{library, Buffers};
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        Buffer, CommandBufferStatus, ComputePipelineDescriptor, Device, DispatchType,
        FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::engine_dir;
    use std::time::{Duration, Instant};

    /// The vector length.
    const D: u32 = 64;
    /// The rows of `k` and `v`.
    const KEYS: u32 = 128;
    /// The threadgroups, as (128, 1, 2).
    const GROUPS: u32 = 256;
    /// The longest wait for the command buffer; the dispatch takes milliseconds.
    const BOUND: Duration = Duration::from_secs(10);
    /// The scale of `q`.
    const SCALE: f32 = 0.125;
    /// Which of the six buffers `q`, `k`, `v` and the bias are; 3 and 5 hold nothing read.
    const Q: u32 = 2;
    const K: u32 = 0;
    const V: u32 = 4;
    const BIAS: u32 = 1;

    /// The kernel one test dispatches.
    #[derive(Clone, Copy, PartialEq)]
    enum Kernel {
        /// `rows_attend`, or `rows_attend_max` where `max`.
        Rows { max: bool },
        /// `fixed_loop_sum`.
        FixedLoop,
        /// `lone_sum`.
        Lone,
    }

    impl Kernel {
        fn name(self) -> &'static str {
            match self {
                Kernel::Rows { max: false } => "rows_attend",
                Kernel::Rows { max: true } => "rows_attend_max",
                Kernel::FixedLoop => "fixed_loop_sum",
                Kernel::Lone => "lone_sum",
            }
        }
    }

    /// A small multiple of 1/32 in [-0.5, 0.5), which `half` holds exactly.
    fn value(seed: u32) -> f32 {
        let n = (seed.wrapping_mul(2_654_435_761) >> 27) as i32 - 16;
        n as f32 / 32.0
    }

    /// The `half` bits of `v`, a [`value`]: zero or a normal `half`, held exactly.
    fn half_bits(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = (((bits >> 23) & 0xff) as i32 - 127 + 15) as u16;
        sign | (exponent << 10) | ((bits >> 13) & 0x3ff) as u16
    }

    fn q(g: u32, j: u32) -> f32 {
        value(g * D + j + 1)
    }
    fn k(row: u32, j: u32) -> f32 {
        value(100_000 + row * D + j)
    }
    fn v(row: u32, j: u32) -> f32 {
        value(200_000 + row * D + j)
    }
    fn bias(row: u32) -> f32 {
        value(300_000 + row)
    }

    /// The CPU's `out` for `kernel` with `step` and `simd_groups` SIMD groups per threadgroup.
    fn reference(kernel: Kernel, step: u32, simd_groups: u32) -> Vec<f32> {
        let dot = |g: u32, row: u32, lanes: std::ops::Range<u32>| -> f32 {
            lanes.map(|j| k(row, j) * SCALE * q(g, j)).sum()
        };
        match kernel {
            Kernel::Rows { max } => (0..GROUPS)
                .flat_map(|g| {
                    let mut parts = Vec::new();
                    for s in 0..simd_groups {
                        let (mut m, mut l) = (-f32::MAX, 0.0_f32);
                        let mut o = [0.0_f32; D as usize];
                        for row in (8 * s..KEYS).step_by((8 * step) as usize) {
                            let score: Vec<f32> = (0..8)
                                .map(|i| {
                                    let r = row + i;
                                    let raw = if max {
                                        (0..D)
                                            .map(|j| k(r, j) * SCALE * q(g, j))
                                            .fold(-f32::MAX, f32::max)
                                    } else {
                                        dot(g, r, 0..D)
                                    };
                                    raw + bias(r)
                                })
                                .collect();
                            let mx = score.iter().copied().fold(m, f32::max);
                            let e: Vec<f32> = score.iter().map(|s| (s - mx).exp()).collect();
                            let carried = (m - mx).exp() * l;
                            let total = carried + e.iter().sum::<f32>();
                            for (j, o) in o.iter_mut().enumerate() {
                                let acc: f32 =
                                    (0..8).map(|i| e[i] * v(row + i as u32, j as u32)).sum();
                                *o = (carried * *o + acc) / total;
                            }
                            (m, l) = (mx, total);
                        }
                        parts.push((m, l, o));
                    }
                    let mx = parts.iter().map(|p| p.0).fold(-f32::MAX, f32::max);
                    let w: Vec<f32> = parts.iter().map(|p| (p.0 - mx).exp() * p.1).collect();
                    let wsum: f32 = w.iter().sum();
                    (0..D as usize)
                        .map(|j| {
                            (parts.iter().zip(&w)).map(|(p, w)| w * p.2[j]).sum::<f32>() / wsum
                        })
                        .collect::<Vec<f32>>()
                })
                .collect(),
            Kernel::FixedLoop => (0..GROUPS)
                .map(|g| {
                    (0..simd_groups)
                        .map(|s| (0..8).map(|i| dot(g, 8 * s + i, 0..32)).sum::<f32>())
                        .sum()
                })
                .collect(),
            Kernel::Lone => (0..GROUPS)
                .map(|g| (0..simd_groups).map(|s| dot(g, 8 * s, 0..32)).sum())
                .collect(),
        }
    }

    /// One run on `device`: the dispatch, its wait and its values.
    fn run(
        name: &str,
        device: &Device,
        library: &Library,
        kernel: Kernel,
        step: u32,
        threads: u32,
    ) {
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(library.function(kernel.name()).expect("the kernel")),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let halves = |values: Vec<f32>| -> Vec<u8> {
            (values.into_iter())
                .flat_map(|v| half_bits(v).to_le_bytes())
                .collect()
        };
        let q_bytes = halves(
            (0..GROUPS)
                .flat_map(|g| (0..D).map(move |j| q(g, j)))
                .collect(),
        );
        let rows = |f: fn(u32, u32) -> f32| -> Vec<u8> {
            halves(
                (0..KEYS + 8)
                    .flat_map(|r| (0..D).map(move |j| f(r, j)))
                    .collect(),
            )
        };
        let bias_bytes = halves((0..KEYS + 8).map(bias).collect());
        let mut buffers = Buffers::sized(device, 1 << 20);
        let tensors: Vec<Buffer> = (0..6)
            .map(|index| match index {
                Q => buffers.of(device, &q_bytes),
                K => buffers.of(device, &rows(k)),
                V => buffers.of(device, &rows(v)),
                BIAS => buffers.of(device, &bias_bytes),
                _ => buffers.of(device, &[0; 256]),
            })
            .collect();
        let out_len = match kernel {
            Kernel::Rows { .. } => GROUPS * D,
            _ => GROUPS,
        } as usize;
        let out = buffers.of(device, &vec![0xff; out_len * 4]);
        let shape: Vec<u8> = [D, KEYS, D, step, Q, K, V, BIAS, SCALE.to_bits()]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let bind =
            |result: Result<(), crate::Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        bind(encoder.set_compute_pipeline_state(&state));
        match kernel {
            Kernel::Rows { .. } => {
                for (index, tensor) in tensors.iter().enumerate() {
                    bind(encoder.set_buffer(Some(tensor), 0, index as u32));
                }
            }
            _ => {
                bind(encoder.set_buffer(Some(&tensors[K as usize]), 0, 1));
                bind(encoder.set_buffer(Some(&tensors[Q as usize]), 0, 2));
            }
        }
        bind(encoder.set_buffer(Some(&out), 0, 6));
        bind(encoder.set_bytes(&shape, 7));
        bind(encoder.dispatch_threadgroups([128, 1, 2], [threads, 1, 1]));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        let start = Instant::now();
        loop {
            match command_buffer.status() {
                CommandBufferStatus::Completed | CommandBufferStatus::Error => break,
                _ if start.elapsed() > BOUND => {
                    println!("HANG {name}: still running after {BOUND:?}");
                    panic!("{name}: the command buffer did not complete within {BOUND:?}");
                }
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        let took = start.elapsed();
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, out_len * 4 bytes long, and its command buffer completed.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), out_len * 4) };
        let got: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
            .map(|&word| f32::from_le_bytes(word))
            .collect();
        let want = reference(kernel, step, threads / 32);
        // FNV-1a over `out`'s bytes.
        let digest = (bytes.iter()).fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        println!("ROWS-ATTEND-OUT {name}: fnv64 {digest:016x}");
        let exact = !matches!(kernel, Kernel::Rows { .. });
        let wrong: Vec<String> = (got.iter().zip(&want).enumerate())
            .filter(|(_, (got, want))| {
                if exact {
                    got.to_bits() != want.to_bits()
                } else {
                    got.is_nan() || (*got - *want).abs() > 1e-4 + 1e-3 * want.abs()
                }
            })
            .take(8)
            .map(|(at, (got, want))| format!("out[{at}] {got} want {want}"))
            .collect();
        println!(
            "NO-HANG {name}: {} step {step} threads {threads}: completed in {took:?}; values {}",
            kernel.name(),
            if wrong.is_empty() {
                "the CPU's"
            } else {
                "DIFFER"
            }
        );
        assert!(wrong.is_empty(), "{name}: {}", wrong.join("; "));
    }

    fn each(test: Label, kernel: Kernel, step: u32, threads: u32) {
        let Some(library) = library(&engine_dir().join("rows_attend.ll")) else {
            return;
        };
        each_device(test, |name, _, device| {
            run(name, &device, &library, kernel, step, threads)
        });
    }

    #[test]
    fn rows_differ_by_simd_group() {
        each(
            Label::RowsAttendRowsDiffer,
            Kernel::Rows { max: false },
            1,
            64,
        );
    }

    #[test]
    fn rows_equal_by_simd_group() {
        each(
            Label::RowsAttendRowsEqual,
            Kernel::Rows { max: false },
            2,
            64,
        );
    }

    #[test]
    fn one_simd_group() {
        each(
            Label::RowsAttendOneSimdGroup,
            Kernel::Rows { max: false },
            1,
            32,
        );
    }

    #[test]
    fn max_rows_differ_by_simd_group() {
        each(
            Label::RowsAttendMaxRowsDiffer,
            Kernel::Rows { max: true },
            1,
            64,
        );
    }

    #[test]
    fn sum_in_a_fixed_loop() {
        each(Label::RowsAttendSumInAFixedLoop, Kernel::FixedLoop, 1, 64);
    }

    #[test]
    fn sum_outside_every_loop() {
        each(Label::RowsAttendSumOutsideEveryLoop, Kernel::Lone, 1, 64);
    }
}
