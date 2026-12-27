//! `powr` compiled with fast math under a device cfg on every device of the cfg's kind, at the bases
//! colour code meets: a zero of either sign, whose power is `+0`, and one below zero, where a
//! rounding left it. MSL defines no power of the second (`powr` takes a base of 0 or more, and fast
//! `log2` is undefined below 0), so any answer holds there, and the numbers beside it are right.
//! Most devices answer a NaN, as an Apple M3 Max does under macOS 27.0.1; Mesa's KosmicKrisp answers
//! the base itself where the exponent is 1.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{half_bits, library, Buffers};
    use crate::{
        ComputePipelineDescriptor, Device, DispatchType, FunctionDescriptor, PrecisionNote,
        StageSource,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The bases: zeros, values a hair and more below zero, and numbers.
    const BASES: [f32; 13] = [
        0.0,
        -0.0,
        -6.2e-5,
        -1.0e-4,
        -0.001,
        -0.003_130_8,
        -0.04,
        -0.5,
        -1.0,
        -3.0,
        0.002,
        0.25,
        0.9,
    ];

    /// The exponents of the transfer functions colour code computes, and one.
    const EXPONENTS: [f32; 6] = [1.0 / 2.4, 2.4, 2.2, 1.0 / 1.8, 0.159_301_76, 1.0];

    fn pairs() -> Vec<(f32, f32)> {
        (BASES.iter())
            .flat_map(|&x| EXPONENTS.map(|y| (x, y)))
            .collect()
    }

    /// What fixture `entry` writes for `input`, `bytes` a thread, and whether the kernel's state
    /// notes that a `half` below the smallest normal one may be a zero.
    fn run(
        name: &str,
        device: &Device,
        entry: &str,
        input: &[u8],
        bytes: usize,
    ) -> (Vec<u8>, bool) {
        let threads = pairs().len();
        let library = library(&engine_dir().join(format!("{entry}.ll")));
        let function = library.function(entry).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let flushes = [
            PrecisionNote::NativeHalfQuantize,
            PrecisionNote::DeviceHalfDenormals,
        ]
        .iter()
        .any(|note| state.precision_notes().contains(note));
        let mut buffers = Buffers::new(device);
        let read = buffers.of(device, input);
        let output = buffers.of(device, &vec![0xEE; threads * bytes]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .compute_command_encoder(DispatchType::Serial)
            .expect("an encoder");
        encoder.set_compute_pipeline_state(&state).expect("a state");
        encoder.set_buffer(Some(&read), 0, 0).expect("a buffer");
        encoder.set_buffer(Some(&output), 0, 1).expect("a buffer");
        encoder
            .dispatch_threads([threads as u32, 1, 1], [32, 1, 1])
            .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let contents = output.contents().expect("a Shared buffer").cast::<u8>();
        let written = (0..threads * bytes)
            // SAFETY: the byte lies in the buffer, which is alive, and its work completed.
            .map(|at| unsafe { contents.as_ptr().add(at).read_volatile() })
            .collect();
        (written, flushes)
    }

    /// The value of the `half` of bits `bits`.
    fn half_value(bits: u16) -> f32 {
        let (exponent, fraction) = (i32::from(bits >> 10 & 31), f32::from(bits & 0x3ff));
        let magnitude = match exponent {
            0 => fraction * 2f32.powi(-24),
            31 if fraction == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024.0 + fraction) * 2f32.powi(exponent - 25),
        };
        if bits >> 15 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// Whether `answer` is what `powr(x, y)` is, a number within `near` of the power's own value or
    /// the smallest `half` from it. Below zero it is anything.
    fn holds((x, y): (f32, f32), answer: f32, near: f32) -> bool {
        if x == 0.0 {
            answer == 0.0
        } else if x < 0.0 {
            true
        } else {
            let power = x.powf(y);
            (answer - power).abs() <= near * power + 2f32.powi(-24)
        }
    }

    /// `float`: word 22 of the 32 `trn_math_fast` writes a thread.
    #[test]
    fn every_device_answers_a_fast_powr_of_zero_and_below_as_metal_does() {
        let input: Vec<u8> = (pairs().iter())
            .flat_map(|(x, y)| [x.to_le_bytes(), y.to_le_bytes()].concat())
            .collect();
        each_device(|name, _, device| {
            let (got, _) = run(name, &device, "trn_math_fast", &input, 128);
            let mut wrong = Vec::new();
            for (at, &pair) in pairs().iter().enumerate() {
                let word = got[at * 128 + 88..][..4].try_into().expect("a word");
                let answer = f32::from_le_bytes(word);
                if !holds(pair, answer, 1.0e-4) {
                    wrong.push((pair, answer));
                }
            }
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            println!("{name}: {} powers of float", pairs().len());
        });
    }

    /// `half`: the 12th `half` of the 16 `trn_half_fast` writes a thread. A power below the smallest
    /// normal `half` may be a zero where the state notes it.
    #[test]
    fn every_device_answers_a_half_powr_of_zero_and_below_as_metal_does() {
        // The operand cut to a `half`'s bits, which moves it by under a thousandth.
        let half = |x: f32| {
            let cut = f32::from_bits(x.abs().to_bits() & !0x1fff);
            let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
            (sign | half_bits(cut)).to_le_bytes()
        };
        let input: Vec<u8> = (pairs().iter())
            .flat_map(|&(x, y)| [half(x), half(y)].concat())
            .collect();
        each_device(|name, _, device| {
            let (got, flushes) = run(name, &device, "trn_half_fast", &input, 32);
            let mut wrong = Vec::new();
            for (at, &pair) in pairs().iter().enumerate() {
                let word = got[at * 32 + 22..][..2].try_into().expect("a half");
                let answer = half_value(u16::from_le_bytes(word));
                let (x, y) = pair;
                let flushed = flushes && answer == 0.0 && x > 0.0 && x.powf(y) < 2f32.powi(-14);
                if !holds(pair, answer, 0.01) && !flushed {
                    wrong.push((pair, answer));
                }
            }
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            println!("{name}: {} powers of half", pairs().len());
        });
    }
}
