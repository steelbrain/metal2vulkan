//! A `float` rounded to `half` on a device without `shaderFloat16`, under a device cfg on every
//! device of the cfg's kind made so: a kernel narrows each word of a buffer to `half` and widens it
//! back. On a driver of the driver-bug row `floor::DriverBug::QuantizeToF16` its module holds no
//! `OpQuantizeToF16`, and every answer is Metal's: the nearest `half`, ties to even, with the
//! denormals, the sign of a zero and the infinity from 65520 up. Elsewhere the module holds the
//! instruction, and the answers are the device's (`PrecisionNote::NativeHalfQuantize`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use ash::vk;

    use crate::floor::{DriverBug, Features};
    use crate::tests::command::on_device::{dispatched, each_device_with};
    use crate::{
        ComputePipelineDescriptor, Device, DeviceOptions, FunctionDescriptor, Library, MemoryClass,
        PrecisionNote, StageSource,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::llvm_assemble_text;

    /// SPIR-V's `OpQuantizeToF16`.
    const OP_QUANTIZE_TO_F16: u32 = 116;

    /// The module: thread `t` narrows word `t` of buffer 0 to `half` and stores it widened to
    /// buffer 1.
    const MODULE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define void @rounded(ptr addrspace(1) noundef "air-buffer-no-alias" %in, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %t) {
  %i = zext i32 %t to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %in, i64 %i
  %x = load float, ptr addrspace(1) %p, align 4
  %h = fptrunc float %x to half
  %y = fpext half %h to float
  %q = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i
  store float %y, ptr addrspace(1) %q, align 4
  ret void
}
!llvm.module.flags = !{!0}
!air.kernel = !{!1}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{ptr @rounded, !2, !3}
!2 = !{}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"in"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!6 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// The value of the `half` with bits `h` below the infinity's, exact in `f32`.
    fn value(h: u32) -> f32 {
        let (exponent, fraction) = (h >> 10, h & 0x3ff);
        match exponent {
            0 => fraction as f32 * (-24f32).exp2(),
            _ => (0x400 | fraction) as f32 * (exponent as f32 - 25.0).exp2(),
        }
    }

    /// Metal's `half(x)` widened: found among the two `half`s around the magnitude, exactly in
    /// `f64`.
    fn metal(x: f32) -> f32 {
        let magnitude = f64::from(x.abs());
        if magnitude >= 65520.0 {
            return f32::INFINITY.copysign(x);
        }
        // The multiples of the `half`'s last place at this magnitude.
        let exponent = (x.abs().to_bits() >> 23) as i32 - 127;
        let place = f64::from(exponent.max(-14) - 10).exp2();
        ((magnitude / place).round_ties_even() * place) as f32 * 1f32.copysign(x)
    }

    /// Every finite `half` and the tie with the next, each with its two neighbours in `f32`, and
    /// each exponent's smallest, a middle and its largest `f32`, of both signs; and the infinities
    /// and NaNs, quiet and signalling.
    fn words() -> Vec<u32> {
        let mut words = Vec::new();
        for h in 0..0x7c00u32 {
            let next = match h {
                0x7bff => 65536.0,
                _ => value(h + 1),
            };
            let tie = (value(h) + next) / 2.0;
            for x in [value(h), tie] {
                let bits = x.to_bits();
                words.extend([bits, bits + 1, bits.saturating_sub(1)]);
            }
        }
        for exponent in 0..0xffu32 {
            words.extend([0, 1, 0x40_0001, 0x7f_ffff].map(|m| exponent << 23 | m));
        }
        words.extend([0, 1, 0x1fff, 0x2000, 0x40_0000, 0x7f_ffff].map(|m| 0x7f80_0000 | m));
        let negative: Vec<u32> = words.iter().map(|w| w | 1 << 31).collect();
        words.extend(negative);
        words
    }

    /// As a device without `shaderFloat16` reports.
    fn without_float16(features: &mut Features) {
        features.vulkan12.shader_float16 = vk::FALSE;
    }

    /// The kernel's answers to `words` on `device`, and how many `OpQuantizeToF16` its module
    /// holds.
    fn answers(name: &str, device: &Device, words: &[u32]) -> (Vec<u32>, usize) {
        let library = Library::from_air(&llvm_assemble_text(MODULE)).expect("the library");
        let function = library.function("rounded").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let compiled = (device.translator())
            .compile_compute_pipeline(&descriptor, &Budget::standard())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let spirv = &compiled.stage.spirv;
        let (mut at, mut quantizes) = (5, 0);
        while let Some(&word) = spirv.get(at) {
            quantizes += usize::from(word & 0xffff == OP_QUANTIZE_TO_F16);
            at += (word >> 16).max(1) as usize;
        }
        let state = device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            (state.precision_notes()).contains(&PrecisionNote::NativeHalfQuantize),
            quantizes > 0,
            "{name}: {:?}",
            state.precision_notes()
        );
        let length = (words.len() * 4) as u64;
        let block = (device.take_block(MemoryClass::Shared, length * 2)).expect("a Shared block");
        let [input, output] = [0, length].map(|at| {
            let buffer = device.new_buffer(block.id, at, length, Some(0));
            buffer.expect("a buffer")
        });
        let contents = input.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds as many words, and nothing reads it meanwhile.
        unsafe {
            (words.as_ptr()).copy_to_nonoverlapping(contents.as_ptr().cast::<u32>(), words.len());
        }
        dispatched(name, device, &state, |encoder| {
            encoder.set_buffer(Some(&input), 0, 0)?;
            encoder.set_buffer(Some(&output), 0, 1)?;
            encoder.dispatch_threads([words.len() as u32, 1, 1], [64, 1, 1])
        });
        let contents = output.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer completed, and its writes reach the host.
        let got =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), words.len()) };
        (got.to_vec(), quantizes)
    }

    /// Whether `got` is Metal's answer to `word`; to a NaN, any NaN.
    fn is_metals(word: u32, got: u32) -> bool {
        let x = f32::from_bits(word);
        match x.is_nan() {
            true => f32::from_bits(got).is_nan(),
            false => got == metal(x).to_bits(),
        }
    }

    /// With the row, no `OpQuantizeToF16`, and Metal's answer to each of [`words`].
    #[test]
    fn a_half_is_rounded_as_metal_does_where_the_quantize_is_unusable() {
        let words = words();
        let options = || DeviceOptions {
            reported: Some(without_float16),
            driver_bugs: &[DriverBug::QuantizeToF16],
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let (got, quantizes) = answers(name, &device, &words);
            assert_eq!(quantizes, 0, "{name}: OpQuantizeToF16");
            let wrong: Vec<String> = (words.iter().zip(&got))
                .filter(|(word, got)| !is_metals(**word, **got))
                .map(|(word, got)| {
                    let want = metal(f32::from_bits(*word)).to_bits();
                    format!("{word:#010x}: {got:#010x}, Metal {want:#010x}")
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "{name}: {} of {} differ: {:?}",
                wrong.len(),
                words.len(),
                &wrong[..wrong.len().min(8)]
            );
            println!(
                "half rounding: {name}: {} floats by integer arithmetic, all Metal's",
                words.len()
            );
        });
    }

    /// Without the row, the device's `OpQuantizeToF16`, whose answers that are not Metal's are
    /// printed.
    #[test]
    fn a_half_is_rounded_by_the_devices_quantize_elsewhere() {
        let words = words();
        let options = || DeviceOptions {
            reported: Some(without_float16),
            lifted_bugs: &[DriverBug::QuantizeToF16],
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let (got, quantizes) = answers(name, &device, &words);
            assert_eq!(quantizes, 1, "{name}: OpQuantizeToF16");
            let other = (words.iter().zip(&got))
                .filter(|(word, got)| !is_metals(**word, **got))
                .count();
            println!(
                "half rounding: {name}: {other} of {} floats not Metal's by OpQuantizeToF16",
                words.len()
            );
        });
    }
}
