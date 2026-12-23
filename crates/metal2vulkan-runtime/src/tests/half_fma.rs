//! Metal's `fma` on `half`, which Metal rounds once (Metal Shading Language Specification 4.1,
//! table 8.3), under a device cfg on every device of the cfg's kind: one kernel of our own AIR
//! fuses [`on_device::N`] triples of normal `half`s made from the thread's index. Vulkan gives
//! `Fma` the precision of a multiply followed by an add, so each answer is the exact sum rounded
//! once, Metal's, or the rounded product's sum (`PrecisionNote::NativeFma`); how many are Metal's
//! is printed.
//!
//! `llvm-as` assembles the module; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, MemoryClass,
        PrecisionNote, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The triples.
    const N: u32 = 1 << 16;
    /// The smallest normal `half`.
    const NORMAL: f64 = 1.0 / 16384.0;
    /// What the kernel multiplies the thread's index by for each operand's bits.
    const FACTORS: [u32; 3] = [0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D];

    /// The bits of the operand `k` makes for thread `t`: a normal `half` from `2^-7` up to 2, of
    /// either sign.
    fn operand(t: u32, k: u32) -> u16 {
        let x = t.wrapping_mul(k);
        (((x >> 16) & 0x9fff) + 0x2000) as u16
    }

    /// The value of a normal `half`'s bits.
    fn value(h: u16) -> f64 {
        let magnitude =
            f64::from(0x400 | (h & 0x3ff)) * f64::from((h >> 10 & 31) as i8 - 25).exp2();
        if h >> 15 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// `x`, of a normal `half`'s magnitude, rounded to the nearest `half`, ties to even.
    fn rounded(x: f64) -> f64 {
        let ulp = (x.abs().log2().floor() - 10.0).exp2();
        (x / ulp).round_ties_even() * ulp
    }

    /// The module: thread `t` stores the `half` fused multiply-add of its three operands.
    fn module() -> String {
        let operands: String = ["a", "b", "c"]
            .iter()
            .zip(FACTORS)
            .map(|(n, k)| {
                format!(
                    "  %{n}0 = mul i32 %t, {}\n  %{n}1 = lshr i32 %{n}0, 16\n  %{n}2 = and i32 %{n}1, 40959\n  %{n}3 = add i32 %{n}2, 8192\n  %{n}4 = trunc i32 %{n}3 to i16\n  %{n} = bitcast i16 %{n}4 to half\n",
                    k as i32
                )
            })
            .collect();
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define void @fused(ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %t) {{
{operands}  %r = call half @air.fma.f16(half %a, half %b, half %c)
  %bits = bitcast half %r to i16
  %word = zext i16 %bits to i32
  %i = zext i32 %t to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %word, ptr addrspace(1) %p, align 4
  ret void
}}
declare half @air.fma.f16(half, half, half)
!llvm.module.flags = !{{!0}}
!air.kernel = !{{!1}}
!air.version = !{{!6}}
!air.language_version = !{{!7}}
!0 = !{{i32 7, !"air.max_device_buffers", i32 31}}
!1 = !{{ptr @fused, !2, !3}}
!2 = !{{}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!5 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!6 = !{{i32 2, i32 8, i32 0}}
!7 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
        )
    }

    /// Each fused multiply-add is Metal's, or the unfused one Vulkan's precision for `Fma` admits.
    #[test]
    fn every_device_fuses_halves_as_metal_or_within_the_note() {
        let bitcode = match llvm_assemble_text(&module()) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("half_fma: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        each_device(Label::HalfFma, |name, _, device| {
            let function = library.function("fused").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                state.precision_notes().contains(&PrecisionNote::NativeFma),
                "{name}: {:?}",
                state.precision_notes()
            );
            let out_len = u64::from(N) * 4;
            let block = device
                .take_block(MemoryClass::Shared, out_len)
                .expect("a Shared block");
            let output = device
                .new_buffer(block.id, 0, out_len, Some(0))
                .expect("the output");
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&output), 0, 0).expect("a buffer");
            encoder
                .dispatch_threads([N, 1, 1], [64, 1, 1])
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = output.contents().expect("a Shared buffer");
            let (mut told_apart, mut metal, mut wrong) = (0, 0, Vec::new());
            for t in 0..N {
                let [a, b, c] = FACTORS.map(|k| value(operand(t, k)));
                // Exact in `f64`: the product has 22 bits, and the sum fewer than 53.
                let (fused, unfused) = (a * b + c, rounded(a * b) + c);
                if fused.abs() < NORMAL || unfused.abs() < NORMAL {
                    // A result that may be a denormal, which a device may flush.
                    continue;
                }
                let (fused, unfused) = (rounded(fused), rounded(unfused));
                // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                let got = unsafe {
                    (contents.as_ptr().cast::<u32>())
                        .add(t as usize)
                        .read_unaligned()
                };
                let answer = value(got as u16);
                if answer != fused && answer != unfused {
                    wrong.push(format!("{a} * {b} + {c}: {got:#06x}, Metal {fused}"));
                }
                if fused != unfused {
                    told_apart += 1;
                    metal += u32::from(answer == fused);
                }
            }
            println!(
                "{name}: {metal} of the {told_apart} triples a separate multiply rounds otherwise \
                 are Metal's"
            );
            assert!(told_apart > 0, "{name}: no triple tells the two apart");
            assert!(
                wrong.is_empty(),
                "{name}: {} answers: {:?}",
                wrong.len(),
                &wrong[..wrong.len().min(8)]
            );
        });
    }
}
