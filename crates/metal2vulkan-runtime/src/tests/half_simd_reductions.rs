//! Metal's `half` simdgroup sums and products, and its `half` quad sums, products and prefix
//! operations, under a device cfg on every device of the cfg's kind: the kernels of
//! `metal2vulkan_devtools::half_simd_reductions` (our own AIR, with Metal's answers measured on an
//! M3 Max) dispatched as one threadgroup each, eight simdgroups summing and multiplying their
//! lanes, then the same in blocks only a mask of lanes executes, then each quad's reductions and
//! prefix operations. Every word the crate models is Metal's: each sum and product the tree of
//! rounded `half` operations Metal's is, each quad prefix operation the lane-order chain of them.
//! The simdgroup prefix operations' words, whose order Metal's measurements match no model of, are
//! counted, not compared. Where a pipeline records `PrecisionNote::NativeHalfConversion`, which
//! reaches the words its `half` arithmetic feeds (a driver's compiler may compute the device's
//! 16-bit operations in `float`), a quad word's every `half` is Metal's or the `float` operations'
//! result rounded once (`quads_once`). The device's kernel subgroup sizes, which decide the tier,
//! are printed with the pipelines' precision notes.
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
    use metal2vulkan_devtools::half_simd_reductions::{
        self as h, FULL, MASKED, QUADS, QUAD_WORDS, THREADS,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// Metal's word `w` of a kernel's output, where the crate models it.
    type Model = fn(u32) -> Option<u32>;

    /// Each kernel's threadgroup gives Metal's words on every device.
    #[test]
    fn every_device_sums_and_multiplies_half_simdgroups_as_metal() {
        let bitcode = match llvm_assemble_text(&h::module()) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("half_simd_reductions: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        // Each kernel's threads, the words they write, Metal's word where the crate models it, and
        // the word its `float` operations rounded once give, where its `half` arithmetic feeds it.
        let cases: [(&str, u32, u32, Model, Option<Model>); 3] = [
            (FULL, THREADS, THREADS, |w| Some(h::full(w)), None),
            (
                MASKED,
                3 * THREADS,
                3 * THREADS,
                |w| Some(h::masked(w)),
                None,
            ),
            (
                QUADS,
                THREADS,
                QUAD_WORDS * THREADS,
                h::quads,
                Some(h::quads_once),
            ),
        ];
        each_device(Label::HalfSimdReductions, |name, _, device| {
            let kernel = device.core().translator.profile().subgroups().kernel;
            for (entry, n, words, want, once) in cases {
                let function = library.function(entry).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name} {entry}: {error}"));
                let out_len = u64::from(words * 4);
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
                    .dispatch_threads([n, 1, 1], [n, 1, 1])
                    .unwrap_or_else(|error| panic!("{name} {entry}: the dispatch: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name} {entry}");
                let contents = output.contents().expect("a Shared buffer");
                // The word `float` arithmetic rounded once gives, where the note reaches it.
                let notes = state.precision_notes();
                let once = once.filter(|_| notes.contains(&PrecisionNote::NativeHalfConversion));
                let (mut wrong, mut compared, mut rounded_once) = (Vec::new(), 0, 0);
                for w in 0..words {
                    // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                    let got = unsafe {
                        (contents.as_ptr().cast::<u32>())
                            .add(w as usize)
                            .read_unaligned()
                    };
                    let Some(metal) = want(w) else {
                        continue;
                    };
                    compared += 1;
                    if got == metal {
                        continue;
                    }
                    // Each `half` of the word Metal's or, where the note reaches, the `float`
                    // operations' rounded once.
                    let admitted = once.and_then(|f| f(w)).is_some_and(|alt| {
                        [0, 16].iter().all(|&s| {
                            let half = (got >> s) & 0xffff;
                            half == (metal >> s) & 0xffff || half == (alt >> s) & 0xffff
                        })
                    });
                    if admitted {
                        rounded_once += 1;
                    } else {
                        wrong.push(format!("{w}: {got:#010x} Metal {metal:#010x}"));
                    }
                }
                println!(
                    "{name} {entry}: kernel subgroup sizes {}..={} (pinnable {}); notes {:?}; \
                     {} of {compared} words differ from Metal's ({words} written), {rounded_once} \
                     more the `float` result rounded once under NativeHalfConversion",
                    kernel.sizes.min,
                    kernel.sizes.max,
                    kernel.pinnable,
                    notes,
                    wrong.len()
                );
                assert!(wrong.is_empty(), "{name} {entry}: words differ: {wrong:?}");
            }
        });
    }
}
