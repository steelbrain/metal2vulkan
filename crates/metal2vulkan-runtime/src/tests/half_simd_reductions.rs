//! Metal's `half` simdgroup sums and products, under a device cfg on every device of the cfg's
//! kind: the kernels of `metal2vulkan_devtools::half_simd_reductions` (our own AIR, with Metal's
//! answers measured on an M3 Max) dispatched as one threadgroup each, eight simdgroups summing and
//! multiplying their lanes, then the same in blocks only a mask of lanes executes. Every word is
//! Metal's: each sum and product the tree of rounded `half` operations Metal's is. The device's
//! kernel subgroup sizes, which decide the tier, are printed with the pipelines' precision notes.
//!
//! `llvm-as` assembles the module; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, MemoryClass,
        StageSource,
    };
    use metal2vulkan_devtools::half_simd_reductions::{self as h, FULL, MASKED, THREADS};
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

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
        let cases: [(&str, u32, fn(u32) -> u32); 2] =
            [(FULL, THREADS, h::full), (MASKED, 3 * THREADS, h::masked)];
        each_device("half_simd_reductions", |name, _, device| {
            let kernel = device.core().translator.profile().subgroups().kernel;
            for (entry, n, want) in cases {
                let function = library.function(entry).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name} {entry}: {error}"));
                let out_len = u64::from(n * 4);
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
                let mut wrong = Vec::new();
                for t in 0..n {
                    // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                    let got = unsafe {
                        (contents.as_ptr().cast::<u32>())
                            .add(t as usize)
                            .read_unaligned()
                    };
                    if got != want(t) {
                        wrong.push(format!("{t}: {got:#010x} Metal {:#010x}", want(t)));
                    }
                }
                println!(
                    "{name} {entry}: kernel subgroup sizes {}..={} (pinnable {}); notes {:?}; \
                     {} of {n} words differ from Metal's",
                    kernel.sizes.min,
                    kernel.sizes.max,
                    kernel.pinnable,
                    state.precision_notes(),
                    wrong.len()
                );
                assert!(wrong.is_empty(), "{name} {entry}: words differ: {wrong:?}");
            }
        });
    }
}
