//! `[[thread_execution_width]]` under a device cfg, on every device of the cfg's kind: a kernel
//! compiled for a Metal language version up to 2.4 states the attribute under a metadata key of its
//! own, `air.thread_execution_width`, where a later one states it as `air.threads_per_simdgroup`.
//! The kernel here is what Apple's compiler writes for `-std=macos-metal2.4`, a `ushort` parameter;
//! its state is made, and every thread reads 32, the width of Metal's SIMD-group.
//!
//! `llvm-as` assembles the kernel; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::compute::on_device::words;
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, MemoryClass,
        StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The threads, each writing the word of its index.
    const THREADS: u32 = 64;

    /// The owned kernel: `out[t] = width`.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v24-apple-macosx12.0.0"

define void @execution_width(ptr addrspace(1) %out, i32 %t, i16 zeroext %width) {
entry:
  %word = zext i16 %width to i32
  %at = zext i32 %t to i64
  %slot = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %at
  store i32 %word, ptr addrspace(1) %slot, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!6}
!0 = !{ptr @execution_width, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!5 = !{i32 2, !"air.thread_execution_width", !"air.arg_type_name", !"ushort", !"air.arg_name", !"width"}
!6 = !{i32 2, i32 4, i32 0}
"#;

    #[test]
    fn every_device_answers_the_width_an_older_language_version_names() {
        let bitcode = match llvm_assemble_text(KERNEL) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                println!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("execution_width: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("execution_width").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device(Label::ExecutionWidth, |name, _, device| {
            let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let length = u64::from(THREADS) * 4;
            let block = (device.take_block(MemoryClass::Shared, length)).expect("a Shared block");
            let out = (device.new_buffer(block.id, 0, length, None)).expect("the output");
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&out), 0, 0).expect("the output");
            (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(words(&out), [32; THREADS as usize], "{name}: the width");
        });
    }
}
