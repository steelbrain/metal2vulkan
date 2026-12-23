//! Copies, a fill and overlapping moves whose ends are aligned to 2 and no further, on every device
//! of the cfg's kind: the translator moves them two bytes at a time (`lower::access::copy`).
//!
//! The kernel copies 30 bytes from an odd multiple of 2 of a buffer into threadgroup memory and 6
//! and 30 of them back, fills 10 bytes, moves 14 bytes up by 2 and 14 down by 6 within the buffer,
//! and 1030 bytes, a loop, up by 6 and down by 2. Every byte of the buffer is compared: each length
//! and offset is an odd multiple of 2 or leaves one beside it.
//!
//! `llvm-as` assembles the kernel; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{run, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const HALVES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@tg = internal addrspace(3) global [16 x i32] undef, align 4

define void @halves(ptr addrspace(1) noundef "air-buffer-no-alias" %dst, ptr addrspace(1) noundef "air-buffer-no-alias" %src) {
entry:
  %s0 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 10
  %t0 = getelementptr inbounds i8, ptr addrspace(3) @tg, i64 6
  %d0 = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 2
  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) align 2 %t0, ptr addrspace(1) align 2 %s0, i64 30, i1 false)
  call void @llvm.memcpy.p1.p3.i64(ptr addrspace(1) align 2 %d0, ptr addrspace(3) align 2 %t0, i64 6, i1 false)
  %d1 = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 14
  call void @llvm.memcpy.p1.p3.i64(ptr addrspace(1) align 2 %d1, ptr addrspace(3) align 2 %t0, i64 30, i1 false)
  %f = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 50
  call void @llvm.memset.p1.i64(ptr addrspace(1) align 2 %f, i8 -91, i64 10, i1 false)
  %a = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 70
  %b = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 72
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 2 %b, ptr addrspace(1) align 2 %a, i64 14, i1 false)
  %c = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 102
  %e = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 108
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 2 %c, ptr addrspace(1) align 2 %e, i64 14, i1 false)
  %g = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 130
  %h = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 136
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 2 %h, ptr addrspace(1) align 2 %g, i64 1030, i1 false)
  %i = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 138
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 2 %h, ptr addrspace(1) align 2 %i, i64 1030, i1 false)
  ret void
}

declare void @llvm.memcpy.p3.p1.i64(ptr addrspace(3), ptr addrspace(1), i64, i1)
declare void @llvm.memcpy.p1.p3.i64(ptr addrspace(1), ptr addrspace(3), i64, i1)
declare void @llvm.memmove.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @halves, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"src"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    #[test]
    fn every_device_copies_fills_and_moves_at_odd_multiples_of_two() {
        let library = match llvm_assemble_text(HALVES) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                println!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("halves: {error:?}"),
        };
        let function = library.function("halves").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let source: Vec<u8> = (0..44u32).map(|i| (i * 7 + 3) as u8).collect();
        let before: Vec<u8> = (0..1180u32).map(|i| (i * 13 + i / 256 + 5) as u8).collect();
        let mut want = before.clone();
        want[2..8].copy_from_slice(&source[10..16]);
        want[14..44].copy_from_slice(&source[10..40]);
        want[50..60].fill(0xA5);
        want.copy_within(70..84, 72);
        want.copy_within(108..122, 102);
        want.copy_within(130..1160, 136);
        want.copy_within(138..1168, 136);
        each_device(Label::CopiesOfTwoBytes, |name, _, device| {
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &before);
            let from = buffers.of(&device, &source);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&out), 0, 0).expect("the buffer");
            encoder.set_buffer(Some(&from), 0, 1).expect("the source");
            encoder
                .dispatch_threads([1, 1, 1], [1, 1, 1])
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive and holds `want.len()` bytes, and its work completed.
            let got = unsafe { std::slice::from_raw_parts(contents.as_ptr(), want.len()) };
            let wrong: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
            assert_eq!(wrong, [0usize; 0], "{name}: the bytes that differ");
            println!("{name}: copies, a fill and moves at odd multiples of two are exact");
        });
    }
}
