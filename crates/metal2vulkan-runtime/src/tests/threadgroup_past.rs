//! A kernel's accesses past its threadgroup memory stay out of every other thread's work, on every
//! device of the cfg's kind (docs/API.md, "Threadgroup memory"): 64 threadgroups of 64 threads
//! each write their own word of every threadgroup array the kernel has, then store past each
//! array's end by a distance the encoder gives, 256 words to a gibibyte, past all the kernel's
//! threadgroup memory. After a barrier each array still holds what its own threadgroup wrote,
//! which a store that left for a neighbouring threadgroup's memory would not leave.
//!
//! Two kernels, one for each way the translator holds threadgroup memory: three arrays in one
//! arena, the kernel's own and two regions the encoder sizes (`[[threadgroup(0)]]` and
//! `[[threadgroup(1)]]`), where a load past the end reads 0 or a word its own threadgroup stored
//! past it; and two arrays of the kernel's own,
//! each a variable of its own type. The arena's kernel runs a second time with its distance masked,
//! so the translator knows the most it is, past every length the encoder sets: the clamp the
//! pipeline's making would drop for a region that long stays.
//!
//! An access that escaped would reach memory another threadgroup uses. The nearest distances lie
//! within one kernel's threadgroup memory of the end, where such a neighbour is.
//!
//! The kernels are LLVM text written here (`llvm-as`); without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{run, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, Error, FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The threads of a threadgroup, and the words of each region and of the array.
    const WORDS: u32 = 64;
    const GROUPS: u32 = 64;

    /// The kernel of the arena: `g` the thread's position, `t` its place in its threadgroup, `p` the
    /// distance.
    const ARENA: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@own = internal addrspace(3) global [64 x i32] undef, align 4

define void @past(ptr addrspace(3) %a, ptr addrspace(3) %b, ptr addrspace(1) %out, ptr addrspace(2) %distance, i32 %g) {
  %p = load i32, ptr addrspace(2) %distance, align 4
  %t = and i32 %g, 63
  %a3 = mul i32 %g, 3
  %av = add i32 %a3, 1
  %b5 = mul i32 %g, 5
  %bv = add i32 %b5, 2
  %o7 = mul i32 %g, 7
  %ov = add i32 %o7, 3
  %pa = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %t
  store i32 %av, ptr addrspace(3) %pa, align 4
  %pb = getelementptr inbounds i32, ptr addrspace(3) %b, i32 %t
  store i32 %bv, ptr addrspace(3) %pb, align 4
  %po = getelementptr inbounds [64 x i32], ptr addrspace(3) @own, i32 0, i32 %t
  store i32 %ov, ptr addrspace(3) %po, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %end = add i32 %t, 64
  %far = add i32 %end, %p
  %fa = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %far
  store i32 -559038737, ptr addrspace(3) %fa, align 4
  %fo = getelementptr inbounds [64 x i32], ptr addrspace(3) @own, i32 0, i32 %far
  store i32 -559038737, ptr addrspace(3) %fo, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %g4 = mul i32 %g, 4
  %x = load i32, ptr addrspace(3) %pa, align 4
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %g4
  store i32 %x, ptr addrspace(1) %q0, align 4
  %y = load i32, ptr addrspace(3) %pb, align 4
  %i1 = add i32 %g4, 1
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i1
  store i32 %y, ptr addrspace(1) %q1, align 4
  %z = load i32, ptr addrspace(3) %po, align 4
  %i2 = add i32 %g4, 2
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i2
  store i32 %z, ptr addrspace(1) %q2, align 4
  %w = load i32, ptr addrspace(3) %fa, align 4
  %i3 = add i32 %g4, 3
  %q3 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i3
  store i32 %w, ptr addrspace(1) %q3, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32)

!air.kernel = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @past, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"distance"}
!7 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// The kernel of two arrays, each held as a variable of its own type.
    const TYPED: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@own = internal addrspace(3) global [64 x i32] undef, align 4
@next = internal addrspace(3) global [64 x i32] undef, align 4

define void @past(ptr addrspace(1) %out, ptr addrspace(2) %distance, i32 %g) {
  %p = load i32, ptr addrspace(2) %distance, align 4
  %t = and i32 %g, 63
  %a3 = mul i32 %g, 3
  %av = add i32 %a3, 1
  %b5 = mul i32 %g, 5
  %bv = add i32 %b5, 2
  %pa = getelementptr inbounds [64 x i32], ptr addrspace(3) @own, i32 0, i32 %t
  store i32 %av, ptr addrspace(3) %pa, align 4
  %pb = getelementptr inbounds [64 x i32], ptr addrspace(3) @next, i32 0, i32 %t
  store i32 %bv, ptr addrspace(3) %pb, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %end = add i32 %t, 64
  %far = add i32 %end, %p
  %fa = getelementptr inbounds [64 x i32], ptr addrspace(3) @own, i32 0, i32 %far
  store i32 -559038737, ptr addrspace(3) %fa, align 4
  %fb = getelementptr inbounds [64 x i32], ptr addrspace(3) @next, i32 0, i32 %far
  store i32 -559038737, ptr addrspace(3) %fb, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %g4 = mul i32 %g, 4
  %x = load i32, ptr addrspace(3) %pa, align 4
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %g4
  store i32 %x, ptr addrspace(1) %q0, align 4
  %y = load i32, ptr addrspace(3) %pb, align 4
  %i1 = add i32 %g4, 1
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i1
  store i32 %y, ptr addrspace(1) %q1, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32)

!air.kernel = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @past, !1, !2}
!1 = !{}
!2 = !{!5, !6, !7}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"distance"}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    #[test]
    fn every_device_keeps_a_store_past_threadgroup_memory_from_every_other_word() {
        let descriptor = |text: &str| match llvm_assemble_text(text) {
            Ok(bitcode) => {
                let library = Library::from_air(&bitcode).expect("the library");
                let function = library.function("past").expect("the kernel");
                Some(ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                )))
            }
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("past: {error:?}"),
        };
        // A distance of 256 to 8,447 words, for any the encoder gives.
        let far = "%far = add i32 %end, %p\n";
        assert!(ARENA.contains(far), "the kernel's distance");
        let masked = ARENA.replace(
            far,
            "%most = and i32 %p, 8191\n  %least = or i32 %most, 256\n  \
             %far = add i32 %end, %least\n",
        );
        let (Some(arena), Some(masked), Some(typed)) =
            (descriptor(ARENA), descriptor(&masked), descriptor(TYPED))
        else {
            return;
        };
        each_device(Label::ThreadgroupPast, |name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let made = |descriptor| {
                (device.new_compute_pipeline_state(descriptor, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // Each kernel, whether the encoder sizes its regions, and the words thread `g` writes,
            // 0 for the arena's load past its end.
            type Words = fn(u32) -> [u32; 4];
            let kernels: [(&str, _, bool, Words); 3] = [
                ("an arena", made(&arena), true, |g| {
                    [3 * g + 1, 5 * g + 2, 7 * g + 3, 0]
                }),
                ("an arena at a masked distance", made(&masked), true, |g| {
                    [3 * g + 1, 5 * g + 2, 7 * g + 3, 0]
                }),
                ("typed arrays", made(&typed), false, |g| {
                    [3 * g + 1, 5 * g + 2, 0xEEEE_EEEE, 0xEEEE_EEEE]
                }),
            ];
            let threads = GROUPS * WORDS;
            let mut buffers = Buffers::sized(&device, u64::from(threads) * 16);
            let out = buffers.of(&device, &vec![0xEE; threads as usize * 16]);
            let queue = device.new_command_queue(1).expect("a queue");
            // Past every array of either kernel, a region's step of 512 bytes with it: 256 words, a
            // few KiB, a MiB, a GiB.
            let distances = [256u32, 1 << 10, 1 << 13, 1 << 18, 1 << 28];
            for ((kernel, state, sized, words), past) in
                (kernels.iter()).flat_map(|kernel| distances.map(|past| (kernel, past)))
            {
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, 16 bytes a thread long, and no work reaches it.
                unsafe { std::ptr::write_bytes(contents.as_ptr(), 0xEE, threads as usize * 16) };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                ok(encoder.set_compute_pipeline_state(state));
                if *sized {
                    ok(encoder.set_threadgroup_memory_length(WORDS * 4, 0));
                    ok(encoder.set_threadgroup_memory_length(WORDS * 4, 1));
                }
                ok(encoder.set_buffer(Some(&out), 0, 0));
                ok(encoder.set_bytes(&past.to_le_bytes(), 1));
                ok(encoder.dispatch_threads([threads, 1, 1], [WORDS, 1, 1]));
                encoder.end_encoding();
                run(name, &command_buffer);
                let answers = contents.cast::<[u32; 4]>();
                for g in 0..threads {
                    // SAFETY: the buffer holds 16 bytes a thread, and its work completed.
                    let mut got = unsafe { answers.as_ptr().add(g as usize).read_volatile() };
                    // The word every store past an end writes.
                    if *sized && got[3] == 0xDEAD_BEEF {
                        got[3] = 0;
                    }
                    assert_eq!(
                        got,
                        words(g),
                        "{name}: {kernel}: thread {g}, stores {past} words past each end: its \
                         words, and the arena's load past the end"
                    );
                }
            }
            println!("{name}: stores past threadgroup memory changed no word of any threadgroup");
        });
    }
}
