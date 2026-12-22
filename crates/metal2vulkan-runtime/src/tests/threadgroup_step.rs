//! A kernel that reaches a little past the threadgroup memory length its encoder sets, on every
//! device of the cfg's kind: 64 threads write every word up to `n`, wait, and copy out words
//! another thread wrote. At a length of 4,112 bytes and `n` words of 4,352, which lie in one step
//! of 512 bytes, each word is right, in a direct dispatch and an indirect one. A length whose step
//! passes the device's threadgroup memory runs as the program set it. The kernel is LLVM text
//! written here (`llvm-as`); without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{run, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const THREADS: u32 = 64;
    const GROUPS: u32 = 48;
    /// The step, a length a little past one, and what the kernel reaches with it, in bytes.
    const STEP: u32 = 512;
    const LENGTH: u32 = 4112;
    const REACHED: u32 = 4352;

    /// `t` the thread's place in its threadgroup, `g` the threadgroup, `n` the words: thread `t`
    /// writes `(g << 16) + w + 1` to each word `w` of `%a` whose remainder by 64 is `t`, then
    /// copies the words of remainder `t + 1` to `out[g * n + w]`, each times a 1 it wrote to the
    /// kernel's own four words.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@own = internal addrspace(3) global [4 x i32] undef, align 4

define void @step(ptr addrspace(3) %a, ptr addrspace(1) %out, ptr addrspace(2) %words, i32 %t, i32 %g) {
entry:
  %n = load i32, ptr addrspace(2) %words, align 4
  %high = shl i32 %g, 16
  %t4 = and i32 %t, 3
  %po = getelementptr inbounds [4 x i32], ptr addrspace(3) @own, i32 0, i32 %t4
  store i32 1, ptr addrspace(3) %po, align 4
  br label %write

write:
  %w = phi i32 [ %t, %entry ], [ %w2, %wrote ]
  %more = icmp ult i32 %w, %n
  br i1 %more, label %wrote, label %wait

wrote:
  %w1 = add i32 %w, 1
  %v = add i32 %high, %w1
  %pw = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %w
  store i32 %v, ptr addrspace(3) %pw, align 4
  %w2 = add i32 %w, 64
  br label %write

wait:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %one = load i32, ptr addrspace(3) %po, align 4
  %t1 = add i32 %t, 1
  %next = and i32 %t1, 63
  %base = mul i32 %g, %n
  br label %read

read:
  %r = phi i32 [ %next, %wait ], [ %r2, %copy ]
  %left = icmp ult i32 %r, %n
  br i1 %left, label %copy, label %done

copy:
  %pr = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %r
  %x = load i32, ptr addrspace(3) %pr, align 4
  %y = mul i32 %x, %one
  %at = add i32 %base, %r
  %q = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %at
  store i32 %y, ptr addrspace(1) %q, align 4
  %r2 = add i32 %r, 64
  br label %read

done:
  ret void
}

declare void @air.wg.barrier(i32, i32)

!air.kernel = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @step, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"words"}
!6 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    #[test]
    fn every_device_gives_a_kernel_the_step_its_threadgroup_length_lies_in() {
        let bitcode = match llvm_assemble_text(KERNEL) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("step: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("step").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device(Label::ThreadgroupStep, |name, _, device| {
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // All the device's threadgroup memory beside the kernel's own 16 bytes, less than a
            // step below it: the kernel reaches none past it.
            let most = device.core().limits.max_shared_memory / 16 * 16 - 16;
            assert_ne!(most % STEP, 0, "{name}");
            let bytes = u64::from(GROUPS * most.max(REACHED));
            let mut buffers = Buffers::sized(&device, bytes + 256);
            let grid = GROUPS.to_le_bytes();
            let one = 1_u32.to_le_bytes();
            let arguments = buffers.of(&device, &[grid, one, one].concat());
            let out = buffers.of(&device, &vec![0xEE; bytes as usize]);
            let contents = out.contents().expect("a Shared buffer").cast::<u32>();
            let queue = device.new_command_queue(1).expect("a queue");
            for (length, reached, indirect) in [
                (LENGTH, REACHED, false),
                (LENGTH, REACHED, true),
                (most, most, false),
            ] {
                let n = reached / 4;
                // SAFETY: the buffer is alive, `bytes` long, and no work reaches it.
                unsafe {
                    contents
                        .as_ptr()
                        .cast::<u8>()
                        .write_bytes(0xEE, bytes as usize)
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                (encoder.set_threadgroup_memory_length(length, 0)).expect("a length");
                encoder.set_buffer(Some(&out), 0, 0).expect("a buffer");
                encoder.set_bytes(&n.to_le_bytes(), 1).expect("the words");
                let size = [THREADS, 1, 1];
                match indirect {
                    true => encoder.dispatch_threadgroups_with_indirect_buffer(&arguments, 0, size),
                    false => encoder.dispatch_threadgroups([GROUPS, 1, 1], size),
                }
                .unwrap_or_else(|error| panic!("{name}: {length} bytes: {error}"));
                encoder.end_encoding();
                run(name, &command_buffer);
                let word = |g: u32, w: u32| {
                    // SAFETY: `g * n + w` is a word of the buffer, and its work completed.
                    unsafe { contents.as_ptr().add((g * n + w) as usize).read_volatile() }
                };
                let wrong = (0..GROUPS)
                    .flat_map(|g| (0..n).map(move |w| (g, w)))
                    .filter(|&(g, w)| word(g, w) != (g << 16) + w + 1);
                assert_eq!(
                    wrong.count(),
                    0,
                    "{name}: {length} bytes set, {reached} reached, indirect {indirect}: wrong \
                     words of {}",
                    GROUPS * n
                );
            }
            println!("{name}: lengths of {LENGTH} and {most} bytes answered every word reached");
        });
    }
}
