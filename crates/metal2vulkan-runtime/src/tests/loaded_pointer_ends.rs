//! Fields read through a loaded `constant` pointer, up to the end of the memory it names, under a
//! device cfg on every device of the cfg's kind that imports host memory. The memory is pages whose
//! last byte is the last one the kernel loads, with a page after them that nothing may read, so on
//! a CPU device a read past the end ends the process. Thread `i` reads three words of element `i`,
//! which the translator reads from one address, and every word is its own; a null pointer's are
//! zeros.
//!
//! `llvm-as` assembles the kernel; without it the test skips visibly.

#[cfg(all(unix, any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::import::on_device::{releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, MemoryClass,
        Resource, ResourceUsage, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;

    /// Threads a dispatch, all in one threadgroup.
    const THREADS: u32 = 16;
    /// The bytes of an element, and the offsets of the words a thread reads of its own.
    const ELEMENT: usize = 48;
    const FIELDS: [usize; 3] = [4, 24, 36];

    /// The owned synthetic kernel: `out[i] = (e.x * 31 + e.y) * 31 + e.z` for the words `x`, `y`
    /// and `z` at [`FIELDS`] of `held->elements[i]`.
    const KERNEL: &str = r#"; Owned synthetic kernel.
source_filename = "loaded_pointer_ends.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @element_words(ptr addrspace(2) noundef %held, ptr addrspace(1) noundef %out, i32 noundef %i) {
  %elements = load ptr addrspace(2), ptr addrspace(2) %held, align 8
  %z = zext i32 %i to i64
  %p0 = getelementptr inbounds [48 x i8], ptr addrspace(2) %elements, i64 %z, i64 4
  %x = load i32, ptr addrspace(2) %p0, align 4
  %p1 = getelementptr inbounds [48 x i8], ptr addrspace(2) %elements, i64 %z, i64 24
  %y = load i32, ptr addrspace(2) %p1, align 4
  %p2 = getelementptr inbounds [48 x i8], ptr addrspace(2) %elements, i64 %z, i64 36
  %w = load i32, ptr addrspace(2) %p2, align 4
  %m = mul i32 %x, 31
  %a = add i32 %m, %y
  %n = mul i32 %a, 31
  %b = add i32 %n, %w
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %z
  store i32 %b, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @element_words, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// `len` bytes of pages of the test's own, and as many after them that nothing may read.
    struct Guarded {
        at: NonNull<u8>,
        len: usize,
    }

    impl Guarded {
        fn new(len: usize) -> Guarded {
            let (access, kind) = (
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            );
            // SAFETY: a new mapping, at an address the system takes.
            let pages = unsafe { libc::mmap(std::ptr::null_mut(), 2 * len, access, kind, -1, 0) };
            assert_ne!(pages, libc::MAP_FAILED, "pages");
            let at = NonNull::new(pages.cast::<u8>()).expect("pages");
            // SAFETY: the mapping's second half, which nothing uses.
            let kept = unsafe { libc::mprotect(at.add(len).as_ptr().cast(), len, libc::PROT_NONE) };
            assert_eq!(kept, 0, "the pages nothing may read");
            Guarded { at, len }
        }

        fn unmap(self) {
            // SAFETY: the mapping `new` made, which nothing uses any more.
            let unmapped = unsafe { libc::munmap(self.at.as_ptr().cast(), 2 * self.len) };
            assert_eq!(unmapped, 0, "the pages' unmap");
        }
    }

    /// Each thread's three words, the last thread's last one the memory's last, are those the
    /// memory holds, and through a null pointer they are zeros.
    #[test]
    fn every_device_reads_the_fields_behind_a_loaded_pointer_to_the_memory_s_end() {
        let bitcode = match llvm_assemble_text(KERNEL) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("loaded_pointer_ends: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("element_words").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device(Label::LoadedPointerEnds, |name, _, device| {
            let Some((_, alignment)) = device.core().imports.host.as_ref() else {
                println!("loaded_pointer_ends: {name}: imports no host memory");
                return;
            };
            let len = (64usize << 10).next_multiple_of(*alignment as usize);
            let pages = Guarded::new(len);
            for at in 0..len {
                // SAFETY: `at` is inside the pages, which nothing else uses.
                unsafe { pages.at.add(at).write((at * 7 + at / 256) as u8) };
            }
            let (release, released) = releasing();
            // SAFETY: the pages are the test's, mapped until it unmaps them after the release.
            let (elements, _) = unsafe { device.import_host_memory(pages.at, len as u64, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let named = (device.new_buffer(elements.id, 0, len as u64, None)).expect("a buffer");
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let out = |at: u64| {
                (device.new_buffer(block.id, at, 4 * u64::from(THREADS), None)).expect("a buffer")
            };
            let outs = [out(0), out(1024)];
            // The first element's offset: the last one's last word ends the pages.
            let first = len - (THREADS as usize - 1) * ELEMENT - FIELDS[2] - 4;
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            (encoder.use_resource(Resource::Buffer(&named), ResourceUsage::READ))
                .expect("the elements");
            let pointers = [named.gpu_address() + first as u64, 0];
            for (pointer, out) in pointers.iter().zip(&outs) {
                encoder
                    .set_bytes(&pointer.to_le_bytes(), 0)
                    .expect("the pointer");
                encoder.set_buffer(Some(out), 0, 1).expect("a buffer");
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])).expect("a dispatch");
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let word = |at: usize| {
                let bytes: [u8; 4] = std::array::from_fn(|k| {
                    // SAFETY: the word lies in the pages, which the test still maps.
                    unsafe { pages.at.add(at + k).read() }
                });
                u32::from_le_bytes(bytes)
            };
            let read = |out: &crate::Buffer, i: u32| {
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                unsafe {
                    contents
                        .as_ptr()
                        .cast::<u32>()
                        .add(i as usize)
                        .read_volatile()
                }
            };
            for i in 0..THREADS {
                let element = first + i as usize * ELEMENT;
                let want = FIELDS.iter().fold(0u32, |sum, field| {
                    sum.wrapping_mul(31).wrapping_add(word(element + field))
                });
                assert_eq!(read(&outs[0], i), want, "{name}: element {i}");
                assert_eq!(
                    read(&outs[1], i),
                    0,
                    "{name}: element {i} of a null pointer"
                );
            }
            println!("loaded_pointer_ends: {name}: {THREADS} elements to the memory's end");
            drop((named, elements));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            pages.unmap();
        });
    }
}
