//! A shader's own 64-bit adds of constants in `[2^31, 2^32)`, which fit in 32 bits and read as
//! negative there: the translator adds each by words, the carry into the high word, and every
//! device answers the 64-bit sums, with and without a carry out of the low word.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{dispatched, each_device};
    use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, MemoryClass, StageSource};
    use metal2vulkan_devtools::llvm_assemble_text;

    const BIT: u64 = 1 << 31;
    const TOP: u64 = 1 << 32;

    /// The operands: about each word's boundary, of a high word of 0, 1, `2^31` and all ones.
    fn operands() -> Vec<u64> {
        let lows = [0, 1, BIT - 1, BIT, BIT + 1, TOP - 2, TOP - 1];
        (lows.iter())
            .flat_map(|low| [0, 1, BIT, TOP - 1].map(|high| high << 32 | low))
            .collect()
    }

    /// What thread `t` stores for its operand `x`, in the order of [`SUMS`]'s stores.
    fn sums(x: u64) -> [u64; 6] {
        [
            x.wrapping_add(BIT),
            x.wrapping_add(TOP - 1),
            x.wrapping_sub(BIT),
            x.wrapping_sub(TOP - 1),
            x.wrapping_add(BIT + 1),
            x.wrapping_add(7),
        ]
    }

    /// The owned synthetic kernel: thread `t` reads the `ulong` `in[t]` and stores its six sums at
    /// `out[6 * t]`: two adds, two subtractions, and a `ulong2` whose first lane alone adds such a
    /// constant.
    const SUMS: &str = r#"; Owned synthetic kernel.
source_filename = "word_sums.metal"

define void @word_sums(ptr addrspace(1) %out, ptr addrspace(1) %in, i32 %t) {
entry:
  %w = zext i32 %t to i64
  %pi = getelementptr inbounds i64, ptr addrspace(1) %in, i64 %w
  %x = load i64, ptr addrspace(1) %pi, align 8
  %a = add i64 %x, 2147483648
  %b = add i64 %x, 4294967295
  %c = sub i64 %x, 2147483648
  %d = sub i64 %x, 4294967295
  %v0 = insertelement <2 x i64> undef, i64 %x, i64 0
  %v1 = insertelement <2 x i64> %v0, i64 %x, i64 1
  %e = add <2 x i64> %v1, <i64 2147483649, i64 7>
  %e0 = extractelement <2 x i64> %e, i64 0
  %e1 = extractelement <2 x i64> %e, i64 1
  %at = mul i64 %w, 6
  %p0 = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %at
  %p1 = getelementptr inbounds i64, ptr addrspace(1) %p0, i64 1
  %p2 = getelementptr inbounds i64, ptr addrspace(1) %p0, i64 2
  %p3 = getelementptr inbounds i64, ptr addrspace(1) %p0, i64 3
  %p4 = getelementptr inbounds i64, ptr addrspace(1) %p0, i64 4
  %p5 = getelementptr inbounds i64, ptr addrspace(1) %p0, i64 5
  store i64 %a, ptr addrspace(1) %p0, align 8
  store i64 %b, ptr addrspace(1) %p1, align 8
  store i64 %c, ptr addrspace(1) %p2, align 8
  store i64 %d, ptr addrspace(1) %p3, align 8
  store i64 %e0, ptr addrspace(1) %p4, align 8
  store i64 %e1, ptr addrspace(1) %p5, align 8
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @word_sums, !1, !2}
!1 = !{}
!2 = !{!10, !11, !12}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"out"}
!11 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"in"}
!12 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
"#;

    #[test]
    fn every_device_adds_a_constant_that_reads_negative_in_32_bits_to_a_ulong() {
        let bitcode = llvm_assemble_text(SUMS);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("word_sums").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let operands = operands();
        let want: Vec<u64> = operands.iter().flat_map(|&x| sums(x)).collect();
        each_device(|name, _, device| {
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (in_len, out_len) = (operands.len() as u64 * 8, want.len() as u64 * 8);
            let [input, output] = [in_len, out_len].map(|len| {
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a Shared block");
                (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer")
            });
            let from = input.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds `operands`' bytes, is alive, and nothing else reaches them.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    operands.as_ptr(),
                    from.as_ptr().cast(),
                    operands.len(),
                );
            }
            dispatched(name, &device, &state, |encoder| {
                encoder.set_buffer(Some(&output), 0, 0)?;
                encoder.set_buffer(Some(&input), 0, 1)?;
                encoder.dispatch_threads([operands.len() as u32, 1, 1], [8, 1, 1])
            });
            let contents = output.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds `want.len()` `u64`s, is alive, and its work completed.
            let got: Vec<u64> = (0..want.len())
                .map(|i| unsafe { contents.as_ptr().cast::<u64>().add(i).read_unaligned() })
                .collect();
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                let x = operands[i / 6];
                assert_eq!(
                    got,
                    want,
                    "{name}: sum {} of {x:#x}: {got:#x}, not {want:#x}",
                    i % 6
                );
            }
            println!("{name}: {} sums of {} operands", want.len(), operands.len());
        });
    }
}
