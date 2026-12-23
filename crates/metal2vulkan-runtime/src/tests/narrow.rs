//! A narrow integer's mask over a signed clamp, under a device cfg on every device of the cfg's
//! kind: a kernel the translator compiles adds and subtracts two values sign-extended from 16 and
//! from 8 bits, clamps each result signed to exactly its width's range, truncates it and
//! zero-extends it. On every device the module clears the bits above each width with
//! `OpBitwiseAnd` by the width's mask, never `OpBitFieldUExtract(x, 0, N)`, which Intel's Windows
//! driver 101.2145 loses its device on (a driver's compiler dropped the mask after the clamp on
//! NVIDIA 615.71.09 on Ampere GA10x, which answered sign-extended words; 620.70.06 does not), and
//! every word is zero-extended.
//!
//! The same holds for two more shapes of a recording's narrow masks, each as an owned function:
//! a vertex function's `ushort` stage-in attributes, each masked at its load and then ANDed,
//! compared unsigned or compared for equality; and a kernel's `short2` conversion of a `float2`
//! (`air.convert.s.v2i16.f.v2f32`, clamped, then masked by one vector `OpBitwiseAnd`),
//! zero-extended. Its `ushort2` conversion of the same `float2` (`air.convert.u.v2i16.f.v2f32`)
//! takes no mask: the clamp ends at 65535, so no bit above the width is set, and the words are
//! zero-extended all the same.
//!
//! A kernel's unsigned conversions to float of `i8` and `i16` values, which the module converts as
//! their containers' signed values (`OpConvertSToF`), answer each value on every device, where the
//! container's bits above the width would be set without their masks: truncations of words with
//! those bits set, a wrapping add, multiply, subtract and shift left, an arithmetic shift right,
//! a byte load, a bitcast's lanes, and a `half` result; and a converted byte load compared with a
//! fractional threshold answers the comparison of its value.
//!
//! `llvm-as` assembles the functions; without it each test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{pass, run, state, target, Buffers};
    use crate::tests::labels::Label;
    use crate::tests::spirv_instructions;
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, DispatchType, Error,
        FunctionDescriptor, Library, MemoryClass, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, StageSource, TextureUsage,
    };
    use metal2vulkan::metal::VertexFormat;
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The edge values, as words: each lane reads its low 16 or 8 bits.
    const EDGES: [u32; 16] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_7ffe,
        0x0000_7fff,
        0x0000_8000,
        0x0000_8001,
        0x0000_ffff,
        0x0000_fffe,
        0x0000_007f,
        0x0000_0080,
        0x0000_00ff,
        0x0000_0081,
        0x0000_4000,
        0x0000_c000,
        0x0000_0040,
        0x0000_ffc0,
    ];

    /// The threads: every pair of edges.
    const THREADS: u32 = 256;

    /// The words each thread writes.
    const WORDS: u32 = 4;

    /// The owned synthetic kernel: thread `gid` reads edges `gid & 15` and `gid >> 4`, and writes
    /// their 16-bit sum clamped by `llvm.smin` then `llvm.smax`, their 16-bit difference clamped
    /// by `llvm.smax` then `llvm.smin`, and their 8-bit sum and difference clamped by
    /// `air.clamp.s.i32`, each truncated to its width and zero-extended.
    const KERNEL: &str = r#"; Owned synthetic kernel.
source_filename = "narrow_clamps.metal"

declare i32 @llvm.smin.i32(i32, i32)
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @air.clamp.s.i32(i32, i32, i32)

define void @narrow_clamps(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %gid) {
entry:
  %xi = and i32 %gid, 15
  %yi = lshr i32 %gid, 4
  %xw = zext i32 %xi to i64
  %yw = zext i32 %yi to i64
  %xp = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %xw
  %yp = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %yw
  %x = load i32, ptr addrspace(1) %xp, align 4
  %y = load i32, ptr addrspace(1) %yp, align 4
  %x16 = trunc i32 %x to i16
  %y16 = trunc i32 %y to i16
  %a16 = sext i16 %x16 to i32
  %b16 = sext i16 %y16 to i32
  %s16 = add nsw i32 %a16, %b16
  %s16a = call i32 @llvm.smin.i32(i32 %s16, i32 32767)
  %s16b = call i32 @llvm.smax.i32(i32 %s16a, i32 -32768)
  %s16t = trunc i32 %s16b to i16
  %s16z = zext i16 %s16t to i32
  %d16 = sub nsw i32 %a16, %b16
  %d16a = call i32 @llvm.smax.i32(i32 %d16, i32 -32768)
  %d16b = call i32 @llvm.smin.i32(i32 %d16a, i32 32767)
  %d16t = trunc i32 %d16b to i16
  %d16z = zext i16 %d16t to i32
  %x8 = trunc i32 %x to i8
  %y8 = trunc i32 %y to i8
  %a8 = sext i8 %x8 to i32
  %b8 = sext i8 %y8 to i32
  %s8 = add nsw i32 %a8, %b8
  %s8c = call i32 @air.clamp.s.i32(i32 %s8, i32 -128, i32 127)
  %s8t = trunc i32 %s8c to i8
  %s8z = zext i8 %s8t to i32
  %d8 = sub nsw i32 %a8, %b8
  %d8c = call i32 @air.clamp.s.i32(i32 %d8, i32 -128, i32 127)
  %d8t = trunc i32 %d8c to i8
  %d8z = zext i8 %d8t to i32
  %o = mul i32 %gid, 4
  %o0 = zext i32 %o to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %o0
  store i32 %s16z, ptr addrspace(1) %p0, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 1
  store i32 %d16z, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 2
  store i32 %s8z, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 3
  store i32 %d8z, ptr addrspace(1) %p3, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @narrow_clamps, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

    /// `x op y` of the low `bits` bits of two words, sign-extended, clamped to `bits` bits'
    /// range, its low `bits` bits zero-extended.
    fn clamped(x: u32, y: u32, bits: u32, sub: bool) -> u32 {
        let low = |w: u32| i64::from((w << (32 - bits)) as i32 >> (32 - bits));
        let (a, b) = (low(x), low(y));
        let half = 1i64 << (bits - 1);
        let v = if sub { a - b } else { a + b }.clamp(-half, half - 1);
        (v as u32) & ((1u32 << bits) - 1)
    }

    /// The four words of thread `gid`.
    fn want(gid: u32) -> [u32; 4] {
        let (x, y) = (EDGES[(gid & 15) as usize], EDGES[(gid >> 4) as usize]);
        [
            clamped(x, y, 16, false),
            clamped(x, y, 16, true),
            clamped(x, y, 8, false),
            clamped(x, y, 8, true),
        ]
    }

    /// The extracts of `words` (`OpBitFieldUExtract`), and its `OpBitwiseAnd`s by a constant
    /// 16-bit or 8-bit mask, a scalar or a vector of them.
    fn masks(words: &[u32]) -> (usize, usize) {
        const CONSTANT: u32 = 43;
        const CONSTANT_COMPOSITE: u32 = 44;
        const BITWISE_AND: u32 = 199;
        const BIT_FIELD_U_EXTRACT: u32 = 203;
        let mut narrow = std::collections::BTreeSet::new();
        let (mut extracts, mut ands) = (0, 0);
        for inst in spirv_instructions(words) {
            match inst[0] & 0xffff {
                CONSTANT if inst.len() == 4 && [0xffff, 0xff].contains(&inst[3]) => {
                    narrow.insert(inst[2]);
                }
                CONSTANT_COMPOSITE
                    if inst.len() > 3 && inst[3..].iter().all(|c| narrow.contains(c)) =>
                {
                    narrow.insert(inst[2]);
                }
                BIT_FIELD_U_EXTRACT => extracts += 1,
                BITWISE_AND if inst[3..5].iter().any(|v| narrow.contains(v)) => ands += 1,
                _ => {}
            }
        }
        (extracts, ands)
    }

    /// The kernel, translated, clears its narrow results' high bits by masks and answers every word
    /// zero-extended on every device.
    #[test]
    fn every_device_zero_extends_a_narrow_clamped_sum() {
        let bitcode = match llvm_assemble_text(KERNEL) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("narrow_clamps: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("narrow_clamps").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let out_len = u64::from(THREADS * WORDS * 4);
        each_device(Label::NarrowClamps, |name, _, device| {
            let pipeline = (device.core().translator)
                .compile_compute_pipeline(&descriptor, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (extracts, ands) = masks(&pipeline.stage.spirv);
            assert!(ands >= 4, "{name}: {ands} masks by a narrow width's bits");
            assert_eq!(extracts, 0, "{name}: {extracts} extracts");
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = device
                .take_block(MemoryClass::Shared, 2 * out_len)
                .expect("a Shared block");
            let input = device
                .new_buffer(block.id, 0, 64, Some(0))
                .expect("the input");
            let output = device
                .new_buffer(block.id, out_len, out_len, Some(0))
                .expect("the output");
            let edges: Vec<u8> = EDGES.iter().flat_map(|w| w.to_le_bytes()).collect();
            let contents = input.contents().expect("a Shared buffer");
            // SAFETY: the 64 bytes lie in the buffer, which is alive, and no GPU work uses it.
            unsafe {
                std::ptr::copy_nonoverlapping(edges.as_ptr(), contents.as_ptr(), edges.len())
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&input), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&output), 0, 1).expect("a buffer");
            encoder
                .dispatch_threads([THREADS, 1, 1], [64, 1, 1])
                .expect("a dispatch");
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = output.contents().expect("a Shared buffer");
            let mut wrong = 0;
            let mut first = None;
            for gid in 0..THREADS {
                for (k, w) in want(gid).into_iter().enumerate() {
                    let at = (gid * WORDS) as usize + k;
                    // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                    let got = unsafe { contents.as_ptr().cast::<u32>().add(at).read_unaligned() };
                    if got != w {
                        wrong += 1;
                        first.get_or_insert((gid, k, got, w));
                    }
                }
            }
            assert_eq!(wrong, 0, "{name}: words differ, the first {first:x?}");
            println!(
                "{name}: narrow clamps zero-extended over {THREADS} threads, {} words",
                THREADS * WORDS
            );
        });
    }

    /// The owned synthetic vertex function: vertex `vid` reads three `ushort` attributes and
    /// writes `a & 0x8001`, `b > 0x7fff`, `c == 0xffff` and `a`, each as a word, to the four
    /// words of `out[vid]`. Its state's rasterization is disabled.
    const VERTEX: &str = r#"; Owned synthetic vertex function.
source_filename = "narrow_attributes.metal"

define void @narrow_attributes(i16 %a, i16 %b, i16 %c, ptr addrspace(1) %out, i32 %vid) {
entry:
  %am = and i16 %a, -32767
  %w0 = zext i16 %am to i32
  %gt = icmp ugt i16 %b, 32767
  %w1 = zext i1 %gt to i32
  %eq = icmp eq i16 %c, -1
  %w2 = zext i1 %eq to i32
  %w3 = zext i16 %a to i32
  %o = mul i32 %vid, 4
  %o0 = zext i32 %o to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %o0
  store i32 %w0, ptr addrspace(1) %p0, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 1
  store i32 %w1, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 2
  store i32 %w2, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 3
  store i32 %w3, ptr addrspace(1) %p3, align 4
  ret void
}

!air.vertex = !{!0}
!0 = !{ptr @narrow_attributes, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"ushort", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"ushort", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.vertex_input", !"air.location_index", i32 2, i32 1, !"air.arg_type_name", !"ushort", !"air.arg_name", !"c"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!7 = !{i32 4, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
"#;

    /// Attribute `k` of vertex `v`: edge `(v + 5 k) % 16`'s low 16 bits.
    fn attribute(v: u32, k: u32) -> u32 {
        EDGES[((v + 5 * k) % 16) as usize] & 0xffff
    }

    /// The vertex function, translated, clears each `ushort` attribute's high bits by a mask and
    /// answers every word on every device: the attributes are `UShort`s, each in a 4-byte
    /// element of one buffer, and a draw of 16 points runs the function once per vertex.
    #[test]
    fn every_device_masks_a_narrow_vertex_attribute() {
        let bitcode = match llvm_assemble_text(VERTEX) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("narrow_attributes: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("narrow_attributes").expect("the function");
        let mut d =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        let mut vertex = VertexDescriptor::new();
        for k in 0..3u32 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::UShort, 4 * k, 1);
            vertex.attributes.insert(k, attribute);
        }
        vertex
            .layouts
            .insert(1, VertexBufferLayoutDescriptor::new(Some(12)));
        d.vertex_descriptor = Some(vertex);
        const VERTICES: u32 = 16;
        let elements: Vec<u8> = (0..VERTICES)
            .flat_map(|v| (0..3).flat_map(move |k| attribute(v, k).to_le_bytes()))
            .collect();
        each_device(Label::NarrowAttributes, |name, _, device| {
            let pipeline = (device.core().translator)
                .compile_render_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (extracts, ands) = masks(&pipeline.stages[0].spirv);
            assert!(ands >= 3, "{name}: {ands} masks by a narrow width's bits");
            assert_eq!(extracts, 0, "{name}: {extracts} extracts");
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let attributes = buffers.of(&device, &elements);
            let out = buffers.of(&device, &[0u8; (VERTICES * 16) as usize]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&out), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&attributes), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Point, 0, VERTICES, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds four words per vertex, which the finished draw wrote and
            // whose writes reach the host.
            let words = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 4 * VERTICES as usize)
            };
            let want: Vec<u32> = (0..VERTICES)
                .flat_map(|v| {
                    let (a, b, c) = (attribute(v, 0), attribute(v, 1), attribute(v, 2));
                    [a & 0x8001, u32::from(b > 0x7fff), u32::from(c == 0xffff), a]
                })
                .collect();
            assert_eq!(words, want, "{name}: the words");
            println!("{name}: {VERTICES} vertices' ushort attributes masked by ANDs, {ands}");
        });
    }

    /// The owned synthetic kernel: thread `gid` converts `in[gid]`, a `float2`, to a `ushort2`
    /// (`air.convert.u.v2i16.f.v2f32`) and to a `short2` (`air.convert.s.v2i16.f.v2f32`), and
    /// writes each zero-extended: four words of `out`, the `ushort2`'s first.
    const CONVERT: &str = r#"; Owned synthetic kernel.
source_filename = "narrow_conversions.metal"

declare <2 x i16> @air.convert.u.v2i16.f.v2f32(<2 x float>)
declare <2 x i16> @air.convert.s.v2i16.f.v2f32(<2 x float>)

define void @narrow_conversions(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %gid) {
entry:
  %w = zext i32 %gid to i64
  %p = getelementptr inbounds <2 x float>, ptr addrspace(1) %in, i64 %w
  %x = load <2 x float>, ptr addrspace(1) %p, align 8
  %c = call <2 x i16> @air.convert.u.v2i16.f.v2f32(<2 x float> %x)
  %z = zext <2 x i16> %c to <2 x i32>
  %q = getelementptr inbounds <4 x i32>, ptr addrspace(1) %out, i64 %w
  store <2 x i32> %z, ptr addrspace(1) %q, align 8
  %s = call <2 x i16> @air.convert.s.v2i16.f.v2f32(<2 x float> %x)
  %y = zext <2 x i16> %s to <2 x i32>
  %r = getelementptr inbounds <2 x i32>, ptr addrspace(1) %q, i64 1
  store <2 x i32> %y, ptr addrspace(1) %r, align 8
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @narrow_conversions, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint2", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

    /// Values in `ushort`'s range, then negative ones and ones past either range, which saturate;
    /// each exact as a `float`, fractions among them.
    const FLOATS: [f32; 32] = [
        0.0, 0.5, 1.0, 1.75, 3.0, 7.5, 100.0, 255.5, 256.0, 1234.75, 32767.75, 32768.0, 40000.25,
        65000.0, 65534.5, 65535.0, -0.5, -1.0, -1.75, -2.0, -128.25, -255.5, -256.0, -32767.5,
        -32768.0, -32769.0, -65536.0, -3.0e9, 65535.75, 65536.0, 70000.0, 3.0e9,
    ];

    /// The kernel, translated, clears the high bits of the `short2`'s lanes, sign-extended by the
    /// clamp, by one vector mask, takes none for the `ushort2`, whose clamp leaves none set, and
    /// answers every word of both, the value truncated toward zero and saturated, on every device.
    #[test]
    fn every_device_zero_extends_a_narrow_vector_conversion() {
        let bitcode = match llvm_assemble_text(CONVERT) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("narrow_conversions: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("narrow_conversions").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let threads = (FLOATS.len() / 2) as u32;
        let len = (FLOATS.len() * 8) as u64;
        each_device(Label::NarrowConversions, |name, _, device| {
            let pipeline = (device.core().translator)
                .compile_compute_pipeline(&descriptor, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (extracts, ands) = masks(&pipeline.stage.spirv);
            assert_eq!(
                ands, 1,
                "{name}: masks by a narrow width's bits, the `short2`'s alone"
            );
            assert_eq!(extracts, 0, "{name}: {extracts} extracts");
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let bytes: Vec<u8> = FLOATS.iter().flat_map(|x| x.to_le_bytes()).collect();
            let input = buffers.of(&device, &bytes);
            let output = buffers.of(&device, &vec![0u8; len as usize]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&input), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&output), 0, 1).expect("a buffer");
            encoder
                .dispatch_threads([threads, 1, 1], [threads, 1, 1])
                .expect("a dispatch");
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = output.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds two words per value, which the finished dispatch wrote.
            let words = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 2 * FLOATS.len())
            };
            // Rust's casts truncate toward zero and saturate too.
            let want: Vec<u32> = (FLOATS.chunks(2))
                .flat_map(|x| {
                    let signed = |x: f32| u32::from((x as i16) as u16);
                    let (a, b) = (x[0], x[1]);
                    [
                        u32::from(a as u16),
                        u32::from(b as u16),
                        signed(a),
                        signed(b),
                    ]
                })
                .collect();
            assert_eq!(words, want, "{name}: the words");
            println!(
                "{name}: {} floats converted to ushort and to short, masked by ANDs, {ands}",
                FLOATS.len()
            );
        });
    }

    /// Words with bits set above 8 and above 16 bits among them: each lane reads its low 8 or 16
    /// bits, and the byte loads read their bytes, `0x80` to `0xff` among them.
    const WIDE: [u32; 16] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_007f,
        0x0000_0080,
        0x0000_00ff,
        0x0000_01ff,
        0x0000_0181,
        0x0000_7fff,
        0x0000_8000,
        0x0000_ffff,
        0x0001_ffff,
        0xffff_ff80,
        0xffff_ffff,
        0x1234_5678,
        0x8000_0801,
        0x0000_c0fe,
    ];

    /// The words each thread of the unsigned conversions writes.
    const CONVERTED_WORDS: u32 = 12;

    /// The owned synthetic kernel: thread `gid` reads words `x = in[gid & 15]` and
    /// `y = in[gid >> 4]` and byte `gid & 63` of `in`, and writes twelve words to
    /// `out[12 gid..]`: the `float` by `uitofp` of `i8` `x`, `x + y`, `x * y` and `x >> 1`
    /// (arithmetic), of `i16` `x`, `x - y` and `x << 4`, and of the byte; whether the byte's
    /// `float` is above 127.5; `uitofp` of `x` as `<2 x i16>`, two `float`s; and the `half` of
    /// `i16` `x + y`, in the last word's low half.
    const UNSIGNED_FLOATS: &str = r#"; Owned synthetic kernel.
source_filename = "narrow_floats.metal"

define void @narrow_floats(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %gid) {
entry:
  %xi = and i32 %gid, 15
  %yi = lshr i32 %gid, 4
  %xw = zext i32 %xi to i64
  %yw = zext i32 %yi to i64
  %xp = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %xw
  %yp = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %yw
  %x = load i32, ptr addrspace(1) %xp, align 4
  %y = load i32, ptr addrspace(1) %yp, align 4
  %x8 = trunc i32 %x to i8
  %y8 = trunc i32 %y to i8
  %x16 = trunc i32 %x to i16
  %y16 = trunc i32 %y to i16
  %f0 = uitofp i8 %x8 to float
  %s8 = add i8 %x8, %y8
  %f1 = uitofp i8 %s8 to float
  %m8 = mul i8 %x8, %y8
  %f2 = uitofp i8 %m8 to float
  %a8 = ashr i8 %x8, 1
  %f3 = uitofp i8 %a8 to float
  %f4 = uitofp i16 %x16 to float
  %d16 = sub i16 %x16, %y16
  %f5 = uitofp i16 %d16 to float
  %l16 = shl i16 %x16, 4
  %f6 = uitofp i16 %l16 to float
  %bi = and i32 %gid, 63
  %bw = zext i32 %bi to i64
  %bp = getelementptr inbounds i8, ptr addrspace(1) %in, i64 %bw
  %b = load i8, ptr addrspace(1) %bp, align 1
  %f7 = uitofp i8 %b to float
  %gt = fcmp ogt float %f7, 1.275000e+02
  %w8 = zext i1 %gt to i32
  %v = bitcast i32 %x to <2 x i16>
  %fv = uitofp <2 x i16> %v to <2 x float>
  %s16 = add i16 %x16, %y16
  %h = uitofp i16 %s16 to half
  %o = mul i32 %gid, 12
  %o0 = zext i32 %o to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %o0
  store float %f0, ptr addrspace(1) %p0, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 1
  store float %f1, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 2
  store float %f2, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 3
  store float %f3, ptr addrspace(1) %p3, align 4
  %p4 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 4
  store float %f4, ptr addrspace(1) %p4, align 4
  %p5 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 5
  store float %f5, ptr addrspace(1) %p5, align 4
  %p6 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 6
  store float %f6, ptr addrspace(1) %p6, align 4
  %p7 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 7
  store float %f7, ptr addrspace(1) %p7, align 4
  %p8 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 8
  store i32 %w8, ptr addrspace(1) %p8, align 4
  %p9 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 9
  store <2 x float> %fv, ptr addrspace(1) %p9, align 4
  %p11 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 11
  store half %h, ptr addrspace(1) %p11, align 2
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @narrow_floats, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

    /// The bits of the `half` nearest integer `v` (below `2^16`), ties to even, and of the
    /// infinity past the largest `half`.
    fn half_bits(v: u32) -> u32 {
        if v == 0 {
            return 0;
        }
        let top = 31 - v.leading_zeros();
        let (mut m, mut e) = (v << 10 >> top, top);
        if top > 10 {
            let shift = top - 10;
            let (rest, tie) = (v & ((1 << shift) - 1), 1 << (shift - 1));
            m = v >> shift;
            if rest > tie || (rest == tie && m & 1 == 1) {
                m += 1;
            }
            if m == 1 << 11 {
                m >>= 1;
                e += 1;
            }
        }
        if e > 15 {
            return 0x7c00;
        }
        ((e + 15) << 10) | (m & 0x3ff)
    }

    /// The twelve words of thread `gid`, each conversion of the low 8 or 16 bits alone.
    fn converted(gid: u32) -> [u32; 12] {
        let (x, y) = (WIDE[(gid & 15) as usize], WIDE[(gid >> 4) as usize]);
        let (x8, y8, x16, y16) = (x as u8, y as u8, x as u16, y as u16);
        let byte = WIDE[((gid & 63) / 4) as usize].to_le_bytes()[(gid % 4) as usize];
        let f = |v: f32| v.to_bits();
        [
            f(f32::from(x8)),
            f(f32::from(x8.wrapping_add(y8))),
            f(f32::from(x8.wrapping_mul(y8))),
            f(f32::from(((x8 as i8) >> 1) as u8)),
            f(f32::from(x16)),
            f(f32::from(x16.wrapping_sub(y16))),
            f(f32::from(x16 << 4)),
            f(f32::from(byte)),
            u32::from(f32::from(byte) > 127.5),
            f(f32::from(x16)),
            f(f32::from((x >> 16) as u16)),
            half_bits(u32::from(x16.wrapping_add(y16))),
        ]
    }

    /// The `OpConvertSToF`s and `OpConvertUToF`s of `words`.
    fn int_to_float(words: &[u32]) -> (usize, usize) {
        const CONVERT_S_TO_F: u32 = 111;
        const CONVERT_U_TO_F: u32 = 112;
        let (mut signed, mut unsigned) = (0, 0);
        for inst in spirv_instructions(words) {
            match inst[0] & 0xffff {
                CONVERT_S_TO_F => signed += 1,
                CONVERT_U_TO_F => unsigned += 1,
                _ => {}
            }
        }
        (signed, unsigned)
    }

    /// The kernel, translated, converts its narrow unsigned integers as signed containers, with
    /// no `OpConvertUToF`, and answers each conversion of the low bits alone on every device,
    /// where a container bit above the width, the sign bit among them, would answer another
    /// `float` (`0x1ff` as `i8` is 255, never 511 or -1) and a byte of `0x80` or more a negative
    /// one.
    #[test]
    fn every_device_converts_a_narrow_unsigned_integer_to_its_value() {
        let bitcode = match llvm_assemble_text(UNSIGNED_FLOATS) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("narrow_floats: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("narrow_floats").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let out_len = (THREADS * CONVERTED_WORDS * 4) as usize;
        each_device(Label::NarrowFloats, |name, _, device| {
            let pipeline = (device.core().translator)
                .compile_compute_pipeline(&descriptor, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (signed, unsigned) = int_to_float(&pipeline.stage.spirv);
            assert!(signed > 0, "{name}: no OpConvertSToF");
            assert_eq!(unsigned, 0, "{name}: {unsigned} OpConvertUToF");
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let bytes: Vec<u8> = WIDE.iter().flat_map(|w| w.to_le_bytes()).collect();
            let input = buffers.of(&device, &bytes);
            let output = buffers.of(&device, &vec![0u8; out_len]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&input), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&output), 0, 1).expect("a buffer");
            encoder
                .dispatch_threads([THREADS, 1, 1], [64, 1, 1])
                .expect("a dispatch");
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = output.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds twelve words per thread, which the finished dispatch wrote.
            let words =
                unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), out_len / 4) };
            let mut wrong = 0;
            let mut first = None;
            for gid in 0..THREADS {
                for (k, want) in converted(gid).into_iter().enumerate() {
                    let got = words[(gid * CONVERTED_WORDS) as usize + k];
                    if got != want {
                        wrong += 1;
                        first.get_or_insert((gid, k, got, want));
                    }
                }
            }
            assert_eq!(
                wrong, 0,
                "{name}: words differ, the first (thread, word, got, want) {first:x?}"
            );
            println!(
                "{name}: {} narrow unsigned conversions to float over {THREADS} threads, \
                 {signed} OpConvertSToF, no OpConvertUToF",
                THREADS * (CONVERTED_WORDS - 1)
            );
        });
    }
}
