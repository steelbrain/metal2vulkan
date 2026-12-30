//! A texture over a buffer in an image of its own (`crate::over`) and the buffer, both declared read
//! and written (`use_resource`) by an encoder whose functions write no texture: under a device cfg,
//! on every device of the cfg's kind. A declaration says what a function may reach, and the function
//! itself that it leaves the texture as it was, so the words it writes through the buffer's address
//! stand: the image is not copied back over them.
//!
//! A kernel that reads the texture through a handle of an `access::read_write` texture and writes the
//! words; an execution of an indirect command buffer whose kernel writes them alone; and an
//! execution whose draw's fragment function does. What reads is a kernel, through the buffer's
//! address, in the same command buffer or in the one behind it in its submission.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device_in_both_forms, finished, ran};
    use crate::tests::copy_over::on_device::{
        copied_at, over_at, own_pitch, pitch, DECLARED, HEIGHT, LEN, WIDTH,
    };
    use crate::tests::draw::on_device::{
        bytes_of, first_words, kernel_state, library, pass, stage, state, target, write, Buffers,
    };
    use crate::tests::indirect::on_device::{commands, ok, words};
    use crate::tests::skips::other_form;
    use crate::tests::storage_element::on_device::place_id;
    use crate::{
        ColorAttachmentDescriptor, CommandBuffer, ComputePipelineDescriptor, CullMode, Device,
        DispatchType, IndexClass, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
        IndirectCommandType, Library, PixelFormat, PrimitiveType, RenderPipelineDescriptor,
        Resource, ResourceUsage, TextureUsage,
    };
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble_text};

    /// Two kernels and a fragment function of an argument buffer that holds a
    /// `texture2d<float, access::read_write>` and a `device uint *`. `image_beside` reads texel
    /// `(i, 1)`, and stores `(i + 1) * 0x01010101` at word `i`, 7 where the red it read is 2, which
    /// no texel of the format holds; `image_apart` stores the same and reads no texture;
    /// `image_drawn` stores `0x01010101` at word 0.
    pub(crate) const STORES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
%struct.Both = type { %struct.T, ptr addrspace(1) }

define void @image_beside(ptr addrspace(2) %r, i32 %i) {
entry:
  %pt = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %pp = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 1
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %at = insertelement <2 x i32> <i32 undef, i32 1>, i32 %i, i64 0
  %r0 = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue { <4 x float>, i8 } %r0, 0
  %red = extractelement <4 x float> %v, i64 0
  %two = fcmp oeq float %red, 2.0
  %n = add i32 %i, 1
  %m = mul i32 %n, 16843009
  %word = select i1 %two, i32 7, i32 %m
  %w = zext i32 %i to i64
  %to = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %w
  store i32 %word, ptr addrspace(1) %to, align 4
  ret void
}

define void @image_apart(ptr addrspace(2) %r, i32 %i) {
entry:
  %pp = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 1
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  %n = add i32 %i, 1
  %m = mul i32 %n, 16843009
  %w = zext i32 %i to i64
  %to = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %w
  store i32 %m, ptr addrspace(1) %to, align 4
  ret void
}

define <4 x float> @image_drawn(ptr addrspace(2) %r) {
entry:
  %pp = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 1
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  store i32 16843009, ptr addrspace(1) %p, align 4
  ret <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !1}
!air.fragment = !{!2}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @image_beside, !3, !4}
!1 = !{ptr @image_apart, !3, !4}
!2 = !{ptr @image_drawn, !5, !6}
!3 = !{}
!4 = !{!7, !8}
!5 = !{!9}
!6 = !{!7}
!7 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !10, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Both", !"air.arg_name", !"r"}
!8 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!9 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!10 = !{i32 0, i32 8, i32 0, !"texture2d<float, read_write>", !"t", !"air.indirect_argument", !11, i32 8, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !12}
!11 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"t"}
!12 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// Every byte of the buffer before a row's writes.
    const OLD: u8 = 0x5a;

    /// The first texture index the test grants.
    const FIRST: u32 = 5300;

    /// The command that writes the words.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Writer {
        /// A dispatch whose kernel reads the texture through a handle that may write it.
        Reads,
        /// An execution of a dispatch.
        Commands,
        /// An execution of a draw.
        Drawn,
    }

    /// One command of `types`, which inherits the encoder's state and buffers; `None` on a device
    /// that takes no indirect command buffer.
    fn one_command(
        name: &str,
        device: &Device,
        types: IndirectCommandType,
    ) -> Option<IndirectCommandBuffer> {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = types;
        d.inherit_pipeline_state = true;
        d.inherit_buffers = true;
        let commands = commands(name, device, &d, 1)?;
        commands.reset(0..1).expect("a reset");
        Some(commands)
    }

    #[test]
    fn every_device_keeps_words_written_beside_a_texture_declared_written() {
        let assembled =
            |text: &str| Library::from_air(&llvm_assemble_text(text)).expect("a library");
        let (stores, declared) = (assembled(STORES), assembled(DECLARED));
        let strips = library(&fixtures_dir().join("shader_programs/strip_restarts.ll"));
        each_device_in_both_forms(|name, _, device| {
            let reads = kernel_state(&device, &stores, "image_beside");
            let load = kernel_state(&device, &declared, "declared_load");
            let apart = {
                let mut d = ComputePipelineDescriptor::new(stage(&stores, "image_apart"));
                d.support_indirect_command_buffers = true;
                let made = device.new_compute_pipeline_state(&d, |s| Ok(vec![0; s.len()]));
                ok(name, made)
            };
            let drawn = {
                let mut d = RenderPipelineDescriptor::new(stage(&strips, "srs_vertex"));
                d.fragment = Some(stage(&stores, "image_drawn"));
                let color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
                d.color_attachments[0] = Some(color);
                d.support_indirect_command_buffers = true;
                state(name, &device, &d)
            };
            let mut buffers = Buffers::new(&device);
            let queue = ok(name, device.new_command_queue(4));

            // One dispatch of a row's threads, and one strip of four vertices over a quarter of the
            // fixture's pixels, which its kernel encodes.
            let dispatch = one_command(
                name,
                &device,
                IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
            );
            if let Some(commands) = &dispatch {
                let command = ok(name, commands.indirect_compute_command(0));
                ok(
                    name,
                    command.concurrent_dispatch_threads([WIDTH, 1, 1], [WIDTH, 1, 1]),
                );
            }
            let strip = one_command(name, &device, IndirectCommandType::DRAW_INDEXED);
            let corners = [[0f32, 0.0], [16.0, 0.0], [0.0, 4.0], [16.0, 4.0]];
            let places: Vec<u8> = (corners.iter().flatten())
                .flat_map(|x| x.to_le_bytes())
                .collect();
            let places = buffers.of(&device, &places);
            let across = buffers.of(&device, &0f32.to_le_bytes());
            let narrow: Vec<u8> = (0u16..4).flat_map(u16::to_le_bytes).collect();
            let narrow = buffers.of(&device, &narrow);
            if let Some(commands) = &strip {
                let encoder = kernel_state(&device, &strips, "srs_read");
                let plan = words(&[PrimitiveType::TriangleStrip.as_raw(), 0, 0, 4]);
                let plan = buffers.of(&device, &plan);
                let held = buffers.of(&device, &commands.gpu_resource_id().to_le_bytes());
                let cb = ok(name, queue.command_buffer());
                let mut e = ok(name, cb.compute_command_encoder(DispatchType::Serial));
                ok(name, e.set_compute_pipeline_state(&encoder));
                let written = Resource::IndirectCommandBuffer(commands);
                ok(name, e.use_resource(written, ResourceUsage::WRITE));
                for (buffer, slot) in [(&held, 0), (&plan, 1), (&narrow, 2), (&narrow, 3)] {
                    ok(name, e.set_buffer(Some(buffer), 0, slot));
                }
                ok(name, e.dispatch_threads([1; 3], [1; 3]));
                e.end_encoding();
                ran(name, &cb);
            }

            let _grant = ok(name, device.grant_indices(IndexClass::Texture, FIRST, 4));
            let mut wrong = Vec::new();
            for (managed, target_too) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                if managed && device.core().unified_memory() {
                    other_form(name, "unified memory: no copy of a Managed buffer");
                    continue;
                }
                let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let index = FIRST + 2 * u32::from(managed) + u32::from(target_too);
                let (pitch, (cpu, buffer, texture)) = if target_too {
                    let (usage, pitch) = (usage | TextureUsage::RENDER_TARGET, own_pitch(&device));
                    let made = over_at(name, &device, (usage, managed), index, pitch);
                    (pitch as usize, made)
                } else {
                    let made = copied_at(name, &device, (usage, managed), index);
                    (pitch(&device) as usize, made)
                };
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let address = buffer.gpu_address().to_le_bytes();
                let argument = buffers.of(&device, &[[0; 8], address].concat());
                place_id(&argument, &texture);
                let to_buffer = buffers.of(&device, &address);
                let out = buffers.of(&device, &[0; WIDTH as usize * 4]);
                let both = ResourceUsage::READ | ResourceUsage::WRITE;
                let declared = [Resource::Texture(&texture), Resource::Buffer(&buffer)];

                let writes = |cb: &CommandBuffer, writer: Writer| match writer {
                    Writer::Reads | Writer::Commands => {
                        let mut e = ok(name, cb.compute_command_encoder(DispatchType::Serial));
                        for resource in declared {
                            ok(name, e.use_resource(resource, both));
                        }
                        ok(name, e.set_buffer(Some(&argument), 0, 0));
                        if writer == Writer::Reads {
                            ok(name, e.set_compute_pipeline_state(&reads));
                            ok(name, e.dispatch_threads([WIDTH, 1, 1], [WIDTH, 1, 1]));
                        } else {
                            ok(name, e.set_compute_pipeline_state(&apart));
                            let commands = dispatch.as_ref().expect("the commands");
                            ok(name, e.execute_commands_in_buffer(commands, 0..1));
                        }
                        e.end_encoding();
                    }
                    Writer::Drawn => {
                        let mut e = ok(name, cb.render_command_encoder(&pass(&color, None)));
                        for resource in declared {
                            ok(name, e.use_resource(resource, both));
                        }
                        ok(
                            name,
                            e.use_resource(Resource::Buffer(&narrow), ResourceUsage::READ),
                        );
                        ok(name, e.set_render_pipeline_state(&drawn));
                        e.set_cull_mode(CullMode::None);
                        ok(name, e.set_vertex_buffer(Some(&places), 0, 0));
                        ok(name, e.set_vertex_buffer(Some(&across), 0, 1));
                        ok(name, e.set_fragment_buffer(Some(&argument), 0, 0));
                        let commands = strip.as_ref().expect("the commands");
                        ok(name, e.execute_commands_in_buffer(commands, 0..1));
                        e.end_encoding();
                    }
                };
                for writer in [Writer::Reads, Writer::Commands, Writer::Drawn] {
                    let taken = match writer {
                        Writer::Reads => true,
                        Writer::Commands => dispatch.is_some(),
                        Writer::Drawn => strip.is_some(),
                    };
                    for behind in [false, true].into_iter().filter(|_| taken) {
                        let row = format!(
                            "managed {managed}, target {target_too}, {writer:?}, behind {behind}"
                        );
                        write(&buffer, &[OLD; LEN as usize]);
                        if managed {
                            ok(name, buffer.did_modify_range(0, LEN));
                        }
                        let core = device.core();
                        let first = ok(name, queue.command_buffer());
                        writes(&first, writer);
                        if behind {
                            core.work.pause();
                            ok(name, first.commit());
                        }
                        let second = behind.then(|| ok(name, queue.command_buffer()));
                        let cb = second.as_ref().unwrap_or(&first);
                        let mut e = ok(name, cb.compute_command_encoder(DispatchType::Serial));
                        ok(name, e.set_compute_pipeline_state(&load));
                        ok(name, e.set_buffer(Some(&to_buffer), 0, 0));
                        ok(name, e.set_buffer(Some(&out), 0, 1));
                        ok(name, e.use_resource(declared[1], ResourceUsage::READ));
                        ok(name, e.dispatch_threads([WIDTH, 1, 1], [WIDTH, 1, 1]));
                        e.end_encoding();
                        if managed {
                            let mut e = ok(name, cb.blit_command_encoder());
                            ok(name, e.synchronize_resource(declared[1]));
                            e.end_encoding();
                        }
                        if behind {
                            ok(name, cb.commit());
                            core.work.resume();
                            for cb in [&first, cb] {
                                finished(name, cb);
                                assert_eq!(cb.error(), None, "{name}: {row}");
                            }
                        } else {
                            ran(name, cb);
                        }

                        let old = u32::from_le_bytes([OLD; 4]);
                        let want: Vec<u32> = (0..WIDTH)
                            .map(|i| match writer {
                                Writer::Drawn if i > 0 => old,
                                _ => (i + 1) * 0x0101_0101,
                            })
                            .collect();
                        let count = WIDTH as usize;
                        let (read, held) = (first_words(&out, count), first_words(&buffer, count));
                        let rest = &bytes_of(&buffer)[pitch..HEIGHT as usize * pitch];
                        let kept = rest.iter().all(|&byte| byte == OLD);
                        println!(
                            "ROW: {name}: {row}: read {:#x}, holds {:#x}, the rows below kept {kept}",
                            read[0], held[0]
                        );
                        if read != want || held != want || !kept {
                            wrong.push(row);
                        }
                    }
                }
                drop((texture, buffer, color, argument, to_buffer, out));
                ok(name, device.release_block(cpu));
            }
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
        });
    }
}
