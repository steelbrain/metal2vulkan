//! What a kernel or a draw writes past its slots, into a texture over a buffer or into the buffer's
//! own bytes, and what the next command of the command buffer reads of either, where the texture lies
//! in an image of its own (`crate::over`).
//!
//! The declarations (`use_resource`) and the function say which of the two was written: a function
//! that writes no texture past its slots left a texture it declares written as it was, and the image
//! of one it did write holds the newest texels.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::copy_over::on_device::{
        blit, copied_at, fill_with, image, over_at, own_pitch, pitch, plain, texels, DECLARED,
        HEIGHT, LEN, WIDTH,
    };
    use crate::tests::draw::on_device as draw;
    use crate::tests::draw::on_device::{bytes_of, kernel_state, write};
    use crate::tests::skips::other_form;
    use crate::tests::storage_element::on_device::{place_id, ARGUMENT_FRAGMENT, ARGUMENT_KERNELS};
    use crate::{
        Buffer, ColorAttachmentDescriptor, CommandBuffer, ComputeCommandEncoder,
        ComputePipelineState, DispatchType, Error, FunctionDescriptor, IndexClass, Library,
        PixelFormat, PrimitiveType, RenderPipelineDescriptor, Resource, ResourceUsage, StageSource,
        Texture, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// A kernel that stores the red of texel `(0, 0)` of the texture at slot 0 at the start of
    /// buffer 1.
    const SLOT_READ: &str = r#"; Owned synthetic kernel.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @slot_read(ptr addrspace(1) %t, ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
entry:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r0 = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r0, 0
  %red = extractelement <4 x float> %v, i64 0
  %rb = bitcast float %red to i32
  store i32 %rb, ptr addrspace(1) %out, align 4
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @slot_read, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// Every byte of the buffer before a row's writes.
    const OLD: u8 = 0x11;

    /// One write past the slots.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Write {
        /// A kernel's of every texel through a handle, the texture declared.
        Texels,
        /// The same with the buffer declared written too, behind the texture.
        TexelsOfBoth,
        /// The same with the buffer declared first.
        TexelsOfBothTurned,
        /// A kernel's of the first row's words through the buffer's address, the buffer declared.
        Words,
        /// The same with the texture declared written too.
        WordsOfBoth,
        /// A draw's of the first texel through a handle, the texture declared.
        Fragment,
    }

    impl Write {
        /// The red byte of texel `(0, 0)` it leaves, and of texel `(0, 1)` where it writes that one.
        fn leaves(self) -> (u8, Option<u8>) {
            match self {
                Write::Texels | Write::TexelsOfBoth | Write::TexelsOfBothTurned => (255, Some(255)),
                Write::Words | Write::WordsOfBoth => (0, None),
                Write::Fragment => (255, None),
            }
        }
    }

    /// What reads behind the writes, in the same command buffer.
    #[derive(Clone, Copy, Debug)]
    enum Read {
        /// A kernel, of the texture at a slot, and of a view of it.
        Slot,
        View,
        /// A kernel, of the texture through a handle.
        Handle,
        /// A kernel, of the buffer through its address.
        Address,
        /// A blit of the texture.
        Blit,
    }

    /// How the writes and a kernel that reads stand to each other.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Within {
        /// One serial encoder.
        Serial,
        /// One concurrent encoder, a memory barrier between two dispatches.
        Barriers,
        /// An encoder each.
        Apart,
    }

    /// Every write of the list, and two in turn, each behind bytes the host wrote or a fill of the
    /// command buffer, read by each reader in the same command buffer: the reader finds the last
    /// write's red, and the buffer holds each write's bytes once the command buffer completes, its
    /// bytes past the rows as they were. Over a Shared buffer, and over a Managed one where the
    /// device keeps two copies of it; of rows no linear image takes, and as a render target too at
    /// the device's own rows, which one lays in place and another in an image of its own.
    #[test]
    fn every_device_reads_what_was_written_past_the_slots_last() {
        let library = |text: &str| Library::from_air(&llvm_assemble_text(text)).expect("a library");
        let (words, images, slot) = (
            library(DECLARED),
            library(ARGUMENT_KERNELS),
            library(SLOT_READ),
        );
        let (examples, fragment) = (draw::examples(), library(ARGUMENT_FRAGMENT));
        let function = |library: &Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut drawn = RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
        drawn.fragment = Some(function(&fragment, "argument_write_fragment"));
        drawn.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kernel = |library, entry| kernel_state(&device, library, entry);
            let (store, load) = (
                kernel(&words, "declared_store"),
                kernel(&words, "declared_load"),
            );
            let (texels_written, by_handle) = (
                kernel(&images, "argument_write"),
                kernel(&images, "argument_read"),
            );
            let by_slot = kernel(&slot, "slot_read");
            let drawn = draw::state(name, &device, &drawn);
            (device.grant_indices(IndexClass::Texture, 4096, 8)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let mut wrong = Vec::new();
            for (managed, target) in [(false, false), (false, true), (true, false), (true, true)] {
                if managed && device.core().unified_memory() {
                    other_form(name, "unified memory: no copy of a Managed buffer");
                    continue;
                }
                let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let index = 4096 + 2 * u32::from(managed) + u32::from(target);
                let (pitch, (cpu, buffer, texture)) = if target {
                    let (usage, pitch) = (usage | TextureUsage::RENDER_TARGET, own_pitch(&device));
                    let made = over_at(name, &device, (usage, managed), index, pitch);
                    (pitch as usize, made)
                } else {
                    let made = copied_at(name, &device, (usage, managed), index);
                    (pitch(&device) as usize, made)
                };
                let view = (texture.new_texture_view(
                    PixelFormat::RGBA8Unorm,
                    crate::TextureType::Type2D,
                    0..1,
                    0..1,
                    Some(index + 4),
                ))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                let mut buffers = draw::Buffers::new(&device);
                let (positions, colors) = draw::vertices(&device, &mut buffers);
                let to_texture = buffers.of(&device, &[0; 8]);
                place_id(&to_texture, &texture);
                let to_buffer = buffers.of(&device, &buffer.gpu_address().to_le_bytes());
                let out = buffers.of(&device, &[0; WIDTH as usize * 4]);
                let scratch = plain(name, &device, &texels(0));
                let color = draw::target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let both = ResourceUsage::READ | ResourceUsage::WRITE;
                let (t, m) = (Resource::Texture(&texture), Resource::Buffer(&buffer));
                let dispatch = |encoder: &mut ComputeCommandEncoder,
                                (state, argument): (&ComputePipelineState, Option<&Buffer>),
                                slot: Option<&Texture>,
                                declared: &[(Resource<'_>, ResourceUsage)],
                                grid: [u32; 3]| {
                    ok(encoder.set_compute_pipeline_state(state));
                    if argument.is_some() {
                        ok(encoder.set_buffer(argument, 0, 0));
                    }
                    ok(encoder.set_buffer(Some(&out), 0, 1));
                    ok(encoder.set_texture(slot, 0));
                    for &(resource, usage) in declared {
                        ok(encoder.use_resource(resource, usage));
                    }
                    ok(encoder.dispatch_threads(grid, [grid[0], 1, 1]));
                };
                let (one, row, whole) = ([1; 3], [WIDTH, 1, 1], [WIDTH, HEIGHT, 1]);
                let writes = |encoder: &mut ComputeCommandEncoder, how| match how {
                    Write::Texels => dispatch(
                        encoder,
                        (&texels_written, Some(&to_texture)),
                        None,
                        &[(t, both)],
                        whole,
                    ),
                    Write::TexelsOfBoth => dispatch(
                        encoder,
                        (&texels_written, Some(&to_texture)),
                        None,
                        &[(t, both), (m, both)],
                        whole,
                    ),
                    Write::TexelsOfBothTurned => dispatch(
                        encoder,
                        (&texels_written, Some(&to_texture)),
                        None,
                        &[(m, both), (t, both)],
                        whole,
                    ),
                    Write::Words => {
                        dispatch(encoder, (&store, Some(&to_buffer)), None, &[(m, both)], row)
                    }
                    Write::WordsOfBoth => dispatch(
                        encoder,
                        (&store, Some(&to_buffer)),
                        None,
                        &[(m, both), (t, both)],
                        row,
                    ),
                    Write::Fragment => unreachable!("a pass of its own"),
                };
                let reads = |encoder: &mut ComputeCommandEncoder, how| match how {
                    Read::Slot => dispatch(encoder, (&by_slot, None), Some(&texture), &[], one),
                    Read::View => dispatch(encoder, (&by_slot, None), Some(&view), &[], one),
                    Read::Handle => dispatch(
                        encoder,
                        (&by_handle, Some(&to_texture)),
                        None,
                        &[(t, ResourceUsage::READ)],
                        one,
                    ),
                    Read::Address => dispatch(
                        encoder,
                        (&load, Some(&to_buffer)),
                        None,
                        &[(m, ResourceUsage::READ)],
                        row,
                    ),
                    Read::Blit => unreachable!("an encoder of its own"),
                };
                let pass = |cb: &CommandBuffer| {
                    let mut encoder = (cb.render_command_encoder(&draw::pass(&color, None)))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    ok(encoder.use_resource(t, ResourceUsage::WRITE));
                    ok(encoder.set_render_pipeline_state(&drawn));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.set_fragment_buffer(Some(&to_texture), 0, 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    encoder.end_encoding();
                };
                let one_encoder = |cb: &CommandBuffer, within: Within| {
                    let kind = match within {
                        Within::Barriers => DispatchType::Concurrent,
                        _ => DispatchType::Serial,
                    };
                    cb.compute_command_encoder(kind).expect("an encoder")
                };
                let lists: [&[Write]; 12] = [
                    &[Write::Texels],
                    &[Write::TexelsOfBoth],
                    &[Write::TexelsOfBothTurned],
                    &[Write::Words],
                    &[Write::WordsOfBoth],
                    &[Write::Texels, Write::Words],
                    &[Write::TexelsOfBoth, Write::WordsOfBoth],
                    &[Write::Words, Write::Texels],
                    &[Write::WordsOfBoth, Write::TexelsOfBoth],
                    &[Write::Fragment],
                    &[Write::Words, Write::Fragment],
                    &[Write::Fragment, Write::Words],
                ];
                let readers = [
                    Read::Slot,
                    Read::View,
                    Read::Handle,
                    Read::Address,
                    Read::Blit,
                ];
                for list in lists {
                    let passes = list.contains(&Write::Fragment);
                    let within = match passes {
                        true => &[Within::Apart][..],
                        false => &[Within::Serial, Within::Barriers, Within::Apart],
                    };
                    for (&within, read, filled) in within
                        .iter()
                        .flat_map(|within| readers.map(|read| (within, read)))
                        .flat_map(|(within, read)| [false, true].map(|f| (within, read, f)))
                    {
                        write(&buffer, &[OLD ^ u8::from(filled); LEN as usize]);
                        if managed {
                            ok(buffer.did_modify_range(0, LEN));
                        }
                        let cb = queue.command_buffer().expect("a command buffer");
                        if filled {
                            fill_with(&cb, &buffer, OLD);
                        }
                        let own = matches!(read, Read::Blit);
                        if within == Within::Apart {
                            for &how in list {
                                if how == Write::Fragment {
                                    pass(&cb);
                                    continue;
                                }
                                let mut encoder = one_encoder(&cb, within);
                                writes(&mut encoder, how);
                                encoder.end_encoding();
                            }
                            if !own {
                                let mut encoder = one_encoder(&cb, within);
                                reads(&mut encoder, read);
                                encoder.end_encoding();
                            }
                        } else {
                            let mut encoder = one_encoder(&cb, within);
                            for &how in list {
                                writes(&mut encoder, how);
                                if within == Within::Barriers {
                                    encoder.memory_barrier();
                                }
                            }
                            if !own {
                                reads(&mut encoder, read);
                            }
                            encoder.end_encoding();
                        }
                        if own {
                            blit(&cb, &texture, &scratch);
                        }
                        if managed {
                            let mut encoder = cb.blit_command_encoder().expect("an encoder");
                            ok(encoder.synchronize_resource(m));
                            encoder.end_encoding();
                        }
                        ran(name, &cb);

                        let (mut first, mut second) = (OLD, OLD);
                        for write in list {
                            let (red, below) = write.leaves();
                            first = red;
                            second = below.unwrap_or(second);
                        }
                        let word: [u8; 4] = bytes_of(&out)[..4].try_into().expect("four bytes");
                        let found = match read {
                            Read::Slot | Read::View | Read::Handle => {
                                (f32::from_le_bytes(word) * 255.0).round() as u8
                            }
                            Read::Address => word[0],
                            Read::Blit => image(name, &scratch)[0],
                        };
                        let bytes = bytes_of(&buffer);
                        let held = [bytes[0], bytes[pitch], bytes[LEN as usize - 1]];
                        if (found, held) != (first, [first, second, OLD]) {
                            wrong.push(format!(
                                "managed {managed}, target {target}, filled {filled}, {list:?} {within:?} {read:?}: \
                                 read {found} for {first}, holds {held:?} for \
                                 {:?}",
                                [first, second, OLD]
                            ));
                        }
                    }
                }
                drop((view, texture, buffer, scratch, color));
                drop((positions, colors, to_texture, to_buffer, out, buffers));
                (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            assert!(
                wrong.is_empty(),
                "{name}: {}\n{}",
                wrong.len(),
                wrong.join("\n")
            );
            drop((
                store,
                load,
                texels_written,
                by_handle,
                by_slot,
                drawn,
                queue,
            ));
        });
    }
}
