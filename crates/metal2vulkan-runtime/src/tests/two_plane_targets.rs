//! `RGB10A8_2P_XR10` render targets, under a device cfg on every device of the cfg's kind: two 8 by
//! 8 targets of the format at colour attachments 0 and 2 of one pass, beside an `RGBA32Float`
//! attachment 1, drawn by `color_groups`' `cg_five` (colours 0 to 4 from the interpolated varying
//! `tint`; colours 3 and 4 stored nowhere, where the targets' alpha planes render), both under
//! premultiplied source-over (one and one minus the source alpha, added):
//!
//! - a pass that clears them stores Metal's clear: each colour word the clear's codes through
//!   `half`, its two top bits zeros, and each alpha plane the alpha's byte;
//! - a pass that loads them and draws stores in each colour word, within one code of each channel,
//!   Metal's blend of the clamped output over the clear (`PrecisionNote::ExtendedRangeBlend`), its
//!   two top bits zeros, and in each alpha plane, within one step, Metal's blend of the alpha byte,
//!   the source read from attachment 1, which holds the varying as the function wrote it;
//! - a view of a target that renders is refused, `Gap::TextureView` of `SecondPlane`: it would
//!   take a view of the plane of its own;
//! - in a heap of a Private block, a target placed at the range's start and an `RGBA8Unorm` texture
//!   placed at the target's size and alignment answer
//!   ([`Device::heap_texture_size_and_align`](crate::Device::heap_texture_size_and_align)) are
//!   cleared in one pass, and each keeps its own clear: the answer holds the target's alpha plane.
//!
//! The alpha planes are read by a copy of the runtime's plane image the test records itself
//! (`TextureObject::plane_image`), which no Metal call reaches: `getBytes` and a blit of the
//! format move its colour words alone. `llvm-as` assembles the fixture; without it the test skips
//! visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{library, read, run, state, Buffers, SIDE};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, ColorAttachmentDescriptor, Device, FunctionDescriptor, HeapRange,
        LoadAction, MemoryClass, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, StageSource, StorageMode, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan::metal::BlendFactor;
    use metal2vulkan_devtools::engine_dir;

    const TWO: PixelFormat = PixelFormat::RGB10A82PXR10;

    /// The clear of the two targets: color values across the codes' range, one past 1.
    const CLEAR: [f64; 4] = [0.25, -0.25, 1.175_490_196_078_431_4, 0.75];

    /// `v`, a finite value of `half`'s range, rounded to `half`, nearest even, as a `float`.
    fn through_half(v: f32) -> f32 {
        if v == 0.0 {
            return v;
        }
        // The step of `half`'s binade of `v`, subnormals' below 2^-14.
        let step = 2f32.powf(v.abs().log2().floor().max(-14.0) - 10.0);
        (v / step).round_ties_even() * step
    }

    /// The codes of Metal's color word and alpha byte for the value `v` (red first).
    fn codes(v: [f32; 4]) -> ([u32; 3], u32) {
        let x = ExtendedRange::Planes { srgb: false };
        let code = |c: usize| x.write_code(v[c], c == 3).expect("a code");
        ([code(0), code(1), code(2)], code(3))
    }

    /// The color word's three codes, red first, and its two top bits, of the little-endian word at
    /// texel `at` of `bytes`.
    fn word(bytes: &[u8], at: usize) -> ([u32; 3], u32) {
        let w = u32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().expect("a word"));
        ([(w >> 20) & 1023, (w >> 10) & 1023, w & 1023], w >> 30)
    }

    /// Metal's blend under premultiplied source-over of the output `s` (red first) over the
    /// destination codes `d` and alpha byte `da`: the output clamped as its blend clamps it, each
    /// color channel to the values of codes 0 and 1022, alpha to `[0, 1]`, then
    /// `s + (1 - a) · d` of each channel's value, as codes.
    fn over(s: [f32; 4], (d, da): ([u32; 3], u32)) -> ([u32; 3], u32) {
        let low = (-384.0f64 / 510.0) as f32;
        let high = (638.0f64 / 510.0) as f32;
        let a = through_half(s[3]).clamp(0.0, 1.0);
        let value = |c: usize| {
            let v = through_half(s[c]).clamp(low, high);
            let dv = (d[c] as f32 - 384.0) / 510.0;
            v + (1.0 - a) * dv
        };
        let alpha = a + (1.0 - a) * (da as f32 / 255.0);
        codes([value(0), value(1), value(2), alpha])
    }

    /// Whether `got` is within one code of `want` in each channel.
    fn near((got, ga): ([u32; 3], u32), (want, wa): ([u32; 3], u32)) -> bool {
        (got.iter().zip(want)).all(|(&g, w)| g.abs_diff(w) <= 1) && ga.abs_diff(wa) <= 1
    }

    /// The bytes of `texture`'s alpha plane, one a texel, copied out by a submission of the test's
    /// own on the presenting queue, after the runtime's work on it completed, from the layout the
    /// plane rests in and back to it.
    fn plane_bytes(name: &str, device: &Device, texture: &Texture) -> Vec<u8> {
        let (image, home) = texture.plane_image().expect("a plane");
        let len = (SIDE * SIDE) as usize;
        let mut buffers = Buffers::new(device);
        let out = buffers.of(device, &vec![0; len]);
        let raw = device.raw();
        let d = raw.device;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |old, new, src_access, dst_access| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        let away = [barrier(
            home,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::AccessFlags2::TRANSFER_READ,
        )];
        let back = [barrier(
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            home,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::NONE,
        )];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let (target, offset) = out.device_range();
        let copy = [vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            })];
        // SAFETY: the pool, the command buffer and the fence are this call's, used by this thread
        // alone and destroyed once the fence is waited for; every command buffer of the runtime's
        // that reached the plane completed, and the plane rests in `home`, where the submission
        // leaves it; `out` holds the copy's bytes.
        let copied = unsafe {
            (|| -> ash::prelude::VkResult<()> {
                let pool_info =
                    vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
                let pool = d.create_command_pool(&pool_info, None)?;
                let allocate = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                let command = d.allocate_command_buffers(&allocate)?[0];
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                d.begin_command_buffer(command, &begin)?;
                let dependency = vk::DependencyInfo::default().image_memory_barriers(&away);
                d.cmd_pipeline_barrier2(command, &dependency);
                d.cmd_copy_image_to_buffer(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target,
                    &copy,
                );
                let dependency = vk::DependencyInfo::default()
                    .memory_barriers(&host)
                    .image_memory_barriers(&back);
                d.cmd_pipeline_barrier2(command, &dependency);
                d.end_command_buffer(command)?;
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
                device.with_present_queue(|queue| d.queue_submit2(queue, &submit, fence))?;
                d.wait_for_fences(&[fence], true, 60_000_000_000)?;
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
                Ok(())
            })()
        };
        copied.unwrap_or_else(|e| panic!("{name}: the plane's copy: {e}"));
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive and `len` bytes long, and the copy into it is complete and
        // visible to the host.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) }.to_vec()
    }

    /// A pass of `colors` by index, each cleared to `clear` where given, else loaded.
    fn pass(colors: &[Option<&Texture>], clear: Option<[f64; 4]>) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (at, texture) in colors.iter().enumerate() {
            let c = &mut d.color_attachments[at];
            c.texture = texture.cloned();
            match clear {
                Some([r, g, b, a]) => {
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(r, g, b, a);
                }
                None => c.load_action = LoadAction::Load,
            }
        }
        d
    }

    /// A 2D texture of `format`, `SIDE` a side, of `usage` and `storage`.
    fn texture(device: &Device, format: PixelFormat, usage: TextureUsage) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{format:?}: {e}"))
    }

    #[test]
    fn every_device_renders_two_plane_targets_at_colours_0_and_2_under_source_over() {
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                groups.function(name).expect("the function"),
            ))
        };
        let over_attachment = || {
            let mut a = ColorAttachmentDescriptor::new(TWO);
            a.blending_enabled = true;
            a.source_rgb_blend_factor = BlendFactor::One;
            a.source_alpha_blend_factor = BlendFactor::One;
            a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
            a.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
            a
        };
        let mut d = RenderPipelineDescriptor::new(function("cg_cover"));
        d.fragment = Some(function("cg_five"));
        d.color_attachments[0] = Some(over_attachment());
        d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        d.color_attachments[2] = Some(over_attachment());
        // The clear's codes: each value through `half`.
        let cleared = codes(CLEAR.map(|v| through_half(v as f32)));
        each_device("two-plane targets", |name, _, device| {
            let state = state(name, &device, &d);
            let usage = TextureUsage::RENDER_TARGET;
            let targets = [texture(&device, TWO, usage), texture(&device, TWO, usage)];
            let source = texture(&device, PixelFormat::RGBA32Float, usage);
            let colors = [Some(&targets[0]), Some(&source), Some(&targets[1])];
            let queue = device.new_command_queue(4).expect("a queue");
            let texels = (SIDE * SIDE) as usize;
            // The clear alone.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&pass(&colors, Some(CLEAR))))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            for (at, target) in targets.iter().enumerate() {
                let words = read(target, 4);
                let plane = plane_bytes(name, &device, target);
                assert_eq!(
                    plane.len(),
                    texels,
                    "{name}: target {at}: the plane's bytes"
                );
                for (i, &byte) in plane.iter().enumerate() {
                    let (color, top) = word(&words, i);
                    assert_eq!(
                        top, 0,
                        "{name}: target {at} texel {i}: the clear's top bits"
                    );
                    assert_eq!(
                        (color, u32::from(byte)),
                        cleared,
                        "{name}: target {at} texel {i}: the clear"
                    );
                }
            }
            // A view that renders would take a view of the plane of its own.
            let view = targets[0].new_texture_view(TWO, TextureType::Type2D, 0..1, 0..1, None);
            assert!(
                matches!(
                    view,
                    Err(crate::Error::Unsupported(crate::Gap::TextureView {
                        kind: crate::TextureViewKind::SecondPlane
                    }))
                ),
                "{name}: a view of a two-plane target: {:?}",
                view.map(|_| ())
            );
            // A draw over the clear.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&colors, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let draw = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            // Colour 1 is `tint.yzwx`, as the function wrote it.
            let tints: Vec<[f32; 4]> = (read(&source, 16).as_chunks::<16>().0.iter())
                .map(|t| {
                    let f = |c: usize| f32::from_le_bytes(t[4 * c..4 * c + 4].try_into().unwrap());
                    [f(3), f(0), f(1), f(2)]
                })
                .collect();
            for (at, target) in targets.iter().enumerate() {
                let words = read(target, 4);
                let plane = plane_bytes(name, &device, target);
                for (i, t) in tints.iter().enumerate() {
                    // Colour 0 is `tint`, colour 2 `tint.zwxy`.
                    let s = match at {
                        0 => *t,
                        _ => [t[2], t[3], t[0], t[1]],
                    };
                    let (color, top) = word(&words, i);
                    assert_eq!(top, 0, "{name}: target {at} texel {i}: the draw's top bits");
                    let got = (color, u32::from(plane[i]));
                    let want = over(s, cleared);
                    assert!(
                        near(got, want),
                        "{name}: target {at} texel {i}: {got:?}, Metal's {want:?}, of {s:?}"
                    );
                }
            }
            drop((state, command_buffer, queue));
            println!("{name}: two-plane targets at colours 0 and 2 blended under source-over");
        });
    }

    #[test]
    fn every_device_places_a_two_plane_target_s_alpha_plane_in_its_heap_answer() {
        each_device("two-plane heap target", |name, _, device| {
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let fit =
                (device.heap_texture_size_and_align(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut n = d;
            n.pixel_format = PixelFormat::RGBA8Unorm;
            let next =
                (device.heap_texture_size_and_align(&n)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let at = fit.size.next_multiple_of(next.align);
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: at + next.size,
            };
            let target = (device.new_heap_texture_for_views(&d, heap, 0))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let neighbour = (device.new_heap_texture_for_views(&n, heap, at))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let clear = [0.5, 0.25, 0.75, 0.25];
            let mut p = pass(&[Some(&target)], Some(clear));
            p.color_attachments[1].texture = Some(neighbour.clone());
            p.color_attachments[1].load_action = LoadAction::Clear;
            p.color_attachments[1].clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            let byte = codes(clear.map(|v| through_half(v as f32))).1;
            let plane = plane_bytes(name, &device, &target);
            assert!(
                plane.iter().all(|&b| u32::from(b) == byte),
                "{name}: the alpha plane's clear, {byte}: {plane:?}"
            );
            // The neighbour's texels, by a blit into a Shared buffer.
            let mut buffers = Buffers::new(&device);
            let row = 4 * SIDE as usize;
            let out = buffers.of(&device, &vec![0; row * SIDE as usize]);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: row as u64,
                bytes_per_image: 0,
            };
            (blit.copy_from_texture_to_buffer(
                &neighbour,
                TexturePlace::default(),
                [SIDE, SIDE, 1],
                &out,
                layout,
            ))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            blit.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds the bytes, and its command buffer completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), row * SIDE as usize) };
            assert!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|t| *t == [255, 0, 255, 255]),
                "{name}: the neighbour's clear"
            );
            drop((target, neighbour, command_buffer, queue));
            println!("{name}: a two-plane target's alpha plane lies in its heap answer");
        });
    }
}
