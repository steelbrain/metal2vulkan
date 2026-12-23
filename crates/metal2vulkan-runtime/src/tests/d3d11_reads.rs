//! A draw that reads, through a texture, a Direct3D 11 plane its own pass renders
//! (`Device::import_d3d11_surface`, on Windows). The plane's image takes the usage its texture's
//! bind flags give and no other, never the attachment feedback loop's, so such a draw reads it
//! through a copy into the plane's shadow on every device, one with the loop included.
//!
//! Under a device cfg, on every device of the cfg's kind: no Direct3D 11 texture is at hand off
//! Windows, so each plane is made as `d3d11_plane_texture` makes one but for the import: an optimal
//! image of the Direct3D 11 texture's format and of the usage `D3D11_BIND_RENDER_TARGET |
//! D3D11_BIND_SHADER_RESOURCE` gives (0x17: copied from and into, sampled and rendered), mutable
//! over its own format and its texture's where they differ, on a dedicated allocation of the
//! device's own, moved once from the undefined layout to the general one by a command buffer of
//! the test's own, as Direct3D 11 leaves its texture, which `Device::surface_texture` takes as a
//! Direct3D 11 plane's (at home in the general layout, acquired from `VK_QUEUE_FAMILY_EXTERNAL` at
//! each submission that uses it),
//! under a texture of the consumer's planes' uses (`ShaderRead | RenderTarget | PixelFormatView`),
//! with no index. A view of it in its texture's format at an index is the guest's texture over the
//! plane, as the consumer makes one. For the luma (`R8Unorm`) and the chroma (an `R16Uint` image
//! under an `RG8Unorm` texture), a pass that clears the view draws, reading it at its own pixel,
//! then a colour over it, then, after a memory barrier, each pixel read plus a second colour. Both
//! reading draws read through the shadow, the first through its clear and the one after the
//! barrier through one copy: `Metrics::attachment_read_copies` grows by 1 and
//! `attachment_loop_reads` by 0, `d3d11_plane_submissions` by 1, and every texel of the plane,
//! blitted out, is the first colour plus the second. Neither texture reads through the loop.
//!
//! The control, on a device with the loop: each plane made with the feedback usage beside
//! (0x80017, the form the import took before), whose draws read it through the loop (2 loop reads,
//! no copy), to the same texels. The chroma's view, of another format than its image's, renders
//! in the feedback layout through an attachment view that keeps the sampled usage, which the
//! Khronos validation layer checks (`VUID-VkRenderingAttachmentInfo-imageView-10780`).
//!
//! The copies' bytes, parted (`Metrics::attachment_read_copy_bytes_own_pixel` and the fields
//! beside it), through the luma plane's shadow on every device: a pass that loads the plane reads
//! it at its own pixel under a small scissor, then reads its first texel, then, after a memory
//! barrier, draws a colour under another small scissor and reads its first texel again. Each new
//! field grows by its exact bytes: the first copy is at the pass's start and at the fragment's own
//! pixel, the second beyond what the shadow holds, the third after the barrier, of what the two
//! draws before it rendered alone. A fragment function whose pushed fields end with a tail
//! (`own_pixel_tail/own_pixel_tail`'s `opt_read_tinted`, its read beside a constant buffer)
//! reading the plane at its own pixel copies the same 24 bytes, counted as read at its own pixel.
//!
//! After a memory barrier, the luma plane's shadow copies what the pass's draws rendered after
//! the shadow's copy there, the copy that is not the last included, and the texels are the loop
//! form's: on every device, and on a device with the loop beside it, its control. A pass that
//! clears the plane reads it at its own pixel under one scissor (the shadow's clear), draws a
//! colour inside it, reads at its own pixel under another scissor apart (the last copy), and,
//! after a barrier, reads under the first scissor again plus a second colour. After a draw over
//! the whole level and a barrier, two reads at the fragment's own pixel inside one area copy it
//! once: the copy brought it up to date though the rest of the level stays out of date.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads the attachment at the fragment's own
//! pixel, `first_texel_fragment` at its first texel, and `colored_fragment` writes the vertices'
//! colour. `llvm-as` assembles them; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::hazard::HeapId;
    use crate::memory;
    use crate::surface::{OwnedImage, OwnedMemory};
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, run, state, Buffers,
    };
    use crate::tests::labels::Label;
    use crate::texture::{SurfaceImage, TextureObject};
    use crate::{
        BufferLayout, ColorAttachmentDescriptor, CommandQueue, Device, Error, FunctionDescriptor,
        IndexClass, LoadAction, Metrics, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, ScissorRect, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::fixtures_dir;

    /// The usage `D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE` give a plane's image
    /// (`crate::d3d11::bound_usage`, on Windows): copied from and into, sampled and rendered.
    const BOUND: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
            | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
            | vk::ImageUsageFlags::SAMPLED.as_raw()
            | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
    );

    /// The colour of the draw over the plane, and the one added to each pixel read after it:
    /// each channel a multiple of 1/255 apart from rounding, their sum too.
    const FIRST: [f32; 4] = [0.2, 0.6, 0.0, 1.0];
    const SECOND: [f32; 4] = [0.4, 0.2, 0.0, 0.0];
    /// Each texel at the pass's end, its first two channels: the first colour read plus the
    /// second.
    const SUM: [u8; 2] = [153, 204];
    /// The bytes of the buffer each plane is blitted out into: past every plane's.
    const OUT: usize = 4096;

    /// A plane: the Direct3D 11 texture's format, its texture's, its extent and its texel's
    /// bytes.
    struct Plane {
        image: PixelFormat,
        view: PixelFormat,
        width: u32,
        height: u32,
        texel: u32,
    }

    const PLANES: [Plane; 2] = [
        Plane {
            image: PixelFormat::R8Unorm,
            view: PixelFormat::R8Unorm,
            width: 16,
            height: 8,
            texel: 1,
        },
        Plane {
            image: PixelFormat::R16Uint,
            view: PixelFormat::RG8Unorm,
            width: 8,
            height: 4,
            texel: 2,
        },
    ];

    /// The texture over `plane`, of no index, as `d3d11_plane_texture` makes it from an image of
    /// `usage` but for the import: its memory a dedicated allocation of the device's own. The
    /// image is made undefined, as the import's is, and then moved to the general layout once by
    /// a command buffer of the test's own in `queue`, before its texture is made: the layout a
    /// Direct3D 11 texture is in whenever Vulkan accesses it after Direct3D 11 (Vulkan's external
    /// image implied layouts, `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`), which every
    /// acquire of a plane names as its old layout.
    fn plane_texture(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        plane: &Plane,
        usage: vk::ImageUsageFlags,
    ) -> Texture {
        let core = device.core();
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, plane.view, plane.width, plane.height);
        d.usage = TextureUsage::SHADER_READ
            | TextureUsage::RENDER_TARGET
            | TextureUsage::PIXEL_FORMAT_VIEW;
        d.storage_mode = StorageMode::Private;
        let mut own = d;
        own.pixel_format = plane.image;
        let plan = |d: &TextureDescriptor| {
            (device.plane_plan(d)).unwrap_or_else(|error| panic!("{name}: a plan: {error}"))
        };
        let (format, view) = (plan(&own).format, plan(&d).format);
        let list = match format == view {
            true => Vec::new(),
            false => vec![format, view],
        };
        let mut listed = vk::ImageFormatListCreateInfo::default().view_formats(&list);
        let mut info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: plane.width,
                height: plane.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !list.is_empty() {
            info = info
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .push_next(&mut listed);
        }
        let device_vk = &core.device;
        // SAFETY: a 2D optimal image of a format the plan holds with the plan's usage, and of the
        // feedback usage only where the device enables the loop (the caller's).
        let image = (unsafe { device_vk.create_image(&info, None) })
            .unwrap_or_else(|error| panic!("{name}: the image: {error}"));
        // SAFETY: the image is the device's.
        let needs = unsafe { device_vk.get_image_memory_requirements(image) };
        let index = match needs.memory_type_bits & core.device_local {
            0 => needs.memory_type_bits.trailing_zeros(),
            local => local.trailing_zeros(),
        };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index)
            .push_next(&mut dedicated);
        // SAFETY: an allocation dedicated to the image, of a type its requirements list.
        let memory = unsafe {
            memory::allocate(
                device_vk,
                &core.counters,
                core.max_allocations,
                &allocate,
                None,
            )
        }
        .unwrap_or_else(|error| panic!("{name}: the memory: {error}"));
        // SAFETY: the memory is the image's dedicated allocation, of a type its requirements
        // list.
        unsafe { device_vk.bind_image_memory(image, memory, 0) }
            .unwrap_or_else(|error| panic!("{name}: the binding: {error}"));
        // Direct3D 11's making, which leaves the texture in the general layout.
        let made_by_d3d11 = queue.command_buffer().expect("a command buffer");
        (made_by_d3d11.record_for_test(&[], |device, command| {
            let barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let barriers = [barrier];
            let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            // SAFETY: the command buffer is recording, and the image is the device's and bound.
            unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
        }))
        .unwrap_or_else(|error| panic!("{name}: the move to the general layout: {error}"));
        run(name, &made_by_d3d11);
        let made = SurfaceImage {
            // SAFETY: the image is the device's, and nothing but this holds it.
            image: unsafe { OwnedImage::new(device_vk, image) },
            // SAFETY: the memory is the device's, held by nothing else, and the image is bound to it.
            import: Some(unsafe { OwnedMemory::import(core, memory, needs.size) }),
            bytes: needs.size,
            usage,
            format,
            view_formats: list,
            block: None,
            d3d11: true,
            family: vk::QUEUE_FAMILY_EXTERNAL,
            linear_attachment: false,
            laid: None,
        };
        (device.surface_texture(&d, None, made, HeapId::unit(core), None))
            .unwrap_or_else(|error| panic!("{name}: the plane's texture: {error}"))
    }

    /// For each plane, made with the usage its Direct3D 11 texture's bind flags give, on every
    /// device, and, on a device with the loop, with the feedback usage beside (the control): a
    /// pass that clears a view of it at an index draws, reading the view at its own pixel, then
    /// the first colour, then, after a memory barrier, each pixel read plus the second. Made of
    /// the bind flags' usage, its draws read it through its shadow, one copy and no loop read;
    /// with the feedback usage, through the loop, two loop reads and no copy. Each pass leaves
    /// every texel the first colour plus the second, its submission handing the plane over.
    #[test]
    fn every_device_reads_a_direct3d_11_plane_its_pass_renders_through_its_shadow() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::D3d11Reads, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            // An index for each case's view: a plane in each form.
            (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Three triangles over the whole plane, their colours none, the first and the second.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 3].concat()));
            let colors: Vec<f32> = [[0.0; 4], FIRST, SECOND]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let out = buffers.of(&device, &[0; OUT]);
            let queue = device.new_command_queue(4).expect("a queue");
            let control = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
            let mut index = 4096;
            for plane in &PLANES {
                let forms = match looped {
                    true => vec![
                        ("the bind flags' usage", BOUND),
                        ("the control", BOUND | control),
                    ],
                    false => vec![("the bind flags' usage", BOUND)],
                };
                let plain = state(
                    name,
                    &device,
                    &descriptor(&library, "colored_fragment", plane.view),
                );
                let reading = state(
                    name,
                    &device,
                    &descriptor(&library, "own_pixel_fragment", plane.view),
                );
                for &(form, usage) in &forms {
                    let case = format!(
                        "{name}: {:?} as {:?}, {form} {:#x}",
                        plane.image,
                        plane.view,
                        usage.as_raw()
                    );
                    let texture = plane_texture(name, &device, &queue, plane, usage);
                    let view = (texture.new_texture_view(
                        plane.view,
                        TextureType::Type2D,
                        0..1,
                        0..1,
                        Some(index),
                    ))
                    .unwrap_or_else(|error| panic!("{case}: the view: {error}"));
                    index += 1;
                    assert_eq!(
                        texture.object().image_usage().as_raw(),
                        usage.as_raw(),
                        "{case}: the image's usage"
                    );
                    let counters = device.counters();
                    settled(&device);
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut pass = RenderPassDescriptor::default();
                    let c = &mut pass.color_attachments[0];
                    c.texture = Some(view.clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                    let mut encoder = (command_buffer.render_command_encoder(&pass))
                        .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let draw = |result: Result<(), Error>| {
                        result.unwrap_or_else(|e| panic!("{case}: {e}"))
                    };
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    draw(encoder.set_fragment_texture(Some(&view), 0));
                    draw(encoder.set_render_pipeline_state(&reading));
                    // The pass's first read of the plane: the clear's black, and none added.
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    // The first colour over every pixel, then the barrier, then each pixel read
                    // plus the second.
                    draw(encoder.set_render_pipeline_state(&plain));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    draw(encoder.memory_barrier());
                    draw(encoder.set_render_pipeline_state(&reading));
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    encoder.end_encoding();
                    run(&case, &command_buffer);
                    let after = counters.metrics();
                    let loop_reads = after.attachment_loop_reads - before.attachment_loop_reads;
                    let copies = after.attachment_read_copies - before.attachment_read_copies;
                    let handed = after.d3d11_plane_submissions - before.d3d11_plane_submissions;
                    let shadows = counters.gauges().shadows;
                    println!(
                        "d3d11_reads: {case}: the device has the loop: {looped}; loop reads \
                         {loop_reads}, copies {copies}, plane submissions {handed}, shadows live \
                         {shadows}"
                    );
                    let want = match usage.contains(control) {
                        true => (2, 0),
                        false => (0, 1),
                    };
                    assert_eq!(
                        (loop_reads, copies),
                        want,
                        "{case}: loop reads and copies into the shadow"
                    );
                    assert_eq!(
                        handed, 1,
                        "{case}: the pass's submission hands the plane over"
                    );
                    assert_eq!(
                        (texture.looped(), view.looped()),
                        (want.0 == 2, want.0 == 2),
                        "{case}: the textures' form, their draws'"
                    );
                    // The plane's texels, blitted out.
                    let row = plane.width * plane.texel;
                    let read = queue.command_buffer().expect("a command buffer");
                    let mut blit = read.blit_command_encoder().expect("an encoder");
                    (blit.copy_from_texture_to_buffer(
                        &texture,
                        TexturePlace::default(),
                        [plane.width, plane.height, 1],
                        &out,
                        BufferLayout {
                            offset: 0,
                            bytes_per_row: u64::from(row),
                            bytes_per_image: 0,
                        },
                    ))
                    .unwrap_or_else(|error| panic!("{case}: the read: {error}"));
                    blit.end_encoding();
                    run(&case, &read);
                    let bytes = (row * plane.height) as usize;
                    let contents = out.contents().expect("Shared");
                    // SAFETY: the buffer holds `OUT` bytes, past `bytes`, and no command writes it.
                    let texels = unsafe { std::slice::from_raw_parts(contents.as_ptr(), bytes) };
                    let sum = &SUM[..plane.texel as usize];
                    let wrong = (texels.chunks(plane.texel as usize))
                        .filter(|texel| *texel != sum)
                        .count();
                    assert!(
                        wrong == 0,
                        "{case}: {wrong} texels are not {sum:?}; the first {:?}",
                        &texels[..plane.texel as usize]
                    );
                    drop((view, texture, command_buffer, read));
                }
            }
            drop((out, positions, colors, queue));
        });
    }

    /// The bytes a pass copies into the luma plane's shadow (`R8Unorm`, 16 × 8, a byte a texel,
    /// 128 bytes a level), parted; the plane, made of the usage its bind flags give, reads through
    /// its shadow on every device. The pass loads the plane. Under the scissor
    /// `[2, 6) × [1, 3)`, a draw reads it at its own pixel: the scissor a pixel wider each way,
    /// `[1, 7) × [0, 4)`, 24 bytes, the pass's first copy into the shadow. A draw under the same
    /// scissor reads its first texel, so the whole level, which is not one area past what the
    /// shadow holds: 128 bytes beyond what it held. After a memory barrier, which leaves out of
    /// date what the two draws rendered under `[2, 6) × [1, 3)`, a draw of a colour under
    /// `[10, 12) × [5, 7)` reads nothing, and a draw reads the first texel again: the 8 bytes
    /// the barrier left out of date, after the barrier (what the colour's draw rendered after it
    /// waits for the next one). Three copies, 160 bytes.
    #[test]
    fn every_device_parts_the_bytes_it_copies_into_a_direct3d_11_planes_shadow() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::D3d11CopySplit, |name, _, device| {
            let plane = &PLANES[0];
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Four triangles over the whole plane, of one colour.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 4].concat()));
            let colors = buffers.of(&device, &floats(&[[0.25f32; 4]; 12].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let made = |fragment| state(name, &device, &descriptor(&library, fragment, plane.view));
            let (plain, own, first) = (
                made("colored_fragment"),
                made("own_pixel_fragment"),
                made("first_texel_fragment"),
            );
            let texture = plane_texture(name, &device, &queue, plane, BOUND);
            let view =
                (texture.new_texture_view(plane.view, TextureType::Type2D, 0..1, 0..1, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(view.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let scissor = |x, y, width, height| ScissorRect {
                x,
                y,
                width,
                height,
            };
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&view), 0));
            encoder.set_scissor_rect(scissor(2, 1, 4, 2));
            draw(encoder.set_render_pipeline_state(&own));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&first));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            draw(encoder.memory_barrier());
            encoder.set_scissor_rect(scissor(10, 5, 2, 2));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            draw(encoder.set_render_pipeline_state(&first));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 9, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let grown = |field: fn(&Metrics) -> u64| field(&after) - field(&before);
            let parted = [
                ("copies", grown(|m| m.attachment_read_copies)),
                ("bytes", grown(|m| m.attachment_read_copy_bytes)),
                (
                    "own pixel",
                    grown(|m| m.attachment_read_copy_bytes_own_pixel),
                ),
                (
                    "whole texture",
                    grown(|m| m.attachment_read_copy_bytes_whole_texture),
                ),
                (
                    "first in pass",
                    grown(|m| m.attachment_read_copy_bytes_first_in_pass),
                ),
                (
                    "after barrier",
                    grown(|m| m.attachment_read_copy_bytes_after_barrier),
                ),
                (
                    "beyond held",
                    grown(|m| m.attachment_read_copy_bytes_beyond_held),
                ),
            ];
            println!("d3d11_copy_split: {name}: {parted:?}");
            assert_eq!(
                parted.map(|(_, grown)| grown),
                [3, 160, 24, 136, 24, 8, 128],
                "{name}: the copies into the shadow and their bytes, parted: {parted:?}"
            );
            drop((view, texture, command_buffer, queue));
        });
    }

    /// The luma plane (`R8Unorm`, 16 × 8), made with the usage its bind flags give, on every
    /// device, and, on a device with the loop, with the feedback usage beside (the control). A
    /// pass that clears it:
    /// - reads it at its own pixel under `A = [0, 4) × [0, 4)`, adding nothing: the pass's first
    ///   read, `[0, 5) × [0, 5)`, which the shadow's clear stands for;
    /// - draws the first colour under `S = [1, 3) × [1, 3)`, inside `A`;
    /// - reads it at its own pixel under `B = [8, 12) × [4, 8)`, adding nothing: the last copy,
    ///   `[7, 13) × [3, 8)`, 30 bytes beyond what the shadow held;
    /// - after a memory barrier, reads it at its own pixel under `A` again, adding the second
    ///   colour: it copies the 16 bytes the draws under `A` rendered after the shadow's clear
    ///   there, though before the last copy, where forgetting all at the barrier copied all it
    ///   read, 25 bytes.
    ///
    /// Through the shadow: copies 2, bytes 46, all at the fragment's own pixel, 16 after the
    /// barrier and 30 beyond what was held. Through the loop: 3 loop reads and no copy. Either
    /// way, every texel of `S` is the first colour plus the second, the rest of `A` the second,
    /// and every other texel the clear's 0.
    #[test]
    fn after_a_barrier_a_planes_shadow_copies_what_was_rendered_after_its_copy_there() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::D3d11RenderedSince, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let plane = &PLANES[0];
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Four triangles over the whole plane: their colours none, the first, none and the
            // second.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 4].concat()));
            let colors: Vec<f32> = [[0.0; 4], FIRST, [0.0; 4], SECOND]
                .iter()
                .flat_map(|c| [*c; 3].concat())
                .collect();
            let colors = buffers.of(&device, &floats(&colors));
            let out = buffers.of(&device, &[0; OUT]);
            let queue = device.new_command_queue(4).expect("a queue");
            let made = |fragment| state(name, &device, &descriptor(&library, fragment, plane.view));
            let (plain, reading) = (made("colored_fragment"), made("own_pixel_fragment"));
            let control = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
            let forms = match looped {
                true => vec![
                    ("the bind flags' usage", BOUND),
                    ("the control", BOUND | control),
                ],
                false => vec![("the bind flags' usage", BOUND)],
            };
            // An index for each form's view, from the first granted.
            for (&(form, usage), index) in forms.iter().zip(4096..) {
                let case = format!("{name}: {form} {:#x}", usage.as_raw());
                let texture = plane_texture(name, &device, &queue, plane, usage);
                let view = (texture.new_texture_view(
                    plane.view,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    Some(index),
                ))
                .unwrap_or_else(|error| panic!("{case}: the view: {error}"));
                let counters = device.counters();
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                let c = &mut pass.color_attachments[0];
                c.texture = Some(view.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{case}: {e}"));
                let scissor = |x, y, width, height| ScissorRect {
                    x,
                    y,
                    width,
                    height,
                };
                draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                draw(encoder.set_fragment_texture(Some(&view), 0));
                encoder.set_scissor_rect(scissor(0, 0, 4, 4));
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.set_scissor_rect(scissor(1, 1, 2, 2));
                draw(encoder.set_render_pipeline_state(&plain));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.set_scissor_rect(scissor(8, 4, 4, 4));
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                draw(encoder.memory_barrier());
                encoder.set_scissor_rect(scissor(0, 0, 4, 4));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 9, 3, 1, 0));
                encoder.end_encoding();
                run(&case, &command_buffer);
                let after = counters.metrics();
                let grown = |field: fn(&Metrics) -> u64| field(&after) - field(&before);
                let counts = [
                    ("loop reads", grown(|m| m.attachment_loop_reads)),
                    ("copies", grown(|m| m.attachment_read_copies)),
                    ("bytes", grown(|m| m.attachment_read_copy_bytes)),
                    (
                        "own pixel",
                        grown(|m| m.attachment_read_copy_bytes_own_pixel),
                    ),
                    (
                        "first in pass",
                        grown(|m| m.attachment_read_copy_bytes_first_in_pass),
                    ),
                    (
                        "after barrier",
                        grown(|m| m.attachment_read_copy_bytes_after_barrier),
                    ),
                    (
                        "beyond held",
                        grown(|m| m.attachment_read_copy_bytes_beyond_held),
                    ),
                ];
                println!("d3d11_rendered_since: {case}: {counts:?}");
                let want = match usage.contains(control) {
                    true => [3, 0, 0, 0, 0, 0, 0],
                    false => [0, 2, 46, 46, 0, 16, 30],
                };
                assert_eq!(
                    counts.map(|(_, grown)| grown),
                    want,
                    "{case}: loop reads, and the copies into the shadow and their bytes: {counts:?}"
                );
                // The plane's texels, blitted out.
                let row = plane.width * plane.texel;
                let read = queue.command_buffer().expect("a command buffer");
                let mut blit = read.blit_command_encoder().expect("an encoder");
                (blit.copy_from_texture_to_buffer(
                    &texture,
                    TexturePlace::default(),
                    [plane.width, plane.height, 1],
                    &out,
                    BufferLayout {
                        offset: 0,
                        bytes_per_row: u64::from(row),
                        bytes_per_image: 0,
                    },
                ))
                .unwrap_or_else(|error| panic!("{case}: the read: {error}"));
                blit.end_encoding();
                run(&case, &read);
                let contents = out.contents().expect("Shared");
                let bytes = (row * plane.height) as usize;
                // SAFETY: the buffer holds `OUT` bytes, past `bytes`, and no command writes it.
                let texels = unsafe { std::slice::from_raw_parts(contents.as_ptr(), bytes) };
                let inside = |x: u32, y: u32, [x0, x1, y0, y1]: [u32; 4]| {
                    x0 <= x && x < x1 && y0 <= y && y < y1
                };
                let wrong: Vec<(u32, u32, u8)> = (0..plane.height)
                    .flat_map(|y| (0..plane.width).map(move |x| (x, y)))
                    .filter_map(|(x, y)| {
                        let want = match (inside(x, y, [1, 3, 1, 3]), inside(x, y, [0, 4, 0, 4])) {
                            (true, _) => SUM[0],
                            (false, true) => 102,
                            (false, false) => 0,
                        };
                        let got = texels[(y * row + x) as usize];
                        (got != want).then_some((x, y, got))
                    })
                    .collect();
                assert!(
                    wrong.is_empty(),
                    "{case}: texels not the loop form's (x, y, value): {wrong:?}"
                );
                drop((view, texture, command_buffer, read));
            }
            drop((out, positions, colors, queue));
        });
    }

    /// Two reads at the fragment's own pixel inside one area, after a draw rendered the whole
    /// level and a memory barrier, copy that area once: the luma plane (`R8Unorm`, 16 × 8), made of
    /// the usage its bind flags give, reads through its shadow on every device. A pass that loads
    /// it reads it at its own pixel under `[2, 6) × [1, 3)` (the pass's first copy,
    /// `[1, 7) × [0, 4)`, 24 bytes), draws a colour over the whole level, and, after a memory
    /// barrier, reads it twice at its own pixel under `[9, 13) × [4, 6)`: the first read copies
    /// `[8, 14) × [3, 7)`, 24 bytes after the barrier, and the second, before any other barrier,
    /// nothing. Two copies, 48 bytes, all at the fragment's own pixel.
    #[test]
    fn every_device_copies_two_own_pixel_reads_of_one_area_after_a_whole_level_draw_once() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::D3d11PartialReads, |name, _, device| {
            let plane = &PLANES[0];
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            // Four triangles over the whole plane, of one colour.
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&[whole; 4].concat()));
            let colors = buffers.of(&device, &floats(&[[0.25f32; 4]; 12].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let made = |fragment| state(name, &device, &descriptor(&library, fragment, plane.view));
            let (plain, own) = (made("colored_fragment"), made("own_pixel_fragment"));
            let texture = plane_texture(name, &device, &queue, plane, BOUND);
            let view =
                (texture.new_texture_view(plane.view, TextureType::Type2D, 0..1, 0..1, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(view.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let scissor = |x, y, width, height| ScissorRect {
                x,
                y,
                width,
                height,
            };
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&view), 0));
            encoder.set_scissor_rect(scissor(2, 1, 4, 2));
            draw(encoder.set_render_pipeline_state(&own));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.set_scissor_rect(scissor(0, 0, 16, 8));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            draw(encoder.memory_barrier());
            encoder.set_scissor_rect(scissor(9, 4, 4, 2));
            draw(encoder.set_render_pipeline_state(&own));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 9, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let grown = |field: fn(&Metrics) -> u64| field(&after) - field(&before);
            let parted = [
                ("copies", grown(|m| m.attachment_read_copies)),
                ("bytes", grown(|m| m.attachment_read_copy_bytes)),
                (
                    "own pixel",
                    grown(|m| m.attachment_read_copy_bytes_own_pixel),
                ),
                (
                    "whole texture",
                    grown(|m| m.attachment_read_copy_bytes_whole_texture),
                ),
                (
                    "first in pass",
                    grown(|m| m.attachment_read_copy_bytes_first_in_pass),
                ),
                (
                    "after barrier",
                    grown(|m| m.attachment_read_copy_bytes_after_barrier),
                ),
                (
                    "beyond held",
                    grown(|m| m.attachment_read_copy_bytes_beyond_held),
                ),
            ];
            println!("d3d11_partial_reads: {name}: {parted:?}");
            assert_eq!(
                parted.map(|(_, grown)| grown),
                [2, 48, 48, 0, 24, 24, 0],
                "{name}: the copies into the shadow and their bytes, parted: {parted:?}"
            );
            drop((view, texture, command_buffer, queue));
        });
    }

    /// A fragment function that pushes more than one field, so that its pushed fields end with a
    /// tail and its texture's resource ID is the tail's fold of its member
    /// (`metal2vulkan::lower::push`), reads at its own pixel as one that pushes the ID alone:
    /// `own_pixel_tail/own_pixel_tail`'s `opt_read_tinted`, which reads its texture at
    /// `uint2(in.position.xy)` beside a constant buffer. A pass that loads the luma plane
    /// (`R8Unorm`, 16 × 8) draws it under the scissor `[2, 6) × [1, 3)`: one copy into the
    /// shadow, of the scissor a pixel wider each way, `[1, 7) × [0, 4)`, 24 bytes, counted as
    /// read at the fragment's own pixel and as the pass's first. Where the read counted as any
    /// other, the copy is the whole level, 128 bytes.
    #[test]
    fn every_device_counts_a_tailed_fragments_read_of_its_own_pixel_as_its_own() {
        let Some(tail) = library(&fixtures_dir().join("own_pixel_tail/own_pixel_tail.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                tail.function(name).expect("the function"),
            ))
        };
        let plane = &PLANES[0];
        let mut d = RenderPipelineDescriptor::new(function("opt_vertex"));
        d.fragment = Some(function("opt_read_tinted"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(plane.view));
        each_device(Label::D3d11TailOwnPixel, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let colors = buffers.of(&device, &floats(&[[0.25f32; 4]; 3].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            let reading = state(name, &device, &d);
            let texture = plane_texture(name, &device, &queue, plane, BOUND);
            let view =
                (texture.new_texture_view(plane.view, TextureType::Type2D, 0..1, 0..1, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(view.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.set_fragment_texture(Some(&view), 0));
            draw(encoder.set_fragment_bytes(&floats(&[0.125; 4]), 0));
            encoder.set_scissor_rect(ScissorRect {
                x: 2,
                y: 1,
                width: 4,
                height: 2,
            });
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let grown = |field: fn(&Metrics) -> u64| field(&after) - field(&before);
            let parted = [
                ("copies", grown(|m| m.attachment_read_copies)),
                ("bytes", grown(|m| m.attachment_read_copy_bytes)),
                (
                    "own pixel",
                    grown(|m| m.attachment_read_copy_bytes_own_pixel),
                ),
                (
                    "whole texture",
                    grown(|m| m.attachment_read_copy_bytes_whole_texture),
                ),
                (
                    "first in pass",
                    grown(|m| m.attachment_read_copy_bytes_first_in_pass),
                ),
            ];
            println!("d3d11_tail_own_pixel: {name}: {parted:?}");
            assert_eq!(
                parted.map(|(_, grown)| grown),
                [1, 24, 24, 0, 24],
                "{name}: the copy into the shadow and its bytes, parted: {parted:?}"
            );
            drop((view, texture, command_buffer, queue));
        });
    }
}
