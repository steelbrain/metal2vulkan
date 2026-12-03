//! Execute an owned object/mesh fixture on a CPU ICD before any native GPU trial.
use crate::*;
use metal2vulkan::pipeline::MeshPipelineDescriptor;
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// Both workgroup stages use the CPU's queried quad width. A malformed local
/// size is refused before a Vulkan pipeline or draw, then the same encoder runs
/// a valid direct/indirect draw. The expected values come from four-lane groups.
#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_object_and_mesh_quad_operations() {
    let device = mesh_cpu_device();
    let bits = metal2vulkan_devtools::llvm_assemble_text(include_str!(
        "../../tests/fixtures/mesh-subgroups.ll"
    ))
    .unwrap();
    let library = Library::from_air(&bits).unwrap();
    let source =
        |name| StageSource::Function(FunctionDescriptor::new(library.function(name).unwrap()));
    let mut d = MeshPipelineDescriptor::new(source("mesh_subgroups"));
    d.object = Some(source("object_subgroups"));
    d.rasterization_enabled = false;
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    let state = device
        .new_mesh_render_pipeline_state(&d, |_| Ok(Vec::new()))
        .unwrap();
    let multiples = state.inner.compiled.draws.mesh_multiples;
    assert!(
        multiples.into_iter().all(|n| n >= 4 && n.is_multiple_of(4)),
        "{multiples:?}"
    );
    assert!(multiples.into_iter().all(|n| n <= 32));
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(device.new_texture_for_views(&td).unwrap());
    let queue = device.new_command_queue(1).unwrap();
    for mode in 0..3 {
        let block = device.take_block(MemoryClass::Shared, 256).unwrap();
        let object = device.new_buffer(block.id, 0, 128, Some(0)).unwrap();
        let block = device.take_block(MemoryClass::Shared, 256).unwrap();
        let mesh = device.new_buffer(block.id, 0, 128, Some(0)).unwrap();
        let object_ptr = object.contents().unwrap();
        let mesh_ptr = mesh.contents().unwrap();
        // SAFETY: both live Shared buffers are exclusively host-owned until commit.
        unsafe {
            std::ptr::write_bytes(object_ptr.as_ptr(), 0xff, 128);
            std::ptr::write_bytes(mesh_ptr.as_ptr(), 0xff, 128);
        }
        let cb = queue.command_buffer().unwrap();
        let arguments = (mode == 1).then(|| gpu_arguments(&device, &cb, [1; 3]));
        let mut e = cb.render_command_encoder(&pass).unwrap();
        e.set_render_pipeline_state(&state).unwrap();
        e.set_object_buffer(Some(&object), 0, 0).unwrap();
        e.set_mesh_buffer(Some(&mesh), 0, 0).unwrap();
        for object_bad in [true, false] {
            let sizes = if object_bad {
                [[3, 1, 1], [multiples[1], 1, 1]]
            } else {
                [[multiples[0], 1, 1], [3, 1, 1]]
            };
            assert!(
                matches!(e.draw_mesh_threadgroups([1;3], sizes[0], sizes[1]),
                Err(Error::Limit(Limit::MeshSimdGroup { object, size: [3,1,1], .. })) if object == object_bad)
            );
        }
        let object_size = [multiples[0], 1, 1];
        let mesh_size = [multiples[1], 1, 1];
        if let Some(arguments) = arguments {
            e.draw_mesh_threadgroups_indirect(&arguments, 4, object_size, mesh_size)
                .unwrap();
        } else if mode == 2 {
            e.draw_mesh_threads([multiples[0] - 2, 1, 1], object_size, mesh_size)
                .unwrap();
        } else {
            e.draw_mesh_threadgroups([1; 3], object_size, mesh_size)
                .unwrap();
        }
        e.end_encoding();
        cb.commit().unwrap();
        cb.wait_until_completed().unwrap();
        assert_eq!(cb.error(), None);
        let object_threads = multiples[0] - if mode == 2 { 2 } else { 0 };
        for (ptr, n) in [(object_ptr, object_threads), (mesh_ptr, multiples[1])] {
            // SAFETY: completion settled both Shared writes and no further GPU work uses them.
            let actual = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u32>(), 32) };
            let expected: Vec<u32> = (0..32)
                .map(|i| if i < n { i & !3 } else { u32::MAX })
                .collect();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select lavapipe"]
fn native_mesh_cpu_no_object_pixels() {
    no_object(false);
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_no_object_indirect() {
    no_object(true);
}

fn no_object(indirect: bool) {
    no_object_grid(indirect, [1; 3], true);
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_mesh_only_grid_limits_draw_nothing() {
    no_object_grid(false, [1024, 1024, 1], false);
    no_object_grid(true, [1024, 1024, 1], false);
    no_object_grid(false, [65536, 1, 1], false);
}

fn no_object_grid(indirect: bool, groups: [u32; 3], drawn: bool) {
    let instance = Instance::new(&[]).expect("instance");
    let physical = instance
        .physical_devices()
        .unwrap()
        .into_iter()
        .find(|p| {
            // SAFETY: this is a query on the live instance, with no logical GPU device.
            unsafe {
                instance
                    .raw()
                    .1
                    .get_physical_device_properties(p.raw())
                    .device_type
                    == ash::vk::PhysicalDeviceType::CPU
            }
        })
        .expect("CPU ICD required");
    let device = Device::new(&physical, DeviceOptions::default()).expect("CPU device");
    let bitcode = llvm_assemble(&fixtures_dir().join("engine/mesh_barrier.ll")).expect("fixture");
    let library = Library::from_air(&bitcode).unwrap();
    let function =
        |name| StageSource::Function(FunctionDescriptor::new(library.function(name).unwrap()));
    let mut descriptor = MeshPipelineDescriptor::new(function("mesh_barrier_writer"));
    descriptor.fragment = Some(function("mesh_barrier_fragment"));
    descriptor.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    let pipeline = device
        .new_mesh_render_pipeline_state(&descriptor, |_| Ok(Vec::new()))
        .expect("state");
    let info = pipeline.mesh_pipeline_info().expect("mesh info");
    assert_eq!(info.max_total_threads_per_object_threadgroup, 0);
    assert!(info.max_total_threads_per_mesh_threadgroup > 0);
    assert_eq!(info.mesh_thread_execution_width, 32);
    let plan = device
        .core()
        .translator
        .compile_mesh_pipeline(&descriptor, &metal2vulkan::Budget::standard())
        .unwrap();
    use metal2vulkan::cache::PipelineArtifact;
    let loaded = metal2vulkan::pipeline::RenderPipeline::from_bytes(
        &plan.to_bytes(),
        &device.core().translator,
    )
    .unwrap();
    assert_eq!(loaded.mesh_info, Some(info));
    assert_eq!(loaded.content_digest(), plan.content_digest());
    let block = device.take_block(MemoryClass::Shared, 256).unwrap();
    let control = device.new_buffer(block.id, 0, 16, Some(0)).unwrap();
    let pointer = control.contents().unwrap();
    // SAFETY: the live Shared buffer has sixteen bytes and is not in GPU use.
    unsafe {
        std::ptr::write_bytes(pointer.as_ptr(), 0, 16);
    }
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let target = device.new_texture_for_views(&td).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(target.clone());
    pass.color_attachments[0].load_action = LoadAction::Clear;
    pass.color_attachments[0].store_action = StoreAction::Store;
    pass.color_attachments[0].clear_color = ClearColor::new(0., 0., 0., 0.);
    let queue = device.new_command_queue(1).unwrap();
    let command = queue.command_buffer().unwrap();
    let arguments = indirect.then(|| gpu_arguments(&device, &command, groups));
    let mut encoder = command.render_command_encoder(&pass).unwrap();
    encoder.set_render_pipeline_state(&pipeline).unwrap();
    encoder.set_mesh_buffer(Some(&control), 0, 0).unwrap();
    if let Some(arguments) = &arguments {
        encoder
            .draw_mesh_threadgroups_indirect(arguments, 4, [1; 3], [1; 3])
            .unwrap();
    } else {
        encoder
            .draw_mesh_threadgroups(groups, [1; 3], [1; 3])
            .unwrap();
    }
    encoder.end_encoding();
    command.commit().unwrap();
    command.wait_until_completed().unwrap();
    assert_eq!(command.error(), None);
    // SAFETY: completion settled the Shared buffer and no further GPU work uses it.
    let actual = unsafe { std::slice::from_raw_parts(pointer.as_ptr(), 16) };
    let words = if drawn { [3u32, 2, 1, 7] } else { [0; 4] };
    let expected: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(actual, expected, "mesh invocation's memory write");
    let mut pixels = vec![0; 8 * 8 * 16];
    target
        .get_bytes(
            &mut pixels,
            8 * 16,
            8 * 8 * 16,
            Region {
                origin: [0; 3],
                size: [8, 8, 1],
            },
            0,
            0,
        )
        .unwrap();
    let pixel = if drawn { 0xaaaau32 } else { 0 };
    assert_eq!(
        &pixels[(7 * 8 + 7) * 16..(7 * 8 + 7) * 16 + 4],
        pixel.to_le_bytes(),
        "mesh triangle at pixel 7,7"
    );
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select lavapipe"]
fn native_mesh_cpu_pixels() {
    triangle(false);
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select lavapipe"]
fn native_mesh_cpu_classic_control() {
    triangle(true);
}

/// A ragged object grid must run only its live threads, including across uniform
/// barriers, divergent barriers and early returns. Compare every written word
/// against the fixture's independent threadgroup-memory model.
#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_partial_object_barriers() {
    let instance = Instance::new(&[]).unwrap();
    let physical = instance.physical_devices().unwrap();
    assert!(!physical.is_empty());
    assert!(physical.iter().all(|p| {
        // SAFETY: properties only; no hardware logical device is made.
        unsafe {
            instance
                .raw()
                .1
                .get_physical_device_properties(p.raw())
                .device_type
                == ash::vk::PhysicalDeviceType::CPU
        }
    }));
    let device = Device::new(&physical[0], DeviceOptions::default()).unwrap();
    let air = llvm_assemble(&fixtures_dir().join("engine/mesh_partial_barrier.ll")).unwrap();
    let library = Library::from_air(&air).unwrap();
    let function =
        |name| StageSource::Function(FunctionDescriptor::new(library.function(name).unwrap()));
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let target = device.new_texture_for_views(&td).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(target);
    pass.color_attachments[0].load_action = LoadAction::Clear;
    pass.color_attachments[0].store_action = StoreAction::Store;
    let queue = device.new_command_queue(1).unwrap();
    for (kind, name) in [
        (0, "mesh_partial_barrier_uniform"),
        (1, "mesh_partial_barrier_early_return"),
        (2, "mesh_partial_barrier_if"),
    ] {
        let mut d = MeshPipelineDescriptor::new(function("mesh_partial_barrier_mesh"));
        d.object = Some(function(name));
        d.fragment = Some(function("mesh_partial_barrier_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        let state = device
            .new_mesh_render_pipeline_state(&d, |_| Ok(Vec::new()))
            .unwrap();
        for (threads, local) in [([6, 1, 1], [4, 1, 1]), ([5, 3, 1], [4, 2, 1])] {
            let block = device.take_block(MemoryClass::Shared, 512).unwrap();
            let output = device.new_buffer(block.id, 0, 512, Some(0)).unwrap();
            let ptr = output.contents().unwrap();
            let mut expected = vec![0xdeadbeefu32; 128];
            expected[0] = 0;
            // SAFETY: live Shared buffer, no GPU use before its commit.
            unsafe {
                std::ptr::copy_nonoverlapping(expected.as_ptr().cast::<u8>(), ptr.as_ptr(), 512);
            }
            let cb = queue.command_buffer().unwrap();
            let mut e = cb.render_command_encoder(&pass).unwrap();
            e.set_render_pipeline_state(&state).unwrap();
            e.set_object_buffer(Some(&output), 0, 0).unwrap();
            let ctl: Vec<u8> = [2u32, 3, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            e.set_object_bytes(&ctl, 1).unwrap();
            e.draw_mesh_threads(threads, local, [1; 3]).unwrap();
            e.end_encoding();
            cb.commit().unwrap();
            cb.wait_until_completed().unwrap();
            assert_eq!(cb.error(), None);
            expected[0] = threads[0] * threads[1];
            for by in (0..threads[1]).step_by(local[1] as usize) {
                for bx in (0..threads[0]).step_by(local[0] as usize) {
                    let gx = local[0].min(threads[0] - bx);
                    let gy = local[1].min(threads[1] - by);
                    let n = gx * gy;
                    let stay = n.min(3);
                    let mut words: Vec<u32> = (0..n).map(|i| 3 * i + 1).collect();
                    let mut acc = vec![0u32; n as usize];
                    for _ in 0..2 {
                        let next: Vec<_> = (0..n).map(|i| words[((i + 1) % n) as usize]).collect();
                        for i in 0..n as usize {
                            acc[i] += next[i];
                            words[i] = next[i] + 100;
                        }
                    }
                    for y in 0..gy {
                        for x in 0..gx {
                            let tid = x + gx * y;
                            let value = match kind {
                                0 => acc[tid as usize] + words[((tid + 2) % n) as usize],
                                1 if tid < stay => ((tid + 1) % stay) * 3 + 1,
                                1 => 0xe0000000 | tid,
                                _ if tid < stay => ((tid + 1) % stay) * 5 + 2,
                                _ => 0xe1000000 | tid,
                            };
                            let at = (4 + 2 * (bx + x + threads[0] * (by + y))) as usize;
                            expected[at] = value;
                            expected[at + 1] = gx | (gy << 8) | (tid << 16);
                        }
                    }
                }
            }
            // SAFETY: completion settled the Shared writes, no pending GPU work.
            let actual = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u32>(), 128) };
            assert_eq!(actual, expected, "{name}: {threads:?} threads / {local:?}");
        }
    }
}

/// Distinct dynamic arenas must retain their contents across the barrier and
/// reach all eight payload words read by the mesh stage. Non-aligned lengths
/// round to Metal's sixteen bytes; a later size changes the specialization.
#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_object_dynamic_memory() {
    let instance = Instance::new(&[]).unwrap();
    let physical = instance.physical_devices().unwrap();
    assert!(!physical.is_empty());
    assert!(physical.iter().all(|p| {
        // SAFETY: properties only; no hardware logical device is made.
        unsafe {
            instance
                .raw()
                .1
                .get_physical_device_properties(p.raw())
                .device_type
                == ash::vk::PhysicalDeviceType::CPU
        }
    }));
    let device = Device::new(&physical[0], DeviceOptions::default()).unwrap();
    let air = llvm_assemble(&fixtures_dir().join("engine/mesh_object_memory.ll")).unwrap();
    let object = Library::from_air(&air).unwrap();
    let air = metal2vulkan_devtools::llvm_assemble_text(include_str!(
        "../../tests/fixtures/mesh-memory-receiver.ll"
    ))
    .unwrap();
    let mesh = Library::from_air(&air).unwrap();
    let source = |lib: &Library, name| {
        StageSource::Function(FunctionDescriptor::new(lib.function(name).unwrap()))
    };
    let mut d = MeshPipelineDescriptor::new(source(&mesh, "mesh_memory_receiver"));
    d.object = Some(source(&object, "mesh_object_memory_sums"));
    d.rasterization_enabled = false;
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    let state = device
        .new_mesh_render_pipeline_state(&d, |_| Ok(Vec::new()))
        .unwrap();
    assert_eq!(
        state
            .mesh_pipeline_info()
            .unwrap()
            .max_total_threads_per_object_threadgroup,
        16
    );
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(device.new_texture_for_views(&td).unwrap());
    pass.color_attachments[0].load_action = LoadAction::Clear;
    pass.color_attachments[0].store_action = StoreAction::Store;
    let queue = device.new_command_queue(1).unwrap();
    for (first, second) in [(61, 241), (80, 272)] {
        let b = device.take_block(MemoryClass::Shared, 256).unwrap();
        let input = device.new_buffer(b.id, 0, 64, Some(0)).unwrap();
        let b = device.take_block(MemoryClass::Shared, 256).unwrap();
        let output = device.new_buffer(b.id, 0, 32, Some(0)).unwrap();
        let values: Vec<u32> = (0..16).map(|i| i * 4 + first).collect();
        // SAFETY: both live Shared buffers are exclusively host-owned until commit.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                input.contents().unwrap().as_ptr(),
                64,
            );
            std::ptr::write_bytes(output.contents().unwrap().as_ptr(), 0xab, 32);
        }
        let cb = queue.command_buffer().unwrap();
        let mut e = cb.render_command_encoder(&pass).unwrap();
        e.set_render_pipeline_state(&state).unwrap();
        e.set_object_buffer(Some(&input), 0, 0).unwrap();
        e.set_mesh_buffer(Some(&output), 0, 0).unwrap();
        e.set_object_threadgroup_memory_length(first, 0).unwrap();
        e.set_object_threadgroup_memory_length(second, 1).unwrap();
        assert!(matches!(
            e.set_object_threadgroup_memory_length(16, 31),
            Err(Error::Refused(Refusal::BufferIndex { index: 31 }))
        ));
        assert!(matches!(
            e.draw_mesh_threadgroups([1; 3], [17, 1, 1], [8, 1, 1]),
            Err(Error::Limit(Limit::ThreadgroupThreads { .. }))
        ));
        e.draw_mesh_threadgroups([1; 3], [16, 1, 1], [8, 1, 1])
            .unwrap();
        e.end_encoding();
        cb.commit().unwrap();
        cb.wait_until_completed().unwrap();
        assert_eq!(cb.error(), None);
        let expected: Vec<u32> = (0u32..8)
            .map(|i| {
                let a = (i + 1) & 15;
                let b = (i + 5) & 15;
                let c = (i + 9) & 15;
                (values[a as usize] + a)
                    + ((values[b as usize] * 3) << 8)
                    + ((c + 7) << 16)
                    + ((100 + i + 3) << 24)
            })
            .collect();
        // SAFETY: GPU writes have completed; no later command touches the buffer.
        let actual = unsafe {
            std::slice::from_raw_parts(output.contents().unwrap().as_ptr().cast::<u32>(), 8)
        };
        assert_eq!(actual, expected, "dynamic lengths {first}, {second}");
    }
    let cb = queue.command_buffer().unwrap();
    let mut e = cb.render_command_encoder(&pass).unwrap();
    e.set_render_pipeline_state(&state).unwrap();
    e.set_object_threadgroup_memory_length(u32::MAX, 0).unwrap();
    assert!(
        matches!(
            e.draw_mesh_threadgroups([1; 3], [16, 1, 1], [8, 1, 1]),
            Err(Error::Translation { .. })
        ),
        "oversized arena must be refused before a GPU draw"
    );
    e.end_encoding();
}

fn triangle(classic: bool) {
    triangle_modes(classic, &[None]);
}

/// A GPU-only argument buffer, populated by a GPU copy in the same command
/// buffer before the draw, at a merely four-byte-aligned offset.
fn gpu_arguments(device: &Device, command: &CommandBuffer, counts: [u32; 3]) -> Buffer {
    let b = device.take_block(MemoryClass::Shared, 256).unwrap();
    let source = device.new_buffer(b.id, 0, 12, Some(0)).unwrap();
    let bytes: Vec<u8> = counts.iter().flat_map(|x| x.to_le_bytes()).collect();
    // SAFETY: this live Shared source has twelve bytes, and is not submitted yet.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), source.contents().unwrap().as_ptr(), 12);
    }
    let b = device.take_block(MemoryClass::Private, 256).unwrap();
    let args = device.new_buffer(b.id, 0, 20, Some(0)).unwrap();
    assert!(
        args.contents().is_none(),
        "argument counts must stay GPU-only"
    );
    let mut blit = command.blit_command_encoder().unwrap();
    blit.copy_from_buffer_to_buffer(&source, 0, &args, 4, 12)
        .unwrap();
    blit.end_encoding();
    args
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_gpu_written_indirect_counts_and_recovery() {
    // A contained failure, then a valid draw on the same queue/device, an empty
    // grid with otherwise huge axes, and another valid draw: no lost device or
    // stale command-buffer status may hide behind rebuilding the device.
    triangle_modes(
        false,
        &[
            Some([u32::MAX, 1, 1]),
            Some([1; 3]),
            Some([0, u32::MAX, u32::MAX]),
            Some([1; 3]),
        ],
    );
}

fn mesh_cpu_device() -> Device {
    let instance = Instance::new(&[]).unwrap();
    let devices = instance.physical_devices().unwrap();
    assert!(!devices.is_empty());
    assert!(devices.iter().all(|p| {
        // SAFETY: properties only; create no hardware logical device.
        unsafe {
            instance
                .raw()
                .1
                .get_physical_device_properties(p.raw())
                .device_type
                == ash::vk::PhysicalDeviceType::CPU
        }
    }));
    Device::new(&devices[0], DeviceOptions::default()).unwrap()
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_large_folded_grids_count_every_group_once() {
    let device = mesh_cpu_device();
    let air = metal2vulkan_devtools::llvm_assemble_text(include_str!(
        "../../tests/fixtures/object-grid-counter.ll"
    ))
    .unwrap();
    let object = Library::from_air(&air).unwrap();
    let air = llvm_assemble(&fixtures_dir().join("engine/mesh_partial_barrier.ll")).unwrap();
    let mesh = Library::from_air(&air).unwrap();
    let source = |l: &Library, name| {
        StageSource::Function(FunctionDescriptor::new(l.function(name).unwrap()))
    };
    let mut d = MeshPipelineDescriptor::new(source(&mesh, "mesh_partial_barrier_mesh"));
    d.object = Some(source(&object, "object_grid_counter"));
    d.rasterization_enabled = false;
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    let state = device
        .new_mesh_render_pipeline_state(&d, |_| Ok(Vec::new()))
        .unwrap();
    assert!(
        state.inner.compiled.draws.folded_object,
        "must exercise actual folded object execution"
    );
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(device.new_texture_for_views(&td).unwrap());
    pass.color_attachments[0].load_action = LoadAction::Clear;
    pass.color_attachments[0].store_action = StoreAction::Store;
    let queue = device.new_command_queue(1).unwrap();
    let limits = &device.core().translator.profile().limits().mesh;
    let total = limits.max_task_work_group_total_count;
    assert!(total < 5_000_000, "keep this CPU execution test bounded");
    for groups in [[65536, 1, 1], [33, 17, 5], [total + 1, 1, 1]] {
        let expected: u32 = groups.iter().product();
        let fold =
            metal2vulkan::bind::fold_object_grid(groups, groups, [1; 3], false, limits).unwrap();
        assert!(!fold.past);
        if groups[0] == total + 1 {
            assert!(fold.draws > 1, "must cross a native draw boundary");
        }
        for indirect in [false, true] {
            let b = device.take_block(MemoryClass::Shared, 256).unwrap();
            let out = device.new_buffer(b.id, 0, 4, Some(0)).unwrap();
            let cb = queue.command_buffer().unwrap();
            let args = indirect.then(|| gpu_arguments(&device, &cb, groups));
            let mut e = cb.render_command_encoder(&pass).unwrap();
            e.set_render_pipeline_state(&state).unwrap();
            e.set_object_buffer(Some(&out), 0, 0).unwrap();
            if let Some(args) = &args {
                e.draw_mesh_threadgroups_indirect(args, 4, [1; 3], [1; 3])
                    .unwrap();
            } else {
                e.draw_mesh_threadgroups(groups, [1; 3], [1; 3]).unwrap();
            }
            e.end_encoding();
            cb.commit().unwrap();
            cb.wait_until_completed().unwrap();
            assert_eq!(cb.error(), None);
            // SAFETY: the command completed and no later work reaches this buffer.
            let n = unsafe { out.contents().unwrap().as_ptr().cast::<u32>().read() };
            assert_eq!(n, expected, "{groups:?}, indirect={indirect}");
        }
    }
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_object_and_emitted_mesh_grids_are_independent() {
    let device = mesh_cpu_device();
    let air = llvm_assemble(&fixtures_dir().join("engine/mesh_draws.ll")).unwrap();
    let library = Library::from_air(&air).unwrap();
    let source =
        |name| StageSource::Function(FunctionDescriptor::new(library.function(name).unwrap()));
    let mut d = MeshPipelineDescriptor::new(source("mesh_draws_mesh"));
    d.object = Some(source("mesh_draws_object"));
    d.fragment = Some(source("mesh_draws_fragment"));
    for c in &mut d.color_attachments[..2] {
        *c = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    }
    let state = device
        .new_mesh_render_pipeline_state(&d, |_| Ok(Vec::new()))
        .unwrap();
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Uint, 8, 8);
    td.usage = TextureUsage::RENDER_TARGET;
    let targets = [
        device.new_texture_for_views(&td).unwrap(),
        device.new_texture_for_views(&td).unwrap(),
    ];
    let mut pass = RenderPassDescriptor::default();
    for (p, t) in pass.color_attachments.iter_mut().zip(&targets) {
        p.texture = Some(t.clone());
        p.load_action = LoadAction::Clear;
        p.store_action = StoreAction::Store;
        p.clear_color = ClearColor::new(0., 0., 0., 0.);
    }
    let queue = device.new_command_queue(1).unwrap();
    for indirect in [false, true] {
        let cb = queue.command_buffer().unwrap();
        let args = indirect.then(|| gpu_arguments(&device, &cb, [2, 1, 1]));
        let mut e = cb.render_command_encoder(&pass).unwrap();
        e.set_render_pipeline_state(&state).unwrap();
        let control: Vec<u8> = [1u32, 1, 0, 0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        e.set_object_bytes(&control, 0).unwrap();
        if let Some(args) = &args {
            e.draw_mesh_threadgroups_indirect(args, 4, [2, 1, 1], [3, 1, 1])
                .unwrap();
        } else {
            e.draw_mesh_threadgroups([2, 1, 1], [2, 1, 1], [3, 1, 1])
                .unwrap();
        }
        e.end_encoding();
        cb.commit().unwrap();
        cb.wait_until_completed().unwrap();
        assert_eq!(cb.error(), None);
        for (which, t) in targets.iter().enumerate() {
            let mut pixels = vec![0u8; 8 * 8 * 16];
            t.get_bytes(
                &mut pixels,
                8 * 16,
                8 * 8 * 16,
                Region {
                    origin: [0; 3],
                    size: [8, 8, 1],
                },
                0,
                0,
            )
            .unwrap();
            for y in 0..8 {
                for x in 0..8 {
                    let object = if y == 0 && x == 0 {
                        Some(0u32)
                    } else if y == 2 && x < 2 {
                        Some(1u32)
                    } else {
                        None
                    };
                    let expected = object.map_or([0; 4], |g| {
                        if which == 0 {
                            [g, 2 | (1 << 16), 2 | (1 << 10) | (1 << 20), 4 | (1 << 16)]
                        } else {
                            [x as u32, 0, (1 + g) | (1 << 16), 3 | (1 << 10) | (1 << 20)]
                        }
                    });
                    let bytes: Vec<u8> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let at = (y * 8 + x) * 16;
                    assert_eq!(
                        &pixels[at..at + 16],
                        bytes,
                        "attachment{which},({x},{y}),indirect={indirect}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "CPU Vulkan ICD only; explicitly select isolated lavapipe"]
fn native_mesh_cpu_attachment_and_unaligned_stage_variants_keep_mesh_metadata() {
    triangle_variants(false, &[None, Some([1; 3])], true);
}

fn triangle_modes(classic: bool, modes: &[Option<[u32; 3]>]) {
    triangle_variants(classic, modes, false);
}

fn triangle_variants(classic: bool, modes: &[Option<[u32; 3]>], variants: bool) {
    let instance = Instance::new(&[]).expect("Vulkan instance");
    let physical = instance
        .physical_devices()
        .expect("devices")
        .into_iter()
        .find(|p| {
            // SAFETY: this physical device belongs to the live instance. Only query;
            // never create a device on a GPU in this software-only test.
            unsafe {
                instance
                    .raw()
                    .1
                    .get_physical_device_properties(p.raw())
                    .device_type
                    == ash::vk::PhysicalDeviceType::CPU
            }
        })
        .expect("CPU ICD required; no hardware GPU is used");
    let device = Device::new(&physical, DeviceOptions::default()).expect("CPU device");
    let bitcode = llvm_assemble(&fixtures_dir().join(if classic {
        "examples/runtime_examples.ll"
    } else {
        "reflection/mesh_functions.ll"
    }))
    .expect("assemble owned AIR fixture");
    let library = Library::from_air(&bitcode).expect("library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("owned function"),
        ))
    };
    let mut descriptor = MeshPipelineDescriptor::new(function(if classic {
        "colored_vertex"
    } else {
        "reflection_mesh"
    }));
    if !classic {
        descriptor.object = Some(function("reflection_object"));
    }
    descriptor.fragment = Some(function(if classic {
        "colored_fragment"
    } else {
        "reflection_mesh_fragment"
    }));
    descriptor.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    if variants {
        descriptor.color_attachments[1] = descriptor.color_attachments[0];
    }
    let pipeline = if classic {
        let mut d =
            metal2vulkan::pipeline::RenderPipelineDescriptor::new(function("colored_vertex"));
        d.fragment = Some(function("colored_fragment"));
        d.color_attachments = descriptor.color_attachments;
        device
            .new_render_pipeline_state(&d, |_| Ok(Vec::new()))
            .unwrap()
    } else {
        device
            .new_mesh_render_pipeline_state(&descriptor, |_| Ok(Vec::new()))
            .unwrap()
    };
    let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
    if classic {
        assert_eq!(pipeline.mesh_pipeline_info(), None);
    } else {
        let info = pipeline.mesh_pipeline_info().unwrap();
        assert!(info.max_total_threads_per_object_threadgroup > 0);
        assert!(info.max_total_threads_per_mesh_threadgroup >= 3);
        assert_eq!(info.object_thread_execution_width, 32);
        assert_eq!(info.required_threads_per_mesh_threadgroup, [0; 3]);
    }
    td.usage = TextureUsage::RENDER_TARGET;
    let target = device.new_texture_for_views(&td).expect("target");
    let mut pass = RenderPassDescriptor::default();
    pass.color_attachments[0].texture = Some(target.clone());
    pass.color_attachments[0].load_action = LoadAction::Clear;
    pass.color_attachments[0].store_action = StoreAction::Store;
    pass.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
    let queue = device.new_command_queue(1).expect("queue");
    for &mode in modes {
        let command = queue.command_buffer().expect("command buffer");
        let arguments = mode.map(|counts| gpu_arguments(&device, &command, counts));
        let mut encoder = command
            .render_command_encoder(&pass)
            .expect("render encoder");
        encoder.set_render_pipeline_state(&pipeline).expect("state");
        let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        if classic {
            encoder
                .set_vertex_bytes(&floats(&[-0.75, -0.75, 0.75, -0.75, 0., 0.75]), 0)
                .unwrap();
            encoder
                .set_vertex_bytes(
                    &floats(&[1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1.]),
                    1,
                )
                .unwrap();
            encoder
                .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .unwrap();
        } else {
            let tint = floats(&[1., 0., 0., 1.]);
            let corners = floats(&[-0.75, -0.75, 0.75, -0.75, 0., 0.75]);
            if variants {
                let binding = |bytes: &[u8]| {
                    let block = device.take_block(MemoryClass::Shared, 256).unwrap();
                    let buffer = device.new_buffer(block.id, 0, 128, Some(0)).unwrap();
                    // SAFETY: this live Shared buffer has 128 bytes and is exclusively host-owned
                    // until this command commits. Offset four tests the stage's word lowering.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            buffer.contents().unwrap().as_ptr().add(4),
                            bytes.len(),
                        );
                    }
                    buffer
                };
                let object = binding(&tint);
                let mesh = binding(&corners);
                encoder.set_object_buffer(Some(&object), 4, 0).unwrap();
                encoder.set_mesh_buffer(Some(&mesh), 4, 1).unwrap();
            } else {
                encoder.set_object_bytes(&tint, 0).expect("object tint");
                encoder.set_mesh_bytes(&corners, 1).expect("mesh corners");
            }
            if let Some(arguments) = &arguments {
                encoder
                    .draw_mesh_threadgroups_indirect(arguments, 4, [1; 3], [3, 1, 1])
                    .unwrap();
            } else {
                encoder
                    .draw_mesh_threadgroups([1; 3], [1; 3], [3, 1, 1])
                    .expect("mesh draw");
            }
        }
        encoder.end_encoding();
        command.commit().expect("commit");
        command.wait_until_completed().expect("complete");
        if mode == Some([u32::MAX, 1, 1]) {
            assert_eq!(
                command.error(),
                Some(CommandBufferError::MeshGridPastLimits)
            );
            assert!(
                device.loss().is_none(),
                "a contained mesh limit must not lose the device"
            );
            continue;
        }
        assert_eq!(command.error(), None);
        let mut pixels = vec![0; 64 * 64 * 4];
        target
            .get_bytes(
                &mut pixels,
                64 * 4,
                64 * 64 * 4,
                Region {
                    origin: [0; 3],
                    size: [64, 64, 1],
                },
                0,
                0,
            )
            .expect("pixels");
        let at = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x + 1) * 4];
        let center = if mode.is_some_and(|c| c.contains(&0)) {
            [0, 0, 255, 255]
        } else {
            [255, 0, 0, 255]
        };
        assert_eq!(
            at(32, 32),
            center,
            "object payload + mesh buffer + fragment interpolation; {mode:?}"
        );
        assert_eq!(
            at(0, 0),
            [0, 0, 255, 255],
            "clear remains outside the triangle"
        );
    }
}
