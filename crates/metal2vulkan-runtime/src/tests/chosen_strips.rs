//! Executions of indexed strips a kernel encoded (`crate::render_encoder::chosen_states`), under a
//! device cfg on every device of the cfg's kind, with the owned fixture
//! `shader_programs/strip_restarts.ll`: each reads its indices in the buffer their address lies in,
//! one of the pool's or an import of the host's memory, and one whose indices lie in no buffer draws
//! nothing, beside others that do.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{library, pass, read, target, Buffers};
    use crate::tests::import::on_device::HostImport;
    use crate::tests::indirect::on_device::{commands, each_form, flagged, kernel, ok, words};
    use crate::{
        CullMode, Device, DispatchType, IndexBuffer, IndexType, IndirectCommandBufferDescriptor,
        IndirectCommandType, PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPipelineState,
        Resource, ResourceUsage, TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The texels a pass of `state` that `body` records draws, from opaque black.
    fn drawn(
        name: &str,
        device: &Device,
        state: &RenderPipelineState,
        body: impl FnOnce(&mut RenderCommandEncoder),
    ) -> Vec<u8> {
        let color = target(device, PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
        let queue = ok(name, device.new_command_queue(4));
        let command_buffer = ok(name, queue.command_buffer());
        let mut e = ok(
            name,
            command_buffer.render_command_encoder(&pass(&color, None)),
        );
        ok(name, e.set_render_pipeline_state(state));
        e.set_cull_mode(CullMode::None);
        body(&mut e);
        e.end_encoding();
        ran(name, &command_buffer);
        read(&color, 16)
    }

    #[test]
    fn every_device_draws_a_kernel_s_strips_where_their_addresses_say() {
        strips(false);
    }

    /// The same, the wide indices in host memory the device imports.
    #[test]
    fn every_device_draws_a_kernel_s_strips_from_host_memory() {
        strips(true);
    }

    fn strips(imported: bool) {
        const STRIP: PrimitiveType = PrimitiveType::TriangleStrip;
        each_form(|name, _, device| {
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW_INDEXED;
            d.inherit_pipeline_state = true;
            d.inherit_buffers = true;
            let Some(commands) = commands(name, &device, &d, 4) else {
                return;
            };
            commands.reset(0..4).expect("a reset");
            let library = library(&fixtures_dir().join("shader_programs/strip_restarts.ll"));
            let encoder = kernel(name, &device, &library, "srs_read");
            let state = flagged(name, &device, &library, ("srs_vertex", "srs_fragment"));
            let mut buffers = Buffers::new(&device);
            // A quarter of the target for each command, in the fixture's pixels of 32 by 8.
            let quarters: Vec<u8> = [[0.0, 0.0], [16.0, 0.0], [0.0, 4.0], [16.0, 4.0]]
                .iter()
                .flat_map(|[x, y]| [[*x, *y], [x + 16.0, *y], [*x, y + 4.0], [x + 16.0, y + 4.0]])
                .flat_map(|[x, y]: [f32; 2]| [x.to_le_bytes(), y.to_le_bytes()])
                .flatten()
                .collect();
            let places = buffers.of(&device, &quarters);
            let across = buffers.of(&device, &0f32.to_le_bytes());
            let narrow: Vec<u8> = (0u16..16).flat_map(u16::to_le_bytes).collect();
            let narrow = buffers.of(&device, &narrow);
            let indices = words(&Vec::from_iter(0..16));
            let host = match imported {
                true => match HostImport::sized(name, &device, 64) {
                    None => return,
                    host => host,
                },
                false => None,
            };
            let wide = match &host {
                Some(host) => {
                    // SAFETY: the memory is longer than the indices, the test's own, and no command
                    // reads it yet.
                    unsafe {
                        let into = host.pointer.as_ptr();
                        std::ptr::copy_nonoverlapping(indices.as_ptr(), into, indices.len());
                    }
                    host.buffer.clone()
                }
                None => buffers.of(&device, &indices),
            };
            // The last but one 4 GiB past the wide indices, where the device has no buffer.
            let plans = [[0, 0], [1, 4], [1, 0x3fff_fff0], [1, 12]];
            let plan: Vec<u32> = (plans.iter())
                .flat_map(|&[wide, first]| [STRIP.as_raw(), wide, first, 4])
                .collect();
            let plan = buffers.of(&device, &words(&plan));
            let held = buffers.of(&device, &commands.gpu_resource_id().to_le_bytes());

            let queue = ok(name, device.new_command_queue(4));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let kind = DispatchType::Serial;
            let mut e = ok(name, command_buffer.compute_command_encoder(kind));
            ok(name, e.set_compute_pipeline_state(&encoder));
            let written = Resource::IndirectCommandBuffer(&commands);
            ok(name, e.use_resource(written, ResourceUsage::WRITE));
            for (buffer, slot) in [(&held, 0), (&plan, 1), (&narrow, 2), (&wide, 3)] {
                ok(name, e.set_buffer(Some(buffer), 0, slot));
            }
            ok(name, e.dispatch_threads([4, 1, 1], [1, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);

            let trips = || device.counters().metrics().indirect_state_trips;
            let before = trips();
            let executed = drawn(name, &device, &state, |e| {
                ok(name, e.set_vertex_buffer(Some(&places), 0, 0));
                ok(name, e.set_vertex_buffer(Some(&across), 0, 1));
                for buffer in [&narrow, &wide] {
                    ok(
                        name,
                        e.use_resource(Resource::Buffer(buffer), ResourceUsage::READ),
                    );
                }
                ok(name, e.execute_commands_in_buffer(&commands, 0..4));
            });
            assert_eq!(trips() - before, 1, "{name}");
            let wanted = drawn(name, &device, &state, |e| {
                ok(name, e.set_vertex_buffer(Some(&places), 0, 0));
                ok(name, e.set_vertex_buffer(Some(&across), 0, 1));
                for (at, buffer, offset, index_type) in [
                    (0, &narrow, 0, IndexType::UInt16),
                    (1, &wide, 16, IndexType::UInt32),
                    (3, &wide, 48, IndexType::UInt32),
                ] {
                    let indices = IndexBuffer {
                        buffer,
                        offset,
                        index_type,
                    };
                    ok(name, e.draw_indexed_primitives(STRIP, 4, indices, 1, 0, at));
                }
            });
            assert_eq!(executed, wanted, "{name}");
            let drew = |mark: u32| {
                (wanted
                    .chunks(16)
                    .filter(|texel| texel[..4] == mark.to_le_bytes()))
                .count()
            };
            assert_eq!([1, 2, 3, 4].map(drew), [16, 16, 0, 16], "{name}");
            drop((commands, wide));
            if let Some(host) = host {
                host.end(&device);
            }
        });
    }
}
