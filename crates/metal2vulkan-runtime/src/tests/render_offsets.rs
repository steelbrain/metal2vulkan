use super::{
    update_offset, BindingStride, DrawBinding, DrawPlace, FieldValue, OffsetLayout, OffsetUse,
    PulledBuffer, FRAGMENT, VERTEX,
};
use crate::hazard::Access;

#[test]
fn indexes_offset_uses_by_stage_and_slot() {
    let layout = OffsetLayout::new(
        &[
            (
                DrawPlace::Push(4),
                FRAGMENT,
                FieldValue::BufferAddress { slot: 3, mask: 15 },
            ),
            (DrawPlace::Push(12), VERTEX, FieldValue::BufferBounds(3)),
            (DrawPlace::Push(20), FRAGMENT, FieldValue::BufferBounds(3)),
            (DrawPlace::Push(28), VERTEX, FieldValue::Word(42)),
            (
                DrawPlace::Push(32),
                VERTEX,
                FieldValue::BufferAddress { slot: 5, mask: 0 },
            ),
            (
                DrawPlace::Push(40),
                FRAGMENT,
                FieldValue::BufferAddress { slot: 5, mask: 0 },
            ),
        ],
        &[(7, 4), (1, 3)].map(|(binding, index)| DrawBinding {
            binding,
            index,
            stride: BindingStride::Static(16),
            mask: u64::from(binding) & 3,
            end: 16,
            per_vertex: true,
        }),
        &[PulledBuffer {
            index: 5,
            mask: 3,
            end: 16,
            stride: Some(32),
            per_vertex: true,
        }],
        &[(FRAGMENT, 3, Access::Read), (VERTEX, 4, Access::Write)],
    );
    // The vertex function fetches attributes of 4 bytes from its slot 5.
    assert!(matches!(
        layout.uses(VERTEX, 5),
        [OffsetUse::Address { at: 32, mask: 3 }]
    ));
    assert!(matches!(
        layout.uses(FRAGMENT, 5),
        [OffsetUse::Address { at: 40, mask: 0 }]
    ));
    assert!(matches!(
        layout.uses(VERTEX, 4),
        [OffsetUse::Vertex {
            binding: 0,
            mask: 3
        }]
    ));
    let vertex = layout.uses(VERTEX, 3);
    assert_eq!(vertex.len(), 2);
    assert!(vertex.iter().any(|used| matches!(
        used,
        OffsetUse::Vertex {
            binding: 1,
            mask: 1
        }
    )));
    assert!(vertex
        .iter()
        .any(|used| matches!(used, OffsetUse::Bounds(12))));
    let fragment = layout.uses(FRAGMENT, 3);
    assert_eq!(fragment.len(), 2);
    assert!(fragment
        .iter()
        .any(|used| matches!(used, OffsetUse::Address { at: 4, mask: 15 })));
    assert!(fragment
        .iter()
        .any(|used| matches!(used, OffsetUse::Bounds(20))));
    assert!(layout.uses(FRAGMENT, 4).is_empty());
    assert!(!layout.writes([0, 1 << 4, 0, 0]));
    assert!(layout.writes([1 << 4, 0, 0, 0]));

    let mut offset = 0;
    let mut dirty = 0;
    update_offset(&mut offset, 0, &mut dirty, 3);
    assert_eq!(dirty, 0);
    update_offset(&mut offset, 16, &mut dirty, 3);
    update_offset(&mut offset, 32, &mut dirty, 3);
    assert_eq!(dirty, 1 << 3);
    assert_eq!(offset, 32);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::super::{depth_range, fill_push, RenderCommandEncoder};
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::each_device_in_both_forms;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        descriptor, examples, library, pass, state, target, Buffers,
    };
    use crate::{
        Buffer, BufferLayout, CommandBuffer, ComputePipelineDescriptor, Device, DispatchType,
        Error, IndexBuffer, IndexClass, MemoryClass, Refusal, TextureDescriptor, TexturePlace,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, Library};
    use metal2vulkan::metal::{
        DataType, IndexType, PixelFormat, PrimitiveType, TextureType, TextureUsage, VertexFormat,
    };
    use metal2vulkan::pipeline::{
        FunctionDescriptor, StageSource, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
        VertexDescriptor,
    };
    use metal2vulkan_devtools::engine_dir;

    fn draw(encoder: &mut RenderCommandEncoder, count: u32) -> Result<(), Error> {
        encoder.draw_primitives(PrimitiveType::Triangle, 0, count, 1, 0)
    }

    fn compare_full_push(encoder: &RenderCommandEncoder) {
        let Some(state) = &encoder.pipeline else {
            unreachable!("a drawn pipeline");
        };
        let mut full = Vec::new();
        fill_push(
            (
                &mut full,
                &mut [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            ),
            (
                &encoder.tables,
                (encoder.facts.nil, &encoder.core.arrays.tables),
                [0; 3],
            ),
            (
                [
                    encoder.alpha_test,
                    encoder.viewports.len() as u32,
                    encoder.factor_stride as u32,
                    encoder.factor_scale.to_bits(),
                    encoder.patch_control_points,
                ],
                &encoder.blend_color,
            ),
            (
                |at| depth_range(&encoder.viewports[at], encoder.raster.clip.clamps()),
                |_| [0.0; 4],
            ),
            (&encoder.pass, Some(&encoder.elsewhere())),
            state,
        );
        assert_eq!(encoder.push, full);
    }

    fn changed_words(before: &[u8], after: &[u8]) -> std::ops::Range<usize> {
        let mut bytes = before.iter().zip(after);
        let first = bytes.clone().position(|(old, new)| old != new).unwrap();
        let last = bytes.rposition(|(old, new)| old != new).unwrap();
        first / 4 * 4..(last + 1).next_multiple_of(4)
    }

    fn dispatch(
        device: &Device,
        commands: &CommandBuffer,
        library: &Library,
        data: &Buffer,
        output: &Buffer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let function = library.function("scale_and_offset")?;
        let desc = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            function,
        )));
        let pipeline =
            device.new_compute_pipeline_state(&desc, crate::tests::no_constexpr_samplers)?;
        let mut encoder = commands.compute_command_encoder(DispatchType::Serial)?;
        encoder.set_compute_pipeline_state(&pipeline)?;
        encoder.set_buffer(Some(data), 0, 0)?;
        encoder.set_buffer(Some(output), 0, 1)?;
        encoder.set_buffer(Some(data), 16, 2)?;
        encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1])?;
        encoder.end_encoding();
        Ok(())
    }

    #[test]
    fn draws_from_the_same_buffers_with_new_offsets() {
        let (examples, colors, attributes) = (
            examples(),
            library(&engine_dir().join("a2c_coverage.ll")),
            library(&engine_dir().join("fca_vertex_unread_attribute.ll")),
        );
        each_device_in_both_forms(|name, _, device| {
            let exercise = || -> Result<(), Box<dyn std::error::Error>> {
                let format = PixelFormat::RGBA8Unorm;
                let mut desc = descriptor(&examples, "colored_fragment", format);
                desc.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                    colors.function("a2c_color")?,
                )));
                let addressed = state(name, &device, &desc);
                let mut attribute =
                    FunctionDescriptor::new(attributes.function("fca_vertex_unread_attribute")?);
                attribute.constants = FunctionConstantValues::defaults()
                    .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
                attribute.specialized = true;
                desc.vertex = StageSource::Function(attribute);
                let mut vertex = VertexDescriptor::new();
                for a in 0..2 {
                    vertex.attributes.insert(
                        a,
                        VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0),
                    );
                }
                vertex
                    .layouts
                    .insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
                desc.vertex_descriptor = Some(vertex);
                let fixed = state(name, &device, &desc);

                let mut buffers = Buffers::new(&device);
                let data = buffers.of(&device, &[0; 256]);
                let output = buffers.of(&device, &[0; 256]);
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let pass = pass(&color, None);
                let queue = device.new_command_queue(4)?;
                let commands = queue.command_buffer()?;
                let mut encoder = commands.render_command_encoder(&pass)?;
                encoder.set_render_pipeline_state(&addressed)?;
                encoder.set_vertex_buffer(Some(&data), 0, 0)?;
                encoder.set_vertex_buffer(Some(&data), 0, 1)?;
                encoder.set_fragment_buffer(Some(&data), 0, 0)?;
                draw(&mut encoder, 3)?;
                let first = encoder.push.clone();
                let lends = encoder.building().buffer_lends;

                encoder.set_fragment_buffer_offset(16, 0)?;
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                let fragment = changed_words(&first, &encoder.push);
                assert!(fragment.start > 0 && fragment.len() < first.len());
                assert_eq!(encoder.building().last_draw_push, Some(fragment.clone()));
                let submitted = encoder.push.clone();

                encoder.set_fragment_buffer_offset(32, 0)?;
                draw(&mut encoder, 0)?;
                compare_full_push(&encoder);
                assert_eq!(encoder.building().last_draw_push, Some(fragment));
                let pending = encoder.push.clone();
                assert_ne!(pending, submitted);
                encoder.set_vertex_buffer_offset(16, 0)?;
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                let accumulated = changed_words(&submitted, &encoder.push);
                let vertex_only = changed_words(&pending, &encoder.push);
                assert!(accumulated.len() > vertex_only.len());
                println!("draw_offsets: {name}: push after empty draw {accumulated:?}");
                assert_eq!(encoder.building().last_draw_push, Some(accumulated));
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.building().last_draw_push, None);

                for offset in [16, 32, 48] {
                    encoder.set_vertex_buffer(Some(&data), offset, 0)?;
                    encoder.set_vertex_buffer_offset(offset, 1)?;
                    encoder.set_fragment_buffer(Some(&data), offset, 0)?;
                    encoder.set_fragment_buffer_offset(offset + 16, 0)?;
                    assert!(encoder.facts.held && encoder.push_filled);
                    assert_eq!(encoder.building().buffer_lends, lends);
                    // A zero-count draw still checks its bindings, but cannot fill push bytes.
                    draw(&mut encoder, 0)?;
                    assert!(encoder.push_filled);
                    assert_ne!(encoder.push, first);
                    compare_full_push(&encoder);
                    draw(&mut encoder, 3)?;
                }
                encoder.set_fragment_buffer_offset(1, 0)?;
                assert!(matches!(
                    draw(&mut encoder, 0),
                    Err(Error::Refused(Refusal::BufferOffsetAlignment {
                        index: 0,
                        offset: 1,
                        alignment: 16
                    }))
                ));
                assert!(!encoder.facts.held && !encoder.push_filled);
                encoder.set_fragment_buffer(Some(&output), 0, 0)?;
                assert_eq!(encoder.building().buffer_lends, lends + 1);
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);

                encoder.set_vertex_buffer_offset(64, 0)?;
                encoder.set_render_pipeline_state(&fixed)?;
                assert!(!encoder.facts.held && !encoder.push_filled);
                assert_eq!(encoder.dirty_offsets, [0; crate::render::TABLES]);
                draw(&mut encoder, 3)?;
                // Without unified memory the shader fetches every attribute, and the new offset
                // moves the address the draw pushes: it binds no vertex buffer.
                let pulls = !device.has_unified_memory();
                if pulls {
                    assert!(encoder.facts.vertex.is_empty());
                    let before = encoder.push.clone();
                    encoder.set_vertex_buffer_offset(96, 0)?;
                    draw(&mut encoder, 3)?;
                    compare_full_push(&encoder);
                    assert_ne!(encoder.push, before);
                } else {
                    assert_eq!(encoder.facts.vertex.len(), 1);
                    let old = encoder.facts.vertex[0].2;
                    encoder.set_vertex_buffer_offset(96, 0)?;
                    draw(&mut encoder, 3)?;
                    assert_eq!(encoder.facts.vertex[0].2, old + 32);
                }
                encoder.set_vertex_buffer_offset(data.length(), 0)?;
                let past = draw(&mut encoder, 0);
                if pulls {
                    // Such a fetch reads zero past the buffer's end: nothing refuses the bind.
                    past?;
                } else {
                    assert!(matches!(
                        past,
                        Err(Error::Refused(Refusal::VertexBufferOffset {
                            index: 0,
                            offset: 256,
                            length: 256
                        }))
                    ));
                }
                encoder.end_encoding();

                dispatch(&device, &commands, &examples, &data, &output)?;
                let mut encoder = commands.render_command_encoder(&pass)?;
                encoder.set_render_pipeline_state(&addressed)?;
                encoder.set_vertex_buffer(Some(&data), 0, 0)?;
                encoder.set_vertex_buffer(Some(&data), 0, 1)?;
                encoder.set_fragment_buffer(Some(&output), 0, 0)?;
                encoder.set_vertex_buffer_offset(16, 0)?;
                draw(&mut encoder, 0)?;
                assert!(encoder.facts.held);
                assert!(!encoder.push_filled);
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                encoder.end_encoding();
                ran(name, &commands);
                Ok(())
            };
            let result = exercise();
            assert!(result.is_ok(), "{name}: {result:?}");
            if !device.has_unified_memory() {
                let result = check_managed_indices(name, &device, &examples);
                assert!(result.is_ok(), "{name}: {result:?}");
            }
        });
    }

    fn check_managed_indices(name: &str, device: &Device, examples: &Library) -> Result<(), Error> {
        let format = PixelFormat::RGBA8Unorm;
        let pipeline = state(
            name,
            device,
            &descriptor(examples, "colored_fragment", format),
        );
        let mut buffers = Buffers::new(device);
        let data = buffers.of(device, &[0; 256]);
        let bytes = buffers.of(device, &[0; 512]);
        let backing = device.take_block(MemoryClass::Private, 512)?;
        let indices = device.new_managed_buffer(
            (bytes.block(), bytes.offset()),
            Some((backing.id, 0)),
            512,
            0,
        )?;
        let mut desc = TextureDescriptor::new(TextureType::Type2D, format, 16, 4);
        desc.usage = TextureUsage::SHADER_READ;
        let i = IndexClass::Texture.range().start;
        device.grant_indices(IndexClass::Texture, i, 1)?;
        let texture = indices.new_texture(&desc, Some(i), 0, 68)?;
        assert!(indices.managed_overs().is_some(), "{name}: separate image");

        let queue = device.new_command_queue(4)?;
        let commands = queue.command_buffer()?;
        let mut blit = commands.blit_command_encoder()?;
        blit.copy_from_buffer(
            &data,
            BufferLayout {
                offset: 0,
                bytes_per_row: 64,
                bytes_per_image: 0,
            },
            [16, 4, 1],
            &texture,
            TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            },
        )?;
        blit.end_encoding();
        let color = target(device, format, TextureUsage::RENDER_TARGET);
        let mut encoder = commands.render_command_encoder(&pass(&color, None))?;
        encoder.set_render_pipeline_state(&pipeline)?;
        encoder.set_vertex_buffer(Some(&data), 0, 0)?;
        encoder.set_vertex_buffer(Some(&data), 0, 1)?;
        draw(&mut encoder, 3)?;
        assert!(encoder.facts.held && encoder.push_filled && !encoder.facts.managed);
        let triangle = PrimitiveType::Triangle;
        let indexed = IndexBuffer {
            buffer: &indices,
            offset: 0,
            index_type: IndexType::UInt16,
        };
        encoder.set_vertex_buffer_offset(16, 0)?;
        encoder.draw_indexed_primitives(
            triangle,
            0,
            IndexBuffer {
                buffer: &data,
                ..indexed
            },
            1,
            0,
            0,
        )?;
        assert!(
            encoder.push_filled,
            "{name}: Shared index takes the fast path"
        );

        let counters = device.counters();
        let copies = counters.metrics().over_copies;
        encoder.set_vertex_buffer_offset(32, 0)?;
        encoder.draw_indexed_primitives(triangle, 0, indexed, 1, 0, 0)?;
        assert!(
            encoder.facts.held && encoder.push_filled,
            "{name}: Managed index takes the fast path"
        );
        compare_full_push(&encoder);
        assert_eq!(counters.metrics().over_copies, copies);

        draw(&mut encoder, 3)?;
        encoder.set_vertex_buffer_offset(48, 0)?;
        encoder.draw_indexed_primitives(triangle, 3, indexed, 1, 0, 0)?;
        assert_eq!(counters.metrics().over_copies, copies + 1);
        compare_full_push(&encoder);

        encoder.set_vertex_buffer(Some(&indices), 0, 0)?;
        draw(&mut encoder, 3)?;
        assert!(encoder.facts.managed && encoder.push_filled);
        let first = encoder.push.clone();
        encoder.set_vertex_buffer_offset(16, 0)?;
        draw(&mut encoder, 0)?;
        assert!(
            encoder.facts.held && encoder.push_filled && encoder.facts.managed,
            "{name}: Managed slot takes the fast path"
        );
        assert_ne!(encoder.push, first);
        compare_full_push(&encoder);
        draw(&mut encoder, 3)?;
        println!("draw_managed_indices: {name}: fast path for index and slot, one copy back");
        encoder.end_encoding();
        ran(name, &commands);
        Ok(())
    }
}
