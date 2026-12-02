use super::{update_offset, DrawPlace, FieldValue, OffsetLayout, OffsetUse, FRAGMENT, VERTEX};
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
        ],
        &[(7, 4), (1, 3)],
        &[(FRAGMENT, 3, Access::Read), (VERTEX, 4, Access::Write)],
    );
    assert!(matches!(layout.uses(VERTEX, 4), [OffsetUse::Vertex(0)]));
    let vertex = layout.uses(VERTEX, 3);
    assert_eq!(vertex.len(), 2);
    assert!(vertex
        .iter()
        .any(|used| matches!(used, OffsetUse::Vertex(1))));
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
    assert!(!layout.writes([0, 1 << 4]));
    assert!(layout.writes([1 << 4, 0]));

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
    use super::super::{fill_push, RenderCommandEncoder};
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, library, pass, run, state, target, Buffers,
    };
    use crate::{
        Buffer, CommandBuffer, ComputePipelineDescriptor, Device, DispatchType, Error, Refusal,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, Library};
    use metal2vulkan::metal::{DataType, PixelFormat, PrimitiveType, TextureUsage, VertexFormat};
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
            (&mut full, &mut [Vec::new(), Vec::new()]),
            (&encoder.tables, encoder.facts.nil, 0),
            [encoder.alpha_test, encoder.viewport_count as u32],
            (&encoder.moved, &encoder.shadow_slots, &encoder.pass),
            state,
        );
        assert_eq!(encoder.push, full);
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
        let (Some(examples), Some(colors), Some(attributes)) = (
            examples(),
            library(&engine_dir().join("a2c_coverage.ll")),
            library(&engine_dir().join("fca_vertex_unread_attribute.ll")),
        ) else {
            return;
        };
        each_device("draw_offsets", |name, _, device| {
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
                assert_eq!(encoder.dirty_offsets, [0; 2]);
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.facts.vertex.len(), 1);
                let old = encoder.facts.vertex[0].2;
                encoder.set_vertex_buffer_offset(96, 0)?;
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.facts.vertex[0].2, old + 32);
                encoder.set_vertex_buffer_offset(data.length(), 0)?;
                assert!(matches!(
                    draw(&mut encoder, 0),
                    Err(Error::Refused(Refusal::VertexBufferOffset {
                        index: 0,
                        offset: 256,
                        length: 256
                    }))
                ));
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
                run(name, &commands);
                Ok(())
            };
            let result = exercise();
            assert!(result.is_ok(), "{name}: {result:?}");
        });
    }
}
