use super::*;
use crate::tests::command::on_device::{each_device_with, finished, within};
use crate::tests::draw::on_device::{floats, pass, read, run, state, target, Buffers};
use crate::{Device, DeviceOptions};
use metal2vulkan::library::Library;
use metal2vulkan::metal::{BlendFactor, PixelFormat, TextureUsage};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use metal2vulkan_devtools::llvm_assemble_text;

const PRIMITIVE: PrimitiveType = PrimitiveType::TriangleStrip;
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

fn pipelines(name: &str, device: &Device) -> [RenderPipelineState; 2] {
    let air = llvm_assemble_text(include_str!("multi_draw.ll")).expect("assemble batch shaders");
    let library = Library::from_air(&air).unwrap();
    let stage =
        |entry| StageSource::Function(FunctionDescriptor::new(library.function(entry).unwrap()));
    ["constant_quad", "bounded_quad"].map(|entry| {
        let mut desc = RenderPipelineDescriptor::new(stage(entry));
        desc.fragment = Some(stage("quad_color"));
        let mut color = ColorAttachmentDescriptor::new(FORMAT);
        color.blending_enabled = true;
        color.source_rgb_blend_factor = BlendFactor::SourceAlpha;
        color.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        desc.color_attachments[0] = Some(color);
        state(name, device, &desc)
    })
}

fn quad(offset: u64, base_instance: u32) -> VertexOffsetDraw {
    VertexOffsetDraw {
        offset,
        vertex_start: 0,
        vertex_count: 4,
        instance_count: 1,
        base_instance,
    }
}

fn draw(encoder: &mut RenderCommandEncoder, item: VertexOffsetDraw) {
    encoder
        .draw_primitives(
            PRIMITIVE,
            item.vertex_start,
            item.vertex_count,
            item.instance_count,
            item.base_instance,
        )
        .unwrap();
}

fn direct(encoder: &mut RenderCommandEncoder, buffer: &Buffer, items: &[VertexOffsetDraw]) {
    for &item in items {
        encoder
            .set_vertex_buffer(Some(buffer), item.offset, 0)
            .unwrap();
        draw(encoder, item);
    }
}

fn batch(
    encoder: &mut RenderCommandEncoder,
    buffer: &Buffer,
    items: &[VertexOffsetDraw],
    consumed: usize,
) {
    assert_eq!(
        encoder
            .draw_primitives_batch(PRIMITIVE, 0, buffer, items)
            .unwrap(),
        consumed
    );
    if consumed > 1 {
        let slot = encoder
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .compiled
            .table_slot(0)
            .unwrap();
        let push = encoder
            .building()
            .last_draw_push
            .as_ref()
            .expect("the table push");
        assert!(push.start >= slot.address && push.end <= slot.address + 8);
        assert_ne!(
            encoder.push,
            encoder.batch_bytes[..encoder.push.len()],
            "the CPU holds the direct push"
        );
    }
}

fn options() -> DeviceOptions {
    DeviceOptions {
        multi_draw_indirect: true,
        ..DeviceOptions::default()
    }
}

#[test]
fn multi_draw_order_bounds_and_state_match_each_pixel() {
    each_device_with("multi_draw_pixels", options, |name, _, device| {
        let [constant, bounded] = pipelines(name, &device);
        let limit = device.draw_indirect_limit();
        if limit < 8 {
            assert_eq!(constant.inner.compiled.table_slot(0).is_some(), limit > 0);
            let mut buffers = Buffers::new(&device);
            let data = buffers.of(&device, &floats(&[-0.75, -0.75, 0.125, 0.25]));
            let color = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(1).unwrap();
            let command = queue.command_buffer().unwrap();
            let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
            encoder.set_render_pipeline_state(&constant).unwrap();
            let items = [quad(0, 1); 10];
            let before = device.counters().metrics();
            batch(&mut encoder, &data, &items, 0);
            encoder.end_encoding();
            run(name, &command);
            assert_eq!(
                device.counters().metrics().multi_draw_calls,
                before.multi_draw_calls
            );
            return;
        }
        assert!(constant
            .inner
            .compiled
            .table_slot(0)
            .unwrap()
            .bounds
            .is_none());
        assert!(bounded
            .inner
            .compiled
            .table_slot(0)
            .unwrap()
            .bounds
            .is_some());
        let mut buffers = Buffers::new(&device);
        let params = buffers.of(
            &device,
            &floats(
                &(0..24)
                    .flat_map(|i| {
                        [
                            -1.0 + (i % 4) as f32 * 0.375,
                            -1.0 + (i % 3) as f32 * 0.5,
                            (i + 1) as f32 / 32.0,
                            (24 - i) as f32 / 32.0,
                        ]
                    })
                    .collect::<Vec<_>>(),
            ),
        );
        let bytes = buffers.of(&device, &[64, 0, 32, 96, 128, 0, 0, 192]);
        let items: [_; 12] = std::array::from_fn(|i| VertexOffsetDraw {
            vertex_start: (i % 2) as u32,
            vertex_count: 4 - (i % 2) as u32,
            instance_count: 1 + (i % 3) as u32,
            ..quad((i * 16) as u64, i as u32)
        });
        let edge = [quad(1, 0), quad(7, 1), quad(7, 2), quad(0, 0)];
        let dynamic: [_; 12] = std::array::from_fn(|i| edge[i % edge.len()]);
        let queue = device.new_command_queue(4).unwrap();
        let render = |mdi| {
            let color = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
            let command = queue.command_buffer().unwrap();
            let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
            let series =
                |encoder: &mut RenderCommandEncoder, buffer, items: &[VertexOffsetDraw]| {
                    if mdi {
                        batch(encoder, buffer, items, items.len());
                    } else {
                        direct(encoder, buffer, items);
                    }
                };
            encoder.set_render_pipeline_state(&constant).unwrap();
            series(&mut encoder, &params, &items);
            draw(&mut encoder, quad(0, 1));
            encoder.set_vertex_buffer_offset(16 * 12, 0).unwrap();
            draw(&mut encoder, quad(0, 0));
            encoder.set_render_pipeline_state(&bounded).unwrap();
            series(&mut encoder, &bytes, &dynamic);
            draw(&mut encoder, quad(0, 1));
            encoder.set_render_pipeline_state(&constant).unwrap();
            series(&mut encoder, &params, &items[1..]);
            encoder.end_encoding();
            run(name, &command);
            read(&color, 4)
        };
        let plain = render(false);
        let before = device.counters().metrics();
        assert_eq!(
            render(true),
            plain,
            "{name}: alpha blending, draw IDs and state restoration"
        );
        let after = device.counters().metrics();
        let calls = after.multi_draw_calls - before.multi_draw_calls;
        let draws = after.multi_draw_items - before.multi_draw_items;
        assert_eq!(
            (calls, draws, after.ring_writes - before.ring_writes),
            (3, 32, 3)
        );
        assert_eq!(
            (after.pushes + after.pushes_held) - (before.pushes + before.pushes_held),
            9,
            "three heads, three table pushes and three ordinary draws"
        );
        assert!(
            plain
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[0] != 0)
                .count()
                > 12
        );
        println!("{name}: 64/64 identical pixels, {calls} MDI calls, {draws} merged draws, one table upload and push per MDI");

        for (label, item, max_red) in [
            ("negative in-range index", edge[0], 16),
            ("last byte", edge[1], 48),
            ("past the last byte", edge[2], 0),
            ("negative out-of-range index", edge[3], 0),
        ] {
            let render_edge = |mdi| {
                let color = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
                encoder.set_render_pipeline_state(&bounded).unwrap();
                let mut draws = [quad(6, 1); 9];
                draws[8] = item;
                if mdi {
                    batch(&mut encoder, &bytes, &draws, 9);
                } else {
                    direct(&mut encoder, &bytes, &draws);
                }
                encoder.end_encoding();
                run(name, &command);
                read(&color, 4)
            };
            let expected = render_edge(false);
            assert_eq!(render_edge(true), expected, "{name}: {label}");
            assert_eq!(
                expected.as_chunks::<4>().0.iter().map(|p| p[0]).max(),
                Some(max_red),
                "{label}"
            );
            println!("{name}: {label}, 64/64 identical pixels, max red {max_red}");
        }

        let color = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
        let command = queue.command_buffer().unwrap();
        let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
        encoder.set_render_pipeline_state(&constant).unwrap();
        let mut invalid = items;
        invalid[9].offset += 1;
        batch(&mut encoder, &params, &invalid, 9);
        let mut invalid_head = items;
        invalid_head[0].offset += 1;
        batch(&mut encoder, &params, &invalid_head, 0);
        invalid_head[0] = items[0];
        invalid_head[0].vertex_count = 0;
        batch(&mut encoder, &params, &invalid_head, 0);
        batch(&mut encoder, &params, &items[..8], 8);
        encoder
            .set_vertex_buffer(Some(&params), invalid[9].offset, 0)
            .unwrap();
        assert!(matches!(
            encoder.draw_primitives(PRIMITIVE, 0, 4, 1, 0),
            Err(Error::Refused(Refusal::BufferOffsetAlignment { .. }))
        ));
        invalid[0].offset += 1;
        assert!(matches!(
            encoder.draw_primitives_batch(PRIMITIVE, 0, &params, &invalid),
            Err(BatchStop::Draw { index: 0, .. })
        ));
        invalid[0] = items[0];
        invalid[4].vertex_count = 0;
        batch(&mut encoder, &params, &invalid, 1);
        batch(&mut encoder, &params, &items[..7], 0);
        encoder.set_render_pipeline_state(&bounded).unwrap();
        let mut over = dynamic;
        over[10].offset = bytes.length() + 1;
        batch(&mut encoder, &bytes, &over, 10);
        direct(&mut encoder, &bytes, &over[10..]);
        encoder.end_encoding();
        run(name, &command);
        println!(
            "{name}: invalid first offsets and zero vertices returned 0 on a clean binding. Other invalid draws stopped at prefixes 9, 1 and 10"
        );
    });
}

#[test]
fn multi_draw_builds_the_variant_from_warm_render_records() {
    let cache = std::env::temp_dir().join(format!("m2v-rt-multi-draw-{}", std::process::id()));
    std::fs::create_dir(&cache).unwrap();
    let mut cold = std::collections::VecDeque::new();
    for mdi in [false, true] {
        each_device_with(
            "multi_draw_cache",
            || DeviceOptions {
                multi_draw_indirect: mdi,
                pipeline_cache_dir: Some(cache.clone()),
                ..DeviceOptions::default()
            },
            |name, _, device| {
                let [constant, _] = pipelines(name, &device);
                let before = device.counters().metrics();
                let limit = device.draw_indirect_limit();
                let active = mdi && limit >= 8;
                assert_eq!(
                    constant.inner.compiled.table_slot(0).is_some(),
                    mdi && limit > 0
                );
                assert_eq!(before.render_records_read, 2 * u64::from(mdi));
                let mut buffers = Buffers::new(&device);
                let data = buffers.of(&device, &floats(&[-0.75, -0.75, 0.125, 0.25]));
                let color = target(&device, FORMAT, TextureUsage::RENDER_TARGET);
                let queue = device.new_command_queue(1).unwrap();
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass(&color, None)).unwrap();
                encoder.set_render_pipeline_state(&constant).unwrap();
                let items = vec![quad(0, 1); 2050];
                for clip in [DepthClipMode::Clip, DepthClipMode::Clamp] {
                    encoder.set_depth_clip_mode(clip).unwrap();
                    let consumed = if active {
                        let cap = (limit as usize).min(2048);
                        let consumed = cap + usize::from(clip == DepthClipMode::Clip);
                        batch(&mut encoder, &data, &items, consumed);
                        consumed
                    } else {
                        batch(&mut encoder, &data, &items, 0);
                        0
                    };
                    direct(&mut encoder, &data, &items[consumed..]);
                }
                encoder.end_encoding();
                run(name, &command);
                let pixels = read(&color, 4);
                if mdi {
                    assert_eq!((name.to_owned(), pixels), cold.pop_front().unwrap());
                    let metrics = device.counters().metrics();
                    if active {
                        assert_eq!(metrics.multi_draw_calls, 2);
                        assert_eq!(
                            metrics.pipelines_created - before.pipelines_created,
                            3,
                            "one plain Clamp pipeline and two variants"
                        );
                        println!(
                            "{name}: warm render record, 64/64 identical pixels, 2 MDI calls, {} merged draws across two raster states",
                            metrics.multi_draw_items
                        );
                    } else {
                        assert_eq!(metrics.multi_draw_calls, 0);
                    }
                } else {
                    cold.push_back((name.to_owned(), pixels));
                }
            },
        );
    }
    std::fs::remove_dir_all(&cache).unwrap();
}

#[test]
fn multi_draw_ring_is_retained_by_two_pending_command_buffers() {
    each_device_with("multi_draw_pending", options, |name, _, device| {
        let [constant, _] = pipelines(name, &device);
        let mut buffers = Buffers::new(&device);
        let data = [
            [-0.75, -0.75, 0.125, 0.25, 0.0, 0.0, 0.25, 0.125],
            [-0.5, -0.5, 0.25, 0.125, 0.25, 0.25, 0.125, 0.25],
        ]
        .map(|params| buffers.of(&device, &floats(&params)));
        let colors = std::array::from_fn::<_, 3, _>(|_| {
            target(&device, FORMAT, TextureUsage::RENDER_TARGET)
        });
        let queue = device.new_command_queue(4).unwrap();
        let gate = device.new_shared_event().unwrap();
        let occupied_chunks = || {
            device
                .core()
                .ring
                .chunks()
                .map(|(blocks, free)| blocks * crate::ring::SPARE - free)
        };
        let cap = (device.draw_indirect_limit() as usize).min(2048);
        if cap < 32 {
            if cap < 8 {
                let command = queue.command_buffer().unwrap();
                let mut encoder = command
                    .render_command_encoder(&pass(&colors[0], None))
                    .unwrap();
                encoder.set_render_pipeline_state(&constant).unwrap();
                let items = [quad(0, 1); 10];
                let before = device.counters().metrics();
                batch(&mut encoder, &data[0], &items, 0);
                encoder.end_encoding();
                run(name, &command);
                assert_eq!(
                    device.counters().metrics().multi_draw_calls,
                    before.multi_draw_calls
                );
            }
            return;
        }
        let record = |color: &Texture, mdi: bool| {
            let command = queue.command_buffer().unwrap();
            if mdi {
                command.encode_wait_for_event(gate.as_event(), 1).unwrap();
            }
            let mut encoder = command.render_command_encoder(&pass(color, None)).unwrap();
            encoder.set_render_pipeline_state(&constant).unwrap();
            if mdi {
                encoder
                    .set_vertex_bytes(&vec![0; CHUNK as usize], 30)
                    .unwrap();
            }
            let items: [_; 32] = std::array::from_fn(|i| quad((i % 2 * 16) as u64, (i % 4) as u32));
            for start in (0..10_000).step_by(items.len()) {
                let slice = &items[..(10_000 - start).min(items.len())];
                let buffer = &data[start / 256 % data.len()];
                if mdi {
                    batch(&mut encoder, buffer, slice, slice.len());
                } else {
                    direct(&mut encoder, buffer, slice);
                }
            }
            encoder.end_encoding();
            command
        };
        let before = device.counters().metrics();
        let occupied = occupied_chunks().unwrap();
        let pending = std::thread::scope(|scope| {
            let first = scope.spawn(|| record(&colors[0], true));
            let second = record(&colors[1], true);
            [first.join().unwrap(), second]
        });
        for command in &pending {
            command.commit().unwrap();
        }
        let mut held = 0;
        within("both command buffers' allocations", || {
            let Some(chunks) = occupied_chunks() else {
                return false;
            };
            held = chunks - occupied;
            true
        });
        gate.set_signaled_value(1);
        for command in &pending {
            finished(name, command);
            assert_eq!(command.error(), None);
        }
        assert!(
            held >= 12,
            "{name}: uploads crossed chunks in both pending command buffers"
        );
        within("retired ring chunks", || {
            occupied_chunks() == Some(occupied)
        });
        let after = device.counters().metrics();
        let calls = after.multi_draw_calls - before.multi_draw_calls;
        let draws = after.multi_draw_items - before.multi_draw_items;
        assert_eq!(
            (calls, draws, after.ring_writes - before.ring_writes),
            (626, 19_920, 628)
        );
        let heads =
            (after.pushes + after.pushes_held) - (before.pushes + before.pushes_held) - calls;
        assert_eq!(
            heads, 80,
            "one direct head per 256 draws in each command buffer"
        );
        assert_eq!(
            after.pipelines_created - before.pipelines_created,
            1,
            "one shared variant pipeline"
        );
        run(name, &record(&colors[2], false));
        let expected = read(&colors[2], 4);
        for color in &colors[..2] {
            assert_eq!(read(color, 4), expected);
        }
        println!(
            "{name}: 128/128 identical pixels across two pending CBs, {held} ring chunks returned, {calls} MDI calls, {draws} merged draws, {heads} direct heads"
        );
    });
}
