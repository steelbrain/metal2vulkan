//! Queue-stage barriers, under a device cfg on every device of the cfg's kind: a blit, a compute
//! and a render encoder's `barrier_after_queue_stages` records nothing (the same submissions,
//! passes, bytes copied and barriers of each cause as the same encoders without it), and each
//! encoder after it sees what the encoders before it in the command buffer wrote.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::compute::on_device::{step, words, WORDS};
    use crate::tests::draw::on_device::pass;
    use crate::tests::labels::Label;
    use crate::{
        BufferLayout, ClearColor, DispatchType, MemoryClass, Metrics, PixelFormat,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };

    /// The target's side in texels.
    const SIDE: u32 = 4;

    /// The submissions, passes, bytes copied and barriers of each cause from `before` to `after`.
    fn delta(before: &Metrics, after: &Metrics) -> [u64; 13] {
        [
            after.submissions - before.submissions,
            after.passes - before.passes,
            after.bytes_copied - before.bytes_copied,
            after.barriers - before.barriers,
            after.pass_start_barriers - before.pass_start_barriers,
            after.pass_home_barriers - before.pass_home_barriers,
            after.blit_barriers - before.blit_barriers,
            after.dispatch_hazard_barriers - before.dispatch_hazard_barriers,
            after.dispatch_encoder_end_barriers - before.dispatch_encoder_end_barriers,
            after.dispatch_pass_end_barriers - before.dispatch_pass_end_barriers,
            after.segment_end_barriers - before.segment_end_barriers,
            after.other_barriers - before.other_barriers,
            after.in_pass_barriers - before.in_pass_barriers,
        ]
    }

    /// One command buffer of four encoders, each calling `barrier_after_queue_stages` first where
    /// `call`: a blit fills `x` with `byte`; a serial compute encoder steps it (`x * 2 + 1`); a
    /// render pass clears `target` to `clear`; and a blit copies `x` into `y` and `target` into
    /// `out`. Each but the first reads or writes what an encoder before it wrote, and the values
    /// show the order held: every word of `y` is the step of the fill's, and every texel of `out`
    /// is the clear's.
    #[test]
    fn every_device_records_nothing_for_a_queue_stage_barrier_and_keeps_each_encoder_s_order() {
        each_device(Label::QueueStageBarriers, |name, _, device| {
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let length = (WORDS * 4) as u64;
            let x = (device.new_buffer(block.id, 0, length, None)).expect("a buffer");
            let y = (device.new_buffer(block.id, length, length, None)).expect("a buffer");
            let texels = u64::from(SIDE * SIDE * 4);
            let out = (device.new_buffer(block.id, 2 * length, texels, None)).expect("a buffer");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = device.new_texture_for_views(&d).expect("a texture");
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE * 4),
                bytes_per_image: 0,
            };
            let counters = device.counters();
            let run = |byte: u8, clear: [u8; 4], call: bool| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                if call {
                    blit.barrier_after_queue_stages();
                }
                (blit.fill_buffer(&x, 0..length, byte)).expect("a fill");
                blit.end_encoding();
                let mut compute = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                if call {
                    compute.barrier_after_queue_stages();
                }
                compute.set_compute_pipeline_state(&state).expect("a state");
                compute.set_buffer(Some(&x), 0, 0).expect("a buffer");
                (compute.dispatch_threadgroups([4, 1, 1], [16, 1, 1])).expect("a dispatch");
                compute.end_encoding();
                let mut descriptor = pass(&target, None);
                descriptor.color_attachments[0].clear_color = ClearColor {
                    red: f64::from(clear[0]) / 255.0,
                    green: f64::from(clear[1]) / 255.0,
                    blue: f64::from(clear[2]) / 255.0,
                    alpha: f64::from(clear[3]) / 255.0,
                };
                let mut render =
                    (command_buffer.render_command_encoder(&descriptor)).expect("an encoder");
                if call {
                    render.barrier_after_queue_stages();
                }
                render.end_encoding();
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                if call {
                    blit.barrier_after_queue_stages();
                }
                (blit.copy_from_buffer_to_buffer(&x, 0, &y, 0, length)).expect("a copy");
                let size = [SIDE, SIDE, 1];
                (blit.copy_from_texture_to_buffer(
                    &target,
                    TexturePlace::default(),
                    size,
                    &out,
                    layout,
                ))
                .expect("a copy");
                blit.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
                let filled = u32::from_le_bytes([byte; 4]);
                let stepped = filled.wrapping_mul(2).wrapping_add(1);
                assert!(
                    words(&y).iter().all(|&word| word == stepped),
                    "{name}: the step after the fill, and the copy after the step, call {call}"
                );
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the command buffer that wrote the buffer completed, and its writes reach
                // the host.
                let bytes =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr(), texels as usize) };
                assert!(
                    bytes.chunks(4).all(|texel| texel == clear),
                    "{name}: the copy after the clear, call {call}: {bytes:?}"
                );
            };
            // Once to move the target home and make the step's pipeline, outside the counts.
            run(0x11, [0, 0, 0, 255], false);
            settled(&device);
            let before = counters.metrics();
            run(0x22, [0, 255, 0, 255], true);
            let with = delta(&before, &counters.metrics());
            settled(&device);
            let before = counters.metrics();
            run(0x33, [0, 0, 255, 255], false);
            let without = delta(&before, &counters.metrics());
            assert_eq!(
                with, without,
                "{name}: submissions, passes, bytes copied and barriers by cause, with the calls \
                 and without"
            );
        });
    }
}
