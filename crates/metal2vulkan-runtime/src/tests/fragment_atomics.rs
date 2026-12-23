//! Float atomics of a fragment function (`atomic_float`), on every device of the cfg's kind, over
//! small triangles whose edges cut quads, so that helper invocations run the function too:
//! `engine/fragment_float_atomics`' `ffa_both` adds 1 to one word and subtracts 1 from another in
//! every invocation, then takes a derivative, and `ffa_after_discard` discards every third pixel
//! first. A float atomic is a compare-and-swap loop, and Vulkan leaves what an atomic answers a
//! helper undefined, so a helper that ran the loop might never leave it. The command buffer
//! completes within the wait's bound, and the words count the pixels drawn, no helper among them.
//!
//! On a GPU the test is run by name alone: a loop that never ends hangs the device.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{floats, library, run, state, Buffers};
use crate::tests::indirect::on_device::function;
use crate::tests::labels::Label;
use crate::{
    ClearColor, ColorAttachmentDescriptor, LoadAction, PixelFormat, PrimitiveType, Region,
    RenderPassDescriptor, RenderPipelineDescriptor, StorageMode, TextureDescriptor, TextureType,
    TextureUsage,
};
use metal2vulkan_devtools::engine_dir;

/// The target's side, and `ffa_cells`' triangles over it.
const SIDE: u32 = 64;
const TRIANGLES: u32 = 64;

#[cfg_attr(
    m2v_gpu,
    ignore = "a helper caught in an atomic's loop hangs the GPU: run it by name with --run-ignored only"
)]
#[test]
fn every_device_ends_a_fragment_function_s_float_atomics() {
    let Some(library) = library(&engine_dir().join("fragment_float_atomics.ll")) else {
        return;
    };
    each_device(Label::FragmentFloatAtomics, |name, _, device| {
        let queue = device.new_command_queue(1).expect("a queue");
        for (fragment, discards) in [("ffa_both", false), ("ffa_after_discard", true)] {
            let mut d = RenderPipelineDescriptor::new(function(&library, "ffa_cells"));
            d.fragment = Some(function(&library, fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
            let state = state(name, &device, &d);
            let mut t =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, SIDE, SIDE);
            t.usage = TextureUsage::RENDER_TARGET;
            t.storage_mode = StorageMode::Shared;
            let color = (device.new_texture_for_views(&t))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let words = Buffers::new(&device).of(&device, &floats(&[0.0; 2]));
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(color.clone());
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = (command_buffer.render_command_encoder(&pass)).expect("an encoder");
            e.set_render_pipeline_state(&state).expect("a state");
            (e.set_fragment_buffer(Some(&words), 0, 0)).expect("a buffer");
            (e.draw_primitives(PrimitiveType::Triangle, 0, 3 * TRIANGLES, 1, 0))
                .unwrap_or_else(|error| panic!("{name}: {fragment}: {error}"));
            e.end_encoding();
            run(name, &command_buffer);
            let row = 16 * u64::from(SIDE);
            let mut texels = vec![0; (row * u64::from(SIDE)) as usize];
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let len = texels.len() as u64;
            (color.get_bytes(&mut texels, row, len, whole, 0, 0)).expect("get_bytes");
            let mut pixels = 0;
            for (at, texel) in texels.chunks(16).enumerate() {
                let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
                let texel: Vec<f32> = (texel.as_chunks::<4>().0.iter())
                    .map(|channel| f32::from_le_bytes(*channel))
                    .collect();
                // The derivatives of the pixel's place, which its quad's helpers take part in.
                let near = |channel: usize| (texel[channel] - 1.0).abs() < 1e-3;
                if near(0) && near(1) && texel[2..] == [0.0, 1.0] {
                    assert!(
                        !discards || (x + y) % 3 != 0,
                        "{name}: {fragment}: {x}, {y}"
                    );
                    pixels += 1;
                } else {
                    assert_eq!(texel, [0.0; 4], "{name}: {fragment}: {x}, {y}");
                }
            }
            assert!(pixels > 0, "{name}: {fragment}: nothing drawn");
            let contents = words.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 8 bytes, and the work that writes them completed.
            let counted = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 8) }.to_vec();
            assert_eq!(
                counted,
                floats(&[pixels as f32, -(pixels as f32)]),
                "{name}: {fragment}: the words after {pixels} pixels"
            );
            println!("{name}: {fragment}: {pixels} pixels counted, no helper among them");
        }
    });
}
