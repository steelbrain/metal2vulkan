//! The render pass objects of a device without the attachment feedback loop
//! (`crate::render_pass`), on the host.
//!
//! - A pipeline's object takes each colour attachment, by index, as its input attachment of the
//!   same index, below the input bound and but a second plane; an absent colour is neither.
//! - One depth and stencil attachment, of the depth format where it is set, else the stencil's.
//! - The begin again loads every attachment but a resolve's.
//! - The device keeps the last 64 objects: past them the least recently used goes.

use crate::render_pass::{Form, Kept, Shape, KEPT};
use ash::vk;

const A: vk::Format = vk::Format::B8G8R8A8_UNORM;
const B: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const D: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const NONE: vk::Format = vk::Format::UNDEFINED;
const FOUR: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

fn form(colors: &[vk::Format], planes: usize, depth: vk::Format, stencil: vk::Format) -> Form {
    Form {
        colors: colors.to_vec(),
        planes,
        depth,
        stencil,
        samples: FOUR,
    }
}

#[test]
fn colours_are_their_own_inputs_below_the_bound() {
    let [colors, inputs, resolves, depth_stencil] =
        Shape::of(&form(&[A, NONE, B], 0, D, D), 8).references();
    let each = |f: vk::Format| Some((f, FOUR));
    assert!(colors == [each(A), None, each(B)]);
    assert!(inputs == colors);
    assert!(resolves.is_empty());
    assert!(depth_stencil == [each(D)]);
    let [_, bound, _, _] = Shape::of(&form(&[A, NONE, B], 0, NONE, NONE), 2).references();
    assert!(bound == [each(A), None]);
}

#[test]
fn second_planes_are_no_inputs() {
    let [colors, inputs, _, depth_stencil] =
        Shape::of(&form(&[A, vk::Format::R8_UNORM], 1, NONE, NONE), 8).references();
    assert_eq!(colors.len(), 2);
    assert!(inputs == [Some((A, FOUR))]);
    assert!(depth_stencil == [None]);
}

#[test]
fn one_depth_and_stencil_attachment() {
    let stencil = vk::Format::S8_UINT;
    let [_, _, _, only] = Shape::of(&form(&[], 0, NONE, stencil), 8).references();
    assert!(only == [Some((stencil, FOUR))]);
    let [_, _, _, depth] = Shape::of(&form(&[], 0, D, NONE), 8).references();
    assert!(depth == [Some((D, FOUR))]);
}

#[test]
fn the_begin_again_loads_everything() {
    let shape = Shape::of(&form(&[A, B], 0, D, D), 8);
    let load = vk::AttachmentLoadOp::LOAD;
    assert!(shape
        .resumed()
        .loads()
        .iter()
        .all(|&ops| ops == (load, load)));
    assert!(shape.resumed() == shape.resumed().resumed());
}

#[test]
fn the_device_keeps_the_last_sixty_four() {
    let mut kept: Kept<u32, u32> = Kept::new();
    for key in 0..KEPT as u32 {
        assert!(!kept.keep(key, key), "nothing goes out below {KEPT}");
    }
    // Key 0 used again: key 1 is the least recently used.
    assert_eq!(kept.find(&0), Some(0));
    assert!(kept.keep(1000, 1000), "the 65th puts one out");
    assert_eq!(kept.len(), KEPT);
    assert_eq!(kept.find(&1), None);
    assert_eq!(kept.find(&0), Some(0));
    assert_eq!(kept.find(&1000), Some(1000));
    for key in 2000..2000 + 2 * KEPT as u32 {
        kept.keep(key, key);
    }
    assert_eq!(kept.len(), KEPT);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, within};
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, read, run, state, target, texels, vertices, Buffers, BLUE,
    };
    use crate::{Error, PixelFormat, PrimitiveType, TextureUsage};

    /// A device with the attachment feedback loop renders through dynamic rendering alone, so it
    /// holds no render pass object, framebuffer or inert input; one without it renders each pass
    /// through a render pass object and a framebuffer of the pass's views, which its command
    /// buffer holds until it retires, and a colour target whose image takes the input attachment
    /// usage is its own input, so no inert input is made. At the device's drop every one of those
    /// gauges reads zero.
    #[test]
    fn every_device_renders_through_render_pass_objects_only_without_the_loop() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("render_pass_objects", |name, _, device| {
            let looped = device.core().feedback_loop;
            let counters = device.counters();
            let drawn = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&drawn));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            let encoded = counters.gauges();
            println!(
                "{name}: loop {looped}: render pass objects {}, framebuffers {}, inert inputs {}",
                encoded.render_passes, encoded.framebuffers, encoded.inert_inputs
            );
            match looped {
                true => assert_eq!(
                    (
                        encoded.render_passes,
                        encoded.framebuffers,
                        encoded.inert_inputs,
                        encoded.inert_input_bytes
                    ),
                    (0, 0, 0, 0),
                    "{name}: a device with the loop renders through dynamic rendering alone"
                ),
                false => {
                    // At least the state's object, the pass's begin and its twin that loads, as
                    // the pass clears its colour.
                    assert!(encoded.render_passes >= 3, "{name}: render pass objects");
                    assert!(encoded.framebuffers >= 1, "{name}: the pass's framebuffer");
                    assert_eq!(
                        encoded.inert_inputs, 0,
                        "{name}: the target is its own input"
                    );
                }
            }
            run(name, &command_buffer);
            assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}");
            drop(command_buffer);
            // A pass's framebuffer lives while its command buffer does, and no longer.
            within("the framebuffer's free", || {
                counters.gauges().framebuffers == 0
            });
            // The render pass objects the device keeps, and its inert inputs, go with it.
            drop((drawn, buffers, positions, colors, color, queue));
            drop(device);
            let dropped = counters.gauges();
            for (kind, value) in [
                ("render_passes", dropped.render_passes),
                ("framebuffers", dropped.framebuffers),
                ("inert_inputs", dropped.inert_inputs),
                ("inert_input_bytes", dropped.inert_input_bytes),
            ] {
                println!("M2V-MATRIX gauge render_pass_objects/{kind}@drop {value}");
            }
            assert_eq!(
                (
                    dropped.render_passes,
                    dropped.framebuffers,
                    dropped.inert_inputs,
                    dropped.inert_input_bytes
                ),
                (0, 0, 0, 0),
                "{name}: the render pass objects' gauges at the device's drop"
            );
        });
    }
}
