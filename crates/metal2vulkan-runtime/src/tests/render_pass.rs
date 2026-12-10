//! The render pass objects of a device without the attachment feedback loop
//! (`crate::render_pass`), on the host.
//!
//! - A pipeline's object takes each colour attachment, by index, and second planes past them; an
//!   absent colour is none.
//! - Of the own inputs form, its subpass takes each colour below `IN_PLACE_COLORS` but a second
//!   plane as the input attachment of its index, that colour attachment itself; of the no inputs
//!   form, none.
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
fn colours_by_index_and_one_depth_and_stencil_attachment() {
    for inputs in [false, true] {
        let ([colors, resolves, depth_stencil], _) =
            Shape::of(&form(&[A, NONE, B], 0, D, D), inputs).references();
        let each = |f: vk::Format| Some((f, FOUR));
        assert!(colors == [each(A), None, each(B)]);
        assert!(resolves.is_empty());
        assert!(depth_stencil == [each(D)]);
    }
}

#[test]
fn the_own_inputs_form_takes_each_colour_below_four_as_its_own_input() {
    let each = |f: vk::Format| Some((f, FOUR));
    // Five colours and a second plane: the inputs are the first four colours, absent ones none.
    let colors = [A, NONE, B, A, B, vk::Format::R8_UNORM];
    let own = Shape::of(&form(&colors, 1, D, D), true);
    let (_, inputs) = own.references();
    assert!(inputs == Some(vec![each(A), None, each(B), each(A)]));
    assert!(own.inputs_are_colors());
    // Two colours and a plane: the plane is no input.
    let (_, inputs) =
        Shape::of(&form(&[A, B, vk::Format::R8_UNORM], 1, NONE, NONE), true).references();
    assert!(inputs == Some(vec![each(A), each(B)]));
    // No colour: no input, the form still its own.
    let (_, inputs) = Shape::of(&form(&[], 0, D, NONE), true).references();
    assert!(inputs == Some(Vec::new()));
}

#[test]
fn the_no_inputs_form_takes_no_input() {
    let (_, inputs) = Shape::of(&form(&[A, B], 0, D, D), false).references();
    assert!(inputs.is_none());
}

#[test]
fn second_planes_are_colours_past_metal_s() {
    let ([colors, _, depth_stencil], _) =
        Shape::of(&form(&[A, vk::Format::R8_UNORM], 1, NONE, NONE), false).references();
    assert!(colors == [Some((A, FOUR)), Some((vk::Format::R8_UNORM, FOUR))]);
    assert!(depth_stencil == [None]);
}

#[test]
fn one_depth_and_stencil_attachment() {
    let stencil = vk::Format::S8_UINT;
    let ([_, _, only], _) = Shape::of(&form(&[], 0, NONE, stencil), false).references();
    assert!(only == [Some((stencil, FOUR))]);
    let ([_, _, depth], _) = Shape::of(&form(&[], 0, D, NONE), false).references();
    assert!(depth == [Some((D, FOUR))]);
}

#[test]
fn the_begin_again_loads_everything() {
    for inputs in [false, true] {
        let shape = Shape::of(&form(&[A, B], 0, D, D), inputs);
        let load = vk::AttachmentLoadOp::LOAD;
        assert!(shape
            .resumed()
            .loads()
            .iter()
            .all(|&ops| ops == (load, load)));
        assert!(shape.resumed() == shape.resumed().resumed());
    }
}

#[test]
fn the_device_keeps_the_last_sixty_four() {
    let mut kept: Kept<u32, u32> = Kept::new();
    for key in 0..KEPT as u32 {
        kept.keep(key, key);
    }
    assert_eq!(kept.len(), KEPT, "nothing goes out below {KEPT}");
    // Key 0 used again: key 1 is the least recently used.
    assert_eq!(kept.find(&0), Some(0));
    kept.keep(1000, 1000);
    assert_eq!(kept.len(), KEPT, "the 65th puts one out");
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
    use crate::tests::labels::Label;
    use crate::{Error, PixelFormat, PrimitiveType, TextureUsage};

    /// A device with the attachment feedback loop renders through dynamic rendering alone, so it
    /// holds no render pass object or framebuffer; one without it renders each pass through a
    /// render pass object and a framebuffer of the pass's views, which its command buffer holds
    /// until it retires. At the device's drop both gauges read zero.
    #[test]
    fn every_device_renders_through_render_pass_objects_only_without_the_loop() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let test = Label::RenderPassObjects;
        each_device(test, |name, _, device| {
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
                "{name}: loop {looped}: render pass objects {}, framebuffers {}",
                encoded.render_passes, encoded.framebuffers
            );
            match looped {
                true => assert_eq!(
                    (encoded.render_passes, encoded.framebuffers),
                    (0, 0),
                    "{name}: a device with the loop renders through dynamic rendering alone"
                ),
                false => {
                    // At least the state's object, the pass's begin and its twin that loads, as
                    // the pass clears its colour.
                    assert!(encoded.render_passes >= 3, "{name}: render pass objects");
                    assert!(encoded.framebuffers >= 1, "{name}: the pass's framebuffer");
                }
            }
            run(name, &command_buffer);
            assert_eq!(read(&color, 4), texels(|_, _| BLUE), "{name}");
            drop(command_buffer);
            // A pass's framebuffer lives while its command buffer does, and no longer.
            within("the framebuffer's free", || {
                counters.gauges().framebuffers == 0
            });
            // The render pass objects the device keeps go with it.
            drop((drawn, buffers, positions, colors, color, queue));
            drop(device);
            let dropped = counters.gauges();
            for (kind, value) in [
                ("render_passes", dropped.render_passes),
                ("framebuffers", dropped.framebuffers),
            ] {
                println!("M2V-MATRIX gauge {test}/{kind}@drop {value}");
            }
            assert_eq!(
                (dropped.render_passes, dropped.framebuffers),
                (0, 0),
                "{name}: the render pass objects' gauges at the device's drop"
            );
        });
    }
}
