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
    use crate::texture::TextureObject;
    use crate::{
        Error, IndexClass, MemoryClass, PixelFormat, PrimitiveType, StorageMode, TextureDescriptor,
        TextureType, TextureUsage,
    };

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

    /// On a device without the loop, a pass whose colour target's image takes no input
    /// attachment usage, a texture over a Shared buffer laid in place as a linear image, gives
    /// that colour an inert input: one image of its format and samples at the pass's reach, which
    /// the device keeps while a render pass object it keeps names them, counted under the linear
    /// cause (`Gauges::inert_inputs_linear`) and no other. At the device's drop the inert input
    /// gauges, each cause's among them, read zero. A device with the loop, or one that lays the
    /// target in a copy, makes none; each device prints which.
    #[test]
    fn every_device_frees_its_inert_inputs_at_its_drop() {
        let Some(library) = examples() else {
            return;
        };
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("inert_inputs", |name, _, device| {
            let looped = device.core().feedback_loop;
            let counters = device.counters();
            let drawn = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let width = u32::try_from((answer / 4).max(8)).expect("a width");
            let pitch = u64::from(width) * 4;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // The rows, and room past them for a linear image's own padding, at an offset in the
            // block that is a multiple of every answer and memory alignment, as `over_reads` lays
            // its target.
            let (at, bytes) = (65_536, 8 * pitch + 65_536);
            let block = (device.take_block(MemoryClass::Shared, at + bytes))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, at, bytes, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut t =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, 8);
            t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            t.storage_mode = StorageMode::Shared;
            let color = (buffer.new_texture(&t, Some(4096), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: the target: {error}"));
            let in_place = color.copied_over().is_none();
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
                "{name}: loop {looped}, in place {in_place}: inert inputs {}, their bytes {}, by \
                 cause {:?}",
                encoded.inert_inputs,
                encoded.inert_input_bytes,
                causes(&encoded)
            );
            match (looped, in_place) {
                (false, true) => {
                    assert_eq!(encoded.inert_inputs, 1, "{name}: the target's inert input");
                    assert!(
                        encoded.inert_input_bytes >= 8 * pitch,
                        "{name}: an inert input holds the pass's reach"
                    );
                    assert_eq!(
                        causes(&encoded),
                        [
                            ("direct3d11_planes", 0),
                            ("drawables", 0),
                            ("linear", 1),
                            ("stand_ins", 0),
                            ("two_planes", 0),
                            ("format_refused", 0)
                        ],
                        "{name}: the inert input's cause, a linear image in place"
                    );
                }
                (true, _) => assert_eq!(
                    (encoded.inert_inputs, encoded.inert_input_bytes),
                    (0, 0),
                    "{name}: a device with the loop makes no inert input"
                ),
                (false, false) => {}
            }
            run(name, &command_buffer);
            drop(command_buffer);
            drop((
                drawn, buffers, positions, colors, color, buffer, block, queue,
            ));
            drop(device);
            let dropped = counters.gauges();
            for (kind, value) in [
                ("inert_inputs", dropped.inert_inputs),
                ("inert_input_bytes", dropped.inert_input_bytes),
            ] {
                println!("M2V-MATRIX gauge inert_inputs/{kind}@drop {value}");
            }
            for (cause, value) in causes(&dropped) {
                println!("M2V-MATRIX gauge inert_inputs/inert_inputs_{cause}@drop {value}");
            }
            assert_eq!(
                (dropped.inert_inputs, dropped.inert_input_bytes),
                (0, 0),
                "{name}: the inert input gauges at the device's drop"
            );
            assert!(
                causes(&dropped).iter().all(|(_, value)| *value == 0),
                "{name}: each cause's inert input gauge at the device's drop"
            );
        });
    }

    /// The inert input gauges by cause.
    fn causes(g: &crate::Gauges) -> [(&'static str, u64); 6] {
        [
            ("direct3d11_planes", g.inert_inputs_direct3d11_planes),
            ("drawables", g.inert_inputs_drawables),
            ("linear", g.inert_inputs_linear),
            ("stand_ins", g.inert_inputs_stand_ins),
            ("two_planes", g.inert_inputs_two_planes),
            ("format_refused", g.inert_inputs_format_refused),
        ]
    }
}
