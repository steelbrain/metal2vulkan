//! A blend of colour attachment 0 by a second output of the fragment function beside an attachment
//! 1 the function does not write, on a driver of the driver-bug row
//! `DriverBug::SecondOutputBesideColors` (`crate::render`'s `Fixed`): attachment 1 is given a full
//! write mask, and `VK_EXT_color_write_enable` turns its writes off in the pipeline.
//!
//! Under a device cfg, on every device of the cfg's kind with the row applied to it, by pipelines
//! linked from libraries where the device has them and by whole ones: source-over into
//! `ARGB8Unorm`, `RGBX8Unorm`, `RGBX16Float`, `RGBX32Float` and `BGRA10_XR`, whose alpha the
//! runtime hands the device as a second output (Metal's validation layer refuses a program's own
//! second output beside other attachments, and no test here has one), each beside no other
//! attachment, one at 1, one at 2 with none at 1, and both. Attachment 0 holds what it holds
//! alone, the others the texels put there before the pass or cleared by it, at 8 texels a side and
//! at 600, where a driver compresses a target. The form is taken where attachment 1 is there and
//! not written, and nowhere else, a function that writes it included. And refused by name on such a
//! driver that does not offer the extension.
//!
//! Without the row, the device's own answers are counted and printed.

use crate::device::lock;
use crate::floor::{DriverBug, Features, PIPELINE_LIBRARY_EXTENSIONS};
use crate::tests::command::on_device::{each_device_with, ran};
use crate::tests::draw::on_device::{floats, library, put, stage, state, texels_of, Buffers};
use crate::{
    ColorAttachmentDescriptor, Device, DeviceOptions, Error, Gap, Library, LoadAction, PixelFormat,
    PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineKind, StageSource,
    StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
};
use ash::vk;
use metal2vulkan::metal::BlendFactor as F;
use metal2vulkan_devtools::fixtures_dir;

/// A blend of attachment 0: its format and a texel's bytes, and what the source's colour and alpha
/// are weighed by. The destination's are weighed by one minus the source's alpha.
type Family = (PixelFormat, usize, F);

const FAMILIES: [Family; 5] = [
    (PixelFormat::ARGB8Unorm, 4, F::SourceAlpha),
    (PixelFormat::RGBX8Unorm, 4, F::SourceAlpha),
    (PixelFormat::RGBX16Float, 8, F::SourceAlpha),
    (PixelFormat::RGBX32Float, 16, F::SourceAlpha),
    (PixelFormat::BGRA10XR, 8, F::One),
];

/// The output `qt_one` reads.
const OUTPUT: [f32; 4] = [0.25, 0.5, 0.0, 0.5];

/// Attachment 0's clear.
const UNDER: [f64; 4] = [0.5, 0.25, 0.75, 0.125];

/// Which of attachments 1 and 2 stand beside attachment 0.
const PLACES: [[bool; 2]; 4] = [[false; 2], [true, false], [false, true], [true; 2]];

fn descriptor(
    (vertex, fragment): (StageSource, StageSource),
    formats: [Option<PixelFormat>; 3],
    source: F,
) -> RenderPipelineDescriptor {
    let mut d = RenderPipelineDescriptor::new(vertex);
    d.fragment = Some(fragment);
    for (made, format) in d.color_attachments.iter_mut().zip(formats) {
        *made = format.map(ColorAttachmentDescriptor::new);
    }
    let color = d.color_attachments[0].as_mut().expect("attachment 0");
    color.blending_enabled = true;
    color.source_rgb_blend_factor = source;
    color.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
    color.source_alpha_blend_factor = source;
    color.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
    d
}

fn target(device: &Device, format: PixelFormat, side: u32) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Shared;
    (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{format:?}: {error}"))
}

/// The library of `qt_covers` and `qt_one`.
fn quiet_texels() -> Library {
    library(&fixtures_dir().join("shader_programs/quiet_texels.ll"))
}

/// The texels put into attachment `at` beside attachment 0 before the pass: no two neighbours
/// alike.
fn pattern(at: usize, side: u32) -> Vec<u8> {
    let texel = |i: u32| (i.wrapping_mul(0x9e37_79b9) ^ at as u32).to_le_bytes();
    (0..side * side).flat_map(texel).collect()
}

/// What the clear of an attachment beside attachment 0 stores.
const CLEARED: [u8; 4] = [51, 102, 153, 204];

/// Whether each `VkPipeline` a state made, but a link, has writes turned off.
fn turned_off(state: &crate::RenderPipelineState) -> Vec<bool> {
    (lock(&state.inner.compiled.passes).iter())
        .filter(|call| !call.linked)
        .map(|call| call.writes_off)
        .collect()
}

/// Attachment 0's texels after one draw of `family` beside `others`, and the attachments that lost
/// the texels put there (`put`) or cleared.
fn drawn(
    name: &str,
    (device, fixture): (&Device, &Library),
    (format, unit, source): Family,
    (others, side, put_before): ([bool; 2], u32, bool),
) -> (Vec<u8>, Vec<bool>) {
    let other = |stands: bool| stands.then_some(PixelFormat::RGBA8Unorm);
    let formats = [Some(format), other(others[0]), other(others[1])];
    let stages = (stage(fixture, "qt_covers"), stage(fixture, "qt_one"));
    let state = state(name, device, &descriptor(stages, formats, source));
    let targets = formats.map(|format| format.map(|format| target(device, format, side)));
    let mut pass = RenderPassDescriptor::default();
    for (at, target) in targets.iter().enumerate() {
        let Some(target) = target else { continue };
        let c = &mut pass.color_attachments[at];
        c.texture = Some(target.clone());
        c.store_action = StoreAction::Store;
        c.load_action = LoadAction::Clear;
        let clear = match at {
            0 => UNDER,
            _ => CLEARED.map(|code| f64::from(code) / 255.0),
        };
        c.clear_color.red = clear[0];
        c.clear_color.green = clear[1];
        c.clear_color.blue = clear[2];
        c.clear_color.alpha = clear[3];
        if at > 0 && put_before {
            put(target, 0, 0, &pattern(at, side));
            c.load_action = LoadAction::Load;
        }
    }
    let mut buffers = Buffers::new(device);
    let output = buffers.of(device, &floats(&OUTPUT));
    let queue = device.new_command_queue(4).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut encoder = (command_buffer.render_command_encoder(&pass))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    ok(encoder.set_render_pipeline_state(&state));
    ok(encoder.set_fragment_buffer(Some(&output), 0, 0));
    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
    encoder.end_encoding();
    ran(name, &command_buffer);
    let texels = (side * side) as usize;
    for (at, target) in targets.iter().enumerate().skip(1) {
        let Some(target) = target else { continue };
        let want = match put_before {
            true => pattern(at, side),
            false => CLEARED.repeat(texels),
        };
        let kept = texels_of(target, 0, 0, texels * 4) == want;
        assert!(
            kept,
            "{name}: {format:?}: attachment {at} of {side} a side lost its texels"
        );
    }
    let first = targets[0].as_ref().expect("attachment 0");
    (texels_of(first, 0, 0, texels * unit), turned_off(&state))
}

/// The texels of `got` that are not `want`'s, of `unit` bytes each.
fn wrong(got: &[u8], want: &[u8], unit: usize) -> usize {
    (got.chunks(unit).zip(want.chunks(unit)))
        .filter(|(got, want)| got != want)
        .count()
}

fn without_libraries(options: DeviceOptions) -> DeviceOptions {
    DeviceOptions {
        without: PIPELINE_LIBRARY_EXTENSIONS,
        ..options
    }
}

fn with_the_row() -> DeviceOptions {
    DeviceOptions {
        driver_bugs: &[DriverBug::SecondOutputBesideColors],
        // The row once, on a driver that has it too.
        lifted_bugs: &[DriverBug::SecondOutputBesideColors],
        ..DeviceOptions::default()
    }
}

/// Every family beside every place, with the row.
fn blends_beside(name: &str, device: &Device) {
    let fixture = quiet_texels();
    for family in FAMILIES {
        let (format, unit, ..) = family;
        for (side, put_before) in [(8, false), (8, true), (600, false), (600, true)] {
            let of = |others| drawn(name, (device, &fixture), family, (others, side, put_before));
            let (alone, off) = of([false; 2]);
            assert!(
                off.iter().all(|&off| !off),
                "{name}: {format:?} alone: {off:?}"
            );
            for others in PLACES {
                let (got, off) = of(others);
                let what = format!("{name}: {format:?} beside {others:?}, {side} a side");
                let wrong = wrong(&got, &alone, unit);
                assert_eq!(wrong, 0, "{what}: texels that are not the blend's alone");
                assert!(!off.is_empty(), "{what}: no pipeline");
                assert!(off.iter().all(|&off| off == others[0]), "{what}: {off:?}");
            }
        }
    }
    println!(
        "second outputs: {name}: {} blends in {} places right, libraries {}",
        FAMILIES.len(),
        PLACES.len(),
        device.core().capabilities.pipeline_libraries
    );
}

#[test]
fn a_blend_by_a_second_output_stands_beside_a_colour_not_written() {
    each_device_with(with_the_row, |name, _, device| blends_beside(name, &device));
}

#[test]
fn a_whole_pipeline_blends_by_a_second_output_beside_a_colour_not_written() {
    each_device_with(
        || without_libraries(with_the_row()),
        |name, _, device| {
            assert!(!device.core().capabilities.pipeline_libraries, "{name}");
            blends_beside(name, &device);
        },
    );
}

/// The state of a function that writes both colours is the one every driver takes. The first blends
/// without a second output: Vulkan's limit of one leaves none beside a second colour written.
#[test]
fn a_colour_the_function_writes_keeps_its_state() {
    each_device_with(with_the_row, |name, _, device| {
        let fixture = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let stages = (
            stage(&fixture, "cover_vertex"),
            stage(&fixture, "two_colors_fragment"),
        );
        let formats = [
            Some(PixelFormat::RGBA8Unorm),
            Some(PixelFormat::RGBA8Unorm),
            None,
        ];
        let state = state(name, &device, &descriptor(stages, formats, F::SourceAlpha));
        let off = turned_off(&state);
        assert!(
            !off.is_empty() && off.iter().all(|&off| !off),
            "{name}: {off:?}"
        );
    });
}

/// As a device without `VK_EXT_color_write_enable` reports.
fn without_color_write_enable(features: &mut Features) {
    features.color_writes.color_write_enable = vk::FALSE;
}

/// Such a state is refused by name where the driver has the bug and not the extension's feature,
/// and the same blend alone is made.
#[test]
fn without_the_colour_write_enable_such_a_state_is_refused() {
    let options = || DeviceOptions {
        reported: Some(without_color_write_enable),
        ..with_the_row()
    };
    each_device_with(options, |name, _, device| {
        let fixture = quiet_texels();
        let (format, _, source) = FAMILIES[0];
        let made = |other: Option<PixelFormat>| {
            let stages = (stage(&fixture, "qt_covers"), stage(&fixture, "qt_one"));
            let d = descriptor(stages, [Some(format), other, None], source);
            device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)
        };
        let refused = made(Some(PixelFormat::RGBA8Unorm)).err();
        assert!(
            matches!(
                refused,
                Some(Error::Unsupported(Gap::RenderPipeline {
                    kind: RenderPipelineKind::SecondOutput,
                }))
            ),
            "{name}: {refused:?}"
        );
        made(None).unwrap_or_else(|error| panic!("{name}: alone: {error}"));
    });
}

/// On a device as it is, the row applied where its driver has it alone: every blend beside a colour
/// at 1 is the blend's alone, and a pipeline has writes turned off where the row applies and
/// nowhere else. It prints which.
#[test]
fn the_drivers_own_row_decides_whether_writes_are_turned_off() {
    each_device_with(DeviceOptions::default, |name, _, device| {
        let fixture = quiet_texels();
        let applies = device.core().has_bug(DriverBug::SecondOutputBesideColors);
        let mut made = 0;
        for family in FAMILIES {
            let (format, unit, ..) = family;
            let of = |others| drawn(name, (&device, &fixture), family, (others, 8, true));
            let (alone, _) = of([false; 2]);
            let (beside, off) = of([true, false]);
            assert_eq!(wrong(&beside, &alone, unit), 0, "{name}: {format:?}");
            assert!(
                !off.is_empty() && off.iter().all(|&off| off == applies),
                "{name}: {format:?}: {off:?}"
            );
            made += off.len();
        }
        println!(
            "second outputs: {name}: the row applies: {applies}; pipelines beside a colour at 1 \
             with writes turned off: {} of {made}",
            if applies { made } else { 0 }
        );
    });
}

/// Without the row: how many texels of each blend beside a colour at 1 are not the blend's alone,
/// on this driver.
#[test]
fn the_devices_own_answers_beside_a_colour_not_written_are_counted() {
    let options = || DeviceOptions {
        lifted_bugs: &[DriverBug::SecondOutputBesideColors],
        ..DeviceOptions::default()
    };
    each_device_with(options, |name, _, device| {
        let fixture = quiet_texels();
        for family in FAMILIES {
            let (format, unit, ..) = family;
            let of = |others| drawn(name, (&device, &fixture), family, (others, 8, false));
            let (alone, _) = of([false; 2]);
            let (beside, off) = of([true, false]);
            assert!(off.iter().all(|&off| !off), "{name}: {format:?}: {off:?}");
            println!(
                "second outputs: {name}: {format:?} without the row: {} of 64 texels wrong",
                wrong(&beside, &alone, unit)
            );
        }
    });
}
