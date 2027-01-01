//! A pass's clear of a colour made by the pass's own first draw, on the driver of the row
//! [`DriverBug::UnblendedBetweenBlends`].
//!
//! Mesa's Radeon driver keeps no compression for an image of one sample and at most 512x512 texels
//! (`radv_image_use_fast_clear_for_image_early`, `radv_image.c`, Mesa 26.3.2), so it makes such an
//! image's clear by a draw of one colour, which it shades 2x2 pixels at a time and which a blended
//! draw of the pass can then miss. Vulkan has no way to ask it for another clear. So where a
//! blended draw may still run, the attachment's load is `DONT_CARE`, which it asks nothing of, and
//! the first thing the rendering holds is a draw of the same colour over the whole render area by a
//! module that declares the coverage mask (`crate::each_pixel`), which the driver shades by the
//! pixel (`metal2vulkan::pipeline::own_clear_draw`). It writes that attachment alone and tests and
//! writes neither depth nor stencil. No barrier goes before it.
//!
//! What it does not take keeps the load's clear, behind the row's barrier: a larger image, whose
//! clear the driver makes in its compression where it keeps one, and by such a draw where not; more
//! samples, more layers, a second plane, an image of the runtime's own in the attachment's place,
//! render pass objects, and a colour that no state made for the pass's formats blends into.

use crate::command::Building;
use crate::counters::Metric;
use crate::device::Core;
use crate::floor::DriverBug;
use crate::own::ClearKey;
use crate::pass::{Pass, Target, MAX_COLOR_ATTACHMENTS};
use crate::pipeline::PUSH_STAGES;
use ash::vk;
use metal2vulkan::pipeline::ClearPush;

/// The most texels of an image's first level the driver keeps no compression for: its own bound.
const TEXELS: u64 = 512 * 512;

/// The pipeline of each color attachment's draw, null for one its load clears, or that is not
/// cleared.
pub(crate) type Clears = [vk::Pipeline; MAX_COLOR_ATTACHMENTS];

/// Makes the pipeline of the draw that clears color attachment `color` of the passes of `colors`
/// and `others`, their depth and stencil formats, on a device that draws a clear. A render pipeline
/// state that blends into that colour asks it on the thread that makes its own `VkPipeline`, so
/// that no encoder makes one: a clear can only be lost under such a state's draw. One that cannot
/// be made leaves its clears to the load.
pub(crate) fn make(core: &Core, colors: &[vk::Format], others: [vk::Format; 2], color: u8) {
    if core.has_bug(DriverBug::UnblendedBetweenBlends) && core.capabilities.feedback_loop {
        let _ = (core.own).make_clear_draw(core, ClearKey::new(colors, others, color));
    }
}

/// The pipelines of the draws that clear `pass`'s colours, those that are made ([`make`]).
pub(crate) fn clears(core: &Core, pass: &Pass) -> Clears {
    let mut clears = [vk::Pipeline::null(); MAX_COLOR_ATTACHMENTS];
    let plain = pass.samples == vk::SampleCountFlags::TYPE_1
        && pass.layers == 1
        && pass.planes.is_empty()
        && pass.objects.is_none()
        && pass.values.is_none();
    if !plain {
        return clears;
    }
    let others = [&pass.depth, &pass.stencil]
        .map(|t| (t.as_ref()).map_or(vk::Format::UNDEFINED, |t| t.attachment.format));
    for (color, (target, clear)) in (0..).zip(pass.colors.iter().zip(&mut clears)) {
        if target.as_ref().is_some_and(small) {
            let key = ClearKey::new(pass.formats.as_slice(), others, color);
            *clear = core.own.clear_draw(&key);
        }
    }
    clears
}

/// Whether `target`'s load clears an image of the texture's own that is small enough
/// ([`TEXELS`]), by its attachment's level.
fn small(target: &Target) -> bool {
    let a = &target.attachment;
    let [width, height] = a.extent.map(|side| u64::from(side) << a.level);
    target.load == vk::AttachmentLoadOp::CLEAR
        && target.stand_in.is_none()
        && target.ycbcr.is_none()
        && width * height <= TEXELS
}

/// The color attachments `clears` has a draw for, one bit an index.
pub(crate) fn drawn(clears: &Clears) -> u8 {
    (clears.iter().enumerate())
        .filter(|(_, pipeline)| **pipeline != vk::Pipeline::null())
        .fold(0, |mask, (color, _)| mask | 1 << color)
}

/// Records the draws of `clears` into `command`, counted in
/// [`Metrics::clears_drawn`](crate::Metrics::clears_drawn). The command buffer then holds none of
/// the state an encoder's draws record.
///
/// # Safety
///
/// `command` is `building`'s, inside `pass`'s rendering, which began with each of those attachments
/// loaded as `DONT_CARE` and holds no other command yet.
pub(crate) unsafe fn record(
    building: &mut Building,
    core: &Core,
    command: vk::CommandBuffer,
    pass: &Pass,
    clears: &Clears,
) {
    let device = &core.device;
    let [width, height] = pass.reach;
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let mut set = false;
    for (target, &pipeline) in pass.colors.iter().zip(clears) {
        let (Some(target), false) = (target, pipeline == vk::Pipeline::null()) else {
            continue;
        };
        // Its pipeline holds its strides and the attachment feedback loop's enable static.
        let (bind, first) = building.bind_graphics(pipeline, (false, false));
        // SAFETY: every member of the union is four words, any bits of which are a `u32`.
        let color = unsafe { target.clear.color.uint32 };
        let mut push = [0; ClearPush::BYTES as usize];
        for (bytes, word) in push.as_chunks_mut::<4>().0.iter_mut().zip(color) {
            *bytes = word.to_le_bytes();
        }
        // SAFETY: as the caller states; the pipeline is of the device's layout and of the
        // rendering's formats and samples, and reads no descriptor and no vertex input; set 1 is
        // the device's.
        unsafe {
            if first {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    core.layout,
                    1,
                    &[core.arrays.set()],
                    &[],
                );
            }
            if bind {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
            if !set {
                device.cmd_set_viewport(command, 0, &[viewport]);
                device.cmd_set_scissor(command, 0, &[area]);
                set = true;
            }
            if building.push_needed(&push) {
                device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
            }
            device.cmd_draw(command, 3, 1, 0, 0);
        }
        building.count(Metric::ClearsDrawn);
    }
    building.dynamic().forget();
}
