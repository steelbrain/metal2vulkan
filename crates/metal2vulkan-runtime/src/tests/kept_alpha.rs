//! A blend that stores the alpha it read (alpha factors `Zero` and `One` under `Add`), with the
//! alpha bit written, is made as the same blend without the bit
//! (`crate::render::kept_alpha_unwritten`): the two store the same bits, and a driver that compiles
//! a fragment shader again for each write mask compiles it once for both.
//!
//! The rule's own table needs no device. Under a device cfg, on every device of the cfg's kind,
//! two states of one fragment function that differ in that bit alone hand the driver the same
//! masks, and where the driver's cache answers a library made again of the same state, it answers
//! the second state's too, so no shader is compiled for it.

use crate::render::kept_alpha_unwritten;
use ash::vk;

/// `source * SRC_ALPHA + destination` in colour, and `alpha` in alpha, every channel written.
fn state(
    (source, destination, op): (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(source)
        .dst_alpha_blend_factor(destination)
        .alpha_blend_op(op)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
}

const KEPT: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp) = (
    vk::BlendFactor::ZERO,
    vk::BlendFactor::ONE,
    vk::BlendOp::ADD,
);

#[test]
fn the_alpha_bit_goes_where_the_blend_stores_the_alpha_it_read_and_nowhere_else() {
    use vk::{BlendFactor as B, BlendOp as O, ColorComponentFlags as C, Format as F};
    // The mask's bits: red 1, green 2, blue 4 and alpha 8.
    let mask = |state, format| (kept_alpha_unwritten(state, format).color_write_mask).as_raw();
    let (colour, every) = (0b0111, 0b1111);
    for format in [
        F::R8G8B8A8_UNORM,
        F::R8G8B8A8_SRGB,
        F::B8G8R8A8_UNORM,
        F::B8G8R8A8_SRGB,
        F::A2R10G10B10_UNORM_PACK32,
        F::A2B10G10R10_UNORM_PACK32,
        F::R16G16B16A16_UNORM,
    ] {
        assert_eq!(
            mask(state(KEPT), format),
            colour,
            "format {}",
            format.as_raw()
        );
        let masked = state(KEPT).color_write_mask(C::R | C::A);
        assert_eq!(
            mask(masked, format),
            1,
            "{}, red and alpha",
            format.as_raw()
        );
    }
    // A float alpha is not clamped, and a signed one has two codes of -1.
    for format in [
        F::R16G16B16A16_SFLOAT,
        F::R32G32B32A32_SFLOAT,
        F::R8G8B8A8_SNORM,
        F::R16G16B16A16_SNORM,
    ] {
        assert_eq!(
            mask(state(KEPT), format),
            every,
            "format {}",
            format.as_raw()
        );
    }
    for (at, alpha) in [
        (B::ONE, B::ONE, O::ADD),
        (B::ZERO, B::ZERO, O::ADD),
        (B::ONE, B::ZERO, O::ADD),
        (B::ZERO, B::DST_ALPHA, O::ADD),
        (B::ZERO, B::ONE, O::SUBTRACT),
        (B::ZERO, B::ONE, O::REVERSE_SUBTRACT),
        (B::ZERO, B::ONE, O::MIN),
        (B::ZERO, B::ONE, O::MAX),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(mask(state(alpha), F::B8G8R8A8_UNORM), every, "blend {at}");
    }
    let off = state(KEPT).blend_enable(false);
    assert_eq!(mask(off, F::B8G8R8A8_UNORM), every, "blending off");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, state};
    use crate::PixelFormat;
    use metal2vulkan::metal::{
        BlendFactor, BlendOperation, ColorWriteMask, PrimitiveTopologyClass,
    };

    #[test]
    fn every_device_compiles_one_fragment_shader_for_a_kept_alpha_written_or_not() {
        let library = examples();
        each_device(|name, _, device| {
            let mut kept = descriptor(&library, "colored_fragment", PixelFormat::BGRA8Unorm);
            let color = kept.color_attachments[0].as_mut().expect("the attachment");
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::SourceAlpha;
            color.destination_rgb_blend_factor = BlendFactor::One;
            color.source_alpha_blend_factor = BlendFactor::Zero;
            color.destination_alpha_blend_factor = BlendFactor::One;
            color.alpha_blend_operation = BlendOperation::Add;
            let mut masked = kept.clone();
            let color = masked.color_attachments[0]
                .as_mut()
                .expect("the attachment");
            color.write_mask = ColorWriteMask::RED
                .union(ColorWriteMask::GREEN)
                .union(ColorWriteMask::BLUE);
            // Another content whose libraries are the first's: whether the driver's cache answers
            // a library made again.
            let mut again = masked.clone();
            again.input_primitive_topology = PrimitiveTopologyClass::Triangle;

            let counters = device.counters();
            let misses = || counters.metrics().pipeline_cache_misses;
            let states: Vec<_> = [&masked, &again, &kept]
                .into_iter()
                .map(|d| {
                    let before = misses();
                    let state = state(name, &device, d);
                    let masks: Vec<_> = (lock(&state.inner.compiled.passes).iter())
                        .filter(|call| !call.linked)
                        .map(|call| call.masks)
                        .collect();
                    (state, misses() - before, masks)
                })
                .collect();
            let [(_, _, masked), (_, answered, again), (_, compiled, kept)] = &states[..] else {
                panic!("three states");
            };
            println!(
                "kept_alpha: {name}: cache misses of the same libraries again {answered}, of the \
                 kept alpha written {compiled}"
            );
            assert!(
                (masked.iter().chain(again)).all(|&mask| mask == 0b0111),
                "{name}: the masks without the bit: {masked:?} {again:?}"
            );
            assert_eq!(kept, masked, "{name}: the kept alpha's masks");
            assert_eq!(
                compiled, answered,
                "{name}: a compile for the kept alpha written"
            );
        });
    }
}
