//! The forms a kernel takes on the recorded RTX 50 cards (AGENTS.md, rule 2), by the answers their
//! committed profiles hold: a kernel's buffers bound, its constant-space arguments as uniform
//! buffers, 16-bit and 64-bit floats, 64-bit atomics and SIMD groups the device's own, and no
//! texture buffer of a format of plain channels held as words. A change of a query that moves one
//! of them to its second form there, which every kernel of such a card would pay for, fails here
//! with no card.

use crate::TextureUsage;
use metal2vulkan::device::{
    Device, DeviceDescription, DeviceProfile, OpBits, SimdClass, Tier, VkFeature,
};
use metal2vulkan::metal::format::{texel_buffer_form, TexelBufferForm};
use metal2vulkan::metal::PixelFormat;
use metal2vulkan::pipeline::Stage;

/// The translator's profile of the committed profile `stem`.
fn profile(stem: &str) -> DeviceProfile {
    let path = metal2vulkan_devtools::validation_dir().join(format!("profiles/{stem}.json"));
    let text = (std::fs::read_to_string(&path))
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let description = (DeviceDescription::from_khronos_json(&text, None))
        .unwrap_or_else(|error| panic!("{stem}: {error}"));
    let device = Device::from_queries(description).unwrap_or_else(|e| panic!("{stem}: {e}"));
    device.profile().clone()
}

/// The formats of plain channels among those a texture buffer is held as words in where the device
/// lacks them ([`metal2vulkan::metal::format::WORD_FORMATS`]): no sRGB, packed 16-bit or
/// extended-range one.
const PLAIN: [PixelFormat; 23] = {
    use PixelFormat as P;
    [
        P::R8Unorm,
        P::R8Snorm,
        P::R8Uint,
        P::R8Sint,
        P::R16Unorm,
        P::R16Snorm,
        P::R16Uint,
        P::R16Sint,
        P::R16Float,
        P::RG8Unorm,
        P::RG8Snorm,
        P::RG8Uint,
        P::RG8Sint,
        P::RG16Unorm,
        P::RG16Snorm,
        P::RG16Uint,
        P::RG16Sint,
        P::RG16Float,
        P::BGRA8Unorm,
        P::RGB10A2Unorm,
        P::RG11B10Float,
        P::RGBA16Unorm,
        P::RGBA16Snorm,
    ]
};

#[test]
fn a_recorded_rtx_50_takes_each_kernel_form_s_first() {
    for stem in ["nvidia-rtx50-linux", "nvidia-rtx5080-laptop"] {
        let profile = profile(stem);
        assert!(profile.binds_kernel_buffers(), "{stem}: bound buffers");
        assert!(profile.binds_constant_buffers(), "{stem}: constant buffers");
        for feature in [
            VkFeature::ShaderFloat16,
            VkFeature::ShaderFloat64,
            VkFeature::ShaderBufferInt64Atomics,
            VkFeature::ShaderSharedInt64Atomics,
        ] {
            assert!(
                profile.enabled().features.contains(&feature),
                "{stem}: {feature:?}"
            );
        }
        for ops in [
            OpBits::BALLOT,
            OpBits::SHUFFLE,
            OpBits::ARITHMETIC,
            OpBits::QUAD,
        ] {
            assert_eq!(
                profile.simd_tier(&SimdClass::CrossLane(ops), Stage::Kernel),
                Ok(Tier::Direct),
                "{stem}: SIMD groups, {ops:?}"
            );
        }
        for usage in [
            TextureUsage::SHADER_READ,
            TextureUsage::SHADER_WRITE,
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        ] {
            let words: Vec<_> = (PLAIN.iter())
                .filter(|&&format| {
                    matches!(
                        texel_buffer_form(format, usage, &profile),
                        Some(TexelBufferForm::Words(_))
                    )
                })
                .collect();
            assert!(
                words.is_empty(),
                "{stem}: texture buffers of usage {usage:?} held as words: {words:?}"
            );
        }
    }
}
