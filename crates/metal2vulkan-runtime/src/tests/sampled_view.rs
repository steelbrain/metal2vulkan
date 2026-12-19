//! Which texture has a sampled view: a `read_write` texture a function loads from an argument
//! buffer answers `get_num_mip_levels` with the level count of the sampled view at its element
//! (the translator's `HeapPlan::levels`), so every texture such a member may hold must have one.
//! Metal's unknown usage is every usage ([`checked`]), and a texture of `ShaderRead` usage asks
//! the format query for the sampled image (`metal::format::texture_usages`): a format the device
//! does not sample is refused at the texture's making ([`form`], which a view of another format
//! takes too), and a texture that is made has its sampled view (`Plan::sampled`). A texture of
//! `ShaderWrite` usage alone is made without one, which is why the translator refuses the level
//! count of a `write` member.
//!
//! The lock: on the `lavapipe` profile, an `R32Uint` texture of `ShaderRead | ShaderWrite` usage,
//! and one of unknown usage, is planned with its sampled view. With `R32_UINT`'s optimal tiling
//! stripped of `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT`, each is `Gap::TextureFormat` of
//! `TextureFormatCause::FormatQuery`, and one of `ShaderWrite` usage alone is planned without a
//! sampled view.

use super::listed_tests::profile;
use super::{checked, form};
use crate::{
    Error, Gap, PixelFormat, TextureDescriptor, TextureFormatCause, TextureType, TextureUsage,
};
use metal2vulkan::device::{Device, DeviceDescription, DeviceProfile};

/// `description` edited so `R32_UINT`'s optimal tiling lacks
/// `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT`, which it has (asserted), and the translator's profile
/// of it.
fn unsampled(description: &DeviceDescription) -> DeviceProfile {
    let sampled = metal2vulkan::vk::FormatFeatureFlags2::SAMPLED_IMAGE;
    let mut edited = description.clone();
    let format = metal2vulkan::vk::Format::R32_UINT;
    let properties = (edited.formats.formats.get_mut(&format))
        .unwrap_or_else(|| panic!("{format:?}: no properties"));
    assert!(
        properties.optimal_tiling.contains(sampled),
        "{format:?}: its optimal tiling does not sample"
    );
    properties.optimal_tiling = properties.optimal_tiling.difference(sampled);
    let device = Device::from_queries(edited).unwrap_or_else(|e| panic!("edited: {e}"));
    device.profile().clone()
}

/// An `R32Uint` 2D array texture of 2 slices and 3 levels, made with `usage`.
fn descriptor(usage: TextureUsage) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2DArray, PixelFormat::R32Uint, 4, 4);
    d.array_length = 2;
    d.mipmap_level_count = 3;
    d.usage = usage;
    d
}

#[test]
fn a_shader_read_texture_the_device_does_not_sample_is_refused_at_its_making() {
    let (description, sampling) = profile("lavapipe");
    let unsampling = unsampled(&description);
    for (what, usage) in [
        (
            "read and write",
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        ),
        ("unknown", TextureUsage::empty()),
    ] {
        let d = descriptor(usage);
        let (_, taken) = checked(&d).expect("a texture");
        assert!(
            taken.contains(TextureUsage::SHADER_READ),
            "{what}: takes {taken:?}"
        );
        let plan = form(&sampling, &d, taken).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(
            plan.read && plan.sampled.is_some(),
            "{what}: no sampled view"
        );
        match form(&unsampling, &d, taken) {
            Err(Error::Unsupported(Gap::TextureFormat {
                pixel_format: PixelFormat::R32Uint,
                cause: TextureFormatCause::FormatQuery,
            })) => {}
            Err(other) => panic!("{what}: refused as {other:?}"),
            Ok(_) => panic!("{what}: made where the device does not sample R32_UINT"),
        }
    }
    // A texture of shader writes alone, which a `write` member may hold, is made without one.
    let d = descriptor(TextureUsage::SHADER_WRITE);
    let (_, taken) = checked(&d).expect("a texture");
    let plan = form(&unsampling, &d, taken).unwrap_or_else(|e| panic!("write: {e}"));
    assert!(
        !plan.read && plan.sampled.is_none(),
        "write: a sampled view"
    );
}

/// Metal accepts `RenderTarget` on a block-compressed texture. Neither an explicit bit nor
/// one taken for unknown usage should prevent a device from sampling its blocks.
#[test]
fn a_compressed_texture_with_render_target_usage_keeps_its_sampled_view() {
    use ash::vk::{ImageLayout, ImageUsageFlags as U};
    let (_, sampling) = profile("lavapipe");
    for usage in [
        TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
        TextureUsage::empty(),
    ] {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BC1RGBA, 8, 8);
        d.usage = usage;
        let (_, taken) = checked(&d).expect("a texture");
        let plan = form(&sampling, &d, taken).unwrap_or_else(|e| panic!("{usage:?}: {e}"));
        assert!(plan.read && plan.sampled.is_some());
        assert!(plan.usage == (U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST));
        assert!(plan.home == ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert!(plan.attachment_word.is_none());
    }
}

#[test]
fn photo_planes_keep_their_padded_codes_for_sampling_storage_and_rendering() {
    use super::{listed, AliasForm};
    use ash::vk::{Format, ImageUsageFlags as U};
    use metal2vulkan::metal::format::ExtendedRange;
    let (_, profile) = profile("lavapipe");
    for (pf, raw, codes) in [
        (
            PixelFormat::R10UnormX6,
            Format::R16_UINT,
            ExtendedRange::R10X6,
        ),
        (
            PixelFormat::RG10UnormX12,
            Format::R16G16_UINT,
            ExtendedRange::Rg10X12,
        ),
    ] {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 1170, 1560);
        d.usage = TextureUsage::empty();
        let (_, usage) = checked(&d).expect("the photo descriptor");
        let plan = form(&profile, &d, usage).expect("a padded plane");
        let plan = listed(&profile, &d, usage, plan, true);
        assert!(plan.format == raw);
        assert!(plan.sampled.is_some());
        assert!(plan
            .usage
            .contains(U::SAMPLED | U::STORAGE | U::COLOR_ATTACHMENT));
        assert_eq!(plan.alias.map(|a| a.form), Some(AliasForm::Codes(codes)));
        d.mipmap_level_count = 2;
        assert!(form(&profile, &d, usage).is_err());
        d.mipmap_level_count = 1;
        for ty in [
            TextureType::Type2DArray,
            TextureType::Type3D,
            TextureType::Type2DMultisample,
        ] {
            d.texture_type = ty;
            assert!(form(&profile, &d, usage).is_err(), "{pf:?} {ty:?}");
        }
        d.texture_type = TextureType::Type2D;
        d.swizzle.red = crate::TextureSwizzle::Alpha;
        assert!(matches!(
            form(&profile, &d, usage),
            Err(Error::Unsupported(Gap::TextureFormat {
                cause: TextureFormatCause::Swizzle,
                ..
            }))
        ));
        d.swizzle = crate::TextureSwizzleChannels::DEFAULT;
        d.pixel_format = match pf {
            PixelFormat::R10UnormX6 => PixelFormat::R10UnormX6SRGB,
            _ => PixelFormat::RG10UnormX12SRGB,
        };
        assert!(form(&profile, &d, usage).is_err());
    }
}
