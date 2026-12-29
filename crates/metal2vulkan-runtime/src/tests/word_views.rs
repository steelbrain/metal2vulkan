//! The images whose views a texture atomic updates `ulong` texels through (`super::word_views`): on
//! every committed profile of a real device with `shaderImageInt64Atomics`, every texture the plan
//! builder makes (each pixel format, a 2D texture and a 2D array, each usage of shader reads, shader
//! writes, render targets, views of another format and shader atomics, plain and extended) has the
//! plan it has on the same device without the feature, but an `RG32Uint` texture made for atomics
//! that has a storage view. The one difference there is `R64_UINT` among the formats the image
//! lists, which make it mutable. An image's create info is its plan's (`super::image_info`), so no
//! other texture is made otherwise than before.

use super::listed_tests::{device_profiles, profile};
use super::{checked, form, listed, Plan};
use crate::{PixelFormat, TextureDescriptor, TextureType, TextureUsage};
use ash::vk;
use metal2vulkan::device::{Device, DeviceProfile, VkFeature};

const USES: [TextureUsage; 5] = [
    TextureUsage::SHADER_READ,
    TextureUsage::SHADER_WRITE,
    TextureUsage::RENDER_TARGET,
    TextureUsage::PIXEL_FORMAT_VIEW,
    TextureUsage::SHADER_ATOMIC,
];

/// The profile of `stem`'s device, and that of the same device without the feature; `None` where it
/// has none.
fn with_and_without(stem: &str) -> Option<[DeviceProfile; 2]> {
    let (mut description, with) = profile(stem);
    let feature = VkFeature::ShaderImageInt64Atomics;
    if !description.features.remove(&feature) {
        assert!(!with.image_int64_atomics(), "{stem}");
        return None;
    }
    let device = Device::from_queries(description).unwrap_or_else(|e| panic!("{stem}: {e}"));
    let without = device.profile().clone();
    assert_eq!(
        [&with, &without].map(DeviceProfile::image_int64_atomics),
        [true, false],
        "{stem}"
    );
    Some([with, without])
}

/// `d`'s plan on `profile`, `None` where it makes no such texture.
fn planned(
    profile: &DeviceProfile,
    (d, usage): (&TextureDescriptor, TextureUsage),
    extend: bool,
) -> Option<Plan> {
    let plan = form(profile, d, usage).ok()?;
    Some(listed(profile, d, usage, plan, extend))
}

#[test]
fn only_an_rg32_texture_made_for_atomics_lists_a_64_bit_format() {
    let (mut profiles, mut alike, mut listing) = (0, 0usize, 0usize);
    for stem in device_profiles() {
        let Some([with, without]) = with_and_without(&stem) else {
            continue;
        };
        profiles += 1;
        for &pixel_format in PixelFormat::ALL {
            for bits in 0..1u32 << USES.len() {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, 16, 16);
                d.usage = (USES.iter().enumerate())
                    .filter(|(i, _)| bits & (1 << i) != 0)
                    .fold(TextureUsage::empty(), |all, (_, &usage)| all | usage);
                for texture_type in [TextureType::Type2D, TextureType::Type2DArray] {
                    d.texture_type = texture_type;
                    let Ok((_, usage)) = checked(&d) else {
                        continue;
                    };
                    for extend in [false, true] {
                        let what = format!("{stem}: {d:?}, extended {extend}");
                        let plans = [&with, &without].map(|p| planned(p, (&d, usage), extend));
                        let [Some(mut on), Some(off)] = plans else {
                            assert!(plans.iter().all(Option::is_none), "{what}");
                            continue;
                        };
                        assert!(!off.view_formats.contains(&vk::Format::R64_UINT), "{what}");
                        let updated = pixel_format == PixelFormat::RG32Uint
                            && usage.contains(TextureUsage::SHADER_ATOMIC)
                            && on.storage;
                        if updated {
                            let mut want = off.view_formats.clone();
                            if want.is_empty() {
                                want.push(vk::Format::R32G32_UINT);
                            }
                            want.push(vk::Format::R64_UINT);
                            assert!(on.view_formats == want, "{what}");
                            on.view_formats = off.view_formats.clone();
                            listing += 1;
                        } else {
                            alike += 1;
                        }
                        assert!(on == off, "{what}");
                    }
                }
            }
        }
    }
    println!(
        "word views: {profiles} device profiles, {alike} plans alike, {listing} RG32Uint textures \
         made for atomics list R64_UINT"
    );
    assert!(profiles >= 8, "{profiles}");
    assert!(alike > 1000 && listing >= 8 * profiles, "{alike} {listing}");
}
