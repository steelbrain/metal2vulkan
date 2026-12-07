//! What a texture over a buffer in place keeps in its linear image ([`linear_keeps`]): a view of a
//! linear image has its own format's linear tiling's features (Vulkan's "Image View Format
//! Features"), not the optimal tiling's the translator's profile answers, so each format the image
//! lists for its views keeps the features its optimal tiling has that the usage uses, or the
//! texture is the counted copy (`OverCause::LinearFeatures`). On the `lavapipe` profile an
//! `RGBA8Unorm` texture made for shader writes and views of another format lists `R32_UINT`; with
//! that format's linear tiling stripped of `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT`, a
//! texture atomic through its `R32Uint` view would break `VUID-vkCmdDispatch-None-02691`, and the
//! image is not kept.

use super::{checked, form, linear_keeps, listed};
use crate::{PixelFormat, TextureDescriptor, TextureType, TextureUsage};
use ash::vk;
use metal2vulkan::device::{Device, DeviceDescription, DeviceProfile};

type F2 = vk::FormatFeatureFlags2;

/// The committed profile `stem`'s description, and the translator's profile of it.
fn profile(stem: &str) -> (DeviceDescription, DeviceProfile) {
    let path = metal2vulkan_devtools::validation_dir().join(format!("profiles/{stem}.json"));
    let text = (std::fs::read_to_string(&path))
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let description = (DeviceDescription::from_khronos_json(&text, None))
        .unwrap_or_else(|error| panic!("{stem}: {error}"));
    let device =
        Device::from_queries(description.clone()).unwrap_or_else(|e| panic!("{stem}: {e}"));
    (description, device.profile().clone())
}

/// `description`'s features of `format`: its linear tiling's, then its optimal tiling's; none
/// where it states no such format.
fn features(description: &DeviceDescription, format: vk::Format) -> (F2, F2) {
    let format: metal2vulkan::vk::Format = format.into();
    (description.formats.formats.get(&format)).map_or((F2::empty(), F2::empty()), |properties| {
        (
            properties.linear_tiling.into(),
            properties.optimal_tiling.into(),
        )
    })
}

/// `formats` as the registry names them.
fn names(formats: &[vk::Format]) -> Vec<metal2vulkan::vk::Format> {
    formats.iter().map(|&format| format.into()).collect()
}

#[test]
fn a_listed_format_whose_linear_tiling_lacks_the_atomic_is_not_kept() {
    let (description, profile) = profile("lavapipe");
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
    d.usage =
        TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE | TextureUsage::PIXEL_FORMAT_VIEW;
    let (_, usage) = checked(&d).expect("a texture");
    let plan = form(&profile, &d, usage).expect("a plan");
    let plan = listed(&profile, &d, usage, plan, true);
    assert!(
        plan.view_formats.contains(&vk::Format::R32_UINT) && !plan.extended,
        "lists {:?}, extended {}",
        names(&plan.view_formats),
        plan.extended
    );
    let held = |format| features(&description, format);
    assert!(
        linear_keeps(&plan, held),
        "lavapipe's linear tiling has its optimal tiling's features for every format listed"
    );
    let dropped = |format| {
        let (linear, optimal) = held(format);
        match format == vk::Format::R32_UINT {
            true => (linear & !F2::STORAGE_IMAGE_ATOMIC, optimal),
            false => (linear, optimal),
        }
    };
    assert!(
        !linear_keeps(&plan, dropped),
        "an R32Uint view's atomic, which R32_UINT's linear tiling lacks, is kept"
    );
}
