//! What a texture over a buffer in place keeps in its linear image ([`linear_keeps`]): a view of a
//! linear image has its own format's linear tiling's features (Vulkan's "Image View Format
//! Features"), not the optimal tiling's the translator's profile answers, so each format the image
//! lists for its views keeps the features its optimal tiling has that the usage uses, or the
//! texture is the counted copy (`OverCause::LinearFeatures`). On the `lavapipe` profile an
//! `RGBA8Unorm` texture made for shader writes and views of another format lists `R32_UINT`; with
//! that format's linear tiling stripped of `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT`, a
//! texture atomic through its `R32Uint` view would break `VUID-vkCmdDispatch-None-02691`, and the
//! image is not kept.
//!
//! The lock: on every committed profile of a real device, every texture over a buffer the plan
//! builder makes (each color format of one texel an element, 2D, of each usage of shader reads,
//! shader writes, render targets and views of another format, plain and, where it takes it,
//! extended for its views' storage, with and without the sampled usage a render target's
//! attachment reads add) lies where it lay before the listed formats were held: in place, or the
//! counted copy for the same cause. A row that differs is a texture the rule copies on that
//! device that it did not copy before.

use super::{checked, form, kept_features, linear_keeps, listed, over_texel, Plan};
use crate::counters::OverCause;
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

/// The rule before the listed formats were held: the image's own format keeps the features of its
/// usage, and an image extended for its views' storage keeps each listed format's storage.
fn own_format_rule(plan: &Plan, features: impl Fn(vk::Format) -> (F2, F2)) -> bool {
    let keeps = |format, usage| {
        let (linear, optimal) = features(format);
        linear.contains(optimal & kept_features(usage))
    };
    let stored = !plan.extended
        || (plan.view_formats.iter()).all(|&format| keeps(format, vk::ImageUsageFlags::STORAGE));
    keeps(plan.format, plan.usage) && stored
}

/// Where `keeps` places a texture over a buffer of `plan`, as `check_over` decides it with its
/// linear image's query aside, which neither rule changes: in place (`None`), or the counted copy
/// for `ViewStorage` (an extended image whose plain image is kept) or `LinearFeatures`.
fn placed(plan: &Plan, keeps: impl Fn(&Plan) -> bool) -> Option<OverCause> {
    if keeps(plan) {
        return None;
    }
    match plan.extended && keeps(&plan.unextended()) {
        true => Some(OverCause::ViewStorage),
        false => Some(OverCause::LinearFeatures),
    }
}

/// The stems of the committed profiles of real devices: each whose `provenance.source` is other
/// than `derived`.
fn device_profiles() -> Vec<String> {
    let dir = metal2vulkan_devtools::validation_dir().join("profiles");
    let mut stems = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("an entry").path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let text = (std::fs::read_to_string(&path))
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let doc: serde_json::Value = serde_json::from_str(&text).expect("a profile document");
        if doc["provenance"]["source"] != "derived" {
            let stem = path.file_stem().expect("a stem").to_string_lossy();
            stems.push(stem.into_owned());
        }
    }
    stems.sort();
    stems
}

#[test]
fn every_texture_over_a_buffer_on_a_committed_device_lies_where_it_lay_before() {
    let uses = [
        TextureUsage::SHADER_READ,
        TextureUsage::SHADER_WRITE,
        TextureUsage::RENDER_TARGET,
        TextureUsage::PIXEL_FORMAT_VIEW,
    ];
    let usages: Vec<TextureUsage> = (1..16u32)
        .map(|bits| {
            (uses.iter().enumerate())
                .filter(|(i, _)| bits & (1 << i) != 0)
                .fold(TextureUsage::empty(), |all, (_, &usage)| all | usage)
        })
        .collect();
    let (mut rows, mut moved) = (0usize, Vec::new());
    let profiles = device_profiles();
    for stem in &profiles {
        let (description, profile) = self::profile(stem);
        let held = |format| features(&description, format);
        for &pixel_format in PixelFormat::ALL {
            for &usage in &usages {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, 16, 16);
                d.usage = usage;
                let Ok((_, taken)) = checked(&d) else {
                    continue;
                };
                let Ok(plan) = form(&profile, &d, taken) else {
                    continue;
                };
                if over_texel(&d, &plan).is_err() {
                    continue;
                }
                let plan = listed(&profile, &d, taken, plan, true);
                let mut plans = vec![plan.unextended()];
                if plan.extended {
                    plans.push(plan);
                }
                for mut plan in plans {
                    let mut usages = vec![plan.usage];
                    if plan.reads_attachments() {
                        usages.push(plan.usage | vk::ImageUsageFlags::SAMPLED);
                    }
                    for image_usage in usages {
                        plan.usage = image_usage;
                        rows += 1;
                        let before = placed(&plan, |plan| own_format_rule(plan, held));
                        let now = placed(&plan, |plan| linear_keeps(plan, held));
                        if before != now {
                            moved.push(format!(
                                "{stem}: {pixel_format:?} {usage:?} extended {} image usage {:#x} \
                                 lists {:?}: {before:?} -> {now:?}",
                                plan.extended,
                                image_usage.as_raw(),
                                names(&plan.view_formats)
                            ));
                        }
                    }
                }
            }
        }
    }
    println!(
        "over-listed: {rows} textures over a buffer on {} device profiles, {} placed otherwise",
        profiles.len(),
        moved.len()
    );
    assert!(profiles.len() >= 10, "{profiles:?}");
    assert!(rows > 0);
    assert!(moved.is_empty(), "placed otherwise: {moved:#?}");
}
