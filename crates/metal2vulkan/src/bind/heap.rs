//! What a storage class of the set-1 heap lacks for the reads Metal's contract defines
//! ([`tier_read_gaps`]): a function that reads a storage class through a handle is refused where a
//! texture of one of Metal's read-write tier formats would be held for its writes alone. That is
//! on a device that reads storage without a format by the formats' own bits alone
//! (`DeviceProfile::storage_reads_by_format_bits`), for a storage view whose format lacks the read
//! bit.

use crate::device::requirements::FormatUsage;
use crate::device::DeviceProfile;
use crate::error::Capability;
use crate::metal::format::{
    direct_format, sampled_type, storage_choice, vk_format, without_format_gaps, FormatEmulation,
    StorageUse,
};
use crate::metal::PixelFormat;
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{ImageAccess, ImageDim, ImageHandleClass};
use crate::vk;

/// What `profile` lacks to read, without a format, the views through which a heap storage array of
/// `class` holds textures of Metal's read-write tier formats on the profile
/// (`device::metal::read_write_tier_formats`), whose `read_write` reads Metal's contract defines:
/// for each view, the bit its format lacks. Empty but where the profile reads storage without a
/// format by the formats' own bits alone: every other profile's storage arrays hold only views
/// every access the device's features grant serves. A function that reads the array through a
/// handle needs them (`lower::texture::slot`): without them it would read such a member as the
/// null element.
pub(crate) fn tier_read_gaps(profile: &DeviceProfile, class: &ImageHandleClass) -> Vec<Capability> {
    let mut gaps = Vec::new();
    // No tier format is a depth format, and no storage texture is multisampled.
    if !profile.storage_reads_by_format_bits()
        || class.access != ImageAccess::Storage
        || class.multisampled
        || class.depth_compare
    {
        return gaps;
    }
    let texel_buffer = class.dim == ImageDim::Buffer;
    let read = StorageUse {
        texel_buffer,
        read: true,
        write: false,
    };
    let tiers = crate::device::metal::read_write_tier_formats(profile);
    for &pixel_format in tiers.iter().flat_map(|tier| tier.iter()) {
        if sampled_type(pixel_format) != Some(class.sampled_type) {
            continue;
        }
        // A tier format the array cannot hold at all is not held for its writes either.
        let Some(format) = view_format(profile, pixel_format, texel_buffer) else {
            continue;
        };
        for gap in without_format_gaps(format, read, profile) {
            if !gaps.contains(&gap) {
                gaps.push(gap);
            }
        }
    }
    gaps
}

/// The format of the view (`texel_buffer`: a texel buffer view) through which a storage heap array
/// holds a texture of `pixel_format` on `profile`: its direct format, which the class's formatless
/// declaration must serve for every access the device's
/// `shaderStorageImage{Read,Write}WithoutFormat` lets a heap make, since the class does not say
/// which the function makes. `None` where the array cannot view it: a format the device views
/// through a stand-in, or one the declaration cannot serve.
fn view_format(
    profile: &DeviceProfile,
    pixel_format: PixelFormat,
    texel_buffer: bool,
) -> Option<vk::Format> {
    let images = &profile.fields().images;
    let use_ = StorageUse {
        texel_buffer,
        read: images.storage_read_without_format,
        write: images.storage_write_without_format,
    };
    let format = if texel_buffer {
        let usage = [FormatUsage::StorageTexelBuffer].into();
        let m = vk_format(pixel_format, &usage, profile).ok()?;
        (m.emulation == FormatEmulation::Direct).then_some(m.format)?
    } else {
        let c = storage_choice(pixel_format, use_, profile).ok()?;
        if c.class != StorageImageClass::Identity || c.alias.is_some() || c.x_channel {
            return None;
        }
        direct_format(pixel_format)?
    };
    without_format_gaps(format, use_, profile)
        .is_empty()
        .then_some(format)
}
