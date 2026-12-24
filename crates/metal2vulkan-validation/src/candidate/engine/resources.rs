//! Textures and samplers of an engine case as the Metal oracle creates them.
//!
//! The executor binds exactly what the Metal oracle binds: each authored texture is a Metal
//! texture of the same type, pixel format, extent, and sample count (one mip level), a texture
//! buffer is a view of a buffer holding the authored bytes at offset 0 whose length is its width
//! in texels, and each authored sampler is `MTLSamplerDescriptor`'s defaults with the authored
//! address, filter, and coordinate modes. Element `k` of a texture array at `[[texture(n)]]` is
//! the texture bound at slot `n + k` ([`bound_textures`]): the Metal oracle binds it there, and the
//! product reads that element through that slot's own binding (a handle-array element is the slot
//! `n + k`, `memory::handles`). Everything here is device-free; a run through the runtime makes
//! the objects (`platform::runtime_textures`).

use crate::case::{
    ArgumentBufferSamplerResource, SamplerAddressMode, SamplerCompareFunction, SamplerFilter,
    SamplerMipFilter, SamplerResource, TextureFormat, TextureType,
};
use crate::literal::{LiteralTexture, LiteralTextureArray};
use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::metal::{self, PixelFormat};
use std::collections::{BTreeMap, BTreeSet};

/// The Metal pixel format of an authored texture format.
pub fn pixel_format(format: TextureFormat) -> PixelFormat {
    use TextureFormat as F;
    match format {
        F::R8Unorm => PixelFormat::R8Unorm,
        F::Rgba8Unorm => PixelFormat::RGBA8Unorm,
        F::Rgba8Uint => PixelFormat::RGBA8Uint,
        F::Rgba8Sint => PixelFormat::RGBA8Sint,
        F::R16Float => PixelFormat::R16Float,
        F::R16Uint => PixelFormat::R16Uint,
        F::Rg16Float => PixelFormat::RG16Float,
        F::Rg32Float => PixelFormat::RG32Float,
        F::Rgba16Float => PixelFormat::RGBA16Float,
        F::Rgba16Uint => PixelFormat::RGBA16Uint,
        F::Rgba16Sint => PixelFormat::RGBA16Sint,
        F::R32Uint => PixelFormat::R32Uint,
        F::R32Sint => PixelFormat::R32Sint,
        F::R32Float => PixelFormat::R32Float,
        F::Rgba32Uint => PixelFormat::RGBA32Uint,
        F::Rgba32Sint => PixelFormat::RGBA32Sint,
        F::Rgba32Float => PixelFormat::RGBA32Float,
        F::Depth32Float => PixelFormat::Depth32Float,
        F::Rg32Uint => PixelFormat::RG32Uint,
        F::R8Snorm => PixelFormat::R8Snorm,
        F::Rgba8Snorm => PixelFormat::RGBA8Snorm,
        F::R16Unorm => PixelFormat::R16Unorm,
        F::Rgba16Unorm => PixelFormat::RGBA16Unorm,
        F::R16Snorm => PixelFormat::R16Snorm,
        F::Rg16Snorm => PixelFormat::RG16Snorm,
        F::Rgba16Snorm => PixelFormat::RGBA16Snorm,
        F::Rgba8UnormSrgb => PixelFormat::RGBA8UnormSRGB,
        F::Bgra8Unorm => PixelFormat::BGRA8Unorm,
        F::Bgra8UnormSrgb => PixelFormat::BGRA8UnormSRGB,
        F::R8UnormSrgb => PixelFormat::R8UnormSRGB,
        F::Rg8Unorm => PixelFormat::RG8Unorm,
        F::Rg8UnormSrgb => PixelFormat::RG8UnormSRGB,
        F::Rg8Snorm => PixelFormat::RG8Snorm,
        F::Rg16Unorm => PixelFormat::RG16Unorm,
        F::A8Unorm => PixelFormat::A8Unorm,
        F::B5g6r5Unorm => PixelFormat::B5G6R5Unorm,
        F::A1bgr5Unorm => PixelFormat::A1BGR5Unorm,
        F::Abgr4Unorm => PixelFormat::ABGR4Unorm,
        F::Bgr5a1Unorm => PixelFormat::BGR5A1Unorm,
        F::Rgb10a2Unorm => PixelFormat::RGB10A2Unorm,
        F::Bgr10a2Unorm => PixelFormat::BGR10A2Unorm,
        F::Rg11b10Float => PixelFormat::RG11B10Float,
        F::Rgb9e5Float => PixelFormat::RGB9E5Float,
    }
}

/// The Metal texture type of an authored texture type.
pub fn texture_type(texture_type: TextureType) -> metal::TextureType {
    use metal::TextureType as M;
    match texture_type {
        TextureType::Buffer => M::TextureBuffer,
        TextureType::D1 => M::Type1D,
        TextureType::D1Array => M::Type1DArray,
        TextureType::D2 => M::Type2D,
        TextureType::D2Array => M::Type2DArray,
        TextureType::D2Multisample => M::Type2DMultisample,
        TextureType::D2MultisampleArray => M::Type2DMultisampleArray,
        TextureType::D3 => M::Type3D,
        TextureType::Cube => M::Cube,
        TextureType::CubeArray => M::CubeArray,
    }
}

/// The Metal texture slot of element `element` of the texture array at `binding`: `binding +
/// element`, or `None` when it overflows.
pub fn texture_array_slot(binding: u32, element: u32) -> Option<u32> {
    binding.checked_add(element)
}

/// Each texture a function binds, by Metal texture slot: each of `textures` at its binding, then
/// each element of each of `arrays` at its [`texture_array_slot`], in the order the Metal oracle
/// binds them (`setTexture:atIndex:`, textures first). Metal's later bind wins, so element 0 of
/// an array that declares `overrides_texture_at_base` replaces the texture at its base slot (the
/// function-constant alternative the case checker admits there); any other slot bound twice is
/// refused (the checker refuses each first). An element is its array's type, format, and sample
/// count with its own extent and contents, at its slot.
pub fn bound_textures(
    textures: &[LiteralTexture],
    arrays: &[LiteralTextureArray],
) -> Result<BTreeMap<u32, LiteralTexture>, String> {
    let mut bound = BTreeMap::new();
    for texture in textures {
        if bound.insert(texture.binding, texture.clone()).is_some() {
            return Err(format!("texture {} bound twice", texture.binding));
        }
    }
    let mut elements = BTreeSet::new();
    for array in arrays {
        for (element, texture) in array.elements.iter().enumerate() {
            let slot = u32::try_from(element)
                .ok()
                .and_then(|element| texture_array_slot(array.binding, element))
                .ok_or_else(|| {
                    format!(
                        "texture array {} element {element}'s slot overflows",
                        array.binding
                    )
                })?;
            let replaces = element == 0 && array.overrides_texture_at_base;
            let mut texture = texture.clone();
            texture.binding = slot;
            let displaced = bound.insert(slot, texture).is_some();
            if !elements.insert(slot) || (displaced && !replaces) {
                return Err(format!(
                    "texture slot {slot} is bound twice (texture array {} element {element})",
                    array.binding
                ));
            }
        }
    }
    Ok(bound)
}

/// The `MTLSamplerDescriptor` the Metal oracle creates for `sampler`: the defaults, with the
/// authored address mode on every axis, the filters, the coordinate mode and the LOD clamps.
pub fn sampler_descriptor(sampler: &SamplerResource) -> SamplerDescriptor {
    let address = match sampler.address_mode {
        SamplerAddressMode::ClampToEdge => metal::SamplerAddressMode::ClampToEdge,
        SamplerAddressMode::ClampToZero => metal::SamplerAddressMode::ClampToZero,
        SamplerAddressMode::Repeat => metal::SamplerAddressMode::Repeat,
        SamplerAddressMode::MirroredRepeat => metal::SamplerAddressMode::MirrorRepeat,
    };
    let filter = |filter| match filter {
        SamplerFilter::Nearest => metal::SamplerMinMagFilter::Nearest,
        SamplerFilter::Linear => metal::SamplerMinMagFilter::Linear,
    };
    let mut desc = SamplerDescriptor::new();
    desc.min_filter = filter(sampler.min_filter);
    desc.mag_filter = filter(sampler.mag_filter);
    desc.mip_filter = match sampler.mip_filter {
        SamplerMipFilter::NotMipmapped => metal::SamplerMipFilter::NotMipmapped,
        SamplerMipFilter::Nearest => metal::SamplerMipFilter::Nearest,
        SamplerMipFilter::Linear => metal::SamplerMipFilter::Linear,
    };
    desc.s_address_mode = address;
    desc.t_address_mode = address;
    desc.r_address_mode = address;
    desc.normalized_coordinates = sampler.normalized_coordinates;
    (desc.lod_min_clamp, desc.lod_max_clamp) = sampler.lod_clamps();
    desc
}

/// The `MTLSamplerDescriptor` the Metal oracle creates for the argument-buffer sampler `sampler`:
/// [`sampler_descriptor`]'s of its modes, with its comparison function (absent is Metal's default,
/// `never`).
pub fn argument_sampler_descriptor(sampler: &ArgumentBufferSamplerResource) -> SamplerDescriptor {
    let mut desc = sampler_descriptor(&SamplerResource {
        binding: sampler.buffer_binding,
        address_mode: sampler.address_mode,
        min_filter: sampler.min_filter,
        mag_filter: sampler.mag_filter,
        mip_filter: sampler.mip_filter,
        normalized_coordinates: sampler.normalized_coordinates,
        lod_min_clamp: None,
        lod_max_clamp: None,
        bind_lod_clamps: None,
    });
    desc.compare_function = match sampler.compare_function {
        None | Some(SamplerCompareFunction::Never) => metal::CompareFunction::Never,
        Some(SamplerCompareFunction::Less) => metal::CompareFunction::Less,
        Some(SamplerCompareFunction::Equal) => metal::CompareFunction::Equal,
        Some(SamplerCompareFunction::LessEqual) => metal::CompareFunction::LessEqual,
        Some(SamplerCompareFunction::Greater) => metal::CompareFunction::Greater,
        Some(SamplerCompareFunction::NotEqual) => metal::CompareFunction::NotEqual,
        Some(SamplerCompareFunction::GreaterEqual) => metal::CompareFunction::GreaterEqual,
        Some(SamplerCompareFunction::Always) => metal::CompareFunction::Always,
    };
    desc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sampler is Metal's default descriptor with the authored modes, and with each authored
    /// LOD clamp; an absent clamp is Metal's default (0, `FLT_MAX`). The clamps it is bound with
    /// are the bind's, not the descriptor's.
    #[test]
    fn samplers_are_metals_defaults_with_the_authored_modes() {
        let mut sampler = SamplerResource {
            binding: 0,
            address_mode: SamplerAddressMode::MirroredRepeat,
            min_filter: SamplerFilter::Linear,
            mag_filter: SamplerFilter::Nearest,
            mip_filter: SamplerMipFilter::Linear,
            normalized_coordinates: false,
            lod_min_clamp: None,
            lod_max_clamp: None,
            bind_lod_clamps: None,
        };
        let mut expected = SamplerDescriptor::new();
        expected.min_filter = metal::SamplerMinMagFilter::Linear;
        expected.mip_filter = metal::SamplerMipFilter::Linear;
        expected.s_address_mode = metal::SamplerAddressMode::MirrorRepeat;
        expected.t_address_mode = metal::SamplerAddressMode::MirrorRepeat;
        expected.r_address_mode = metal::SamplerAddressMode::MirrorRepeat;
        expected.normalized_coordinates = false;
        assert_eq!(sampler_descriptor(&sampler), expected);
        sampler.lod_min_clamp = Some(crate::case::LodClamp(1.5));
        expected.lod_min_clamp = 1.5;
        assert_eq!(sampler_descriptor(&sampler), expected);
        sampler.lod_max_clamp = Some(crate::case::LodClamp(3.0));
        expected.lod_max_clamp = 3.0;
        assert_eq!(sampler_descriptor(&sampler), expected);
        sampler.bind_lod_clamps = Some([crate::case::LodClamp(0.5), crate::case::LodClamp(2.0)]);
        assert_eq!(sampler_descriptor(&sampler), expected);
    }
}
