//! The product's Metal value of each authored name. Both executors take their formats, types and
//! samplers from here: the candidate the values themselves, the Metal oracle their raw ordinals,
//! which are the SDK's (`scripts/regen-metal-enums/` generates the product's enums from its
//! headers). One table that is wrong is wrong on both sides, so the tests hold every authored name
//! to the Metal enumerator of that name.

use super::{
    ArgumentBufferSamplerResource, AttributeFormat, SamplerAddressMode, SamplerCompareFunction,
    SamplerFilter, SamplerMipFilter, SamplerResource, TextureFormat, TextureType,
};
use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::metal;

impl TextureFormat {
    pub fn metal(self) -> metal::PixelFormat {
        use metal::PixelFormat as M;
        match self {
            Self::R8Unorm => M::R8Unorm,
            Self::Rgba8Unorm => M::RGBA8Unorm,
            Self::Rgba8Uint => M::RGBA8Uint,
            Self::Rgba8Sint => M::RGBA8Sint,
            Self::R16Float => M::R16Float,
            Self::R16Uint => M::R16Uint,
            Self::Rg16Float => M::RG16Float,
            Self::Rg32Float => M::RG32Float,
            Self::Rgba16Float => M::RGBA16Float,
            Self::Rgba16Uint => M::RGBA16Uint,
            Self::Rgba16Sint => M::RGBA16Sint,
            Self::R32Uint => M::R32Uint,
            Self::R32Sint => M::R32Sint,
            Self::R32Float => M::R32Float,
            Self::Rgba32Uint => M::RGBA32Uint,
            Self::Rgba32Sint => M::RGBA32Sint,
            Self::Rgba32Float => M::RGBA32Float,
            Self::Depth32Float => M::Depth32Float,
            Self::Rg32Uint => M::RG32Uint,
            Self::R8Snorm => M::R8Snorm,
            Self::Rgba8Snorm => M::RGBA8Snorm,
            Self::R16Unorm => M::R16Unorm,
            Self::Rgba16Unorm => M::RGBA16Unorm,
            Self::R16Snorm => M::R16Snorm,
            Self::Rg16Snorm => M::RG16Snorm,
            Self::Rgba16Snorm => M::RGBA16Snorm,
            Self::Rgba8UnormSrgb => M::RGBA8UnormSRGB,
            Self::Bgra8Unorm => M::BGRA8Unorm,
            Self::Bgra8UnormSrgb => M::BGRA8UnormSRGB,
            Self::R8UnormSrgb => M::R8UnormSRGB,
            Self::Rg8Unorm => M::RG8Unorm,
            Self::Rg8UnormSrgb => M::RG8UnormSRGB,
            Self::Rg8Snorm => M::RG8Snorm,
            Self::Rg16Unorm => M::RG16Unorm,
            Self::A8Unorm => M::A8Unorm,
            Self::B5g6r5Unorm => M::B5G6R5Unorm,
            Self::A1bgr5Unorm => M::A1BGR5Unorm,
            Self::Abgr4Unorm => M::ABGR4Unorm,
            Self::Bgr5a1Unorm => M::BGR5A1Unorm,
            Self::Rgb10a2Unorm => M::RGB10A2Unorm,
            Self::Bgr10a2Unorm => M::BGR10A2Unorm,
            Self::Rg11b10Float => M::RG11B10Float,
            Self::Rgb9e5Float => M::RGB9E5Float,
        }
    }
}

impl TextureType {
    pub fn metal(self) -> metal::TextureType {
        use metal::TextureType as M;
        match self {
            Self::Buffer => M::TextureBuffer,
            Self::D1 => M::Type1D,
            Self::D1Array => M::Type1DArray,
            Self::D2 => M::Type2D,
            Self::D2Array => M::Type2DArray,
            Self::D2Multisample => M::Type2DMultisample,
            Self::D2MultisampleArray => M::Type2DMultisampleArray,
            Self::D3 => M::Type3D,
            Self::Cube => M::Cube,
            Self::CubeArray => M::CubeArray,
        }
    }
}

impl AttributeFormat {
    /// The `MTLAttributeFormat` of a kernel's stage input.
    pub fn attribute_format(self) -> metal::AttributeFormat {
        use metal::AttributeFormat as M;
        match self {
            Self::Char => M::Char,
            Self::Char2 => M::Char2,
            Self::Char3 => M::Char3,
            Self::Char4 => M::Char4,
            Self::Uchar => M::UChar,
            Self::Uchar2 => M::UChar2,
            Self::Uchar3 => M::UChar3,
            Self::Uchar4 => M::UChar4,
            Self::Short => M::Short,
            Self::Short2 => M::Short2,
            Self::Short3 => M::Short3,
            Self::Short4 => M::Short4,
            Self::Ushort => M::UShort,
            Self::Ushort2 => M::UShort2,
            Self::Ushort3 => M::UShort3,
            Self::Ushort4 => M::UShort4,
            Self::Half => M::Half,
            Self::Half2 => M::Half2,
            Self::Half3 => M::Half3,
            Self::Half4 => M::Half4,
            Self::Float => M::Float,
            Self::Float2 => M::Float2,
            Self::Float3 => M::Float3,
            Self::Float4 => M::Float4,
            Self::Uint => M::UInt,
            Self::Uint2 => M::UInt2,
            Self::Uint3 => M::UInt3,
            Self::Uint4 => M::UInt4,
            Self::Int => M::Int,
            Self::Int2 => M::Int2,
            Self::Int3 => M::Int3,
            Self::Int4 => M::Int4,
        }
    }

    /// The `MTLVertexFormat` of a vertex attribute, which shares `MTLAttributeFormat`'s ordinals.
    pub fn vertex_format(self) -> metal::VertexFormat {
        metal::VertexFormat::try_from(self.attribute_format().as_raw())
            .expect("a vertex format of the attribute format's ordinal")
    }
}

impl SamplerAddressMode {
    pub fn metal(self) -> metal::SamplerAddressMode {
        use metal::SamplerAddressMode as M;
        match self {
            Self::ClampToEdge => M::ClampToEdge,
            Self::ClampToZero => M::ClampToZero,
            Self::Repeat => M::Repeat,
            Self::MirroredRepeat => M::MirrorRepeat,
        }
    }
}

impl SamplerFilter {
    pub fn metal(self) -> metal::SamplerMinMagFilter {
        match self {
            Self::Nearest => metal::SamplerMinMagFilter::Nearest,
            Self::Linear => metal::SamplerMinMagFilter::Linear,
        }
    }
}

impl SamplerMipFilter {
    pub fn metal(self) -> metal::SamplerMipFilter {
        use metal::SamplerMipFilter as M;
        match self {
            Self::NotMipmapped => M::NotMipmapped,
            Self::Nearest => M::Nearest,
            Self::Linear => M::Linear,
        }
    }
}

impl SamplerCompareFunction {
    pub fn metal(self) -> metal::CompareFunction {
        use metal::CompareFunction as M;
        match self {
            Self::Never => M::Never,
            Self::Less => M::Less,
            Self::Equal => M::Equal,
            Self::LessEqual => M::LessEqual,
            Self::Greater => M::Greater,
            Self::NotEqual => M::NotEqual,
            Self::GreaterEqual => M::GreaterEqual,
            Self::Always => M::Always,
        }
    }
}

impl SamplerResource {
    /// The `MTLSamplerDescriptor` both executors make its state of: the defaults, with the authored
    /// address mode on every axis, the filters, the coordinate mode and the LOD clamps.
    pub fn descriptor(&self) -> SamplerDescriptor {
        let address = self.address_mode.metal();
        let mut descriptor = SamplerDescriptor::new();
        descriptor.min_filter = self.min_filter.metal();
        descriptor.mag_filter = self.mag_filter.metal();
        descriptor.mip_filter = self.mip_filter.metal();
        descriptor.s_address_mode = address;
        descriptor.t_address_mode = address;
        descriptor.r_address_mode = address;
        descriptor.normalized_coordinates = self.normalized_coordinates;
        (descriptor.lod_min_clamp, descriptor.lod_max_clamp) = self.lod_clamps();
        descriptor
    }
}

impl ArgumentBufferSamplerResource {
    /// The `MTLSamplerDescriptor` both executors make its state of: a bound sampler's
    /// ([`SamplerResource::descriptor`]) of its modes, with its comparison function (absent is
    /// Metal's default, `never`).
    pub fn descriptor(&self) -> SamplerDescriptor {
        let mut descriptor = SamplerResource {
            binding: self.buffer_binding,
            address_mode: self.address_mode,
            min_filter: self.min_filter,
            mag_filter: self.mag_filter,
            mip_filter: self.mip_filter,
            normalized_coordinates: self.normalized_coordinates,
            lod_min_clamp: None,
            lod_max_clamp: None,
            bind_lod_clamps: None,
        }
        .descriptor();
        descriptor.compare_function = (self.compare_function)
            .map_or(metal::CompareFunction::Never, SamplerCompareFunction::metal);
        descriptor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::ScalarType;

    /// Every variant of `T` with the name a case file spells it by: the names `T`'s own refusal of
    /// an unknown one lists.
    fn authored<T: serde::de::DeserializeOwned>() -> Vec<(String, T)> {
        let refused = serde_json::from_str::<T>("\"\"").err().unwrap().to_string();
        let names: Vec<_> = (refused.split('`').skip(1).step_by(2))
            .filter(|name| !name.is_empty())
            .map(|name| {
                (
                    name.to_owned(),
                    serde_json::from_value(name.into()).unwrap(),
                )
            })
            .collect();
        assert!(names.len() > 1, "{refused}");
        names
    }

    /// Each authored variant's Metal value is the enumerator of `prefix` and its name, read without
    /// case and underscores after `spelled`.
    fn named<T: serde::de::DeserializeOwned>(
        prefix: &str,
        spelled: impl Fn(&str) -> String,
        metal: impl Fn(T) -> &'static str,
    ) {
        for (name, variant) in authored::<T>() {
            let metal = metal(variant);
            let suffix = metal.strip_prefix(prefix).expect(metal);
            let plain = |name: &str| name.replace('_', "").to_lowercase();
            assert_eq!(plain(suffix), plain(&spelled(&name)), "{name}: {metal}");
        }
    }

    #[test]
    fn every_authored_name_is_the_metal_enumerator_of_that_name() {
        let same = |name: &str| name.to_owned();
        named("MTLPixelFormat", same, |v: TextureFormat| v.metal().name());
        named(
            "MTLTextureType",
            |name| match name.strip_prefix('d') {
                Some(rest) => format!("{}d{}", &rest[..1], &rest[1..]),
                None => name.replace("buffer", "TextureBuffer"),
            },
            |v: TextureType| v.metal().name(),
        );
        named("MTLAttributeFormat", same, |v: AttributeFormat| {
            v.attribute_format().name()
        });
        named("MTLVertexFormat", same, |v: AttributeFormat| {
            v.vertex_format().name()
        });
        named(
            "MTLSamplerAddressMode",
            |name| name.replace("mirrored", "mirror"),
            |v: SamplerAddressMode| v.metal().name(),
        );
        named("MTLSamplerMinMagFilter", same, |v: SamplerFilter| {
            v.metal().name()
        });
        named("MTLSamplerMipFilter", same, |v: SamplerMipFilter| {
            v.metal().name()
        });
        named("MTLCompareFunction", same, |v: SamplerCompareFunction| {
            v.metal().name()
        });
    }

    /// A function constant's type is the `MTLDataType` of its scalar's Metal name and its lanes; a
    /// `double`, no lane and five lanes are none.
    #[test]
    fn function_constant_types_are_the_metal_data_types_of_their_names() {
        for (name, scalar) in authored::<ScalarType>() {
            let metal = match name.as_str() {
                "bool" => "Bool",
                "u8" => "UChar",
                "i8" => "Char",
                "u16" => "UShort",
                "i16" => "Short",
                "f16" => "Half",
                "u32" => "UInt",
                "i32" => "Int",
                "f32" => "Float",
                "u64" => "ULong",
                "i64" => "Long",
                _ => "",
            };
            let typed = |lanes| scalar.metal_data_type(lanes).map(metal::DataType::name);
            for (lanes, suffix) in [(1, ""), (2, "2"), (3, "3"), (4, "4")] {
                let expected = format!("MTLDataType{metal}{suffix}");
                let expected = (scalar != ScalarType::F64).then_some(expected.as_str());
                assert_eq!(typed(lanes), expected, "{name} of {lanes}");
            }
            assert_eq!((typed(0), typed(5)), (None, None), "{name}");
        }
    }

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
        assert_eq!(sampler.descriptor(), expected);
        sampler.lod_min_clamp = Some(crate::case::LodClamp(1.5));
        expected.lod_min_clamp = 1.5;
        assert_eq!(sampler.descriptor(), expected);
        sampler.lod_max_clamp = Some(crate::case::LodClamp(3.0));
        expected.lod_max_clamp = 3.0;
        assert_eq!(sampler.descriptor(), expected);
        sampler.bind_lod_clamps = Some([crate::case::LodClamp(0.5), crate::case::LodClamp(2.0)]);
        assert_eq!(sampler.descriptor(), expected);
    }
}
