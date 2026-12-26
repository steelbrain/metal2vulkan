//! Metal's values by the names the authored cases of `metal2vulkan-validation` spell them by.
//!
//! An authored case writes `MTLPixelFormatRGBA8Unorm_sRGB` as `rgba8_unorm_srgb`: the enumerant's
//! name past its enum's, case and underscores aside.

use metal2vulkan::metal::{
    AttributeFormat, BlendFactor, BlendOperation, CompareFunction, CullMode, DataType, PixelFormat,
    PrimitiveType, SamplerAddressMode, SamplerMinMagFilter, SamplerMipFilter, StencilOperation,
    TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding,
};

/// The value of `all` whose Metal name past `prefix` is `authored`.
fn spelled<T: Copy>(
    all: &[T],
    name: fn(T) -> &'static str,
    prefix: &str,
    authored: &str,
) -> Result<T, String> {
    let plain = |text: &str| text.replace('_', "").to_lowercase();
    let wanted = plain(authored);
    (all.iter().copied())
        .find(|value| (name(*value).strip_prefix(prefix)).is_some_and(|own| plain(own) == wanted))
        .ok_or_else(|| format!("no {prefix} is spelled {authored}"))
}

/// The `MTLPixelFormat` spelled `authored`.
pub fn pixel_format(authored: &str) -> Result<PixelFormat, String> {
    spelled(
        PixelFormat::ALL,
        PixelFormat::name,
        "MTLPixelFormat",
        authored,
    )
}

/// The `MTLSamplerAddressMode` spelled `authored`.
pub fn address_mode(authored: &str) -> Result<SamplerAddressMode, String> {
    spelled(
        SamplerAddressMode::ALL,
        SamplerAddressMode::name,
        "MTLSamplerAddressMode",
        authored,
    )
}

/// The `MTLSamplerMinMagFilter` spelled `authored`.
pub fn filter(authored: &str) -> Result<SamplerMinMagFilter, String> {
    spelled(
        SamplerMinMagFilter::ALL,
        SamplerMinMagFilter::name,
        "MTLSamplerMinMagFilter",
        authored,
    )
}

/// The `MTLSamplerMipFilter` spelled `authored`.
pub fn mip_filter(authored: &str) -> Result<SamplerMipFilter, String> {
    spelled(
        SamplerMipFilter::ALL,
        SamplerMipFilter::name,
        "MTLSamplerMipFilter",
        authored,
    )
}

/// The `MTLCompareFunction` spelled `authored`.
pub fn compare_function(authored: &str) -> Result<CompareFunction, String> {
    spelled(
        CompareFunction::ALL,
        CompareFunction::name,
        "MTLCompareFunction",
        authored,
    )
}

/// The `MTLDataType` spelled `authored`.
pub fn data_type(authored: &str) -> Result<DataType, String> {
    spelled(DataType::ALL, DataType::name, "MTLDataType", authored)
}

/// The `MTLAttributeFormat` spelled `authored`.
pub fn attribute_format(authored: &str) -> Result<AttributeFormat, String> {
    spelled(
        AttributeFormat::ALL,
        AttributeFormat::name,
        "MTLAttributeFormat",
        authored,
    )
}

/// The `MTLBlendFactor` spelled `authored`.
pub fn blend_factor(authored: &str) -> Result<BlendFactor, String> {
    spelled(
        BlendFactor::ALL,
        BlendFactor::name,
        "MTLBlendFactor",
        authored,
    )
}

/// The `MTLBlendOperation` spelled `authored`.
pub fn blend_operation(authored: &str) -> Result<BlendOperation, String> {
    spelled(
        BlendOperation::ALL,
        BlendOperation::name,
        "MTLBlendOperation",
        authored,
    )
}

/// The `MTLStencilOperation` spelled `authored`.
pub fn stencil_operation(authored: &str) -> Result<StencilOperation, String> {
    spelled(
        StencilOperation::ALL,
        StencilOperation::name,
        "MTLStencilOperation",
        authored,
    )
}

/// The `MTLWinding` spelled `authored`.
pub fn winding(authored: &str) -> Result<Winding, String> {
    spelled(Winding::ALL, Winding::name, "MTLWinding", authored)
}

/// The `MTLCullMode` spelled `authored`.
pub fn cull_mode(authored: &str) -> Result<CullMode, String> {
    spelled(CullMode::ALL, CullMode::name, "MTLCullMode", authored)
}

/// The `MTLPrimitiveType` spelled `authored`.
pub fn primitive_type(authored: &str) -> Result<PrimitiveType, String> {
    spelled(
        PrimitiveType::ALL,
        PrimitiveType::name,
        "MTLPrimitiveType",
        authored,
    )
}

/// The `MTLVertexFormat` spelled `authored`.
pub fn vertex_format(authored: &str) -> Result<VertexFormat, String> {
    spelled(
        VertexFormat::ALL,
        VertexFormat::name,
        "MTLVertexFormat",
        authored,
    )
}

/// The `MTLTessellationPartitionMode` spelled `authored`.
pub fn partition_mode(authored: &str) -> Result<TessellationPartitionMode, String> {
    spelled(
        TessellationPartitionMode::ALL,
        TessellationPartitionMode::name,
        "MTLTessellationPartitionMode",
        authored,
    )
}

/// The `MTLVertexStepFunction` spelled `authored`.
pub fn vertex_step(authored: &str) -> Result<VertexStepFunction, String> {
    spelled(
        VertexStepFunction::ALL,
        VertexStepFunction::name,
        "MTLVertexStepFunction",
        authored,
    )
}
