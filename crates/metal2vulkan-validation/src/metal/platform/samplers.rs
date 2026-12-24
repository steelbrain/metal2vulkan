//! Native sampler states of the descriptors both executors take
//! (`SamplerResource::descriptor`).

use crate::case::{ArgumentBufferSamplerResource, AuthoredCase};
use metal2vulkan::bind::SamplerDescriptor;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCompareFunction, MTLDevice, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState,
};

pub(super) type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

/// A case's sampler state, by the binding it is bound at, with the LOD clamps it is bound with
/// (`SamplerResource::bind_clamps`): `None` binds it through the stage's
/// `set*SamplerState:atIndex:`, `Some` through `set*SamplerState:lodMinClamp:lodMaxClamp:atIndex:`.
pub(super) type BoundSampler = (u32, Sampler, Option<(f32, f32)>);

/// The case's sampler states, each of its descriptor.
pub(super) fn make_samplers(
    device: &ProtocolObject<dyn MTLDevice>,
    case: &AuthoredCase,
) -> Result<Vec<BoundSampler>, String> {
    case.samplers
        .iter()
        .map(|resource| {
            let what = format!("sampler {}", resource.binding);
            let sampler = make_sampler(device, &resource.descriptor(), false, &what)?;
            Ok((resource.binding, sampler, resource.bind_clamps()))
        })
        .collect()
}

/// The sampler state of the argument-buffer sampler `resource`: its descriptor, made with
/// `supportArgumentBuffers` so an argument encoder can write its `gpuResourceID`.
pub(super) fn make_argument_buffer_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    resource: &ArgumentBufferSamplerResource,
) -> Result<Sampler, String> {
    let what = format!(
        "argument-buffer sampler {}+{}",
        resource.buffer_binding, resource.field_offset
    );
    make_sampler(device, &resource.descriptor(), true, &what)
}

/// The sampler state of `authored`, `what` of the case.
fn make_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    authored: &SamplerDescriptor,
    support_argument_buffers: bool,
    what: &str,
) -> Result<Sampler, String> {
    let address = |mode: metal2vulkan::metal::SamplerAddressMode| {
        MTLSamplerAddressMode(mode.as_raw() as usize)
    };
    let filter = |filter: metal2vulkan::metal::SamplerMinMagFilter| {
        MTLSamplerMinMagFilter(filter.as_raw() as usize)
    };
    let descriptor = MTLSamplerDescriptor::new();
    descriptor.setSAddressMode(address(authored.s_address_mode));
    descriptor.setTAddressMode(address(authored.t_address_mode));
    descriptor.setRAddressMode(address(authored.r_address_mode));
    descriptor.setMinFilter(filter(authored.min_filter));
    descriptor.setMagFilter(filter(authored.mag_filter));
    descriptor.setMipFilter(MTLSamplerMipFilter(authored.mip_filter.as_raw() as usize));
    descriptor.setNormalizedCoordinates(authored.normalized_coordinates);
    descriptor.setLodMinClamp(authored.lod_min_clamp);
    descriptor.setLodMaxClamp(authored.lod_max_clamp);
    descriptor.setCompareFunction(MTLCompareFunction(
        authored.compare_function.as_raw() as usize
    ));
    descriptor.setSupportArgumentBuffers(support_argument_buffers);
    device
        .newSamplerStateWithDescriptor(&descriptor)
        .ok_or_else(|| format!("create Metal {what}"))
}
