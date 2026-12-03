//! Texture buffers read through argument buffers: the owned fixture `abt_descriptor_sets`, in the
//! shape SPIRV-Cross writes for descriptor sets a Vulkan layer keeps in tier-2 argument buffers,
//! whose texel buffers are `texture_buffer` members. Such a member's handle is a set-1 element of
//! a texel-buffer heap class (`lower::texture`'s heap handles): its own view's, and, on a device
//! that holds some format's texture buffers as words, the `R32_UINT` view's (`lower::texture::words`).

use crate::device::{Device, VkFeature};
use crate::error::{Capability, Error, Feature, Needs};
use crate::library::FunctionArtifact;
use crate::pipeline::sym::{HandleClass, ImageDim, ResourceKind, SampledType};
use crate::pipeline::testing::{
    compile, description, engine_dir, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv::testing::committed_profiles;
use crate::vk;

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("abt_descriptor_sets.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    }
}

/// The heap arrays `a` declares: each class with its descriptor type.
fn heap(a: &FunctionArtifact) -> Vec<(HandleClass, vk::DescriptorType)> {
    (a.interface.descriptors.iter())
        .filter_map(|d| match d.slot.kind {
            ResourceKind::Heap(class) => Some((class, d.ty)),
            _ => None,
        })
        .collect()
}

/// The numeric types of `arrays` where each is a uniform texel-buffer array of a `Buffer` class.
fn texel_buffer_types(arrays: &[(HandleClass, vk::DescriptorType)]) -> Option<Vec<SampledType>> {
    (arrays.iter())
        .map(|a| match a {
            (HandleClass::Image(c), vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                if c.dim == ImageDim::Buffer =>
            {
                Some(c.sampled_type)
            }
            _ => None,
        })
        .collect()
}

/// The texel-buffer arrays a read of a `float` texture buffer member declares on `p`: its own
/// view's, and the words' where `p` holds some format as words.
fn read_types(p: &crate::device::profile::DeviceProfile) -> Vec<SampledType> {
    let words = crate::metal::format::texel_buffer_word_codes(p).any() != 0;
    let mut types = vec![SampledType::Float];
    types.extend(words.then_some(SampledType::Uint));
    types
}

/// `abt_frag_texel_buffer` reads a texture buffer member of its argument buffer. On every committed
/// profile with what a uniform texel-buffer heap array needs (`runtimeDescriptorArray`,
/// `descriptorBindingPartiallyBound`, `shaderUniformTexelBufferArrayNonUniformIndexing`,
/// `descriptorBindingUniformTexelBufferUpdateAfterBind`) it compiles to the set-1 uniform
/// texel-buffer arrays of the `Buffer` classes [`read_types`] names and passes L3; on one without,
/// it is refused naming what lacks, never as not implemented. A device described without the update-after-bind feature alone is
/// refused naming exactly it.
#[test]
fn a_texture_buffer_argument_is_a_texel_buffer_heap_class() {
    let Some(bc) = fixture() else {
        return;
    };
    let entry = "abt_frag_texel_buffer";
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let d = &p.fields().descriptors;
        let held = d.runtime_descriptor_array
            && d.partially_bound
            && d.non_uniform_uniform_texel_buffer
            && d.update_after_bind_uniform_texel_buffer;
        match compile(&bc, entry, &p) {
            Ok(a) => {
                assert!(held, "{stem}");
                let arrays = heap(&a);
                assert_eq!(
                    texel_buffer_types(&arrays),
                    Some(read_types(&p)),
                    "{stem}: {arrays:?}"
                );
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
                compiled += 1;
            }
            Err(Error::Unsupported(u)) => {
                assert!(!held, "{stem}: {u:?}");
                assert_eq!(u.feature, Feature::ArgumentBufferTextures, "{stem}");
                assert!(matches!(u.needs, Needs::AnyOf(_)), "{stem}: {u:?}");
            }
            Err(e) => panic!("{stem}: {e}"),
        }
    }
    assert!(
        compiled > 0,
        "no committed profile holds a texel-buffer heap"
    );

    let mut desc = description("nvidia-rtx50-linux").expect("description");
    desc.features
        .remove(&VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind);
    let device = Device::from_queries(desc).expect("device");
    match compile(&bc, entry, device.profile()) {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::ArgumentBufferTextures);
            assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind
                )]])
            );
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// `runtime-floor`'s recommendation holds the texel-buffer update-after-bind features it reports:
/// it names no `robustBufferAccess`, beside which `runtime-floor` may not enable them
/// (VUID-VkDeviceCreateInfo-robustBufferAccess-10247). A device made from that recommendation
/// compiles a texture buffer member.
#[test]
fn a_device_made_from_the_recommendation_compiles_texture_buffers() {
    let Some(bc) = fixture() else {
        return;
    };
    let entry = "abt_frag_texel_buffer";
    let desc = description("runtime-floor").expect("description");
    let rec = desc.recommended_enables();
    for f in [
        VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind,
        VkFeature::DescriptorBindingStorageTexelBufferUpdateAfterBind,
    ] {
        assert!(rec.features.contains(&f), "{f:?}");
    }
    let enabled = desc.with_enabled(&rec).expect("enabled");
    let device = Device::from_queries(enabled).expect("device");
    let a = compile(&bc, entry, device.profile()).expect("a texture buffer member");
    assert_eq!(
        texel_buffer_types(&heap(&a)),
        Some(read_types(device.profile())),
        "{:?}",
        heap(&a)
    );
}
