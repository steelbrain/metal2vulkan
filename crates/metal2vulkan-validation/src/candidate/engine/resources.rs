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

use crate::literal::{LiteralTexture, LiteralTextureArray};
use std::collections::{BTreeMap, BTreeSet};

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
