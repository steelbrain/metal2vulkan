//! A kernel that accesses one texture it writes more than once loads the texture's storage image
//! once (`spirv::share`), whether the texture is an argument or an argument buffer's.
//!
//! - `spse_write_probes` returns from a fold of its threads outside the grid, writes `w` under
//!   `kind == 0`, and reads the texel after it with its residency. With a load at each access,
//!   Intel's Windows driver (101.2140, UHD Graphics 630) compiles the second access's format query
//!   with a descriptor taken from a lane that may not run, and the kernel hangs that GPU.
//! - `argument_buffer_sample` asks a `constant` argument buffer's texture its width and its height
//!   and writes a texel of it.
//! - `ubh_typed_storage` reads, writes, fences and reads again a `device` argument buffer's texture,
//!   whose resource ID Metal's compiler reads again after the write, and writes a second texture.

use super::engine_word_phases::bound_identity_profiles;
use crate::pipeline::testing::{compile_kept, fixtures_dir, link_and_validate, llvm_assemble};
use crate::spirv::ir::{ImageUsage, Inst, Type, TypedModule};

/// How many loads of a storage image `m` holds.
fn storage_image_loads(m: &TypedModule) -> usize {
    let nodes = m.blocks().iter().flat_map(|b| &b.insts);
    let storage =
        |ty| matches!(m.types().get(ty), Ok(Type::Image(i)) if i.usage == ImageUsage::Storage);
    nodes
        .filter(|n| matches!(n.inst, Inst::Load { .. }))
        .filter_map(|n| m.values().get(n.result?.index()))
        .filter(|def| storage(def.ty))
        .count()
}

/// Entry `entry` of the public fixture `path` loads `images` storage images, each once, on every
/// profile of the identity domains that reads its textures without a format.
fn loads(path: &str, entry: &str, images: usize) {
    let mut profiles = bound_identity_profiles();
    profiles.retain(|(_, p)| p.fields().images.storage_read_without_format);
    assert!(
        !profiles.is_empty(),
        "no profile that reads without a format"
    );
    let bitcode = llvm_assemble(&fixtures_dir().join(format!("{path}.ll")));
    for (stem, p) in &profiles {
        let (artifact, _, module) = compile_kept(&bitcode, entry, p)
            .unwrap_or_else(|error| panic!("{entry}, {stem}: {error:?}"));
        link_and_validate(&artifact, p).unwrap_or_else(|error| panic!("{entry}, {stem}: {error}"));
        assert_eq!(storage_image_loads(&module), images, "{entry}, {stem}");
    }
}

#[test]
fn a_bound_texture_accessed_in_a_branch_and_after_it_is_loaded_once() {
    loads("engine/spse_write_probes", "spse_write_probes", 1);
}

#[test]
fn an_argument_buffers_texture_accessed_three_times_is_loaded_once() {
    loads("engine/handles", "argument_buffer_sample", 1);
}

#[test]
fn a_texture_whose_resource_id_is_read_again_from_unwritten_memory_is_loaded_once() {
    loads("engine/ubh_typed_handles", "ubh_typed_storage", 2);
}
