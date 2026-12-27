//! `LoweringInputs::storage_swizzles`: a `read_write` slot's reads apply the swizzle of the texture
//! bound there, which Vulkan gives a storage image no component mapping for, on every committed
//! profile and on each the identity domains derive, for `float`, `half` and `uint` texels; each
//! module validates. An `access::read` texture buffer's reads take theirs from a table
//! (`LoweringInputs::texel_swizzles`). A function compiled without the input, a slot only
//! written and a sampled image's slot compile as without it. What a kernel reads so is compared with Metal by the
//! conformance cases `swizzled-storage-*`, and on devices by the runtime's `swizzle` tests.

use super::engine_rgbx_storage::{assemble, read_kernel, write_kernel, Texel, SLOT};
use crate::library::FunctionArtifact;
use crate::lower::select::LowerInputs;
use crate::metal::{TextureSwizzle, TextureSwizzleChannels};
use crate::pipeline::testing::spirv_insts;
use crate::spirv::testing::committed_profiles;

/// The inputs under which slot 0's texture reads green, blue, alpha and 1.
fn swizzled() -> LowerInputs {
    let mut inputs = LowerInputs::new();
    let by = TextureSwizzleChannels {
        red: TextureSwizzle::Green,
        green: TextureSwizzle::Blue,
        blue: TextureSwizzle::Alpha,
        alpha: TextureSwizzle::One,
    };
    inputs.storage_swizzles.insert(SLOT, by);
    inputs
}

/// Whether module `words` shuffles a texel with the constants 0 and 1 as [`swizzled`] names them.
fn shuffles(words: &[u32]) -> bool {
    const SHUFFLE: u32 = crate::spv::Op::VectorShuffle as u32;
    spirv_insts(words)
        .into_iter()
        .any(|inst| inst[0] & 0xffff == SHUFFLE && inst.get(5..) == Some(&[1, 2, 3, 5]))
}

#[test]
fn a_read_write_read_applies_its_textures_swizzle() {
    let mut profiles: Vec<_> = committed_profiles()
        .expect("profiles")
        .into_iter()
        .collect();
    profiles.extend(super::engine_word_phases::identity_profiles());
    let mut ran = 0;
    for texel in [Texel::Float, Texel::Half, Texel::Uint] {
        let kernels = [
            ("read", read_kernel(texel, 0), true),
            ("read past the edge", read_kernel(texel, 4), true),
            ("write", write_kernel(texel, "write"), false),
            ("read_write write", write_kernel(texel, "read_write"), false),
        ];
        for (kernel, text, reads) in kernels {
            let bc = assemble(&text);
            for (stem, p) in &profiles {
                let what = format!("{texel:?} {kernel} on {stem}");
                let compiled = |inputs: &LowerInputs| {
                    crate::pipeline::testing::compile_with(&bc, "k", p, inputs)
                };
                // A profile that takes no such access without a format refuses it either way.
                let Ok(plain) = compiled(&LowerInputs::new()) else {
                    assert!(compiled(&swizzled()).is_err(), "{what}");
                    continue;
                };
                let a = compiled(&swizzled()).unwrap_or_else(|e| panic!("{what}: {e}"));
                crate::pipeline::testing::link_and_validate(&a, p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_ne!(a.key, plain.key, "{what}");
                assert!(!shuffles(&plain.module.words), "{what}");
                assert_eq!(shuffles(&a.module.words), reads, "{what}");
                if !reads {
                    assert_eq!(a.module.words, plain.module.words, "{what}");
                }
                ran += 1;
            }
        }
    }
    assert!(ran > 0);
}

/// Under `LoweringInputs::texel_swizzles` a read of a texture buffer looks up its entry of the
/// swizzle table (`PushField::TexelSwizzles`): `tbv_read_int`'s, `rt_buffer_ow`'s through a sampler
/// of an opaque white border, and `abt_frag_texel_buffer`'s through an argument buffer's handle, on
/// every committed profile, those that hold some format as words among them, where both the view's
/// arm and the words' do. `rt_half`, which reads a sampled image, compiles as without the input.
#[test]
fn a_texture_buffer_read_looks_up_its_swizzle() {
    use crate::pipeline::sym::PushField;
    use crate::pipeline::testing::engine_fixture;
    let through = engine_fixture("kernel_read_through");
    let kernels = [
        (engine_fixture("tbv_read_int"), "tbv_read_int", true),
        (through.clone(), "rt_buffer_ow", true),
        (
            engine_fixture("abt_descriptor_sets"),
            "abt_frag_texel_buffer",
            true,
        ),
        (through, "rt_half", false),
    ];
    let mut profiles: Vec<_> = committed_profiles()
        .expect("profiles")
        .into_iter()
        .collect();
    profiles.extend(super::engine_word_phases::identity_profiles());
    let mut inputs = LowerInputs::new();
    inputs.texel_swizzles = true;
    let mut ran = 0;
    for (bc, entry, buffer) in &kernels {
        for (stem, p) in &profiles {
            let what = format!("{entry} on {stem}");
            let compiled =
                |inputs: &LowerInputs| crate::pipeline::testing::compile_with(bc, entry, p, inputs);
            let Ok(plain) = compiled(&LowerInputs::new()) else {
                assert!(compiled(&inputs).is_err(), "{what}");
                continue;
            };
            let a = compiled(&inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            crate::pipeline::testing::link_and_validate(&a, p)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let table = |of: &FunctionArtifact| {
                (of.interface.push.fields.iter()).any(|f| f.field == PushField::TexelSwizzles)
            };
            assert!(!table(&plain), "{what}");
            assert_eq!(table(&a), *buffer, "{what}");
            if !buffer {
                assert_eq!(a.module.words, plain.module.words, "{what}");
            }
            ran += 1;
        }
    }
    assert!(ran > kernels.len());
}
