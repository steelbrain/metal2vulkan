//! `LoweringInputs::storage_swizzles`: a `read_write` slot's reads apply the swizzle of the texture
//! bound there, which Vulkan gives a storage image no component mapping for, on every committed
//! profile and on each the identity domains derive, for `float`, `half` and `uint` texels; each
//! module validates. A function compiled without the input, a slot only written and a slot of
//! another access compile as without it. What a kernel reads so is compared with Metal by the
//! conformance cases `swizzled-storage-*`, and on devices by the runtime's `swizzle` tests.

use super::engine_rgbx_storage::{assemble, read_kernel, write_kernel, Texel, SLOT};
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
