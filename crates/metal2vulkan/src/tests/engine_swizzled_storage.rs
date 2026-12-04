//! Swizzled textures at storage slots: plain Metal applies the bound texture's swizzle to the texels
//! a function reads through a storage binding of a swizzled view and undoes it on those it writes
//! (an M4 under macOS 27.0.1; misuse, which Metal's validation stops: the view's usage is stripped
//! of `ShaderWrite`). Under a slot's `swizzled_storage` variant a function that reads or writes
//! texels there reads that swizzle, which the identity domains refuse
//! (`IdentityCause::TextureState`).
//!
//! - The reference rules reproduce the probes' answers ([`the_rules_are_the_probes_answers`]): a
//!   read of each swizzle in [`swizzles`] is the texel swizzled, and a write stores channel `c`
//!   from the first lane whose source is `c`, else lane `c`.
//! - An atomic ignores the swizzle.
//! - A `ulong` read under the variant is refused (`NotImplemented(TextureSwizzle)`).
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceDescription};
use crate::error::{Error, Feature};
use crate::lower::select::LowerInputs;
use crate::metal::{TextureSwizzle as S, TextureSwizzleChannels as C};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::lower_inputs::{StorageImageChoice, StorageImageClass};
use crate::pipeline::sym::Stage;
use crate::pipeline::sym::{SlotClass, SlotRef};
use crate::pipeline::testing::{engine_dir, llvm_assemble, typed_module_with, AssembleError};
use crate::vk;

const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// The swizzles: permutations, `Zero` and `One` sources, repeated sources and the identity, the
/// probes' among them.
fn swizzles() -> Vec<C> {
    let c = |s: &str| {
        let v: Vec<S> = s
            .chars()
            .map(|ch| match ch {
                'R' => S::Red,
                'G' => S::Green,
                'B' => S::Blue,
                'A' => S::Alpha,
                '0' => S::Zero,
                _ => S::One,
            })
            .collect();
        C::new(v[0], v[1], v[2], v[3])
    };
    [
        "RGBA", "GBAR", "BGRA", "ABGR", "GRBA", "RRRR", "R01A", "0000", "1111", "RGB1", "RGBR",
        "0GBA", "GR01", "0R01", "1RG0", "ARGB",
    ]
    .into_iter()
    .map(c)
    .collect()
}

// ---- The reference ----------------------------------------------------------------------------

/// The swizzle's four sources, red's first.
fn sources(s: C) -> [S; 4] {
    [s.red, s.green, s.blue, s.alpha]
}

/// Metal's read of texel `t` (its channels) through swizzle `s`: each lane the source its
/// channel names, `one` for `One`.
fn read_rule(s: C, t: [u32; 4], one: u32) -> [u32; 4] {
    sources(s).map(|source| match source {
        S::Zero => 0,
        S::One => one,
        S::Red => t[0],
        S::Green => t[1],
        S::Blue => t[2],
        _ => t[3],
    })
}

/// The channels Metal stores for a write of `v` through swizzle `s`: channel `c` takes the lane
/// of the first source that is `c`, else lane `c`.
fn write_rule(s: C, v: [u32; 4]) -> [u32; 4] {
    let channel = [S::Red, S::Green, S::Blue, S::Alpha];
    let from = sources(s);
    std::array::from_fn(|c| match from.iter().position(|&f| f == channel[c]) {
        Some(i) => v[i],
        None => v[c],
    })
}

/// The probes' answers (for reads and writes of `RGBA8Unorm`, `RG8Unorm`, `R32Float` and `R32Uint`
/// views, for reads outside the texture), which the rules reproduce: a write of `(10, 20, 30, 40)`
/// and a read of the texel `(10, 20, 30, 40)` in bytes; `RG8Unorm`'s two channels; `R32Uint`'s
/// texel `(1000, 0, 0, 1)` and its zero texel `(0, 0, 0, 1)`.
#[test]
fn the_rules_are_the_probes_answers() {
    let by = |name: &str| {
        swizzles()
            .into_iter()
            .zip([
                "RGBA", "GBAR", "BGRA", "ABGR", "GRBA", "RRRR", "R01A", "0000", "1111", "RGB1",
                "RGBR", "0GBA", "GR01", "0R01", "1RG0", "ARGB",
            ])
            .find_map(|(s, n)| (n == name).then_some(s))
            .expect("swizzle")
    };
    let t = [10, 20, 30, 40];
    for (name, read, written) in [
        ("GBAR", [20, 30, 40, 10], [40, 10, 20, 30]),
        ("BGRA", [30, 20, 10, 40], [30, 20, 10, 40]),
        ("ABGR", [40, 30, 20, 10], [40, 30, 20, 10]),
        ("GRBA", [20, 10, 30, 40], [20, 10, 30, 40]),
        ("RRRR", [10, 10, 10, 10], [10, 20, 30, 40]),
        ("R01A", [10, 0, 255, 40], [10, 20, 30, 40]),
        ("0000", [0, 0, 0, 0], [10, 20, 30, 40]),
        ("1111", [255, 255, 255, 255], [10, 20, 30, 40]),
        ("RGB1", [10, 20, 30, 255], [10, 20, 30, 40]),
        ("RGBR", [10, 20, 30, 10], [10, 20, 30, 40]),
        ("0GBA", [0, 20, 30, 40], [10, 20, 30, 40]),
    ] {
        assert_eq!(read_rule(by(name), t, 255), read, "{name} read");
        assert_eq!(write_rule(by(name), t), written, "{name} write");
    }
    // `RG8Unorm`: the texel `(10, 20, 0, 255)`; a write stores red and green.
    let rg = [10, 20, 0, 255];
    for (name, read, written) in [
        ("GR01", [20, 10, 0, 255], [20, 10]),
        ("RRRR", [10, 10, 10, 10], [10, 20]),
        ("0R01", [0, 10, 0, 255], [20, 20]),
    ] {
        assert_eq!(read_rule(by(name), rg, 255), read, "RG8 {name} read");
        assert_eq!(write_rule(by(name), t)[..2], written, "RG8 {name} write");
    }
    // `R32Uint`: probe 1's reads and writes of `(11, 22, 33, 44)`, probe 9's zero texel.
    let r = [1000, 0, 0, 1];
    assert_eq!(read_rule(by("GRBA"), r, 1), [0, 1000, 0, 1]);
    assert_eq!(read_rule(by("ARGB"), r, 1), [1, 1000, 0, 0]);
    assert_eq!(read_rule(by("1RG0"), r, 1), [1, 1000, 0, 0]);
    assert_eq!(read_rule(by("1RG0"), [0, 0, 0, 1], 1), [1, 0, 0, 0]);
    assert_eq!(read_rule(by("ARGB"), [0, 0, 0, 1], 1), [1, 0, 0, 0]);
    for (name, red) in [("RRRR", 11), ("GRBA", 22), ("ARGB", 22)] {
        assert_eq!(
            write_rule(by(name), [11, 22, 33, 44])[0],
            red,
            "R32Uint {name}"
        );
    }
}

// ---- The kernels ------------------------------------------------------------------------------

// ---- The interpreter --------------------------------------------------------------------------

/// Every committed profile, and `moltenvk-m3` and `lavapipe` without robustness, whose shader
/// checks its reads and guards its writes.
fn profiles() -> Vec<(String, DeviceProfile)> {
    let mut out = crate::spirv::testing::committed_profiles().expect("profiles");
    let all = [VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2];
    for stem in ["moltenvk-m3", "lavapipe"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../metal2vulkan-validation/profiles")
            .join(format!("{stem}.json"));
        let text = std::fs::read_to_string(path).expect("profile");
        let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
        for f in &all {
            desc.features.remove(f);
        }
        let p = Device::from_queries(desc)
            .expect("device")
            .profile()
            .clone();
        out.push((format!("{stem} unrobust"), p));
    }
    out
}

/// An atomic ignores the swizzle (`atomic_fetch_add` through a swizzled
/// `R32Uint` view adds to red and returns the texel unswizzled): `rrp_sw_atomic_u` under the
/// variant states no `TextureSwizzle` and compiles to the same words as without it (the
/// interpreter does not model image atomics).
#[test]
fn an_atomic_ignores_the_bound_swizzle() {
    let bc = match llvm_assemble(&engine_dir().join("rrp_swizzled_storage.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("rrp_swizzled_storage: {why}"),
    };
    let atomic = StorageImageChoice::new(vk::Format::R32_UINT, StorageImageClass::Identity);
    let mut ran = 0;
    for (stem, p) in profiles() {
        let mut plain = LowerInputs::new();
        plain.storage_images.insert(SLOT, atomic);
        let mut swizzled = plain.clone();
        swizzled.swizzled_storage.insert(SLOT);
        let entry = "rrp_sw_atomic_u";
        let (Ok(a), Ok(b)) = (
            crate::pipeline::testing::compile_with(&bc, entry, &p, &plain),
            crate::pipeline::testing::compile_with(&bc, entry, &p, &swizzled),
        ) else {
            // A profile without the format's atomics refuses both alike.
            continue;
        };
        let (plan, _) =
            typed_module_with(&bc, entry, &p, &swizzled).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            !plan
                .facts
                .contains(&RuntimeFact::TextureSwizzle { slot: SLOT }),
            "{stem}"
        );
        assert_eq!(a.module.words, b.module.words, "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// A `ulong` read of a slot under the variant is refused `NotImplemented(TextureSwizzle)`:
/// Metal's swizzled `ulong` texel is not measured.
#[test]
fn a_ulong_read_under_the_variant_is_refused() {
    let bc = match llvm_assemble(&engine_dir().join("unk_ulong_rw.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("unk_ulong_rw: {why}"),
    };
    let two_d = SlotRef { index: 2, ..SLOT };
    let mut refused = 0;
    for (stem, p) in profiles() {
        if typed_module_with(&bc, "unk_ulong_rw", &p, &LowerInputs::new()).is_err() {
            continue;
        }
        let mut i = LowerInputs::new();
        i.swizzled_storage.insert(two_d);
        match typed_module_with(&bc, "unk_ulong_rw", &p, &i) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::TextureSwizzle, "{stem}");
                refused += 1;
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
    assert!(refused > 0);
}

// ---- The binder -------------------------------------------------------------------------------
