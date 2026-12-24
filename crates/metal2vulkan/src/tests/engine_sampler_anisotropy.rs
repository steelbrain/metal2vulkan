//! A device without `samplerAnisotropy` filters nothing anisotropically, so a sampler of
//! `maxAnisotropy` above 1 is refused there by name (`Feature::SamplerAnisotropy`, needing the
//! feature): a constexpr sampler where the function that samples through it is compiled, a runtime
//! sampler where it is made for a slot (`metal::sampler::vk_sampler`, the consumer's check). A
//! runtime slot's sample compiles as the plain sample, which is Metal's for every sampler the slot
//! can then be bound with. Never an internal error.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::air::abi::{Filter, MipFilter};
use crate::bind::state::SamplerDescriptor;
use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::error::{Capability, Error, Feature, Needs};
use crate::metal::sampler::{vk_sampler, SamplerUse};
use crate::metal::SamplerMinMagFilter;
use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble, AssembleError};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// A public fixture's constexpr sampler words (bit 63 clear), the base of the states below.
const BASE_WORDS: u64 = 34901797601036873;

/// The constexpr sampler words of linear filters, a linear mip filter and `maxAnisotropy` `aniso`.
fn words(aniso: u32) -> u64 {
    let mut s = crate::lower::sampler::state_of([BASE_WORDS, 0]).expect("state");
    s.min_filter = Filter::Linear;
    s.mag_filter = Filter::Linear;
    s.mip_filter = MipFilter::Linear;
    s.max_anisotropy = aniso;
    crate::lower::sampler::state_words(&s)[0]
}

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-anisotropy-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{body}"),
    }
}

/// A fragment function sampling `texture2d<float>` slot 0 at its position over 16 at its
/// implicit level, through `sampler`: `@__air_sampler_state` (a constexpr sampler, whose words
/// `globals` declares) or `%s` (`[[sampler(0)]]`, which `extra` adds to the arguments).
fn fragment(sampler: &str, globals: &str, extra: (&str, &str)) -> String {
    let (arg, meta) = extra;
    format!(
        r#"{globals}
define <4 x float> @k(<4 x float> %pos, ptr addrspace(1) %t{arg}) {{
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %uv = fmul <2 x float> %xy, <float 6.250000e-02, float 6.250000e-02>
  %r = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {sampler}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, float 0.000000e+00, i32 0)
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  ret <4 x float> %v
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.fragment = !{{!0}}
!0 = !{{ptr @k, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
{meta}
"#
    )
}

fn constexpr_fragment(aniso: u32) -> String {
    let w = words(aniso);
    fragment(
        "@__air_sampler_state",
        &format!(
            "@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {w}, i64 0], align 8\n"
        ),
        (
            "",
            "!air.sampler_states = !{!6}\n!3 = !{!4, !5}\n!6 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}",
        ),
    )
}

fn slot_fragment() -> String {
    fragment(
        "%s",
        "",
        (
            ", ptr addrspace(2) %s",
            "!3 = !{!4, !5, !6}\n!6 = !{i32 2, !\"air.sampler\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"sampler\", !\"air.arg_name\", !\"s\"}",
        ),
    )
}

/// Committed profile `stem` without `samplerAnisotropy`.
fn isotropic(stem: &str) -> DeviceProfile {
    let mut desc = crate::pipeline::testing::description(stem).expect(stem);
    desc.features.remove(&VkFeature::SamplerAnisotropy);
    Device::from_queries(desc).expect(stem).profile().clone()
}

/// The refusal of an anisotropic sampler on a device without `samplerAnisotropy`.
fn refused(r: Result<impl std::fmt::Debug, Error>, what: &str) {
    match r {
        Err(Error::Unsupported(u)) => assert_eq!(
            (u.feature, u.needs),
            (
                Feature::SamplerAnisotropy,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::SamplerAnisotropy
                )]])
            ),
            "{what}"
        ),
        other => panic!("{what}: expected the SamplerAnisotropy refusal, got {other:?}"),
    }
}

/// On a device without `samplerAnisotropy`: a fragment function sampling at its implicit level
/// through a constexpr sampler of `maxAnisotropy` 2, 8 or 16 is refused at compile, one through an
/// isotropic constexpr sampler or a runtime slot compiles and links, and the runtime sampler of
/// `maxAnisotropy` above 1 is refused where it is made, for a float and a depth comparison use; an
/// integer texture's use, which filters nothing, is made.
#[test]
fn a_device_without_sampler_anisotropy_refuses_an_anisotropic_sampler() {
    let mut checked = 0;
    for stem in ["lavapipe", "moltenvk-m3", "nvidia-rtx50-linux"] {
        let p = isotropic(stem);
        for aniso in [2, 8, 16] {
            let what = format!("{stem} constexpr maxAnisotropy {aniso}");
            let Some(bc) = assemble(&what, &constexpr_fragment(aniso)) else {
                return;
            };
            refused(compile(&bc, "k", &p).map(|_| ()), &what);
        }
        for (what, text) in [
            ("isotropic constexpr", constexpr_fragment(1)),
            ("runtime slot", slot_fragment()),
        ] {
            let what = format!("{stem} {what}");
            let Some(bc) = assemble(&what, &text) else {
                return;
            };
            let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
        let desc = SamplerDescriptor {
            min_filter: SamplerMinMagFilter::Linear,
            mag_filter: SamplerMinMagFilter::Linear,
            max_anisotropy: 8,
            ..SamplerDescriptor::new()
        };
        for use_ in [SamplerUse::new(false, false), SamplerUse::new(true, false)] {
            refused(
                vk_sampler(&desc, use_, &p).map(|_| ()),
                &format!("{stem} runtime sampler {use_:?}"),
            );
        }
        let integer = vk_sampler(&desc, SamplerUse::new(false, true), &p)
            .unwrap_or_else(|e| panic!("{stem} integer use: {e}"));
        assert_eq!(integer.max_anisotropy, None, "{stem} integer use");
        checked += 1;
    }
    assert_eq!(checked, 3);
}
