//! The mip filters of an extended-range slot texture under the one form.
//!
//! Development's resident-table tests built the linear mip filter of the `BGR10_XR` and
//! `BGRA10_XR` forms, the padded forms (blending two levels) and the bfloat forms (reading the
//! nearest one's level), measured by the conformance crate's probe `extended_linear_mip_blends`.
//! The one form, as development's default policy (the runtime's) did, holds no identity array
//! class for a slot bound in an extended-range format (`lower::texture::identity_class`), so such
//! a sample is refused with its texture argument, `IdentityCause::TextureState`, 2D and 3D, and the
//! runtime makes no texture of these formats (`Gap::TextureFormat`).

use super::samples::{sample_kernel, words, Through};
use super::*;
use crate::error::{Cause, Error, IdentityCause, Unsupported};
use crate::metal::SamplerMipFilter;

/// The AIR state words of a constexpr sampler clamping to the edge, linear minification and
/// magnification where `linear`, else nearest, with mip filter `mip`.
fn constexpr_words(linear: bool, mip: SamplerMipFilter) -> u64 {
    words(linear, 1, false, 0) | u64::from(mip.as_raw()) << 13
}

/// Each measured form's sample through a constexpr sampler of a nearest and a linear mip filter,
/// under a nearest and a linear filter, `float` and `half`: refused on every profile, naming the
/// texture argument (`IdentityCause::TextureState`).
#[test]
fn an_extended_range_slot_textures_mip_filters_are_refused_with_its_slot() {
    let forms = [
        ExtendedRange::Bgr10 { srgb: false },
        ExtendedRange::Bgr10 { srgb: true },
        ExtendedRange::Bgra10 { srgb: false },
        ExtendedRange::Bgra10 { srgb: true },
        ExtendedRange::R10X6,
        ExtendedRange::Rg10X12,
        ExtendedRange::R10X6Srgb,
        ExtendedRange::Rg10X12Srgb,
        ExtendedRange::R16Bfloat,
        ExtendedRange::Rg16Bfloat,
        ExtendedRange::Rgba16Bfloat,
    ];
    let mut refused = 0;
    for mip in [SamplerMipFilter::Nearest, SamplerMipFilter::Linear] {
        for linear in [false, true] {
            for half in [false, true] {
                let through = Through::Constexpr(constexpr_words(linear, mip));
                let Some(bc) = assemble("mip", &sample_kernel(through, half, (0, 0), false)) else {
                    return;
                };
                for (stem, p) in profiles() {
                    for form in forms {
                        let what =
                            format!("{mip:?} linear {linear} half {half} {form:?} on {stem}");
                        let mut inputs = LowerInputs::new();
                        inputs.extended_range.insert(SOURCE, form);
                        let r = compile_bitcode(
                            &bc,
                            EntryRef::Name("k"),
                            &FunctionConstantValues::defaults(),
                            &p,
                            &inputs,
                            &mut meter(),
                            SPIRV_WORDS,
                        );
                        match r {
                            Err(Error::Unsupported(u)) => assert_eq!(
                                u.cause,
                                Some(Cause::Identity(IdentityCause::TextureState)),
                                "{what}: {u}"
                            ),
                            Err(e) => panic!("{what}: {e}"),
                            Ok(_) => panic!("{what}: compiled"),
                        }
                        refused += 1;
                    }
                }
            }
        }
    }
    assert_eq!(refused, 2 * 2 * 2 * 3 * forms.len());
}

/// [`sample_kernel`]'s nearest or linear sample through `through`, of `texture3d<float, sample>`
/// slot 0 at the buffer's `(u, v)` and depth 0.
fn volume_kernel(through: Through) -> String {
    let at = "%uv = load <2 x float>, ptr addrspace(1) %p, align 8\n";
    sample_kernel(through, false, (0, 0), false)
        .replace(
            at,
            &format!(
                "{at}  %uvw = shufflevector <2 x float> %uv, <2 x float> zeroinitializer, \
                 <3 x i32> <i32 0, i32 1, i32 2>\n"
            ),
        )
        .replace("sample_texture_2d.", "sample_texture_3d.")
        .replace(
            "<2 x float> %uv, i1 true, <2 x i32> <i32 0, i32 0>",
            "<3 x float> %uvw, i1 true, <3 x i32> zeroinitializer",
        )
        .replace("<2 x float>, i1, <2 x i32>", "<3 x float>, i1, <3 x i32>")
        .replace("texture2d<", "texture3d<")
}

/// The 3D forms development's resident-table tests sampled (`BGRA10_XR` and `BGR10_XR_sRGB`, five
/// levels on Metal) through a constexpr sampler of a nearest and a linear mip filter: refused on
/// every profile, naming the texture argument (`IdentityCause::TextureState`). A padded form's 3D
/// sample, not measured, stays the lowering's refusal, `NotImplemented(Format)`.
#[test]
fn an_extended_range_volumes_mip_filters_are_refused_with_its_slot() {
    let forms = [
        ExtendedRange::Bgra10 { srgb: false },
        ExtendedRange::Bgr10 { srgb: true },
        ExtendedRange::R10X6,
    ];
    let mut refused = 0;
    for mip in [SamplerMipFilter::Nearest, SamplerMipFilter::Linear] {
        let through = Through::Constexpr(constexpr_words(false, mip));
        let Some(bc) = assemble("volume mip", &volume_kernel(through)) else {
            return;
        };
        for (stem, p) in profiles() {
            for form in forms {
                let what = format!("{mip:?} {form:?} 3D on {stem}");
                let mut inputs = LowerInputs::new();
                inputs.extended_range.insert(SOURCE, form);
                let r = compile_bitcode(
                    &bc,
                    EntryRef::Name("k"),
                    &FunctionConstantValues::defaults(),
                    &p,
                    &inputs,
                    &mut meter(),
                    SPIRV_WORDS,
                );
                let Err(Error::Unsupported(u)) = r else {
                    panic!("{what}: {:?}", r.map(|_| ()));
                };
                match form {
                    ExtendedRange::R10X6 => {
                        let want = Unsupported::not_implemented(Feature::Format);
                        assert_eq!((u.feature, u.needs), (want.feature, want.needs), "{what}");
                    }
                    _ => assert_eq!(
                        u.cause,
                        Some(Cause::Identity(IdentityCause::TextureState)),
                        "{what}: {u}"
                    ),
                }
                refused += 1;
            }
        }
    }
    assert_eq!(refused, 2 * 3 * forms.len());
}
