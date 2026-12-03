//! Bicubic samples of an extended-range texture are Metal's within the device's arithmetic.
//!
//! On the CPU interpreter, on the lavapipe and MoltenVK-on-M3 profiles, each sample of the
//! extended-range bicubic table (`metal2vulkan_devtools::xr_bicubic`: an Apple M3 Max on macOS
//! 26.7, through the owned fixture `xr_bicubic`) is Metal's lanes within the device's arithmetic
//! (`PrecisionNote::BicubicFilterArithmetic`), through the same kernel: constexpr bicubic samplers
//! under every address mode and both opaque borders, with pixel coordinates and with a constant
//! offset, and a runtime sampler whose filters are `Cubic` (`LoweringInputs::cubic_samplers`), with
//! `float` and `half` results. The footprint, the addressing, the weights' polynomial, the small
//! level's linear filter and the format's clamp are Metal's; the sum is the device's `f32`
//! multiply and add of the decoded taps under the weights computed from the fraction, where Metal
//! sums fixed-point weights exactly onto the lane's grid, and a `half` result is the device's
//! narrowing. Each compile is validated. What no case measured
//! is refused, `NotImplemented(SamplerBicubicFilter)`: a padded or bfloat form's bicubic sample, a
//! swizzled texture's, and a gather through a bicubic sampler.

use super::samples::{sample_kernel, words, Through};
use super::*;
use crate::error::Unsupported;
use crate::pipeline::testing::engine_dir;

/// A padded or bfloat form's bicubic sample, a swizzled texture's, and a gather through a bicubic
/// sampler are refused, `NotImplemented(SamplerBicubicFilter)`, but a two-plane form's gather, which
/// is refused under any sampler, `NotImplemented(Format)`; each compiles without the slot's
/// variant.
#[test]
fn unmeasured_bicubic_samples_are_refused() {
    let fixture = match llvm_assemble(&engine_dir().join("xr_bicubic.ll")) {
        Ok(bc) => bc,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected xr_bicubic: {why}"),
    };
    // Bicubic minification and magnification, clamp to edge.
    let cubic_edge = words(false, 1, false, 0) | 2 << 9 | 2 << 11;
    let Some(gather) = assemble(
        "bicubic gather",
        &sample_kernel(Through::Constexpr(cubic_edge), false, (0, 0), true),
    ) else {
        return;
    };
    let unmeasured = [
        ExtendedRange::R10X6,
        ExtendedRange::R10X6Srgb,
        ExtendedRange::Rg10X12,
        ExtendedRange::Rg10X12Srgb,
        ExtendedRange::R16Bfloat,
        ExtendedRange::Rg16Bfloat,
        ExtendedRange::Rgba16Bfloat,
    ];
    let mut cases = Vec::new();
    for form in unmeasured {
        cases.push((format!("{form:?}"), &fixture, "xrb_edge", form, false));
    }
    for form in FORMS {
        cases.push((
            format!("{form:?} swizzled"),
            &fixture,
            "xrb_edge",
            form,
            true,
        ));
        cases.push((format!("{form:?} gather"), &gather, "k", form, false));
    }
    for (stem, p) in profiles() {
        for (what, bc, entry, form, swizzled) in &cases {
            let feature = match (*entry, form) {
                ("k", ExtendedRange::Planes { .. }) => Feature::Format,
                _ => Feature::SamplerBicubicFilter,
            };
            let want = Unsupported::not_implemented(feature);
            let mut inputs = LowerInputs::new();
            inputs.extended_range.insert(SOURCE, *form);
            if *swizzled {
                inputs.swizzled_storage.insert(SOURCE);
            }
            match typed_module_with(bc, entry, &p, &inputs) {
                Err(crate::error::Error::Unsupported(u)) => assert_eq!(
                    (&u.feature, &u.needs),
                    (&want.feature, &want.needs),
                    "{what} on {stem}"
                ),
                other => panic!("{what} on {stem}: {:?}", other.map(|_| ())),
            }
            typed_module_with(bc, entry, &p, &LowerInputs::new())
                .unwrap_or_else(|e| panic!("{what} on {stem} without the variant: {e}"));
        }
    }
}
