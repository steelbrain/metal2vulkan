//! Pull-model interpolation: an `interpolate_at_center`, `_centroid`, `_sample` or `_offset` call
//! of an `interpolant` fragment input, read from the interpolant's variable, which
//! `lower::stage_io` plans (`stage_io::plan`'s `interpolant`), where the call says
//! (`stage_io::interpolate`).
//!
//! Metal's answers, measured on the Apple M3 Max under macOS 27.0.1 (the conformance probe
//! `pull_model_interpolation.m` over the owned fixture `pull_model_interpolants`):
//!
//! - `interpolate_at_offset` reads at the offset from the pixel's upper-left corner, `(0.5, 0.5)`
//!   its center, as given: no range (an offset of `1e9` extrapolates to `1e9`) and no grid (every
//!   step of a 1/512-pixel sweep is a step; 0.999 reads at 0.999); a NaN or infinite offset reads
//!   NaN. Vulkan's `InterpolateAtOffset` reads from the pixel's center, within the device's
//!   `[minInterpolationOffset, maxInterpolationOffset]` and on its `subPixelInterpolationOffsetBits`
//!   grid: the offset is moved by the device's origin (a half; 7/16 on MoltenVK, whose SPIRV-Cross
//!   adds 7/16 before Metal reads it) and clamped to that range, which Vulkan requires, and the
//!   rest is the device's (`PrecisionNote::DeviceInterpolationOffset`).
//! - `interpolate_at_sample(i)` reads sample `i mod n` of a pipeline of `n` samples, every index
//!   (`stage_io::InterpolantAt::Sample`); the positions are Vulkan's standard ones.
//! - A perspective interpolant's read at a sample or an offset is the device's own interpolation,
//!   which the plan records on every device (`PrecisionNote::ExtrapolatedInterpolation`,
//!   `stage_io::plan`): RADV answers the value at the pixel center extrapolated along the quad's
//!   coarse derivatives, a first-order answer. A no-perspective one's is exact there.
//! - `interpolate_at_centroid` reads the pixel's center where the primitive covers the whole pixel,
//!   else the location of its lowest covered sample. Vulkan's centroid is a location in the pixel
//!   and the primitive the device chooses: in a multisampled pipeline the compile layer notes
//!   `PrecisionNote::MultisamplePosition` for it, as for a centroid varying.
//! - A read at a sample or an offset where some of the quad's invocations may have left the
//!   control flow (past the function's first block, or after a `discard_fragment` in it) is made
//!   where every invocation of the quad runs, the function's first block before any instruction
//!   of the body, at the same operand: a device's `InterpolateAtSample` and `InterpolateAtOffset`
//!   may read the quad's other invocations, and RADV's are not the input's where some have left
//!   (`Feature::DivergentInterpolation`). A constant sample or offset is read there and its value
//!   held (`FragmentStrategy::Hoisted`); at a run-time sample index the interpolant is read there
//!   at every sample of the pipeline into an array, whose element `index & (n - 1)` the site takes
//!   (`FragmentStrategy::AtEverySample`). Every invocation pays those reads, whether or not it
//!   reaches the site: one read a site at a constant operand, one a sample of the pipeline at a
//!   run-time index. The whole body of a function that loops over its covered samples
//!   (`super::coverage`) is such a place, the helper invocations of a partly covered quad having
//!   left the loop: its read at a sample, run-time or constant, takes that array, which the entry
//!   fills before the loop. Refused, `Feature::DivergentInterpolation`: such a read at a run-time
//!   offset, at a run-time index of an interpolant that is not a whole variable, or, in a function
//!   that loops, at any offset or at any sample of such an interpolant. A read in the first block before any discard is made where it
//!   stands. The block that holds the reads made at the entry ends in an `OpBranch` to a new block,
//!   where the body starts (`fragment::end_entry`): AMD's LLPC sinks a read into the one block
//!   that uses it where that block follows the read's block alone, and AMDVLK 2025.Q2.1's reads
//!   moved so are not the input's. That boundary holds against LLPC's pass order, not by a rule of
//!   the spec.
//! - `interpolate_at_center` reads the pixel center as a center-sampled varying does, and
//!   `interpolate_at_sample(0)` at one sample equals it bit for bit, while
//!   `interpolate_at_offset(0.5, 0.5)` differs from it in the last bits: the center read is the
//!   center varying's, never an offset.

use crate::air::intrinsics::{AirIntrinsic, Fragment as AirFragment, Interpolate, InterpolateAt};
use crate::air::ir::{Callee, InstId, InstKind, Value};
use crate::device::requirements::VkProperty;
use crate::error::{Capability, Error, Feature, Unsupported};
use crate::lower::select::SelectCx;
use crate::lower::stage_io::{InterpolantAt, InterpolantRead, Place, Source};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::Stage;

use super::FragmentStrategy;

/// Metal's offset origin in the coordinates of `InterpolateAtOffset` on a device that reads from
/// the pixel center: `(0.5, 0.5)` from the corner.
const CENTER_ORIGIN: f32 = 0.5;
/// The same on a device that hands the offset to Metal plus 7/16
/// (`VkProperty::InterpolateAtOffsetFromSevenSixteenths`).
const SEVEN_SIXTEENTHS_ORIGIN: f32 = 0.4375;

/// Select interpolation function `i`, a call with operands `args`: its interpolant must be an
/// interpolant parameter itself, which `lower::stage_io` planned, and its result is of the
/// interpolant's form (every call of one interpolant returns one type, which the plan checked).
pub(super) fn select(
    cx: &mut SelectCx<'_>,
    at_inst: InstId,
    i: &Interpolate,
    args: &[Value],
) -> Result<FragmentStrategy, Error> {
    let refused =
        || -> Error { Unsupported::not_implemented(Feature::PullModelInterpolation).into() };
    if cx.stage != Stage::Fragment {
        return Err(refused());
    }
    let Some(Value::Arg(a)) = args.first() else {
        return Err(refused());
    };
    let param = a.raw();
    let planned = cx
        .families
        .stage_io
        .params
        .iter()
        .find(|p| p.param == param)
        .map(|p| p.source);
    let object = match planned {
        Some(Source::Interpolant { link, .. }) => Some((link.object, link.place == Place::Whole)),
        Some(Source::Absent(_)) => None,
        _ => return Err(cx.invariant("an interpolation function of no interpolant")),
    };
    // A read at a sample or an offset where some of the quad may have left: its operand decides
    // its form, or its refusal (module docs).
    let looped = cx.families.fragment.coverage.is_some_and(|c| c.looped);
    let divergent = matches!(i.at, InterpolateAt::Sample | InterpolateAt::Offset)
        && object.is_some()
        && (looped || quad_may_have_left(cx, at_inst));
    // Before a loop over the covered samples no operand of the body is known, a constant's neither.
    let held = !looped && matches!(args.get(1), Some(Value::Const(_)));
    if divergent {
        let whole = object.is_some_and(|(_, whole)| whole);
        if !held && (i.at == InterpolateAt::Offset || !whole) {
            return Err(Unsupported::not_implemented(Feature::DivergentInterpolation).into());
        }
    }
    let operand = |cx: &mut SelectCx<'_>| {
        let v = *args
            .get(1)
            .ok_or_else(|| cx.invariant("an interpolation function without its operand"))?;
        let ty = cx
            .value_ty(v)
            .ok_or_else(|| cx.invariant("an interpolation operand without a type"))?;
        cx.lowered_repr(v, ty)?;
        cx.values
            .id(v)
            .ok_or_else(|| cx.invariant("an interpolation operand out of range"))
    };
    let at = match i.at {
        InterpolateAt::Center => InterpolantAt::Center,
        InterpolateAt::Centroid => InterpolantAt::Centroid,
        InterpolateAt::Sample => {
            cx.facts.insert(RuntimeFact::SampleCount);
            InterpolantAt::Sample(operand(cx)?)
        }
        InterpolateAt::Offset => {
            let offset = operand(cx)?;
            let properties = &cx.profile.fields().enabled.properties;
            let origin = if properties.contains(&VkProperty::InterpolateAtOffsetCentered) {
                CENTER_ORIGIN
            } else if properties.contains(&VkProperty::InterpolateAtOffsetFromSevenSixteenths) {
                cx.families.stage_io.offsets_from_seven_sixteenths = true;
                SEVEN_SIXTEENTHS_ORIGIN
            } else {
                return Err(Unsupported::needs_any_of(
                    Feature::PullModelInterpolation,
                    vec![
                        vec![Capability::Property(
                            VkProperty::InterpolateAtOffsetCentered,
                        )],
                        vec![Capability::Property(
                            VkProperty::InterpolateAtOffsetFromSevenSixteenths,
                        )],
                    ],
                )
                .into());
            };
            let limits = &cx.profile.fields().limits;
            let (min, max) = (
                limits.min_interpolation_offset_bits,
                limits.max_interpolation_offset_bits,
            );
            cx.precision
                .insert(PrecisionNote::DeviceInterpolationOffset);
            InterpolantAt::Offset {
                offset,
                origin: origin.to_bits(),
                min,
                max,
            }
        }
    };
    let read = InterpolantRead { param, at };
    match (divergent, held, object) {
        (true, true, _) => {
            cx.families.fragment.hoisted.insert(at_inst, read);
            Ok(FragmentStrategy::Hoisted)
        }
        (true, false, Some((object, _))) => {
            let n = super::coverage::most_samples(&cx.profile.fields().limits);
            cx.families.stage_io.every_sample.insert(object, n);
            if let Some(c) = cx.families.fragment.coverage.as_mut().filter(|c| c.looped) {
                c.samples_before_loop = Some(n);
            }
            Ok(FragmentStrategy::AtEverySample(read))
        }
        _ => Ok(FragmentStrategy::Interpolate(read)),
    }
}

/// Whether some of the quad's invocations may have left the control flow at instruction `at`:
/// it lies past the function's first block, or after a `discard_fragment` in it.
fn quad_may_have_left(cx: &SelectCx<'_>, at: InstId) -> bool {
    let Some(end) = cx.body.blocks.values().next().map(|b| b.end) else {
        return true;
    };
    at >= end
        || cx.body.insts.iter().any(|(id, inst)| {
            id < at
                && matches!(&inst.kind, InstKind::Call(call) if matches!(call.callee,
                    Callee::Air { op: AirIntrinsic::Fragment(AirFragment::Discard), .. }))
        })
}
