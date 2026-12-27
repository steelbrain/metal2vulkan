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
//!   grid: the offset is moved by the device's origin, a half, and clamped to that range, which
//!   Vulkan requires, and the rest is the device's (`PrecisionNote::DeviceInterpolationOffset`).
//! - `interpolate_at_sample(i)` reads sample `i mod n` of a pipeline of `n` samples, every index
//!   (`stage_io::InterpolantAt::Sample`), at Vulkan's standard positions. Vulkan forbids
//!   `InterpolateAtSample` in a pipeline drawn at sample locations of its own, so a function
//!   compiled for a pass that sets its positions (`LoweringInputs::placed_samples`) reads at the
//!   sample's place there, which the consumer pushes (`PushField::SamplePositions`), through
//!   `InterpolateAtOffset`. Every
//!   position is a sixteenth of a pixel in `[-0.5, 0.4375]` from the center, which every device
//!   with interpolation functions reads at exactly (Vulkan's least
//!   `subPixelInterpolationOffsetBits` is 4, and its range holds those).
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
//!   (`lower::stage_io`). A constant sample or offset is read there and its value
//!   held (`FragmentStrategy::Hoisted`); at a run-time sample index the interpolant is read there
//!   at every sample of the pipeline into an array, whose element `index & (n - 1)` the site takes
//!   (`FragmentStrategy::AtEverySample`). Every invocation pays those reads, whether or not it
//!   reaches the site: one read a site at a constant operand, one a sample of the pipeline at a
//!   run-time index. The whole body of a function that loops over its covered samples
//!   (`super::coverage`) is such a place, the helper invocations of a partly covered quad having
//!   left the loop: its read at a sample, run-time or constant, takes that array, which the entry
//!   fills before the loop. At a run-time offset, and in a function that loops at any, the entry
//!   reads the interpolant's plane there instead and the site evaluates it at the offset
//!   (`stage_io::InterpolantAt::Plane`), which is the interpolation itself: no range, no grid and
//!   no first-order answer. A read in the first block before any discard is made where it
//!   stands. The block that holds the reads made at the entry ends in an `OpBranch` to a new block,
//!   where the body starts (`fragment::end_entry`): AMD's LLPC sinks a read into the one block
//!   that uses it where that block follows the read's block alone, and AMDVLK 2025.Q2.1's reads
//!   moved so are not the input's. That boundary holds against LLPC's pass order, not by a rule of
//!   the spec.
//! - `interpolate_at_center` reads the pixel center as a center-sampled varying does, and
//!   `interpolate_at_sample(0)` at one sample equals it bit for bit, while
//!   `interpolate_at_offset(0.5, 0.5)` differs from it in the last bits: the center read is the
//!   center varying's, never an offset.
//!
//! An interpolant chosen at run time is a read of each it may be (`canon`'s `interpolant_choice` in
//! the AIR front end), so the calls here name one parameter each.

use crate::air::intrinsics::{AirIntrinsic, Fragment as AirFragment, Interpolate, InterpolateAt};
use crate::air::ir::{Callee, InstId, InstKind, Value};
use crate::device::requirements::VkProperty;
use crate::error::{Capability, Error, Feature, Unsupported};
use crate::lower::select::SelectCx;
use crate::lower::stage_io;
use crate::lower::stage_io::{InterpolantAt, InterpolantRead, Source};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::Stage;

use super::FragmentStrategy;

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
        // The primitive's value, wherever it is read.
        Some(Source::Interpolant { flat: true, .. }) => {
            let at = InterpolantAt::Center;
            return Ok(FragmentStrategy::Interpolate(InterpolantRead { param, at }));
        }
        Some(Source::Interpolant { link, .. }) => Some(link.object),
        Some(Source::Absent(_)) => None,
        _ => return Err(cx.invariant("an interpolation function of no interpolant")),
    };
    // A read at a sample or an offset where some of the quad may have left: its operand decides
    // its form (module docs).
    let looped = cx.families.fragment.coverage.is_some_and(|c| c.looped);
    let divergent = matches!(i.at, InterpolateAt::Sample | InterpolateAt::Offset)
        && object.is_some()
        && (looped || quad_may_have_left(cx, at_inst));
    // Before a loop over the covered samples no operand of the body is known, a constant's neither.
    let held = !looped && matches!(args.get(1), Some(Value::Const(_)));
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
            let index = operand(cx)?;
            if object.is_some() {
                stage_io::reads_at_a_sample(cx)?;
            }
            InterpolantAt::Sample(index)
        }
        InterpolateAt::Offset => {
            let offset = operand(cx)?;
            let properties = &cx.profile.fields().enabled.properties;
            if !properties.contains(&VkProperty::InterpolateAtOffsetCentered) {
                return Err(Unsupported::needs(
                    Feature::PullModelInterpolation,
                    Capability::Property(VkProperty::InterpolateAtOffsetCentered),
                )
                .into());
            }
            if let (true, false, Some(object)) = (divergent, held, object) {
                stage_io::read_plane(cx, object);
                let at = InterpolantAt::Plane(offset);
                return Ok(FragmentStrategy::Interpolate(InterpolantRead { param, at }));
            }
            let limits = &cx.profile.fields().limits;
            let (min, max) = (
                limits.min_interpolation_offset_bits,
                limits.max_interpolation_offset_bits,
            );
            cx.precision
                .insert(PrecisionNote::DeviceInterpolationOffset);
            InterpolantAt::Offset { offset, min, max }
        }
    };
    let read = InterpolantRead { param, at };
    match (divergent, held, object) {
        (true, true, _) => {
            cx.families.fragment.hoisted.insert(at_inst, read);
            Ok(FragmentStrategy::Hoisted)
        }
        (true, false, Some(object)) => {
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
