//! `[[sample_mask]]` in a fragment function that Metal runs once per covered sample.
//!
//! Metal runs a fragment function of a multisampled pipeline once per covered sample when it
//! reads `[[sample_id]]` or a sample-qualified varying, and hands every one of those runs the
//! pixel's whole coverage as `[[sample_mask]]`, each run its own sample index and
//! its sample-qualified varyings at its sample, and everything else at the pixel (an M3 Max and an
//! M4, measured). A Vulkan invocation under sample shading sees only its own sample's bit of the
//! coverage, and nothing gathers a pixel's sample invocations, so such a function, compiled for a
//! multisampled pipeline (`LoweringInputs::multisampled`), runs once per pixel instead, without
//! sample shading, and its body runs once per covered sample, called from the entry [`wrap`]
//! builds:
//!
//! ```text
//! main:  rest = SampleMask[0]; kept = 0
//!        loop { if rest == 0 { break }
//!               sample = FindILsb(rest)          // the Private `loop_sample`
//!               call body
//!               kept |= SampleMaskOut[0] & (1 << sample)   // where the stage writes it
//!               rest &= rest - 1 }
//!        SampleMaskOut[0] = kept                  // where the stage writes it
//!        return
//! ```
//!
//! Two things a body may hold change the passes:
//!
//! - **A discard** ends one sample's run on Metal, and the rest of the pixel's samples keep theirs.
//!   Every discard of a looping function is predicated (`super::discard`): it sets the `Private`
//!   `discarded`, which the loop clears before each pass, and the pass runs on without its side
//!   effects, as Metal's discarded thread does. A discarded pass stores no output and keeps no
//!   sample, so the stage writes `SampleMask` whether or not the function has such an output.
//! - **An operation over the quad** (a derivative, a texture sampled at an implicit level of
//!   detail, a quad operation) pairs, on Metal, the runs of the quad's four pixels at one sample. So
//!   the four invocations make the same passes: the loop runs over every sample of the pipeline
//!   (`SpecKey::SampleCount`) in every invocation, a helper's too, and a pass at a sample the pixel
//!   does not cover starts `discarded`. It is that sample's helper, as Metal's quad has one there: it
//!   computes, stores no output, and writes no memory.
//!
//! A simdgroup operation or a barrier stays refused: Metal counts a simdgroup's lanes over the
//! samples' runs, which no pass of a pixel's loop holds.
//!
//! In the body `[[sample_id]]` reads `loop_sample` (`stage_io::Source::LoopSample`), and a
//! sample-qualified varying is interpolated at it (`stage_io::at_sample`,
//! `stage_io::Source::AtLoopSample`), declared without `Sample`, which would turn sample shading
//! on; every other input is read at the pixel, as Metal reads it in each run.
//!
//! The helper invocations of a partly covered quad read an empty coverage and leave the loop at
//! once, and a device's interpolation at a sample may read the quad's other invocations (RADV's
//! reads garbage where they have left). So on every device the entry reads each sample-qualified
//! varying at every sample a pipeline of the device may have before the loop, where the whole quad
//! runs, into a `Private` array (`stage_io::read_at_every_sample`), and each pass reads its
//! sample's element; so with an interpolant the body reads at a sample (`super::interpolate`). A device may answer a perspective varying's read at a sample with the pixel
//! center's value extrapolated along the quad's derivatives (RADV does), its own interpolation,
//! which the module records on every device (`PrecisionNote::ExtrapolatedInterpolation`).
//!
//! Metal writes each covered sample's outputs (color, depth, stencil) from that sample's own run,
//! and keeps the sample only where the run's `[[sample_mask]]` output has the sample's bit (an M3
//! Max under macOS 27.0.1, our probe `co`: the runs go lowest sample first). One pixel-rate
//! invocation writes one value per output, so a looping function's outputs are the last pass's,
//! written to the samples Metal's runs keep: where the stage writes `SampleMask` (the function's
//! own output, or the pipeline's private masks), the loop ORs each pass's word ANDed with its
//! sample's bit, and stores that union once the loop ends; elsewhere every covered sample is
//! written, as on Metal. Equal to Metal's where every pass computes the same outputs, and
//! recorded as `PrecisionNote::LoopedSampleOutputs`: Vulkan hands an invocation under sample
//! shading only its own sample's bit of the coverage, so no form runs each sample's pass in its
//! own invocation and reads the pixel's coverage.
//!
//! Under `[[early_fragment_tests]]` Metal runs only the samples that pass them, each with the coverage
//! from before the tests, which one invocation cannot read beside the samples to run: refused. A
//! function that reads `[[post_depth_coverage]]` reads the very samples it runs, and loops.
//!
//! A function the loop does not fit is refused ([`CoverageLoopRefusal`]): by link in a pipeline of
//! more than one sample, from the reason its interface records (`StageIo::coverage_loop`), or,
//! compiled for a multisampled pipeline once its body showed the reason, by the compile layer.
//!
//! Metal's rasterizer splits a primitive it clips into pieces whose coverages it hands to
//! separate runs, which no Vulkan rasterizer reproduces; the loop reads the pixel's coverage of the
//! whole primitive, as today's pixel-rate read does. A function compiled for a multisampled
//! pipeline that reads `[[sample_mask]]`, looped or not, or that reads a centroid varying and runs
//! once per pixel, records `PrecisionNote::ClippedCoverageSplit` on every device: no Vulkan query
//! tells Apple's rasterizer apart, so a device that draws through Metal records it too.

use crate::air::abi::{
    Builtin, Interpolation as AirInterp, ParamRole, Sampling as AirSampling, Stage as AirStage,
};
use crate::air::ir::{ArgIdx, Body, Value};
use crate::device::requirements::VkFeature;
use crate::error::{invariant, Error};
use crate::lower::arith::legal::form_on;
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::stage_io::{CoverageLoop, CoverageLoopRefusal};
use crate::pipeline::sym::{SpecKey, Stage};
use crate::spirv::builder::constructs::{ArmEnd, LoopCtx, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, ConstBits, GlslOp, MemAccess, StorageClass, Type};

/// The fragment family's plan for a function that reads `[[sample_mask]]` and that Metal runs
/// once per covered sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoveragePlan {
    /// Compiled for a multisampled pipeline, the body runs once per covered sample from the
    /// entry's loop (`wrap`).
    pub looped: bool,
    /// Why the function cannot loop, as far as its interface shows before its body is selected:
    /// its early tests, its attachments, or the device's interpolation functions.
    pub refusal: Option<CoverageLoopRefusal>,
    /// The function discards: a looping one ends one sample's pass by it (the module docs).
    pub discards: bool,
    /// The function runs an operation over its quad, so a looping one makes a pass for every sample
    /// of the pipeline (the module docs). Known once the body is selected ([`finish`]).
    pub every_sample: bool,
    /// Where the looping function reads a sample-qualified varying, or an interpolant at a sample:
    /// the most samples a pipeline of the device may have, at each of which the entry reads every
    /// such varying and interpolant before the loop.
    pub samples_before_loop: Option<u32>,
}

impl CoveragePlan {
    /// Whether a pass of the loop may run `discarded`: past a discard, or at a sample the pixel
    /// does not cover.
    pub(super) fn records_discards(self) -> bool {
        self.looped && (self.discards || self.every_sample)
    }
}

/// Whether the body reads argument `param`.
pub(super) fn arg_used(body: &Body, param: u32) -> bool {
    let arg = Value::Arg(ArgIdx::new(param));
    body.insts.values().any(|inst| {
        let mut used = false;
        inst.kind.for_each_value(|v| used |= v == arg);
        used
    })
}

/// Whether used parameter role `role` of AIR argument `param` is a float varying interpolated at
/// `sampling` (an integer or `bool` varying is flat whatever it is qualified with).
fn sampled_varying(cx: &SelectCx<'_>, param: u32, role: &ParamRole, sampling: AirSampling) -> bool {
    let ParamRole::FragmentInput(v) = role else {
        return false;
    };
    // An input the linking drops is read as zero, at no sample.
    let key = crate::pipeline::sym::VaryingKey::user(&v.key.0);
    if cx.inputs.absent_varyings.contains(&key) {
        return false;
    }
    // One its vertex function writes the same at every vertex of a primitive is read flat, at
    // no sample: every sample of the pixel reads the same value.
    if cx.inputs.uniform_varyings.contains(&key) {
        return false;
    }
    if !matches!(v.interpolation, AirInterp::Smooth { sampling: s, .. } if s == sampling) {
        return false;
    }
    cx.value_ty(Value::Arg(ArgIdx::new(param)))
        .and_then(|ty| form_on(cx.entry, cx.profile, ty).ok())
        .is_some_and(|f| f.is_float())
}

/// Whether Metal runs `cx`'s fragment function once per covered sample of a multisampled
/// pipeline: it reads `[[sample_id]]` or a sample-qualified varying (the module docs).
pub(crate) fn per_sample(cx: &SelectCx<'_>) -> bool {
    let (e, body) = (cx.entry, cx.body);
    e.ep.params.iter().any(|b| {
        arg_used(body, b.param)
            && (matches!(b.role, ParamRole::Builtin(Builtin::SampleId))
                || sampled_varying(cx, b.param, &b.role, AirSampling::Sample))
    })
}

/// Plan the loop over the covered samples before the stage interface (`fragment::plan_entry`):
/// a fragment function that reads `[[sample_mask]]` and runs once per covered sample on Metal (it
/// reads `[[sample_id]]` or a sample-qualified varying) loops, compiled for a multisampled
/// pipeline, unless its interface already shows why it cannot.
pub(super) fn plan(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if cx.stage != Stage::Fragment {
        return Ok(());
    }
    let e = cx.entry;
    let body = cx.body;
    let used = |role: &dyn Fn(&ParamRole) -> bool| {
        e.ep.params
            .iter()
            .any(|b| role(&b.role) && arg_used(body, b.param))
    };
    let varying = |cx: &SelectCx<'_>, sampling| {
        e.ep.params
            .iter()
            .any(|b| sampled_varying(cx, b.param, &b.role, sampling) && arg_used(body, b.param))
    };
    let mask = used(&|r| {
        matches!(
            r,
            ParamRole::Builtin(Builtin::SampleMaskIn | Builtin::PostDepthCoverage)
        )
    });
    let centroid = cx.inputs.multisampled && varying(cx, AirSampling::Centroid);
    if !mask && !centroid {
        return Ok(());
    }
    let sample_id = used(&|r| matches!(r, ParamRole::Builtin(Builtin::SampleId)));
    let sample_varying = varying(cx, AirSampling::Sample);
    // A function that writes memory runs as the device runs it, as any other
    // (`PrecisionNote::DeviceFragmentRuns`): documented Metal names no count for it.
    let per_sample = sample_id || sample_varying;
    // A multisampled read of the coverage, or of a centroid varying at the pixel, meets no split
    // of a clipped primitive, where Metal's can (the module docs).
    if cx.inputs.multisampled && (mask || !per_sample) {
        cx.precision.insert(PrecisionNote::ClippedCoverageSplit);
    }
    if !mask {
        return Ok(());
    }
    if !per_sample {
        // Metal runs it once per pixel, which reads the pixel's coverage as Vulkan's does.
        return Ok(());
    }
    let p = cx.profile.fields();
    let interpolation = p.fragment.sample_rate_shading
        && !p
            .enabled
            .portability_withholds(VkFeature::ShaderSampleRateInterpolationFunctions);
    let float_blend = e.ep.outputs.iter().any(|o| match o.role {
        crate::air::abi::OutputRole::RenderTarget {
            attachment: crate::air::abi::AbiInt::Const(color),
            index: 0,
            ..
        } => crate::pipeline::extended_blend::reads_destination(&cx.inputs.held(color), cx.profile),
        _ => false,
    });
    let attachments = super::rog::declared(cx)
        || used(&|r| matches!(r, ParamRole::ColorInput { .. } | ParamRole::Imageblock(_)))
        || float_blend;
    let refusal = if matches!(
        e.ep.stage,
        AirStage::Fragment {
            early_fragment_tests: true
        }
    ) && !super::reads(cx, Builtin::PostDepthCoverage)
    {
        Some(CoverageLoopRefusal::EarlyFragmentTests)
    } else if attachments {
        Some(CoverageLoopRefusal::Attachments)
    } else if sample_varying && !interpolation {
        Some(CoverageLoopRefusal::InterpolationFunctions)
    } else {
        None
    };
    let looped = cx.inputs.multisampled && refusal.is_none();
    // Each pass's outputs land on every sample the passes keep, the last pass's (the module docs).
    if looped && !e.ep.outputs.is_empty() {
        cx.precision.insert(PrecisionNote::LoopedSampleOutputs);
    }
    let samples_before_loop = (looped && sample_varying).then(|| most_samples(&p.limits));
    cx.families.fragment.coverage = Some(CoveragePlan {
        looped,
        refusal,
        discards: super::discard::discards(body),
        every_sample: false,
        samples_before_loop,
    });
    Ok(())
}

/// The most samples a pipeline of a device with `limits` may rasterize: the largest of the
/// framebuffer sample counts it supports, with attachments of any kind or none.
pub(super) fn most_samples(limits: &crate::device::Limits) -> u32 {
    let counts = [
        limits.framebuffer_color_sample_counts,
        limits.framebuffer_integer_color_sample_counts,
        limits.framebuffer_depth_sample_counts,
        limits.framebuffer_stencil_sample_counts,
        limits.framebuffer_no_attachments_sample_counts,
    ]
    .iter()
    .fold(0u32, |all, c| all | c.as_raw());
    match counts.checked_ilog2() {
        Some(top) => 1 << top,
        None => 1,
    }
}

/// Complete the plan once every instruction is selected (`fragment::finish`): an operation over
/// the quad makes the loop's passes every sample's, and a simdgroup operation or a barrier refuses
/// the loop. A looping function is refused here; any other records in its interface how link treats
/// it (`StageIo::coverage_loop`).
pub(super) fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    let Some(plan) = cx.families.fragment.coverage else {
        return Ok(());
    };
    let over = super::discard::group_operations(cx);
    let late = over
        .simdgroup
        .then_some(CoverageLoopRefusal::SimdgroupOperations);
    if let (true, Some(r)) = (plan.looped, late) {
        return Err(r.error());
    }
    cx.families.fragment.coverage = Some(CoveragePlan {
        every_sample: over.quad,
        ..plan
    });
    cx.families.stage_io.interface.coverage_loop = match (plan.looped, plan.refusal.or(late)) {
        (true, _) => CoverageLoop::Looped,
        (false, None) => CoverageLoop::Unlooped,
        (false, Some(r)) => CoverageLoop::Refused(r),
    };
    Ok(())
}

/// Declare the `Private u32` the loop hands each pass its sample index in.
pub(super) fn declare(mb: &mut ModuleBuilder, plan: &Plan) -> BResult<Option<GlobalId>> {
    if !super::loops(plan) {
        return Ok(None);
    }
    let u32_ = mb.uint_ty(32)?;
    let zero = mb.scalar_const(u32_, 0)?;
    mb.plain_global(StorageClass::Private, u32_, Some(zero))
        .map(Some)
}

/// The entry of a looping function ([module docs](self)): a new function that runs `body` once
/// per set bit of `SampleMask[0]`, the pixel's coverage, or once per sample of the pipeline, with
/// that sample's index in `loop_sample`.
pub(super) fn wrap(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    body: FuncId,
) -> Result<FuncId, Error> {
    let (plan, decl) = (cx.plan, &cx.decl.families);
    let Some(sample) = decl.fragment.loop_sample else {
        return Err(invariant(
            "a looping fragment function without its loop sample",
        ));
    };
    let void = mb.ty(Type::Void)?;
    let u32_ = mb.uint_ty(32)?;
    let mut fb = mb.function(void)?;
    // The coverage, also stored in the copy the body reads it from.
    let covered = super::load_coverage(&mut fb, plan, decl)?
        .ok_or_else(|| invariant("a looping fragment function without its coverage input"))?;
    // Where the driver's interpolation needs the whole quad, the sample-qualified varyings at
    // every sample, before the quad's helpers leave the loop.
    crate::lower::stage_io::read_at_every_sample(cx, &mut fb)?;
    // And the planes of the interpolants it reads at an offset.
    crate::lower::stage_io::read_planes(&mut fb, &plan.families.stage_io, &decl.stage_io)?;
    let out = match super::sample_mask_output(plan) {
        Some(i) => Some(decl.stage_io.globals.get(i).copied().ok_or_else(|| {
            invariant("a looping fragment function's sample mask output without its variable")
        })?),
        None => None,
    };
    let fp = &plan.families.fragment;
    let Some(coverage) = fp.coverage else {
        return Err(invariant("a looping fragment function without its plan"));
    };
    let discarded = match (coverage.records_discards(), decl.fragment.discarded) {
        (true, Some(g)) => Some(g),
        (false, _) => None,
        (true, None) => {
            return Err(invariant(
                "a pass that may be discarded without its predicate",
            ))
        }
    };
    let passes = Passes {
        covered,
        every_sample: coverage.every_sample,
        sample,
        discarded,
        body,
        out: out.map(|word| MaskOut {
            word,
            stored: plan.families.stage_io.stores_sample_mask,
        }),
    };
    emit_loop(&mut fb, u32_, passes)?;
    Ok(fb.finish()?)
}

/// The loop's passes ([`emit_loop`]).
#[derive(Clone, Copy)]
struct Passes {
    /// The loaded `SampleMask[0]`.
    covered: SValue,
    /// A pass for every sample of the pipeline, not for the covered ones alone.
    every_sample: bool,
    /// The `Private u32` each pass reads its sample from.
    sample: GlobalId,
    /// The `Private bool` a pass that stores nothing holds true, where one may.
    discarded: Option<GlobalId>,
    body: FuncId,
    out: Option<MaskOut>,
}

/// The stage's `SampleMask` output.
#[derive(Clone, Copy)]
struct MaskOut {
    /// Its variable.
    word: GlobalId,
    /// The body stores its own word there: the function's mask, or the pipeline's private one.
    /// Otherwise the output is the loop's alone, which keeps every sample whose pass did not
    /// discard.
    stored: bool,
}

/// The loop over the samples ([module docs](self)), in `fb`'s open block, and the return. `rest`
/// holds the samples still to run, lowest first: the covered ones, or every one of the pipeline.
/// Where the stage writes `SampleMask`, each pass that kept its sample ORs its bit (of the body's
/// word, where the body stores one) into the word stored there once the loop ends.
fn emit_loop(fb: &mut FunctionBuilder<'_>, u32_: TypeId, passes: Passes) -> BResult<()> {
    let zero = fb.u32_value(0)?;
    let one = fb.u32_value(1)?;
    let covered = passes.covered;
    let samples = if passes.every_sample {
        let count = fb.module().spec(SpecKey::SampleCount, u32_, ConstBits(1))?;
        let count = fb.module().const_value(count)?;
        let past = fb.binary(BinOp::ShiftLeftLogical, one, count)?;
        fb.binary(BinOp::ISub, past, one)?
    } else {
        covered
    };
    let rest = fb.local_var(u32_, None)?;
    let rest = fb.var_ptr(rest)?;
    fb.store(rest, samples, MemAccess::default())?;
    // The output word and the union of the samples the passes keep.
    let out = match passes.out {
        Some(m) => {
            let base = fb.module().global_value(m.word)?;
            let word = fb.access_chain(base, &[zero])?;
            let kept = fb.local_var(u32_, None)?;
            let kept = fb.var_ptr(kept)?;
            fb.store(kept, zero, MemAccess::default())?;
            Some((word, kept, m.stored))
        }
        None => None,
    };
    let sample = fb.module().global_value(passes.sample)?;
    let discarded = match passes.discarded {
        Some(g) => Some(fb.module().global_value(g)?),
        None => None,
    };
    fb.loop_(
        &mut (),
        LoopSpec::default(),
        Box::new(
            move |fb: &mut FunctionBuilder<'_>, ctx: &mut (), lc: &LoopCtx| {
                let left = fb.load(rest, MemAccess::default())?;
                let done = fb.binary(BinOp::IEqual, left, zero)?;
                fb.if_(
                    ctx,
                    done,
                    Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                        lc.break_(fb)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                let s = fb.glsl(GlslOp::FindILsb, &[left])?;
                fb.store(sample, s, MemAccess::default())?;
                let bit = fb.binary(BinOp::ShiftLeftLogical, one, s)?;
                if let Some(p) = discarded {
                    // A covered sample's pass starts live; one at a sample the pixel does not
                    // cover is that sample's helper throughout.
                    let held = fb.binary(BinOp::BitwiseAnd, covered, bit)?;
                    let helper = fb.binary(BinOp::IEqual, held, zero)?;
                    fb.store(p, helper, MemAccess::default())?;
                }
                fb.call(passes.body, &[])?;
                if let Some((word, kept, stored)) = out {
                    let mut written = bit;
                    if stored {
                        let own = fb.load(word, MemAccess::default())?;
                        written = fb.binary(BinOp::BitwiseAnd, own, bit)?;
                    }
                    if let Some(p) = discarded {
                        let gone = fb.load(p, MemAccess::default())?;
                        written = fb.select(gone, zero, written)?;
                    }
                    let union = fb.load(kept, MemAccess::default())?;
                    let union = fb.binary(BinOp::BitwiseOr, union, written)?;
                    fb.store(kept, union, MemAccess::default())?;
                }
                let below = fb.binary(BinOp::ISub, left, one)?;
                let next = fb.binary(BinOp::BitwiseAnd, left, below)?;
                fb.store(rest, next, MemAccess::default())
            },
        ),
    )?;
    if let Some((word, kept, _)) = out {
        let union = fb.load(kept, MemAccess::default())?;
        fb.store(word, union, MemAccess::default())?;
    }
    fb.ret(None)
}
