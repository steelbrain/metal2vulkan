//! `lower::fragment`: discard, fragment-only intrinsics, raster order groups, framebuffer fetch.
//!
//! - **Discard** (`air.discard_fragment`): each site's form is decided in [`finish`] by
//!   `discard::plan` (demote, predication, or a terminator, from the language version, forward
//!   reachability, and the profile). A predicated site sets the `Private bool discarded` this
//!   family declares, and [`emit_return`] kills a discarded invocation before `OpReturn`.
//! - **Framebuffer fetch** (`[[color(n)]]` inputs): each color index is read through the element
//!   of the sampled-texture array the consumer pushes for it (`color`), at every use. Compiled for
//!   a multisampled pipeline, it reads the invocation's own sample at `SampleId`, which runs the
//!   function once per covered sample, as Metal does.
//! - **Raster order groups** (`rog`): a function that names a group runs its body as a function
//!   called from `main` between `Begin/EndInvocationInterlockEXT` ([`wrap_entry`], the
//!   entry-wrapper hook of `lower::emit`); inside it a discard only records `discarded`, and `main`
//!   kills after the critical section.
//! - **Imageblocks**: an `[[imageblock_data]]` input or output is not implemented
//!   (`Unsupported{Imageblocks, NotImplemented}`, `ImageblockCause::FragmentData`).
//! - **Sample count** (`get_num_samples`): Metal's header spells `get_num_samples()` as the call
//!   with operand 0, the pipeline's rasterization sample count. It reads the `SpecKey::SampleCount`
//!   specialization constant (default 1), which the consumer sets to the
//!   pipeline's `rasterizationSamples`. A call with another operand is refused: no other operand's
//!   meaning is established.
//! - **Sample positions** (`get_sample_position`): Vulkan has no instruction that reads where a
//!   sample lies, so the function reads the sample's sixteenths from the words the consumer pushes
//!   (`PushField::SamplePositions`). An index past the pass's samples, undefined in Metal, reads
//!   one of the eight samples the words hold. Metal's header spells the call with second operand 0,
//!   and without it in a library for macOS 10.13 or older; another operand is refused, as the
//!   count's is.
//! - **Stencil output**: a `[[stencil]]` output is `FragStencilRefEXT` where the device has
//!   `VK_EXT_shader_stencil_export` (`stage_io`). Without it the function stores no reference and
//!   keeps a fragment only where its output holds the bit the draw pushes, and the consumer draws
//!   once per stencil bit (`RuntimeFact::StencilBitDraws`); a function that may run once alone,
//!   as it writes a color or memory too, and one whose returns cannot kill (an interlocked body, a
//!   loop over the covered samples), writes the value to a color location of the consumer's, which
//!   stores it into the stencil behind the draw (`RuntimeFact::StencilValues`).
//! - **Coverage at sample rate** (`coverage`): a function that reads `[[sample_mask]]` and that
//!   Metal runs once per covered sample runs, compiled for a multisampled pipeline, once per pixel,
//!   and its body once per covered sample from a loop over the pixel's coverage ([`wrap_entry`]),
//!   where its side effects are its memory writes alone.
//! - **The coverage in a body function**: where the entry wraps the body (an interlock or the
//!   coverage loop) and the body reads the `SampleMask` input, the entry stores the input's word in
//!   a `Private u32` before it calls the body, and the body reads that copy
//!   (`stage_io::coverage_in`). SPIRV-Cross (MoltenVK) declares the input a scalar in the entry
//!   but passes it to a function as an array, which Metal refuses.
//! - **Pull-model interpolation** (`interpolate`): each `interpolate_at_*` call of an
//!   `interpolant` reads the interpolant's variable where it says (`stage_io::interpolate`); the
//!   interpolant itself is planned by `lower::stage_io`.
//! - `map_screen_to_physical_coordinates` and its inverse never reach lowering: canon compiles
//!   every overload, `float2` and `uint2`, to the rate map's decoder (`air::canon::rate_map`).

mod color;
mod coverage;
mod discard;
pub(crate) mod fetch;
pub(crate) mod input;
mod interpolate;
mod logic;
mod rog;

pub(crate) use color::{
    alpha_plane, input_texel, plan_fetch, plane_alpha, texture_decl, AlphaPlane,
};

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{AbiInt, Builtin, ParamBinding, ParamRole};
use crate::air::intrinsics::{AirIntrinsic, Fragment};
use crate::air::ir::{Callee, Inst, InstId, InstKind, Value, ValueId};
use crate::budget::Meter;
use crate::device::subgroup::OpBits;
use crate::error::{Attachment, Error, Feature, ImageblockCause, LowerFamily, Unsupported};
use crate::lower::arith::legal::{form_on, FloatFmt, Form, Held};
use crate::lower::arith::ops;
use crate::lower::emit::{EmitCx, FamilyDecls};
use crate::lower::select::{FamilyPlans, Plan, SelectCx};
use crate::lower::stage_io;
use crate::lower::strategy::FamilyStrategy;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{PushField, SpecKey, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, KillForm};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, ConvOp, ExecMode, IoDir, MemAccess, QuadDirection, StorageClass,
    Type as SType, UnOp,
};

pub use color::ColorInput;
pub(crate) use coverage::per_sample;
pub use coverage::CoveragePlan;
pub use discard::DiscardForm;
pub(crate) use fetch::half_float_format;
pub(crate) use logic::vulkan_differs as logic_vulkan_differs;

fn not_lowered() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Fragment)).into()
}

/// The fragment strategies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragmentStrategy {
    /// `air.discard_fragment`; its form is the plan's (`FragmentPlan::discards`), decided once
    /// every instruction is selected.
    Discard,
    /// `get_num_samples()`: the `SpecKey::SampleCount` constant in the result's form.
    NumSamples(Form),
    /// `get_sample_position(index)`: the sample's sixteenths, from the pushed words.
    SamplePosition(ValueId),
    /// `quad_is_helper_thread()` and `simd_is_helper_thread()`: in a fragment function
    /// `OpIsHelperInvocationEXT` where a discard demotes, else the `HelperInvocation` input, or a
    /// predicated discard's `discarded`; `false` in every other stage, as Metal answers there.
    IsHelperThread,
    /// An interpolation function of an `interpolant` (`stage_io::interpolate`).
    Interpolate(crate::lower::stage_io::InterpolantRead),
    /// A read at a constant sample or offset where some of the quad may have left: made at the
    /// function's entry, where every invocation of the quad runs, and held there
    /// (`FragmentPlan::hoisted`); the site emits nothing.
    Hoisted,
    /// A read at a run-time sample index where some of the quad may have left: the element
    /// `index & (n - 1)` of the interpolant's array, which the entry fills at every sample of
    /// the pipeline (`stage_io::interpolate_at_every_sample`).
    AtEverySample(crate::lower::stage_io::InterpolantRead),
}

impl FamilyStrategy for FragmentStrategy {
    fn name(&self, _: &FamilyPlans) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            FragmentStrategy::Discard => "fragment.discard",
            FragmentStrategy::NumSamples(_) => "fragment.num_samples",
            FragmentStrategy::SamplePosition(_) => "fragment.sample_position",
            FragmentStrategy::IsHelperThread => "fragment.is_helper_thread",
            FragmentStrategy::Interpolate(_) => "fragment.interpolate",
            FragmentStrategy::Hoisted => "fragment.interpolate_hoisted",
            FragmentStrategy::AtEverySample(_) => "fragment.interpolate_at_every_sample",
        })
    }

    /// The largest form: a selection construct around a kill (header branch, merge, and the kill
    /// block), or the store of the predicate; the sample count's specialization constant, its
    /// `SpecId` decoration, and a mask; the helper input's variable, decoration and interface
    /// entry, its load, the predicate's load and the `or`.
    fn words(&self) -> u32 {
        match self {
            FragmentStrategy::Discard => 24,
            FragmentStrategy::NumSamples(_) => 16,
            // The index's word and shift, each coordinate's byte, its float and its sixteenth, and
            // their constants.
            FragmentStrategy::SamplePosition(_) => 96,
            FragmentStrategy::IsHelperThread => 32,
            // An offset's move, the plane's six parts, its value and its divisor there, and the
            // entry's reads of them, charged once a site.
            FragmentStrategy::Interpolate(read) if read.on_plane() => 192,
            // An offset's move and clamp, and their constants, or a sample's mask; the read is
            // the parameter's use (`stage_io`).
            FragmentStrategy::Interpolate(_) => 32,
            // The read at entry: an offset's move and clamp, or the read itself.
            FragmentStrategy::Hoisted => 32,
            // The index's mask, the element's chain and load; the entry's reads at every sample,
            // charged once a site.
            FragmentStrategy::AtEverySample(_) => 96,
        }
    }
}

/// Where the image of a color attachment read in place holds the alpha a read of the attachment
/// gives (`FragmentPlan::in_place_colors`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldAlpha {
    /// In its alpha lane.
    Own,
    /// In red alone, the other lanes of the read zero (`ColorForm::Rotated::alpha_in_red`).
    Red,
    /// Nowhere: its alpha lane holds an RGBX format's X, and the read gives one
    /// (`ColorForm::XChannel`).
    One,
}

/// The fragment family's part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FragmentPlan {
    /// Each discard site's form, by instruction; filled by [`finish`].
    pub discards: BTreeMap<InstId, DiscardForm>,
    /// The non-quad subgroup operations before which a quad whose every invocation is discarded
    /// or a helper exits, as Metal drops such a quad from the simdgroup: every site is then
    /// predicated, or, where a side effect follows one, every site demotes. Filled by [`finish`].
    pub quad_exits: BTreeSet<InstId>,
    /// The stores, atomics, image writes and copies a predicated site reaches: each runs only
    /// where the invocation was not discarded ([`not_discarded`]). Filled by [`finish`].
    pub guarded: BTreeSet<InstId>,
    /// The profile has `shaderTerminateInvocation`: kills are `OpTerminateInvocation`.
    pub terminate_invocation: bool,
    /// The function asks whether its thread is a helper (`IsHelperThread`).
    pub helper_queries: bool,
    /// An atomic of the function is a compare-and-swap loop, which a helper skips (`access::atomic`):
    /// the values atomics answer a helper are undefined, so its exit need never hold there.
    pub helper_loops: bool,
    /// The interpolation reads at a constant sample or offset where some of the quad may have
    /// left (`FragmentStrategy::Hoisted`), by instruction: [`emit_entry`] makes each in the
    /// function's first block, where every invocation of the quad runs, and holds its value.
    pub hoisted: BTreeMap<InstId, crate::lower::stage_io::InterpolantRead>,
    /// Every used color input (framebuffer fetch), in parameter order.
    pub colors: Vec<ColorInput>,
    /// The color attachments the function reads through the set-1 sampled-texture array's element
    /// the consumer pushes for each (`PushField::FetchedColor`), under the identity domains
    /// (`color`), by index: the class of the element's
    /// image, whose array the texture family declares (`texture::declare`).
    pub texture_fetches: BTreeMap<u32, crate::pipeline::sym::ImageHandleClass>,
    /// The colors of `texture_fetches` whose alpha the function reads from the attachment's alpha
    /// plane (`RGB10A8_2P_XR10`), through the second-plane array's element the consumer pushes
    /// for each (`PushField::FetchedPlane`), whose array the texture family declares.
    pub plane_fetches: BTreeSet<u32>,
    /// The colors of `texture_fetches` the function reads in place through their input
    /// attachments where bit 31 of the pushed word is set (`LoweringInputs::input_attachments`,
    /// `color`), each with where its image holds Metal's alpha, which the read puts in the alpha
    /// lane itself, as the element's view's components do.
    pub in_place_colors: BTreeMap<u32, HeldAlpha>,
    /// Every input attachment the function declares, by color, with its image's numeric class:
    /// those of `in_place_colors` and those its in-place texture slots may read
    /// (`TexturePlan::in_place`), whose variables the texture family declares (`input`).
    pub inputs: BTreeMap<u32, crate::pipeline::sym::SampledType>,
    /// The colors of `in_place_colors` whose read a blend the function computes needs in
    /// rasterization order within a draw (`stage_io::extended_unorm_color`, without
    /// the attachment feedback loop). The module requires
    /// `VkFeature::RasterizationOrderColorAttachmentAccess`, so the consumer renders it only in a
    /// subpass that orders its input reads, and reads each of them in place.
    pub ordered_colors: BTreeSet<u32>,
    /// Whether `inputs` are tile images (`TileImageEXT` variables, `SPV_EXT_shader_tile_image`),
    /// read by `OpColorAttachmentReadEXT`, where otherwise they are input attachments
    /// (`LoweringInputs::tile_image_attachments`).
    pub tile_image_inputs: bool,
    /// The function is in a raster order group: its body runs inside this interlock mode's
    /// critical section, called from the entry [`wrap_entry`] builds.
    pub interlock: Option<ExecMode>,
    /// The stage interface's `FragCoord` object, which gives the pixel a color read through a
    /// pushed texture fetches (`texture_fetches`).
    pub fetch_coord: Option<usize>,
    /// The stage interface's `Layer` object, the layer the invocation renders, at which the
    /// function reads each color it fetches through an arrayed element
    /// (`LoweringInputs::arrayed_fetches`) or a 3D one (`LoweringInputs::volume_fetches`); `None`
    /// where it fetches none so, or where the profile cannot declare it, and each such read is at
    /// layer 0, the one layer a pass there renders.
    pub fetch_layer: Option<usize>,
    /// The stage interface's `SampleId` object, at which a function compiled for a multisampled
    /// pipeline (`LoweringInputs::multisampled`) reads each color it fetches: Metal runs such a
    /// function once per covered sample and reads its own sample.
    pub fetch_sample: Option<usize>,
    /// The function reads `[[sample_mask]]` and runs once per covered sample on Metal: its loop
    /// over the covered samples, or why it has none (`coverage`).
    pub coverage: Option<CoveragePlan>,
    /// The function returns a `[[depth(...)]]` output (`StageIoPlan::depth`). Inside an
    /// interlocked body each return records a positive NaN depth as discarded.
    pub depth_output: bool,
    /// Each return runs the pipeline's private alpha test (`StageIoPlan::alpha_test`). Inside an
    /// interlocked body it records a failure as discarded.
    pub alpha_test: bool,
}

impl FragmentPlan {
    /// Some site is predicated, so the entry declares `discarded` and kills at its returns.
    pub fn predicated(&self) -> bool {
        self.discards.values().any(|f| *f == DiscardForm::Predicate)
    }

    /// Some site demotes, so a helper query is `OpIsHelperInvocationEXT`: the `HelperInvocation`
    /// input need not say a demoted invocation is a helper.
    fn demotes(&self) -> bool {
        self.discards.values().any(|f| *f == DiscardForm::Demote)
    }

    /// The function reads the `HelperInvocation` input: before a whole-quad exit of predicated
    /// sites, or to tell a helper where no site demotes.
    fn reads_helper_input(&self) -> bool {
        (self.predicated() && !self.quad_exits.is_empty())
            || (self.tells_helpers() && !self.demotes())
    }

    /// The function tells its helpers from its other invocations ([`is_helper`]).
    fn tells_helpers(&self) -> bool {
        self.helper_queries || self.helper_loops
    }

    /// The function declares `discarded`: a predicated site, or inside an interlocked body a
    /// terminate-form site (which records the discard and returns to the entry) or a depth output
    /// (whose returns record a positive NaN) or the private alpha test (whose returns record its
    /// failure), or a loop over the covered samples with a pass that may be discarded.
    pub fn records_discards(&self) -> bool {
        self.predicated()
            || self.coverage.is_some_and(CoveragePlan::records_discards)
            || (self.interlock.is_some()
                && (self.depth_output
                    || self.alpha_test
                    || self.discards.values().any(|f| *f == DiscardForm::Terminate)))
    }

    fn kill_form(&self) -> KillForm {
        if self.terminate_invocation {
            KillForm::TerminateInvocation
        } else {
            KillForm::Kill
        }
    }

    /// How a return of the entry kills an invocation whose outputs Metal drops, where it can:
    /// `None` inside an interlocked body, whose caller kills after the critical section, and in a
    /// function looping over its covered samples, where a kill would drop every sample's outputs.
    pub(crate) fn return_kill(&self) -> Option<KillForm> {
        let looped = self.coverage.is_some_and(|c| c.looped);
        (self.interlock.is_none() && !looped).then(|| self.kill_form())
    }
}

/// Whether each return of the entry can kill its invocation ([`FragmentPlan::return_kill`]), as the
/// plan says before the body is selected: not inside an interlocked body, nor in a function looping
/// over its covered samples.
pub(crate) fn kills_at_returns(cx: &SelectCx<'_>) -> bool {
    !rog::declared(cx) && !loops_samples(cx)
}

/// Whether the function runs a quad or simdgroup operation whose answer depends on which of
/// its group's lanes are active (`GroupOp::reads_active_lanes`).
fn counts_active_lanes(cx: &SelectCx<'_>) -> bool {
    cx.body.insts.values().any(|inst| match &inst.kind {
        InstKind::Call(call) => matches!(
            &call.callee,
            Callee::Air {
                op: AirIntrinsic::Group(g),
                ..
            } if g.op.reads_active_lanes()
        ),
        _ => false,
    })
}

/// Complete the fragment family's plan once every instruction and parameter is selected: the
/// interlock of a function in a raster order group and the form of each discard site.
pub fn finish(cx: &mut SelectCx<'_>, m: &mut Meter) -> Result<(), Error> {
    cx.families.fragment.tile_image_inputs = cx.inputs.tile_image_attachments;
    // A device may shade a triangle it clips as several, and then a quad a seam crosses runs
    // once per piece: a fragment function's operation over the active lanes sees each piece's
    // (on every device). No clipping splits another stage's groups.
    if cx.stage == Stage::Fragment && counts_active_lanes(cx) {
        cx.precision.insert(PrecisionNote::QuadsSplitByClipping);
    }
    color::note_reads(cx);
    coverage::finish(cx)?;
    let interlock = if rog::declared(cx) {
        Some(rog::mode(cx)?)
    } else {
        None
    };
    let sites: Vec<InstId> = cx.families.fragment.discards.keys().copied().collect();
    let discard::DiscardPlan {
        forms,
        quad_exits,
        counted_before,
        guarded,
    } = discard::plan(cx, &sites, interlock.is_some(), m)?;
    if counted_before {
        cx.precision
            .insert(PrecisionNote::QuadsCountedBeforeDiscard);
    }
    if !quad_exits.is_empty() {
        // The exits' quad swaps are quad operations of the simd family's class.
        let simd = &mut cx.families.simd;
        simd.direct_ops = simd.direct_ops.union(OpBits::QUAD);
        simd.cluster_ops = simd.cluster_ops.union(OpBits::QUAD);
        simd.groups = true;
    }
    // The requirement is the feature alone: a Vulkan 1.3 device has it in core, and below 1.3
    // the description lists it only with its extension.
    let terminate = cx.profile.fields().fragment.terminate_invocation;
    let fp = &mut cx.families.fragment;
    fp.discards = forms;
    fp.quad_exits = quad_exits;
    fp.guarded = guarded;
    fp.terminate_invocation = terminate;
    fp.interlock = interlock;
    Ok(())
}

/// The fragment family's module-scope objects.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    /// The `Private bool discarded` of predicated discards, and of every discard inside an
    /// interlocked body.
    pub discarded: Option<GlobalId>,
    /// The `HelperInvocation` input the whole-quad exits and helper queries where no discard
    /// demotes read.
    pub helper: Option<GlobalId>,
    /// The `Private u32` holding the sample of the loop's pass over the covered samples.
    pub loop_sample: Option<GlobalId>,
    /// The `Private u32` copy of the `SampleMask` input's word, which the entry stores before it
    /// calls the body it wraps, and the body reads for every read of the input.
    pub coverage_copy: Option<GlobalId>,
}

/// Declare the fragment family's module-scope objects and modes: the discard predicate and the
/// interlock mode of a function in a raster order group.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let fp = &plan.families.fragment;
    let mut d = Declared::default();
    if let Some(m) = fp.interlock {
        modes.push(m);
    }
    if fp.records_discards() {
        let bool_ = mb.ty(SType::Bool)?;
        let no = mb.scalar_const(bool_, 0)?;
        d.discarded = Some(mb.plain_global(StorageClass::Private, bool_, Some(no))?);
    }
    if fp.reads_helper_input() {
        let bool_ = mb.ty(SType::Bool)?;
        d.helper = Some(mb.builtin(crate::spv::BuiltIn::HelperInvocation, IoDir::Input, bool_)?);
    }
    d.loop_sample = coverage::declare(mb, plan)?;
    if wraps_body(fp) && sample_mask_input(plan).is_some() {
        let u32_ = mb.uint_ty(32)?;
        let zero = mb.scalar_const(u32_, 0)?;
        d.coverage_copy = Some(mb.plain_global(StorageClass::Private, u32_, Some(zero))?);
    }
    Ok(d)
}

/// Whether the entry is a new function that calls the body ([`wrap_entry`]): an interlocked
/// body, or one looping over the covered samples.
fn wraps_body(fp: &FragmentPlan) -> bool {
    fp.interlock.is_some() || fp.coverage.is_some_and(|c| c.looped)
}

/// The index of the stage interface's `SampleMask` input object, if the function reads it.
pub(crate) fn sample_mask_input(plan: &Plan) -> Option<usize> {
    plan.families.stage_io.objects.iter().position(|o| {
        matches!(
            o,
            stage_io::IoObject::Builtin {
                builtin: crate::spv::BuiltIn::SampleMask,
                dir: IoDir::Input,
                ..
            }
        )
    })
}

/// The index of the stage's `SampleMask` output object, where it has one: the function's sample
/// mask output, or the one the pipeline's private masks write.
pub(super) fn sample_mask_output(plan: &Plan) -> Option<usize> {
    plan.families.stage_io.objects.iter().position(|o| {
        matches!(
            o,
            stage_io::IoObject::Builtin {
                builtin: crate::spv::BuiltIn::SampleMask,
                dir: IoDir::Output,
                ..
            }
        )
    })
}

/// `SampleMask[0]`, the invocation's coverage word, loaded from the input variable in the open
/// block of the entry `fb` builds, and stored in the body's copy where it has one.
pub(super) fn load_coverage(
    fb: &mut FunctionBuilder<'_>,
    plan: &Plan,
    decls: &FamilyDecls,
) -> Result<Option<SValue>, Error> {
    let Some(i) = sample_mask_input(plan) else {
        return Ok(None);
    };
    let Some(g) = decls.stage_io.globals.get(i).copied() else {
        return Err(crate::error::invariant(
            "the coverage input without its variable",
        ));
    };
    let base = fb.module().global_value(g)?;
    let zero = fb.u32_value(0)?;
    let word = fb.access_chain(base, &[zero])?;
    let covered = fb.load(word, MemAccess::default())?;
    if let Some(copy) = decls.fragment.coverage_copy {
        let p = fb.module().global_value(copy)?;
        fb.store(p, covered, MemAccess::default())?;
    }
    Ok(Some(covered))
}

/// Plan a used parameter this family owns (`select::param_family`): a color input. An imageblock
/// input is not implemented.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    if let ParamRole::Imageblock(_) = &b.role {
        return Err(Unsupported::imageblocks(ImageblockCause::FragmentData).into());
    }
    let c = color::select_param(cx, b).map_err(|e| match b.role {
        ParamRole::ColorInput {
            index: AbiInt::Const(color),
            ..
        } => e.at_attachment(Attachment::Color(color)),
        _ => e,
    })?;
    cx.families.fragment.colors.push(c);
    Ok(())
}

/// Plan the entry's loop over the covered samples before its stage interface, which decides how
/// the stage interface reads `[[sample_id]]` and the sample-qualified varyings.
pub fn plan_entry(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    coverage::plan(cx)
}

/// Whether the function's body runs once per covered sample from the entry's loop: its
/// `[[sample_id]]` is the pass's sample, and a sample-qualified varying is interpolated there.
pub fn loops_samples(cx: &SelectCx<'_>) -> bool {
    cx.families.fragment.coverage.is_some_and(|c| c.looped)
}

/// Whether the function reads builtin `builtin`.
pub(crate) fn reads(cx: &SelectCx<'_>, builtin: Builtin) -> bool {
    (cx.entry.ep.params.iter())
        .any(|b| b.role == ParamRole::Builtin(builtin) && coverage::arg_used(cx.body, b.param))
}

/// [`loops_samples`], of the plan.
pub(crate) fn loops(plan: &Plan) -> bool {
    plan.families.fragment.coverage.is_some_and(|c| c.looped)
}

/// Whether the function loops over its covered samples and discards, so that the loop writes the
/// samples it keeps.
pub(crate) fn loop_discards(cx: &SelectCx<'_>) -> bool {
    cx.families
        .fragment
        .coverage
        .is_some_and(|c| c.looped && c.discards)
}

/// Whether the body is a pass over one covered sample that may be discarded: its return then
/// stores the outputs where it was not (`CoveragePlan::records_discards`).
pub(crate) fn passes_may_be_discarded(plan: &Plan) -> bool {
    (plan.families.fragment.coverage).is_some_and(CoveragePlan::records_discards)
}

/// The work before the body, in the function's first block: the reads hoisted there.
pub fn emit_entry(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    // The reads where some of the quad may have left, made here, where every invocation of the
    // quad runs, before any instruction of the body.
    let hoisted: Vec<_> = cx
        .plan
        .families
        .fragment
        .hoisted
        .iter()
        .map(|(&at, &read)| (at, read))
        .collect();
    for (at, read) in hoisted {
        let Some(result) = cx.plan.values.inst(at) else {
            return Err(cx.fail(format!("{at:?} is out of range")));
        };
        let x = crate::lower::stage_io::interpolate(cx, fb, &read)?;
        cx.hold(result, x);
    }
    crate::lower::stage_io::read_interpolants_at_every_sample(cx, fb)?;
    // A looping function's are read before the loop (`coverage::wrap`).
    match loops(cx.plan) {
        true => Ok(()),
        false => {
            let declared = &cx.decl.families.stage_io;
            crate::lower::stage_io::read_planes(fb, &cx.plan.families.stage_io, declared)
        }
    }
}

/// After the entry hooks, where [`emit_entry`] made a read where some of the quad may have left:
/// end the open block, which holds the reads, in an `OpBranch` to a new block, where the body
/// starts. No block of the body then follows the reads' block alone. AMD's LLPC (AMDVLK
/// 2025.Q2.1) records an interpolant read as a non-convergent, read-only call and runs
/// `InstCombine`, which sinks such a call into the one block that uses it when that block follows
/// the call's block alone, before `SimplifyCFG` joins blocks; sunk into the body's control flow,
/// the read's quad derivative sees invocations that have left. The boundary holds against that
/// pass order, not by a rule of the spec, which lets these reads stand anywhere.
pub fn end_entry(cx: &EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let sp = &cx.plan.families.stage_io;
    let reads = !cx.plan.families.fragment.hoisted.is_empty()
        || !(sp.every_sample.is_empty() && sp.planes.is_empty() || loops(cx.plan));
    if reads {
        fb.branch_to_new_block()
    } else {
        Ok(())
    }
}

/// The value of parameter `b` in its lowered representation, read by an instruction or a
/// terminator: a color input's texel (`color::value`).
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    let planned = cx
        .plan
        .families
        .fragment
        .colors
        .iter()
        .find(|c| c.param == b.param)
        .copied();
    match planned {
        Some(c) => color::value(cx, fb, c),
        None => Err(cx.fail(format!("parameter {} has no fragment value", b.param))),
    }
}

/// A bool constant.
fn bool_const(fb: &mut FunctionBuilder<'_>, v: bool) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Bool)?;
    fb.scalar_value(ty, u64::from(v))
}

/// `if c { kill }` in the open block, which stays open after the construct.
pub(crate) fn kill_if(fb: &mut FunctionBuilder<'_>, c: SValue, form: KillForm) -> BResult<()> {
    let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
        fb.kill(form)?;
        Ok(ArmEnd::Exits)
    });
    fb.if_(&mut (), c, arm, None)?;
    Ok(())
}

/// The whole-quad exit before non-quad subgroup operation `at`, where the plan places one: a quad
/// whose four invocations are each discarded or a helper ends, so it is no lane of the operation,
/// as Metal drops such a quad from the simdgroup. The operation runs in a block every invocation
/// executes together, so each quad's invocations are all present. Under predication an invocation
/// is out where its predicate or the `HelperInvocation` input is set; where the sites demote, where
/// `OpIsHelperInvocationEXT` answers it is a helper, as a demoted invocation is.
pub fn emit_quad_exit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
) -> BResult<()> {
    let fp = &cx.plan.families.fragment;
    if !fp.quad_exits.contains(&at) {
        return Ok(());
    }
    let kill = fp.kill_form();
    let out = match fp.predicated() {
        true => {
            let (Some(discarded), Some(helper)) = (
                cx.decl.families.fragment.discarded,
                cx.decl.families.fragment.helper,
            ) else {
                return Err(cx.fail("a whole-quad exit without its predicate and helper input"));
            };
            let p = fb.module().global_value(discarded)?;
            let d = fb.load(p, MemAccess::default())?;
            let p = fb.module().global_value(helper)?;
            let h = fb.load(p, MemAccess::default())?;
            fb.binary(BinOp::LogicalOr, d, h)?
        }
        false => fb.is_helper_invocation()?,
    };
    let mut all = out;
    for dir in [
        QuadDirection::Horizontal,
        QuadDirection::Vertical,
        QuadDirection::Diagonal,
    ] {
        let other = fb.group_quad_swap(out, dir)?;
        all = fb.binary(BinOp::LogicalAnd, all, other)?;
    }
    kill_if(fb, all, kill)
}

/// Whether the calling invocation is a helper, Metal's `quad_is_helper_thread()` and
/// `simd_is_helper_thread()`. In a fragment function where a discard demotes,
/// `OpIsHelperInvocationEXT`, which a demoted invocation answers too; else the `HelperInvocation`
/// input, or'd with a predicated discard's `discarded` (a predicated invocation is no Vulkan
/// helper, and Metal's discarded thread is one). A terminating discard leaves no invocation to ask.
/// No thread of another stage is a helper (measured).
pub fn is_helper(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let fp = &cx.plan.families.fragment;
    if !fp.tells_helpers() {
        return bool_const(fb, false);
    }
    if fp.demotes() {
        return fb.is_helper_invocation();
    }
    let Some(helper) = cx.decl.families.fragment.helper else {
        return Err(cx.fail("a helper query without the helper input"));
    };
    let p = fb.module().global_value(helper)?;
    let h = fb.load(p, MemAccess::default())?;
    if !fp.predicated() && !passes_may_be_discarded(cx.plan) {
        return Ok(h);
    }
    let Some(discarded) = cx.decl.families.fragment.discarded else {
        return Err(cx.fail("a helper query without the predicated discard's predicate"));
    };
    let p = fb.module().global_value(discarded)?;
    let d = fb.load(p, MemAccess::default())?;
    fb.binary(BinOp::LogicalOr, h, d)
}

/// The condition of a side effect a predicated site reaches (`FragmentPlan::guarded`): the
/// invocation was not discarded, `!discarded`. `lower::emit` emits each such side effect under
/// it, with an atomic's result zero where it does not run.
pub fn not_discarded(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let Some(g) = cx.decl.families.fragment.discarded else {
        return Err(cx.fail("a guarded side effect without the predicated discard's predicate"));
    };
    let p = fb.module().global_value(g)?;
    let d = fb.load(p, MemAccess::default())?;
    fb.unary(UnOp::LogicalNot, d)
}

/// Emit the entry's return terminator after `stage_io::emit_return` stored the outputs: a
/// predicated discard kills a discarded invocation, which drops its outputs. An interlocked body
/// only returns; its caller kills after the critical section. A pass over one covered sample only
/// returns too: a kill would end every sample's.
pub fn emit_return(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let fp = &cx.plan.families.fragment;
    if fp.predicated() && fp.return_kill().is_some() {
        let Some(g) = cx.decl.families.fragment.discarded else {
            return Err(cx.fail("a predicated discard without its predicate"));
        };
        let p = fb.module().global_value(g)?;
        let d = fb.load(p, MemAccess::default())?;
        kill_if(fb, d, cx.plan.families.fragment.kill_form())?;
    }
    fb.ret(None)
}

/// The entry-wrapper hook of `lower::emit`: the entry function of finished function `body`. That is
/// `body` itself, except in a raster order group, where it is a new function that runs `body`
/// inside the interlock critical section and kills a discarded invocation after it: `Begin; call
/// body; End; if discarded { kill }; return`; and for a function looping over its covered samples,
/// where it is a new function that runs `body` once per covered sample (`coverage`).
pub fn wrap_entry(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    body: FuncId,
) -> Result<FuncId, Error> {
    let (plan, decls) = (cx.plan, &cx.decl.families);
    let fp = &plan.families.fragment;
    let decl = &decls.fragment;
    let looped = fp.coverage.is_some_and(|c| c.looped);
    match (fp.interlock, looped) {
        (None, false) => return Ok(body),
        (None, true) => return coverage::wrap(cx, mb, body),
        (Some(_), true) => {
            return Err(crate::error::invariant(
                "an interlocked function looping over its covered samples",
            ))
        }
        (Some(_), false) => {}
    }
    let discarded = match (fp.records_discards(), decl.discarded) {
        (true, Some(g)) => Some(g),
        (false, _) => None,
        (true, None) => {
            return Err(crate::error::invariant(
                "an interlocked discard without its predicate",
            ))
        }
    };
    let kill = fp.kill_form();
    let void = mb.ty(SType::Void)?;
    let mut fb = mb.function(void)?;
    // The body reads the coverage from the entry's copy.
    if decl.coverage_copy.is_some() {
        load_coverage(&mut fb, plan, decls)?;
    }
    fb.begin_interlock()?;
    fb.call(body, &[])?;
    fb.end_interlock()?;
    if let Some(g) = discarded {
        let p = fb.module().global_value(g)?;
        let d = fb.load(p, MemAccess::default())?;
        kill_if(&mut fb, d, kill)?;
    }
    fb.ret(None)?;
    Ok(fb.finish()?)
}

/// Select the strategy of instruction `inst` of this family.
pub fn select(cx: &mut SelectCx<'_>, at: InstId, inst: &Inst) -> Result<FragmentStrategy, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Err(cx.invariant("a non-call routed to the fragment family"));
    };
    let op = match &call.callee {
        Callee::Air {
            op: AirIntrinsic::Fragment(op),
            ..
        } => op,
        Callee::Air {
            op: AirIntrinsic::Interpolate(i),
            ..
        } => return interpolate::select(cx, at, i, &call.args),
        _ => return Err(cx.invariant("a call routed to the fragment family is no fragment op")),
    };
    match op {
        Fragment::Discard if cx.stage == Stage::Fragment => {
            // A placeholder until `finish` decides the site's form.
            cx.families
                .fragment
                .discards
                .insert(at, DiscardForm::Terminate);
            Ok(FragmentStrategy::Discard)
        }
        Fragment::Discard => Err(not_lowered()),
        // Canon compiled every map, `float2` and `uint2`, to its decoder.
        Fragment::MapCoordinates { .. } => {
            Err(cx.invariant("a rasterization-rate map call canon compiles reached lowering"))
        }
        Fragment::NumSamples { .. } if cx.stage == Stage::Fragment => {
            num_samples(cx, inst, &call.args)
        }
        Fragment::SamplePosition { .. } if cx.stage == Stage::Fragment => {
            let (&index, rest) = (call.args.split_first())
                .ok_or_else(|| cx.invariant("get_sample_position takes an index"))?;
            if (rest.iter()).any(|&zero| cx.entry.module.int(zero) != Some(0)) {
                return Err(not_lowered());
            }
            let ty = cx
                .value_ty(index)
                .ok_or_else(|| cx.invariant("a sample index without a type"))?;
            cx.lowered_repr(index, ty)?;
            let index =
                (cx.values.id(index)).ok_or_else(|| cx.invariant("a sample index out of range"))?;
            cx.push.insert(PushField::SamplePositions);
            Ok(FragmentStrategy::SamplePosition(index))
        }
        Fragment::NumSamples { .. } | Fragment::SamplePosition { .. } => Err(not_lowered()),
        Fragment::IsHelperThread => {
            if cx.stage == Stage::Fragment {
                cx.families.fragment.helper_queries = true;
            }
            Ok(FragmentStrategy::IsHelperThread)
        }
    }
}

/// `get_num_samples()`: the call with operand 0, as Metal's header spells it, or with none, as it
/// did up to Metal 2.0, is the pipeline's rasterization sample count, read from the
/// `SpecKey::SampleCount` constant. Another operand has no established meaning and is refused.
fn num_samples(
    cx: &mut SelectCx<'_>,
    inst: &Inst,
    args: &[Value],
) -> Result<FragmentStrategy, Error> {
    let read = match args {
        [] => true,
        [operand] => cx.entry.module.int(*operand) == Some(0),
        _ => false,
    };
    if !read {
        return Err(not_lowered());
    }
    let form = form_on(cx.entry, cx.profile, inst.ty)?;
    if !form.is_int() || form.lanes != 1 {
        return Err(cx.invariant("get_num_samples does not return a scalar integer"));
    }
    Ok(FragmentStrategy::NumSamples(form))
}

/// Where sample `index` of the pass lies, from `PushField::SamplePositions`: two samples a word,
/// four words, so the index's low 3 bits name a sample and no other is read. A sixteenth of a small
/// integer is exact.
fn sample_position(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: SValue,
) -> BResult<SValue> {
    let f32_ = fb.f32_ty()?;
    let positions = cx.push_field(fb, PushField::SamplePositions)?;
    let (sixteenths, byte) = sample_sixteenths(fb, positions, index)?;
    let sixteenth = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    };
    let sixteenth = ops::fsplat(fb, sixteenth, 0.0625)?;
    let mut lanes = Vec::with_capacity(2);
    for lane in sixteenths {
        let units = fb.binary(BinOp::BitwiseAnd, lane, byte)?;
        let units = fb.convert(ConvOp::ConvertUToF, units, f32_)?;
        lanes.push(fb.binary(BinOp::FMul, units, sixteenth)?);
    }
    let v2 = fb.module().ty(SType::Vector { elem: f32_, len: 2 })?;
    fb.composite_construct(v2, &lanes)
}

/// The `x` and `y` of sample `index` of the pass, a `u32`, in sixteenths of a pixel from its
/// upper-left corner, each the low byte of a `u32`, and the mask of that byte, from `positions`,
/// the value of `PushField::SamplePositions` ([`sample_position`]).
pub(crate) fn sample_sixteenths(
    fb: &mut FunctionBuilder<'_>,
    positions: SValue,
    index: SValue,
) -> BResult<([SValue; 2], SValue)> {
    let k = |fb: &mut FunctionBuilder<'_>, n: u32| fb.u32_value(n);
    let words = fb.composite_extract(positions, &[0])?;
    let (one, three, seven) = (k(fb, 1)?, k(fb, 3)?, k(fb, 7)?);
    let index = fb.binary(BinOp::BitwiseAnd, index, seven)?;
    let word = fb.binary(BinOp::ShiftRightLogical, index, one)?;
    let word = fb.vector_extract_dynamic(words, word)?;
    let half = fb.binary(BinOp::BitwiseAnd, index, one)?;
    let four = k(fb, 4)?;
    let shift = fb.binary(BinOp::ShiftLeftLogical, half, four)?;
    let sample = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let eight = fb.binary(BinOp::ShiftLeftLogical, one, three)?;
    let y = fb.binary(BinOp::ShiftRightLogical, sample, eight)?;
    let byte = k(fb, 0xff)?;
    Ok(([sample, y], byte))
}

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    s: &FragmentStrategy,
) -> BResult<()> {
    match s {
        FragmentStrategy::Interpolate(read) => {
            let Some(result) = cx.plan.values.inst(at) else {
                return Err(cx.fail(format!("{at:?} is out of range")));
            };
            let x = crate::lower::stage_io::interpolate(cx, fb, read)?;
            cx.define(result, x);
            Ok(())
        }
        // `emit_entry` made the read and holds its value.
        FragmentStrategy::Hoisted => Ok(()),
        FragmentStrategy::AtEverySample(read) => {
            let Some(result) = cx.plan.values.inst(at) else {
                return Err(cx.fail(format!("{at:?} is out of range")));
            };
            let x = crate::lower::stage_io::interpolate_at_every_sample(cx, fb, read)?;
            cx.define(result, x);
            Ok(())
        }
        FragmentStrategy::IsHelperThread => {
            let Some(result) = cx.plan.values.inst(at) else {
                return Err(cx.fail(format!("{at:?} is out of range")));
            };
            let x = is_helper(cx, fb)?;
            cx.define(result, x);
            Ok(())
        }
        FragmentStrategy::NumSamples(form) => {
            let Some(result) = cx.plan.values.inst(at) else {
                return Err(cx.fail(format!("{at:?} is out of range")));
            };
            let u32_ = fb.uint_ty(32)?;
            let c = fb.module().spec(SpecKey::SampleCount, u32_, ConstBits(1))?;
            let x = fb.module().const_value(c)?;
            let x = ops::mask(fb, *form, x)?;
            cx.define(result, x);
            Ok(())
        }
        FragmentStrategy::SamplePosition(index) => {
            let Some(result) = cx.plan.values.inst(at) else {
                return Err(cx.fail(format!("{at:?} is out of range")));
            };
            let index = cx.operand(fb, *index)?;
            let x = sample_position(cx, fb, index)?;
            cx.define(result, x);
            Ok(())
        }
        FragmentStrategy::Discard => {
            let fp = &cx.plan.families.fragment;
            let kill = fp.kill_form();
            let Some(form) = fp.discards.get(&at).copied() else {
                return Err(cx.fail(format!("discard {at:?} has no planned form")));
            };
            match form {
                DiscardForm::Demote => fb.demote(),
                // The rest of the block stays structurally reachable through the construct's
                // false edge, so the kill needs no new CFG node from the structurizer.
                DiscardForm::Terminate if fp.interlock.is_none() => {
                    let yes = bool_const(fb, true)?;
                    kill_if(fb, yes, kill)
                }
                // No terminator may run inside the critical section: record the discard and
                // return to the entry, which kills after `End`.
                DiscardForm::Terminate => {
                    let Some(g) = cx.decl.families.fragment.discarded else {
                        return Err(cx.fail("an interlocked discard without its predicate"));
                    };
                    let yes = bool_const(fb, true)?;
                    let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let p = fb.module().global_value(g)?;
                        let yes = bool_const(fb, true)?;
                        fb.store(p, yes, MemAccess::default())?;
                        fb.ret(None)?;
                        Ok(ArmEnd::Exits)
                    });
                    fb.if_(&mut (), yes, arm, None)?;
                    Ok(())
                }
                DiscardForm::Predicate => {
                    let Some(g) = cx.decl.families.fragment.discarded else {
                        return Err(cx.fail("a predicated discard without its predicate"));
                    };
                    let p = fb.module().global_value(g)?;
                    let yes = bool_const(fb, true)?;
                    fb.store(p, yes, MemAccess::default())
                }
            }
        }
    }
}
