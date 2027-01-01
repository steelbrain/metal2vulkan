//! Selection of the sampling operations: the sampler operand, the level of detail per stage,
//! operand legality per profile, and the texture's use.

use crate::air::abi::{AddressMode, Coordinates, Filter, MipFilter, SamplerState};
use crate::air::intrinsics::{ImageDim, LodMode, TexOp, TexRole, Texture};
use crate::air::ir::{BinOp, Const, Inst, InstId, InstKind, Value, ValueId};
use crate::budget::{tree_bytes, Meter};
use crate::device::requirements::{SubgroupOp, VkFeature, VkLimit, VkProperty};
use crate::device::subgroup::OpBits;
use crate::error::{Capability, Error, Feature, FormatCause, LowerFamily, Unsupported};
use crate::lower::access::handle::{heap_target, static_target, HandleTarget};
use crate::lower::access::AccessPlan;
use crate::lower::select::SelectCx;
use crate::lower::texture::chroma::Bound;
use crate::lower::texture::{
    chosen_texture, texel_conv, AbsentArgument, ImageRef, NullArm, Prelude, Switch, TexelClass,
    TexelConv, TexelForm, TextureStrategy,
};
use crate::memory::handles::{chosen_by_element, Candidate};
use crate::memory::provenance::HandleClass;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{ImageAccess, SamplerRef, SlotClass, SlotRef, Stage};

use super::query;
use super::routine::{Padded, PlaneTaps, Shape};
use super::{
    BiasReach, BindingKey, CubeFootprint, HeapKey, HeapSamplerKey, Lod, MinLevel, Offset, Pixel,
    PixelPosition, SampleOp, Sampling, SlotSamplerKey, Source,
};
use super::{Hoist, Mixed};

fn refuse() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Sampler)).into()
}

/// A bicubic form no Metal reading establishes.
fn bicubic_refused() -> Error {
    Unsupported::not_implemented(Feature::SamplerBicubicFilter).into()
}

/// The operands of a sampling call, by role.
struct Operands<'a> {
    t: &'a Texture,
    args: &'a [Value],
}

impl Operands<'_> {
    fn get(&self, role: TexRole) -> Option<Value> {
        let i = self.t.layout().index(role)?;
        self.args.get(i).copied()
    }
}

/// The value id of an operand (constants included: emission materializes them).
fn id(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    cx.values
        .id(v)
        .ok_or_else(|| cx.invariant("a sampling operand out of the value range"))
}

pub(super) fn konst<'a>(cx: &'a SelectCx<'_>, v: Value) -> Option<&'a Const> {
    let Value::Const(c) = v else { return None };
    cx.entry.module.consts().get(c).map(|k| &k.value)
}

/// How nonzero fragment bias `v`, sampled through `sampler` on a texture of `plane` coordinate
/// components, reaches the level. Through a sampler without a bias of its own, the `Bias` operand
/// as given, the device's sampler's reading of it, but for a constant whose `B` alone is past the
/// device's limit, which the derivatives take. Else (a constexpr sampler with a bias of its
/// own) by Metal's `B` of the bias: through an anisotropic sampler of a 2D plane, the axis
/// gradients; otherwise a constant `B` decides at compile time, by its `f32` sum with the
/// sampler's own bias as the device forms it, and a dynamic bias per invocation. A NaN constant
/// stays on the `Bias` operand, as before.
fn bias_reach(
    cx: &SelectCx<'_>,
    v: Value,
    sampler: SamplerArg,
    plane: u8,
) -> Result<BiasReach, Error> {
    let max_bias_bits = cx.profile.fields().limits.max_sampler_lod_bias_bits;
    if bias_to_metal(sampler)? {
        let past = matches!(konst(cx, v), Some(Const::Float(bits))
            if super::emit::metal_bias_of(f32::from_bits(*bits as u32)).abs()
                > f32::from_bits(max_bias_bits));
        return Ok(match past {
            true => BiasReach::Beyond,
            false => BiasReach::Metal,
        });
    }
    let own = own_bias(sampler)?;
    // A sampler with a bias of its own is a constexpr one, whose state states its anisotropy.
    let Some(state) = sampler.state()? else {
        return Err(cx.invariant("a runtime sampler's own bias"));
    };
    let anisotropic = state.max_anisotropy > 1;
    let either = BiasReach::Either {
        max_bias_bits,
        sampler_bias_bits: own.to_bits(),
    };
    Ok(match (anisotropic, plane == 2) {
        (true, true) => BiasReach::Axes,
        _ => match konst(cx, v) {
            Some(Const::Float(bits)) => {
                let sum = super::emit::metal_bias_of(f32::from_bits(*bits as u32)) + own;
                if sum.abs() > f32::from_bits(max_bias_bits) {
                    BiasReach::Beyond
                } else {
                    BiasReach::Within
                }
            }
            _ => either,
        },
    })
}

/// The bias of `sampler`'s own: a constexpr sampler's `lod_bias`. A runtime sampler, bound or an
/// argument buffer's, has none (an `MTLSamplerDescriptor` states none).
fn own_bias(sampler: SamplerArg) -> Result<f32, Error> {
    Ok(sampler.state()?.map_or(0.0, |s| s.lod_bias.to_f32()))
}

/// Whether fragment bias sampled through `sampler` goes to the device's sampler whole: the
/// sampler has no bias of its own, whose sum with the operand's no measurement has read.
fn bias_to_metal(sampler: SamplerArg) -> Result<bool, Error> {
    Ok(own_bias(sampler)? == 0.0)
}

/// Whether a rule-2 sample's hoisted derivatives give Metal's own sample: a sample of a 2D color
/// texture, not an array, without a bias, a `min_lod_clamp` or a nonzero offset, through samplers
/// whose fragment bias goes to the device's sampler whole ([`bias_to_metal`]: samplers without a
/// bias of their own). The device hands the
/// derivatives to Metal's `gradient2d`, and Metal's implicit sample of a texture chosen per
/// fragment is its sample through `gradient2d` of the coordinate's own derivatives, bit for bit,
/// through constexpr samplers and runtime sampler states of five filter settings, anisotropic among
/// them; through the runtime on MoltenVK the translation gives Metal's words on every quad.
fn hoist_is_metals(
    cx: &SelectCx<'_>,
    h: &Hoist,
    ops: &Operands<'_>,
    samplers: impl IntoIterator<Item = Result<SamplerArg, Error>>,
) -> Result<bool, Error> {
    let shape = ops.t.image;
    let plain_2d = shape.dim == ImageDim::D2 && !shape.array && !shape.depth && !shape.ms;
    let TexOp::Sample { offset, .. } = ops.t.op else {
        return Ok(false);
    };
    // An offset the call does not apply, or a constant zero.
    let unshifted = !offset
        || ops.get(TexRole::Offset).is_some_and(|v| {
            metal_const_offset(cx, v, 2).is_some_and(|k| k.iter().all(|x| *x == 0))
        });
    if h.bias.is_some() || !plain_2d || !unshifted || clamp_value(cx, ops)?.is_some() {
        return Ok(false);
    }
    for s in samplers {
        if !bias_to_metal(s?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `v` as a float constant that is zero (`+0.0`, `-0.0`, or `zeroinitializer`).
fn is_zero_float(cx: &SelectCx<'_>, v: Value) -> bool {
    match konst(cx, v) {
        Some(Const::Null) => true,
        // An `f32` constant's bit pattern; zero with either sign.
        Some(Const::Float(bits)) => bits & 0x7fff_ffff == 0,
        _ => false,
    }
}

/// The sampler a sampling reads: a static one (a runtime slot's or a constexpr sampler, with its
/// coordinates), or an argument buffer's, by its heap handle's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SamplerArg {
    Static(SamplerRef, Coordinates),
    Heap(ValueId),
}

impl SamplerArg {
    /// A constexpr sampler's state; `None` for a runtime slot's and an argument buffer's, whose
    /// state the run alone knows.
    fn state(self) -> Result<Option<SamplerState>, Error> {
        match self {
            SamplerArg::Static(SamplerRef::Constexpr(words), _) => super::state_of(words).map(Some),
            SamplerArg::Static(SamplerRef::Slot(_), _) | SamplerArg::Heap(_) => Ok(None),
        }
    }

    /// The state of a constexpr sampler with Metal's bicubic filter. No other sampler has it: a
    /// `Cubic` descriptor filters as nearest (`docs/RESOURCE-ID.md`).
    fn bicubic(self) -> Result<Option<SamplerState>, Error> {
        Ok(self.state()?.filter(super::bicubic::filters))
    }
}

/// The sampler a static sampler candidate names: a runtime `[[sampler(n)]]` slot (normalized, or
/// pixel by its `SamplerCoordinates` specialization) or a constexpr sampler.
fn sampler_of(cx: &SelectCx<'_>, c: Candidate) -> Result<SamplerArg, Error> {
    match c {
        Candidate::Sampler(n) => Ok(SamplerArg::Static(
            SamplerRef::Slot(n),
            Coordinates::Normalized,
        )),
        Candidate::Constexpr { global, .. } => cx
            .entry
            .static_samplers
            .iter()
            .find(|(g, _)| *g == global)
            .ok_or_else(|| cx.invariant("a constexpr sampler candidate without its state"))
            .and_then(|(_, state)| {
                // The state as Metal reads it, or its refusal.
                let state = super::constexpr::lowered(state)?;
                Ok(SamplerArg::Static(
                    SamplerRef::Constexpr(super::state_words(&state)),
                    state.coordinates,
                ))
            }),
        Candidate::Null | Candidate::Texture(_) => {
            Err(cx.invariant("a sampler operand with a texture candidate"))
        }
        // Its sampling is the absent read before any sampler is read.
        Candidate::Absent => Err(cx.invariant("an absent sampler read as a sampler")),
    }
}

/// The state words of constexpr sampler candidate `c` and the
/// [`SamplerWord`](crate::metal::sampler::SamplerWord) an argument buffer's sampler of its state
/// has: `None` where the word does not hold the state, which has a level bias of its own or Metal's
/// bicubic filter.
pub(crate) fn argument_form(
    cx: &SelectCx<'_>,
    c: Candidate,
) -> Result<Option<([u64; 2], crate::metal::sampler::SamplerWord)>, Error> {
    let sampler = sampler_of(cx, c)?;
    let SamplerArg::Static(SamplerRef::Constexpr(words), _) = sampler else {
        return Err(cx.invariant("a constexpr sampler candidate of another kind"));
    };
    if own_bias(sampler)? != 0.0 || sampler.bicubic()?.is_some() {
        return Ok(None);
    }
    Ok(Some((words, super::constexpr::word(words)?)))
}

/// The level a clamped LOD query outside a fragment function answers through `sampler` before the
/// texture's last level bounds it: a constexpr sampler's from its state, a runtime slot's by the
/// word of its pushed resource ID ([`MinLevel::Slot`]). An argument buffer's sampler states its
/// clamp in no table the function reads: its query answers the first level, one of the answers MSL
/// leaves open.
fn query_min_level(cx: &SelectCx<'_>, sampler: SamplerArg) -> Result<MinLevel, Error> {
    match sampler {
        SamplerArg::Static(SamplerRef::Constexpr(words), _) => Ok(MinLevel::Const(
            super::constexpr::query_min_level(&super::state_of(words)?)?,
        )),
        SamplerArg::Static(SamplerRef::Slot(n), _) => {
            match cx.families.sampler.slots.contains_key(&n) {
                true => Ok(MinLevel::Slot(n)),
                false => Err(cx.invariant("an unplanned sampler slot")),
            }
        }
        SamplerArg::Heap(_) => Ok(MinLevel::Const(0)),
    }
}

/// A sampling call: the instruction, its decoded intrinsic, and its arguments.
#[derive(Clone, Copy)]
struct Call<'a> {
    at: InstId,
    inst: &'a Inst,
    t: &'a Texture,
    args: &'a [Value],
    /// A level query [`query::tied`] names.
    tied: bool,
}

/// Whether instruction `at`, the texture operation `t`, is a level query [`query::tied`] names.
fn tied(cx: &mut SelectCx<'_>, at: InstId, t: &Texture, m: &mut Meter) -> Result<bool, Error> {
    if !matches!(t.op, TexOp::CalculateLod { .. }) || cx.stage != Stage::Fragment {
        return Ok(false);
    }
    if cx.families.sampler.tied.is_none() {
        let found = query::tied(cx.body, m)?;
        m.charge(tree_bytes(found.len(), std::mem::size_of::<InstId>()))?;
        cx.families.sampler.tied = Some(found);
    }
    let found = cx.families.sampler.tied.as_ref();
    Ok(found.is_some_and(|found| found.contains(&at)))
}

/// The candidates of a target: the one candidate, a switch's non-null candidates with the
/// handle it dispatches on, or none for the constant null handle.
fn split(target: HandleTarget) -> (Option<ValueId>, Vec<Candidate>) {
    match target {
        HandleTarget::One(c) => (None, vec![c]),
        HandleTarget::Switch { handle, cands } => (Some(handle), cands),
        HandleTarget::Null => (None, Vec::new()),
    }
}

/// Select sampling call `inst` (sample, gather, or LOD query) decoded as `t`, on texture
/// `texture`. A texture [`chosen_by_element`] is one element of the set-1 arrays,
/// reached by the resource ID of the slot its handle names ([`chosen_texture`]) and sampled as an
/// argument buffer's texture is ([`select_heap_sampling`]); one whose candidates hold no slot's
/// texture reads zero. Another texture of several slots, a sampler with several candidates, and
/// with it a texture sampled through Metal's bicubic filter, whose routine reads one slot's image
/// (`super::bicubic`), is a switch-at-use over every candidate combination. A tangled use cannot
/// sit in a switch-at-use: an implicit-LOD sample
/// becomes an explicit-gradient sample whose gradients (scaled by `2^bias`) are hoisted before the
/// switch (`PrecisionNote::GradFromBias`), and an LOD query, which has no gradient form, evaluates
/// every candidate's query before the switch, at the call's own position with the call's
/// coordinate, and the switch selects one: exact, as each is the query the call makes on that
/// candidate.
pub fn select_sampling(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    t: &Texture,
    args: &[Value],
    texture: HandleTarget,
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let tied = tied(cx, at, t, m)?;
    let call = Call {
        at,
        inst,
        t,
        args,
        tied,
    };
    let ops = Operands { t, args };
    let smp = ops
        .get(TexRole::Sampler)
        .ok_or_else(|| cx.invariant("a sampling call without a sampler"))?;
    // A sampling of the absent texture is the absent read, whatever samples it.
    if texture == HandleTarget::One(Candidate::Absent) {
        return AbsentArgument::select(cx, at, inst);
    }
    let argument = heap_target(cx, smp, HandleClass::Sampler)?;
    let bound = match argument {
        Some(_) => HandleTarget::Null,
        None => static_target(cx, smp, HandleClass::Sampler, m)?,
    };
    if let HandleTarget::Switch { cands, .. } = &texture {
        if !(cands.iter()).any(|c| matches!(c, Candidate::Texture(_))) {
            return AbsentArgument::select(cx, at, inst);
        }
        let tex = ops
            .get(TexRole::Texture)
            .ok_or_else(|| cx.invariant("a sampling call without a texture"))?;
        let quads = (cx.profile.fields().subgroup).quad_instructions(Stage::Fragment);
        let mut alike = |v: Value, m: &mut Meter| cx.alike(v, m);
        if chosen_by_element(&t.op, (tex, cands), quads, &mut alike, m)?
            && !any_bicubic(cx, &bound)?
        {
            let (group, handle) = chosen_texture(cx, (tex, t), cands, m)?;
            let mixed = mixed(cx, call, tex, m)?;
            return select_heap_through(cx, call, (group, handle), mixed, m);
        }
    }
    if let Some(handle) = argument {
        return select_slot_sampler(cx, call, texture, (smp, handle), m);
    }
    let sampler = bound;
    // A sampling through the absent sampler is the absent read too.
    if sampler == HandleTarget::One(Candidate::Absent) {
        return AbsentArgument::select(cx, at, inst);
    }
    if matches!(texture, HandleTarget::Null) {
        // A sample of the null texture (a `null`, `undef`, or `poison` handle; an absent texture
        // argument's observed reads are absent reads) is the null arm alone, zero, as any read of
        // it; it reads no image and has no tangled instruction.
        return null_texture(cx, at, inst);
    }
    if matches!(sampler, HandleTarget::Null) {
        // A texture that may be present sampled through the null sampler (a `null` handle; an
        // absent sampler argument's observed samples, and those of the `undef` Apple's compiler
        // leaves in its place, are absent reads): Metal defines no result and none is measured.
        return Err(refuse());
    }
    if !texture.switched() && !sampler.switched() {
        let (HandleTarget::One(Candidate::Texture(index)), HandleTarget::One(s)) =
            (texture, sampler)
        else {
            return Err(cx.invariant("a sampling operand of the wrong class"));
        };
        let s = sampler_of(cx, s)?;
        return select_slot(cx, call, index, s, None);
    }
    let (tex_handle, textures) = split(texture);
    let (smp_handle, samplers) = split(sampler);
    let mut cands = Vec::with_capacity(textures.len().saturating_mul(samplers.len()));
    for &tc in &textures {
        for &sc in &samplers {
            let lits = [
                tex_handle.map(|_| tc.handle()),
                smp_handle.map(|_| sc.handle()),
            ];
            cands.push((lits.into_iter().flatten().collect(), (tc, sc)));
        }
    }
    let handles = tex_handle.into_iter().chain(smp_handle).collect();
    switch(
        cx,
        call,
        handles,
        cands,
        &samplers,
        |cx, (tc, sc), hoisted| match (tc, sc) {
            (Candidate::Absent, _) | (Candidate::Texture(_), Candidate::Absent) => {
                AbsentArgument::select(cx, at, inst)
            }
            (Candidate::Texture(index), sc) => {
                let s = sampler_of(cx, sc)?;
                select_slot(cx, call, index, s, Some(hoisted))
            }
            _ => Err(cx.invariant("a texture operand with a sampler candidate")),
        },
    )
}

/// Sampling `call` as a switch-at-use on `handles`: an arm for each of `cands`, the handle values
/// that choose it and what `arm` selects its sampling from, told whether the gradients are hoisted
/// before the switch. Every other handle value is the null arm, zero. A tangled use is planned by
/// [`tangled`], and `samplers` are the sampler candidates the prelude's notes read ([`prelude`]).
fn switch<A>(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    handles: Vec<ValueId>,
    cands: Vec<(Vec<u32>, A)>,
    samplers: &[Candidate],
    mut arm: impl FnMut(&mut SelectCx<'_>, A, bool) -> Result<TextureStrategy, Error>,
) -> Result<TextureStrategy, Error> {
    let ops = Operands {
        t: call.t,
        args: call.args,
    };
    let (hoist, queries) = tangled(cx, &ops)?;
    let mut arms = Vec::with_capacity(cands.len());
    for (lits, cand) in cands {
        arms.push((lits, arm(cx, cand, hoist.is_some())?));
    }
    let prelude = prelude(cx, (hoist, queries), &arms, &ops, samplers)?;
    Ok(TextureStrategy::Switch(Box::new(Switch {
        handles,
        arms,
        null: NullArm::Zero(cx.lowered_repr(Value::Inst(call.at), call.inst.ty)?),
        prelude,
    })))
}

/// The sampling `inst` of the null texture: zero, no image read.
fn null_texture(cx: &SelectCx<'_>, at: InstId, inst: &Inst) -> Result<TextureStrategy, Error> {
    Ok(TextureStrategy::Switch(Box::new(Switch {
        handles: Vec::new(),
        arms: Vec::new(),
        null: NullArm::Zero(cx.lowered_repr(Value::Inst(at), inst.ty)?),
        prelude: Prelude::Nothing,
    })))
}

/// Whether some candidate of sampler `target` has Metal's bicubic filter.
fn any_bicubic(cx: &SelectCx<'_>, target: &HandleTarget) -> Result<bool, Error> {
    let cands = match target {
        HandleTarget::One(c) => std::slice::from_ref(c),
        HandleTarget::Switch { cands, .. } => cands,
        HandleTarget::Null => &[],
    };
    for &c in cands {
        if c != Candidate::Absent && sampler_of(cx, c)?.bicubic()?.is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Select sampling call `call` of texture slot `texture` through sampler `smp`, of heap handle
/// `sampler`, an argument buffer's. Several candidate slots that are not one element
/// ([`chosen_by_element`]) are a switch-at-use over them, planned as [`select_sampling`] plans one:
/// such a sampler has no bias of its own, as a runtime sampler slot's has none.
fn select_slot_sampler(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    texture: HandleTarget,
    (smp, sampler): (Value, ValueId),
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let Call {
        at, inst, t, args, ..
    } = call;
    let sampler = SamplerArg::Heap(sampler);
    let (handle, textures) = match texture {
        HandleTarget::Null => return null_texture(cx, at, inst),
        HandleTarget::One(Candidate::Texture(index)) => {
            let one = select_slot(cx, call, index, sampler, None)?;
            // One texture, and the pixels of a quad may name different samplers.
            let mixed = match tangled(cx, &Operands { t, args })? {
                (Some(hoist), _) if !cx.alike(smp, m)? => Mixed::Slopes(hoist),
                _ => Mixed::No,
            };
            return sloped(cx, call, one, (sampler, mixed));
        }
        HandleTarget::One(_) => return Err(cx.invariant("a texture operand of a sampler")),
        HandleTarget::Switch { handle, cands } => (handle, cands),
    };
    let cands = textures.iter().map(|c| (vec![c.handle()], *c)).collect();
    switch(
        cx,
        call,
        vec![handle],
        cands,
        &[],
        |cx, c, hoisted| match c {
            Candidate::Texture(index) => select_slot(cx, call, index, sampler, Some(hoisted)),
            Candidate::Absent => AbsentArgument::select(cx, at, inst),
            _ => Err(cx.invariant("a texture operand with a sampler candidate")),
        },
    )
}

/// How sampling call `ops` sits in a switch-at-use: the gradients a fragment's implicit-LOD sample
/// hoists before the switch, and whether a fragment's LOD query runs every arm's query before it.
fn tangled(cx: &SelectCx<'_>, ops: &Operands<'_>) -> Result<(Option<Hoist>, bool), Error> {
    let t = ops.t;
    let fragment = cx.stage == Stage::Fragment;
    match t.op {
        // Every candidate's query, at the call's own position with the call's coordinate,
        // before the switch, which selects one: of the few textures a query takes no element for,
        // and of the few samplers a function states or a stage binds.
        TexOp::CalculateLod { .. } if fragment => Ok((None, true)),
        TexOp::Sample {
            lod: LodMode::Bias, ..
        } if fragment => {
            let coord = ops
                .get(TexRole::Coord)
                .ok_or_else(|| cx.invariant("a sampling call without a coordinate"))?;
            let bias = match ops.get(TexRole::LodValue) {
                Some(v) if !is_zero_float(cx, v) => Some(id(cx, v)?),
                _ => None,
            };
            let hoist = Hoist {
                coord: id(cx, coord)?,
                lanes: plane(t.image.dim),
                bias,
            };
            Ok((Some(hoist), false))
        }
        _ => Ok((None, false)),
    }
}

/// The prelude of a switch-at-use of `arms` over the sampler candidates `samplers`, the use
/// planned as [`tangled`] answered.
fn prelude(
    cx: &mut SelectCx<'_>,
    (hoist, queries): (Option<Hoist>, bool),
    arms: &[(Vec<u32>, TextureStrategy)],
    ops: &Operands<'_>,
    samplers: &[Candidate],
) -> Result<Prelude, Error> {
    // The gradients are hoisted only for arms that sample with them: an arm through a nearest
    // pixel sampler fetches and needs none.
    let device = arms.iter().any(|(_, s)| {
        matches!(s, TextureStrategy::Sampling(x) if matches!(
            x.op,
            SampleOp::Sample {
                lod: Lod::Hoisted,
                ..
            }
        ))
    });
    let fetched = arms
        .iter()
        .any(|(_, s)| matches!(s, TextureStrategy::ExtendedSample(e) if e.level.implicit()));
    let hoist = hoist.filter(|_| device || fetched);
    // The hoisted derivatives are the whole bias's, but the device's own sample where the sample
    // takes no bias, as Metal's sampler takes it. An arm the shader filters states its own notes.
    if let Some(h) = hoist.as_ref().filter(|_| device) {
        let stated = (samplers.iter()).filter(|c| **c != Candidate::Absent);
        let samplers: Vec<_> = stated.map(|c| sampler_of(cx, *c)).collect();
        note_hoist(cx, h, ops, samplers)?;
    }
    Ok(match hoist {
        Some(h) => Prelude::Gradients(h),
        None if queries => Prelude::Arms,
        None => Prelude::Nothing,
    })
}

/// State what the hoisted derivatives `h` of the sample of `ops` through `samplers` give: Metal's
/// own sample ([`hoist_is_metals`]), the device's, or `PrecisionNote::GradFromBias`.
fn note_hoist(
    cx: &mut SelectCx<'_>,
    h: &Hoist,
    ops: &Operands<'_>,
    samplers: impl IntoIterator<Item = Result<SamplerArg, Error>>,
) -> Result<(), Error> {
    if hoist_is_metals(cx, h, ops, samplers)? {
        cx.families.sampler.device_sampling = true;
    } else {
        cx.precision.insert(PrecisionNote::GradFromBias);
    }
    Ok(())
}

/// Select sampling call `inst` (sample, gather, or LOD query) decoded as `t` on element `handle`
/// of heap group `group` (a texture loaded from an argument buffer): the heap element through a
/// separate heap sampler. The sampler is one constexpr sampler, or one runtime `[[sampler(n)]]`,
/// whose heap sampler binding the consumer writes with the sampler bound at the slot, or a sampler
/// loaded from an argument buffer, whose element of the sampler array of the use the consumer
/// writes with it; a sampler of several static candidates beside a heap image is a switch-at-use
/// over them ([`select_heap_switch`]), and the null sampler has no defined result.
pub fn select_heap_sampling(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    t: &Texture,
    args: &[Value],
    group: u32,
    handle: ValueId,
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let tied = tied(cx, at, t, m)?;
    let call = Call {
        at,
        inst,
        t,
        args,
        tied,
    };
    let tex = (Operands { t, args })
        .get(TexRole::Texture)
        .ok_or_else(|| cx.invariant("a sampling call without a texture"))?;
    // Without quad operations a query stays the device's own.
    let quads = (cx.profile.fields().subgroup).quad_instructions(Stage::Fragment);
    let mixed = match mixed(cx, call, tex, m)? {
        Mixed::Levels if !quads => Mixed::No,
        mixed => mixed,
    };
    select_heap_through(cx, call, (group, handle), mixed, m)
}

/// How the sampling `call` of a texture, `tex`, takes its level where the pixels of a quad may name
/// different ones, or different samplers ([`Mixed`]). A level query's sampler is read for none: its
/// answer is the device's own.
fn mixed(cx: &SelectCx<'_>, call: Call<'_>, tex: Value, m: &mut Meter) -> Result<Mixed, Error> {
    let ops = Operands {
        t: call.t,
        args: call.args,
    };
    let (hoist, queries) = tangled(cx, &ops)?;
    if hoist.is_none() && !queries {
        return Ok(Mixed::No);
    }
    let texture = !cx.alike(tex, m)?;
    let sampler = match (hoist, ops.get(TexRole::Sampler)) {
        (Some(_), Some(s)) => !cx.alike(s, m)?,
        _ => false,
    };
    Ok(match hoist {
        Some(hoist) if texture || sampler => Mixed::Slopes(hoist),
        None if texture => Mixed::Levels,
        _ => Mixed::No,
    })
}

/// Strategy `s` of the sampling `call` through `sampler`, its implicit level taken as `mixed` says
/// ([`Mixed::Slopes`]).
fn sloped(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    mut s: TextureStrategy,
    (sampler, mixed): (SamplerArg, Mixed),
) -> Result<TextureStrategy, Error> {
    let (TextureStrategy::Sampling(x), Mixed::Slopes(hoist)) = (&mut s, mixed) else {
        return Ok(s);
    };
    let implicit = |op: &SampleOp| {
        let lod = |lod: &Lod| matches!(lod, Lod::Implicit { .. });
        matches!(op, SampleOp::Sample { lod: l, .. } if lod(l))
    };
    if implicit(&x.op) {
        let ops = Operands {
            t: call.t,
            args: call.args,
        };
        note_hoist(cx, &hoist, &ops, [Ok(sampler)])?;
        x.mixed = mixed;
    }
    Ok(s)
}

/// [`select_heap_sampling`] of `call`, on element `handle` of heap group `group`, its level taken
/// as `mixed` says.
fn select_heap_through(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    (group, handle): (u32, ValueId),
    mixed: Mixed,
    m: &mut Meter,
) -> Result<TextureStrategy, Error> {
    let Call {
        at, inst, t, args, ..
    } = call;
    let ops = Operands { t, args };
    if mixed == Mixed::Levels {
        reads_quads(cx)?;
    }
    let smp = ops
        .get(TexRole::Sampler)
        .ok_or_else(|| cx.invariant("a sampling call without a sampler"))?;
    let s = match heap_target(cx, smp, HandleClass::Sampler)? {
        Some(h) => SamplerArg::Heap(h),
        None => {
            match static_target(cx, smp, HandleClass::Sampler, m)? {
                // A heap texture sampled through the absent sampler: the absent read.
                HandleTarget::One(Candidate::Absent) => {
                    return AbsentArgument::select(cx, at, inst);
                }
                HandleTarget::One(c) => sampler_of(cx, c)?,
                HandleTarget::Null => return Err(refuse()),
                HandleTarget::Switch {
                    handle: smp_handle,
                    cands,
                } => {
                    let arms = select_heap_switch(cx, call, (group, handle), smp_handle, &cands)?;
                    return Ok(queried(arms, mixed));
                }
            }
        }
    };
    let one = select_heap_arm(cx, call, (group, handle), s, None)?;
    sloped(cx, call, queried(one, mixed), (s, mixed))
}

/// Plan the quad broadcasts of a fragment's LOD query of [`Mixed::Levels`], which
/// need subgroups of the quad class in the fragment stage.
fn reads_quads(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if !(cx.profile.fields().subgroup).quad_instructions(Stage::Fragment) {
        return Err(Unsupported::needs(
            Feature::SubgroupOperations,
            Capability::Property(VkProperty::SubgroupOperation(SubgroupOp::Quad)),
        )
        .into());
    }
    let simd = &mut cx.families.simd;
    simd.direct_ops = simd.direct_ops.union(OpBits::QUAD);
    simd.cluster_ops = simd.cluster_ops.union(OpBits::QUAD);
    simd.groups = true;
    Ok(())
}

/// Strategy `s` with its LOD queries made for each pixel of the quad where `mixed` says so.
fn queried(mut s: TextureStrategy, mixed: Mixed) -> TextureStrategy {
    let of = |s: &mut TextureStrategy| {
        if let TextureStrategy::Sampling(x) = s {
            if mixed == Mixed::Levels && matches!(x.op, SampleOp::Lod { .. }) {
                x.mixed = mixed;
            }
        }
    };
    match &mut s {
        TextureStrategy::Switch(sw) => sw.arms.iter_mut().for_each(|(_, s)| of(s)),
        s => of(s),
    }
    s
}

/// The sampling `call` of element `handle` of heap group `group` through `sampler`; `arm` as
/// [`select_one`] takes it.
fn select_heap_arm(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    (group, handle): (u32, ValueId),
    sampler: SamplerArg,
    arm: Option<bool>,
) -> Result<TextureStrategy, Error> {
    let image = ImageRef::Heap { group, handle };
    let x = select_one(cx, call, image, sampler, arm)?;
    Ok(TextureStrategy::Sampling(Box::new(x)))
}

/// A heap image sampled through a sampler of several static candidates `cands`, chosen by handle
/// `smp_handle` (a table of constexpr samplers read at an index the run knows): a switch-at-use
/// with one arm per candidate, each the heap element's sampling through that sampler
/// ([`select_heap_arm`]), the absent sampler's the absent read, and every other handle value the
/// null arm, zero. A tangled use is planned by [`tangled`].
fn select_heap_switch(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    heap: (u32, ValueId),
    smp_handle: ValueId,
    cands: &[Candidate],
) -> Result<TextureStrategy, Error> {
    let counted = cx.families.sampler.offset_arms;
    if let Some(array) = select_heap_array(cx, call, heap, smp_handle, cands)? {
        return Ok(array);
    }
    // The switch's arms count their own texel-offset arms.
    cx.families.sampler.offset_arms = counted;
    let of = cands.iter().map(|c| (vec![c.handle()], *c)).collect();
    switch(
        cx,
        call,
        vec![smp_handle],
        of,
        cands,
        |cx, c, hoisted| match c {
            Candidate::Absent => AbsentArgument::select(cx, call.at, call.inst),
            c => {
                let s = sampler_of(cx, c)?;
                select_heap_arm(cx, call, heap, s, Some(hoisted))
            }
        },
    )
}

/// A heap image sampled through one of the constexpr samplers `cands`, chosen by handle
/// `smp_handle`, as one sampling through an array of the candidates' samplers
/// (`Source::HeapArray`): its element `smp_handle - first` is exactly the sampler of the candidate
/// of that handle. Where every candidate is a constexpr sampler, their handles consecutive
/// (`first..first + n`); the device indexes an array of samplers by a value that may differ between
/// invocations (`shaderSampledImageArrayNonUniformIndexing`, which the heap's own image array
/// already needs); the use is not tangled; and each candidate's sampling is the same but for its
/// sampler. `None` otherwise. Under the identity domains no set-0 array holds: the sampling reads
/// the set-1 sampler array of its use at the pushed index (`PushField::ConstexprSampler`) of the
/// candidate the handle names (`emit::identity_element`), and only where the sampling reads a float
/// class, without comparison and in normalized coordinates; the switch over the candidates stays
/// for the rest. Samples through Metal's bicubic filter differ by their samplers' addressing, which
/// each states in its own operation, so candidates of different ones are the switch's.
fn select_heap_array(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    heap: (u32, ValueId),
    smp_handle: ValueId,
    cands: &[Candidate],
) -> Result<Option<TextureStrategy>, Error> {
    if cands.len() < 2 || !cx.profile.fields().descriptors.non_uniform_sampled_image {
        return Ok(None);
    }
    if !cands
        .iter()
        .all(|c| matches!(c, Candidate::Constexpr { .. }))
    {
        return Ok(None);
    }
    let ops = Operands {
        t: call.t,
        args: call.args,
    };
    if !matches!(tangled(cx, &ops)?, (None, false)) {
        return Ok(None);
    }
    let mut order = cands.to_vec();
    order.sort_by_key(|c| c.handle());
    let Some(first) = order.first().map(|c| c.handle()) else {
        return Ok(None);
    };
    if order.iter().zip(first..).any(|(c, h)| c.handle() != h) {
        return Ok(None);
    }
    // Each candidate's sampling, as the switch's arm would take it; the heap sampler uses they
    // add are dropped where the array replaces them.
    let before = cx.families.sampler.heap.clone();
    // The array's one sampling emits one candidate's texel-offset arms, which each plans alike.
    let counted = cx.families.sampler.offset_arms;
    let mut arms = Vec::with_capacity(order.len());
    for &c in &order {
        cx.families.sampler.offset_arms = counted;
        let sampler = sampler_of(cx, c)?;
        match select_heap_arm(cx, call, heap, sampler, Some(false))? {
            TextureStrategy::Sampling(x) => arms.push(*x),
            _ => return Ok(None),
        }
    }
    let elements = u32::try_from(arms.len())
        .map_err(|_| cx.invariant("constexpr sampler candidates past u32"))?;
    // A candidate's sampling but for its sampler, whose filters a padded plane's sample through the
    // array reads from the chosen element's word.
    let shape = |x: &Sampling| -> Option<Sampling> {
        let mut y = x.clone();
        let Source::Heap { handle, key } = y.source else {
            return None;
        };
        if matches!(y.op, SampleOp::Sample { .. }) {
            y.padded = y.padded.map(|_| PlaneTaps::Either);
        }
        y.source = Source::Heap {
            handle,
            key: HeapKey {
                sampler: SamplerRef::Slot(0),
                ..key
            },
        };
        Some(y)
    };
    let Some(one) = arms.first().and_then(shape) else {
        return Ok(None);
    };
    if arms.iter().any(|x| shape(x).as_ref() != Some(&one)) {
        return Ok(None);
    }
    let compare = matches!(one.source, Source::Heap { key, .. } if key.compare);
    let float = float_class(cx, call.t, heap.0)?;
    let pixel = !matches!(one.pixel, Pixel::None) || matches!(one.op, SampleOp::PixelFetch { .. });
    if compare || !float || pixel {
        return Ok(None);
    }
    let mut samplers = Vec::with_capacity(arms.len());
    for x in &arms {
        match x.source {
            Source::Heap {
                key:
                    HeapKey {
                        sampler: SamplerRef::Constexpr(words),
                        ..
                    },
                ..
            } => samplers.push(words),
            _ => return Ok(None),
        }
    }
    let array = super::ConstexprArray { first, samplers };
    let arrays = &mut cx.families.sampler.arrays;
    let index = match arrays.iter().position(|a| *a == array) {
        Some(i) => i,
        None => {
            arrays.push(array);
            arrays.len() - 1
        }
    };
    let index =
        u32::try_from(index).map_err(|_| cx.invariant("constexpr sampler arrays past u32"))?;
    let mut x = one;
    if let Some(taps) = x.padded {
        note_plane(cx, &x.op, x.texel, taps);
    }
    let Source::Heap { handle, key } = x.source else {
        return Err(cx.invariant("a heap sampling without its heap source"));
    };
    let key = super::HeapArrayKey {
        group: key.group,
        compare: key.compare,
        array: index,
    };
    x.source = Source::HeapArray {
        handle,
        sampler: smp_handle,
        key,
        pushed: elements,
    };
    cx.families.sampler.heap = before;
    cx.families.sampler.heap_arrays.insert(key);
    Ok(Some(TextureStrategy::Sampling(Box::new(x))))
}

/// Whether heap sampling call `t` of heap group `group` reads a float class: its texel's, or
/// where it reads none (a level query) the group's, where an access states one.
fn float_class(cx: &SelectCx<'_>, t: &Texture, group: u32) -> Result<bool, Error> {
    Ok(match t.texel {
        Some(_) => texel(t, 4)?.1 == TexelClass::Float,
        None => (cx.families.texture.heap.get(&group))
            .and_then(|h| h.texel)
            .is_none_or(|c| c == TexelClass::Float),
    })
}

/// The channel a gather reads: red unless its call names another.
fn channel(component: Option<crate::air::intrinsics::Component>) -> u32 {
    component.map_or(0, |c| c as u32)
}

/// The texel form of a sampling result: `lanes` components of the named texel.
fn texel(t: &Texture, lanes: u8) -> Result<(TexelForm, TexelClass), Error> {
    let x = t.texel.ok_or_else(refuse)?;
    let (conv, class) = texel_conv(x.ty.elem, x.sign)?;
    Ok((TexelForm { conv, lanes }, class))
}

/// The plane coordinate count of a sampled `dim` (a cube samples by a direction).
fn plane(dim: ImageDim) -> u8 {
    match dim {
        ImageDim::D1 | ImageDim::Buffer => 1,
        ImageDim::D2 => 2,
        ImageDim::D3 | ImageDim::Cube => 3,
    }
}

/// A texel offset: absent, zero (dropped), a constant within the device's range, or a dynamic
/// offset. A sample through a nearest constexpr pixel sampler (`centred`) moves its texel's
/// centre. Other accesses take [`dynamic_offset`]. A constant is the value
/// Metal applies for it ([`super::metal_offset`]). A cube takes none: Metal's cube `sample` and
/// `gather` have no offset parameter and SPIR-V admits no offset on a cube image, so a set flag
/// with a nonzero or dynamic offset there (malformed AIR) is `NotRepresentable`.
fn offset(
    cx: &mut SelectCx<'_>,
    ops: &Operands<'_>,
    present: bool,
    lanes: u8,
    centred: bool,
) -> Result<Option<Offset>, Error> {
    let Some(v) = ops.get(TexRole::Offset).filter(|_| present) else {
        return Ok(None);
    };
    let k = metal_const_offset(cx, v, lanes);
    if k.as_ref().is_some_and(|k| k.iter().all(|x| *x == 0)) {
        return Ok(None);
    }
    if ops.t.image.dim == ImageDim::Cube {
        return Err(Unsupported::not_representable(Feature::TexelOffset).into());
    }
    let gather = matches!(ops.t.op, TexOp::Gather { .. });
    let Some(k) = k else {
        if centred {
            return Ok(Some(Offset::Centred(id(cx, v)?)));
        }
        return dynamic_offset(cx, v, lanes, gather).map(Some);
    };
    in_device_range(cx, &k, gather)?;
    Ok(Some(Offset::Const(k)))
}

/// A dynamic texel offset: the `Offset` image operand, which needs `shaderImageGatherExtended`, and
/// on a sample also `maintenance8` (VUID-RuntimeSpirv-Offset-10213). Without them the access takes
/// the offset's arms ([`super::OffsetArms`]): a switch over the values Metal reads on its dynamic
/// lanes, each arm the access with its value as `ConstOffset`, which Vulkan 1.0 admits on every
/// sample and gather. A function whose armed accesses take more than
/// [`super::OFFSET_ARMS_PER_FUNCTION`] arms together is refused as without the arms: a gather
/// `GatherExtended` and a sample `TexelOffset`, naming the missing features. Emission reads the
/// value as Metal does ([`super::metal_offset`]), which lies in Metal's range
/// [`super::METAL_TEXEL_OFFSET`], and Vulkan requires the runtime value, and a constant, within the
/// device's range (VUID-RuntimeSpirv-OpImageSample-06435/06436, gathers 06376/06377), so the
/// device's range must contain all of Metal's. A nearest pixel sampler's fetch adds the offset to
/// the texel coordinate instead (`fetch_offset`), and a constexpr pixel sampler's sample handed its
/// texel's centre to that centre ([`offset`]).
fn dynamic_offset(
    cx: &mut SelectCx<'_>,
    v: Value,
    lanes: u8,
    gather: bool,
) -> Result<Offset, Error> {
    let (lo, hi) = super::METAL_TEXEL_OFFSET;
    in_device_range(cx, &[lo, hi], gather)?;
    let value = id(cx, v)?;
    if offset_features_missing(cx, gather).is_empty() {
        return Ok(Offset::Dynamic(value, None));
    }
    let arms = super::OffsetArms {
        lanes: offset_lanes(cx, v, lanes),
    };
    count_arms(cx, &arms, gather)?;
    Ok(Offset::Dynamic(value, Some(arms)))
}

/// The features a dynamic offset's `Offset` operand needs that the profile lacks: on a gather
/// `shaderImageGatherExtended`, on a sample also `maintenance8`.
fn offset_features_missing(cx: &SelectCx<'_>, gather: bool) -> Vec<Capability> {
    let images = &cx.profile.fields().images;
    [
        (
            gather || images.dynamic_sample_offset,
            VkFeature::Maintenance8,
        ),
        (images.gather_extended, VkFeature::ShaderImageGatherExtended),
    ]
    .into_iter()
    .filter(|(enabled, _)| !enabled)
    .map(|(_, f)| Capability::Feature(f))
    .collect()
}

/// Counts armed offset `arms` among the function's ([`super::OFFSET_ARMS_PER_FUNCTION`]): past
/// the bound the access is refused as without the features the arms stand in for.
fn count_arms(cx: &mut SelectCx<'_>, arms: &super::OffsetArms, gather: bool) -> Result<(), Error> {
    let total = cx.families.sampler.offset_arms.saturating_add(arms.arms());
    if total > super::OFFSET_ARMS_PER_FUNCTION {
        let feature = if gather {
            Feature::GatherExtended
        } else {
            Feature::TexelOffset
        };
        let missing = offset_features_missing(cx, gather);
        return Err(Unsupported::needs_any_of(feature, vec![missing]).into());
    }
    cx.families.sampler.offset_arms = total;
    Ok(())
}

/// How many instructions [`offset_lane`] reads back from one lane of an offset: a chain that sets
/// each lane of a 3D offset, shuffles it and adds constants to it, and no more.
const OFFSET_LANE_STEPS: usize = 16;

/// Each of the `lanes` lanes of dynamic offset `v` as Metal reads it ([`super::metal_offset`])
/// where the IR states it constant, else `None`.
fn offset_lanes(cx: &SelectCx<'_>, v: Value, lanes: u8) -> Vec<Option<i32>> {
    (0..u32::from(lanes))
        .map(|j| {
            let mut steps = OFFSET_LANE_STEPS;
            offset_lane(cx, v, lanes, j, &mut steps).map(super::metal_offset)
        })
        .collect()
}

/// Lane `lane` of `v`, a vector of `n` lanes (a scalar when `n` is 1), where the IR states it
/// constant: a constant's lane, a lane that inserts and shuffles carry from one, or a lane-wise
/// `add`, `sub`, `mul`, `and`, `or` or `xor` of two such lanes, reading at most `steps` more
/// instructions. A shuffle's poison lane is its first source's lane 0, the value the arithmetic
/// family gives it (`lower::arith::chunk`); integer operations wrap at 32 bits, as the lowered
/// operations do, which refines an overflow's poison.
fn offset_lane(cx: &SelectCx<'_>, v: Value, n: u8, lane: u32, steps: &mut usize) -> Option<i32> {
    let Value::Inst(i) = v else {
        return const_lane(cx, v, n, lane);
    };
    *steps = steps.checked_sub(1)?;
    match &cx.body.insts.get(i)?.kind {
        InstKind::InsertElement { vec, elt, idx } if n > 1 => {
            if cx.entry.module.int(*idx)? == u64::from(lane) {
                offset_lane(cx, *elt, 1, 0, steps)
            } else {
                offset_lane(cx, *vec, n, lane, steps)
            }
        }
        InstKind::ShuffleVector { a, b, mask } => {
            let m = mask.get(usize::try_from(lane).ok()?)?.unwrap_or(0);
            // Both sources have one vector type.
            let from_a = match cx.entry.module.types().get(cx.value_ty(*a)?)? {
                crate::air::ir::Type::Vector { len, .. } => *len,
                _ => return None,
            };
            let n = u8::try_from(from_a).ok()?;
            if m < from_a {
                offset_lane(cx, *a, n, m, steps)
            } else {
                offset_lane(cx, *b, n, m - from_a, steps)
            }
        }
        InstKind::BinOp { op, a, b, .. } => {
            let fold: fn(i32, i32) -> i32 = match op {
                BinOp::Add => i32::wrapping_add,
                BinOp::Sub => i32::wrapping_sub,
                BinOp::Mul => i32::wrapping_mul,
                BinOp::And => |x, y| x & y,
                BinOp::Or => |x, y| x | y,
                BinOp::Xor => |x, y| x ^ y,
                _ => return None,
            };
            let x = offset_lane(cx, *a, n, lane, steps)?;
            Some(fold(x, offset_lane(cx, *b, n, lane, steps)?))
        }
        _ => None,
    }
}

/// Lane `lane` of constant `v`, a vector of `n` lanes (a scalar when `n` is 1), when it is an
/// integer (zero for `zeroinitializer`), else `None`: an `undef` or `poison` lane among others.
fn const_lane(cx: &SelectCx<'_>, v: Value, n: u8, lane: u32) -> Option<i32> {
    // Integers are zero-extended bit patterns: the low 32 bits are the value.
    let int = |c: &Const| match c {
        Const::Null => Some(0),
        Const::Int(u) => Some(*u as u32 as i32),
        _ => None,
    };
    match konst(cx, v)? {
        Const::Null => Some(0),
        Const::Aggregate(parts) => {
            let part = parts.get(usize::try_from(lane).ok()?)?;
            int(&cx.entry.module.consts().get(*part)?.value)
        }
        c if n == 1 => int(c),
        _ => None,
    }
}

/// Every offset component in `k` lies in the device's texel offset range (`gather`: the gather
/// range), else `Unsupported{TexelOffset}` naming the first limit it breaks.
fn in_device_range(cx: &SelectCx<'_>, k: &[i32], gather: bool) -> Result<(), Error> {
    let [low, high] = match gather {
        true => [VkLimit::MinTexelGatherOffset, VkLimit::MaxTexelGatherOffset],
        false => [VkLimit::MinTexelOffset, VkLimit::MaxTexelOffset],
    };
    for x in k {
        let limit = if *x < 0 { low } else { high };
        (cx.profile).within(Feature::TexelOffset, limit, u64::from(x.unsigned_abs()))?;
    }
    Ok(())
}

/// The offset of a pixel fetch: absent, zero (dropped), a constant, or dynamic, each the value
/// Metal applies ([`super::metal_offset`]). The fetch adds it to the integer texel coordinate
/// itself, so neither the device's offset range nor `Offset`'s gather-only rule applies.
fn fetch_offset(
    cx: &SelectCx<'_>,
    ops: &Operands<'_>,
    present: bool,
    lanes: u8,
) -> Result<Option<Offset>, Error> {
    let Some(v) = ops.get(TexRole::Offset).filter(|_| present) else {
        return Ok(None);
    };
    Ok(match metal_const_offset(cx, v, lanes) {
        Some(k) if k.iter().all(|x| *x == 0) => None,
        Some(k) => Some(Offset::Const(k)),
        None => Some(Offset::Dynamic(id(cx, v)?, None)),
    })
}

/// The offset Metal applies for constant offset `v` of `lanes` components
/// ([`super::metal_offset`] per component), or `None` when the IR does not state each lane
/// constant ([`offset_lanes`]).
fn metal_const_offset(cx: &SelectCx<'_>, v: Value, lanes: u8) -> Option<Vec<i32>> {
    offset_lanes(cx, v, lanes).into_iter().collect()
}

/// The reference value of a comparison (`compare`), else `None`.
fn compare_ref(
    cx: &SelectCx<'_>,
    ops: &Operands<'_>,
    compare: bool,
) -> Result<Option<ValueId>, Error> {
    if !compare {
        return Ok(None);
    }
    let r = ops
        .get(TexRole::CompareRef)
        .ok_or_else(|| cx.invariant("a comparison without a reference"))?;
    Ok(Some(id(cx, r)?))
}

/// A nonzero `min_lod_clamp`.
fn clamp_value(cx: &SelectCx<'_>, ops: &Operands<'_>) -> Result<Option<ValueId>, Error> {
    match ops.get(TexRole::MinLodClamp) {
        Some(v) if !is_zero_float(cx, v) => Ok(Some(id(cx, v)?)),
        _ => Ok(None),
    }
}

/// A nonzero `min_lod_clamp` as the `MinLod` image operand, which needs `shaderResourceMinLod`.
fn min_lod(cx: &SelectCx<'_>, clamp: Option<ValueId>) -> Result<Option<ValueId>, Error> {
    let Some(v) = clamp else {
        return Ok(None);
    };
    if !cx.profile.fields().images.min_lod {
        return Err(Unsupported::needs(
            Feature::MinLodClamp,
            Capability::Feature(VkFeature::ShaderResourceMinLod),
        )
        .into());
    }
    Ok(Some(v))
}

/// The addressing of a constexpr pixel sampler that reads one texel at level zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NearestPixel {
    /// Every axis clamps to the edge. A plain sample can fetch the clamped texel.
    Edge,
    /// The device applies the address mode. In particular, the border depends on the format.
    Addressed,
}

/// An integer texture is always read nearest, whatever the sampler's filters
/// (`metal::sampler::vk_sampler`). Decide once for the fetch, the coordinate and its offset.
fn nearest_pixel(
    sampler: SamplerArg,
    dim: ImageDim,
    integer: bool,
) -> Result<Option<NearestPixel>, Error> {
    let SamplerArg::Static(SamplerRef::Constexpr(words), Coordinates::Pixel) = sampler else {
        return Ok(None);
    };
    let s = super::state_of(words)?;
    let nearest = integer || (s.min_filter == Filter::Nearest && s.mag_filter == Filter::Nearest);
    if !nearest || s.mip_filter != MipFilter::None || s.max_anisotropy > 1 {
        return Ok(None);
    }
    let axes = match dim {
        ImageDim::D1 => 1,
        ImageDim::D2 => 2,
        ImageDim::D3 => 3,
        ImageDim::Cube | ImageDim::Buffer => return Ok(None),
    };
    let edge = [s.address_s, s.address_t, s.address_r]
        .iter()
        .take(axes)
        .all(|m| *m == AddressMode::ClampToEdge);
    Ok(Some(if edge {
        NearestPixel::Edge
    } else {
        NearestPixel::Addressed
    }))
}

/// Select sampling call `call` of texture slot `index` through static sampler `sampler`: an
/// extended-range sample where the slot's variant binds such a format ([`select_extended`]), else
/// [`select_one`]'s sampling. `arm` is set for an arm of a switch-at-use, whether it reads the
/// gradients its switch hoisted ([`select_one`]).
fn select_slot(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    index: u32,
    sampler: SamplerArg,
    arm: Option<bool>,
) -> Result<TextureStrategy, Error> {
    match crate::lower::texture::extended_range(cx, ImageRef::Slot(index))? {
        Some(form) => select_extended(cx, call, (index, form), sampler, arm),
        None => select_one(cx, call, ImageRef::Slot(index), sampler, arm)
            .map(|x| TextureStrategy::Sampling(Box::new(x))),
    }
}

/// Select sampling call `call` of texture slot `index`, whose variant binds the extended-range
/// format `form`, through `sampler`: Metal's nearest or linear filter, or a gather, of the decoded
/// texels, emulated by fetches of the raw texels on every device (`extended`). Built: a linear
/// padded plane's (`ExtendedRange::linear_padded_plane`), a 2D texture's sample or gradient sample
/// with a `float` or `half` result and its `float` gather, without comparison, with a constant
/// texel offset or none, and no `min_lod_clamp`, through a constexpr sampler with one filter for
/// minification and magnification (nearest or linear), no anisotropy, and any mip filter, or
/// through a runtime sampler slot. Its level is Metal's rule's (`extended::Level`): an explicit
/// level or a kernel's bias exactly, a fragment function's implicit level and explicit gradients by
/// Vulkan's level of detail, recorded (`PrecisionNote::DeviceSampleLevel`).
///
/// Every other form's slot, and an array or a 3D texture's, is one the identity arrays hold no
/// element of (`IdentityCause::TextureState`), refused so where the sampling is one Metal's answer
/// is measured for. What it is not measured for is refused first, by its own cause: a sampling of a
/// form through a constexpr bicubic sampler that the bicubic filter's checks refuse, or of a bfloat
/// or padded form, a gather or an array (`NotImplemented(SamplerBicubicFilter)`), and
/// `NotImplemented(Format)` for a two-plane form's gather or a padded form's `half` one, an LOD
/// query, a comparison, a 1D or cube texture, another form's 3D texture than `BGR10_XR`'s,
/// `BGRA10_XR`'s and their twins', an anisotropic or mixed filter, a constexpr sampler's linear mip
/// filter of a two-plane form or of `RGB10A2Unorm_sRGB`, its level bias of its own or empty clamp,
/// and a dynamic offset.
fn select_extended(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    (index, form): (u32, crate::metal::format::ExtendedRange),
    sampler: SamplerArg,
    arm: Option<bool>,
) -> Result<TextureStrategy, Error> {
    use super::bicubic::TapAddress;
    use super::extended::{Level, LevelAt, Sample, State};
    let Call {
        at, inst, t, args, ..
    } = call;
    let ops = Operands { t, args };
    let shape = t.image;
    let refused = || -> Error { Unsupported::format_use(FormatCause::ExtendedRangeTexture).into() };
    let access = cx
        .families
        .texture
        .slots
        .get(&index)
        .ok_or_else(|| cx.invariant("an unplanned texture slot"))?
        .access;
    // Metal samples only `access::sample` textures.
    if access != crate::air::abi::Access::Sample {
        return Err(refuse());
    }
    let fragment = cx.stage == Stage::Fragment;
    // Where a mip filter's level comes from: an explicit level or a kernel's bias (none, level 0),
    // or a fragment function's implicit level shifted by its bias, or explicit gradients.
    let (has_offset, gather, at_level) = match t.op {
        TexOp::Sample {
            compare: false,
            offset,
            lod: LodMode::Level,
        } => {
            let v = ops
                .get(TexRole::LodValue)
                .ok_or_else(|| cx.invariant("a level sample without a level"))?;
            (offset, None, LevelAt::Explicit(Some(id(cx, v)?)))
        }
        TexOp::Sample {
            compare: false,
            offset,
            lod: LodMode::Bias,
        } => {
            let bias = match ops.get(TexRole::LodValue) {
                Some(v) if !is_zero_float(cx, v) => Some(id(cx, v)?),
                _ => None,
            };
            let at = match fragment {
                true if arm == Some(true) => LevelAt::Hoisted,
                true => LevelAt::Derived { bias, grad: None },
                false => LevelAt::Explicit(bias),
            };
            (offset, None, at)
        }
        TexOp::SampleGrad {
            compare: false,
            offset,
        } => {
            let (dx, dy) = match (ops.get(TexRole::Dpdx), ops.get(TexRole::Dpdy)) {
                (Some(dx), Some(dy)) => (id(cx, dx)?, id(cx, dy)?),
                _ => return Err(cx.invariant("a gradient sample without gradients")),
            };
            let at = LevelAt::Derived {
                bias: None,
                grad: Some((dx, dy)),
            };
            (offset, None, at)
        }
        // A bfloat texture's gather of a component, its taps' reads. So is an extended-range or
        // padded one's, whose `half` result is refused below.
        TexOp::Gather {
            component,
            compare: false,
            offset,
        } if !matches!(form, crate::metal::format::ExtendedRange::Planes { .. }) => {
            let component = channel(component);
            (offset, Some(component), LevelAt::Explicit(None))
        }
        _ => return Err(refused()),
    };
    // A 2D, 2D array or 3D texture's (a 3D one's samples alone: Metal has no 3D gather).
    let volume = shape.dim == ImageDim::D3;
    if !matches!(shape.dim, ImageDim::D2 | ImageDim::D3) || shape.ms || shape.depth {
        return Err(refused());
    }
    if clamp_value(cx, &ops)?.is_some() {
        return Err(refused());
    }
    let offset = match fetch_offset(cx, &ops, has_offset, plane(shape.dim))? {
        None => None,
        Some(Offset::Const(k)) => Some(k),
        Some(_) => return Err(refused()),
    };
    let (texel_form, class) = texel(t, 4)?;
    let half = match texel_form.conv {
        TexelConv::F16 => true,
        TexelConv::F32 => false,
        _ => return Err(refused()),
    };
    // A `BGR10_XR` or `BGRA10_XR` form's (or `_sRGB` twin's) `half` gather rounds each tap as its
    // nearest sample does, with ties away from zero (every lane of 8,192 gathers of each form's 2D
    // and 2D array textures, an Apple M3 Max under macOS 27.0.1). A padded form's is not measured:
    // whether its taps round as its reads (to nearest even) or as its nearest samples.
    let measured = matches!(
        form,
        crate::metal::format::ExtendedRange::Bgr10 { .. }
            | crate::metal::format::ExtendedRange::Bgra10 { .. }
    );
    if gather.is_some() && half && !form.bfloat() && !measured {
        return Err(refused());
    }
    // A 3D texture's samples are measured for those forms alone (the XR mip probe: every lane of
    // 8,192 nearest and linear samples of each form's 3D texture of five levels under a nearest
    // mip filter, `float` and `half`).
    if volume && (shape.array || gather.is_some() || !measured) {
        return Err(refused());
    }
    let cubic = sampler.bicubic()?;
    let slot = cx
        .families
        .texture
        .slots
        .get(&index)
        .ok_or_else(|| cx.invariant("an unplanned texture slot"))?
        .slot;
    if let Some(s) = cubic {
        // Measured on the six `BGR10_XR`, `BGRA10_XR` and two-plane forms' 2D samples alone.
        if form.bfloat() || form.padded() || gather.is_some() || shape.array || volume {
            return Err(bicubic_refused());
        }
        super::bicubic::check(&s, shape.dim, (false, false))?;
        return Err(crate::lower::select::refuse_texture_state(slot));
    }
    // The one slot the identity arrays hold an element of (`texture::identity_class`).
    let plane = form.linear_padded_plane() && !volume && !shape.array;
    // The level a sample reads by its sampler's mip filter (`extended::Level`): a gather reads the
    // base level, as Metal's does.
    let mut level = Level::Base;
    let state = match sampler {
        SamplerArg::Static(SamplerRef::Constexpr(words), _) => {
            let s = super::state_of(words)?;
            let linear = match (s.min_filter, s.mag_filter) {
                (Filter::Linear, Filter::Linear) => true,
                (Filter::Nearest, Filter::Nearest) => false,
                _ => return Err(refused()),
            };
            // A gather follows no filter.
            let linear = linear && gather.is_none();
            if s.max_anisotropy > 1 {
                return Err(refused());
            }
            if gather.is_none() && s.mip_filter != MipFilter::None {
                let Some(stated) = super::extended::Stated::of(&s, form) else {
                    return Err(refused());
                };
                level = Level::Stated {
                    stated,
                    at: at_level,
                };
            }
            let address = [s.address_s, s.address_t]
                .into_iter()
                .map(|m| match m {
                    AddressMode::ClampToEdge => TapAddress::Edge,
                    AddressMode::Repeat => TapAddress::Repeat,
                    AddressMode::MirroredRepeat => TapAddress::Mirror,
                    AddressMode::ClampToZero | AddressMode::ClampToBorder => TapAddress::Border,
                })
                .collect();
            State::Constant {
                linear,
                address,
                border: s.border_color,
                pixel: s.coordinates == Coordinates::Pixel,
            }
        }
        // The function reads the word's filter, coordinates, address modes, and border color. The
        // plane has exactly one level, which every mip filter and clamp selects: the level asked
        // for only chooses between the word's filters.
        SamplerArg::Static(SamplerRef::Slot(n), _) => {
            if gather.is_none() && !matches!(at_level, LevelAt::Explicit(None)) {
                level = Level::Filter { at: at_level };
            }
            State::Slot { sampler: n }
        }
        SamplerArg::Heap(_) => return Err(refused()),
    };
    if !plane {
        return Err(crate::lower::select::refuse_texture_state(slot));
    }
    // A level from derivatives or gradients is Vulkan's level of detail.
    if level.at().is_some_and(LevelAt::takes_slopes) {
        cx.precision.insert(PrecisionNote::DeviceSampleLevel);
    }
    // An offset on an axis that may repeat or mirror is placed by Metal's rule, which reads the
    // base-level size of a view's parent, and the module the bound view's (`sampler::position`).
    let wrapped = offset.as_deref().is_some_and(|o| {
        o.iter().enumerate().any(|(a, k)| {
            *k != 0
                && match &state {
                    State::Constant { address, .. } => address
                        .get(a)
                        .is_some_and(|m| matches!(m, TapAddress::Repeat | TapAddress::Mirror)),
                    State::Slot { .. } => true,
                }
        })
    });
    // The slot's raw texels are fetched, as a read fetches them.
    if let Some(s) = cx.families.texture.slots.get_mut(&index) {
        s.observe(shape, Some(class))?;
        s.uses.read = true;
    }
    if wrapped {
        cx.precision.insert(PrecisionNote::ViewBaseTexelOffset);
    }
    cx.families.arith.converts(form);
    // A linear filter's sum of the decoded taps, and a linear mip filter's blend of two levels, are
    // the device's arithmetic, not Metal's datapath: a constexpr sampler's that filters, and a
    // runtime sampler slot's where the word bound there may filter.
    let filters = match (&state, level) {
        (_, Level::Stated { stated, .. }) if stated.linear => true,
        (State::Constant { linear, .. }, _) => *linear,
        (State::Slot { .. }, _) => gather.is_none(),
    };
    if filters {
        cx.precision.insert(PrecisionNote::BicubicFilterArithmetic);
    }
    let coord = ops
        .get(TexRole::Coord)
        .ok_or_else(|| cx.invariant("a sampling call without a coordinate"))?;
    let sample = Sample {
        texture: index,
        form,
        state,
        gather,
        offset,
        coord: id(cx, coord)?,
        level,
        half,
        result: cx.lowered_repr(Value::Inst(at), inst.ty)?,
    };
    if sample.level.implicit() {
        let value = id(cx, Value::Inst(at))?;
        cx.tangled.insert(value);
        cx.derivatives.insert(value);
    }
    // Its routine, counted once in the module (`routine::Extended`).
    super::routine::note_extended(&mut cx.families.sampler, &sample);
    Ok(TextureStrategy::ExtendedSample(Box::new(sample)))
}

/// The texels sampling `op` through sampler `sampler` reads of a padded plane, by the sampler's
/// filters; `None` for an operation that reads none.
fn plane_taps(op: &SampleOp, sampler: SamplerArg) -> Result<Option<PlaneTaps>, Error> {
    use crate::metal::sampler::SamplerWord;
    Ok(Some(match op {
        SampleOp::Gather {
            component,
            dref: None,
            ..
        } => PlaneTaps::Gather(*component),
        SampleOp::PixelFetch { .. } => PlaneTaps::Nearest,
        SampleOp::Sample { dref: None, .. } => match sampler {
            SamplerArg::Static(SamplerRef::Constexpr(words), _) => {
                match super::constexpr::word(words)?.0 & SamplerWord::LINEAR {
                    0 => PlaneTaps::Nearest,
                    SamplerWord::LINEAR => PlaneTaps::Linear,
                    _ => PlaneTaps::Either,
                }
            }
            SamplerArg::Static(SamplerRef::Slot(_), _) | SamplerArg::Heap(_) => PlaneTaps::Either,
        },
        // A bicubic sample reads zero there (`Bicubic::padded`).
        _ => return Ok(None),
    }))
}

/// Record what sampling `op` of a padded plane through a handle, its texel read as `form`, takes for
/// `taps`: its routine, and the notes of a filter's arithmetic and of a level from gradients, which
/// chooses between two filters.
fn note_plane(cx: &mut SelectCx<'_>, op: &SampleOp, form: Option<TexelForm>, taps: PlaneTaps) {
    if matches!(taps, PlaneTaps::Linear | PlaneTaps::Either) {
        cx.precision.insert(PrecisionNote::BicubicFilterArithmetic);
    }
    let slopes = matches!(
        op,
        SampleOp::Sample {
            lod: Lod::Implicit { .. } | Lod::Grad(..) | Lod::Hoisted,
            ..
        }
    );
    if taps == PlaneTaps::Either && slopes {
        cx.precision.insert(PrecisionNote::DeviceSampleLevel);
    }
    let offset = match op {
        SampleOp::Sample { offset, .. }
        | SampleOp::Gather { offset, .. }
        | SampleOp::PixelFetch { offset } => offset.is_some(),
        _ => false,
    };
    let shape = Shape::Padded(Padded {
        taps,
        half: form.is_some_and(|f| f.conv == TexelConv::F16),
        offset,
    });
    super::routine::note(&mut cx.families.sampler, shape);
}

/// A heap element's `float` sample or gather of a colour texture without a comparison maps an
/// extended-range texture's codes where its word names one (`AccessPlan::heap_extended`).
fn heap_extended(cx: &mut SelectCx<'_>, integer: bool, compare: bool, depth: bool) {
    if !integer && !compare && !depth {
        cx.families.access.reads_float_handles(cx.inputs);
    }
}

/// Select sampling call `inst` (sample, gather, or LOD query) of `image` (a texture slot, or a
/// heap element) through sampler `sampler` (a static one, or an argument buffer's heap sampler),
/// decoded as `t`. `arm` is set for an arm of a switch-at-use: with `Some(true)`, a fragment
/// implicit-LOD sample reads the gradients its switch hoisted, so that the arms share one emulation
/// (SEMANTICS 1012, `Sampling::shared_shape`).
fn select_one(
    cx: &mut SelectCx<'_>,
    call: Call<'_>,
    image: ImageRef,
    sampler: SamplerArg,
    arm: Option<bool>,
) -> Result<Sampling, Error> {
    let hoisted = arm == Some(true);
    let Call {
        at,
        inst,
        t,
        args,
        tied,
    } = call;
    let ops = Operands { t, args };
    let shape = t.image;
    // Metal samples only `access::sample` textures; a heap group of sampled members holds them.
    let sampled = match image {
        ImageRef::Slot(index) => {
            cx.families
                .texture
                .slots
                .get(&index)
                .ok_or_else(|| cx.invariant("an unplanned texture slot"))?
                .access
                == crate::air::abi::Access::Sample
        }
        ImageRef::Heap { group, .. } => {
            cx.families
                .texture
                .heap
                .get(&group)
                .ok_or_else(|| cx.invariant("an unplanned heap group"))?
                .access
                == ImageAccess::Sampled
        }
    };
    if !sampled {
        return Err(refuse());
    }
    if let Some(w) = ops.get(TexRole::DepthWord) {
        // The depth word's only observed value is 1; any other is not modelled.
        if cx.entry.module.int(w) != Some(1) {
            return Err(refuse());
        }
    }
    if shape.dim == ImageDim::Cube && shape.array && !cx.profile.fields().images.cube_array {
        return Err(Unsupported::needs(
            Feature::CubeArray,
            Capability::Feature(VkFeature::ImageCubeArray),
        )
        .into());
    }
    let fragment = cx.stage == Stage::Fragment;
    let lanes = plane(shape.dim);
    // A nearest pixel sampler's sample is an exact fetch of the base level: its level, bias,
    // gradients, and minimum-LOD clamp select nothing (Metal's pixel samplers have no mip filter),
    // so it is not tangled. The texture's numeric type (an LOD query has no texel and never
    // fetches).
    let integer = texel(t, 4).is_ok_and(|(_, class)| class != TexelClass::Float);
    // Metal's bicubic filter: every operation through such a sampler passes its checks.
    let bicubic = sampler.bicubic()?;
    if let Some(b) = &bicubic {
        // Of a depth texture's, a sample's alone is Metal's reading.
        let sampled = matches!(
            t.op,
            TexOp::Sample { compare: false, .. } | TexOp::SampleGrad { compare: false, .. }
        );
        let depth = shape.depth && !sampled;
        super::bicubic::check(b, shape.dim, (depth, integer))?;
    }
    let nearest = nearest_pixel(sampler, shape.dim, integer)?;
    // The consumer makes every sampler normalized, and the shader scales a pixel sampler's
    // coordinates.
    let (mut op, form, class, tangled) = match t.op {
        // A bicubic sample is fetches of the base level: its level, bias, gradients, and fragment
        // derivatives select nothing, so it is not tangled. A `min_lod_clamp` has no Metal
        // reference (Apple's device compiler fails to build the pipeline), and a dynamic offset is
        // not measured.
        TexOp::Sample {
            compare: false,
            offset: has_offset,
            ..
        }
        | TexOp::SampleGrad {
            compare: false,
            offset: has_offset,
        } if bicubic.is_some() => {
            let Some(state) = &bicubic else {
                return Err(bicubic_refused());
            };
            let texture = match image {
                ImageRef::Slot(index) => Bound::Slot(index),
                // Its treatment is by the format its resource ID names.
                ImageRef::Heap { handle, .. }
                    if crate::lower::access::handle::keeps_id(cx, handle) =>
                {
                    Bound::Handle(handle)
                }
                ImageRef::Heap { .. } => return Err(bicubic_refused()),
            };
            if clamp_value(cx, &ops)?.is_some() {
                return Err(bicubic_refused());
            }
            let offset = match fetch_offset(cx, &ops, has_offset, lanes)? {
                None => None,
                Some(Offset::Const(k)) => Some(k),
                Some(_) => return Err(bicubic_refused()),
            };
            let mut b = super::bicubic::plan(state, texture, shape.dim, offset)?;
            b.padded = image.heap() && crate::lower::texture::padded_shape(cx.inputs, shape);
            let (form, class) = texel(t, if shape.depth { 1 } else { 4 })?;
            (SampleOp::Bicubic(b), Some(form), Some(class), false)
        }
        // An LOD query through a bicubic sampler is not measured. (A comparison never reaches
        // here: AIR compares only depth textures, whose comparison `bicubic::check` refuses.)
        TexOp::CalculateLod { .. } if bicubic.is_some() => {
            return Err(bicubic_refused());
        }
        TexOp::Sample {
            compare: false,
            offset: has_offset,
            ..
        }
        | TexOp::SampleGrad {
            compare: false,
            offset: has_offset,
        } if nearest == Some(NearestPixel::Edge) => {
            let off = fetch_offset(cx, &ops, has_offset, lanes)?;
            let (form, class) = texel(t, if shape.depth { 1 } else { 4 })?;
            (
                SampleOp::PixelFetch { offset: off },
                Some(form),
                Some(class),
                false,
            )
        }
        TexOp::Sample {
            compare,
            lod,
            offset: has_offset,
        } => {
            let clamp = clamp_value(cx, &ops)?;
            let value = ops.get(TexRole::LodValue);
            let lod = match lod {
                LodMode::Level => {
                    if clamp.is_some() {
                        // SPIR-V admits `MinLod` only with an implicit level or gradients.
                        return Err(Unsupported::not_implemented(Feature::MinLodClamp).into());
                    }
                    let v = value.ok_or_else(|| cx.invariant("a level sample without a level"))?;
                    Lod::Level(Some(id(cx, v)?))
                }
                // The gradients (and the bias) are the switch-at-use's, hoisted.
                LodMode::Bias if fragment && hoisted => Lod::Hoisted,
                // Metal applies the whole bias; past the device's limit, where Vulkan clamps a
                // `Bias` operand, the sample takes scaled derivatives.
                LodMode::Bias if fragment => {
                    let (bias, reach) = match value {
                        Some(v) if !is_zero_float(cx, v) => {
                            let reach = bias_reach(cx, v, sampler, lanes)?;
                            // Metal's bias is its own fixed-point reading, which Metal's sampler
                            // forms from the `Bias` operand at any bias: the module requires the
                            // device.
                            if reach == BiasReach::Metal {
                                cx.families.sampler.device_sampling = true;
                                cx.note_when(PrecisionNote::CappedLodBias, konst(cx, v).is_none());
                            }
                            (Some(id(cx, v)?), reach)
                        }
                        _ => (None, BiasReach::Within),
                    };
                    if !matches!(reach, BiasReach::Within | BiasReach::Metal) {
                        cx.precision.insert(PrecisionNote::GradFromBias);
                    }
                    Lod::Implicit { bias, reach }
                }
                // Outside a fragment function a sample without a level or gradients reads Metal's
                // default level 0 (MSL 6.13), which its bias shifts and its clamp bounds below:
                // an explicit level.
                LodMode::Bias => {
                    let bias = match value {
                        Some(v) if !is_zero_float(cx, v) => Some(id(cx, v)?),
                        _ => None,
                    };
                    if bias.is_none() && clamp.is_none() {
                        Lod::Level(None)
                    } else {
                        Lod::Base { bias, min: clamp }
                    }
                }
            };
            // `MinLod` rides an implicit level or gradients only.
            let clamp = match lod {
                Lod::Implicit { .. } | Lod::Hoisted => min_lod(cx, clamp)?,
                _ => None,
            };
            let dref = compare_ref(cx, &ops, compare)?;
            let off = offset(cx, &ops, has_offset, lanes, nearest.is_some())?;
            // An armed offset's switch holds no implicit level: the sample takes the fragment's
            // derivatives in its own position as gradients, Metal's bias scaling them
            // (`emit::sample_operands`).
            if matches!(off, Some(Offset::Dynamic(_, Some(_))))
                && matches!(lod, Lod::Implicit { .. })
            {
                cx.precision.insert(PrecisionNote::GradFromBias);
            }
            let (form, class) = texel(t, if shape.depth { 1 } else { 4 })?;
            let tangled = matches!(lod, Lod::Implicit { .. } | Lod::Hoisted);
            (
                SampleOp::Sample {
                    lod,
                    dref,
                    min_lod: clamp,
                    offset: off,
                },
                Some(form),
                Some(class),
                tangled,
            )
        }
        TexOp::SampleGrad {
            compare,
            offset: has_offset,
        } => {
            let clamp = min_lod(cx, clamp_value(cx, &ops)?)?;
            let (dx, dy) = match (ops.get(TexRole::Dpdx), ops.get(TexRole::Dpdy)) {
                (Some(dx), Some(dy)) => (id(cx, dx)?, id(cx, dy)?),
                _ => return Err(cx.invariant("a gradient sample without gradients")),
            };
            let dref = compare_ref(cx, &ops, compare)?;
            let off = offset(cx, &ops, has_offset, lanes, nearest.is_some())?;
            let (form, class) = texel(t, if shape.depth { 1 } else { 4 })?;
            // A cube's gradients are sampled with Metal's footprint, a near-equivalent: an
            // isotropic sampler's as its length, an anisotropic one's as its face gradients, a
            // constexpr sampler's by its state and a runtime or argument buffer's by its word.
            // Where the driver hands the stage's gradients to Metal's `gradientcube` as given, the
            // function hands Metal's own, exactly; through MoltenVK's graphics fixup, the form
            // that fixup hands Metal on the stage's identity.
            let lod = if shape.dim == ImageDim::Cube {
                let anisotropic = sampler.state()?.map(|s| s.max_anisotropy > 1);
                // Vulkan's rule: the device's own reading of the form handed to it
                // (`PrecisionNote::CubeGradientFootprint`).
                let form = match anisotropic {
                    Some(false) => CubeFootprint::Length,
                    Some(true) => CubeFootprint::Face,
                    None => CubeFootprint::Word,
                };
                Lod::CubeGrad(dx, dy, form)
            } else {
                Lod::Grad(dx, dy)
            };
            (
                SampleOp::Sample {
                    lod,
                    dref,
                    min_lod: clamp,
                    offset: off,
                },
                Some(form),
                Some(class),
                false,
            )
        }
        TexOp::Gather {
            component,
            compare,
            offset: has_offset,
        } => {
            let component = channel(component);
            let dref = compare_ref(cx, &ops, compare)?;
            let off = offset(cx, &ops, has_offset, lanes, false)?;
            let (form, class) = texel(t, 4)?;
            (
                SampleOp::Gather {
                    component,
                    dref,
                    offset: off,
                },
                Some(form),
                Some(class),
                false,
            )
        }
        TexOp::CalculateLod { clamped } if fragment => {
            // A switch-at-use runs every arm's query before it and uses each in its arm alone.
            let tied = tied || arm.is_some();
            (SampleOp::Lod { clamped, tied }, None, None, true)
        }
        // MSL leaves `calculate_*_lod` undefined outside a fragment function (MSL 6.13), of every
        // texture; the answer is the one Metal gives.
        TexOp::CalculateLod { clamped } => {
            let min = match clamped {
                true => Some(query_min_level(cx, sampler)?),
                false => None,
            };
            (SampleOp::QueryLevel { min }, None, None, false)
        }
        _ => return Err(cx.invariant("a non-sampling texture operation routed to sampling")),
    };
    let coord = ops
        .get(TexRole::Coord)
        .ok_or_else(|| cx.invariant("a sampling call without a coordinate"))?;
    let layer = match ops.get(TexRole::Layer) {
        Some(v) => Some(id(cx, v)?),
        None => None,
    };
    let compare = matches!(
        op,
        SampleOp::Sample { dref: Some(_), .. } | SampleOp::Gather { dref: Some(_), .. }
    );
    // Pixel coordinates are scaled in the shader: always for a constexpr pixel sampler, and behind
    // the slot's `SamplerCoordinates` specialization for a runtime sampler. Metal reads a cube's
    // coordinate as a direction through a pixel sampler too, as through a normalized one, so a
    // cube's sampler is never scaled.
    let cube = shape.dim == ImageDim::Cube;
    // A 4:2:2 texture's linear sample filters its decoded texels by fetches in the emulated
    // filters' arithmetic (`chroma`): where the function decodes its texture, a `float` 2D colour
    // texture at a slot `LoweringInputs::chroma_pairs` names or reached through a handle under
    // `LoweringInputs::chroma_handles`, and the sampler may magnify linearly.
    let plane = shape.dim == ImageDim::D2 && !shape.array && !shape.ms && !shape.depth;
    let decodes = match image {
        ImageRef::Slot(index) => (cx.families.texture.slots.get(&index))
            .is_some_and(|s| cx.inputs.chroma_pairs.contains(&s.slot)),
        ImageRef::Heap { .. } => cx.inputs.chroma_handles,
    };
    if decodes && plane && !integer && matches!(op, SampleOp::Sample { dref: None, .. }) {
        let nearest = (sampler.state()?).is_some_and(|s| s.mag_filter != Filter::Linear);
        if !nearest {
            cx.precision.insert(PrecisionNote::BicubicFilterArithmetic);
        }
    }
    // A `BGR10_XR_sRGB` texture's sample through a sampler that may filter takes the filter of its
    // decoded texels in the function (`xr_srgb`), at Vulkan's level of detail where the level comes
    // from derivatives: a `float` 2D or 2D array colour texture at a slot
    // `LoweringInputs::xr_srgb_slots` names, at most `xr_srgb::MOST_SITES` of them.
    let colors = shape.dim == ImageDim::D2 && !shape.ms && !integer && !shape.depth;
    let srgb = match image {
        ImageRef::Slot(index) => (cx.families.texture.slots.get(&index)).is_some_and(|s| s.xr_srgb),
        ImageRef::Heap { .. } => false,
    };
    match &op {
        SampleOp::Sample {
            dref: None, lod, ..
        } if srgb && colors => {
            let state = cx.inputs.xr_srgb_state;
            let filters = match sampler {
                SamplerArg::Static(SamplerRef::Constexpr(words), _) => {
                    super::xr_srgb::decodes(super::constexpr::word(words)?.0)
                }
                SamplerArg::Static(SamplerRef::Slot(_), _) => super::xr_srgb::slots_filter(state),
                // The filter in the function branches on the sampler's word, which each invocation
                // may read from another argument buffer: a level from derivatives has no such
                // branch. The sample keeps the device's filter of the codes
                // (`PrecisionNote::SrgbTexelDecode`), as a texture of a handle's does.
                SamplerArg::Heap(_) => false,
            };
            if filters {
                let derived = matches!(lod, Lod::Implicit { .. } | Lod::Hoisted | Lod::Grad(..));
                let filter = &mut cx.families.sampler.decoded_filter;
                let filter = filter.get_or_insert_default();
                filter.state = state;
                filter.sites += 1;
                filter.derived |= derived;
            }
        }
        _ => {}
    }
    // The border a sampler may read past the edge of an extended-range texture the function maps
    // (`border`): a sample's or gather's of a `float` colour texture, no cube.
    let samples = matches!(
        op,
        SampleOp::Sample { dref: None, .. } | SampleOp::Gather { dref: None, .. }
    );
    let colour = samples && !cube && !integer && !shape.depth;
    cx.families.sampler.handle_samplers |= colour && matches!(sampler, SamplerArg::Heap(_));
    let mut border = false;
    if cx.inputs.extended_borders && colour {
        let coded = match image {
            ImageRef::Slot(index) => {
                (cx.families.texture.slots.get(&index)).is_some_and(|s| s.coded)
            }
            ImageRef::Heap { .. } => !AccessPlan::uncoded_handles(cx.inputs),
        };
        let reads = match sampler {
            SamplerArg::Static(SamplerRef::Constexpr(words), _) => {
                super::border::reads_border(super::constexpr::word(words)?.0, lanes)
            }
            SamplerArg::Static(SamplerRef::Slot(_), _) | SamplerArg::Heap(_) => true,
        };
        border = coded && reads;
        cx.families.sampler.borders |= border;
    }
    // A texture of a format Metal holds in two planes, where the function reads its texture so: a
    // `float` 2D colour texture at a slot `LoweringInputs::two_plane_slots` names or reached
    // through a handle under `LoweringInputs::two_plane_handles`. A nearest sample reads Metal's
    // texel, exactly; a sample that may filter linearly takes each plane's own sample (`planes`); a
    // gather reads Metal's texel at each texel of its footprint, exactly; a bicubic sample sums
    // Metal's texels.
    let two_plane = match image {
        ImageRef::Slot(index) => (cx.families.texture.slots.get(&index))
            .is_some_and(|s| cx.inputs.two_plane_slots.contains(&s.slot)),
        ImageRef::Heap { .. } => cx.inputs.two_plane_handles,
    };
    if two_plane && plane && !integer {
        // An `RGB10A8_2P_XR10` texture's alpha plane takes the site's sample or gather again
        // with its operands (`planes::with_alpha`, `planes::alpha_branched`): an armed offset's
        // switch again, whose arms count among the function's.
        match &op {
            SampleOp::Sample {
                dref: None,
                offset: Some(Offset::Dynamic(_, Some(arms))),
                ..
            } => count_arms(cx, arms, false)?,
            SampleOp::Gather {
                dref: None,
                component: 3,
                offset: Some(Offset::Dynamic(_, Some(arms))),
                ..
            } => count_arms(cx, arms, true)?,
            _ => {}
        }
        match &mut op {
            SampleOp::Sample { dref: None, .. } => {
                let nearest = sampler.state()?.is_some_and(|s| {
                    s.min_filter != Filter::Linear && s.mag_filter != Filter::Linear
                });
                if !nearest {
                    cx.precision.insert(PrecisionNote::PlaneSampleConversion);
                }
            }
            SampleOp::Bicubic(b) => b.planes = true,
            _ => {}
        }
    }
    // A padded plane a handle may name: its texels by the sampler's filters, in the routine its
    // sites call (`extended`).
    let padded =
        match image.heap() && !integer && crate::lower::texture::padded_shape(cx.inputs, shape) {
            true => plane_taps(&op, sampler)?,
            false => None,
        };
    if let Some(taps) = padded {
        note_plane(cx, &op, form, taps);
    }
    // An argument buffer's sampler is scaled behind its handle's pixel-coordinate flag.
    let pixel = match sampler {
        _ if matches!(
            op,
            SampleOp::PixelFetch { .. } | SampleOp::Bicubic(_) | SampleOp::QueryLevel { .. }
        ) =>
        {
            Pixel::None
        }
        SamplerArg::Heap(h) if !cube => Pixel::Heap(h),
        SamplerArg::Static(SamplerRef::Slot(n), _) if !cube => Pixel::Spec(n),
        SamplerArg::Static(SamplerRef::Constexpr(_), Coordinates::Pixel) if !cube => Pixel::Always,
        _ => Pixel::None,
    };
    let position = pixel_position(&op, pixel, nearest, integer);
    // A texel's centre is `floor(x) + 0.5`, whose `floor` reads a subnormal `x` as the device
    // does, where Metal's sampler reads its texel from `x` itself: the zero of either sign is
    // texel 0, and a negative subnormal texel -1. So does a pixel fetch's texel `floor(x) + k`,
    // where an offset moves that texel off the edge the clamp sends both to. The note holds where
    // the centre can be the sample's coordinate under a mode that reads texel -1 apart from texel
    // 0 (`centre_denormals`).
    let when = centre_denormals(pixel, position, sampler)?;
    cx.note_when(PrecisionNote::DeviceDenormals, when);
    // So does a centre a dynamic offset moves.
    if matches!(
        op,
        SampleOp::PixelFetch { offset: Some(_) }
            | SampleOp::Sample {
                offset: Some(Offset::Centred(_)),
                ..
            }
    ) {
        cx.precision.insert(PrecisionNote::DeviceDenormals);
    }
    // A `half` texel's NaN is the device's decode, a bicubic sample's taps included: where the
    // bound format may hold one.
    let half = form.is_some_and(|f| f.conv == TexelConv::F16);
    if half {
        cx.precision.insert(PrecisionNote::DeviceNanEncoding);
    }
    // The texture's use: its one shape and texel class, sampled, with comparison.
    let textures = &mut cx.families.texture;
    match image {
        ImageRef::Slot(index) => {
            if let Some(s) = textures.slots.get_mut(&index) {
                s.observe(shape, class)?;
                s.uses.sample = true;
                s.uses.compare |= compare;
            }
        }
        ImageRef::Heap { group, .. } => {
            if let Some(h) = textures.heap.get_mut(&group) {
                h.observe(shape, class)?;
                h.uses.sample = true;
                h.uses.compare |= compare;
            }
        }
    }
    if let SamplerArg::Static(SamplerRef::Slot(n), _) = sampler {
        let Some(s) = cx.families.sampler.slots.get_mut(&n) else {
            return Err(crate::error::invariant("an unplanned sampler slot"));
        };
        s.compare |= compare;
    }
    if let SampleOp::Bicubic(b) = &op {
        match b.texture {
            Bound::Slot(index) => {
                cx.families.sampler.bicubic.insert(index);
            }
            Bound::Handle(_) => cx.families.sampler.bicubic_formats = true,
        }
        // A 2D sample's level below four texels on an axis takes the linear 2D routines.
        let routines: &[_] = if shape.dim == ImageDim::D1 {
            &[super::bicubic::routines::Routine::Line]
        } else {
            &[super::bicubic::routines::Routine::Plane]
        };
        cx.families
            .sampler
            .bicubic_routines
            .extend(routines.iter().copied());
        cx.precision.insert(PrecisionNote::BicubicFilterArithmetic);
    }
    // Every sample, gather and level query goes to the device's own sampler
    // (`VkProperty::DeviceSampling`), whose answers the module records (a level query's level
    // clamped by the device into the sampler's clamp, the descriptor's).
    if matches!(
        op,
        SampleOp::Sample { .. } | SampleOp::Gather { .. } | SampleOp::Lod { .. }
    ) {
        cx.families.sampler.device_sampling = true;
    }
    // An 8-bit sRGB texture the device reads through its own sRGB view. An LOD query reads no
    // texel.
    if form.is_some_and(|f| matches!(f.conv, TexelConv::F16 | TexelConv::F32)) {
        crate::lower::texture::srgb_texels(cx, image, shape)?;
    }
    // A pixel sampler's coordinate reaches the device's sampler over the level-0 size, whose
    // texels at a texel edge or a filter step's edge are the device's arithmetic's on that
    // coordinate (`pixel_note`). An argument buffer's sampler records a note of its own.
    let when = pixel_note(pixel, position);
    let note = match pixel {
        Pixel::Heap(_) => PrecisionNote::ArgumentPixelSamplerScaling,
        _ => PrecisionNote::PixelSamplerScaling,
    };
    cx.note_when(note, when);
    // Whether the access may read one texel of one level, whose `float` texel the device
    // converts from its codes.
    let one_texel = one_texel(&op, sampler, shape.dim == ImageDim::Cube)?;
    // Another `half` access's texel is the device's `float` texel rounded to nearest even: not a
    // bicubic sample's, which rounds its `half` result exactly.
    if half && !matches!(op, SampleOp::Bicubic(_)) {
        cx.precision.insert(PrecisionNote::HalfTexelConversion);
    }
    // A `float` texel that may be one texel's is the device's conversion of its codes: not a
    // bicubic sample's, or an LOD query's; nor a depth comparison's, whose result is no texel.
    if form.is_some_and(|f| f.conv == TexelConv::F32)
        && !compare
        && !matches!(
            op,
            SampleOp::Bicubic(_) | SampleOp::Lod { .. } | SampleOp::QueryLevel { .. }
        )
    {
        crate::lower::texture::float_texel_notes(cx, image, shape, one_texel);
    }
    let source = match (image, sampler) {
        (ImageRef::Slot(texture), SamplerArg::Static(sampler, _)) => {
            let key = BindingKey {
                texture,
                sampler,
                compare,
            };
            cx.families.sampler.combined.insert(key);
            Source::Combined(key)
        }
        (ImageRef::Heap { group, handle }, SamplerArg::Static(sampler, _)) => {
            heap_extended(cx, integer, compare, shape.depth);
            let key = HeapKey {
                group,
                sampler,
                compare,
            };
            cx.families.sampler.heap.insert(key);
            Source::Heap { handle, key }
        }
        // An argument buffer's sampler is read from the sampler array of its use.
        (ImageRef::Heap { group, handle }, SamplerArg::Heap(sampler)) => {
            heap_extended(cx, integer, compare, shape.depth);
            let key = HeapSamplerKey { group, compare };
            cx.families.sampler.heap_samplers.insert(key);
            Source::HeapSampler {
                handle,
                sampler,
                key,
            }
        }
        (ImageRef::Slot(texture), SamplerArg::Heap(sampler)) => {
            let key = SlotSamplerKey { texture, compare };
            cx.families.sampler.slot_samplers.insert(key);
            Source::SlotSampler { key, sampler }
        }
    };
    // A depth comparison, the device's, reads the texture's depth image, which Vulkan may hold
    // clamped (no runtime enables `VK_EXT_depth_range_unrestricted`).
    if shape.depth && compare {
        crate::lower::texture::depth_comparison(cx);
    }
    // Metal places a texel offset on an axis that may repeat or mirror by the base-level size of a
    // view's parent, and the module by the bound view's. A bicubic filter's footprint is the one
    // the module places so.
    if places_wrapped_offset(&op) {
        cx.precision.insert(PrecisionNote::ViewBaseTexelOffset);
    }
    // A cube's explicit gradients handed to the device in a form other than Metal's own: the
    // footprint's note.
    if let SampleOp::Sample {
        lod: Lod::CubeGrad(..),
        ..
    } = &op
    {
        cx.precision.insert(PrecisionNote::CubeGradientFootprint);
    }
    let result = cx.lowered_repr(Value::Inst(at), inst.ty)?;
    let value = id(cx, Value::Inst(at))?;
    if tangled {
        cx.tangled.insert(value);
        cx.derivatives.insert(value);
    }
    let clamp_reference = clamps_reference(cx, compare, sampler)?;
    // Pixel coordinates are scaled by the base level's size, and a pixel fetch clamped by it; an
    // array's fetch asks the image, which has its layer count.
    let sized = match &op {
        SampleOp::PixelFetch { .. } => layer.is_none(),
        _ => pixel != Pixel::None,
    };
    if sized {
        crate::lower::texture::reads_size(cx, image, shape);
    }
    let sampling = Sampling {
        source,
        padded,
        op,
        coord: id(cx, coord)?,
        lanes,
        layer,
        texel: form,
        depth: shape.depth,
        result,
        pixel,
        position,
        cube,
        border,
        clamp_reference,
        mixed: Mixed::No,
    };
    Ok(sampling)
}

/// Whether a fragment function's depth comparison (where `compares`, the device's or the
/// shader's) through `sampler` clamps its reference, as the pipeline's private
/// `fragmentDepthCompareClampMask` says (`LoweringInputs::depth_compare_clamp_mask`; probes on an
/// Apple M3 Max, macOS 27.0.1): bit `s` clamps a
/// comparison through `[[sampler(s)]]`, whichever texture slot it compares, and bit 31 one
/// through any constexpr sampler; the reference is clamped to `[0, 1]`, a NaN taken as 0, for
/// `sample_compare` and `gather_compare` alike. Each comparison's sampler is recorded
/// (`StageIo::depth_compares`); one through an argument buffer's sampler, which no bit names, is
/// refused under a mask other than 0.
fn clamps_reference(
    cx: &mut SelectCx<'_>,
    compares: bool,
    sampler: SamplerArg,
) -> Result<bool, Error> {
    use crate::pipeline::stage_io::DepthCompares;
    if cx.stage != Stage::Fragment || !compares {
        return Ok(false);
    }
    let bit = match sampler {
        SamplerArg::Static(SamplerRef::Slot(n), _) if n < 16 => 1u32 << n,
        SamplerArg::Static(SamplerRef::Slot(_), _) => {
            return Err(cx.invariant("a sampler slot past Metal's 16"))
        }
        SamplerArg::Static(SamplerRef::Constexpr(_), _) => DepthCompares::CONSTEXPR,
        SamplerArg::Heap(_) => DepthCompares::ARGUMENT,
    };
    let mask = cx.inputs.depth_compare_clamp_mask;
    if bit == DepthCompares::ARGUMENT && mask != 0 {
        return Err(Unsupported::not_implemented(Feature::PrivateRenderState(
            crate::error::PrivateRenderField::FragmentDepthCompareClamp,
        ))
        .into());
    }
    let compares = &mut cx.families.stage_io.interface.depth_compares;
    compares.samplers |= bit;
    let clamps = mask & bit != 0;
    if clamps {
        compares.clamped |= bit;
        // The clamp takes a NaN as 0 by `OpIsNan` (`emit::reference`).
        cx.families.arith.tests_nan();
    }
    Ok(clamps)
}

/// Where a sampling through a sampler of pixel coordinates `pixel` hands the device a coordinate
/// scaled by the texture's level-0 size, whose texels the device's sampler decides
/// (`PrecisionNote::PixelSamplerScaling`): the clauses of the arms that do (empty: none). A
/// texel's centre (`position`) is no such coordinate: the device reads exactly Metal's texel from
/// it.
///
/// - A constexpr pixel sampler: always (its exact fetch, `SampleOp::PixelFetch`, reaches here with
///   [`Pixel::None`]).
/// - A runtime sampler slot: where its word states pixel coordinates, and, for a sample at its
///   texel's centre by its word (`SamplerWord::nearest_pixel`, [`PixelPosition::TexelBySpec`]),
///   where that does not hold.
/// - An argument buffer's sampler ([`PrecisionNote::ArgumentPixelSamplerScaling`]): always, since
///   its word, which the specialized module cannot read, may state pixel coordinates (through a
///   linear filter, where its sample's position is [`PixelPosition::TexelByWord`], whose nearest
///   centre's `floor` the note records too: `centre_denormals`).
fn pixel_note(pixel: Pixel, position: PixelPosition) -> bool {
    match (pixel, position) {
        (Pixel::None, _) | (_, PixelPosition::Texel) => false,
        (Pixel::Always | Pixel::Heap(_) | Pixel::Spec(_), _) => true,
    }
}

/// Where a sampling through a sampler of pixel coordinates `pixel` (`sampler`) at
/// `position` may hand the device its texel's centre, `floor(x) + 0.5`, whose `floor` reads a
/// subnormal `x` by the device's float controls (`PrecisionNote::DeviceDenormals`). Metal's
/// sampler reads a negative subnormal as texel -1, and a `floor` that reads it as a zero makes it
/// texel 0: an address mode that reads texel -1 as texel 0 ([`centre_parts`] false: clamp to edge,
/// mirror clamp to edge, mirrored repeat) answers alike. So:
///
/// - a constexpr sampler's centre ([`PixelPosition::Texel`]): where its `s` or `t` mode parts the
///   two texels;
/// - a runtime sampler slot's, where its word may state pixel coordinates (an integer texture's
///   centre, [`PixelPosition::Texel`], or [`PixelPosition::TexelBySpec`]): always, its bound
///   state's modes unknown;
/// - an argument buffer's sampler's ([`PixelPosition::TexelByWord`]): never here;
///   `PrecisionNote::ArgumentPixelSamplerScaling` records it (`pixel_note`).
fn centre_denormals(
    pixel: Pixel,
    position: PixelPosition,
    sampler: SamplerArg,
) -> Result<bool, Error> {
    Ok(match (pixel, position) {
        (Pixel::Spec(_), PixelPosition::Texel | PixelPosition::TexelBySpec) => true,
        (Pixel::Heap(_), _) => false,
        (_, PixelPosition::Texel) => (sampler.state()?)
            .is_none_or(|s| centre_parts(s.address_s) || centre_parts(s.address_t)),
        _ => false,
    })
}

/// Whether address mode `mode` reads texel -1 apart from texel 0 (repeat, clamp to zero, clamp to
/// the border), where a negative subnormal coordinate's centre that a `floor` reads as a zero
/// samples another texel than Metal's sampler; clamp to edge and mirrored repeat read texel -1 as
/// texel 0.
fn centre_parts(mode: AddressMode) -> bool {
    match mode {
        AddressMode::ClampToEdge | AddressMode::MirroredRepeat => false,
        AddressMode::ClampToZero | AddressMode::Repeat | AddressMode::ClampToBorder => true,
    }
}

/// What the device's normalized sampler is handed of the pixel coordinate of `op` through a sampler
/// of pixel coordinates `pixel` (a constexpr nearest pixel sampler `nearest`, of a texture whose
/// texels are `integer` or not):
///
/// - a sample through a constexpr pixel sampler that filters nearest, without a mip filter or
///   anisotropy, or of an integer texture (which every filter reads nearest): its texel's centre;
/// - a sample through a runtime sampler slot: its texel's centre where the slot's word states
///   such a sampler (`SamplerWord::nearest_pixel`), or always of an integer texture;
/// - a sample through an argument buffer's sampler: its texel's centre where the table entry's
///   word states such a sampler (`SamplerWord::nearest_pixel`);
/// - else the quotient: a linear filter's sample, a gather (whose block the device's sampler
///   reads from its own reading of the coordinate, as Metal's does), and a level query.
fn pixel_position(
    op: &SampleOp,
    pixel: Pixel,
    nearest: Option<NearestPixel>,
    integer: bool,
) -> PixelPosition {
    match (op, pixel) {
        (SampleOp::Sample { .. }, Pixel::Always) if nearest.is_some() => PixelPosition::Texel,
        (SampleOp::Sample { .. }, Pixel::Spec(_)) if integer => PixelPosition::Texel,
        (SampleOp::Sample { .. }, Pixel::Spec(_)) => PixelPosition::TexelBySpec,
        (SampleOp::Sample { .. }, Pixel::Heap(_)) => PixelPosition::TexelByWord,
        _ => PixelPosition::Scaled,
    }
}

/// Whether sampling `op` through `sampler` may read one texel of one level: a 2D gather and a
/// pixel fetch always, a sample through a constexpr sampler whose state reads one
/// (`linear::unfiltered`), a runtime or argument buffer's sampler's wherever its word may state
/// one; a cube gather (`cube`: its corner texels are made up), a bicubic sample, and an LOD query
/// never.
fn one_texel(op: &SampleOp, sampler: SamplerArg, cube: bool) -> Result<bool, Error> {
    Ok(match op {
        SampleOp::Gather { .. } => !cube,
        SampleOp::PixelFetch { .. } => true,
        SampleOp::Sample { .. } => (sampler.state()?).is_none_or(|s| super::linear::unfiltered(&s)),
        SampleOp::Bicubic(_) | SampleOp::Lod { .. } | SampleOp::QueryLevel { .. } => false,
    })
}

/// Whether the module places a texel offset of `op` by Metal's rule (`position::offset_dropped`) on
/// an axis that may repeat or mirror: a bicubic filter's footprint, on a constexpr sampler's
/// repeating or mirrored axis.
fn places_wrapped_offset(op: &SampleOp) -> bool {
    use super::bicubic::TapAddress;
    let wraps = |a: &TapAddress| matches!(a, TapAddress::Repeat | TapAddress::Mirror);
    let moved = |o: &[i32]| o.iter().any(|o| *o != 0);
    match op {
        SampleOp::Bicubic(b) => {
            b.offset.as_deref().is_some_and(moved) && b.address.iter().any(wraps)
        }
        _ => false,
    }
}

/// The slot of runtime sampler parameter index `index` of the stage.
pub(super) fn sampler_slot(stage: Stage, index: u32) -> SlotRef {
    SlotRef {
        stage,
        class: SlotClass::Sampler,
        index,
    }
}
