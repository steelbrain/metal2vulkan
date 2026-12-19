//! Which texture slots a fragment module reads only at the fragment's own pixel.
//!
//! A runtime that serves a draw's read of a texture its own render pass renders through a copy
//! (the runtime's `texture/attached_reads.rs`) needs to copy only the texels the draw can read.
//! A fragment reads at its own pixel when every texel access of the slot is an `OpImageFetch` of
//! a single-sampled, non-arrayed 2D image at level 0, with no offset, whose coordinate is, lane
//! for lane, Metal's saturating `uint(x)` of `FragCoord`'s x and y, or that clamped below the
//! image's level-0 size less one (the shader's containment, `lower::texture`'s `clamp_below`,
//! where the device's robustness does not return Metal's out-of-bounds texel; its level clamp
//! `UMin(0, levels - 1)` is level 0).
//!
//! - **The conversion** is the one `lower::arith::math`'s `ToInt` emits for `uint(x)`:
//!   `ConvertFToU(NClamp(x, 0, largest float below 2^32))`, then, where they are emitted, the
//!   maximum selected where `x >= 2^32` and 0 where `x` is a NaN (`lower::arith::nan`'s
//!   `is_nan`: `OpIsNan`, or `(bits(x) & 0x7fffffff) > 0x7f800000`). Its `x` may be
//!   `FragCoord`'s lanes, or the pixel-center form `floor(FragCoord) + 0.5` lowering gives a
//!   `[[position]]` read under sample shading (`lower::stage_io`'s `pixel_center`).
//! - **Why it is the own pixel.** `FragCoord`'s x and y are the shaded location's, a sample's
//!   under sample shading, inside the pixel `[p, p + 1)` (Vulkan's Fragment Shading: "the x and
//!   y components ... hold the location of the sample or the pixel center"); a helper
//!   invocation's are those of a pixel of the 2×2 quad of a shaded one (the quad scope:
//!   "neighboring framebuffer locations"), at most one pixel beside it, so possibly left of or
//!   above the framebuffer. Each is finite, and below `2^24` on a framebuffer narrower and
//!   shorter than `2^24` pixels, which the fact presumes (Metal's largest texture is 16384
//!   pixels a side; a runtime checks its render area): there neither select takes its other
//!   arm, the clamp takes the coordinate to `max(x, 0)`, and the conversion truncates it to
//!   `max(p, 0)`. A bare `OpConvertFToU`, undefined at a helper's negative coordinate, leaves the
//!   slot out.
//! - **The texels read.** A fragment exists only inside its draw's scissors (`[x0, x1)` on an
//!   axis), and a helper beside one, so each read lies in `[max(x0 - 1, 0), x1 + 1)`, or under
//!   the shader's clamp below the level's width `w`,
//!   `[min(max(x0 - 1, 0), w - 1), min(x1 + 1, w))` (a read at or past `w` reads no texel under
//!   the device's robustness). A fragment covers one
//!   pixel where the pass has no fragment shading rate or density map.
//!
//! The test is structural and exact, never a name: a slot qualifies only where every use of each
//! of its bindings (the texture's own, a combined image sampler's or a separate image's of it, or
//! under the identity domains its element of a set-1 image array, below) is one of the operations
//! above, a size, level or sample-count query, which reads no
//! texel, or a load, `OpSampledImage`, `OpImage` or copy that carries the image on to those. A
//! coordinate is traced through copies, bitcasts and conversions between integers of at least 16
//! bits, extracts, shuffles and constructs, and the steps above. Anything else on the way (other
//! arithmetic, a select on another condition, a clamp or limit below `2^24`, a phi, a parameter,
//! a load of another variable, a constant lane) leaves the slot out, as does any other use of its
//! image: a sample, a gather, a storage read or write, a texel pointer, a call, a store, a phi or
//! select of the image.
//!
//! **Under the identity domains** no variable holds one slot's image: a slot's image is the
//! element of its class's set-1 image array (`ResourceKind::Heap`) at the low word of its resource
//! ID, which the slot's `PushField::SlotGuestBase` pushes (`lower::texture`'s `identity_image`):
//! `OpAccessChain(array, CompositeExtract(OpLoad(OpAccessChain(push block, member)), 0))`. Where
//! the stage's pushed fields end with a tail (`lower::push`'s module docs), the ID is that load
//! folded with the tail's test, `OpSelect(test, null, load)` (`lower::push::fold_never_pushed`),
//! the Null constant of its type where the test holds. Each such access chain is a binding of the
//! slot. The ID's parts must go nowhere else: the member's pointer only to its load, the ID only to
//! an extract of its low word or of its word (the high word, which reads no texel) or, as loaded,
//! to that fold, and the low word only to an access chain's first index into such an array or to an
//! equality test (the slot's nil test), which reads no texel. Any other use (a store, a copy,
//! arithmetic, a phi, another select, a call) leaves the slot out, as does a slot whose ID the
//! stage reads from its parameter block in place of its push block (`PushLoc::ArgumentTable`), or
//! whose levels a run of the array holds (`PushField::TextureLevelBase`, a storage slot read at its
//! levels), since those reads reach the array by no binding the analysis follows.
//!
//! - **Why the fold keeps the slot's reads its own.** Where the select takes the Null constant,
//!   the low word is 0: element 0 of the array, the null descriptor of its class, which no texture
//!   owns (`docs/RESOURCE-ID.md`), so no attachment's view, and a fetch through it reads no texel
//!   of any texture. Where it takes the load, the element is the slot's. Either way the select
//!   picks only which image the fetch reads, never where: its condition is no part of the
//!   coordinate, which the trace above follows from `FragCoord` alone. So the fold counts only as
//!   a select of the ID as its member was loaded and the Null constant (`OpConstantNull`), in
//!   either order; a select of the ID with any other value (another constant, another slot's ID),
//!   a select of a select, and a phi leave the slot out.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::budget::Meter;
use crate::error::Error;
use crate::metal::sampler::SamplerWord;
use crate::metal::SamplerAddressMode;
use crate::pipeline::interface::{BoundedPixelRead, PlacedField, PushLoc};
use crate::pipeline::sym::{HandleClass, PushField, ResourceKind, SamplerRef, SlotClass, SlotRef};
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{
    BinOp, ConstKind, Constant, ConvOp, Dim, ExecModel, GlobalKind, GlslOp, ImageOperands,
    ImageQuery, Inst, InstNode, IoDir, SampleForm, Terminator, Type, TypedModule, UnOp,
    ValueOrigin,
};

/// No slot: a value that holds no slot's image.
const NONE: u32 = u32::MAX;

/// The deepest coordinate trace followed; a deeper one leaves its slot out.
const MOST_STEPS: u32 = 32;

/// Deepest coordinate trace for bounded-pixel analysis (handles normalized + clamp chains).
const BOUNDED_STEPS: u32 = 48;

/// Maximum per-axis halo radius (inclusive of helper and linear margins) for bounded shadow copies.
const MAX_BOUNDED_RADIUS: u32 = 64;

/// Maximum scalar integer constant accepted inside offset expressions.
const MAX_CONST_OFFSET: i32 = 1024;

/// Results of fragment own-pixel and bounded-pixel texture slot analysis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StagePixelReads {
    pub own: Vec<u32>,
    pub bounded: Vec<BoundedPixelRead>,
}

/// `2^24`: a framebuffer coordinate lies below it on a framebuffer narrower and shorter than
/// `2^24` pixels, which the fact presumes (the module docs).
const FRAMEBUFFER_BOUND: f32 = 16_777_216.0;

#[cfg(test)]
mod tests;

/// One lane of a traced coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// A float in `[p, p + 1)`, `p` the coordinate on axis 0 (x) or 1 (y) of the pixel a
    /// fragment shades or a helper invocation stands for, finite, at least -1 and below
    /// [`FRAMEBUFFER_BOUND`].
    Pixel(u8),
    /// That pixel's coordinate as a float: `floor` of a [`Lane::Pixel`].
    Floor(u8),
    /// That pixel's coordinate as an integer, `max(p, 0)`.
    Index(u8),
    /// That integer clamped below the bound view's first level's size on its axis:
    /// `UMin(index, size - 1)`.
    Clamped(u8),
    /// The constant `0.5`.
    Half,
    /// Anything else.
    Other,
}

/// The texture slots of fragment module `m` whose every texel read is at the fragment's own pixel
/// (the module docs), sorted; empty for a module of any other stage. `placed` is the stage's push
/// placement's fields (`PushPlacement::fields`), which say where each slot's resource ID is read
/// from under the identity domains.
///
/// It reads each instruction at most three times, whatever the order of the blocks. One pass lists
/// the instructions that carry an image on (a load, `OpSampledImage`, `OpImage` or copy whose
/// result is an image, a sampled image or a pointer to one), and a worklist over that list from
/// the slots' variables, and under the identity domains from the slots' elements, finds every
/// value that holds a slot's image. A second pass judges each use of them, and of the slots'
/// resource IDs, stopping once every slot is out. A third pass places each instruction's result in
/// its block, so a trace finds a defining instruction at once: at the first fetch it traces, or
/// before the first pass where the push block holds a texture slot's resource ID, whose elements
/// the first pass finds by their defining instructions. Each value's slot is a table by value, so
/// finding one is a step whatever the number of images. The list, the table and the places are
/// charged to `meter` while held; what else it holds grows with the coordinates traced and the
/// push block's members alone.
#[cfg(test)]
pub fn own_pixel_textures(
    m: &TypedModule,
    placed: &[PlacedField],
    meter: &mut Meter,
) -> Result<Vec<u32>, Error> {
    Ok(stage_pixel_reads(m, placed, meter)?.own)
}

/// Analyzes fragment module `m` in one pass, returning both strict zero-offset [`own_pixel_textures`]
/// and bounded sampled/offset [`BoundedPixelRead`] slots (mutually disjoint). Empty for any
/// non-fragment stage.
pub fn stage_pixel_reads(
    m: &TypedModule,
    placed: &[PlacedField],
    meter: &mut Meter,
) -> Result<StagePixelReads, Error> {
    if m.entry().model != ExecModel::Fragment {
        return Ok(StagePixelReads::default());
    }
    let mut frag_coord = BTreeSet::new();
    // The slots' variables, and each one's slot.
    let mut seeds: Vec<(Value, u32)> = Vec::new();
    // Under the identity domains: the set-1 image arrays, sampler arrays, and the push block.
    let mut arrays = BTreeSet::new();
    let mut sampler_arrays = BTreeSet::new();
    let mut push_block = None;
    for g in m.globals() {
        match &g.kind {
            GlobalKind::BuiltIn {
                builtin: crate::spv::BuiltIn::FragCoord,
                dir: IoDir::Input,
            } => {
                frag_coord.insert(g.value);
            }
            GlobalKind::PushBlock => push_block = Some(g.value),
            GlobalKind::Resource(slot)
                if matches!(
                    slot.kind,
                    ResourceKind::Heap(HandleClass::Image(_) | HandleClass::SecondPlane(_))
                ) =>
            {
                arrays.insert(g.value);
            }
            GlobalKind::Resource(slot)
                if matches!(slot.kind, ResourceKind::Heap(HandleClass::Sampler { .. })) =>
            {
                sampler_arrays.insert(g.value);
            }
            _ => {}
        }
    }
    // Under the identity domains, each texture slot's resource ID the push block holds, by its
    // member: its slot.
    let pushed: Vec<(u32, u32)> = match (push_block, arrays.is_empty()) {
        (Some(_), false) => (m.push_members().iter())
            .filter_map(|member| match member.field {
                PushField::SlotGuestBase(slot) => Some((member.index, texture_index(slot)?)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let arg_samplers: BTreeSet<u32> = (placed.iter())
        .filter_map(|f| match (f.field, f.loc) {
            (PushField::SlotGuestBase(slot), PushLoc::ArgumentTable { .. })
                if slot.class == SlotClass::Sampler =>
            {
                Some(slot.index)
            }
            _ => None,
        })
        .collect();
    let pushed_samplers: Vec<(u32, SamplerBinding)> = match push_block {
        Some(_) => (m.push_members().iter())
            .filter_map(|member| match member.field {
                PushField::SlotGuestBase(slot)
                    if slot.class == SlotClass::Sampler && !arg_samplers.contains(&slot.index) =>
                {
                    Some((member.index, SamplerBinding::Slot(slot.index)))
                }
                PushField::ConstexprSampler(c) => {
                    Some((member.index, SamplerBinding::Constexpr(c.sampler)))
                }
                _ => None,
            })
            .collect(),
        None => Vec::new(),
    };
    let slots: BTreeSet<u32> = (seeds.iter().map(|&(_, slot)| slot))
        .chain(pushed.iter().map(|&(_, slot)| slot))
        .collect();
    if slots.is_empty() {
        return Ok(StagePixelReads::default());
    }
    // A slot whose resource ID the stage reads from its parameter block, or whose levels a run of
    // a set-1 array holds, reaches the array by no binding the analysis follows (the module docs).
    let mut own_out: BTreeSet<u32> = (placed.iter())
        .filter_map(|f| match (f.field, f.loc) {
            (PushField::SlotGuestBase(slot), PushLoc::ArgumentTable { .. })
            | (PushField::TextureLevelBase(slot), _) => texture_index(slot),
            _ => None,
        })
        .filter(|slot| slots.contains(slot))
        .collect();
    let mut bounded_out = own_out.clone();
    let mut bounded_acc: BTreeMap<u32, BoundedAcc> = BTreeMap::new();
    // The places come first where the first pass finds the slots' elements by their definitions.
    let mut places: Option<Vec<u32>> = None;
    if !pushed.is_empty() {
        places = Some(placed_results(m, meter)?);
    }
    let ids = Ids {
        m,
        push_block,
        arrays: &arrays,
        pushed: &pushed,
    };
    // Each value that holds a slot's image, by value: its slot, or `NONE`.
    let table = 4 * m.values().len();
    meter.charge(table)?;
    let mut carried = vec![NONE; m.values().len()];
    for &(v, slot) in &seeds {
        if let Some(c) = carried.get_mut(v.index()) {
            *c = slot;
        }
    }
    // Then what carries one on: a load, `OpSampledImage`, `OpImage` or copy of it, whose result
    // holds an image, found from the instructions that carry one on, by the value each takes it
    // from, whatever the order of the blocks.
    // Under the identity domains a slot's element of a set-1 array is a binding of the slot.
    let mut carriers: Vec<(Value, Value)> = Vec::new();
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        if let (Some(r), Some(from)) = (n.result, carried_on(&n.inst)) {
            if holds_image(m, r)? {
                carriers.push((from, r));
            }
        }
        let element = ids.element_of(places.as_deref().unwrap_or(&[]), &n.inst)?;
        if let (Some(r), Some(slot)) = (n.result, element) {
            if holds_image(m, r)? {
                if let Some(c) = carried.get_mut(r.index()) {
                    *c = slot;
                }
                seeds.push((r, slot));
            }
        }
    }
    let listed = std::mem::size_of_val(carriers.as_slice());
    meter.charge(listed)?;
    carriers.sort_unstable();
    let mut work = seeds;
    while let Some((v, slot)) = work.pop() {
        let start = carriers.partition_point(|&(from, _)| from < v);
        let from_v = carriers
            .iter()
            .skip(start)
            .take_while(|&&(from, _)| from == v);
        for &(_, r) in from_v {
            if let Some(c) = carried.get_mut(r.index()).filter(|c| **c == NONE) {
                *c = slot;
                work.push((r, slot));
            }
        }
    }
    drop(carriers);
    meter.release(listed);
    let mut memo = HashMap::new();
    let mut bound_memo = HashMap::new();
    let mut used = Vec::new();
    let mut id_uses = Vec::new();
    let slot_of = |v: Value| carried.get(v.index()).copied().filter(|&slot| slot != NONE);
    'blocks: for b in m.blocks() {
        // A phi or a return of the image leaves its slot out, as does a phi of a resource ID's
        // part or any terminator's use of one.
        let merged = b
            .phis
            .iter()
            .flat_map(|phi| phi.incoming.iter().map(|(v, _)| *v));
        let returned = match &b.term {
            Terminator::ReturnValue(v) => Some(*v),
            _ => None,
        };
        for slot in merged.clone().chain(returned).filter_map(slot_of) {
            own_out.insert(slot);
            bounded_out.insert(slot);
        }
        if !pushed.is_empty() {
            id_uses.extend(merged);
            b.term.for_each_value(|v| id_uses.push(v));
            for v in id_uses.drain(..) {
                if let Some((_, slot)) = ids.part(places.as_deref().unwrap_or(&[]), v)? {
                    own_out.insert(slot);
                    bounded_out.insert(slot);
                }
            }
        }
        for n in &b.insts {
            n.inst.for_each_value(|v| {
                if let Some(slot) = slot_of(v) {
                    used.push((v, slot));
                }
                if !pushed.is_empty() {
                    id_uses.push(v);
                }
            });
            for v in id_uses.drain(..) {
                let places = places.as_deref().unwrap_or(&[]);
                if let Some((part, slot)) = ids.part(places, v)? {
                    if !ids.goes_on(places, part, v, &n.inst)? {
                        own_out.insert(slot);
                        bounded_out.insert(slot);
                    }
                }
            }
            for (v, slot) in used.drain(..) {
                match use_of(n, v) {
                    Use::NoTexel => {}
                    Use::Elsewhere => {
                        own_out.insert(slot);
                        bounded_out.insert(slot);
                    }
                    Use::Fetch { coord, ops } => {
                        if own_out.contains(&slot) && bounded_out.contains(&slot) {
                            continue;
                        }
                        if places.is_none() {
                            places = Some(placed_results(m, meter)?);
                        }
                        let place_slice = places.as_deref().unwrap_or(&[]);
                        let mut was_own = false;
                        if !own_out.contains(&slot) {
                            let trace = Trace {
                                m,
                                frag_coord: &frag_coord,
                                carried: &carried,
                                slot,
                                places: place_slice,
                            };
                            was_own = trace.fetch_at_own_pixel(v, coord, ops, &mut memo)?;
                            if !was_own {
                                own_out.insert(slot);
                            }
                        }
                        if !bounded_out.contains(&slot) {
                            if was_own {
                                bounded_acc.entry(slot).or_default().record_fetch([1, 1]);
                            } else {
                                let btrace = BoundedTrace {
                                    m,
                                    frag_coord: &frag_coord,
                                    carried: &carried,
                                    slot,
                                    places: place_slice,
                                    push_block,
                                    sampler_arrays: &sampler_arrays,
                                    pushed_samplers: &pushed_samplers,
                                };
                                match btrace.bounded_fetch(v, coord, ops, &mut bound_memo)? {
                                    Some(radius) => {
                                        bounded_acc.entry(slot).or_default().record_fetch(radius);
                                    }
                                    None => {
                                        bounded_out.insert(slot);
                                    }
                                }
                            }
                        }
                    }
                    Use::Sample {
                        form,
                        sampled_image,
                        coord,
                        ops,
                    } => {
                        own_out.insert(slot);
                        if !bounded_out.contains(&slot) {
                            if places.is_none() {
                                places = Some(placed_results(m, meter)?);
                            }
                            let place_slice = places.as_deref().unwrap_or(&[]);
                            let btrace = BoundedTrace {
                                m,
                                frag_coord: &frag_coord,
                                carried: &carried,
                                slot,
                                places: place_slice,
                                push_block,
                                sampler_arrays: &sampler_arrays,
                                pushed_samplers: &pushed_samplers,
                            };
                            match btrace.bounded_sample(
                                sampled_image,
                                form,
                                coord,
                                ops,
                                &mut bound_memo,
                            )? {
                                Some(bound) => {
                                    bounded_acc.entry(slot).or_default().record_sample(bound);
                                }
                                None => {
                                    bounded_out.insert(slot);
                                }
                            }
                        }
                    }
                }
            }
            if own_out.len() == slots.len() && bounded_out.len() == slots.len() {
                break 'blocks;
            }
        }
    }
    if places.is_some() {
        meter.release(4 * m.values().len());
    }
    meter.release(table);
    let own: Vec<u32> = slots.difference(&own_out).copied().collect();
    let bounded = bounded_acc
        .into_iter()
        .filter(|(slot, acc)| {
            acc.has_texel_access && !bounded_out.contains(slot) && own.binary_search(slot).is_err()
        })
        .map(|(slot, acc)| {
            BoundedPixelRead::new(
                slot,
                acc.radius,
                acc.level_zero,
                acc.sampled,
                acc.sampler_mask,
                acc.pixel_sampler_mask,
            )
        })
        .collect();
    Ok(StagePixelReads { own, bounded })
}

/// Where each instruction's result lies in its block's instructions, by value (`u32::MAX` for a
/// value no instruction defines), charged to `meter`.
fn placed_results(m: &TypedModule, meter: &mut Meter) -> Result<Vec<u32>, Error> {
    meter.charge(4 * m.values().len())?;
    let mut places = vec![u32::MAX; m.values().len()];
    for b in m.blocks() {
        for (i, n) in b.insts.iter().enumerate() {
            let (Some(r), Ok(i)) = (n.result, u32::try_from(i)) else {
                continue;
            };
            if let Some(place) = places.get_mut(r.index()) {
                *place = i;
            }
        }
    }
    Ok(places)
}

/// The instruction defining `v`, found in its block at its place in `places` ([`placed_results`]);
/// `None` for any other value.
fn defined<'m>(m: &'m TypedModule, places: &[u32], v: Value) -> Option<&'m Inst> {
    let ValueOrigin::Inst(b) = m.value(v).ok()?.origin else {
        return None;
    };
    let at = *places.get(v.index())?;
    let n = m.blocks().get(b.index())?.insts.get(at as usize)?;
    (n.result == Some(v)).then_some(&n.inst)
}

/// Whether `v` is the result of an `OpLoad` ([`defined`] by `places`).
fn loaded(m: &TypedModule, places: &[u32], v: Value) -> bool {
    matches!(defined(m, places, v), Some(Inst::Load { .. }))
}

/// The index of texture slot `slot`; `None` for a slot of any other class.
fn texture_index(slot: SlotRef) -> Option<u32> {
    (slot.class == SlotClass::Texture).then_some(slot.index)
}

/// What a value is of a texture slot's resource ID under the identity domains (the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdPart {
    /// The pointer to the push block's member that holds it.
    Member,
    /// A pointer into that member's words, which no read of the slot's element takes.
    Within,
    /// The ID, loaded.
    Id,
    /// Its low word: the index of the slot's element of a set-1 image array.
    Element,
}

/// The texture slots' resource IDs the push block holds, under the identity domains.
struct Ids<'m> {
    m: &'m TypedModule,
    /// The push block's variable.
    push_block: Option<Value>,
    /// The set-1 image arrays' variables.
    arrays: &'m BTreeSet<Value>,
    /// Each texture slot's resource ID's member of the push block, and the slot; empty where the
    /// module holds no such member, or no image array.
    pushed: &'m [(u32, u32)],
}

impl Ids<'_> {
    /// What `v` is of a slot's resource ID, and the slot, by its defining instructions
    /// (`places`); `None` for anything else. An access chain into the push block names its
    /// member by a constant (a structure's member index is one).
    fn part(&self, places: &[u32], v: Value) -> BResult<Option<(IdPart, u32)>> {
        if self.pushed.is_empty() {
            return Ok(None);
        }
        let m = self.m;
        Ok(match defined(m, places, v) {
            Some(Inst::AccessChain { base, indices, .. }) if Some(*base) == self.push_block => {
                let Some(first) = indices.first() else {
                    return Ok(None);
                };
                let ValueOrigin::Const(c) = m.value(*first)?.origin else {
                    return Ok(None);
                };
                let member = m.consts().scalar_bits(c).map(|bits| bits.0);
                let slot = (self.pushed.iter())
                    .find(|&&(index, _)| Some(u64::from(index)) == member)
                    .map(|&(_, slot)| slot);
                match indices.len() {
                    1 => slot.map(|slot| (IdPart::Member, slot)),
                    _ => slot.map(|slot| (IdPart::Within, slot)),
                }
            }
            Some(Inst::Load { ptr, .. }) => match self.part(places, *ptr)? {
                Some((IdPart::Member, slot)) => Some((IdPart::Id, slot)),
                _ => None,
            },
            // The tail's fold of the ID as its member was loaded (the module docs).
            Some(Inst::Select { t, f, .. }) => match self.folded(*t, *f)? {
                Some(arm) if loaded(m, places, arm) => match self.part(places, arm)? {
                    Some((IdPart::Id, slot)) => Some((IdPart::Id, slot)),
                    _ => None,
                },
                _ => None,
            },
            Some(Inst::CompositeExtract { composite, indices })
                if matches!(indices.as_ref(), [0]) =>
            {
                match self.part(places, *composite)? {
                    Some((IdPart::Id, slot)) => Some((IdPart::Element, slot)),
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// Whether `inst`'s use of `v`, `part` of a slot's resource ID, is one the module docs follow:
    /// the member's pointer loaded, the ID's low word or word extracted, the ID as loaded folded
    /// with the tail's test, the low word the first index of an access chain into a set-1 image
    /// array, and nowhere else in it, or compared.
    fn goes_on(&self, places: &[u32], part: IdPart, v: Value, inst: &Inst) -> BResult<bool> {
        Ok(match (part, inst) {
            (IdPart::Member, Inst::Load { ptr, .. }) => *ptr == v,
            (IdPart::Id, Inst::CompositeExtract { composite, indices }) => {
                *composite == v && matches!(indices.as_ref(), [0] | [1])
            }
            // The fold, which [`Ids::part`] takes for the ID again.
            (IdPart::Id, Inst::Select { cond, t, f }) => {
                *cond != v && self.folded(*t, *f)? == Some(v) && loaded(self.m, places, v)
            }
            (IdPart::Element, Inst::AccessChain { base, indices, .. }) => {
                self.arrays.contains(base)
                    && indices.first() == Some(&v)
                    && indices.get(1..).is_some_and(|rest| !rest.contains(&v))
            }
            // A slot's nil test (`is_null_texture`) compares the low word, reading no texel.
            (
                IdPart::Element,
                Inst::Binary {
                    op: BinOp::IEqual | BinOp::INotEqual,
                    ..
                },
            ) => true,
            _ => false,
        })
    }

    /// The arm of a select of `t` and `f` that is not the Null constant (`OpConstantNull`), where
    /// the other is: the shape of the tail's fold (`lower::push::fold_never_pushed`). `None` where
    /// neither arm, or both, is the Null constant.
    fn folded(&self, t: Value, f: Value) -> BResult<Option<Value>> {
        Ok(match (self.null(t)?, self.null(f)?) {
            (true, false) => Some(f),
            (false, true) => Some(t),
            _ => None,
        })
    }

    /// Whether `v` is the Null constant (`OpConstantNull`) of its type.
    fn null(&self, v: Value) -> BResult<bool> {
        let ValueOrigin::Const(c) = self.m.value(v)?.origin else {
            return Ok(false);
        };
        Ok(matches!(
            self.m.consts().get(c)?.kind,
            ConstKind::Plain(Constant::Null { .. })
        ))
    }

    /// The slot whose element of a set-1 image array `inst` points to: an access chain into one
    /// whose first index is a slot's resource ID's low word.
    fn element_of(&self, places: &[u32], inst: &Inst) -> BResult<Option<u32>> {
        let Inst::AccessChain { base, indices, .. } = inst else {
            return Ok(None);
        };
        let Some(first) = indices.first().filter(|_| self.arrays.contains(base)) else {
            return Ok(None);
        };
        Ok(match self.part(places, *first)? {
            Some((IdPart::Element, slot)) => Some(slot),
            _ => None,
        })
    }
}

/// How an instruction uses a value that holds a slot's image.
enum Use<'n> {
    /// It carries the image on, or queries its size, levels or samples: it reads no texel.
    NoTexel,
    /// `OpImageFetch` of it at `coord` with `ops`.
    Fetch {
        coord: Value,
        ops: &'n ImageOperands,
    },
    /// `OpImageSample*` of `sampled_image` at `coord` with `ops`.
    Sample {
        form: SampleForm,
        sampled_image: Value,
        coord: Value,
        ops: &'n ImageOperands,
    },
    /// A gather, storage access, texel pointer, call, store, select, composite, or the
    /// image anywhere else.
    Elsewhere,
}

/// How `n` uses `v`, which holds a slot's image.
fn use_of(n: &InstNode, v: Value) -> Use<'_> {
    match &n.inst {
        // What carries the image on: its result is the image, or one sampled.
        inst if carried_on(inst) == Some(v) && n.result.is_some() => Use::NoTexel,
        // A query of its size, levels or samples reads no texel.
        Inst::ImageQuery { image, .. } if *image == v => Use::NoTexel,
        Inst::ImageFetch { image, coord, ops } if *image == v && *coord != v => {
            Use::Fetch { coord: *coord, ops }
        }
        Inst::ImageSample {
            form,
            sampled_image,
            coord,
            dref,
            ops,
        } if *sampled_image == v && *coord != v && *dref != Some(v) => Use::Sample {
            form: *form,
            sampled_image: *sampled_image,
            coord: *coord,
            ops,
        },
        _ => Use::Elsewhere,
    }
}

/// The value an instruction that carries an image on takes it from: a load, `OpSampledImage`,
/// `OpImage`, or a copy; `None` for any other instruction.
fn carried_on(inst: &Inst) -> Option<Value> {
    match inst {
        Inst::Load { ptr: from, .. }
        | Inst::SampledImage { image: from, .. }
        | Inst::Image(from)
        | Inst::Unary {
            op: UnOp::CopyObject,
            a: from,
        } => Some(*from),
        _ => None,
    }
}

/// Whether `v` is an image, a sampled image, or a pointer to one.
fn holds_image(m: &TypedModule, v: Value) -> BResult<bool> {
    let ty = match m.types().get(m.value(v)?.ty)? {
        Type::Pointer { pointee, .. } => m.types().get(*pointee)?,
        ty => ty,
    };
    Ok(matches!(ty, Type::Image(_) | Type::SampledImage { .. }))
}

/// The traced coordinates' lanes, by slot and value.
type Memo = HashMap<(u32, Value), Vec<Lane>>;

/// What a coordinate trace of one slot reads of the module.
struct Trace<'m> {
    m: &'m TypedModule,
    /// The `FragCoord` input variables.
    frag_coord: &'m BTreeSet<Value>,
    /// Each value's slot, by value, where it holds a slot's image ([`NONE`] elsewhere).
    carried: &'m [u32],
    /// The slot traced.
    slot: u32,
    /// Where each instruction's result lies in its block ([`placed_results`]).
    places: &'m [u32],
}

impl<'m> Trace<'m> {
    /// The instruction defining `v`, found in its block at its place; `None` for any other value.
    fn def(&self, v: Value) -> Option<&'m Inst> {
        defined(self.m, self.places, v)
    }

    /// Whether `OpImageFetch` of `image` at `coord` with `ops` reads the fragment's own pixel of
    /// level 0 of a single-sampled, non-arrayed 2D image, with no offset.
    fn fetch_at_own_pixel(
        &self,
        image: Value,
        coord: Value,
        ops: &ImageOperands,
        memo: &mut Memo,
    ) -> BResult<bool> {
        let m = self.m;
        let flat_2d = matches!(
            m.types().get(m.value(image)?.ty)?,
            Type::Image(t) if t.dim == Dim::D2 && !t.arrayed && !t.multisampled
        );
        let unadorned = ops.bias.is_none()
            && ops.grad.is_none()
            && ops.offset.is_none()
            && ops.sample.is_none()
            && ops.min_lod.is_none();
        let level_zero = match ops.lod {
            None => true,
            Some(lod) => self.level_zero(lod)?,
        };
        let no_offset = match ops.const_offset {
            None => true,
            Some(offset) => self.all_zero(offset)?,
        };
        if !(flat_2d && unadorned && level_zero && no_offset) {
            return Ok(false);
        }
        let lanes = self.lanes(coord, 0, memo)?;
        Ok(matches!(
            lanes.as_slice(),
            [
                Lane::Index(0) | Lane::Clamped(0),
                Lane::Index(1) | Lane::Clamped(1)
            ]
        ))
    }

    /// Whether level `v` is 0: a zero constant, or `UMin` of one with anything (the shader's
    /// clamp of a level below the image's level count, `lower::texture`'s `clamp_below`).
    fn level_zero(&self, v: Value) -> BResult<bool> {
        if self.all_zero(v)? {
            return Ok(true);
        }
        let Some(Inst::Glsl {
            op: GlslOp::UMin,
            args,
            ..
        }) = self.def(v)
        else {
            return Ok(false);
        };
        for arg in args.iter() {
            if self.all_zero(*arg)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether `v` holds the slot's image: loaded from one of its variables, through
    /// `OpSampledImage`, `OpImage` and copies.
    fn slot_image(&self, v: Value) -> bool {
        self.carried.get(v.index()) == Some(&self.slot)
    }

    /// The axes of `v`'s lanes where `v` is the size of the slot's image's level 0 less one
    /// (`ISub(OpImageQuerySizeLod(image, 0), 1)`, the level as [`Trace::level_zero`] takes it),
    /// lane for lane; `None` for anything else.
    fn size_less_one(&self, v: Value) -> BResult<Option<Vec<u8>>> {
        let Some(Inst::Binary {
            op: BinOp::ISub,
            a: size,
            b: one,
            ..
        }) = self.def(v)
        else {
            return Ok(None);
        };
        if !self.all_scalars(*one, 1)? {
            return Ok(None);
        }
        let Some(Inst::ImageQuery {
            query: ImageQuery::SizeLod(level),
            image,
        }) = self.def(*size)
        else {
            return Ok(None);
        };
        if !self.slot_image(*image) || !self.level_zero(*level)? {
            return Ok(None);
        }
        let flat_2d = matches!(
            self.m.types().get(self.m.value(*image)?.ty)?,
            Type::Image(t) if t.dim == Dim::D2 && !t.arrayed && !t.multisampled
        );
        Ok((flat_2d && self.width(*size)? == 2).then(|| vec![0, 1]))
    }

    /// Whether `v` is a plain 32-bit float constant whose every scalar is at least
    /// [`FRAMEBUFFER_BOUND`].
    fn at_least_bound(&self, v: Value) -> BResult<bool> {
        let m = self.m;
        if !self.is_f32(v)? {
            return Ok(false);
        }
        let ValueOrigin::Const(c) = m.value(v)?.origin else {
            return Ok(false);
        };
        let at_least = |bits: u64| {
            u32::try_from(bits).is_ok_and(|bits| f32::from_bits(bits) >= FRAMEBUFFER_BOUND)
        };
        Ok(match &m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => at_least(bits.0),
            ConstKind::Plain(Constant::Composite { parts, .. }) => parts
                .iter()
                .all(|part| m.consts().scalar_bits(*part).is_some_and(|b| at_least(b.0))),
            _ => false,
        })
    }

    /// Whether condition `cond` is false wherever its operand is a pixel's coordinate: Metal's
    /// saturating conversion's NaN tests (`lower::arith::nan`'s `is_nan`: `OpIsNan`, or
    /// `(bits & 0x7fffffff) > 0x7f800000`) and its test `x >= limit` for a limit of at least
    /// [`FRAMEBUFFER_BOUND`], of a value whose every lane is a [`Lane::Pixel`].
    fn never_at_a_pixel(&self, cond: Value, depth: u32, memo: &mut Memo) -> BResult<bool> {
        let x = match self.def(cond) {
            Some(Inst::Unary { op: UnOp::IsNan, a }) => *a,
            Some(Inst::Binary {
                op: BinOp::FOrdGreaterThanEqual,
                a,
                b,
                ..
            }) if self.at_least_bound(*b)? => *a,
            Some(Inst::Binary {
                op: BinOp::UGreaterThan,
                a: magnitude,
                b: infinity,
                ..
            }) if self.all_scalars(*infinity, 0x7f80_0000)? => {
                let Some(Inst::Binary {
                    op: BinOp::BitwiseAnd,
                    a: bits,
                    b: mask,
                    ..
                }) = self.def(*magnitude)
                else {
                    return Ok(false);
                };
                if !self.all_scalars(*mask, 0x7fff_ffff)? {
                    return Ok(false);
                }
                let Some(Inst::Convert {
                    op: ConvOp::Bitcast,
                    a,
                    ..
                }) = self.def(*bits)
                else {
                    return Ok(false);
                };
                if !self.is_f32(*a)? {
                    return Ok(false);
                }
                *a
            }
            _ => return Ok(false),
        };
        let lanes = self.lanes(x, depth, memo)?;
        Ok(lanes.iter().all(|lane| matches!(lane, Lane::Pixel(_))))
    }

    /// Whether `v` is a plain 32-bit constant whose every scalar is `bits`.
    fn all_scalars(&self, v: Value, bits: u32) -> BResult<bool> {
        let m = self.m;
        let ValueOrigin::Const(c) = m.value(v)?.origin else {
            return Ok(false);
        };
        let want = u64::from(bits);
        Ok(match &m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => bits.0 == want,
            ConstKind::Plain(Constant::Composite { parts, .. }) => parts
                .iter()
                .all(|part| m.consts().scalar_bits(*part).is_some_and(|b| b.0 == want)),
            _ => false,
        })
    }

    /// Whether `v` is a plain constant whose every scalar is zero.
    fn all_zero(&self, v: Value) -> BResult<bool> {
        let ValueOrigin::Const(c) = self.m.value(v)?.origin else {
            return Ok(false);
        };
        self.const_zero(c)
    }

    fn const_zero(&self, c: crate::spirv::ids::ConstId) -> BResult<bool> {
        Ok(match &self.m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => bits.0 == 0,
            ConstKind::Plain(Constant::Null { .. }) => true,
            ConstKind::Plain(Constant::Composite { parts, .. }) => {
                for part in parts.iter() {
                    if !self.const_zero(*part)? {
                        return Ok(false);
                    }
                }
                true
            }
            _ => false,
        })
    }

    /// The number of lanes of `v`'s type: a vector's length, 1 for anything else.
    fn width(&self, v: Value) -> BResult<usize> {
        let m = self.m;
        Ok(match m.types().get(m.value(v)?.ty)? {
            Type::Vector { len, .. } => usize::from(*len),
            _ => 1,
        })
    }

    /// Whether `v` is an integer scalar or vector of at least 16 bits a lane.
    fn wide_int(&self, v: Value) -> BResult<bool> {
        let m = self.m;
        let ty = match m.types().get(m.value(v)?.ty)? {
            Type::Vector { elem, .. } => *elem,
            _ => m.value(v)?.ty,
        };
        Ok(matches!(m.types().get(ty)?, Type::Int { width, .. } if *width >= 16))
    }

    /// The lanes of `v` (the module docs).
    fn lanes(&self, v: Value, depth: u32, memo: &mut Memo) -> BResult<Vec<Lane>> {
        if let Some(known) = memo.get(&(self.slot, v)) {
            return Ok(known.clone());
        }
        let width = self.width(v)?;
        let other = vec![Lane::Other; width];
        if depth > MOST_STEPS {
            return Ok(other);
        }
        let m = self.m;
        let lanes = match m.value(v)?.origin {
            ValueOrigin::Const(c) => match &m.consts().get(c)?.kind {
                ConstKind::Plain(Constant::Scalar { bits, .. })
                    if bits.0 == u64::from(0.5f32.to_bits()) && self.is_f32(v)? =>
                {
                    vec![Lane::Half]
                }
                ConstKind::Plain(Constant::Composite { parts, .. }) => {
                    let half = u64::from(0.5f32.to_bits());
                    let mut lanes = Vec::with_capacity(parts.len());
                    for part in parts.iter() {
                        let lane = match m.consts().scalar_bits(*part) {
                            Some(bits) if bits.0 == half && self.is_f32(v)? => Lane::Half,
                            _ => Lane::Other,
                        };
                        lanes.push(lane);
                    }
                    lanes
                }
                _ => other,
            },
            ValueOrigin::Inst(_) => match self.def(v) {
                Some(inst) => self.inst_lanes(inst, width, depth, memo)?,
                None => other,
            },
            _ => other,
        };
        let lanes = if lanes.len() == width {
            lanes
        } else {
            vec![Lane::Other; width]
        };
        memo.insert((self.slot, v), lanes.clone());
        Ok(lanes)
    }

    /// Whether `v`'s scalars are 32-bit floats.
    fn is_f32(&self, v: Value) -> BResult<bool> {
        let m = self.m;
        let ty = match m.types().get(m.value(v)?.ty)? {
            Type::Vector { elem, .. } => *elem,
            _ => m.value(v)?.ty,
        };
        Ok(matches!(m.types().get(ty)?, Type::Float { width: 32 }))
    }

    /// The lanes of the result of `inst`, of `width` lanes.
    fn inst_lanes(
        &self,
        inst: &Inst,
        width: usize,
        depth: u32,
        memo: &mut Memo,
    ) -> BResult<Vec<Lane>> {
        let other = vec![Lane::Other; width];
        let next = depth + 1;
        Ok(match inst {
            Inst::Load { ptr, .. } => match self.pixel_pointer(*ptr)? {
                Some(lanes) => lanes,
                None => other,
            },
            Inst::Unary {
                op: UnOp::CopyObject,
                a,
            } => self.lanes(*a, next, memo)?,
            // Metal's saturating conversion's core (`lower::arith::math`'s `ToInt`):
            // `ConvertFToU(NClamp(x, 0, largest float below 2^32))`, the pixel's index (0 for a
            // helper invocation's left of or above the framebuffer). A bare `OpConvertFToU` is
            // undefined at such a helper's negative coordinate: it leaves the slot out.
            Inst::Convert {
                op: ConvOp::ConvertFToU,
                a,
                ..
            } => match self.def(*a) {
                Some(Inst::Glsl {
                    op: GlslOp::NClamp,
                    args,
                    ..
                }) => match args.as_ref() {
                    [x, lo, hi] if self.all_zero(*lo)? && self.at_least_bound(*hi)? => {
                        let lanes = self.lanes(*x, next, memo)?;
                        lanes
                            .into_iter()
                            .map(|lane| match lane {
                                Lane::Pixel(axis) => Lane::Index(axis),
                                _ => Lane::Other,
                            })
                            .collect()
                    }
                    _ => other,
                },
                _ => other,
            },
            Inst::Convert {
                op: ConvOp::UConvert | ConvOp::SConvert | ConvOp::Bitcast,
                a,
                ..
            } => {
                // Integers to integers of at least 16 bits a lane, one lane for one: a pixel
                // index is below 2^15 (Vulkan's largest framebuffer is far smaller).
                if self.wide_int(*a)? && self.width(*a)? == width {
                    let lanes = self.lanes(*a, next, memo)?;
                    lanes
                        .into_iter()
                        .map(|lane| match lane {
                            Lane::Index(axis) => Lane::Index(axis),
                            Lane::Clamped(axis) => Lane::Clamped(axis),
                            _ => Lane::Other,
                        })
                        .collect()
                } else {
                    other
                }
            }
            Inst::CompositeExtract { composite, indices } => match indices.as_ref() {
                [i] => {
                    let lanes = self.lanes(*composite, next, memo)?;
                    vec![lanes.get(*i as usize).copied().unwrap_or(Lane::Other)]
                }
                _ => other,
            },
            Inst::VectorShuffle { a, b, components } => {
                let mut both = self.lanes(*a, next, memo)?;
                both.extend(self.lanes(*b, next, memo)?);
                components
                    .iter()
                    .map(|&c| both.get(c as usize).copied().unwrap_or(Lane::Other))
                    .collect()
            }
            Inst::CompositeConstruct { parts } => {
                let mut lanes = Vec::with_capacity(width);
                for part in parts.iter() {
                    lanes.extend(self.lanes(*part, next, memo)?);
                }
                lanes
            }
            Inst::Glsl {
                op: GlslOp::Floor,
                args,
                ..
            } => match args.as_ref() {
                [a] => {
                    let lanes = self.lanes(*a, next, memo)?;
                    lanes
                        .into_iter()
                        .map(|lane| match lane {
                            Lane::Pixel(axis) => Lane::Floor(axis),
                            _ => Lane::Other,
                        })
                        .collect()
                }
                _ => other,
            },
            // The saturating conversion's selects of 0 for a NaN and of the maximum at or above
            // `2^32`, neither of which a pixel's coordinate is.
            Inst::Select { cond, f, .. } => match self.never_at_a_pixel(*cond, next, memo)? {
                true => self.lanes(*f, next, memo)?,
                false => other,
            },
            // The shader's clamp of the coordinate below the image's size (`lower::texture`'s
            // `clamp_below`).
            Inst::Glsl {
                op: GlslOp::UMin,
                args,
                ..
            } => match args.as_ref() {
                [a, b] => match self.size_less_one(*b)? {
                    Some(axes) if axes.len() == width => {
                        let lanes = self.lanes(*a, next, memo)?;
                        lanes
                            .into_iter()
                            .zip(axes)
                            .map(|(lane, axis)| match lane {
                                Lane::Index(i) | Lane::Clamped(i) if i == axis => Lane::Clamped(i),
                                _ => Lane::Other,
                            })
                            .collect()
                    }
                    _ => other,
                },
                _ => other,
            },
            Inst::Binary {
                op: BinOp::FAdd,
                a,
                b,
                ..
            } => {
                let (a, b) = (self.lanes(*a, next, memo)?, self.lanes(*b, next, memo)?);
                a.into_iter()
                    .zip(b)
                    .map(|pair| match pair {
                        (Lane::Floor(axis), Lane::Half) | (Lane::Half, Lane::Floor(axis)) => {
                            Lane::Pixel(axis)
                        }
                        _ => Lane::Other,
                    })
                    .collect()
            }
            _ => other,
        })
    }

    /// The lanes a load through `ptr` gives where it points at `FragCoord` (its x and y, or one
    /// of them through an access chain of a constant index); `None` for any other pointer.
    fn pixel_pointer(&self, ptr: Value) -> BResult<Option<Vec<Lane>>> {
        if self.frag_coord.contains(&ptr) {
            return Ok(Some(vec![
                Lane::Pixel(0),
                Lane::Pixel(1),
                Lane::Other,
                Lane::Other,
            ]));
        }
        let Some(Inst::AccessChain { base, indices, .. }) = self.def(ptr) else {
            return Ok(None);
        };
        if !self.frag_coord.contains(base) {
            return Ok(None);
        }
        let [index] = indices.as_ref() else {
            return Ok(None);
        };
        let ValueOrigin::Const(c) = self.m.value(*index)?.origin else {
            return Ok(None);
        };
        Ok(Some(vec![match self.m.consts().scalar_bits(c) {
            Some(bits) if bits.0 == 0 => Lane::Pixel(0),
            Some(bits) if bits.0 == 1 => Lane::Pixel(1),
            _ => Lane::Other,
        }]))
    }
}

#[derive(Clone, Copy, Debug)]
enum SamplerBinding {
    Slot(u32),
    Constexpr(SamplerRef),
}

#[derive(Clone, Copy, Debug)]
struct SampleBound {
    radius: [u32; 2],
    level_zero: bool,
    sampler_bit: u64,
    pixel_sampler_bit: u64,
}

struct BoundedAcc {
    radius: [u32; 2],
    level_zero: bool,
    sampled: bool,
    sampler_mask: u64,
    pixel_sampler_mask: u64,
    has_texel_access: bool,
}

impl Default for BoundedAcc {
    fn default() -> Self {
        Self {
            radius: [0, 0],
            level_zero: true,
            sampled: false,
            sampler_mask: 0,
            pixel_sampler_mask: 0,
            has_texel_access: false,
        }
    }
}

impl BoundedAcc {
    fn record_fetch(&mut self, radius: [u32; 2]) {
        self.radius = [self.radius[0].max(radius[0]), self.radius[1].max(radius[1])];
        self.has_texel_access = true;
    }

    fn record_sample(&mut self, b: SampleBound) {
        self.radius = [
            self.radius[0].max(b.radius[0]),
            self.radius[1].max(b.radius[1]),
        ];
        self.level_zero &= b.level_zero;
        self.sampled = true;
        self.sampler_mask |= b.sampler_bit;
        self.pixel_sampler_mask |= b.pixel_sampler_bit;
        self.has_texel_access = true;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CoordLane {
    Other,
    FloatConst(f32),
    IntConst(i32),
    FloatPixel {
        axis: u8,
        lo: f32,
        hi: f32,
    },
    IntPixel {
        axis: u8,
        lo: i32,
        hi: i32,
    },
    NormPixel {
        axis: u8,
        lo: f32,
        hi: f32,
    },
    PairScaledPixel {
        axis: u8,
        lo: f32,
        hi: f32,
        sampler_slot: u32,
    },
    NormDelta {
        axis: u8,
        lo: f32,
        hi: f32,
    },
    /// `1.0 - c / SizeLod(0)[axis]` for clamping normalized UVs cleanly.
    OneMinusNormDelta {
        axis: u8,
        lo: f32,
        hi: f32,
    },
    ImgSize(u8),
    ImgSizeMinusOne(u8),
    InvSize(u8),
    PairFactor {
        axis: u8,
        sampler_slot: u32,
    },
}

type CoordMemo = HashMap<(u32, Value), Vec<CoordLane>>;

struct BoundedTrace<'m> {
    m: &'m TypedModule,
    frag_coord: &'m BTreeSet<Value>,
    carried: &'m [u32],
    slot: u32,
    places: &'m [u32],
    push_block: Option<Value>,
    sampler_arrays: &'m BTreeSet<Value>,
    pushed_samplers: &'m [(u32, SamplerBinding)],
}

impl<'m> BoundedTrace<'m> {
    fn def(&self, v: Value) -> Option<&'m Inst> {
        defined(self.m, self.places, v)
    }

    fn strip_copy(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            match self.def(v) {
                Some(Inst::Unary {
                    op: UnOp::CopyObject,
                    a,
                }) => v = *a,
                _ => break,
            }
        }
        v
    }

    fn slot_image(&self, v: Value) -> bool {
        self.carried.get(v.index()) == Some(&self.slot)
    }

    fn flat_2d_image_ty(&self, v: Value) -> BResult<bool> {
        let mut ty = self.m.types().get(self.m.value(v)?.ty)?;
        if let Type::SampledImage { image } = ty {
            ty = self.m.types().get(*image)?;
        }
        Ok(matches!(ty, Type::Image(t) if t.dim == Dim::D2 && !t.arrayed && !t.multisampled))
    }

    fn base_trace(&self) -> Trace<'m> {
        Trace {
            m: self.m,
            frag_coord: self.frag_coord,
            carried: self.carried,
            slot: self.slot,
            places: self.places,
        }
    }

    fn push_member_index(&self, ptr: Value) -> BResult<Option<u32>> {
        let Some(push_block) = self.push_block else {
            return Ok(None);
        };
        let Some(Inst::AccessChain { base, indices, .. }) = self.def(self.strip_copy(ptr)) else {
            return Ok(None);
        };
        if *base != push_block || indices.len() != 1 {
            return Ok(None);
        }
        let ValueOrigin::Const(c) = self.m.value(indices[0])?.origin else {
            return Ok(None);
        };
        Ok(self
            .m
            .consts()
            .scalar_bits(c)
            .and_then(|bits| u32::try_from(bits.0).ok()))
    }

    fn null(&self, v: Value) -> BResult<bool> {
        let ValueOrigin::Const(c) = self.m.value(v)?.origin else {
            return Ok(false);
        };
        Ok(matches!(
            self.m.consts().get(c)?.kind,
            ConstKind::Plain(Constant::Null { .. })
        ))
    }

    fn folded_arm(&self, t: Value, f: Value) -> BResult<Option<Value>> {
        Ok(match (self.null(t)?, self.null(f)?) {
            (true, false) => Some(f),
            (false, true) => Some(t),
            _ => None,
        })
    }

    fn pushed_sampler_of_load(&self, mut val: Value) -> BResult<Option<SamplerBinding>> {
        val = self.strip_copy(val);
        if let Some(Inst::Select { t, f, .. }) = self.def(val) {
            let Some(arm) = self.folded_arm(*t, *f)? else {
                return Ok(None);
            };
            val = self.strip_copy(arm);
        }
        let Some(Inst::Load { ptr, .. }) = self.def(val) else {
            return Ok(None);
        };
        let Some(member) = self.push_member_index(*ptr)? else {
            return Ok(None);
        };
        Ok(self
            .pushed_samplers
            .iter()
            .find(|&&(m, _)| m == member)
            .map(|&(_, b)| b))
    }

    fn resolve_sampler(&self, sampled_image: Value) -> BResult<Option<SamplerBinding>> {
        let Some(Inst::SampledImage { sampler, .. }) =
            self.def(self.strip_copy(sampled_image))
        else {
            return Ok(None);
        };
        let Some(Inst::Load { ptr, .. }) = self.def(self.strip_copy(*sampler)) else {
            return Ok(None);
        };
        let Some(Inst::AccessChain { base, indices, .. }) = self.def(self.strip_copy(*ptr)) else {
            return Ok(None);
        };
        if !self.sampler_arrays.contains(base) || indices.len() != 1 {
            return Ok(None);
        }
        let elem = self.strip_copy(indices[0]);
        if let Some(Inst::CompositeExtract { composite, indices }) = self.def(elem) {
            if matches!(indices.as_ref(), [0]) {
                if let Some(SamplerBinding::Slot(slot)) =
                    self.pushed_sampler_of_load(*composite)?
                {
                    return Ok(Some(SamplerBinding::Slot(slot)));
                }
            }
            return Ok(None);
        }
        match self.pushed_sampler_of_load(elem)? {
            Some(SamplerBinding::Constexpr(r)) => Ok(Some(SamplerBinding::Constexpr(r))),
            _ => Ok(None),
        }
    }

    fn sampler_pixel_cond(&self, mut cond: Value) -> BResult<Option<u32>> {
        cond = self.strip_copy(cond);
        if let Some(Inst::CompositeConstruct { parts }) = self.def(cond) {
            if let Some(&first) = parts.first() {
                if parts.iter().all(|&p| p == first) {
                    cond = self.strip_copy(first);
                }
            }
        }
        let Some(Inst::Binary {
            op: BinOp::IEqual,
            a,
            b,
            ..
        }) = self.def(cond)
        else {
            return Ok(None);
        };
        let base = self.base_trace();
        let bit_and = if base.all_scalars(*b, SamplerWord::PIXEL_COORDINATES)? {
            *a
        } else if base.all_scalars(*a, SamplerWord::PIXEL_COORDINATES)? {
            *b
        } else {
            return Ok(None);
        };
        let Some(Inst::Binary {
            op: BinOp::BitwiseAnd,
            a,
            b,
            ..
        }) = self.def(self.strip_copy(bit_and))
        else {
            return Ok(None);
        };
        let has_pixel_bit = |v: Value| -> BResult<bool> {
            let ValueOrigin::Const(c) = self.m.value(v)?.origin else {
                return Ok(false);
            };
            Ok(self
                .m
                .consts()
                .scalar_bits(c)
                .is_some_and(|bits| (bits.0 as u32 & SamplerWord::PIXEL_COORDINATES) != 0))
        };
        let word = if has_pixel_bit(*b)? {
            *a
        } else if has_pixel_bit(*a)? {
            *b
        } else {
            return Ok(None);
        };
        let Some(Inst::CompositeExtract { composite, indices }) = self.def(self.strip_copy(word))
        else {
            return Ok(None);
        };
        if !matches!(indices.as_ref(), [1]) {
            return Ok(None);
        }
        match self.pushed_sampler_of_load(*composite)? {
            Some(SamplerBinding::Slot(s)) => Ok(Some(s)),
            _ => Ok(None),
        }
    }

    fn const_int_pair(&self, v: Value) -> BResult<Option<[i32; 2]>> {
        let ValueOrigin::Const(c) = self.m.value(v)?.origin else {
            return Ok(None);
        };
        match &self.m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Null { .. }) => Ok(Some([0, 0])),
            ConstKind::Plain(Constant::Composite { parts, .. }) if parts.len() == 2 => {
                let mut out = [0i32; 2];
                for (slot, part) in out.iter_mut().zip(parts.iter()) {
                    let Some(bits) = self.m.consts().scalar_bits(*part) else {
                        return Ok(None);
                    };
                    *slot = bits.0 as u32 as i32;
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    fn bounded_fetch(
        &self,
        image: Value,
        coord: Value,
        ops: &ImageOperands,
        memo: &mut CoordMemo,
    ) -> BResult<Option<[u32; 2]>> {
        let base = self.base_trace();
        if !self.flat_2d_image_ty(image)? {
            return Ok(None);
        }
        if ops.bias.is_some()
            || ops.grad.is_some()
            || ops.offset.is_some()
            || ops.sample.is_some()
            || ops.min_lod.is_some()
        {
            return Ok(None);
        }
        if let Some(lod) = ops.lod {
            if !base.level_zero(lod)? {
                return Ok(None);
            }
        }
        let off = match ops.const_offset {
            Some(off) => match self.const_int_pair(off)? {
                Some([dx, dy])
                    if dx.unsigned_abs() <= MAX_BOUNDED_RADIUS
                        && dy.unsigned_abs() <= MAX_BOUNDED_RADIUS =>
                {
                    [dx, dy]
                }
                _ => return Ok(None),
            },
            None => [0, 0],
        };
        let lanes = self.lanes(coord, 0, memo)?;
        let [CoordLane::IntPixel {
            axis: 0,
            lo: xlo,
            hi: xhi,
        }, CoordLane::IntPixel {
            axis: 1,
            lo: ylo,
            hi: yhi,
        }] = lanes.as_slice()
        else {
            return Ok(None);
        };
        let radius = |lo: i32, hi: i32, d: i32| -> Option<u32> {
            let min_d = lo.checked_add(d)?.checked_sub(1)?;
            let max_d = hi.checked_add(d)?.checked_add(1)?;
            let r = min_d.abs().max(max_d.abs()).max(1) as u32;
            (r <= MAX_BOUNDED_RADIUS).then_some(r)
        };
        let Some(rx) = radius(*xlo, *xhi, off[0]) else {
            return Ok(None);
        };
        let Some(ry) = radius(*ylo, *yhi, off[1]) else {
            return Ok(None);
        };
        Ok(Some([rx, ry]))
    }

    fn bounded_sample(
        &self,
        sampled_image: Value,
        form: SampleForm,
        coord: Value,
        ops: &ImageOperands,
        memo: &mut CoordMemo,
    ) -> BResult<Option<SampleBound>> {
        if form.proj || !self.flat_2d_image_ty(sampled_image)? {
            return Ok(None);
        }
        if ops.bias.is_some()
            || ops.grad.is_some()
            || ops.offset.is_some()
            || ops.sample.is_some()
            || ops.min_lod.is_some()
        {
            return Ok(None);
        }
        let base = self.base_trace();
        let level_zero = match (form.implicit, ops.lod) {
            (true, None) => false,
            (false, Some(lod)) => {
                if !base.level_zero(lod)? {
                    return Ok(None);
                }
                true
            }
            _ => return Ok(None),
        };
        let off = match ops.const_offset {
            Some(off) => match self.const_int_pair(off)? {
                Some([dx, dy])
                    if dx.unsigned_abs() <= MAX_BOUNDED_RADIUS
                        && dy.unsigned_abs() <= MAX_BOUNDED_RADIUS =>
                {
                    [dx, dy]
                }
                _ => return Ok(None),
            },
            None => [0, 0],
        };
        let (sampler_bit, bound_slot) = match self.resolve_sampler(sampled_image)? {
            Some(SamplerBinding::Slot(s)) if s < u64::BITS => (1u64 << s, Some(s)),
            Some(SamplerBinding::Constexpr(r)) => {
                let Some([s, t, _]) = r.constexpr_address_modes() else {
                    return Ok(None);
                };
                if is_repeating_mode(s) || is_repeating_mode(t) {
                    return Ok(None);
                }
                (0u64, None)
            }
            _ => return Ok(None),
        };
        let lanes = self.lanes(coord, 0, memo)?;
        let [lx, ly] = lanes.as_slice() else {
            return Ok(None);
        };
        let mut pixel_sampler_bit = 0u64;
        let check_axis = |lane: &CoordLane, expected: u8, d: i32| -> Option<(u32, u64)> {
            let (lo, hi, px_bit) = match *lane {
                CoordLane::NormPixel { axis, lo, hi } if axis == expected => (lo, hi, 0),
                CoordLane::PairScaledPixel {
                    axis,
                    lo,
                    hi,
                    sampler_slot,
                } if axis == expected && bound_slot == Some(sampler_slot) => {
                    (lo, hi, 1u64 << sampler_slot)
                }
                _ => return None,
            };
            let min_off = lo + d as f32;
            let max_off = hi + d as f32;
            if !min_off.is_finite() || !max_off.is_finite() {
                return None;
            }
            // Linear filtering at `px + 0.5 + off` accesses `floor(px + off)` .. `floor(px + off) + 1`,
            // plus `+-1` texel for 2x2 quad helper invocations and `0.01` slack for `1/N * N` rounding.
            let min_delta = (min_off - 0.01).floor() - 1.0;
            let max_delta = (max_off + 0.01).floor() + 2.0;
            let r_f = (-min_delta).max(max_delta).max(2.0);
            if r_f > MAX_BOUNDED_RADIUS as f32 {
                return None;
            }
            Some((r_f as u32, px_bit))
        };
        let Some((rx, px_x)) = check_axis(lx, 0, off[0]) else {
            return Ok(None);
        };
        let Some((ry, px_y)) = check_axis(ly, 1, off[1]) else {
            return Ok(None);
        };
        pixel_sampler_bit |= px_x | px_y;
        Ok(Some(SampleBound {
            radius: [rx, ry],
            level_zero,
            sampler_bit,
            pixel_sampler_bit,
        }))
    }

    fn width(&self, v: Value) -> BResult<usize> {
        Ok(match self.m.types().get(self.m.value(v)?.ty)? {
            Type::Vector { len, .. } => usize::from(*len),
            _ => 1,
        })
    }

    fn const_lanes(&self, v: Value, c: crate::spirv::ids::ConstId) -> BResult<Vec<CoordLane>> {
        let m = self.m;
        let base = self.base_trace();
        let width = self.width(v)?;
        let other = vec![CoordLane::Other; width];
        let ty = m.types().get(m.value(v)?.ty)?;
        let elem_ty = match ty {
            Type::Vector { elem, .. } => m.types().get(*elem)?,
            _ => ty,
        };
        let scalar_lane = |bits: u64| -> CoordLane {
            match elem_ty {
                Type::Float { width: 32 } => {
                    let f = f32::from_bits(bits as u32);
                    if f.is_finite() {
                        CoordLane::FloatConst(f)
                    } else {
                        CoordLane::Other
                    }
                }
                Type::Int { width, signed } if *width >= 16 && *width <= 64 => {
                    let val = match (*width, *signed) {
                        (16, true) => i32::from(bits as u16 as i16),
                        (16, false) => i32::from(bits as u16),
                        (32, true) => bits as u32 as i32,
                        (32, false) => i32::try_from(bits as u32).unwrap_or(i32::MAX),
                        (64, true) => i32::try_from(bits as i64).unwrap_or(i32::MAX),
                        (64, false) => i32::try_from(bits).unwrap_or(i32::MAX),
                        _ => return CoordLane::Other,
                    };
                    if val.abs() <= MAX_CONST_OFFSET {
                        CoordLane::IntConst(val)
                    } else {
                        CoordLane::Other
                    }
                }
                _ => CoordLane::Other,
            }
        };
        let _ = base;
        Ok(match &m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Null { .. }) => vec![scalar_lane(0); width],
            ConstKind::Plain(Constant::Scalar { bits, .. }) => vec![scalar_lane(bits.0)],
            ConstKind::Plain(Constant::Composite { parts, .. }) if parts.len() == width => {
                let mut lanes = Vec::with_capacity(width);
                for part in parts.iter() {
                    lanes.push(match m.consts().scalar_bits(*part) {
                        Some(bits) => scalar_lane(bits.0),
                        None => CoordLane::Other,
                    });
                }
                lanes
            }
            _ => other,
        })
    }

    fn lanes(&self, v: Value, depth: u32, memo: &mut CoordMemo) -> BResult<Vec<CoordLane>> {
        if let Some(known) = memo.get(&(self.slot, v)) {
            return Ok(known.clone());
        }
        let width = self.width(v)?;
        let other = vec![CoordLane::Other; width];
        if depth > BOUNDED_STEPS {
            return Ok(other);
        }
        let lanes = match self.m.value(v)?.origin {
            ValueOrigin::Const(c) => self.const_lanes(v, c)?,
            ValueOrigin::Inst(_) => match self.def(v) {
                Some(inst) => self.inst_lanes(v, inst, width, depth, memo)?,
                None => other,
            },
            _ => other,
        };
        let lanes = if lanes.len() == width {
            lanes
        } else {
            vec![CoordLane::Other; width]
        };
        memo.insert((self.slot, v), lanes.clone());
        Ok(lanes)
    }

    fn inst_lanes(
        &self,
        _v: Value,
        inst: &Inst,
        width: usize,
        depth: u32,
        memo: &mut CoordMemo,
    ) -> BResult<Vec<CoordLane>> {
        let other = vec![CoordLane::Other; width];
        let next = depth + 1;
        let base = self.base_trace();
        Ok(match inst {
            Inst::Load { ptr, .. } => {
                if self.frag_coord.contains(ptr) {
                    vec![
                        CoordLane::FloatPixel {
                            axis: 0,
                            lo: 0.0,
                            hi: 0.0,
                        },
                        CoordLane::FloatPixel {
                            axis: 1,
                            lo: 0.0,
                            hi: 0.0,
                        },
                        CoordLane::Other,
                        CoordLane::Other,
                    ]
                } else if let Some(Inst::AccessChain {
                    base: b,
                    indices,
                    ..
                }) = self.def(*ptr)
                {
                    if self.frag_coord.contains(b) && indices.len() == 1 {
                        if let ValueOrigin::Const(c) = self.m.value(indices[0])?.origin {
                            vec![match self.m.consts().scalar_bits(c) {
                                Some(bits) if bits.0 == 0 => CoordLane::FloatPixel {
                                    axis: 0,
                                    lo: 0.0,
                                    hi: 0.0,
                                },
                                Some(bits) if bits.0 == 1 => CoordLane::FloatPixel {
                                    axis: 1,
                                    lo: 0.0,
                                    hi: 0.0,
                                },
                                _ => CoordLane::Other,
                            }]
                        } else {
                            other
                        }
                    } else {
                        other
                    }
                } else {
                    other
                }
            }
            Inst::Unary {
                op: UnOp::CopyObject,
                a,
            } => self.lanes(*a, next, memo)?,
            Inst::Unary {
                op: UnOp::FNegate,
                a,
            } => self
                .lanes(*a, next, memo)?
                .into_iter()
                .map(|l| match l {
                    CoordLane::FloatConst(c) => CoordLane::FloatConst(-c),
                    CoordLane::NormDelta { axis, lo, hi } => CoordLane::NormDelta {
                        axis,
                        lo: -hi,
                        hi: -lo,
                    },
                    _ => CoordLane::Other,
                })
                .collect(),
            Inst::Unary {
                op: UnOp::SNegate,
                a,
            } => self
                .lanes(*a, next, memo)?
                .into_iter()
                .map(|l| match l {
                    CoordLane::IntConst(c) if c.abs() <= MAX_CONST_OFFSET => {
                        CoordLane::IntConst(-c)
                    }
                    _ => CoordLane::Other,
                })
                .collect(),
            Inst::ImageQuery {
                query: ImageQuery::SizeLod(level),
                image,
            } if width == 2
                && self.slot_image(*image)
                && base.level_zero(*level)?
                && self.flat_2d_image_ty(*image)? =>
            {
                vec![CoordLane::ImgSize(0), CoordLane::ImgSize(1)]
            }
            Inst::CompositeExtract { composite, indices } if indices.len() == 1 => {
                let lanes = self.lanes(*composite, next, memo)?;
                vec![lanes
                    .get(indices[0] as usize)
                    .copied()
                    .unwrap_or(CoordLane::Other)]
            }
            Inst::VectorShuffle { a, b, components } => {
                let mut both = self.lanes(*a, next, memo)?;
                both.extend(self.lanes(*b, next, memo)?);
                components
                    .iter()
                    .map(|&c| both.get(c as usize).copied().unwrap_or(CoordLane::Other))
                    .collect()
            }
            Inst::CompositeConstruct { parts } => {
                let mut lanes = Vec::with_capacity(width);
                for part in parts.iter() {
                    lanes.extend(self.lanes(*part, next, memo)?);
                }
                lanes
            }
            Inst::Convert {
                op: ConvOp::ConvertUToF,
                a,
                ..
            } => self
                .lanes(*a, next, memo)?
                .into_iter()
                .map(|l| match l {
                    CoordLane::ImgSize(axis) => CoordLane::ImgSize(axis),
                    CoordLane::IntConst(c) if (0..=MAX_CONST_OFFSET).contains(&c) => {
                        CoordLane::FloatConst(c as f32)
                    }
                    _ => CoordLane::Other,
                })
                .collect(),
            Inst::Convert {
                op: ConvOp::ConvertSToF,
                a,
                ..
            } => self
                .lanes(*a, next, memo)?
                .into_iter()
                .map(|l| match l {
                    CoordLane::IntConst(c) => CoordLane::FloatConst(c as f32),
                    _ => CoordLane::Other,
                })
                .collect(),
            Inst::Convert {
                op: ConvOp::UConvert | ConvOp::SConvert | ConvOp::Bitcast,
                a,
                ..
            } if base.wide_int(*a)? && self.width(*a)? == width => self.lanes(*a, next, memo)?,
            Inst::Convert {
                op: ConvOp::ConvertFToU | ConvOp::ConvertFToS,
                a,
                ..
            } => {
                let signed = matches!(inst, Inst::Convert { op: ConvOp::ConvertFToS, .. });
                let inner = match self.def(*a) {
                    Some(Inst::Glsl {
                        op: GlslOp::NClamp,
                        args,
                        ..
                    }) => match args.as_ref() {
                        [x, lo, hi]
                            if (base.all_zero(*lo)? || (signed && base.at_least_bound(*lo).ok() == Some(false)))
                                && base.at_least_bound(*hi)? =>
                        {
                            // For signed NClamp allow negative bound `<= -FRAMEBUFFER_BOUND` too.
                            let neg_ok = if signed {
                                self.at_most_neg_bound(*lo)? || base.all_zero(*lo)?
                            } else {
                                base.all_zero(*lo)?
                            };
                            neg_ok.then_some(*x)
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(x) = inner {
                    self.lanes(x, next, memo)?
                        .into_iter()
                        .map(|l| match l {
                            CoordLane::FloatPixel { axis, lo, hi } => {
                                let ilo = (0.5 + lo).floor();
                                let ihi = (0.5 + hi).floor();
                                if ilo.is_finite()
                                    && ihi.is_finite()
                                    && ilo >= -(MAX_BOUNDED_RADIUS as f32)
                                    && ihi <= MAX_BOUNDED_RADIUS as f32
                                {
                                    CoordLane::IntPixel {
                                        axis,
                                        lo: ilo as i32,
                                        hi: ihi as i32,
                                    }
                                } else {
                                    CoordLane::Other
                                }
                            }
                            _ => CoordLane::Other,
                        })
                        .collect()
                } else {
                    other
                }
            }
            Inst::Select { cond, t, f } => {
                if base.never_at_a_pixel(*cond, next.min(MOST_STEPS), &mut HashMap::new())? {
                    return Ok(self.lanes(*f, next, memo)?);
                }
                let tl = self.lanes(*t, next, memo)?;
                let fl = self.lanes(*f, next, memo)?;
                let sampler = self.sampler_pixel_cond(*cond)?;
                tl.into_iter()
                    .zip(fl)
                    .map(|pair| match (pair, sampler) {
                        ((CoordLane::InvSize(axis), CoordLane::FloatConst(c)), Some(s))
                            if (c - 1.0).abs() <= f32::EPSILON =>
                        {
                            CoordLane::PairFactor {
                                axis,
                                sampler_slot: s,
                            }
                        }
                        (
                            (
                                CoordLane::FloatPixel {
                                    axis: a1,
                                    lo: lo1,
                                    hi: hi1,
                                },
                                CoordLane::FloatPixel {
                                    axis: a2,
                                    lo: lo2,
                                    hi: hi2,
                                },
                            ),
                            _,
                        ) if a1 == a2 => CoordLane::FloatPixel {
                            axis: a1,
                            lo: lo1.min(lo2),
                            hi: hi1.max(hi2),
                        },
                        (
                            (
                                CoordLane::IntPixel {
                                    axis: a1,
                                    lo: lo1,
                                    hi: hi1,
                                },
                                CoordLane::IntPixel {
                                    axis: a2,
                                    lo: lo2,
                                    hi: hi2,
                                },
                            ),
                            _,
                        ) if a1 == a2 => CoordLane::IntPixel {
                            axis: a1,
                            lo: lo1.min(lo2),
                            hi: hi1.max(hi2),
                        },
                        (
                            (
                                CoordLane::NormPixel {
                                    axis: a1,
                                    lo: lo1,
                                    hi: hi1,
                                },
                                CoordLane::NormPixel {
                                    axis: a2,
                                    lo: lo2,
                                    hi: hi2,
                                },
                            ),
                            _,
                        ) if a1 == a2 => CoordLane::NormPixel {
                            axis: a1,
                            lo: lo1.min(lo2),
                            hi: hi1.max(hi2),
                        },
                        (
                            (
                                CoordLane::PairScaledPixel {
                                    axis: a1,
                                    lo: lo1,
                                    hi: hi1,
                                    sampler_slot: s1,
                                },
                                CoordLane::PairScaledPixel {
                                    axis: a2,
                                    lo: lo2,
                                    hi: hi2,
                                    sampler_slot: s2,
                                },
                            ),
                            _,
                        ) if a1 == a2 && s1 == s2 => CoordLane::PairScaledPixel {
                            axis: a1,
                            lo: lo1.min(lo2),
                            hi: hi1.max(hi2),
                            sampler_slot: s1,
                        },
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            Inst::Glsl { op, args, .. } => self.glsl_lanes(*op, args, width, next, memo)?,
            Inst::Binary { op, a, b, .. } => self.binary_lanes(*op, *a, *b, width, next, memo)?,
            _ => other,
        })
    }

    fn at_most_neg_bound(&self, v: Value) -> BResult<bool> {
        let m = self.m;
        if !self.base_trace().is_f32(v)? {
            return Ok(false);
        }
        let ValueOrigin::Const(c) = m.value(v)?.origin else {
            return Ok(false);
        };
        let ok = |bits: u64| {
            u32::try_from(bits).is_ok_and(|bits| f32::from_bits(bits) <= -FRAMEBUFFER_BOUND)
        };
        Ok(match &m.consts().get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => ok(bits.0),
            ConstKind::Plain(Constant::Composite { parts, .. }) => parts
                .iter()
                .all(|part| m.consts().scalar_bits(*part).is_some_and(|b| ok(b.0))),
            _ => false,
        })
    }

    fn glsl_lanes(
        &self,
        op: GlslOp,
        args: &[Value],
        width: usize,
        next: u32,
        memo: &mut CoordMemo,
    ) -> BResult<Vec<CoordLane>> {
        let other = vec![CoordLane::Other; width];
        Ok(match (op, args) {
            (GlslOp::Floor | GlslOp::Ceil | GlslOp::Round | GlslOp::RoundEven, [a]) => self
                .lanes(*a, next, memo)?
                .into_iter()
                .map(|l| match l {
                    CoordLane::FloatPixel { axis, lo, hi } => match op {
                        GlslOp::Floor => CoordLane::FloatPixel {
                            axis,
                            lo: (0.5 + lo).floor() - 0.5,
                            hi: (0.5 + hi).floor() - 0.5,
                        },
                        GlslOp::Ceil => CoordLane::FloatPixel {
                            axis,
                            lo: (0.5 + lo).ceil() - 0.5,
                            hi: (0.5 + hi).ceil() - 0.5,
                        },
                        _ => CoordLane::FloatPixel {
                            axis,
                            lo: (0.5 + lo).floor() - 0.5,
                            hi: (0.5 + hi).ceil() - 0.5,
                        },
                    },
                    _ => CoordLane::Other,
                })
                .collect(),
            (GlslOp::UMin | GlslOp::SMin, [a, b]) => {
                let la = self.lanes(*a, next, memo)?;
                let lb = self.lanes(*b, next, memo)?;
                la.into_iter()
                    .zip(lb)
                    .map(|pair| match pair {
                        (CoordLane::IntPixel { axis: a1, lo, hi }, CoordLane::ImgSizeMinusOne(a2))
                        | (CoordLane::ImgSizeMinusOne(a2), CoordLane::IntPixel { axis: a1, lo, hi })
                            if a1 == a2 =>
                        {
                            CoordLane::IntPixel { axis: a1, lo, hi }
                        }
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            (GlslOp::UMax | GlslOp::SMax, [a, b]) => {
                let la = self.lanes(*a, next, memo)?;
                let lb = self.lanes(*b, next, memo)?;
                la.into_iter()
                    .zip(lb)
                    .map(|pair| match pair {
                        (CoordLane::IntPixel { axis, lo, hi }, CoordLane::IntConst(0))
                        | (CoordLane::IntConst(0), CoordLane::IntPixel { axis, lo, hi }) => {
                            CoordLane::IntPixel { axis, lo, hi }
                        }
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            (GlslOp::UClamp | GlslOp::SClamp, [x, lo, hi]) => {
                let lx = self.lanes(*x, next, memo)?;
                let llo = self.lanes(*lo, next, memo)?;
                let lhi = self.lanes(*hi, next, memo)?;
                lx.into_iter()
                    .zip(llo)
                    .zip(lhi)
                    .map(|((x, lo), hi)| match (x, lo, hi) {
                        (
                            CoordLane::IntPixel { axis: a1, lo, hi },
                            CoordLane::IntConst(0),
                            CoordLane::ImgSizeMinusOne(a2),
                        ) if a1 == a2 => CoordLane::IntPixel { axis: a1, lo, hi },
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            (GlslOp::FMax | GlslOp::NMax, [a, b]) => {
                let la = self.lanes(*a, next, memo)?;
                let lb = self.lanes(*b, next, memo)?;
                la.into_iter()
                    .zip(lb)
                    .map(|pair| match pair {
                        (p, b) if is_valid_uv_lo(b, axis_of_norm(p)) => p,
                        (b, p) if is_valid_uv_lo(b, axis_of_norm(p)) => p,
                        (CoordLane::FloatPixel { axis, lo, hi }, CoordLane::FloatConst(c))
                        | (CoordLane::FloatConst(c), CoordLane::FloatPixel { axis, lo, hi })
                            if (0.0..=0.5).contains(&c) =>
                        {
                            CoordLane::FloatPixel { axis, lo, hi }
                        }
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            (GlslOp::FMin | GlslOp::NMin, [a, b]) => {
                let la = self.lanes(*a, next, memo)?;
                let lb = self.lanes(*b, next, memo)?;
                la.into_iter()
                    .zip(lb)
                    .map(|pair| match pair {
                        (p, b) if is_valid_uv_hi(b, axis_of_norm(p)) => p,
                        (b, p) if is_valid_uv_hi(b, axis_of_norm(p)) => p,
                        (CoordLane::FloatPixel { axis: a1, lo, hi }, b)
                        | (b, CoordLane::FloatPixel { axis: a1, lo, hi })
                            if is_valid_px_hi(b, a1) =>
                        {
                            CoordLane::FloatPixel { axis: a1, lo, hi }
                        }
                        _ => CoordLane::Other,
                    })
                    .collect()
            }
            (GlslOp::FClamp | GlslOp::NClamp, [x, lo, hi]) => {
                let lx = self.lanes(*x, next, memo)?;
                let llo = self.lanes(*lo, next, memo)?;
                let lhi = self.lanes(*hi, next, memo)?;
                lx.into_iter()
                    .zip(llo)
                    .zip(lhi)
                    .map(|((x, lo), hi)| {
                        if let Some(axis) = axis_of_norm(x) {
                            if is_valid_uv_lo(lo, Some(axis)) && is_valid_uv_hi(hi, Some(axis)) {
                                return x;
                            }
                        }
                        if let CoordLane::FloatPixel { axis, .. } = x {
                            if matches!(lo, CoordLane::FloatConst(c) if (0.0..=0.5).contains(&c))
                                && is_valid_px_hi(hi, axis)
                            {
                                return x;
                            }
                        }
                        CoordLane::Other
                    })
                    .collect()
            }
            (GlslOp::Fma, [a, b, c]) => {
                let prod = self.mul_lanes(&self.lanes(*a, next, memo)?, &self.lanes(*b, next, memo)?);
                self.add_lanes(&prod, &self.lanes(*c, next, memo)?)
            }
            _ => other,
        })
    }

    fn binary_lanes(
        &self,
        op: BinOp,
        a: Value,
        b: Value,
        width: usize,
        next: u32,
        memo: &mut CoordMemo,
    ) -> BResult<Vec<CoordLane>> {
        let la = self.lanes(a, next, memo)?;
        let lb = self.lanes(b, next, memo)?;
        Ok(match op {
            BinOp::IAdd => la
                .into_iter()
                .zip(lb)
                .map(|pair| match pair {
                    (CoordLane::IntPixel { axis, lo, hi }, CoordLane::IntConst(k))
                    | (CoordLane::IntConst(k), CoordLane::IntPixel { axis, lo, hi }) => {
                        match (lo.checked_add(k), hi.checked_add(k)) {
                            (Some(lo), Some(hi))
                                if lo >= -(MAX_CONST_OFFSET) && hi <= MAX_CONST_OFFSET =>
                            {
                                CoordLane::IntPixel { axis, lo, hi }
                            }
                            _ => CoordLane::Other,
                        }
                    }
                    (CoordLane::IntConst(x), CoordLane::IntConst(y)) => match x.checked_add(y) {
                        Some(z) if z.abs() <= MAX_CONST_OFFSET => CoordLane::IntConst(z),
                        _ => CoordLane::Other,
                    },
                    _ => CoordLane::Other,
                })
                .collect(),
            BinOp::ISub => la
                .into_iter()
                .zip(lb)
                .map(|pair| match pair {
                    (CoordLane::IntPixel { axis, lo, hi }, CoordLane::IntConst(k)) => {
                        match (lo.checked_sub(k), hi.checked_sub(k)) {
                            (Some(lo), Some(hi))
                                if lo >= -(MAX_CONST_OFFSET) && hi <= MAX_CONST_OFFSET =>
                            {
                                CoordLane::IntPixel { axis, lo, hi }
                            }
                            _ => CoordLane::Other,
                        }
                    }
                    (CoordLane::ImgSize(axis), CoordLane::IntConst(1)) => {
                        CoordLane::ImgSizeMinusOne(axis)
                    }
                    _ => CoordLane::Other,
                })
                .collect(),
            BinOp::FAdd => self.add_lanes(&la, &lb),
            BinOp::FSub => self.sub_lanes(&la, &lb),
            BinOp::FMul => self.mul_lanes(&la, &lb),
            BinOp::VectorTimesScalar => {
                let s = lb.first().copied().unwrap_or(CoordLane::Other);
                let splat = vec![s; la.len()];
                self.mul_lanes(&la, &splat)
            }
            BinOp::FDiv => la
                .into_iter()
                .zip(lb)
                .map(|pair| match pair {
                    (CoordLane::FloatPixel { axis: a1, lo, hi }, CoordLane::ImgSize(a2))
                        if a1 == a2 =>
                    {
                        CoordLane::NormPixel { axis: a1, lo, hi }
                    }
                    (CoordLane::FloatConst(c), CoordLane::ImgSize(axis)) => {
                        if (c - 1.0).abs() <= f32::EPSILON {
                            CoordLane::InvSize(axis)
                        } else if c.is_finite() {
                            CoordLane::NormDelta { axis, lo: c, hi: c }
                        } else {
                            CoordLane::Other
                        }
                    }
                    _ => CoordLane::Other,
                })
                .collect(),
            _ => vec![CoordLane::Other; width],
        })
    }

    fn add_lanes(&self, la: &[CoordLane], lb: &[CoordLane]) -> Vec<CoordLane> {
        la.iter()
            .zip(lb)
            .map(|(&x, &y)| match (x, y) {
                (CoordLane::FloatPixel { axis, lo, hi }, CoordLane::FloatConst(c))
                | (CoordLane::FloatConst(c), CoordLane::FloatPixel { axis, lo, hi })
                    if (lo + c).is_finite() && (hi + c).is_finite() =>
                {
                    CoordLane::FloatPixel {
                        axis,
                        lo: lo + c,
                        hi: hi + c,
                    }
                }
                (
                    CoordLane::NormPixel { axis: a1, lo, hi },
                    CoordLane::NormDelta {
                        axis: a2,
                        lo: dlo,
                        hi: dhi,
                    },
                )
                | (
                    CoordLane::NormDelta {
                        axis: a2,
                        lo: dlo,
                        hi: dhi,
                    },
                    CoordLane::NormPixel { axis: a1, lo, hi },
                ) if a1 == a2 => CoordLane::NormPixel {
                    axis: a1,
                    lo: lo + dlo,
                    hi: hi + dhi,
                },
                (CoordLane::FloatConst(x), CoordLane::FloatConst(y)) => {
                    CoordLane::FloatConst(x + y)
                }
                _ => CoordLane::Other,
            })
            .collect()
    }

    fn sub_lanes(&self, la: &[CoordLane], lb: &[CoordLane]) -> Vec<CoordLane> {
        la.iter()
            .zip(lb)
            .map(|(&x, &y)| match (x, y) {
                (CoordLane::FloatPixel { axis, lo, hi }, CoordLane::FloatConst(c))
                    if (lo - c).is_finite() && (hi - c).is_finite() =>
                {
                    CoordLane::FloatPixel {
                        axis,
                        lo: lo - c,
                        hi: hi - c,
                    }
                }
                (
                    CoordLane::NormPixel { axis: a1, lo, hi },
                    CoordLane::NormDelta {
                        axis: a2,
                        lo: dlo,
                        hi: dhi,
                    },
                ) if a1 == a2 => CoordLane::NormPixel {
                    axis: a1,
                    lo: lo - dhi,
                    hi: hi - dlo,
                },
                (CoordLane::FloatConst(c), CoordLane::NormDelta { axis, lo, hi })
                    if (c - 1.0).abs() <= f32::EPSILON && lo >= 0.0 && hi <= 0.5 =>
                {
                    CoordLane::OneMinusNormDelta { axis, lo, hi }
                }
                (CoordLane::FloatConst(c), CoordLane::InvSize(axis))
                    if (c - 1.0).abs() <= f32::EPSILON =>
                {
                    CoordLane::OneMinusNormDelta {
                        axis,
                        lo: 1.0,
                        hi: 1.0,
                    }
                }
                (CoordLane::ImgSize(axis), CoordLane::FloatConst(c))
                    if (0.0..=1.0).contains(&c) =>
                {
                    CoordLane::ImgSizeMinusOne(axis)
                }
                _ => CoordLane::Other,
            })
            .collect()
    }

    fn mul_lanes(&self, la: &[CoordLane], lb: &[CoordLane]) -> Vec<CoordLane> {
        la.iter()
            .zip(lb)
            .map(|(&x, &y)| match (x, y) {
                (CoordLane::FloatPixel { axis: a1, lo, hi }, CoordLane::InvSize(a2))
                | (CoordLane::InvSize(a2), CoordLane::FloatPixel { axis: a1, lo, hi })
                    if a1 == a2 =>
                {
                    CoordLane::NormPixel { axis: a1, lo, hi }
                }
                (
                    CoordLane::FloatPixel { axis: a1, lo, hi },
                    CoordLane::PairFactor {
                        axis: a2,
                        sampler_slot,
                    },
                )
                | (
                    CoordLane::PairFactor {
                        axis: a2,
                        sampler_slot,
                    },
                    CoordLane::FloatPixel { axis: a1, lo, hi },
                ) if a1 == a2 => CoordLane::PairScaledPixel {
                    axis: a1,
                    lo,
                    hi,
                    sampler_slot,
                },
                (CoordLane::FloatConst(c), CoordLane::InvSize(axis))
                | (CoordLane::InvSize(axis), CoordLane::FloatConst(c)) => {
                    CoordLane::NormDelta { axis, lo: c, hi: c }
                }
                (
                    CoordLane::NormDelta {
                        axis: a1,
                        lo,
                        hi,
                    },
                    CoordLane::FloatConst(c),
                )
                | (
                    CoordLane::FloatConst(c),
                    CoordLane::NormDelta {
                        axis: a1,
                        lo,
                        hi,
                    },
                ) if (lo * c).is_finite() && (hi * c).is_finite() => {
                    let (a, b) = (lo * c, hi * c);
                    CoordLane::NormDelta {
                        axis: a1,
                        lo: a.min(b),
                        hi: a.max(b),
                    }
                }
                (CoordLane::FloatPixel { axis, lo, hi }, CoordLane::FloatConst(c))
                | (CoordLane::FloatConst(c), CoordLane::FloatPixel { axis, lo, hi })
                    if (c - 1.0).abs() <= f32::EPSILON =>
                {
                    CoordLane::FloatPixel { axis, lo, hi }
                }
                _ => CoordLane::Other,
            })
            .collect()
    }
}

fn is_repeating_mode(mode: SamplerAddressMode) -> bool {
    matches!(
        mode,
        SamplerAddressMode::Repeat | SamplerAddressMode::MirrorRepeat
    )
}

fn axis_of_norm(lane: CoordLane) -> Option<u8> {
    match lane {
        CoordLane::NormPixel { axis, .. } | CoordLane::PairScaledPixel { axis, .. } => Some(axis),
        _ => None,
    }
}

fn is_valid_uv_lo(lane: CoordLane, expected_axis: Option<u8>) -> bool {
    let Some(expected) = expected_axis else {
        return false;
    };
    match lane {
        CoordLane::FloatConst(c) => (c - 0.0).abs() <= f32::EPSILON,
        CoordLane::NormDelta { axis, lo, hi } => axis == expected && lo >= 0.0 && hi <= 0.5,
        _ => false,
    }
}

fn is_valid_uv_hi(lane: CoordLane, expected_axis: Option<u8>) -> bool {
    let Some(expected) = expected_axis else {
        return false;
    };
    match lane {
        CoordLane::FloatConst(c) => (c - 1.0).abs() <= f32::EPSILON,
        CoordLane::OneMinusNormDelta { axis, lo, hi } => {
            axis == expected && lo >= 0.0 && hi <= 1.0
        }
        _ => false,
    }
}

fn is_valid_px_hi(lane: CoordLane, expected_axis: u8) -> bool {
    matches!(
        lane,
        CoordLane::ImgSize(a) | CoordLane::ImgSizeMinusOne(a) if a == expected_axis
    )
}
