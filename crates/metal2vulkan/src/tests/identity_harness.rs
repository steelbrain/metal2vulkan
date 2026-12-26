//! The interpreter's resources for a dispatch under the identity domains, the one form a function
//! takes: `[[buffer(i)]]` reached at the device address its `PushField::SlotGuestBase` pushes (and
//! at its set-0 binding too, where the device takes the bound form), its `PushField::SlotBounds`
//! its length, and texture slot `i` element `i` of its class's set-1 array
//! (`lower::texture::identity_class`), named by the resource ID its `SlotGuestBase` pushes: the
//! element in the low word and its `metal::resource_word::TextureWord` in the high one.
//!
//! A harness binds its buffers by slot and places each image with [`texture`], then [`bind`]
//! completes the buffers and the push block for the module.

use std::collections::BTreeMap;

use crate::lower::select::Plan;
use crate::metal::resource_word::TextureWord;
use crate::metal::{PixelFormat, TextureSwizzleChannels};
use crate::pipeline::artifact::ConstantData;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{
    HandleClass, PushField, ResourceKind, ResourceSlot, SlotClass, SlotRef,
};
use crate::spirv::interp::{Buffer, Image, Resources};
use crate::spirv::ir::TypedModule;

use super::engine_word_phases::{bounds_word, slot_word, ZERO_UNMAPPED};

/// The device address [`bind`] gives `[[buffer(index)]]`: 4 GiB apart, below the zero range
/// (`ZERO_UNMAPPED`).
pub(crate) fn buffer_address(index: u32) -> u64 {
    0x10_0000_0000 + (u64::from(index) << 32)
}

/// A texture's resource ID: its element `index` in the low word, `word` in the high one.
pub(crate) fn resource_id(index: u32, word: u32) -> u64 {
    u64::from(index) | u64::from(word) << 32
}

/// The word of a texture of `pf` under the default swizzle.
pub(crate) fn word(pf: PixelFormat) -> u32 {
    TextureWord::of(pf, TextureSwizzleChannels::DEFAULT)
        .expect("a texture format")
        .0
}

/// The set-1 array texture slot `index` of `plan` is an element of: its declaration's class where
/// it is read, written or queried, else the class its samples take
/// (`lower::sampler::IdentitySampling`).
pub(crate) fn texture_slot(plan: &Plan, index: u32) -> ResourceSlot {
    let class = match plan.families.texture.slots[&index].decl {
        Some(decl) => crate::lower::texture::identity_class(&decl)
            .unwrap_or_else(|| panic!("texture slot {index} has no identity class: {decl:?}")),
        None => (plan.families.sampler.sampled_slots())
            .find(|(slot, _)| *slot == index)
            .map(|(_, i)| i.class)
            .unwrap_or_else(|| panic!("texture slot {index} is neither declared nor sampled")),
    };
    ResourceSlot {
        stage: plan.stage,
        kind: ResourceKind::Heap(HandleClass::Image(class)),
        index: 0,
    }
}

/// `image` placed as `plan` reaches texture slot `index`: element `element` of the slot's set-1
/// array.
pub(crate) fn texture(plan: &Plan, index: u32, element: u32, image: Image) -> Image {
    Image {
        slot: texture_slot(plan, index),
        ..image
    }
    .at_element(element)
}

/// Whether [`bind`] fills push field `field`.
pub(crate) fn fills(field: PushField) -> bool {
    matches!(
        field,
        PushField::SlotGuestBase(_)
            | PushField::SlotBounds(_)
            | PushField::SlotBindOffset(_)
            | PushField::ZeroAddress
            | PushField::ConstexprSampler(_)
            | PushField::TextureSize(_)
    )
}

/// Gives each buffer bound at a `[[buffer(i)]]` slot without an address [`buffer_address`]`(i)`.
pub(crate) fn address(buffers: &mut [Buffer]) {
    for b in buffers {
        if let Some(slot) = b.slot.filter(|s| s.kind == ResourceKind::Buffer) {
            b.address.get_or_insert(buffer_address(slot.index));
        }
    }
}

/// The bytes of push field `field` where [`fills`] names it: a buffer slot's `SlotGuestBase` the
/// word of its buffer's address in `buffers`, its `SlotBounds` that buffer's length and its
/// `SlotBindOffset` its bind offset (0 unless [`field_at`] names one),
/// `ZeroAddress` the unmapped zero range, a texture or sampler slot's `SlotGuestBase` its
/// resource ID in `ids`, and a constexpr sampler's element 1 of its sampler array (the
/// interpreter's image model reads no sampler state). A texture slot's `TextureSize` is 0, which
/// the interpreter replaces by its image's (`spirv::interp`). `None` for every other field.
pub(crate) fn field(
    field: PushField,
    buffers: &[Buffer],
    ids: &BTreeMap<SlotRef, u64>,
) -> Option<Vec<u8>> {
    field_at(field, buffers, ids, &[])
}

/// [`field`] with buffer slot `i` bound at byte offset `r` of its buffer for each `(i, r)` of
/// `binds` (0 for the others): its `SlotGuestBase` the word of its buffer's address plus `r`, its
/// `SlotBounds` the bind offset and the buffer's length.
pub(crate) fn field_at(
    field: PushField,
    buffers: &[Buffer],
    ids: &BTreeMap<SlotRef, u64>,
    binds: &[(u32, u32)],
) -> Option<Vec<u8>> {
    let bind = |s: SlotRef| {
        (binds.iter())
            .find(|(i, _)| *i == s.index)
            .map_or(0, |(_, r)| *r)
    };
    let buffer = |s: SlotRef| {
        buffers
            .iter()
            .find(|b| {
                b.slot.is_some_and(|b| {
                    (b.stage, b.kind, b.index) == (s.stage, ResourceKind::Buffer, s.index)
                })
            })
            .unwrap_or_else(|| panic!("no buffer bound for {s:?}"))
    };
    Some(match field {
        PushField::SlotGuestBase(s) if s.class == SlotClass::Buffer => {
            let address = buffer(s).address.expect("an addressed buffer");
            slot_word(address + u64::from(bind(s)))
                .to_le_bytes()
                .to_vec()
        }
        PushField::SlotGuestBase(s) => ids
            .get(&s)
            .unwrap_or_else(|| panic!("no resource ID for {s:?}"))
            .to_le_bytes()
            .to_vec(),
        PushField::SlotBounds(s) => bounds_word(buffer(s).bytes.len(), bind(s).into()).to_vec(),
        // A bound kernel's storage view starts at its buffer: the residual is the bind offset.
        PushField::SlotBindOffset(s) => bind(s).to_le_bytes().to_vec(),
        PushField::ZeroAddress => ZERO_UNMAPPED.to_le_bytes().to_vec(),
        PushField::ConstexprSampler(_) => 1u32.to_le_bytes().to_vec(),
        PushField::TextureSize(_) => vec![0; 4],
        _ => return None,
    })
}

/// `plan`'s push block: what `answer` gives for each field, the unmapped zero range for
/// `ZeroAddress`, and zero for the others [`fills`] names, which [`bind`] writes. A field past the
/// push window and one nothing answers fail.
#[track_caller]
pub(crate) fn push_block(
    plan: &Plan,
    mut answer: impl FnMut(PushField) -> Option<Vec<u8>>,
) -> Vec<u8> {
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{f:?}: past the push window");
        };
        let zero = (f.field == PushField::ZeroAddress).then(|| ZERO_UNMAPPED.to_le_bytes());
        match answer(f.field).or(zero.map(Vec::from)) {
            Some(bytes) => push[offset as usize..][..bytes.len()].copy_from_slice(&bytes),
            None => assert!(fills(f.field), "unexpected push field {f:?}"),
        }
    }
    push
}

/// What [`push_block`] asks a test whose kernel reads its dispatch's region and no value of it:
/// zeros.
pub(crate) fn no_region(field: PushField) -> Option<Vec<u8>> {
    (field == PushField::DispatchRegion).then(|| vec![0; 32])
}

/// `res` completed for module `m`: its buffers [`address`]ed, and each of `m`'s push members
/// that [`fills`] names holding its [`field`].
pub(crate) fn bind(m: &TypedModule, res: Resources, ids: &BTreeMap<SlotRef, u64>) -> Resources {
    let members = m
        .push_members()
        .iter()
        .map(|member| (member.field, member.offset));
    fill(members.collect(), res, ids, &[])
}

/// [`bind`] from `plan`'s push fields: those the push block places.
pub(crate) fn bind_plan(plan: &Plan, res: Resources, ids: &BTreeMap<SlotRef, u64>) -> Resources {
    bind_plan_at(plan, res, ids, &[])
}

/// [`bind_plan`] with buffer slot `i` bound at byte offset `r` of its buffer for each `(i, r)` of
/// `binds` ([`field_at`]).
pub(crate) fn bind_plan_at(
    plan: &Plan,
    res: Resources,
    ids: &BTreeMap<SlotRef, u64>,
    binds: &[(u32, u32)],
) -> Resources {
    let members = (plan.push.fields.iter()).filter_map(|f| match f.loc {
        PushLoc::Push { offset } => Some((f.field, offset)),
        _ => None,
    });
    fill(members.collect(), res, ids, binds)
}

/// `res`'s buffers [`address`]ed, and each push field of `members` (with its byte offset) that
/// [`fills`] names holding its [`field_at`] under `binds`.
fn fill(
    members: Vec<(PushField, u32)>,
    mut res: Resources,
    ids: &BTreeMap<SlotRef, u64>,
    binds: &[(u32, u32)],
) -> Resources {
    address(&mut res.buffers);
    for (f, offset) in members {
        let Some(bytes) = field_at(f, &res.buffers, ids, binds) else {
            continue;
        };
        let at = offset as usize;
        if res.push.len() < at + bytes.len() {
            res.push.resize(at + bytes.len(), 0);
        }
        res.push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    res
}

/// `res` with the device's sequentially consistent fence word mapped: 4 zero bytes at
/// [`SEQ_CST_FENCE_WORD`] past the unmapped zero range [`fills`] names, which each `seq_cst` fence
/// and atomic operation adds to, the rest of that range still unmapped.
///
/// [`SEQ_CST_FENCE_WORD`]: crate::pipeline::SEQ_CST_FENCE_WORD
pub(crate) fn with_fence_word(mut res: Resources) -> Resources {
    res.buffers.push(Buffer {
        slot: None,
        address: Some(ZERO_UNMAPPED + crate::pipeline::SEQ_CST_FENCE_WORD),
        bytes: vec![0; 4],
    });
    res
}

/// The device address of [`with_constants`]' bytes.
pub(crate) const CONSTANTS: u64 = 0x6_0000_0000;

/// `res` with `plan`'s constant data mapped at [`CONSTANTS`], the buffer after `res`'s, where the
/// pipeline holds it (`PushField::ConstantDataAddress`).
pub(crate) fn with_constants(plan: &Plan, mut res: Resources) -> Resources {
    let Some(blob) = plan.families.access.blob.as_ref().filter(|b| b.device) else {
        return res;
    };
    res.buffers.push(Buffer {
        slot: None,
        address: Some(CONSTANTS),
        bytes: ConstantData::new(blob.bytes.clone(), blob.addresses.clone())
            .at(CONSTANTS)
            .into_owned(),
    });
    let field = (plan.push.fields.iter()).find(|f| f.field == PushField::ConstantDataAddress);
    let Some(PushLoc::Push { offset }) = field.map(|f| f.loc) else {
        panic!("the constant data's address is not pushed");
    };
    let at = offset as usize;
    if res.push.len() < at + 8 {
        res.push.resize(at + 8, 0);
    }
    res.push[at..at + 8].copy_from_slice(&CONSTANTS.to_le_bytes());
    res
}

/// The device address of [`with_zero`]'s zero range.
pub(crate) const ZERO: u64 = 0x7_0000_0000;

/// `res` with the zero range mapped: 16 zero bytes at [`ZERO`], the buffer after `res`'s, which
/// `plan`'s `ZeroAddress` names, so a contained load outside its buffer reads zero there where
/// the unmapped range ([`fills`]) would trap.
pub(crate) fn with_zero(plan: &Plan, mut res: Resources) -> Resources {
    res.buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    for f in &plan.push.fields {
        if let (PushField::ZeroAddress, PushLoc::Push { offset }) = (f.field, f.loc) {
            let at = offset as usize;
            res.push[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
        }
    }
    res
}

/// A harness's images placed in the set-1 arrays ([`place`]).
pub(crate) struct Placed {
    /// The images as the interpreter binds them: each array's elements consecutive from 0, element
    /// 0 its null element's stand-in.
    pub images: Vec<Image>,
    /// Each texture slot's first element: the low word of its resource ID, and of a slot with
    /// level views its `PushField::TextureLevelBase`.
    pub base: BTreeMap<u32, u32>,
    /// The caller's image each placed one is, and the caller's slot and element for it; `None`
    /// for a null element's stand-in.
    from: Vec<Option<(usize, ResourceSlot, u32)>>,
}

impl Placed {
    /// The resource IDs of the slots placed, texture slot `t`'s naming its first element with
    /// `word(t)`, at `stage`.
    pub(crate) fn ids(
        &self,
        stage: crate::pipeline::sym::Stage,
        word: impl Fn(u32) -> u32,
    ) -> BTreeMap<SlotRef, u64> {
        (self.base.iter())
            .map(|(&t, &e)| {
                let slot = SlotRef {
                    stage,
                    class: SlotClass::Texture,
                    index: t,
                };
                (slot, resource_id(e, word(t)))
            })
            .collect()
    }

    /// `res` completed for module `m` ([`bind`]) with these slots' resource IDs, texture slot
    /// `t`'s carrying `word(t)`, and each slot's `PushField::TextureLevelBase` its first element
    /// and `PushField::TextureSize` the size of its image there.
    pub(crate) fn bind(
        &self,
        m: &TypedModule,
        res: Resources,
        word: impl Fn(u32) -> u32,
    ) -> Resources {
        let stage =
            (self.images.first()).map_or(crate::pipeline::sym::Stage::Kernel, |i| i.slot.stage);
        let mut res = bind(m, res, &self.ids(stage, word));
        for member in m.push_members() {
            let word = match member.field {
                PushField::TextureLevelBase(slot) => {
                    self.base.get(&slot.index).copied().unwrap_or(0)
                }
                PushField::TextureSize(slot) => self.size(slot.index),
                _ => continue,
            };
            let at = member.offset as usize;
            if res.push.len() < at + 4 {
                res.push.resize(at + 4, 0);
            }
            res.push[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        res
    }

    /// The size word of texture slot `t`: its first image's width and, 16 bits up, its height; 0
    /// where the slot holds none.
    pub(crate) fn size(&self, t: u32) -> u32 {
        let placed = self.images.iter().zip(&self.from);
        let mut first = placed.filter_map(|(image, from)| {
            let (_, slot, element) = (*from)?;
            (slot.index == t && element == 0).then_some(image.extent)
        });
        first
            .next()
            .map_or(0, |[width, height, _]| width | height << 16)
    }

    /// The interpreter's images after a run, back in the caller's order with the caller's slots
    /// and elements.
    pub(crate) fn unplace(&self, out: Vec<Image>) -> Vec<Image> {
        let mut back: Vec<Option<Image>> = vec![None; self.from.iter().flatten().count()];
        for (img, from) in out.into_iter().zip(&self.from) {
            if let Some((at, slot, element)) = *from {
                back[at] = Some(Image { slot, ..img }.at_element(element));
            }
        }
        back.into_iter().map(|i| i.expect("every image")).collect()
    }
}

/// `images` placed as `plan` reaches them, each naming texture slot `image.slot.index` (its slot
/// otherwise a placeholder) at `image.element` of the slot's run (its level views, or element 0
/// alone): the slots' runs follow one another in their class's set-1 array, lower slots first,
/// from element 1. Element 0 of each array is the null element, which `is_null` tests a resource
/// ID's element against (`lower::texture`): an image of one texel stands in for it, which no access
/// of a placed slot reads.
pub(crate) fn place(plan: &Plan, images: &[Image]) -> Placed {
    let mut runs: BTreeMap<u32, u32> = BTreeMap::new();
    for img in images {
        let n = runs.entry(img.slot.index).or_insert(0);
        *n = (*n).max(img.element + 1);
    }
    let mut next: BTreeMap<ResourceSlot, u32> = BTreeMap::new();
    let mut base = BTreeMap::new();
    for (&t, &n) in &runs {
        let at = next.entry(texture_slot(plan, t)).or_insert(1);
        base.insert(t, *at);
        *at += n;
    }
    let mut placed: Vec<(Option<usize>, Image)> = (images.iter().enumerate())
        .map(|(i, img)| {
            let t = img.slot.index;
            (
                Some(i),
                texture(plan, t, base[&t] + img.element, img.clone()),
            )
        })
        .collect();
    placed.extend((next.keys()).map(|&array| (None, Image::new(array, [1, 1, 1], 1, 1, 1))));
    placed.sort_by_key(|(_, img)| (img.slot, img.element));
    let from = (placed.iter())
        .map(|(i, _)| i.map(|i| (i, images[i].slot, images[i].element)))
        .collect();
    Placed {
        images: placed.into_iter().map(|(_, img)| img).collect(),
        base,
        from,
    }
}
