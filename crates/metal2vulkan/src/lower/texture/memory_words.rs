//! The texels of a `ulong` texture buffer that a texture atomic updates, as the memory they are.
//!
//! No storage texel buffer of the runtime's is an `R64_UINT` view, but a texture buffer's texels are
//! its buffer's bytes: element `i` is the `u64` at `8 * i` past its first texel, the low word in R
//! and the high word in G as the memory of a little-endian device holds them. So a slot such an
//! atomic updates makes every access of its texels there, at the address
//! `PushField::TexelBufferMemory` holds, each a relaxed 64-bit buffer atomic at `Device` scope:
//! one word that a barrier of the function orders for all of them, as one image's texels are. The
//! field holds the texture buffer's width too (nil's 0), inside which each access is tested, on
//! every device: Metal reads zero past it and stores nothing.

use crate::air::intrinsics::ImageDim;
use crate::device::requirements::VkFeature;
use crate::error::{Capability, Error, Feature, Unsupported};
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, Scope, Semantics};

use super::{Coord, ImageRef, SlotPlan, TexelClass};

/// The words an access through the memory adds, at most: the address, the length's test and the
/// arm.
pub(super) const WORDS: u32 = 96;

/// Whether slot `s` is a `ulong` texture buffer a texture atomic updates.
fn updated(s: &SlotPlan) -> bool {
    s.uses.atomic
        && s.texel == Some(TexelClass::Uint64)
        && s.shape.is_some_and(|shape| shape.dim == ImageDim::Buffer)
}

/// Whether `plan` reaches a texture's texels as the memory they are, which a barrier of texture
/// memory then orders too.
pub(crate) fn held(plan: &Plan) -> bool {
    plan.families.texture.slots.values().any(updated)
}

/// Refuse an update of `image`, a `ulong` texture buffer, that has no form: through a handle, whose
/// table entry holds an element and no address, and on a device without 64-bit buffer atomics.
pub(super) fn check(cx: &SelectCx<'_>, image: ImageRef) -> Result<(), Error> {
    if image.heap() {
        return Err(Unsupported::not_implemented(Feature::ImageAtomics).into());
    }
    if !cx.profile.fields().leaf.buffer_int64_atomics {
        return Err(Unsupported::needs(
            Feature::ImageAtomics,
            Capability::Feature(VkFeature::ShaderBufferInt64Atomics),
        )
        .into());
    }
    Ok(())
}

/// The texels of a slot of [`updated`]'s.
pub(super) struct MemoryWords {
    /// The device address of the first.
    address: SValue,
    /// How many there are.
    count: SValue,
}

/// `image`'s texels as memory, where it is a slot of [`updated`]'s.
pub(super) fn of(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: &ImageRef,
) -> BResult<Option<MemoryWords>> {
    let ImageRef::Slot(index) = *image else {
        return Ok(None);
    };
    let slot = cx.plan.families.texture.slots.get(&index);
    let Some(slot) = slot.filter(|s| updated(s)).map(|s| s.slot) else {
        return Ok(None);
    };
    let held = cx.push_field(fb, PushField::TexelBufferMemory(slot))?;
    let memory = fb.composite_extract(held, &[0])?;
    let count = fb.composite_extract(memory, &[2])?;
    let (first, u64_) = (fb.vector_shuffle(memory, memory, &[0, 1])?, fb.uint_ty(64)?);
    let address = fb.convert(ConvOp::Bitcast, first, u64_)?;
    Ok(Some(MemoryWords { address, count }))
}

impl MemoryWords {
    /// Whether texel `at` is inside, and its place, which only an access inside may take.
    fn place(&self, fb: &mut FunctionBuilder<'_>, at: SValue) -> BResult<SValue> {
        let u64_ = fb.uint_ty(64)?;
        let index = fb.convert(ConvOp::UConvert, at, u64_)?;
        let eight = fb.u64_value(8)?;
        let offset = fb.binary(BinOp::IMul, index, eight)?;
        let address = fb.binary(BinOp::IAdd, self.address, offset)?;
        fb.device_place(address, u64_)
    }

    /// Do `store` at the place of the texel at `at`; nothing outside.
    pub(super) fn update(
        &self,
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        at: &Coord,
        store: impl FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>,
    ) -> BResult<()> {
        let at = cx.operand(fb, at.plane)?;
        let inside = fb.binary(BinOp::ULessThan, at, self.count)?;
        let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let place = self.place(fb, at)?;
            store(fb, place)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(&mut (), inside, then, None)?;
        Ok(())
    }

    /// Store lane 0 of held `ulong` texel `v` at `at`, which is all Metal's write stores.
    pub(super) fn write(
        &self,
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        (at, v): (&Coord, SValue),
    ) -> BResult<()> {
        let x = fb.composite_extract(v, &[0])?;
        self.update(cx, fb, at, |fb, place| {
            fb.atomic_store(place, Scope::Device, Semantics::RELAXED, x)
        })
    }

    /// Metal's `ulong` texel `(value, 0, 0, 1)` at `at`, its value 0 outside.
    pub(super) fn read(
        &self,
        cx: &mut EmitCx<'_>,
        fb: &mut FunctionBuilder<'_>,
        at: &Coord,
    ) -> BResult<SValue> {
        let at = cx.operand(fb, at.plane)?;
        let inside = fb.binary(BinOp::ULessThan, at, self.count)?;
        let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let place = self.place(fb, at)?;
            let value = fb.atomic_load(place, Scope::Device, Semantics::RELAXED)?;
            Ok(ArmEnd::FallThrough(vec![value]))
        });
        let other: ArmFn<'_, ()> =
            Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![fb.u64_value(0)?])));
        let value = fb.if_(&mut (), inside, then, Some(other))?.0;
        let [value] = value[..] else {
            return Err(cx.fail("a texture buffer's word without its value"));
        };
        let (zero, one) = (fb.u64_value(0)?, fb.u64_value(1)?);
        let u64_ = fb.uint_ty(64)?;
        let ty = fb.vec_of(u64_, 4)?;
        fb.composite_construct(ty, &[value, zero, zero, one])
    }
}
