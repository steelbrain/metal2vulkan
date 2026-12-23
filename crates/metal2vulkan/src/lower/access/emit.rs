//! Emission of the access strategies.

use std::collections::BTreeSet;

use crate::air::ir::{InstId, ValueId};
use crate::lower::emit::EmitCx;
use crate::memory::contain;
use crate::memory::leaf::{self, u32_op, Leaf, Units, WordMem, WordOps};
use crate::memory::views::{self, UnitViews, View};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{
    AtomicOp, BinOp, ConstKind, Constant, MemAccess, Scope, Semantics, Type, UnOp, ValueOrigin,
};

use super::psb::{self, PsbMem};
use super::{
    Access, AccessStrategy, Gep, IndexForm, PtrOp, PtrSide, SlotLowering, Target, BLOB_ROOT,
};

/// The word memory of one descriptor view, loaded and stored with memory operands (a coherence,
/// and `Volatile`). Sub-word stores are two relaxed device-scope word atomics, except where the
/// slot's narrow views hold the leaf's units; a 16-byte (8-byte) leaf at an offset proven a
/// multiple of its size is one `uvec4` (`uvec2`) where the slot has that view.
#[derive(Clone, Copy, Debug)]
pub(super) struct ViewMem(pub(super) View, pub(super) WordOps, pub(super) UnitViews);

impl ViewMem {
    /// The narrow view of `bytes`-byte units: present whenever [`WordMem::units`] says so.
    fn narrow(&self, bytes: u32) -> BResult<views::NarrowView> {
        self.2.of(bytes).ok_or(self.missing())
    }

    /// The vector view of `lanes`-word units: present whenever [`WordMem::units`] says so.
    fn vec(&self, lanes: u32) -> BResult<views::VecView> {
        self.2.vec(lanes).ok_or(self.missing())
    }

    fn missing(&self) -> crate::spirv::error::BuildError {
        crate::spirv::error::BuildError::Dangling(crate::spirv::error::Dangling::Global(
            self.0.global,
        ))
    }
}

impl WordMem for ViewMem {
    fn read_vec(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        lanes: u32,
        index: SValue,
    ) -> BResult<SValue> {
        let view = self.vec(lanes)?;
        let access = self.1.access(fb, MemAccess::default(), false)?;
        views::read_vec(fb, view, index, access)
    }

    fn write_vec(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        lanes: u32,
        index: SValue,
        value: SValue,
    ) -> BResult<()> {
        let view = self.vec(lanes)?;
        let access = self.1.access(fb, MemAccess::default(), true)?;
        views::write_vec(fb, view, index, value, access)
    }

    fn units(&self) -> Units {
        self.2.units()
    }

    fn read_unit(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        bytes: u32,
        index: SValue,
    ) -> BResult<SValue> {
        let view = self.narrow(bytes)?;
        let access = self.1.access(fb, MemAccess::default(), false)?;
        views::read_unit(fb, view, index, access)
    }

    fn write_unit(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        bytes: u32,
        index: SValue,
        value: SValue,
    ) -> BResult<()> {
        let view = self.narrow(bytes)?;
        let access = self.1.access(fb, MemAccess::default(), true)?;
        views::write_unit(fb, view, index, value, access)
    }

    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
        if self.1 == WordOps::default() {
            return views::read_word(fb, self.0, word);
        }
        let p = views::word_ptr(fb, self.0, word)?;
        let access = self.1.access(fb, MemAccess::default(), false)?;
        fb.load(p, access)
    }

    fn write(&mut self, fb: &mut FunctionBuilder<'_>, word: SValue, value: SValue) -> BResult<()> {
        let p = views::word_ptr(fb, self.0, word)?;
        let access = self.1.access(fb, MemAccess::default(), true)?;
        fb.store(p, value, access)
    }

    fn sixteen(&mut self, fb: &mut FunctionBuilder<'_>, off: SValue) -> BResult<Option<SValue>> {
        if self.2.vec(4).is_none() {
            return Ok(None);
        }
        super::quad::multiple_of_16(fb, off).map(Some)
    }

    fn write_sixteen(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        off: SValue,
        value: SValue,
    ) -> BResult<()> {
        let four = fb.u32_value(4)?;
        let index = u32_op(fb, BinOp::ShiftRightLogical, off, four)?;
        self.write_vec(fb, 4, index, value)
    }

    fn write_bits(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        word: SValue,
        mask: SValue,
        bits: SValue,
    ) -> BResult<()> {
        let p = views::word_ptr(fb, self.0, word)?;
        let keep = fb.unary(UnOp::Not, mask)?;
        let clear = fb.binary(BinOp::BitwiseOr, keep, bits)?;
        fb.atomic(AtomicOp::And, p, Scope::Device, Semantics::RELAXED, clear)?;
        fb.atomic(AtomicOp::Or, p, Scope::Device, Semantics::RELAXED, bits)?;
        Ok(())
    }
}

/// The word memory of one target: a descriptor view or a device address.
#[derive(Clone, Copy, Debug)]
pub(super) enum Mem {
    View(ViewMem),
    Psb(PsbMem),
}

impl Mem {
    /// The same memory, loaded and stored with `ops`.
    pub(super) fn with(self, ops: WordOps) -> Mem {
        match self {
            Mem::View(ViewMem(view, _, units)) => Mem::View(ViewMem(view, ops, units)),
            Mem::Psb(m) => Mem::Psb(m.with(ops)),
        }
    }
}

impl WordMem for Mem {
    fn read(&mut self, fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
        match self {
            Mem::View(m) => m.read(fb, word),
            Mem::Psb(m) => m.read(fb, word),
        }
    }

    fn write(&mut self, fb: &mut FunctionBuilder<'_>, word: SValue, value: SValue) -> BResult<()> {
        match self {
            Mem::View(m) => m.write(fb, word, value),
            Mem::Psb(m) => m.write(fb, word, value),
        }
    }

    fn write_bits(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        word: SValue,
        mask: SValue,
        bits: SValue,
    ) -> BResult<()> {
        match self {
            Mem::View(m) => m.write_bits(fb, word, mask, bits),
            Mem::Psb(m) => m.write_bits(fb, word, mask, bits),
        }
    }

    fn units(&self) -> Units {
        match self {
            Mem::View(m) => m.units(),
            Mem::Psb(m) => m.units(),
        }
    }

    fn read_vec(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        lanes: u32,
        index: SValue,
    ) -> BResult<SValue> {
        match self {
            Mem::View(m) => m.read_vec(fb, lanes, index),
            Mem::Psb(m) => m.read_vec(fb, lanes, index),
        }
    }

    fn write_vec(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        lanes: u32,
        index: SValue,
        value: SValue,
    ) -> BResult<()> {
        match self {
            Mem::View(m) => m.write_vec(fb, lanes, index, value),
            Mem::Psb(m) => m.write_vec(fb, lanes, index, value),
        }
    }

    fn read_unit(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        bytes: u32,
        index: SValue,
    ) -> BResult<SValue> {
        match self {
            Mem::View(m) => m.read_unit(fb, bytes, index),
            Mem::Psb(m) => m.read_unit(fb, bytes, index),
        }
    }

    fn write_unit(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        bytes: u32,
        index: SValue,
        value: SValue,
    ) -> BResult<()> {
        match self {
            Mem::View(m) => m.write_unit(fb, bytes, index, value),
            Mem::Psb(m) => m.write_unit(fb, bytes, index, value),
        }
    }

    fn whole(&self) -> bool {
        match self {
            Mem::View(m) => m.whole(),
            Mem::Psb(m) => m.whole(),
        }
    }

    fn sixteen(&mut self, fb: &mut FunctionBuilder<'_>, off: SValue) -> BResult<Option<SValue>> {
        match self {
            Mem::View(m) => m.sixteen(fb, off),
            Mem::Psb(m) => m.sixteen(fb, off),
        }
    }

    fn write_sixteen(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        off: SValue,
        value: SValue,
    ) -> BResult<()> {
        match self {
            Mem::View(m) => m.write_sixteen(fb, off, value),
            Mem::Psb(m) => m.write_sixteen(fb, off, value),
        }
    }

    fn read_whole(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        off: SValue,
        at: u32,
        ty: TypeId,
        align: u32,
    ) -> BResult<SValue> {
        match self {
            Mem::View(m) => m.read_whole(fb, off, at, ty, align),
            Mem::Psb(m) => m.read_whole(fb, off, at, ty, align),
        }
    }

    fn write_whole(
        &mut self,
        fb: &mut FunctionBuilder<'_>,
        off: SValue,
        at: u32,
        value: SValue,
        align: u32,
    ) -> BResult<()> {
        match self {
            Mem::View(m) => m.write_whole(fb, off, at, value, align),
            Mem::Psb(m) => m.write_whole(fb, off, at, value, align),
        }
    }
}

/// One candidate slot, ready to access: its word memory, the byte offset in it, and the
/// in-shader containment condition when it has one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Prepared {
    pub(super) mem: Mem,
    pub(super) off: SValue,
    /// Whether the access is in range, where it is checked: a store or an atomic sits in
    /// `if_(inb)`.
    pub(super) inb: Option<SValue>,
    /// A load out of bounds already reads zeros: its units' places select the zero range
    /// (`PsbMem::outside`), so its value takes no select.
    pub(super) reads_zero: bool,
}

/// Prepare `t` for an access of `n` bytes at Metal offset `m`, a load or a copy's read where
/// `read`, a speculative load where `speculative`.
///
/// Under the identity domains a slot an access may reach at an offset that is not a
/// translation-time constant (`AccessPlan::variable`) is checked where `m` is not a constant, or
/// for a speculative load (`Access::speculative`, a load the program did not run there, which a
/// binding shorter than the object or none at all may not hold) at any `m`, against its buffer
/// (`psb::in_buffer`): `m`, read as signed, plus the bytes before the bind
/// offset, under the slot's limit for `n` bytes (`psb::limit`), both from the slot's `SlotBounds`
/// and made once per function (`EmitCx::slot_limit`), the normative check (`contain::in_bounds`)
/// in `u32`. So an offset before the bind offset is inside where the
/// buffer holds it, as Metal reads it, and outside before the buffer's start. A load outside reads
/// each unit at `ZeroAddress`, 16 bytes of zeros, with one select of the unit's address and none
/// of its value; a store or atomic outside is in the closed `if_(inb)` and runs nothing. Nil and a
/// slot shorter than one access push a length the check fails for every offset, so neither reads
/// nor writes there.
///
/// A storage view whose pipeline's robustness contains it (`AccessPlan::robust_views`) is read and
/// written at its residual plus `m` with no check: outside the view's bound range a load reads
/// zero and a store changes nothing, by robust buffer access 2. A uniform view
/// (`AccessPlan::uniform`) is read at `m` alone, its descriptor starting at the bind address.
pub(super) fn prepare(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Target,
    m: SValue,
    (n, read): (u32, bool),
    speculative: bool,
) -> BResult<Prepared> {
    prepare_access(cx, fb, t, m, (n, read), (false, speculative))
}

/// [`prepare`] for an atomic of `n` bytes: a storage view's atomic is checked against its bound
/// range in the shader even where the pipeline's robustness contains the view
/// (`AccessPlan::robust_views`), since robust buffer access 2 leaves the value an atomic outside
/// the range returns undefined, where an atomic outside its buffer here returns zero.
pub(super) fn prepare_atomic(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Target,
    m: SValue,
    n: u32,
) -> BResult<Prepared> {
    prepare_access(cx, fb, t, m, (n, false), (true, false))
}

/// [`prepare`], a robust storage view checked where `atomic`.
fn prepare_access(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Target,
    m: SValue,
    (n, read): (u32, bool),
    (atomic, speculative): (bool, bool),
) -> BResult<Prepared> {
    let Some(choice) = cx.plan.slots.get(t.slot).copied().flatten() else {
        return Err(cx.fail("an access names an unplanned slot"));
    };
    let lowering = cx.plan.families.access.slots.get(t.slot).copied().flatten();
    let ops = WordOps::of(crate::lower::sync::memory_model::coherence(cx.plan));
    if let Some(SlotLowering::Psb { .. }) = lowering {
        // A slot whose address the binder holds to an alignment is reached from that address as
        // it is (its biased word), a leaf at an offset proven a multiple of 8 or 16 accessed at
        // that alignment up to the address's; any other from the word below each access.
        let aligned = cx.plan.families.access.aligned.get(&t.slot).copied();
        let a = match aligned {
            Some(held) => {
                let base = super::pointer::direct_base(cx, fb, choice.slot)?;
                psb::prepare_direct(base, m, held)
            }
            None => {
                let address = super::pointer::slot_address(cx, fb, choice.slot)?;
                psb::prepare_at(fb, address, m)?
            }
        };
        let units = cx.plan.families.access.psb_units;
        let read_only = cx.plan.families.access.unwritten.contains(&t.slot);
        let mut mem = a.mem.with(ops).with_units(units).read_only(read_only);
        let checked = cx.plan.families.access.variable.contains(&choice.slot)
            && (speculative || leaf::known(fb, m)?.is_none());
        if checked {
            let limit = cx.slot_limit(fb, choice.slot, n)?;
            let inb = psb::in_buffer(fb, m, limit)?;
            if read {
                let zero = cx.push_field(fb, PushField::ZeroAddress)?;
                mem = mem.outside(inb, zero);
            }
            return Ok(Prepared {
                mem: Mem::Psb(mem),
                off: a.off,
                inb: Some(inb),
                reads_zero: read,
            });
        }
        return Ok(Prepared {
            mem: Mem::Psb(mem),
            off: a.off,
            inb: None,
            reads_zero: false,
        });
    }
    let Some(view) = cx.decl.families.access.views.get(t.slot).copied().flatten() else {
        return Err(cx.fail("an access names an undeclared slot view"));
    };
    // A uniform view's descriptor starts at the bind address (`AccessPlan::uniform`): its offset
    // is the access's own, a constant.
    let off = match cx.plan.families.access.uniform.contains(&t.slot) {
        true => m,
        false => {
            let residual = cx.push_field(fb, PushField::SlotBindOffset(choice.slot))?;
            u32_op(fb, BinOp::IAdd, residual, m)?
        }
    };
    let units = cx
        .decl
        .families
        .access
        .units
        .get(t.slot)
        .copied()
        .unwrap_or(UnitViews::NONE);
    if cx.plan.families.access.robust_views && !atomic {
        return Ok(Prepared {
            mem: Mem::View(ViewMem(view, ops, units)),
            off,
            inb: None,
            reads_zero: false,
        });
    }
    let size = views::storage_bytes(fb, view)?;
    let inb = contain::in_bounds(fb, off, size, u64::from(n))?;
    // Read at a clamped offset (word 0 exists: a bound range is never empty).
    let zero = fb.u32_value(0)?;
    let off = fb.select(inb, off, zero)?;
    Ok(Prepared {
        mem: Mem::View(ViewMem(view, ops, units)),
        off,
        inb: Some(inb),
        reads_zero: false,
    })
}

/// Load `leaf` from `p`, contained: the value, or 0 out of bounds.
fn load_one(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, p: Prepared) -> BResult<SValue> {
    let mut mem = p.mem;
    let v = leaf::load(fb, &mut mem, leaf, p.off)?;
    match p.inb {
        None => Ok(v),
        Some(_) if p.reads_zero => Ok(v),
        Some(inb) => leaf::contained(fb, leaf, inb, v),
    }
}

/// Store `v` as `leaf` at `p`, contained. Returns whether the store merges a partial word
/// ([`leaf::store`]).
fn store_one(fb: &mut FunctionBuilder<'_>, leaf: &Leaf, p: Prepared, v: SValue) -> BResult<bool> {
    let mut mem = p.mem;
    match p.inb {
        Some(inb) => {
            let leaf = *leaf;
            let then: ArmFn<'_, bool> = Box::new(move |fb, merged| {
                let mut mem = p.mem;
                *merged = leaf::store(fb, &mut mem, &leaf, p.off, v)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let mut merged = false;
            fb.if_(&mut merged, inb, then, None)?;
            Ok(merged)
        }
        None => leaf::store(fb, &mut mem, leaf, p.off, v),
    }
}

/// Part `i` of fat pointer `p` (0 the root, 1 the offset): a constant pointer's part, known at
/// translation time, or the extracted word.
pub(super) fn fat_part(fb: &mut FunctionBuilder<'_>, p: SValue, i: u32) -> BResult<SValue> {
    if let ValueOrigin::Const(c) = fb.origin(p)? {
        let part = match &fb.module().consts().get(c)?.kind {
            ConstKind::Plain(Constant::Composite { parts, .. }) if parts.len() == 2 => {
                parts.get(i as usize).copied()
            }
            _ => None,
        };
        if let Some(part) = part {
            return fb.module().const_value(part);
        }
    }
    fb.composite_extract(p, &[i])
}

/// The fat pointer `(root, off)` of type `ty`: a constant when both parts are known.
fn fat(fb: &mut FunctionBuilder<'_>, ty: TypeId, root: SValue, off: SValue) -> BResult<SValue> {
    if let (Some(r), Some(o)) = (leaf::known(fb, root)?, leaf::known(fb, off)?) {
        let r = fb.u32_const(r)?;
        let o = fb.u32_const(o)?;
        let c = fb.module().constant(Constant::Composite {
            ty,
            parts: [r, o].into(),
        })?;
        return fb.module().const_value(c);
    }
    fb.composite_construct(ty, &[root, off])
}

/// The accessed value of a load, or the stored value's store.
pub(super) fn access(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &Access,
    stored: Option<SValue>,
) -> BResult<Option<SValue>> {
    let p = cx.operand(fb, a.ptr)?;
    let m = fat_part(fb, p, 1)?;
    access_at(cx, fb, a, p, m, stored)
}

/// The access `a` of its leaf at Metal offset `m` of fat pointer `p` (`a.ptr`'s value, or that
/// pointer displaced by a memory intrinsic): the loaded value, or the stored value's store.
pub(super) fn access_at(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &Access,
    p: SValue,
    m: SValue,
    stored: Option<SValue>,
) -> BResult<Option<SValue>> {
    // A `*_coherent` access's own coherence, or the function's; `Volatile` for a volatile one.
    let ops = WordOps {
        coherence: a
            .coherence
            .unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan)),
        volatile: a.volatile,
    };
    let mut prepared = Vec::with_capacity(a.targets.len());
    for t in &a.targets {
        let mut p = prepare(
            cx,
            fb,
            t,
            m,
            (a.leaf.bytes, stored.is_none()),
            a.speculative,
        )?;
        p.mem = p.mem.with(ops);
        prepared.push((t.root, t.slot, p));
    }
    let leaf = a.leaf;
    // A pointer that may point into the blob reads it under `BLOB_ROOT` (never stored).
    let blob = match a.blob {
        true => Some(super::blob::words_of(cx, fb)?),
        false => None,
    };
    if let Some(decl) = blob {
        if stored.is_some() {
            return Err(cx.fail("a store through a pointer into the constant blob"));
        }
        let root = fat_part(fb, p, 0)?;
        let mut cases: Vec<(Vec<u32>, ArmFn<'_, ()>)> = Vec::with_capacity(prepared.len() + 1);
        for (r, _, prep) in prepared.iter().copied() {
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let v = load_one(fb, &leaf, prep)?;
                Ok(ArmEnd::FallThrough(leaf::carried(fb, &leaf, Some(v))?))
            });
            cases.push((vec![r], arm));
        }
        let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let v = super::blob::load_decl(fb, decl, &leaf, m)?;
            Ok(ArmEnd::FallThrough(leaf::carried(fb, &leaf, Some(v))?))
        });
        cases.push((vec![BLOB_ROOT], arm));
        let default: ArmFn<'_, ()> =
            Box::new(move |fb, _| Ok(ArmEnd::FallThrough(leaf::carried(fb, &leaf, None)?)));
        let merged = fb.switch_at_use(&mut (), root, cases, default)?;
        return leaf::merged(fb, &leaf, &merged.0).map(Some);
    }
    match (prepared.as_slice(), stored) {
        // No candidate slot: only null, whose dereference Metal leaves undefined.
        ([], None) => Ok(Some(leaf::zero(fb, &leaf)?)),
        ([], Some(_)) => Ok(None),
        // One candidate: a null root dereferences it at the null pointer's offset, which Metal
        // leaves undefined and containment keeps inside the slot.
        ([(_, _, one)], None) => Ok(Some(load_one(fb, &leaf, *one)?)),
        ([(_, slot, one)], Some(v)) => {
            if store_one(fb, &leaf, *one, v)? {
                cx.merged.insert(*slot);
            }
            Ok(None)
        }
        (many, stored) => {
            let root = fat_part(fb, p, 0)?;
            // The slots whose arm's store merged a partial word.
            type Slots = BTreeSet<usize>;
            let mut cases: Vec<(Vec<u32>, ArmFn<'_, Slots>)> = Vec::with_capacity(many.len());
            for (r, slot, prep) in many.iter().copied() {
                let arm: ArmFn<'_, Slots> = Box::new(move |fb, merged| match stored {
                    None => {
                        let v = load_one(fb, &leaf, prep)?;
                        Ok(ArmEnd::FallThrough(leaf::carried(fb, &leaf, Some(v))?))
                    }
                    Some(v) => {
                        if store_one(fb, &leaf, prep, v)? {
                            merged.insert(slot);
                        }
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    }
                });
                cases.push((vec![r], arm));
            }
            let default: ArmFn<'_, Slots> = Box::new(move |fb, _| match stored {
                None => Ok(ArmEnd::FallThrough(leaf::carried(fb, &leaf, None)?)),
                Some(_) => Ok(ArmEnd::FallThrough(Vec::new())),
            });
            let mut merged = Slots::new();
            let out = fb.switch_at_use(&mut merged, root, cases, default)?;
            cx.merged.extend(merged);
            match stored {
                None => leaf::merged(fb, &leaf, &out.0).map(Some),
                Some(_) => Ok(None),
            }
        }
    }
}

/// A `getelementptr`'s `u32` offset: `base`, the constant `konst` past it, and each term's index
/// times its stride, mod 2^32.
pub(super) fn gep_offset(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    base: SValue,
    (konst, terms): (u32, &[(ValueId, u32, IndexForm)]),
) -> BResult<SValue> {
    let mut off = base;
    if konst != 0 {
        let c = fb.u32_value(konst)?;
        off = fb.binary(BinOp::IAdd, off, c)?;
    }
    for &(v, stride, form) in terms {
        let x = cx.operand(fb, v)?;
        let mut x = index_u32(fb, x, form)?;
        if stride != 1 {
            let s = fb.u32_value(stride)?;
            x = fb.binary(BinOp::IMul, x, s)?;
        }
        off = fb.binary(BinOp::IAdd, off, x)?;
    }
    Ok(off)
}

/// The entry a load of an argument array at byte offset `off` reads, of elements of `size` bytes:
/// element `k = off / size`, clamped to `[lo, hi]`, is entry `first + (k - lo)`.
pub(super) fn table_entry(
    fb: &mut FunctionBuilder<'_>,
    off: SValue,
    size: u32,
    (first, [lo, hi]): (u32, [u32; 2]),
) -> BResult<SValue> {
    let size = fb.u32_value(size)?;
    let k = fb.binary(BinOp::UDiv, off, size)?;
    let (lo, hi) = (fb.u32_value(lo)?, fb.u32_value(hi)?);
    let below = fb.binary(BinOp::ULessThan, k, lo)?;
    let k = fb.select(below, lo, k)?;
    let above = fb.binary(BinOp::ULessThan, hi, k)?;
    let k = fb.select(above, hi, k)?;
    let delta = fb.binary(BinOp::ISub, k, lo)?;
    let base = fb.u32_value(first)?;
    fb.binary(BinOp::IAdd, base, delta)
}

/// The index operand `x` (held in `form`) as the index value mod 2^32.
pub(super) fn index_u32(
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    form: IndexForm,
) -> BResult<SValue> {
    match form {
        IndexForm::Word | IndexForm::WordZero => Ok(x),
        IndexForm::Narrow { bits } => {
            let s = fb.u32_value(32 - u32::from(bits))?;
            let up = fb.binary(BinOp::ShiftLeftLogical, x, s)?;
            fb.binary(BinOp::ShiftRightArithmetic, up, s)
        }
        IndexForm::Bool => {
            let ones = fb.u32_value(u32::MAX)?;
            let zero = fb.u32_value(0)?;
            fb.select(x, ones, zero)
        }
        IndexForm::BoolZero => {
            let one = fb.u32_value(1)?;
            let zero = fb.u32_value(0)?;
            fb.select(x, one, zero)
        }
        // A `u64`.
        IndexForm::Wide => crate::lower::arith::ops::low_word(fb, x),
    }
}

fn gep(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, g: &Gep) -> BResult<SValue> {
    let p = cx.operand(fb, g.base)?;
    let root = fat_part(fb, p, 0)?;
    let mut off = fat_part(fb, p, 1)?;
    let c = fb.u32_value(g.konst)?;
    off = u32_op(fb, BinOp::IAdd, off, c)?;
    for (v, stride, form) in &g.terms {
        let x = cx.operand(fb, *v)?;
        let x = index_u32(fb, x, *form)?;
        let s = fb.u32_value(*stride)?;
        let x = u32_op(fb, BinOp::IMul, x, s)?;
        off = u32_op(fb, BinOp::IAdd, off, x)?;
    }
    let ty = fb.value_ty(p)?;
    fat(fb, ty, root, off)
}

/// The fat pointer of a `select` operand: a blob offset becomes `(BLOB_ROOT, offset)`, and the null
/// constant `(0, 0)`.
pub(super) fn side(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: PtrSide,
) -> BResult<SValue> {
    match s {
        PtrSide::Fat(v) => cx.operand(fb, v),
        PtrSide::Null => {
            let u = fb.uint_ty(32)?;
            let v2 = fb.module().ty(Type::Vector { elem: u, len: 2 })?;
            let zero = fb.u32_value(0)?;
            fat(fb, v2, zero, zero)
        }
        PtrSide::Blob(p) => {
            let off = super::blob::ptr_value(cx, fb, p)?;
            blob_side(fb, off)
        }
    }
}

/// The fat pointer `(BLOB_ROOT, off)` of blob offset `off`.
pub(super) fn blob_side(fb: &mut FunctionBuilder<'_>, off: SValue) -> BResult<SValue> {
    let root = fb.u32_value(BLOB_ROOT)?;
    let u = fb.uint_ty(32)?;
    let v2 = fb.module().ty(Type::Vector { elem: u, len: 2 })?;
    fat(fb, v2, root, off)
}

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    s: &AccessStrategy,
) -> BResult<()> {
    let Some(vid) = cx.plan.values.inst(at) else {
        return Err(cx.fail(format!("{at:?} is out of range")));
    };
    match s {
        AccessStrategy::Pointer(op) => {
            let r = match op {
                PtrOp::Gep(g) => gep(cx, fb, g)?,
                PtrOp::Copy { of } => cx.operand(fb, *of)?,
                PtrOp::Select { c, t, f } => {
                    let c = cx.operand(fb, *c)?;
                    let t = side(cx, fb, *t)?;
                    let f = side(cx, fb, *f)?;
                    fb.select(c, t, f)?
                }
                PtrOp::NullLoad => side(cx, fb, PtrSide::Null)?,
            };
            cx.define(vid, r);
            Ok(())
        }
        AccessStrategy::Load(a) => {
            let v = match cx.plan.families.access.joined.of(at) {
                Some(group) => Some(super::joined::emit(cx, fb, a, group)?),
                None => access(cx, fb, a, None)?,
            };
            let Some(v) = v else {
                return Err(cx.fail("a load without a value"));
            };
            cx.define(vid, v);
            Ok(())
        }
        AccessStrategy::Store(a) => {
            let Some(val) = a.value else {
                return Err(cx.fail("a store without a value"));
            };
            let v = cx.operand(fb, val)?;
            access(cx, fb, a, Some(v)).map(|_| ())
        }
        AccessStrategy::Quad(q) => super::quad::emit(cx, fb, q),
        AccessStrategy::Joined => Ok(()),
        AccessStrategy::Local(l) => super::local::emit(cx, fb, vid, l),
        AccessStrategy::Atomic(a) => super::atomic::emit(cx, fb, vid, a),
        AccessStrategy::Blob(b) => super::blob::emit(cx, fb, vid, b),
        AccessStrategy::Memory(m) => super::copy::emit(cx, fb, vid, m),
        AccessStrategy::Table(t) => super::buffer_table::emit(cx, fb, vid, t),
        AccessStrategy::Dynamic(d) => super::dynamic::emit(cx, fb, vid, d),
        AccessStrategy::Handle(h) => super::handle::emit(cx, fb, vid, h),
        AccessStrategy::Value(p) => super::pointer::emit(cx, fb, vid, p),
        AccessStrategy::Cell(c) => super::cell::emit(cx, fb, vid, c),
        AccessStrategy::Imageblock(i) => super::imageblock::emit(cx, fb, vid, i),
        AccessStrategy::Object(o) => super::object::emit(cx, fb, vid, o),
        AccessStrategy::Commands(c) => super::icb::emit(cx, fb, c),
        AccessStrategy::CommandCount(c) => super::icb::emit_count(cx, fb, vid, c),
        AccessStrategy::FunctionTable(t) => super::function_table::emit(cx, fb, vid, t),
        AccessStrategy::AbsentRead(a) => super::absent::emit(cx, fb, vid, a),
    }
}
