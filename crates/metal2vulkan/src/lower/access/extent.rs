//! An upper bound of an integer or of a pointer's offset into threadgroup memory, read from the
//! IR: the proof that a threadgroup access needs no clamp (`access::local::sunk`).
//!
//! **What bounds a value.** What the IR says of any integer (`air::ir::bounds`), and what the
//! runtime knows of a kernel's parameters ([`builtin`]): a thread's position in its threadgroup is
//! below the threadgroup's size on its axis, its index below the product of the three, both
//! specialization constants, and its lane below 32.
//!
//! **Specialization.** A bound is a `u32` word ([`Word`]): a plain constant, or an
//! `OpSpecConstantOp` over the threadgroup's size and the regions' lengths. [`Extent::cap`] holds
//! the most it is at any size the device takes, so its own arithmetic never wraps. Whether an
//! access ends inside the arena is decided here where the arena's end is a plain constant past
//! that, and else by a `bool` constant decided when the pipeline is made ([`inside`]): the
//! driver keeps the bare access where it holds.
//!
//! Each value is read once per function; a walk is at most [`DEPTH`] definitions deep.

use crate::air::ir::bounds::DEPTH;
use crate::air::ir::bounds::{
    either, operand, value, width_max, Code, Guards, Numbers, Read, Seen,
};
use crate::air::ir::{Body, ConstTable, InstId, InstKind, TypeTable, Value, ValueId};
use crate::lower::dispatch::KernelBuiltin;
use crate::lower::emit::EmitCx;
use crate::lower::strategy::Strategy;
use crate::memory::arena::Word;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::{BResult, BuildError};
use crate::spirv::ids::ConstId;

use super::local::{FlatIndex, LocalPtr, LocalStrategy};
use super::{AccessStrategy, IndexForm};

/// The lanes of a simdgroup, always 32 (`lower::dispatch`).
const LANES: u64 = 32;

/// The most a value is, in every run: a word fixed when the pipeline is made, and the most that
/// word is for any threadgroup the device takes, which is itself where the word is plain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    most: Word,
    cap: u64,
}

impl Extent {
    /// `op` of the words where the bound `cap` of its result fits a `u32`, so no word wraps.
    fn of(cap: Option<u64>, op: impl FnOnce() -> BResult<Word>) -> BResult<Option<Extent>> {
        match cap.filter(|c| *c <= u64::from(u32::MAX)) {
            Some(cap) => Ok(Some(Extent { most: op()?, cap })),
            None => Ok(None),
        }
    }
}

/// `v` itself; `None` past a `u32`.
fn plain(v: u64) -> Option<Extent> {
    ModuleBuilder::plain(v)
}

impl Numbers for ModuleBuilder {
    type Most = Extent;
    type Error = BuildError;

    fn plain(v: u64) -> Option<Extent> {
        (v <= u64::from(u32::MAX)).then_some(Extent {
            most: Word::Plain(v),
            cap: v,
        })
    }

    fn cap(e: Extent) -> u64 {
        e.cap
    }

    fn fixed(e: Extent) -> Option<u64> {
        match e.most {
            Word::Plain(v) => Some(v),
            Word::Spec(_) => None,
        }
    }

    fn below(e: Extent) -> Option<Extent> {
        match e.most {
            Word::Plain(v) => plain(v.saturating_sub(1)),
            Word::Spec(_) => Some(e),
        }
    }

    fn add(&mut self, a: Extent, b: Extent) -> BResult<Option<Extent>> {
        Extent::of(a.cap.checked_add(b.cap), || a.most.add(self, b.most))
    }

    fn mul(&mut self, a: Extent, b: Extent) -> BResult<Option<Extent>> {
        Extent::of(a.cap.checked_mul(b.cap), || a.most.mul(self, b.most))
    }

    fn div(&mut self, a: Extent, d: u64) -> BResult<Option<Extent>> {
        match d {
            0 => Ok(None),
            d if d.is_power_of_two() && d.trailing_zeros() < 32 => {
                let bits = d.trailing_zeros();
                Extent::of(Some(a.cap >> bits), || a.most.shr(self, bits))
            }
            d => Ok(plain(a.cap / d)),
        }
    }

    fn max(&mut self, a: Extent, b: Extent) -> BResult<Extent> {
        Ok(Extent {
            most: a.most.max(self, b.most)?,
            cap: a.cap.max(b.cap),
        })
    }

    fn min(&mut self, a: Extent, b: Extent) -> BResult<Extent> {
        // One that is the lesser at every size needs no compare.
        match (a.most, b.most) {
            (Word::Plain(0), _) => Ok(a),
            (_, Word::Plain(least)) if a.cap <= least => Ok(a),
            (Word::Plain(least), _) if b.cap <= least => Ok(b),
            _ => Ok(Extent {
                most: a.most.min(self, b.most)?,
                cap: a.cap.min(b.cap),
            }),
        }
    }
}

/// What the walks of the function being emitted have read.
#[derive(Debug, Default)]
pub(crate) struct Extents {
    /// The bounds, by instruction and lane.
    seen: Seen<Extent>,
    /// The tests on the way to each block, read at the first bound asked for.
    guards: Option<Guards>,
}

impl<'a> Code<'a> for EmitCx<'a> {
    fn types(&self) -> &'a TypeTable {
        self.entry.module.types()
    }

    fn consts(&self) -> &'a ConstTable {
        self.entry.module.consts()
    }

    fn body(&self) -> &'a Body {
        self.body
    }

    fn guards(&self) -> &Option<Guards> {
        &self.extents.guards
    }

    fn guards_mut(&mut self) -> &mut Option<Guards> {
        &mut self.extents.guards
    }
}

impl<'a> Read<'a, ModuleBuilder> for EmitCx<'a> {
    fn seen(&self) -> &Seen<Extent> {
        &self.extents.seen
    }

    fn seen_mut(&mut self) -> &mut Seen<Extent> {
        &mut self.extents.seen
    }

    fn parameter(&self, mb: &mut ModuleBuilder, param: u32, lane: u32) -> BResult<Option<Extent>> {
        builtin(self, mb, param, lane)
    }
}

/// Whether an access lies inside its object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Inside {
    /// In every run of every pipeline.
    Always,
    /// In every run of a pipeline where this `bool` constant holds.
    Where(ConstId),
    /// The IR does not say.
    Unknown,
}

/// Whether `bytes` bytes at an offset of at most `extent` end within `end` bytes, an object that
/// holds at most `room` bytes in any pipeline.
pub(crate) fn inside(
    mb: &mut ModuleBuilder,
    extent: Option<Extent>,
    bytes: u64,
    end: ConstId,
    room: u64,
) -> BResult<Inside> {
    let Some(e) = extent else {
        return Ok(Inside::Unknown);
    };
    let end = Word::of(mb, end);
    let past = e.cap.saturating_add(bytes);
    if past > u64::from(u32::MAX) {
        return Ok(Inside::Unknown);
    }
    match (e.most, end) {
        (_, Word::Plain(end)) if past <= end => Ok(Inside::Always),
        (Word::Plain(_), Word::Plain(_)) => Ok(Inside::Unknown),
        // No length makes room for it.
        (Word::Plain(_), Word::Spec(_)) if past > room => Ok(Inside::Unknown),
        _ => {
            let last = e.most.add(mb, Word::Plain(bytes.saturating_sub(1)))?;
            last.below(mb, end).map(Inside::Where)
        }
    }
}

/// The bound of the byte offset pointer `p` has in the threadgroup arena, which its value lies above
/// where some pointer into the arena may be null (`local::arena_offset`): one that may be null
/// itself has none.
pub(crate) fn pointer(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    p: LocalPtr,
) -> BResult<Option<Extent>> {
    pointer_at(cx, mb, p, 0)
}

fn pointer_at(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    p: LocalPtr,
    depth: u32,
) -> BResult<Option<Extent>> {
    let id = match p {
        LocalPtr::Offset(o) => {
            let bias = (cx.plan.families.access.local.tg.as_ref()).map_or(0, |t| t.bias);
            return Ok(o.checked_sub(bias).and_then(|o| plain(u64::from(o))));
        }
        LocalPtr::Value(id) => id,
    };
    let i = match cx.plan.values.value(id) {
        Some(Value::Arg(a)) => return Ok(region(cx, mb, a.raw())),
        Some(Value::Inst(i)) => i,
        _ => return Ok(None),
    };
    if let Some(e) = cx.extents.seen.get(i, 0) {
        return Ok(e);
    }
    if depth >= DEPTH {
        return Ok(None);
    }
    // A pointer a loop carries is not bounded.
    cx.extents.seen.keep(i, 0, None);
    let plan = cx.plan;
    let e = match plan.strategy(id).and_then(Strategy::access) {
        Some(AccessStrategy::Local(s)) => match s {
            LocalStrategy::Gep {
                base,
                konst,
                terms,
                limits: None,
                ..
            } => match pointer_at(cx, mb, *base, depth + 1)? {
                Some(base) => sum(cx, mb, (base, *konst), (terms, Some(i)), depth + 1)?,
                None => None,
            },
            LocalStrategy::Copy { of, .. } => pointer_at(cx, mb, *of, depth + 1)?,
            LocalStrategy::Select { t, f, .. } => {
                let t = pointer_at(cx, mb, *t, depth + 1)?;
                let f = pointer_at(cx, mb, *f, depth + 1)?;
                either(mb, t, f)?
            }
            _ => None,
        },
        _ => match cx.body.insts.get(i).map(|inst| &inst.kind) {
            Some(InstKind::Phi { incoming, .. }) => {
                let mut all: Option<Extent> = plain(0);
                for (v, _) in incoming.iter() {
                    let e = match cx.plan.values.id(*v) {
                        Some(id) => pointer_at(cx, mb, LocalPtr::Value(id), depth + 1)?,
                        None => None,
                    };
                    all = either(mb, all, e)?;
                }
                all
            }
            _ => None,
        },
    };
    cx.extents.seen.keep(i, 0, e);
    Ok(e)
}

/// The offset of the `[[threadgroup(n)]]` region of parameter `param` in a kernel's arena, which
/// starts within the bytes the arena may take.
fn region(cx: &EmitCx<'_>, mb: &ModuleBuilder, param: u32) -> Option<Extent> {
    let shape = cx.plan.families.access.local.tg.as_ref()?;
    let regions = &cx.decl.families.access.local.tg.as_ref()?.regions;
    let (_, at) = regions.iter().find(|(p, _)| *p == param)?;
    match Word::of(mb, *at) {
        Word::Plain(v) => plain(v),
        most => Some(Extent {
            most,
            cap: shape.room.min(u64::from(u32::MAX)),
        }),
    }
}

/// The bound of the leaf `fi`, the index of the GEP that defines `ptr`, reaches: its constant leaf
/// plus each operand times the leaves its stride spans.
pub(crate) fn leaf(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    ptr: LocalPtr,
    fi: &FlatIndex,
) -> BResult<Option<Extent>> {
    let terms: Vec<_> = fi
        .terms
        .iter()
        .map(|&(v, form, per)| (v, per, form))
        .collect();
    let gep = match ptr {
        LocalPtr::Value(id) => cx.plan.values.value(id),
        LocalPtr::Offset(_) => None,
    };
    let gep = match gep {
        Some(Value::Inst(i)) => Some(i),
        _ => None,
    };
    match plain(0) {
        Some(none) => sum(cx, mb, (none, fi.leaf), (&terms, gep), 0),
        None => Ok(None),
    }
}

/// The bound of `base + konst + Σ index · stride`, each index in its form (`lower::access`'s
/// `gep_offset`, or a flat object's leaf index), read where instruction `at` runs.
fn sum(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (base, konst): (Extent, u32),
    (terms, at): (&[(ValueId, u32, IndexForm)], Option<InstId>),
    depth: u32,
) -> BResult<Option<Extent>> {
    let mut all = match plain(u64::from(konst)) {
        Some(k) => mb.add(base, k)?,
        None => None,
    };
    for (v, stride, form) in terms {
        let Some(so_far) = all else {
            return Ok(None);
        };
        let x = index(cx, mb, (*v, *form), at, depth)?;
        let term = match (x, plain(u64::from(*stride))) {
            (Some(x), Some(stride)) => mb.mul(x, stride)?,
            _ => None,
        };
        all = match term {
            Some(t) => mb.add(so_far, t)?,
            None => None,
        };
    }
    Ok(all)
}

/// The bound of index operand `v` as its form reads it into a `u32` (`emit::index_u32`).
fn index(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (v, form): (ValueId, IndexForm),
    at: Option<InstId>,
    depth: u32,
) -> BResult<Option<Extent>> {
    let Some(v) = cx.plan.values.value(v) else {
        return Ok(None);
    };
    let e = match at {
        Some(at) => operand(cx, mb, v, 0, at, depth)?,
        None => value(cx, mb, v, 0, depth)?,
    };
    Ok(match form {
        IndexForm::Word | IndexForm::WordZero | IndexForm::Wide => e,
        IndexForm::Narrow { bits } => e.filter(|e| e.cap < 1u64 << (bits.max(1) - 1)),
        IndexForm::Bool => None,
        IndexForm::BoolZero => plain(1),
    })
}

/// The bound of kernel builtin parameter `param`'s lane: a thread's place in its threadgroup.
fn builtin(
    cx: &EmitCx<'_>,
    mb: &mut ModuleBuilder,
    param: u32,
    lane: u32,
) -> BResult<Option<Extent>> {
    use KernelBuiltin as K;
    let (plan, decl) = (cx.plan, cx.decl);
    let (Some(dispatch), Some(kernel)) = (&plan.dispatch, &decl.families.dispatch.kernel) else {
        return Ok(None);
    };
    let Some(p) = dispatch.params.iter().find(|p| p.param == param) else {
        return Ok(None);
    };
    let e = match p.builtin {
        K::ThreadIndexInSimdgroup => plain(LANES - 1),
        K::ThreadIndexInQuadgroup => plain(3),
        K::ThreadPositionInThreadgroup
        | K::ThreadIndexInThreadgroup
        | K::SimdgroupIndexInThreadgroup
        | K::QuadgroupIndexInThreadgroup => {
            let Some(most) = dispatch.threads else {
                return Ok(None);
            };
            let size = kernel.threadgroup();
            let threads = match (p.builtin, size.get(lane as usize)) {
                (K::ThreadPositionInThreadgroup, Some(axis)) => Word::of(mb, *axis),
                (K::ThreadPositionInThreadgroup, None) => return Ok(None),
                _ => {
                    let [x, y, z] = size.map(|c| Word::of(mb, c));
                    x.mul(mb, y)?.mul(mb, z)?
                }
            };
            let last = Extent {
                most: threads.sub(mb, Word::Plain(1))?,
                cap: u64::from(most.saturating_sub(1)),
            };
            match p.builtin {
                K::SimdgroupIndexInThreadgroup => mb.div(last, LANES)?,
                K::QuadgroupIndexInThreadgroup => mb.div(last, 4)?,
                _ => Some(last),
            }
        }
        _ => None,
    };
    // A narrower parameter holds the low bits of a grid's position or size; every other builtin's
    // value fits it.
    Ok(e.or_else(|| width_max::<ModuleBuilder>(u32::from(p.form.bits()))))
}
