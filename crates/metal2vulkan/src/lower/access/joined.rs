//! Loads of one block at neighbouring offsets of one memory that nothing writes, read from one
//! pointer: a slot at constant offsets, or what a loaded `constant` pointer names.
//!
//! **A group** ([`plan`]) is up to four neighbouring 16-byte units of one base ([`Base`]), each at
//! a multiple of 16 bytes from it, that two or more loads of a block reach, or one load of more
//! than a unit.
//!
//! **A slot's** base is its bind address. The slot is reached by its device address held to a
//! multiple of 4 (`AccessPlan::aligned`) and nothing in the module writes it
//! (`AccessPlan::unwritten`); each load has that one candidate, an offset known at translation time
//! and not before the bind address, and is neither volatile, coherent nor speculative. So no store,
//! atomic or barrier is ordered with any of them, and each reads what it would read anywhere in the
//! block.
//!
//! **A wide pointer's** base is the address its loads share: the pointer that no `getelementptr` or
//! cast of the function made, plus the same indices at the same strides, so the fields of
//! `materials[i]` join as the fields of `*material` do. Each load goes through a `constant` pointer
//! (`WideAccess::unwritten`), is neither volatile nor coherent, and lies at a constant offset from
//! the base, not before it.
//!
//! **What it reads.** The first of its loads in the block emits the group: the bytes from the first
//! word its loads read to the last. Loads of the same block read both, so the words between them
//! lie in the same buffer, and nothing before the first or after the last is read: a load near a
//! buffer's end answers what it answers alone, and no byte past the end is touched. A load of a
//! part of a word that ends before the word does joins only where another load of the block reads
//! that word whole or a later one of its unit: the buffer may end inside the word.
//!
//! **Null.** The group of a wide pointer takes the null floor (`dynamic::NULL_FLOOR`) once, at its
//! first word: under it all its words are read at the zero range, which holds a whole group's
//! zeros (`psb::ZERO_RANGE_READ`). A group with words on both sides of the floor, where no buffer
//! lies, reads zeros.
//!
//! **How.** One address, made as any access of the base makes its own (`psb::prepare_direct`,
//! `dynamic::wide_memory`), and one pointer to a block that holds the group's words at their
//! offsets: a unit between two others is one `uvec4`, and the first and the last unit the words
//! read of them, in one or two members. Every load of the group is then at a constant offset of one
//! pointer, which a driver's compiler joins further where its hardware reads more at once: it does
//! not follow an address whose two words were added apart. A group of one unit is one load of its
//! words at its first word's address. Each load takes its words from the group's.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::{Body, InstId, ValueId};
use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::lower::emit::{EmitCx, SlotMemo};
use crate::lower::select::SelectCx;
use crate::lower::strategy::Strategy;
use crate::memory::leaf::{self, u32_op, Leaf, Path};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, LayoutRule, StructLayout, Type as SType};

use super::dynamic::{wide_base, wide_memory, DynStrategy, WideAccess};
use super::emit::{prepare, Mem};
use super::psb::{PsbMem, ZERO_RANGE_READ};
use super::{Access, AccessPlan, AccessStrategy, SlotLowering, WideGepTerms};

/// The words of a unit.
const UNIT: u32 = 4;
/// The most units of a group: 64 bytes, the most a driver's uniform read takes at once.
const UNITS: usize = 4;
// A group's words under the null floor are the zero range's.
const _: () = assert!(4 * UNIT as u64 * UNITS as u64 <= ZERO_RANGE_READ);
/// The most `getelementptr`s and casts read back from a load to its base: one past them starts at
/// the pointer it has reached, which joins less and reads the same.
const STEPS: usize = 32;

/// What a group's offsets are from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Base {
    /// The bind address of a memory-plan slot.
    Slot(usize),
    /// The address several wide pointers of one block share, numbered in the function.
    Pointer(usize),
}

/// Neighbouring units of one base read from one pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    base: Base,
    /// The first unit's index from the base.
    first: u32,
    /// The words each unit's loads read: its first and its last.
    units: Vec<(u32, u32)>,
    /// The loads that reach each unit, summed.
    loads: u32,
}

impl Group {
    /// The first and last word of unit `k` the group reads: its loads' own at the group's two ends,
    /// all between them.
    fn extent(&self, k: usize) -> (u32, u32) {
        let (lo, hi) = self.units.get(k).copied().unwrap_or((0, UNIT - 1));
        (
            if k == 0 { lo } else { 0 },
            if k + 1 == self.units.len() {
                hi
            } else {
                UNIT - 1
            },
        )
    }

    fn holds(&self, base: Base, unit: u32) -> bool {
        self.base == base && (self.first..self.first + self.units.len() as u32).contains(&unit)
    }
}

/// A function's groups, and by joined load the first group it reaches and its byte offset from the
/// group's base: its units follow each other in that group and the ones after it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Joined {
    groups: Vec<Group>,
    loads: BTreeMap<InstId, (usize, u32)>,
}

impl Joined {
    /// The first group load `id` reaches and its offset, where it is joined.
    pub(super) fn of(&self, id: InstId) -> Option<(usize, u32)> {
        self.loads.get(&id).copied()
    }
}

/// The slot load `a` reaches and its byte offset there, where it may join a group.
fn joinable(cx: &SelectCx<'_>, plan: &AccessPlan, a: &Access) -> Option<(usize, u32)> {
    let [t] = a.targets.as_slice() else {
        return None;
    };
    let addressed = matches!(
        plan.slots.get(t.slot).copied().flatten(),
        Some(SlotLowering::Psb { .. })
    ) && plan.aligned.get(&t.slot).is_some_and(|held| *held >= 4);
    if !addressed
        || !plan.unwritten.contains(&t.slot)
        || a.volatile
        || a.speculative
        || a.blob
        || a.coherence.is_some()
        || a.leaf.path == Path::Bytes
    {
        return None;
    }
    let at = cx.memory.offset(cx.values.value(a.ptr)?)?.exact()?;
    let at = u32::try_from(at).ok().filter(|at| *at < 1 << 30)?;
    Some((t.slot, at))
}

/// The address load `a` through a wide pointer shares with others, a value and the indices added to
/// it, in the order of their values, and its byte offset from there, where it may join a group.
fn through(
    strategy: &[Option<Strategy>],
    a: &WideAccess,
    m: &mut Meter,
) -> Result<Option<((ValueId, WideGepTerms), u32)>, Error> {
    if !a.unwritten() || a.leaf.path == Path::Bytes {
        return Ok(None);
    }
    let (mut root, mut offset, mut terms) = (a.ptr, 0u64, WideGepTerms::new());
    for _ in 0..STEPS {
        m.tick(1)?;
        let made = strategy.get(root.index()).and_then(Option::as_ref);
        let made = made.and_then(Strategy::access);
        match made {
            Some(AccessStrategy::Dynamic(DynStrategy::Gep {
                base,
                konst,
                terms: more,
                ..
            })) => {
                m.tick(more.len() as u32)?;
                offset = offset.wrapping_add(*konst);
                terms.extend_from_slice(more);
                root = *base;
            }
            Some(AccessStrategy::Dynamic(DynStrategy::Copy { of })) => root = *of,
            _ => break,
        }
    }
    terms.sort_unstable();
    let at = u32::try_from(offset).ok().filter(|at| *at < 1 << 30);
    // A load of whole words lies at a multiple of 4, and so does the base where its offset is one.
    let whole = a.leaf.path == Path::OneWord || offset.is_multiple_of(4);
    Ok(at.filter(|_| whole).map(|at| ((root, terms), at)))
}

/// The groups of `body`'s loads (the module doc's), once every slot has its form.
pub fn plan(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    body: &Body,
    m: &mut Meter,
) -> Result<Joined, Error> {
    let access = &cx.families.access;
    let mut out = Joined::default();
    let mut pointers = 0;
    for (_, block) in body.blocks.iter() {
        // Each load: its base, its byte offset and its words.
        let mut loads: Vec<(InstId, Base, u32, u32)> = Vec::new();
        // Each load of a part of a word but its last byte.
        let mut parts: Vec<(InstId, Base, u32)> = Vec::new();
        let mut shared: BTreeMap<(ValueId, WideGepTerms), usize> = BTreeMap::new();
        // The pointers' bases a load of whole words says are multiples of 4, as every slot's is.
        let mut held: BTreeSet<usize> = BTreeSet::new();
        for id in block.inst_ids() {
            m.tick(1)?;
            let selected = (cx.values.inst(id)).and_then(|v| strategy.get(v.index())?.as_ref());
            let (base, at, leaf) = match selected.and_then(Strategy::access) {
                Some(AccessStrategy::Load(a)) => {
                    let Some((slot, at)) = joinable(cx, access, a) else {
                        continue;
                    };
                    (Base::Slot(slot), at, &a.leaf)
                }
                Some(AccessStrategy::Dynamic(DynStrategy::Load(a))) => {
                    let Some((address, at)) = through(strategy, a, m)? else {
                        continue;
                    };
                    let n = *shared.entry(address).or_insert_with(|| {
                        pointers += 1;
                        pointers
                    });
                    if a.leaf.path != Path::OneWord {
                        held.insert(n);
                    }
                    (Base::Pointer(n), at, &a.leaf)
                }
                _ => continue,
            };
            match leaf.path == Path::OneWord && !(at + leaf.bytes).is_multiple_of(4) {
                true => parts.push((id, base, at)),
                false => loads.push((id, base, at, leaf.words())),
            }
        }
        let whole = |base: &Base| match base {
            Base::Slot(_) => true,
            Base::Pointer(n) => held.contains(n),
        };
        loads.retain(|(_, base, ..)| whole(base));
        parts.retain(|(_, base, _)| whole(base));
        if loads.is_empty() {
            continue;
        }
        let mut units: BTreeMap<(Base, u32), (u32, u32, u32)> = BTreeMap::new();
        for &(_, base, at, n) in &loads {
            let first = at / 4;
            for unit in first / UNIT..=(first + n - 1) / UNIT {
                m.tick(1)?;
                let lo = first.max(unit * UNIT) - unit * UNIT;
                let hi = (first + n - 1).min(unit * UNIT + UNIT - 1) - unit * UNIT;
                let e = units.entry((base, unit)).or_insert((lo, hi, 0));
                *e = (e.0.min(lo), e.1.max(hi), e.2 + 1);
            }
        }
        for (id, base, at) in parts {
            let word = at / 4;
            let unit = units.get_mut(&(base, word / UNIT));
            if let Some(e) = unit.filter(|e| word % UNIT <= e.1) {
                *e = (e.0.min(word % UNIT), e.1, e.2 + 1);
                loads.push((id, base, at, 1));
            }
        }
        let start = out.groups.len();
        for (&(base, unit), &(lo, hi, loads)) in &units {
            let next = out.groups.get_mut(start..).and_then(|g| g.last_mut());
            match next.filter(|g| {
                g.base == base && g.first + g.units.len() as u32 == unit && g.units.len() < UNITS
            }) {
                Some(g) => {
                    g.units.push((lo, hi));
                    g.loads += loads;
                }
                None => out.groups.push(Group {
                    base,
                    first: unit,
                    units: vec![(lo, hi)],
                    loads,
                }),
            }
        }
        let groups = out.groups.get(start..).unwrap_or(&[]);
        for (id, base, at, n) in loads {
            let first = at / 4;
            let k = groups.partition_point(|g| (g.base, g.first) <= (base, first / UNIT));
            let Some(k) = k.checked_sub(1) else {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    "a joined load in no group",
                )));
            };
            let last = (first + n - 1) / UNIT;
            let shared = (groups.iter().skip(k))
                .take_while(|g| g.base == base && g.first <= last)
                .any(|g| g.loads > 1);
            if shared {
                out.loads.insert(id, (start + k, at));
            }
        }
    }
    Ok(out)
}

/// The value of load `a` of a slot at byte `at` of it, whose words lie in group `first` of the plan
/// and the ones after it.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &Access,
    group: (usize, u32),
) -> BResult<SValue> {
    let [t] = a.targets.as_slice() else {
        return Err(cx.fail("a joined load has several slots"));
    };
    value(cx, fb, &a.leaf, group, &|cx, fb, from, bytes| {
        let off = fb.u32_value(from)?;
        match prepare(cx, fb, t, off, (bytes, true), false)?.mem {
            Mem::Psb(mem) => Ok((mem, off)),
            Mem::View(_) => Err(cx.fail("a joined load of a slot's view")),
        }
    })
}

/// [`emit`] of load `a` through a wide pointer, at byte `at` of its group's base.
pub(super) fn emit_wide(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &WideAccess,
    (first, at): (usize, u32),
) -> BResult<SValue> {
    value(cx, fb, &a.leaf, (first, at), &|cx, fb, from, _| {
        let p = cx.operand(fb, a.ptr)?;
        let address = match u64::from(from).wrapping_sub(u64::from(at)) {
            0 => p,
            apart => {
                let apart = fb.u64_value(apart)?;
                fb.binary(BinOp::IAdd, p, apart)?
            }
        };
        let base = wide_base(cx, fb, address, a)?;
        let (mem, low, _) = wide_memory(fb, base, address, true)?;
        Ok((mem, low))
    })
}

/// The memory of a group's words from byte `0` of its base, `1` bytes long, and the offset there
/// of its first.
type Memory<'a> =
    dyn Fn(&mut EmitCx<'_>, &mut FunctionBuilder<'_>, u32, u32) -> BResult<(PsbMem, SValue)> + 'a;

/// The value of a load of `leaf` at byte `at` of its group's base, whose words lie in group `first`
/// of the plan and the ones after it, each loaded from its `memory` where no load of it stands yet.
fn value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    leaf: &Leaf,
    (first, at): (usize, u32),
    memory: &Memory<'_>,
) -> BResult<SValue> {
    let plan = cx.plan;
    let groups = &plan.families.access.joined.groups;
    let Some(base) = groups.get(first).map(|g| g.base) else {
        return Err(cx.fail("a joined load's group is not planned"));
    };
    let mut words = Vec::new();
    for w in at / 4..at / 4 + leaf.words() {
        let unit = w / UNIT;
        let found = (groups.iter().enumerate().skip(first)).find(|(_, g)| g.holds(base, unit));
        let Some((index, g)) = found else {
            return Err(cx.fail("a joined load's word is in no group"));
        };
        let k = unit - g.first;
        let key = SlotMemo::Joined(index, k);
        if cx.recall_slot(fb, key).is_none() {
            load(cx, fb, memory, (index, g))?;
        }
        let Some(v) = cx.recall_slot(fb, key) else {
            return Err(cx.fail("a group's unit was not loaded"));
        };
        let (lo, hi) = g.extent(k as usize);
        words.push(match hi - lo {
            0 => v,
            _ => fb.composite_extract(v, &[w % UNIT - lo])?,
        });
    }
    if let (Path::OneWord, Some(w)) = (leaf.path, words.first_mut()) {
        let shift = fb.u32_value(8 * (at % 4))?;
        *w = u32_op(fb, BinOp::ShiftRightLogical, *w, shift)?;
    }
    leaf::value_of(fb, leaf, &words)
}

/// The alignment of word `at` of a unit, whose first byte is a multiple of 16 bytes from its
/// group's base.
fn alignment(at: u32) -> u32 {
    match at % UNIT {
        0 => 16,
        2 => 8,
        _ => 4,
    }
}

/// `n` words (1 to 4) as `u32` or `uvecN`.
fn words_ty(fb: &mut FunctionBuilder<'_>, n: u32) -> BResult<TypeId> {
    let elem = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    match n {
        1 => Ok(elem),
        n => fb.module().ty(SType::Vector { elem, len: n as u8 }),
    }
}

/// The members words `lo` to `hi` of a unit are loaded as, each its first word and its words, at a
/// multiple of its std430 alignment.
fn members((lo, hi): (u32, u32)) -> impl Iterator<Item = (u32, u32)> {
    let mut at = lo;
    std::iter::from_fn(move || {
        let n = match at {
            _ if at > hi => return None,
            0 | 2 => hi + 1 - at,
            _ => 1,
        };
        at += n;
        Some((at - n, n))
    })
}

/// Load group `g`, `index` of the plan, from its `memory`, and record each unit's words, the first
/// to the last read, as a vector.
fn load(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    memory: &Memory<'_>,
    (index, g): (usize, &Group),
) -> BResult<()> {
    let one = g.units.len() == 1;
    // A lone unit lies at its first word's address; more at the first unit's.
    let first = if one { g.extent(0).0 } else { 0 };
    let bytes = 4 * UNIT * g.units.len() as u32;
    let (mem, off) = memory(cx, fb, 4 * (g.first * UNIT + first), bytes)?;
    if one {
        let (lo, hi) = g.extent(0);
        let ty = words_ty(fb, hi + 1 - lo)?;
        let (place, align) = mem.words_place(fb, off, ty, alignment(lo))?;
        let v = mem.load_place(fb, place, align)?;
        cx.remember_slot(fb, SlotMemo::Joined(index, 0), v);
        return Ok(());
    }
    let mut tys = Vec::new();
    let mut offsets = Vec::new();
    for k in 0..g.units.len() {
        for (at, n) in members(g.extent(k)) {
            tys.push(words_ty(fb, n)?);
            offsets.push(4 * (UNIT * k as u32 + at));
        }
    }
    let block = fb.module().ty(SType::Struct {
        members: tys.into(),
        layout: Some(StructLayout {
            rule: LayoutRule::Std430,
            block: false,
            non_writable: false,
            offsets: offsets.into(),
        }),
    })?;
    let (place, held) = mem.words_place(fb, off, block, alignment(0))?;
    let mut member = 0;
    for k in 0..g.units.len() {
        let mut read: Vec<(SValue, u32)> = Vec::new();
        for (at, n) in members(g.extent(k)) {
            let i = fb.u32_value(member)?;
            let p = fb.access_chain(place, &[i])?;
            read.push((mem.load_place(fb, p, held.min(alignment(at)))?, n));
            member += 1;
        }
        let v = match read.as_slice() {
            [(v, _)] => *v,
            several => {
                let mut words = Vec::new();
                for &(v, n) in several {
                    match n {
                        1 => words.push(v),
                        n => {
                            for i in 0..n {
                                words.push(fb.composite_extract(v, &[i])?);
                            }
                        }
                    }
                }
                let ty = words_ty(fb, words.len() as u32)?;
                fb.composite_construct(ty, &words)?
            }
        };
        cx.remember_slot(fb, SlotMemo::Joined(index, k as u32), v);
    }
    Ok(())
}
