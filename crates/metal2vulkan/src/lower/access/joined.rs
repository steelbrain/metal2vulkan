//! Loads of one block at neighbouring constant offsets of one slot that nothing writes, read from
//! one pointer.
//!
//! **A group** ([`plan`]) is up to four neighbouring 16-byte units of a slot, each at a multiple of
//! 16 bytes from its bind address, that two or more loads of a block reach, or one load of more
//! than a unit. The slot is reached by its device address held to a multiple of 4
//! (`AccessPlan::aligned`) and nothing in the module writes it (`AccessPlan::unwritten`); each load
//! has that one candidate, an offset known at translation time and not before the bind address, and
//! is neither volatile, coherent nor speculative. So no store, atomic or barrier is ordered with
//! any of them, and each reads what it would read anywhere in the block.
//!
//! **What it reads.** The first of its loads in the block emits the group: the bytes from the first
//! word its loads read to the last. Loads of the same block read both, so the words between them
//! lie in the same buffer, and nothing before the first or after the last is read. A load of a part
//! of a word that ends before the word does joins only where another load of the block reads that
//! word whole or a later one of its unit: the buffer may end inside the word.
//!
//! **How.** One address, made as any access of the slot makes its own (`psb::prepare_direct`), and
//! one pointer to a block that holds the group's words at their offsets: a unit between two others
//! is one `uvec4`, and the first and the last unit the words read of them, in one or two members.
//! Every load of the group is then at a constant offset of one pointer, which a driver's compiler
//! joins further where its hardware reads more at once: it does not follow an address whose two
//! words were added apart. A group of one unit is one load of its words at its first word's address.
//! Each load takes its words from the group's.

use std::collections::BTreeMap;

use crate::air::ir::{Body, InstId};
use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::lower::emit::{EmitCx, SlotMemo};
use crate::lower::select::SelectCx;
use crate::lower::strategy::Strategy;
use crate::memory::leaf::{self, u32_op, Path};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, LayoutRule, MemberLayout, StructLayout, Type as SType};

use super::emit::{prepare, Mem};
use super::{Access, AccessPlan, AccessStrategy, SlotLowering, Target};

/// The words of a unit.
const UNIT: u32 = 4;
/// The most units of a group: 64 bytes, the most a driver's uniform read takes at once.
const UNITS: usize = 4;

/// Neighbouring units of one slot read from one pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    slot: usize,
    /// The first unit's index from the bind address.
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

    fn holds(&self, slot: usize, unit: u32) -> bool {
        self.slot == slot && (self.first..self.first + self.units.len() as u32).contains(&unit)
    }
}

/// A function's groups, and by joined load the first group it reaches and its byte offset from the
/// slot's bind address: its units follow each other in that group and the ones after it.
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

/// The groups of `body`'s loads (the module doc's), once every slot has its form.
pub fn plan(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    body: &Body,
    m: &mut Meter,
) -> Result<Joined, Error> {
    let access = &cx.families.access;
    let mut out = Joined::default();
    for (_, block) in body.blocks.iter() {
        // Each load: its slot, its byte offset and its words.
        let mut loads: Vec<(InstId, usize, u32, u32)> = Vec::new();
        // Each load of a part of a word but its last byte.
        let mut parts: Vec<(InstId, usize, u32)> = Vec::new();
        for id in block.inst_ids() {
            m.tick(1)?;
            let selected = (cx.values.inst(id)).and_then(|v| strategy.get(v.index())?.as_ref());
            let Some(Strategy::Access(AccessStrategy::Load(a))) = selected else {
                continue;
            };
            let Some((slot, at)) = joinable(cx, access, a) else {
                continue;
            };
            let n = a.leaf.words();
            match a.leaf.path == Path::OneWord && !(at + a.leaf.bytes).is_multiple_of(4) {
                true => parts.push((id, slot, at)),
                false => loads.push((id, slot, at, n)),
            }
        }
        if loads.is_empty() {
            continue;
        }
        let mut units: BTreeMap<(usize, u32), (u32, u32, u32)> = BTreeMap::new();
        for &(_, slot, at, n) in &loads {
            let first = at / 4;
            for unit in first / UNIT..=(first + n - 1) / UNIT {
                m.tick(1)?;
                let lo = first.max(unit * UNIT) - unit * UNIT;
                let hi = (first + n - 1).min(unit * UNIT + UNIT - 1) - unit * UNIT;
                let e = units.entry((slot, unit)).or_insert((lo, hi, 0));
                *e = (e.0.min(lo), e.1.max(hi), e.2 + 1);
            }
        }
        for (id, slot, at) in parts {
            let word = at / 4;
            let unit = units.get_mut(&(slot, word / UNIT));
            if let Some(e) = unit.filter(|e| word % UNIT <= e.1) {
                *e = (e.0.min(word % UNIT), e.1, e.2 + 1);
                loads.push((id, slot, at, 1));
            }
        }
        let start = out.groups.len();
        for (&(slot, unit), &(lo, hi, loads)) in &units {
            let next = out.groups.get_mut(start..).and_then(|g| g.last_mut());
            match next.filter(|g| {
                g.slot == slot && g.first + g.units.len() as u32 == unit && g.units.len() < UNITS
            }) {
                Some(g) => {
                    g.units.push((lo, hi));
                    g.loads += loads;
                }
                None => out.groups.push(Group {
                    slot,
                    first: unit,
                    units: vec![(lo, hi)],
                    loads,
                }),
            }
        }
        let groups = out.groups.get(start..).unwrap_or(&[]);
        for (id, slot, at, n) in loads {
            let first = at / 4;
            let k = groups.partition_point(|g| (g.slot, g.first) <= (slot, first / UNIT));
            let Some(k) = k.checked_sub(1) else {
                return Err(Error::Internal(InternalError::new(
                    InternalKind::Invariant,
                    "a joined load in no group",
                )));
            };
            let last = (first + n - 1) / UNIT;
            let shared = (groups.iter().skip(k))
                .take_while(|g| g.slot == slot && g.first <= last)
                .any(|g| g.loads > 1);
            if shared {
                out.loads.insert(id, (start + k, at));
            }
        }
    }
    Ok(out)
}

/// The value of load `a` at byte `at` of its slot, whose words lie in group `first` of the plan and
/// the ones after it.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    a: &Access,
    (first, at): (usize, u32),
) -> BResult<SValue> {
    let plan = cx.plan;
    let groups = &plan.families.access.joined.groups;
    let [t] = a.targets.as_slice() else {
        return Err(cx.fail("a joined load has several slots"));
    };
    let mut words = Vec::new();
    for w in at / 4..at / 4 + a.leaf.words() {
        let unit = w / UNIT;
        let found = (groups.iter().enumerate().skip(first)).find(|(_, g)| g.holds(t.slot, unit));
        let Some((index, g)) = found else {
            return Err(cx.fail("a joined load's word is in no group"));
        };
        let k = unit - g.first;
        let key = SlotMemo::Joined(index, k);
        if cx.recall_slot(fb, key).is_none() {
            load(cx, fb, t, (index, g))?;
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
    if let (Path::OneWord, Some(w)) = (a.leaf.path, words.first_mut()) {
        let shift = fb.u32_value(8 * (at % 4))?;
        *w = u32_op(fb, BinOp::ShiftRightLogical, *w, shift)?;
    }
    leaf::value_of(fb, &a.leaf, &words)
}

/// The alignment of word `at` of a unit, whose first byte is a multiple of 16 bytes from the slot's
/// bind address.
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

/// Load group `g`, `index` of the plan, of the slot of `t`, and record each unit's words, the first
/// to the last read, as a vector.
fn load(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Target,
    (index, g): (usize, &Group),
) -> BResult<()> {
    let one = g.units.len() == 1;
    // A lone unit lies at its first word's address; more at the first unit's.
    let first = if one { g.extent(0).0 } else { 0 };
    let off = fb.u32_value(4 * (g.first * UNIT + first))?;
    let bytes = 4 * UNIT * g.units.len() as u32;
    let Mem::Psb(mem) = prepare(cx, fb, t, off, (bytes, true), false)?.mem else {
        return Err(cx.fail("a joined load of a slot's view"));
    };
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
            offsets.push(MemberLayout {
                offset: 4 * (UNIT * k as u32 + at),
                matrix_stride: None,
            });
        }
    }
    let block = fb.module().ty(SType::Struct {
        members: tys.into(),
        layout: Some(StructLayout {
            rule: LayoutRule::Std430,
            block: false,
            non_writable: false,
            members: offsets.into(),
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
