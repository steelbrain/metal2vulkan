//! Products whose upper bound a driver's compiler takes too low, computed in a form it takes right.
//!
//! Mesa's compiler works out the largest unsigned number an integer can be
//! (`nir_unsigned_upper_bound`) and drops a mask, a comparison, a minimum or a maximum that the
//! bound decides (`nir_opt_uub`). Some of its releases take the bound of a product by a constant `C`
//! to be the largest multiple of `C` below 2^32, though the product wraps. A hash
//! `key * 2654435761 >> 28` is then at most 9, and `(hash + 1) & 15` loses its mask.
//!
//! [`hide_misread`] writes `x * C` as `~x * -C + -C`, the same bits. The largest multiple of `-C`
//! and `-C` itself add up past 2^32, where the compiler gives up, and it folds no `not` into a
//! product, whatever computed `x`.
//!
//! The constant is the one the compiler finds, not the module's alone: it joins the constants of a
//! product of a product, of a shifted one and of a product of a sum, takes the low words of 64-bit
//! products apart, and unrolls loops, whose counters and tables then are constants. So a product is
//! changed where a factor is such a constant, or may become one ([`Part`]).
//!
//! A product whose constants multiply to less than 2^16 is left as it is, which most are: an element's
//! or a row's place. Its bound is less than 2^16 too low, so only a product that wrapped to one of the
//! last 2^16 numbers below 2^32 lies above it.
//!
//! It is changed only where the compiler may decide something by its bound, and wrongly. The bound is
//! held against constants alone, or what may become one: a mask, what a number is compared with, a
//! loop's counter included, a least or a most, an array's length, 31 for what a number is shifted by,
//! 16 and 24-bit factors, and 2^32 where a sum is a part of an address. Each is carried back through
//! the shifts, sums and copies between ([`Reads`]), and a product is changed where the bound the
//! compiler takes is no greater than what arrives there: `h >> 16 & 255` leaves its product as it is,
//! `(h >> 28) + 1 & 15` does not.
//!
//! The same releases take the bound of an 8 or 16-bit shift with a sign too low. The translator
//! computes such integers in 32 bits, so no module has one.
//!
//! The pass runs where the profile says that the compiler has the fault
//! ([`DeviceProfile::integer_bounds_misread`](crate::device::DeviceProfile)) and nowhere else.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::spirv::ids::{BlockId, ConstId, TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, ConstKind, Constant, ConvOp, GlslOp, Inst, InstNode, StorageClass, Type,
    TypedModule, UnOp, ValueOrigin,
};

/// Write each product whose bound the compiler takes too low in a form without one. Returns how
/// many it changed.
pub fn hide_misread(m: &mut TypedModule, meter: &mut Meter) -> Result<u32, Error> {
    let mut held = 0usize;
    meter.hold::<(Need, u32, Part)>(&mut held, m.values().len())?;
    let changed = found(m, meter).and_then(|found| {
        let mut changed = 0u32;
        // From a block's last on, so no place moves before its turn.
        for (block, at) in found {
            rewrite(m, block, at, meter)?;
            changed = changed.saturating_add(1);
        }
        Ok(changed)
    });
    meter.release(held);
    changed
}

/// What a value is to a product of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    /// Whether it is a constant, or a number that becomes one when the compiler has unrolled its
    /// loop, joined its function to the caller's or found what a variable holds.
    number: bool,
    /// Whether it is such a number in one of its lanes or in a turn of its loop, and none in another.
    mixed: bool,
    /// The largest constant factor the compiler may make of it, of `c` and `-c` the smaller one; 1 for
    /// none.
    by: u32,
    /// Whether that may be another one than a power of two.
    odd: bool,
}

impl Part {
    /// Neither a constant nor a product by one.
    const FREE: Part = Part {
        number: false,
        mixed: false,
        by: 1,
        odd: false,
    };
    /// The constant 1.
    const ONE: Part = Part {
        number: true,
        mixed: false,
        by: 1,
        odd: false,
    };
    /// A constant that is not known.
    const ANY: Part = Part {
        number: true,
        mixed: false,
        by: u32::MAX,
        odd: true,
    };

    /// The part of a value that holds one of `self` or one of `other`, in a lane, a loop's turn or a
    /// place of a variable.
    fn or(self, other: Part) -> Part {
        Part {
            number: self.number && other.number,
            mixed: self.mixed || other.mixed || self.number != other.number,
            by: self.by.max(other.by),
            odd: self.odd || other.odd,
        }
    }

    /// The part of a product of `self` and `other`.
    fn times(self, other: Part) -> Part {
        Part {
            number: self.number && other.number,
            mixed: self.somewhere() && other.somewhere() && (self.mixed || other.mixed),
            by: self.by.saturating_mul(other.by),
            odd: self.odd || other.odd,
        }
    }

    /// Whether it is a number in some lane or turn.
    fn somewhere(self) -> bool {
        self.number || self.mixed
    }

    /// Whether the compiler's bound of a product with this factor may be 2^16 too low or more.
    fn too_low(self) -> bool {
        self.by >= SMALL && self.odd
    }
}

/// The constant factors below this one are left as they are.
const SMALL: u32 = 1 << 16;

/// The part of the constant `c`; of one of several places, of what they hold. One that the pipeline
/// sets counts as no factor: it is a group's size, and a group's number times it is the place of a
/// thread, which does not wrap.
fn constant_part(m: &TypedModule, c: ConstId) -> Part {
    match m.consts.get(c).map(|c| &c.kind) {
        Ok(ConstKind::Plain(Constant::Scalar { bits, .. })) => {
            let c = low(bits.0);
            let by = c.min(c.wrapping_neg()).max(1);
            Part {
                by,
                odd: !by.is_power_of_two(),
                ..Part::ONE
            }
        }
        Ok(ConstKind::Plain(Constant::Composite { parts, .. })) => {
            (parts.iter()).fold(Part::ONE, |all, &c| all.or(constant_part(m, c)))
        }
        _ => Part::ONE,
    }
}

/// The low word of a constant: of a 64-bit product the low word is one by it.
fn low(c: u64) -> u32 {
    c as u32
}

/// Each value's part; a variable's is that of what it holds.
fn parts(m: &TypedModule, meter: &mut Meter) -> Result<Vec<Part>, Error> {
    let mut parts = Vec::with_capacity(m.values().len());
    for def in m.values() {
        let init = |init: Option<ConstId>| init.map_or(Part::ONE, |c| constant_part(m, c));
        parts.push(match def.origin {
            ValueOrigin::Const(c) => constant_part(m, c),
            ValueOrigin::Global(g) => match m.globals.get(g.index()) {
                Some(g) if g.class == StorageClass::Private => init(g.init),
                _ => Part::FREE,
            },
            ValueOrigin::Var(v) => init(m.vars.get(v.index()).and_then(|v| v.init)),
            ValueOrigin::Param { .. } => Part::ANY,
            _ => Part::ONE,
        });
    }
    let within = roots(m);
    // What depends on nothing but constants is a number: all is until it is found to depend on
    // something else. Then the factors grow from what each constant is on, by products alone, so
    // either search ends.
    for factors in [false, true] {
        loop {
            let mut settled = true;
            let mut find = |parts: &mut Vec<Part>, v: Value, part: Part| {
                if let Some(old) = parts.get_mut(v.index()) {
                    let new = match factors {
                        true => old.or(part),
                        false => Part {
                            number: old.number && part.number,
                            ..*old
                        },
                    };
                    settled &= *old == new;
                    *old = new;
                }
            };
            for b in &m.blocks {
                tick(meter, 1 + b.phis.len() + b.insts.len())?;
                for phi in &b.phis {
                    for &(v, _) in &phi.incoming {
                        let part = of(&parts, v);
                        find(&mut parts, phi.result, part);
                    }
                }
                for node in &b.insts {
                    match (&node.inst, node.result) {
                        (Inst::Store { ptr, value, .. }, _) => {
                            let part = of(&parts, *value);
                            find(&mut parts, *within.get(ptr).unwrap_or(ptr), part);
                        }
                        (inst, Some(v)) => {
                            let part = part(m, &parts, inst);
                            find(&mut parts, v, part);
                        }
                        _ => {}
                    }
                }
            }
            if settled {
                break;
            }
        }
    }
    Ok(parts)
}

/// The variable each pointer into one leads to.
fn roots(m: &TypedModule) -> BTreeMap<Value, Value> {
    let mut within = BTreeMap::new();
    for node in m.blocks.iter().flat_map(|b| &b.insts) {
        if let (Inst::AccessChain { base, .. }, Some(result)) = (&node.inst, node.result) {
            within.insert(result, *within.get(base).unwrap_or(base));
        }
    }
    within
}

fn of(parts: &[Part], v: Value) -> Part {
    parts.get(v.index()).copied().unwrap_or(Part::ANY)
}

/// The part of what `inst` computes.
fn part(m: &TypedModule, parts: &[Part], inst: &Inst) -> Part {
    let mut all = None;
    inst.for_each_value(|v| {
        let part = of(parts, v);
        all = Some(all.map_or(part, |all: Part| all.or(part)));
    });
    let all = all.unwrap_or(Part::ONE);
    // Of a number something else is made: a number that is not known, or none.
    let made = if all.number { Part::ANY } else { Part::FREE };
    match inst {
        Inst::Binary { op, a, b, .. } => {
            let (a, by) = (of(parts, *a), of(parts, *b));
            match op {
                BinOp::IMul => a.times(by),
                BinOp::ShiftLeftLogical => match turns(m, *b) {
                    Some(by) => a.times(by),
                    None if by.number => a.times(Part::ANY),
                    None => a,
                },
                // What a constant adds is no factor. A sum of one product to itself, a turn after
                // another, counts as one of them: a loop that is unrolled has few turns.
                BinOp::IAdd | BinOp::ISub => match (a.number, by.number) {
                    (true, false) => by,
                    (false, true) => a,
                    _ => a.or(by),
                },
                BinOp::BitwiseAnd
                | BinOp::BitwiseOr
                | BinOp::BitwiseXor
                | BinOp::ShiftRightLogical
                | BinOp::UDiv
                | BinOp::UMod
                    if all.number =>
                {
                    all
                }
                _ => made,
            }
        }
        Inst::Unary {
            op: UnOp::SNegate | UnOp::CopyObject,
            ..
        }
        | Inst::Convert {
            op: ConvOp::UConvert | ConvOp::SConvert | ConvOp::Bitcast,
            ..
        }
        | Inst::CompositeConstruct { .. }
        | Inst::CompositeExtract { .. }
        | Inst::CompositeInsert { .. }
        | Inst::VectorShuffle { .. }
        | Inst::VectorExtractDynamic { .. }
        | Inst::VectorInsertDynamic { .. }
        | Inst::Select { .. }
        | Inst::Undef => all,
        Inst::Load { ptr, .. } => of(parts, *ptr),
        Inst::AccessChain { base, .. } => Part {
            number: all.number,
            ..of(parts, *base)
        },
        Inst::Unary { .. }
        | Inst::Convert { .. }
        | Inst::BitFieldInsert { .. }
        | Inst::BitFieldExtract { .. }
        | Inst::Glsl { .. } => made,
        Inst::Call { .. } => Part::ANY,
        _ => Part::FREE,
    }
}

/// The factor of a shift by the constant `v`; nothing where it is none.
fn turns(m: &TypedModule, v: Value) -> Option<Part> {
    let ValueOrigin::Const(c) = m.value(v).ok()?.origin else {
        return None;
    };
    let most = numbers(m, c)?.into_iter().max()?;
    Some(Part {
        number: true,
        mixed: false,
        by: u32::try_from(most)
            .ok()
            .and_then(|by| 1u32.checked_shl(by))
            .unwrap_or(u32::MAX),
        odd: false,
    })
}

/// The products to change, by block and place, a block's last first.
fn found(m: &TypedModule, meter: &mut Meter) -> Result<Vec<(BlockId, usize)>, Error> {
    let mut reads = Reads {
        m,
        parts: parts(m, meter)?,
        most: mosts(m, meter)?,
        within: roots(m),
        needs: vec![Need::default(); m.values().len()],
        turn: 0,
        settled: false,
    };
    // A value's uses stand behind it, but for those of a phi and of a variable, which another turn
    // finds.
    loop {
        let mut out = Vec::new();
        reads.settled = true;
        for func in &m.functions {
            for id in func.blocks.iter().rev() {
                let b = (m.blocks.get(id.index())).ok_or_else(|| invariant("block"))?;
                tick(meter, 1 + b.phis.len() + b.insts.len())?;
                b.term.for_each_value(|v| reads.cap(v, u32::MAX));
                for (at, node) in b.insts.iter().enumerate().rev() {
                    let need = node.result.map_or(Need::default(), |r| reads.need(r));
                    if (need.below).is_some_and(|k| misread(m, &reads.parts, &node.inst, k)) {
                        out.push((*id, at));
                        // What it is made of is read in the new form's product alone.
                        continue;
                    }
                    reads.read(node, need)?;
                }
                for phi in &b.phis {
                    let need = reads.need(phi.result);
                    (phi.incoming.iter()).for_each(|&(v, _)| reads.pass(v, need));
                }
            }
        }
        if reads.settled {
            return Ok(out);
        }
        reads.turn += 1;
    }
}

/// Whether `inst` is a product whose bound the compiler takes too low, or may be when it has joined
/// the constants, and no greater than `below`. The largest multiple below 2^32 of a constant that is
/// not known is no less than half of that.
fn misread(m: &TypedModule, parts: &[Part], inst: &Inst, below: u32) -> bool {
    let Inst::Binary { op, a, b, .. } = inst else {
        return false;
    };
    let (of_a, of_b) = (of(parts, *a), of(parts, *b));
    let plain = |v: Value| match m.value(v).ok()?.origin {
        ValueOrigin::Const(c) => numbers(m, c),
        _ => None,
    };
    let known = |by: Vec<u64>| {
        (by.into_iter().map(low)).any(|c| too_low(c) && multiple(c).is_some_and(|c| c <= below))
    };
    let unknown = below >= 1 << 31;
    match op {
        BinOp::IMul if of_a.times(of_b).too_low() => match (plain(*a), plain(*b)) {
            // Two constants are one.
            (Some(_), Some(_)) => false,
            (Some(by), None) if of_b == Part::FREE => known(by),
            (None, Some(by)) if of_a == Part::FREE => known(by),
            // Of a product and a number that is none the product is read, by itself.
            _ => unknown && (of_a.somewhere() || of_b.somewhere() || of_a.by.min(of_b.by) > 1),
        },
        // A shift by a constant is a product by a power of two, and right but behind another one.
        BinOp::ShiftLeftLogical if of_a.by > 1 && !of_a.number && of_b.number => {
            unknown && part(m, parts, inst).too_low()
        }
        _ => false,
    }
}

/// What the compiler decides by a value's upper bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Need {
    /// The largest number that a bound of the value no greater than it decides something by, and
    /// wrongly; nothing where no bound does.
    below: Option<u32>,
    /// Whether the value is a part of an address: a sum of it that does not wrap is taken apart.
    address: bool,
}

/// The bounds something goes by, found from each value's uses back.
struct Reads<'m> {
    m: &'m TypedModule,
    parts: Vec<Part>,
    /// The largest number each value can be, as far as its own instructions tell. What a bound at
    /// least as large as it decides is right.
    most: Vec<u32>,
    within: BTreeMap<Value, Value>,
    needs: Vec<Need>,
    turn: u32,
    settled: bool,
}

/// After so many turns a need that grows still is taken as the largest.
const TURNS: u32 = 16;

/// The largest unsigned factors a compiler multiplies in 16 or 24 bits, with a sign and without.
const FACTORS: [u32; 4] = [0x7FFF, 0xFFFF, 0x7F_FFFF, 0xFF_FFFF];

/// The largest number with a sign.
const SIGNED: u32 = u32::MAX >> 1;

impl Reads<'_> {
    fn need(&self, v: Value) -> Need {
        self.needs.get(v.index()).copied().unwrap_or_default()
    }

    fn most(&self, v: Value) -> u32 {
        self.most.get(v.index()).copied().unwrap_or(u32::MAX)
    }

    fn mark(&mut self, v: Value, below: Option<u32>, address: bool) {
        let v = *self.within.get(&v).unwrap_or(&v);
        if let Some(old) = self.needs.get_mut(v.index()) {
            let new = Need {
                below: match below {
                    Some(_) if below > old.below && self.turn >= TURNS => Some(u32::MAX),
                    _ => below.max(old.below),
                },
                address: address || old.address,
            };
            self.settled &= *old == new;
            *old = new;
        }
    }

    /// A bound of `v` no greater than `below` decides something, rightly where `v` is no greater.
    fn at(&mut self, v: Value, below: u32) {
        if below < self.most(v) {
            self.mark(v, Some(below), false);
        }
    }

    /// A bound of `v` no greater than `below` may decide something, whatever `v` can be.
    fn cap(&mut self, v: Value, below: u32) {
        if let Some(most) = self.most(v).checked_sub(1) {
            self.mark(v, Some(below.min(most)), false);
        }
    }

    /// Something goes by how many bits the bound of `v` has.
    fn bits(&mut self, v: Value) {
        if let Some(top) = self.most(v).checked_ilog2() {
            self.cap(v, (1 << top) - 1);
        }
    }

    /// What goes by a value that is `v` in some case goes by `v`.
    fn pass(&mut self, v: Value, need: Need) {
        need.below.into_iter().for_each(|k| self.at(v, k));
        self.mark(v, None, need.address);
    }

    /// The low word of each lane of a plain constant.
    fn lanes(&self, v: Value) -> Option<Vec<u32>> {
        let ValueOrigin::Const(c) = self.m.value(v).ok()?.origin else {
            return None;
        };
        Some(numbers(self.m, c)?.into_iter().map(low).collect())
    }

    /// `v` is held against `with`, below it or up to it, with a sign or without: something goes by its
    /// bound where that is a constant, or may become one.
    fn against(&mut self, v: Value, with: Value, signed: bool) {
        match self.lanes(with) {
            Some(lanes) => {
                for k in lanes {
                    self.at(v, k);
                    self.at(v, k.wrapping_sub(1));
                }
            }
            None if of(&self.parts, with).somewhere() => self.cap(v, u32::MAX),
            None => {}
        }
        if signed {
            self.at(v, SIGNED);
        }
    }

    /// `v` is multiplied by `with`.
    fn factor(&mut self, v: Value, with: Value) {
        FACTORS.into_iter().for_each(|k| self.at(v, k));
        // A product of 16 bits is taken for one.
        match self.lanes(with) {
            Some(by) => (by.into_iter())
                .filter_map(|c| 0xFFFFu32.checked_div(c))
                .for_each(|k| self.at(v, k)),
            None if self.most(v).saturating_mul(self.most(with)) > 0xFFFF => self.cap(v, 0xFFFF),
            None => {}
        }
    }

    /// Find what `node` goes by, whose result something goes by as `found` says.
    fn read(&mut self, node: &InstNode, found: Need) -> Result<(), Error> {
        // Of a computed integer whose bound is 0 the compiler makes 0.
        let mut need = found;
        if let (Some(r), true) = (node.result, node.inst.is_computation()) {
            if (1..=32).contains(&width(self.m, r)?) && self.most(r) > 0 {
                need.below = need.below.max(Some(0));
            }
        }
        match &node.inst {
            Inst::Binary { op, a, b, .. } => self.binary(*op, *a, *b, need, found.below)?,
            Inst::Unary { op, a } => match (op, need.below) {
                (UnOp::CopyObject, _) => self.pass(*a, need),
                (UnOp::SNegate, Some(k)) => self.cap(*a, k),
                (UnOp::BitCount, Some(_)) => self.bits(*a),
                _ => {}
            },
            Inst::Convert { op, a, .. } => match (op, node.result) {
                (ConvOp::UConvert, Some(to)) => {
                    // Two 32-bit parts of a 64-bit address whose sum has 32 bits are added in 32.
                    let wider = width(self.m, to)? == 64 && width(self.m, *a)? < 64;
                    if wider && need.address && self.most(*a) >= SMALL {
                        self.cap(*a, u32::MAX);
                    }
                    self.pass(*a, need);
                }
                (ConvOp::SConvert | ConvOp::Bitcast, _) => self.pass(*a, need),
                (ConvOp::ConvertUToPtr, _) => self.mark(*a, None, true),
                _ => {}
            },
            Inst::BitFieldExtract { base, count, .. } => {
                self.bits(*base);
                if found.below.is_some() {
                    self.cap(*count, u32::MAX);
                }
            }
            Inst::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                [*base, *insert].into_iter().for_each(|v| self.bits(v));
                if found.below.is_some() {
                    [*offset, *count]
                        .into_iter()
                        .for_each(|v| self.cap(v, u32::MAX));
                }
            }
            Inst::Select { t, f, .. } => [*t, *f].into_iter().for_each(|v| self.pass(v, need)),
            // What a variable holds is read where it is loaded.
            Inst::Load { ptr, .. } => self.pass(*ptr, need),
            Inst::Store { ptr, value, .. } => {
                if matches!(
                    self.m.pointer(*ptr)?.0,
                    StorageClass::Function | StorageClass::Private
                ) {
                    let var = *self.within.get(ptr).unwrap_or(ptr);
                    match self.m.value(var)?.origin {
                        ValueOrigin::Var(_) | ValueOrigin::Global(_) => {
                            self.pass(*value, self.need(var));
                        }
                        // The caller's own.
                        _ => self.cap(*value, u32::MAX),
                    }
                }
            }
            Inst::AccessChain { base, indices, .. } => self.indices(*base, indices)?,
            Inst::VectorExtractDynamic { vector, index } => {
                self.pass(*vector, need);
                self.cap(*index, u32::MAX);
            }
            Inst::VectorInsertDynamic {
                vector,
                component,
                index,
            } => {
                self.pass(*vector, need);
                self.pass(*component, need);
                self.cap(*index, u32::MAX);
            }
            Inst::CompositeConstruct { .. }
            | Inst::CompositeExtract { .. }
            | Inst::CompositeInsert { .. }
            | Inst::VectorShuffle { .. } => node.inst.for_each_value(|v| self.pass(v, need)),
            Inst::Glsl { op, args, .. } => match op {
                GlslOp::UMin | GlslOp::UMax | GlslOp::UClamp => self.held(args, need, false),
                GlslOp::SMin | GlslOp::SMax | GlslOp::SClamp => self.held(args, need, true),
                _ => args.iter().for_each(|&v| self.cap(v, u32::MAX)),
            },
            Inst::AtomicStore { .. } | Inst::Atomic { .. } | Inst::AtomicCompareExchange { .. } => {
            }
            other => other.for_each_value(|v| self.cap(v, u32::MAX)),
        }
        Ok(())
    }

    /// The least or the most of `args`, or the first held between the others.
    fn held(&mut self, args: &[Value], need: Need, signed: bool) {
        for (at, &v) in args.iter().enumerate() {
            for (_, &with) in args.iter().enumerate().filter(|&(other, _)| other != at) {
                self.against(v, with, signed);
            }
            self.pass(v, need);
        }
    }

    /// The indices of a pointer from `base` on: a part of an address, and into a variable of the
    /// invocation's own a number that tells how much of an array is in use.
    fn indices(&mut self, base: Value, indices: &[Value]) -> Result<(), Error> {
        let (class, mut ty) = self.m.pointer(base)?;
        let own = matches!(class, StorageClass::Function | StorageClass::Private);
        for &index in indices {
            self.mark(index, None, true);
            let len = match self.m.types.get(ty)? {
                Type::Array { elem, len, .. } => {
                    ty = *elem;
                    Some((self.m.consts.scalar_bits(*len)).map_or(u32::MAX, |len| low(len.0)))
                }
                Type::RuntimeArray { elem, .. } => {
                    ty = *elem;
                    None
                }
                Type::Vector { elem, len } => {
                    ty = *elem;
                    Some(u32::from(*len))
                }
                Type::Matrix { col, cols } => {
                    ty = *col;
                    Some(u32::from(*cols))
                }
                Type::Struct { members, .. } => {
                    let at = self.lanes(index).and_then(|at| at.first().copied());
                    ty = at
                        .and_then(|at| members.get(usize::try_from(at).ok()?))
                        .copied()
                        .ok_or_else(|| invariant("a member"))?;
                    None
                }
                _ => return Err(invariant("an index")),
            };
            if let (true, Some(len)) = (own, len) {
                self.at(index, len.saturating_sub(2));
            }
        }
        Ok(())
    }

    /// The same of an operation of `a` and `b`: `need` says what goes by its result, `found` what does
    /// but for the bound 0.
    fn binary(
        &mut self,
        op: BinOp,
        a: Value,
        b: Value,
        need: Need,
        found: Option<u32>,
    ) -> Result<(), Error> {
        use BinOp as B;
        let long = match op {
            B::ShiftRightLogical | B::ShiftRightArithmetic | B::UDiv | B::UMod => {
                width(self.m, a)? > 32
            }
            _ => false,
        };
        let below = need.below;
        match op {
            B::IAdd | B::ISub => {
                // A sum of an address that may wrap, and by its bound does not.
                if need.address && self.most(a).checked_add(self.most(b)).is_none() {
                    [a, b].into_iter().for_each(|v| self.cap(v, u32::MAX));
                }
                for (v, with) in [(a, b), (b, a)] {
                    match (below, self.lanes(with)) {
                        (Some(k), Some(by)) if op == B::IAdd || v == a => {
                            for by in by {
                                let by = if op == B::ISub { by.wrapping_neg() } else { by };
                                k.checked_sub(by).into_iter().for_each(|k| self.at(v, k));
                            }
                        }
                        (Some(k), _) => self.cap(v, k),
                        _ => {}
                    }
                    self.mark(v, None, need.address);
                }
            }
            B::IMul => {
                for (v, with) in [(a, b), (b, a)] {
                    self.factor(v, with);
                    match (below, self.lanes(with)) {
                        (Some(k), Some(by)) => (by.into_iter())
                            .filter_map(|c| k.checked_div(c))
                            .for_each(|k| self.cap(v, k)),
                        (Some(k), None) => self.cap(v, k),
                        _ => {}
                    }
                    self.mark(v, None, need.address);
                }
            }
            B::IAddCarry | B::UMulExtended | B::SMulExtended => {
                if op != B::IAddCarry {
                    self.factor(a, b);
                    self.factor(b, a);
                }
                if below.is_some() {
                    [a, b].into_iter().for_each(|v| self.cap(v, u32::MAX));
                }
            }
            B::ShiftLeftLogical => {
                match (below, self.lanes(b)) {
                    (Some(k), Some(by)) => {
                        (by.into_iter()).for_each(|by| self.cap(a, k >> (by & 31)));
                    }
                    (Some(k), None) => self.cap(a, k),
                    _ => {}
                }
                self.mark(a, None, need.address);
                self.at(b, 31);
                // The bound of a number shifted by one that is not known goes by that one's.
                if found.is_some() {
                    self.cap(b, u32::MAX);
                }
            }
            B::ShiftRightLogical | B::ShiftRightArithmetic => {
                self.at(b, 31);
                let by = self.lanes(b);
                match by {
                    // Of a longer number the high word is read, which is no product's low one.
                    Some(by) if long && by.iter().all(|&by| by >= 32) => {}
                    Some(by) if !long => {
                        for (k, by) in by.into_iter().filter_map(|by| Some((below?, by & 31))) {
                            let rest = (1u32 << by) - 1;
                            let k = if k > u32::MAX >> by {
                                u32::MAX
                            } else {
                                k << by | rest
                            };
                            self.at(a, k);
                        }
                    }
                    None if !long && !of(&self.parts, b).somewhere() => {
                        below.into_iter().for_each(|k| self.at(a, k));
                    }
                    _ if long && found.is_none() && !need.address => {}
                    _ => self.cap(a, u32::MAX),
                }
            }
            B::UDiv | B::UMod => {
                self.factor(a, b);
                self.factor(b, a);
                match self.lanes(b) {
                    Some(by) if !long => {
                        let k = match op {
                            B::UDiv => below.unwrap_or(0),
                            _ => 0,
                        };
                        for by in by {
                            let k = k.saturating_mul(by).saturating_add(by.saturating_sub(1));
                            self.at(a, k);
                        }
                    }
                    None if !long && !of(&self.parts, b).somewhere() => {
                        if op == B::UDiv {
                            below.into_iter().for_each(|k| self.at(a, k));
                        }
                    }
                    _ => [a, b].into_iter().for_each(|v| self.cap(v, u32::MAX)),
                }
            }
            B::SDiv => [a, b].into_iter().for_each(|v| self.cap(v, u32::MAX)),
            B::BitwiseAnd => {
                for (v, with) in [(a, b), (b, a)] {
                    match self.lanes(with) {
                        // A mask of the low bits is dropped, and what has none of a mask's is 0.
                        Some(masks) => {
                            for mask in masks.into_iter().filter(|&mask| mask != 0) {
                                self.at(v, mask.isolate_lowest_one() - 1);
                                if let Some(above) = 32u32.checked_sub(mask.trailing_ones()) {
                                    self.at(v, u32::MAX.checked_shr(above).unwrap_or(0));
                                }
                            }
                        }
                        None if of(&self.parts, with).somewhere() => self.bits(v),
                        None => {}
                    }
                    match found {
                        Some(_) => self.bits(v),
                        None => self.at(v, 0),
                    }
                }
            }
            B::BitwiseOr | B::BitwiseXor => {
                for v in [a, b] {
                    match found {
                        Some(_) => self.bits(v),
                        None => self.at(v, 0),
                    }
                }
            }
            B::ULessThan | B::ULessThanEqual | B::UGreaterThan | B::UGreaterThanEqual => {
                self.against(a, b, false);
                self.against(b, a, false);
            }
            B::SLessThan | B::SLessThanEqual | B::SGreaterThan | B::SGreaterThanEqual => {
                self.against(a, b, true);
                self.against(b, a, true);
            }
            _ => {}
        }
        Ok(())
    }
}

/// The largest number each value can be, as far as its own instructions tell: the largest of its
/// width where they do not.
fn mosts(m: &TypedModule, meter: &mut Meter) -> Result<Vec<u32>, Error> {
    let mut most = Vec::with_capacity(m.values().len());
    for def in m.values() {
        let lanes = match def.origin {
            ValueOrigin::Const(c) => numbers(m, c),
            _ => None,
        };
        most.push(match lanes {
            Some(lanes) => lanes.into_iter().map(low).max().unwrap_or(u32::MAX),
            None => u32::MAX,
        });
    }
    for b in &m.blocks {
        tick(meter, b.insts.len())?;
        for node in &b.insts {
            let Some(result) = node.result else { continue };
            let of = |v: Value| most.get(v.index()).copied().unwrap_or(u32::MAX);
            // The least number of a constant.
            let least = |v: Value| match m.value(v).ok()?.origin {
                ValueOrigin::Const(c) => numbers(m, c)?.into_iter().map(low).min(),
                _ => None,
            };
            let all = |a: u32, b: u32| u32::MAX.checked_shr((a | b).leading_zeros()).unwrap_or(0);
            let bits = width(m, result)?;
            let found = match &node.inst {
                _ if bits > 32 => match &node.inst {
                    Inst::Convert {
                        op: ConvOp::UConvert,
                        a,
                        ..
                    } if width(m, *a)? <= 32 => of(*a),
                    _ => u32::MAX,
                },
                Inst::Binary { op, a, b, .. } => match op {
                    BinOp::IAdd => of(*a).saturating_add(of(*b)),
                    BinOp::IMul => of(*a).saturating_mul(of(*b)),
                    BinOp::ShiftRightLogical => of(*a) >> least(*b).map_or(0, |by| by & 31),
                    BinOp::ShiftLeftLogical => match (least(*b), of(*b)) {
                        (Some(_), by) if by < 32 && of(*a) <= u32::MAX >> by => of(*a) << by,
                        _ => u32::MAX,
                    },
                    BinOp::UDiv => of(*a) / least(*b).unwrap_or(1).max(1),
                    BinOp::UMod => match least(*b) {
                        Some(1..) => of(*a).min(of(*b) - 1),
                        _ => u32::MAX,
                    },
                    BinOp::BitwiseAnd => of(*a).min(of(*b)),
                    BinOp::BitwiseOr | BinOp::BitwiseXor => all(of(*a), of(*b)),
                    _ => u32::MAX,
                },
                Inst::Unary {
                    op: UnOp::CopyObject,
                    a,
                } => of(*a),
                Inst::Convert {
                    op: ConvOp::UConvert,
                    a,
                    ..
                } => of(*a),
                Inst::Select { t, f, .. } => of(*t).max(of(*f)),
                Inst::CompositeConstruct { .. }
                | Inst::CompositeExtract { .. }
                | Inst::CompositeInsert { .. }
                | Inst::VectorShuffle { .. }
                    if bits > 0 =>
                {
                    let mut most = 0;
                    node.inst.for_each_value(|v| most = most.max(of(v)));
                    most
                }
                Inst::Glsl { op, args, .. } => match op {
                    GlslOp::UMin => args.iter().map(|&v| of(v)).min().unwrap_or(u32::MAX),
                    GlslOp::UMax => args.iter().map(|&v| of(v)).max().unwrap_or(u32::MAX),
                    GlslOp::UClamp => args.last().map_or(u32::MAX, |&v| of(v)),
                    _ => u32::MAX,
                },
                _ => u32::MAX,
            };
            let of_width = u32::MAX >> 32u8.saturating_sub(bits.max(1)).min(31);
            let known = match bits {
                0 => u32::MAX,
                _ => found.min(of_width),
            };
            if let Some(most) = most.get_mut(result.index()) {
                *most = known;
            }
        }
    }
    Ok(most)
}

/// How many bits a lane of the integer or vector of them `v` holds; 0 where it is none.
fn width(m: &TypedModule, v: Value) -> Result<u8, Error> {
    let ty = match m.types.get(m.value(v)?.ty)? {
        Type::Vector { elem, .. } => m.types.get(*elem)?,
        one => one,
    };
    Ok(match ty {
        Type::Int { width, .. } => *width,
        _ => 0,
    })
}

/// The number of each lane of a plain constant; none for another one.
fn numbers(m: &TypedModule, c: ConstId) -> Option<Vec<u64>> {
    match &m.consts.get(c).ok()?.kind {
        ConstKind::Plain(Constant::Scalar { bits, .. }) => Some(vec![bits.0]),
        ConstKind::Plain(Constant::Composite { parts, .. }) => {
            let each = (parts.iter()).map(|&c| m.consts.scalar_bits(c).map(|b| b.0));
            each.collect()
        }
        _ => None,
    }
}

/// The largest multiple of `c` below 2^32; none for 0.
fn multiple(c: u32) -> Option<u32> {
    Some(u32::MAX / std::num::NonZeroU32::new(c)? * c)
}

/// Whether the compiler's bound of a product by `c` is 2^16 or more below the largest such product:
/// the largest multiple of `c` below 2^32, against the largest number with as many zeros at its end as
/// `c`.
fn too_low(c: u32) -> bool {
    let zeros = c.isolate_lowest_one().wrapping_sub(1);
    u32::MAX
        .checked_rem(c)
        .is_some_and(|rest| rest.saturating_sub(zeros) >= SMALL)
}

/// Write the product `at` in `block` as one of the first factor's complement.
fn rewrite(m: &mut TypedModule, block: BlockId, at: usize, meter: &mut Meter) -> Result<(), Error> {
    let gone = || invariant("block");
    let node = (m.blocks.get(block.index()))
        .and_then(|b| b.insts.get(at))
        .ok_or_else(gone)?;
    let (Inst::Binary { op, a, b, contract }, Some(result)) = (&node.inst, node.result) else {
        return Err(invariant("a product"));
    };
    let (op, a, b, contract) = (*op, *a, *b, *contract);
    let ty = m.value(result)?.ty;
    let is_const = |v| Ok::<_, Error>(matches!(m.value(v)?.origin, ValueOrigin::Const(_)));
    let (of, by) = if op == BinOp::IMul && is_const(a)? {
        (b, a)
    } else {
        (a, b)
    };
    let mut before = Vec::new();
    let mut put = |m: &mut TypedModule, inst: Inst| -> Result<Value, Error> {
        let value = m.new_value(ty, ValueOrigin::Inst(block))?;
        before.push(InstNode {
            result: Some(value),
            inst,
        });
        Ok(value)
    };
    let binary = |op, a, b| Inst::Binary { op, a, b, contract };
    // The constant's negative is one where the module holds the constant.
    let by = match m.value(by)?.origin {
        ValueOrigin::Const(c) if numbers(m, c).is_some() => negative(m, op, c, ty)?,
        _ => {
            let by = match op {
                BinOp::ShiftLeftLogical => {
                    let one = splat(m, ty, 1)?;
                    put(m, binary(op, one, by))?
                }
                _ => by,
            };
            put(
                m,
                Inst::Unary {
                    op: UnOp::SNegate,
                    a: by,
                },
            )?
        }
    };
    let not = put(
        m,
        Inst::Unary {
            op: UnOp::Not,
            a: of,
        },
    )?;
    let product = put(m, binary(BinOp::IMul, not, by))?;
    let insts = &mut m.blocks.get_mut(block.index()).ok_or_else(gone)?.insts;
    tick(meter, before.len() + insts.len().saturating_sub(at) / ROW)?;
    insts.get_mut(at).ok_or_else(gone)?.inst = binary(BinOp::IAdd, product, by);
    insts.splice(at..at, before);
    Ok(())
}

/// The constant of type `ty` whose lanes are the negatives of the factors `op` multiplies by for
/// those of `c`.
fn negative(m: &mut TypedModule, op: BinOp, c: ConstId, ty: TypeId) -> Result<Value, Error> {
    let lanes = numbers(m, c).ok_or_else(|| invariant("a constant's number"))?;
    let by = lanes.into_iter().map(|c| match op {
        BinOp::ShiftLeftLogical => u32::try_from(c)
            .ok()
            .and_then(|c| 1u64.checked_shl(c))
            .unwrap_or(0),
        _ => c,
    });
    constant(m, ty, by.map(u64::wrapping_neg).collect())
}

/// The constant of type `ty` whose every lane is `bits`.
fn splat(m: &mut TypedModule, ty: TypeId, bits: u64) -> Result<Value, Error> {
    let len = match m.types.get(ty)? {
        Type::Vector { len, .. } => usize::from(*len),
        _ => 1,
    };
    constant(m, ty, vec![bits; len])
}

/// The constant of type `ty`, a number or a vector of them, whose lanes are the low bits of `lanes`.
fn constant(m: &mut TypedModule, ty: TypeId, lanes: Vec<u64>) -> Result<Value, Error> {
    let elem = match m.types.get(ty)? {
        Type::Vector { elem, .. } => *elem,
        _ => ty,
    };
    let Type::Int { width, .. } = *m.types.get(elem)? else {
        return Err(invariant("a product's type"));
    };
    let most = u64::MAX >> 64u32.saturating_sub(u32::from(width));
    let mut parts = Vec::with_capacity(lanes.len());
    for bits in lanes {
        let bits = ConstBits(bits & most);
        parts.push(m.constant(Constant::Scalar { ty: elem, bits })?);
    }
    let c = match parts.as_slice() {
        [one] if elem == ty => *one,
        _ => m.constant(Constant::Composite {
            ty,
            parts: parts.into(),
        })?,
    };
    Ok(m.const_value(c)?)
}

/// How many instructions a tick moves.
const ROW: usize = 64;

/// Charge `units` of the pass's work.
fn tick(meter: &mut Meter, units: usize) -> Result<(), Error> {
    meter.tick(u32::try_from(units).unwrap_or(u32::MAX))?;
    Ok(())
}

#[cfg(test)]
mod tests;
