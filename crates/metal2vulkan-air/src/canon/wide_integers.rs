//! Integers of more than 64 bits as the 32-bit words they stand for.
//!
//! LLVM's optimizer holds a union, or a structure read as another type, in a function's own memory
//! as one integer as wide as the whole: `union { float3 v; ulong l; uint a[4]; }` is an `i128`. A
//! member's store is a `bitcast`, or a `zext` with shifts, `and` and `or`; a member's load is a shift
//! by a constant and a `trunc`, or a `bitcast`. SPIR-V has no such integer, and no pass below reads
//! one.
//!
//! [`narrowed`] gives each value of such a type ([`Type::Wide`]), or of a vector of them, its words:
//! 32 bits each, the low one first, a lane after the other, where the last of a lane whose width is
//! no multiple of 32 has zeros above it. An operation is then one of those words alone, and a shift
//! by a constant picks other bits of them. A value of another type made of the words, or one that
//! makes them, is read as its own bits ([`Piece`]).
//!
//! The optimizer makes such integers of arithmetic too. It replaces a loop that only adds up by the
//! sum itself: that of `i * i` below a `ulong` `n` holds the product of three factors over 2, which
//! takes 65 bits, `mul i65` and `lshr i65`. A sum, a difference and a product are made a word at a
//! time, each step in 64 bits, which hold a product of two words and what is carried into it.
//!
//! An operation that has no form here (a division, a shift by a run-time amount, an argument of a
//! call) refuses the entry that reaches it.

use std::collections::BTreeMap;

use crate::bitcode::mask;
use crate::budget::Meter;
use crate::error::{DiagName, Error, Feature, Location, Unsupported};
use crate::ir::{
    Align, BinOp, BlockId, Body, CastOp, Const, FuncId, Idx, Inst, InstId, InstKind, IntPredicate,
    ModuleParts, Type, TypeId, TypeTable, Value,
};

use super::out::Out;
use super::rewrite::{filled, invariant, push, scoped, UNBUILT};

/// The bits of a word.
const WORD: u32 = 32;

/// The type block's record of an integer type, which names what is refused.
const INTEGER: u32 = 7;

/// A type of integers of more than 64 bits: each lane's width, and the lanes, `None` of a scalar.
#[derive(Clone, Copy)]
struct Shape {
    bits: u32,
    lanes: Option<u32>,
}

impl Shape {
    fn of(types: &TypeTable, ty: TypeId) -> Option<Shape> {
        match types.get(types.scalar(ty)) {
            Some(&Type::Wide(bits)) => Some(Shape {
                bits,
                lanes: types.lanes(ty),
            }),
            _ => None,
        }
    }

    /// The words of a lane.
    fn words(self) -> usize {
        self.bits.div_ceil(WORD) as usize
    }

    fn lanes(self) -> usize {
        self.lanes.unwrap_or(1) as usize
    }

    /// The bits that word `k` of a lane holds.
    fn held(self, k: usize) -> u32 {
        (self.bits - k as u32 * WORD).min(WORD)
    }
}

/// Bits `at..at + bits` of a value, held in the low `bits` of the integer `v` of `of` bits, whose
/// other bits are zero.
#[derive(Clone, Copy)]
struct Piece {
    at: u64,
    bits: u32,
    v: Value,
    of: u32,
}

/// An operand that was not built yet when an instruction that names it was: old instruction `.0`, or
/// word `.1` of it.
type Late = (InstId, Option<usize>);

/// The refusal of an operation of a wide integer at `at`.
fn refused(at: Location) -> Error {
    (Unsupported::not_implemented(Feature::Type { code: INTEGER }).at(at)).into()
}

/// The new body, and what each instruction of the old one became in it.
struct Narrower<'a, 'p> {
    /// The function's name, for a refusal.
    name: DiagName,
    body: &'a Body,
    params: &'a [TypeId],
    out: Out<'p>,
    /// The value of each old instruction that stays one.
    new: Vec<Option<Value>>,
    /// The words of each old instruction of a wide type, all of a lane's before the next one's.
    words: BTreeMap<InstId, Vec<Value>>,
    late: Vec<Late>,
    word: TypeId,
    held: usize,
}

/// Make each integer of more than 64 bits in the bodies of the functions of `reached` (of every
/// one, when `None`) the words it stands for (the module docs).
pub(super) fn narrowed(
    parts: &mut ModuleParts,
    reached: Option<&[bool]>,
    m: &mut Meter,
) -> Result<(), Error> {
    let wide = |ty: &Type| matches!(ty, Type::Wide(_));
    if !parts.types.iter().any(|(_, ty)| wide(ty)) {
        return Ok(());
    }
    for index in 0..parts.funcs.len() {
        m.tick(1)?;
        let f = FuncId::from_index(index).ok_or_else(|| invariant("function id space"))?;
        let taken = reached.is_none_or(|r| r.get(index).copied().unwrap_or(false));
        if !taken {
            continue;
        }
        let Some(body) = parts.funcs.get(f).and_then(|f| f.body.clone()) else {
            continue;
        };
        let params = parts.params(f).unwrap_or_default().to_vec();
        let new = scoped(m, |m, held| {
            let mut any = false;
            for inst in body.insts.values() {
                m.tick(1)?;
                any |= takes(parts, &body, &params, inst);
            }
            if !any {
                return Ok(None);
            }
            let word = parts.types.intern(Type::Int(32), m)?;
            let name = (parts.funcs.get(f)).and_then(|f| parts.symbols.get(f.name));
            let name = DiagName::new(String::from_utf8_lossy(name.unwrap_or(b"?")));
            let mut n = Narrower {
                name,
                new: filled(m, held, body.insts.len(), None)?,
                body: &body,
                params: &params,
                out: Out::new(parts),
                words: BTreeMap::new(),
                late: Vec::new(),
                word,
                held: 0,
            };
            let built = n.build(m);
            *held += n.held;
            built?;
            Ok(Some(n.out.blocks.body))
        })?;
        drop(body);
        if let (Some(new), Some(function)) = (new, parts.funcs.get_mut(f)) {
            function.set_body(new, m);
        }
    }
    Ok(())
}

/// Whether `inst` makes or reads an integer of more than 64 bits.
fn takes(parts: &ModuleParts, body: &Body, params: &[TypeId], inst: &Inst) -> bool {
    let wide = |ty| Shape::of(&parts.types, ty).is_some();
    let mut any = wide(inst.ty);
    inst.kind.for_each_value(|v| {
        any |= body.value_ty(&parts.consts, params, v).is_some_and(wide);
    });
    any
}

impl Narrower<'_, '_> {
    fn build(&mut self, m: &mut Meter) -> Result<(), Error> {
        let body = self.body;
        for (b, block) in body.blocks.iter() {
            m.tick(1)?;
            self.out.blocks.open(block.name)?;
            for i in block.inst_ids() {
                m.tick(1)?;
                let inst = (body.insts.get(i)).ok_or_else(|| invariant("instruction range"))?;
                if takes(self.out.parts, body, self.params, inst) {
                    if self.replace(i, inst, m)?.is_none() {
                        let (b, i) = (Some(b.raw()), Some(i.raw()));
                        return Err(refused(Location::function(self.name.clone(), b, i)));
                    }
                    continue;
                }
                let mut kind = inst.kind.clone();
                let mut late = Ok(());
                kind.for_each_value_mut(|v| match self.value(*v, m) {
                    Ok(new) => *v = new,
                    Err(e) => late = Err(e),
                });
                late?;
                let v = self.out.push(inst.ty, kind, m)?;
                self.set(i, v);
            }
            self.out.blocks.close(m)?;
        }
        self.fill(m)
    }

    /// Old instruction `i`, whose type is not wide, has value `v`.
    fn set(&mut self, i: InstId, v: Value) {
        if let Some(slot) = self.new.get_mut(i.index()) {
            *slot = Some(v);
        }
    }

    /// A name for the operand `late`, which [`Narrower::fill`] replaces.
    fn later(&mut self, late: Late, m: &mut Meter) -> Result<Value, Error> {
        let n = u32::try_from(self.late.len()).ok();
        let n = (n.filter(|n| n & UNBUILT == 0)).ok_or_else(|| invariant("instruction ids"))?;
        push(&mut self.late, late, m, &mut self.held)?;
        Ok(Value::Inst(InstId::new(n | UNBUILT)))
    }

    /// Old operand `v`, whose type is not wide, in the new body.
    fn value(&mut self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        let Value::Inst(i) = v else { return Ok(v) };
        match self.new.get(i.index()).copied().flatten() {
            Some(v) => Ok(v),
            None => self.later((i, None), m),
        }
    }

    /// Replace each operand named by [`Narrower::later`] by what it became.
    fn fill(&mut self, m: &mut Meter) -> Result<(), Error> {
        let (late, new, words) = (&self.late, &self.new, &self.words);
        let at = Location::function(self.name.clone(), None, None);
        let named = |i: InstId| late.get((i.raw() ^ UNBUILT) as usize);
        for inst in self.out.blocks.body.insts.values_mut() {
            m.tick(1)?;
            inst.kind.try_map_values(|v| -> Result<Value, Error> {
                let mut v = v;
                // A word may be another's, itself named before it was built; no more follow one
                // another than there are names, but round a cycle of a block no one reaches.
                for _ in 0..=late.len() {
                    let Value::Inst(i) = v else { return Ok(v) };
                    if i.raw() & UNBUILT == 0 {
                        return Ok(v);
                    }
                    m.tick(1)?;
                    let next = named(i).and_then(|&(old, word)| match word {
                        Some(k) => words.get(&old)?.get(k).copied(),
                        None => new.get(old.index()).copied().flatten(),
                    });
                    v = next.ok_or_else(|| invariant("a use of an instruction with no value"))?;
                }
                Err(refused(at.clone()))
            })?;
        }
        Ok(())
    }

    // ---- Words and bits ----

    fn zero(&mut self, m: &mut Meter) -> Result<Value, Error> {
        self.out.k32(0, m)
    }

    fn undef(&mut self, bits: u32, m: &mut Meter) -> Result<Value, Error> {
        let ty = self.int_ty(bits, m)?;
        self.out.constant(ty, Const::Undef, m)
    }

    fn int_ty(&mut self, bits: u32, m: &mut Meter) -> Result<TypeId, Error> {
        let bits = u8::try_from(bits).map_err(|_| invariant("an integer's width"))?;
        self.out.int_ty(bits, m)
    }

    fn ty_of(&self, v: Value) -> Option<TypeId> {
        self.body.value_ty(&self.out.parts.consts, self.params, v)
    }

    fn constant(&self, v: Value) -> Option<&Const> {
        match v {
            Value::Const(c) => self.out.parts.consts.get(c).map(|c| &c.value),
            _ => None,
        }
    }

    /// Whether `v` is an undefined constant.
    fn is_undef(&self, v: Value) -> bool {
        matches!(self.constant(v), Some(Const::Undef | Const::Poison))
    }

    /// The integer constant `v` is, of at most 64 bits.
    fn literal(&self, v: Value) -> Option<u64> {
        self.out.parts.consts.int(&self.out.parts.types, v)
    }

    /// The words of old operand `v` of shape `s`; `None` where nothing here holds its value.
    fn words(&mut self, v: Value, s: Shape, m: &mut Meter) -> Result<Option<Vec<Value>>, Error> {
        let count = s.words().saturating_mul(s.lanes());
        m.tick(units(count))?;
        let c = match v {
            Value::Arg(_) => return Ok(None),
            Value::Const(c) => c,
            Value::Inst(i) => {
                if let Some(words) = self.words.get(&i) {
                    return Ok(Some(words.clone()));
                }
                let mut words = Vec::new();
                for k in 0..count {
                    words.push(self.later((i, Some(k)), m)?);
                }
                return Ok(Some(words));
            }
        };
        let value = self.out.parts.consts.get(c).map(|c| c.value.clone());
        let value = value.ok_or_else(|| invariant("constant range"))?;
        let mut words = Vec::new();
        match value {
            Const::Wide(of) => {
                for k in 0..count {
                    let word = of.get(k / 2).copied().unwrap_or(0) >> (k % 2 * 32);
                    words.push(self.out.k32(word as u32, m)?);
                }
            }
            Const::Null => words.resize(count, self.zero(m)?),
            Const::Undef | Const::Poison => {
                for k in 0..count {
                    // The zeros above a last word that is not whole are zeros of any value.
                    words.push(match s.held(k % s.words()) {
                        WORD => self.undef(WORD, m)?,
                        _ => self.zero(m)?,
                    });
                }
            }
            Const::Aggregate(lanes) => {
                let lane = Shape { lanes: None, ..s };
                for &c in &lanes {
                    let Some(of) = self.words(Value::Const(c), lane, m)? else {
                        return Ok(None);
                    };
                    words.extend(of);
                }
            }
            _ => return Ok(None),
        }
        Ok(Some(words))
    }

    /// The lanes of old operand `v` as the bits they are, each lane's from 0, for a type of numbers;
    /// `None` of another.
    fn lanes(&mut self, v: Value, m: &mut Meter) -> Result<Option<Vec<Vec<Piece>>>, Error> {
        let ty = (self.ty_of(v)).ok_or_else(|| invariant("a value without a type"))?;
        let types = &self.out.parts.types;
        if let Some(s) = Shape::of(types, ty) {
            let Some(words) = self.words(v, s, m)? else {
                return Ok(None);
            };
            let lane = |words: &[Value]| {
                let piece = |(k, &v): (usize, &Value)| Piece {
                    at: k as u64 * u64::from(WORD),
                    bits: s.held(k),
                    v,
                    of: WORD,
                };
                words.iter().enumerate().map(piece).collect()
            };
            return Ok(Some(words.chunks(s.words()).map(lane).collect()));
        }
        let (elem, count) = (types.scalar(ty), types.lanes(ty));
        let float = types.float_bits(ty);
        let Some(bits) = float.or(types.any_int_bits(ty)) else {
            return Ok(None);
        };
        let whole = self.value(v, m)?;
        let mut lanes = Vec::new();
        for i in 0..count.unwrap_or(1) {
            m.tick(1)?;
            let mut v = whole;
            if count.is_some() {
                let idx = self.out.k32(i, m)?;
                v = (self.out).push(elem, InstKind::ExtractElement { vec: whole, idx }, m)?;
            }
            if float.is_some() {
                let int = self.int_ty(bits, m)?;
                v = self.out.cast(CastOp::Bitcast, v, int, m)?;
            }
            let of = bits;
            lanes.push(vec![Piece { at: 0, bits, v, of }]);
        }
        Ok(Some(lanes))
    }

    /// Bits `at..at + bits` of `pieces`, at most 64, as an integer of `bits` bits. A bit that no
    /// piece holds is zero.
    fn read(
        &mut self,
        pieces: &[Piece],
        (at, bits): (u64, u32),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let end = at + u64::from(bits);
        let first = pieces.partition_point(|p| p.at + u64::from(p.bits) <= at);
        let of = pieces.get(first..).unwrap_or_default();
        let of = of.get(..of.partition_point(|p| p.at < end));
        let of = of.unwrap_or_default();
        m.tick(units(of.len() + 1))?;
        if let [p] = of {
            if p.at == at && p.bits == bits && p.of == bits {
                return Ok(p.v);
            }
        }
        let covered: u64 = of
            .iter()
            .map(|p| (p.at + u64::from(p.bits)).min(end) - p.at.max(at))
            .sum();
        if covered == u64::from(bits) && of.iter().all(|p| self.is_undef(p.v)) {
            return self.undef(bits, m);
        }
        let ty = self.int_ty(bits, m)?;
        let mut known = 0u64;
        let mut all: Option<Value> = None;
        for p in of {
            // Bit `from` of the piece is bit `to` of the answer.
            let from = at.saturating_sub(p.at) as u32;
            let to = p.at.saturating_sub(at) as u32;
            if self.is_undef(p.v) {
                continue;
            }
            if let Some(x) = self.literal(p.v) {
                known |= (x >> from) << to;
                continue;
            }
            let mut v = p.v;
            if from > 0 {
                let own = self.int_ty(p.of, m)?;
                let by = self.out.constant(own, Const::Int(u64::from(from)), m)?;
                v = self.out.bin(own, BinOp::LShr, v, by, m)?;
            }
            match p.of.cmp(&bits) {
                std::cmp::Ordering::Less => v = self.out.cast(CastOp::ZExt, v, ty, m)?,
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => v = self.out.cast(CastOp::Trunc, v, ty, m)?,
            }
            if to > 0 {
                let by = self.out.constant(ty, Const::Int(u64::from(to)), m)?;
                v = self.out.bin(ty, BinOp::Shl, v, by, m)?;
            }
            all = Some(match all {
                Some(so_far) => self.out.bin(ty, BinOp::Or, so_far, v, m)?,
                None => v,
            });
        }
        known &= mask(bits);
        let Some(all) = all else {
            return self.out.constant(ty, Const::Int(known), m);
        };
        if known == 0 {
            return Ok(all);
        }
        let known = self.out.constant(ty, Const::Int(known), m)?;
        self.out.bin(ty, BinOp::Or, all, known, m)
    }

    /// The words of a lane of shape `s` whose bits are `pieces`, its bit 0 their bit `at`.
    fn gather(
        &mut self,
        words: &mut Vec<Value>,
        (pieces, at): (&[Piece], u64),
        s: Shape,
        m: &mut Meter,
    ) -> Result<(), Error> {
        for k in 0..s.words() {
            let (from, bits) = (at + k as u64 * u64::from(WORD), s.held(k));
            let v = self.read(pieces, (from, bits), m)?;
            let whole = [Piece {
                at: 0,
                bits,
                v,
                of: bits,
            }];
            words.push(match bits {
                WORD => v,
                _ => self.read(&whole, (0, WORD), m)?,
            });
        }
        Ok(())
    }

    /// The value of type `ty` whose lanes are `lanes`.
    fn joined(&mut self, ty: TypeId, lanes: &[Value], m: &mut Meter) -> Result<Value, Error> {
        if self.out.parts.types.lanes(ty).is_none() {
            return (lanes.first().copied()).ok_or_else(|| invariant("a value without a lane"));
        }
        let mut all = self.out.constant(ty, Const::Undef, m)?;
        for (i, &elt) in (0u32..).zip(lanes) {
            let idx = self.out.k32(i, m)?;
            let kind = InstKind::InsertElement { vec: all, elt, idx };
            all = self.out.push(ty, kind, m)?;
        }
        Ok(all)
    }

    // ---- Operations ----

    /// Make what stands for old instruction `i`, which makes or reads a wide integer; `None` where
    /// nothing here does.
    fn replace(&mut self, i: InstId, inst: &Inst, m: &mut Meter) -> Result<Option<()>, Error> {
        let types = &self.out.parts.types;
        if let Some(s) = Shape::of(types, inst.ty) {
            let Some(words) = self.wide(inst, s, m)? else {
                return Ok(None);
            };
            if words.len() != s.words().saturating_mul(s.lanes()) {
                return Err(invariant("a wide integer's words"));
            }
            m.hold::<Value>(&mut self.held, words.len())?;
            self.words.insert(i, words);
            return Ok(Some(()));
        }
        let v = match inst.kind {
            InstKind::Cast { op, v } => self.taken(op, v, inst.ty, m)?,
            InstKind::ICmp { pred, a, b } => self.compared(pred, (a, b), inst.ty, m)?,
            InstKind::Store {
                val,
                ptr,
                align,
                volatile,
                atomic: None,
            } => return self.stored((val, ptr), align, volatile, m),
            _ => None,
        };
        let Some(v) = v else { return Ok(None) };
        self.set(i, v);
        Ok(Some(()))
    }

    /// The words of `inst`, of shape `s`.
    fn wide(&mut self, inst: &Inst, s: Shape, m: &mut Meter) -> Result<Option<Vec<Value>>, Error> {
        match inst.kind {
            InstKind::Cast { op, v } => self.made(op, v, s, m),
            InstKind::BinOp { op, a, b, .. } => match op {
                BinOp::And | BinOp::Or | BinOp::Xor => {
                    self.by_words((a, b), s, m, |n, a, b, m| n.logic(op, a, b, m))
                }
                BinOp::Shl | BinOp::LShr | BinOp::AShr => self.shifted(op, (a, b), s, m),
                BinOp::Add | BinOp::Sub => self.summed(op == BinOp::Sub, (a, b), s, m),
                BinOp::Mul => self.multiplied((a, b), s, m),
                _ => Ok(None),
            },
            InstKind::Select { c, t, f, .. } => self.chosen(c, (t, f), s, m),
            InstKind::Freeze(v) => {
                let Some(mut words) = self.words(v, s, m)? else {
                    return Ok(None);
                };
                for v in &mut words {
                    if self.literal(*v).is_none() {
                        *v = self.out.push(self.word, InstKind::Freeze(*v), m)?;
                    }
                }
                Ok(Some(words))
            }
            InstKind::Phi { ref incoming, fmf } => {
                let mut entries = Vec::new();
                for &(v, from) in incoming {
                    let Some(words) = self.words(v, s, m)? else {
                        return Ok(None);
                    };
                    entries.push((words, from));
                }
                let mut words = Vec::new();
                for k in 0..s.words().saturating_mul(s.lanes()) {
                    let of = |(words, from): &(Vec<Value>, BlockId)| Some((*words.get(k)?, *from));
                    let incoming = entries.iter().map(of).collect::<Option<_>>();
                    let incoming = incoming.ok_or_else(|| invariant("a wide integer's words"))?;
                    words.push(
                        self.out
                            .push(self.word, InstKind::Phi { incoming, fmf }, m)?,
                    );
                }
                Ok(Some(words))
            }
            InstKind::ExtractElement { vec, idx } => {
                let of = self
                    .ty_of(vec)
                    .and_then(|t| Shape::of(&self.out.parts.types, t));
                let of = of.ok_or_else(|| invariant("a lane of no vector"))?;
                let (Some(at), Some(all)) = (self.lane(idx, of), self.words(vec, of, m)?) else {
                    return Ok(None);
                };
                Ok(all.chunks(of.words()).nth(at).map(<[Value]>::to_vec))
            }
            InstKind::InsertElement { vec, elt, idx } => {
                let one = Shape { lanes: None, ..s };
                let (Some(at), Some(mut all)) = (self.lane(idx, s), self.words(vec, s, m)?) else {
                    return Ok(None);
                };
                let Some(elt) = self.words(elt, one, m)? else {
                    return Ok(None);
                };
                for (slot, v) in all.iter_mut().skip(at * s.words()).zip(elt) {
                    *slot = v;
                }
                Ok(Some(all))
            }
            InstKind::ShuffleVector { a, b, ref mask } => {
                let of = self
                    .ty_of(a)
                    .and_then(|t| Shape::of(&self.out.parts.types, t));
                let of = of.ok_or_else(|| invariant("a shuffle of no vector"))?;
                let (Some(mut all), Some(more)) = (self.words(a, of, m)?, self.words(b, of, m)?)
                else {
                    return Ok(None);
                };
                all.extend(more);
                let mut words = Vec::new();
                for from in mask {
                    m.tick(units(of.words()))?;
                    // A lane the mask leaves out is any value.
                    let lane = all.chunks(of.words()).nth(from.unwrap_or(0) as usize);
                    words.extend_from_slice(lane.ok_or_else(|| invariant("a shuffle's lane"))?);
                }
                Ok(Some(words))
            }
            InstKind::Load {
                ptr,
                align,
                volatile,
                atomic: None,
                ..
            } => {
                let Some(count) = in_memory(s) else {
                    return Ok(None);
                };
                let mut words = Vec::new();
                for k in 0..count {
                    let ptr = self.word_at(ptr, k, m)?;
                    let kind = InstKind::Load {
                        ptr,
                        align: word_align(align, k),
                        volatile,
                        atomic: None,
                        range: None,
                        speculative: false,
                    };
                    words.push(self.out.push(self.word, kind, m)?);
                }
                Ok(Some(words))
            }
            _ => Ok(None),
        }
    }

    /// The words of `op` on `v`, whose answer is of shape `s`.
    fn made(
        &mut self,
        op: CastOp,
        v: Value,
        s: Shape,
        m: &mut Meter,
    ) -> Result<Option<Vec<Value>>, Error> {
        let Some(mut lanes) = self.lanes(v, m)? else {
            return Ok(None);
        };
        let mut words = Vec::new();
        match op {
            CastOp::Bitcast => {
                let all = flat(&lanes);
                for lane in 0..s.lanes() as u64 {
                    self.gather(&mut words, (&all, lane * u64::from(s.bits)), s, m)?;
                }
            }
            CastOp::Trunc | CastOp::ZExt | CastOp::SExt => {
                for lane in &mut lanes {
                    if op == CastOp::SExt {
                        self.signed(lane, u64::from(s.bits), m)?;
                    }
                    self.gather(&mut words, (lane, 0), s, m)?;
                }
            }
            _ => return Ok(None),
        }
        Ok(Some(words))
    }

    /// `lane` with its sign in every bit from its last to bit `end`.
    fn signed(&mut self, lane: &mut Vec<Piece>, end: u64, m: &mut Meter) -> Result<(), Error> {
        let Some(&last) = lane.last() else {
            return Err(invariant("a lane without a bit"));
        };
        let mut at = last.at + u64::from(last.bits);
        let bit = self.read(lane, (at - 1, 1), m)?;
        let sign = self.out.cast(CastOp::SExt, bit, self.word, m)?;
        while at < end {
            m.tick(1)?;
            lane.push(Piece {
                at,
                bits: WORD,
                v: sign,
                of: WORD,
            });
            at += u64::from(WORD);
        }
        Ok(())
    }

    /// The words of `a op b`, a shift by constants.
    fn shifted(
        &mut self,
        op: BinOp,
        (a, b): (Value, Value),
        s: Shape,
        m: &mut Meter,
    ) -> Result<Option<Vec<Value>>, Error> {
        let (Some(lanes), Some(by)) = (self.lanes(a, m)?, self.words(b, s, m)?) else {
            return Ok(None);
        };
        let mut words = Vec::new();
        for (mut lane, by) in lanes.into_iter().zip(by.chunks(s.words())) {
            let mut amounts = Vec::new();
            for &v in by {
                match self.literal(v) {
                    Some(x) => amounts.push(x),
                    None if self.is_undef(v) => amounts.push(u64::MAX),
                    None => return Ok(None),
                }
            }
            let (low, high) = amounts.split_first().map_or((0, 0), |(low, high)| {
                (*low, high.iter().fold(0, |all, x| all | x))
            });
            if high != 0 || low >= u64::from(s.bits) {
                // LLVM's answer to such a shift is no value.
                for k in 0..s.words() {
                    words.push(match s.held(k) {
                        WORD => self.undef(WORD, m)?,
                        _ => self.zero(m)?,
                    });
                }
                continue;
            }
            match op {
                BinOp::Shl => {
                    for p in &mut lane {
                        p.at += low;
                    }
                    self.gather(&mut words, (&lane, 0), s, m)?;
                }
                BinOp::AShr => {
                    self.signed(&mut lane, u64::from(s.bits) + low, m)?;
                    self.gather(&mut words, (&lane, low), s, m)?;
                }
                _ => self.gather(&mut words, (&lane, low), s, m)?,
            }
        }
        Ok(Some(words))
    }

    /// The words of `a + b`, or of `a - b` where `less`, which is `a + !b + 1`.
    fn summed(
        &mut self,
        less: bool,
        (a, b): (Value, Value),
        s: Shape,
        m: &mut Meter,
    ) -> Result<Option<Vec<Value>>, Error> {
        let (Some(a), Some(b)) = (self.words(a, s, m)?, self.words(b, s, m)?) else {
            return Ok(None);
        };
        let mut words = Vec::new();
        for (a, b) in a.chunks(s.words()).zip(b.chunks(s.words())) {
            let mut carry = self.out.k64(u64::from(less), m)?;
            for (&a, &b) in a.iter().zip(b) {
                let b = match less {
                    true => self.flipped(b, m)?,
                    false => b,
                };
                let sum = self.wider(a, m)?;
                let b = self.wider(b, m)?;
                let sum = self.plus(sum, b, m)?;
                let sum = self.plus(sum, carry, m)?;
                words.push(self.low(sum, m)?);
                carry = self.high(sum, m)?;
            }
            self.trimmed(&mut words, s, m)?;
        }
        Ok(Some(words))
    }

    /// The words of `a * b`: each pair of words whose product reaches into the answer, a word of
    /// `a` after the other. A step's sum, a product and the two words added to it, is below `2^64`.
    fn multiplied(
        &mut self,
        (a, b): (Value, Value),
        s: Shape,
        m: &mut Meter,
    ) -> Result<Option<Vec<Value>>, Error> {
        let (Some(a), Some(b)) = (self.words(a, s, m)?, self.words(b, s, m)?) else {
            return Ok(None);
        };
        let mut words = Vec::new();
        for (a, b) in a.chunks(s.words()).zip(b.chunks(s.words())) {
            let mut of_b = Vec::new();
            for &y in b {
                of_b.push(self.wider(y, m)?);
            }
            let zero = self.zero(m)?;
            let first = words.len();
            words.resize(first + s.words(), zero);
            for (i, &x) in a.iter().enumerate() {
                if self.literal(x) == Some(0) {
                    continue;
                }
                let x = self.wider(x, m)?;
                let mut carry = self.out.k64(0, m)?;
                for (slot, &y) in words.iter_mut().skip(first + i).zip(&of_b) {
                    m.tick(1)?;
                    let product = self.times(x, y, m)?;
                    let sum = self.wider(*slot, m)?;
                    let sum = self.plus(sum, product, m)?;
                    let sum = self.plus(sum, carry, m)?;
                    *slot = self.low(sum, m)?;
                    carry = self.high(sum, m)?;
                }
            }
            self.trimmed(&mut words, s, m)?;
        }
        Ok(Some(words))
    }

    /// The last of `words`, a lane's top word, with zeros above the bits the lane has.
    fn trimmed(&mut self, words: &mut [Value], s: Shape, m: &mut Meter) -> Result<(), Error> {
        let held = s.held(s.words().saturating_sub(1));
        if let (Some(top), true) = (words.last_mut(), held < WORD) {
            let mask = self.out.k32(mask(held) as u32, m)?;
            *top = self.logic(BinOp::And, *top, mask, m)?;
        }
        Ok(())
    }

    /// `!v` of a word.
    fn flipped(&mut self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        match self.literal(v) {
            Some(x) => self.out.k32(!(x as u32), m),
            None => self.out.i32k(BinOp::Xor, v, u32::MAX, m),
        }
    }

    /// A word in 64 bits.
    fn wider(&mut self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        match self.literal(v) {
            Some(x) => self.out.k64(x, m),
            None => {
                let ty = self.int_ty(2 * WORD, m)?;
                self.out.cast(CastOp::ZExt, v, ty, m)
            }
        }
    }

    /// The low word of 64 bits.
    fn low(&mut self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        match self.literal(v) {
            Some(x) => self.out.k32(x as u32, m),
            None => self.out.cast(CastOp::Trunc, v, self.word, m),
        }
    }

    /// The high word of 64 bits, in 64 bits.
    fn high(&mut self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        match self.literal(v) {
            Some(x) => self.out.k64(x >> WORD, m),
            None => {
                let ty = self.int_ty(2 * WORD, m)?;
                let by = self.out.k64(u64::from(WORD), m)?;
                self.out.bin(ty, BinOp::LShr, v, by, m)
            }
        }
    }

    /// `a + b` in 64 bits, no more than they hold.
    fn plus(&mut self, a: Value, b: Value, m: &mut Meter) -> Result<Value, Error> {
        match (self.literal(a), self.literal(b)) {
            (Some(x), Some(y)) => self.out.k64(x.wrapping_add(y), m),
            (Some(0), None) => Ok(b),
            (None, Some(0)) => Ok(a),
            _ => {
                let ty = self.int_ty(2 * WORD, m)?;
                self.out.bin(ty, BinOp::Add, a, b, m)
            }
        }
    }

    /// `a * b` of two words in 64 bits.
    fn times(&mut self, a: Value, b: Value, m: &mut Meter) -> Result<Value, Error> {
        match (self.literal(a), self.literal(b)) {
            (Some(x), Some(y)) => self.out.k64(x.wrapping_mul(y), m),
            (Some(0), None) | (None, Some(0)) => self.out.k64(0, m),
            (Some(1), None) => Ok(b),
            (None, Some(1)) => Ok(a),
            _ => {
                let ty = self.int_ty(2 * WORD, m)?;
                self.out.bin(ty, BinOp::Mul, a, b, m)
            }
        }
    }

    /// The words that `each` makes of `a`'s and `b`'s, of shape `s`.
    fn by_words(
        &mut self,
        (a, b): (Value, Value),
        s: Shape,
        m: &mut Meter,
        each: impl Fn(&mut Self, Value, Value, &mut Meter) -> Result<Value, Error>,
    ) -> Result<Option<Vec<Value>>, Error> {
        let (Some(a), Some(b)) = (self.words(a, s, m)?, self.words(b, s, m)?) else {
            return Ok(None);
        };
        let mut words = Vec::new();
        for (a, b) in a.into_iter().zip(b) {
            words.push(each(self, a, b, m)?);
        }
        Ok(Some(words))
    }

    /// `a op b` of two words: a constant of zeros or ones decides it alone.
    fn logic(&mut self, op: BinOp, a: Value, b: Value, m: &mut Meter) -> Result<Value, Error> {
        const ONES: u64 = u32::MAX as u64;
        let (x, y) = (self.literal(a), self.literal(b));
        match (op, x, y) {
            (BinOp::And, Some(0), _) | (BinOp::And, _, Some(0)) => self.zero(m),
            (BinOp::And, Some(ONES), _) | (BinOp::Or | BinOp::Xor, Some(0), _) => Ok(b),
            (BinOp::And, _, Some(ONES)) | (BinOp::Or | BinOp::Xor, _, Some(0)) => Ok(a),
            _ => self.out.i32op(op, a, b, m),
        }
    }

    /// The words of `c ? t : f`.
    fn chosen(
        &mut self,
        c: Value,
        (t, f): (Value, Value),
        s: Shape,
        m: &mut Meter,
    ) -> Result<Option<Vec<Value>>, Error> {
        let by_lane = (self.ty_of(c)).is_some_and(|ty| self.out.parts.types.lanes(ty).is_some());
        let c = self.value(c, m)?;
        let (Some(t), Some(f)) = (self.words(t, s, m)?, self.words(f, s, m)?) else {
            return Ok(None);
        };
        let mut words = Vec::new();
        let mut picks = c;
        for (k, (t, f)) in t.into_iter().zip(f).enumerate() {
            if by_lane && k % s.words() == 0 {
                let idx = self.out.int(32, (k / s.words()) as u64, m)?;
                let bit = self.int_ty(1, m)?;
                picks = (self.out).push(bit, InstKind::ExtractElement { vec: c, idx }, m)?;
            }
            words.push(match t == f {
                true => t,
                false => self.out.select(self.word, picks, t, f, m)?,
            });
        }
        Ok(Some(words))
    }

    /// The constant lane `idx` of a vector of shape `s`.
    fn lane(&self, idx: Value, s: Shape) -> Option<usize> {
        let at = usize::try_from(self.literal(idx)?).ok()?;
        (at < s.lanes()).then_some(at)
    }

    /// `op` on the wide integer `v`, a value of type `ty`, which is not wide.
    fn taken(
        &mut self,
        op: CastOp,
        v: Value,
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Option<Value>, Error> {
        let types = &self.out.parts.types;
        let (elem, float) = (types.scalar(ty), types.float_bits(ty));
        let count = types.lanes(ty).unwrap_or(1);
        let Some(bits) = float.or(types.any_int_bits(ty)) else {
            return Ok(None);
        };
        let Some(lanes) = self.lanes(v, m)? else {
            return Ok(None);
        };
        let mut new = Vec::new();
        match op {
            CastOp::Bitcast => {
                let all = flat(&lanes);
                for i in 0..count {
                    let mut v = self.read(&all, (u64::from(i) * u64::from(bits), bits), m)?;
                    if float.is_some() {
                        v = self.out.cast(CastOp::Bitcast, v, elem, m)?;
                    }
                    new.push(v);
                }
            }
            CastOp::Trunc => {
                for lane in &lanes {
                    new.push(self.read(lane, (0, bits), m)?);
                }
            }
            _ => return Ok(None),
        }
        self.joined(ty, &new, m).map(Some)
    }

    /// Whether `a pred b` of two wide integers, a value of type `ty`.
    fn compared(
        &mut self,
        pred: IntPredicate,
        (a, b): (Value, Value),
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Option<Value>, Error> {
        use IntPredicate as P;
        let of = self
            .ty_of(a)
            .and_then(|t| Shape::of(&self.out.parts.types, t));
        let s = of.ok_or_else(|| invariant("a comparison of no wide integers"))?;
        let (Some(a), Some(b)) = (self.words(a, s, m)?, self.words(b, s, m)?) else {
            return Ok(None);
        };
        let bit = self.int_ty(1, m)?;
        // How two words compare where a word above them does not decide, and where one does.
        let (last, strict) = match pred {
            P::Eq | P::Ne => (pred, pred),
            P::Ugt | P::Sgt => (P::Ugt, P::Ugt),
            P::Uge | P::Sge => (P::Uge, P::Ugt),
            P::Ult | P::Slt => (P::Ult, P::Ult),
            P::Ule | P::Sle => (P::Ule, P::Ult),
        };
        let signed = matches!(pred, P::Sgt | P::Sge | P::Slt | P::Sle);
        let mut lanes = Vec::new();
        for (a, b) in a.chunks(s.words()).zip(b.chunks(s.words())) {
            if matches!(pred, P::Eq | P::Ne) {
                let mut differ = self.zero(m)?;
                for (&a, &b) in a.iter().zip(b) {
                    let one = self.logic(BinOp::Xor, a, b, m)?;
                    differ = self.logic(BinOp::Or, differ, one, m)?;
                }
                let zero = self.zero(m)?;
                lanes.push(self.out.icmp(pred, differ, zero, m)?);
                continue;
            }
            let mut holds: Option<Value> = None;
            for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
                let (mut a, mut b) = (a, b);
                if signed && k + 1 == s.words() {
                    // The sign to the word's top bit, and that bit turned: signed order is then the
                    // words' own.
                    let up = WORD - s.held(k);
                    for v in [&mut a, &mut b] {
                        *v = self.out.i32k(BinOp::Shl, *v, up, m)?;
                        *v = self.out.i32k(BinOp::Xor, *v, 1 << 31, m)?;
                    }
                }
                holds = Some(match holds {
                    None => self.out.icmp(last, a, b, m)?,
                    Some(below) => {
                        let same = self.out.icmp(P::Eq, a, b, m)?;
                        let here = self.out.icmp(strict, a, b, m)?;
                        self.out.select(bit, same, below, here, m)?
                    }
                });
            }
            lanes.push(holds.ok_or_else(|| invariant("a wide integer without a word"))?);
        }
        self.joined(ty, &lanes, m).map(Some)
    }

    // ---- Memory ----

    /// The address of word `k` past old pointer `ptr`.
    fn word_at(&mut self, ptr: Value, k: usize, m: &mut Meter) -> Result<Value, Error> {
        let ty = (self.ty_of(ptr)).ok_or_else(|| invariant("a pointer without a type"))?;
        let base = self.value(ptr, m)?;
        if k == 0 {
            return Ok(base);
        }
        let k = self.out.k64(k as u64, m)?;
        let kind = InstKind::Gep {
            src_ty: self.word,
            base,
            indices: Box::new([k]),
            inbounds: true,
        };
        self.out.push(ty, kind, m)
    }

    /// Store the wide integer `val` at `ptr`, a word at a time.
    fn stored(
        &mut self,
        (val, ptr): (Value, Value),
        align: Option<Align>,
        volatile: bool,
        m: &mut Meter,
    ) -> Result<Option<()>, Error> {
        let of = self
            .ty_of(val)
            .and_then(|t| Shape::of(&self.out.parts.types, t));
        let s = of.ok_or_else(|| invariant("a store of no wide integer"))?;
        let (Some(_), Some(words)) = (in_memory(s), self.words(val, s, m)?) else {
            return Ok(None);
        };
        for (k, &val) in words.iter().enumerate() {
            if self.is_undef(val) && !volatile {
                continue;
            }
            let ptr = self.word_at(ptr, k, m)?;
            let kind = InstKind::Store {
                val,
                ptr,
                align: word_align(align, k),
                volatile,
                atomic: None,
            };
            self.out.push_void(kind, m)?;
        }
        Ok(Some(()))
    }
}

/// The work of `count` steps.
fn units(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The words an integer of shape `s` takes in memory, where it takes whole ones.
fn in_memory(s: Shape) -> Option<usize> {
    s.bits
        .is_multiple_of(WORD)
        .then(|| s.words().saturating_mul(s.lanes()))
}

/// The alignment of word `k` of an access of alignment `align`.
fn word_align(align: Option<Align>, k: usize) -> Option<Align> {
    let at = k as u64 * 4;
    match k {
        0 => align,
        _ => Align::from_bytes(align?.bytes().min(1 << at.trailing_zeros())),
    }
}

/// `lanes` as the bits of one value, each lane's after the one before.
fn flat(lanes: &[Vec<Piece>]) -> Vec<Piece> {
    let mut all: Vec<Piece> = Vec::new();
    for lane in lanes {
        let start = all.last().map_or(0, |p| p.at + u64::from(p.bits));
        all.extend(lane.iter().map(|p| Piece {
            at: start + p.at,
            ..*p
        }));
    }
    all
}
