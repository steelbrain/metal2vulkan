//! Which offsets of a stack allocation hold the same member of some element of its arrays.
//!
//! An allocation that holds arrays whose elements hold pointers is read here as those arrays'
//! elements, one lain over another: a [`Fold`] says where such an array lies, how long one element
//! is and which arrays lie in the element. The place of an offset is the offset of the same byte in
//! the first element ([`Folds::place`]), so bytes that are one byte in memory have one place, and
//! accesses whose places keep apart keep apart in memory. The reverse does not hold: a member of
//! two elements has one place.
//!
//! What only the run knows of an offset is a [`Sum`]: a constant and, for each of a few steps, how
//! many of it are added. An index that lies in its array adds at most that array's length less one
//! of them; any other adds any number, of either sign. A sum has a place where each step it adds
//! is a whole number of elements of an array it stays in. It speaks of the offset itself, not of the
//! 64-bit word an address computation leaves: a product that wraps keeps no multiple but of a power
//! of two. So an unbounded index counts with its whole step only where the product cannot wrap: an
//! index of 32 bits or fewer, extended or not, or an address the compiler says stays inside its
//! object (`inbounds`). Any other counts with the power of two in its step ([`Term::of`]).

use std::collections::HashMap;

use crate::air::ir::{BinOp, CastOp, InstId, InstKind, IntFlags, Type, TypeId, Value};
use crate::air::Entry;
use crate::budget::Meter;
use crate::error::Error;
use crate::memory::alloca::gcd;

use super::cells::POINTER_BYTES;
use super::{index_stride, low_zeros, map_entry_bytes, Cx, OffsetRange, STRIDE_LOG_CAP};

/// The most steps a sum keeps apart.
const STEPS: usize = 3;

/// Any number of a step, of either sign.
const ANY_NUMBER: u32 = u32::MAX;

/// Every offset a pointer may have: `at`, and of each step up to so many more ([`ANY_NUMBER`]: any
/// number). The steps are distinct, largest first, with zeros after the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Sum {
    at: i64,
    steps: [(u32, u32); STEPS],
}

impl Sum {
    /// No offset at all: a pointer not reached yet, or one whose sum nothing asks for.
    pub(super) const NONE: Sum = Sum {
        at: 0,
        steps: [(0, ANY_NUMBER); STEPS],
    };

    /// Any offset.
    pub(super) const ANY: Sum = Sum {
        at: 0,
        steps: [(1, ANY_NUMBER), (0, 0), (0, 0)],
    };

    /// The one offset `at`.
    pub(super) fn exact(at: i64) -> Sum {
        Sum {
            at,
            steps: [(0, 0); STEPS],
        }
    }

    fn steps(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.steps.iter().copied().take_while(|(s, _)| *s != 0)
    }

    /// The offsets of either sum.
    pub(super) fn join(self, o: Sum) -> Sum {
        if o == Sum::NONE || self == o {
            return self;
        }
        if self == Sum::NONE {
            return o;
        }
        let mut steps = self.steps;
        for (step, most) in o.steps() {
            match steps.iter_mut().find(|(s, _)| *s == step) {
                Some((_, m)) => *m = most.max(*m),
                None => match steps.iter_mut().find(|(s, _)| *s == 0) {
                    Some(free) => *free = (step, most),
                    None => return self.any_of(o),
                },
            }
        }
        steps.sort_unstable_by(|a, b| b.cmp(a));
        // The sum that starts further on is so many of one step past the other's start, which its
        // own steps go on from; a step of any number makes that distance whichever is further.
        let apart = self.at.abs_diff(o.at);
        let makes = |s: u32| s != 0 && apart.is_multiple_of(s.into());
        if apart == 0 || (steps.iter()).any(|(s, most)| makes(*s) && *most == ANY_NUMBER) {
            return Sum { at: self.at, steps };
        }
        let (low, high) = match self.at < o.at {
            true => (self, o),
            false => (o, self),
        };
        let joined = Sum { at: low.at, steps };
        let Some((step, most)) = steps.iter_mut().find(|(s, _)| makes(*s)) else {
            return joined.added(apart, Some(1));
        };
        let own = high.steps().find(|(s, _)| s == step).map_or(0, |(_, m)| m);
        let past = u32::try_from(apart / u64::from(*step)).unwrap_or(ANY_NUMBER);
        *most = own.saturating_add(past).max(*most);
        Sum { at: low.at, steps }
    }

    /// Any number of the greatest step that makes every offset of the two sums.
    fn any_of(self, o: Sum) -> Sum {
        let all = self.steps().chain(o.steps());
        let step = all.fold(self.at.abs_diff(o.at), |g, (s, _)| gcd(g, s.into()));
        Sum::exact(self.at).added(step, None)
    }

    /// The offsets `by` bytes further.
    pub(super) fn moved(self, by: Option<i64>) -> Sum {
        if self == Sum::NONE {
            return self;
        }
        match by.and_then(|by| self.at.checked_add(by)) {
            Some(at) => Sum { at, ..self },
            None => Sum::ANY,
        }
    }

    /// The offsets up to `most` times `step` bytes further, or any number of times.
    pub(super) fn added(self, step: u64, most: Option<u64>) -> Sum {
        if self == Sum::NONE || step == 0 || most == Some(0) {
            return self;
        }
        let Ok(step) = u32::try_from(step) else {
            return Sum::ANY;
        };
        let most = most.and_then(|m| u32::try_from(m).ok());
        let most = most.unwrap_or(ANY_NUMBER);
        let mut steps = self.steps;
        if let Some((_, m)) = steps.iter_mut().find(|(s, _)| *s == step) {
            *m = m.saturating_add(most);
        } else if let Some(free) = steps.iter_mut().find(|(s, _)| *s == 0) {
            *free = (step, most);
        } else {
            let step = steps
                .iter()
                .fold(step, |g, (s, _)| gcd(g.into(), (*s).into()) as u32);
            return Sum::exact(self.at).added(step.into(), None);
        }
        steps.sort_unstable_by(|a, b| b.cmp(a));
        Sum { at: self.at, steps }
    }

    /// The offsets of `range` that are the sum's too, as a range.
    pub(super) fn within(self, range: OffsetRange) -> OffsetRange {
        let most = |past: i64, (step, most): (u32, u32)| {
            let most = (most != ANY_NUMBER).then_some(i64::from(most))?;
            past.checked_add(i64::from(step).checked_mul(most)?)
        };
        if self == Sum::NONE {
            return range;
        }
        let Some(hi) = self.steps().try_fold(self.at, most) else {
            return range;
        };
        match range {
            OffsetRange::Span { lo, hi: top } => OffsetRange::Span {
                lo: lo.max(self.at),
                hi: top.min(hi),
            },
            _ => OffsetRange::Span { lo: self.at, hi },
        }
    }

    /// The offsets with every step added any number of times: what a sum that keeps growing
    /// widens to.
    pub(super) fn widened(self) -> Sum {
        if self == Sum::NONE {
            return self;
        }
        let mut steps = self.steps;
        for (_, most) in steps.iter_mut().filter(|(s, _)| *s != 0) {
            *most = ANY_NUMBER;
        }
        Sum { at: self.at, steps }
    }
}

/// The offsets of a pointer in the allocas it may address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Sums {
    /// The same in each.
    One(Sum),
    /// Each alloca's own, a list of [`SumLists`].
    Each(u32),
}

impl Sums {
    /// Of a pointer that addresses no alloca, or whose offsets nothing asks for.
    pub(super) const NONE: Sums = Sums::One(Sum::NONE);
}

/// Allocas in order, each with the offsets of a pointer in it.
type SumList = Box<[(InstId, Sum)]>;

/// The interned lists of [`Sums::Each`].
#[derive(Clone, Debug, Default)]
pub(super) struct SumLists {
    lists: Vec<SumList>,
    index: HashMap<SumList, u32>,
    /// The ledger bytes they hold.
    bytes: usize,
}

impl SumLists {
    pub(super) fn get(&self, list: u32) -> &[(InstId, Sum)] {
        self.lists.get(list as usize).map_or(&[], |l| &**l)
    }

    /// The offsets in `alloca` of a pointer with the offsets `sums` that may address it.
    pub(super) fn of(&self, sums: Sums, alloca: InstId) -> Sum {
        let list = match sums {
            Sums::One(sum) => return sum,
            Sums::Each(list) => self.get(list),
        };
        let at = list.binary_search_by_key(&alloca, |(a, _)| *a);
        at.ok()
            .and_then(|at| list.get(at))
            .map_or(Sum::ANY, |(_, sum)| *sum)
    }

    /// The offsets `list` gives, as one sum where each alloca has the same.
    pub(super) fn hold(&mut self, list: Vec<(InstId, Sum)>, m: &mut Meter) -> Result<Sums, Error> {
        let Some(&(_, first)) = list.first() else {
            return Ok(Sums::NONE);
        };
        if list.iter().all(|(_, sum)| *sum == first) {
            return Ok(Sums::One(first));
        }
        let list = list.into_boxed_slice();
        if let Some(&at) = self.index.get(&list) {
            return Ok(Sums::Each(at));
        }
        let bytes = std::mem::size_of_val(&*list)
            .saturating_mul(2)
            .saturating_add(std::mem::size_of::<SumList>())
            .saturating_add(map_entry_bytes::<SumList, u32>());
        m.charge(bytes)?;
        self.bytes = self.bytes.saturating_add(bytes);
        let at = u32::try_from(self.lists.len()).map_err(|_| super::invariant("too many sums"))?;
        self.lists.push(list.clone());
        self.index.insert(list, at);
        Ok(Sums::Each(at))
    }

    /// Forget every list.
    pub(super) fn clear(&mut self, m: &mut Meter) {
        m.release(self.bytes);
        self.bytes = 0;
        self.lists.clear();
        self.index.clear();
    }
}

/// The offsets a sum may have at one level of folds: from `at` on, with the steps not yet known to
/// be whole elements.
struct Left {
    at: i64,
    steps: [(u32, u32); STEPS],
}

impl Left {
    /// The bytes past `at` that the steps left may add; `None` for any number of one.
    fn past(&self) -> Option<i64> {
        self.steps.iter().try_fold(0i64, |past, (step, most)| {
            if *step == 0 {
                return Some(past);
            }
            if *most == ANY_NUMBER {
                return None;
            }
            past.checked_add(i64::from(*step).checked_mul(i64::from(*most))?)
        })
    }
}

/// An array of an allocation whose elements hold pointers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Fold {
    /// Where it lies, from the start of what holds it.
    start: i64,
    end: i64,
    /// The size of one element.
    period: i64,
    /// The arrays of each element.
    within: Vec<Fold>,
}

/// The arrays of an allocation whose elements hold pointers (module doc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Folds {
    arrays: Vec<Fold>,
    /// The allocation's size.
    size: i64,
}

/// The most arrays, and the most types on the way to them, that are read of one allocation.
const MOST_ARRAYS: usize = 64;
const MOST_TYPES: usize = 1024;

impl Folds {
    /// The arrays of an allocation of `count` values of type `ty` (`None`: a number only the run
    /// knows); `None` where it has none whose elements hold pointers, or too many, or where a place
    /// of one repeats within a pointer's size ([`least`]). One work unit per type read.
    pub(super) fn of(
        cx: &Cx<'_>,
        ty: TypeId,
        count: Option<i64>,
        m: &mut Meter,
    ) -> Result<Option<Folds>, Error> {
        let mut read = Reader {
            cx,
            arrays: MOST_ARRAYS,
            types: MOST_TYPES,
        };
        let size = cx
            .layouts
            .alloc_size(ty)
            .and_then(|s| i64::try_from(s).ok());
        let arrays = match (size, count) {
            (Some(size), Some(1)) => read.of(ty, 0, m)?.map(|a| (a, size)),
            (Some(size), _) => {
                let end = count.map_or(Some(i64::MAX), |n| size.checked_mul(n));
                let one = read.array(ty, 0, end, m)?;
                one.zip(end).map(|(a, end)| (a.into_iter().collect(), end))
            }
            _ => None,
        };
        let some = arrays.filter(|(a, _): &(Vec<Fold>, i64)| {
            !a.is_empty() && least(a, 0) >= POINTER_BYTES.unsigned_abs()
        });
        Ok(some.map(|(arrays, size)| Folds { arrays, size }))
    }

    /// The place of the `width` bytes at the offsets of `sum`, and how many bytes further they may
    /// start; `None` where some of them have places not known.
    pub(super) fn place(&self, sum: Sum, width: i64) -> Option<(i64, i64)> {
        if sum == Sum::NONE {
            return None;
        }
        let mut left = Left {
            at: sum.at,
            steps: sum.steps,
        };
        let (mut arrays, mut size, mut base) = (&self.arrays, self.size, 0i64);
        // Whether a step was one of elements, so that the element is not known.
        let mut some = false;
        loop {
            let past = left.past();
            let inside = |f: &&Fold| match past {
                Some(past) => {
                    f.start <= left.at && left.at.checked_add(past).is_some_and(|hi| hi < f.end)
                }
                // Any number of a step: past the object only where the program is undefined, so
                // inside an array that is all of it.
                None => f.start == 0 && f.end == size,
            };
            let Some(f) = arrays.iter().find(inside) else {
                let past = past?;
                // The bytes of an unknown element stay in it.
                let end = left.at.checked_add(past)?.checked_add(width)?;
                return (!some || (left.at >= 0 && end <= size))
                    .then(|| Some((base.checked_add(left.at)?, past)))?;
            };
            for (step, most) in &mut left.steps {
                if *step != 0 && i64::from(*step).rem_euclid(f.period) == 0 {
                    (*step, *most) = (0, 0);
                    some = true;
                }
            }
            if !some && past == Some(0) {
                return Some((base.checked_add(left.at)?, 0));
            }
            left.at = left.at.checked_sub(f.start)?.rem_euclid(f.period);
            base = base.checked_add(f.start)?;
            (arrays, size) = (&f.within, f.period);
            some = true;
        }
    }

    /// The place of the byte at offset `x`.
    pub(super) fn byte(&self, x: i64) -> i64 {
        let (mut arrays, mut x, mut base) = (&self.arrays, x, 0i64);
        while let Some(f) = arrays.iter().find(|f| f.start <= x && x < f.end) {
            x = x.saturating_sub(f.start).rem_euclid(f.period);
            base = base.saturating_add(f.start);
            arrays = &f.within;
        }
        base.saturating_add(x)
    }

    /// The places of the bytes `[lo, hi)`, as ranges, into `out`.
    pub(super) fn bytes(&self, lo: i64, hi: i64, out: &mut Vec<(i64, i64)>) {
        places(&self.arrays, 0, (lo, hi), out);
    }

    /// The greatest number of bytes that every two offsets of one place of the array at `x` are a
    /// multiple of apart; 0 for a place no array holds.
    pub(super) fn apart(&self, x: i64) -> i64 {
        let (mut arrays, mut x, mut apart) = (&self.arrays, x, 0);
        while let Some(f) = arrays.iter().find(|f| f.start <= x && x < f.end) {
            apart = gcd(apart, f.period.unsigned_abs());
            x = x.saturating_sub(f.start).rem_euclid(f.period);
            arrays = &f.within;
        }
        i64::try_from(apart).unwrap_or(1)
    }

    /// The ledger bytes the arrays hold.
    pub(super) fn retained_bytes(&self) -> usize {
        fn of(arrays: &[Fold]) -> usize {
            let within = arrays.iter().map(|f| of(&f.within)).sum::<usize>();
            std::mem::size_of_val(arrays).saturating_add(within)
        }
        std::mem::size_of::<Folds>().saturating_add(of(&self.arrays))
    }
}

/// The least [`Folds::apart`] of a place in `arrays`, which lie in elements `outer` bytes apart (0:
/// in none): a copy tries every that many bytes for a slot's pointers
/// ([`super::cells::End::held`]), which are no more tries than pointers it may hold where that is a
/// pointer's size or more. An element that holds a pointer is as long, so only arrays in the
/// elements of others can fall below it.
fn least(arrays: &[Fold], outer: u64) -> u64 {
    let of = |f: &Fold| {
        let apart = gcd(outer, f.period.unsigned_abs());
        apart.min(least(&f.within, apart))
    };
    arrays.iter().map(of).min().unwrap_or(u64::MAX)
}

/// The places of the bytes `[lo, hi)` of what holds `arrays`, `base` bytes in: the bytes between the
/// arrays as they are, those of an array as the bytes of one element, in two ranges where they pass
/// its end and all of it where they are as many.
fn places(arrays: &[Fold], base: i64, (lo, hi): (i64, i64), out: &mut Vec<(i64, i64)>) {
    let at = |x: i64| base.saturating_add(x);
    let mut from = lo;
    for f in arrays {
        let (a, b) = (lo.max(f.start), hi.min(f.end));
        if a >= b {
            continue;
        }
        if from < a {
            out.push((at(from), at(a)));
        }
        from = b;
        let n = b.saturating_sub(a);
        let first = a.saturating_sub(f.start).rem_euclid(f.period);
        let end = first.saturating_add(n);
        if n >= f.period {
            places(&f.within, at(f.start), (0, f.period), out);
        } else if end <= f.period {
            places(&f.within, at(f.start), (first, end), out);
        } else {
            places(&f.within, at(f.start), (first, f.period), out);
            places(
                &f.within,
                at(f.start),
                (0, end.saturating_sub(f.period)),
                out,
            );
        }
    }
    if from < hi {
        out.push((at(from), at(hi)));
    }
}

/// The reading of one allocation's type for its arrays, with what it may still read.
struct Reader<'c, 'a> {
    cx: &'c Cx<'a>,
    arrays: usize,
    types: usize,
}

impl Reader<'_, '_> {
    /// The arrays of a value of type `ty` at `start`, in order; `None` past the bounds.
    fn of(&mut self, ty: TypeId, start: i64, m: &mut Meter) -> Result<Option<Vec<Fold>>, Error> {
        m.tick(1)?;
        let types = self.cx.e.module.types();
        if !types.holds_pointer(ty) {
            return Ok(Some(Vec::new()));
        }
        let Some(left) = self.types.checked_sub(1) else {
            return Ok(None);
        };
        self.types = left;
        Ok(match types.get(ty) {
            Some(Type::Array { elem, len: 1 }) => self.of(*elem, start, m)?,
            Some(Type::Array { elem, .. }) => {
                let size = self.cx.layouts.alloc_size(ty);
                let end = size.and_then(|s| start.checked_add(i64::try_from(s).ok()?));
                (self.array(*elem, start, end, m)?).map(|a| a.into_iter().collect())
            }
            Some(Type::Struct { fields, .. }) => {
                let Some(offsets) = self.cx.layouts.field_offsets(ty) else {
                    return Ok(None);
                };
                let mut out = Vec::new();
                for (field, offset) in fields.iter().zip(offsets) {
                    let at = i64::try_from(*offset).ok();
                    let Some(at) = at.and_then(|o| start.checked_add(o)) else {
                        return Ok(None);
                    };
                    match self.of(*field, at, m)? {
                        Some(more) => out.extend(more),
                        None => return Ok(None),
                    }
                }
                Some(out)
            }
            _ => Some(Vec::new()),
        })
    }

    /// The array of `elem`s at `start` up to `end`, where they hold pointers; `None` where its size
    /// is not known, or past the bounds. Elements of a packed structure, and the pointers in them,
    /// start at any byte.
    fn array(
        &mut self,
        elem: TypeId,
        start: i64,
        end: Option<i64>,
        m: &mut Meter,
    ) -> Result<Option<Option<Fold>>, Error> {
        if !self.cx.e.module.types().holds_pointer(elem) {
            return Ok(Some(None));
        }
        let size = self.cx.layouts.alloc_size(elem);
        let period = size.and_then(|s| i64::try_from(s).ok());
        let (Some(period), Some(end), Some(left)) =
            (period.filter(|s| *s > 0), end, self.arrays.checked_sub(1))
        else {
            return Ok(None);
        };
        self.arrays = left;
        let Some(within) = self.of(elem, 0, m)? else {
            return Ok(None);
        };
        Ok(Some(Some(Fold {
            start,
            end,
            period,
            within,
        })))
    }
}

/// What an unbounded index of a `getelementptr` adds to an offset: `konst`, and any number of
/// `step`.
pub(super) struct Term {
    pub(super) konst: Option<i64>,
    pub(super) step: u64,
}

impl Term {
    /// The term of index `v` over elements of `scale` bytes, in a `getelementptr` that says its
    /// address stays `inside` its object, or does not.
    pub(super) fn of(e: &Entry, v: Value, scale: u64, inside: bool) -> Term {
        let body = e.module.func(e.func).and_then(|f| f.body.as_ref());
        let def = |v: Value| match v {
            Value::Inst(id) => body.and_then(|b| b.insts.get(id)).map(|i| &i.kind),
            _ => None,
        };
        let narrow = |v: Value| {
            let ty = e.module.value_ty(e.func, v);
            let bits = ty.and_then(|t| e.module.types().int_bits(t));
            bits.is_some_and(|b| b <= 32)
        };
        let short = match def(v) {
            Some(InstKind::Cast {
                op: CastOp::ZExt | CastOp::SExt,
                v: from,
            }) => narrow(*from),
            _ => narrow(v),
        };
        if short {
            // It takes a sum or a product of 32 bits apart only where the flags say it cannot wrap.
            let (konst, stride) = index_stride(e, v);
            let scaled = i64::try_from(scale).ok().and_then(|s| konst.checked_mul(s));
            return Term {
                konst: scaled,
                step: scale.checked_mul(stride).unwrap_or(1),
            };
        }
        let times = match def(v) {
            Some(InstKind::BinOp {
                op: BinOp::Mul,
                b,
                flags,
                ..
            }) if flags.contains(IntFlags::NSW) => e.module.int(*b).filter(|k| *k > 0),
            _ => None,
        };
        let times = times.unwrap_or(1 << low_zeros(e, v, 4, STRIDE_LOG_CAP));
        let step = scale.checked_mul(times).unwrap_or(1);
        Term {
            konst: Some(0),
            step: match inside {
                true => step,
                false => 1 << step.trailing_zeros().min(63),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fold(start: i64, count: i64, period: i64, within: Vec<Fold>) -> Fold {
        Fold {
            start,
            end: start + count * period,
            period,
            within,
        }
    }

    /// Four elements of 24 bytes and no more.
    fn whole() -> Folds {
        Folds {
            arrays: vec![fold(0, 4, 24, Vec::new())],
            size: 96,
        }
    }

    /// A count, then four elements of 16 bytes at 8.
    fn listed() -> Folds {
        Folds {
            arrays: vec![fold(8, 4, 16, Vec::new())],
            size: 72,
        }
    }

    /// Two elements of 56 bytes, each a count and three elements of 16 bytes.
    fn nested() -> Folds {
        Folds {
            arrays: vec![fold(0, 2, 56, vec![fold(8, 3, 16, Vec::new())])],
            size: 112,
        }
    }

    /// Elements of 25 bytes behind a word, alone and in elements of 56 bytes.
    #[test]
    fn places_of_packed_elements_lie_a_pointer_s_size_apart_in_one_array_alone() {
        let packed = fold(4, 2, 25, Vec::new());
        assert_eq!(least(std::slice::from_ref(&packed), 0), 25);
        assert_eq!(least(&[packed.clone(), fold(56, 3, 16, Vec::new())], 0), 16);
        assert_eq!(least(&[fold(0, 2, 56, vec![packed])], 0), 1);
        assert_eq!(least(&nested().arrays, 0), 8);
        let one = Folds {
            arrays: vec![fold(4, 2, 25, Vec::new())],
            size: 54,
        };
        let step = Sum::exact(4 + 9).added(25, Some(1));
        assert_eq!(one.place(step, 8), Some((4 + 9, 0)));
        assert_eq!(one.byte(4 + 25 + 9), 4 + 9);
        assert_eq!(one.apart(4 + 9), 25);
    }

    fn bytes(f: &Folds, lo: i64, hi: i64) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        f.bytes(lo, hi, &mut out);
        out
    }

    /// An access covers its width: one over an element's end goes on from the element's start, one
    /// as wide as an element covers all of it, and one that leaves the array covers what lies
    /// beside it.
    #[test]
    fn bytes_go_on_from_an_element_s_start() {
        let f = whole();
        assert_eq!(bytes(&f, 8, 16), [(8, 16)]);
        assert_eq!(bytes(&f, 32, 40), [(8, 16)]);
        assert_eq!(bytes(&f, 20, 28), [(20, 24), (0, 4)]);
        assert_eq!(bytes(&f, 5, 29), [(0, 24)]);
        assert_eq!(bytes(&f, 5, 90), [(0, 24)]);
        assert_eq!(bytes(&f, 90, 104), [(18, 24), (96, 104)]);
        let f = listed();
        assert_eq!(bytes(&f, 0, 8), [(0, 8)]);
        assert_eq!(bytes(&f, 0, 12), [(0, 8), (8, 12)]);
        assert_eq!(bytes(&f, 28, 36), [(12, 20)]);
        let f = nested();
        assert_eq!(bytes(&f, 56, 60), [(0, 4)]);
        assert_eq!(bytes(&f, 80, 92), [(8, 20)]);
        assert_eq!(bytes(&f, 84, 96), [(12, 24)]);
        assert_eq!(bytes(&f, 0, 56), [(0, 8), (8, 24)]);
        for (f, size) in [(whole(), 96), (listed(), 72), (nested(), 112)] {
            for x in 0..size {
                let at = f.byte(x);
                assert_eq!(bytes(&f, x, x + 1), [(at, at + 1)], "{x}");
                assert_eq!(f.byte(at), at, "{x}");
            }
        }
    }

    /// A sum's place is known where every step is a whole number of elements of an array it stays
    /// in, and its bytes stay in the element.
    #[test]
    fn a_sum_has_a_place_where_it_steps_over_whole_elements() {
        let any = |at, step| Sum::exact(at).added(step, None);
        let some = |at, step, most| Sum::exact(at).added(step, Some(most));
        let f = whole();
        assert_eq!(f.place(any(8, 24), 8), Some((8, 0)));
        assert_eq!(f.place(any(-16, 24), 8), Some((8, 0)));
        assert_eq!(f.place(any(80, 48), 8), Some((8, 0)));
        assert_eq!(f.place(any(8, 8), 8), None);
        assert_eq!(f.place(any(16, 24), 12), None, "over the element's end");
        assert_eq!(f.place(Sum::ANY, 1), None);
        assert_eq!(f.place(any(4, 24).added(4, Some(3)), 4), Some((4, 12)));
        // In an array beside other members only an index that stays in the array.
        let f = listed();
        assert_eq!(f.place(some(16, 16, 3), 8), Some((16, 0)));
        assert_eq!(f.place(some(16, 16, 4), 8), Some((16, 64)), "past it");
        assert_eq!(f.place(any(16, 16), 8), None);
        let f = nested();
        assert_eq!(f.place(any(16, 56).added(16, Some(2)), 8), Some((16, 0)));
        assert_eq!(f.place(any(16, 56).added(16, None), 8), None);
        assert_eq!(f.place(any(0, 56), 4), Some((0, 0)));
    }

    /// Either of two sums is every offset of both, and a sum that grows ends in one that does not.
    #[test]
    fn either_sum_holds_the_offsets_of_both() {
        let f = whole();
        let both = Sum::exact(8).join(Sum::exact(56));
        assert_eq!(f.place(both, 8), Some((8, 0)));
        assert_eq!(f.place(Sum::exact(8).join(Sum::exact(16)), 8), Some((8, 8)));
        let mut sum = Sum::exact(0);
        let mut turns = 0;
        loop {
            let next = sum.join(sum.moved(Some(24))).widened();
            if next == sum {
                break;
            }
            sum = next;
            turns += 1;
            assert!(turns < 4);
        }
        assert_eq!(f.place(sum, 4), Some((0, 0)));
        assert_eq!(sum.join(Sum::NONE), sum);
        // One that holds the other already stays as it is, whichever is asked first.
        let held = Sum::exact(0).join(Sum::exact(32)).join(Sum::exact(64));
        for at in [0, 32, 64] {
            assert_eq!(held.join(Sum::exact(at)), held);
            assert_eq!(Sum::exact(at).join(held), held);
        }
        assert_eq!(Sum::NONE.join(sum), sum);
    }
}
