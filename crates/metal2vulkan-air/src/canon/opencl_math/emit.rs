//! [`Machine`] as AIR: each operation is an instruction of the function under construction, over
//! all lanes of a vector at once, without fast-math flags, so no device fuses or reorders it.

use super::words::Machine;
use crate::budget::Meter;
use crate::canon::out::Out;
use crate::canon::rewrite::invariant;
use crate::error::Error;
use crate::ir::{
    BinOp, CastOp, Const, FastMath, FloatPredicate, InstKind, IntPredicate, Type, TypeId, Value,
};
use std::cell::RefCell;

/// The function under construction and what went wrong first. Past an error the values are of no
/// use, and [`Emit::finish`] gives the error.
struct State<'p, 'a> {
    out: Out<'p>,
    m: &'a mut Meter,
    failed: Option<Error>,
}

pub(super) struct Emit<'p, 'a> {
    state: RefCell<State<'p, 'a>>,
    lanes: u32,
}

impl<'p, 'a> Emit<'p, 'a> {
    /// Words of `lanes` lanes, in the block open in `out`.
    pub fn new(out: Out<'p>, m: &'a mut Meter, lanes: u32) -> Emit<'p, 'a> {
        let state = RefCell::new(State {
            out,
            m,
            failed: None,
        });
        Emit { state, lanes }
    }

    /// The function's body so far and the meter, unless an operation failed.
    pub fn finish(self) -> Result<(Out<'p>, &'a mut Meter), Error> {
        let State { out, m, failed } = self.state.into_inner();
        failed.map_or(Ok((out, m)), Err)
    }

    fn with(&self, f: impl FnOnce(&mut Out<'p>, &mut Meter) -> Result<Value, Error>) -> Value {
        let State { out, m, failed } = &mut *self.state.borrow_mut();
        let none = Value::Arg(crate::ir::ArgIdx::new(0));
        if failed.is_some() {
            return none;
        }
        f(out, m).unwrap_or_else(|e| {
            *failed = Some(e);
            none
        })
    }

    /// Lane type `lane` in the words' shape.
    fn shaped(&self, lane: Type, out: &mut Out<'p>, m: &mut Meter) -> Result<TypeId, Error> {
        let elem = out.ty(lane, m)?;
        match self.lanes {
            1 => Ok(elem),
            len => out.ty(Type::Vector { elem, len }, m),
        }
    }

    fn push(&self, lane: Type, kind: InstKind) -> Value {
        self.with(|out, m| {
            let ty = self.shaped(lane, out, m)?;
            out.push(ty, kind, m)
        })
    }

    /// The constant `value` in every lane.
    fn splat(&self, lane: Type, value: Const) -> Value {
        self.with(|out, m| {
            let ty = out.ty(lane.clone(), m)?;
            let one = out.constant(ty, value, m)?;
            let Value::Const(id) = one else {
                return Err(invariant("a constant is not one"));
            };
            if self.lanes == 1 {
                return Ok(one);
            }
            let all = vec![id; self.lanes as usize].into_boxed_slice();
            let ty = self.shaped(lane, out, m)?;
            out.constant(ty, Const::Aggregate(all), m)
        })
    }

    /// Lane `i` of an integer word.
    fn lane(&self, v: Value, i: u32, out: &mut Out<'p>, m: &mut Meter) -> Result<Value, Error> {
        if self.lanes == 1 {
            return Ok(v);
        }
        let ty = out.int_ty(32, m)?;
        let idx = out.k32(i, m)?;
        out.push(ty, InstKind::ExtractElement { vec: v, idx }, m)
    }

    /// A word of `v` in every lane.
    fn spread(&self, v: Value, out: &mut Out<'p>, m: &mut Meter) -> Result<Value, Error> {
        if self.lanes == 1 {
            return Ok(v);
        }
        let ty = self.shaped(Type::Int(32), out, m)?;
        let mut vec = out.constant(ty, Const::Undef, m)?;
        for i in 0..self.lanes {
            let idx = out.k32(i, m)?;
            vec = out.push(ty, InstKind::InsertElement { vec, elt: v, idx }, m)?;
        }
        Ok(vec)
    }
}

impl Machine for Emit<'_, '_> {
    type Word = Value;
    type Flag = Value;

    fn real(&self, v: f32) -> Value {
        self.splat(Type::Float, Const::Float(u64::from(v.to_bits())))
    }

    fn whole(&self, v: u32) -> Value {
        self.splat(Type::Int(32), Const::Int(u64::from(v)))
    }

    fn bin(&self, op: BinOp, a: Value, b: Value) -> Value {
        let lane = match op.is_float() {
            true => Type::Float,
            false => Type::Int(32),
        };
        self.push(lane, InstKind::bin(op, a, b))
    }

    fn convert(&self, op: CastOp, v: Value) -> Value {
        let lane = match op {
            CastOp::UIToFP | CastOp::SIToFP => Type::Float,
            _ => Type::Int(32),
        };
        self.push(lane, InstKind::cast(op, v))
    }

    fn bits(&self, v: Value) -> Value {
        self.push(Type::Int(32), InstKind::cast(CastOp::Bitcast, v))
    }

    fn as_real(&self, v: Value) -> Value {
        self.push(Type::Float, InstKind::cast(CastOp::Bitcast, v))
    }

    fn sqrt(&self, v: Value) -> Value {
        self.with(|out, m| {
            let ty = self.shaped(Type::Float, out, m)?;
            let name = match self.lanes {
                1 => "air.sqrt.f32".to_owned(),
                n => format!("air.sqrt.v{n}f32"),
            };
            out.intrinsic(&name, ty, &[ty], &[v], m)
        })
    }

    fn compare(&self, p: IntPredicate, a: Value, b: Value) -> Value {
        self.push(Type::Int(1), InstKind::icmp(p, a, b))
    }

    fn below(&self, a: Value, b: Value) -> Value {
        let kind = InstKind::FCmp {
            pred: FloatPredicate::Olt,
            fmf: FastMath::NONE,
            a,
            b,
        };
        self.push(Type::Int(1), kind)
    }

    fn logic(&self, op: BinOp, a: Value, b: Value) -> Value {
        self.push(Type::Int(1), InstKind::bin(op, a, b))
    }

    fn pick(&self, c: Value, t: Value, f: Value, real: bool) -> Value {
        let lane = match real {
            true => Type::Float,
            false => Type::Int(32),
        };
        self.push(lane, InstKind::select(c, t, f))
    }

    fn repeat(
        &self,
        times: Value,
        carried: &[Value],
        step: &mut dyn FnMut(Value, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        // One loop runs until the lane with most steps has made them; the others keep their words.
        let most = self.with(|out, m| {
            let mut most = self.lane(times, 0, out, m)?;
            for i in 1..self.lanes {
                let of = self.lane(times, i, out, m)?;
                let over = out.icmp(IntPredicate::Ugt, of, most, m)?;
                let ty = out.int_ty(32, m)?;
                most = out.select(ty, over, of, most, m)?;
            }
            Ok(most)
        });
        let mut open = None;
        let i = self.with(|out, m| {
            let word = self.shaped(Type::Int(32), out, m)?;
            let held: Vec<_> = carried.iter().map(|&v| (word, v)).collect();
            let (ty, zero) = (out.int_ty(32, m)?, out.k32(0, m)?);
            let of = out.open_loop((ty, zero, most), &held, m)?;
            let i = self.spread(of.i, out, m);
            open = Some(of);
            i
        });
        let Some(of) = open else {
            return carried.to_vec();
        };
        let runs = self.compare(IntPredicate::Ult, i, times);
        let held = of.held.clone();
        let next: Vec<Value> = (step(i, &held).into_iter().zip(&held))
            .map(|(next, &held)| self.pick(runs, next, held, false))
            .collect();
        let mut after = carried.to_vec();
        self.with(|out, m| {
            let step = (out.int_ty(32, m)?, out.k32(1, m)?);
            after = out.close_loop(of, step, &next, m)?;
            Ok(i)
        });
        after
    }
}
