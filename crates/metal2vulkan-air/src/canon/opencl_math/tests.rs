//! The arithmetic of [`super::functions`] held to OpenCL C's bounds: the functions run here, on
//! the host's `float`s, and against `metal2vulkan_devtools::opencl_maths`' reference.

use super::answer;
use super::words::Machine;
use crate::intrinsics::{AirIntrinsic, OpenClMathFn as F};
use crate::ir::{BinOp, CastOp, IntPredicate};
use metal2vulkan_devtools::opencl_maths::{bounded, operands, remquo, ulps, words, BOUNDS};
use std::cell::RefCell;

/// The host, a word at a time. `off` moves each quotient and root by that many units in the last
/// place, and `flush` makes each denormal operand and result a zero, as a device may answer them.
struct Host {
    off: i32,
    flush: bool,
}

impl Host {
    fn moved(&self, v: f32) -> u32 {
        match v.is_normal() {
            true => v.to_bits().wrapping_add_signed(self.off),
            false => v.to_bits(),
        }
    }

    /// `bits`, or its zero where it is a denormal's and those are flushed.
    fn flushed(&self, bits: u32) -> u32 {
        match self.flush && f32::from_bits(bits).is_subnormal() {
            true => bits & 0x8000_0000,
            false => bits,
        }
    }
}

impl Machine for Host {
    type Word = u32;
    type Flag = bool;

    fn real(&self, v: f32) -> u32 {
        v.to_bits()
    }
    fn whole(&self, v: u32) -> u32 {
        v
    }
    fn bin(&self, op: BinOp, a: u32, b: u32) -> u32 {
        let value = |v: u32| f32::from_bits(self.flushed(v));
        match op {
            BinOp::FAdd => self.flushed((value(a) + value(b)).to_bits()),
            BinOp::FSub => self.flushed((value(a) - value(b)).to_bits()),
            BinOp::FMul => self.flushed((value(a) * value(b)).to_bits()),
            BinOp::FDiv => self.flushed(self.moved(value(a) / value(b))),
            BinOp::Add => a.wrapping_add(b),
            BinOp::Sub => a.wrapping_sub(b),
            BinOp::Mul => a.wrapping_mul(b),
            BinOp::UDiv => a.checked_div(b).expect("a division by zero"),
            BinOp::And => a & b,
            BinOp::Or => a | b,
            BinOp::Xor => a ^ b,
            BinOp::Shl => a.checked_shl(b).expect("a shift past the word"),
            BinOp::LShr => a.checked_shr(b).expect("a shift past the word"),
            _ => panic!("no operation of these functions: {op:?}"),
        }
    }
    fn convert(&self, op: CastOp, v: u32) -> u32 {
        match op {
            CastOp::FPToUI => f32::from_bits(v) as u32,
            CastOp::UIToFP => (v as f32).to_bits(),
            CastOp::SIToFP => (v.cast_signed() as f32).to_bits(),
            _ => panic!("no conversion of these functions: {op:?}"),
        }
    }
    fn bits(&self, v: u32) -> u32 {
        v
    }
    fn as_real(&self, v: u32) -> u32 {
        v
    }
    fn sqrt(&self, v: u32) -> u32 {
        self.moved(f32::from_bits(self.flushed(v)).sqrt())
    }
    fn compare(&self, p: IntPredicate, a: u32, b: u32) -> bool {
        match p {
            IntPredicate::Eq => a == b,
            IntPredicate::Ugt => a > b,
            IntPredicate::Ult => a < b,
            IntPredicate::Slt => a.cast_signed() < b.cast_signed(),
            _ => panic!("no comparison of these functions: {p:?}"),
        }
    }
    fn below(&self, a: u32, b: u32) -> bool {
        f32::from_bits(self.flushed(a)) < f32::from_bits(self.flushed(b))
    }
    fn logic(&self, op: BinOp, a: bool, b: bool) -> bool {
        match op {
            BinOp::And => a && b,
            BinOp::Or => a || b,
            _ => a != b,
        }
    }
    fn pick(&self, c: bool, t: u32, f: u32, _: bool) -> u32 {
        if c {
            t
        } else {
            f
        }
    }
    fn repeat(
        &self,
        times: u32,
        carried: &[u32],
        step: &mut dyn FnMut(u32, &[u32]) -> Vec<u32>,
    ) -> Vec<u32> {
        assert!(times <= 64, "{times} steps");
        (0..times).fold(carried.to_vec(), |held, i| step(i, &held))
    }
}

/// The value of `f` for `x` and `y`'s bits, on `host`.
fn run(host: &Host, f: F, x: f32, y: u32) -> f32 {
    f32::from_bits(answer(host, f, x.to_bits(), Some(y)).0)
}

/// The host as it is.
const PLAIN: Host = Host {
    off: 0,
    flush: false,
};

/// The function OpenCL C names `stem`.
fn named(stem: &str) -> F {
    match AirIntrinsic::parse(&format!("air.{stem}.f32")) {
        Some(AirIntrinsic::OpenClMath(math)) => math.f,
        other => panic!("{stem}: {other:?}"),
    }
}

#[test]
fn each_function_is_within_its_bound() {
    let mut past = Vec::new();
    for (stem, bound) in BOUNDS {
        let f = named(stem);
        let mut worst = (0.0, String::new());
        let mut ran = 0;
        for (off, flush) in [(0, false), (2, true), (-2, true)] {
            let mut next = words();
            for _ in 0..200_000 {
                let (x, y, n) = operands(stem, &mut next);
                let Some(want) = bounded(stem, x, y, n) else {
                    continue;
                };
                ran += 1;
                let second = match f {
                    F::Pown | F::Rootn => n.cast_unsigned(),
                    _ => y.to_bits(),
                };
                let got = run(&Host { off, flush }, f, x, second);
                let far = ulps(got, want);
                if far > worst.0 {
                    let given = format!("off {off}: {stem}({x:e}, {y:e} or {n})");
                    worst = (far, format!("{given} = {got:e}, want {want:e}"));
                }
            }
        }
        println!(
            "{stem}: at most {:.2} of {bound} in {ran}, {}",
            worst.0, worst.1
        );
        if worst.0 > bound || ran < 60_000 {
            past.push(stem);
        }
    }
    assert!(past.is_empty(), "past their bounds: {past:?}");
}

#[test]
fn a_remainder_is_exact() {
    let mut next = words();
    let mut ran = 0;
    for _ in 0..400_000 {
        let (x, y, _) = operands("remquo", &mut next);
        let Some((want, low)) = remquo(x, y) else {
            continue;
        };
        ran += 1;
        let (value, stored) = answer(&PLAIN, F::Remquo, x.to_bits(), Some(y.to_bits()));
        assert_eq!(value, want.to_bits(), "remquo({x:e}, {y:e})");
        assert_eq!(stored, Some(low.cast_unsigned()), "remquo({x:e}, {y:e})");
    }
    assert!(ran > 100_000, "{ran}");
}

#[test]
fn each_function_answers_its_edges() {
    use F::*;
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let one = |f, x: f32| run(&PLAIN, f, x, 0);
    let same = |got: f32, want: f32, what: &str| {
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{what}: {got:e}, want {want:e}"
        );
    };
    for (f, cases) in [
        (
            Acospi,
            vec![(1.0, 0.0), (-1.0, 1.0), (0.0, 0.5), (1.5, nan), (nan, nan)],
        ),
        (
            Asinpi,
            vec![
                (1.0, 0.5),
                (-1.0, -0.5),
                (-0.0, -0.0),
                (-2.0, nan),
                (inf, nan),
            ],
        ),
        (
            Atanpi,
            vec![
                (inf, 0.5),
                (-inf, -0.5),
                (1.0, 0.25),
                (-0.0, -0.0),
                (nan, nan),
            ],
        ),
        (
            Cbrt,
            vec![
                (-0.0, -0.0),
                (inf, inf),
                (-inf, -inf),
                (27.0, 3.0),
                (-8.0, -2.0),
                (nan, nan),
            ],
        ),
        (
            Erf,
            vec![(inf, 1.0), (-inf, -1.0), (-0.0, -0.0), (nan, nan)],
        ),
        (Erfc, vec![(inf, 0.0), (-inf, 2.0), (0.0, 1.0), (nan, nan)]),
        (
            Expm1,
            vec![
                (inf, inf),
                (-inf, -1.0),
                (-0.0, -0.0),
                (100.0, inf),
                (nan, nan),
            ],
        ),
        (
            Lgamma,
            vec![
                (1.0, 0.0),
                (2.0, 0.0),
                (0.0, inf),
                (-0.0, inf),
                (-3.0, inf),
                (inf, inf),
                (-inf, inf),
                (nan, nan),
            ],
        ),
        (
            Log1p,
            vec![
                (-1.0, -inf),
                (-2.0, nan),
                (inf, inf),
                (-0.0, -0.0),
                (-inf, nan),
                (nan, nan),
            ],
        ),
        (
            Logb,
            vec![
                (0.0, -inf),
                (-0.0, -inf),
                (-inf, inf),
                (1.0, 0.0),
                (1e-45, -149.0),
                (nan, nan),
            ],
        ),
        (
            Tgamma,
            vec![
                (0.0, inf),
                (-0.0, -inf),
                (-1.0, nan),
                (5.0, 24.0),
                (36.0, inf),
                (inf, inf),
                (-inf, nan),
                (nan, nan),
            ],
        ),
    ] {
        for (x, want) in cases {
            same(one(f, x), want, &format!("{f:?}({x:e})"));
        }
    }
    for (x, y, want) in [
        (0.0, -0.0, 1.0),
        (-0.0, 0.0, -0.0),
        (inf, inf, 0.25),
        (-inf, -inf, -0.75),
        (1.0, 0.0, 0.5),
        (0.0, nan, nan),
    ] {
        same(
            run(&PLAIN, Atan2pi, x, f32::to_bits(y)),
            want,
            &format!("atan2pi({x:e}, {y:e})"),
        );
    }
    for (x, y, want) in [
        (inf, nan, inf),
        (nan, -inf, inf),
        (3.0, 4.0, 5.0),
        (3e38, 0.0, 3e38),
        (nan, 1.0, nan),
    ] {
        same(
            run(&PLAIN, Hypot, x, f32::to_bits(y)),
            want,
            &format!("hypot({x:e}, {y:e})"),
        );
    }
    for (x, n, want) in [
        (nan, 0, 1.0),
        (-0.0, 3, -0.0),
        (-0.0, 2, 0.0),
        (-0.0, -3, -inf),
        (0.0, -2, inf),
        (-inf, 3, -inf),
        (-inf, -3, -0.0),
        (-2.0, 3, -8.0),
        (2.0, -1, 0.5),
    ] {
        same(
            run(&PLAIN, Pown, x, i32::cast_unsigned(n)),
            want,
            &format!("pown({x:e}, {n})"),
        );
    }
    for (x, n, want) in [
        (8.0, 0, nan),
        (-8.0, 2, nan),
        (-8.0, 3, -2.0),
        (-0.0, 3, -0.0),
        (-0.0, 2, 0.0),
        (-0.0, -3, -inf),
        (0.0, -2, inf),
        (inf, 3, inf),
        (inf, -3, 0.0),
        (nan, 1, nan),
    ] {
        same(
            run(&PLAIN, Rootn, x, i32::cast_unsigned(n)),
            want,
            &format!("rootn({x:e}, {n})"),
        );
    }
    for (x, y, want) in [
        (5.0, inf, 5.0),
        (inf, 1.0, nan),
        (1.0, 0.0, nan),
        (-0.0, 1.0, -0.0),
        (1.0, nan, nan),
        (3.0, 2.0, -1.0),
        (5.0, 2.0, 1.0),
    ] {
        same(
            run(&PLAIN, Remainder, x, f32::to_bits(y)),
            want,
            &format!("remainder({x:e}, {y:e})"),
        );
    }
}

/// An operation of a function, its operands by their number.
#[derive(Clone, Copy, PartialEq)]
enum Node {
    Real(u32),
    Sum(usize, usize),
    Difference(usize, usize),
    Pick(usize, usize),
    Bits(usize),
    Other,
}

/// Records each operation of a function, and each subtraction of a difference `u - c` whose `u` is
/// a sum with `c`.
#[derive(Default)]
struct Written {
    nodes: RefCell<Vec<Node>>,
    subtracted: RefCell<Vec<usize>>,
}

impl Written {
    fn add(&self, node: Node) -> usize {
        let mut nodes = self.nodes.borrow_mut();
        nodes.push(node);
        nodes.len() - 1
    }

    /// `v`, or what it is picked from.
    fn all(&self, v: usize) -> Vec<Node> {
        let node = self.nodes.borrow()[v];
        match node {
            Node::Pick(t, f) => [self.all(t), self.all(f)].concat(),
            _ => vec![node],
        }
    }

    /// Whether one of what `v` is or is picked from is a difference `u - c`, `u` a sum with `c`.
    fn gives_back(&self, v: usize) -> bool {
        let same = |a: usize, b: usize| {
            let nodes = self.nodes.borrow();
            a == b || matches!((nodes[a], nodes[b]), (Node::Real(a), Node::Real(b)) if a == b)
        };
        self.all(v).into_iter().any(|of| match of {
            Node::Difference(u, c) => (self.all(u).into_iter())
                .any(|u| matches!(u, Node::Sum(a, b) if same(a, c) || same(b, c))),
            _ => false,
        })
    }
}

impl Machine for Written {
    type Word = usize;
    type Flag = ();

    fn real(&self, v: f32) -> usize {
        self.add(Node::Real(v.to_bits()))
    }
    fn whole(&self, _: u32) -> usize {
        self.add(Node::Other)
    }
    fn bin(&self, op: BinOp, a: usize, b: usize) -> usize {
        let node = match op {
            BinOp::FAdd => Node::Sum(a, b),
            BinOp::FSub => Node::Difference(a, b),
            _ => Node::Other,
        };
        let v = self.add(node);
        if op == BinOp::FSub && self.gives_back(b) {
            self.subtracted.borrow_mut().push(v);
        }
        v
    }
    fn convert(&self, _: CastOp, _: usize) -> usize {
        self.add(Node::Other)
    }
    fn bits(&self, v: usize) -> usize {
        self.add(Node::Bits(v))
    }
    fn as_real(&self, v: usize) -> usize {
        match self.nodes.borrow()[v] {
            Node::Bits(of) => of,
            _ => v,
        }
    }
    fn sqrt(&self, _: usize) -> usize {
        self.add(Node::Other)
    }
    fn compare(&self, _: IntPredicate, _: usize, _: usize) {}
    fn below(&self, _: usize, _: usize) {}
    fn logic(&self, _: BinOp, (): (), (): ()) {}
    fn pick(&self, (): (), t: usize, f: usize, _: bool) -> usize {
        self.add(Node::Pick(t, f))
    }
    fn repeat(
        &self,
        _: usize,
        carried: &[usize],
        step: &mut dyn FnMut(usize, &[usize]) -> Vec<usize>,
    ) -> Vec<usize> {
        step(self.add(Node::Other), carried)
    }
}

/// No function subtracts `u - c` where `u` is a sum with `c`: KosmicKrisp answers 0 for
/// `a - ((a + c) - c)` ([`super::functions`]' docs).
#[test]
fn no_function_subtracts_what_a_sum_gives_back() {
    let mut found = Vec::new();
    for stem in BOUNDS
        .map(|(stem, _)| stem)
        .into_iter()
        .chain(["lgamma_r", "remquo"])
    {
        let on = Written::default();
        let (x, y) = (on.add(Node::Other), on.add(Node::Other));
        answer(&on, named(stem), x, Some(y));
        if !on.subtracted.borrow().is_empty() {
            found.push((stem, on.subtracted.borrow().len()));
        }
    }
    assert!(found.is_empty(), "{found:?}");
}
