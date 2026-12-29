//! A counter whose loop compares it at another width than its own.

use std::sync::Arc;

use super::*;
use crate::ir::build::ModuleBuilder;
use crate::ir::{ArgIdx, FastMath};

/// The loop `do { i } while (LIMIT PRED CAST(TESTED))`.
#[derive(Clone, Copy, Debug)]
struct Counter {
    /// The counter's first value.
    first: u64,
    /// What each turn adds to it.
    by: u64,
    /// How the compare reads it: a 16-bit counter extended to 32 bits, or a 32-bit one cut to 16.
    cast: CastOp,
    /// Whether the compare is of the counter before its step.
    before: bool,
    /// The compare, whose left operand is the limit, as Metal's compiler writes it.
    pred: IntPredicate,
    limit: u64,
}

impl Counter {
    /// `for (short i = 0; i < 8; i++)`.
    const EIGHT: Counter = Counter {
        first: 0,
        by: 1,
        cast: CastOp::SExt,
        before: false,
        pred: IntPredicate::Sgt,
        limit: 8,
    };

    /// The most the counter is said to be in the loop.
    fn most(self) -> Option<u64> {
        let mut m = ModuleBuilder::new();
        let (void, i1, short, int) = (m.void(), m.int(1), m.int(16), m.int(32));
        let (own, compared) = match self.cast {
            CastOp::Trunc => (int, short),
            _ => (short, int),
        };
        let (first, by) = (m.const_int(own, self.first), m.const_int(own, self.by));
        let limit = m.const_int(compared, self.limit);
        let fty = m.fn_ty(void, &[]);
        let mut f = m.define("k", fty);
        let (turn, exit) = (f.block(), f.block());
        f.br(turn);
        f.switch_to(turn);
        let incoming = |entries: &[(Value, BlockId)]| InstKind::Phi {
            incoming: entries.into(),
            fmf: FastMath::NONE,
        };
        let way = BlockId::new(0);
        let i = f.push(own, incoming(&[(first, way)]));
        let used = f.bin(BinOp::Xor, i, by);
        let next = f.bin(BinOp::Add, i, by);
        let tested = if self.before { i } else { next };
        let tested = f.push(compared, InstKind::cast(self.cast, tested));
        let more = f.push(i1, InstKind::icmp(self.pred, limit, tested));
        f.cond_br(more, turn, exit);
        f.switch_to(exit);
        f.ret(None);
        let k = f.finish();
        let (Value::Inst(phi), Value::Inst(used)) = (i, used) else {
            unreachable!()
        };
        let body = Arc::make_mut(m.func_mut(k).unwrap().body.as_mut().unwrap());
        body.insts.get_mut(phi).unwrap().kind = incoming(&[(first, way), (next, turn)]);
        let parts = m.finish_parts().unwrap();
        let body = parts.funcs.get(k).unwrap().body.as_ref().unwrap();
        Bounds::new(&parts.types, &parts.consts, body).most(i, used)
    }
}

/// `for (short i = 0; i < 8; i++)` compares the counter as an `int`, so the test names the
/// counter's extension, by its sign or by zeros, and bounds the counter all the same.
#[test]
fn a_counter_is_bounded_by_a_test_of_its_extension() {
    use CastOp::{SExt, ZExt};
    use IntPredicate as P;
    let eight = Counter::EIGHT;
    for cast in [SExt, ZExt] {
        for (pred, before, most) in [
            (P::Sgt, false, 7),
            (P::Sge, false, 8),
            (P::Ugt, false, 7),
            (P::Uge, false, 8),
            (P::Ne, false, 7),
            (P::Sgt, true, 8),
            (P::Ugt, true, 8),
        ] {
            let counter = Counter {
                cast,
                before,
                pred,
                ..eight
            };
            assert_eq!(counter.most(), Some(most), "{counter:?}");
        }
    }
    // As far as 16 bits go without a sign.
    let far = Counter {
        cast: ZExt,
        pred: P::Ugt,
        limit: 0x7fff,
        ..eight
    };
    assert_eq!(far.most(), Some(0x7ffe), "{far:?}");
}

/// A counter that wraps, starts below 0 or steps down past it is a negative number in some turn,
/// and a test of a wider counter's low bits says nothing of the counter: none is bounded.
#[test]
fn a_counter_that_runs_past_its_width_is_not_bounded() {
    use CastOp::{Trunc, ZExt};
    use IntPredicate as P;
    let eight = Counter::EIGHT;
    let (minus_one, minus_five) = (0xffff, 0xfffb);
    for counter in [
        // The counter passes 0x7fff before its test ends the loop, or its test never does.
        Counter {
            limit: 0x8000,
            ..eight
        },
        Counter {
            pred: P::Sge,
            limit: 0x7fff,
            ..eight
        },
        Counter {
            pred: P::Ugt,
            limit: 0xffff_ffff,
            ..eight
        },
        Counter {
            pred: P::Ne,
            limit: 0x8000,
            ..eight
        },
        Counter {
            cast: ZExt,
            pred: P::Ne,
            limit: 0x1_0000,
            ..eight
        },
        Counter {
            by: 0x7000,
            limit: 0x7fff,
            ..eight
        },
        // Below 0 at the start, or from a step down on.
        Counter {
            first: minus_five,
            ..eight
        },
        Counter {
            first: 4,
            by: minus_one,
            ..eight
        },
        Counter {
            first: 4,
            by: minus_one,
            pred: P::Slt,
            limit: minus_five,
            ..eight
        },
        // The counter is wider than what is tested of it.
        Counter {
            cast: Trunc,
            ..eight
        },
        Counter {
            cast: Trunc,
            pred: P::Ugt,
            ..eight
        },
        Counter {
            cast: Trunc,
            pred: P::Ne,
            ..eight
        },
    ] {
        assert_eq!(counter.most(), None, "{counter:?}");
    }
}

/// What the bits of `a | b` and `a ^ b` say beside their sum: a choice between two elements is no
/// third one.
#[test]
fn bits_put_together_are_bounded_by_the_highest_of_either() {
    let most = |op, masks: [u64; 2]| {
        let mut m = ModuleBuilder::new();
        let (void, int) = (m.void(), m.int(32));
        let fty = m.fn_ty(void, &[int, int]);
        let masks = masks.map(|k| m.const_int(int, k));
        let mut f = m.define("k", fty);
        let [a, b] = [(0, masks[0]), (1, masks[1])]
            .map(|(p, k)| f.bin(BinOp::And, Value::Arg(ArgIdx::new(p)), k));
        let of = f.bin(op, a, b);
        let read = f.bin(BinOp::Add, of, of);
        f.ret(None);
        let k = f.finish();
        let Value::Inst(read) = read else {
            unreachable!()
        };
        let parts = m.finish_parts().unwrap();
        let body = parts.funcs.get(k).unwrap().body.as_ref().unwrap();
        Bounds::new(&parts.types, &parts.consts, body).most(of, read)
    };
    for op in [BinOp::Or, BinOp::Xor] {
        assert_eq!(most(op, [1, 1]), Some(1));
        assert_eq!(most(op, [8, 6]), Some(14), "the sum is the lesser");
        assert_eq!(most(op, [5, 4]), Some(7));
        assert_eq!(most(op, [0, 0]), Some(0));
        assert_eq!(most(op, [0x7fff_ffff, 1]), Some(0x7fff_ffff));
    }
    assert_eq!(most(BinOp::Add, [1, 1]), Some(2));
}
