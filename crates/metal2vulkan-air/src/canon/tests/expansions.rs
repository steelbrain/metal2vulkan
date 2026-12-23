//! `rewrite::expand`: an instruction replaced, in its place, by several, a constant or nothing.

use super::*;
use crate::canon::rewrite::{expand, Becomes, Renamed};
use crate::ir::{Block, ConstId, Inst, IntFlags};

/// `br b1`; `b1: %1 = phi i32 [%a0, b0], [%3, b1]; %2 = mul %1, %1; %3 = add %2, %1; br b1`.
fn looped(i32t: TypeId, void: TypeId, m: &mut Meter) -> Body {
    let v = |i| Value::Inst(InstId::new(i));
    let bin = |op, a, b| InstKind::BinOp {
        op,
        flags: IntFlags::NONE,
        fmf: FastMath::NONE,
        a,
        b,
    };
    let (enter, again) = (BlockId::new(0), BlockId::new(1));
    let br = InstKind::Br {
        dest: again,
        hints: None,
    };
    let phi = InstKind::Phi {
        incoming: Box::new([(arg(0), enter), (v(3), again)]),
        fmf: FastMath::NONE,
    };
    let mut body = Body::default();
    for (ty, kind) in [
        (void, br.clone()),
        (i32t, phi),
        (i32t, bin(BinOp::Mul, v(1), v(1))),
        (i32t, bin(BinOp::Add, v(2), v(1))),
        (void, br),
    ] {
        body.push_inst(Inst { ty, kind }, m).unwrap();
    }
    for (start, end) in [(0, 1), (1, 5)] {
        let block = Block {
            start: InstId::new(start),
            end: InstId::new(end),
            name: None,
        };
        body.blocks.push(block, m).unwrap();
    }
    body
}

/// The loop with its product, `%2`, replaced by three sums said to be `said`, and its sum, `%3`, by
/// `sum`; `None` keeps it.
fn expanded(said: u64, sum: Option<Becomes>) -> Result<Body, Error> {
    let mut m = meter();
    let mut types = ModuleBuilder::new();
    let (i32t, void) = (types.int(32), types.void());
    let body = looped(i32t, void, &mut m);
    let (product, total) = (InstId::new(2), InstId::new(3));
    let sums = |out: &mut Body, inst: &Inst, renamed: &Renamed, m: &mut Meter| {
        let InstKind::BinOp { a, .. } = inst.kind else {
            panic!("the product");
        };
        let mut x = renamed.value(a)?;
        for _ in 0..3 {
            let kind = InstKind::BinOp {
                op: BinOp::Add,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a: x,
                b: x,
            };
            x = Value::Inst(out.push_inst(Inst { ty: inst.ty, kind }, m)?);
        }
        Ok(true)
    };
    let ledger = m.ledger();
    let out = expand(
        &body,
        &mut (),
        |_, i, _, _| {
            Ok(match i {
                _ if i == product => Becomes::Insts(said),
                _ if i == total => sum.unwrap_or(Becomes::Itself),
                _ => Becomes::Itself,
            })
        },
        |_, out, (i, inst), renamed, m| match i {
            _ if i == product => sums(out, inst, renamed, m),
            _ => Ok(i == total && sum.is_some()),
        },
        &mut m,
    )?;
    assert_eq!(m.ledger(), ledger + out.footprint() as u64);
    Ok(out)
}

/// The values the loop's PHI takes.
fn incoming(body: &Body) -> Vec<Value> {
    match &body.insts.get(InstId::new(1)).expect("a PHI").kind {
        InstKind::Phi { incoming, .. } => incoming.iter().map(|(v, _)| *v).collect(),
        k => panic!("{k:?}"),
    }
}

#[test]
fn an_instruction_becomes_several_and_its_uses_read_the_last() {
    let out = expanded(3, None).unwrap();
    let v = |i| Value::Inst(InstId::new(i));
    assert_eq!(out.insts.len(), 7);
    // The PHI reads the sum, which stands after it.
    assert_eq!(incoming(&out), [arg(0), v(5)]);
    let InstKind::BinOp { a, b, .. } = &out.insts.get(InstId::new(5)).unwrap().kind else {
        panic!("the sum");
    };
    assert_eq!((*a, *b), (v(4), v(1)));
    let last = out.blocks.get(BlockId::new(1)).unwrap();
    assert_eq!((last.start, last.end), (InstId::new(1), InstId::new(7)));
}

#[test]
fn an_instruction_becomes_a_constant_or_nothing() {
    let nine = Value::Const(ConstId::new(9));
    let out = expanded(3, Some(Becomes::Constant(nine))).unwrap();
    assert_eq!(out.insts.len(), 6);
    assert_eq!(incoming(&out), [arg(0), nine]);
    // The PHI still reads what became nothing.
    assert!(expanded(3, Some(Becomes::Nothing)).is_err());
}

#[test]
fn a_replacement_of_another_length_than_was_said_is_refused() {
    for said in [0, 2, 4] {
        assert!(expanded(said, None).is_err(), "{said}");
    }
}
