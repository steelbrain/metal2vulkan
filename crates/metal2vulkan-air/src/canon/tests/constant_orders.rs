//! Comparisons of two objects' addresses, and the choices made by them, that are constant
//! expressions (`canon::addresses`): each is an instruction of the entry.

use super::*;
use crate::error::ConstantRecord;

/// Where [`ordered`]'s kernel reads the choice `a < b ? a : b`, and the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reads {
    /// The entry loads through the choice.
    Entry,
    /// A function the entry calls does.
    Called,
    /// The comparison enters a PHI, and the choice nothing.
    Phi,
    /// A program-scope constant the entry loads holds the comparison.
    Constant,
}

/// `kernel k(device int* out, int w)` over two threadgroup arrays, specialized.
fn ordered(reads: Reads) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i1, i32t) = (m.int(1), m.int(32));
    let (tg, dev) = (m.ptr(AddrSpace::Threadgroup), m.ptr(AddrSpace::Device));
    let row = m.array(i32t, 4);
    let place = |m: &mut ModuleBuilder, name| {
        let object = m.simple_global(name, row, AddrSpace::Threadgroup, None);
        match m.global_addr(object) {
            Value::Const(c) => c,
            other => panic!("{other:?}"),
        }
    };
    let (a, b) = (place(&mut m, "a"), place(&mut m, "b"));
    let below = m.constant(
        i1,
        Const::Expr(ConstExpr::Compare {
            pred: IntPredicate::Ult,
            ops: [a, b],
        }),
    );
    let first = Const::Expr(ConstExpr::Select { ops: [below, a, b] });
    let first = Value::Const(m.constant(tg, first));
    let zero = m.const_int(i32t, 0);
    let fty = m.fn_ty(void, &[dev, i32t]);
    let hty = m.fn_ty(i32t, &[]);
    let helper = (reads == Reads::Called).then(|| {
        let mut f = m.define("first", hty);
        let v = load(&mut f, i32t, first);
        f.ret(Some(v));
        f.finish()
    });
    let kept = (reads == Reads::Constant)
        .then(|| m.simple_global("kept", i1, AddrSpace::Constant, Some(below)));
    let kept = kept.map(|g| m.global_addr(g));
    let mut f = m.define("k", fty);
    let v = match reads {
        Reads::Entry => load(&mut f, i32t, first),
        Reads::Called => call(
            &mut f,
            i32t,
            Callee::Direct(helper.expect("the function")),
            &[],
        ),
        Reads::Phi => {
            let (other, met) = (f.block(), f.block());
            let entry = BlockId::new(0);
            let taken = f.push(i1, InstKind::icmp(IntPredicate::Eq, arg(1), zero));
            f.cond_br(taken, met, other);
            f.switch_to(other);
            f.br(met);
            f.switch_to(met);
            let p = InstKind::Phi {
                incoming: vec![(Value::Const(below), entry), (taken, other)].into(),
                fmf: FastMath::default(),
            };
            let p = f.push(i1, p);
            f.push(i32t, InstKind::cast(CastOp::ZExt, p))
        }
        Reads::Constant => {
            let v = load(&mut f, i1, kept.expect("the constant"));
            f.push(i32t, InstKind::cast(CastOp::ZExt, v))
        }
    };
    store(&mut f, v, arg(0));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let word = binding(
        1,
        ParamRole::Builtin(crate::abi::Builtin::ThreadPositionInGrid),
    );
    let abi = abi(vec![kernel(k, vec![buffer(0, 0), word])], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter())
}

#[test]
fn an_order_the_module_does_not_know_is_an_instruction() {
    for (reads, chosen) in [(Reads::Entry, 1), (Reads::Called, 1), (Reads::Phi, 0)] {
        let entry = ordered(reads).unwrap_or_else(|e| panic!("{reads:?}: {e}"));
        let text = body_text(&entry);
        let compares = text.matches(" = icmp ult ptr addrspace(3) @").count();
        assert_eq!(compares, 1, "{reads:?}: {text}");
        let choices = text.matches(" = select ").count();
        assert_eq!(choices, chosen, "{reads:?}: {text}");
        assert_eq!(entry.module.consts().unmodeled(), None, "{reads:?}: {text}");
    }
}

/// One a constant of the program holds has no instruction to be.
#[test]
fn an_order_a_constant_holds_is_refused() {
    let u = refusal(ordered(Reads::Constant));
    let record = ConstantRecord::Compare;
    assert_eq!(u.feature, Feature::Constant { record });
}
