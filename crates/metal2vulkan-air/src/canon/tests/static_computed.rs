//! Program-scope constants no evaluation gives bytes: the functions that read one compute it, or
//! are refused, and the others are as they were.

use crate::ir::FloatPredicate;

use super::*;

/// How the initializer of [`module`] makes the constant `s`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Made {
    /// `s = frem(x, 2)`.
    Plainly,
    /// `s = frem(x, 2)`, stored in the branch taken where `frem(x, 2) < 1`.
    InABranch,
    /// `s = p`, `p` the value a loop leaves that halves `x` until it is below 1.
    ByALoop,
}

fn compared(a: Value, b: Value, pred: FloatPredicate) -> InstKind {
    let fmf = FastMath::NONE;
    InstKind::FCmp { pred, fmf, a, b }
}

/// A module whose initializer computes `s` from function constant 0 (`x`, a float) as `made` says,
/// and `n`, 3; the kernel `reads` stores `s` twice, the kernel `beside` stores `n`.
fn module(made: Made) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let (void, i1, i32t, f32t) = (m.void(), m.int(1), m.int(32), m.float());
    let dev = m.ptr(AddrSpace::Device);
    let x = fc_global(&mut m, "x", f32t);
    let (zero, none) = (
        m.constant(f32t, Const::Float(0)),
        m.constant(i32t, Const::Int(0)),
    );
    let s = m.simple_global("s", f32t, AddrSpace::Constant, Some(zero));
    let n = m.simple_global("n", i32t, AddrSpace::Constant, Some(none));
    let (x_addr, s_addr, n_addr) = (m.global_addr(x), m.global_addr(s), m.global_addr(n));
    let bits = |v: f32| Const::Float(u64::from(v.to_bits()));
    let (two, one, half) = (
        Value::Const(m.constant(f32t, bits(2.0))),
        Value::Const(m.constant(f32t, bits(1.0))),
        Value::Const(m.constant(f32t, bits(0.5))),
    );
    let three = m.const_int(i32t, 3);
    static_init(&mut m, "init", |f| {
        let v = load(f, f32t, x_addr);
        let r = f.bin(BinOp::FRem, v, two);
        match made {
            Made::Plainly => store(f, r, s_addr),
            Made::InABranch => {
                let (then, exit) = (f.block(), f.block());
                let low = f.push(i1, compared(r, one, FloatPredicate::Olt));
                f.cond_br(low, then, exit);
                f.switch_to(then);
                store(f, r, s_addr);
                f.br(exit);
                f.switch_to(exit);
            }
            Made::ByALoop => {
                let (body, exit) = (f.block(), f.block());
                f.br(body);
                f.switch_to(body);
                // The product is the instruction after the PHI.
                let start = BlockId::new(0);
                let Value::Inst(before) = r else {
                    unreachable!("an instruction's value")
                };
                let next = Value::Inst(InstId::new(before.raw() + 3));
                let incoming = Box::new([(v, start), (next, body)]);
                let fmf = FastMath::NONE;
                let p = f.push(f32t, InstKind::Phi { incoming, fmf });
                assert_eq!(f.bin(BinOp::FMul, p, half), next);
                let more = f.push(i1, compared(next, one, FloatPredicate::Oge));
                f.cond_br(more, body, exit);
                f.switch_to(exit);
                store(f, next, s_addr);
            }
        }
        store(f, three, n_addr);
    });
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("reads", fty);
    let (a, b) = (load(&mut f, f32t, s_addr), load(&mut f, f32t, s_addr));
    let sum = f.bin(BinOp::FAdd, a, b);
    store(&mut f, sum, arg(0));
    f.ret(None);
    let reads = f.finish();
    let mut f = m.define("beside", fty);
    let v = load(&mut f, i32t, n_addr);
    store(&mut f, v, arg(0));
    f.ret(None);
    let beside = f.finish();
    let mut entries = vec![
        kernel(reads, vec![buffer(0, 0)]),
        kernel(beside, vec![buffer(0, 0)]),
    ];
    for (entry, name) in entries.iter_mut().zip(["reads", "beside"]) {
        entry.name = DiagName::new(name);
    }
    (m.finish().unwrap(), abi(entries, vec![fc_decl(0, x, f32t)]))
}

/// The specialization of kernel `entry` of [`module`] for `x`.
fn made(how: Made, entry: &str, x: f32) -> Result<Entry, Error> {
    let (module, abi) = module(how);
    let value = ConstValue {
        ty: DataType::Float,
        bytes: x.to_le_bytes().into(),
    };
    let mut req = request(&[(0, value)]);
    req.entry = entry.into();
    specialize(module, &abi, &req, &mut meter())
}

#[test]
fn a_kernel_computes_once_the_constant_it_reads() {
    let text = body_text(&made(Made::Plainly, "reads", 7.5).unwrap());
    assert_eq!(text.matches("frem").count(), 1, "{text}");
    assert!(!text.contains("load") && !text.contains("@s"), "{text}");
    // The loop's branches turn on constants, so it is followed no further than its second pass
    // through a block; the kernel runs it.
    let text = body_text(&made(Made::ByALoop, "reads", 7.5).unwrap());
    assert!(text.contains("fmul") && !text.contains("@s"), "{text}");
}

#[test]
fn a_kernel_that_reads_no_such_constant_is_as_it_was() {
    let e = made(Made::Plainly, "beside", 7.5).unwrap();
    assert_eq!(stored(&e), "store i32 3, %a0, align 4");
    // Where the initializer cannot be followed, what it stores is unknown, and what `n` is computed
    // with is no more than its value.
    for how in [Made::InABranch, Made::ByALoop] {
        let text = body_text(&made(how, "beside", 7.5).unwrap());
        assert!(text.contains("store i32 3, %a0"), "{how:?}: {text}");
        assert!(!text.contains("frem") && !text.contains("fmul"), "{text}");
    }
}

#[test]
fn a_constant_stored_in_a_branch_refuses_its_reader_alone() {
    let u = refusal(made(Made::InABranch, "reads", 7.5));
    assert_eq!(u.feature, Feature::StaticInitializer);
}
