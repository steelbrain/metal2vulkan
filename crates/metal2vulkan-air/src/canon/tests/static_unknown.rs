//! Program-scope constants no evaluation gives bytes: the functions that read one are refused, and
//! the others are as they were.

use crate::ir::FloatPredicate;

use super::*;

/// How the initializer of [`module`] makes the constant `s`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Made {
    /// `s = frem(x, 2)`.
    Plainly,
    /// `s = frem(x, 2)`, stored in the branch taken where `frem(x, 2) < 1`.
    InABranch,
}

fn compared(a: Value, b: Value, pred: FloatPredicate) -> InstKind {
    let fmf = FastMath::NONE;
    InstKind::FCmp { pred, fmf, a, b }
}

/// A module whose initializer computes `s` from function constant 0 (`x`, a float) as `made` says,
/// and `n`, 3; the kernel `reads` stores twice `s`, the kernel `beside` stores `n`.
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
    let (two, one) = (
        Value::Const(m.constant(f32t, bits(2.0))),
        Value::Const(m.constant(f32t, bits(1.0))),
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
fn a_kernel_that_reads_an_unknown_constant_is_refused_alone() {
    for how in [Made::Plainly, Made::InABranch] {
        let u = refusal(made(how, "reads", 7.5));
        assert_eq!(u.feature, Feature::StaticInitializer, "{how:?}");
    }
    let e = made(Made::Plainly, "beside", 7.5).unwrap();
    assert_eq!(stored(&e), "store i32 3, %a0, align 4");
    // Where the initializer cannot be followed, everything it stores is unknown.
    let u = refusal(made(Made::InABranch, "beside", 7.5));
    assert_eq!(u.feature, Feature::StaticInitializer);
}
