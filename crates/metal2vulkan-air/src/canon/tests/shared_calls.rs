//! Functions a large kernel keeps as one body each (`canon::share`): which kernels do, and that the
//! module alone decides.

use super::*;
use crate::canon::share::WHOLE;
use crate::ir::Inst;

/// The instructions of the helper of [`called`], its return included.
const HELPER: u64 = 1025;

/// A kernel that calls a helper of [`HELPER`] instructions `calls` times: `calls * (HELPER + 1) + 1`
/// instructions inlined, and two more where it ends in a `barrier`.
fn called(calls: u64, barrier: bool) -> Entry {
    let mut m = ModuleBuilder::new();
    let (void, dev, i32t) = (m.void(), m.ptr(AddrSpace::Device), m.int(32));
    let fty = m.fn_ty(void, &[dev]);
    let mut h = m.define("helper", fty);
    let mut v = load(&mut h, i32t, arg(0));
    for _ in 0..HELPER - 3 {
        v = h.bin(BinOp::Mul, v, v);
    }
    store(&mut h, v, arg(0));
    h.ret(None);
    let helper = h.finish();
    let mut f = m.define("k", fty);
    for _ in 0..calls {
        call(&mut f, void, Callee::Direct(helper), &[arg(0)]);
    }
    if barrier {
        let (two, one) = (f.module().const_int(i32t, 2), f.module().const_int(i32t, 1));
        air_call(&mut f, "air.wg.barrier", void, &[i32t, i32t], &[two, one]);
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let params = vec![buffer(0, 0)];
    let abi = abi(vec![kernel(k, params)], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// The instructions of the entry's body that multiply, and the most ways of any switch.
fn counted(e: &Entry) -> (u64, usize) {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let multiplies = |i: &&Inst| matches!(i.kind, InstKind::BinOp { op: BinOp::Mul, .. });
    let ways = body.insts.values().filter_map(|i| match &i.kind {
        InstKind::Switch { cases, .. } => Some(cases.len()),
        _ => None,
    });
    let multiplies = body.insts.values().filter(multiplies).count() as u64;
    (multiplies, ways.max().unwrap_or(0))
}

#[test]
fn a_kernel_past_the_bound_keeps_one_body_of_its_helper() {
    let most = (WHOLE - 1) / (HELPER + 1);
    assert_eq!(counted(&called(most, false)), (most * (HELPER - 3), 0));
    let (multiplies, ways) = counted(&called(most + 1, false));
    assert_eq!(multiplies, HELPER - 3);
    // A return chooses among its calls in steps.
    assert!((2..=16).contains(&ways), "{ways} ways");
}

#[test]
fn a_kernel_with_a_barrier_keeps_every_copy() {
    let calls = WHOLE / HELPER + 1;
    assert_eq!(counted(&called(calls, true)), (calls * (HELPER - 3), 0));
}

#[test]
fn a_kernel_of_shared_functions_is_made_alike_each_time() {
    let calls = WHOLE / HELPER + 1;
    let made = || body_text(&called(calls, false));
    let first = made();
    assert_eq!(first, made());
    // Beside others too.
    std::thread::scope(|s| {
        let beside: Vec<_> = (0..4).map(|_| s.spawn(made)).collect();
        for other in beside {
            assert!(other.join().unwrap() == first);
        }
    });
}
