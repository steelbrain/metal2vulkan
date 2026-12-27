//! Functions a large kernel keeps as one body each (`canon::share`): which kernels do, and that the
//! module alone decides.

use super::*;
use crate::canon::share::WHOLE;
use crate::intrinsics::Template;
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

/// Where the memory order of an atomic of [`added`] comes from.
#[derive(Clone, Copy)]
enum Order {
    /// A parameter of the function that adds, constant in its call.
    Parameter,
    /// A parameter of the helper, which hands it on.
    Passed,
    /// The kernel's own thread memory, as Metal's compiler leaves `atomic_fetch_add_explicit` where
    /// it does not optimize.
    Memory,
}

/// A kernel that calls a helper of [`HELPER`] multiplies `calls` times, then adds to the buffer
/// with an atomic whose order comes from `order`; so does the helper where it is handed one.
fn added(calls: u64, order: Order) -> Entry {
    let mut m = ModuleBuilder::new();
    let (void, dev, i32t, i1) = (m.void(), m.ptr(AddrSpace::Device), m.int(32), m.int(1));
    let thread = m.ptr(AddrSpace::Thread);
    let name = "air.atomic.global.add.u.i32";
    let ty = m.fn_ty(i32t, &[dev, i32t, i32t, i32t, i32t, i1]);
    let decl = m.declare(name, ty);
    let template = Template::Air(AirIntrinsic::parse(name).unwrap());
    let atomic = |f: &mut FunctionBuilder<'_>, value: Value, order: Value| {
        let m = f.module();
        let (two, zero, yes) = (
            m.const_int(i32t, 2),
            m.const_int(i32t, 0),
            m.const_int(i1, 1),
        );
        let args = [arg(0), value, order, two, zero, yes];
        call(f, i32t, Callee::Unbound { decl, template }, &args);
    };
    let fty = m.fn_ty(void, &[dev, i32t, i32t]);
    let mut a = m.define("add", fty);
    atomic(&mut a, arg(1), arg(2));
    a.ret(None);
    let add = a.finish();
    let hty = m.fn_ty(void, &[dev, i32t]);
    let mut h = m.define("helper", hty);
    let mut v = load(&mut h, i32t, arg(0));
    for _ in 0..HELPER {
        v = h.bin(BinOp::Mul, v, v);
    }
    match order {
        Order::Passed => {
            call(&mut h, void, Callee::Direct(add), &[arg(0), v, arg(1)]);
        }
        Order::Parameter | Order::Memory => store(&mut h, v, arg(0)),
    }
    h.ret(None);
    let helper = h.finish();
    let kty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", kty);
    let (one, zero) = (f.module().const_int(i32t, 1), f.module().const_int(i32t, 0));
    for _ in 0..calls {
        call(&mut f, void, Callee::Direct(helper), &[arg(0), zero]);
    }
    match order {
        Order::Parameter | Order::Passed => {
            call(&mut f, void, Callee::Direct(add), &[arg(0), one, zero]);
        }
        Order::Memory => {
            let own = f.push(thread, InstKind::alloca(i32t, one, None));
            store(&mut f, zero, own);
            let order = load(&mut f, i32t, own);
            atomic(&mut f, one, order);
        }
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

#[test]
fn an_atomic_whose_order_is_its_functions_or_the_kernels_keeps_no_copies() {
    for order in [Order::Parameter, Order::Memory] {
        let e = added(WHOLE / HELPER + 1, order);
        assert_eq!(counted(&e).0, HELPER);
        assert_eq!(atomics(&e), 1);
    }
}

#[test]
fn a_helper_an_atomics_order_comes_through_is_copied_for_each_call() {
    let calls = WHOLE / HELPER + 1;
    let e = added(calls, Order::Passed);
    assert_eq!(counted(&e).0, calls * HELPER);
    assert_eq!(atomics(&e), calls + 1);
}

/// The atomics of the entry's body, each with its order read in.
fn atomics(e: &Entry) -> u64 {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let atomic = |i: &&Inst| match &i.kind {
        InstKind::Call(call) => matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::Atomic(_),
                ..
            }
        ),
        _ => false,
    };
    body.insts.values().filter(atomic).count() as u64
}
