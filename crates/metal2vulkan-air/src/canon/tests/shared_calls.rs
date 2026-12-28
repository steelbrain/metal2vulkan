//! Functions a large kernel keeps as one body each (`canon::share`): which kernels do, and that the
//! module alone decides.

use super::*;
use crate::canon::share::WHOLE;
use crate::intrinsics::Template;
use crate::ir::Inst;

/// The instructions of the helper of [`called`], its return included.
const HELPER: u64 = 1025;

/// Functions that each call the one before them twice, so that a kernel that calls the last passes
/// [`WHOLE`].
const LEVELS: u32 = WHOLE.ilog2();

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
fn a_kernel_with_a_barrier_after_its_calls_keeps_one_body_too() {
    let calls = WHOLE / HELPER + 1;
    assert_eq!(counted(&called(calls, true)).0, HELPER - 3);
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

/// What follows the call of a function that never returns is left out of the bodies kept: a call
/// there would be one more way into them, in each of its copies again, and a PHI after it names a
/// block no run reaches.
#[test]
fn a_shared_function_that_may_never_return_is_kept_without_what_follows() {
    let mut m = ModuleBuilder::new();
    let (void, dev, i32t, i1) = (m.void(), m.ptr(AddrSpace::Device), m.int(32), m.int(1));
    let nty = m.fn_ty(void, &[dev]);
    let mut n = m.define("never", nty);
    let turn = n.block();
    n.br(turn);
    n.switch_to(turn);
    let one = n.module().const_int(i32t, 1);
    store(&mut n, one, arg(0));
    n.br(turn);
    let never = n.finish();
    let fty = m.fn_ty(i32t, &[dev, i32t]);
    let mut l = m.define("leaf", fty);
    let v = l.bin(BinOp::Mul, arg(1), arg(1));
    store(&mut l, v, arg(0));
    l.ret(Some(v));
    let mut below = l.finish();
    // Each calls the one below it twice, and once more after a call that never returns.
    for _ in 0..LEVELS {
        let mut f = m.define("level", fty);
        let (stops, join) = (f.block(), f.block());
        let calls =
            |f: &mut FunctionBuilder<'_>, v| call(f, i32t, Callee::Direct(below), &[arg(0), v]);
        let zero = f.module().const_int(i32t, 0);
        let first = calls(&mut f, arg(1));
        let c = f.push(i1, InstKind::icmp(IntPredicate::Eq, first, zero));
        f.cond_br(c, stops, join);
        f.switch_to(stops);
        call(&mut f, void, Callee::Direct(never), &[arg(0)]);
        let again = calls(&mut f, first);
        f.br(join);
        f.switch_to(join);
        let incoming = Box::new([(first, BlockId::new(0)), (again, stops)]);
        let fmf = FastMath::NONE;
        let v = f.push(i32t, InstKind::Phi { incoming, fmf });
        let second = calls(&mut f, v);
        let v = f.bin(BinOp::Xor, v, second);
        f.ret(Some(v));
        below = f.finish();
    }
    let kty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", kty);
    let v = load(&mut f, i32t, arg(0));
    let v = call(&mut f, i32t, Callee::Direct(below), &[arg(0), v]);
    store(&mut f, v, arg(0));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], Vec::new());
    let e = specialize(module, &abi, &request(&[]), &mut meter()).unwrap();
    // In line, the kernel has the multiply 2^LEVELS times and more.
    assert!(counted(&e).0 < 64, "{}", counted(&e).0);
}

/// An object in the thread's memory that the kernel of [`handing`] makes.
#[derive(Clone, Copy, PartialEq)]
enum Object {
    /// It holds the buffer's address, and the helper takes it.
    Filled,
    /// Its type holds an address, which nothing the kernel stores names, and the helper takes it.
    Typed,
    /// It holds the buffer's address, and the kernel alone reads it.
    Kept,
}

/// A kernel that calls a helper of [`HELPER`] multiplies `calls` times, with the buffer and, but
/// where it keeps it, its `object`.
fn handing(calls: u64, object: Object) -> Entry {
    let mut m = ModuleBuilder::new();
    let (void, dev, i32t, i64t) = (m.void(), m.ptr(AddrSpace::Device), m.int(32), m.int(64));
    let thread = m.ptr(AddrSpace::Thread);
    let pair = m.struct_ty(&[dev, i32t]);
    let zero = m.const_int(i64t, 0);
    let (first, second) = (m.const_int(i32t, 0), m.const_int(i32t, 1));
    let field = |f: &mut FunctionBuilder<'_>, base: Value, at: Value| {
        let indices = [zero, at].into();
        let inbounds = true;
        f.push(
            thread,
            InstKind::Gep {
                src_ty: pair,
                base,
                indices,
                inbounds,
            },
        )
    };
    let hty = match object {
        Object::Kept => m.fn_ty(void, &[dev]),
        Object::Filled | Object::Typed => m.fn_ty(void, &[dev, thread]),
    };
    let mut h = m.define("helper", hty);
    let mut v = match object {
        Object::Kept => load(&mut h, i32t, arg(0)),
        Object::Filled | Object::Typed => {
            let number = field(&mut h, arg(1), second);
            load(&mut h, i32t, number)
        }
    };
    for _ in 0..HELPER {
        v = h.bin(BinOp::Mul, v, v);
    }
    store(&mut h, v, arg(0));
    h.ret(None);
    let helper = h.finish();
    let kty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", kty);
    let own = f.push(thread, InstKind::alloca(pair, second, None));
    let number = field(&mut f, own, second);
    let v = load(&mut f, i32t, arg(0));
    store(&mut f, v, number);
    let address = field(&mut f, own, first);
    if object != Object::Typed {
        store(&mut f, arg(0), address);
    }
    for _ in 0..calls {
        let args = match object {
            Object::Kept => vec![load(&mut f, dev, address)],
            Object::Filled | Object::Typed => vec![arg(0), own],
        };
        call(&mut f, void, Callee::Direct(helper), &args);
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

#[test]
fn a_kernel_that_hands_its_functions_an_object_with_an_address_keeps_every_copy() {
    let calls = WHOLE / HELPER + 1;
    for object in [Object::Filled, Object::Typed] {
        assert_eq!(counted(&handing(calls, object)).0, calls * HELPER);
    }
    assert_eq!(counted(&handing(calls, Object::Kept)).0, HELPER);
}
