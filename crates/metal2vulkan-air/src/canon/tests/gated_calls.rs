//! Calls a function constant gates: the code its value never runs is cut before inlining copies
//! it, and what is left specializes as it always did.

use super::*;

/// The function constant of these tests: 0, an `i32`; a helper it gates branches on `flag != 0`.
struct Gate {
    global: GlobalId,
    addr: Value,
    i1: TypeId,
    i32t: TypeId,
    zero: Value,
}

impl Gate {
    fn new(m: &mut ModuleBuilder) -> Gate {
        let i32t = m.int(32);
        let global = fc_global(m, "flag", i32t);
        Gate {
            global,
            addr: m.global_addr(global),
            i1: m.int(1),
            i32t,
            zero: m.const_int(i32t, 0),
        }
    }

    /// The block `flag != 0` runs and the block it does not, from `f`'s open block.
    fn split(&self, f: &mut FunctionBuilder<'_>) -> (BlockId, BlockId) {
        let v = load(f, self.i32t, self.addr);
        let on = self.differ(f, v, self.zero);
        let (t, e) = (f.block(), f.block());
        f.cond_br(on, t, e);
        (t, e)
    }

    fn differ(&self, f: &mut FunctionBuilder<'_>, a: Value, b: Value) -> Value {
        let pred = IntPredicate::Ne;
        f.push(self.i1, InstKind::icmp(pred, a, b))
    }

    /// Kernel `k` over buffer 0 with constant 0 `flag`, specialized on `meter`.
    fn specialize(
        &self,
        m: ModuleBuilder,
        k: FuncId,
        flag: Option<u32>,
        meter: &mut Meter,
    ) -> Result<Entry, Error> {
        let abi = abi(
            vec![kernel(k, vec![buffer(0, 0)])],
            vec![fc_decl(0, self.global, self.i32t)],
        );
        let supplied: Vec<_> = flag.map(|v| (0, int(v))).into_iter().collect();
        specialize(m.finish().unwrap(), &abi, &request(&supplied), meter)
    }
}

#[test]
fn a_callee_behind_a_branch_a_constant_decides_is_not_inlined() {
    // `k`: h(p). `h(p)`: flag != 0 ? big(p) : small(p). `big` has 64 additions, `small` one.
    let inlined = |flag| {
        let mut m = ModuleBuilder::new();
        let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
        let gate = Gate::new(&mut m);
        let fty = m.fn_ty(void, &[dev]);
        let [big, small] = [("big", 64), ("small", 1)].map(|(name, adds)| {
            let mut g = m.define(name, fty);
            let mut sum = load(&mut g, gate.i32t, arg(0));
            for _ in 0..adds {
                sum = g.bin(BinOp::Add, sum, sum);
            }
            store(&mut g, sum, arg(0));
            g.ret(None);
            g.finish()
        });
        let mut h = m.define("h", fty);
        let (on, off) = gate.split(&mut h);
        for (b, g) in [(on, big), (off, small)] {
            h.switch_to(b);
            call(&mut h, void, Callee::Direct(g), &[arg(0)]);
            h.ret(None);
        }
        let h = h.finish();
        let mut f = m.define("k", fty);
        call(&mut f, void, Callee::Direct(h), &[arg(0)]);
        f.ret(None);
        let k = f.finish();
        let count = || inline::INLINED.with(std::cell::Cell::get);
        let before = count();
        let e = gate.specialize(m, k, flag, &mut meter()).unwrap();
        let adds = body_text(&e).matches(" = add ").count();
        (adds, count() - before)
    };
    let (adds, one) = inlined(Some(1));
    assert_eq!(adds, 64);
    assert!((64..64 + 16).contains(&one), "{one} instructions inlined");
    for flag in [None, Some(0)] {
        let (adds, none) = inlined(flag);
        assert_eq!(adds, 1);
        assert!(none < 1 + 16, "{none} instructions inlined");
    }
}

/// The work of specializing a kernel that calls one helper `calls` times, whose 256 additions
/// `flag` gates in the helper itself.
fn work(calls: usize, flag: u32) -> u64 {
    let mut m = ModuleBuilder::new();
    let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
    let gate = Gate::new(&mut m);
    let fty = m.fn_ty(void, &[dev]);
    let mut h = m.define("h", fty);
    let (on, off) = gate.split(&mut h);
    h.switch_to(on);
    let mut sum = load(&mut h, gate.i32t, arg(0));
    for _ in 0..256 {
        sum = h.bin(BinOp::Add, sum, sum);
    }
    store(&mut h, sum, arg(0));
    h.br(off);
    h.switch_to(off);
    h.ret(None);
    let h = h.finish();
    let mut f = m.define("k", fty);
    for _ in 0..calls {
        call(&mut f, void, Callee::Direct(h), &[arg(0)]);
    }
    f.ret(None);
    let k = f.finish();
    let mut meter = meter();
    let e = gate.specialize(m, k, Some(flag), &mut meter).unwrap();
    let adds = body_text(&e).matches(" = add ").count();
    assert_eq!(adds, if flag == 0 { 0 } else { 256 * calls });
    meter.work()
}

#[test]
fn a_call_costs_the_code_its_constants_leave() {
    let per_call = |flag| (work(65, flag) - work(1, flag)) / 64;
    let (off, on) = (per_call(0), per_call(1));
    assert!(on > 256 * 8, "{on} work units for a call that runs");
    assert!(
        off < 256,
        "{off} work units for a call with 256 dead additions"
    );
}

/// The work of specializing a kernel that calls one helper `calls` times, passing it what
/// `flags(flag, shift)` returns, whose 256 additions the helper runs where that is not 0.
fn work_by_argument(calls: usize, flag: u32) -> u64 {
    let mut m = ModuleBuilder::new();
    let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
    let gate = Gate::new(&mut m);
    let i32t = gate.i32t;
    // `flags(word, shift)`: a one-block accessor of a bit of a word of flags.
    let aty = m.fn_ty(i32t, &[i32t, i32t]);
    let one = m.const_int(i32t, 1);
    let mut a = m.define("flags", aty);
    let bit = a.bin(BinOp::LShr, arg(0), arg(1));
    let bit = a.bin(BinOp::And, bit, one);
    a.ret(Some(bit));
    let accessor = a.finish();
    let hty = m.fn_ty(void, &[dev, i32t]);
    let mut h = m.define("h", hty);
    let on = gate.differ(&mut h, arg(1), gate.zero);
    let (t, e) = (h.block(), h.block());
    h.cond_br(on, t, e);
    h.switch_to(t);
    let mut sum = load(&mut h, i32t, arg(0));
    for _ in 0..256 {
        sum = h.bin(BinOp::Add, sum, sum);
    }
    store(&mut h, sum, arg(0));
    h.br(e);
    h.switch_to(e);
    h.ret(None);
    let h = h.finish();
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    for _ in 0..calls {
        let word = load(&mut f, i32t, gate.addr);
        let bit = call(&mut f, i32t, Callee::Direct(accessor), &[word, one]);
        call(&mut f, void, Callee::Direct(h), &[arg(0), bit]);
    }
    f.ret(None);
    let k = f.finish();
    // Decode lists every function's address among the constants, taken or not.
    let thread = m.ptr(AddrSpace::Thread);
    m.constant(thread, Const::FuncAddr(h));
    let mut meter = meter();
    let e = gate.specialize(m, k, Some(flag), &mut meter).unwrap();
    let adds = body_text(&e).matches(" = add ").count();
    assert_eq!(adds, if flag & 2 == 0 { 0 } else { 256 * calls });
    meter.work()
}

#[test]
fn a_call_costs_the_code_its_arguments_leave() {
    let per_call = |flag| (work_by_argument(65, flag) - work_by_argument(1, flag)) / 64;
    let (off, on) = (per_call(1), per_call(2));
    assert!(on > 256 * 8, "{on} work units for a call that runs");
    assert!(
        off < 512,
        "{off} work units for a call with 256 dead additions"
    );
}

/// How a kernel calls a function.
#[derive(Clone, Copy, Debug)]
enum Through {
    Name,
    Address,
    /// A pointer loaded from a constant global.
    Global,
}

#[test]
fn a_parameter_two_calls_differ_on_varies() {
    // `h(p, x)`: x != 0 ? *p = 7 : *p = 9, called by name with 1, then each way with 0.
    for through in [Through::Name, Through::Address, Through::Global] {
        let mut m = ModuleBuilder::new();
        let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
        let gate = Gate::new(&mut m);
        let int = |m: &mut ModuleBuilder, v| m.const_int(gate.i32t, v);
        let (one, seven, nine) = (int(&mut m, 1), int(&mut m, 7), int(&mut m, 9));
        let hty = m.fn_ty(void, &[dev, gate.i32t]);
        let mut h = m.define("h", hty);
        let on = gate.differ(&mut h, arg(1), gate.zero);
        let (t, e) = (h.block(), h.block());
        h.cond_br(on, t, e);
        for (b, v) in [(t, seven), (e, nine)] {
            h.switch_to(b);
            store(&mut h, v, arg(0));
            h.ret(None);
        }
        let h = h.finish();
        let thread = m.ptr(AddrSpace::Thread);
        let address = m.constant(thread, Const::FuncAddr(h));
        let null = m.constant(thread, Const::Null);
        let name = m.sym("table");
        let table = m.global(Global {
            name,
            value_ty: thread,
            space: AddrSpace::Constant,
            constant: true,
            init: match through {
                Through::Global => Some(address),
                Through::Name | Through::Address => Some(null),
            },
            externally_initialized: false,
            thread_local: false,
            visibility: Default::default(),
            unnamed_addr: Default::default(),
            linkage: Linkage::Internal,
            align: None,
            section: None,
        });
        let table = m.global_addr(table);
        let fty = m.fn_ty(void, &[dev]);
        let mut f = m.define("k", fty);
        call(&mut f, void, Callee::Direct(h), &[arg(0), one]);
        let fn_ty = hty;
        let callee = match through {
            Through::Name => Callee::Direct(h),
            Through::Address => {
                let callee = Value::Const(address);
                Callee::Indirect { callee, fn_ty }
            }
            Through::Global => {
                let callee = load(&mut f, thread, table);
                Callee::Indirect { callee, fn_ty }
            }
        };
        call(&mut f, void, callee, &[arg(0), gate.zero]);
        f.ret(None);
        let k = f.finish();
        let e = gate.specialize(m, k, None, &mut meter());
        let text = body_text(&e.unwrap_or_else(|e| panic!("{through:?}: {e}")));
        let at = |v: &str| {
            text.find(v)
                .unwrap_or_else(|| panic!("{through:?} {v}: {text}"))
        };
        assert!(at("store i32 7, %a0") < at("store i32 9, %a0"), "{text}");
    }
}

#[test]
fn a_call_tree_a_constant_gates_off_is_never_copied() {
    // f_i calls f_{i+1} twice: 2^25 instructions inlined, past the cap.
    let specialized = |flag| {
        let mut m = ModuleBuilder::new();
        let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
        let gate = Gate::new(&mut m);
        let fty = m.fn_ty(void, &[dev]);
        let word = m.const_int(gate.i32t, 77);
        let mut leaf = m.define("f25", fty);
        store(&mut leaf, word, arg(0));
        leaf.ret(None);
        let mut next = leaf.finish();
        for i in (0..25).rev() {
            let mut f = m.define(&format!("f{i}"), fty);
            call(&mut f, void, Callee::Direct(next), &[arg(0)]);
            call(&mut f, void, Callee::Direct(next), &[arg(0)]);
            f.ret(None);
            next = f.finish();
        }
        let mut f = m.define("k", fty);
        let (on, off) = gate.split(&mut f);
        f.switch_to(on);
        call(&mut f, void, Callee::Direct(next), &[arg(0)]);
        f.br(off);
        f.switch_to(off);
        f.ret(None);
        let k = f.finish();
        gate.specialize(m, k, flag, &mut meter())
    };
    for flag in [None, Some(0)] {
        let e = specialized(flag).unwrap_or_else(|e| panic!("{flag:?}: {e}"));
        assert!(!body_text(&e).contains("store"), "{}", body_text(&e));
        // An unsupplied constant's branch is still one that read it.
        assert_eq!(e.undefined_reads.len(), usize::from(flag.is_none()));
    }
    // Gated on, the kernel makes it, of one body a function whose copies would pass the merge's bound.
    let e = specialized(Some(1)).unwrap_or_else(|e| panic!("gated on: {e}"));
    let text = body_text(&e);
    let copies = text.matches("store i32 77,").count() as u64;
    assert!(
        (1..=crate::canon::merge::KEEP).contains(&copies),
        "{copies}"
    );
}

#[test]
fn a_gated_call_returns_what_its_live_way_gives() {
    // `h(p)`: flag != 0 ? *p * 3 : 7, one return, its value a PHI of the two ways.
    let specialized = |flag| {
        let mut m = ModuleBuilder::new();
        let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
        let gate = Gate::new(&mut m);
        let (three, seven) = (m.const_int(gate.i32t, 3), m.const_int(gate.i32t, 7));
        let hty = m.fn_ty(gate.i32t, &[dev]);
        let mut h = m.define("h", hty);
        let (on, off) = gate.split(&mut h);
        let join = h.block();
        h.switch_to(on);
        let v = load(&mut h, gate.i32t, arg(0));
        let v = h.bin(BinOp::Mul, v, three);
        h.br(join);
        h.switch_to(off);
        h.br(join);
        h.switch_to(join);
        let incoming = Box::new([(v, on), (seven, off)]);
        let fmf = FastMath::NONE;
        let r = h.push(gate.i32t, InstKind::Phi { incoming, fmf });
        h.ret(Some(r));
        let h = h.finish();
        let fty = m.fn_ty(void, &[dev]);
        let mut f = m.define("k", fty);
        let r = call(&mut f, gate.i32t, Callee::Direct(h), &[arg(0)]);
        store(&mut f, r, arg(0));
        f.ret(None);
        let k = f.finish();
        body_text(&gate.specialize(m, k, flag, &mut meter()).unwrap())
    };
    let on = specialized(Some(1));
    assert!(on.contains("mul") && !on.contains("i32 7"), "{on}");
    for flag in [None, Some(0)] {
        let off = specialized(flag);
        assert!(off.contains("store i32 7, %a0"), "{off}");
        assert!(!off.contains("mul") && !off.contains("load"), "{off}");
    }
}

#[test]
fn a_condition_the_run_decides_keeps_both_its_ways() {
    // k(p): x = *p != 0 ? false : (*p & (*p | 1)) != 0; x ? g(p) : *p = 9, and g(p): *p = 7. The
    // condition is a PHI of a constant and of a value only the run knows, whose first operand is
    // enough to say so.
    let mut m = ModuleBuilder::new();
    let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
    let gate = Gate::new(&mut m);
    let (one, seven, nine) = (
        m.const_int(gate.i32t, 1),
        m.const_int(gate.i32t, 7),
        m.const_int(gate.i32t, 9),
    );
    let no = m.const_int(gate.i1, 0);
    let fty = m.fn_ty(void, &[dev]);
    let mut g = m.define("g", fty);
    store(&mut g, seven, arg(0));
    g.ret(None);
    let g = g.finish();
    let mut f = m.define("k", fty);
    let a = load(&mut f, gate.i32t, arg(0));
    let some = gate.differ(&mut f, a, gate.zero);
    let (on, off, join) = (f.block(), f.block(), f.block());
    f.cond_br(some, on, off);
    f.switch_to(on);
    f.br(join);
    f.switch_to(off);
    let b = f.bin(BinOp::Or, a, one);
    let x = f.bin(BinOp::And, a, b);
    let x = gate.differ(&mut f, x, gate.zero);
    f.br(join);
    f.switch_to(join);
    let incoming = Box::new([(x, off), (no, on)]);
    let fmf = FastMath::NONE;
    let x = f.push(gate.i1, InstKind::Phi { incoming, fmf });
    let (t, e) = (f.block(), f.block());
    f.cond_br(x, t, e);
    f.switch_to(t);
    call(&mut f, void, Callee::Direct(g), &[arg(0)]);
    f.ret(None);
    f.switch_to(e);
    store(&mut f, nine, arg(0));
    f.ret(None);
    let k = f.finish();
    let text = body_text(&gate.specialize(m, k, None, &mut meter()).unwrap());
    assert!(text.contains("store i32 7, %a0"), "{text}");
    assert!(text.contains("store i32 9, %a0"), "{text}");
}

#[test]
fn a_branch_on_undef_is_refused_only_where_it_can_run() {
    let refused = |flag| {
        let mut m = ModuleBuilder::new();
        let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
        let gate = Gate::new(&mut m);
        let undef = Value::Const(m.constant(gate.i1, Const::Undef));
        let fty = m.fn_ty(void, &[dev]);
        let mut h = m.define("h", fty);
        let (on, off) = gate.split(&mut h);
        h.switch_to(on);
        h.cond_br(undef, off, on);
        h.switch_to(off);
        h.ret(None);
        let h = h.finish();
        let mut f = m.define("k", fty);
        call(&mut f, void, Callee::Direct(h), &[arg(0)]);
        f.ret(None);
        let k = f.finish();
        gate.specialize(m, k, Some(flag), &mut meter())
    };
    refused(0).unwrap();
    let Err(Error::InvalidInput(e)) = refused(1) else {
        panic!("a reachable branch on undef");
    };
    assert_eq!(e.kind, InputErrorKind::Canon(CanonError::UndefCondition));
}

#[test]
fn an_argument_can_still_change_a_float_answer() {
    // `h(p, x)`: whether `x + NaN` keeps the bits of the signalling NaN, which it does beside a
    // value only the run knows and does not where `x` is a constant, as it is here: no way of the
    // branch is cut before the call's argument is known.
    let snan = 0x7fa0_0000;
    let mut m = ModuleBuilder::new();
    let (void, dev, float) = (m.void(), m.ptr(AddrSpace::Device), m.float());
    let gate = Gate::new(&mut m);
    let nan = Value::Const(m.constant(float, Const::Float(snan)));
    let one = Value::Const(m.constant(float, Const::Float(0x3f80_0000)));
    let bits = m.const_int(gate.i32t, snan);
    let (seven, nine) = (m.const_int(gate.i32t, 7), m.const_int(gate.i32t, 9));
    let hty = m.fn_ty(void, &[dev, float]);
    let mut h = m.define("h", hty);
    let (on, off) = gate.split(&mut h);
    h.switch_to(off);
    h.ret(None);
    h.switch_to(on);
    let sum = h.bin(BinOp::FAdd, arg(1), nan);
    let op = CastOp::Bitcast;
    let sum = h.push(gate.i32t, InstKind::cast(op, sum));
    let quieted = gate.differ(&mut h, sum, bits);
    let (t, e) = (h.block(), h.block());
    h.cond_br(quieted, t, e);
    for (b, v) in [(t, seven), (e, nine)] {
        h.switch_to(b);
        store(&mut h, v, arg(0));
        h.ret(None);
    }
    let h = h.finish();
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    call(&mut f, void, Callee::Direct(h), &[arg(0), one]);
    f.ret(None);
    let k = f.finish();
    let e = gate.specialize(m, k, Some(1), &mut meter()).unwrap();
    let text = body_text(&e);
    assert!(text.contains("store i32 7, %a0"), "{text}");
    assert!(!text.contains("unreachable"), "{text}");
}

#[test]
fn an_unsupplied_constant_a_call_passes_leaves_a_vector_its_other_lanes() {
    // `h(p, x)`: stores 7 where lane 1 of `<0, 0>` with `x` in lane 0 is not zero, else 9. `x` is
    // the constant, which nobody supplies: lane 1 is still 0.
    let mut m = ModuleBuilder::new();
    let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
    let gate = Gate::new(&mut m);
    let pair = m.vector(gate.i32t, 2);
    let zeros = Value::Const(m.constant(pair, Const::Null));
    let [one, seven, nine] = [1, 7, 9].map(|v| m.const_int(gate.i32t, v));
    let hty = m.fn_ty(void, &[dev, gate.i32t]);
    let mut h = m.define("h", hty);
    let (vec, elt, idx) = (zeros, arg(1), gate.zero);
    let vec = h.push(pair, InstKind::InsertElement { vec, elt, idx });
    let lane = h.push(gate.i32t, InstKind::ExtractElement { vec, idx: one });
    let on = gate.differ(&mut h, lane, gate.zero);
    let (t, e) = (h.block(), h.block());
    h.cond_br(on, t, e);
    for (b, v) in [(t, seven), (e, nine)] {
        h.switch_to(b);
        store(&mut h, v, arg(0));
        h.ret(None);
    }
    let h = h.finish();
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let x = load(&mut f, gate.i32t, gate.addr);
    call(&mut f, void, Callee::Direct(h), &[arg(0), x]);
    f.ret(None);
    let k = f.finish();
    let text = body_text(&gate.specialize(m, k, None, &mut meter()).unwrap());
    assert!(text.contains("store i32 9, %a0"), "{text}");
    assert!(!text.contains("i32 7"), "{text}");
}
