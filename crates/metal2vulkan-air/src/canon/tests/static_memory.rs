//! Static initializers that work in thread memory of their own, run loops, store the address of a
//! global's element and read a vector's bytes as another vector's lanes.

use crate::intrinsics::{Elem, LlvmIntrinsic};
use crate::ir::ConstId;

use super::*;

/// The kernel of a module whose initializer, from the `uint` function constant 0 (`x`), clears a
/// table of four words, stores 5 at word `x & 3`, copies the table, and stores
///
/// - `sum`: what a loop leaves that starts at 1, trebles and adds its count, `rounds` times, or,
///   where `over` the table, its next word, round and round;
/// - `copied`: word `x & 3` of the copy;
/// - `place`: the address of element `(x + 1) & 3` of `primes`, `{3, 5, 7, 11}`;
/// - `lane`: lane 3 of `<x, 0x00070009>` read as `<4 x i16>`.
///
/// The kernel stores `sum`, `copied`, `*place` and `lane`, in turn, to its buffer.
fn worked(x: u32, rounds: u64, over: bool) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i1, i8t, i16t, i32t, i64t) = (m.int(1), m.int(8), m.int(16), m.int(32), m.int(64));
    let (thread, dev) = (m.ptr(AddrSpace::Thread), m.ptr(AddrSpace::Device));
    let constant = m.ptr(AddrSpace::Constant);
    let words = m.array(i32t, 4);
    let (pair, quad) = (m.vector(i32t, 2), m.vector(i16t, 4));
    let fc = fc_global(&mut m, "x", i32t);
    let zero = m.constant(i32t, Const::Int(0));
    let null = m.constant(constant, Const::Null);
    let zero16 = m.constant(i16t, Const::Int(0));
    let numbers: Vec<ConstId> = [3, 5, 7, 11]
        .map(|k| m.constant(i32t, Const::Int(k)))
        .to_vec();
    let numbers = m.constant(words, Const::Aggregate(numbers.into()));
    let primes = m.simple_global("primes", words, AddrSpace::Constant, Some(numbers));
    let [sum, copied] =
        ["sum", "copied"].map(|n| m.simple_global(n, i32t, AddrSpace::Constant, Some(zero)));
    let place = m.simple_global("place", constant, AddrSpace::Constant, Some(null));
    let lane = m.simple_global("lane", i16t, AddrSpace::Constant, Some(zero16));
    let globals = [fc, primes, sum, copied, place, lane].map(|g| m.global_addr(g));
    let [fc_addr, primes_addr, sum_addr, copied_addr, place_addr, lane_addr] = globals;
    let k = |m: &mut ModuleBuilder, v: u64| m.const_int(i32t, v);
    let (zero, one, three) = (k(&mut m, 0), k(&mut m, 1), k(&mut m, 3));
    let set_ty = m.fn_ty(void, &[thread, i8t, i64t, i1]);
    let copy_ty = m.fn_ty(void, &[thread, thread, i64t, i1]);
    let set = Callee::Llvm {
        decl: m.declare("llvm.memset.p0.i64", set_ty),
        op: LlvmIntrinsic::Memset {
            dst: AddrSpace::Thread,
            len: Elem::I64,
            volatile: false,
        },
    };
    let copy = Callee::Llvm {
        decl: m.declare("llvm.memcpy.p0.p0.i64", copy_ty),
        op: LlvmIntrinsic::Memcpy {
            dst: AddrSpace::Thread,
            src: AddrSpace::Thread,
            len: Elem::I64,
            volatile: false,
            overlaps: false,
        },
    };
    let (len, no, clear) = (
        m.const_int(i64t, 16),
        m.const_int(i1, 0),
        m.const_int(i8t, 0),
    );
    let (five, times) = (k(&mut m, 5), k(&mut m, rounds));
    let high = k(&mut m, 0x0007_0009);
    let undef = Value::Const(m.constant(pair, Const::Undef));
    let element = |f: &mut FunctionBuilder<'_>, space, base, at| {
        f.push(
            space,
            InstKind::Gep {
                src_ty: words,
                base,
                indices: Box::new([zero, at]),
                inbounds: true,
            },
        )
    };
    static_init(&mut m, "init", |f| {
        let x = load(f, i32t, fc_addr);
        let table = f.push(thread, InstKind::alloca(words, one, None));
        let other = f.push(thread, InstKind::alloca(words, one, None));
        call(f, void, set, &[table, clear, len, no]);
        let at = f.bin(BinOp::And, x, three);
        let to = element(f, thread, table, at);
        store(f, five, to);
        call(f, void, copy, &[other, table, len, no]);
        let from = element(f, thread, other, at);
        let v = load(f, i32t, from);
        store(f, v, copied_addr);
        let next = f.bin(BinOp::Add, x, one);
        let next = f.bin(BinOp::And, next, three);
        let to = element(f, constant, primes_addr, next);
        store(f, to, place_addr);
        let v = [(x, zero), (high, one)]
            .into_iter()
            .fold(undef, |vec, (elt, idx)| {
                f.push(pair, InstKind::InsertElement { vec, elt, idx })
            });
        let v = f.push(quad, InstKind::cast(CastOp::Bitcast, v));
        let v = f.push(i16t, InstKind::ExtractElement { vec: v, idx: three });
        store(f, v, lane_addr);
        let (body, exit) = (f.block(), f.block());
        f.br(body);
        f.switch_to(body);
        // The two PHIs, then the word's index, its address, the word, the product, the sum and the
        // next index.
        let Value::Inst(before) = v else {
            unreachable!("an instruction's value")
        };
        // The store and the branch come between.
        let of = |k: u32| Value::Inst(InstId::new(before.raw() + 2 + k));
        let start = BlockId::new(0);
        let phi = |first, next| InstKind::Phi {
            incoming: Box::new([(first, start), (next, body)]),
            fmf: FastMath::NONE,
        };
        let i = f.push(i32t, phi(zero, of(8)));
        assert_eq!(i, of(1));
        let sum = f.push(i32t, phi(one, of(7)));
        let at = f.bin(BinOp::And, i, three);
        let word = element(f, thread, table, at);
        let word = load(f, i32t, word);
        let by = f.bin(BinOp::Mul, sum, three);
        let sum = f.bin(BinOp::Add, by, if over { word } else { i });
        assert_eq!(sum, of(7));
        let i = f.bin(BinOp::Add, i, one);
        let more = f.push(i1, InstKind::icmp(IntPredicate::Ult, i, times));
        f.cond_br(more, body, exit);
        f.switch_to(exit);
        store(f, sum, sum_addr);
    });
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let v = load(&mut f, i32t, sum_addr);
    store(&mut f, v, arg(0));
    let v = load(&mut f, i32t, copied_addr);
    store(&mut f, v, arg(0));
    let p = load(&mut f, constant, place_addr);
    let v = load(&mut f, i32t, p);
    store(&mut f, v, arg(0));
    let v = load(&mut f, i16t, lane_addr);
    let v = f.push(i32t, InstKind::cast(CastOp::ZExt, v));
    store(&mut f, v, arg(0));
    f.ret(None);
    let kernel_fn = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(
        vec![kernel(kernel_fn, vec![buffer(0, 0)])],
        vec![fc_decl(0, fc, i32t)],
    );
    let value = ConstValue {
        ty: DataType::UInt,
        bytes: x.to_le_bytes().into(),
    };
    specialize(module, &abi, &request(&[(0, value)]), &mut meter())
}

#[test]
fn a_static_initializer_runs_loops_and_works_in_memory_of_its_own() {
    // 1, 3, 10, 32, 99.
    let e = worked(6, 4, false).unwrap_or_else(|e| panic!("{e}"));
    let text = body_text(&e);
    for want in [
        "store i32 99,",
        "store i32 5,",
        // The address of element 3 of `primes`, read by the kernel.
        "ptr addrspace(2) getelementptr inbounds (%t5, @g0, 0, 3)",
        "store i32 7,",
    ] {
        assert!(text.contains(want), "{want} {text}");
    }
    assert_eq!(text.matches("load").count(), 1, "{text}");
}

/// Metal makes no function that reads what a loop over memory of the initializer's own leaves.
#[test]
fn a_loop_past_the_step_limit_or_over_memory_leaves_its_result_unknown() {
    for (rounds, over) in [(1 << 20, false), (4, true)] {
        let u = refusal(worked(6, rounds, over));
        assert_eq!(u.feature, Feature::StaticInitializer, "{rounds} {over}");
    }
}
