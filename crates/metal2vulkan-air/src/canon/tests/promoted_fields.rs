//! Thread-memory fields read as values (`canon::promote`): the PHIs a loop and a chain of struct
//! choices leave, and the fields of one object apart.

use super::*;

/// `kernel k(int a, int b, device int* out)` of `body`, which gets the function and its private
/// objects of types `locals`, each allocated in the first block, and returns the value stored to
/// `out`; what is left of it.
fn kernel_with(
    locals: impl FnOnce(&mut ModuleBuilder) -> Vec<TypeId>,
    body: impl FnOnce(&mut FunctionBuilder<'_>, &[Value], &Tys) -> Value,
) -> String {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let locals = locals(&mut m);
    let tys = Tys {
        i1: m.int(1),
        i32: m.int(32),
        thread: m.ptr(AddrSpace::Thread),
        zero: {
            let i64t = m.int(64);
            m.const_int(i64t, 0)
        },
        at: {
            let i32t = m.int(32);
            [0, 1].map(|n| m.const_int(i32t, n))
        },
    };
    let dev = m.ptr(AddrSpace::Device);
    let fty = m.fn_ty(void, &[tys.i32, tys.i32, dev]);
    let mut f = m.define("k", fty);
    let one = tys.at[1];
    let objects: Vec<Value> = (locals.iter())
        .map(|&ty| f.push(tys.thread, InstKind::alloca(ty, one, None)))
        .collect();
    let v = body(&mut f, &objects, &tys);
    store(&mut f, v, arg(2));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let builtin = |param, name| ParamBinding {
        param,
        role: ParamRole::Builtin(crate::abi::Builtin::ThreadPositionInGrid),
        unused: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: Some(DiagName::new(name)),
    };
    let params = vec![builtin(0, "a"), builtin(1, "b"), buffer(2, 0)];
    let abi = abi(vec![kernel(k, params)], Vec::new());
    body_text(&specialize(module, &abi, &request(&[]), &mut meter()).unwrap())
}

/// The types and constants the bodies use.
struct Tys {
    i1: TypeId,
    i32: TypeId,
    thread: TypeId,
    /// 0 of 64 bits.
    zero: Value,
    /// 0 and 1 of 32 bits.
    at: [Value; 2],
}

/// `while (load(i) < b) { inner; i = load(i) + 1; }`, `i` starting at 0; continues after the loop.
fn counted(
    f: &mut FunctionBuilder<'_>,
    i: Value,
    t: &Tys,
    inner: impl FnOnce(&mut FunctionBuilder<'_>),
) {
    store(f, t.at[0], i);
    let (head, work, after) = (f.block(), f.block(), f.block());
    f.br(head);
    f.switch_to(head);
    let n = load(f, t.i32, i);
    let c = f.push(t.i1, InstKind::icmp(IntPredicate::Slt, n, arg(1)));
    f.cond_br(c, work, after);
    f.switch_to(work);
    inner(f);
    let n = load(f, t.i32, i);
    let next = f.push(t.i32, InstKind::bin(BinOp::Add, n, t.at[1]));
    store(f, next, i);
    f.br(head);
    f.switch_to(after);
}

/// Two loops, one in the other, whose counters and sum are private variables, and a variable the
/// outer one alone writes: a counter and that variable have one PHI, where the loop that writes
/// them starts. The sum would have two, of six moves, for its two stores and two loads, and stays
/// in memory.
#[test]
fn a_loop_s_variables_are_phis_where_the_loops_that_write_them_start() {
    let text = kernel_with(
        |m| vec![m.int(32); 4],
        |f, objects, t| {
            let &[i, j, sum, outer] = objects else {
                unreachable!("four objects")
            };
            store(f, arg(0), sum);
            store(f, arg(0), outer);
            counted(f, i, t, |f| {
                counted(f, j, t, |f| {
                    let s = load(f, t.i32, sum);
                    let o = load(f, t.i32, outer);
                    let s = f.push(t.i32, InstKind::bin(BinOp::Mul, s, o));
                    store(f, s, sum);
                });
                let o = load(f, t.i32, outer);
                let o = f.push(t.i32, InstKind::bin(BinOp::Mul, o, arg(1)));
                store(f, o, outer);
            });
            let (s, o) = (load(f, t.i32, sum), load(f, t.i32, outer));
            f.push(t.i32, InstKind::bin(BinOp::Add, s, o))
        },
    );
    for (kept, times) in [("alloca", 1), (" = load", 2), ("phi i32", 3)] {
        assert_eq!(text.matches(kept).count(), times, "{kept}: {text}");
    }
}

/// `a == 0 ? A : b == 0 ? B : C` over structs of an `int` and an `int2`, each choice a private
/// struct each way stores into: the `int` is one PHI a choice, and the `int2`, which nothing reads,
/// is none.
#[test]
fn a_choice_of_structs_is_a_phi_of_each_member_read() {
    let types = std::cell::Cell::new(None);
    let text = kernel_with(
        |m| {
            let i32t = m.int(32);
            let pair = m.vector(i32t, 2);
            let zeros = m.constant(pair, Const::Null);
            let ty = m.struct_ty(&[i32t, pair]);
            types.set(Some((ty, Value::Const(zeros))));
            vec![ty; 2]
        },
        |f, objects, t| {
            let (&[outer, inner], Some((ty, zeros))) = (objects, types.get()) else {
                unreachable!("two objects of one type")
            };
            let member = |f: &mut FunctionBuilder<'_>, object, member: usize| {
                let gep = InstKind::Gep {
                    src_ty: ty,
                    base: object,
                    indices: [t.zero, t.at[member]].into(),
                    inbounds: true,
                };
                f.push(t.thread, gep)
            };
            let write = |f: &mut FunctionBuilder<'_>, object, v| {
                for (k, v) in [v, zeros].into_iter().enumerate() {
                    let p = member(f, object, k);
                    store(f, v, p);
                }
            };
            let is_zero = |f: &mut FunctionBuilder<'_>, v| {
                f.push(t.i1, InstKind::icmp(IntPredicate::Eq, v, t.at[0]))
            };
            let [a, other, b, c, chosen, joined] = [(); 6].map(|()| f.block());
            let first = is_zero(f, arg(0));
            f.cond_br(first, a, other);
            f.switch_to(a);
            write(f, outer, arg(0));
            f.br(joined);
            f.switch_to(other);
            let second = is_zero(f, arg(1));
            f.cond_br(second, b, c);
            for (block, v) in [(b, arg(1)), (c, t.at[1])] {
                f.switch_to(block);
                write(f, inner, v);
                f.br(chosen);
            }
            f.switch_to(chosen);
            let p = member(f, inner, 0);
            let v = load(f, t.i32, p);
            write(f, outer, v);
            f.br(joined);
            f.switch_to(joined);
            let p = member(f, outer, 0);
            load(f, t.i32, p)
        },
    );
    for gone in ["alloca", "getelementptr", "load"] {
        assert!(!text.contains(gone), "{gone}: {text}");
    }
    assert_eq!(text.matches(" = phi ").count(), 2, "{text}");
    assert_eq!(text.matches("store ").count(), 1, "{text}");
}
