//! A vector, struct or array with a part no function constant's value reaches: the part is
//! undefined and reads as zero, and every other part keeps the value it was given.

use super::*;

/// The function constants of these tests: 0 to 3, each an `i32`.
const CONSTANTS: usize = 4;

/// Each constant operand the entry's stores write, lane by lane or member by member, in the order
/// of the stores. A store of a value the run computes gives no row.
fn stored_parts(e: &Entry) -> Vec<Vec<u64>> {
    let consts = e.module.consts();
    let types = e.module.types();
    let scalar = |c: crate::ir::ConstId| match consts.get(c).map(|k| &k.value) {
        Some(Const::Int(v)) => *v,
        Some(Const::Null) => 0,
        other => panic!("a stored part of no value: {other:?}"),
    };
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let mut rows = Vec::new();
    for inst in body.insts.values() {
        let InstKind::Store {
            val: Value::Const(c),
            ..
        } = inst.kind
        else {
            continue;
        };
        rows.push(match consts.get(c).map(|k| (&k.value, types.get(k.ty))) {
            Some((Const::Aggregate(parts), _)) => parts.iter().map(|&p| scalar(p)).collect(),
            Some((Const::Null, Some(Type::Vector { len, .. }))) => vec![0; *len as usize],
            _ => vec![scalar(c)],
        });
    }
    rows
}

/// A kernel over buffers 0 to 2 whose body is `body`, given the loads of the four constants, run
/// through [`specialize`] with `supplied`.
fn over_constants(
    supplied: &[(u32, ConstValue)],
    body: impl FnOnce(&mut FunctionBuilder<'_>, [Value; CONSTANTS]),
) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let fcs = ["a", "b", "c", "d"].map(|n| fc_global(&mut m, n, i32t));
    let addrs = fcs.map(|g| m.global_addr(g));
    let fty = m.fn_ty(void, &[dev, dev, dev]);
    let mut f = m.define("k", fty);
    let values = addrs.map(|a| load(&mut f, i32t, a));
    body(&mut f, values);
    let k = f.finish();
    let module = m.finish().unwrap();
    let decls = (0u32..).zip(fcs).map(|(i, g)| fc_decl(i, g, i32t));
    let params = vec![buffer(0, 0), buffer(1, 1), buffer(2, 2)];
    let abi = abi(vec![kernel(k, params)], decls.collect());
    specialize(module, &abi, &request(supplied), &mut meter()).unwrap()
}

/// `insertelement vec, elt, i` of a `<4 x i32>`.
fn insert(f: &mut FunctionBuilder<'_>, vec: Value, elt: Value, i: u64) -> Value {
    let ty = f.value_ty(vec).unwrap();
    let i64t = f.module().int(64);
    let idx = f.module().const_int(i64t, i);
    f.push(ty, InstKind::InsertElement { vec, elt, idx })
}

fn extract(f: &mut FunctionBuilder<'_>, vec: Value, i: u64) -> Value {
    let i32t = f.module().int(32);
    let i64t = f.module().int(64);
    let idx = f.module().const_int(i64t, i);
    f.push(i32t, InstKind::ExtractElement { vec, idx })
}

fn poison(f: &mut FunctionBuilder<'_>, ty: TypeId) -> Value {
    Value::Const(f.module().constant(ty, Const::Poison))
}

/// `<4 x i32> <v0, v1, v2, v3>`, a `None` lane `poison`.
fn vector(f: &mut FunctionBuilder<'_>, lanes: [Option<u64>; 4]) -> Value {
    let i32t = f.module().int(32);
    let v4 = f.module().vector(i32t, 4);
    let lanes = lanes.map(|l| {
        let value = l.map_or(Const::Poison, Const::Int);
        f.module().constant(i32t, value)
    });
    let value = Const::Aggregate(Box::new(lanes));
    Value::Const(f.module().constant(v4, value))
}

#[test]
fn an_unsupplied_constant_s_lane_leaves_the_vector_s_other_lanes() {
    // `float4(c, 0, 0, 1)`'s shape: a constant vector with one lane the constant fills.
    let e = over_constants(&[], |f, [_, _, _, d]| {
        let k = vector(f, [None, Some(0), Some(0), Some(1)]);
        let v = insert(f, k, d, 0);
        store(f, v, arg(0));
        f.ret(None);
    });
    assert_eq!(stored_parts(&e), [[0, 0, 0, 1]]);
    assert_eq!(e.undefined_reads, [3]);
    // `uint4(a, b, c, d)`, lane by lane into `poison`, for each set of supplied constants.
    for have in 0..16u32 {
        let supplied: Vec<_> = (0..4u32)
            .filter(|i| have >> i & 1 == 1)
            .map(|i| (i, int(i + 1)))
            .collect();
        let e = over_constants(&supplied, |f, values| {
            let i32t = f.module().int(32);
            let v4 = f.module().vector(i32t, 4);
            let mut v = poison(f, v4);
            for (i, x) in (0..).zip(values) {
                v = insert(f, v, x, i);
            }
            store(f, v, arg(0));
            f.ret(None);
        });
        let want: Vec<u64> = (0..4).map(|i| u64::from(have >> i & 1) * (i + 1)).collect();
        assert_eq!(stored_parts(&e), [want], "supplied {have:04b}");
        assert_eq!(
            e.undefined_reads.is_empty(),
            have == 15,
            "supplied {have:04b}"
        );
    }
}

#[test]
fn an_unsupplied_constant_s_member_leaves_the_struct_s_other_members() {
    // `{ i32, i32 }` with member 0 the constant 5 and member 1 function constant 3, inserted in
    // either order.
    for first in [0u32, 1] {
        let e = over_constants(&[], |f, [_, _, _, d]| {
            let i32t = f.module().int(32);
            let pair = f.module().struct_ty(&[i32t, i32t]);
            let five = f.module().const_int(i32t, 5);
            let mut s = poison(f, pair);
            for i in [first, 1 - first] {
                let val = if i == 0 { five } else { d };
                let indices = Box::new([i]);
                s = f.push(
                    pair,
                    InstKind::InsertValue {
                        agg: s,
                        val,
                        indices,
                    },
                );
            }
            for i in [0u32, 1] {
                let indices = Box::new([i]);
                let v = f.push(i32t, InstKind::ExtractValue { agg: s, indices });
                store(f, v, arg(i));
            }
            f.ret(None);
        });
        assert_eq!(stored_parts(&e), [[5], [0]], "member {first} first");
        assert_eq!(e.undefined_reads, [3]);
    }
}

#[test]
fn a_shuffle_with_an_unsupplied_constant_s_lane_keeps_the_other_lanes() {
    let e = over_constants(&[], |f, [_, _, _, d]| {
        let none = vector(f, [None; 4]);
        let a = insert(f, none, d, 0);
        let b = vector(f, [Some(7), Some(8), Some(9), Some(10)]);
        let ty = f.value_ty(a).unwrap();
        let mask = Box::new([Some(0), Some(5), Some(6), Some(7)]);
        let v = f.push(ty, InstKind::ShuffleVector { a, b, mask });
        store(f, v, arg(0));
        f.ret(None);
    });
    assert_eq!(stored_parts(&e), [[0, 8, 9, 10]]);
    assert_eq!(e.undefined_reads, [3]);
}

/// A vector no lane of which has a value is undefined whole, as the constant alone is: it stores
/// zero, and a branch on a lane of it takes its false way.
#[test]
fn a_vector_of_an_unsupplied_constant_alone_is_undefined() {
    let e = over_constants(&[], |f, [_, _, _, d]| {
        let none = vector(f, [None; 4]);
        let a = insert(f, none, d, 0);
        let ty = f.value_ty(a).unwrap();
        let mask = Box::new([Some(0); 4]);
        let splat = f.push(ty, InstKind::ShuffleVector { a, b: none, mask });
        store(f, splat, arg(0));
        let lane = extract(f, splat, 2);
        let (i1, i32t) = (f.module().int(1), f.module().int(32));
        let zero = f.module().const_int(i32t, 0);
        let is_zero = f.push(
            i1,
            InstKind::ICmp {
                pred: IntPredicate::Eq,
                a: lane,
                b: zero,
            },
        );
        let (then, exit) = (f.block(), f.block());
        f.cond_br(is_zero, then, exit);
        f.switch_to(then);
        let seven = f.module().const_int(i32t, 7);
        store(f, seven, arg(1));
        f.br(exit);
        f.switch_to(exit);
        f.ret(None);
    });
    assert_eq!(stored_parts(&e), [[0, 0, 0, 0]]);
    assert_eq!(e.undefined_reads, [3]);
}

/// Program-scope `struct { int x, y; } s = { a, b }`, `int t[2] = { a, b }` and `int4 v = int4(a,
/// 7, 8, b)`, filled by a static initializer from function constants 0 (`a`) and 1 (`b`). The kernel
/// stores `s.x`, `s.y` and `v` to buffers 0 to 2, then `t` at an index buffer 1 holds to buffer 0.
fn program_scope(supplied: &[(u32, ConstValue)]) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i32t, i64t) = (m.int(32), m.int(64));
    let v4 = m.vector(i32t, 4);
    let pair = m.struct_ty(&[i32t, i32t]);
    let table = m.array(i32t, 2);
    let dev = m.ptr(AddrSpace::Device);
    let cptr = m.ptr(AddrSpace::Constant);
    let fcs = ["a", "b"].map(|n| fc_global(&mut m, n, i32t));
    let [a_addr, b_addr] = fcs.map(|g| m.global_addr(g));
    let [s, t, v] = [("s", pair), ("t", table), ("v", v4)].map(|(n, ty)| {
        let zero = m.constant(ty, Const::Null);
        let g = m.simple_global(n, ty, AddrSpace::Constant, Some(zero));
        m.global_addr(g)
    });
    let (zero, one) = (m.const_int(i64t, 0), m.const_int(i64t, 1));
    let (field0, field1) = (m.const_int(i32t, 0), m.const_int(i32t, 1));
    let at = |f: &mut FunctionBuilder<'_>, src_ty, base, i| {
        f.push(
            cptr,
            InstKind::Gep {
                src_ty,
                base,
                indices: Box::new([zero, i]),
                inbounds: true,
            },
        )
    };
    static_init(&mut m, "init", |f| {
        let (a, b) = (load(f, i32t, a_addr), load(f, i32t, b_addr));
        for (src_ty, base, i, x) in [
            (pair, s, field0, a),
            (pair, s, field1, b),
            (table, t, zero, a),
            (table, t, one, b),
        ] {
            let p = at(f, src_ty, base, i);
            store(f, x, p);
        }
        let k = vector(f, [None, Some(7), Some(8), None]);
        let k = insert(f, k, a, 0);
        let k = insert(f, k, b, 3);
        store(f, k, v);
    });
    let fty = m.fn_ty(void, &[dev, dev, dev]);
    let mut f = m.define("k", fty);
    for (i, field) in [(0, field0), (1, field1)] {
        let p = at(&mut f, pair, s, field);
        let x = load(&mut f, i32t, p);
        store(&mut f, x, arg(i));
    }
    let x = load(&mut f, v4, v);
    store(&mut f, x, arg(2));
    let i = load(&mut f, i64t, arg(1));
    let p = at(&mut f, table, t, i);
    let x = load(&mut f, i32t, p);
    store(&mut f, x, arg(0));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let decls = (0u32..).zip(fcs).map(|(i, g)| fc_decl(i, g, i32t));
    let params = vec![buffer(0, 0), buffer(1, 1), buffer(2, 2)];
    let abi = abi(vec![kernel(k, params)], decls.collect());
    specialize(module, &abi, &request(supplied), &mut meter()).unwrap()
}

#[test]
fn an_unsupplied_constant_leaves_a_program_scope_value_s_other_parts() {
    for (a, b) in [(Some(5), Some(6)), (Some(5), None), (None, Some(6))] {
        let supplied: Vec<_> = [(0, a), (1, b)]
            .into_iter()
            .filter_map(|(i, v)| v.map(|v| (i, int(v))))
            .collect();
        let e = program_scope(&supplied);
        let (x, y) = (u64::from(a.unwrap_or(0)), u64::from(b.unwrap_or(0)));
        let text = body_text(&e);
        assert_eq!(
            stored_parts(&e),
            [vec![x], vec![y], vec![x, 7, 8, y]],
            "{a:?} {b:?}\n{text}"
        );
        // The array the kernel indexes at run time stays, each element its value or zero.
        let consts = e.module.consts();
        let globals = &e.module.parts().globals;
        let tables: Vec<Vec<u64>> = globals
            .values()
            .filter(|g| matches!(e.module.types().get(g.value_ty), Some(Type::Array { .. })))
            .filter_map(|g| match consts.get(g.init?).map(|k| &k.value)? {
                Const::Aggregate(parts) => Some(parts.to_vec()),
                _ => None,
            })
            .map(|parts| {
                let part = |c| match consts.get(c).map(|k| &k.value) {
                    Some(Const::Int(v)) => *v,
                    Some(Const::Null) => 0,
                    other => panic!("an element of no value: {other:?}"),
                };
                parts.into_iter().map(part).collect()
            })
            .collect();
        assert_eq!(tables, [[x, y]], "{a:?} {b:?}\n{text}");
        let unsupplied: Vec<u32> = [(0, a), (1, b)]
            .into_iter()
            .filter_map(|(i, v)| v.is_none().then_some(i))
            .collect();
        assert_eq!(e.undefined_reads, unsupplied, "{a:?} {b:?}\n{text}");
    }
}

/// With neither constant, the struct and the array hold no value at all and are undefined whole,
/// as a scalar computed from one constant is; the vector keeps the two lanes no constant fills.
#[test]
fn a_program_scope_value_of_unsupplied_constants_alone_is_undefined() {
    let e = program_scope(&[]);
    let text = body_text(&e);
    assert_eq!(
        stored_parts(&e),
        [vec![0], vec![0], vec![0, 7, 8, 0], vec![0]],
        "{text}"
    );
    assert_eq!(e.undefined_reads, [0], "{text}");
}

/// What a kernel stores of the program-scope `i64` that `body` computes in a static initializer,
/// given the `i32` function constants 0 (`a`, which is 5) and 1 (`b`, without a value) and the
/// address of a `struct { int x, y; }` that holds both.
fn computed(body: impl FnOnce(&mut FunctionBuilder<'_>, [Value; 2], Value) -> Value) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i32t, i64t) = (m.int(32), m.int(64));
    let pair = m.struct_ty(&[i32t, i32t]);
    let dev = m.ptr(AddrSpace::Device);
    let cptr = m.ptr(AddrSpace::Constant);
    let fcs = ["a", "b"].map(|n| fc_global(&mut m, n, i32t));
    let addrs = fcs.map(|g| m.global_addr(g));
    let [s, g] = [("s", pair), ("g", i64t)].map(|(n, ty)| {
        let zero = m.constant(ty, Const::Null);
        let g = m.simple_global(n, ty, AddrSpace::Constant, Some(zero));
        m.global_addr(g)
    });
    static_init(&mut m, "init", |f| {
        let values = addrs.map(|a| load(f, i32t, a));
        for (i, x) in (0..).zip(values) {
            let (zero, i) = (f.module().const_int(i64t, 0), f.module().const_int(i32t, i));
            let p = f.push(
                cptr,
                InstKind::Gep {
                    src_ty: pair,
                    base: s,
                    indices: Box::new([zero, i]),
                    inbounds: true,
                },
            );
            store(f, x, p);
        }
        let v = body(f, values, s);
        store(f, v, g);
    });
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let v = load(&mut f, i64t, g);
    store(&mut f, v, arg(0));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let decls = (0u32..).zip(fcs).map(|(i, g)| fc_decl(i, g, i32t));
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], decls.collect());
    specialize(module, &abi, &request(&[(0, int(5))]), &mut meter()).unwrap()
}

/// A copy of both fields through one `i64` keeps the bytes of the field with a value.
#[test]
fn a_wide_copy_over_an_undefined_field_keeps_the_other_field_s_bytes() {
    let e = computed(|f, _, s| {
        let i64t = f.module().int(64);
        load(f, i64t, s)
    });
    assert_eq!(stored_parts(&e), [[5]]);
    assert_eq!(e.undefined_reads, [1]);
}

/// An operation that has no answer over the zero an undefined part reads as is undefined, not
/// refused: `64 / v.y` and a vector float product of `v`, with `v = int2(a, b)`.
#[test]
fn an_operation_without_an_answer_over_an_undefined_part_is_undefined() {
    let lanes = |f: &mut FunctionBuilder<'_>, values: [Value; 2]| {
        let i32t = f.module().int(32);
        let v2 = f.module().vector(i32t, 2);
        let mut v = poison(f, v2);
        for (i, x) in (0..).zip(values) {
            v = insert(f, v, x, i);
        }
        v
    };
    let divided = computed(|f, values, _| {
        let i64t = f.module().int(64);
        let v = lanes(f, values);
        let y = extract(f, v, 1);
        let y = f.push(
            i64t,
            InstKind::Cast {
                op: CastOp::ZExt,
                v: y,
            },
        );
        let k = f.module().const_int(i64t, 64);
        f.bin(BinOp::UDiv, k, y)
    });
    let scaled = computed(|f, values, _| {
        let (f32t, i64t) = (f.module().float(), f.module().int(64));
        let v2 = f.module().vector(f32t, 2);
        let v = lanes(f, values);
        let bitcast = |f: &mut FunctionBuilder<'_>, ty, v| {
            let op = CastOp::Bitcast;
            f.push(ty, InstKind::Cast { op, v })
        };
        let v = bitcast(f, v2, v);
        let v = f.bin(BinOp::FMul, v, v);
        bitcast(f, i64t, v)
    });
    for e in [divided, scaled] {
        assert_eq!(stored_parts(&e), [[0]]);
        assert_eq!(e.undefined_reads, [1]);
    }
}
