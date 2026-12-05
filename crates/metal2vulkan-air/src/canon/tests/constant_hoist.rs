//! A kernel's plain loads of its constant references, made in its entry block ahead of its bounds
//! branch (`canon::const_hoist`), and the loads that stay where they are.

use super::*;

/// What lies between the kernel's start and its loads of `scale` and `p.bias`, or how they are
/// reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// The bounds branch alone.
    Bounds,
    /// A store to `out` behind the branch, before the loads.
    StoreBefore,
    /// An atomic add to `out` behind the branch, before the loads.
    AtomicBefore,
    /// `scale` read by a function called behind the branch, which stores to `out` first.
    CalleeWrites,
    /// `p.bias` read as `(&p.first)[gid & 1]`, its offset computed behind the branch.
    PointerBehind,
    /// `scale` a `constant float*`, which states no object size.
    Pointer,
    /// `p.bias` read at byte 8, past `p`'s 8 bytes.
    PastObject,
    /// `scale`'s pointer also chosen by a `select` against a pointer loaded from `out`, and read
    /// through it: another root shares it.
    Shared,
}

/// `kernel k(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], constant float&
/// scale [[buffer(2)]], constant P& p [[buffer(3)]], uint gid [[thread_position_in_grid]])`, with
/// `struct P { float first; float bias; }`: `if (gid >= n) return; out[gid] = float(gid) * scale +
/// p.bias;`, `shape` adding what it says. The bounds-branch shape of the kernels the hoist was
/// measured on, synthetic.
fn kernel_of(shape: Shape) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let f32t = m.float();
    let dev = m.ptr(AddrSpace::Device);
    let cst = m.ptr(AddrSpace::Constant);
    let zero_f = m.constant(f32t, Const::Float(0f32.to_bits().into()));
    let zero_f = Value::Const(zero_f);
    let (zero, one, two) = (
        m.const_int(i32t, 0),
        m.const_int(i32t, 1),
        m.const_int(i32t, 2),
    );
    let no = m.const_int(i1, 0);
    let bias_at = m.const_int(
        i64t,
        match shape {
            Shape::PastObject => 8,
            _ => 4,
        },
    );
    // `float h(device float* out, constant float& s, uint gid) { out[gid] = 0; return s; }`
    let h = {
        let hty = m.fn_ty(f32t, &[dev, cst, i32t]);
        let mut f = m.define("h", hty);
        let o = f.push(
            dev,
            InstKind::Gep {
                src_ty: f32t,
                base: arg(0),
                indices: [arg(2)].into(),
                inbounds: true,
            },
        );
        store(&mut f, zero_f, o);
        let v = load(&mut f, f32t, arg(1));
        f.ret(Some(v));
        f.finish()
    };
    let add_ty = m.fn_ty(i32t, &[dev, i32t, i32t, i32t, i1]);
    let add = m.declare("air.atomic.global.add.u.i32", add_ty);
    let add_op = AirIntrinsic::parse("air.atomic.global.add.u.i32").unwrap();
    let fty = m.fn_ty(void, &[dev, cst, cst, cst, i32t]);
    let mut f = m.define("k", fty);
    let (then, exit) = (f.block(), f.block());
    let n = load(&mut f, i32t, arg(1));
    let past = f.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Uge,
            a: arg(4),
            b: n,
        },
    );
    f.cond_br(past, exit, then);
    f.switch_to(then);
    let o = f.push(
        dev,
        InstKind::Gep {
            src_ty: f32t,
            base: arg(0),
            indices: [arg(4)].into(),
            inbounds: true,
        },
    );
    match shape {
        Shape::StoreBefore => store(&mut f, zero_f, o),
        Shape::AtomicBefore => {
            call(
                &mut f,
                i32t,
                Callee::Air {
                    decl: add,
                    op: add_op,
                },
                &[arg(0), one, zero, two, no],
            );
        }
        _ => {}
    }
    let scale = match shape {
        Shape::CalleeWrites => call(&mut f, f32t, Callee::Direct(h), &[arg(0), arg(2), arg(4)]),
        _ => load(&mut f, f32t, arg(2)),
    };
    let bias_ptr = match shape {
        Shape::PointerBehind => {
            let k = f.bin(BinOp::And, arg(4), one);
            f.push(
                cst,
                InstKind::Gep {
                    src_ty: f32t,
                    base: arg(3),
                    indices: [k].into(),
                    inbounds: true,
                },
            )
        }
        _ => f.push(
            cst,
            InstKind::Gep {
                src_ty: i8t,
                base: arg(3),
                indices: [bias_at].into(),
                inbounds: true,
            },
        ),
    };
    let bias = load(&mut f, f32t, bias_ptr);
    let shared = match shape {
        Shape::Shared => {
            let loaded = load(&mut f, cst, arg(0));
            let first = f.push(
                i1,
                InstKind::ICmp {
                    pred: IntPredicate::Eq,
                    a: arg(4),
                    b: zero,
                },
            );
            let either = f.push(
                cst,
                InstKind::Select {
                    c: first,
                    t: arg(2),
                    f: loaded,
                    fmf: FastMath::NONE,
                },
            );
            Some(load(&mut f, f32t, either))
        }
        _ => None,
    };
    let g = f.push(
        f32t,
        InstKind::Cast {
            op: CastOp::UIToFP,
            v: arg(4),
        },
    );
    let x = f.bin(BinOp::FMul, g, scale);
    let y = f.bin(BinOp::FAdd, x, bias);
    let y = match shared {
        Some(v) => f.bin(BinOp::FAdd, y, v),
        None => y,
    };
    store(&mut f, y, o);
    f.br(exit);
    f.switch_to(exit);
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let reference = |param: u32, size: Option<u32>| {
        let mut b = buffer(param, param);
        if let ParamRole::Buffer(a) = &mut b.role {
            a.access = Access::Read;
            a.space = AddrSpace::Constant;
            a.buffer_size = size;
        }
        b
    };
    let scale_size = match shape {
        Shape::Pointer => None,
        _ => Some(4),
    };
    let gid = ParamBinding {
        param: 4,
        role: ParamRole::Builtin(crate::abi::Builtin::ThreadPositionInGrid),
        unused: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: Some(DiagName::new("gid")),
    };
    let params = vec![
        buffer(0, 0),
        reference(1, Some(4)),
        reference(2, scale_size),
        reference(3, Some(8)),
        gid,
    ];
    let abi = abi(vec![kernel(k, params)], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// The loads of the specialized kernel in its entry block and in its other blocks, and whether a
/// store lies in its entry block.
fn placed(e: &Entry) -> (usize, usize, bool) {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let (mut entry, mut elsewhere, mut stored) = (0, 0, false);
    for (b, _) in body.blocks.iter() {
        for (_, i) in body.block_insts(b) {
            match (&i.kind, b.index() == 0) {
                (InstKind::Load { .. }, true) => entry += 1,
                (InstKind::Load { .. }, false) => elsewhere += 1,
                (InstKind::Store { .. }, at_entry) => stored |= at_entry,
                _ => {}
            }
        }
    }
    (entry, elsewhere, stored)
}

/// The speculative loads of the specialized kernel, each in its entry block: the loads the hoist
/// made there, where the program ran them behind the branch.
fn speculative(e: &Entry) -> usize {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let mut n = 0;
    for (b, _) in body.blocks.iter() {
        for (_, i) in body.block_insts(b) {
            if let InstKind::Load {
                speculative: true, ..
            } = i.kind
            {
                assert_eq!(b.index(), 0, "a speculative load outside the entry block");
                n += 1;
            }
        }
    }
    n
}

/// Behind the bounds branch alone, the loads of `scale` and of `p.bias` (with its address) are made
/// in the entry block beside `n`'s; the store stays behind the branch.
#[test]
fn a_constant_reference_read_behind_the_bounds_branch_is_read_in_the_entry_block() {
    let e = kernel_of(Shape::Bounds);
    assert_eq!(placed(&e), (3, 0, false), "{}", body_text(&e));
    // `scale`'s and `p.bias`'s, which the program read behind the branch; `n`'s it read there.
    assert_eq!(speculative(&e), 2, "{}", body_text(&e));
}

/// A store to device memory before the loads keeps them behind the branch: `out` may cover the
/// constant buffer's bytes.
#[test]
fn a_store_before_the_load_keeps_it_where_it_is() {
    let e = kernel_of(Shape::StoreBefore);
    assert_eq!(placed(&e), (1, 2, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 0, "{}", body_text(&e));
}

/// An atomic before the loads keeps them behind the branch.
#[test]
fn an_atomic_before_the_load_keeps_it_where_it_is() {
    let e = kernel_of(Shape::AtomicBefore);
    assert_eq!(placed(&e), (1, 2, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 0, "{}", body_text(&e));
}

/// A load in a callee that writes `out` first keeps it, and the load after the call, behind the
/// branch once the callee is inlined.
#[test]
fn a_load_in_a_callee_that_writes_keeps_it_where_it_is() {
    let e = kernel_of(Shape::CalleeWrites);
    assert_eq!(placed(&e), (1, 2, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 0, "{}", body_text(&e));
}

/// A load whose address the branch's block computes stays; `scale`'s, at the parameter itself, is
/// made in the entry block.
#[test]
fn a_pointer_computed_behind_the_branch_keeps_its_load_where_it_is() {
    let e = kernel_of(Shape::PointerBehind);
    assert_eq!(placed(&e), (2, 1, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 1, "{}", body_text(&e));
}

/// A load through a `constant float*`, which states no object size, stays; `p.bias`'s is made in
/// the entry block.
#[test]
fn a_constant_pointer_without_an_object_size_keeps_its_load_where_it_is() {
    let e = kernel_of(Shape::Pointer);
    assert_eq!(placed(&e), (2, 1, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 1, "{}", body_text(&e));
}

/// A load past the referenced object's bytes stays; `scale`'s is made in the entry block.
#[test]
fn a_load_past_the_object_keeps_it_where_it_is() {
    let e = kernel_of(Shape::PastObject);
    assert_eq!(placed(&e), (2, 1, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 1, "{}", body_text(&e));
}

/// A reference whose pointer a `select` shares with a pointer loaded from memory keeps its loads
/// where they are: lowering may reach it through a device address no check bounds. `p.bias`'s is
/// made in the entry block.
#[test]
fn a_reference_another_root_shares_keeps_its_loads_where_they_are() {
    let e = kernel_of(Shape::Shared);
    // `n`'s and `p.bias`'s in the entry block; `scale`'s, the loaded pointer's and the selected
    // load behind the branch.
    assert_eq!(placed(&e), (2, 3, false), "{}", body_text(&e));
    assert_eq!(speculative(&e), 1, "{}", body_text(&e));
}
