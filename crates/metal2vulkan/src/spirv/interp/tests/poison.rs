//! Poison: a floating-point minimum or maximum reduction whose values the invocation uses are all
//! NaN is poison (SPIR-V's `OpGroupNonUniformFMin` and `OpGroupNonUniformFMax`), per component and
//! per cluster, over the tangle alone. Poison moves through phis, composites and an `OpSelect`
//! that drops it, and any other use of it traps.

use super::*;

const NAN: u32 = 0x7FC0_0000;

/// The `f32` constant `x`.
fn f32_const(f: &mut FunctionBuilder<'_>, x: f32) -> BResult<Value> {
    let f32_ = f.module().ty(Type::Float { width: 32 })?;
    let c = f.module().constant(Constant::Scalar {
        ty: f32_,
        bits: ConstBits(u64::from(x.to_bits())),
    })?;
    f.module().const_value(c)
}

/// Buffer 0's word `li` as a `f32`.
fn input(f: &mut FunctionBuilder<'_>, buf: GlobalId, li: Value) -> BResult<Value> {
    let f32_ = f.module().ty(Type::Float { width: 32 })?;
    let w = load_at(f, buf, li)?;
    f.convert(ConvOp::Bitcast, w, f32_)
}

/// `x`'s bits.
fn bits(f: &mut FunctionBuilder<'_>, x: Value) -> BResult<Value> {
    let u32_ = u32_ty(f.module());
    f.convert(ConvOp::Bitcast, x, u32_)
}

/// Buffer 0 holding `input`, buffer 1 `out` zeroed words.
fn resources(input: &[u32], out: usize) -> Resources {
    let mut res = buffers(&[input.len(), out]);
    res.buffers[0].bytes = input.iter().flat_map(|w| w.to_le_bytes()).collect();
    res
}

/// The trap of a run, with the global invocation that took it.
fn trap(m: &TypedModule, c: Config, res: Resources) -> (TrapKind, Option<[u32; 3]>) {
    match run(m, &c, res) {
        Err(InterpError::Trap(t)) => (t.kind, t.invocation),
        other => panic!("expected a trap, got {other:?}"),
    }
}

/// `out[li] = bits(op(in[li]))` over `local` lanes in `mode`, run where `li < active` only.
fn reduce_kernel(op: GroupArith, mode: GroupMode, local: u32, active: u32) -> TypedModule {
    kernel([local, 1, 1], 2, move |f, b| {
        let li = lid(f);
        let n = c32(f, active);
        let on = f.binary(BinOp::ULessThan, li, n)?;
        let (inb, outb) = (b[0], b[1]);
        let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let x = input(fb, inb, li)?;
            let r = fb.group_arith(op, mode, x)?;
            let r = bits(fb, r)?;
            store_at(fb, outb, li, r)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        f.if_(&mut (), on, arm, None)?;
        Ok(())
    })
}

/// Every active lane NaN: the minimum and the maximum are poison, read by the bitcast that stores
/// them, at 32 and 64 lanes, also where the inactive lanes hold numbers. One lane holding a number
/// makes it the result in every lane.
#[test]
fn a_float_min_or_max_of_nan_values_alone_is_poison() {
    for op in [GroupArith::FMin, GroupArith::FMax] {
        for sg in [SubgroupSize::W32, SubgroupSize::W64] {
            let n = sg.lanes();
            let c = cfg(1, sg, Order::Forward);
            let m = reduce_kernel(op, GroupMode::Reduce, n, n);
            let all = vec![NAN; n as usize];
            let (kind, _) = trap(&m, c, resources(&all, n as usize));
            assert_eq!(kind, TrapKind::Poison, "{op:?} at {n}: every lane NaN");

            let mut one = all.clone();
            one[7] = 3.0f32.to_bits();
            let out = run_both(&m, c, &resources(&one, n as usize));
            assert!(
                le_words(&out.buffers[1])
                    .iter()
                    .all(|w| *w == 3.0f32.to_bits()),
                "{op:?} at {n}: one number"
            );

            // The low half runs the reduction over NaNs; the high half, which does not, holds
            // numbers that are no value of the tangle.
            let half = reduce_kernel(op, GroupMode::Reduce, n, n / 2);
            let mut split = all.clone();
            for w in &mut split[n as usize / 2..] {
                *w = 1.0f32.to_bits();
            }
            let (kind, at) = trap(&half, c, resources(&split, n as usize));
            assert_eq!(kind, TrapKind::Poison, "{op:?} at {n}: inactive numbers");
            assert!(at.is_some_and(|g| g[0] < n / 2), "{op:?} at {n}: {at:?}");
        }
    }
}

/// A clustered reduction is poison only in the cluster whose lanes are all NaN, in both
/// scheduling orders.
#[test]
fn a_clustered_float_min_is_poison_only_in_its_all_nan_cluster() {
    let m = reduce_kernel(GroupArith::FMin, GroupMode::Clustered(32), 64, 64);
    let mut input = vec![NAN; 64];
    input[3] = 5.0f32.to_bits();
    for order in [Order::Forward, Order::Reverse] {
        let (kind, at) = trap(&m, cfg(1, SubgroupSize::W64, order), resources(&input, 64));
        assert_eq!(kind, TrapKind::Poison, "{order:?}");
        assert!(at.is_some_and(|g| g[0] >= 32), "{order:?}: {at:?}");
    }
    input[40] = 6.0f32.to_bits();
    let out = run_both(
        &m,
        cfg(1, SubgroupSize::W64, Order::Forward),
        &resources(&input, 64),
    );
    let w = le_words(&out.buffers[1]);
    for (li, got) in w.iter().enumerate() {
        let want = if li < 32 { 5.0f32 } else { 6.0 };
        assert_eq!(*got, want.to_bits(), "lane {li}");
    }
}

/// Each component of a vector is its own reduction: the all-NaN component is poison, the other
/// (`li + 1`) is the minimum of its numbers, 1.
#[test]
fn a_vector_float_min_is_poison_per_component() {
    let build = |part: u32| {
        kernel([32, 1, 1], 2, move |f, b| {
            let li = lid(f);
            let x = input(f, b[0], li)?;
            let f32_ = f.module().ty(Type::Float { width: 32 })?;
            let one = c32(f, 1);
            let k = f.binary(BinOp::IAdd, li, one)?;
            let y = f.convert(ConvOp::ConvertUToF, k, f32_)?;
            let v2 = f.module().ty(Type::Vector { elem: f32_, len: 2 })?;
            let v = f.composite_construct(v2, &[x, y])?;
            let r = f.group_arith(GroupArith::FMin, GroupMode::Reduce, v)?;
            let r = f.composite_extract(r, &[part])?;
            let r = bits(f, r)?;
            store_at(f, b[1], li, r)
        })
    };
    let input = vec![NAN; 32];
    let out = run_both(
        &build(1),
        cfg(1, SubgroupSize::W32, Order::Forward),
        &resources(&input, 32),
    );
    assert!(le_words(&out.buffers[1])
        .iter()
        .all(|w| *w == 1.0f32.to_bits()));
    let (kind, _) = trap(
        &build(0),
        cfg(1, SubgroupSize::W32, Order::Forward),
        resources(&input, 32),
    );
    assert_eq!(kind, TrapKind::Poison);
}

/// Poison moves without a trap through a composite's construction and extraction of another part,
/// a vector shuffle, a phi, and an `OpSelect` that does not select it, scalar and per component.
#[test]
fn poison_moves_through_phis_composites_and_an_unselected_select() {
    let m = kernel([32, 1, 1], 2, |f, b| {
        let li = lid(f);
        let x = input(f, b[0], li)?;
        let r = f.group_arith(GroupArith::FMin, GroupMode::Reduce, x)?;
        let f32_ = f.module().ty(Type::Float { width: 32 })?;
        let v2 = f.module().ty(Type::Vector { elem: f32_, len: 2 })?;
        let two = f32_const(f, 2.0)?;
        let v = f.composite_construct(v2, &[r, two])?;
        let v = f.vector_shuffle(v, v, &[1, 0])?;
        let kept = f.composite_extract(v, &[0])?;
        // The phi of two arms that both give the poison.
        let (one, zero) = (c32(f, 1), c32(f, 0));
        let low = f.binary(BinOp::BitwiseAnd, li, one)?;
        let odd = f.binary(BinOp::INotEqual, low, zero)?;
        let then: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![r])));
        let els: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![r])));
        let phi = f.if_(&mut (), odd, then, Some(els))?.0[0];
        let nan = f.unary(UnOp::IsNan, x)?;
        let picked = f.select(nan, x, phi)?;
        // Per component: (x, 2) from (r, 2) and (x, x) where the condition is (true, false).
        let bool_ = f.module().ty(Type::Bool)?;
        let bv2 = f.module().ty(Type::Vector {
            elem: bool_,
            len: 2,
        })?;
        let no = f.unary(UnOp::LogicalNot, nan)?;
        let cond = f.composite_construct(bv2, &[nan, no])?;
        let pr = f.composite_construct(v2, &[r, two])?;
        let xx = f.composite_construct(v2, &[x, x])?;
        let mixed = f.select(cond, xx, pr)?;
        let m0 = f.composite_extract(mixed, &[0])?;
        let m1 = f.composite_extract(mixed, &[1])?;
        let four = c32(f, 4);
        let at = f.binary(BinOp::IMul, li, four)?;
        for (k, val) in [kept, picked, m0, m1].into_iter().enumerate() {
            let val = bits(f, val)?;
            let kk = c32(f, k as u32);
            let i = f.binary(BinOp::IAdd, at, kk)?;
            store_at(f, b[1], i, val)?;
        }
        Ok(())
    });
    let input = vec![NAN; 32];
    let out = run_both(
        &m,
        cfg(1, SubgroupSize::W32, Order::Forward),
        &resources(&input, 128),
    );
    let w = le_words(&out.buffers[1]);
    for li in 0..32usize {
        let row = &w[li * 4..li * 4 + 4];
        assert_eq!(
            row,
            &[2.0f32.to_bits(), NAN, NAN, 2.0f32.to_bits()],
            "lane {li}"
        );
    }
}

/// Any other use of poison traps: arithmetic, a comparison, a NaN test, a conversion, and a store
/// to `Function` memory (and, in every test above, the bitcast that stores it).
#[test]
fn every_other_use_of_poison_traps() {
    type Use = fn(&mut FunctionBuilder<'_>, Value, Value) -> BResult<Value>;
    let uses: [(&str, Use); 5] = [
        ("an addition", |f, r, x| {
            let s = f.binary(BinOp::FAdd, r, x)?;
            bits(f, s)
        }),
        ("a comparison", |f, r, x| {
            let lt = f.binary(BinOp::FOrdLessThan, r, x)?;
            let (one, zero) = (c32(f, 1), c32(f, 0));
            f.select(lt, one, zero)
        }),
        ("a NaN test", |f, r, _| {
            let nan = f.unary(UnOp::IsNan, r)?;
            let (one, zero) = (c32(f, 1), c32(f, 0));
            f.select(nan, one, zero)
        }),
        ("a conversion", |f, r, _| {
            let u32_ = u32_ty(f.module());
            f.convert(ConvOp::ConvertFToU, r, u32_)
        }),
        ("a store", |f, r, x| {
            let f32_ = f.module().ty(Type::Float { width: 32 })?;
            let var = f.local_var(f32_, None)?;
            let p = f.var_ptr(var)?;
            f.store(p, r, MemAccess::default())?;
            bits(f, x)
        }),
    ];
    for (what, use_) in uses {
        let m = kernel([32, 1, 1], 2, move |f, b| {
            let li = lid(f);
            let x = input(f, b[0], li)?;
            let r = f.group_arith(GroupArith::FMax, GroupMode::Reduce, x)?;
            let y = use_(f, r, x)?;
            store_at(f, b[1], li, y)
        });
        let input = vec![NAN; 32];
        let (kind, _) = trap(
            &m,
            cfg(1, SubgroupSize::W32, Order::Forward),
            resources(&input, 32),
        );
        assert_eq!(kind, TrapKind::Poison, "{what}");
    }
}
