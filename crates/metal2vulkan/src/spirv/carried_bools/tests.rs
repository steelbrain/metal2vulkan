//! Which variables the pass takes for carried by a loop, and what it makes of them.

use super::*;
use crate::budget::Budget;
use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ir::{ExecMode, ExecModel, MemAccess, UnOp};
use crate::spirv::verify::verify;

/// How the loop of [`loops`] uses its `bool` `v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// Each trip loads what the last one stored.
    Carried,
    /// The same of a vector of two.
    Lanes,
    /// The same with an initializer of `true`.
    Started,
    /// Each trip stores it before it loads it.
    EachTrip,
    /// One trip's arm stores it, and every trip loads it behind the arm.
    OneArm,
    /// The loop loads it alone.
    LoadedAlone,
    /// Volatile accesses.
    Volatile,
    /// A number and no `bool`.
    Number,
}

/// A module of one loop of three trips, whose `v` is used as `way` says.
fn loops(way: Way) -> TypedModule {
    let mut b = ModuleBuilder::new();
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let u32_ = f.module().ty(U32)?;
        let bool_ = f.module().ty(Type::Bool)?;
        let lanes = f.module().ty(Type::Vector {
            elem: bool_,
            len: 2,
        })?;
        let zero = f.u32_const(0)?;
        let i = f.local_var(u32_, Some(zero))?;
        let yes = f.module().constant(Constant::Scalar {
            ty: bool_,
            bits: ConstBits(1),
        })?;
        let (ty, init) = match way {
            Way::Lanes => (lanes, None),
            Way::Number => (u32_, None),
            Way::Started => (bool_, Some(yes)),
            _ => (bool_, None),
        };
        let v = f.local_var(ty, init)?;
        let (ip, vp) = (f.var_ptr(i)?, f.var_ptr(v)?);
        let c = |f: &mut FunctionBuilder<'_>, bits: u32| {
            let c = f.u32_const(bits)?;
            f.module().const_value(c)
        };
        let access = MemAccess {
            volatile: way == Way::Volatile,
            ..MemAccess::default()
        };
        let value = move |f: &mut FunctionBuilder<'_>, t: Value, k: u32| -> BResult<Value> {
            let k = f.u32_const(k)?;
            let k = f.module().const_value(k)?;
            match way {
                Way::Number => f.binary(BinOp::IAdd, t, k),
                Way::Lanes => {
                    let first = f.binary(BinOp::IEqual, t, k)?;
                    f.composite_construct(lanes, &[first, first])
                }
                _ => f.binary(BinOp::IEqual, t, k),
            }
        };
        if way != Way::Started {
            let start = c(f, 0)?;
            let first = value(f, start, 0)?;
            f.store(vp, first, access)?;
        }
        f.loop_(
            &mut (),
            LoopSpec::default(),
            Box::new(move |f, _, lc| {
                let t = f.load(ip, MemAccess::default())?;
                let three = c(f, 3)?;
                let done = f.binary(BinOp::UGreaterThanEqual, t, three)?;
                f.if_(
                    &mut (),
                    done,
                    Box::new(|f, _| {
                        lc.break_(f)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                let one = c(f, 1)?;
                let next = f.binary(BinOp::IAdd, t, one)?;
                match way {
                    Way::EachTrip => {
                        let w = value(f, t, 1)?;
                        f.store(vp, w, access)?;
                        f.load(vp, access)?;
                    }
                    Way::OneArm => {
                        let second = f.binary(BinOp::IEqual, t, one)?;
                        f.if_(
                            &mut (),
                            second,
                            Box::new(move |f, _| {
                                let w = value(f, t, 1)?;
                                f.store(vp, w, access)?;
                                Ok(ArmEnd::FallThrough(Vec::new()))
                            }),
                            None,
                        )?;
                        f.load(vp, access)?;
                    }
                    Way::LoadedAlone => {
                        f.load(vp, access)?;
                    }
                    _ => {
                        let held = f.load(vp, access)?;
                        let w = match way {
                            Way::Number => f.binary(BinOp::IAdd, held, one)?,
                            _ => f.unary(UnOp::LogicalNot, held)?,
                        };
                        f.store(vp, w, access)?;
                        f.load(vp, access)?;
                    }
                }
                f.store(ip, next, MemAccess::default())
            }),
        )?;
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    b.finalize().expect("finalize")
}

#[test]
fn a_bool_that_a_loop_carries_is_a_number() {
    let p = crate::pipeline::testing::profile("intel-irisxe-rplp-anv").expect("profile");
    for (way, wanted) in [
        (Way::Carried, 1),
        (Way::Lanes, 1),
        (Way::Started, 1),
        (Way::EachTrip, 0),
        (Way::OneArm, 1),
        (Way::LoadedAlone, 0),
        (Way::Volatile, 0),
        (Way::Number, 0),
    ] {
        let mut m = loops(way);
        let before = format!("{m:?}");
        let mut meter = Meter::new(&Budget::default());
        let kept = meter.ledger();
        let changed = keep_as_numbers(&mut m, &mut meter).expect("pass");
        assert_eq!(changed, wanted, "{way:?}");
        assert_eq!(
            meter.ledger(),
            kept,
            "{way:?}: what the pass held is released"
        );
        if wanted == 0 {
            assert_eq!(format!("{m:?}"), before, "{way:?}");
            continue;
        }
        m.rederive().expect("rederive");
        verify(&m, &p, &mut meter).unwrap_or_else(|e| panic!("{way:?}: {e}"));
        let again = keep_as_numbers(&mut m, &mut meter).expect("pass");
        assert_eq!(again, 0, "{way:?}: nothing is left for a second run");
        let started = m.vars.iter().filter_map(|v| v.init);
        let on = started.filter(|&init| {
            matches!(&m.consts.get(init).expect("a constant").kind,
                ConstKind::Plain(Constant::Scalar { bits, .. }) if bits.0 == u64::from(ON))
        });
        assert_eq!(on.count() == 1, way == Way::Started, "{way:?}");
    }
}

/// The search counts what it reads of its table of blocks and variables, 16 words a unit: 2,048
/// variables that one loop carries cost less than 100 units a variable.
#[test]
fn many_variables_are_little_work() {
    const VARS: u32 = 2048;
    let mut b = ModuleBuilder::new();
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let bool_ = f.module().ty(Type::Bool)?;
        let no = f.module().constant(Constant::Null { ty: bool_ })?;
        let mut vars = Vec::new();
        for _ in 0..VARS {
            let v = f.local_var(bool_, Some(no))?;
            vars.push(f.var_ptr(v)?);
        }
        let access = MemAccess::default();
        f.loop_(
            &mut (),
            LoopSpec::default(),
            Box::new(move |f, _, lc| {
                for &v in &vars {
                    let held = f.load(v, access)?;
                    let next = f.unary(UnOp::LogicalNot, held)?;
                    f.store(v, next, access)?;
                    f.if_(
                        &mut (),
                        held,
                        Box::new(|f, _| {
                            lc.break_(f)?;
                            Ok(ArmEnd::Exits)
                        }),
                        None,
                    )?;
                }
                Ok(())
            }),
        )?;
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    let mut m = b.finalize().expect("finalize");
    let mut meter = Meter::new(&Budget::default());
    let before = meter.work();
    let changed = keep_as_numbers(&mut m, &mut meter).expect("pass");
    assert_eq!(changed, VARS);
    let units = meter.work() - before;
    assert!(units < u64::from(VARS) * 100, "{units} units");
}
