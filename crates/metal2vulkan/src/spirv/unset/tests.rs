//! Which variables the pass gives an initializer: those a path reads before it stored them.

use super::*;
use crate::budget::Budget;
use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::carry::end_dead_carries;
use crate::spirv::error::BResult;
use crate::spirv::ir::{BinOp, ExecMode, ExecModel, MemAccess, Type};

fn c32(f: &mut FunctionBuilder<'_>, v: u32) -> Value {
    let c = f.u32_const(v).expect("constant");
    f.module().const_value(c).expect("value")
}

/// What stores the variable `v` before its load, or beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// One arm of an `if` before the load.
    OneArm,
    /// Both arms.
    BothArms,
    /// The block of the load, before it.
    Before,
    /// The block of the load, behind it.
    Behind,
    /// Each trip of a loop, behind that trip's load: only the first finds nothing.
    EarlierTrip,
    /// One arm of an `if` before the load, in each trip of a loop whose trips `spirv::carry` ends
    /// it at the top of.
    EachTrip,
    /// One arm of an `if`, a part of `v` alone.
    Part,
}

/// Whether the pass gives `v` its 0, in a module that stores it as `way` says and loads it once.
fn starts_at_zero(way: Way) -> bool {
    let mut b = ModuleBuilder::new();
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let u32_ = f.module().ty(Type::Int {
            width: 32,
            signed: false,
        })?;
        let v2 = f.module().ty(Type::Vector { elem: u32_, len: 2 })?;
        let z = f.u32_const(0)?;
        let i = f.local_var(u32_, Some(z))?;
        let v = f.local_var(v2, None)?;
        if way == Way::EachTrip {
            f.mark_trip_local(v)?;
        }
        let (ip, vp) = (f.var_ptr(i)?, f.var_ptr(v)?);
        let access = MemAccess::default();
        let t = f.load(ip, access)?;
        let (zero, three) = (c32(f, 0), c32(f, 3));
        let given = f.composite_construct(v2, &[t, zero])?;
        let store = move |f: &mut FunctionBuilder<'_>| match way {
            Way::Part => {
                let part = f.access_chain(vp, &[zero])?;
                f.store(part, t, access)
            }
            _ => f.store(vp, given, access),
        };
        match way {
            Way::OneArm | Way::BothArms | Way::Part => {
                let first = f.binary(BinOp::IEqual, t, zero)?;
                let arm = |stores: bool| -> crate::spirv::builder::constructs::ArmFn<'_, ()> {
                    Box::new(move |f, _| {
                        if stores {
                            store(f)?;
                        }
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    })
                };
                f.if_(&mut (), first, arm(true), Some(arm(way == Way::BothArms)))?;
                f.load(vp, access)?;
            }
            Way::Before => {
                store(f)?;
                f.load(vp, access)?;
            }
            Way::Behind => {
                f.load(vp, access)?;
                store(f)?;
            }
            Way::EarlierTrip | Way::EachTrip => f.loop_(
                &mut (),
                LoopSpec::default(),
                Box::new(move |f, _, lc| {
                    let t = f.load(ip, access)?;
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
                    if way == Way::EachTrip {
                        let first = f.binary(BinOp::IEqual, t, zero)?;
                        f.if_(
                            &mut (),
                            first,
                            Box::new(move |f, _| {
                                store(f)?;
                                Ok(ArmEnd::FallThrough(Vec::new()))
                            }),
                            None,
                        )?;
                    }
                    let w = f.load(vp, access)?;
                    let x = f.composite_extract(w, &[0])?;
                    let one = c32(f, 1);
                    let next = f.binary(BinOp::IAdd, x, one)?;
                    f.store(ip, next, access)?;
                    match way {
                        Way::EachTrip => Ok(()),
                        _ => store(f),
                    }
                }),
            )?,
        }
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
    let ended = end_dead_carries(&mut m, &mut meter).expect("the trips' ends");
    assert_eq!(ended == 1, way == Way::EachTrip, "{way:?}");
    let undefined = (m.blocks.iter().flat_map(|b| &b.insts))
        .filter(|node| matches!(node.inst, Inst::Undef))
        .count();
    assert_eq!(
        undefined, 0,
        "{way:?}: the end of a trip is no undefined value"
    );
    let kept = meter.ledger();
    let given = start_at_zero(&mut m, &mut meter).expect("pass");
    assert_eq!(
        meter.ledger(),
        kept,
        "{way:?}: what the pass held is released"
    );
    let started = m.vars.iter().filter(|v| v.init.is_some()).count();
    // The number the loop counts in has its own.
    assert_eq!(started, 1 + given as usize, "{way:?}");
    given == 1
}

#[test]
fn a_variable_a_path_reads_before_it_stored_it_starts_at_zero() {
    for (way, wanted) in [
        (Way::OneArm, true),
        (Way::BothArms, false),
        (Way::Before, false),
        (Way::Behind, true),
        (Way::EarlierTrip, true),
        (Way::EachTrip, false),
        (Way::Part, false),
    ] {
        assert_eq!(starts_at_zero(way), wanted, "{way:?}");
    }
}

/// The search counts what it reads of its table of blocks and variables, 16 words a unit, and looks
/// at a block again only where one before it changed: 2,048 variables, each stored in one arm of an
/// `if` before its load, cost less than 100 units a variable.
#[test]
fn many_variables_and_blocks_are_little_work() {
    const VARS: u32 = 2048;
    let mut b = ModuleBuilder::new();
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let u32_ = f.module().ty(Type::Int {
            width: 32,
            signed: false,
        })?;
        let zero = f.u32_const(0)?;
        let of = f.local_var(u32_, Some(zero))?;
        let of = f.var_ptr(of)?;
        let access = MemAccess::default();
        for k in 0..VARS {
            let v = f.local_var(u32_, None)?;
            let v = f.var_ptr(v)?;
            let (t, k) = (f.load(of, access)?, c32(f, k));
            let first = f.binary(BinOp::IEqual, t, k)?;
            let store = Box::new(move |f: &mut FunctionBuilder<'_>, _: &mut ()| {
                f.store(v, t, access)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            f.if_(&mut (), first, store, None)?;
            let read = f.load(v, access)?;
            f.store(of, read, access)?;
        }
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    let size = ExecMode::LocalSize { x: 1, y: 1, z: 1 };
    b.entry(ExecModel::GLCompute, main, vec![size])
        .expect("entry");
    let mut m = b.finalize().expect("finalize");
    let mut meter = Meter::new(&Budget::default());
    assert_eq!(start_at_zero(&mut m, &mut meter), Ok(VARS));
    let units = meter.work();
    assert!(units < u64::from(VARS) * 100, "{units} units");
}
