//! Which loads of shared memory the pass puts a barrier before.

use super::*;
use crate::budget::Budget;
use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ir::{AtomicOp, BinOp, ExecMode, ExecModel, MemAccess, Type};

fn c32(f: &mut FunctionBuilder<'_>, v: u32) -> Value {
    let c = f.u32_const(v).expect("constant");
    f.module().const_value(c).expect("value")
}

/// What an invocation does with a word of shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// Loads it, changes it, loads it.
    LoadedAgain,
    /// The same by atomic loads.
    AtomicLoads,
    /// Loads it, changes it twice, loads it twice.
    ChangedTwice,
    /// Loads it, changes it where a condition holds, loads it.
    ChangedInOneArm,
    /// Loads and changes it in each trip of a loop: the next trip loads it again.
    EachTrip,
    /// Loads it, calls a function that changes it, loads it.
    ChangedByACall,
    /// Loads the word beside it, changes it, loads it: the first load may be of both words.
    LoadedBeside,
    /// Changes it, then loads it.
    ChangedFirst,
    /// Loads it, changes it, stands at a barrier, loads it.
    Barrier,
    /// Loads it, changes another variable, loads it.
    AnotherVariable,
    /// Loads it twice, then changes it.
    LoadedBefore,
}

/// How many barriers the pass puts into a kernel that does `way`, each before a load.
fn barriers(way: Way) -> usize {
    let mut b = ModuleBuilder::new();
    let void = b.ty(Type::Void).expect("void");
    let uint = b.uint_ty(32).expect("uint");
    let len = b.u32_const(16).expect("length");
    let words = b
        .ty(Type::Array {
            elem: uint,
            len,
            stride: None,
        })
        .expect("array");
    let mut room = || {
        b.plain_global(StorageClass::Workgroup, words, None)
            .expect("a shared array")
    };
    let (own, other) = (room(), room());
    let helper = (way == Way::ChangedByACall).then(|| {
        let mut f = b.function(void).expect("a helper");
        let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
            let one = c32(f, 1);
            let base = f.module().global_value(own)?;
            let word = f.access_chain(base, &[one])?;
            f.atomic(
                AtomicOp::Or,
                word,
                Scope::Workgroup,
                Semantics::RELAXED,
                one,
            )?;
            f.ret(None)
        };
        body(&mut f).expect("the helper's body");
        f.finish().expect("finish")
    });
    let mut f = b.function(void).expect("function");
    let body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let (zero, one) = (c32(f, 0), c32(f, 1));
        let mut word = |global, at| -> BResult<Value> {
            let base = f.module().global_value(global)?;
            f.access_chain(base, &[at])
        };
        let (beside, own, other) = (word(own, zero)?, word(own, one)?, word(other, one)?);
        let load = move |f: &mut FunctionBuilder<'_>| match way {
            Way::AtomicLoads => f.atomic_load(own, Scope::Workgroup, Semantics::RELAXED),
            _ => f.load(own, MemAccess::default()),
        };
        let change = move |f: &mut FunctionBuilder<'_>| {
            let to = if way == Way::AnotherVariable {
                other
            } else {
                own
            };
            f.atomic(AtomicOp::Or, to, Scope::Workgroup, Semantics::RELAXED, one)
        };
        match way {
            Way::LoadedAgain | Way::AtomicLoads | Way::AnotherVariable => {
                load(f)?;
                change(f)?;
                load(f)?;
            }
            Way::ChangedTwice => {
                load(f)?;
                change(f)?;
                change(f)?;
                load(f)?;
                load(f)?;
            }
            Way::ChangedInOneArm => {
                let first = load(f)?;
                let holds = f.binary(BinOp::IEqual, first, one)?;
                f.if_(
                    &mut (),
                    holds,
                    Box::new(move |f, _| {
                        change(f)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    }),
                    None,
                )?;
                load(f)?;
            }
            Way::EachTrip => f.loop_(
                &mut (),
                LoopSpec::default(),
                Box::new(move |f, _, lc| {
                    let held = load(f)?;
                    let done = f.binary(BinOp::IEqual, held, one)?;
                    f.if_(
                        &mut (),
                        done,
                        Box::new(|f, _| {
                            lc.break_(f)?;
                            Ok(ArmEnd::Exits)
                        }),
                        None,
                    )?;
                    change(f)?;
                    Ok(())
                }),
            )?,
            Way::ChangedByACall => {
                load(f)?;
                if let Some(helper) = helper {
                    f.call(helper, &[])?;
                }
                load(f)?;
            }
            Way::LoadedBeside => {
                f.load(beside, MemAccess::default())?;
                change(f)?;
                load(f)?;
            }
            Way::ChangedFirst => {
                change(f)?;
                load(f)?;
            }
            Way::Barrier => {
                load(f)?;
                change(f)?;
                f.control_barrier(Scope::Workgroup, Scope::Workgroup, ORDER)?;
                load(f)?;
            }
            Way::LoadedBefore => {
                load(f)?;
                load(f)?;
                change(f)?;
            }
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
    let kept = meter.ledger();
    let put = fence_rereads(&mut m, &mut meter).expect("pass");
    assert_eq!(
        meter.ledger(),
        kept,
        "{way:?}: what the pass held is released"
    );
    let fences = |m: &TypedModule| {
        let pairs = m.blocks.iter().flat_map(|b| b.insts.windows(2));
        pairs
            .filter(|pair| {
                matches!(pair[0].inst, Inst::MemoryBarrier { mem, .. } if mem.scope == Scope::Subgroup)
                    && matches!(pair[1].inst, Inst::Load { .. } | Inst::AtomicLoad { .. })
            })
            .count()
    };
    assert_eq!(fences(&m), put as usize, "{way:?}");
    let again = fence_rereads(&mut m, &mut meter).expect("pass");
    assert_eq!(again, 0, "{way:?}: a load that has its barrier needs none");
    put as usize
}

#[test]
fn a_shared_word_loaded_again_behind_the_invocations_own_atomic_has_a_barrier() {
    for (way, wanted) in [
        (Way::LoadedAgain, 1),
        (Way::AtomicLoads, 1),
        (Way::ChangedTwice, 1),
        (Way::ChangedInOneArm, 1),
        (Way::EachTrip, 1),
        (Way::ChangedByACall, 1),
        (Way::LoadedBeside, 1),
        (Way::ChangedFirst, 0),
        (Way::Barrier, 0),
        (Way::AnotherVariable, 0),
        (Way::LoadedBefore, 0),
    ] {
        assert_eq!(barriers(way), wanted, "{way:?}");
    }
}
