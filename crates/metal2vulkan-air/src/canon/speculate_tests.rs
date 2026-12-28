//! The branches Metal's backend speculates, over bodies built with the typed test builder: the
//! shapes measured on the M3 Max (macOS 27.0.1), and what `expand` makes of them.

use super::speculate::{decisions, expand, Decision, Of};
use super::tests::air_call;
use crate::budget::tests::meter;
use crate::budget::{Budget, Meter};
use crate::error::{Error, Limit};
use crate::graph::{Cfg, DomTree};
use crate::ir::build::{FunctionBuilder, ModuleBuilder};
use crate::ir::{
    AddrSpace, Arena, BinOp, BlockId, Body, Const, ConstTable, FastMath, FuncId, Function, InstId,
    InstKind, IntPredicate, Param, Type, TypeId, TypeTable, Value,
};

/// The types a body uses.
struct Types {
    void: TypeId,
    i1: TypeId,
    i32t: TypeId,
}

/// A body of `fn(i32 t, ptr addrspace(1) out, ptr addrspace(2) k)` that `build` writes, `k` a
/// `constant` reference of 4 bytes, with its type table and parameter types.
struct Built {
    body: Body,
    types: TypeTable,
    consts: ConstTable,
    param_tys: Vec<TypeId>,
}

impl Built {
    /// The parameters' attributes: `k` dereferenceable for its 4 bytes.
    fn params(&self) -> Vec<Param> {
        let mut params = vec![Param::default(); self.param_tys.len()];
        if let Some(k) = params.get_mut(2) {
            k.attrs.dereferenceable = Some(4);
        }
        params
    }

    fn of<'a>(&'a self, params: &'a [Param], funcs: &'a Arena<FuncId, Function>) -> Of<'a> {
        Of {
            param_tys: &self.param_tys,
            params,
            attrs: None,
            funcs,
        }
    }

    fn decisions(&self) -> Vec<Decision> {
        let mut m = meter();
        let (params, funcs) = (self.params(), Arena::default());
        decisions(
            &self.body,
            (&self.types, &self.consts),
            self.of(&params, &funcs),
            &mut m,
        )
        .unwrap()
        .into_values()
        .collect()
    }

    fn expanded(self) -> Body {
        self.expanded_noting().0
    }

    /// The expanded body and whether `expand` reports a branch of a group operation no
    /// measurement decides.
    fn expanded_noting(self) -> (Body, bool) {
        self.expanded_under(&mut meter()).unwrap()
    }

    fn expanded_under(self, m: &mut Meter) -> Result<(Body, bool), Error> {
        let (params, funcs) = (self.params(), Arena::default());
        let of = Of {
            param_tys: &self.param_tys,
            params: &params,
            attrs: None,
            funcs: &funcs,
        };
        expand(self.body, (&self.types, &self.consts), of, m)
    }
}

fn built(build: impl FnOnce(&mut FunctionBuilder<'_>, &Types)) -> Built {
    let mut m = ModuleBuilder::new();
    let types = Types {
        void: m.void(),
        i1: m.int(1),
        i32t: m.int(32),
    };
    let dev = m.ptr(AddrSpace::Device);
    let cst = m.ptr(AddrSpace::Constant);
    let fty = m.fn_ty(types.void, &[types.i32t, dev, cst]);
    let mut f = m.define("f", fty);
    build(&mut f, &types);
    let id = f.finish();
    let parts = m.finish_parts().expect("body");
    let body = parts
        .funcs
        .get(id)
        .and_then(|func| func.body.as_deref().cloned())
        .expect("a defined body");
    let fty = parts.funcs.get(id).map(|f| f.ty).expect("the function");
    let Some(Type::Function { params, .. }) = parts.types.get(fty) else {
        panic!("a function type");
    };
    let param_tys = params.to_vec();
    Built {
        body,
        types: parts.types,
        consts: parts.consts,
        param_tys,
    }
}

fn first(f: &mut FunctionBuilder<'_>, t: &Types, x: Value) -> Value {
    air_call(f, "air.quad_broadcast_first.u.i32", t.i32t, &[t.i32t], &[x])
}

fn quad_sum(f: &mut FunctionBuilder<'_>, t: &Types, x: Value) -> Value {
    air_call(f, "air.quad_sum.u.i32", t.i32t, &[t.i32t], &[x])
}

/// `t % 3 == 0`.
fn skips(f: &mut FunctionBuilder<'_>, t: &Types) -> Value {
    let three = f.module().const_int(t.i32t, 3);
    let zero = f.module().const_int(t.i32t, 0);
    let r = f.bin(BinOp::URem, f.arg(0), three);
    f.push(t.i1, InstKind::icmp(IntPredicate::Eq, r, zero))
}

/// `10 t + 1` then `n` more instructions (alternately `^ t` and `+ t`): `n + 2` in all.
fn chain(f: &mut FunctionBuilder<'_>, t: &Types, n: usize) -> Value {
    let ten = f.module().const_int(t.i32t, 10);
    let one = f.module().const_int(t.i32t, 1);
    let x = f.bin(BinOp::Mul, f.arg(0), ten);
    let mut x = f.bin(BinOp::Or, x, one);
    for k in 0..n {
        let op = match k % 2 {
            0 => BinOp::Xor,
            _ => BinOp::Add,
        };
        x = f.bin(op, x, f.arg(0));
    }
    x
}

fn phi(f: &mut FunctionBuilder<'_>, t: &Types, incoming: &[(Value, BlockId)]) -> Value {
    f.push(
        t.i32t,
        InstKind::Phi {
            incoming: incoming.into(),
            fmf: FastMath::NONE,
        },
    )
}

/// `out[t] = v`.
fn store_out(f: &mut FunctionBuilder<'_>, t: &Types, v: Value) {
    let p = gep_out(f, t);
    f.push_void(InstKind::store(v, p, None));
}

fn gep_out(f: &mut FunctionBuilder<'_>, t: &Types) -> Value {
    let dev = f.module().ptr(AddrSpace::Device);
    f.push(
        dev,
        InstKind::Gep {
            src_ty: t.i32t,
            base: f.arg(1),
            indices: Box::new([f.arg(0)]),
            inbounds: true,
        },
    )
}

/// `x` through lane 0 of a vector: two instructions no measurement covers.
fn lane(f: &mut FunctionBuilder<'_>, t: &Types, x: Value) -> Value {
    let pair = f.module().vector(t.i32t, 2);
    let zeros = Value::Const(f.module().constant(pair, Const::Null));
    let idx = f.module().const_int(t.i32t, 0);
    let (vec, elt) = (zeros, x);
    let vec = f.push(pair, InstKind::InsertElement { vec, elt, idx });
    f.push(t.i32t, InstKind::ExtractElement { vec, idx })
}

/// `r = 7777; if (t % 3 != 0) r = arm(); out[t] = r;`, the arm a block of its own.
fn triangle(arm: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> Built {
    built(|f, t| {
        let entry = BlockId::new(0);
        let a = f.block();
        let join = f.block();
        let c = skips(f, t);
        f.cond_br(c, join, a);
        f.switch_to(a);
        let v = arm(f, t);
        f.br(join);
        f.switch_to(join);
        let k = f.module().const_int(t.i32t, 7777);
        let r = phi(f, t, &[(v, a), (k, entry)]);
        store_out(f, t, r);
        f.ret(None);
    })
}

/// `if (t % 3 != 0) r = arm_false(); else r = arm_true(); out[t] = r;`
fn diamond(
    on_true: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value,
    on_false: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value,
) -> Built {
    built(|f, t| {
        let a = f.block();
        let b = f.block();
        let join = f.block();
        let c = skips(f, t);
        f.cond_br(c, a, b);
        f.switch_to(a);
        let va = on_true(f, t);
        f.br(join);
        f.switch_to(b);
        let vb = on_false(f, t);
        f.br(join);
        f.switch_to(join);
        let r = phi(f, t, &[(va, a), (vb, b)]);
        store_out(f, t, r);
        f.ret(None);
    })
}

/// The kinds of `body`'s terminators that branch on a condition.
fn conditional_branches(body: &Body) -> usize {
    body.blocks
        .iter()
        .filter(|&(b, _)| {
            matches!(
                body.terminator(b).map(|i| &i.kind),
                Some(InstKind::CondBr { .. })
            )
        })
        .count()
}

/// The number of `body`'s PHIs and selects.
fn phis_and_selects(body: &Body) -> (usize, usize) {
    let mut out = (0, 0);
    for (_, i) in body.insts.iter() {
        match i.kind {
            InstKind::Phi { .. } => out.0 += 1,
            InstKind::Select { .. } => out.1 += 1,
            _ => {}
        }
    }
    out
}

/// Every operand is defined where its use runs: in a block that dominates the use's (a PHI's
/// entry: its incoming block), earlier in the same block.
fn assert_defined_at_uses(body: &Body) {
    let mut m = meter();
    let cfg = Cfg::build(body, &mut m).unwrap();
    let dom = DomTree::compute(&cfg, &mut m).unwrap();
    let block_of = |id: InstId| {
        body.blocks
            .iter()
            .find(|(b, _)| body.block_insts(*b).any(|(i, _)| i == id))
            .map(|(b, _)| b)
            .expect("an instruction in a block")
    };
    for (b, _) in body.blocks.iter() {
        for (id, inst) in body.block_insts(b) {
            let check = |v: Value, at: BlockId, same_block: bool| {
                if let Value::Inst(d) = v {
                    let db = block_of(d);
                    assert!(dom.dominates(db, at), "{d:?} does not dominate {id:?}");
                    if same_block && db == at {
                        assert!(d.raw() < id.raw(), "{d:?} follows its use {id:?}");
                    }
                }
            };
            match &inst.kind {
                InstKind::Phi { incoming, .. } => {
                    for &(v, from) in incoming {
                        check(v, from, false);
                    }
                }
                kind => kind.for_each_value(|v| check(v, b, true)),
            }
        }
    }
}

/// The authored kernel's shape: `quad_broadcast_first` of `10 t + 1` in an arm that joins
/// through a PHI. Metal runs the arm in every lane of the branch's block: the branch becomes a
/// jump into the arm, and the PHI a select on the condition, the arm's value where it is false.
#[test]
fn a_quad_broadcast_first_in_a_short_arm_runs_in_every_lane_of_the_branch() {
    let b = triangle(|f, t| {
        let x = chain(f, t, 0);
        first(f, t, x)
    });
    assert_eq!(b.decisions(), [Decision::Speculated]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 0);
    assert_eq!(phis_and_selects(&body), (0, 1));
    let select = body
        .insts
        .iter()
        .find_map(|(_, i)| match i.kind {
            InstKind::Select { t, f, .. } => Some((t, f)),
            _ => None,
        })
        .expect("a select");
    assert!(matches!(select.0, Value::Const(_)), "{select:?}");
    assert!(matches!(select.1, Value::Inst(_)), "{select:?}");
    assert_defined_at_uses(&body);
}

/// A quad reduction keeps its arm (and the arm's other operations keep its lanes too): the body
/// is left as it is.
#[test]
fn a_quad_reduction_keeps_its_arm() {
    let b = triangle(|f, t| {
        let x = chain(f, t, 0);
        let y = first(f, t, x);
        let s = quad_sum(f, t, x);
        f.bin(BinOp::Add, y, s)
    });
    assert_eq!(b.decisions(), [Decision::Kept]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 1);
    assert_eq!(phis_and_selects(&body), (1, 0));
}

/// The load of `k`, a `constant` reference, then `+ t`.
fn read_k(f: &mut FunctionBuilder<'_>, t: &Types) -> Value {
    let x = f.push(t.i32t, InstKind::load(f.arg(2), None));
    f.bin(BinOp::Add, x, f.arg(0))
}

/// Whether each load of `body` is speculative, in layout order.
fn speculative_loads(body: &Body) -> Vec<bool> {
    body.insts
        .iter()
        .filter_map(|(_, i)| match i.kind {
            InstKind::Load { speculative, .. } => Some(speculative),
            _ => None,
        })
        .collect()
}

/// A `constant` reference's load in a speculated arm runs in every lane of the branch's block,
/// where the program ran it in the arm's lanes alone: it is marked speculative, so lowering
/// contains it where the reference is bound shorter than the load or not at all. An arm that keeps
/// its lanes keeps its load as it is.
#[test]
fn a_constant_reference_load_of_a_speculated_arm_is_speculative() {
    let b = triangle(|f, t| {
        let x = read_k(f, t);
        first(f, t, x)
    });
    assert_eq!(b.decisions(), [Decision::Speculated]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 0);
    assert_eq!(speculative_loads(&body), [true]);
    let b = triangle(|f, t| {
        let x = read_k(f, t);
        let y = first(f, t, x);
        let s = quad_sum(f, t, x);
        f.bin(BinOp::Add, y, s)
    });
    assert_eq!(b.decisions(), [Decision::Kept]);
    assert_eq!(speculative_loads(&b.expanded()), [false]);
}

/// A device read keeps its arm.
#[test]
fn a_device_read_keeps_its_arm() {
    let b = triangle(|f, t| {
        let p = gep_out(f, t);
        let x = f.push(t.i32t, InstKind::load(p, None));
        first(f, t, x)
    });
    assert_eq!(b.decisions(), [Decision::Kept]);
    assert_eq!(conditional_branches(&b.expanded()), 1);
}

/// One arm: up to 25 instructions speculated, 26 not.
#[test]
fn one_arm_speculates_up_to_twenty_five_instructions() {
    for (n, decision) in [(25, Decision::Speculated), (26, Decision::Kept)] {
        // `chain` makes `k + 2`, and the call one more.
        let b = triangle(|f, t| {
            let x = chain(f, t, n - 3);
            first(f, t, x)
        });
        assert_eq!(b.decisions(), [decision], "{n}");
        let branches = b.expanded();
        assert_eq!(
            conditional_branches(&branches),
            usize::from(decision == Decision::Kept),
            "{n}"
        );
    }
}

/// An arm holding a kind the budget was not measured with (here a quad vote and a select of a
/// constant) is speculated up to 21 instructions, as the M3 Max speculates such an arm of 21 (a
/// divergent arm of quad votes, 16-bit masks and casts); from 22 to 25 it is unknown and left (the
/// M3 Max keeps such an arm of 25, `a3_quad_votes_divergent`'s), and past 25 it is kept. An arm of
/// the budget's own kinds is speculated up to 25.
#[test]
fn an_arm_of_other_kinds_is_known_speculated_up_to_twenty_one() {
    // `chain` makes `k + 2`; the comparison, the vote and the select three more.
    let voting = |n: usize| {
        triangle(move |f, t| {
            let x = chain(f, t, n - 5);
            let nine = f.module().const_int(t.i32t, 9);
            let c = f.push(t.i1, InstKind::icmp(IntPredicate::Ne, x, nine));
            let v = air_call(f, "air.quad_all", t.i1, &[t.i1], &[c]);
            let seven = f.module().const_int(t.i32t, 7);
            f.push(t.i32t, InstKind::select(v, x, seven))
        })
    };
    for (n, decision) in [
        (21, Decision::Speculated),
        (22, Decision::Unknown),
        (25, Decision::Unknown),
        (26, Decision::Kept),
    ] {
        let b = voting(n);
        assert_eq!(b.decisions(), [decision], "{n}");
        assert_eq!(
            conditional_branches(&b.expanded()),
            usize::from(decision != Decision::Speculated),
            "{n}"
        );
    }
}

/// Two arms: up to 25 together; beside an arm on the condition's true edge of at most 3
/// instructions and no call, up to 25 in the other; an arm of at most 3 with a call on the false
/// edge is not exempt; the two shapes no probe covers are unknown and left.
#[test]
fn two_arms_count_together_but_a_small_true_arm() {
    let plain = |n: usize| {
        move |f: &mut FunctionBuilder<'_>, t: &Types| {
            let seven = f.module().const_int(t.i32t, 7000);
            let mut y = f.bin(BinOp::Add, f.arg(0), seven);
            for k in 1..n {
                let op = match k % 2 {
                    0 => BinOp::Add,
                    _ => BinOp::Xor,
                };
                y = f.bin(op, y, f.arg(0));
            }
            y
        }
    };
    let op = |n: usize| {
        move |f: &mut FunctionBuilder<'_>, t: &Types| {
            let x = chain(f, t, n - 3);
            first(f, t, x)
        }
    };
    let only = |n: usize| {
        move |f: &mut FunctionBuilder<'_>, t: &Types| {
            let _ = n;
            first(f, t, f.arg(0))
        }
    };
    // (the true edge's arm, the false edge's arm): measured.
    assert_eq!(
        diamond(plain(10), op(13)).decisions(),
        [Decision::Speculated]
    );
    assert_eq!(
        diamond(plain(16), op(9)).decisions(),
        [Decision::Speculated]
    );
    assert_eq!(diamond(plain(13), op(13)).decisions(), [Decision::Kept]);
    assert_eq!(diamond(plain(4), op(22)).decisions(), [Decision::Kept]);
    assert_eq!(
        diamond(plain(3), op(25)).decisions(),
        [Decision::Speculated]
    );
    assert_eq!(
        diamond(plain(1), op(25)).decisions(),
        [Decision::Speculated]
    );
    assert_eq!(diamond(plain(3), op(26)).decisions(), [Decision::Kept]);
    assert_eq!(diamond(plain(25), only(1)).decisions(), [Decision::Kept]);
    assert_eq!(
        diamond(plain(24), only(1)).decisions(),
        [Decision::Speculated]
    );
    // Unmeasured: a small arm without a call on the false edge, past 25 together.
    let unknown = diamond(op(25), plain(3));
    assert_eq!(unknown.decisions(), [Decision::Unknown]);
    assert_eq!(conditional_branches(&unknown.expanded()), 1);
    // Speculated: the arms run one after the other, the true edge's first.
    let body = diamond(plain(3), op(25)).expanded();
    assert_eq!(conditional_branches(&body), 0);
    assert_eq!(phis_and_selects(&body), (0, 1));
    assert_defined_at_uses(&body);
}

/// `out[t] = 7777; if (t % 3 != 0) out[t] = quad_broadcast_first(10 t + 1);`: the arm's store
/// repeats the branch's block's last store to its pointer. Metal speculates it: the arm's store
/// becomes the chosen value, which the branch's block's store, moved to where the arms join,
/// stores.
#[test]
fn a_store_repeating_the_branchs_store_stores_the_chosen_value() {
    let b = built(|f, t| {
        let a = f.block();
        let join = f.block();
        let p = gep_out(f, t);
        let k = f.module().const_int(t.i32t, 7777);
        f.push_void(InstKind::store(k, p, None));
        let c = skips(f, t);
        f.cond_br(c, join, a);
        f.switch_to(a);
        let x = chain(f, t, 0);
        let v = first(f, t, x);
        f.push_void(InstKind::store(v, p, None));
        f.br(join);
        f.switch_to(join);
        f.ret(None);
    });
    assert_eq!(b.decisions(), [Decision::Speculated]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 0);
    let stores: Vec<(BlockId, Value)> = body
        .blocks
        .iter()
        .flat_map(|(blk, _)| {
            body.block_insts(blk)
                .filter_map(move |(_, i)| match i.kind {
                    InstKind::Store { val, .. } => Some((blk, val)),
                    _ => None,
                })
        })
        .collect();
    assert_eq!(stores.len(), 1, "{stores:?}");
    let Value::Inst(chosen) = stores[0].1 else {
        panic!("{stores:?}");
    };
    let chosen = body.insts.get(chosen).expect("the chosen value");
    let InstKind::Select {
        f: Value::Inst(arm),
        ..
    } = chosen.kind
    else {
        panic!("{chosen:?}");
    };
    assert_eq!(body.insts.get(arm).map(|i| i.ty), Some(chosen.ty));
    assert_defined_at_uses(&body);
}

/// A store to another pointer keeps its arm.
#[test]
fn a_store_to_another_pointer_keeps_its_arm() {
    let b = built(|f, t| {
        let a = f.block();
        let join = f.block();
        let c = skips(f, t);
        f.cond_br(c, join, a);
        f.switch_to(a);
        let x = chain(f, t, 0);
        let v = first(f, t, x);
        store_out(f, t, v);
        f.br(join);
        f.switch_to(join);
        f.ret(None);
    });
    assert_eq!(b.decisions(), [Decision::Kept]);
}

/// A short branch inside an arm folds first and counts with the arm it joins: both become jumps.
#[test]
fn a_short_branch_inside_an_arm_folds_with_it() {
    let b = built(|f, t| {
        let entry = BlockId::new(0);
        let outer = f.block();
        let inner = f.block();
        let rejoin = f.block();
        let join = f.block();
        let c = skips(f, t);
        f.cond_br(c, join, outer);
        f.switch_to(outer);
        let three = f.module().const_int(t.i32t, 3);
        let zero = f.module().const_int(t.i32t, 0);
        let q = f.bin(BinOp::And, f.arg(0), three);
        let d = f.push(t.i1, InstKind::icmp(IntPredicate::Eq, q, zero));
        f.cond_br(d, rejoin, inner);
        f.switch_to(inner);
        let w = f.bin(BinOp::Mul, q, q);
        f.br(rejoin);
        f.switch_to(rejoin);
        let s = phi(f, t, &[(zero, outer), (w, inner)]);
        let x = chain(f, t, 0);
        let x = f.bin(BinOp::Add, x, s);
        let v = first(f, t, x);
        f.br(join);
        f.switch_to(join);
        let k = f.module().const_int(t.i32t, 7777);
        let r = phi(f, t, &[(v, rejoin), (k, entry)]);
        store_out(f, t, r);
        f.ret(None);
    });
    let mut d = b.decisions();
    d.sort_by_key(|d| *d as u8);
    assert_eq!(d, [Decision::Speculated, Decision::Speculated]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 0);
    assert_eq!(phis_and_selects(&body), (0, 2));
    assert_defined_at_uses(&body);
}

/// An arm without a group operation that answers differently is left as it is, speculated or
/// not: only the operations Metal's speculation changes move.
#[test]
fn an_arm_without_such_an_operation_is_left() {
    let b = triangle(|f, t| chain(f, t, 3));
    assert_eq!(b.decisions(), [Decision::Speculated]);
    assert_eq!(conditional_branches(&b.expanded()), 1);
}

/// A body with no such operation costs `expand` no work unit: it folds no branch of it.
#[test]
fn a_body_without_such_an_operation_is_not_analysed() {
    let under = |b: Built| {
        let mut m = Meter::with_caps(&Budget::default(), 0, u64::MAX);
        b.expanded_under(&mut m).map(|(_, unmeasured)| unmeasured)
    };
    assert_eq!(under(triangle(|f, t| chain(f, t, 3))), Ok(false));
    let grouped = under(triangle(|f, t| {
        let x = chain(f, t, 3);
        first(f, t, x)
    }));
    assert_eq!(grouped, Err(Error::LimitExceeded(Limit::WorkUnits)));
}

/// A vector operation in the arm: no measurement covers its count, so the arm is left.
#[test]
fn an_unmeasured_instruction_leaves_the_arm() {
    let b = triangle(|f, t| {
        let x = chain(f, t, 0);
        let x = lane(f, t, x);
        first(f, t, x)
    });
    assert_eq!(b.decisions(), [Decision::Unknown]);
    assert_eq!(conditional_branches(&b.expanded()), 1);
}

/// An address computation in the arm that nothing reads, as SCCP leaves one whose load it folded:
/// Metal's compiler has none left, so the arm is speculated as without it, and it goes.
#[test]
fn a_value_nothing_reads_leaves_the_arm_measured() {
    let b = triangle(|f, t| {
        gep_out(f, t);
        let x = chain(f, t, 0);
        first(f, t, x)
    });
    assert_eq!(b.decisions(), [Decision::Speculated]);
    let body = b.expanded();
    assert_eq!(conditional_branches(&body), 0);
    let addresses = body.insts.values();
    let addresses = addresses.filter(|i| matches!(i.kind, InstKind::Gep { .. }));
    assert_eq!(addresses.count(), 1, "the store's own address alone");
    assert_defined_at_uses(&body);
}

/// An integer division by a variable in the arm: speculated, it would divide by zero where the
/// condition guarded it, which SPIR-V leaves undefined, so the arm is left.
#[test]
fn a_division_by_a_variable_leaves_the_arm() {
    let b = triangle(|f, t| {
        let x = chain(f, t, 0);
        let q = f.bin(BinOp::UDiv, x, f.arg(0));
        first(f, t, q)
    });
    assert_eq!(b.decisions(), [Decision::Unknown]);
    assert_eq!(conditional_branches(&b.expanded()), 1);
}

/// `expand` reports a branch no measurement decides exactly where its arms hold a group operation
/// that answers over the branch's block's lanes when speculated (the entry's
/// `unmeasured_speculation`, its pipeline's `PrecisionNote::UnmeasuredGroupSpeculation`): an
/// unmeasured instruction, an integer division by a variable, or an unmeasured diamond beside
/// `quad_broadcast_first`; not that operation in an arm Metal was measured to speculate or keep,
/// nor an unmeasured arm without it.
#[test]
fn only_an_unmeasured_branch_of_a_group_operation_is_reported() {
    let unmeasured_first = triangle(|f, t| {
        let x = chain(f, t, 0);
        let x = lane(f, t, x);
        first(f, t, x)
    });
    let divided_first = triangle(|f, t| {
        let x = chain(f, t, 0);
        let q = f.bin(BinOp::UDiv, x, f.arg(0));
        first(f, t, q)
    });
    // A small arm without a call on the false edge, past 25 together: no probe covers it.
    let diamond_first = diamond(
        |f, t| {
            let x = chain(f, t, 22);
            first(f, t, x)
        },
        |f, t| chain(f, t, 1),
    );
    for (what, b) in [
        ("an unmeasured instruction", unmeasured_first),
        ("a division by a variable", divided_first),
        ("an unmeasured diamond", diamond_first),
    ] {
        assert_eq!(b.decisions(), [Decision::Unknown], "{what}");
        let (body, reported) = b.expanded_noting();
        assert!(reported, "{what}: not reported");
        assert_eq!(conditional_branches(&body), 1, "{what}: the branch kept");
    }
    let speculated = triangle(|f, t| {
        let x = chain(f, t, 0);
        first(f, t, x)
    });
    let kept = triangle(|f, t| {
        let x = chain(f, t, 0);
        quad_sum(f, t, x)
    });
    let unmeasured_plain = triangle(|f, t| {
        let x = chain(f, t, 0);
        lane(f, t, x)
    });
    for (what, b, decision) in [
        ("a measured arm", speculated, Decision::Speculated),
        ("a kept arm", kept, Decision::Kept),
        ("no group operation", unmeasured_plain, Decision::Unknown),
    ] {
        assert_eq!(b.decisions(), [decision], "{what}");
        assert!(!b.expanded_noting().1, "{what}: reported");
    }
}

/// An arm beside an empty one, as unoptimized code writes `c ? f(x) : 7777`: one instruction more
/// than an arm alone, and unknown up to the 29 that are not.
#[test]
fn an_arm_beside_an_empty_one_takes_one_instruction_more() {
    let of = |n: usize| {
        diamond(
            move |f, t| {
                let x = chain(f, t, n - 3);
                first(f, t, x)
            },
            |f, t| f.module().const_int(t.i32t, 7777),
        )
    };
    assert_eq!(of(26).decisions(), [Decision::Speculated]);
    assert_eq!(of(27).decisions(), [Decision::Unknown]);
    assert_eq!(of(28).decisions(), [Decision::Unknown]);
    assert_eq!(of(29).decisions(), [Decision::Kept]);
}

/// `r = 1; if (a) { r = arm(0); if (b) r = arm(1); } out[t] = r;`, both branches' other ways going to
/// the one block that ends them all.
fn nested(arm: impl Fn(&mut FunctionBuilder<'_>, &Types, usize) -> Value) -> Built {
    built(|f, t| {
        let entry = BlockId::new(0);
        let outer = f.block();
        let inner = f.block();
        let join = f.block();
        let c = skips(f, t);
        let three = f.module().const_int(t.i32t, 3);
        let zero = f.module().const_int(t.i32t, 0);
        let q = f.bin(BinOp::And, f.arg(0), three);
        let d = f.push(t.i1, InstKind::icmp(IntPredicate::Eq, q, zero));
        f.cond_br(c, join, outer);
        f.switch_to(outer);
        let v = arm(f, t, 0);
        f.cond_br(d, join, inner);
        f.switch_to(inner);
        let w = arm(f, t, 1);
        f.br(join);
        f.switch_to(join);
        let one = f.module().const_int(t.i32t, 1);
        let r = phi(f, t, &[(one, entry), (v, outer), (w, inner)]);
        store_out(f, t, r);
        f.ret(None);
    })
}

/// Branches that end in one block all together: Metal speculates the inner one, then the outer one
/// with it.
#[test]
fn branches_that_end_in_one_block_fold_from_the_inside() {
    let (body, noted) = nested(|f, t, _| first(f, t, f.arg(0))).expanded_noting();
    assert!(!noted);
    assert_eq!(conditional_branches(&body), 0);
    assert_eq!(phis_and_selects(&body), (0, 2));
    assert_defined_at_uses(&body);
    // The inner branch alone, where the outer one's arm holds what is never speculated.
    let kept = nested(|f, t, n| match n {
        0 => quad_sum(f, t, f.arg(0)),
        _ => first(f, t, f.arg(0)),
    });
    let (body, noted) = kept.expanded_noting();
    assert!(!noted);
    assert_eq!(conditional_branches(&body), 1);
    assert_eq!(phis_and_selects(&body), (1, 1));
    assert_defined_at_uses(&body);
}

/// Past the 13 instructions such arms were measured with together, theirs is unknown: the outer branch
/// stays as it is, and the entry says so.
#[test]
fn longer_branches_that_end_in_one_block_are_noted() {
    let (body, noted) = nested(|f, t, _| {
        let x = chain(f, t, 5);
        first(f, t, x)
    })
    .expanded_noting();
    assert!(noted);
    assert_eq!(phis_and_selects(&body), (1, 1));
    assert_eq!(conditional_branches(&body), 1);
    assert_defined_at_uses(&body);
}

/// Two arms that end where a third way does: no measurement.
#[test]
fn two_arms_that_end_where_another_way_does_are_noted() {
    let b = built(|f, t| {
        let entry = BlockId::new(0);
        let outer = f.block();
        let [a, b] = [f.block(), f.block()];
        let join = f.block();
        let c = skips(f, t);
        let zero = f.module().const_int(t.i32t, 0);
        let d = f.push(t.i1, InstKind::icmp(IntPredicate::Eq, f.arg(0), zero));
        f.cond_br(c, join, outer);
        f.switch_to(outer);
        f.cond_br(d, a, b);
        f.switch_to(a);
        let v = first(f, t, f.arg(0));
        f.br(join);
        f.switch_to(b);
        let w = chain(f, t, 0);
        f.br(join);
        f.switch_to(join);
        let r = phi(f, t, &[(zero, entry), (v, a), (w, b)]);
        store_out(f, t, r);
        f.ret(None);
    });
    let (body, noted) = b.expanded_noting();
    assert!(noted);
    assert_eq!(conditional_branches(&body), 2);
    assert_eq!(phis_and_selects(&body), (1, 0));
}
