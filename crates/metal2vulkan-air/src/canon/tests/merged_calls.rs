//! Calls of one function that exclude each other (`canon::merge`): which of a large kernel's become
//! one, and that the values around them reach their readers. Every body here is verified after
//! canonicalization, dominance included.

use super::*;
use crate::canon::merge::KEEP;
use crate::canon::share::WHOLE;
use crate::ir::Inst;

/// The multiplies of the helper of [`Kernel`], whose copies they count.
const WORK: u64 = 1024;

/// The arms of a switch whose calls of the helper, each a copy, pass [`WHOLE`].
const ARMS: u64 = WHOLE / WORK + 1;

/// A kernel under construction, with a helper `i32 (ptr, ptr thread, i32)` of [`WORK`] multiplies.
struct Kernel<'a> {
    f: FunctionBuilder<'a>,
    helper: FuncId,
    i32t: TypeId,
    dev: TypeId,
    /// Words of the thread's own.
    own: [Value; 4],
    /// The address of a function constant of value 3.
    three: Value,
    /// The block the builder is in.
    at: BlockId,
}

impl Kernel<'_> {
    fn enter(&mut self, block: BlockId) {
        self.f.switch_to(block);
        self.at = block;
    }

    fn word(&mut self, v: u64) -> Value {
        let i32t = self.i32t;
        self.f.module().const_int(i32t, v)
    }

    fn help(&mut self, own: usize, x: Value) -> Value {
        let own = self.own[own];
        call(
            &mut self.f,
            self.i32t,
            Callee::Direct(self.helper),
            &[arg(0), own, x],
        )
    }

    /// A barrier in the kernel's own body.
    fn meet(&mut self) {
        let (void, i32t) = (self.f.module().void(), self.i32t);
        let (two, one) = (self.word(2), self.word(1));
        let args = [two, one];
        air_call(&mut self.f, "air.wg.barrier", void, &[i32t, i32t], &args);
    }

    /// `n` calls of the helper, one after another.
    fn row(&mut self, n: u64, x: Value) -> Value {
        (0..n).fold(x, |x, _| self.help(0, x))
    }

    fn phi(&mut self, incoming: Vec<(Value, BlockId)>) -> Value {
        let (incoming, fmf) = (incoming.into(), FastMath::NONE);
        self.f.push(self.i32t, InstKind::Phi { incoming, fmf })
    }

    /// End the block by going to one of `ways` new blocks by `x`: those blocks, the last of which
    /// takes every other value.
    fn switch(&mut self, x: Value, ways: u64) -> Vec<BlockId> {
        let blocks: Vec<BlockId> = (0..ways).map(|_| self.f.block()).collect();
        self.f.push_void(InstKind::Switch {
            v: x,
            default: *blocks.last().unwrap(),
            cases: (0..ways - 1).zip(blocks.iter().copied()).collect(),
            hints: None,
        });
        blocks
    }

    /// A switch by `x` whose `ways` arms each call the helper, in arm `n` with thread word
    /// `own(n)`, and use a value and an address made before the call after it: the value they
    /// join with, in the block the builder is left in.
    fn arms(&mut self, x: Value, ways: u64, own: impl Fn(u64) -> usize) -> Value {
        let blocks = self.switch(x, ways);
        let join = self.f.block();
        let mut out = Vec::new();
        for (n, block) in (0..).zip(blocks) {
            self.enter(block);
            let n1 = self.word(n + 7);
            let before = self.f.bin(BinOp::Xor, x, n1);
            let i8t = self.f.module().int(8);
            let at = InstKind::Gep {
                src_ty: i8t,
                base: arg(0),
                indices: Box::new([before]),
                inbounds: false,
            };
            let at = self.f.push(self.dev, at);
            let r = self.help(own(n), before);
            store(&mut self.f, r, at);
            out.push((self.f.bin(BinOp::Add, r, before), block));
            self.f.br(join);
        }
        self.enter(join);
        self.phi(out)
    }
}

/// The kernel `body` writes after `x = *arg 0`, storing its value; the helper ends in a `barrier`
/// where `barrier` says so.
fn kernel_of(barrier: bool, body: impl FnOnce(&mut Kernel<'_>, Value) -> Value) -> Entry {
    let mut m = ModuleBuilder::new();
    let (void, dev, i32t) = (m.void(), m.ptr(AddrSpace::Device), m.int(32));
    let thread = m.ptr(AddrSpace::Thread);
    let hty = m.fn_ty(i32t, &[dev, thread, i32t]);
    let mut h = m.define("helper", hty);
    let mut v = arg(2);
    for _ in 0..WORK {
        v = h.bin(BinOp::Mul, v, v);
    }
    store(&mut h, v, arg(1));
    if barrier {
        let (two, one) = (h.module().const_int(i32t, 2), h.module().const_int(i32t, 1));
        air_call(&mut h, "air.wg.barrier", void, &[i32t, i32t], &[two, one]);
    }
    h.ret(Some(v));
    let helper = h.finish();
    let three = fc_global(&mut m, "three", i32t);
    let constants = vec![fc_decl(0, three, i32t)];
    let three = m.global_addr(three);
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let one = f.module().const_int(i32t, 1);
    let own = [0, 1, 2, 3].map(|_| f.push(thread, InstKind::alloca(i32t, one, None)));
    let x = load(&mut f, i32t, arg(0));
    let mut k = Kernel {
        f,
        helper,
        i32t,
        dev,
        own,
        three,
        at: BlockId::new(0),
    };
    let v = body(&mut k, x);
    let Kernel { mut f, own, .. } = k;
    store(&mut f, v, arg(0));
    // The thread's words are read, so the helper's stores stay.
    for own in own {
        let word = load(&mut f, i32t, own);
        store(&mut f, word, arg(0));
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], constants);
    let request = request(&[(0, int(3))]);
    specialize(module, &abi, &request, &mut meter()).unwrap()
}

/// How many copies of the helper the entry's body has.
fn copies(e: &Entry) -> u64 {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let multiplies = |i: &&Inst| matches!(i.kind, InstKind::BinOp { op: BinOp::Mul, .. });
    let multiplies = body.insts.values().filter(multiplies).count() as u64;
    assert_eq!(multiplies % WORK, 0, "whole copies");
    multiplies / WORK
}

#[test]
fn the_calls_of_one_switch_s_arms_become_one() {
    assert_eq!(copies(&kernel_of(false, |k, x| k.arms(x, ARMS, |_| 0))), 1);
    // Within the bound the body keeps its copies.
    let few = ARMS / 2;
    assert_eq!(copies(&kernel_of(false, |k, x| k.arms(x, few, |_| 0))), few);
}

#[test]
fn arms_of_unequal_depth_share_what_no_path_calls_twice() {
    let e = kernel_of(false, |k, x| {
        let outer = k.switch(x, 3);
        let join = k.f.block();
        let mut out = Vec::new();
        // One call, behind another switch; two in a row; none.
        k.enter(outer[0]);
        let y = k.f.bin(BinOp::Xor, x, x);
        let v = k.arms(y, ARMS, |_| 0);
        out.push((v, k.at));
        k.f.br(join);
        k.enter(outer[1]);
        let a = k.help(0, x);
        let b = k.help(0, a);
        out.push((k.f.bin(BinOp::Sub, a, b), outer[1]));
        k.f.br(join);
        k.enter(outer[2]);
        out.push((x, outer[2]));
        k.f.br(join);
        k.enter(join);
        k.phi(out)
    });
    assert_eq!(copies(&e), 2);
}

#[test]
fn a_loop_s_turns_share_one_copy_and_what_follows_it_has_its_own() {
    let e = kernel_of(false, |k, x| {
        let (header, exit) = (k.f.block(), k.f.block());
        let [_, _, turn, state] = k.own;
        let zero = k.word(0);
        store(&mut k.f, zero, turn);
        store(&mut k.f, x, state);
        k.f.br(header);
        k.enter(header);
        let now = load(&mut k.f, k.i32t, turn);
        let held = load(&mut k.f, k.i32t, state);
        let v = k.arms(held, ARMS, |_| 0);
        // What the turn began with lives over its call.
        let one = k.word(1);
        let next = k.f.bin(BinOp::Add, now, one);
        let state_next = k.f.bin(BinOp::Xor, v, held);
        store(&mut k.f, next, turn);
        store(&mut k.f, state_next, state);
        let i1 = k.f.module().int(1);
        let more = InstKind::icmp(IntPredicate::Ult, next, x);
        let more = k.f.push(i1, more);
        k.f.cond_br(more, header, exit);
        k.enter(exit);
        k.help(0, state_next)
    });
    assert_eq!(copies(&e), 2);
}

#[test]
fn a_word_of_the_thread_s_own_for_each_call_is_copied() {
    let e = kernel_of(false, |k, x| k.arms(x, ARMS, |n| (n % 2) as usize));
    assert_eq!(copies(&e), 1);
}

#[test]
fn a_comparison_of_a_thread_s_words_leaves_them_copied() {
    let e = kernel_of(false, |k, x| {
        let i1 = k.f.module().int(1);
        let [a, b, ..] = k.own;
        let same = k.f.push(i1, InstKind::icmp(IntPredicate::Eq, a, b));
        let same = k.f.push(k.i32t, InstKind::cast(CastOp::ZExt, same));
        let x = k.f.bin(BinOp::Xor, x, same);
        k.arms(x, ARMS, |n| (n % 2) as usize)
    });
    assert_eq!(copies(&e), 1);
}

#[test]
fn a_variable_with_bytes_between_its_elements_is_not_copied() {
    // What a union's type leaves out may be another member's data.
    type Fields = fn(&mut ModuleBuilder) -> TypeId;
    let types: [(Fields, u64); 4] = [
        (
            |m| {
                let i32t = m.int(32);
                m.struct_ty(&[i32t, i32t])
            },
            1,
        ),
        (
            |m| {
                let i32t = m.int(32);
                m.vector(i32t, 4)
            },
            1,
        ),
        (
            |m| {
                let (i8t, i32t) = (m.int(8), m.int(32));
                m.struct_ty(&[i8t, i32t])
            },
            2,
        ),
        (
            |m| {
                let i32t = m.int(32);
                m.vector(i32t, 3)
            },
            2,
        ),
    ];
    for (n, (of, kept)) in types.into_iter().enumerate() {
        let e = kernel_of(false, |k, x| {
            let (ty, thread) = (of(k.f.module()), k.f.module().ptr(AddrSpace::Thread));
            let one = k.word(1);
            for own in 0..2 {
                k.own[own] = k.f.push(thread, InstKind::alloca(ty, one, None));
            }
            k.arms(x, ARMS, |n| (n % 2) as usize)
        });
        assert_eq!(copies(&e), kept, "type {n}");
    }
}

#[test]
fn a_function_with_many_calls_left_keeps_one_body() {
    let e = kernel_of(false, |k, x| {
        // One call of the arms', and one after another what no merge takes.
        let v = k.arms(x, ARMS, |_| 0);
        (0..KEEP / WORK + 1).fold(v, |v, _| k.help(0, v))
    });
    assert_eq!(copies(&e), 1);
}

/// A kernel whose switch's arms call, and after it `n` loops, a call in each turn of each; with
/// `skips`, a turn can go without. With `meets`, a barrier is before the loops.
fn loops(n: u64, skips: bool, meets: bool) -> Entry {
    kernel_of(false, |k, x| {
        let v = k.arms(x, ARMS, |_| 0);
        if meets {
            k.meet();
        }
        (0..n).fold(v, |v, _| {
            let (header, exit) = (k.f.block(), k.f.block());
            let (calls, latch) = (k.f.block(), k.f.block());
            let state = k.own[3];
            store(&mut k.f, v, state);
            k.f.br(header);
            k.enter(header);
            let held = load(&mut k.f, k.i32t, state);
            let i1 = k.f.module().int(1);
            let odd = k.word(if skips { 3 } else { 0 });
            let calls_now = k.f.push(i1, InstKind::icmp(IntPredicate::Uge, held, odd));
            match skips {
                true => k.f.cond_br(calls_now, calls, latch),
                false => k.f.br(calls),
            }
            k.enter(calls);
            let next = k.help(0, held);
            store(&mut k.f, next, state);
            k.f.br(latch);
            k.enter(latch);
            let next = load(&mut k.f, k.i32t, state);
            let more = k.f.push(i1, InstKind::icmp(IntPredicate::Ult, next, x));
            k.f.cond_br(more, header, exit);
            k.enter(exit);
            next
        })
    })
}

/// Whether `e` goes over a stack of frames, as with one body for each shared function.
fn has_frames(e: &Entry) -> bool {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let types = &e.module.parts().types;
    body.insts.values().any(|i| match i.kind {
        InstKind::Alloca { ty, .. } => matches!(types.get(ty), Some(Type::Array { .. })),
        _ => false,
    })
}

#[test]
fn a_body_of_many_times_the_other_form_s_text_is_not_made() {
    // The switch's call is one copy, and each loop after it keeps its own.
    let few = loops(1, true, false);
    assert_eq!((copies(&few), has_frames(&few)), (2, false));
    // Ten copies, against one body and the walk to it and back.
    let many = loops(9, true, false);
    assert_eq!((copies(&many), has_frames(&many)), (1, true));
    // The walk's loop would lead through the barrier.
    let meets = loops(9, true, true);
    assert_eq!((copies(&meets), has_frames(&meets)), (10, false));
}

#[test]
fn loops_that_call_in_each_turn_share_one_copy() {
    let e = loops(9, false, false);
    assert_eq!((copies(&e), has_frames(&e)), (1, false));
    // One for what is before the barrier, and one for all loops after it.
    let e = loops(9, false, true);
    assert_eq!((copies(&e), has_frames(&e)), (2, false));
}

#[test]
fn a_loop_s_calls_in_a_row_go_round_to_one_copy() {
    let e = kernel_of(false, |k, x| {
        let (header, exit) = (k.f.block(), k.f.block());
        let turn = k.own[2];
        let zero = k.word(0);
        store(&mut k.f, zero, turn);
        k.f.br(header);
        k.enter(header);
        let now = load(&mut k.f, k.i32t, turn);
        // Past the bound that makes them merge, and then in a row.
        let v = k.arms(now, ARMS, |_| 0);
        let v = (0..KEEP / WORK + 1).fold(v, |v, _| k.help(0, v));
        let next = k.f.bin(BinOp::Add, now, v);
        store(&mut k.f, next, turn);
        let i1 = k.f.module().int(1);
        let more = k.f.push(i1, InstKind::icmp(IntPredicate::Ult, next, x));
        k.f.cond_br(more, header, exit);
        k.enter(exit);
        next
    });
    assert_eq!(copies(&e), 1);
}

/// A constant read between two calls that merge comes to its branch behind them through a variable,
/// and what the constant leaves dead there goes all the same.
#[test]
fn a_block_a_constant_leaves_dead_goes_though_calls_come_before_its_branch() {
    for switched in [false, true] {
        let e = kernel_of(false, |k, x| {
            let half = |k: &mut Kernel<'_>, v| (0..ARMS / 2 + 1).fold(v, |v, _| k.help(0, v));
            let v = half(k, x);
            let three = k.three;
            let gate = load(&mut k.f, k.i32t, three);
            let v = half(k, v);
            let (live, gone) = match switched {
                true => {
                    let ways = k.switch(gate, 5);
                    (ways[3], vec![ways[0], ways[1], ways[2], ways[4]])
                }
                false => {
                    let (live, gone) = (k.f.block(), k.f.block());
                    let (i1, two) = (k.f.module().int(1), k.word(2));
                    let c = k.f.push(i1, InstKind::icmp(IntPredicate::Ult, gate, two));
                    k.f.cond_br(c, gone, live);
                    (live, vec![gone])
                }
            };
            for gone in gone {
                k.enter(gone);
                let (gone, number) = (k.help(0, v), k.word(4321));
                store(&mut k.f, gone, arg(0));
                store(&mut k.f, number, arg(0));
                k.f.br(live);
            }
            k.enter(live);
            v
        });
        assert_eq!(copies(&e), 1, "{switched}");
        assert!(!body_text(&e).contains("4321"), "{switched}");
    }
}

#[test]
fn calls_in_a_row_go_round_on_each_side_of_a_barrier() {
    let e = kernel_of(false, |k, x| {
        let v = k.row(ARMS, x);
        k.meet();
        let v = k.row(ARMS, v);
        k.meet();
        k.row(ARMS, v)
    });
    assert_eq!(copies(&e), 3);
    // The barrier in one arm alone: the arm's calls and those behind it go round each by themselves.
    let e = kernel_of(false, |k, x| {
        let v = k.row(ARMS, x);
        let ways = k.switch(x, 2);
        let join = k.f.block();
        k.enter(ways[0]);
        k.meet();
        let a = k.row(ARMS, v);
        k.f.br(join);
        k.enter(ways[1]);
        k.f.br(join);
        k.enter(join);
        let v = k.phi(vec![(a, ways[0]), (v, ways[1])]);
        k.row(ARMS, v)
    });
    assert_eq!(copies(&e), 3);
}

/// Per block of the entry's body, whether a path leads from it back to it, for those with a
/// barrier, and how many there are.
fn barriers_in_loops(e: &Entry) -> (usize, usize) {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let text = |b| {
        body.block_insts(b)
            .filter(|(_, i)| crate::canon::share::meets(&i.kind))
    };
    let mut found = (0, 0);
    for b in body.blocks.ids().filter(|&b| text(b).count() > 0) {
        let mut seen = std::collections::BTreeSet::new();
        let mut open: Vec<BlockId> = body.successors(b).collect();
        while let Some(at) = open.pop() {
            if seen.insert(at) {
                open.extend(body.successors(at));
            }
        }
        found = (found.0 + usize::from(seen.contains(&b)), found.1 + 1);
    }
    found
}

#[test]
fn a_loop_whose_threads_meet_in_each_turn_goes_round_beside_the_barrier() {
    let of = |barrier: bool| {
        kernel_of(false, |k, x| {
            let (header, exit) = (k.f.block(), k.f.block());
            let state = k.own[3];
            store(&mut k.f, x, state);
            k.f.br(header);
            k.enter(header);
            let held = load(&mut k.f, k.i32t, state);
            let v = k.row(ARMS, held);
            if barrier {
                k.meet();
            }
            let v = k.row(ARMS, v);
            store(&mut k.f, v, state);
            let i1 = k.f.module().int(1);
            let more = k.f.push(i1, InstKind::icmp(IntPredicate::Ult, v, x));
            k.f.cond_br(more, header, exit);
            k.enter(exit);
            // Past the bound on both sides, and outside the loop.
            k.row(ARMS, v)
        })
    };
    // The loop's turns all call, so its calls and those after it are one round's; the barrier keeps
    // the loop, and in it a round for each side.
    assert_eq!(copies(&of(false)), 1);
    let e = of(true);
    assert_eq!((copies(&e), barriers_in_loops(&e)), (3, (1, 1)));
}

#[test]
fn a_barrier_is_in_no_round() {
    let e = kernel_of(false, |k, x| {
        let v = k.row(ARMS, x);
        k.meet();
        k.row(ARMS, v)
    });
    assert_eq!((copies(&e), barriers_in_loops(&e)), (2, (0, 1)));
}

#[test]
fn a_function_whose_threads_meet_keeps_every_copy() {
    assert_eq!(
        copies(&kernel_of(true, |k, x| k.arms(x, ARMS, |_| 0))),
        ARMS
    );
}

#[test]
fn an_address_made_before_a_merged_call_is_computed_again_after_it() {
    let e = kernel_of(false, |k, x| k.arms(x, ARMS, |_| 0));
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let types = &e.module.parts().types;
    let pointers = body.insts.values().filter(|i| {
        let pointer = matches!(types.get(i.ty), Some(Type::Ptr { .. }));
        pointer && matches!(i.kind, InstKind::Phi { .. })
    });
    assert_eq!(pointers.count(), 0);
}

#[test]
fn values_no_two_arms_need_at_once_share_a_variable() {
    let e = kernel_of(false, |k, x| k.arms(x, ARMS, |_| 0));
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let allocas = body.insts.values();
    let allocas = allocas.filter(|i| matches!(i.kind, InstKind::Alloca { .. }));
    // The kernel's four words, and one for what each arm reads after its call.
    assert!(allocas.count() <= 5);
}
