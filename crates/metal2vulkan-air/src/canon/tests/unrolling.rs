//! Loops whose trip count the constants decide are unrolled where their counter decides a
//! branch of their body, and SCCP then folds what each iteration's copy decides; the unrolled
//! body is kept only where it is no larger than the loop.

use std::sync::Arc;

use super::*;
use crate::ir::{LoopHints, Unroll};

/// How the loop of [`counted`] is bounded.
#[derive(Clone, Copy)]
enum Bound {
    /// `i < n`, a constant.
    Trips(u64),
    /// `i < param 2's first word`, which only the run knows.
    Run,
}

/// Where the loop of [`counted`] reads its opcodes.
#[derive(Clone, Copy)]
enum Ops {
    /// Function constant 0, supplied with these lanes.
    Supplied([u32; 4]),
    /// Function constant 0, left undefined.
    Unsupplied,
    /// Parameter 2's first four words, which only the run knows.
    Run,
}

/// `n` operations on `v`, of type `i32t`, no two alike.
fn chain(f: &mut FunctionBuilder<'_>, i32t: TypeId, v: Value, n: u64) -> Value {
    (0..n).fold(v, |v, k| {
        let step = f.module().const_int(i32t, 1000 + k);
        f.bin([BinOp::Xor, BinOp::Add][(k % 2) as usize], v, step)
    })
}

/// What the kernel of [`counted_among`] does besides its loop.
#[derive(Clone, Copy)]
enum Beside {
    /// Nothing.
    Nothing,
    /// It applies this many operations to the accumulator before the loop.
    Before(u64),
    /// It applies this many operations to the accumulator after the loop, unless the product of the
    /// opcodes the loop read is 9 to the number of its runs.
    AfterProduct(u64),
    /// It computes the factor of the loop's case 2 by this many operations.
    Factor(u64),
}

/// The operations of the default arm of [`counted`]'s switch: more than [`unroll::TRIPS`] copies
/// of one cheap case, so that a loop whose copies take the cheap cases is larger than its copies.
const HEAVY: u64 = 80;

/// The cheap opcodes the loops of these tests take.
const CHEAP: [u32; 4] = [1, 2, 2, 1];

/// A kernel whose loop runs `i` from 0 while `bound` holds, switching on lane `i & 3` of the
/// `<4 x i32>` opcodes `ops`: case 1 adds 3 to the accumulator, case 2 multiplies it by 5, any
/// other value applies [`HEAVY`] xors and adds. The accumulator starts from parameter 1's first
/// word and is stored to parameter 0. `hints` go on the latch.
fn counted(bound: Bound, ops: Ops, hints: Option<LoopHints>) -> Result<Entry, Error> {
    counted_among(Beside::Nothing, bound, ops, hints).0
}

/// [`counted`]'s kernel with what `beside` says around its loop, and the work units its
/// canonicalization took.
fn counted_among(
    beside: Beside,
    bound: Bound,
    ops: Ops,
    hints: Option<LoopHints>,
) -> (Result<Entry, Error>, u64) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let v4 = m.vector(i32t, 4);
    let dev = m.ptr(AddrSpace::Device);
    let opsg = fc_global(&mut m, "ops", v4);
    let ops_addr = m.global_addr(opsg);
    let (zero, one, three, five, seven) = (
        m.const_int(i32t, 0),
        m.const_int(i32t, 1),
        m.const_int(i32t, 3),
        m.const_int(i32t, 5),
        m.const_int(i32t, 7),
    );
    let n = match bound {
        Bound::Trips(n) => Some(m.const_int(i32t, n)),
        Bound::Run => None,
    };
    let fty = m.fn_ty(void, &[dev, dev, dev]);
    let mut f = m.define("k", fty);
    let (header, add, mul, other, latch, exit) = (
        f.block(),
        f.block(),
        f.block(),
        f.block(),
        f.block(),
        f.block(),
    );
    let start = load(&mut f, i32t, arg(1));
    let (start, factor) = match beside {
        Beside::Before(n) => (chain(&mut f, i32t, start, n), five),
        Beside::Factor(n) => (start, chain(&mut f, i32t, start, n)),
        Beside::Nothing | Beside::AfterProduct(_) => (start, five),
    };
    let limit = match n {
        Some(n) => n,
        None => load(&mut f, i32t, arg(2)),
    };
    let entry = BlockId::new(0);
    f.br(header);
    f.switch_to(header);
    // The PHIs' latch entries are filled in once the latch's values exist.
    let i = f.push(
        i32t,
        InstKind::Phi {
            incoming: Box::new([(zero, entry)]),
            fmf: FastMath::NONE,
        },
    );
    let acc = f.push(
        i32t,
        InstKind::Phi {
            incoming: Box::new([(start, entry)]),
            fmf: FastMath::NONE,
        },
    );
    let product = f.push(
        i32t,
        InstKind::Phi {
            incoming: Box::new([(one, entry)]),
            fmf: FastMath::NONE,
        },
    );
    let lanes = match ops {
        Ops::Run => load(&mut f, v4, arg(2)),
        _ => load(&mut f, v4, ops_addr),
    };
    let lane = f.bin(BinOp::And, i, three);
    let code = f.push(
        i32t,
        InstKind::ExtractElement {
            vec: lanes,
            idx: lane,
        },
    );
    f.push_void(InstKind::Switch {
        v: code,
        default: other,
        cases: Box::new([(1, add), (2, mul)]),
        hints: None,
    });
    f.switch_to(add);
    let a = f.bin(BinOp::Add, acc, three);
    f.br(latch);
    f.switch_to(mul);
    let b = f.bin(BinOp::Mul, acc, factor);
    f.br(latch);
    f.switch_to(other);
    let mut c = acc;
    for k in 0..HEAVY {
        c = if k % 2 == 0 {
            f.bin(BinOp::Xor, c, seven)
        } else {
            let step = f.module().const_int(i32t, k);
            f.bin(BinOp::Add, c, step)
        };
    }
    f.br(latch);
    f.switch_to(latch);
    let next = f.push(
        i32t,
        InstKind::Phi {
            incoming: Box::new([(a, add), (b, mul), (c, other)]),
            fmf: FastMath::NONE,
        },
    );
    let products = match beside {
        Beside::AfterProduct(_) => f.bin(BinOp::Mul, product, code),
        _ => product,
    };
    let i1v = f.bin(BinOp::Add, i, one);
    let more = f.push(i1, InstKind::icmp(IntPredicate::Ult, i1v, limit));
    f.push_void(InstKind::CondBr {
        c: more,
        t: header,
        f: exit,
        hints,
    });
    f.switch_to(exit);
    let last = match (beside, bound) {
        (Beside::AfterProduct(n), Bound::Trips(trips)) => {
            let [unlike, end] = [(); 2].map(|()| f.block());
            let nines = u32::try_from(trips).map_or(0, |trips| 9u64.pow(trips));
            let nines = f.module().const_int(i32t, nines);
            let like = f.push(i1, InstKind::icmp(IntPredicate::Eq, products, nines));
            f.cond_br(like, end, unlike);
            f.switch_to(unlike);
            let more = chain(&mut f, i32t, next, n);
            f.br(end);
            f.switch_to(end);
            let incoming = Box::new([(next, exit), (more, unlike)]);
            let fmf = FastMath::NONE;
            f.push(i32t, InstKind::Phi { incoming, fmf })
        }
        _ => next,
    };
    store(&mut f, last, arg(0));
    f.ret(None);
    let k = f.finish();
    // The latch entries of the header's PHIs.
    let body = Arc::make_mut(m.func_mut(k).unwrap().body.as_mut().unwrap());
    for (phi, back) in [(i, i1v), (acc, next), (product, products)] {
        let Value::Inst(phi) = phi else {
            unreachable!()
        };
        let InstKind::Phi { incoming, .. } = &mut body.insts.get_mut(phi).unwrap().kind else {
            unreachable!()
        };
        let mut entries = incoming.to_vec();
        entries.push((back, latch));
        *incoming = entries.into_boxed_slice();
    }
    let module = m.finish().unwrap();
    let decl = FunctionConstantDecl {
        type_name: DiagName::new("uint4"),
        ..fc_decl(0, opsg, v4)
    };
    let abi = abi(
        vec![kernel(k, vec![buffer(0, 0), buffer(1, 1), buffer(2, 2)])],
        vec![decl],
    );
    let supplied = match ops {
        Ops::Supplied(lanes) => Some(lanes),
        _ => None,
    };
    let constants: Vec<(u32, ConstValue)> = supplied
        .map(|lanes| {
            let bytes: Vec<u8> = lanes.iter().flat_map(|l| l.to_le_bytes()).collect();
            (
                0,
                ConstValue {
                    ty: DataType::UInt4,
                    bytes: bytes.into(),
                },
            )
        })
        .into_iter()
        .collect();
    let mut m = meter();
    let entry = specialize(module, &abi, &request(&constants), &mut m);
    (entry, m.work())
}

/// The operators the printed body applies, in order.
fn ops_of(text: &str) -> Vec<&str> {
    text.lines()
        .filter_map(|l| l.split(" = ").nth(1))
        .filter_map(|r| r.split_whitespace().next())
        .filter(|op| ["add", "mul", "xor"].contains(op))
        .collect()
}

#[test]
fn a_loop_whose_counter_indexes_a_constant_vector_is_unrolled_and_folded() {
    // Six iterations over the lanes 1, 2, 2, 1, then 1, 2 again: the counter's lane decides each
    // copy's switch, so straight-line code remains, the counter's own `add`s folded away.
    let e = counted(Bound::Trips(6), Ops::Supplied(CHEAP), None).unwrap();
    let text = body_text(&e);
    assert!(!text.contains("switch"), "{text}");
    assert_eq!(
        ops_of(&text),
        ["add", "mul", "mul", "add", "add", "mul"],
        "{text}"
    );
}

#[test]
fn a_loop_past_the_ceilings_or_its_hints_stays_a_loop() {
    // More iterations than the ceiling.
    let trips = u64::from(unroll::TRIPS) + 1;
    let text = body_text(&counted(Bound::Trips(trips), Ops::Supplied(CHEAP), None).unwrap());
    assert!(text.contains("switch"), "{text}");
    // A trip count only the run knows.
    let text = body_text(&counted(Bound::Run, Ops::Supplied(CHEAP), None).unwrap());
    assert!(text.contains("switch"), "{text}");
    // `llvm.loop.unroll.disable` on the latch.
    let hints = LoopHints {
        unroll: Unroll::Disable,
        must_progress: true,
    };
    let text = body_text(&counted(Bound::Trips(4), Ops::Supplied(CHEAP), Some(hints)).unwrap());
    assert!(text.contains("switch"), "{text}");
    // At the ceiling the loop is unrolled.
    let trips = u64::from(unroll::TRIPS);
    let text = body_text(&counted(Bound::Trips(trips), Ops::Supplied(CHEAP), None).unwrap());
    assert!(!text.contains("switch"), "{text}");
    assert_eq!(ops_of(&text).len(), unroll::TRIPS as usize, "{text}");
}

#[test]
fn a_loop_whose_copies_would_be_larger_stays_a_loop() {
    // Every copy would take the heavy default arm: three of them are larger than the loop, which
    // stays, its switch with it. Undefined lanes read as zero, so an unsupplied vector is the
    // same.
    for ops in [Ops::Supplied([9, 9, 9, 9]), Ops::Unsupplied] {
        let text = body_text(&counted(Bound::Trips(3), ops, None).unwrap());
        assert!(text.contains("switch"), "{text}");
        assert_eq!(ops_of(&text).len() as u64, HEAVY + 3, "{text}");
    }
}

/// The loop's own copies are larger than it is, but what they give decides a branch after it, or
/// what they no longer read costs more than they add: the entry is smaller with them, and the loop
/// is unrolled.
#[test]
fn a_loop_whose_copies_make_the_rest_smaller_is_unrolled() {
    let ops = Ops::Supplied([9, 9, 9, 9]);
    for beside in [Beside::AfterProduct(400), Beside::Factor(400)] {
        let (entry, _) = counted_among(beside, Bound::Trips(3), ops, None);
        let text = body_text(&entry.unwrap());
        assert!(!text.contains("switch"), "{text}");
        assert_eq!(ops_of(&text).len() as u64, 3 * HEAVY, "{text}");
    }
    // As much code that the copies leave as it is changes nothing.
    let (entry, _) = counted_among(Beside::Before(400), Bound::Trips(3), ops, None);
    let text = body_text(&entry.unwrap());
    assert!(text.contains("switch"), "{text}");
}

/// A kernel of `loops` loops one after another behind `around` operations, each of four runs whose
/// counter decides a branch between two arms of [`HEAVY`] operations: its copies are twice as large
/// as it is. `hints` go on each latch. The canonicalized body, and the work units it took.
fn stepped(loops: usize, around: u64, hints: Option<LoopHints>) -> (String, u64) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let [zero, one, four] = [0, 1, 4].map(|v| m.const_int(i32t, v));
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let start = load(&mut f, i32t, arg(1));
    let mut acc = chain(&mut f, i32t, start, around);
    let mut from = BlockId::new(0);
    let mut backs = Vec::new();
    for _ in 0..loops {
        let [head, left, right, latch, out] = [(); 5].map(|()| f.block());
        f.br(head);
        f.switch_to(head);
        let phi = |f: &mut FunctionBuilder<'_>, incoming: Vec<(Value, BlockId)>| {
            let (incoming, fmf) = (incoming.into(), FastMath::NONE);
            f.push(i32t, InstKind::Phi { incoming, fmf })
        };
        let i = phi(&mut f, vec![(zero, from)]);
        let v = phi(&mut f, vec![(acc, from)]);
        let second = f.push(i1, InstKind::icmp(IntPredicate::Eq, i, one));
        f.cond_br(second, left, right);
        let arms = [left, right].map(|b| {
            f.switch_to(b);
            let v = chain(&mut f, i32t, v, HEAVY);
            f.br(latch);
            (v, b)
        });
        f.switch_to(latch);
        acc = phi(&mut f, arms.to_vec());
        let next = f.bin(BinOp::Add, i, one);
        let c = f.push(i1, InstKind::icmp(IntPredicate::Ult, next, four));
        f.push_void(InstKind::CondBr {
            c,
            t: head,
            f: out,
            hints,
        });
        f.switch_to(out);
        backs.extend([(i, next, latch), (v, acc, latch)]);
        from = out;
    }
    store(&mut f, acc, arg(0));
    f.ret(None);
    let k = f.finish();
    let insts = &mut Arc::make_mut(m.func_mut(k).unwrap().body.as_mut().unwrap()).insts;
    for (phi, back, latch) in backs {
        let Value::Inst(phi) = phi else {
            unreachable!()
        };
        let InstKind::Phi { incoming, .. } = &mut insts.get_mut(phi).unwrap().kind else {
            unreachable!()
        };
        let mut entries = incoming.to_vec();
        entries.push((back, latch));
        *incoming = entries.into_boxed_slice();
    }
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])], vec![]);
    let mut m = meter();
    let entry = specialize(module, &abi, &request(&[]), &mut m).unwrap();
    (body_text(&entry), m.work())
}

/// Loops that stay because their copies would be larger are tried alone: the code around them costs
/// the trial the look at who reads them, not a copy of it in each round and SCCP over it. The trial
/// itself is what the loops cost with it above what they cost where a hint forbids to unroll.
#[test]
fn loops_are_tried_without_the_code_around_them() {
    const LOOPS: usize = 8;
    let disabled = LoopHints {
        unroll: Unroll::Disable,
        must_progress: true,
    };
    let trial = |around: u64| {
        let work = |hints| {
            let (text, work) = stepped(LOOPS, around, hints);
            let branches = |l: &&str| l.trim_start().starts_with("br ") && l.contains(',');
            assert_eq!(text.lines().filter(branches).count(), 2 * LOOPS, "{text}");
            work
        };
        work(None) - work(Some(disabled))
    };
    let (small, large) = (trial(1000), trial(9000));
    assert!(
        large - small <= 3 * 8000,
        "8000 instructions more around the loops: {small} units, then {large}"
    );
    // The loops hold 160 operations each, their copies 320, looked at a few times in each round.
    let copies = (LOOPS as u64) * 4 * HEAVY;
    assert!(
        small <= 3 * 1000 + 16 * copies,
        "{small} units for {copies}"
    );
}

#[test]
fn a_loop_whose_branches_the_run_decides_stays() {
    // Opcodes only the run knows: unrolling decides nothing, and the loop stays.
    let text = body_text(&counted(Bound::Trips(3), Ops::Run, None).unwrap());
    assert!(text.contains("switch"), "{text}");
}

/// Two nested loops where one block, `both`, is the inner loop's latch and the outer loop's:
///
/// ```text
/// head:  i = phi [0, entry], [i + 1, both]     i < 3 ? body : exit
/// body:                                        br inner
/// inner: j = phi [0, body], [j + 1, both]      switch i (0: add, 1: mul, else: other)
/// both:  the arm's accumulator                 j + 1 < 4 ? inner : head
/// ```
///
/// Each arm applies one operation to the accumulator, so 12 run in all. The accumulator starts
/// from parameter 1's first word and is stored to parameter 0.
fn shared_latch() -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let [zero, one, three, four, five, seven] = [0, 1, 3, 4, 5, 7].map(|v| m.const_int(i32t, v));
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let [head, body, inner, add, mul, other, both, exit] = [(); 8].map(|()| f.block());
    let entry = BlockId::new(0);
    let start = load(&mut f, i32t, arg(1));
    f.br(head);
    // Each PHI's entry from `both` is filled in once `both`'s values exist.
    let phi = |f: &mut FunctionBuilder<'_>, v: Value, from: BlockId| {
        f.push(
            i32t,
            InstKind::Phi {
                incoming: Box::new([(v, from)]),
                fmf: FastMath::NONE,
            },
        )
    };
    let below = |f: &mut FunctionBuilder<'_>, a: Value, b: Value| {
        f.push(i1, InstKind::icmp(IntPredicate::Ult, a, b))
    };
    f.switch_to(head);
    let i = phi(&mut f, zero, entry);
    let outer = phi(&mut f, start, entry);
    let more = below(&mut f, i, three);
    f.cond_br(more, body, exit);
    f.switch_to(body);
    let i_next = f.bin(BinOp::Add, i, one);
    f.br(inner);
    f.switch_to(inner);
    let j = phi(&mut f, zero, body);
    let acc = phi(&mut f, outer, body);
    f.push_void(InstKind::Switch {
        v: i,
        default: other,
        cases: Box::new([(0, add), (1, mul)]),
        hints: None,
    });
    let arms = [
        (add, BinOp::Add, three),
        (mul, BinOp::Mul, five),
        (other, BinOp::Xor, seven),
    ];
    let arms = arms.map(|(b, op, k)| {
        f.switch_to(b);
        let v = f.bin(op, acc, k);
        f.br(both);
        (v, b)
    });
    f.switch_to(both);
    let next = f.push(
        i32t,
        InstKind::Phi {
            incoming: Box::new(arms),
            fmf: FastMath::NONE,
        },
    );
    let j_next = f.bin(BinOp::Add, j, one);
    let again = below(&mut f, j_next, four);
    f.cond_br(again, inner, head);
    f.switch_to(exit);
    store(&mut f, outer, arg(0));
    f.ret(None);
    let k = f.finish();
    let insts = &mut Arc::make_mut(m.func_mut(k).unwrap().body.as_mut().unwrap()).insts;
    for (phi, back) in [(i, i_next), (outer, next), (j, j_next), (acc, next)] {
        let Value::Inst(phi) = phi else {
            unreachable!()
        };
        let InstKind::Phi { incoming, .. } = &mut insts.get_mut(phi).unwrap().kind else {
            unreachable!()
        };
        let mut entries = incoming.to_vec();
        entries.push((back, both));
        *incoming = entries.into_boxed_slice();
    }
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])], vec![]);
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// The outer loop's one back edge is a way of the inner loop's own branch: a copy of the outer
/// loop's body in sequence has no place for the inner loop's turns, so the loop stays.
#[test]
fn a_loop_whose_latch_is_also_a_nested_loops_stays() {
    let e = shared_latch();
    let text = body_text(&e);
    let conditional = |l: &&str| l.trim_start().starts_with("br ") && l.contains(',');
    assert!(text.contains("switch"), "{text}");
    assert_eq!(text.lines().filter(conditional).count(), 2, "{text}");
    assert_eq!(
        ops_of(&text).iter().filter(|op| **op == "xor").count(),
        1,
        "{text}"
    );
}
