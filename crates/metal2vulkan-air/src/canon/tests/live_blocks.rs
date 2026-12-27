//! What narrowing cuts, over generated modules: a block it cuts from a function is one that SCCP
//! over the entry with whole functions inlined finds dead in every copy, and the entry comes out
//! with the same stores as without it.
//!
//! Each module has a few functions, each calling those before it: regions of nested `if`, `switch`
//! and loops over a pool of values that hold function constants supplied and unsupplied, buffer
//! reads, parameters and operations that mix them, merged by PHIs, whose entries mix them too.
//! Every block stores a number of its own, so a store left names its block.

use std::collections::BTreeSet;

use super::*;
use crate::graph::tests::generate::Rng;
use crate::ir::{Function, Inst, Module};

/// The supplied function constants' values, and two that are not supplied.
pub(super) const SUPPLIED: [u32; 3] = [0, 1, 6];
pub(super) const UNSUPPLIED: u32 = 2;

struct Types {
    void: TypeId,
    i1: TypeId,
    i32t: TypeId,
    fn_ty: TypeId,
    one_block: TypeId,
}

/// The functions made so far a body may call: whether each is one block, which takes no buffer.
type Made = Vec<(FuncId, bool)>;

struct Source<'r> {
    rng: &'r mut Rng,
    types: Types,
    fcs: Vec<Value>,
    made: Made,
    stores: u64,
}

impl Source<'_> {
    fn below(&mut self, n: usize) -> usize {
        self.rng.below(n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    fn int(&mut self, f: &mut FunctionBuilder<'_>) -> Value {
        let v = self.pick(&[0, 1, 2, 6, 0xffff_ffff]);
        f.module().const_int(self.types.i32t, v)
    }

    /// Store the next number: this block's.
    fn mark(&mut self, f: &mut FunctionBuilder<'_>) {
        self.stores += 1;
        let n = f.module().const_int(self.types.i32t, 1000 + self.stores);
        store(f, n, arg(0));
    }

    fn condition(&mut self, f: &mut FunctionBuilder<'_>, pool: &[Value]) -> Value {
        let preds = [IntPredicate::Eq, IntPredicate::Ne, IntPredicate::Ugt];
        let compare = |s: &mut Self, f: &mut FunctionBuilder<'_>| {
            let pred = s.pick(&preds);
            let a = s.pick(pool);
            let b = match s.below(2) {
                0 => s.int(f),
                _ => s.pick(pool),
            };
            f.push(s.types.i1, InstKind::icmp(pred, a, b))
        };
        let c = compare(self, f);
        match self.below(4) {
            0 => {
                let d = compare(self, f);
                let op = self.pick(&[BinOp::And, BinOp::Or]);
                f.bin(op, c, d)
            }
            1 => {
                let d = compare(self, f);
                let no = f.module().const_int(self.types.i1, 0);
                self.select(f, self.types.i1, (c, d, no))
            }
            _ => c,
        }
    }

    fn select(
        &mut self,
        f: &mut FunctionBuilder<'_>,
        ty: TypeId,
        (c, t, e): (Value, Value, Value),
    ) -> Value {
        let fmf = FastMath::NONE;
        f.push(ty, InstKind::Select { c, t, f: e, fmf })
    }

    /// A PHI of a value of each of `ways`, a block with the values it can name.
    fn merge(&mut self, f: &mut FunctionBuilder<'_>, ways: &[(BlockId, Value)]) -> Value {
        let incoming = ways.iter().map(|&(b, v)| (v, b)).collect();
        let fmf = FastMath::NONE;
        f.push(self.types.i32t, InstKind::Phi { incoming, fmf })
    }

    /// A few operations over `pool`, each result added to it.
    fn operations(&mut self, f: &mut FunctionBuilder<'_>, pool: &mut Vec<Value>, buffer: bool) {
        let i32t = self.types.i32t;
        for _ in 0..1 + self.below(3) {
            let v = match self.below(8) {
                0 => {
                    let k = self.below(self.fcs.len());
                    let fc = self.fcs[k];
                    load(f, i32t, fc)
                }
                1 if buffer => load(f, i32t, arg(0)),
                2 => {
                    let c = self.condition(f, pool);
                    let (t, e) = (self.pick(pool), self.pick(pool));
                    self.select(f, i32t, (c, t, e))
                }
                3 | 4 if !self.made.is_empty() => {
                    let k = self.below(self.made.len());
                    let (g, one_block) = self.made[k];
                    let (a, b) = (self.pick(pool), self.int(f));
                    match one_block {
                        true => call(f, i32t, Callee::Direct(g), &[a, b]),
                        false if buffer => call(f, i32t, Callee::Direct(g), &[arg(0), a, b]),
                        false => a,
                    }
                }
                _ => {
                    let ops = [BinOp::And, BinOp::Or, BinOp::Add, BinOp::Mul, BinOp::Xor];
                    let op = self.pick(&ops);
                    let a = self.pick(pool);
                    let b = match self.below(2) {
                        0 => self.int(f),
                        _ => self.pick(pool),
                    };
                    f.bin(op, a, b)
                }
            };
            pool.push(v);
        }
    }

    /// A region from `f`'s open block, `from`, to the block it leaves open, which it returns.
    fn region(
        &mut self,
        f: &mut FunctionBuilder<'_>,
        mut from: BlockId,
        pool: &mut Vec<Value>,
        depth: usize,
    ) -> BlockId {
        for _ in 0..1 + self.below(2) {
            self.operations(f, pool, true);
            if depth == 0 {
                continue;
            }
            let end = f.block();
            let mut ways: Vec<(BlockId, Value)> = Vec::new();
            match self.below(4) {
                0 => {
                    // A loop: its header's PHI takes a value from outside and its latch's. The
                    // builder numbers instructions as they are made, so the latch's value, made
                    // third after `first`, has its number.
                    let (header, body, latch) = (f.block(), f.block(), f.block());
                    let (a, b) = (self.pick(pool), self.pick(pool));
                    let first = f.bin(BinOp::And, a, b);
                    let Value::Inst(id) = first else {
                        panic!("an operation is an instruction");
                    };
                    let step = Value::Inst(InstId::new(id.raw() + 3));
                    f.br(header);
                    f.switch_to(header);
                    let outside = self.pick(&[a, first]);
                    let turn = self.merge(f, &[(from, outside), (latch, step)]);
                    f.switch_to(latch);
                    let op = self.pick(&[BinOp::Add, BinOp::And, BinOp::Mul]);
                    assert_eq!(f.bin(op, turn, b), step);
                    let mut inner = pool.clone();
                    f.switch_to(header);
                    inner.push(turn);
                    let c = self.condition(f, &inner);
                    pool.push(turn);
                    f.cond_br(c, body, end);
                    f.switch_to(body);
                    self.mark(f);
                    self.region(f, body, &mut inner, depth - 1);
                    f.br(latch);
                    f.switch_to(latch);
                    f.br(header);
                    f.switch_to(end);
                    self.mark(f);
                    from = end;
                    continue;
                }
                1 => {
                    let v = self.pick(pool);
                    let blocks = [f.block(), f.block(), f.block()];
                    f.push_void(InstKind::Switch {
                        v,
                        default: blocks[2],
                        cases: Box::new([(0, blocks[0]), (1, blocks[1]), (6, blocks[0])]),
                        hints: None,
                    });
                    for b in blocks {
                        ways.push(self.way(f, b, pool, depth));
                        f.br(end);
                    }
                }
                _ => {
                    let c = self.condition(f, pool);
                    let (t, e) = (f.block(), f.block());
                    // Either side may go straight to the end.
                    let short = self.below(3) == 0;
                    f.cond_br(c, t, if short { end } else { e });
                    ways.push(self.way(f, t, pool, depth));
                    f.br(end);
                    match short {
                        true => {
                            let v = self.pick(pool);
                            ways.push((from, v));
                            f.switch_to(e);
                            f.push_void(InstKind::Unreachable);
                        }
                        false => {
                            ways.push(self.way(f, e, pool, depth));
                            f.br(end);
                        }
                    }
                }
            }
            f.switch_to(end);
            let v = self.merge(f, &ways);
            pool.push(v);
            self.mark(f);
            from = end;
        }
        from
    }

    /// A region from block `b`: the block it ends in and a value of its own to merge.
    fn way(
        &mut self,
        f: &mut FunctionBuilder<'_>,
        b: BlockId,
        pool: &[Value],
        depth: usize,
    ) -> (BlockId, Value) {
        f.switch_to(b);
        self.mark(f);
        let mut inner = pool.to_vec();
        let last = self.region(f, b, &mut inner, depth - 1);
        let v = match self.below(3) {
            0 => self.int(f),
            _ => *inner.last().unwrap(),
        };
        (last, v)
    }

    /// A function that returns a value of its own at its end, and on one path a constant.
    fn function(&mut self, m: &mut ModuleBuilder, name: &str) -> FuncId {
        let mut f = m.define(name, self.types.fn_ty);
        let one = self.int(&mut f);
        let mut pool = vec![f.arg(1), f.arg(2), one];
        self.mark(&mut f);
        if self.below(2) == 0 {
            let c = self.condition(&mut f, &pool);
            let (early, on) = (f.block(), f.block());
            f.cond_br(c, early, on);
            f.switch_to(early);
            self.mark(&mut f);
            let v = self.int(&mut f);
            f.ret(Some(v));
            f.switch_to(on);
            self.region(&mut f, on, &mut pool, 2);
        } else {
            self.region(&mut f, BlockId::new(0), &mut pool, 2);
        }
        let v = self.pick(&pool);
        f.ret(Some(v));
        f.finish()
    }

    /// A function of one block without a store.
    fn one_block(&mut self, m: &mut ModuleBuilder, name: &str) -> FuncId {
        let mut f = m.define(name, self.types.one_block);
        let mut pool = vec![f.arg(0), f.arg(1)];
        self.operations(&mut f, &mut pool, false);
        let v = *pool.last().unwrap();
        f.ret(Some(v));
        f.finish()
    }
}

/// The module of `seed`, its ABI and its kernel.
pub(super) fn generated(seed: u64) -> (Module, AirAbi, FuncId) {
    let mut m = ModuleBuilder::new();
    let (void, i1, i32t) = (m.void(), m.int(1), m.int(32));
    let dev = m.ptr(AddrSpace::Device);
    let count = SUPPLIED.len() as u32 + UNSUPPLIED;
    let globals: Vec<_> = (0..count)
        .map(|k| fc_global(&mut m, &format!("c{k}"), i32t))
        .collect();
    let mut rng = Rng::new(seed);
    let mut s = Source {
        rng: &mut rng,
        types: Types {
            void,
            i1,
            i32t,
            fn_ty: m.fn_ty(i32t, &[dev, i32t, i32t]),
            one_block: m.fn_ty(i32t, &[i32t, i32t]),
        },
        fcs: globals.iter().map(|&g| m.global_addr(g)).collect(),
        made: Vec::new(),
        stores: 0,
    };
    for k in 0..4 {
        let one_block = k < 2;
        let name = format!("f{k}");
        let f = match one_block {
            true => s.one_block(&mut m, &name),
            false => s.function(&mut m, &name),
        };
        s.made.push((f, one_block));
    }
    let kernel_ty = m.fn_ty(s.types.void, &[dev]);
    let mut f = m.define("k", kernel_ty);
    let mut pool = vec![s.int(&mut f)];
    s.region(&mut f, BlockId::new(0), &mut pool, 2);
    f.ret(None);
    let k = f.finish();
    let decls = (0u32..).zip(globals).map(|(i, g)| fc_decl(i, g, i32t));
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], decls.collect());
    (m.finish().expect("a generated module"), abi, k)
}

/// The numbers the stores of `body` write.
fn numbers(body: &Body, consts: &ConstTable) -> BTreeSet<u64> {
    let stored = |i: &Inst| match i.kind {
        InstKind::Store {
            val: Value::Const(c),
            ..
        } => match consts.get(c)?.value {
            Const::Int(n) if n > 1000 => Some(n),
            _ => None,
        },
        _ => None,
    };
    body.insts.values().filter_map(stored).collect()
}

/// The entry of `seed`'s module after its first SCCP, with whole functions or narrowed ones: the
/// numbers its stores write and the unsupplied constants it read, or its refusal; and the numbers
/// each function's stores write before inlining.
type Solved = Result<(BTreeSet<u64>, BTreeSet<u32>), Error>;
fn solved(seed: u64, narrowed: bool) -> (Solved, Vec<Option<BTreeSet<u64>>>) {
    let (module, abi, k) = generated(seed);
    let m = &mut meter();
    let constants: BTreeMap<_, _> = (0u32..).zip(SUPPLIED.map(int)).collect();
    let (pending, fcs) = fc::check(&module, &abi, &constants, m).unwrap();
    let mut parts = module.into_parts();
    let (types, consts, globals) = (&parts.types, &mut parts.consts, &mut parts.globals);
    fc::bind(types, consts, globals, &pending, m).unwrap();
    let name = DiagName::new("k");
    let emap = erase::erase_consts(&mut parts.consts, m).unwrap();
    if narrowed {
        let what = (&[][..], 1);
        let prepared = recursion::prepare(&mut parts, &Stubs::default(), k, what, 1, m);
        let calls = prepared.unwrap().calls.unwrap();
        let mut held = 0;
        let reached = live::narrow(&mut parts, &calls, (&fcs, &name), &emap, m, &mut held);
        erase_functions(&mut parts, Some(&reached.unwrap()), &emap, m).unwrap();
    } else {
        erase_functions(&mut parts, None, &emap, m).unwrap();
    }
    let whole = |f: &Function| f.body.as_ref().map(|b| numbers(b, &parts.consts));
    let functions = parts.funcs.values().map(whole).collect();
    let (types, symbols) = (&parts.types, &parts.symbols);
    let inlined = inline::inline(&parts.funcs, (types, symbols), &mut parts.consts, k, m);
    let body = erased_entry(&parts, k, inlined.unwrap(), &emap, m).unwrap();
    let mut reads = BTreeSet::new();
    let out = solve(body, &mut parts, (&fcs, &name), &mut reads, m)
        .map(|body| (numbers(&body, &parts.consts), reads));
    (out, functions)
}

#[test]
fn a_block_is_cut_only_where_the_whole_entry_never_runs_it() {
    let (mut cut, mut kept) = (0, 0);
    for seed in 1..=3000 {
        let (whole, functions) = solved(seed, false);
        let (narrow, narrowed) = solved(seed, true);
        let (whole, whole_reads) = whole.expect("no branch on undef is generated");
        for (before, after) in functions.iter().zip(&narrowed) {
            let (Some(before), Some(after)) = (before, after) else {
                continue;
            };
            for n in before.difference(after) {
                assert!(!whole.contains(n), "seed {seed}: {n} was cut and runs");
                cut += 1;
            }
        }
        kept += whole.len();
        let (narrow, narrow_reads) = narrow.unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(narrow, whole, "seed {seed}: the blocks left");
        assert_eq!(narrow_reads, whole_reads, "seed {seed}: the constants read");
    }
    // The generator reaches both answers often.
    assert!(cut > 3000 && kept > 3000, "{cut} cut, {kept} kept");
}
