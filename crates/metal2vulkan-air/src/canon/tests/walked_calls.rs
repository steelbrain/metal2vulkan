//! What a kernel does whose calls merge (`canon::merge`) or share one body (`canon::share`), against
//! the same kernel with a copy for each call: both are run, and their stores compared. Only kernels
//! of more than [`WHOLE`](crate::canon::share::WHOLE) instructions go that way, so the bounds are
//! lowered here, and the small modules of [`live_blocks`] take it.

use std::collections::HashMap;

use super::live_blocks::{generated, SUPPLIED, UNSUPPLIED};
use super::*;
use crate::canon::share::{Bounds, LOWERED};
use crate::ir::inst::switch_dest;
use crate::ir::{InstKind as K, TypeLayouts};

/// The stores after which a run ends: the modules hold loops without an end, and each turn stores.
const STORES: usize = 256;

/// A value of a run: a number, or an address by its object and its offset there. Object 0 is the
/// device buffer, and the others are the thread's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Number(u64),
    Address(usize, u64),
}

/// A run of an entry over a buffer of one word.
struct Run<'e> {
    e: &'e Entry,
    body: &'e Body,
    layouts: TypeLayouts,
    values: HashMap<InstId, Held>,
    /// Per object, what lies at each offset stored to.
    memory: Vec<HashMap<u64, Held>>,
    /// The numbers stored to the buffer.
    stores: Vec<u64>,
}

impl<'e> Run<'e> {
    fn of(e: &'e Entry, word: u64) -> Vec<u64> {
        let parts = e.module.parts();
        let body = e.module.func(e.func).unwrap().body.as_deref().unwrap();
        let mut run = Run {
            e,
            body,
            layouts: TypeLayouts::new(&parts.data_layout, &parts.types, &mut meter()).unwrap(),
            values: HashMap::new(),
            memory: vec![HashMap::from([(0, Held::Number(word))])],
            stores: Vec::new(),
        };
        let mut at = (BlockId::new(0), BlockId::new(0));
        while let Some(to) = run.block(at) {
            if run.stores.len() >= STORES {
                break;
            }
            at = (to, at.0);
        }
        run.stores
    }

    fn bits(&self, ty: TypeId) -> u32 {
        match self.e.module.parts().types.get(ty) {
            Some(Type::Int(bits)) => u32::from(*bits),
            other => panic!("a number of {other:?}"),
        }
    }

    fn cut(&self, ty: TypeId, n: u64) -> Held {
        Held::Number(n & (u64::MAX >> (64 - self.bits(ty))))
    }

    fn get(&self, v: Value) -> Held {
        match v {
            Value::Arg(_) => Held::Address(0, 0),
            Value::Inst(i) => self.values[&i],
            Value::Const(c) => match &self.e.module.parts().consts.get(c).unwrap().value {
                Const::Int(n) => Held::Number(*n),
                Const::Null | Const::Undef | Const::Poison => Held::Number(0),
                other => panic!("a constant {other:?}"),
            },
        }
    }

    fn number(&self, v: Value) -> u64 {
        match self.get(v) {
            Held::Number(n) => n,
            other => panic!("{other:?} is no number"),
        }
    }

    fn address(&self, v: Value) -> (usize, u64) {
        match self.get(v) {
            Held::Address(object, at) => (object, at),
            other => panic!("{other:?} is no address"),
        }
    }

    /// Run block `at` as entered from block `from`: the block it goes to, or `None` at the end.
    fn block(&mut self, (at, from): (BlockId, BlockId)) -> Option<BlockId> {
        let body = self.body;
        // The PHIs read what the way brings before any of them has its own.
        let mut started = Vec::new();
        for (i, inst) in body.block_insts(at) {
            if let K::Phi { incoming, .. } = &inst.kind {
                let v = incoming.iter().find(|(_, b)| *b == from).unwrap().0;
                started.push((i, self.get(v)));
            }
        }
        self.values.extend(started);
        for (i, inst) in body.block_insts(at) {
            let of = match &inst.kind {
                K::Phi { .. } => continue,
                K::Br { dest, .. } => return Some(*dest),
                K::CondBr { c, t, f, .. } => {
                    return Some(if self.number(*c) != 0 { *t } else { *f })
                }
                K::Switch {
                    v, default, cases, ..
                } => return Some(switch_dest(*default, cases, self.number(*v))),
                K::Ret(_) => return None,
                K::Store { val, ptr, .. } => {
                    let ((object, offset), held) = (self.address(*ptr), self.get(*val));
                    self.memory[object].insert(offset, held);
                    if object == 0 {
                        self.stores.push(self.number(*val));
                    }
                    continue;
                }
                kind => self.made(inst.ty, kind),
            };
            self.values.insert(i, of);
        }
        panic!("a block without an end");
    }

    /// What `kind` of type `ty` makes.
    fn made(&mut self, ty: TypeId, kind: &K) -> Held {
        match kind {
            K::BinOp { op, a, b, .. } => {
                let (a, b) = (self.number(*a), self.number(*b));
                let n = match op {
                    BinOp::Add => a.wrapping_add(b),
                    BinOp::Sub => a.wrapping_sub(b),
                    BinOp::Mul => a.wrapping_mul(b),
                    BinOp::And => a & b,
                    BinOp::Or => a | b,
                    BinOp::Xor => a ^ b,
                    BinOp::Shl => a << b,
                    BinOp::LShr => a >> b,
                    other => panic!("{other:?}"),
                };
                self.cut(ty, n)
            }
            K::Cast { op, v, .. } => match op {
                CastOp::Trunc | CastOp::ZExt => self.cut(ty, self.number(*v)),
                CastOp::Bitcast => self.get(*v),
                other => panic!("{other:?}"),
            },
            K::ICmp { pred, a, b } => {
                let (a, b) = (self.number(*a), self.number(*b));
                let holds = match pred {
                    IntPredicate::Eq => a == b,
                    IntPredicate::Ne => a != b,
                    IntPredicate::Ugt => a > b,
                    IntPredicate::Uge => a >= b,
                    IntPredicate::Ult => a < b,
                    IntPredicate::Ule => a <= b,
                    other => panic!("{other:?}"),
                };
                Held::Number(u64::from(holds))
            }
            K::Select { c, t, f, .. } => self.get(if self.number(*c) != 0 { *t } else { *f }),
            K::Freeze(v) => self.get(*v),
            K::Alloca { .. } => {
                self.memory.push(HashMap::new());
                Held::Address(self.memory.len() - 1, 0)
            }
            K::Load { ptr, .. } => {
                let (object, offset) = self.address(*ptr);
                // What nothing wrote is any number.
                let held = self.memory[object].get(&offset).copied();
                held.unwrap_or(Held::Number(
                    0x5a5a_5a5a & (u64::MAX >> (64 - self.bits(ty))),
                ))
            }
            K::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let (object, mut offset) = self.address(*base);
                let mut of = *src_ty;
                for (n, index) in indices.iter().enumerate() {
                    let index = self.number(*index);
                    let types = &self.e.module.parts().types;
                    let (step, next) = match (n, types.get(of)) {
                        (0, _) => (index * self.layouts.alloc_size(of).unwrap(), of),
                        (_, Some(Type::Array { elem, .. })) => {
                            (index * self.layouts.alloc_size(*elem).unwrap(), *elem)
                        }
                        (_, Some(Type::Struct { fields, .. })) => {
                            let index = index as usize;
                            (
                                self.layouts.field_offsets(of).unwrap()[index],
                                fields[index],
                            )
                        }
                        (_, other) => panic!("a member of {other:?}"),
                    };
                    (offset, of) = (offset + step, next);
                }
                Held::Address(object, offset)
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The entry of `seed`'s module, made with the bounds `lowered`.
fn made(seed: u64, lowered: Option<Bounds>) -> Result<Entry, Error> {
    let (module, abi, _) = generated(seed);
    let supplied = SUPPLIED.into_iter().chain((0..UNSUPPLIED).map(|n| n * 6));
    let constants: Vec<_> = (0u32..).zip(supplied.map(int)).collect();
    LOWERED.set(lowered);
    let made = specialize(module, &abi, &request(&constants), &mut meter());
    LOWERED.set(None);
    made
}

#[test]
fn a_kernel_whose_calls_merge_or_share_a_body_stores_what_its_copies_do() {
    let merged = Bounds {
        whole: 60,
        call: 4,
        body: 1 << 15,
        keep: 16,
    };
    // Where no merged body is small enough, the functions share.
    let shared = Bounds { body: 0, ..merged };
    let mut changed = [0u32; 2];
    for seed in 1..=600 {
        let whole = made(seed, None).unwrap();
        for (bounds, changed) in [merged, shared].into_iter().zip(&mut changed) {
            let e = made(seed, Some(bounds)).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            *changed += u32::from(body_text(&e) != body_text(&whole));
            for word in [0, 1, 6, 0x8000_0003] {
                let (want, got) = (Run::of(&whole, word), Run::of(&e, word));
                assert_eq!(got, want, "seed {seed}, {bounds:?}, word {word}");
            }
        }
    }
    // Most modules go either way.
    assert!(changed.iter().all(|&n| n > 300), "{changed:?}");
}
