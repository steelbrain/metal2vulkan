//! Pointers of more than one memory held as integers: what a pointer may be is followed once along
//! its users, however the blocks lie.

use std::sync::Arc;

use super::*;
use crate::canon::pointer_unions::expand;
use crate::canon::rewrite;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::Inst;

/// The work [`expand`] takes for a buffer's address made a thread pointer and handed through `n`
/// PHIs, each in a block that lies before the one it comes from: every one becomes an `i64`.
fn handed_on(n: usize) -> u64 {
    let mut m = ModuleBuilder::new();
    let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
    let (dev, thread) = (m.ptr(AddrSpace::Device), m.ptr(AddrSpace::Thread));
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let blocks: Vec<BlockId> = (0..n).map(|_| f.block()).collect();
    let exit = f.block();
    let bits = f.push(i64t, InstKind::cast(CastOp::PtrToInt, arg(0)));
    let far = f.push(thread, InstKind::cast(CastOp::IntToPtr, bits));
    f.br(blocks[n - 1]);
    let mut phis = Vec::new();
    for (at, &block) in blocks.iter().enumerate() {
        f.switch_to(block);
        // Its entry is filled in once the value exists.
        phis.push(f.push(
            thread,
            InstKind::Phi {
                incoming: Box::new([]),
                fmf: FastMath::NONE,
            },
        ));
        f.br(if at == 0 { exit } else { blocks[at - 1] });
    }
    f.switch_to(exit);
    let read = load(&mut f, i32t, phis[0]);
    store(&mut f, read, arg(0));
    f.ret(None);
    let k = f.finish();
    let body = Arc::make_mut(m.func_mut(k).unwrap().body.as_mut().unwrap());
    for (at, &phi) in phis.iter().enumerate() {
        let entry = match phis.get(at + 1) {
            Some(&from) => (from, blocks[at + 1]),
            None => (far, BlockId::new(0)),
        };
        let Value::Inst(phi) = phi else {
            unreachable!()
        };
        let InstKind::Phi { incoming, .. } = &mut body.insts.get_mut(phi).unwrap().kind else {
            unreachable!()
        };
        *incoming = Box::new([entry]);
    }
    let mut parts = m.finish().unwrap().into_parts();
    let body = parts.funcs.get(k).unwrap().body.clone().unwrap();
    let mut held = meter();
    let body = rewrite::copied(&body, &mut held).unwrap();
    let before = held.work();
    let new = expand(body, &mut parts, &[dev], &mut held).unwrap();
    let integers = (new.insts.values())
        .filter(|inst| matches!(inst.kind, InstKind::Phi { .. }))
        .filter(|inst| parts.types.int_bits(inst.ty) == Some(64));
    assert_eq!(integers.count(), n);
    held.work() - before
}

/// Four times the PHIs cost about four times the work: none is looked at again for each one after
/// it.
#[test]
fn a_pointer_handed_on_against_the_blocks_order_is_followed_once() {
    let (small, large) = (handed_on(500), handed_on(2000));
    assert!(large < 5 * small, "{small} -> {large}");
}

/// The loads left of a view read as a threadgroup pointer and as a thread one. The view is a
/// buffer's address or, where `made`, in one branch alone a threadgroup one's.
fn read_as(made: bool) -> [usize; 2] {
    let mut m = ModuleBuilder::new();
    let (void, i1, i32t, i64t) = (m.void(), m.int(1), m.int(32), m.int(64));
    let (dev, thread) = (m.ptr(AddrSpace::Device), m.ptr(AddrSpace::Thread));
    let shared = m.ptr(AddrSpace::Threadgroup);
    let zero = m.const_int(i32t, 0);
    let fty = m.fn_ty(void, &[dev, shared]);
    let mut f = m.define("k", fty);
    let (one, other, both) = (f.block(), f.block(), f.block());
    let far = f.push(i64t, InstKind::cast(CastOp::PtrToInt, arg(0)));
    let far = f.push(thread, InstKind::cast(CastOp::IntToPtr, far));
    let word = load(&mut f, i32t, arg(0));
    let c = f.push(i1, InstKind::icmp(IntPredicate::Eq, word, zero));
    f.push_void(InstKind::CondBr {
        c,
        t: one,
        f: other,
        hints: None,
    });
    f.switch_to(one);
    let near = f.push(i64t, InstKind::cast(CastOp::PtrToInt, arg(u32::from(made))));
    let near = f.push(thread, InstKind::cast(CastOp::IntToPtr, near));
    f.br(both);
    f.switch_to(other);
    f.br(both);
    f.switch_to(both);
    let view = f.push(
        thread,
        InstKind::Phi {
            incoming: Box::new([(near, one), (far, other)]),
            fmf: FastMath::NONE,
        },
    );
    let bits = f.push(i64t, InstKind::cast(CastOp::PtrToInt, view));
    let as_shared = f.push(shared, InstKind::cast(CastOp::IntToPtr, bits));
    for from in [as_shared, view] {
        let read = load(&mut f, i32t, from);
        store(&mut f, read, arg(0));
    }
    f.ret(None);
    let k = f.finish();
    let mut parts = m.finish().unwrap().into_parts();
    let body = parts.funcs.get(k).unwrap().body.clone().unwrap();
    let mut held = meter();
    let body = rewrite::copied(&body, &mut held).unwrap();
    let new = expand(body, &mut parts, &[dev, shared], &mut held).unwrap();
    [AddrSpace::Threadgroup, AddrSpace::Thread].map(|space| {
        let from = |inst: &Inst| match inst.kind {
            InstKind::Load { ptr, .. } => new.value_ty(&parts.consts, &[dev, shared], ptr),
            _ => None,
        };
        let of = |ty| matches!(parts.types.get(ty), Some(Type::Ptr { space: s }) if *s == space);
        (new.insts.values().filter_map(from))
            .filter(|&ty| of(ty))
            .count()
    })
}

/// A view is null as a pointer of a kind no branch makes it, and no load is made through it; one
/// branch that makes it one is enough for the load to stay.
#[test]
fn a_view_is_null_only_as_a_kind_no_branch_makes_it() {
    assert_eq!(read_as(false), [0, 0]);
    assert_eq!(read_as(true), [1, 0]);
}

/// How the thread pointer of [`moved`] comes into the slot.
#[derive(Clone, Copy)]
enum Into {
    /// In a structure's value, stored whole.
    Whole,
    /// Copied from the buffer.
    Copied,
}

/// The loads left through a thread pointer of a slot that a buffer's address is stored in, and
/// something else where no pointer store says what.
fn moved(into: Into) -> Result<usize, Error> {
    let mut m = ModuleBuilder::new();
    let (void, i1, i32t, i64t) = (m.void(), m.int(1), m.int(32), m.int(64));
    let (dev, thread) = (m.ptr(AddrSpace::Device), m.ptr(AddrSpace::Thread));
    let slot = m.struct_ty(&[thread]);
    let (one, eight) = (m.const_int(i32t, 1), m.const_int(i64t, 8));
    let no = m.const_int(i1, 0);
    let undef = Value::Const(m.constant(slot, Const::Undef));
    let copy_ty = m.fn_ty(void, &[thread, dev, i64t, i1]);
    let copy = Callee::Llvm {
        decl: m.declare("llvm.memcpy.p0.p1.i64", copy_ty),
        op: LlvmIntrinsic::Memcpy {
            dst: AddrSpace::Thread,
            src: AddrSpace::Device,
            len: Elem::I64,
            volatile: false,
            overlaps: false,
        },
    };
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let own = f.push(thread, InstKind::alloca(i32t, one, None));
    let cell = f.push(thread, InstKind::alloca(slot, one, None));
    store(&mut f, arg(0), cell);
    match into {
        Into::Whole => {
            let view = f.push(
                slot,
                InstKind::InsertValue {
                    agg: undef,
                    val: own,
                    indices: Box::new([0]),
                },
            );
            store(&mut f, view, cell);
        }
        Into::Copied => {
            call(&mut f, void, copy, &[cell, arg(0), eight, no]);
        }
    }
    let view = load(&mut f, thread, cell);
    let read = load(&mut f, i32t, view);
    store(&mut f, read, arg(0));
    f.ret(None);
    let k = f.finish();
    let mut parts = m.finish().unwrap().into_parts();
    let body = parts.funcs.get(k).unwrap().body.clone().unwrap();
    let mut held = meter();
    let body = rewrite::copied(&body, &mut held).unwrap();
    let new = expand(body, &mut parts, &[dev], &mut held)?;
    let reads = |inst: &&Inst| matches!(inst.kind, InstKind::Load { .. }) && inst.ty == i32t;
    Ok(new.insts.values().filter(reads).count())
}

/// A slot that a structure's value with a pointer in it is stored in whole is refused by name, and
/// one that other memory is copied into is read through: neither is taken for null.
#[test]
fn a_slot_filled_by_no_pointer_store_is_not_null() {
    let e = moved(Into::Whole).expect_err("a structure's value stored whole");
    assert!(
        format!("{e:?}").contains("DereferenceLoadedPointer"),
        "{e:?}"
    );
    assert_eq!(moved(Into::Copied).expect("a copy into the slot"), 1);
}

/// The pointers held as integers where a thread pointer is read at an address in either of two
/// objects, `one` bytes into the first and `other` into the second. At 0 the first holds a thread
/// pointer and the second a buffer's; at 8 and at 16 both hold thread pointers. The block that reads
/// it lies before the one that chooses the address where `against`.
fn in_either(one: u64, other: u64, against: bool) -> usize {
    let mut m = ModuleBuilder::new();
    let (void, i1, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
    let (dev, thread) = (m.ptr(AddrSpace::Device), m.ptr(AddrSpace::Thread));
    let object = m.struct_ty(&[thread, thread, thread]);
    let (single, zero) = (m.const_int(i32t, 1), m.const_int(i32t, 0));
    let i64t = m.int(64);
    let at = [0, 8, 16].map(|by| (by, m.const_int(i64t, by)));
    let fty = m.fn_ty(void, &[dev]);
    let mut f = m.define("k", fty);
    let laid = [f.block(), f.block()];
    let [choosing, reading] = if against { [laid[1], laid[0]] } else { laid };
    f.br(choosing);
    f.switch_to(choosing);
    let own = f.push(thread, InstKind::alloca(i32t, single, None));
    let objects = [(); 2].map(|()| f.push(thread, InstKind::alloca(object, single, None)));
    let [first, second] = objects.map(|base| {
        at.map(|(by, index)| {
            let kind = InstKind::Gep {
                src_ty: i8t,
                base,
                indices: Box::new([index]),
                inbounds: true,
            };
            (by, f.push(thread, kind))
        })
    });
    for (_, to) in first {
        store(&mut f, own, to);
    }
    for (by, to) in second {
        store(&mut f, if by == 0 { arg(0) } else { own }, to);
    }
    let word = load(&mut f, i32t, arg(0));
    let c = f.push(i1, InstKind::icmp(IntPredicate::Eq, word, zero));
    let place = |all: [(u64, Value); 3], by: u64| all.iter().find(|(b, _)| *b == by).unwrap().1;
    let (t, e) = (place(first, one), place(second, other));
    let from = f.push(thread, InstKind::select(c, t, e));
    f.br(reading);
    f.switch_to(reading);
    let from = f.push(thread, InstKind::Freeze(from));
    let view = load(&mut f, thread, from);
    let read = load(&mut f, i32t, view);
    store(&mut f, read, arg(0));
    f.ret(None);
    let k = f.finish();
    let mut parts = m.finish().unwrap().into_parts();
    let body = parts.funcs.get(k).unwrap().body.clone().unwrap();
    let mut held = meter();
    let body = rewrite::copied(&body, &mut held).unwrap();
    let new = expand(body, &mut parts, &[dev], &mut held).unwrap();
    let held = |inst: &&Inst| match inst.kind {
        InstKind::Load { .. } => inst.ty == i64t,
        InstKind::Cast { op, .. } => op == CastOp::PtrToInt,
        _ => false,
    };
    new.insts.values().filter(held).count()
}

/// Two structures an address may be in are no union: what one holds at a place is nothing to the
/// other, but at the places that one access may be at, however the blocks lie.
#[test]
fn two_objects_an_address_may_be_in_are_told_apart_place_by_place() {
    for against in [false, true] {
        for (one, other) in [(8, 16), (16, 8), (8, 8)] {
            let held = in_either(one, other, against);
            assert_eq!(held, 0, "{one} and {other}, {against}");
        }
        for (one, other) in [(0, 0), (8, 0)] {
            let held = in_either(one, other, against);
            assert!(held > 0, "{one} and {other}, {against}");
        }
    }
}
