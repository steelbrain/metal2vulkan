//! Addresses chosen again and again: what an address names is worked out once a choice, however
//! many ways lead to it, and counted as work.

use super::*;
use crate::abi::{IndirectArg, Member, MemberKind, ObjectArg, StructInfo, StructRef, UserKey};
use crate::budget::{Budget, LEDGER_BYTES};

/// The most work units one of these kernels may take.
const UNITS: u64 = 1 << 18;

/// The choices of one kernel, each between an address the one before it gave and the next 8 bytes.
#[derive(Clone, Copy, Debug)]
enum Rung {
    Select,
    /// A `phi` of so many ways.
    Phi(usize),
}

/// The types a ladder's kernel has.
struct Parts {
    void: TypeId,
    byte: TypeId,
    int: TypeId,
    word: TypeId,
    bit: TypeId,
    device: TypeId,
    constant: TypeId,
    thread: TypeId,
}

impl Parts {
    fn of(m: &mut ModuleBuilder) -> Parts {
        Parts {
            void: m.void(),
            byte: m.int(8),
            int: m.int(32),
            word: m.int(64),
            bit: m.int(1),
            device: m.ptr(AddrSpace::Device),
            constant: m.ptr(AddrSpace::Constant),
            thread: m.ptr(AddrSpace::Thread),
        }
    }
}

/// The address `bytes` past `base`, of type `ty`.
fn past(f: &mut FunctionBuilder<'_>, p: &Parts, ty: TypeId, base: Value, bytes: u64) -> Value {
    let bytes = f.module().const_int(p.word, bytes);
    let kind = InstKind::Gep {
        src_ty: p.byte,
        base,
        indices: Box::new([bytes]),
        inbounds: true,
    };
    f.push(ty, kind)
}

/// A choice by `index` between `from` and what lies 8 bytes past it, or `last`, where there is one,
/// for its last side.
fn rung(
    f: &mut FunctionBuilder<'_>,
    p: &Parts,
    (ty, from, last): (TypeId, Value, Option<Value>),
    index: Value,
    rung: Rung,
) -> Value {
    let next = past(f, p, ty, from, 8);
    let ways = match rung {
        Rung::Select => {
            let kind = InstKind::Select {
                c: f.push(p.bit, InstKind::cast(CastOp::Trunc, index)),
                t: from,
                f: last.unwrap_or(next),
                fmf: FastMath::NONE,
            };
            return f.push(ty, kind);
        }
        Rung::Phi(ways) => ways,
    };
    let blocks: Vec<BlockId> = (0..ways).map(|_| f.block()).collect();
    let met = f.block();
    let cases = (0u64..).zip(blocks.iter().copied()).skip(1).collect();
    f.push_void(InstKind::Switch {
        v: index,
        default: blocks[0],
        cases,
        hints: None,
    });
    for &b in &blocks {
        f.switch_to(b);
        f.br(met);
    }
    f.switch_to(met);
    let sides = (0..ways).map(|k| if k % 2 == 0 { from } else { next });
    let mut incoming: Vec<(Value, BlockId)> = sides.zip(blocks).collect();
    if let (Some(last), Some(side)) = (last, incoming.last_mut()) {
        side.0 = last;
    }
    let kind = InstKind::Phi {
        incoming: incoming.into(),
        fmf: FastMath::NONE,
    };
    f.push(ty, kind)
}

/// What is read at a ladder's top.
#[derive(Clone, Copy, Debug)]
enum Top {
    /// Eight bytes of a buffer, in a kernel that takes an argument buffer too.
    Buffer,
    /// A sampler of a table, or eight bytes of an array of the kernel's own.
    Table,
}

/// The work `kernel k(device uint *out, device long *in, constant Textures &t, array<sampler, 8>
/// s)` takes, which stores what it reads at the top of `rungs`.
fn ladder(top: Top, rungs: &[Rung]) -> Result<u64, Error> {
    let mut m = ModuleBuilder::new();
    let p = Parts::of(&mut m);
    let fty = m.fn_ty(p.void, &[p.device, p.device, p.constant, p.thread]);
    let own = m.array(p.word, 2);
    let (one, zero) = (m.const_int(p.int, 1), m.const_int(p.word, 0));
    let mut f = m.define("k", fty);
    let own = f.push(p.thread, InstKind::alloca(own, one, Align::from_bytes(8)));
    f.push_void(InstKind::store(zero, own, Align::from_bytes(8)));
    let (ty, mut v, last) = match top {
        Top::Buffer => (p.device, arg(1), None),
        Top::Table => (p.thread, arg(3), Some(own)),
    };
    for (k, &r) in rungs.iter().enumerate() {
        let from = past(&mut f, &p, p.device, arg(0), 4 * k as u64);
        let index = load(&mut f, p.int, from);
        let last = last.filter(|_| k + 1 == rungs.len());
        v = rung(&mut f, &p, (ty, v, last), index, r);
    }
    let read = f.push(p.word, InstKind::load(v, Align::from_bytes(8)));
    f.push_void(InstKind::store(read, arg(0), Align::from_bytes(8)));
    f.ret(None);
    let k = f.finish();
    let object = |location| ObjectArg {
        location,
        access: Some(Access::Read),
    };
    let member = Member {
        offset: 0,
        size: 8,
        array_len: 0,
        layout: None,
        kind: MemberKind::Indirect(IndirectArg {
            ordinal: 0,
            role: ParamRole::FunctionTable(object(slot(0))),
            ty: ArgTypeInfo::default(),
            name: None,
        }),
        render_target: None,
        raster_order_group: None,
        type_name: DiagName::new("visible_function_table"),
        name: DiagName::new("t"),
        key: UserKey(b"t".as_slice().into()),
    };
    let textures = BufferArg {
        buffer_size: Some(8),
        layout: Some(StructRef(0)),
        ..buffer_arg(slot(2), AddrSpace::Constant)
    };
    let samplers = Slot {
        index: AbiInt::Const(0),
        count: AbiInt::Const(8),
    };
    let params = vec![
        buffer(0, 0),
        buffer(1, 1),
        binding(2, ParamRole::ArgumentBuffer(textures)),
        binding(3, ParamRole::Sampler { location: samplers }),
    ];
    let mut abi = abi(vec![kernel(k, params)], vec![]);
    abi.structs = vec![StructInfo {
        members: vec![member],
    }];
    let mut m = (
        m.finish().unwrap(),
        Meter::with_caps(&Budget::default(), UNITS, LEDGER_BYTES),
    );
    specialize(m.0, &abi, &request(&[]), &mut m.1)?;
    Ok(m.1.work())
}

/// Whether a buffer's bytes are a handle in an argument buffer is asked of every address a ladder
/// of choices may give, each once.
#[test]
fn a_ladder_of_choices_of_buffer_addresses_ends() {
    let (two, many) = (Rung::Phi(2), Rung::Phi(100));
    let mixed: Vec<Rung> = [Rung::Select, two].repeat(30);
    for rungs in [vec![two; 60], vec![Rung::Select; 60], mixed, vec![many; 12]] {
        let work = ladder(Top::Buffer, &rungs);
        println!("{} of {:?}: {work:?}", rungs.len(), rungs[0]);
        assert!(work.is_ok(), "{} of {:?}: {work:?}", rungs.len(), rungs[0]);
    }
}

/// Where a handle read through choices of tables may lie is asked of each choice once for each
/// depth, however many sides the choices have.
#[test]
fn a_ladder_of_choices_of_tables_ends() {
    let (two, many) = (Rung::Phi(2), Rung::Phi(100));
    let mixed = vec![many, Rung::Select, many, many, two];
    for rungs in [vec![two; 5], vec![Rung::Select; 5], mixed, vec![many; 5]] {
        let work = ladder(Top::Table, &rungs);
        println!("{} of {:?}: {work:?}", rungs.len(), rungs[0]);
        assert!(work.is_ok(), "{} of {:?}: {work:?}", rungs.len(), rungs[0]);
    }
}
