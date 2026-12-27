//! Textures and samplers moved as integers, and read through a choice of addresses: a web of a
//! handle's bits is one of pointers, and a handle loaded or copied through a choice between two
//! objects is a choice between the two handles.

use super::*;
use crate::abi::{SamplerState, StaticSampler};
use crate::intrinsics::{Elem, LlvmIntrinsic};

/// What a kernel does with the handle it chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// Asks its width.
    Taken,
    /// Stores it into an array of its own, whose second element it asks the width of.
    Kept,
    /// Asks its width, and stores the sum of its bits and 1.
    Observed,
}

/// The parts of a module every kernel here has.
struct Parts {
    void: TypeId,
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
            int: m.int(32),
            word: m.int(64),
            bit: m.int(1),
            device: m.ptr(AddrSpace::Device),
            constant: m.ptr(AddrSpace::Constant),
            thread: m.ptr(AddrSpace::Thread),
        }
    }
}

/// An access of a handle or its bits, which states their alignment.
fn read(f: &mut FunctionBuilder<'_>, ty: TypeId, from: Value) -> Value {
    f.push(ty, InstKind::load(from, Align::from_bytes(8)))
}

fn write(f: &mut FunctionBuilder<'_>, val: Value, to: Value) {
    f.push_void(InstKind::store(val, to, Align::from_bytes(8)));
}

fn element(f: &mut FunctionBuilder<'_>, p: &Parts, array: TypeId, base: Value, k: Value) -> Value {
    let zero = f.module().const_int(p.word, 0);
    let kind = InstKind::Gep {
        src_ty: array,
        base,
        indices: Box::new([zero, k]),
        inbounds: true,
    };
    f.push(p.thread, kind)
}

/// `count` handles of `role` as argument `param`.
fn table(param: u32, count: u32, role: impl FnOnce(Slot) -> ParamRole) -> ParamBinding {
    binding(
        param,
        role(Slot {
            index: AbiInt::Const(0),
            count: AbiInt::Const(count),
        }),
    )
}

/// `kernel k(array<texture2d<float>, 3> ts, device uint *out)`: `ts[out[0]]` where `out[0]` is odd,
/// else `ts[2]`, chosen between the integers of their bits, used as `used` says. The integers are loaded and
/// stored with accesses that state `align` bytes.
fn integers(used: Use, align: u64) -> String {
    let stated = Align::from_bytes(align);
    let mut m = ModuleBuilder::new();
    let p = Parts::of(&mut m);
    let array = m.array(p.device, 3);
    let fty = m.fn_ty(p.void, &[p.thread, p.device]);
    let (one, two) = (m.const_int(p.word, 1), m.const_int(p.word, 2));
    let (count, level) = (m.const_int(p.int, 1), m.const_int(p.int, 0));
    let mut f = m.define("k", fty);
    let own = f.push(
        p.thread,
        InstKind::alloca(array, count, Align::from_bytes(8)),
    );
    let index = load(&mut f, p.int, arg(1));
    let odd = f.push(p.bit, InstKind::cast(CastOp::Trunc, index));
    let index = f.push(p.word, InstKind::cast(CastOp::ZExt, index));
    let from = element(&mut f, &p, array, arg(0), index);
    let first = f.push(p.word, InstKind::load(from, stated));
    let from = element(&mut f, &p, array, arg(0), two);
    let last = f.push(p.word, InstKind::load(from, stated));
    let kind = InstKind::Select {
        c: odd,
        t: first,
        f: last,
        fmf: FastMath::NONE,
    };
    let chosen = f.push(p.word, kind);
    let texture = match used {
        Use::Taken | Use::Observed => f.push(p.device, InstKind::cast(CastOp::IntToPtr, chosen)),
        Use::Kept => {
            let to = element(&mut f, &p, array, own, index);
            f.push_void(InstKind::store(chosen, to, stated));
            let from = element(&mut f, &p, array, own, one);
            read(&mut f, p.device, from)
        }
    };
    if used == Use::Observed {
        let kind = InstKind::BinOp {
            op: BinOp::Add,
            a: chosen,
            b: one,
            flags: Default::default(),
            fmf: FastMath::NONE,
        };
        let sum = f.push(p.word, kind);
        write(&mut f, sum, arg(1));
    }
    let params = [p.device, p.int];
    let width = "air.get_width_texture_2d";
    let width = air_call(&mut f, width, p.int, &params, &[texture, level]);
    store(&mut f, width, arg(1));
    f.ret(None);
    let k = f.finish();
    let textures = table(0, 3, |location| {
        ParamRole::Texture(TextureArg {
            location,
            access: Access::Read,
            raster_order_group: None,
        })
    });
    let abi = abi(vec![kernel(k, vec![textures, buffer(1, 0)])], vec![]);
    let e = specialize(m.finish().unwrap(), &abi, &request(&[]), &mut meter()).unwrap();
    body_text(&e)
}

/// The count of lines of `text` holding `what`.
fn count(text: &str, what: &str) -> usize {
    text.lines().filter(|l| l.contains(what)).count()
}

/// Bits that are only chosen, made a handle again and stored are the handle, also where the accesses
/// state 4 bytes, as those of a struct's copy do; bits the kernel computes with stay integers.
#[test]
fn a_handle_moved_as_an_integer_is_moved_as_a_pointer() {
    for (used, align) in [
        (Use::Taken, 8),
        (Use::Kept, 8),
        (Use::Taken, 4),
        (Use::Kept, 4),
    ] {
        let text = integers(used, align);
        assert_eq!(count(&text, "load i64"), 0, "{used:?}: {text}");
        assert_eq!(count(&text, "inttoptr"), 0, "{used:?}: {text}");
        let handles = 2 + usize::from(used == Use::Kept);
        let loads = count(&text, "load ptr addrspace(1)");
        assert_eq!(loads, handles, "{used:?}: {text}");
    }
    let text = integers(Use::Observed, 8);
    assert_eq!(count(&text, "load i64"), 2, "{text}");
    assert_eq!(count(&text, "inttoptr"), 1, "{text}");
}

/// How the chosen sampler of [`objects`] is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// Loaded through a `select` of the two addresses.
    Select,
    /// Loaded through a `phi` of them.
    Phi,
    /// Copied through a `phi` of them, and loaded from the copy.
    Copy,
    /// Loaded through a `phi` of them after a write into a buffer.
    Late,
    /// Loaded through a `phi` of the table's element and a sampler in a stack allocation of the
    /// function's, after a write into that.
    Written,
}

/// `kernel k(array<sampler, 2> s, device uint *out)`: the program-scope sampler where `out[0]` is odd,
/// else `s[1]`, read as `how` says, and whether it is null.
fn objects(how: Read) -> String {
    let mut m = ModuleBuilder::new();
    let p = Parts::of(&mut m);
    let words = m.array(p.word, 2);
    let global = |m: &mut ModuleBuilder, name: &str, value_ty, space, init| {
        let name = m.sym(name);
        m.global(Global {
            name,
            value_ty,
            space,
            constant: true,
            init: Some(init),
            externally_initialized: false,
            thread_local: false,
            visibility: Default::default(),
            unnamed_addr: Default::default(),
            linkage: Linkage::Internal,
            align: None,
            section: None,
        })
    };
    let constant = |v: Value| match v {
        Value::Const(c) => c,
        _ => unreachable!(),
    };
    // A linear, repeating sampler's.
    let bits = [34_901_797_601_020_562, 0];
    let state = bits.map(|w| constant(m.const_int(p.word, w)));
    let state = m.constant(words, Const::Aggregate(Box::new(state)));
    let state = global(&mut m, "state", words, AddrSpace::Constant, state);
    let sampler = m.struct_ty(&[p.constant]);
    let address = constant(m.global_addr(state));
    let held = m.constant(sampler, Const::Aggregate(Box::new([address])));
    let named = global(&mut m, "named", sampler, AddrSpace::Thread, held);
    let named = m.global_addr(named);
    let array = m.array(p.constant, 2);
    let fty = m.fn_ty(p.void, &[p.thread, p.device]);
    let (one, len) = (m.const_int(p.word, 1), m.const_int(p.word, 8));
    let (single, no) = (m.const_int(p.int, 1), m.const_int(p.bit, 0));
    let copy_ty = m.fn_ty(p.void, &[p.thread, p.thread, p.word, p.bit]);
    let copy = m.declare("llvm.memcpy.p0.p0.i64", copy_ty);
    let mut f = m.define("k", fty);
    let own = f.push(
        p.thread,
        InstKind::alloca(sampler, single, Align::from_bytes(8)),
    );
    let first = f.module().constant(p.word, Const::Int(0));
    let named = if how == Read::Written {
        let bound = element(&mut f, &p, array, arg(0), Value::Const(first));
        let kept = read(&mut f, p.constant, bound);
        write(&mut f, kept, own);
        own
    } else {
        named
    };
    let index = load(&mut f, p.int, arg(1));
    let odd = f.push(p.bit, InstKind::cast(CastOp::Trunc, index));
    let from = if how == Read::Select {
        let bound = element(&mut f, &p, array, arg(0), one);
        let kind = InstKind::Select {
            c: odd,
            t: named,
            f: bound,
            fmf: FastMath::NONE,
        };
        f.push(p.thread, kind)
    } else {
        let [this, that, met] = [(); 3].map(|()| f.block());
        f.push_void(InstKind::CondBr {
            c: odd,
            t: this,
            f: that,
            hints: None,
        });
        f.switch_to(this);
        f.push_void(InstKind::Br {
            dest: met,
            hints: None,
        });
        f.switch_to(that);
        let bound = element(&mut f, &p, array, arg(0), one);
        f.push_void(InstKind::Br {
            dest: met,
            hints: None,
        });
        f.switch_to(met);
        let kind = InstKind::Phi {
            incoming: Box::new([(named, this), (bound, that)]),
            fmf: FastMath::NONE,
        };
        f.push(p.thread, kind)
    };
    let from = match how {
        Read::Copy => {
            let op = LlvmIntrinsic::Memcpy {
                dst: AddrSpace::Thread,
                src: AddrSpace::Thread,
                len: Elem::I64,
                volatile: false,
                overlaps: false,
            };
            let callee = Callee::Llvm { decl: copy, op };
            call(&mut f, p.void, callee, &[own, from, len, no]);
            own
        }
        Read::Late => {
            store(&mut f, single, arg(1));
            from
        }
        Read::Written => {
            let bound = element(&mut f, &p, array, arg(0), one);
            let other = read(&mut f, p.constant, bound);
            write(&mut f, other, own);
            from
        }
        _ => from,
    };
    let chosen = read(&mut f, p.constant, from);
    let null = f.module().constant(p.constant, Const::Null);
    let null = f.push(
        p.bit,
        InstKind::icmp(IntPredicate::Eq, chosen, Value::Const(null)),
    );
    let null = f.push(p.int, InstKind::cast(CastOp::ZExt, null));
    store(&mut f, null, arg(1));
    f.ret(None);
    let k = f.finish();
    let samplers = table(0, 2, |location| ParamRole::Sampler { location });
    let mut abi = abi(vec![kernel(k, vec![samplers, buffer(1, 0)])], vec![]);
    abi.static_samplers.push(StaticSampler {
        global: state,
        state: SamplerState::from_words(bits).expect("a sampler's state"),
    });
    let e = specialize(m.finish().unwrap(), &abi, &request(&[]), &mut meter()).unwrap();
    body_text(&e)
}

/// A sampler read through a choice between a program-scope one and an element of a table is a choice
/// between the state's address and the element's load, whichever way the choice is made and read, and
/// whatever is written between. One read after what a side names was written is chosen where it is
/// read, by the way taken, between what each holds then.
#[test]
fn a_sampler_of_one_of_two_objects_is_one_of_two_samplers() {
    for how in [Read::Select, Read::Phi, Read::Copy, Read::Late] {
        let text = objects(how);
        assert_eq!(count(&text, "\"named\""), 0, "{how:?}: {text}");
        assert_eq!(count(&text, "Memcpy"), 0, "{how:?}: {text}");
        let loads = count(&text, "load ptr addrspace(2)") + count(&text, "load i64");
        assert_eq!(loads, 1, "{how:?}: {text}");
    }
    let text = objects(Read::Written);
    assert_eq!(count(&text, "phi ptr addrspace(0)"), 0, "{text}");
    assert_eq!(count(&text, "phi i32"), 1, "{text}");
}
