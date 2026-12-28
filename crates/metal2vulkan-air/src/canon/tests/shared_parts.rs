//! Types and constants whose parts are the same ones again: what is asked of one is asked of each
//! part once, however many ways lead to it.

use super::*;
use crate::budget::{Budget, LEDGER_BYTES};

/// The most work units one of these kernels may take.
const UNITS: u64 = 1 << 18;

fn structure(m: &mut ModuleBuilder, fields: &[TypeId]) -> TypeId {
    m.struct_ty(fields)
}

/// `kernel k(device int *out)`: loads and stores a whole object of type `of(m)`, and reads `out`
/// through a pointer of the generic space, which a program compiled for it does with every pointer.
fn whole_object(of: impl FnOnce(&mut ModuleBuilder) -> TypeId) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let ty = of(&mut m);
    let (void, int) = (m.void(), m.int(32));
    let [device, thread, generic] =
        [AddrSpace::Device, AddrSpace::Thread, AddrSpace::Generic].map(|space| m.ptr(space));
    let one = m.const_int(int, 1);
    let fty = m.fn_ty(void, &[device]);
    let mut f = m.define("k", fty);
    let kept = |f: &mut FunctionBuilder<'_>| {
        f.push(thread, InstKind::alloca(ty, one, Align::from_bytes(8)))
    };
    let (from, to) = (kept(&mut f), kept(&mut f));
    let whole = f.push(ty, InstKind::load(from, Align::from_bytes(8)));
    f.push_void(InstKind::store(whole, to, Align::from_bytes(8)));
    let any = f.push(generic, InstKind::cast(CastOp::AddrSpaceCast, arg(0)));
    let read = load(&mut f, int, any);
    store(&mut f, read, arg(0));
    f.ret(None);
    let k = f.finish();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], vec![]);
    let mut meter = Meter::with_caps(&Budget::default(), UNITS, LEDGER_BYTES);
    specialize(m.finish().unwrap(), &abi, &request(&[]), &mut meter)
}

/// A struct of the same struct twice, 64 levels deep, has 2^64 paths and 65 types; one of a hundred
/// structs of a hundred, 8 levels deep down to an empty one, 10^16 and no byte. A kernel that holds
/// such a thing is made, or refused for what it holds, and in little work.
#[test]
fn a_type_with_more_paths_than_types_is_asked_once_a_type() {
    let leaves: [fn(&mut ModuleBuilder) -> TypeId; 5] = [
        |m| m.ptr(AddrSpace::Generic),
        |m| m.ptr(AddrSpace::Device),
        |m| m.ptr(AddrSpace::Thread),
        |m| m.int(32),
        |m| structure(m, &[]),
    ];
    for (k, leaf) in leaves.into_iter().enumerate() {
        for (ways, levels) in [(2, 64), (100, 8)] {
            let made =
                whole_object(|m| (0..levels).fold(leaf(m), |ty, _| structure(m, &vec![ty; ways])));
            println!(
                "leaf {k}, {ways} ways, {levels} levels: {:?}",
                made.as_ref().err()
            );
            let out_of_work = matches!(
                made,
                Err(Error::LimitExceeded(Limit::WorkUnits) | Error::Budget(_))
            );
            assert!(!out_of_work, "leaf {k}, {ways} ways, {levels} levels");
        }
    }
}

/// A constant of the same constant twice, 40 levels deep, stored into an object: whether it holds a
/// function's address is asked of each constant once.
#[test]
fn a_constant_with_more_paths_than_constants_is_asked_once_a_constant() {
    let mut m = ModuleBuilder::new();
    let (void, int) = (m.void(), m.int(32));
    let (device, thread) = (m.ptr(AddrSpace::Device), m.ptr(AddrSpace::Thread));
    let one = m.const_int(int, 1);
    let (mut ty, mut whole) = (int, one);
    for _ in 0..40 {
        let Value::Const(part) = whole else {
            unreachable!()
        };
        ty = structure(&mut m, &[ty, ty]);
        let parts = Const::Aggregate(Box::new([part, part]));
        whole = Value::Const(m.constant(ty, parts));
    }
    let fty = m.fn_ty(void, &[device]);
    let mut f = m.define("k", fty);
    let kept = f.push(thread, InstKind::alloca(ty, one, Align::from_bytes(4)));
    f.push_void(InstKind::store(whole, kept, Align::from_bytes(4)));
    let read = load(&mut f, int, kept);
    store(&mut f, read, arg(0));
    f.ret(None);
    let k = f.finish();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0)])], vec![]);
    let mut meter = Meter::with_caps(&Budget::default(), UNITS, LEDGER_BYTES);
    let made = specialize(m.finish().unwrap(), &abi, &request(&[]), &mut meter);
    println!(
        "constants: {:?}, {} units",
        made.as_ref().err(),
        meter.work()
    );
    assert!(made.is_ok(), "{:?}", made.err());
}
