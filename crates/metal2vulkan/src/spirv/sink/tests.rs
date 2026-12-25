//! A load of the parameter block goes down to its first use, past the constructs before it, never
//! into one; what stays stays, and the kernel computes the same either way.

use super::*;
use crate::budget::Budget;
use crate::lower::access::table::read_line;
use crate::memory::views::declare_at;
use crate::pipeline::testing::{buffer_slot, profile};
use crate::spirv::builder::constructs::{ArmEnd, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::GlobalId;
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::{BinOp, ExecMode, ExecModel, MemAccess, Type};
use crate::spirv::testing::assert_valid;

/// The parameter block's device address in these kernels.
const BLOCK: u64 = 0x1_0000;

fn word_ptr(f: &mut FunctionBuilder<'_>, buf: GlobalId, i: u32) -> BResult<Value> {
    let (zero, i) = (f.u32_value(0)?, f.u32_value(i)?);
    let base = f.module().global_value(buf)?;
    f.access_chain(base, &[zero, i])
}

fn load(f: &mut FunctionBuilder<'_>, buf: GlobalId, i: u32) -> BResult<Value> {
    let ptr = word_ptr(f, buf, i)?;
    f.load(ptr, MemAccess::default())
}

fn store(f: &mut FunctionBuilder<'_>, buf: GlobalId, i: u32, v: Value) -> BResult<()> {
    let ptr = word_ptr(f, buf, i)?;
    f.store(ptr, v, MemAccess::default())
}

/// Loads lines 0 to 5 of the block and takes word 0 of each, all at its top, then:
///
/// - stores word 0 of line 0;
/// - where `in[0]` is not 0, stores that of line 1;
/// - stores that of line 2;
/// - sums that of line 3 over `in[1]` trips, and stores the sum;
/// - stores that of line 4 times that of line 0.
///
/// Nothing uses line 5.
fn kernel() -> (TypedModule, Vec<Value>) {
    let mut b = ModuleBuilder::new();
    let input = declare_at(&mut b, buffer_slot(0)).expect("in").global;
    let out = declare_at(&mut b, buffer_slot(1)).expect("out").global;
    let void = b.ty(Type::Void).expect("void");
    let mut f = b.function(void).expect("function");
    let mut lines = Vec::new();
    let mut body = |f: &mut FunctionBuilder<'_>| -> BResult<()> {
        let block = f.u64_value(BLOCK)?;
        for line in 0..6 {
            lines.push(read_line(f, block, line)?);
        }
        let words: Vec<Value> = (lines.iter().take(5))
            .map(|&line| f.composite_extract(line, &[0]))
            .collect::<BResult<_>>()?;
        let (branch, trips) = (load(f, input, 0)?, load(f, input, 1)?);
        store(f, out, 0, words[0])?;
        let zero = f.u32_value(0)?;
        let taken = f.binary(BinOp::INotEqual, branch, zero)?;
        let inside = words[1];
        f.if_(
            &mut (),
            taken,
            Box::new(move |f, _| {
                store(f, out, 1, inside)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            None,
        )?;
        store(f, out, 2, words[2])?;
        let u32_ = f.uint_ty(32)?;
        let none = f.u32_const(0)?;
        let (sum, at) = (
            f.local_var(u32_, Some(none))?,
            f.local_var(u32_, Some(none))?,
        );
        let (sum, at) = (f.var_ptr(sum)?, f.var_ptr(at)?);
        let added = words[3];
        f.loop_(
            &mut (),
            LoopSpec::default(),
            Box::new(move |f, _, lc| {
                let trip = f.load(at, MemAccess::default())?;
                let done = f.binary(BinOp::UGreaterThanEqual, trip, trips)?;
                f.if_(
                    &mut (),
                    done,
                    Box::new(|f, _| {
                        lc.break_(f)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                let had = f.load(sum, MemAccess::default())?;
                let has = f.binary(BinOp::IAdd, had, added)?;
                f.store(sum, has, MemAccess::default())?;
                let one = f.u32_value(1)?;
                let next = f.binary(BinOp::IAdd, trip, one)?;
                f.store(at, next, MemAccess::default())
            }),
        )?;
        let total = f.load(sum, MemAccess::default())?;
        store(f, out, 3, total)?;
        let product = f.binary(BinOp::IMul, words[4], words[0])?;
        store(f, out, 4, product)?;
        f.ret(None)
    };
    body(&mut f).expect("body");
    let main = f.finish().expect("finish");
    let size = vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }];
    (b.entry(ExecModel::GLCompute, main, size)).expect("entry");
    (b.finalize().expect("finalize"), lines)
}

/// The five words `m` stores where the input is `branch` and `trips`.
fn stored(m: &TypedModule, branch: u32, trips: u32) -> Vec<u32> {
    let bytes = |words: &[u32]| {
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let block: Vec<u32> = (0..24).map(|n| 100 + n).collect();
    let buffer = |slot, address, bytes| Buffer {
        slot,
        address,
        bytes,
    };
    let resources = Resources {
        buffers: vec![
            buffer(Some(buffer_slot(0)), None, bytes(&[branch, trips])),
            buffer(Some(buffer_slot(1)), None, vec![0; 20]),
            buffer(None, Some(BLOCK), bytes(&block)),
        ],
        ..Resources::default()
    };
    let ran = run(m, &Config::default(), resources).expect("run");
    (ran.buffers[1].as_chunks::<4>().0.iter())
        .map(|&word| u32::from_le_bytes(word))
        .collect()
}

/// The blocks of `m`'s entry that load lines of the parameter block, with how many each loads.
fn loads(m: &TypedModule, lines: &[Value]) -> Vec<(BlockId, usize)> {
    let entry = &m.functions[m.entry.func.index()];
    (entry.blocks.iter())
        .map(|&b| {
            let insts = &m.blocks[b.index()].insts;
            let held = |n: &&InstNode| n.result.is_some_and(|v| lines.contains(&v));
            (b, insts.iter().filter(held).count())
        })
        .filter(|&(_, n)| n > 0)
        .collect()
}

#[test]
fn a_block_load_goes_to_its_first_use_and_into_no_construct() {
    let (before, lines) = kernel();
    let mut after = before.clone();
    let moved =
        sink_block_loads(&mut after, &lines, &mut Meter::new(&Budget::default())).expect("sink");
    // All but line 5's, which nothing uses.
    assert_eq!(moved, 5);
    after.rederive().expect("the edited module's records");
    assert_valid(after.clone(), &profile("amd-780m-radv").expect("a profile"));

    let first = after.functions[after.entry.func.index()].blocks[0];
    let spine = spine(&after, first);
    // The branch's merge, and the loop's.
    assert_eq!(spine.len(), 3);
    assert_eq!(loads(&before, &lines), [(first, 6)]);
    // Lines 0, 1 (ahead of the branch) and 5 in the first block, 2 and 3 (ahead of the loop) in the
    // branch's merge, and 4 in the loop's.
    let want = [(spine[0], 3), (spine[1], 2), (spine[2], 1)];
    assert_eq!(loads(&after, &lines), want);
    // Line 0's load stands right before the store of its word; line 1's behind that store.
    let insts = &after.blocks[first.index()].insts;
    let at = |of: &dyn Fn(&Inst) -> bool| -> Vec<usize> {
        (0..insts.len()).filter(|&i| of(&insts[i].inst)).collect()
    };
    let read: Vec<usize> = (0..insts.len())
        .filter(|&i| insts[i].result.is_some_and(|v| lines.contains(&v)))
        .collect();
    let stores = at(&|inst| matches!(inst, Inst::Store { .. }));
    assert_eq!(stores.len(), 1);
    assert!(
        read[1] < stores[0] && stores[0] < read[2],
        "{read:?} {stores:?}"
    );

    for (branch, trips) in [(0, 0), (1, 1), (1, 5)] {
        let has = if branch == 0 { 0 } else { 104 };
        let want = [100, has, 108, 112 * trips, 116 * 100];
        assert_eq!(stored(&before, branch, trips), want);
        assert_eq!(stored(&after, branch, trips), want);
    }
}

/// A second pass finds each load where it belongs.
#[test]
fn a_moved_load_stays() {
    let (mut once, lines) = kernel();
    let meter = &mut Meter::new(&Budget::default());
    sink_block_loads(&mut once, &lines, meter).expect("sink");
    let mut twice = once.clone();
    sink_block_loads(&mut twice, &lines, meter).expect("sink");
    assert_eq!(once.blocks, twice.blocks);
}
