//! [`OwnKernel::VisibilityResults`](super::OwnKernel::VisibilityResults): the visibility results
//! a consumer's render pass writes by a sum of occlusion query counts rather than by one count
//! copied in place. Workgroup `r`, of one invocation, reads record `r` of the parameter block, at
//! `VisibilityResults::RECORD * r`: the device address of the result's word, the device address of
//! its counts (each a `u64`, one after another), how many there are, and how their sum goes into
//! the word ([`VisibilityResults::WRITE`], [`VisibilityResults::ADD_LOW`],
//! [`VisibilityResults::ADD`] or [`VisibilityResults::OR`]). It adds the counts in a loop and
//! stores the word once. No two records of one dispatch name one word.

use super::k32;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, ExecMode, ExecModel, IoDir, MemAccess, Type, TypedModule,
    Unrolling,
};

/// The parameter block of [`OwnKernel::VisibilityResults`](super::OwnKernel::VisibilityResults):
/// records of [`RECORD`](Self::RECORD) bytes each, 8-byte aligned, record `r` at `RECORD * r`;
/// the kernel is dispatched with a workgroup a record.
#[derive(Clone, Copy, Debug)]
pub struct VisibilityResults;

impl VisibilityResults {
    /// The device address (`u64`) of the result's word, a multiple of 8, which the kernel reads
    /// and writes.
    pub const WORD_AT: u32 = 0;
    /// The device address (`u64`) of the record's first count, a multiple of 8: `u64`s, one
    /// after another, which nothing writes while the kernel runs.
    pub const COUNTS_AT: u32 = 8;
    /// The record's counts (`u32`), 0 or more.
    pub const COUNT_AT: u32 = 16;
    /// How the sum of the counts goes into the word (`u32`): [`WRITE`](Self::WRITE),
    /// [`ADD_LOW`](Self::ADD_LOW), [`ADD`](Self::ADD) or [`OR`](Self::OR).
    pub const HOW_AT: u32 = 20;
    /// A record's bytes.
    pub const RECORD: u32 = 24;
    /// The word becomes the sum.
    pub const WRITE: u32 = 0;
    /// The sum is added to the word's low 32 bits, which wrap there; its high 32 bits stay.
    pub const ADD_LOW: u32 = 1;
    /// The sum is added to the word, all 64 bits, which wrap.
    pub const ADD: u32 = 2;
    /// The sum is ORed into the word.
    pub const OR: u32 = 3;
}

/// A `u64` constant.
fn k64(fb: &mut FunctionBuilder<'_>, u64_: TypeId, v: u64) -> BResult<Value> {
    let c = fb.module().constant(Constant::Scalar {
        ty: u64_,
        bits: ConstBits(v),
    })?;
    fb.module().const_value(c)
}

/// `address + offset`, `offset` a `u32` widened.
fn advance(
    fb: &mut FunctionBuilder<'_>,
    u64_: TypeId,
    address: Value,
    offset: Value,
) -> BResult<Value> {
    let offset = fb.convert(ConvOp::UConvert, offset, u64_)?;
    fb.binary(BinOp::IAdd, address, offset)
}

/// The `ty` at `offset` bytes past device address `address`, aligned to `bytes`, which nothing
/// writes while the kernel runs.
fn field(
    fb: &mut FunctionBuilder<'_>,
    (ty, bytes): (TypeId, u32),
    address: Value,
    offset: u32,
) -> BResult<Value> {
    let u64_ = fb.module().ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let at = match offset {
        0 => address,
        offset => {
            let offset = k64(fb, u64_, u64::from(offset))?;
            fb.binary(BinOp::IAdd, address, offset)?
        }
    };
    let place = fb.device_place_read_only(at, ty)?;
    fb.load(place, aligned(bytes))
}

fn aligned(bytes: u32) -> MemAccess {
    MemAccess {
        aligned: Some(bytes),
        ..MemAccess::default()
    }
}

/// [`OwnKernel::VisibilityResults`](super::OwnKernel::VisibilityResults).
pub(super) fn visibility_results() -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let u64_ = mb.ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
    let void = mb.ty(Type::Void)?;
    let member = mb.push_member(PushField::ArgumentTableAddress, u64_, 0)?;
    let push = mb.push_global()?;
    let group = mb.builtin(crate::spv::BuiltIn::WorkgroupId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let base = fb.module().global_value(push)?;
    let index = k32(&mut fb, member.index)?;
    let at = fb.access_chain(base, &[index])?;
    let block = fb.load(at, MemAccess::default())?;
    let group = fb.module().global_value(group)?;
    let group = fb.load(group, MemAccess::default())?;
    let r = fb.composite_extract(group, &[0])?;
    let size = k32(&mut fb, VisibilityResults::RECORD)?;
    let offset = fb.binary(BinOp::IMul, r, size)?;
    let record = advance(&mut fb, u64_, block, offset)?;
    let word_at = field(&mut fb, (u64_, 8), record, VisibilityResults::WORD_AT)?;
    let counts = field(&mut fb, (u64_, 8), record, VisibilityResults::COUNTS_AT)?;
    let count = field(&mut fb, (u32_, 4), record, VisibilityResults::COUNT_AT)?;
    let how = field(&mut fb, (u32_, 4), record, VisibilityResults::HOW_AT)?;
    // The sum of the counts: count `i` at `counts + 8 * i`.
    let [sum, i] = [fb.local_var(u64_, None)?, fb.local_var(u32_, None)?];
    let [sum, i] = [fb.var_ptr(sum)?, fb.var_ptr(i)?];
    let zero = k64(&mut fb, u64_, 0)?;
    let first = k32(&mut fb, 0)?;
    fb.store(sum, zero, MemAccess::default())?;
    fb.store(i, first, MemAccess::default())?;
    let body: LoopFn<'_, ()> = Box::new(move |fb, cx, lc| {
        let at = fb.load(i, MemAccess::default())?;
        let done = fb.binary(BinOp::UGreaterThanEqual, at, count)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        let eight = k32(fb, 8)?;
        let bytes = fb.binary(BinOp::IMul, at, eight)?;
        let place = advance(fb, u64_, counts, bytes)?;
        let place = fb.device_place_read_only(place, u64_)?;
        let one = fb.load(place, aligned(8))?;
        let total = fb.load(sum, MemAccess::default())?;
        let total = fb.binary(BinOp::IAdd, total, one)?;
        fb.store(sum, total, MemAccess::default())?;
        let next = k32(fb, 1)?;
        let next = fb.binary(BinOp::IAdd, at, next)?;
        fb.store(i, next, MemAccess::default())
    });
    let spec = LoopSpec {
        exit_sel: None,
        unrolling: Unrolling::DontUnroll,
    };
    fb.loop_(&mut (), spec, body)?;
    let sum = fb.load(sum, MemAccess::default())?;
    let word = fb.device_place(word_at, u64_)?;
    let old = fb.load(word, aligned(8))?;
    let added = fb.binary(BinOp::IAdd, old, sum)?;
    let low = k64(&mut fb, u64_, 0xffff_ffff)?;
    let high = k64(&mut fb, u64_, 0xffff_ffff_0000_0000)?;
    let low = fb.binary(BinOp::BitwiseAnd, added, low)?;
    let high = fb.binary(BinOp::BitwiseAnd, old, high)?;
    let added_low = fb.binary(BinOp::BitwiseOr, high, low)?;
    let ored = fb.binary(BinOp::BitwiseOr, old, sum)?;
    let [write, add_low, add] = [
        VisibilityResults::WRITE,
        VisibilityResults::ADD_LOW,
        VisibilityResults::ADD,
    ]
    .map(|code| -> BResult<Value> {
        let code = k32(&mut fb, code)?;
        fb.binary(BinOp::IEqual, how, code)
    });
    let value = fb.select(add?, added, ored)?;
    let value = fb.select(add_low?, added_low, value)?;
    let value = fb.select(write?, sum, value)?;
    fb.store(word, value, aligned(8))?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )?;
    mb.finalize()
}

#[cfg(test)]
mod tests {
    use super::{visibility_results, VisibilityResults};
    use crate::pipeline::own::{own_kernel, OwnKernel};
    use crate::spirv::interp::{run, Buffer, Config, Resources};

    /// Where the interpreter puts the parameter block, the counts and the words.
    const BLOCK: u64 = 0x1000_0000;
    const COUNTS: u64 = 0x2000_0000;
    const WORDS: u64 = 0x3000_0000;

    /// One record: its word's index, its first count's index, its counts and how.
    type Record = (u64, u64, u32, u32);

    /// The words the kernel leaves, `words` holding them first, one record a workgroup over
    /// `counts`.
    fn sums(records: &[Record], counts: &[u64], words: &[u64]) -> Vec<u64> {
        let module = visibility_results().expect("the module");
        let mut block = Vec::new();
        for &(word, first, count, how) in records {
            block.extend((WORDS + 8 * word).to_le_bytes());
            block.extend((COUNTS + 8 * first).to_le_bytes());
            block.extend(count.to_le_bytes());
            block.extend(how.to_le_bytes());
        }
        assert_eq!(
            block.len(),
            VisibilityResults::RECORD as usize * records.len()
        );
        let bytes =
            |values: &[u64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let resources = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(BLOCK),
                    bytes: block,
                },
                Buffer {
                    slot: None,
                    address: Some(COUNTS),
                    bytes: bytes(counts),
                },
                Buffer {
                    slot: None,
                    address: Some(WORDS),
                    bytes: bytes(words),
                },
            ],
            push: BLOCK.to_le_bytes().to_vec(),
            spec: Default::default(),
        };
        let config = Config {
            workgroups: [records.len() as u32, 1, 1],
            ..Config::default()
        };
        let out = run(&module, &config, resources).expect("the run");
        (out.buffers[2].as_chunks::<8>().0.iter())
            .map(|w| u64::from_le_bytes(*w))
            .collect()
    }

    /// Each record's sum goes into its word as it says: written in place, added into the low 32
    /// bits (which wrap, the high 32 bits kept), added into all 64 (which carry into the high
    /// half), and ORed; a record of no counts sums 0; a word no record names keeps its value.
    #[test]
    fn each_record_s_sum_goes_into_its_word_as_it_says() {
        let (write, add_low, add, or) = (
            VisibilityResults::WRITE,
            VisibilityResults::ADD_LOW,
            VisibilityResults::ADD,
            VisibilityResults::OR,
        );
        let counts = [16, 32, 64, 1, 0xffff_fff0, 7];
        let words = [
            0xaaaa_aaaa_aaaa_aaaa,
            100,
            0xffff_ffff_ffff_fff8,
            0xffff_fff8,
            2,
            9,
            0xffff_ffff_ffff_fff0,
            5,
        ];
        let records = [
            (0, 0, 3, write),
            (1, 0, 1, add_low),
            (2, 0, 1, add_low),
            (3, 4, 1, add),
            (4, 0, 2, or),
            (5, 0, 0, or),
            (6, 4, 2, write),
        ];
        let want = [
            112,
            116,
            0xffff_ffff_0000_0008,
            0x1_ffff_ffe8,
            2 | 48,
            9,
            0xffff_fff7,
            5,
        ];
        assert_eq!(sums(&records, &counts, &words), want);
    }

    /// A record of many counts sums them all, in the order it holds; one of none writes 0.
    #[test]
    fn a_record_sums_every_count_it_holds() {
        let counts: Vec<u64> = (1..=300).collect();
        let records = [
            (0, 0, 300, VisibilityResults::WRITE),
            (1, 299, 0, VisibilityResults::WRITE),
        ];
        assert_eq!(sums(&records, &counts, &[7, 7]), [45_150, 0]);
    }

    /// The kernel is valid SPIR-V (the owned verifier and `spirv-val`) on every committed profile,
    /// and the public function makes it there.
    #[test]
    fn the_visibility_kernel_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        for (stem, profile) in &profiles {
            let module = visibility_results().expect("the module");
            if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                panic!("{stem}: {e}");
            }
            if let Err(e) = own_kernel(OwnKernel::VisibilityResults, profile) {
                panic!("{stem}: {e}");
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }
}
