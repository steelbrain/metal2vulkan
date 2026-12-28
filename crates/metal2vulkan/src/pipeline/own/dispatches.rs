//! [`OwnKernel::RangeDispatches`](super::OwnKernel::RangeDispatches).

use super::{advance, aligned, field, open, word};
use crate::pipeline::IndirectDispatchLayout;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ir::{BinOp, ExecMode, ExecModel, TypedModule};

/// The parameter block of [`OwnKernel::RangeDispatches`](super::OwnKernel::RangeDispatches): 8-byte
/// aligned, of [`COUNTS_AT`](Self::COUNTS_AT) bytes and [`COUNTS_BYTES`](Self::COUNTS_BYTES) a
/// command.
#[derive(Clone, Copy, Debug)]
pub struct RangeDispatches;

impl RangeDispatches {
    /// The device address (`u64`) of the range: Metal's `MTLIndirectCommandBufferExecutionRange`
    /// there, a `u32` location, then a `u32` length; a multiple of 4.
    pub const RANGE_AT: u32 = 0;
    /// The device address (`u64`) of the first command's `VkDispatchIndirectCommand` in its record
    /// (`IndirectDispatchLayout::counts`), a multiple of 4.
    pub const FROM_AT: u32 = 8;
    /// The bytes from one command's to the next (`u32`): the records' stride.
    pub const STRIDE_AT: u32 = 16;
    /// The first command (`u32`).
    pub const FIRST_AT: u32 = 20;
    /// The threadgroup size (`u32`, as `pack_nominal` packs it) of the commands whose counts the
    /// kernel writes, or [`ANY_SIZE`](Self::ANY_SIZE).
    pub const SIZE_AT: u32 = 24;
    /// The word of the pipeline state (`u32`, `IndirectDispatchLayout::state`) of the commands whose
    /// counts the kernel writes, or [`ANY_STATE`](Self::ANY_STATE).
    pub const STATE_AT: u32 = 28;
    /// The first command's `VkDispatchIndirectCommand`, command `p` past it at
    /// `COUNTS_AT + COUNTS_BYTES * p`: what the kernel writes.
    pub const COUNTS_AT: u32 = 32;
    /// At [`SIZE_AT`](Self::SIZE_AT): commands of any size, which no size packs to.
    pub const ANY_SIZE: u32 = u32::MAX;
    /// At [`STATE_AT`](Self::STATE_AT): commands of any state, whose word no state has.
    pub const ANY_STATE: u32 = 0;
    /// The bytes of a `VkDispatchIndirectCommand`.
    pub const COUNTS_BYTES: u32 = 12;
    /// Past the counts of a record's threadgroups, their size as their region packs it. Past those
    /// of its tiles lies another word of the record, which nothing is asked of.
    const SIZE_PAST_COUNTS: u32 =
        IndirectDispatchLayout::REGION_PAST_SLOTS + 12 - IndirectDispatchLayout::GROUPS_PAST_SLOTS;
}

/// [`OwnKernel::RangeDispatches`](super::OwnKernel::RangeDispatches).
pub(super) fn range_dispatches() -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let (mut fb, open) = open(&mut mb)?;
    let (u32_, u64_, block) = (open.u32_, open.u64_, open.block);
    let range = field(&mut fb, (u64_, 8), block, RangeDispatches::RANGE_AT)?;
    let from = field(&mut fb, (u64_, 8), block, RangeDispatches::FROM_AT)?;
    let stride = word(&mut fb, block, RangeDispatches::STRIDE_AT)?;
    let first = word(&mut fb, block, RangeDispatches::FIRST_AT)?;
    let size = word(&mut fb, block, RangeDispatches::SIZE_AT)?;
    let state = word(&mut fb, block, RangeDispatches::STATE_AT)?;
    let location = word(&mut fb, range, 0)?;
    let length = word(&mut fb, range, 4)?;
    let p = open.part(&mut fb)?;
    // In the range: from its location on, and fewer than its length past it, whose sum may pass 32
    // bits.
    let command = fb.binary(BinOp::IAdd, first, p)?;
    let from_location = fb.binary(BinOp::UGreaterThanEqual, command, location)?;
    let past = fb.binary(BinOp::ISub, command, location)?;
    let within = fb.binary(BinOp::ULessThan, past, length)?;
    let runs = fb.binary(BinOp::LogicalAnd, from_location, within)?;
    let offset = fb.binary(BinOp::IMul, p, stride)?;
    let from = advance(&mut fb, from, offset)?;
    // Of the size and of the state asked for.
    let mut runs = runs;
    for (asked, any, past) in [
        (
            size,
            RangeDispatches::ANY_SIZE,
            RangeDispatches::SIZE_PAST_COUNTS,
        ),
        (
            state,
            RangeDispatches::ANY_STATE,
            IndirectDispatchLayout::STATE_PAST_COUNTS,
        ),
    ] {
        let any = fb.u32_value(any)?;
        let any = fb.binary(BinOp::IEqual, asked, any)?;
        let held = word(&mut fb, from, past)?;
        let same = fb.binary(BinOp::IEqual, held, asked)?;
        let asked = fb.binary(BinOp::LogicalOr, any, same)?;
        runs = fb.binary(BinOp::LogicalAnd, runs, asked)?;
    }
    let bytes = fb.u32_value(RangeDispatches::COUNTS_BYTES)?;
    let offset = fb.binary(BinOp::IMul, p, bytes)?;
    let counts = fb.u32_value(RangeDispatches::COUNTS_AT)?;
    let offset = fb.binary(BinOp::IAdd, offset, counts)?;
    let to = advance(&mut fb, block, offset)?;
    let none = fb.u32_value(0)?;
    for axis in 0..3 {
        let count = word(&mut fb, from, 4 * axis)?;
        let count = fb.select(runs, count, none)?;
        let at = fb.u64_value(u64::from(4 * axis))?;
        let to = fb.binary(BinOp::IAdd, to, at)?;
        let to = fb.device_place(to, u32_)?;
        fb.store(to, count, aligned(4))?;
    }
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
    use super::{range_dispatches, RangeDispatches};
    use crate::pipeline::{own_kernel, OwnKernel};
    use crate::spirv::interp::{run as interpret, Buffer, Config, Resources};

    /// Where the interpreter puts the parameter block, the range and the records.
    const BLOCK: u64 = 0x1000_0000;
    const RANGE: u64 = 0x2000_0000;
    const RECORDS: u64 = 0x3000_0000;
    const STRIDE: usize = 80;
    const PLACE: usize = 8;

    /// The packed size of command `command`'s record.
    fn sized(command: u32) -> u32 {
        7 + command % 3
    }

    /// The word of the pipeline state of command `command`'s record.
    fn stated(command: u32) -> u32 {
        1 + command % 2
    }

    /// The counts of command `command`'s record.
    fn held(command: u32) -> [u32; 3] {
        [command + 1, 100 + command, 200 + command]
    }

    /// The counts the kernel writes of `commands` commands from `first` on over the range
    /// `location` for `length`, of those of `size` and of `state`, on the interpreter, and the
    /// records after it.
    fn counts(
        (first, commands): (u32, u32),
        (location, length): (u32, u32),
        (size, state): (u32, u32),
    ) -> (Vec<[u32; 3]>, Vec<u8>) {
        let module = range_dispatches().expect("the module");
        let mut records = vec![0xAB; (first + commands) as usize * STRIDE];
        for command in 0..first + commands {
            for (axis, count) in held(command).into_iter().enumerate() {
                let at = command as usize * STRIDE + PLACE + 4 * axis;
                records[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
            let past = RangeDispatches::SIZE_PAST_COUNTS as usize;
            let at = command as usize * STRIDE + PLACE + past;
            records[at..at + 4].copy_from_slice(&sized(command).to_le_bytes());
            let at = command as usize * STRIDE + PLACE + 12;
            records[at..at + 4].copy_from_slice(&stated(command).to_le_bytes());
        }
        let from = RECORDS + (first as usize * STRIDE + PLACE) as u64;
        let mut block = RANGE.to_le_bytes().to_vec();
        block.extend(from.to_le_bytes());
        block.extend((STRIDE as u32).to_le_bytes());
        block.extend(first.to_le_bytes());
        block.extend(size.to_le_bytes());
        block.extend(state.to_le_bytes());
        assert_eq!(block.len(), RangeDispatches::COUNTS_AT as usize);
        let bytes = RangeDispatches::COUNTS_BYTES * commands;
        block.resize(block.len() + bytes as usize, 0xAB);
        let range: Vec<u8> = [location, length]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let buffer = |address, bytes| Buffer {
            slot: None,
            address: Some(address),
            bytes,
        };
        let resources = Resources {
            buffers: vec![
                buffer(BLOCK, block),
                buffer(RANGE, range),
                buffer(RECORDS, records),
            ],
            push: BLOCK.to_le_bytes().to_vec(),
            spec: Default::default(),
        };
        let config = Config {
            workgroups: [commands, 1, 1],
            ..Config::default()
        };
        let mut out = interpret(&module, &config, resources).expect("the run");
        let records = out.buffers.swap_remove(2);
        let words = out.buffers[0][RangeDispatches::COUNTS_AT as usize..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect::<Vec<u32>>();
        (words.as_chunks::<3>().0.to_vec(), records)
    }

    /// Each command of the range, of the size and the state asked for, has its record's counts and any other
    /// none, over ranges before, across, inside and past the commands, empty, and of the widest
    /// `u32`s; the records hold what they held.
    #[test]
    fn a_command_outside_the_range_dispatches_nothing_and_no_record_changes() {
        for (first, commands) in [(0, 9), (5, 7), (3, 1)] {
            let end = first + commands;
            let ranges = [
                (0, end),
                (0, 0),
                (first, commands),
                (first + 1, 2),
                (0, first),
                (0, first + 1),
                (end - 1, 9),
                (end, 4),
                (0, u32::MAX),
                (first + 1, u32::MAX),
                (u32::MAX, u32::MAX),
            ];
            let sizes = [RangeDispatches::ANY_SIZE, sized(1), sized(2), 99];
            let states = [RangeDispatches::ANY_STATE, stated(1), 99];
            let each = ranges
                .into_iter()
                .flat_map(|range| sizes.map(|size| (range, size)))
                .flat_map(|of| states.map(|state| (of, state)));
            for (((location, length), size), state) in each {
                let (counts, records) =
                    counts((first, commands), (location, length), (size, state));
                let end = u64::from(location) + u64::from(length);
                let want: Vec<[u32; 3]> = (first..first + commands)
                    .map(|c| {
                        match c >= location
                            && u64::from(c) < end
                            && (size == RangeDispatches::ANY_SIZE || size == sized(c))
                            && (state == RangeDispatches::ANY_STATE || state == stated(c))
                        {
                            true => held(c),
                            false => [0; 3],
                        }
                    })
                    .collect();
                let what = format!(
                    "{commands} from {first}, the range {location} for {length}, of {size}, \
                     state {state}"
                );
                assert_eq!(counts, want, "{what}");
                let same = (0..first + commands).all(|c| {
                    let at = c as usize * STRIDE;
                    let words: Vec<u8> = held(c).iter().flat_map(|w| w.to_le_bytes()).collect();
                    let past = at + PLACE + RangeDispatches::SIZE_PAST_COUNTS as usize;
                    records[at..at + PLACE].iter().all(|&b| b == 0xAB)
                        && records[at + PLACE..at + PLACE + 12] == words
                        && records[past..past + 4] == sized(c).to_le_bytes()
                        && records[at + PLACE + 12..at + PLACE + 16] == stated(c).to_le_bytes()
                });
                assert!(same, "{what}: a record changed");
            }
        }
    }

    /// The kernel is valid SPIR-V (the owned verifier and `spirv-val`) on every committed profile,
    /// and the public function makes it there.
    #[test]
    fn the_range_kernel_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        for (stem, profile) in &profiles {
            let module = range_dispatches().expect("the module");
            if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                panic!("{stem}: {e}");
            }
            if let Err(e) = own_kernel(OwnKernel::RangeDispatches, profile) {
                panic!("{stem}: {e}");
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }
}
