//! [`OwnKernel::RangeDispatches`](super::OwnKernel::RangeDispatches).

use super::{advance, aligned, field, open, word};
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
    /// The first command's `VkDispatchIndirectCommand`, command `p` past it at
    /// `COUNTS_AT + COUNTS_BYTES * p`: what the kernel writes.
    pub const COUNTS_AT: u32 = 24;
    /// The bytes of a `VkDispatchIndirectCommand`.
    pub const COUNTS_BYTES: u32 = 12;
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
    const STRIDE: usize = 40;
    const PLACE: usize = 8;

    /// The counts of command `command`'s record.
    fn held(command: u32) -> [u32; 3] {
        [command + 1, 100 + command, 200 + command]
    }

    /// The counts the kernel writes of `commands` commands from `first` on over the range
    /// `location` for `length`, on the interpreter, and the records after it.
    fn counts(first: u32, commands: u32, location: u32, length: u32) -> (Vec<[u32; 3]>, Vec<u8>) {
        let module = range_dispatches().expect("the module");
        let mut records = vec![0xAB; (first + commands) as usize * STRIDE];
        for command in 0..first + commands {
            for (axis, count) in held(command).into_iter().enumerate() {
                let at = command as usize * STRIDE + PLACE + 4 * axis;
                records[at..at + 4].copy_from_slice(&count.to_le_bytes());
            }
        }
        let from = RECORDS + (first as usize * STRIDE + PLACE) as u64;
        let mut block = RANGE.to_le_bytes().to_vec();
        block.extend(from.to_le_bytes());
        block.extend((STRIDE as u32).to_le_bytes());
        block.extend(first.to_le_bytes());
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

    /// Each command of the range has its record's counts and each outside it none, over ranges
    /// before, across, inside and past the commands, empty, and of the widest `u32`s; the records
    /// hold what they held.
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
            for (location, length) in ranges {
                let (counts, records) = counts(first, commands, location, length);
                let end = u64::from(location) + u64::from(length);
                let want: Vec<[u32; 3]> = (first..first + commands)
                    .map(|c| match c >= location && u64::from(c) < end {
                        true => held(c),
                        false => [0; 3],
                    })
                    .collect();
                let what = format!("{commands} from {first}, the range {location} for {length}");
                assert_eq!(counts, want, "{what}");
                let same = (0..first + commands).all(|c| {
                    let at = c as usize * STRIDE;
                    let words: Vec<u8> = held(c).iter().flat_map(|w| w.to_le_bytes()).collect();
                    records[at..at + PLACE].iter().all(|&b| b == 0xAB)
                        && records[at + PLACE..at + PLACE + 12] == words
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
