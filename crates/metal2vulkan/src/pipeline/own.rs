//! The kernels and draws a consumer runs for its own work beside a program's ([`OwnKernel`],
//! [`own_draw`]), built from no Metal function. Each has the interface every function the
//! translator compiles has: the pipeline layout's one push range, which holds the module's one
//! field at offset 0, the device address (`u64`) of its parameter block in memory the consumer
//! writes for the dispatch or draw ([`PushField::ArgumentTableAddress`]), but for
//! [`own_clear_draw`]'s, which takes its colour there ([`ClearPush`]). A kernel is a compute
//! stage, entry point `main`, dispatched with the workgroups the kernel names; one names no
//! descriptor but [`OwnKernel::SamplesToBytes`], which reads set 1's sampled-image array, and
//! [`OwnKernel::YCbCrStore`], which reads it and writes set 1's storage-image array. The push range
//! of [`OwnKernel::AstcUnpack`] and of [`OwnKernel::EtcUnpack`] holds its parameters themselves, in
//! place of their address ([`PushField::OwnBlock`]).

mod astc;
mod clears;
mod converted;
mod dispatches;
mod etc;
mod levels;
mod samples;
mod stencils;
mod unpack;
mod visibility;

pub use clears::{own_clear_draw, ClearPush};
pub(crate) use converted::plane_texels;
pub use converted::{ConvertedLayout, ConvertedPlanes, YCbCrStoreBlock};
pub use dispatches::RangeDispatches;
pub use levels::{own_level_draw, LevelBlock, LevelSource, LevelTexels};
pub use samples::{
    own_draw, own_ycbcr_draw, OwnDrawModules, SampleAspect, SampleBytes, SampleWrite, TexelBytes,
    YCbCrDraw,
};
pub use stencils::{own_stencil_draw, StencilBlock};
pub use unpack::UnpackBlock;
pub use visibility::VisibilityResults;

use crate::bind::EtcDecode;
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::ir::{BinOp, ConvOp, ExecMode, ExecModel, IoDir, MemAccess, Type, TypedModule};

/// A kernel of a consumer's own work.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OwnKernel {
    /// The sequence counts of an execution of an indirect command buffer's commands over the range
    /// a buffer holds (Metal's `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`)
    /// that runs a run of the buffer's neighbouring commands (all of them, where they inherit the
    /// encoder's pipeline state) as parts from the run's first, each part a
    /// `vkCmdExecuteGeneratedCommandsEXT` whose `sequenceCountAddress` is its count. Workgroup `p`
    /// writes part `p`'s count: how many of its commands, from its first, it runs. That is through
    /// the range's last command, and none for a part wholly before the range's location or wholly
    /// past its end; a part that holds the location runs its commands before it too, which the
    /// vertex function's range test skips. The range is clamped to the run's end. Its
    /// parameter block is [`ExecutionCounts`]'s, and it is dispatched with a workgroup a part.
    ExecutionCounts,
    /// The workgroup counts of an execution of an indirect command buffer's dispatches over the
    /// range a buffer holds (Metal's
    /// `-[MTLComputeCommandEncoder executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:]`),
    /// for neighbouring commands: workgroup `p` writes command `p`'s `VkDispatchIndirectCommand`,
    /// the one its record holds where the command lies in the range, and is of the threadgroup size
    /// and of the pipeline state asked for, and one of no workgroups where it is not. It writes no record, so an execution of the same commands over another range
    /// finds them whole. Its parameter block is [`RangeDispatches`]'s, and it is dispatched with a
    /// workgroup a command.
    RangeDispatches,
    /// The units of each sample of a region of a multisample texture's depth, stencil or colour,
    /// read through the texture's element of set 1's sampled-image array (binding 0) and stored
    /// into memory at a device address: of a stencil or a 16-bit depth, Metal's copy of such a
    /// texture into a buffer, in Metal's layout (`samples`'s module docs). Its parameter block is [`SampleBytes`]'s; it is
    /// dispatched with `ceil(width * samples / 64)` workgroups along x and one a row of the
    /// region along y.
    SamplesToBytes {
        /// The aspect it copies.
        aspect: SampleAspect,
        /// Whether the texture's element is a 2D multisample array's view, which the kernel
        /// reads at [`SampleBytes::LAYER_AT`]'s slice.
        arrayed: bool,
    },
    /// Visibility results written as a sum of occlusion query counts (Metal's
    /// `setVisibilityResultMode:offset:` of a pass whose rendering ended while a count ran, or
    /// whose `visibilityResultType` is `Accumulate`): workgroup `r` adds the counts record `r`
    /// names and puts the sum into its word, in place of it, into its low 32 bits, into all 64,
    /// or ORed. Its parameter block is [`VisibilityResults`]'s, and it is dispatched with a
    /// workgroup a record.
    VisibilityResults,
    /// A render pass's store of a texture of a converted two-plane YCbCr format held as its
    /// planes (`YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`,
    /// `YCBCR10_422_2P`, `YCBCR10_444_2P` and the 4:2:0 and 4:4:4 ones'
    /// `_sRGB` twins, whose colours it takes through the sRGB curve): the pass's image of floats
    /// read through set 1's sampled-image array, each texel's codes as Metal stores them
    /// (`bind::ycbcr_store`), written through set 1's storage-image array into the planes, over
    /// a box of luma texels. Its parameter block is [`YCbCrStoreBlock`]'s, and it is dispatched
    /// as that block says. No Metal counterpart: Metal's tile stores the texture's planes itself,
    /// and this dispatch, with the image of floats it reads, is work Metal does not do.
    YCbCrStore(ConvertedPlanes),
    /// A box of blocks of an LDR or `_sRGB` ASTC texture's level, read at one device address and
    /// written at another as texels of four bytes, decoded as Metal decodes them
    /// ([`AstcDecode`](crate::bind::AstcDecode)): for a consumer that keeps such a texture on a
    /// device without the format, and copies the texels into the image shaders read. Its
    /// parameters, [`UnpackBlock`]'s, are pushed themselves, and it is dispatched as they say.
    /// No Metal counterpart: an Apple GPU's sampler reads the blocks.
    AstcUnpack,
    /// As [`AstcUnpack`](Self::AstcUnpack), of an ETC2 or EAC texture whose blocks decode as given,
    /// sRGB or not: texels of [`EtcDecode::unpacked_bytes`] bytes, an 8-bit format's four codes as
    /// Metal decodes them, or an 11-bit format's channels as the 16-bit normalized codes nearest
    /// what Metal reads ([`EtcDecode::unpacked`]).
    EtcUnpack(EtcDecode),
}

/// The parameter block of [`OwnKernel::ExecutionCounts`]: 8-byte aligned, of
/// [`COUNTS_AT`](Self::COUNTS_AT) bytes and 4 a part.
#[derive(Clone, Copy, Debug)]
pub struct ExecutionCounts;

impl ExecutionCounts {
    /// The device address (`u64`) of the range: Metal's `MTLIndirectCommandBufferExecutionRange`
    /// there, a `u32` location, then a `u32` length; a multiple of 4.
    pub const RANGE_AT: u32 = 0;
    /// One past the run's last command (`u32`): the buffer's commands, for a run of all of them.
    pub const CAPACITY_AT: u32 = 8;
    /// The commands of each part (`u32`, not 0); the last part holds the rest.
    pub const PART_AT: u32 = 12;
    /// The run's first command (`u32`), part 0's first.
    pub const FIRST_AT: u32 = 16;
    /// Part 0's count (`u32`), part `p`'s at `COUNTS_AT + 4 * p`: what the kernel writes.
    pub const COUNTS_AT: u32 = 20;
}

/// `kernel`'s SPIR-V for a device of `profile` (entry point `main`), verified as a compiled
/// function's module is, set 1's sampled-image array at binding 0 and its storage-image array at
/// binding 1 where it reaches them.
///
/// Err: what the verifier finds the profile lacks.
pub fn own_kernel(kernel: OwnKernel, profile: &DeviceProfile) -> Result<Vec<u32>, Error> {
    let module = match kernel {
        OwnKernel::ExecutionCounts => execution_counts()?,
        OwnKernel::RangeDispatches => dispatches::range_dispatches()?,
        OwnKernel::SamplesToBytes { aspect, arrayed } => {
            samples::samples_to_bytes(aspect, arrayed)?
        }
        OwnKernel::VisibilityResults => visibility::visibility_results()?,
        OwnKernel::YCbCrStore(planes) => converted::ycbcr_store(planes)?,
        OwnKernel::AstcUnpack => astc::unpack_blocks()?,
        OwnKernel::EtcUnpack(decode) => etc::unpack_blocks(decode)?,
    };
    samples::verified(module, profile)
}

/// An access of memory aligned to `bytes`.
fn aligned(bytes: u32) -> MemAccess {
    MemAccess {
        aligned: Some(bytes),
        ..MemAccess::default()
    }
}

/// The `ty` at `offset` bytes past device address `address`, aligned to `bytes`, which nothing
/// writes while the kernel runs.
fn field(
    fb: &mut FunctionBuilder<'_>,
    (ty, bytes): (TypeId, u32),
    address: Value,
    offset: u32,
) -> BResult<Value> {
    let at = match offset {
        0 => address,
        offset => {
            let offset = fb.u64_value(u64::from(offset))?;
            fb.binary(BinOp::IAdd, address, offset)?
        }
    };
    let place = fb.device_place_read_only(at, ty)?;
    fb.load(place, aligned(bytes))
}

/// The `u32` at `offset` bytes past device address `address`, as [`field`].
fn word(fb: &mut FunctionBuilder<'_>, address: Value, offset: u32) -> BResult<Value> {
    let u32_ = fb.uint_ty(32)?;
    field(fb, (u32_, 4), address, offset)
}

/// `address + offset`, `offset` a `u32` widened.
fn advance(fb: &mut FunctionBuilder<'_>, address: Value, offset: Value) -> BResult<Value> {
    let u64_ = fb.uint_ty(64)?;
    let offset = fb.convert(ConvOp::UConvert, offset, u64_)?;
    fb.binary(BinOp::IAdd, address, offset)
}

/// What a kernel of the crate's own starts with.
struct Open {
    u32_: TypeId,
    u64_: TypeId,
    /// `WorkgroupId`.
    group: GlobalId,
    /// The device address its one push field holds, of the block it reads.
    block: Value,
}

/// Start a kernel of the crate's own.
fn open(mb: &mut ModuleBuilder) -> BResult<(FunctionBuilder<'_>, Open)> {
    let u32_ = mb.uint_ty(32)?;
    let u64_ = mb.uint_ty(64)?;
    let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, u64_, 0)?;
    let push = mb.push_global()?;
    let group = mb.builtin(crate::spv::BuiltIn::WorkgroupId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let base = fb.module().global_value(push)?;
    let member = fb.u32_value(field.index)?;
    let at = fb.access_chain(base, &[member])?;
    let block = fb.load(at, MemAccess::default())?;
    let open = Open {
        u32_,
        u64_,
        group,
        block,
    };
    Ok((fb, open))
}

impl Open {
    /// The part of the dispatch this threadgroup does: its position along the first axis.
    fn part(&self, fb: &mut FunctionBuilder<'_>) -> BResult<Value> {
        let group = fb.module().global_value(self.group)?;
        let group = fb.load(group, MemAccess::default())?;
        fb.composite_extract(group, &[0])
    }
}

/// The lesser of `a` and `b`, unsigned.
fn umin(fb: &mut FunctionBuilder<'_>, a: Value, b: Value) -> BResult<Value> {
    let less = fb.binary(BinOp::ULessThan, a, b)?;
    fb.select(less, a, b)
}

/// [`OwnKernel::ExecutionCounts`].
fn execution_counts() -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let (mut fb, open) = open(&mut mb)?;
    let (u32_, u64_, block) = (open.u32_, open.u64_, open.block);
    let range_at = fb.device_place_read_only(block, u64_)?;
    let range = fb.load(range_at, aligned(8))?;
    let capacity = word(&mut fb, block, ExecutionCounts::CAPACITY_AT)?;
    let part = word(&mut fb, block, ExecutionCounts::PART_AT)?;
    let run = word(&mut fb, block, ExecutionCounts::FIRST_AT)?;
    let location = word(&mut fb, range, 0)?;
    let length = word(&mut fb, range, 4)?;
    let p = open.part(&mut fb)?;
    // The range, clamped to the run's end: `[first, end)`.
    let first = umin(&mut fb, location, capacity)?;
    let room = fb.binary(BinOp::ISub, capacity, first)?;
    let taken = umin(&mut fb, length, room)?;
    let end = fb.binary(BinOp::IAdd, first, taken)?;
    // Part `p`: `[start, stop)`.
    let start = fb.binary(BinOp::IMul, p, part)?;
    let start = fb.binary(BinOp::IAdd, start, run)?;
    let past = fb.binary(BinOp::IAdd, start, part)?;
    let stop = umin(&mut fb, past, capacity)?;
    let before_stop = fb.binary(BinOp::ULessThan, first, stop)?;
    let after_start = fb.binary(BinOp::UGreaterThan, end, start)?;
    let holds = fb.binary(BinOp::LogicalAnd, before_stop, after_start)?;
    let through = umin(&mut fb, end, stop)?;
    let runs = fb.binary(BinOp::ISub, through, start)?;
    let none = fb.u32_value(0)?;
    let count = fb.select(holds, runs, none)?;
    let four = fb.u32_value(4)?;
    let offset = fb.binary(BinOp::IMul, p, four)?;
    let counts = fb.u32_value(ExecutionCounts::COUNTS_AT)?;
    let offset = fb.binary(BinOp::IAdd, offset, counts)?;
    let to = advance(&mut fb, block, offset)?;
    let to = fb.device_place(to, u32_)?;
    fb.store(to, count, aligned(4))?;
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
    use super::{
        execution_counts, own_kernel, own_ycbcr_draw, samples, ConvertedLayout, ConvertedPlanes,
        ExecutionCounts, OwnKernel, YCbCrDraw,
    };
    use crate::metal::format::{YCbCrMatrix, YCbCrRange};
    use crate::spirv::interp::{run as interpret, Buffer, Config, Resources};

    /// Where the interpreter puts the parameter block and the range.
    const BLOCK: u64 = 0x1000_0000;
    const RANGE: u64 = 0x2000_0000;

    /// Part `p`'s count by brute force: one past the part's last command in the range, less the
    /// part's first; 0 where none of its commands is in the range.
    fn want((run, capacity): (u32, u32), part: u32, location: u32, length: u32) -> Vec<u32> {
        let end = u64::from(location) + u64::from(length);
        let held = |c: u32| c >= location && u64::from(c) < end;
        (0..(capacity - run).div_ceil(part))
            .map(|p| {
                let start = run + p * part;
                let stop = (start + part).min(capacity);
                (start..stop)
                    .rev()
                    .find(|&c| held(c))
                    .map_or(0, |c| c + 1 - start)
            })
            .collect()
    }

    /// The counts the kernel writes on the interpreter, every count's word filled with a mark
    /// first.
    fn counts((run, capacity): (u32, u32), part: u32, location: u32, length: u32) -> Vec<u32> {
        let module = execution_counts().expect("the module");
        let parts = (capacity - run).div_ceil(part);
        let mut block = RANGE.to_le_bytes().to_vec();
        block.extend(capacity.to_le_bytes());
        block.extend(part.to_le_bytes());
        block.extend(run.to_le_bytes());
        assert_eq!(block.len(), ExecutionCounts::COUNTS_AT as usize);
        block.resize(block.len() + 4 * parts as usize, 0xAB);
        let range: Vec<u8> = [location, length]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let resources = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(BLOCK),
                    bytes: block,
                },
                Buffer {
                    slot: None,
                    address: Some(RANGE),
                    bytes: range,
                },
            ],
            push: BLOCK.to_le_bytes().to_vec(),
            spec: Default::default(),
        };
        let config = Config {
            workgroups: [parts, 1, 1],
            ..Config::default()
        };
        let out = interpret(&module, &config, resources).expect("the run");
        (out.buffers[0][ExecutionCounts::COUNTS_AT as usize..]
            .as_chunks::<4>()
            .0
            .iter())
        .map(|w| u32::from_le_bytes(*w))
        .collect()
    }

    /// Each part's count runs through the range's last command and no further, none for a part
    /// wholly before the location or past the end, over ranges at location 0, inside a part,
    /// across parts, empty, past the commands and of the widest `u32`s; of a buffer's every
    /// command, and of runs that begin and end inside it.
    #[test]
    fn each_parts_count_runs_through_the_ranges_last_command() {
        let all = [(10, 4), (785, 785), (1, 1), (64, 7), (8162, 2701)];
        let runs = [((3, 4), 1), ((5, 10), 4), ((100, 785), 785), ((63, 64), 7)];
        let all = all.map(|(capacity, part)| ((0, capacity), part));
        for ((run, capacity), part) in all.into_iter().chain(runs) {
            let ranges = [
                (0, capacity),
                (0, 0),
                (0, 3),
                (3, 2),
                (5, 3),
                (part, part),
                (part + part / 2, part),
                (capacity - 1, 100),
                (capacity + 2, 5),
                (0, u32::MAX),
                (u32::MAX, u32::MAX),
            ];
            for (location, length) in ranges {
                assert_eq!(
                    counts((run, capacity), part, location, length),
                    want((run, capacity), part, location, length),
                    "commands {run} to {capacity} in parts of {part}, the range {location} for \
                     {length}"
                );
            }
        }
    }

    /// The kernel is valid SPIR-V (the owned verifier and `spirv-val`) on every committed profile,
    /// and the public function makes it there.
    #[test]
    fn the_count_kernel_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        for (stem, profile) in &profiles {
            let module = execution_counts().expect("the module");
            if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                panic!("{stem}: {e}");
            }
            if let Err(e) = own_kernel(OwnKernel::ExecutionCounts, profile) {
                panic!("{stem}: {e}");
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }

    /// The converted formats' loads, one of each layout, range and matrix.
    fn converted_loads() -> Vec<YCbCrDraw> {
        let mut loads = Vec::new();
        for layout in [
            ConvertedLayout::Ycbcr8420,
            ConvertedLayout::Ycbcr8422,
            ConvertedLayout::Ycbcr8444,
            ConvertedLayout::Ycbcr10420,
            ConvertedLayout::Ycbcr10422,
            ConvertedLayout::Ycbcr10444,
            ConvertedLayout::Ycbcr8420Srgb,
            ConvertedLayout::Ycbcr8444Srgb,
            ConvertedLayout::Ycbcr10420Srgb,
            ConvertedLayout::Ycbcr10444Srgb,
        ] {
            for range in [YCbCrRange::Video, YCbCrRange::Full] {
                for matrix in [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020] {
                    loads.push(YCbCrDraw::LoadConverted(ConvertedPlanes {
                        layout,
                        range,
                        matrix,
                    }));
                }
            }
        }
        loads
    }

    /// A load fetches the luma plane once and the chroma plane once where it holds a pair for each
    /// texel, four times where it holds one for each 2 x 2 or 2 x 1.
    #[test]
    fn a_load_fetches_each_plane_as_often_as_its_layout_needs() {
        let mut loads = converted_loads();
        loads.extend([YCbCrDraw::LoadRgb84442p, YCbCrDraw::LoadRgb84202p]);
        for draw in loads {
            let whole = match draw {
                YCbCrDraw::LoadConverted(planes) => planes.layout.halved() == [false; 2],
                draw => draw == YCbCrDraw::LoadRgb84442p,
            };
            let words = crate::spirv::serialize::serialize(
                samples::ycbcr_fragment(draw).expect("the fragment module"),
            )
            .expect("the words")
            .words;
            let fetches = crate::pipeline::testing::count_op(&words, crate::spv::Op::ImageFetch);
            assert_eq!(fetches, if whole { 2 } else { 5 }, "{draw:?}");
        }
    }

    /// Every helper draw for the two-plane formats passes `spirv-val` on every committed profile,
    /// both vertex and fragment modules after relocation.
    #[test]
    fn ycbcr_draws_are_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        let vert = samples::triangle().expect("the vertex module");
        for (stem, profile) in &profiles {
            let mut draws = converted_loads();
            draws.extend([
                YCbCrDraw::StoreRgb84442p,
                YCbCrDraw::LoadRgb84442p,
                YCbCrDraw::StoreRgb84202pLuma,
                YCbCrDraw::StoreRgb84202pChroma,
                YCbCrDraw::LoadRgb84202p,
            ]);
            for draw in draws {
                let frag = samples::ycbcr_fragment(draw).expect("the fragment module");
                let modules = own_ycbcr_draw(draw, profile)
                    .unwrap_or_else(|e| panic!("{stem} ({draw:?}): {e}"));
                for (stage, words, m) in [
                    ("vertex", &modules.vertex, &vert),
                    ("fragment", &modules.fragment, &frag),
                ] {
                    crate::spirv::testing::check_words_valid(
                        words,
                        crate::spirv::testing::requirements(m),
                        profile,
                    )
                    .unwrap_or_else(|e| panic!("{stem} ({draw:?} {stage}): {e}"));
                }
            }
        }
        assert!(!profiles.is_empty(), "no committed profile");
    }
}
