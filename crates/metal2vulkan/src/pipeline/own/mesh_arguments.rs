//! Safe native indirect counts; only the GPU reads the program's argument buffer.
use super::{k32, word};
use crate::device::DeviceProfile;
use crate::memory::roots::k64;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    AtomicOp, BinOp, ConvOp, ExecMode, ExecModel, GlslOp, MemAccess, Scope, Semantics, Type,
    TypedModule, UnOp,
};

/// Parameter/output block of [`super::OwnKernel::MeshArguments`], 16-aligned.
/// Allocate [`bytes`](Self::bytes) for the queried stage form: [`BYTES`](Self::BYTES)
/// for the ordinary counts or [`FOLDED_BYTES`](Self::FOLDED_BYTES) for folded object commands.
/// Its device address is pushed at offset 0.
/// A GPU barrier must order the source's writes before the kernel and its writes
/// before the indirect draw; the command buffer retains both buffers.
#[derive(Clone, Copy, Debug)]
pub struct MeshArguments;

impl MeshArguments {
    /// Device address (`u64`, at least 4-aligned) of the three Metal group counts.
    pub const SOURCE_AT: u32 = 0;
    /// Device address (`u64`, 4-aligned) of a zero-initialized status word,
    /// atomically OR-ed with [`PAST_LIMITS`](Self::PAST_LIMITS) when Metal's
    /// nonempty grid exceeds a queried native limit. Read only after completion.
    pub const STATUS_AT: u32 = 8;
    /// The output `VkDrawMeshTasksIndirectCommandEXT`: three `u32` counts.
    /// An empty grid or a mesh-only grid Metal drops writes three zeros.
    /// A native limit failure also writes zeros and marks the status word.
    pub const COUNTS_AT: u32 = 16;
    /// Parameter/output block bytes, including alignment padding.
    pub const BYTES: u32 = 32;
    /// Packed object local size, an input of the folded form, in header padding.
    pub const PACKED_AT: u32 = 28;
    /// Folded object region record, sixteen-byte aligned.
    pub const RECORD_AT: u32 = 32;
    /// Folded form's GPU-written draw count.
    pub const DRAW_COUNT_AT: u32 = 64;
    /// Folded form's native command records, twelve bytes each.
    pub const COMMANDS_AT: u32 = 68;
    /// Most native pieces retained for one object draw.
    pub const MAX_DRAWS: u32 = crate::bind::mesh_arguments::MAX_OBJECT_DRAWS;
    /// Bytes including all folded command records, rounded to sixteen bytes.
    pub const FOLDED_BYTES: u32 = (Self::COMMANDS_AT + Self::MAX_DRAWS * 12).next_multiple_of(16);
    /// Required block bytes for this stage form on the queried device.
    pub fn bytes(profile: &DeviceProfile, object: bool) -> u32 {
        if object && crate::lower::mesh::folds_object_grids(profile) {
            Self::FOLDED_BYTES
        } else {
            Self::BYTES
        }
    }
    /// The status bit for a grid Metal runs that the native stage cannot launch.
    pub const PAST_LIMITS: u32 = 1;
}

fn address(
    fb: &mut FunctionBuilder<'_>,
    block: Value,
    offset: u32,
    u64_: TypeId,
) -> BResult<Value> {
    let offset = k64(fb, u64::from(offset))?;
    let at = fb.binary(BinOp::IAdd, block, offset)?;
    let place = fb.device_place_read_only(at, u64_)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        },
    )
}

/// An overflow-free product check: X*Y fits u64; compare it with total/max(Z,1).
fn within(
    fb: &mut FunctionBuilder<'_>,
    v: [Value; 3],
    axes: [u32; 3],
    total: u32,
    u64_: TypeId,
) -> BResult<Value> {
    let one = k32(fb, 1)?;
    let z = fb.glsl(GlslOp::UMax, &[v[2], one])?;
    let z = fb.convert(ConvOp::UConvert, z, u64_)?;
    let total = k64(fb, u64::from(total))?;
    let room = fb.binary(BinOp::UDiv, total, z)?;
    let x = fb.convert(ConvOp::UConvert, v[0], u64_)?;
    let y = fb.convert(ConvOp::UConvert, v[1], u64_)?;
    let xy = fb.binary(BinOp::IMul, x, y)?;
    let mut fits = fb.binary(BinOp::ULessThanEqual, xy, room)?;
    for (n, max) in v.into_iter().zip(axes) {
        let max = k32(fb, max)?;
        let axis = fb.binary(BinOp::ULessThanEqual, n, max)?;
        fits = fb.binary(BinOp::LogicalAnd, fits, axis)?;
    }
    Ok(fits)
}

fn store_word(
    fb: &mut FunctionBuilder<'_>,
    block: Value,
    offset: Value,
    value: Value,
    u32_: TypeId,
    u64_: TypeId,
) -> BResult<()> {
    let offset = fb.convert(ConvOp::UConvert, offset, u64_)?;
    let at = fb.binary(BinOp::IAdd, block, offset)?;
    let to = fb.device_place(at, u32_)?;
    fb.store(
        to,
        value,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

fn minimum(fb: &mut FunctionBuilder<'_>, a: Value, b: Value) -> BResult<Value> {
    let less = fb.binary(BinOp::ULessThan, a, b)?;
    fb.select(less, a, b)
}

fn ceiling(fb: &mut FunctionBuilder<'_>, n: Value, d: Value) -> BResult<Value> {
    let one = k64(fb, 1)?;
    let n = fb.binary(BinOp::IAdd, n, d)?;
    let n = fb.binary(BinOp::ISub, n, one)?;
    fb.binary(BinOp::UDiv, n, d)
}

/// Same bounded native tiling as `bind::fold_object_grid`, without CPU counts.
fn folded_counts(
    fb: &mut FunctionBuilder<'_>,
    block: Value,
    v: [Value; 3],
    nonempty: Value,
    profile: &DeviceProfile,
    u32_: TypeId,
    u64_: TypeId,
) -> BResult<([Value; 3], Value)> {
    let l = &profile.limits().mesh;
    let axes = l.max_task_work_group_count;
    let total = u64::from(l.max_task_work_group_total_count);
    let zero = k32(fb, 0)?;
    let one = k64(fb, 1)?;
    let mut wide = [one; 3];
    for (out, n) in wide.iter_mut().zip(v) {
        *out = fb.convert(ConvOp::UConvert, n, u64_)?;
    }
    let xy = fb.binary(BinOp::IMul, wide[0], wide[1])?;
    let z = fb.glsl(GlslOp::UMax, &[wide[2], one])?;
    let budget = k64(fb, total * u64::from(MeshArguments::MAX_DRAWS))?;
    let room = fb.binary(BinOp::UDiv, budget, z)?;
    let fits = fb.binary(BinOp::ULessThanEqual, xy, room)?;
    let one32 = k32(fb, 1)?;
    let fits = if axes.contains(&0) || total == 0 {
        fb.binary(BinOp::IEqual, zero, one32)?
    } else {
        fits
    };
    let nonzero_fits = fb.binary(BinOp::LogicalAnd, nonempty, fits)?;
    let n = fb.binary(BinOp::IMul, xy, wide[2])?;
    let n = fb.select(nonzero_fits, n, one)?;
    let bound = k64(fb, u64::from(axes[0]).min(total).max(1))?;
    let bound = minimum(fb, n, bound)?;
    let rows = ceiling(fb, n, bound)?;
    let x = ceiling(fb, n, rows)?;
    let total = k64(fb, total.max(1))?;
    let y = ceiling(fb, n, x)?;
    let ay = k64(fb, u64::from(axes[1]).max(1))?;
    let y = minimum(fb, y, ay)?;
    let room = fb.binary(BinOp::UDiv, total, x)?;
    let y = minimum(fb, y, room)?;
    let xy = fb.binary(BinOp::IMul, x, y)?;
    let z = ceiling(fb, n, xy)?;
    let az = k64(fb, u64::from(axes[2]).max(1))?;
    let z = minimum(fb, z, az)?;
    let room = fb.binary(BinOp::UDiv, total, xy)?;
    let z = minimum(fb, z, room)?;
    let piece = fb.binary(BinOp::IMul, xy, z)?;
    let draws = ceiling(fb, n, piece)?;
    let max = k64(fb, u64::from(MeshArguments::MAX_DRAWS))?;
    let within = fb.binary(BinOp::ULessThanEqual, draws, max)?;
    let native = fb.binary(BinOp::LogicalAnd, fits, within)?;
    let drawn = fb.binary(BinOp::LogicalAnd, nonempty, native)?;
    let mut dispatch = [zero; 3];
    for (out, n) in dispatch.iter_mut().zip([x, y, z]) {
        let n = fb.convert(ConvOp::UConvert, n, u32_)?;
        *out = fb.select(drawn, n, zero)?;
    }
    let packed = word(fb, u32_, block, MeshArguments::PACKED_AT)?;
    let mask = k32(fb, 1023)?;
    let one32 = k32(fb, 1)?;
    for (axis, n) in v.into_iter().enumerate() {
        let at = k32(fb, MeshArguments::RECORD_AT + (axis as u32) * 4)?;
        let count = fb.select(drawn, n, zero)?;
        store_word(fb, block, at, count, u32_, u64_)?;
        let shift = k32(fb, (axis as u32) * 10)?;
        let local = fb.binary(BinOp::ShiftRightLogical, packed, shift)?;
        let local = fb.binary(BinOp::BitwiseAnd, local, mask)?;
        let local = fb.binary(BinOp::IAdd, local, one32)?;
        let reported = fb.binary(BinOp::IMul, n, local)?;
        let reported = fb.select(drawn, reported, zero)?;
        let at = k32(fb, MeshArguments::RECORD_AT + 16 + (axis as u32) * 4)?;
        store_word(fb, block, at, reported, u32_, u64_)?;
    }
    let at = k32(fb, MeshArguments::RECORD_AT + 12)?;
    store_word(fb, block, at, packed, u32_, u64_)?;
    let at = k32(fb, MeshArguments::RECORD_AT + 28)?;
    store_word(fb, block, at, zero, u32_, u64_)?;
    let draws = fb.convert(ConvOp::UConvert, draws, u32_)?;
    let draws = fb.select(drawn, draws, zero)?;
    let at = k32(fb, MeshArguments::DRAW_COUNT_AT)?;
    store_word(fb, block, at, draws, u32_, u64_)?;
    let counter = fb.local_var(u32_, None)?;
    let counter = fb.var_ptr(counter)?;
    fb.store(counter, zero, MemAccess::default())?;
    let body: LoopFn<'_, ()> = Box::new(move |fb, _, lc| {
        let i = fb.load(counter, MemAccess::default())?;
        let end = k32(fb, MeshArguments::MAX_DRAWS)?;
        let done = fb.binary(BinOp::UGreaterThanEqual, i, end)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(&mut (), done, exit, None)?;
        let stride = k32(fb, 12)?;
        let start = k32(fb, MeshArguments::COMMANDS_AT)?;
        let at = fb.binary(BinOp::IMul, i, stride)?;
        let at = fb.binary(BinOp::IAdd, at, start)?;
        for (axis, n) in dispatch.into_iter().enumerate() {
            let offset = k32(fb, (axis as u32) * 4)?;
            let at = fb.binary(BinOp::IAdd, at, offset)?;
            store_word(fb, block, at, n, u32_, u64_)?;
        }
        let one = k32(fb, 1)?;
        let next = fb.binary(BinOp::IAdd, i, one)?;
        fb.store(counter, next, MemAccess::default())?;
        Ok(())
    });
    fb.loop_(&mut (), LoopSpec::default(), body)?;
    Ok((dispatch, native))
}

pub(super) fn module(profile: &DeviceProfile, object: bool) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let u64_ = mb.ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, u64_, 0)?;
    let push = mb.push_global()?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let member = k32(&mut fb, field.index)?;
    let at = fb.access_chain(push, &[member])?;
    let block = fb.load(at, MemAccess::default())?;
    let source = address(&mut fb, block, MeshArguments::SOURCE_AT, u64_)?;
    let status = address(&mut fb, block, MeshArguments::STATUS_AT, u64_)?;
    let zero = k32(&mut fb, 0)?;
    let mut v = [zero; 3];
    for (axis, out) in v.iter_mut().enumerate() {
        *out = word(&mut fb, u32_, source, (axis as u32) * 4)?;
    }
    let mut nonempty = fb.binary(BinOp::INotEqual, v[0], zero)?;
    for n in v.iter().skip(1) {
        let nz = fb.binary(BinOp::INotEqual, *n, zero)?;
        nonempty = fb.binary(BinOp::LogicalAnd, nonempty, nz)?;
    }
    let limits = &profile.limits().mesh;
    let (axes, total) = if object {
        (
            limits.max_task_work_group_count,
            limits.max_task_work_group_total_count,
        )
    } else {
        (
            limits.max_mesh_work_group_count,
            limits.max_mesh_work_group_total_count,
        )
    };
    let folded = object && crate::lower::mesh::folds_object_grids(profile);
    let (counts, native) = if folded {
        folded_counts(&mut fb, block, v, nonempty, profile, u32_, u64_)?
    } else {
        (v, within(&mut fb, v, axes, total, u64_)?)
    };
    let metal = if object {
        nonempty
    } else {
        use crate::bind::mesh_arguments::{METAL_MESH_GRID_AXIS, METAL_MESH_GRID_TOTAL};
        let allowed = within(
            &mut fb,
            v,
            [METAL_MESH_GRID_AXIS; 3],
            METAL_MESH_GRID_TOTAL,
            u64_,
        )?;
        fb.binary(BinOp::LogicalAnd, nonempty, allowed)?
    };
    let drawn = fb.binary(BinOp::LogicalAnd, metal, native)?;
    for (axis, n) in counts.into_iter().enumerate() {
        let count = fb.select(drawn, n, zero)?;
        let offset = k64(
            &mut fb,
            u64::from(MeshArguments::COUNTS_AT) + (axis as u64) * 4,
        )?;
        let to = fb.binary(BinOp::IAdd, block, offset)?;
        let to = fb.device_place(to, u32_)?;
        fb.store(
            to,
            count,
            MemAccess {
                aligned: Some(4),
                ..MemAccess::default()
            },
        )?;
    }
    let over = fb.unary(UnOp::LogicalNot, native)?;
    let over = fb.binary(BinOp::LogicalAnd, metal, over)?;
    let bit = k32(&mut fb, MeshArguments::PAST_LIMITS)?;
    let bit = fb.select(over, bit, zero)?;
    let to = fb.device_place(status, u32_)?;
    fb.atomic(AtomicOp::Or, to, Scope::Device, Semantics::RELAXED, bit)?;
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
    use super::*;
    use crate::pipeline::{own_kernel, OwnKernel};
    use crate::spirv::interp::{run, Buffer, Config, Resources};

    #[test]
    fn mesh_indirect_counts_are_contained_without_overflow_or_source_mutation() {
        const BLOCK: u64 = 0x1000_0000;
        const SOURCE: u64 = 0x2000_0000;
        const STATUS: u64 = 0x3000_0000;
        let profiles = crate::spirv::testing::committed_profiles().unwrap();
        assert!(!profiles.is_empty());
        for (stem, p) in profiles {
            for object in [false, true] {
                let folded = object && crate::lower::mesh::folds_object_grids(&p);
                let module = module(&p, object).unwrap();
                crate::spirv::testing::check_valid(module.clone(), &p)
                    .unwrap_or_else(|e| panic!("{stem}, object={object}: {e}"));
                own_kernel(OwnKernel::MeshArguments { object }, &p).unwrap();
                let l = &p.limits().mesh;
                let (axes, total) = if object {
                    (
                        l.max_task_work_group_count,
                        l.max_task_work_group_total_count,
                    )
                } else {
                    (
                        l.max_mesh_work_group_count,
                        l.max_mesh_work_group_total_count,
                    )
                };
                for counts in [
                    [1, 1, 1],
                    [3, 2, 1],
                    [0, u32::MAX, u32::MAX],
                    [65536, 1, 1],
                    [1024, 1024, 1],
                    [u32::MAX; 3],
                    [axes[0].saturating_add(1), 1, 1],
                    [total, 2, 1],
                ] {
                    let mut block = (SOURCE + 4).to_le_bytes().to_vec();
                    block.extend(STATUS.to_le_bytes());
                    block.resize(MeshArguments::bytes(&p, object) as usize, 0xab);
                    if folded {
                        block[MeshArguments::PACKED_AT as usize..][..4]
                            .copy_from_slice(&0u32.to_le_bytes());
                    }
                    let mut source = 0xdeadbeefu32.to_le_bytes().to_vec();
                    source.extend(counts.iter().flat_map(|x| x.to_le_bytes()));
                    let old_source = source.clone();
                    let resources = Resources {
                        buffers: vec![
                            Buffer {
                                slot: None,
                                address: Some(BLOCK),
                                bytes: block,
                            },
                            Buffer {
                                slot: None,
                                address: Some(SOURCE),
                                bytes: source,
                            },
                            Buffer {
                                slot: None,
                                address: Some(STATUS),
                                bytes: 0x40u32.to_le_bytes().to_vec(),
                            },
                        ],
                        push: BLOCK.to_le_bytes().to_vec(),
                        spec: Default::default(),
                    };
                    let out = run(&module, &Config::default(), resources).unwrap();
                    let product: u128 = counts.iter().map(|&x| u128::from(x)).product();
                    let metal = !counts.contains(&0)
                        && (object || (counts.iter().all(|&n| n <= 65535) && product <= 1_048_575));
                    let native = counts.iter().zip(axes).all(|(&n, max)| n <= max)
                        && product <= u128::from(total);
                    let fold = folded.then(|| {
                        crate::bind::fold_object_grid(counts, counts, [1; 3], false, l).unwrap()
                    });
                    let native = fold.map_or(native, |f| !f.past);
                    let expected = fold
                        .map_or(if metal && native { counts } else { [0; 3] }, |f| {
                            f.dispatch
                        });
                    let expected: Vec<u8> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
                    assert_eq!(
                        &out.buffers[0][16..28],
                        expected,
                        "{stem}, object={object}, {counts:?}"
                    );
                    if let Some(fold) = fold {
                        assert_eq!(&out.buffers[0][32..64], fold.record, "{stem}, {counts:?}");
                        assert_eq!(&out.buffers[0][64..68], fold.draws.to_le_bytes());
                        for cmd in out.buffers[0][68..68 + MeshArguments::MAX_DRAWS as usize * 12]
                            .as_chunks::<12>()
                            .0
                        {
                            assert_eq!(cmd.as_slice(), expected);
                        }
                    } else {
                        assert_eq!(&out.buffers[0][28..32], &[0xab; 4]);
                    }
                    assert_eq!(out.buffers[1], old_source);
                    let status = 0x40u32 | u32::from(metal && !native);
                    assert_eq!(
                        out.buffers[2],
                        status.to_le_bytes(),
                        "{stem}, object={object}, {counts:?}"
                    );
                }
            }
        }
    }
}
