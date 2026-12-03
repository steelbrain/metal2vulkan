//! The stage's `ArgumentTable`: the push fields past its window.
//!
//! Push placement (`lower::push`) puts every field from the first one that does not fit the
//! stage's push window into the `ArgumentTable`, at offsets fixed by the same order: a parameter
//! block in memory at the device address `PushField::ArgumentTableAddress` holds, which the window
//! always places. No descriptor binds it. [`read_line`] loads it 16 bytes at a time, each line once
//! where it dominates (`EmitCx::block_line`), and [`field_of_lines`] puts each field together from
//! its lines' words.

use std::collections::BTreeSet;

use crate::lower::push::{self, FieldShape};
use crate::pipeline::sym::{PushField, Stage};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{BinOp, ConstBits, Constant, ConvOp, MemAccess, Type};

/// Whether `stage`'s placement of `fields` spills into the `ArgumentTable` (`push::spills`), from
/// its push base in a device window of `bytes`.
pub fn spills(stage: Stage, (base, bytes): (u32, u32), fields: &BTreeSet<PushField>) -> bool {
    push::spills(stage, base, bytes, fields)
}

/// The SPIR-V type of a push field of shape `sh` (the same type the push block gives it).
fn shape_type(mb: &mut ModuleBuilder, sh: FieldShape) -> BResult<TypeId> {
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    match sh {
        FieldShape::U32 => Ok(u32_),
        // Only address fields are 64-bit; they are placed only where device addresses (and
        // `shaderInt64`) are.
        FieldShape::U64 => mb.ty(Type::Int {
            width: 64,
            signed: false,
        }),
        FieldShape::UVec2 => mb.ty(Type::Vector { elem: u32_, len: 2 }),
        FieldShape::UVec4Array(n) => {
            let v4 = mb.ty(Type::Vector { elem: u32_, len: 4 })?;
            let len = mb.constant(Constant::Scalar {
                ty: u32_,
                bits: ConstBits(u64::from(n)),
            })?;
            mb.ty(Type::Array {
                elem: v4,
                len,
                stride: Some(16),
            })
        }
    }
}

/// The bytes of the parameter block one load reads: a line of 16 bytes at a multiple of 16. The
/// block's address is a multiple of 16 (the runtime's ring places every block so) and its size
/// is one (`PushPlacement::argument_table_size`), so every line a field touches lies in the block.
pub const LINE: u32 = 16;

/// The lines of the parameter block that field `field`, placed at byte `offset`, lies in: one for
/// a scalar or a 2-vector (each aligned to its size), `n` for an array of `n` 4-vectors.
pub fn lines(offset: u32, field: PushField) -> std::ops::RangeInclusive<u32> {
    let size = push::shape(field).size().max(1);
    offset / LINE..=(offset + size - 1) / LINE
}

/// Load line `line` of the parameter block at device address `block` (a `u64`): the identity
/// domains' `ArgumentTable`, which no descriptor binds. One `uvec4`, 16-aligned, through a place
/// whose member is `NonWritable`: nothing writes the block while the module runs (its consumer
/// writes it before the command that reads it), so a device may read it as read-only memory.
pub fn read_line(fb: &mut FunctionBuilder<'_>, block: Value, line: u32) -> BResult<Value> {
    let u32_ = fb.module().ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let uvec4 = fb.module().ty(Type::Vector { elem: u32_, len: 4 })?;
    let u64_ = fb.module().ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let offset = fb.module().constant(Constant::Scalar {
        ty: u64_,
        bits: ConstBits(u64::from(line * LINE)),
    })?;
    let offset = fb.module().const_value(offset)?;
    let at = fb.binary(BinOp::IAdd, block, offset)?;
    let place = fb.device_place_read_only(at, uvec4)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(LINE),
            ..MemAccess::default()
        },
    )
}

/// Field `field`, placed at byte `offset` of the parameter block, from `lines`: each line of the
/// block it lies in ([`lines`]) with that line's words ([`read_line`]).
pub fn field_of_lines(
    fb: &mut FunctionBuilder<'_>,
    lines: &[(u32, Value)],
    offset: u32,
    field: PushField,
) -> BResult<Value> {
    /// The line holding byte `at`.
    fn line_of(lines: &[(u32, Value)], at: u32) -> BResult<Value> {
        lines
            .iter()
            .find(|(line, _)| *line == at / LINE)
            .map(|(_, v)| *v)
            .ok_or(BuildError::Dangling(Dangling::Value(Value::new(u32::MAX))))
    }
    /// The word at byte `at`.
    fn word(fb: &mut FunctionBuilder<'_>, lines: &[(u32, Value)], at: u32) -> BResult<Value> {
        let v = line_of(lines, at)?;
        fb.composite_extract(v, &[(at % LINE) / 4])
    }
    let sh = push::shape(field);
    let ty = shape_type(fb.module(), sh)?;
    match sh {
        FieldShape::U32 => word(fb, lines, offset),
        // 8-aligned: both words in one line.
        FieldShape::UVec2 | FieldShape::U64 => {
            let v = line_of(lines, offset)?;
            let w = (offset % LINE) / 4;
            let pair = fb.vector_shuffle(v, v, &[w, w + 1])?;
            match sh {
                FieldShape::U64 => fb.convert(ConvOp::Bitcast, pair, ty),
                _ => Ok(pair),
            }
        }
        FieldShape::UVec4Array(n) => {
            let parts = (0..n)
                .map(|k| line_of(lines, offset + k * LINE))
                .collect::<BResult<Vec<Value>>>()?;
            fb.composite_construct(ty, &parts)
        }
    }
}
