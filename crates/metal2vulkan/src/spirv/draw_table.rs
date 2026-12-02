//! A separate vertex module for drawing with per-draw buffer parameters.

use std::collections::BTreeMap;

use crate::spirv::serialize::string;
use crate::spv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionModel, Op, StorageClass,
};

#[cfg(test)]
mod tests;

const PUSH: u32 = StorageClass::PushConstant as u32;
const INPUT: u32 = StorageClass::Input as u32;
const PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;
const BUILTIN_DRAW_INDEX: [u32; 2] = [Decoration::BuiltIn as u32, BuiltIn::DrawIndex as u32];

#[derive(Clone, Copy)]
struct Instruction<'a> {
    opcode: u32,
    operands: &'a [u32],
}

impl Instruction<'_> {
    fn is(self, op: Op) -> bool {
        self.opcode == op as u32
    }
}

fn decode(mut words: &[u32]) -> Option<Vec<Instruction<'_>>> {
    let mut instructions = Vec::new();
    while let Some(&first) = words.first() {
        let (instruction, rest) = words.split_at_checked((first >> 16) as usize)?;
        instructions.push(Instruction {
            opcode: first & 0xffff,
            operands: instruction.get(1..)?,
        });
        words = rest;
    }
    Some(instructions)
}

/// Builds a separate variant of a valid, specialized vertex module produced by this translator.
/// At the reflected push byte offset `address_at`, the variant takes a raw buffer device address
/// of a table. Each 16-byte row contains the original address word and, at byte 8, the optional
/// bounds word. The vertex invocation selects its row with `DrawIndex`.
///
/// Returns `None` when the module, layout or uses of the selected fields fall outside the
/// supported direct push-member loads. The input module is left intact.
pub fn draw_table_variant(
    words: &[u32],
    entry: &str,
    address_at: u32,
    bounds_at: Option<u32>,
) -> Option<Vec<u32>> {
    let &[crate::spv::MAGIC_NUMBER, version, _, bound, _] = words.get(..5)? else {
        return None;
    };
    let instructions = decode(words.get(5..)?)?;
    let first_function = instructions.iter().position(|i| i.is(Op::Function))?;
    let (globals, functions) = instructions.split_at_checked(first_function)?;
    let mut entries = globals.iter().filter(|i| i.is(Op::EntryPoint));
    let [model, entry_id, entry_tail @ ..] = entries.next()?.operands else {
        return None;
    };
    let interfaces = entry_tail.strip_prefix(string(entry).as_slice())?;
    if *model != ExecutionModel::Vertex as u32
        || entry.contains('\0')
        || entries.next().is_some()
        || !globals.iter().any(|i| {
            i.is(Op::MemoryModel)
                && matches!(i.operands, [model, _] if *model == AddressingModel::PhysicalStorageBuffer64 as u32)
        })
        || globals.iter().any(|i| {
            (i.is(Op::MemberDecorate) && i.operands.ends_with(&BUILTIN_DRAW_INDEX))
                || [Op::SpecConstantTrue, Op::SpecConstantFalse, Op::SpecConstant,
                    Op::SpecConstantComposite, Op::SpecConstantOperation].iter().any(|&op| i.is(op))
        })
    {
        return None;
    }

    let mut push_vars = globals.iter().filter_map(|i| match i.operands {
        [ty, id, PUSH] if i.is(Op::Variable) => Some((*ty, *id)),
        _ => None,
    });
    let (push_type, push) = push_vars.next()?;
    if push_vars.next().is_some() {
        return None;
    }
    let structure = globals.iter().find_map(|i| match i.operands {
        [ptr, PUSH, ty] if i.is(Op::TypePointer) && *ptr == push_type => Some(*ty),
        _ => None,
    })?;
    let members = globals.iter().find_map(|i| match i.operands {
        [ty, members @ ..] if i.is(Op::TypeStruct) && *ty == structure => Some(members),
        _ => None,
    })?;
    let u32_type = globals.iter().find_map(|i| match i.operands {
        [ty, 32, 0] if i.is(Op::TypeInt) => Some(*ty),
        _ => None,
    })?;
    let pair_type = globals.iter().find_map(|i| match i.operands {
        [ty, elem, 2] if i.is(Op::TypeVector) && *elem == u32_type => Some(*ty),
        _ => None,
    })?;
    let mut draw_builtins = globals.iter().filter_map(|i| {
        let [id, rest @ ..] = i.operands else {
            return None;
        };
        (i.is(Op::Decorate) && rest == BUILTIN_DRAW_INDEX).then_some(*id)
    });
    let existing_draw = draw_builtins.next();
    if draw_builtins.next().is_some()
        || existing_draw.is_some_and(|id| functions.iter().any(|i| uses(*i).contains(&id)))
    {
        return None;
    }
    let field = |at: u32| {
        let end = at.checked_add(8)?;
        if !at.is_multiple_of(8) {
            return None;
        }
        let mut found = None;
        for (member, &ty) in members.iter().enumerate() {
            let member = member as u32;
            let offset = globals.iter().find_map(|i| match i.operands {
                [id, index, decoration, offset]
                    if i.is(Op::MemberDecorate)
                        && *id == structure
                        && *index == member
                        && *decoration == Decoration::Offset as u32 =>
                {
                    Some(*offset)
                }
                _ => None,
            })?;
            if offset < end && at < offset.checked_add(type_size(globals, ty)?)? {
                if offset != at || ty != pair_type || found.is_some() {
                    return None;
                }
                found = Some(member);
            }
        }
        found
    };
    let address = field(address_at)?;
    let bounds = match bounds_at {
        Some(at) if at != address_at => Some(field(at)?),
        Some(_) => return None,
        None => None,
    };

    let mut pointers = BTreeMap::new();
    let mut root = None;
    for i in functions {
        if !uses(*i).contains(&push) {
            continue;
        }
        let [ptr_type, id, base, index, rest @ ..] = i.operands else {
            return None;
        };
        if !i.is(Op::AccessChain) || *base != push {
            return None;
        }
        let member = constant32(globals, *index)?;
        if member == address || Some(member) == bounds {
            if !rest.is_empty()
                || !globals
                    .iter()
                    .any(|i| i.is(Op::TypePointer) && i.operands == [*ptr_type, PUSH, pair_type])
            {
                return None;
            }
            let is_bounds = member != address;
            pointers.insert(*id, is_bounds);
            if !is_bounds {
                root = Some((*ptr_type, *index));
            }
        }
    }

    let mut in_entry = false;
    let mut replacements = BTreeMap::new();
    for (at, i) in functions.iter().enumerate() {
        if i.is(Op::Function) {
            in_entry = i.operands.get(1) == Some(entry_id);
        }
        if let [ty, _, ptr] = i.operands {
            if let Some(&is_bounds) = pointers.get(ptr).filter(|_| i.is(Op::Load)) {
                if !in_entry || *ty != pair_type {
                    return None;
                }
                replacements.insert(at, is_bounds);
                continue;
            }
        }
        if uses(*i).iter().any(|id| pointers.contains_key(id))
            && !(i.is(Op::AccessChain) && i.operands.get(2) == Some(&push))
        {
            return None;
        }
    }
    if !replacements.values().any(|&is_bounds| !is_bounds) {
        return None;
    }
    let (push_ptr, address_index) = root?;
    let entry_start = functions
        .iter()
        .position(|i| i.is(Op::Function) && i.operands.get(1) == Some(entry_id))?;
    let entry_body = functions.get(entry_start + 1..)?;
    let first_label = entry_body
        .iter()
        .take_while(|i| !i.is(Op::FunctionEnd))
        .position(|i| i.is(Op::Label))?;
    let after_label = entry_body.get(first_label + 1..)?;
    let insert_at = entry_start
        + first_label
        + 2
        + after_label
            .iter()
            .take_while(|i| i.is(Op::Variable))
            .count();
    if *replacements.first_key_value()?.0 < insert_at {
        return None;
    }

    let mut next = bound;
    let mut id = || {
        let result = next;
        next += 1;
        result
    };
    // The rewrite reserves at most 24 IDs.
    bound.checked_add(24)?;
    let mut decls = Vec::new();
    let wide = globals
        .iter()
        .find_map(|i| match i.operands {
            [ty, 64, 0] if i.is(Op::TypeInt) => Some(*ty),
            _ => None,
        })
        .unwrap_or_else(|| {
            let ty = id();
            emit(&mut decls, Op::TypeInt, &[ty, 64, 0]);
            ty
        });
    let mut ptr = |storage, ty| {
        globals
            .iter()
            .find_map(|i| match i.operands {
                [ptr, class, pointee]
                    if i.is(Op::TypePointer) && *class == storage && *pointee == ty =>
                {
                    Some(*ptr)
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                let ptr = id();
                emit(&mut decls, Op::TypePointer, &[ptr, storage, ty]);
                ptr
            })
    };
    let row_ptr = ptr(PHYSICAL, pair_type);
    let (draw, index_type) = match existing_draw {
        Some(draw) => {
            let input_ptr = globals.iter().find_map(|i| match i.operands {
                [ty, id, INPUT] if i.is(Op::Variable) && *id == draw => Some(*ty),
                _ => None,
            })?;
            let ty = globals.iter().find_map(|i| match i.operands {
                [ptr, INPUT, ty] if i.is(Op::TypePointer) && *ptr == input_ptr => Some(*ty),
                _ => None,
            })?;
            if !globals
                .iter()
                .any(|i| i.is(Op::TypeInt) && matches!(i.operands, [id, 32, _] if *id == ty))
            {
                return None;
            }
            (draw, ty)
        }
        None => {
            let index_ptr = ptr(INPUT, u32_type);
            let draw = id();
            emit(&mut decls, Op::Variable, &[index_ptr, draw, INPUT]);
            (draw, u32_type)
        }
    };
    let mut constant = |value| {
        globals
            .iter()
            .find_map(|i| match i.operands {
                [ty, constant, lo, 0] if i.is(Op::Constant) && *ty == wide && *lo == value => {
                    Some(*constant)
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                let constant = id();
                emit(&mut decls, Op::Constant, &[wide, constant, value, 0]);
                constant
            })
    };
    let shift = constant(32);
    let stride = constant(16);
    let bounds_offset = replacements
        .values()
        .any(|&is_bounds| is_bounds)
        .then(|| constant(8));

    let mut entry_code = Vec::new();
    let mut value = |op, ty, operands: &[u32]| {
        let result = id();
        let mut args = vec![ty, result];
        args.extend_from_slice(operands);
        emit(&mut entry_code, op, &args);
        result
    };
    let root_ptr = value(Op::AccessChain, push_ptr, &[push, address_index]);
    let root = value(Op::Load, pair_type, &[root_ptr]);
    let low = value(Op::CompositeExtract, u32_type, &[root, 0]);
    let high = value(Op::CompositeExtract, u32_type, &[root, 1]);
    let low = value(Op::UConvert, wide, &[low]);
    let high = value(Op::UConvert, wide, &[high]);
    let high = value(Op::ShiftLeftLogical, wide, &[high, shift]);
    let table = value(Op::BitwiseOr, wide, &[low, high]);
    let index = value(Op::Load, index_type, &[draw]);
    let index = value(Op::UConvert, wide, &[index]);
    let offset = value(Op::IMul, wide, &[index, stride]);
    let row = value(Op::IAdd, wide, &[table, offset]);
    let address_ptr = value(Op::ConvertUToPtr, row_ptr, &[row]);
    let address_word = value(Op::Load, pair_type, &[address_ptr, 0x2, 8]); // Aligned 8
    let bounds_word = bounds_offset.map(|offset| {
        let address = value(Op::IAdd, wide, &[row, offset]);
        let ptr = value(Op::ConvertUToPtr, row_ptr, &[address]);
        value(Op::Load, pair_type, &[ptr, 0x2, 8])
    });

    // Vulkan 1.2 SPIR-V validation caps the header ID bound at 0x3fffff (4,194,303).
    if next > 0x003f_ffff {
        return None;
    }

    let mut out = words.get(..5)?.to_vec();
    *out.get_mut(3)? = next;
    for capability in [Capability::DrawParameters, Capability::Int64] {
        if !globals
            .iter()
            .any(|i| i.is(Op::Capability) && i.operands == [capability as u32])
        {
            emit(&mut out, Op::Capability, &[capability as u32]);
        }
    }
    let extension = string("SPV_KHR_shader_draw_parameters");
    let add_extension = version < 0x0001_0300
        && !globals
            .iter()
            .any(|i| i.is(Op::Extension) && i.operands == extension);
    let annotation_at = globals
        .iter()
        .position(|i| i.is(Op::Decorate) || i.is(Op::MemberDecorate))?;
    let after_caps = globals.iter().take_while(|i| i.is(Op::Capability)).count();
    for (at, i) in globals.iter().enumerate() {
        if at == after_caps && add_extension {
            emit(&mut out, Op::Extension, &extension);
        }
        if at == annotation_at && existing_draw.is_none() {
            emit(
                &mut out,
                Op::Decorate,
                &[draw, Decoration::BuiltIn as u32, BuiltIn::DrawIndex as u32],
            );
        }
        if i.is(Op::EntryPoint) && !interfaces.contains(&draw) {
            let mut operands = i.operands.to_vec();
            operands.push(draw);
            u16::try_from(operands.len() + 1).ok()?;
            emit(&mut out, Op::EntryPoint, &operands);
        } else {
            copy(&mut out, *i);
        }
    }
    out.extend(decls);
    for (at, i) in functions.iter().enumerate() {
        if at == insert_at {
            out.extend_from_slice(&entry_code);
        }
        if let Some(&is_bounds) = replacements.get(&at) {
            let [ty, result, _] = i.operands else {
                return None;
            };
            let from = if is_bounds {
                bounds_word?
            } else {
                address_word
            };
            emit(&mut out, Op::CopyObject, &[*ty, *result, from]);
        } else {
            copy(&mut out, *i);
        }
    }
    Some(out)
}

/// For the translator's push layout, scalar/vector byte sizes and the span of fixed arrays.
fn type_size(globals: &[Instruction<'_>], ty: u32) -> Option<u32> {
    globals.iter().find_map(|i| match i.operands {
        [id, width, _] if i.is(Op::TypeInt) && *id == ty => Some(*width / 8),
        [id, elem, count] if i.is(Op::TypeVector) && *id == ty => {
            let width = globals.iter().find_map(|i| match i.operands {
                [id, width, _] if i.is(Op::TypeInt) && id == elem => Some(*width),
                _ => None,
            })?;
            (width / 8).checked_mul(*count)
        }
        [id, _, count] if i.is(Op::TypeArray) && *id == ty => {
            let stride = globals.iter().find_map(|i| match i.operands {
                [id, decoration, stride]
                    if i.is(Op::Decorate)
                        && *id == ty
                        && *decoration == Decoration::ArrayStride as u32 =>
                {
                    Some(*stride)
                }
                _ => None,
            })?;
            stride.checked_mul(constant32(globals, *count)?)
        }
        _ => None,
    })
}

fn constant32(globals: &[Instruction<'_>], id: u32) -> Option<u32> {
    let (ty, value) = globals.iter().find_map(|i| match i.operands {
        [ty, result, value] if i.is(Op::Constant) && *result == id => Some((*ty, *value)),
        _ => None,
    })?;
    globals
        .iter()
        .any(|i| i.is(Op::TypeInt) && matches!(i.operands, [result, 32, _] if *result == ty))
        .then_some(value)
}

/// Ignore literal tails of common instructions. For any other instruction, an operand word
/// equal to a tracked pointer is conservatively considered a use.
fn uses<'a>(i: Instruction<'a>) -> &'a [u32] {
    match i.operands {
        [ids @ .., _] if i.is(Op::SelectionMerge) => ids,
        ids if i.is(Op::CompositeExtract) || i.is(Op::BranchConditional) => {
            ids.get(..3).unwrap_or(ids)
        }
        ids if i.is(Op::CompositeInsert) || i.is(Op::VectorShuffle) => ids.get(..4).unwrap_or(ids),
        ids if i.is(Op::LoopMerge) => ids.get(..2).unwrap_or(ids),
        [_, _, _, ids @ ..] if i.is(Op::Function) => ids,
        operands => operands,
    }
}

fn emit(words: &mut Vec<u32>, op: Op, operands: &[u32]) {
    copy(
        words,
        Instruction {
            opcode: op as u32,
            operands,
        },
    );
}

fn copy(words: &mut Vec<u32>, i: Instruction<'_>) {
    words.push(((i.operands.len() as u32 + 1) << 16) | i.opcode);
    words.extend_from_slice(i.operands);
}
