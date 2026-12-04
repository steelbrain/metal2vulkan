use super::*;

use crate::device::DevicePolicy;
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{
    compile, compile_with, engine_dir, link_standalone, llvm_assemble, llvm_assemble_text, profile,
};
use crate::pipeline::{PushField, PushLoc, SlotClass, Stage};
use crate::spirv::specialize::specialize;
use metal2vulkan_devtools::spirv::{spirv_dis, spirv_val};
use metal2vulkan_devtools::AssembleError;

const ENTRY: &str = "main";

fn assembled(result: Result<Vec<u8>, AssembleError>) -> Option<Vec<u8>> {
    match result {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(error) => panic!("{error:?}"),
    }
}

fn translated(bitcode: &[u8], name: &str) -> (Vec<u32>, u32, Option<u32>, u32) {
    let profile = profile("runtime-floor", DevicePolicy::default()).unwrap();
    let artifact = compile(bitcode, name, &profile).unwrap();
    let mut address = None;
    let mut bounds = None;
    for field in &artifact.interface.push.fields {
        let PushLoc::Push { offset } = field.loc else {
            continue;
        };
        match field.field {
            PushField::SlotGuestBase(slot)
                if slot.index == 0 && slot.class == SlotClass::Buffer =>
            {
                assert_eq!(slot.stage, Stage::Vertex);
                address = Some(offset);
            }
            PushField::SlotBounds(slot) if slot.index == 0 && slot.class == SlotClass::Buffer => {
                assert_eq!(slot.stage, Stage::Vertex);
                bounds = Some(offset);
            }
            _ => {}
        }
    }
    let (_, words) = link_standalone(&artifact, &profile).unwrap();
    if bounds.is_some() {
        assert!(
            crate::lower::push::tail(&artifact.interface.push).is_some(),
            "{name}"
        );
    }
    let next_stage = crate::lower::push::fragment_base(&artifact.interface.push, false);
    (
        specialize(&words, &[]).unwrap(),
        address.unwrap(),
        bounds,
        next_stage,
    )
}

fn render_small() -> Option<(Vec<u32>, u32, Option<u32>)> {
    let bitcode = assembled(llvm_assemble_text(include_str!("render_small.ll")))?;
    let (words, address, bounds, _) = translated(&bitcode, "render_small");
    Some((words, address, bounds))
}

fn validate(label: &str, words: &[u32]) {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::spirv_binary::parse_bytes(&bytes).unwrap();
    spirv_val(words, "vulkan1.2", &[])
        .unwrap_or_else(|error| panic!("{label}: {error}\n{}", spirv_dis(words)));
    println!("{label}: spirv-val --target-env vulkan1.2 passed");
}

fn check_variant(words: &[u32], variant: &[u32], bounds: bool) {
    let instructions = decode(&variant[5..]).unwrap();
    let draw = instructions
        .iter()
        .find_map(|i| match i.operands {
            [id, builtin, draw_index]
                if i.is(Op::Decorate)
                    && *builtin == Decoration::BuiltIn as u32
                    && *draw_index == BuiltIn::DrawIndex as u32 =>
            {
                Some(*id)
            }
            _ => None,
        })
        .unwrap();
    let entry = instructions.iter().find(|i| i.is(Op::EntryPoint)).unwrap();
    let original = decode(&words[5..]).unwrap();
    let original_entry = original.iter().find(|i| i.is(Op::EntryPoint)).unwrap();
    assert_eq!(
        entry.operands.strip_suffix(&[draw]),
        Some(original_entry.operands)
    );
    assert!(instructions
        .iter()
        .any(|i| i.is(Op::Variable) && matches!(i.operands, [_, id, INPUT] if *id == draw)));
    assert!(variant[3] > words[3]);
    assert_eq!(
        instructions
            .iter()
            .filter(|i| i.is(Op::Capability) && i.operands == [Capability::DrawParameters as u32])
            .count(),
        1
    );
    assert!(!instructions
        .iter()
        .any(|i| i.is(Op::Extension) && i.operands == string("SPV_KHR_shader_draw_parameters")));

    let new_loads: Vec<_> = instructions
        .iter()
        .filter(|i| i.is(Op::Load) && i.operands[1] >= words[3])
        .collect();
    let aligned: Vec<_> = new_loads
        .iter()
        .filter(|i| matches!(i.operands, [_, _, _, 2, 8]))
        .collect();
    assert_eq!(new_loads.len(), 3 + usize::from(bounds));
    assert_eq!(aligned.len(), 1 + usize::from(bounds));
    let replaced: Vec<_> = instructions
        .iter()
        .filter(|i| i.is(Op::CopyObject) && i.operands[1] < words[3] && i.operands[2] >= words[3])
        .collect();
    assert_eq!(replaced.len(), aligned.len());
    for (copy, load) in replaced.iter().zip(&aligned) {
        assert_eq!(copy.operands[2], load.operands[1]);
        assert!(original
            .iter()
            .any(|i| i.is(Op::Load) && i.operands[..2] == copy.operands[..2]));
    }
    let arithmetic = |i: &&Instruction<'_>| i.is(Op::Select) || i.is(Op::CompositeExtract);
    assert_eq!(
        original
            .iter()
            .filter(arithmetic)
            .map(|i| i.operands)
            .collect::<Vec<_>>(),
        instructions
            .iter()
            .filter(arithmetic)
            .filter(|i| i.operands[1] < words[3])
            .map(|i| i.operands)
            .collect::<Vec<_>>()
    );
}

#[test]
fn render_small_uses_the_address_row_without_reading_bounds() {
    let Some((words, address, bounds)) = render_small() else {
        return;
    };
    assert_eq!(bounds, None);
    let original = words.clone();
    let variant = draw_table_variant(&words, ENTRY, address, bounds).unwrap();
    assert_eq!(words, original);
    check_variant(&words, &variant, false);
    validate("render_small original", &words);
    validate("render_small draw table (one Aligned 8 load)", &variant);
}

#[test]
fn dynamic_vertex_reads_both_table_fields_and_preserves_its_tail_fold() {
    let Some(bitcode) = assembled(llvm_assemble(&engine_dir().join("cof_offsets.ll"))) else {
        return;
    };
    let (words, address, bounds, fragment_base) = translated(&bitcode, "cof_device");
    let bounds = Some(bounds.expect("dynamic buffer access needs bounds"));
    let profile = profile("runtime-floor", DevicePolicy::default()).unwrap();
    let mut inputs = LoweringInputs::new();
    inputs.push_base = fragment_base;
    let fragment = compile_with(&bitcode, "cof_flat", &profile, &inputs).unwrap();
    let same_slot = fragment
        .interface
        .push
        .fields
        .iter()
        .find_map(|field| match (field.field, field.loc) {
            (PushField::SlotGuestBase(slot), PushLoc::Push { offset }) if slot.index == 0 => {
                assert_eq!(slot.stage, Stage::Fragment);
                Some(offset)
            }
            _ => None,
        })
        .unwrap();
    let (_, fragment) = link_standalone(&fragment, &profile).unwrap();
    let fragment = specialize(&fragment, &[]).unwrap();
    assert!(draw_table_variant(&fragment, ENTRY, same_slot, None).is_none());
    assert!(draw_table_variant(&words, ENTRY, same_slot, bounds).is_none());

    let original = words.clone();
    let variant = draw_table_variant(&words, ENTRY, address, bounds).unwrap();
    assert_eq!(words, original);
    check_variant(&words, &variant, true);
    validate("cof_device original", &words);
    validate("cof_device draw table (two Aligned 8 loads)", &variant);
    validate("cof_flat fragment, same buffer slot", &fragment);
    assert!(draw_table_variant(&words, ENTRY, address, Some(address)).is_none());
}

#[test]
fn unsupported_entry_and_push_uses_are_rejected() {
    let Some((words, address, _)) = render_small() else {
        return;
    };
    let variant = |words: &[u32]| draw_table_variant(words, ENTRY, address, None);
    assert!(draw_table_variant(&words, "other", address, None).is_none());
    assert!(draw_table_variant(&words, ENTRY, address + 1, None).is_none());
    assert!(draw_table_variant(&words, ENTRY, 4096, None).is_none());
    let with_draw = variant(&words).unwrap();
    assert!(variant(&with_draw).is_none(), "existing DrawIndex read");

    let code = decode(&words[5..]).unwrap();
    let at = |op| code.iter().position(|i| i.is(op)).unwrap();
    let mut unused_draw = with_draw[..5].to_vec();
    for i in decode(&with_draw[5..])
        .unwrap()
        .into_iter()
        .take_while(|i| !i.is(Op::Function))
    {
        copy(&mut unused_draw, i);
    }
    for &i in &code[at(Op::Function)..] {
        copy(&mut unused_draw, i);
    }
    let reused = variant(&unused_draw).expect("reuse an unread DrawIndex");
    assert_eq!(
        decode(&reused[5..])
            .unwrap()
            .iter()
            .filter(|i| i.is(Op::Decorate) && i.operands.ends_with(&BUILTIN_DRAW_INDEX))
            .count(),
        1
    );
    validate("render_small with an existing, unused DrawIndex", &reused);
    let [push_ptr, push, PUSH] = code
        .iter()
        .find(|i| i.is(Op::Variable) && matches!(i.operands, [_, _, PUSH]))
        .unwrap()
        .operands
    else {
        unreachable!()
    };
    let [_, PUSH, block] = code
        .iter()
        .find(|i| i.is(Op::TypePointer) && i.operands[0] == *push_ptr)
        .unwrap()
        .operands
    else {
        unreachable!()
    };
    let chain_at = code
        .iter()
        .position(|i| {
            i.is(Op::AccessChain)
                && i.operands[2] == *push
                && code.iter().any(|d| {
                    d.is(Op::MemberDecorate)
                        && d.operands
                            == [
                                *block,
                                constant32(&code, i.operands[3]).unwrap(),
                                Decoration::Offset as u32,
                                address,
                            ]
                })
        })
        .unwrap();
    let [member_ptr, ptr, _, index] = code[chain_at].operands else {
        unreachable!()
    };
    let field_load = code
        .iter()
        .find(|i| i.is(Op::Load) && i.operands[2] == *ptr)
        .unwrap();
    let pair = field_load.operands[0];
    let bound = words[3];
    let edited = |new_ids, edit: &mut dyn FnMut(usize, Instruction<'_>, &mut Vec<u32>)| {
        let mut edited = words[..5].to_vec();
        edited[3] += new_ids;
        for (index, &i) in code.iter().enumerate() {
            edit(index, i, &mut edited);
        }
        edited
    };

    let multiple = edited(0, &mut |index, i, out| {
        copy(out, i);
        if index == at(Op::EntryPoint) {
            let mut other = i.operands[..2].to_vec();
            other.extend(string("second"));
            other.extend_from_slice(&i.operands[2 + string(ENTRY).len()..]);
            emit(out, Op::EntryPoint, &other);
        }
    });
    assert!(variant(&multiple).is_none(), "multiple entries");
    let after_chain = |op, operands: &[u32]| {
        edited(1, &mut |index, i, out| {
            copy(out, i);
            if index == chain_at {
                emit(out, op, operands);
            }
        })
    };
    assert!(
        variant(&after_chain(Op::Load, &[*block, bound, *push])).is_none(),
        "whole-block load"
    );
    assert!(
        variant(&after_chain(Op::CopyObject, &[*member_ptr, bound, *ptr])).is_none(),
        "pointer escape"
    );

    let multiple_loads = after_chain(Op::Load, &[pair, bound, *ptr]);
    let transformed = variant(&multiple_loads).expect("multiple loads of the address");
    let added = decode(&transformed[5..]).unwrap();
    let copy_of_address = added
        .iter()
        .find(|i| i.is(Op::CopyObject) && i.operands[1] == bound)
        .unwrap();
    assert!(added.iter().any(|i| i.is(Op::CopyObject)
        && i.operands[1] == field_load.operands[1]
        && i.operands[2] == copy_of_address.operands[2]));
    validate("render_small with repeated address loads", &transformed);

    let helper = edited(5, &mut |index_in_module, i, out| {
        let [void, _, _, fn_type] = code[at(Op::Function)].operands else {
            unreachable!()
        };
        if index_in_module == at(Op::Return) {
            emit(out, Op::FunctionCall, &[*void, bound + 4, bound]);
        }
        copy(out, i);
        if index_in_module == code.len() - 1 {
            emit(out, Op::Function, &[*void, bound, 0, *fn_type]);
            emit(out, Op::Label, &[bound + 1]);
            emit(
                out,
                Op::AccessChain,
                &[*member_ptr, bound + 2, *push, *index],
            );
            emit(out, Op::Load, &[pair, bound + 3, bound + 2]);
            emit(out, Op::Return, &[]);
            emit(out, Op::FunctionEnd, &[]);
        }
    });
    validate("render_small with a called push-reading helper", &helper);
    assert!(variant(&helper).is_none(), "helper read");
}

#[test]
fn spirv_1_2_adds_the_extension_and_inserts_after_locals() {
    use crate::spv::MemoryModel;
    let mut words = vec![crate::spv::MAGIC_NUMBER, 0x0001_0200, 0, 16, 0];
    let code: &[(Op, &[u32])] = &[
        (Op::Capability, &[Capability::Shader as u32]),
        (
            Op::Capability,
            &[Capability::PhysicalStorageBufferAddresses as u32],
        ),
        (Op::Extension, &string("SPV_KHR_physical_storage_buffer")),
        (
            Op::MemoryModel,
            &[
                AddressingModel::PhysicalStorageBuffer64 as u32,
                MemoryModel::GLSL450 as u32,
            ],
        ),
        (
            Op::EntryPoint,
            &[
                ExecutionModel::Vertex as u32,
                1,
                u32::from_le_bytes(*b"main"),
                0,
            ],
        ),
        (Op::Decorate, &[5, Decoration::Block as u32]),
        (Op::MemberDecorate, &[5, 0, Decoration::Offset as u32, 0]),
        (Op::MemberDecorate, &[5, 1, Decoration::Offset as u32, 8]),
        (Op::TypeVoid, &[2]),
        (Op::TypeInt, &[3, 32, 0]),
        (Op::TypeVector, &[4, 3, 2]),
        (Op::TypeStruct, &[5, 4, 3]),
        (Op::TypePointer, &[6, PUSH, 5]),
        (Op::TypePointer, &[7, PUSH, 4]),
        (Op::TypePointer, &[8, StorageClass::Function as u32, 3]),
        (Op::TypeFunction, &[9, 2]),
        (Op::Constant, &[3, 10, 0]),
        (Op::Variable, &[6, 11, PUSH]),
        (Op::Function, &[2, 1, 0, 9]),
        (Op::Label, &[12]),
        (Op::Variable, &[8, 13, StorageClass::Function as u32]),
        (Op::AccessChain, &[7, 14, 11, 10]),
        (Op::Load, &[4, 15, 14]),
        (Op::Return, &[]),
        (Op::FunctionEnd, &[]),
    ];
    for &(op, operands) in code {
        emit(&mut words, op, operands);
    }
    let variant = draw_table_variant(&words, ENTRY, 0, None).unwrap();
    let instructions = decode(&variant[5..]).unwrap();
    assert_eq!(variant[1], words[1]);
    assert!(instructions
        .iter()
        .any(|i| i.is(Op::Extension) && i.operands == string("SPV_KHR_shader_draw_parameters")));
    let label = instructions.iter().position(|i| i.is(Op::Label)).unwrap();
    assert!(instructions[label + 1].is(Op::Variable));
    assert!(instructions[label + 2].is(Op::AccessChain));
    assert!(instructions[label + 2].operands[1] >= words[3]);
    assert!(
        draw_table_variant(&words, ENTRY, 8, None).is_none(),
        "wrong member type"
    );
    validate("SPIR-V 1.2 original", &words);
    validate(
        "SPIR-V 1.2 draw table with DrawParameters extension",
        &variant,
    );
}
