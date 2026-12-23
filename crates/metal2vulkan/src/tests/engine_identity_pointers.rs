//! Buffers a kernel reaches through a device address held in memory or made from a slot pointer,
//! under the identity domains, on every committed profile `Device::from_queries` derives there (our
//! own MSL: `engine/ab_pointers` and `engine/ab_tier2`'s `ab_indexed`).
//!
//! - `ab_sum` reads two buffers through the two pointer members of an argument buffer,
//!   `ab_address` one through a `gpuAddress` written into a constant buffer's bytes, and
//!   `ab_indexed` the texture of an argument buffer a pointer member of the bound one reaches:
//!   each loaded word is the device address of the bytes it names, used as it is. The buffer
//!   kernels declare no descriptor, and each passes L3.
//! - `ab_slot_address` converts a slot pointer to an integer and increments the element through
//!   it: the slot stays a static root, reached at its pushed address and checked against its
//!   pushed bounds (`SlotBounds`), and no parameter is a wide pointer.
//! - On the CPU interpreter, with every buffer above 4 GiB and the loaded addresses and the slot
//!   bound at offsets past their buffers' starts, `ab_sum` and `ab_address` store the words the
//!   addresses name, and `ab_slot_address` stores each element's Metal address (the slot's
//!   address, `gpuAddress` plus its bind offset, plus the element's offset) and increments it.
//!   Nothing else is written.
//! - A slot pointer stored as a value is its Metal address, an 8-byte store, through another slot
//!   (`sp_into_slot`, generated), through a pointer loaded from memory (`sp_through_loaded`), and
//!   into a thread cell whose bytes are read at an offset only the run knows, an open cell
//!   (`sp_open_cell`): each passes L3 and stores Metal's address on the CPU interpreter.
//! - Memory reached through a `constant` pointer loaded from memory is loaded through `NonWritable`
//!   places, whatever else the kernel stores; memory reached through a `device` one is not, and a
//!   volatile or coherent load of either is not (generated, `CONSTANT_LOADS`).
//! - Loads of one block at neighbouring offsets of one loaded `constant` pointer, or of one element
//!   of what it names, are read from one address under one null check, no byte past the last they
//!   load read (generated, [`POINTER_LOADS`]).
//! - A null pointer loaded from memory, and its members up to 64 KiB past it, reach no byte near
//!   address 0: `ab_address` at a `gpuAddress` of 8 reads zeros at the zero range,
//!   `sp_through_loaded` through a loaded pointer of 0 writes nothing, and `at_through_loaded`'s
//!   atomic through it runs nothing and answers 0.
//! - A thread's array of slot pointers read and written at run-time indices
//!   (`engine/kernel_buffer_pointer_arrays`) is a closed cell, its address carried by value in an
//!   `array_ref` or the array zero-filled beside those accesses: each element is its slot
//!   pointer's static form, and each kernel computes Metal's words on the CPU interpreter.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use std::collections::BTreeMap;

use super::engine_identity::device_address_loads;
use super::engine_word_phases::{
    bound_identity_profiles, bounds_word, identity_profiles, slot_word, ZERO_UNMAPPED,
};
use crate::device::profile::DeviceProfile;
use crate::lower::dispatch::region_bytes;
use crate::lower::select::Plan;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, SpecKey, Stage};
use crate::pipeline::testing::{
    compile_kept, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::TypedModule;

/// Threads a threadgroup, and threadgroups.
const GROUP: u32 = 8;
const GROUPS: u32 = 2;
const THREADS: usize = (GROUP * GROUPS) as usize;

/// Where the interpreter holds the buffers: the two slots, and the two buffers only a loaded
/// address names. Each lies above 4 GiB, so a dropped high word shows.
const SLOT0: u64 = 0x1_0000_0000;
const SLOT1: u64 = 0x4_0000_0000;
const FIRST: u64 = 0x2_0000_0000;
const SECOND: u64 = 0x3_0000_1000;

fn assemble(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{name}: {e:?}"),
    }
}

fn slot(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Buffer,
        index,
    }
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn addresses(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|a| a.to_le_bytes()).collect()
}

/// `entry` of `bc` compiled on `stem`'s profile `p`, in the identity form: no descriptor where it
/// reaches memory through `buffers` alone (a texture is an element of set 1's arrays), and an
/// artifact that passes L3.
fn compiled(
    bc: &[u8],
    (entry, buffers): (&str, bool),
    stem: &str,
    p: &DeviceProfile,
) -> (Plan, TypedModule) {
    let (a, plan, module) =
        compile_kept(bc, entry, p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    if buffers {
        assert!(a.interface.descriptors.is_empty(), "{stem}: {entry}");
    }
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
    (plan, module)
}

/// The push bytes of `plan`, slot `i` bound at `slots[i]`: its buffer's address, its bind offset
/// and its buffer's length. Nothing spills to the stage's parameter block.
fn push(plan: &Plan, what: &str, slots: &[(u64, u64, usize)]) -> Vec<u8> {
    let (push, block) = placed(plan, what, slots);
    assert!(block.is_empty(), "{what}: a field spilled: {:?}", plan.push);
    push
}

/// Where the interpreter holds the stage's parameter block.
const PARAMETER_BLOCK: u64 = 0x7_0000_0000;

/// The push bytes of `plan` and the bytes of its parameter block (empty when it has none), at
/// [`PARAMETER_BLOCK`], slot `i` bound at `slots[i]` as [`push`] binds it.
fn placed(plan: &Plan, what: &str, slots: &[(u64, u64, usize)]) -> (Vec<u8>, Vec<u8>) {
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let mut block = vec![0u8; plan.push.argument_table_size as usize];
    let region = region_bytes([0; 3], [GROUP * GROUPS, 1, 1], [GROUP, 1, 1]).expect("packs");
    for f in &plan.push.fields {
        let (to, o) = match f.loc {
            PushLoc::Push { offset } => (&mut push, offset as usize),
            PushLoc::ArgumentTable { offset } => (&mut block, offset as usize),
        };
        match f.field {
            PushField::ArgumentTableAddress => {
                to[o..o + 8].copy_from_slice(&PARAMETER_BLOCK.to_le_bytes())
            }
            PushField::SlotGuestBase(s) => {
                let (base, bind, _) = slots[s.index as usize];
                to[o..o + 8].copy_from_slice(&slot_word(base + bind).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let (_, bind, bytes) = slots[s.index as usize];
                to[o..o + 8].copy_from_slice(&bounds_word(bytes, bind));
            }
            PushField::ZeroAddress => to[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes()),
            PushField::DispatchRegion => to[o..o + 32].copy_from_slice(&region),
            _ => panic!("{what}: unexpected push field {f:?}"),
        }
    }
    (push, block)
}

/// The buffers at `at`, each with its bytes.
fn buffers(at: &[(u64, &[u8])]) -> Vec<Buffer> {
    (at.iter())
        .map(|(address, bytes)| Buffer {
            slot: None,
            address: Some(*address),
            bytes: bytes.to_vec(),
        })
        .collect()
}

fn spec() -> BTreeMap<SpecKey, u64> {
    BTreeMap::from(crate::pipeline::threadgroup_constants([GROUP, 1, 1]))
}

fn config() -> Config {
    Config {
        workgroups: [GROUPS, 1, 1],
        ..Config::default()
    }
}

/// An argument buffer's two pointer members, each the address of a buffer, the second 16 bytes
/// past its buffer's start as an encoder's `setBuffer:offset:` writes it: thread `i` stores
/// `a[i] + b[i]` through them, and the plan reads no root table.
#[test]
fn an_argument_buffers_pointer_members_are_the_device_addresses_they_hold() {
    let Some(bc) = assemble("ab_pointers") else {
        return;
    };
    let n = THREADS as u32 + 4;
    let a = words((0..n).map(|k| 0x1000 + k));
    let b = words((0..n).map(|k| 0x7000_0000 + 3 * k));
    let args = addresses(&[FIRST, SECOND + 16]);
    // One spare word past the output's end, which the kernel must not write.
    let out = vec![0u8; 4 * THREADS + 4];
    let mut want = words((0..THREADS as u32).map(|i| (0x1000 + i) + (0x7000_0000 + 3 * (4 + i))));
    want.extend_from_slice(&[0; 4]);
    for (stem, p) in identity_profiles() {
        let (plan, module) = compiled(&bc, ("ab_sum", true), &stem, &p);
        let res = Resources {
            push: push(
                &plan,
                &stem,
                &[(SLOT0, 0, args.len()), (SLOT1, 0, out.len())],
            ),
            buffers: buffers(&[(SLOT0, &args), (SLOT1, &out), (FIRST, &a), (SECOND, &b)]),
            spec: spec(),
        };
        let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(got.buffers[1], want, "{stem}: out");
        assert_eq!(
            (&got.buffers[2], &got.buffers[3]),
            (&a, &b),
            "{stem}: read only"
        );
    }
}

/// A `gpuAddress` the program wrote into a constant buffer's bytes, 8 bytes past its buffer's
/// start: thread `i` stores the word `i` past it.
#[test]
fn a_stored_gpu_address_is_the_device_address_it_holds() {
    let Some(bc) = assemble("ab_pointers") else {
        return;
    };
    let n = THREADS as u32 + 2;
    let words_at = words((0..n).map(|k| 0xA000_0000 | k));
    let held = addresses(&[FIRST + 8]);
    let out = vec![0u8; 4 * THREADS + 4];
    let mut want = words((0..THREADS as u32).map(|i| 0xA000_0000 | (2 + i)));
    want.extend_from_slice(&[0; 4]);
    for (stem, p) in identity_profiles() {
        let (plan, module) = compiled(&bc, ("ab_address", true), &stem, &p);
        let res = Resources {
            push: push(
                &plan,
                &stem,
                &[(SLOT0, 0, held.len()), (SLOT1, 0, out.len())],
            ),
            buffers: buffers(&[(SLOT0, &held), (SLOT1, &out), (FIRST, &words_at)]),
            spec: spec(),
        };
        let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(got.buffers[1], want, "{stem}: out");
    }
}

/// A slot pointer converted to an integer is its Metal address: the slot's address (bound 16
/// bytes past its buffer's start) plus the element's offset. The slot stays a static root, its
/// run-time accesses checked against its pushed bounds, and the increment through the same
/// pointer lands in the element.
#[test]
fn a_slot_pointer_converted_to_an_integer_is_its_metal_address() {
    let Some(bc) = assemble("ab_pointers") else {
        return;
    };
    const BIND: u64 = 16;
    let elements: Vec<u32> = (0..THREADS as u32 + 1).map(|k| 0x500 + 7 * k).collect();
    let mut buf = vec![0xEE; BIND as usize];
    buf.extend_from_slice(&words(elements.iter().copied()));
    let out = vec![0u8; 8 * THREADS];
    let want_out = addresses(
        &(0..THREADS as u64)
            .map(|i| SLOT0 + BIND + 4 * i)
            .collect::<Vec<_>>(),
    );
    let mut want_buf = vec![0xEE; BIND as usize];
    want_buf.extend_from_slice(&words(elements[..THREADS].iter().map(|v| v + 1)));
    want_buf.extend_from_slice(&elements[THREADS].to_le_bytes());
    for (stem, p) in identity_profiles() {
        let (plan, module) = compiled(&bc, ("ab_slot_address", true), &stem, &p);
        assert!(
            plan.families.access.dynamic.params.is_empty(),
            "{stem}: a wide parameter"
        );
        assert!(
            (plan.push.fields.iter()).any(|f| f.field == PushField::SlotBounds(slot(0))),
            "{stem}: the slot is not checked: {:?}",
            plan.push.fields
        );
        let res = Resources {
            push: push(
                &plan,
                &stem,
                &[(SLOT0, BIND, buf.len()), (SLOT1, 0, out.len())],
            ),
            buffers: buffers(&[(SLOT0, &buf), (SLOT1, &out)]),
            spec: spec(),
        };
        let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(got.buffers[1], want_out, "{stem}: out");
        assert_eq!(got.buffers[0], want_buf, "{stem}: buf");
    }
}

/// The texture of an argument buffer a pointer member of the bound one reaches (`ab_indexed`)
/// compiles with no root table: its handle is read at the loaded address.
#[test]
fn a_texture_behind_an_argument_buffers_pointer_member_is_read_at_the_loaded_address() {
    let Some(bc) = assemble("ab_tier2") else {
        return;
    };
    for (stem, p) in identity_profiles() {
        compiled(&bc, ("ab_indexed", false), &stem, &p);
    }
}

/// Kernels that store a slot pointer, `buf + i`: through another slot (`sp_into_slot`), through a
/// pointer loaded from the first slot (`sp_through_loaded`), and into a thread cell of two
/// pointers whose bytes are read back as an integer at an index only the run knows
/// (`sp_open_cell`).
const STORED_SLOT_POINTERS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @sp_into_slot(ptr addrspace(1) noundef %cells, ptr addrspace(1) noundef %buf, i32 noundef %i) {
  %z = zext i32 %i to i64
  %cell = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %cells, i64 %z
  %p = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %z
  store ptr addrspace(1) %p, ptr addrspace(1) %cell, align 8
  ret void
}

define void @sp_through_loaded(ptr addrspace(1) noundef %holder, ptr addrspace(1) noundef %buf, i32 noundef %i) {
  %cells = load ptr addrspace(1), ptr addrspace(1) %holder, align 8
  %z = zext i32 %i to i64
  %cell = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %cells, i64 %z
  %p = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %z
  store ptr addrspace(1) %p, ptr addrspace(1) %cell, align 8
  ret void
}

define void @sp_open_cell(ptr addrspace(1) noundef %out, ptr addrspace(1) noundef %buf, i32 noundef %i) {
  %cells = alloca [2 x ptr addrspace(1)], align 8
  %z = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %z
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 1
  store ptr addrspace(1) %p, ptr %cells, align 8
  %second = getelementptr inbounds [2 x ptr addrspace(1)], ptr %cells, i64 0, i64 1
  store ptr addrspace(1) %q, ptr %second, align 8
  %k = and i64 %z, 1
  %at = getelementptr inbounds [2 x i64], ptr %cells, i64 0, i64 %k
  %bits = load i64, ptr %at, align 8
  %o = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %z
  store i64 %bits, ptr addrspace(1) %o, align 8
  ret void
}

!air.kernel = !{!0, !6, !8}
!air.version = !{!11}
!air.language_version = !{!12}
!0 = !{ptr @sp_into_slot, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint*", !"air.arg_name", !"cells"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"buf"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!6 = !{ptr @sp_through_loaded, !1, !7}
!7 = !{!13, !4, !5}
!8 = !{ptr @sp_open_cell, !1, !9}
!9 = !{!10, !4, !5}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"out"}
!11 = !{i32 2, i32 8, i32 0}
!12 = !{!"Metal", i32 4, i32 0, i32 0}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint**", !"air.arg_name", !"holder"}
"#;

/// Where the interpreter holds the cells `sp_through_loaded` stores into, 64 bytes past their
/// buffer's start: only the address its first slot holds names them.
const CELLS: u64 = 0x5_0000_0000;
const CELLS_AT: u64 = 64;

/// A slot pointer stored as a value is its Metal address: the slot's address (bound 16 bytes past
/// its buffer's start) plus the element's offset, whatever it is stored through. Thread `i` stores
/// `&buf[i]` through another slot (`sp_into_slot`) and through the pointer loaded from the first
/// slot (`sp_through_loaded`: 8 bytes at the loaded address), and `sp_open_cell` stores `&buf[i]`
/// and `&buf[i + 1]` into a thread cell and reads back as an integer, at an index only the run
/// knows, the one `i & 1` names. On every profile the identity domains derive each compiles in the
/// identity form, passes L3, and on the CPU interpreter writes those addresses and nothing else;
/// on the profiles that bind a kernel's buffers each compiles and passes L3.
#[test]
fn a_slot_pointer_stored_through_a_loaded_pointer_or_into_an_open_cell_is_its_metal_address() {
    let bc = match llvm_assemble_text(STORED_SLOT_POINTERS) {
        Ok(bc) => bc,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("stored slot pointers: {e:?}"),
    };
    const BIND: u64 = 16;
    let n = THREADS as u64;
    let buf = vec![0x5A; (BIND + 4 * (n + 1)) as usize];
    let element = |k: u64| SLOT1 + BIND + 4 * k;
    // One spare 8-byte cell past the last thread's, which no thread may write.
    let spare = |bytes: &mut Vec<u8>| bytes.extend_from_slice(&[0xC3; 8]);
    let mut cells = vec![0xC3; 8 * THREADS];
    spare(&mut cells);
    let mut want_cells = addresses(&(0..n).map(element).collect::<Vec<_>>());
    spare(&mut want_cells);
    let mut loaded = vec![0xC3; CELLS_AT as usize];
    loaded.extend_from_slice(&cells);
    let mut want_loaded = vec![0xC3; CELLS_AT as usize];
    want_loaded.extend_from_slice(&want_cells);
    let holder = addresses(&[CELLS + CELLS_AT]);
    let mut want_out = addresses(&(0..n).map(|i| element(i + (i & 1))).collect::<Vec<_>>());
    spare(&mut want_out);
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    for (stem, p) in profiles {
        let run_entry = |entry: &str, first: &[u8], others: &[(u64, &[u8])]| {
            let (plan, module) = compiled(&bc, (entry, true), &stem, &p);
            let what = format!("{stem}: {entry}");
            let mut at = vec![(SLOT0, first), (SLOT1, &buf[..])];
            at.extend_from_slice(others);
            let res = Resources {
                push: push(
                    &plan,
                    &what,
                    &[(SLOT0, 0, first.len()), (SLOT1, BIND, buf.len())],
                ),
                buffers: buffers(&at),
                spec: spec(),
            };
            let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(got.buffers[1], buf, "{what}: buf");
            got.buffers
        };
        let got = run_entry("sp_into_slot", &cells[..], &[]);
        assert_eq!(got[0], want_cells, "{stem}: into a slot");
        let got = run_entry("sp_through_loaded", &holder[..], &[(CELLS, &loaded[..])]);
        assert_eq!(got[0], holder, "{stem}: through a loaded pointer: holder");
        assert_eq!(got[2], want_loaded, "{stem}: through a loaded pointer");
        let got = run_entry("sp_open_cell", &cells[..], &[]);
        assert_eq!(got[0], want_out, "{stem}: into an open cell");
    }
    for (stem, p) in bound_identity_profiles() {
        for entry in ["sp_into_slot", "sp_through_loaded", "sp_open_cell"] {
            let (a, _, _) =
                compile_kept(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
        }
    }
}

/// Where the interpreter holds the zero range in [`a_loaded_null_pointer_and_its_members_read_zeros_and_write_nothing`]:
/// 16 bytes of zeros.
const ZERO_MAPPED: u64 = 0x6_0000_0000;

/// `push` with its zero range's field (`PushField::ZeroAddress`), where `plan` pushes one, at
/// [`ZERO_MAPPED`].
fn with_zero_mapped(plan: &Plan, mut push: Vec<u8>) -> Vec<u8> {
    for f in &plan.push.fields {
        if let (PushField::ZeroAddress, PushLoc::Push { offset }) = (f.field, f.loc) {
            let o = offset as usize;
            push[o..o + 8].copy_from_slice(&ZERO_MAPPED.to_le_bytes());
        }
    }
    push
}

/// A null pointer loaded from memory, and its members up to 64 KiB past it
/// (`lower::access::dynamic::NULL_FLOOR`), reach no byte near address 0: `ab_address` reads the
/// words at a `gpuAddress` of 8, a member of a null pointer, as zeros, which it reads at the zero
/// range, `sp_through_loaded` stores through a loaded pointer of 0 and writes nothing, and
/// `at_through_loaded`'s atomic add through a loaded pointer of 0 runs nothing and answers 0. No
/// buffer lies below 64 KiB, so a load, a store or an atomic there traps the interpreter.
#[test]
fn a_loaded_null_pointer_and_its_members_read_zeros_and_write_nothing() {
    let Some(bc) = assemble("ab_pointers") else {
        return;
    };
    let stored = match llvm_assemble_text(STORED_SLOT_POINTERS) {
        Ok(bc) => bc,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("stored slot pointers: {e:?}"),
    };
    let atomic = llvm_assemble_text(ATOMIC_THROUGH_LOADED)
        .unwrap_or_else(|e| panic!("atomic through a loaded pointer: {e:?}"));
    let zeros = [0u8; 16];
    let held = addresses(&[8]);
    // One spare word past the output's end, which the kernel must not write.
    let out = vec![0xEE; 4 * THREADS + 4];
    let mut want = vec![0u8; 4 * THREADS];
    want.extend_from_slice(&[0xEE; 4]);
    let holder = addresses(&[0]);
    let buf = vec![0x5A; 4 * (THREADS + 1)];
    let profiles = identity_profiles();
    assert!(
        !profiles.is_empty(),
        "no profile the identity domains derive"
    );
    for (stem, p) in profiles {
        let (plan, module) = compiled(&bc, ("ab_address", true), &stem, &p);
        let slots = [(SLOT0, 0, held.len()), (SLOT1, 0, out.len())];
        let res = Resources {
            push: with_zero_mapped(&plan, push(&plan, &stem, &slots)),
            buffers: buffers(&[(SLOT0, &held), (SLOT1, &out), (ZERO_MAPPED, &zeros)]),
            spec: spec(),
        };
        let got =
            run(&module, &config(), res).unwrap_or_else(|e| panic!("{stem}: ab_address: {e}"));
        assert_eq!(got.buffers[1], want, "{stem}: ab_address: out");
        assert_eq!(got.buffers[2], zeros, "{stem}: ab_address: the zero range");
        let (plan, module) = compiled(&stored, ("sp_through_loaded", true), &stem, &p);
        let slots = [(SLOT0, 0, holder.len()), (SLOT1, 0, buf.len())];
        let res = Resources {
            push: with_zero_mapped(&plan, push(&plan, &stem, &slots)),
            buffers: buffers(&[(SLOT0, &holder), (SLOT1, &buf), (ZERO_MAPPED, &zeros)]),
            spec: spec(),
        };
        let got = (run(&module, &config(), res))
            .unwrap_or_else(|e| panic!("{stem}: sp_through_loaded: {e}"));
        assert_eq!(
            (&got.buffers[0], &got.buffers[1], &got.buffers[2][..]),
            (&holder, &buf, &zeros[..]),
            "{stem}: sp_through_loaded writes nothing"
        );
        let (plan, module) = compiled(&atomic, ("at_through_loaded", true), &stem, &p);
        let slots = [(SLOT0, 0, holder.len()), (SLOT1, 0, out.len())];
        let res = Resources {
            push: with_zero_mapped(&plan, push(&plan, &stem, &slots)),
            buffers: buffers(&[(SLOT0, &holder), (SLOT1, &out), (ZERO_MAPPED, &zeros)]),
            spec: spec(),
        };
        let got = (run(&module, &config(), res))
            .unwrap_or_else(|e| panic!("{stem}: at_through_loaded: {e}"));
        assert_eq!(got.buffers[1], want, "{stem}: at_through_loaded: out");
        assert_eq!(
            got.buffers[2], zeros,
            "{stem}: at_through_loaded: the zero range"
        );
    }
}

/// A kernel that reaches its two buffers through its slots alone and loads no pointer from memory:
/// thread `i` stores `src[i] + src[i + 1]` at `dst[i]` (`slots_only`).
const SLOTS_ONLY: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @slots_only(ptr addrspace(1) noundef "air-buffer-no-alias" %src, ptr addrspace(1) noundef "air-buffer-no-alias" %dst, i32 noundef %i) {
  %z = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %z
  %v = load i32, ptr addrspace(1) %p, align 4
  %n = add nuw nsw i64 %z, 1
  %q = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %n
  %w = load i32, ptr addrspace(1) %q, align 4
  %s = add i32 %v, %w
  %o = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %z
  store i32 %s, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @slots_only, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"src"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// The null floor's compares in serialized module `words`: each `OpUGreaterThanEqual` against a
/// 64-bit constant of `lower::access::dynamic::NULL_FLOOR`.
fn floor_compares(words: &[u32]) -> usize {
    use super::engine_identity_contain::insts;
    use crate::lower::access::dynamic::NULL_FLOOR;
    const CONSTANT: u32 = 43;
    const UGREATER_THAN_EQUAL: u32 = 174;
    let floor = [NULL_FLOOR as u32, (NULL_FLOOR >> 32) as u32];
    let floors: Vec<u32> = insts(words)
        .filter(|(op, i)| *op == CONSTANT && i.len() == 5 && i[3..] == floor)
        .map(|(_, i)| i[2])
        .collect();
    insts(words)
        .filter(|(op, i)| *op == UGREATER_THAN_EQUAL && floors.contains(&i[4]))
        .count()
}

/// The null floor (`lower::access::dynamic::NULL_FLOOR`) is a cost of a function that dereferences
/// a pointer loaded from memory alone. On every committed profile the identity domains derive, at
/// its buffers' device addresses and, where the profile binds a kernel's buffers, through set 0's
/// views, `slots_only`, which loads no pointer, plans no dereference of one and carries no compare
/// against the floor; bound, it pushes no zero range's address (`PushField::ZeroAddress`) either.
/// `ab_address`, which reads through an address it loads, takes the floor's compare.
#[test]
fn a_kernel_that_loads_no_pointer_carries_no_null_floor() {
    let Some(loaded) = assemble("ab_pointers") else {
        return;
    };
    let slots_only =
        llvm_assemble_text(SLOTS_ONLY).unwrap_or_else(|e| panic!("a kernel of slots alone: {e:?}"));
    let bound = (bound_identity_profiles().into_iter()).filter(|(_, p)| p.binds_kernel_buffers());
    let forms = (identity_profiles()
        .into_iter()
        .map(|(stem, p)| (stem, p, false)))
    .chain(bound.map(|(stem, p)| (stem, p, true)));
    let mut seen = [0; 2];
    for (stem, p, bound) in forms {
        let what = format!("{stem} (bound: {bound})");
        let (a, plan, _) = compile_kept(&slots_only, "slots_only", &p)
            .unwrap_or_else(|e| panic!("{what}: slots_only: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: slots_only: L3: {e}"));
        assert!(
            !plan.families.access.dynamic.derefs,
            "{what}: slots_only plans a dereference of a loaded pointer"
        );
        assert_eq!(floor_compares(&a.module.words), 0, "{what}: slots_only");
        if bound {
            assert!(
                !(plan.push.fields.iter()).any(|f| f.field == PushField::ZeroAddress),
                "{what}: slots_only pushes the zero range's address"
            );
        } else {
            let (a, plan, _) = compile_kept(&loaded, "ab_address", &p)
                .unwrap_or_else(|e| panic!("{what}: ab_address: {e}"));
            assert!(plan.families.access.dynamic.derefs, "{what}: ab_address");
            assert!(floor_compares(&a.module.words) > 0, "{what}: ab_address");
        }
        seen[usize::from(bound)] += 1;
    }
    assert!(seen.iter().all(|&n| n > 0), "profiles by form: {seen:?}");
}

/// A kernel whose thread `i` adds 1 to the `i`th word past the pointer its first slot holds and
/// stores the word's old value at `out[i]` (`at_through_loaded`).
const ATOMIC_THROUGH_LOADED: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)

define void @at_through_loaded(ptr addrspace(1) noundef %holder, ptr addrspace(1) noundef %out, i32 noundef %i) {
  %words = load ptr addrspace(1), ptr addrspace(1) %holder, align 8
  %z = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %words, i64 %z
  %old = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i1 true)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %z
  store i32 %old, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @at_through_loaded, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint**", !"air.arg_name", !"holder"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Where the interpreter holds the five slots of a `kernel_buffer_pointer_arrays` kernel.
const ARRAY_SLOTS: [u64; 5] = [
    0x1_0000_0000,
    0x2_0000_0000,
    0x3_0000_0000,
    0x4_0000_0000,
    0x5_0000_0000,
];

/// Run `entry` of `bc` on `stem`'s profile `p` over slot `i` holding `bytes[i]`, each bound at
/// its start, after checking its pointers move through `cells` cell stores and loads; every
/// slot's bytes after the run.
fn run_array_kernel(
    bc: &[u8],
    entry: &str,
    (stem, p): (&str, &DeviceProfile),
    bytes: &[&[u8]; 5],
    cells: (u32, u32),
) -> Vec<Vec<u8>> {
    let (plan, module) = compiled(bc, (entry, true), stem, p);
    let census = plan.census();
    let count = |name: &str| census.get(name).map_or(0, |(n, _)| *n);
    assert_eq!(
        (count("access.cell.store"), count("access.cell.load")),
        cells,
        "{stem}: {entry}: {census:?}"
    );
    let slots: Vec<(u64, u64, usize)> = (ARRAY_SLOTS.iter().zip(bytes))
        .map(|(&at, b)| (at, 0, b.len()))
        .collect();
    let (push, block) = placed(&plan, stem, &slots);
    let mut at: Vec<(u64, &[u8])> = (ARRAY_SLOTS.iter().zip(bytes))
        .map(|(&at, b)| (at, *b))
        .collect();
    if !block.is_empty() {
        at.push((PARAMETER_BLOCK, &block));
    }
    let res = Resources {
        push,
        buffers: buffers(&at),
        spec: spec(),
    };
    let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    got.buffers
}

/// A thread's array of slot pointers (our MSL, `engine/kernel_buffer_pointer_arrays`) is a closed
/// pointer cell: each element holds its slot pointer's static form, and an access through an
/// element read at an index only the run knows switches among the slots stored there. That holds
/// for the array alone (`pointer_array_pick`), for one whose address an `array_ref` carries by
/// value into an inlined function (`pointer_array_by_value`: the aggregate stays a value), and for
/// one zero-filled beside accesses at run-time indices, each a whole pointer
/// (`pointer_array_zero_filled`). Each compiles in the identity form, passes L3, and computes
/// Metal's words on the CPU interpreter, the other slots unchanged.
#[test]
fn an_array_of_slot_pointers_is_a_closed_cell_read_and_written_at_run_time_indices() {
    let Some(bc) = assemble("kernel_buffer_pointer_arrays") else {
        return;
    };
    let n = THREADS as u32;
    let (a, b, c) = (
        (0..n).map(|k| 0x100 + k).collect::<Vec<u32>>(),
        (0..n).map(|k| 0x2000 + 3 * k).collect::<Vec<u32>>(),
        (0..n).map(|k| 0x30_0000 + 5 * k).collect::<Vec<u32>>(),
    );
    let (wa, wb, wc) = (words(a.clone()), words(b.clone()), words(c.clone()));
    let out = vec![0u8; 4 * THREADS];
    let one = words([1]);
    let two = words([2]);
    for (stem, p) in identity_profiles() {
        // out[i] = {a, b, c}[(1 + i) % 3][i].
        let got = run_array_kernel(
            &bc,
            "pointer_array_pick",
            (stem.as_str(), &p),
            &[&wa, &wb, &wc, &out, &one],
            (3, 1),
        );
        let want = words(
            (0..n).map(|i| [a[i as usize], b[i as usize], c[i as usize]][((1 + i) % 3) as usize]),
        );
        assert_eq!(got[3], want, "{stem}: pick");
        assert_eq!((&got[0], &got[1], &got[2]), (&wa, &wb, &wc), "{stem}: pick");
        // out[i] = {a, b}[(1 + i) % 2][i] + i, written through element 2 of {a, b, out}.
        let got = run_array_kernel(
            &bc,
            "pointer_array_by_value",
            (stem.as_str(), &p),
            &[&wa, &wb, &two, &out, &one],
            (3, 2),
        );
        let want =
            words((0..n).map(|i| [a[i as usize], b[i as usize]][((1 + i) % 2) as usize] + i));
        assert_eq!(got[3], want, "{stem}: by value");
        assert_eq!((&got[0], &got[1]), (&wa, &wb), "{stem}: by value");
        // out[i] folds a[i], b[i] and c[i] (the first `count` of them) as sum * 31 + word.
        for count in [2u32, 3] {
            let got = run_array_kernel(
                &bc,
                "pointer_array_zero_filled",
                (stem.as_str(), &p),
                &[&wa, &wb, &wc, &out, &words([count])],
                (4, 2),
            );
            let want = words((0..n as usize).map(|i| {
                [a[i], b[i], c[i]][..count as usize]
                    .iter()
                    .fold(0u32, |s, w| s.wrapping_mul(31).wrapping_add(*w))
            }));
            assert_eq!(got[3], want, "{stem}: zero filled, count {count}");
            assert_eq!(
                (&got[0], &got[1], &got[2]),
                (&wa, &wb, &wc),
                "{stem}: zero filled"
            );
        }
    }
}

/// A kernel whose `constant` slot 0 holds a `constant uint *` and a `device uint *`. Thread `i`
/// stores `%x`, which `load_x` loads through the pointer `%cp` to element `i` of the first
/// (`%dp` of the second), to element `i` of slot 1, and element `i` of the second, loaded as a
/// `device` one, to element `THREADS + i`.
fn constant_loads_kernel(load_x: &str) -> String {
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @constant_loads(ptr addrspace(2) noundef %held, ptr addrspace(1) noundef %out, i32 noundef %i) {{
  %z = zext i32 %i to i64
  %c = load ptr addrspace(2), ptr addrspace(2) %held, align 8
  %at = getelementptr inbounds i64, ptr addrspace(2) %held, i64 1
  %d = load ptr addrspace(1), ptr addrspace(2) %at, align 8
  %cp = getelementptr inbounds i32, ptr addrspace(2) %c, i64 %z
  %dp = getelementptr inbounds i32, ptr addrspace(1) %d, i64 %z
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %z
{load_x}  %y = load i32, ptr addrspace(1) %dp, align 4
  %p = getelementptr inbounds i32, ptr addrspace(1) %o, i64 {THREADS}
  store i32 %y, ptr addrspace(1) %p, align 4
  ret void
}}

declare i32 @air.load.device_coherent.i32.p2i32(ptr addrspace(2))
declare void @llvm.memcpy.p1.p2.i64(ptr addrspace(1), ptr addrspace(2), i64, i1)

!air.kernel = !{{!0}}
!air.version = !{{!6}}
!air.language_version = !{{!7}}
!0 = !{{ptr @constant_loads, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}}
!6 = !{{i32 2, i32 8, i32 0}}
!7 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// The ways [`constant_loads_kernel`] loads `%x`: whether it is an element of the `device`
/// buffer, and how many of the kernel's device-address loads go through a `NonWritable` place and
/// how many through a writable one. The two pointers' own loads, of a `constant` slot, are
/// `NonWritable` (the third way uses `%d` alone, so `%c`'s load is not emitted), and `%y`'s,
/// through a `device` pointer, is writable.
const CONSTANT_LOADS: [(&str, &str, bool, (usize, usize)); 6] = [
    (
        "a load",
        "  %x = load i32, ptr addrspace(2) %cp, align 4\n  store i32 %x, ptr addrspace(1) %o, align 4\n",
        false,
        (3, 1),
    ),
    (
        "a copy",
        "  call void @llvm.memcpy.p1.p2.i64(ptr addrspace(1) align 4 %o, ptr addrspace(2) align 4 %cp, i64 4, i1 false)\n",
        false,
        (3, 1),
    ),
    (
        "a load through a constant pointer made of a device one's address",
        "  %a = ptrtoint ptr addrspace(1) %dp to i64\n  %q = inttoptr i64 %a to ptr addrspace(2)\n  %x = load i32, ptr addrspace(2) %q, align 4\n  store i32 %x, ptr addrspace(1) %o, align 4\n",
        true,
        (2, 1),
    ),
    (
        "a load through a device pointer made of a constant one's address",
        "  %a = ptrtoint ptr addrspace(2) %cp to i64\n  %q = inttoptr i64 %a to ptr addrspace(1)\n  %x = load i32, ptr addrspace(1) %q, align 4\n  store i32 %x, ptr addrspace(1) %o, align 4\n",
        false,
        (2, 2),
    ),
    (
        "a volatile load",
        "  %x = load volatile i32, ptr addrspace(2) %cp, align 4\n  store i32 %x, ptr addrspace(1) %o, align 4\n",
        false,
        (2, 2),
    ),
    (
        "a coherent load",
        "  %x = call i32 @air.load.device_coherent.i32.p2i32(ptr addrspace(2) %cp)\n  store i32 %x, ptr addrspace(1) %o, align 4\n",
        false,
        (2, 2),
    ),
];

/// Metal's `constant` address space is read-only, so memory a load reaches through a `constant`
/// pointer, one loaded from memory too, is loaded through a `NonWritable` place in a kernel that
/// stores to other memory, as a `constant` slot's is; the space is that of the load's own pointer.
/// A `device` pointer's memory beside it is loaded through a writable place, and so is what a
/// volatile or coherent load reads, which may change while the kernel runs. No store goes through a
/// `NonWritable` place. Each kernel passes L3 and stores the elements on the CPU interpreter.
#[test]
fn memory_behind_a_loaded_constant_pointer_is_loaded_through_non_writable_places() {
    let n = THREADS as u32;
    let constant = words((0..n).map(|k| 0x1000 + k));
    let device = words((0..n).map(|k| 0x7000_0000 + 3 * k));
    let held = addresses(&[FIRST, SECOND]);
    let out = vec![0u8; 8 * THREADS];
    for (what, load_x, of_device, loads) in CONSTANT_LOADS {
        let bc = match llvm_assemble_text(&constant_loads_kernel(load_x)) {
            Ok(bc) => bc,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(e) => panic!("{what}: {e:?}"),
        };
        let mut want = if of_device { &device } else { &constant }.clone();
        want.extend_from_slice(&device);
        for (stem, p) in identity_profiles() {
            let what = format!("{stem}: {what}");
            let (a, plan, module) =
                compile_kept(&bc, "constant_loads", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (read_only, writable, stores) = device_address_loads(&a.module.words);
            assert_eq!(
                (read_only, writable),
                loads,
                "{what}: the loads through NonWritable places and through writable ones"
            );
            assert_eq!(stores, 0, "{what}: a store through a NonWritable place");
            let res = Resources {
                push: push(
                    &plan,
                    &what,
                    &[(SLOT0, 0, held.len()), (SLOT1, 0, out.len())],
                ),
                buffers: buffers(&[
                    (SLOT0, &held),
                    (SLOT1, &out),
                    (FIRST, &constant),
                    (SECOND, &device),
                ]),
                spec: spec(),
            };
            let got = run(&module, &config(), res).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(got.buffers[1], want, "{what}: out");
        }
    }
}

/// The bytes of an element [`pointer_loads_kernel`] indexes.
const ELEMENT: u32 = 48;

/// A load of [`POINTER_LOADS`]: its byte offset, whether it loads a `ushort` (else a `uint`), and
/// whether from element `i` of the pointer in thread `i` (else from the pointer).
type PointerLoad = (u32, bool, bool);

/// A kernel whose `constant` slot 0 holds a `constant` pointer. Thread `i` folds the words `loads`
/// load through it, `between` standing after the first, and stores the sum to element `i` of
/// slot 1.
fn pointer_loads_kernel(loads: &[PointerLoad], between: &str) -> String {
    let mut body = String::new();
    for (k, (offset, half, indexed)) in loads.iter().enumerate() {
        let at = match indexed {
            true => format!("[{ELEMENT} x i8], ptr addrspace(2) %c, i64 %z, i64 {offset}"),
            false => format!("i8, ptr addrspace(2) %c, i64 {offset}"),
        };
        let (ty, align) = if *half { ("i16", 2) } else { ("i32", 4) };
        let wide = if *half { "zext i16" } else { "bitcast i32" };
        body += &format!(
            "  %p{k} = getelementptr inbounds {at}\n  %l{k} = load {ty}, ptr addrspace(2) %p{k}, align {align}\n  %v{k} = {wide} %l{k} to i32\n  %m{k} = mul i32 %a{k}, 31\n  %a{} = add i32 %m{k}, %v{k}\n",
            k + 1
        );
        if k == 0 {
            body += between;
        }
    }
    let last = loads.len();
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @pointer_loads(ptr addrspace(2) noundef %held, ptr addrspace(1) noundef %out, i32 noundef %i) {{
  %z = zext i32 %i to i64
  %a0 = add i32 0, 7
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %z
  %c = load ptr addrspace(2), ptr addrspace(2) %held, align 8
{body}  store i32 %a{last}, ptr addrspace(1) %o, align 4
  ret void
}}

!air.kernel = !{{!0}}
!air.version = !{{!6}}
!air.language_version = !{{!7}}
!0 = !{{ptr @pointer_loads, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}}
!6 = !{{i32 2, i32 8, i32 0}}
!7 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// The loads of a [`pointer_loads_kernel`], what stands after its first, and the loads its module
/// makes through the pointer and the null checks it makes for them.
type PointerLoads<'a> = (&'a str, &'a [PointerLoad], &'a str, (usize, usize));

const POINTER_LOADS: [PointerLoads<'_>; 13] = [
    (
        "three words of one unit",
        &[(4, false, false), (8, false, false), (12, false, false)],
        "",
        (1, 1),
    ),
    // The word between them is read, and none before the first or after the last.
    (
        "two words with a gap",
        &[(4, false, false), (12, false, false)],
        "",
        (1, 1),
    ),
    // Its first unit's last three words are a word and a `uvec2`, and its other units whole.
    (
        "three units from their second word",
        &[(4, false, false), (24, false, false), (44, false, false)],
        "",
        (4, 1),
    ),
    (
        "three units, the last first",
        &[(32, false, false), (16, false, false), (0, false, false)],
        "",
        (3, 1),
    ),
    // One address reads at most 64 bytes, and the fifth unit's one load stays its own.
    (
        "five units",
        &[
            (0, false, false),
            (16, false, false),
            (32, false, false),
            (48, false, false),
            (64, false, false),
        ],
        "",
        (5, 2),
    ),
    (
        "two units apart",
        &[(0, false, false), (32, false, false)],
        "",
        (2, 2),
    ),
    (
        "two fields of one element",
        &[(8, false, true), (12, false, true), (16, false, true)],
        "",
        (2, 1),
    ),
    (
        "a field of the first element and one of the thread's",
        &[(0, false, false), (4, false, true)],
        "",
        (2, 2),
    ),
    (
        "a word and a half",
        &[(8, false, true), (14, true, true)],
        "",
        (1, 1),
    ),
    // What the pointer names ends inside the half's word.
    (
        "a word and the half after it",
        &[(0, false, false), (4, true, false)],
        "",
        (2, 2),
    ),
    // A pointer to `ushort` may lie at an odd half of a word, so its halves share no word.
    (
        "two halves",
        &[(0, true, false), (2, true, false)],
        "",
        (2, 2),
    ),
    (
        "the loads of two blocks",
        &[(0, false, false), (4, false, false)],
        "  %cut = icmp eq i32 %i, 99\n  br i1 %cut, label %skip, label %next\nskip:\n  ret void\nnext:\n",
        (2, 2),
    ),
    // No store of a Metal program lands in `constant` memory.
    (
        "a store between them",
        &[(0, false, false), (4, false, false)],
        "  store i32 9, ptr addrspace(1) %o, align 4\n",
        (1, 1),
    ),
];

/// Loads of one block at neighbouring offsets of one loaded `constant` pointer, or of the element
/// of it one index names, are read from one address, a 16-byte unit at a time, under one null check
/// ([`access::joined`](crate::lower::access::joined)): every kernel of [`POINTER_LOADS`] makes the
/// loads and checks it states, and computes what its loads read. What the pointer names ends with
/// the last byte the kernel loads and lies at a multiple of 4 alone (of 2 where it loads halves
/// alone), and through a null pointer every load reads zero from the 64 bytes of the zero range:
/// a read past either's end stops the interpreter.
#[test]
fn neighbouring_loads_through_a_loaded_constant_pointer_are_read_from_one_address() {
    for (what, loads, between, (want_loads, want_checks)) in POINTER_LOADS {
        let bc = match llvm_assemble_text(&pointer_loads_kernel(loads, between)) {
            Ok(bc) => bc,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(e) => panic!("{what}: {e:?}"),
        };
        let shift = if loads.iter().all(|(_, half, _)| *half) {
            2
        } else {
            4
        };
        let at = |i: u32, (offset, _, indexed): PointerLoad| {
            (shift + offset + if indexed { i * ELEMENT } else { 0 }) as usize
        };
        let end = |load: &PointerLoad| at(THREADS as u32 - 1, *load) + if load.1 { 2 } else { 4 };
        let end = loads.iter().map(end).max().expect("loads");
        let memory: Vec<u8> = (0..end).map(|b| (b * 37 + b / 256 + 11) as u8).collect();
        let read = |i: u32, load: PointerLoad| {
            let b = &memory[at(i, load)..];
            match load.1 {
                true => u32::from(u16::from_le_bytes([b[0], b[1]])),
                false => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            }
        };
        let folded = |i: u32, null: bool| {
            loads.iter().fold(7u32, |a, load| {
                let v = if null { 0 } else { read(i, *load) };
                a.wrapping_mul(31).wrapping_add(v)
            })
        };
        let zeros = [0u8; 64];
        let out = vec![0xEE; 4 * THREADS];
        for (stem, p) in identity_profiles() {
            let what = format!("{stem}: {what}");
            let (a, plan, module) =
                compile_kept(&bc, "pointer_loads", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (read_only, _, _) = device_address_loads(&a.module.words);
            // The pointer's own load, of a `constant` slot, is read-only too.
            assert_eq!(
                (read_only - 1, floor_compares(&a.module.words)),
                (want_loads, want_checks),
                "{what}: the loads and null checks"
            );
            for (null, pointer) in [(false, FIRST + u64::from(shift)), (true, 0)] {
                let held = addresses(&[pointer]);
                let slots = [(SLOT0, 0, held.len()), (SLOT1, 0, out.len())];
                let res = Resources {
                    push: with_zero_mapped(&plan, push(&plan, &what, &slots)),
                    buffers: buffers(&[
                        (SLOT0, &held),
                        (SLOT1, &out),
                        (FIRST, &memory),
                        (ZERO_MAPPED, &zeros),
                    ]),
                    spec: spec(),
                };
                let got = run(&module, &config(), res)
                    .unwrap_or_else(|e| panic!("{what}: null {null}: {e}"));
                let want = words((0..THREADS as u32).map(|i| folded(i, null)));
                assert_eq!(got.buffers[1], want, "{what}: null {null}: out");
            }
        }
    }
}
