//! Containment under the identity domains (`lower::access::emit`'s `prepare`).
//!
//! - A kernel (`contain`, generated) that loads `data[t + k]`, stores it to `out[t + k]` and adds 1
//!   to `out[t]` atomically, `k` the word at offset 0 of a `constant` buffer, compiles on every
//!   committed profile `Device::from_queries` derives under the identity domains with
//!   `SlotBounds` for its two device slots, none for the `constant` slot read at a constant
//!   offset, and one `ZeroAddress`. In its module every device-address load at a run-time offset
//!   reads through an address selected in the shader (one select, toward the zero range), the
//!   constant-offset load through an address no select makes, and every device-address store and
//!   atomic sits in the true arm of a conditional branch. Each checked slot's limit for 4-byte
//!   accesses is made once, in its function's first block, and the three checked accesses
//!   compare under the two limits.
//! - On the CPU interpreter, with each slot's pushed bounds (the bytes before its bind offset and
//!   its buffer's length): in bounds it moves the program's words; past `data`'s length its loads
//!   read zero; past `out`'s pushed length (shorter than the buffer the interpreter holds) its
//!   stores land nowhere; a slot pushed shorter than one access and a nil slot (0 and 0) read
//!   zero; before the bind offsets, inside both buffers, it moves the buffers' words there, and
//!   before the buffers' starts it reads zero and stores nothing; the zero range stays zeros. No
//!   access traps.

use std::collections::{BTreeMap, BTreeSet};

use super::engine_word_phases::{identity_profiles, slot_word};
use crate::lower::dispatch::region_bytes;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{buffer_ref, compile_kept, link_and_validate, llvm_assemble_text};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Threads of the dispatch, one threadgroup.
const THREADS: u32 = 4;
/// The slots' addresses: `data`, `out`, `k`, and the zero range.
const DATA: u64 = 0x1_0000_0000;
const OUT: u64 = 0x2_0000_1000;
const K: u64 = 0x3_0000_2000;
const ZERO: u64 = 0x7_0000_0000;
/// Where a nil slot's `data` lies: the runtime's nil buffer.
const NIL: u64 = 0x5_0000_0000;
/// Words of `data` and of the interpreter's `out`.
const DATA_WORDS: usize = 8;
const OUT_WORDS: usize = 16;
/// What `out` holds before the dispatch.
const SENTINEL: u32 = 0xAAAA_0000;

fn contain_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
define void @contain(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(2) noundef %2, <3 x i32> noundef %3) {\n\
entry:\n\
  %t = extractelement <3 x i32> %3, i64 0\n\
  %k = load i32, ptr addrspace(2) %2, align 4\n\
  %i = add i32 %t, %k\n\
  %ie = zext i32 %i to i64\n\
  %p = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %ie\n\
  %v = load i32, ptr addrspace(1) %p, align 4\n\
  %q = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %ie\n\
  store i32 %v, ptr addrspace(1) %q, align 4\n\
  %te = zext i32 %t to i64\n\
  %r = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %te\n\
  %o = atomicrmw add ptr addrspace(1) %r, i32 1 monotonic, align 4\n\
  ret void\n\
}\n\n\
!air.kernel = !{!9}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\
!9 = !{ptr @contain, !10, !11}\n!10 = !{}\n!11 = !{!12, !13, !14, !15}\n\
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"data\"}\n\
!13 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}\n\
!14 = !{i32 2, !\"air.buffer\", !\"air.buffer_size\", i32 4, !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"k\"}\n\
!15 = !{i32 3, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\", !\"air.arg_name\", !\"tid\"}\n\
!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// The kernel assembled.
fn assemble() -> Vec<u8> {
    llvm_assemble_text(&contain_kernel())
}

/// The instructions of serialized module `words`: each opcode with its words.
pub(super) fn insts(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let w = *words.get(at)?;
        let len = ((w >> 16) as usize).max(1);
        let inst = &words[at..(at + len).min(words.len())];
        at += len;
        Some((w & 0xFFFF, inst))
    })
}

/// The device-address accesses of serialized module `words`: the loads through an address an
/// `OpSelect` makes and through one it does not, and the stores and atomics in the true arm of
/// an `OpBranchConditional` and elsewhere.
pub(super) fn accesses(words: &[u32]) -> ([usize; 2], [usize; 2]) {
    const TYPE_POINTER: u32 = crate::spv::Op::TypePointer as u32;
    const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const CONVERT_U_TO_PTR: u32 = crate::spv::Op::ConvertUToPtr as u32;
    const ACCESS_CHAIN: u32 = crate::spv::Op::AccessChain as u32;
    const SELECT: u32 = crate::spv::Op::Select as u32;
    const LOAD: u32 = crate::spv::Op::Load as u32;
    const STORE: u32 = crate::spv::Op::Store as u32;
    const ATOMIC_IADD: u32 = crate::spv::Op::AtomicIAdd as u32;
    const LABEL: u32 = crate::spv::Op::Label as u32;
    const BRANCH_CONDITIONAL: u32 = crate::spv::Op::BranchConditional as u32;
    let insts = || insts(words);
    let pointers: BTreeSet<u32> = insts()
        .filter(|(op, i)| *op == TYPE_POINTER && i.get(2) == Some(&PHYSICAL_STORAGE_BUFFER))
        .map(|(_, i)| i[1])
        .collect();
    let selects: BTreeSet<u32> = insts()
        .filter(|(op, _)| *op == SELECT)
        .map(|(_, i)| i[2])
        .collect();
    let guarded: BTreeSet<u32> = insts()
        .filter(|(op, _)| *op == BRANCH_CONDITIONAL)
        .map(|(_, i)| i[2])
        .collect();
    // Each device place, whether its address is a select's.
    let mut bases = BTreeMap::new();
    let mut places = BTreeMap::new();
    let (mut loads, mut writes) = ([0; 2], [0; 2]);
    let mut block = 0;
    for (op, i) in insts() {
        match op {
            LABEL => block = i[1],
            CONVERT_U_TO_PTR if pointers.contains(&i[1]) => {
                bases.insert(i[2], selects.contains(&i[3]));
            }
            ACCESS_CHAIN => {
                if let Some(&selected) = bases.get(&i[3]) {
                    places.insert(i[2], selected);
                }
            }
            LOAD => {
                if let Some(&selected) = places.get(&i[3]).or(bases.get(&i[3])) {
                    loads[usize::from(!selected)] += 1;
                }
            }
            STORE if places.contains_key(&i[1]) || bases.contains_key(&i[1]) => {
                writes[usize::from(!guarded.contains(&block))] += 1;
            }
            ATOMIC_IADD if places.contains_key(&i[3]) || bases.contains_key(&i[3]) => {
                writes[usize::from(!guarded.contains(&block))] += 1;
            }
            _ => {}
        }
    }
    (loads, writes)
}

/// Every device-address access at a run-time offset carries the check on every committed
/// profile under the identity domains: its slot reads its `SlotBounds`, a load reads through a
/// selected address, a store and an atomic sit in the check's true arm; the constant-offset load
/// takes none of it.
#[test]
fn every_run_time_offset_access_of_a_slot_carries_the_check() {
    let bc = assemble();
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, plan, _) =
            compile_kept(&bc, "contain", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        for s in [0, 1] {
            assert!(
                fields.contains(&PushField::SlotBounds(buffer_ref(s))),
                "{stem}: slot {s} reads no length"
            );
        }
        assert!(
            !fields.contains(&PushField::SlotBounds(buffer_ref(2))),
            "{stem}: the constant-offset slot reads a length"
        );
        assert!(
            fields.contains(&PushField::ZeroAddress),
            "{stem}: no zero range"
        );
        // The run-time load is selected, the constant-offset one is not; the store and the
        // atomic are guarded.
        assert_eq!(accesses(&a.module.words), ([1, 1], [2, 0]), "{stem}");
    }
}

/// The limits of serialized module `words` made in a function's first block (`psb::limit`: an
/// `OpISub` of a length less its `GLSL.std.450 UMin` with a constant), and the `OpULessThan`
/// compares under them. A limit made in another block counts as none.
fn first_block_limits(words: &[u32]) -> (usize, usize) {
    const EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
    const FUNCTION: u32 = crate::spv::Op::Function as u32;
    const ISUB: u32 = crate::spv::Op::ISub as u32;
    const ULESS_THAN: u32 = crate::spv::Op::ULessThan as u32;
    const LABEL: u32 = crate::spv::Op::Label as u32;
    const UMIN: u32 = 38;
    let mut labels = 0;
    let (mut mins, mut limits, mut compares) = (BTreeSet::new(), BTreeSet::new(), 0);
    for (op, i) in insts(words) {
        match op {
            FUNCTION => labels = 0,
            LABEL => labels += 1,
            EXT_INST if labels == 1 && i.get(4) == Some(&UMIN) => {
                mins.insert(i[2]);
            }
            ISUB if labels == 1 && mins.contains(&i[4]) => {
                limits.insert(i[2]);
            }
            ULESS_THAN if limits.contains(&i[4]) => compares += 1,
            _ => {}
        }
    }
    (limits.len(), compares)
}

/// A checked slot's limit is made once per access size, in its function's first block, and each
/// checked access adds one compare under it: the load of `data`, and the store and the atomic of
/// `out`, 4 bytes each, compare under two limits on every committed profile under the identity
/// domains.
#[test]
fn a_checked_slots_limit_is_made_once_per_size_in_the_first_block() {
    let bc = assemble();
    for (stem, p) in &identity_profiles() {
        let (a, _, _) = compile_kept(&bc, "contain", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(first_block_limits(&a.module.words), (2, 3), "{stem}");
    }
}

/// A kernel (`carries`) whose even threads copy `src[t]` to `dst[t]` and whose odd ones copy
/// `src[t + 1]` to `dst[t + 1]`, each pair of accesses in a block of its own.
fn carries_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
define void @carries(ptr addrspace(1) noundef \"air-buffer-no-alias\" %src, ptr addrspace(1) noundef \"air-buffer-no-alias\" %dst, i32 noundef %t) {\n\
entry:\n\
  %z = zext i32 %t to i64\n\
  %odd = and i32 %t, 1\n\
  %even = icmp eq i32 %odd, 0\n\
  br i1 %even, label %here, label %next\n\
here:\n\
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %z\n\
  %v0 = load i32, ptr addrspace(1) %p0, align 4\n\
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %z\n\
  store i32 %v0, ptr addrspace(1) %q0, align 4\n\
  br label %done\n\
next:\n\
  %n = add nuw nsw i64 %z, 1\n\
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %n\n\
  %v1 = load i32, ptr addrspace(1) %p1, align 4\n\
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %n\n\
  store i32 %v1, ptr addrspace(1) %q1, align 4\n\
  br label %done\n\
done:\n\
  ret void\n\
}\n\n\
!air.kernel = !{!0}\n!air.version = !{!6}\n!air.language_version = !{!7}\n\
!0 = !{ptr @carries, !1, !2}\n!1 = !{}\n!2 = !{!3, !4, !5}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"src\"}\n\
!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"dst\"}\n\
!5 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}\n\
!6 = !{i32 2, i32 8, i32 0}\n!7 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// A stored pointer is written and never read, so a function that only stores one at a run-time
/// offset is pushed that slot's bounds and no zero range: on every committed profile under the
/// identity domains, `&src[t]` stored at `dst + 8t`.
#[test]
fn a_function_that_only_stores_a_pointer_is_pushed_no_zero_range() {
    let text = carries_kernel();
    let (head, rest) = text.split_once("entry:\n").expect("the body's start");
    let (_, tail) = rest.split_once("ret void\n").expect("the body's end");
    let body = "entry:\n\
  %z = zext i32 %t to i64\n\
  %p = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %z\n\
  %q = getelementptr inbounds i64, ptr addrspace(1) %dst, i64 %z\n\
  store ptr addrspace(1) %p, ptr addrspace(1) %q, align 8\n\
  ret void\n";
    let bc = llvm_assemble_text(&format!("{head}{body}{tail}"));
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, plan, _) =
            compile_kept(&bc, "carries", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        let pushed = [
            PushField::SlotGuestBase(buffer_ref(0)),
            PushField::SlotBounds(buffer_ref(1)),
            PushField::ZeroAddress,
        ];
        assert_eq!(
            pushed.map(|field| fields.contains(&field)),
            [true, true, false],
            "{stem}: the stored slot's address, its destination's bounds, a zero range: {fields:?}"
        );
    }
}

/// The carries of serialized module `words` (`psb::add_slot_offset`'s `OpIAddCarry`) made outside
/// a function's first block, and each low word the module's carries add to, with whether a
/// function's first block makes it.
fn carries(words: &[u32]) -> (usize, Vec<(u32, bool)>) {
    const FUNCTION: u32 = crate::spv::Op::Function as u32;
    const COMPOSITE_EXTRACT: u32 = crate::spv::Op::CompositeExtract as u32;
    const IADD_CARRY: u32 = crate::spv::Op::IAddCarry as u32;
    const LABEL: u32 = crate::spv::Op::Label as u32;
    let mut labels = 0;
    let (mut first, mut lows, mut elsewhere) = (BTreeSet::new(), BTreeSet::new(), 0);
    for (op, i) in insts(words) {
        match op {
            FUNCTION => labels = 0,
            LABEL => labels += 1,
            COMPOSITE_EXTRACT if labels == 1 => {
                first.insert(i[2]);
            }
            IADD_CARRY => {
                elsewhere += usize::from(labels > 1);
                lows.insert(i[3]);
            }
            _ => {}
        }
    }
    let lows = (lows.into_iter())
        .map(|low| (low, first.contains(&low)))
        .collect();
    (elsewhere, lows)
}

/// A direct access adds its offset to its slot's base and the carry to the high word, and no more
/// (`lower::access::pointer::direct_base`): on every committed profile under the identity domains,
/// `carries`' four accesses, in two blocks past the first, each add one carry, and every carry adds
/// to one of the two slots' low words, each made once, in its function's first block.
#[test]
fn an_access_adds_its_carry_to_a_slot_base_made_once_in_the_first_block() {
    let bc = llvm_assemble_text(&carries_kernel());
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, _, _) = compile_kept(&bc, "carries", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (loads, writes) = accesses(&a.module.words);
        let made = loads.iter().chain(&writes).sum::<usize>();
        assert_eq!(
            made, 4,
            "{stem}: the device-address accesses {loads:?} {writes:?}"
        );
        let (elsewhere, lows) = carries(&a.module.words);
        assert_eq!(elsewhere, made, "{stem}: carries past the first block");
        assert!(
            lows.len() <= 2 && lows.iter().all(|&(_, first)| first),
            "{stem}: the low words the carries add to, and whether the first block makes each: \
             {lows:?}"
        );
    }
}

/// One dispatch of the kernel at `k`, with `data`'s and `out`'s pushed bounds `bounds` (the bytes
/// before the bind offset, then the buffer's length), `data` bound at `data_at` and `out` at
/// `out_at`: `out`'s words and the zero range after it.
fn dispatch(k: u32, bounds: [(u32, u32); 2], (data_at, out_at): (u64, u64)) -> (Vec<u32>, Vec<u8>) {
    let data_slot = data_at;
    // `data`'s words; at `DATA + 32` (the cases before the bind offset) the 32 bytes below the
    // slot's address are `data` too.
    let data: Vec<u8> = (0..DATA_WORDS as u32)
        .flat_map(|w| (0x100 + w).to_le_bytes())
        .collect();
    let (data_at, data) = match data_at {
        a if a == DATA + 32 => (DATA, [data.clone(), data].concat()),
        a => (a, data),
    };
    let out: Vec<u8> = (0..OUT_WORDS)
        .flat_map(|_| SENTINEL.to_le_bytes())
        .collect();
    let buffer = |address: u64, bytes: Vec<u8>| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    };
    let got = dispatch_over(
        bounds,
        (data_slot, out_at),
        vec![
            buffer(data_at, data),
            buffer(OUT, out),
            buffer(K, k.to_le_bytes().to_vec()),
            buffer(ZERO, vec![0; 16]),
        ],
    );
    let words = got[1]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    (words, got[3].clone())
}

/// One dispatch of the kernel as [`dispatch`]'s, over `buffers`, `k`'s among them: the bytes of
/// each after it.
fn dispatch_over(
    bounds: [(u32, u32); 2],
    (data_at, out_at): (u64, u64),
    buffers: Vec<Buffer>,
) -> Vec<Vec<u8>> {
    let bc = assemble();
    let (stem, p) = identity_profiles()
        .into_iter()
        .find(|(stem, _)| stem == "lavapipe")
        .expect("lavapipe");
    let (_, plan, module) = compile_kept(&bc, "contain", &p).unwrap_or_else(|e| panic!("{e}"));
    let push = super::identity_harness::push_block(&plan, |field| match field {
        PushField::ZeroAddress => Some(ZERO.to_le_bytes().to_vec()),
        PushField::SlotGuestBase(s) => {
            let at = [data_at, out_at, K][s.index as usize];
            Some(slot_word(at).to_le_bytes().to_vec())
        }
        PushField::SlotBounds(s) => {
            let (before, length) = bounds[s.index as usize];
            Some([before.to_le_bytes(), length.to_le_bytes()].concat())
        }
        PushField::DispatchRegion => Some(
            region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1])
                .expect("packs")
                .to_vec(),
        ),
        _ => None,
    });
    let res = Resources {
        buffers,
        push,
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
    };
    let got = run(&module, &Config::default(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
    got.buffers
}

/// The first and the last 32 bytes of a buffer of 2 GiB, the longest the runtime makes, each a
/// buffer of the interpreter's: nothing between them is mapped, so an access that lands there, or
/// anywhere outside the buffer, traps.
const LONGEST: u64 = 1 << 31;

/// On the CPU interpreter, at the edges of the 32-bit sum a check compares: with `data` and `out`
/// each a buffer of 2 GiB bound `before` bytes in, a load or store at `m` bytes from the bind offset
/// lands at byte `before + m` where the buffer holds it, and elsewhere reads zero and stores
/// nothing, for every `m` at which `before + m` meets or passes 0, 2^31 or 2^32: the sum wraps to a
/// small number for a negative `m` that reaches back into the buffer, and for no other.
#[test]
fn an_offset_at_an_edge_of_the_32_bit_sum_lands_in_the_buffer_or_nowhere() {
    let edge = LONGEST - 32;
    let word = |at: u64| 0x4000_0000 | (at as u32 >> 2);
    for before in [0, 16, edge, LONGEST] {
        let offsets = [
            0,
            before.wrapping_neg(),
            before.wrapping_neg().wrapping_sub(16),
            (LONGEST - before).wrapping_sub(16),
            LONGEST - before,
            0x7FFF_FFF0,
            0x8000_0000,
        ];
        for m in offsets.map(|m| m as u32) {
            let tiles = [0, edge];
            let mut bytes: Vec<[u32; 8]> = (tiles.iter())
                .map(|tile| std::array::from_fn(|w| word(tile + 4 * w as u64)))
                .collect();
            bytes.resize(4, [SENTINEL; 8]);
            let mut want = bytes.clone();
            let place = |at: i64| {
                let at = u64::try_from(at).ok().filter(|at| *at < LONGEST)?;
                let tile = tiles.iter().position(|t| (*t..t + 32).contains(&at));
                Some((tile.expect("a mapped byte"), (at % 32 / 4) as usize))
            };
            for t in 0..THREADS {
                let at = before as i64 + i64::from((m.wrapping_add(4 * t)).cast_signed());
                if let Some((tile, w)) = place(at) {
                    want[2 + tile][w] = bytes[tile][w];
                }
            }
            for t in 0..THREADS {
                if let Some((tile, w)) = place(before as i64 + 4 * i64::from(t)) {
                    want[2 + tile][w] = want[2 + tile][w].wrapping_add(1);
                }
            }
            let mut buffers: Vec<Buffer> = ([DATA, OUT].into_iter())
                .flat_map(|at| tiles.map(|tile| at + tile))
                .zip(&bytes)
                .map(|(address, words)| Buffer {
                    slot: None,
                    address: Some(address),
                    bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                })
                .collect();
            for (address, bytes) in [(K, (m / 4).to_le_bytes().to_vec()), (ZERO, vec![0; 16])] {
                buffers.push(Buffer {
                    slot: None,
                    address: Some(address),
                    bytes,
                });
            }
            let bounds = (before as u32, LONGEST as u32);
            let got = dispatch_over([bounds; 2], (DATA + before, OUT + before), buffers);
            let got: Vec<[u32; 8]> = (got.iter().take(4))
                .map(|b| {
                    std::array::from_fn(|w| {
                        u32::from_le_bytes(b[4 * w..4 * w + 4].try_into().expect("a word"))
                    })
                })
                .collect();
            assert_eq!(got, want, "bound {before:#x} bytes in, at {m:#x}");
        }
    }
}

/// What `out` holds after a dispatch at `k` whose `data` reads as `read(word)` and whose stores
/// land below word `stored`, `out` bound at its buffer's start.
fn expected(k: u32, read: impl Fn(u32) -> u32, stored: u32) -> Vec<u32> {
    let mut out = vec![SENTINEL; OUT_WORDS];
    for t in 0..THREADS {
        let i = t.wrapping_add(k);
        if i < stored {
            out[i as usize] = read(i);
        }
        // The atomic reaches word `t`, inside every pushed length here.
        out[t as usize] = out[t as usize].wrapping_add(1);
    }
    out
}

/// On the CPU interpreter a load outside its slot's buffer reads zero, a store outside it lands
/// nowhere, a slot shorter than one access and a nil slot read zero, and nothing touches the zero
/// range; inside, the kernel moves its words, those before the bind offset in the buffer too.
#[test]
fn an_access_outside_the_pushed_buffer_reads_zero_and_writes_nothing() {
    let data_len = (4 * DATA_WORDS) as u32;
    let word = |i: u32| {
        if (i as usize) < DATA_WORDS {
            0x100 + i
        } else {
            0
        }
    };
    let out_len = 4 * OUT_WORDS as u32;
    let mut before = vec![SENTINEL; OUT_WORDS];
    for t in 0..THREADS as usize {
        before[2 + t] = 0x102 + t as u32;
        before[8 + t] = SENTINEL + 1;
    }
    let cases: [(&str, u32, [(u32, u32); 2], u64, Vec<u32>); 6] = [
        (
            "inside",
            0,
            [(0, data_len), (0, out_len)],
            DATA,
            expected(0, word, OUT_WORDS as u32),
        ),
        // Threads 2 and 3 read past `data` and store past `out`'s pushed 8 words.
        (
            "past",
            6,
            [(0, data_len), (0, 32)],
            DATA,
            expected(6, word, 8),
        ),
        // Two bytes: shorter than one access.
        (
            "short",
            0,
            [(0, 2), (0, out_len)],
            DATA,
            expected(0, |_| 0, 16),
        ),
        // Nil: the runtime pushes its nil buffer's address, and bounds of 0 and 0.
        (
            "nil",
            0,
            [(0, 0), (0, out_len)],
            NIL,
            expected(0, |_| 0, 16),
        ),
        // 24 to 12 bytes before `data`'s and `out`'s bind offsets of 32, inside their buffers:
        // `data`'s words 2 to 5 there move to `out`'s words 2 to 5, and the atomics reach `out`'s
        // words 8 to 11.
        (
            "before",
            u32::MAX - 5,
            [(32, 2 * data_len), (32, out_len)],
            DATA + 32,
            before,
        ),
        // The same bytes with both slots pushed as bound at their buffers' starts: before them,
        // so the loads read zero and the stores land nowhere.
        (
            "before the buffer",
            u32::MAX - 5,
            [(0, data_len), (0, out_len)],
            DATA + 32,
            expected(u32::MAX - 5, |_| 0, 0),
        ),
    ];
    for (case, k, bounds, data_at, want) in cases {
        let out_at = match case {
            "before" => OUT + 32,
            _ => OUT,
        };
        let (got, zero) = dispatch(k, bounds, (data_at, out_at));
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want, "{case}: out");
        assert_eq!(zero, vec![0; 16], "{case}: the zero range");
    }
}
