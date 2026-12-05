//! A constant reference's load made in the kernel's entry block (`air::canon`'s constant-reference
//! hoist) is contained where the slot is reached by its device address.
//!
//! The kernel (`hoist`, generated) reads `extra`, a `constant` reference to a 128 KiB object, at
//! byte 98304 only where `flag`'s word is not zero, and stores the word to `out[t]`. The hoist
//! makes that load in the entry block, so every thread of every dispatch reads it, where the
//! program read it only under the flag. An app may leave `extra` unbound, or bound shorter than
//! the object, while the flag is off.
//!
//! - **The address form** (every committed profile `Device::from_queries` derives under the
//!   identity domains without the bound form's query): `extra`'s slot reads its `SlotBounds`, the
//!   module reads the zero range, and the hoisted load reads through an address selected in the
//!   shader (one select, toward the zero range), as a load at a run-time offset does; `flag`'s load
//!   at a constant offset, which the program runs where it stood, takes no select.
//! - **A slot bound below its argument's alignment on a device with the bound form**
//!   (`LoweringInputs::word_bound_buffers`) keeps its device address, and the same check.
//! - **The bound form** (a profile that binds the kernel's buffers, `extra` bound as the
//!   argument's alignment allows) is unchanged: `extra` is a storage view its pipeline's robust
//!   buffer access contains, with no bounds and no device address.
//! - **On the CPU interpreter**, lavapipe's address form: with the flag off, `extra` bound 16 bytes
//!   long (its mapping ends there), or unbound (the runtime's nil buffer, 64 KiB of zeros, and
//!   bounds of 0 and 0), no access traps and `out` keeps its words; with the flag on and `extra`
//!   whole, each thread stores the word.
//!
//! A second kernel (`spec`, generated) reads `k`, a `constant` reference of 4 bytes, in a short arm
//! beside a `quad_broadcast_first`, which Metal's backend speculates (`air::canon`'s arm
//! speculation), behind a store to `out` that keeps the hoist away: the arm's load then runs in
//! every lane of the branch's block, and in the address form `k`'s slot reads its `SlotBounds` and
//! the load reads through a selected address.
//!
//! A third kernel (`wide`, generated, in two forms) loads `k` in such an arm where a `select` joins
//! `k`'s pointer with one loaded from memory, which makes it a wide pointer: the arm's load, of a
//! word or of a pointer, goes through a wide pointer, and is checked against `k`'s slot as a
//! static-root one is, on every committed profile, a bound-form one too (a slot a wide pointer
//! reaches keeps its device address). On the CPU interpreter, lavapipe's address form, with the
//! arm's condition off and `k` bound shorter than the load (its mapping ending there), the load
//! reads nothing outside it.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::{BTreeMap, BTreeSet};

use super::engine_identity_contain::accesses;
use super::engine_word_phases::{bound_identity_profiles, identity_profiles, slot_word};
use crate::lower::dispatch::region_bytes;
use crate::lower::select::LowerInputs;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile_kept, compile_kept_with, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Threads of the dispatch, one threadgroup.
const THREADS: u32 = 4;
/// The bytes of `extra`'s object (`air.buffer_size`), and the offset of the word the kernel reads.
const EXTRA_BYTES: usize = 128 << 10;
const AT: usize = 98304;
/// The word at `AT` in a whole `extra`.
const VALUE: u32 = 0x00BE_EF01;
/// The slots' addresses: `flag`, `extra`, `out`, and the zero range.
const FLAG: u64 = 0x1_0000_0000;
const EXTRA: u64 = 0x2_0000_0000;
const OUT: u64 = 0x3_0000_0000;
const ZERO: u64 = 0x7_0000_0000;
/// Where an unbound `extra` lies: the runtime's nil buffer, 64 KiB of zeros.
const NIL: u64 = 0x5_0000_0000;
const NIL_BYTES: usize = 64 << 10;
/// What `out` holds before the dispatch.
const SENTINEL: u32 = 0xAAAA_0000;

fn hoist_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
define void @hoist(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(2) noundef %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2, <3 x i32> noundef %3) {\n\
entry:\n\
  %t = extractelement <3 x i32> %3, i64 0\n\
  %f = load i32, ptr addrspace(1) %0, align 4\n\
  %on = icmp ne i32 %f, 0\n\
  br i1 %on, label %read, label %done\n\
read:\n\
  %p = getelementptr inbounds i8, ptr addrspace(2) %1, i64 98304\n\
  %v = load i32, ptr addrspace(2) %p, align 4\n\
  %te = zext i32 %t to i64\n\
  %q = getelementptr inbounds i32, ptr addrspace(1) %2, i64 %te\n\
  store i32 %v, ptr addrspace(1) %q, align 4\n\
  br label %done\n\
done:\n\
  ret void\n\
}\n\n\
!air.kernel = !{!9}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\
!9 = !{ptr @hoist, !10, !11}\n!10 = !{}\n!11 = !{!12, !13, !14, !15}\n\
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"flag\"}\n\
!13 = !{i32 1, !\"air.buffer\", !\"air.buffer_size\", i32 131072, !\"air.location_index\", i32 1, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 131072, !\"air.arg_type_align_size\", i32 16, !\"air.arg_type_name\", !\"Extra\", !\"air.arg_name\", !\"extra\"}\n\
!14 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}\n\
!15 = !{i32 3, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\", !\"air.arg_name\", !\"tid\"}\n\
!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// `kernel spec(device uint* out, constant uint& k, uint t)`: `out[t] = 0; uint r = 7777; if (t %
/// 3 != 0) r = quad_broadcast_first(k + t); out[t] = r;`.
fn spec_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
declare i32 @air.quad_broadcast_first.u.i32(i32)\n\n\
define void @spec(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(2) noundef align 4 dereferenceable(4) %1, <3 x i32> noundef %2) {\n\
entry:\n\
  %t = extractelement <3 x i32> %2, i64 0\n\
  %te = zext i32 %t to i64\n\
  %q = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %te\n\
  store i32 0, ptr addrspace(1) %q, align 4\n\
  %r = urem i32 %t, 3\n\
  %c = icmp eq i32 %r, 0\n\
  br i1 %c, label %join, label %arm\n\
arm:\n\
  %x = load i32, ptr addrspace(2) %1, align 4\n\
  %y = add i32 %x, %t\n\
  %z = call i32 @air.quad_broadcast_first.u.i32(i32 %y)\n\
  br label %join\n\
join:\n\
  %v = phi i32 [ %z, %arm ], [ 7777, %entry ]\n\
  store i32 %v, ptr addrspace(1) %q, align 4\n\
  ret void\n\
}\n\n\
!air.kernel = !{!9}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\
!9 = !{ptr @spec, !10, !11}\n!10 = !{}\n!11 = !{!12, !13, !15}\n\
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}\n\
!13 = !{i32 1, !\"air.buffer\", !\"air.buffer_size\", i32 4, !\"air.location_index\", i32 1, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"k\"}\n\
!15 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\", !\"air.arg_name\", !\"tid\"}\n\
!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// `kernel wide(device uint* out, constant K& k, device Src* src, uint t)`, with `Src` a flag word
/// at byte 0 and a `constant uint*` at byte 8, and `K` a `uint`, or where `pointer` a `device
/// uint*` (8 bytes): `constant uint* s = src->flag ? (constant uint*)&k : src->p; uint w = *s;
/// uint r = 7777; if (src->flag) r = quad_broadcast_first(x + t); out[t] = r + w;`, `x` being
/// `k`, or its pointer's address truncated to 32 bits. The `select` of `k`'s pointer with one
/// loaded from memory makes `k` a wide pointer, and keeps the hoist away (another root shares it).
fn wide_kernel(pointer: bool) -> String {
    let (bytes, arm) = match pointer {
        false => ("4", "  %x = load i32, ptr addrspace(2) %1, align 4\n"),
        true => (
            "8",
            "  %kp = load ptr addrspace(1), ptr addrspace(2) %1, align 8\n\
  %ki = ptrtoint ptr addrspace(1) %kp to i64\n\
  %x = trunc i64 %ki to i32\n",
        ),
    };
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
declare i32 @air.quad_broadcast_first.u.i32(i32)\n\n\
define void @wide(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(2) noundef align BYTES dereferenceable(BYTES) %1, ptr addrspace(1) noundef %2, <3 x i32> noundef %3) {\n\
entry:\n\
  %t = extractelement <3 x i32> %3, i64 0\n\
  %te = zext i32 %t to i64\n\
  %q = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %te\n\
  %f = load i32, ptr addrspace(1) %2, align 8\n\
  %on = icmp ne i32 %f, 0\n\
  %pa = getelementptr inbounds i8, ptr addrspace(1) %2, i64 8\n\
  %pp = load ptr addrspace(2), ptr addrspace(1) %pa, align 8\n\
  %s = select i1 %on, ptr addrspace(2) %1, ptr addrspace(2) %pp\n\
  %w = load i32, ptr addrspace(2) %s, align 4\n\
  br i1 %on, label %arm, label %join\n\
arm:\n\
ARM  %y = add i32 %x, %t\n\
  %z = call i32 @air.quad_broadcast_first.u.i32(i32 %y)\n\
  br label %join\n\
join:\n\
  %v = phi i32 [ %z, %arm ], [ 7777, %entry ]\n\
  %o = add i32 %v, %w\n\
  store i32 %o, ptr addrspace(1) %q, align 4\n\
  ret void\n\
}\n\n\
!air.kernel = !{!9}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\
!9 = !{ptr @wide, !10, !11}\n!10 = !{}\n!11 = !{!12, !13, !14, !15}\n\
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}\n\
!13 = !{i32 1, !\"air.buffer\", !\"air.buffer_size\", i32 BYTES, !\"air.location_index\", i32 1, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 BYTES, !\"air.arg_type_align_size\", i32 BYTES, !\"air.arg_type_name\", !\"K\", !\"air.arg_name\", !\"k\"}\n\
!14 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 16, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"Src\", !\"air.arg_name\", !\"src\"}\n\
!15 = !{i32 3, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\", !\"air.arg_name\", !\"tid\"}\n\
!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .replace("BYTES", bytes)
        .replace("ARM", arm)
}

/// The hoist kernel assembled in a scratch directory of its own, removed once `llvm-as` is done.
fn assemble() -> Option<Vec<u8>> {
    assemble_text("hoist", &hoist_kernel())
}

/// Kernel `text` (`name`) assembled in a scratch directory of its own, removed once `llvm-as` is
/// done.
fn assemble_text(name: &str, text: &str) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("m2v-{name}-contain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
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

/// That `extra`'s hoisted load is checked in module `words` of push fields `fields`: the slot is
/// reached by its device address and reads its bounds, the module reads the zero range, and the
/// load reads through a selected address. `flag`'s load, at a constant offset, reads through one
/// no select makes where `flag` too is reached by its device address (`flag_addressed`), and is a
/// storage view's elsewhere.
fn assert_checked(what: &str, fields: &BTreeSet<PushField>, words: &[u32], flag_addressed: bool) {
    assert!(
        fields.contains(&PushField::SlotGuestBase(slot(1))),
        "{what}: extra is not reached by its device address"
    );
    assert!(
        fields.contains(&PushField::SlotBounds(slot(1))),
        "{what}: the hoisted load's slot reads no bounds"
    );
    assert!(
        fields.contains(&PushField::ZeroAddress),
        "{what}: no zero range"
    );
    let flag = usize::from(flag_addressed);
    assert_eq!(accesses(words).0, [1, flag], "{what}: device-address loads");
}

/// In the address form the hoisted load is checked against its slot's bounds on every committed
/// profile under the identity domains.
#[test]
fn a_hoisted_load_is_checked_in_the_address_form() {
    let Some(bc) = assemble() else {
        return;
    };
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, plan, _) = compile_kept(&bc, "hoist", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        assert_checked(stem, &fields, &a.module.words, true);
    }
}

/// On a device with the bound form, a slot the dispatch binds below its argument's alignment
/// keeps its device address, and its hoisted load the same check; bound as the alignment allows,
/// it is a storage view, unchecked in the shader as before.
#[test]
fn a_word_bound_slot_checks_its_hoisted_load_and_a_bound_view_does_not() {
    let Some(bc) = assemble() else {
        return;
    };
    let profiles: Vec<_> = bound_identity_profiles()
        .into_iter()
        .filter(|(_, p)| p.binds_kernel_buffers())
        .collect();
    assert!(!profiles.is_empty(), "no committed profile binds");
    let mut word_bound = LowerInputs::new();
    word_bound.word_bound_buffers = [slot(1)].into();
    for (stem, p) in &profiles {
        let what = format!("{stem}, extra bound below its alignment");
        let (a, plan, _) = compile_kept_with(&bc, "hoist", p, &word_bound)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        assert_checked(&what, &fields, &a.module.words, false);

        let (a, plan, _) = compile_kept(&bc, "hoist", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        for f in [
            PushField::SlotGuestBase(slot(1)),
            PushField::SlotBounds(slot(1)),
            PushField::ZeroAddress,
        ] {
            assert!(!fields.contains(&f), "{stem}: the bound view pushes {f:?}");
        }
    }
}

/// How `extra` is bound for a dispatch.
#[derive(Clone, Copy, Debug)]
enum Extra {
    /// The whole object, `VALUE` at `AT`.
    Whole,
    /// Bound 16 bytes long, where its mapping ends.
    Short,
    /// Unbound: the runtime's nil buffer and bounds of 0 and 0.
    Nil,
}

/// One dispatch on lavapipe's address form with `flag`'s word `flag` and `extra` bound as
/// `extra`: `out`'s words, or the trap the interpreter caught.
fn dispatch(bc: &[u8], flag: u32, extra: Extra) -> Result<Vec<u32>, String> {
    let (stem, p) = identity_profiles()
        .into_iter()
        .find(|(stem, _)| stem == "lavapipe")
        .expect("lavapipe");
    let (_, plan, module) = compile_kept(bc, "hoist", &p).unwrap_or_else(|e| panic!("{e}"));
    let (extra_at, extra_bytes) = match extra {
        Extra::Whole => {
            let mut bytes = vec![0u8; EXTRA_BYTES];
            bytes[AT..AT + 4].copy_from_slice(&VALUE.to_le_bytes());
            (EXTRA, bytes)
        }
        Extra::Short => (EXTRA, vec![0x5A; 16]),
        Extra::Nil => (NIL, vec![0; NIL_BYTES]),
    };
    let extra_len = match extra {
        Extra::Nil => 0,
        _ => extra_bytes.len() as u32,
    };
    let out_bytes = 4 * THREADS;
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{stem}: {f:?} spilled");
        };
        let o = offset as usize;
        match f.field {
            PushField::SlotGuestBase(s) => {
                let at = [FLAG, extra_at, OUT][s.index as usize];
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let length = [4, extra_len, out_bytes][s.index as usize];
                push[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
                push[o + 4..o + 8].copy_from_slice(&length.to_le_bytes());
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO.to_le_bytes()),
            PushField::DispatchRegion => {
                let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
                push[o..o + 32].copy_from_slice(&region);
            }
            _ => panic!("{stem}: unexpected push field {f:?}"),
        }
    }
    let buffer = |address: u64, bytes: Vec<u8>| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    };
    let out: Vec<u8> = (0..THREADS).flat_map(|_| SENTINEL.to_le_bytes()).collect();
    let res = Resources {
        buffers: vec![
            buffer(FLAG, flag.to_le_bytes().to_vec()),
            buffer(extra_at, extra_bytes),
            buffer(OUT, out),
            buffer(ZERO, vec![0; 16]),
        ],
        push,
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
    };
    let got = run(&module, &Config::default(), res).map_err(|e| format!("{e:?}"))?;
    assert_eq!(got.buffers[3], vec![0; 16], "the zero range");
    Ok(got.buffers[2]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

/// On the CPU interpreter, with the flag off, the hoisted load reads nothing outside `extra`'s
/// binding, short or unbound, and `out` keeps its words; with the flag on it reads the word.
#[test]
fn a_hoisted_load_reads_nothing_outside_a_short_or_unbound_binding() {
    let Some(bc) = assemble() else {
        return;
    };
    let cases = [
        ("flag on, extra whole", 1, Extra::Whole, VALUE),
        ("flag off, extra whole", 0, Extra::Whole, SENTINEL),
        (
            "flag off, extra bound 16 bytes long",
            0,
            Extra::Short,
            SENTINEL,
        ),
        ("flag off, extra unbound", 0, Extra::Nil, SENTINEL),
    ];
    // Every case runs, and each that fails is named.
    let failed: Vec<String> = cases
        .into_iter()
        .filter_map(
            |(case, flag, extra, word)| match dispatch(&bc, flag, extra) {
                Err(trap) => Some(format!("{case}: the hoisted load read outside: {trap}")),
                Ok(got) if got != vec![word; THREADS as usize] => {
                    Some(format!("{case}: out {got:x?}"))
                }
                Ok(_) => None,
            },
        )
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// In the address form a speculated arm's load of a `constant` reference, which runs in every lane
/// of the branch's block, is checked against its slot's bounds on every committed profile under the
/// identity domains; the hoist leaves it where it is, behind the store to `out`.
#[test]
fn a_speculated_arms_constant_reference_load_is_checked_in_the_address_form() {
    let Some(bc) = assemble_text("spec", &spec_kernel()) else {
        return;
    };
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, plan, _) = compile_kept(&bc, "spec", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        for f in [PushField::SlotBounds(slot(1)), PushField::ZeroAddress] {
            assert!(fields.contains(&f), "{stem}: no {f:?}");
        }
        // `k`'s load, the only one, reads through a selected address.
        assert_eq!(
            accesses(&a.module.words).0,
            [1, 0],
            "{stem}: device-address loads"
        );
    }
}

/// The `wide` kernel of each form: its name and its bitcode, `None` where `llvm-as` is missing.
fn wide_kernels() -> Option<Vec<(&'static str, Vec<u8>)>> {
    [("wide, word", false), ("wide, pointer", true)]
        .into_iter()
        .map(|(what, pointer)| {
            let name = if pointer { "wide-pointer" } else { "wide-word" };
            assemble_text(name, &wide_kernel(pointer)).map(|bc| (what, bc))
        })
        .collect()
}

/// A speculated arm's load of `k` through a wide pointer, of a word or of a pointer, is checked
/// against `k`'s slot on every committed profile under the identity domains, with and without the
/// bound form's query: `k`'s slot reads its `SlotBounds`, the module reads the zero range, and the
/// load is the slot's static-root load (no load of the wide-pointer family but the `select`'s, and
/// no pointer loaded through a wide pointer).
#[test]
fn a_speculated_arms_load_through_a_wide_pointer_is_checked() {
    let Some(kernels) = wide_kernels() else {
        return;
    };
    let profiles: Vec<(String, _)> = (identity_profiles().into_iter())
        .chain(
            (bound_identity_profiles().into_iter())
                .filter(|(_, p)| p.binds_kernel_buffers())
                .map(|(stem, p)| (format!("{stem}, bound form"), p)),
        )
        .collect();
    assert!(profiles.iter().any(|(_, p)| p.binds_kernel_buffers()));
    for (what, bc) in &kernels {
        for (stem, p) in &profiles {
            let at = format!("{what}, {stem}");
            let (a, plan, _) = compile_kept(bc, "wide", p).unwrap_or_else(|e| panic!("{at}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{at}: L3: {e}"));
            let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
            for f in [
                PushField::SlotGuestBase(slot(1)),
                PushField::SlotBounds(slot(1)),
                PushField::ZeroAddress,
            ] {
                assert!(fields.contains(&f), "{at}: no {f:?}");
            }
            let census = plan.census();
            let uses = |name: &str| census.get(name).map_or(0, |(n, _)| *n);
            assert_eq!(uses("access.dynamic.load"), 1, "{at}: {census:#?}");
            assert_eq!(
                uses("access.dynamic.load_pointer.wide"),
                0,
                "{at}: {census:#?}"
            );
        }
    }
}

/// How `k` is bound for a dispatch of the `wide` kernel.
#[derive(Clone, Copy, Debug)]
enum K {
    /// The whole object: `K_WORD` in its low word.
    Whole,
    /// Bound half as long as the load, where its mapping ends.
    Short,
    /// Unbound: the runtime's nil buffer and bounds of 0 and 0.
    Nil,
}

/// `k`'s low word where it is whole, and the word `src`'s pointer points to.
const K_WORD: u32 = 0x0000_1234;
const W_WORD: u32 = 0x0005_0000;
/// The addresses of `src`, `k` and the word `src` points to.
const SRC: u64 = 0x1_0000_0000;
const K_AT: u64 = 0x2_0000_0000;
const W_AT: u64 = 0x4_0000_0000;

/// One dispatch of `wide` kernel `bc` (`k` of `bytes` bytes) on lavapipe's address form, with
/// `src`'s flag `flag` and `k` bound as `k`: `out`'s words, or the trap the interpreter caught.
fn dispatch_wide(bc: &[u8], bytes: usize, flag: u32, k: K) -> Result<Vec<u32>, String> {
    let (stem, p) = identity_profiles()
        .into_iter()
        .find(|(stem, _)| stem == "lavapipe")
        .expect("lavapipe");
    let (_, plan, module) = compile_kept(bc, "wide", &p).unwrap_or_else(|e| panic!("{e}"));
    let (k_at, k_bytes) = match k {
        K::Whole => {
            let mut b = vec![0u8; bytes];
            b[..4].copy_from_slice(&K_WORD.to_le_bytes());
            (K_AT, b)
        }
        K::Short => (K_AT, vec![0x5A; bytes / 2]),
        K::Nil => (NIL, vec![0; NIL_BYTES]),
    };
    let k_len = match k {
        K::Nil => 0,
        _ => k_bytes.len() as u32,
    };
    let out_bytes = 4 * THREADS;
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{stem}: {f:?} spilled");
        };
        let o = offset as usize;
        match f.field {
            PushField::SlotGuestBase(s) => {
                let at = [OUT, k_at, SRC][s.index as usize];
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let length = [out_bytes, k_len, 16][s.index as usize];
                push[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
                push[o + 4..o + 8].copy_from_slice(&length.to_le_bytes());
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO.to_le_bytes()),
            PushField::DispatchRegion => {
                let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
                push[o..o + 32].copy_from_slice(&region);
            }
            _ => panic!("{stem}: unexpected push field {f:?}"),
        }
    }
    let buffer = |address: u64, bytes: Vec<u8>| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    };
    let mut src = flag.to_le_bytes().to_vec();
    src.extend([0; 4]);
    src.extend(W_AT.to_le_bytes());
    let out: Vec<u8> = (0..THREADS).flat_map(|_| SENTINEL.to_le_bytes()).collect();
    let res = Resources {
        buffers: vec![
            buffer(SRC, src),
            buffer(k_at, k_bytes),
            buffer(OUT, out),
            buffer(W_AT, W_WORD.to_le_bytes().to_vec()),
            buffer(ZERO, vec![0; 16]),
        ],
        push,
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
    };
    let got = run(&module, &Config::default(), res).map_err(|e| format!("{e:?}"))?;
    assert_eq!(got.buffers[4], vec![0; 16], "the zero range");
    Ok(got.buffers[2]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

/// On the CPU interpreter, with the arm's condition off, the speculated arm's load through a wide
/// pointer reads nothing outside `k`'s binding, short or unbound, and `out` holds `7777` plus the
/// word `src` points to; with it on and `k` whole, the arm reads `k` (twice its low word: the arm's
/// and the `select`'s load).
#[test]
fn a_speculated_arms_load_through_a_wide_pointer_reads_nothing_outside_a_short_binding() {
    let Some(kernels) = wide_kernels() else {
        return;
    };
    let off = 7777 + W_WORD;
    let cases = [
        ("flag on, k whole", 1, K::Whole, 2 * K_WORD),
        ("flag off, k whole", 0, K::Whole, off),
        (
            "flag off, k bound half as long as its load",
            0,
            K::Short,
            off,
        ),
        ("flag off, k unbound", 0, K::Nil, off),
    ];
    // Every case of every form runs, and each that fails is named.
    let mut failed = Vec::new();
    for (what, bc) in &kernels {
        let bytes = if what.ends_with("pointer") { 8 } else { 4 };
        for (case, flag, k, word) in cases {
            match dispatch_wide(bc, bytes, flag, k) {
                Err(trap) => failed.push(format!(
                    "{what}, {case}: the arm's load read outside: {trap}"
                )),
                Ok(got) if got != vec![word; THREADS as usize] => {
                    failed.push(format!("{what}, {case}: out {got:x?}"))
                }
                Ok(_) => {}
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
